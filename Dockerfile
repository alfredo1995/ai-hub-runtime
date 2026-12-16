# AI HUB Runtime + Inference Gateway (ETAPA 03.3)
#
# Build:
#   docker build --secret id=gh_token,src=$GH_TOKEN_FILE \
#     --build-arg LLAMA_CPP_ALLOW_UPSTREAM_FALLBACK=0 -t ai-hub-runtime .
#
# - llama.cpp is built from the AI HUB mirror (ai-hub-mirror-llama-cpp)
#   at a pinned, verified commit. The mirror is private, so an optional
#   BuildKit secret token is used when available; TLS verification is
#   never disabled. Set LLAMA_CPP_ALLOW_UPSTREAM_FALLBACK=1 to permit
#   the pinned ggml-org b13171 fallback for tokenless public builders.
# - The GGUF prefers the AI HUB archived release (ai-hub-models) and
#   falls back to the public file it was archived from; SHA-256 of the
#   archived asset is verified in both cases (see scripts/download-model.sh).
# - Target architecture: linux/amd64.
#
# syntax=docker/dockerfile:1

ARG LLAMA_CPP_REPO=https://github.com/alfredo1995/ai-hub-mirror-llama-cpp.git
ARG LLAMA_CPP_COMMIT=7c585224c3f3fda2f355cb543220d1fd8740b200
ARG LLAMA_CPP_ALLOW_UPSTREAM_FALLBACK=0
ARG MODEL_SHA256=2e8040ceae7815abe0dcb3540b9995eaa1fa0d2ca9e797d0a635ae4433c68c2d
ARG MODEL_RELEASE_URL=https://github.com/alfredo1995/ai-hub-models/releases/download/smollm2-135m-q4_k_m-2026-12-13/SmolLM2-135M-Instruct-Q4_K_M.gguf
ARG MODEL_FALLBACK_URL=https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF/resolve/main/SmolLM2-135M-Instruct-Q4_K_M.gguf

# ============================================================================
# Stage 1: Build llama.cpp from the AI HUB mirror
# ============================================================================
FROM ubuntu:24.04 AS builder

ENV DEBIAN_FRONTEND=noninteractive
ENV TZ=UTC

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        cmake \
        git \
        ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# TLS verification must stay on for the mirror fetch.
RUN git config --global http.sslVerify true

ARG LLAMA_CPP_REPO
ARG LLAMA_CPP_COMMIT
ARG LLAMA_CPP_ALLOW_UPSTREAM_FALLBACK

COPY scripts/clone-llama-cpp.sh /tmp/clone-llama-cpp.sh

WORKDIR /workspace
RUN --mount=type=secret,id=gh_token,required=false \
    LLAMA_CPP_REPO="$LLAMA_CPP_REPO" \
    LLAMA_CPP_COMMIT="$LLAMA_CPP_COMMIT" \
    LLAMA_CPP_ALLOW_UPSTREAM_FALLBACK="$LLAMA_CPP_ALLOW_UPSTREAM_FALLBACK" \
    bash /tmp/clone-llama-cpp.sh /workspace/llama.cpp /run/secrets/gh_token

WORKDIR /workspace/llama.cpp
# CPU dispatch: GGML_CPU_ALL_VARIANTS builds per-microarchitecture ggml-cpu
# backends (x64 baseline .. sapphirerapids) loaded dynamically by CPUID at
# runtime. This is REQUIRED for portability: a plain GGML_NATIVE=OFF build
# defaults to AVX2/FMA/BMI2 and dies with SIGILL on pre-Haswell CPUs
# (discovered on the i7-3770/Ivy Bridge test host: AVX+F16C only, no AVX2).
# GGML_NATIVE must stay OFF (incompatible with GGML_BACKEND_DL).
# LLAMA_USE_PREBUILT_UI=OFF: never fetch the unpinned "latest" web-UI assets
# from Hugging Face at build time (reproducibility/sovereignty); the UI is
# disabled at runtime anyway (--no-webui).
# Parallelism is capped (BUILD_PARALLEL, default 4): llama.cpp units are
# memory-heavy and unbounded -j$(nproc) can OOM small build hosts/WSL.
ARG BUILD_PARALLEL=4
RUN cmake -S . -B build \
        -DCMAKE_BUILD_TYPE=Release \
        -DLLAMA_BUILD_TOOLS=ON \
        -DLLAMA_BUILD_EXAMPLES=OFF \
        -DLLAMA_BUILD_TESTS=OFF \
        -DLLAMA_BUILD_SERVER=ON \
        -DLLAMA_TOOLS_INSTALL=ON \
        -DLLAMA_USE_PREBUILT_UI=OFF \
        -DBUILD_SHARED_LIBS=ON \
        -DGGML_NATIVE=OFF \
        -DGGML_BACKEND_DL=ON \
        -DGGML_CPU_ALL_VARIANTS=ON \
        -DCMAKE_INSTALL_LIBDIR=lib \
        -DCMAKE_INSTALL_BINDIR=bin \
    && cmake --build build --parallel "$BUILD_PARALLEL" \
    && cmake --install build --prefix /opt/llama \
    && test -x /opt/llama/bin/llama-server \
    && test -x /opt/llama/bin/llama-completion

# ============================================================================
# Stage 2: Runtime (Python gateway + persistent llama-server)
# ============================================================================
# IMPORTANT: the runtime base MUST match the builder's glibc/libstdc++
# versions (ubuntu:24.04). Binaries built on 24.04 require
# GLIBCXX_3.4.32 / GLIBC_2.38+ and will not run on Debian bookworm
# (glibc 2.36) — this exact mismatch broke the first 03.3 image.
FROM ubuntu:24.04 AS runtime

ENV DEBIAN_FRONTEND=noninteractive
ENV TZ=UTC
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1
ENV PATH=/opt/venv/bin:$PATH
ENV MODEL_DIR=/app/models
ENV DEFAULT_MODEL=SmolLM2-135M-Instruct-Q4_K_M.gguf
ENV LLAMA_SERVER_BIN=/usr/local/bin/llama-server
ENV LLAMA_CTX_SIZE=2048
ENV LLAMA_PARALLEL=2
ENV PORT=7860
ENV HOST=0.0.0.0

RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates \
        curl \
        libgomp1 \
        libstdc++6 \
        python3 \
        python3-venv \
    && rm -rf /var/lib/apt/lists/* \
    && python3 -m venv /opt/venv

RUN groupadd -g 1001 appuser \
    && useradd -u 1001 -g appuser -m -s /usr/sbin/nologin appuser

WORKDIR /app

# Installed llama.cpp artifacts (bin/ + lib/). No COPY with shell
# redirection: every copied path must exist or the build fails.
COPY --from=builder /opt/llama/bin/ /usr/local/bin/
COPY --from=builder /opt/llama/lib/ /usr/local/lib/
RUN ldconfig \
    && test -x /usr/local/bin/llama-server \
    && test -x /usr/local/bin/llama-completion

COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r requirements.txt \
    && python --version \
    && test -x /usr/local/bin/llama-server \
    && /usr/local/bin/llama-server --version

COPY inference_gateway.py /app/inference_gateway.py
COPY scripts/download-model.sh /tmp/download-model.sh

ARG MODEL_SHA256
ARG MODEL_RELEASE_URL
ARG MODEL_FALLBACK_URL
RUN --mount=type=secret,id=gh_token,required=false \
    MODEL_SHA256="$MODEL_SHA256" \
    MODEL_RELEASE_URL="$MODEL_RELEASE_URL" \
    MODEL_FALLBACK_URL="$MODEL_FALLBACK_URL" \
    bash /tmp/download-model.sh "$MODEL_DIR/SmolLM2-135M-Instruct-Q4_K_M.gguf" /run/secrets/gh_token \
    && chown -R appuser:appuser /app/models

USER appuser
EXPOSE 7860

HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD curl -fsS "http://127.0.0.1:${PORT:-7860}/health" >/dev/null || exit 1

ENTRYPOINT ["python", "/app/inference_gateway.py"]
