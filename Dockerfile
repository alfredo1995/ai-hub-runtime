# Multi-stage Dockerfile for AI HUB Runtime

# ============================================================================
# Stage 1: Build llama.cpp from source
# ============================================================================
FROM ubuntu:24.04 AS builder

ENV DEBIAN_FRONTEND=noninteractive
ENV TZ=UTC

# Install build dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    cmake \
    git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace

# Clone llama.cpp
RUN git config --global http.sslVerify false && \
    git clone --depth 1 --branch b13101 https://github.com/ggml-org/llama.cpp.git

# Build llama.cpp
WORKDIR /workspace/llama.cpp
RUN mkdir -p build && cd build && \
    cmake .. -DCMAKE_BUILD_TYPE=Release \
             -DLLAMA_BUILD_TOOLS=ON \
             -DLLAMA_BUILD_EXAMPLES=OFF \
             -DLLAMA_BUILD_TESTS=OFF \
             -DLLAMA_BUILD_SERVER=ON \
             -DBUILD_SHARED_LIBS=ON && \
    cmake --build . --config Release --parallel $(nproc)

# ============================================================================
# Stage 2: Runtime with Python Gateway
# ============================================================================
FROM ubuntu:24.04 AS runtime

ENV DEBIAN_FRONTEND=noninteractive
ENV TZ=UTC
ENV PYTHONUNBUFFERED=1

# Install runtime dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 \
    python3-pip \
    python3-venv \
    libstdc++6 \
    libgomp1 \
    ca-certificates \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Create app user
RUN useradd -m -u 1001 appuser || true

WORKDIR /app

# Copy built libraries from builder
COPY --from=builder /workspace/llama.cpp/build/bin/libllama.so /usr/local/lib/
COPY --from=builder /workspace/llama.cpp/build/bin/libggml.so /usr/local/lib/
COPY --from=builder /workspace/llama.cpp/build/bin/libggml-base.so /usr/local/lib/ 2>/dev/null || true
COPY --from=builder /workspace/llama.cpp/build/bin/libggml-cpu.so /usr/local/lib/ 2>/dev/null || true
COPY --from=builder /workspace/llama.cpp/build/bin/llama-completion /usr/local/bin/
COPY --from=builder /workspace/llama.cpp/build/bin/llama-server /usr/local/bin/
COPY --from=builder /workspace/llama.cpp/build/bin/llama-cli /usr/local/bin/

# Update library cache
RUN ldconfig

# Create Python virtual environment
RUN python3 -m venv /app/venv
ENV PATH="/app/venv/bin:$PATH"

# Install Python dependencies
COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

# Copy inference gateway and entrypoint
COPY inference_gateway.py /app/inference_gateway.py
COPY entrypoint.py /app/entrypoint.py
RUN chmod +x /app/entrypoint.py

# Create models directory
RUN mkdir -p /app/models

# Download model from Hugging Face (public) during build
ARG MODEL_URL="https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF/resolve/main/SmolLM2-135M-Instruct-Q4_K_M.gguf"
ARG MODEL_SHA256="2e8040ceae7815abe0dcb3540b9995eaa1fa0d2ca9e797d0a635ae4433c68c2d"
RUN curl -L -o /app/models/SmolLM2-135M-Instruct-Q4_K_M.gguf "$MODEL_URL" && \
    echo "$MODEL_SHA256  /app/models/SmolLM2-135M-Instruct-Q4_K_M.gguf" | sha256sum -c -

# Switch to app user
USER 1001

# Expose port
EXPOSE 7860

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD curl -f http://localhost:7860/health || exit 1

# Run the gateway with signal handling
ENTRYPOINT ["python", "/app/entrypoint.py"]