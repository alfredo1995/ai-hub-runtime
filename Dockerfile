# Dockerfile for AI HUB Runtime + Inference Gateway
# Multi-stage build: build llama.cpp + ai-hub-runtime, then create Python gateway

# ============================================================================
# Stage 1: Build llama.cpp and ai-hub-runtime
# ============================================================================
FROM ubuntu:24.04 AS builder

ENV DEBIAN_FRONTEND=noninteractive
ENV TZ=UTC

# Install build dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    cmake \
    git \
    python3 \
    python3-pip \
    python3-venv \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace

# Clone ai-hub-runtime (with submodules for llama.cpp mirror if available)
COPY . /workspace/ai-hub-runtime

# Build llama.cpp from mirror
WORKDIR /workspace/ai-hub-runtime
RUN mkdir -p third_party && \
    git clone --depth 1 https://github.com/alfredo1995/ai-hub-mirror-llama-cpp.git third_party/llama.cpp || \
    git clone --depth 1 https://github.com/ggerganov/llama.cpp.git third_party/llama.cpp

# Build llama.cpp
WORKDIR /workspace/ai-hub-runtime/third_party/llama.cpp
RUN mkdir -p build && cd build && \
    cmake .. -DCMAKE_BUILD_TYPE=Release \
             -DLLAMA_BUILD_TOOLS=OFF \
             -DLLAMA_BUILD_EXAMPLES=OFF \
             -DLLAMA_BUILD_TESTS=OFF \
             -DLLAMA_BUILD_SERVER=OFF \
             -DBUILD_SHARED_LIBS=ON && \
    cmake --build . --config Release --parallel $(nproc)

# Build ai-hub-runtime
WORKDIR /workspace/ai-hub-runtime
RUN mkdir -p build && cd build && \
    cmake .. -DCMAKE_BUILD_TYPE=Release \
             -DLLAMA_CPP_ROOT=/workspace/ai-hub-runtime/third_party/llama.cpp \
             -DBUILD_SHARED_LIBS=ON \
             -DBUILD_TESTS=OFF \
             -DUSE_CUDA=OFF \
             -DUSE_METAL=OFF \
             -DUSE_VULKAN=OFF \
             -DUSE_OPENCL=OFF && \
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
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Create app user
RUN useradd -m -u 1000 appuser

WORKDIR /app

# Copy built libraries from builder
COPY --from=builder /workspace/ai-hub-runtime/build/lib/libai-hub-runtime.so /usr/local/lib/
COPY --from=builder /workspace/ai-hub-runtime/third_party/llama.cpp/build/bin/libllama.so /usr/local/lib/
COPY --from=builder /workspace/ai-hub-runtime/third_party/llama.cpp/build/bin/libggml.so /usr/local/lib/
COPY --from=builder /workspace/ai-hub-runtime/third_party/llama.cpp/build/bin/libggml-base.so /usr/local/lib/ 2>/dev/null || true
COPY --from=builder /workspace/ai-hub-runtime/third_party/llama.cpp/build/bin/libggml-cpu.so /usr/local/lib/ 2>/dev/null || true

# Update library cache
RUN ldconfig

# Copy headers for ctypes
COPY --from=builder /workspace/ai-hub-runtime/include /usr/local/include/ai-hub

# Create Python virtual environment
RUN python3 -m venv /app/venv
ENV PATH="/app/venv/bin:$PATH"

# Install Python dependencies
COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

# Copy inference gateway
COPY inference_gateway.py /app/inference_gateway.py

# Create models directory
RUN mkdir -p /app/models

# Switch to app user
USER appuser

# Expose port
EXPOSE 7860

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD curl -f http://localhost:7860/health || exit 1

# Run the gateway
CMD ["python", "inference_gateway.py"]