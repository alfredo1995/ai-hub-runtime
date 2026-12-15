# Simplified Dockerfile for AI HUB Runtime - uses pre-built llama.cpp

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

# Download pre-built llama.cpp binaries (from official release)
# Using llama.cpp b13101 release binaries
RUN cd /tmp && \
    curl -L -o llama.cpp.tar.gz "https://github.com/ggml-org/llama.cpp/releases/download/b13101/llama-b13101-bin-ubuntu-x64.tar.gz" && \
    tar -xzf llama.cpp.tar.gz && \
    cp llama-b13101/libllama.so /usr/local/lib/ && \
    cp llama-b13101/libggml.so /usr/local/lib/ && \
    cp llama-b13101/libggml-base.so /usr/local/lib/ 2>/dev/null || true && \
    cp llama-b13101/libggml-cpu-x64.so /usr/local/lib/libggml-cpu.so && \
    ln -sf libggml-cpu.so /usr/local/lib/libggml-cpu.so.1 && \
    cp llama-b13101/libmtmd.so /usr/local/lib/ 2>/dev/null || true && \
    cp llama-b13101/libmtmd.so.1 /usr/local/lib/ 2>/dev/null || true && \
    cp llama-b13101/libllama-completion-impl.so /usr/local/lib/ 2>/dev/null || true && \
    cp llama-b13101/libllama-cli-impl.so /usr/local/lib/ 2>/dev/null || true && \
    cp llama-b13101/libllama-server-impl.so /usr/local/libò#âöFWböçVÆÂÇÂG'VRbbÀ¢7ÆÆÖÖ#3öÆ–&ÆÆÖÖ6öÖÖöâç6ò÷W7"öÆö6ÂöÆ–/ 2>/dev/null || true && \
    cp llama-b13101/libllama-quantize-impl.so /usr/local/lib/ 2>/dev/null || true && \
    cp llama-b13101/libllama.so.1 /usr/local/lib/ 2>/dev/null || true && \
    cp llama-b13101/llama-completion /usr/local/bin/ && \
    cp llama-b13101/llama-server /usr/local/bin/ && \
    cp llama-b13101/llama-cli /usr/local/bin/ && \
    ldconfig && \
    rm -rf /tmp/llama.cpp.tar.gz /tmp/llama-b13101

# Verify llama-completion works
RUN llama-completion --version || llama-completion - h 2>&1 | head -5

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

# Copy model (will be overridden by volume mount in production)
COPY models/SmolLM2-135M-Instruct-Q4_K_M.gguf /app/models/

# Switch to app user
USER 1001

# Expose port
EXPOSE 7860

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD curl -f http://localhost:7860/health || exit 1

# Run the gateway
CMD ["python", "inference_gateway.py"]