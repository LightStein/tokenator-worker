# Tokenator Worker Node
# Requires: nvidia-container-toolkit on host
#
# Build:
#   docker build -t tokenator/worker:latest .
#
# Run:
#   docker run -d --name tokenator-worker --gpus all \
#     --restart unless-stopped \
#     -v ~/.tokenator:/data \
#     -p 9473:9473 \
#     tokenator/worker:latest \
#     --coordinator=https://tokenator.deltaops.net \
#     --auth-token=<token>

FROM nvidia/cuda:12.4.1-runtime-ubuntu22.04 AS base

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1

# System dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.11 \
    python3.11-venv \
    python3.11-dev \
    python3-pip \
    curl \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Make python3.11 the default
RUN update-alternatives --install /usr/bin/python3 python3 /usr/bin/python3.11 1 && \
    update-alternatives --install /usr/bin/python python /usr/bin/python3.11 1

# Upgrade pip
RUN python -m pip install --no-cache-dir --upgrade pip setuptools wheel

# ---- Dependencies stage ----
FROM base AS deps

WORKDIR /app

# Install PyTorch with CUDA 12.4 support
RUN python -m pip install --no-cache-dir \
    torch==2.5.1 --index-url https://download.pytorch.org/whl/cu124

# Install other heavy dependencies
RUN python -m pip install --no-cache-dir \
    auto-gptq==0.7.1 \
    safetensors>=0.4.0 \
    grpcio>=1.60.0 \
    grpcio-tools>=1.60.0 \
    protobuf>=4.25.0 \
    aiohttp>=3.9.0 \
    pynvml>=11.5.0 \
    pydantic>=2.5.0 \
    pydantic-settings>=2.1.0 \
    lz4>=4.3.0 \
    click>=8.1.0 \
    structlog>=23.2.0 \
    aiofiles>=23.2.0

# Install Flash Attention 2 (optional, may fail on some architectures)
RUN python -m pip install --no-cache-dir flash-attn>=2.5.0 || \
    echo "Flash Attention not available for this architecture, using PyTorch SDPA fallback"

# ---- Application stage ----
FROM deps AS app

WORKDIR /app

# Copy application code
COPY pyproject.toml .
COPY src/ src/

# Install the application
RUN python -m pip install --no-cache-dir -e .

# Default data directory
ENV TOKENATOR_DATA_DIR=/data
VOLUME ["/data"]

# gRPC listen port
EXPOSE 9473

# Health check: verify the process is running
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD python -c "import worker; print('ok')" || exit 1

ENTRYPOINT ["python", "-m", "worker"]
CMD ["--help"]
