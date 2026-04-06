#!/usr/bin/env bash
# Tokenator Worker Node - One-command installer
#
# Usage:
#   curl -fsSL https://tokenator.deltaops.net/install.sh | bash
#   curl -fsSL https://tokenator.deltaops.net/install.sh | bash -s -- --auth-token <token>
#
# What this script does:
#   1. Checks for NVIDIA GPU driver (>= 535.x)
#   2. Checks for Docker; installs if missing
#   3. Checks for nvidia-container-toolkit; installs if missing
#   4. Pulls the Tokenator worker Docker image
#   5. Creates a systemd user service for auto-start
#   6. Starts the worker

set -euo pipefail

TOKENATOR_IMAGE="tokenator/worker:latest"
TOKENATOR_CONTAINER="tokenator-worker"
TOKENATOR_DATA_DIR="${HOME}/.tokenator"
TOKENATOR_PORT=9473
COORDINATOR_URL="${TOKENATOR_COORDINATOR_URL:-https://tokenator.deltaops.net}"
AUTH_TOKEN=""

# ---- Color output ----
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m'

info()  { echo -e "${BLUE}[INFO]${NC}  $*"; }
ok()    { echo -e "${GREEN}[OK]${NC}    $*"; }
warn()  { echo -e "${YELLOW}[WARN]${NC}  $*"; }
err()   { echo -e "${RED}[ERROR]${NC} $*"; exit 1; }

# ---- Parse args ----
while [[ $# -gt 0 ]]; do
    case $1 in
        --auth-token)  AUTH_TOKEN="$2"; shift 2 ;;
        --coordinator) COORDINATOR_URL="$2"; shift 2 ;;
        --data-dir)    TOKENATOR_DATA_DIR="$2"; shift 2 ;;
        --port)        TOKENATOR_PORT="$2"; shift 2 ;;
        *)             warn "Unknown option: $1"; shift ;;
    esac
done

echo ""
echo "================================================"
echo "  Tokenator Worker Node Installer"
echo "================================================"
echo ""

# ---- 1. Check NVIDIA driver ----
info "Checking NVIDIA GPU driver..."

if ! command -v nvidia-smi &> /dev/null; then
    err "nvidia-smi not found. Please install NVIDIA GPU drivers first.
    Ubuntu/Debian: sudo apt install nvidia-driver-535
    See: https://docs.nvidia.com/cuda/cuda-installation-guide-linux/"
fi

DRIVER_VERSION=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader,nounits | head -1)
DRIVER_MAJOR=$(echo "$DRIVER_VERSION" | cut -d. -f1)

if [[ "$DRIVER_MAJOR" -lt 535 ]]; then
    err "NVIDIA driver ${DRIVER_VERSION} is too old. Need >= 535.x for CUDA 12.x support.
    Update: sudo apt install nvidia-driver-535"
fi

GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
GPU_VRAM=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
ok "NVIDIA driver ${DRIVER_VERSION} detected (${GPU_NAME}, ${GPU_VRAM} MB VRAM)"

if [[ "$GPU_VRAM" -lt 8000 ]]; then
    err "GPU has ${GPU_VRAM} MB VRAM. Minimum required: 8 GB (RTX 3060 or better)."
fi

# ---- 2. Check Docker ----
info "Checking Docker..."

if ! command -v docker &> /dev/null; then
    warn "Docker not found. Installing..."
    curl -fsSL https://get.docker.com | sh
    sudo usermod -aG docker "$USER"
    ok "Docker installed. You may need to log out and back in for group changes."
fi

if ! docker info &> /dev/null 2>&1; then
    warn "Docker daemon not running or current user not in docker group."
    warn "Trying with sudo..."
    if ! sudo docker info &> /dev/null 2>&1; then
        err "Cannot connect to Docker daemon. Please start Docker and ensure your user is in the docker group."
    fi
    DOCKER_CMD="sudo docker"
else
    DOCKER_CMD="docker"
fi

ok "Docker is available"

# ---- 3. Check nvidia-container-toolkit ----
info "Checking nvidia-container-toolkit..."

if ! $DOCKER_CMD run --rm --gpus all nvidia/cuda:12.4.1-base-ubuntu22.04 nvidia-smi &> /dev/null 2>&1; then
    warn "nvidia-container-toolkit not working. Installing..."

    # Add NVIDIA container toolkit repo
    distribution=$(. /etc/os-release; echo "$ID$VERSION_ID")
    curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | \
        sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
    curl -s -L "https://nvidia.github.io/libnvidia-container/${distribution}/libnvidia-container.list" | \
        sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' | \
        sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list > /dev/null

    sudo apt-get update
    sudo apt-get install -y nvidia-container-toolkit
    sudo nvidia-ctk runtime configure --runtime=docker
    sudo systemctl restart docker

    ok "nvidia-container-toolkit installed"
else
    ok "nvidia-container-toolkit is working"
fi

# ---- 4. Pull image ----
info "Pulling Tokenator worker image..."
$DOCKER_CMD pull "$TOKENATOR_IMAGE"
ok "Image pulled: $TOKENATOR_IMAGE"

# ---- 5. Create data directory ----
mkdir -p "$TOKENATOR_DATA_DIR"
ok "Data directory: $TOKENATOR_DATA_DIR"

# ---- 6. Stop existing container if running ----
if $DOCKER_CMD ps -a --format '{{.Names}}' | grep -q "^${TOKENATOR_CONTAINER}$"; then
    info "Stopping existing container..."
    $DOCKER_CMD stop "$TOKENATOR_CONTAINER" 2>/dev/null || true
    $DOCKER_CMD rm "$TOKENATOR_CONTAINER" 2>/dev/null || true
fi

# ---- 7. Start container ----
info "Starting Tokenator worker..."

DOCKER_ARGS=(
    run -d
    --name "$TOKENATOR_CONTAINER"
    --gpus all
    --restart unless-stopped
    -v "${TOKENATOR_DATA_DIR}:/data"
    -p "${TOKENATOR_PORT}:9473"
    --memory=16g
    -e "TOKENATOR_DATA_DIR=/data"
)

CMD_ARGS=(
    "--coordinator=${COORDINATOR_URL}"
    "--port=9473"
)

if [[ -n "$AUTH_TOKEN" ]]; then
    CMD_ARGS+=("--auth-token=${AUTH_TOKEN}")
fi

$DOCKER_CMD "${DOCKER_ARGS[@]}" "$TOKENATOR_IMAGE" "${CMD_ARGS[@]}"

ok "Tokenator worker started!"

# ---- 8. Create systemd user service (optional) ----
SYSTEMD_DIR="${HOME}/.config/systemd/user"
mkdir -p "$SYSTEMD_DIR"

cat > "${SYSTEMD_DIR}/tokenator-worker.service" << SERVICEEOF
[Unit]
Description=Tokenator Worker Node
After=docker.service
Requires=docker.service

[Service]
Type=simple
ExecStart=${DOCKER_CMD} start -a ${TOKENATOR_CONTAINER}
ExecStop=${DOCKER_CMD} stop ${TOKENATOR_CONTAINER}
Restart=on-failure
RestartSec=10

[Install]
WantedBy=default.target
SERVICEEOF

# Enable if systemd user session is available
if command -v systemctl &> /dev/null && systemctl --user status &> /dev/null 2>&1; then
    systemctl --user daemon-reload
    systemctl --user enable tokenator-worker.service
    ok "Systemd service created and enabled (auto-start on login)"
else
    warn "Systemd user session not available. Container will auto-restart via Docker --restart policy."
fi

# ---- Done ----
echo ""
echo "================================================"
echo "  Tokenator Worker Node is running!"
echo "================================================"
echo ""
echo "  Container: ${TOKENATOR_CONTAINER}"
echo "  Data dir:  ${TOKENATOR_DATA_DIR}"
echo "  gRPC port: ${TOKENATOR_PORT}"
echo "  GPU:       ${GPU_NAME} (${GPU_VRAM} MB)"
echo ""
echo "  View logs:    ${DOCKER_CMD} logs -f ${TOKENATOR_CONTAINER}"
echo "  Stop:         ${DOCKER_CMD} stop ${TOKENATOR_CONTAINER}"
echo "  Restart:      ${DOCKER_CMD} restart ${TOKENATOR_CONTAINER}"
echo "  Update:       ${DOCKER_CMD} pull ${TOKENATOR_IMAGE} && ${DOCKER_CMD} restart ${TOKENATOR_CONTAINER}"
echo ""
