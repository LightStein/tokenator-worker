# Tokenator Worker Node

The Worker Node is the agent that runs on your machine. It shares your idle GPU compute with the Tokenator network and earns you credits in return. Those credits can then be spent to run large language models (currently Qwen3-32B) through the network's web client.

**No money changes hands.** You earn credits by contributing compute, and you spend credits by consuming it. That's the whole economy.

## Requirements

- **OS:** Linux (Ubuntu 22.04+ recommended)
- **GPU:** NVIDIA with 12 GB+ VRAM (RTX 3060 or better)
- **Driver:** NVIDIA driver >= 535.x (for CUDA 12.x support)
- **Docker:** Required for the one-command install; optional for manual setup
- **Python:** 3.11+ (manual install only)

## Quick Start

### Option 1: One-command install (recommended)

This checks your GPU drivers, installs Docker and nvidia-container-toolkit if needed, pulls the worker image, and starts it as a Docker container with auto-restart.

```bash
curl -fsSL https://tokenator.deltaops.net/install.sh | bash -s -- --auth-token <your-token>
```

You get your auth token from the Tokenator web client after signing up.

### Option 2: Docker run (manual)

If you already have Docker and nvidia-container-toolkit set up:

```bash
docker build -t tokenator/worker:latest .

docker run -d --name tokenator-worker --gpus all \
  --restart unless-stopped \
  -v ~/.tokenator:/data \
  -p 9473:9473 \
  tokenator/worker:latest \
  --coordinator=https://tokenator.deltaops.net \
  --auth-token=<your-token>
```

Useful commands once it's running:

```bash
docker logs -f tokenator-worker     # watch logs
docker stop tokenator-worker        # stop
docker restart tokenator-worker     # restart
```

### Option 3: Run from source (development)

```bash
git clone <repo-url> && cd worker
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

# Real mode (requires GPU + auth token):
tokenator-worker --coordinator https://tokenator.deltaops.net --auth-token <token>

# Mock mode (no GPU or model weights needed):
tokenator-worker --mock-inference
```

## How It Works

When you start the worker, it goes through this lifecycle:

1. **Register** -- connects to the Coordinator over gRPC, reports your GPU specs, and receives a layer assignment (e.g., "you handle transformer layers 0-20").
2. **Download shards** -- pulls the safetensors weight files for your assigned layers from the Model Registry. Files are cached in `~/.tokenator/shards/` so restarts are fast.
3. **Load model** -- loads the weights into GPU VRAM.
4. **Serve inference** -- listens for inference requests. When a user sends a prompt, the Coordinator assembles a pipeline of worker nodes. Each node runs its assigned layers and passes the hidden states to the next node via gRPC.
5. **Earn credits** -- you earn 1 credit for each token you help generate. Credits are tracked by the Coordinator.

The worker also runs an **idle detector** that monitors your GPU. If you start gaming or doing other GPU work, it automatically pauses serving and resumes when your GPU goes idle again. Your computer stays yours.

## Configuration

Every option can be set via CLI flag or environment variable. Environment variables use the `TOKENATOR_` prefix.

| CLI Flag | Env Var | Default | Description |
|---|---|---|---|
| `--coordinator` | `TOKENATOR_COORDINATOR_URL` | `https://tokenator.deltaops.net` | Coordinator gRPC endpoint |
| `--auth-token` | `TOKENATOR_AUTH_TOKEN` | *(required)* | Auth token from web signup |
| `--data-dir` | `TOKENATOR_DATA_DIR` | `~/.tokenator` | Where shards, state, and logs are stored |
| `--gpu-index` | `TOKENATOR_GPU_INDEX` | `0` | CUDA device index (for multi-GPU systems) |
| `--port` | `TOKENATOR_GRPC_LISTEN_PORT` | `9473` | gRPC listen port for pipeline traffic |
| `--max-cache-gb` | `TOKENATOR_MAX_CACHE_GB` | `80` | Max disk space for cached shard files (GB) |
| `--max-sessions` | `TOKENATOR_MAX_CONCURRENT_SESSIONS` | `4` | Max concurrent inference sessions |
| `--mock-inference` | `TOKENATOR_MOCK_INFERENCE` | `false` | Use mock engine (no GPU needed) |
| `--log-level` | `TOKENATOR_LOG_LEVEL` | `INFO` | Log level: DEBUG, INFO, WARNING, ERROR |

Additional tuning options are available in `src/worker/config.py` as environment variables (heartbeat intervals, idle detection thresholds, VRAM fraction limits, etc.).

## Mock Mode

For development and testing without a GPU or model weights:

```bash
tokenator-worker --mock-inference
```

This starts the full agent lifecycle -- registration, shard management, heartbeat loop, idle detection -- but replaces the real inference engine with a `MockInferenceEngine` that returns correctly shaped random tensors. It also uses a mock Coordinator client, so no running Coordinator is needed.

Mock mode is useful for:
- Working on the agent, shard manager, or pipeline handler logic
- Running the test suite in CI (no GPU required)
- Trying out the worker on a laptop

## Project Structure

```
src/worker/
  __init__.py               Package init, exports __version__
  __main__.py               Enables `python -m worker`
  main.py                   CLI entry point (click), config assembly, starts agent
  config.py                 WorkerConfig (pydantic-settings), all settings with defaults
  agent.py                  WorkerAgent lifecycle state machine (register -> serve -> shutdown)
  inference_engine.py       InferenceEngine interface + RealInferenceEngine + MockInferenceEngine
  shard_manager.py          Download, verify (SHA-256), cache, and evict model shard files
  idle_detector.py          GPU utilization monitor; IDLE / ACTIVE / DEEP_IDLE states
  gpu_info.py               NVIDIA GPU detection via pynvml (VRAM, driver, compute capability)
  pipeline_handler.py       gRPC server handling inference pipeline requests between nodes
  relay_client.py           NAT traversal relay connections to peer workers
  state.py                  Persistent state (node ID, cached shards, credits) saved to disk
  proto/                    Protobuf definitions and generated gRPC stubs

tests/
  test_config.py            Config loading and validation
  test_gpu_info.py          GPU detection (mocked pynvml)
  test_idle_detector.py     Idle state transitions
  test_inference_engine.py  Mock and real engine behavior
  test_pipeline_handler.py  Pipeline gRPC handling
  test_relay_client.py      Relay connection management
  test_shard_manager.py     Download, verification, cache eviction
  test_state.py             State persistence

install.sh                  One-command installer (checks GPU, installs Docker, starts container)
Dockerfile                  Multi-stage build on nvidia/cuda:12.4.1-runtime-ubuntu22.04
pyproject.toml              Package metadata, dependencies, dev tooling config
```

## Running Tests

```bash
pip install -e ".[dev]"
pytest                      # run all tests
pytest -v                   # verbose output
pytest --cov=worker         # with coverage report
pytest tests/test_config.py # run a single test file
```

Tests use `pytest-asyncio` (auto mode) and do not require a GPU -- the inference engine and GPU info modules are mocked.

Linting and type checking:

```bash
ruff check src/ tests/      # linting
mypy src/                   # type checking (strict mode)
```

## The Credit Economy

Tokenator runs on a closed credit economy:

- **Earn:** 1 credit per token your node helps generate. The more you serve, the more you earn.
- **Spend:** When you use the web client to chat with the model, you spend credits. Cost = tokens generated times the number of nodes in the pipeline (currently ~3 for Qwen3-32B).
- **Starter balance:** New users get 10,000 credits to try the network before contributing compute.
- **No buying credits:** There is no way to purchase credits with money. The only way to get more is to run a worker.

Your credit balance is tracked by the Coordinator and displayed in the web client.

## Related Projects

| Project | Description |
|---|---|
| **tokenator-coordinator** | Central orchestrator: user auth, node registry, pipeline scheduling, credit ledger |
| **tokenator-web** | Web client for chatting with the model and managing your account |

## License

Proprietary. See project root for details.
