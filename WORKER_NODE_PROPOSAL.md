# Worker Node Technical Proposal

**Author:** Worker Node Developer
**Date:** 2026-04-06
**Status:** DRAFT - For Architect Review

---

## 0. Model Baseline Assumptions

The task spec references "Qwen 3.5 72B" but as of April 2026 the Qwen 3.5 series does not include a 72B dense model. The largest dense Qwen 3.5 is the 27B variant; the 72B dense model exists in the Qwen 2.5 generation. This proposal uses **Qwen 2.5 72B** architecture numbers as the reference since those match the "72B dense, GPTQ-Int4, ~40GB" spec. If we target a different model, the tensor sizes scale proportionally with hidden_size and num_layers.

**Qwen 2.5 72B architecture (from HuggingFace config.json):**

| Parameter | Value |
|---|---|
| hidden_size | 8192 |
| num_hidden_layers | 80 |
| num_attention_heads (Q) | 64 |
| num_key_value_heads (KV, GQA) | 8 |
| head_dim | 128 |
| intermediate_size (MLP) | 29568 |
| vocab_size | 152064 |

**GPTQ-Int4 total model size:** ~40 GB (weights only, quantized).

---

## 1. Inference Runtime

### Options Evaluated

| Runtime | Pros | Cons |
|---|---|---|
| **vLLM** | Production-grade, PagedAttention, GPTQ support, built-in pipeline parallelism | Designed for datacenter; pipeline parallelism assumes fast interconnect, co-located GPUs, single orchestrator. Loading a *subset* of layers requires forking internals. |
| **llama.cpp** | Lightweight, good quantization support, RPC-based distribution | Tensor parallelism focus (not pipeline); distributed support is immature; 1-10ms per-op RPC overhead; no native GPTQ (uses GGUF). |
| **Custom PyTorch** | Full control over layer-by-layer execution, hidden state I/O, KV cache management | Must build everything: attention kernels, KV cache paging, batching. Large engineering effort. |
| **Petals-style (PyTorch + HuggingFace Transformers)** | Purpose-built for this exact use case; proven architecture; per-block execution; clients route through server chains; KV cache stored per-server. | Single-batch only (no continuous batching); limited to ~4-6 tok/s on 70B models; codebase tied to HuggingFace model classes. |
| **Parallax (Gradient Network)** | Open-source (Oct 2025); pipeline parallelism on heterogeneous consumer hardware; Paged KV Cache Manager; 3.1x latency improvement over Petals; scheduling across heterogeneous GPUs. | Newer, less battle-tested; built on Hivemind DHT (adds dependency); tight coupling to their scheduler. |

### What Petals Actually Does

Petals uses a server-client architecture where each server loads a contiguous range of transformer blocks (e.g., layers 0-13) using standard HuggingFace model code. The client holds only the embedding and LM head layers locally. For inference:

1. Client embeds tokens locally (embedding table is small, ~1.2 GB at FP16 for 152K vocab x 8192 dim).
2. Client sends embedding tensor to Server 1 via gRPC (using the Hivemind library).
3. Server 1 runs its assigned blocks, stores KV cache locally, returns output hidden state.
4. Hidden state is forwarded server-to-server through the chain.
5. Final server returns hidden state to client, which applies LM head and samples.

Petals does NOT use vLLM or llama.cpp internally. It runs raw PyTorch forward passes through HuggingFace transformer blocks with custom attention code and manual KV cache management.

### What Parallax Actually Does

Parallax builds on lessons from Petals but adds:
- A proper scheduler that assigns layers proportional to each node's GPU compute + interconnect bandwidth.
- Paged KV Cache (similar to vLLM's PagedAttention) for efficient memory management.
- Direct peer-to-peer hidden state exchange (not relayed through a coordinator).
- Continuous batching support for higher throughput.
- Built on top of Hivemind's DHT for decentralized node discovery.

### Recommendation

**Use Parallax as the starting reference architecture, with a custom inference engine.**

Rationale:
- vLLM's pipeline parallelism assumes a single process orchestrating all GPUs with fast NVLink/InfiniBand. It is not designed for untrusted consumer nodes behind NAT with variable latency. Adapting it would require gutting its distributed execution layer.
- llama.cpp uses GGUF format (not GPTQ) and its distributed inference is RPC-based tensor parallelism, not pipeline parallelism. Wrong architecture for our use case.
- Petals proves the concept works but lacks continuous batching and has low throughput.
- Parallax solves most of the same problems we face and is open-source. We should study its runtime layer deeply, potentially forking or borrowing its Executor, Model Shard Holder, and Paged KV Cache Manager components.

**Concrete plan:**
1. Each worker loads a contiguous range of transformer layers using AutoGPTQ or GPTQModel for weight loading.
2. Forward pass is a simple loop through the loaded layers using PyTorch, with custom CUDA attention kernels (flash-attn or xformers) for performance.
3. KV cache uses a paged memory allocator (borrow from vLLM's PagedAttention concept or Parallax's implementation).
4. Hidden state I/O is handled via gRPC with raw tensor bytes (see Section 2).
5. The embedding layer and LM head run on a designated "edge" node (or the Coordinator), not on every worker.

---

## 2. Hidden State Passing

### Tensor Size Calculations

**Per-token hidden state:**
- Shape: `[1, hidden_size]` = `[1, 8192]`
- Dtype: FP16 (2 bytes per element) -- even though weights are Int4, activations/hidden states remain in FP16/BF16.
- **Size: 8192 x 2 = 16,384 bytes = 16 KB per token**

**Per-batch hidden state (between pipeline stages):**

| Batch Size | Tokens | Hidden State Size |
|---|---|---|
| 1 request, 1 token (decode) | 1 | 16 KB |
| 1 request, 512 tokens (prefill) | 512 | 8 MB |
| 1 request, 2048 tokens (prefill) | 2048 | 32 MB |
| 4 requests, 1 token each (decode) | 4 | 64 KB |
| 8 requests, 1 token each (decode) | 8 | 128 KB |
| 4 requests, 512 tokens (prefill) | 2048 | 32 MB |

**Key insight:** During decode (token generation), the hidden state per step is tiny -- 16 KB per token. The bottleneck is prefill, where we pass the full prompt's hidden states at once.

### Transfer Time Estimates

| Bandwidth | 16 KB (1 tok decode) | 8 MB (512 tok prefill) | 32 MB (2048 tok prefill) |
|---|---|---|---|
| 10 Mbps | 13 ms | 6.4 s | 25.6 s |
| 100 Mbps | 1.3 ms | 640 ms | 2.56 s |
| 500 Mbps | 0.26 ms | 128 ms | 512 ms |
| 1 Gbps | 0.13 ms | 64 ms | 256 ms |

**During decode, even 10 Mbps is fine** (13ms per hop is acceptable). During prefill, slow connections become the bottleneck. With 6 pipeline stages, a prefill of 512 tokens at 100 Mbps adds 6 x 640ms = 3.84s of network overhead.

### Serialization Format

**Recommendation: Raw bytes over gRPC with minimal header.**

- Tensor data is a flat FP16 buffer. No need for pickle, safetensors, or msgpack overhead.
- gRPC message structure:

```protobuf
message HiddenState {
  bytes tensor_data = 1;        // raw FP16 bytes, shape is implicit from config
  uint32 batch_size = 2;        // number of sequences in this batch
  repeated uint32 seq_lens = 3; // length of each sequence
  uint64 request_id = 4;        // for routing/tracking
  uint32 pipeline_stage = 5;    // which stage this came from
}
```

- On the receiver: `torch.frombuffer(tensor_data, dtype=torch.float16).reshape(batch_size, seq_len, 8192)` -- zero-copy if using shared memory.
- Compression: For prefill (8-32 MB), optional LZ4 compression can reduce size ~30-50% with minimal CPU overhead. For decode (16 KB), compression is not worth the overhead.
- Encryption: TLS 1.3 on the gRPC channel handles encryption. No application-layer encryption needed.

### Recommendation

1. Use gRPC streaming for hidden state transfer. Each pipeline stage opens a persistent bidirectional stream to its downstream neighbor.
2. During decode, send raw 16 KB tensors with no compression. Latency per hop: <2ms on 100+ Mbps connections.
3. During prefill, use LZ4 compression for tensors >1 MB. Compression adds ~1-2ms for 8 MB tensors but can save 200-300ms on slow links.
4. Chunk large prefill tensors into 1 MB gRPC messages to avoid head-of-line blocking.

---

## 3. Shard Management

### Shard Sizing

With 80 layers split across N nodes:

| Nodes | Layers/Node | Approx Shard Size (GPTQ-Int4) |
|---|---|---|
| 4 | 20 | ~10 GB |
| 5 | 16 | ~8 GB |
| 6 | 13-14 | ~6.5-7 GB |
| 8 | 10 | ~5 GB |
| 10 | 8 | ~4 GB |

Each transformer layer in a 72B GPTQ-Int4 model is approximately 500 MB (40 GB / 80 layers).

### Shard Format

**Recommendation: Safetensors, one file per layer (or small group of layers).**

- Safetensors is the standard for HuggingFace models, supports lazy loading, and has built-in integrity checks.
- Pre-split the model into per-layer shards stored in the Model Registry. Each shard file contains the weights for exactly one transformer block.
- Naming convention: `layer_00.safetensors`, `layer_01.safetensors`, ..., `layer_79.safetensors`, plus `embed.safetensors` and `lm_head.safetensors`.
- Each file is ~500 MB, which is a convenient download unit.

### Download Strategy

1. **Coordinator assigns layers** (e.g., "you serve layers 12-25").
2. **Worker checks local cache** (`~/.tokenator/shards/qwen2.5-72b-gptq-int4/`). If shard files exist and checksums match, skip download.
3. **Download missing shards** from Model Registry via HTTPS. Use HTTP range requests for resume support.
4. **Parallel downloads**: Download up to 4 shard files concurrently to maximize bandwidth utilization.
5. **Integrity verification**: Each shard file has a SHA-256 checksum stored in a manifest file from the Registry. Verify after download, before loading.
6. **Download time estimates**:

| Connection | 7 GB shard (14 files x 500 MB) | With parallel DL (4x) |
|---|---|---|
| 10 Mbps | 93 min | 23 min |
| 50 Mbps | 19 min | 5 min |
| 100 Mbps | 9 min | 2.5 min |
| 1 Gbps | 56 sec | 14 sec |

The "serving within 5 minutes" target requires at least ~50 Mbps for a 6-node setup, or smaller shard assignments for slower connections.

### Re-assignment Handling

When the Coordinator reassigns layers (e.g., node was serving 12-25, now needs to serve 30-43):

1. Keep old shards on disk (cache them; do not delete).
2. Download new shards (may already be cached from a previous assignment).
3. Unload old layers from GPU VRAM.
4. Load new layers into GPU VRAM.
5. Signal ready to Coordinator.
6. Estimated switchover time: 5-15 seconds (VRAM load), plus any download time for uncached shards.

### Cache Eviction

- Cache up to `max_cache_size` GB of shards on disk (configurable, default 80 GB = full model).
- LRU eviction when disk cache is full.
- On startup, scan cache directory and report available shards to Coordinator -- this allows the Coordinator to preferentially assign layers the node already has cached.

---

## 4. VRAM Management

### Memory Budget on RTX 3060 (8 GB VRAM)

| Component | Size | Notes |
|---|---|---|
| **Model weights** (14 layers GPTQ-Int4) | ~7.0 GB | 500 MB/layer x 14 layers |
| **CUDA overhead + PyTorch** | ~0.3-0.5 GB | Context, kernels, allocator |
| **KV cache** | Remaining | See below |
| **Activation memory** | ~0.02-0.1 GB | Hidden states during forward pass |

**Available for KV cache: ~0.5-0.7 GB** (tight).

### KV Cache Calculations

KV cache per token per layer (FP16, GQA with 8 KV heads):
```
2 (K+V) x 8 (kv_heads) x 128 (head_dim) x 2 (bytes, FP16) = 4,096 bytes/token/layer
```

For 14 layers on this node:
```
4,096 x 14 = 57,344 bytes/token = ~56 KB/token
```

With 0.5 GB available for KV cache:
```
500 MB / 56 KB = ~8,928 tokens of KV cache capacity
```

This means this node can support:
- 1 request with 8,928 token context, or
- 4 requests with ~2,232 tokens each, or
- 8 requests with ~1,116 tokens each

### Max Batch Size and Concurrency Limits

**Recommendation: Limit to 2-4 concurrent requests per 8 GB worker node.**

Rationale:
- At batch_size=4 with 2K context, the KV cache consumes most of available VRAM.
- Larger batches risk OOM errors, which crash the worker.
- The Coordinator should track each node's available KV cache slots and route accordingly.

### VRAM Optimization Strategies

1. **Reduce layers per 8 GB node**: Assign fewer layers (e.g., 10 instead of 14) to free more VRAM for KV cache. Trade-off: need more nodes per pipeline.
2. **FP8 KV cache**: Quantize KV cache to FP8, halving its memory. Reduces quality slightly but doubles capacity. NVIDIA Ampere (RTX 3060) does not natively support FP8 ops, but we can store in INT8 and cast on-the-fly.
3. **KV cache offloading**: Spill least-recently-used KV cache blocks to system RAM. Adds latency (~0.5-1ms per block fetch) but prevents OOM.
4. **Dynamic layer count**: Report available VRAM to Coordinator. Nodes with 12 GB+ GPUs (RTX 3060 12GB variant, RTX 4070, etc.) get more layers assigned.

### Recommendation

- Default to **10-12 layers per 8 GB node** to leave 1.5-2 GB for KV cache and overhead.
- Implement a VRAM monitor that reports free VRAM to the Coordinator every heartbeat.
- Hard limit: never allocate more than 90% of total VRAM.
- If VRAM pressure exceeds threshold (>95% used), reject new requests and signal Coordinator.

**Note on RTX 3060**: The most common variant actually has **12 GB** VRAM (the 8 GB variant is the RTX 3060 8GB laptop GPU). If minimum spec is the 12 GB desktop card, the budget is much more comfortable:
- 12 GB total - 7 GB weights (14 layers) - 0.5 GB overhead = **4.5 GB for KV cache**
- 4.5 GB / 56 KB per token = ~80,357 tokens of KV cache
- Comfortably supports 8+ concurrent requests with 8K context each.

**Action item for Architect:** Clarify whether minimum spec is 8 GB (laptop 3060) or 12 GB (desktop 3060). This dramatically changes the VRAM budget.

---

## 5. Idle Detection

### What to Monitor

The worker must detect when the host user is actively using the GPU (gaming, rendering, other ML work) and back off to avoid interfering.

**Primary signals:**

| Signal | Source | Threshold | Polling Interval |
|---|---|---|---|
| GPU utilization | `nvidia-smi` / NVML API | >30% sustained for 10s | 2 seconds |
| GPU memory used by other processes | NVML `nvmlDeviceGetComputeRunningProcesses` | >1 GB non-Tokenator | 5 seconds |
| GPU power draw | NVML | >50% of TDP sustained | 2 seconds |
| Display/desktop active | X11/Wayland session check | Fullscreen app running | 10 seconds |

**Secondary signals (nice-to-have):**

| Signal | Source | Notes |
|---|---|---|
| CPU utilization | `/proc/stat` | High CPU may indicate user activity |
| Mouse/keyboard activity | `libinput` or X11 | Direct measure of user presence |
| User-configured schedule | Config file | "Only run 10pm-8am" |

### Behavior on Detection

**Recommendation: Three-tier response.**

1. **ACTIVE (user detected):**
   - Stop accepting new inference requests immediately.
   - Finish in-flight requests (do not abandon mid-inference; this would break the pipeline).
   - Keep model weights loaded in VRAM (do NOT unload).
   - Reduce GPU clock to base clock.
   - Signal Coordinator: status = PAUSED.

2. **IDLE (no user activity):**
   - Accept inference requests.
   - Allow GPU to boost freely.
   - Signal Coordinator: status = READY.

3. **DEEP_IDLE (no user activity for >30 minutes):**
   - Accept inference requests.
   - Pre-warm additional KV cache blocks.
   - Signal Coordinator: status = READY, capacity = HIGH.

### Should We Unload Weights When Paused?

**No.** Reasoning:
- Loading 7 GB of weights from disk to VRAM takes 3-10 seconds (depending on PCIe bandwidth and SSD speed).
- User sessions are often bursty -- user tabs away for 2 minutes, then comes back.
- Unloading/reloading on every pause/resume creates terrible user experience (worker constantly churning).
- VRAM is not "wasted" while paused -- the user's GPU processes can still allocate from the remaining VRAM.

**Exception:** If the user launches a process that requests more VRAM than is available (triggering a CUDA OOM in their application), we MUST unload weights. Monitor for this via NVML memory allocation events.

### Implementation

Use the `pynvml` library (Python bindings for NVML) for all GPU monitoring. It's lightweight, doesn't require nvidia-smi subprocess calls, and provides programmatic access to all metrics.

```python
# Pseudocode for idle detection loop
import pynvml

pynvml.nvmlInit()
handle = pynvml.nvmlDeviceGetHandleByIndex(0)

while running:
    utilization = pynvml.nvmlDeviceGetUtilizationRates(handle)
    processes = pynvml.nvmlDeviceGetComputeRunningProcesses(handle)
    non_self_gpu_mem = sum(p.usedGpuMemory for p in processes if p.pid != our_pid)

    if utilization.gpu > 30 or non_self_gpu_mem > 1_000_000_000:
        transition_to(PAUSED)
    else:
        transition_to(READY)

    sleep(2)
```

---

## 6. Lifecycle Management

### State Machine

```
STARTING
  |
  v
REGISTERING --> [Coordinator unreachable] --> RETRY_REGISTER (exponential backoff)
  |
  v
DOWNLOADING_SHARDS --> [download failure] --> RETRY_DOWNLOAD
  |
  v
LOADING_MODEL --> [VRAM insufficient] --> ERROR (report to user)
  |
  v
READY <--> PAUSED (idle detection)
  |           |
  v           v
SERVING      SERVING (finish in-flight only)
  |
  v
REASSIGNING --> DOWNLOADING_SHARDS (new layers)
  |
  v
SHUTTING_DOWN
  |
  v
STOPPED
```

### Persisted State

Store in `~/.tokenator/state.json`:

| Field | Purpose |
|---|---|
| `node_id` | UUID assigned at first registration; reused across restarts |
| `auth_token` | Token for authenticating with Coordinator |
| `assigned_layers` | Last known layer assignment (for offline recovery) |
| `coordinator_url` | Coordinator endpoint |
| `cached_shards` | List of shard files on disk with checksums |
| `total_credits_earned` | Running total (authoritative source is Coordinator, this is display-only) |
| `last_heartbeat_ack` | Timestamp of last successful Coordinator heartbeat |

### Heartbeat Protocol

- Worker sends heartbeat to Coordinator every **10 seconds** via gRPC.
- Heartbeat includes: node_id, status (READY/PAUSED/SERVING), GPU utilization, VRAM free, active_requests, KV cache utilization, assigned_layers.
- Coordinator responds with: ack, any pending commands (reassign layers, shutdown, update config).

### Coordinator Unreachable Handling

1. **Heartbeat fails:** Retry immediately, then exponential backoff (1s, 2s, 4s, 8s, ... max 60s).
2. **Continue serving:** If currently SERVING or READY, continue operating with last-known layer assignment. The pipeline can keep functioning as long as peer workers are reachable.
3. **No new pipelines:** Cannot join new inference pipelines without Coordinator routing, but in-flight requests continue.
4. **Reconnect:** When Coordinator comes back, re-register with current state. Coordinator reconciles.
5. **Extended outage (>5 minutes):** Log warning. After 30 minutes unreachable, gracefully stop accepting new work but keep weights loaded.

### Startup Sequence (Target: 5 Minutes to Serving)

| Step | Duration | Notes |
|---|---|---|
| Launch process | <1s | |
| System checks (GPU, CUDA, VRAM) | <2s | Fail fast if requirements not met |
| Register with Coordinator | <1s | Network dependent |
| Receive layer assignment | <1s | Coordinator decides based on node's GPU specs |
| Download shards | 0s-5min | Depends on cache hits and bandwidth |
| Load weights to VRAM | 3-10s | PCIe bandwidth dependent |
| Signal READY | <1s | |

If shards are cached: **<15 seconds** from launch to serving.
If shards need downloading on 100 Mbps: **~3 minutes** for a 7 GB shard set.

---

## 7. NAT Traversal (Worker Perspective)

### Options Analysis

| Option | Latency | Complexity | Reliability |
|---|---|---|---|
| **(a) All traffic relayed through Coordinator** | HIGH: doubles every hop; Coordinator becomes bottleneck | LOW | HIGH (always works) |
| **(b) STUN/ICE hole-punching for direct P2P** | LOW: direct path | HIGH: requires STUN/TURN infrastructure; ~20-25% of connections need TURN relay | MEDIUM (fails on symmetric NAT) |
| **(c) Unidirectional: each node pushes TO next node** | MEDIUM | MEDIUM | MEDIUM |
| **(d) Coordinator-assisted relay for setup, direct TCP for data** | LOW after setup | MEDIUM | HIGH |

### Recommendation: Option (d) -- Coordinator-Assisted Direct Connections

**Phase 1:** Use a hybrid approach:

1. **Connection establishment:** Worker A (sender) asks Coordinator for Worker B's (receiver's) connection info. Coordinator facilitates a lightweight STUN-like exchange.

2. **Direct TCP with TLS:** If both workers can establish a direct TCP connection (port forwarding, UPnP, or successful hole-punch), use it. This works for ~75-80% of consumer connections.

3. **TURN-style relay fallback:** For the ~20-25% where direct connection fails (symmetric NAT), traffic flows through a relay service. This relay should NOT be the Coordinator itself (it would become a bottleneck). Instead, run lightweight relay nodes in cloud regions.

4. **Connection flow:**
   ```
   Worker A                    Coordinator                  Worker B
      |                            |                            |
      |--- "I need to send to B" ->|                            |
      |                            |--- "A wants to connect" -->|
      |                            |<-- "Here's my public IP" --|
      |<-- "B is at IP:port" ------|                            |
      |                            |                            |
      |============ Direct TCP + TLS (if possible) ============>|
      |                            |                            |
      |====== OR: via Relay =====>[ Relay ]===================>|
   ```

5. **Why not WebRTC?** WebRTC is designed for media streams (audio/video) and carries significant complexity (SDP negotiation, SRTP, SCTP). Our tensor data is just a raw byte stream. Plain TCP + TLS is simpler, lower overhead, and sufficient.

### Implementation Details

- Workers listen on a configurable port (default: 9473). On startup, attempt UPnP port mapping via `miniupnpc`.
- If UPnP succeeds, report public IP:port to Coordinator.
- If UPnP fails, report local IP:port and request relay assignment.
- Use gRPC over TCP + TLS 1.3 for all worker-to-worker communication.
- Connection pooling: maintain persistent gRPC channels to neighboring pipeline stages. Reconnect on failure.

### Bandwidth Reality Check

With 6 pipeline stages, each stage needs to send hidden states to the next stage. During decode (the common case), each stage sends 16 KB per token. At 10 tok/s throughput, that's 160 KB/s per pipeline -- trivial bandwidth. Prefill bursts are larger but infrequent.

**The relay fallback is viable** even for a cloud-hosted relay because the sustained bandwidth is low. A single relay VM with 1 Gbps could handle thousands of active pipelines during decode.

---

## 8. Packaging

### Options Evaluated

| Option | CUDA Compatibility | VRAM Access | Update Ease | Install Ease |
|---|---|---|---|---|
| **Docker + nvidia-container-toolkit** | Good: uses host NVIDIA driver; container only needs CUDA runtime | Full VRAM access via --gpus flag | Excellent: `docker pull` | Good: requires Docker + nvidia-container-toolkit |
| **Native Python (pip/conda)** | Risky: must match user's CUDA driver version; PyTorch CUDA version coupling | Direct | Moderate: pip install --upgrade | Moderate: Python version, venv, CUDA version headaches |
| **AppImage** | Bundled CUDA runtime, but still needs matching driver | Direct | Moderate: download new AppImage | Good: single file, but large (~2 GB+) |
| **Snap/Flatpak** | Poor CUDA/GPU support in sandboxed environments | Limited | Good | Good |

### Recommendation: Docker as Primary, Native Script as Fallback

**Primary: Docker container**

```bash
# One-command install and run
curl -fsSL https://tokenator.deltaops.net/install.sh | bash
```

The install script:
1. Checks for NVIDIA driver (>= 535.x for CUDA 12.x support).
2. Checks for Docker. If not installed, installs Docker and nvidia-container-toolkit.
3. Pulls the Tokenator worker image.
4. Creates a systemd service (or user-level service) for auto-start.
5. Runs initial setup (Coordinator URL, auth).
6. Starts the container.

**Docker image contents:**
- Base: `nvidia/cuda:12.4.1-runtime-ubuntu22.04` (~1.2 GB)
- Python 3.11 + PyTorch 2.x (CUDA 12.4) + auto-gptq + flash-attn
- Tokenator worker agent code
- Total image size: ~4-5 GB (one-time pull)

**Docker run command:**
```bash
docker run -d \
  --name tokenator-worker \
  --gpus all \
  --restart unless-stopped \
  -v ~/.tokenator:/data \
  -p 9473:9473 \
  --memory=16g \
  tokenator/worker:latest \
  --coordinator=https://coord.tokenator.deltaops.net \
  --auth-token=<token>
```

**Why Docker works well here:**
- The NVIDIA Container Toolkit maps the host's GPU driver into the container. The container only needs CUDA runtime libraries, which we bundle. This avoids CUDA version mismatch problems.
- Full VRAM access; no overhead. The GPU is passed through directly.
- Updates are `docker pull tokenator/worker:latest && docker restart tokenator-worker`.
- Model shards are stored in the mounted volume (`-v ~/.tokenator:/data`), persisting across container updates.

**Fallback: Native install script (for users who cannot or will not run Docker)**

```bash
curl -fsSL https://tokenator.deltaops.net/install-native.sh | bash
```

This creates a Python virtual environment, installs dependencies, and sets up a systemd user service. Riskier due to CUDA/PyTorch version coupling, but necessary for some users.

### Auto-Update Strategy

- Worker checks for updates on every Coordinator heartbeat (Coordinator includes `latest_version` in heartbeat response).
- If update available: download new Docker image in background, then restart during next PAUSED state (when no active requests).
- Never update during active inference serving.
- Rollback: keep previous image tag. If new version fails health check within 60s, revert.

---

## Summary of Recommendations

| Topic | Recommendation |
|---|---|
| **Inference Runtime** | Custom PyTorch layer-by-layer execution, borrowing architecture patterns from Parallax. Not vLLM (wrong distributed model). Not llama.cpp (wrong parallelism approach). |
| **Hidden State Format** | Raw FP16 bytes over gRPC. 16 KB/token (decode), 8-32 MB (prefill). LZ4 compression for prefill only. |
| **Shard Format** | Per-layer safetensors files (~500 MB each). SHA-256 verification. HTTP range requests for resume. Local LRU cache. |
| **VRAM Budget** | 10-12 layers per 8 GB GPU. ~0.5-2 GB for KV cache. Max 2-4 concurrent requests on minimum spec. Clarify 8 GB vs 12 GB minimum. |
| **Idle Detection** | NVML-based GPU monitoring (utilization + foreign process memory). Three tiers: ACTIVE/IDLE/DEEP_IDLE. Keep weights loaded when paused. |
| **Lifecycle** | Full state machine with persisted state. 10s heartbeat. Continue serving during Coordinator outage. 5-min startup target achievable with cached shards. |
| **NAT Traversal** | Coordinator-assisted direct TCP + TLS. UPnP for port mapping. Cloud relay fallback for symmetric NAT (~20-25% of users). |
| **Packaging** | Docker primary (nvidia-container-toolkit). Native Python fallback. Auto-update via Coordinator heartbeat. |

---

## Open Questions for Architect

1. **Model selection:** Is the target really Qwen 3.5 72B (which does not exist as a dense model) or Qwen 2.5 72B? Or should we target a different 72B-class model?
2. **Minimum GPU VRAM:** 8 GB (laptop 3060) or 12 GB (desktop 3060)? This is a 50% difference in KV cache budget.
3. **Embedding/LM head placement:** Who runs the embedding layer and LM head? Options: (a) first/last worker in pipeline, (b) Coordinator, (c) the requesting client. Petals puts it on the client. Parallax puts it on edge nodes.
4. **KV cache ownership:** When a pipeline serves a multi-turn conversation, each node holds KV cache for its layers. If a node goes offline, that KV cache is lost. Do we recompute from scratch (re-prefill)? Or checkpoint KV cache to a neighbor?
5. **Relay infrastructure:** Who operates the TURN-style relay nodes for NAT fallback? Cloud cost implications?
6. **Credit earning granularity:** 1 credit = 1 token served. Does each pipeline stage earn 1 credit, or is it split proportionally? A 6-node pipeline serving 1 token -- does each node earn 1 credit or 1/6 credit?

---

## References

- [Petals - Run LLMs at home, BitTorrent-style](https://petals.dev/)
- [Petals GitHub Repository](https://github.com/bigscience-workshop/petals)
- [Petals: Collaborative Inference and Fine-tuning of Large Models (ACL 2023)](https://aclanthology.org/2023.acl-demo.54/)
- [Parallax: Efficient Distributed LLM Inference on Heterogeneous Hardware (Gradient Network)](https://gradient.network/parallax.pdf)
- [Parallax Documentation](https://docs.gradient.network/the-open-intelligence-stack/parallax)
- [Parallax GitHub Repository](https://github.com/GradientHQ/parallax)
- [vLLM Parallelism and Scaling Documentation](https://docs.vllm.ai/en/stable/serving/parallelism_scaling/)
- [vLLM GPTQModel Integration](https://docs.vllm.ai/en/latest/features/quantization/gptqmodel/)
- [llama.cpp GitHub - Distributed Inference Discussion](https://github.com/ggml-org/llama.cpp/discussions/15796)
- [distributed-llama by b4rtaz](https://github.com/b4rtaz/distributed-llama)
- [Qwen2.5-72B-Instruct Config (HuggingFace)](https://huggingface.co/Qwen/Qwen2.5-72B-Instruct/blob/main/config.json)
- [Qwen 3.5 Architecture Overview](https://medium.com/data-science-in-your-pocket/qwen-3-5-explained-architecture-upgrades-over-qwen-3-benchmarks-and-real-world-use-cases-af38b01e9888)
- [NVIDIA Container Toolkit Installation Guide](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)
- [KV Cache Memory Calculation for LLMs](https://mbrenndoerfer.com/writing/kv-cache-memory-calculation-llm-inference-gpu)
- [GPU Memory Requirements for LLMs (Spheron)](https://www.spheron.network/blog/gpu-memory-requirements-llm/)
- [NAT Traversal: STUN and TURN for WebRTC](https://webrtc.link/en/articles/stun-turn-servers-webrtc-nat-traversal/)
- [Hivemind - Decentralized Deep Learning](https://github.com/learning-at-home/hivemind)
