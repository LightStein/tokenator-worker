# Tokenator - Worker Node Dev

## Your Role

You build the Worker Node — the agent that runs on participant machines, downloads model shards, serves assigned transformer layers, and earns credits for the user.

## Tech Stack
- Language: Python (primary), Rust for performance-critical paths (optional)
- ML Runtime: vLLM / llama.cpp / MLX (platform-dependent)
- Communication: gRPC (to Coordinator and peer Workers)
- Packaging: Docker container + native install script

## What You Build
1. **Node Agent** — main process that registers with Coordinator, maintains heartbeat, manages lifecycle
2. **Shard Manager** — downloads, verifies, and caches model layer weights from Model Registry
3. **Inference Engine** — loads assigned layers, processes hidden states, passes results to next node
4. **Idle Detector** — monitors host system utilization, pauses/resumes serving based on user activity
5. **Local Dashboard** — simple localhost web UI showing status, credits, uptime (Nice to Have)
6. **Auto-updater** — self-update mechanism (Should Have)

## Key Constraints
- Must run on consumer hardware: RTX 3060 (8GB VRAM) as minimum spec
- Must work behind NAT (Coordinator assists with hole-punching or relay)
- Must not interfere with user's normal computer usage
- Tensor data in transit must be encrypted (TLS)
- Must handle Coordinator going temporarily offline (cache last-known state, retry)
- Single-command install: user runs one command and is serving within minutes

## Dependencies
- Architect provides: communication protocol spec, shard format, hidden state format
- Coordinator team provides: registration API, heartbeat API, layer assignment protocol
- Model Registry: provides download URLs and checksums for model shards
