"""Generated-compatible protobuf message classes for coordinator.proto.

These are hand-written dataclass wrappers that mirror the proto definitions.
Replace with actual generated stubs by running: ./generate_proto.sh
"""

from __future__ import annotations

from dataclasses import dataclass, field


# ---- Enums ----

class NodeStatus:
    NODE_STATUS_UNSPECIFIED = 0
    NODE_STATUS_STARTING = 1
    NODE_STATUS_READY = 2
    NODE_STATUS_SERVING = 3
    NODE_STATUS_PAUSED = 4
    NODE_STATUS_DRAINING = 5


# ---- Messages ----

@dataclass
class GpuInfo:
    model: str = ""
    vram_mb: int = 0
    cuda_version: str = ""
    driver_version: str = ""
    compute_capability: int = 0


@dataclass
class NetworkInfo:
    upload_mbps: int = 0
    download_mbps: int = 0
    public_ip: str = ""
    grpc_port: int = 0
    upnp_available: bool = False


@dataclass
class RegisterRequest:
    auth_token: str = ""
    node_id: str = ""
    gpu: GpuInfo = field(default_factory=GpuInfo)
    os_info: str = ""
    hostname: str = ""
    agent_version: str = ""
    cached_shards: list[str] = field(default_factory=list)
    network: NetworkInfo = field(default_factory=NetworkInfo)


@dataclass
class LayerAssignment:
    model_id: str = ""
    layer_start: int = 0
    layer_end: int = 0
    includes_embedding: bool = False
    includes_lm_head: bool = False
    shard_base_url: str = ""
    manifest_url: str = ""


@dataclass
class RelayConfig:
    relay_host: str = ""
    relay_port: int = 0
    relay_token: str = ""


@dataclass
class RegisterResponse:
    node_id: str = ""
    assignment: LayerAssignment = field(default_factory=LayerAssignment)
    relay: RelayConfig = field(default_factory=RelayConfig)
    coordinator_version: str = ""


@dataclass
class PeerInfo:
    node_id: str = ""
    relay_host: str = ""
    relay_port: int = 0
    session_token: str = ""


@dataclass
class InferenceParams:
    input_ids: list[int] = field(default_factory=list)
    max_tokens: int = 0
    temperature: float = 0.0
    top_p: float = 0.0
    top_k: int = 0
    stop_sequence: str = ""


@dataclass
class StartInferenceCommand:
    session_id: str = ""
    model_id: str = ""
    position_in_pipeline: int = 0
    pipeline_depth: int = 0
    upstream: PeerInfo | None = None
    downstream: PeerInfo | None = None
    params: InferenceParams = field(default_factory=InferenceParams)


@dataclass
class ShutdownCommand:
    reason: str = ""


@dataclass
class Command:
    reassign: LayerAssignment | None = None
    start_inference: StartInferenceCommand | None = None
    shutdown: ShutdownCommand | None = None


@dataclass
class HeartbeatRequest:
    node_id: str = ""
    status: int = 0
    gpu_utilization: float = 0.0
    vram_free_mb: int = 0
    active_sessions: int = 0
    max_sessions: int = 0
    kv_cache_utilization: float = 0.0
    tokens_served_since_last: int = 0


@dataclass
class HeartbeatResponse:
    ack: bool = False
    latest_agent_version: str = ""
    commands: list[Command] = field(default_factory=list)


@dataclass
class DeregisterRequest:
    node_id: str = ""
    reason: str = ""


@dataclass
class DeregisterResponse:
    ack: bool = False
    final_credit_balance: int = 0


@dataclass
class SessionCompleteRequest:
    node_id: str = ""
    session_id: str = ""
    tokens_processed: int = 0
    avg_latency_ms: float = 0.0


@dataclass
class SessionCompleteResponse:
    credits_earned: int = 0


@dataclass
class PipelineErrorRequest:
    node_id: str = ""
    session_id: str = ""
    error_type: str = ""
    failed_peer_id: str = ""
    details: str = ""


@dataclass
class PipelineErrorResponse:
    action: str = ""
    new_peer: PeerInfo | None = None
