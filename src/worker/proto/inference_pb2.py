"""Generated-compatible protobuf message classes for inference.proto.

These are hand-written dataclass wrappers that mirror the proto definitions.
Replace with actual generated stubs by running: ./generate_proto.sh
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class TensorMeta:
    shape: list[int] = field(default_factory=list)
    dtype: str = "float16"
    seq_lens: list[int] = field(default_factory=list)


@dataclass
class HiddenStateChunk:
    session_id: str = ""
    step: int = 0
    chunk_index: int = 0
    total_chunks: int = 1
    tensor_data: bytes = b""
    meta: TensorMeta | None = None
    compressed: bool = False


@dataclass
class PeerInfo:
    node_id: str = ""
    relay_host: str = ""
    relay_port: int = 0
    session_token: str = ""


@dataclass
class PipelineReady:
    session_id: str = ""


@dataclass
class PipelineReroute:
    session_id: str = ""
    new_downstream: PeerInfo | None = None


@dataclass
class PipelineAbort:
    session_id: str = ""
    reason: str = ""


@dataclass
class PipelineControl:
    ready: PipelineReady | None = None
    reroute: PipelineReroute | None = None
    abort: PipelineAbort | None = None


@dataclass
class GeneratedToken:
    session_id: str = ""
    step: int = 0
    token_id: int = 0
    token_text: str = ""
    token_logprob: float = 0.0
    is_eos: bool = False
    is_stop: bool = False


@dataclass
class TokenAck:
    session_id: str = ""
    continue_generating: bool = True
