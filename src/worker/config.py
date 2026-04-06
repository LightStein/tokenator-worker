"""Configuration settings for the Tokenator worker node.

Loads settings from environment variables, CLI args, and config files.
Uses pydantic-settings for validation and defaults.
"""

from __future__ import annotations

import os
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings


def _default_data_dir() -> Path:
    return Path.home() / ".tokenator"


class WorkerConfig(BaseSettings):
    """All configuration for the worker node."""

    model_config = {"env_prefix": "TOKENATOR_", "env_nested_delimiter": "__"}

    # ---- Coordinator connection ----
    coordinator_url: str = Field(
        default="https://tokenator.deltaops.net",
        description="gRPC endpoint for the Coordinator service.",
    )
    auth_token: str = Field(
        default="",
        description="Authentication token for Coordinator registration.",
    )

    # ---- Local storage ----
    data_dir: Path = Field(
        default_factory=_default_data_dir,
        description="Root directory for cached shards, state, and logs.",
    )

    # ---- Resource limits ----
    max_cache_gb: float = Field(
        default=80.0,
        description="Maximum disk space (GB) for cached shard files.",
    )
    max_vram_fraction: float = Field(
        default=0.90,
        description="Never allocate more than this fraction of total VRAM.",
    )
    max_concurrent_sessions: int = Field(
        default=4,
        description="Hard cap on concurrent inference sessions.",
    )

    # ---- Shard downloads ----
    max_concurrent_downloads: int = Field(
        default=4,
        description="Parallel shard download connections.",
    )
    download_chunk_size: int = Field(
        default=8 * 1024 * 1024,  # 8 MB
        description="Chunk size for streaming downloads.",
    )

    # ---- Heartbeat ----
    heartbeat_interval_s: float = Field(
        default=10.0,
        description="Seconds between heartbeat RPCs to Coordinator.",
    )
    heartbeat_retry_max_s: float = Field(
        default=60.0,
        description="Max backoff for heartbeat retries.",
    )

    # ---- Idle detection ----
    idle_poll_interval_s: float = Field(
        default=2.0,
        description="Seconds between GPU utilization polls.",
    )
    gpu_active_threshold: float = Field(
        default=0.30,
        description="GPU utilization fraction that triggers ACTIVE state.",
    )
    gpu_active_sustain_s: float = Field(
        default=10.0,
        description="Seconds GPU must exceed threshold to be considered ACTIVE.",
    )
    deep_idle_after_s: float = Field(
        default=1800.0,
        description="Seconds of idle before entering DEEP_IDLE.",
    )
    foreign_mem_threshold_mb: int = Field(
        default=1024,
        description="Non-Tokenator GPU memory (MB) that triggers ACTIVE.",
    )

    # ---- Networking ----
    grpc_listen_port: int = Field(
        default=9473,
        description="Port for the inference pipeline gRPC server.",
    )
    grpc_max_message_bytes: int = Field(
        default=64 * 1024 * 1024,  # 64 MB
        description="Max gRPC message size (for large prefill tensors).",
    )
    lz4_compress_threshold: int = Field(
        default=1024 * 1024,  # 1 MB
        description="Compress hidden states larger than this (bytes).",
    )

    # ---- Model constants (Qwen3-32B AWQ-Int4) ----
    model_hidden_size: int = Field(default=5120)
    model_num_layers: int = Field(default=64)
    model_num_attention_heads: int = Field(default=64)
    model_num_kv_heads: int = Field(default=8)
    model_head_dim: int = Field(default=128)
    model_intermediate_size: int = Field(default=25600)
    model_vocab_size: int = Field(default=151936)

    # ---- Dev/debug ----
    mock_inference: bool = Field(
        default=False,
        description="Use MockInferenceEngine (no GPU / model weights required).",
    )
    log_level: str = Field(default="INFO")
    gpu_index: int = Field(default=0, description="CUDA device index to use.")

    @property
    def shards_dir(self) -> Path:
        return self.data_dir / "shards"

    @property
    def state_file(self) -> Path:
        return self.data_dir / "state.json"

    @property
    def logs_dir(self) -> Path:
        return self.data_dir / "logs"

    def ensure_dirs(self) -> None:
        """Create all required directories."""
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.shards_dir.mkdir(parents=True, exist_ok=True)
        self.logs_dir.mkdir(parents=True, exist_ok=True)

    @property
    def kv_cache_bytes_per_token_per_layer(self) -> int:
        """KV cache memory per token per layer in bytes (FP16, GQA)."""
        # 2 (K+V) * num_kv_heads * head_dim * 2 (bytes for FP16)
        return 2 * self.model_num_kv_heads * self.model_head_dim * 2

    @property
    def hidden_state_bytes_per_token(self) -> int:
        """Hidden state size per token in bytes (FP16)."""
        return self.model_hidden_size * 2  # FP16 = 2 bytes per element
