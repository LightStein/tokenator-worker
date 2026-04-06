"""Tests for worker configuration."""

from pathlib import Path

from worker.config import WorkerConfig


def test_default_config():
    cfg = WorkerConfig()
    assert cfg.coordinator_url == "https://tokenator.deltaops.net"
    assert cfg.heartbeat_interval_s == 10.0
    assert cfg.max_vram_fraction == 0.90
    assert cfg.model_hidden_size == 8192
    assert cfg.model_num_layers == 80
    assert cfg.model_num_kv_heads == 8


def test_derived_properties():
    cfg = WorkerConfig()
    # KV cache: 2 * 8 * 128 * 2 = 4096 bytes per token per layer
    assert cfg.kv_cache_bytes_per_token_per_layer == 4096
    # Hidden state: 8192 * 2 = 16384 bytes per token
    assert cfg.hidden_state_bytes_per_token == 16384


def test_custom_data_dir(tmp_path: Path):
    cfg = WorkerConfig(data_dir=tmp_path)
    assert cfg.shards_dir == tmp_path / "shards"
    assert cfg.state_file == tmp_path / "state.json"
    assert cfg.logs_dir == tmp_path / "logs"


def test_ensure_dirs(tmp_path: Path):
    cfg = WorkerConfig(data_dir=tmp_path / "tokenator")
    cfg.ensure_dirs()
    assert cfg.data_dir.exists()
    assert cfg.shards_dir.exists()
    assert cfg.logs_dir.exists()
