"""Tests for shard management."""

import asyncio
from pathlib import Path

import pytest

from worker.config import WorkerConfig
from worker.shard_manager import ShardManager
from worker.state import StateManager


@pytest.fixture
def tmp_config(tmp_path):
    return WorkerConfig(data_dir=tmp_path, mock_inference=True)


@pytest.fixture
def state_mgr(tmp_config):
    mgr = StateManager(tmp_config.state_file)
    return mgr


@pytest.fixture
def shard_mgr(tmp_config, state_mgr):
    return ShardManager(tmp_config, state_mgr)


def test_layer_filename(shard_mgr):
    assert shard_mgr.layer_filename(0) == "layer_00.safetensors"
    assert shard_mgr.layer_filename(79) == "layer_79.safetensors"
    assert shard_mgr.layer_filename(5) == "layer_05.safetensors"


def test_required_files(shard_mgr):
    files = shard_mgr.required_files(
        layer_start=0, layer_end=2, includes_embedding=True, includes_lm_head=False
    )
    assert files == [
        "embed.safetensors",
        "layer_00.safetensors",
        "layer_01.safetensors",
        "layer_02.safetensors",
    ]


def test_required_files_tail(shard_mgr):
    files = shard_mgr.required_files(
        layer_start=78, layer_end=79, includes_embedding=False, includes_lm_head=True
    )
    assert files == [
        "layer_78.safetensors",
        "layer_79.safetensors",
        "lm_head.safetensors",
    ]


def test_missing_shards_all_missing(shard_mgr, tmp_config):
    shard_mgr.set_manifest_from_assignment(
        "https://example.com/shards",
        layer_start=0, layer_end=2,
        includes_embedding=True, includes_lm_head=False,
    )
    required = ["embed.safetensors", "layer_00.safetensors", "layer_01.safetensors", "layer_02.safetensors"]
    missing = shard_mgr.missing_shards("test-model", required)
    assert set(missing) == set(required)


def test_missing_shards_some_cached(shard_mgr, tmp_config):
    model_id = "test-model"
    shard_dir = shard_mgr.shard_dir(model_id)

    # Create a fake cached shard
    (shard_dir / "layer_00.safetensors").write_bytes(b"fake")

    shard_mgr.set_manifest_from_assignment(
        "https://example.com/shards",
        layer_start=0, layer_end=1,
        includes_embedding=False, includes_lm_head=False,
    )
    required = ["layer_00.safetensors", "layer_01.safetensors"]
    missing = shard_mgr.missing_shards(model_id, required)
    # layer_00 exists (no checksum to verify), layer_01 is missing
    assert missing == ["layer_01.safetensors"]


def test_shard_dir_creation(shard_mgr, tmp_config):
    d = shard_mgr.shard_dir("my-model")
    assert d.exists()
    assert d.is_dir()
    assert d.name == "my-model"
