"""Tests for state persistence."""

import json
from pathlib import Path

from worker.state import CachedShard, PersistedState, StateManager


def test_default_state():
    s = PersistedState()
    assert s.node_id == ""
    assert s.layer_start == -1
    assert not s.has_assignment()
    assert s.assigned_layer_range() == []


def test_assignment():
    s = PersistedState(layer_start=10, layer_end=23)
    assert s.has_assignment()
    assert s.assigned_layer_range() == list(range(10, 24))


def test_save_and_load(tmp_path: Path):
    state_file = tmp_path / "state.json"
    mgr = StateManager(state_file)

    mgr.state.node_id = "test-node-123"
    mgr.state.auth_token = "tok_abc"
    mgr.update_assignment("qwen2.5-72b", 5, 18, False, False)
    mgr.add_cached_shard("layer_05.safetensors", "sha256abc", 500_000_000)

    # Verify file was written
    assert state_file.exists()

    # Load into a new manager
    mgr2 = StateManager(state_file)
    loaded = mgr2.load()

    assert loaded.node_id == "test-node-123"
    assert loaded.auth_token == "tok_abc"
    assert loaded.layer_start == 5
    assert loaded.layer_end == 18
    assert len(loaded.cached_shards) == 1
    assert loaded.cached_shards[0].filename == "layer_05.safetensors"


def test_corrupt_state_file(tmp_path: Path):
    state_file = tmp_path / "state.json"
    state_file.write_text("not valid json!!!", encoding="utf-8")

    mgr = StateManager(state_file)
    loaded = mgr.load()

    # Should return default state on corruption
    assert loaded.node_id == ""
    assert loaded.layer_start == -1


def test_remove_cached_shard(tmp_path: Path):
    state_file = tmp_path / "state.json"
    mgr = StateManager(state_file)

    mgr.add_cached_shard("layer_00.safetensors", "abc", 100)
    mgr.add_cached_shard("layer_01.safetensors", "def", 200)
    assert len(mgr.state.cached_shards) == 2

    mgr.remove_cached_shard("layer_00.safetensors")
    assert len(mgr.state.cached_shards) == 1
    assert mgr.state.cached_shards[0].filename == "layer_01.safetensors"


def test_add_credits(tmp_path: Path):
    state_file = tmp_path / "state.json"
    mgr = StateManager(state_file)

    mgr.add_credits(10)
    mgr.add_credits(5)
    assert mgr.state.total_credits_earned == 15
