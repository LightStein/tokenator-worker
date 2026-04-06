"""Tests for relay client."""

import asyncio

import pytest

from worker.config import WorkerConfig
from worker.relay_client import RelayConnection, RelayManager


def test_relay_connection_initial_state():
    conn = RelayConnection(
        relay_host="relay.example.com",
        relay_port=9474,
        relay_token="token123",
        session_id="sess-1",
        peer_node_id="peer-abc",
    )
    assert not conn.is_connected
    stats = conn.stats
    assert stats["connected"] is False
    assert stats["bytes_sent"] == 0
    assert stats["bytes_received"] == 0


def test_relay_manager_initial():
    config = WorkerConfig(mock_inference=True)
    mgr = RelayManager(config)
    assert mgr.active_peer_count() == 0
    assert mgr.get_connection("nonexistent") is None


async def test_relay_manager_close_all():
    config = WorkerConfig(mock_inference=True)
    mgr = RelayManager(config)
    await mgr.close_all()
    assert mgr.active_peer_count() == 0
