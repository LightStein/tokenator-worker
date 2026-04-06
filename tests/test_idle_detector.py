"""Tests for idle detection."""

import asyncio
from unittest.mock import AsyncMock, patch

import pytest

from worker.config import WorkerConfig
from worker.idle_detector import GpuIdleState, IdleDetector


@pytest.fixture
def config():
    return WorkerConfig(
        mock_inference=True,
        idle_poll_interval_s=0.05,  # Fast polling for tests
        gpu_active_threshold=0.30,
        gpu_active_sustain_s=0.1,  # Short sustain for tests
        deep_idle_after_s=0.5,
    )


async def test_initial_state(config):
    detector = IdleDetector(config)
    assert detector.state == GpuIdleState.IDLE
    assert detector.is_available


async def test_transition_to_active(config):
    callback = AsyncMock()
    detector = IdleDetector(config, on_state_change=callback)

    with patch("worker.idle_detector.get_gpu_utilization", return_value=0.5), \
         patch("worker.idle_detector.get_non_self_gpu_memory_mb", return_value=0):

        await detector.start()
        await asyncio.sleep(0.3)  # Wait for sustained threshold
        await detector.stop()

    assert detector.state == GpuIdleState.ACTIVE
    assert not detector.is_available
    callback.assert_called()


async def test_transition_back_to_idle(config):
    callback = AsyncMock()
    detector = IdleDetector(config, on_state_change=callback)

    # Start as ACTIVE
    with patch("worker.idle_detector.get_gpu_utilization", return_value=0.5), \
         patch("worker.idle_detector.get_non_self_gpu_memory_mb", return_value=0):
        await detector.start()
        await asyncio.sleep(0.3)
        await detector.stop()

    assert detector.state == GpuIdleState.ACTIVE

    # Now go idle
    with patch("worker.idle_detector.get_gpu_utilization", return_value=0.0), \
         patch("worker.idle_detector.get_non_self_gpu_memory_mb", return_value=0):
        await detector.start()
        await asyncio.sleep(0.2)
        await detector.stop()

    assert detector.state == GpuIdleState.IDLE
    assert detector.is_available


async def test_foreign_memory_triggers_active(config):
    detector = IdleDetector(config)

    with patch("worker.idle_detector.get_gpu_utilization", return_value=0.0), \
         patch("worker.idle_detector.get_non_self_gpu_memory_mb", return_value=2000):  # 2 GB foreign

        await detector.start()
        await asyncio.sleep(0.3)
        await detector.stop()

    assert detector.state == GpuIdleState.ACTIVE
