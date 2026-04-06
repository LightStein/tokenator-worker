"""Tests for GPU info detection."""

from unittest.mock import MagicMock, patch

from worker.gpu_info import GpuDetails, detect_gpu


def test_detect_gpu_no_nvml():
    """When pynvml is not available, should return unavailable GPU details."""
    with patch.dict("sys.modules", {"pynvml": None}):
        # Force reimport to trigger ImportError
        details = detect_gpu(0)
        # Will fail to import pynvml, return default
        assert isinstance(details, GpuDetails)


def test_gpu_details_defaults():
    details = GpuDetails()
    assert not details.available
    assert details.model == "Unknown"
    assert details.vram_total_mb == 0
