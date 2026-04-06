"""GPU detection and information reporting.

Uses pynvml to detect GPU model, VRAM, CUDA version, driver version,
and compute capability. Falls back gracefully when no GPU is present
(development mode).
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import structlog

logger = structlog.get_logger(__name__)


@dataclass
class GpuDetails:
    """Detected GPU hardware details."""

    available: bool = False
    model: str = "Unknown"
    vram_total_mb: int = 0
    vram_free_mb: int = 0
    cuda_version: str = ""
    driver_version: str = ""
    compute_capability: int = 0  # e.g. 86 for SM 8.6
    device_index: int = 0
    our_pid: int = 0


def detect_gpu(device_index: int = 0) -> GpuDetails:
    """Detect GPU information using pynvml.

    Returns a GpuDetails with available=False if no NVIDIA GPU is found.
    """
    details = GpuDetails(device_index=device_index, our_pid=os.getpid())

    try:
        import pynvml

        pynvml.nvmlInit()
    except Exception:
        logger.warning("nvml_init_failed", exc_info=True)
        return details

    try:
        device_count = pynvml.nvmlDeviceGetCount()
        if device_count == 0 or device_index >= device_count:
            logger.warning("no_gpu_found", device_count=device_count, requested=device_index)
            return details

        handle = pynvml.nvmlDeviceGetHandleByIndex(device_index)

        # Model name
        details.model = pynvml.nvmlDeviceGetName(handle)
        if isinstance(details.model, bytes):
            details.model = details.model.decode("utf-8")

        # VRAM
        mem_info = pynvml.nvmlDeviceGetMemoryInfo(handle)
        details.vram_total_mb = mem_info.total // (1024 * 1024)
        details.vram_free_mb = mem_info.free // (1024 * 1024)

        # CUDA version (from driver)
        cuda_version_int = pynvml.nvmlSystemGetCudaDriverVersion_v2()
        major = cuda_version_int // 1000
        minor = (cuda_version_int % 1000) // 10
        details.cuda_version = f"{major}.{minor}"

        # Driver version
        driver = pynvml.nvmlSystemGetDriverVersion()
        if isinstance(driver, bytes):
            driver = driver.decode("utf-8")
        details.driver_version = driver

        # Compute capability
        major_cc, minor_cc = pynvml.nvmlDeviceGetCudaComputeCapability(handle)
        details.compute_capability = major_cc * 10 + minor_cc

        details.available = True

        logger.info(
            "gpu_detected",
            model=details.model,
            vram_mb=details.vram_total_mb,
            cuda=details.cuda_version,
            driver=details.driver_version,
            compute_capability=details.compute_capability,
        )

    except Exception:
        logger.warning("gpu_detection_failed", exc_info=True)
    finally:
        try:
            pynvml.nvmlShutdown()
        except Exception:
            pass

    return details


def get_vram_usage(device_index: int = 0) -> tuple[int, int]:
    """Return (used_mb, free_mb) for the given GPU.

    Returns (0, 0) if pynvml is unavailable.
    """
    try:
        import pynvml

        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(device_index)
        mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
        used = mem.used // (1024 * 1024)
        free = mem.free // (1024 * 1024)
        pynvml.nvmlShutdown()
        return used, free
    except Exception:
        return 0, 0


def get_gpu_utilization(device_index: int = 0) -> float:
    """Return GPU utilization as a fraction 0.0 - 1.0.

    Returns 0.0 if pynvml is unavailable.
    """
    try:
        import pynvml

        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(device_index)
        util = pynvml.nvmlDeviceGetUtilizationRates(handle)
        pynvml.nvmlShutdown()
        return util.gpu / 100.0
    except Exception:
        return 0.0


def get_non_self_gpu_memory_mb(device_index: int = 0) -> int:
    """Return GPU memory (MB) used by processes other than ours.

    Returns 0 if pynvml is unavailable.
    """
    our_pid = os.getpid()
    try:
        import pynvml

        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(device_index)
        processes = pynvml.nvmlDeviceGetComputeRunningProcesses(handle)
        foreign_bytes = sum(
            p.usedGpuMemory for p in processes if p.pid != our_pid and p.usedGpuMemory
        )
        pynvml.nvmlShutdown()
        return foreign_bytes // (1024 * 1024)
    except Exception:
        return 0
