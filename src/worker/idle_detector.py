"""GPU idle detection for pause/resume logic.

Monitors GPU utilization and foreign process memory to determine
whether the host user is actively using the GPU. Three states:
ACTIVE (user using GPU), IDLE (available), DEEP_IDLE (long idle).
"""

from __future__ import annotations

import asyncio
import enum
import time

import structlog

from worker.config import WorkerConfig
from worker.gpu_info import get_gpu_utilization, get_non_self_gpu_memory_mb

logger = structlog.get_logger(__name__)


class GpuIdleState(enum.Enum):
    IDLE = "idle"
    ACTIVE = "active"
    DEEP_IDLE = "deep_idle"


class IdleDetector:
    """Monitors GPU utilization and determines idle state.

    Runs an async polling loop that checks GPU utilization and foreign
    memory usage. Transitions between IDLE, ACTIVE, and DEEP_IDLE states.
    Calls a callback on state changes so the agent can inform the Coordinator.
    """

    def __init__(
        self,
        config: WorkerConfig,
        on_state_change: asyncio.coroutines | None = None,
    ) -> None:
        self._config = config
        self._on_state_change = on_state_change
        self._state = GpuIdleState.IDLE
        self._active_since: float | None = None  # When GPU first exceeded threshold
        self._idle_since: float = time.monotonic()
        self._running = False
        self._task: asyncio.Task | None = None  # type: ignore[type-arg]

    @property
    def state(self) -> GpuIdleState:
        return self._state

    @property
    def is_available(self) -> bool:
        """Whether the worker should accept new inference work."""
        return self._state in (GpuIdleState.IDLE, GpuIdleState.DEEP_IDLE)

    async def start(self) -> None:
        """Start the idle detection polling loop."""
        self._running = True
        self._idle_since = time.monotonic()
        self._task = asyncio.create_task(self._poll_loop())
        logger.info("idle_detector_started", interval_s=self._config.idle_poll_interval_s)

    async def stop(self) -> None:
        """Stop the polling loop."""
        self._running = False
        if self._task and not self._task.done():
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
        logger.info("idle_detector_stopped")

    async def _poll_loop(self) -> None:
        """Main polling loop."""
        while self._running:
            try:
                await self._check_gpu_state()
            except Exception:
                logger.warning("idle_detector_poll_error", exc_info=True)
            await asyncio.sleep(self._config.idle_poll_interval_s)

    async def _check_gpu_state(self) -> None:
        """Check GPU utilization and determine state transition."""
        now = time.monotonic()

        # Run blocking GPU queries in executor to avoid blocking the event loop
        loop = asyncio.get_running_loop()
        gpu_util = await loop.run_in_executor(
            None, get_gpu_utilization, self._config.gpu_index
        )
        foreign_mem_mb = await loop.run_in_executor(
            None, get_non_self_gpu_memory_mb, self._config.gpu_index
        )

        is_user_active = (
            gpu_util > self._config.gpu_active_threshold
            or foreign_mem_mb > self._config.foreign_mem_threshold_mb
        )

        if is_user_active:
            if self._active_since is None:
                self._active_since = now

            # Sustained activity check
            elapsed = now - self._active_since
            if elapsed >= self._config.gpu_active_sustain_s:
                await self._transition_to(GpuIdleState.ACTIVE)
        else:
            self._active_since = None

            if self._state == GpuIdleState.ACTIVE:
                # User stopped; go to IDLE
                self._idle_since = now
                await self._transition_to(GpuIdleState.IDLE)
            elif self._state == GpuIdleState.IDLE:
                # Check for deep idle
                idle_duration = now - self._idle_since
                if idle_duration >= self._config.deep_idle_after_s:
                    await self._transition_to(GpuIdleState.DEEP_IDLE)
            # DEEP_IDLE stays DEEP_IDLE until user becomes active

    async def _transition_to(self, new_state: GpuIdleState) -> None:
        """Transition to a new state, calling the callback if changed."""
        if new_state == self._state:
            return
        old_state = self._state
        self._state = new_state
        logger.info("idle_state_changed", old=old_state.value, new=new_state.value)

        if self._on_state_change is not None:
            try:
                await self._on_state_change(old_state, new_state)
            except Exception:
                logger.warning("idle_state_callback_error", exc_info=True)
