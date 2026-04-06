"""Main agent: registration, heartbeat loop, command handling.

Implements the full worker lifecycle state machine:
STARTING -> REGISTERING -> DOWNLOADING_SHARDS -> LOADING_MODEL -> READY <-> PAUSED
                                                                   |
                                                                 SERVING
                                                                   |
                                                             SHUTTING_DOWN -> STOPPED
"""

from __future__ import annotations

import asyncio
import enum
import platform
import signal
import time
import uuid

import structlog

from worker import __version__
from worker.config import WorkerConfig
from worker.gpu_info import GpuDetails, detect_gpu, get_vram_usage
from worker.idle_detector import GpuIdleState, IdleDetector
from worker.inference_engine import InferenceEngine, create_inference_engine
from worker.pipeline_handler import PipelineHandler
from worker.proto import coordinator_pb2, inference_pb2
from worker.relay_client import RelayManager
from worker.shard_manager import ShardManager
from worker.state import StateManager

logger = structlog.get_logger(__name__)


class AgentState(enum.Enum):
    STARTING = "starting"
    REGISTERING = "registering"
    DOWNLOADING_SHARDS = "downloading_shards"
    LOADING_MODEL = "loading_model"
    READY = "ready"
    SERVING = "serving"
    PAUSED = "paused"
    SHUTTING_DOWN = "shutting_down"
    STOPPED = "stopped"


class CoordinatorClient:
    """gRPC client stub for communicating with the Coordinator.

    In production, this wraps grpcio calls. For Phase 1 dev without
    a running Coordinator, it can operate in mock mode.
    """

    def __init__(self, config: WorkerConfig, mock: bool = False) -> None:
        self._config = config
        self._mock = mock
        self._channel = None

    async def connect(self) -> None:
        """Establish gRPC channel to Coordinator."""
        if self._mock:
            logger.info("coordinator_client_mock_mode")
            return

        try:
            import grpc
            import grpc.aio

            # Determine if we should use TLS
            if self._config.coordinator_url.startswith("https://"):
                target = self._config.coordinator_url.replace("https://", "")
                credentials = grpc.ssl_channel_credentials()
                self._channel = grpc.aio.secure_channel(
                    target,
                    credentials,
                    options=[
                        ("grpc.max_receive_message_length", self._config.grpc_max_message_bytes),
                        ("grpc.max_send_message_length", self._config.grpc_max_message_bytes),
                    ],
                )
            else:
                target = self._config.coordinator_url.replace("http://", "")
                self._channel = grpc.aio.insecure_channel(
                    target,
                    options=[
                        ("grpc.max_receive_message_length", self._config.grpc_max_message_bytes),
                        ("grpc.max_send_message_length", self._config.grpc_max_message_bytes),
                    ],
                )
            logger.info("coordinator_channel_created", target=target)
        except Exception:
            logger.error("coordinator_connect_failed", exc_info=True)
            raise

    async def register(
        self,
        request: coordinator_pb2.RegisterRequest,
    ) -> coordinator_pb2.RegisterResponse:
        """Register this worker with the Coordinator."""
        if self._mock:
            # Return a mock registration response
            return coordinator_pb2.RegisterResponse(
                node_id=request.node_id or str(uuid.uuid4()),
                assignment=coordinator_pb2.LayerAssignment(
                    model_id="qwen2.5-72b-gptq-int4",
                    layer_start=0,
                    layer_end=13,
                    includes_embedding=True,
                    includes_lm_head=False,
                    shard_base_url="https://registry.tokenator.deltaops.net/shards/qwen2.5-72b-gptq-int4",
                    manifest_url="https://registry.tokenator.deltaops.net/manifests/qwen2.5-72b-gptq-int4.json",
                ),
                relay=coordinator_pb2.RelayConfig(
                    relay_host="relay1.tokenator.deltaops.net",
                    relay_port=9474,
                    relay_token="mock-relay-token",
                ),
                coordinator_version="0.1.0",
            )

        # Real gRPC call
        # In production, this would use the generated stub:
        # stub = coordinator_pb2_grpc.CoordinatorServiceStub(self._channel)
        # return await stub.Register(request)
        raise NotImplementedError("Real gRPC registration requires generated stubs")

    async def heartbeat(
        self,
        request: coordinator_pb2.HeartbeatRequest,
    ) -> coordinator_pb2.HeartbeatResponse:
        """Send heartbeat to Coordinator and receive commands."""
        if self._mock:
            return coordinator_pb2.HeartbeatResponse(
                ack=True,
                latest_agent_version=__version__,
                commands=[],
            )

        raise NotImplementedError("Real gRPC heartbeat requires generated stubs")

    async def deregister(
        self,
        request: coordinator_pb2.DeregisterRequest,
    ) -> coordinator_pb2.DeregisterResponse:
        """Notify Coordinator of graceful shutdown."""
        if self._mock:
            return coordinator_pb2.DeregisterResponse(
                ack=True,
                final_credit_balance=0,
            )

        raise NotImplementedError("Real gRPC deregister requires generated stubs")

    async def report_session_complete(
        self,
        request: coordinator_pb2.SessionCompleteRequest,
    ) -> coordinator_pb2.SessionCompleteResponse:
        """Report completed inference session."""
        if self._mock:
            return coordinator_pb2.SessionCompleteResponse(credits_earned=1)

        raise NotImplementedError("Real gRPC report_session_complete requires generated stubs")

    async def report_pipeline_error(
        self,
        request: coordinator_pb2.PipelineErrorRequest,
    ) -> coordinator_pb2.PipelineErrorResponse:
        """Report a pipeline error."""
        if self._mock:
            return coordinator_pb2.PipelineErrorResponse(action="abort")

        raise NotImplementedError("Real gRPC report_pipeline_error requires generated stubs")

    async def close(self) -> None:
        """Close the gRPC channel."""
        if self._channel is not None:
            await self._channel.close()
            self._channel = None


class WorkerAgent:
    """Main agent orchestrating the full worker lifecycle.

    Manages GPU detection, Coordinator registration, shard downloads,
    model loading, heartbeat loop, idle detection, and inference serving.
    """

    def __init__(self, config: WorkerConfig) -> None:
        self._config = config
        self._state = AgentState.STARTING
        self._state_mgr = StateManager(config.state_file)
        self._gpu: GpuDetails | None = None
        self._coordinator = CoordinatorClient(config, mock=config.mock_inference)
        self._shard_mgr = ShardManager(config, self._state_mgr)
        self._engine: InferenceEngine = create_inference_engine(config)
        self._relay_mgr = RelayManager(config)
        self._pipeline: PipelineHandler = PipelineHandler(config, self._engine, self._relay_mgr)
        self._idle_detector = IdleDetector(config, on_state_change=self._on_idle_state_change)

        self._heartbeat_task: asyncio.Task | None = None  # type: ignore[type-arg]
        self._running = False
        self._shutdown_event = asyncio.Event()
        self._tokens_since_last_heartbeat = 0

        # Wire up pipeline callbacks
        self._pipeline.set_token_callback(self._on_token_generated)
        self._pipeline.set_session_complete_callback(self._on_session_complete)

    @property
    def state(self) -> AgentState:
        return self._state

    @property
    def node_id(self) -> str:
        return self._state_mgr.state.node_id

    async def run(self) -> None:
        """Main entry point. Runs the full agent lifecycle."""
        self._running = True
        self._config.ensure_dirs()

        # Register signal handlers
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGINT, signal.SIGTERM):
            loop.add_signal_handler(sig, lambda s=sig: asyncio.create_task(self._signal_handler(s)))

        try:
            await self._startup()
            # Wait for shutdown
            await self._shutdown_event.wait()
        except Exception:
            logger.error("agent_fatal_error", exc_info=True)
        finally:
            await self._shutdown()

    async def _startup(self) -> None:
        """Execute the startup sequence."""
        logger.info("agent_starting", version=__version__)
        self._set_state(AgentState.STARTING)

        # Load persisted state
        self._state_mgr.load()

        # Detect GPU
        self._gpu = detect_gpu(self._config.gpu_index)
        if not self._gpu.available and not self._config.mock_inference:
            logger.error("no_gpu_detected_and_not_mock_mode")
            raise RuntimeError(
                "No NVIDIA GPU detected. Use --mock-inference for development without a GPU."
            )

        # Register with Coordinator
        await self._register()

        # Download shards
        await self._download_shards()

        # Load model
        await self._load_model()

        # Start subsystems
        await self._pipeline.start()
        await self._idle_detector.start()

        # Start heartbeat loop
        self._heartbeat_task = asyncio.create_task(self._heartbeat_loop())

        self._set_state(AgentState.READY)
        logger.info(
            "agent_ready",
            node_id=self.node_id,
            layers=f"{self._state_mgr.state.layer_start}-{self._state_mgr.state.layer_end}",
        )

    async def _register(self) -> None:
        """Register with the Coordinator."""
        self._set_state(AgentState.REGISTERING)

        await self._coordinator.connect()

        # Build GPU info for registration
        gpu_info = coordinator_pb2.GpuInfo(
            model=self._gpu.model if self._gpu else "Unknown",
            vram_mb=self._gpu.vram_total_mb if self._gpu else 0,
            cuda_version=self._gpu.cuda_version if self._gpu else "",
            driver_version=self._gpu.driver_version if self._gpu else "",
            compute_capability=self._gpu.compute_capability if self._gpu else 0,
        )

        # Report cached shards
        persisted = self._state_mgr.state
        cached = persisted.cached_shard_filenames()

        # Build registration request
        request = coordinator_pb2.RegisterRequest(
            auth_token=self._config.auth_token,
            node_id=persisted.node_id,
            gpu=gpu_info,
            os_info=f"{platform.system()} {platform.release()}",
            hostname=platform.node(),
            agent_version=__version__,
            cached_shards=cached,
            network=coordinator_pb2.NetworkInfo(
                grpc_port=self._config.grpc_listen_port,
            ),
        )

        # Retry with exponential backoff
        backoff = 1.0
        max_retries = 10
        for attempt in range(max_retries):
            try:
                response = await self._coordinator.register(request)
                break
            except Exception:
                if attempt == max_retries - 1:
                    raise
                logger.warning(
                    "registration_retry",
                    attempt=attempt + 1,
                    backoff_s=backoff,
                    exc_info=True,
                )
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2, self._config.heartbeat_retry_max_s)

        # Process response
        self._state_mgr.update_node_id(response.node_id)
        assignment = response.assignment
        self._state_mgr.update_assignment(
            model_id=assignment.model_id,
            layer_start=assignment.layer_start,
            layer_end=assignment.layer_end,
            includes_embedding=assignment.includes_embedding,
            includes_lm_head=assignment.includes_lm_head,
        )

        logger.info(
            "registered",
            node_id=response.node_id,
            model_id=assignment.model_id,
            layers=f"{assignment.layer_start}-{assignment.layer_end}",
            embedding=assignment.includes_embedding,
            lm_head=assignment.includes_lm_head,
        )

    async def _download_shards(self) -> None:
        """Download any missing model shards."""
        self._set_state(AgentState.DOWNLOADING_SHARDS)

        persisted = self._state_mgr.state
        assignment = coordinator_pb2.LayerAssignment(
            model_id=persisted.model_id,
            layer_start=persisted.layer_start,
            layer_end=persisted.layer_end,
            includes_embedding=persisted.includes_embedding,
            includes_lm_head=persisted.includes_lm_head,
        )

        # Build manifest from assignment (for dev; production would fetch real manifest)
        self._shard_mgr.set_manifest_from_assignment(
            shard_base_url=f"https://registry.tokenator.deltaops.net/shards/{persisted.model_id}",
            layer_start=assignment.layer_start,
            layer_end=assignment.layer_end,
            includes_embedding=assignment.includes_embedding,
            includes_lm_head=assignment.includes_lm_head,
        )

        required = self._shard_mgr.required_files(
            assignment.layer_start,
            assignment.layer_end,
            assignment.includes_embedding,
            assignment.includes_lm_head,
        )

        missing = self._shard_mgr.missing_shards(persisted.model_id, required)

        if missing:
            logger.info("shards_to_download", count=len(missing), total=len(required))
            try:
                await self._shard_mgr.download_shards(
                    persisted.model_id,
                    missing,
                    on_progress=self._on_download_progress,
                )
            except Exception:
                logger.error("shard_download_failed", exc_info=True)
                # In mock mode, create empty placeholder files
                if self._config.mock_inference:
                    logger.info("creating_mock_shard_placeholders")
                    for filename in missing:
                        path = self._shard_mgr.shard_dir(persisted.model_id) / filename
                        path.touch()
                        self._state_mgr.add_cached_shard(filename, "", 0)
                else:
                    raise
        else:
            logger.info("all_shards_cached", count=len(required))

    async def _load_model(self) -> None:
        """Load model layers into GPU VRAM."""
        self._set_state(AgentState.LOADING_MODEL)

        persisted = self._state_mgr.state

        # Build shard path mapping
        shard_paths = {}
        required = self._shard_mgr.required_files(
            persisted.layer_start,
            persisted.layer_end,
            persisted.includes_embedding,
            persisted.includes_lm_head,
        )
        for filename in required:
            shard_paths[filename] = self._shard_mgr.get_shard_path(
                persisted.model_id, filename
            )

        await self._engine.load_layers(
            model_id=persisted.model_id,
            layer_start=persisted.layer_start,
            layer_end=persisted.layer_end,
            includes_embedding=persisted.includes_embedding,
            includes_lm_head=persisted.includes_lm_head,
            shard_paths=shard_paths,
        )

        logger.info(
            "model_loaded",
            vram_used_mb=self._engine.vram_used_mb(),
            vram_free_mb=self._engine.vram_free_mb(),
            max_sessions=self._engine.max_sessions(),
        )

    async def _heartbeat_loop(self) -> None:
        """Send periodic heartbeats to Coordinator and process commands."""
        backoff = self._config.heartbeat_interval_s
        consecutive_failures = 0

        while self._running:
            try:
                await asyncio.sleep(backoff)

                if not self._running:
                    break

                # Map agent state to proto NodeStatus
                status_map = {
                    AgentState.STARTING: coordinator_pb2.NodeStatus.NODE_STATUS_STARTING,
                    AgentState.REGISTERING: coordinator_pb2.NodeStatus.NODE_STATUS_STARTING,
                    AgentState.DOWNLOADING_SHARDS: coordinator_pb2.NodeStatus.NODE_STATUS_STARTING,
                    AgentState.LOADING_MODEL: coordinator_pb2.NodeStatus.NODE_STATUS_STARTING,
                    AgentState.READY: coordinator_pb2.NodeStatus.NODE_STATUS_READY,
                    AgentState.SERVING: coordinator_pb2.NodeStatus.NODE_STATUS_SERVING,
                    AgentState.PAUSED: coordinator_pb2.NodeStatus.NODE_STATUS_PAUSED,
                    AgentState.SHUTTING_DOWN: coordinator_pb2.NodeStatus.NODE_STATUS_DRAINING,
                }

                _, vram_free = get_vram_usage(self._config.gpu_index) if not self._config.mock_inference else (0, 0)

                request = coordinator_pb2.HeartbeatRequest(
                    node_id=self.node_id,
                    status=status_map.get(self._state, coordinator_pb2.NodeStatus.NODE_STATUS_UNSPECIFIED),
                    gpu_utilization=0.0,  # TODO: get from idle detector
                    vram_free_mb=self._engine.vram_free_mb(),
                    active_sessions=self._pipeline.active_session_count,
                    max_sessions=self._engine.max_sessions(),
                    kv_cache_utilization=self._engine.kv_cache_utilization(),
                    tokens_served_since_last=self._tokens_since_last_heartbeat,
                )
                self._tokens_since_last_heartbeat = 0

                response = await self._coordinator.heartbeat(request)

                if response.ack:
                    self._state_mgr.update_heartbeat()
                    consecutive_failures = 0
                    backoff = self._config.heartbeat_interval_s

                # Process commands
                for cmd in response.commands:
                    await self._handle_command(cmd)

            except asyncio.CancelledError:
                break
            except Exception:
                consecutive_failures += 1
                backoff = min(
                    self._config.heartbeat_interval_s * (2 ** consecutive_failures),
                    self._config.heartbeat_retry_max_s,
                )
                logger.warning(
                    "heartbeat_failed",
                    consecutive_failures=consecutive_failures,
                    next_retry_s=backoff,
                    exc_info=True,
                )

                # Extended outage warning
                if consecutive_failures >= 30:  # ~5 minutes at base interval
                    logger.warning(
                        "coordinator_extended_outage",
                        failures=consecutive_failures,
                    )

    async def _handle_command(self, cmd: coordinator_pb2.Command) -> None:
        """Handle a command from the Coordinator."""
        if cmd.start_inference is not None:
            logger.info("cmd_start_inference", session_id=cmd.start_inference.session_id)
            self._set_state(AgentState.SERVING)
            await self._pipeline.start_session(cmd.start_inference)

        elif cmd.reassign is not None:
            logger.info(
                "cmd_reassign",
                new_layers=f"{cmd.reassign.layer_start}-{cmd.reassign.layer_end}",
            )
            await self._handle_reassignment(cmd.reassign)

        elif cmd.shutdown is not None:
            logger.info("cmd_shutdown", reason=cmd.shutdown.reason)
            self._shutdown_event.set()

    async def _handle_reassignment(self, assignment: coordinator_pb2.LayerAssignment) -> None:
        """Handle a layer reassignment from the Coordinator."""
        # Update persisted state
        self._state_mgr.update_assignment(
            model_id=assignment.model_id,
            layer_start=assignment.layer_start,
            layer_end=assignment.layer_end,
            includes_embedding=assignment.includes_embedding,
            includes_lm_head=assignment.includes_lm_head,
        )

        # Unload current model
        await self._engine.unload()

        # Download new shards if needed
        await self._download_shards()

        # Load new layers
        await self._load_model()

        self._set_state(AgentState.READY)
        logger.info(
            "reassignment_complete",
            layers=f"{assignment.layer_start}-{assignment.layer_end}",
        )

    async def _on_idle_state_change(
        self, old_state: GpuIdleState, new_state: GpuIdleState
    ) -> None:
        """Called by IdleDetector when GPU idle state changes."""
        if new_state == GpuIdleState.ACTIVE:
            if self._state in (AgentState.READY, AgentState.SERVING):
                self._set_state(AgentState.PAUSED)
                logger.info("paused_user_active")
        elif new_state in (GpuIdleState.IDLE, GpuIdleState.DEEP_IDLE):
            if self._state == AgentState.PAUSED:
                # Resume if we were paused
                if self._pipeline.active_session_count > 0:
                    self._set_state(AgentState.SERVING)
                else:
                    self._set_state(AgentState.READY)
                logger.info("resumed_user_idle")

    async def _on_token_generated(self, token: inference_pb2.GeneratedToken) -> None:
        """Called by PipelineHandler when tail node generates a token."""
        self._tokens_since_last_heartbeat += 1
        logger.debug(
            "token_generated",
            session_id=token.session_id,
            token_id=token.token_id,
            text=token.token_text,
        )

    async def _on_session_complete(
        self, session_id: str, tokens_processed: int, avg_latency_ms: float
    ) -> None:
        """Called by PipelineHandler when a session finishes."""
        # Report to Coordinator
        try:
            response = await self._coordinator.report_session_complete(
                coordinator_pb2.SessionCompleteRequest(
                    node_id=self.node_id,
                    session_id=session_id,
                    tokens_processed=tokens_processed,
                    avg_latency_ms=avg_latency_ms,
                )
            )
            self._state_mgr.add_credits(response.credits_earned)
            logger.info(
                "session_reported",
                session_id=session_id,
                tokens=tokens_processed,
                credits=response.credits_earned,
            )
        except Exception:
            logger.warning("session_report_failed", session_id=session_id, exc_info=True)

        # Update agent state
        if self._pipeline.active_session_count == 0:
            if self._idle_detector.is_available:
                self._set_state(AgentState.READY)
            else:
                self._set_state(AgentState.PAUSED)

    async def _on_download_progress(
        self, filename: str, downloaded: int, total: int
    ) -> None:
        """Download progress callback."""
        pct = (downloaded / total * 100) if total > 0 else 0
        logger.info(
            "download_progress",
            filename=filename,
            progress=f"{pct:.1f}%",
            downloaded_mb=downloaded // (1024 * 1024),
            total_mb=total // (1024 * 1024),
        )

    async def _signal_handler(self, sig: signal.Signals) -> None:
        """Handle OS signals for graceful shutdown."""
        logger.info("signal_received", signal=sig.name)
        self._shutdown_event.set()

    async def _shutdown(self) -> None:
        """Graceful shutdown sequence."""
        self._set_state(AgentState.SHUTTING_DOWN)
        self._running = False
        logger.info("agent_shutting_down")

        # Stop heartbeat
        if self._heartbeat_task and not self._heartbeat_task.done():
            self._heartbeat_task.cancel()
            try:
                await self._heartbeat_task
            except asyncio.CancelledError:
                pass

        # Stop idle detector
        await self._idle_detector.stop()

        # Stop pipeline (drain in-flight requests)
        await self._pipeline.stop()

        # Close relay connections
        await self._relay_mgr.close_all()

        # Notify Coordinator
        try:
            await self._coordinator.deregister(
                coordinator_pb2.DeregisterRequest(
                    node_id=self.node_id,
                    reason="shutdown",
                )
            )
        except Exception:
            logger.warning("deregister_failed", exc_info=True)

        # Close coordinator connection
        await self._coordinator.close()

        # Unload model
        await self._engine.unload()

        # Save final state
        self._state_mgr.save()

        self._set_state(AgentState.STOPPED)
        logger.info(
            "agent_stopped",
            credits_earned=self._state_mgr.state.total_credits_earned,
        )

    def _set_state(self, new_state: AgentState) -> None:
        """Transition to a new agent state."""
        old = self._state
        self._state = new_state
        if old != new_state:
            logger.info("agent_state_changed", old=old.value, new=new_state.value)
