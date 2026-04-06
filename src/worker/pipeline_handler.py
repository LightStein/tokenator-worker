"""Pipeline handler for inference hidden state passing between workers.

Implements the InferencePipeline gRPC service for receiving hidden states
from upstream workers and sending them downstream. Handles chunking,
LZ4 compression, and session management.

Roles:
- Head node: receives tokenized input, runs embedding + first layers, sends downstream
- Middle node: receives hidden states from upstream, runs layers, sends downstream
- Tail node: receives hidden states, runs last layers + LM head, samples tokens,
             streams tokens back to the Coordinator
"""

from __future__ import annotations

import asyncio
import struct
import time
from dataclasses import dataclass, field

import lz4.frame
import structlog
import torch

from worker.config import WorkerConfig
from worker.inference_engine import InferenceEngine, InferenceResult
from worker.proto import coordinator_pb2, inference_pb2
from worker.relay_client import RelayConnection, RelayManager

logger = structlog.get_logger(__name__)

# Maximum size of a single chunk for hidden state transfer
CHUNK_SIZE = 1024 * 1024  # 1 MB


@dataclass
class ActiveSession:
    """Tracks an active inference session at this pipeline stage."""

    session_id: str
    model_id: str
    position_in_pipeline: int
    pipeline_depth: int
    is_head: bool
    is_tail: bool
    upstream_node_id: str | None = None
    downstream_node_id: str | None = None
    params: coordinator_pb2.InferenceParams = field(default_factory=coordinator_pb2.InferenceParams)
    step: int = 0
    tokens_processed: int = 0
    total_latency_ms: float = 0.0
    started_at: float = field(default_factory=time.time)
    cancelled: bool = False


class PipelineHandler:
    """Manages inference pipeline communication and execution.

    Handles both the gRPC-like messaging (via relay connections in Phase 1)
    and the inference execution flow for each session.
    """

    def __init__(
        self,
        config: WorkerConfig,
        engine: InferenceEngine,
        relay_mgr: RelayManager,
    ) -> None:
        self._config = config
        self._engine = engine
        self._relay_mgr = relay_mgr
        self._sessions: dict[str, ActiveSession] = {}
        self._running = False
        self._tasks: dict[str, asyncio.Task] = {}  # type: ignore[type-arg]

        # Callback for streaming generated tokens (tail node only)
        self._on_token_generated: asyncio.coroutines | None = None
        # Callback for session completion
        self._on_session_complete: asyncio.coroutines | None = None

    def set_token_callback(self, callback) -> None:  # type: ignore[no-untyped-def]
        """Set callback for when tail node generates a token."""
        self._on_token_generated = callback

    def set_session_complete_callback(self, callback) -> None:  # type: ignore[no-untyped-def]
        """Set callback for when a session finishes at this node."""
        self._on_session_complete = callback

    @property
    def active_session_count(self) -> int:
        return len(self._sessions)

    @property
    def active_sessions(self) -> dict[str, ActiveSession]:
        return dict(self._sessions)

    async def start(self) -> None:
        """Start the pipeline handler."""
        self._running = True
        logger.info("pipeline_handler_started")

    async def stop(self) -> None:
        """Stop and drain all active sessions."""
        self._running = False

        # Cancel all running session tasks
        for session_id, task in list(self._tasks.items()):
            if not task.done():
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass

        self._tasks.clear()
        self._sessions.clear()
        logger.info("pipeline_handler_stopped")

    async def start_session(
        self,
        cmd: coordinator_pb2.StartInferenceCommand,
    ) -> None:
        """Start a new inference session (called when Coordinator sends StartInferenceCommand)."""
        session_id = cmd.session_id
        if session_id in self._sessions:
            logger.warning("session_already_active", session_id=session_id)
            return

        is_head = cmd.position_in_pipeline == 0
        is_tail = cmd.position_in_pipeline == cmd.pipeline_depth - 1

        session = ActiveSession(
            session_id=session_id,
            model_id=cmd.model_id,
            position_in_pipeline=cmd.position_in_pipeline,
            pipeline_depth=cmd.pipeline_depth,
            is_head=is_head,
            is_tail=is_tail,
            upstream_node_id=cmd.upstream.node_id if cmd.upstream else None,
            downstream_node_id=cmd.downstream.node_id if cmd.downstream else None,
            params=cmd.params,
        )
        self._sessions[session_id] = session

        # Allocate KV cache
        max_seq_len = cmd.params.max_tokens + len(cmd.params.input_ids)
        if not self._engine.allocate_kv_cache(session_id, max_seq_len):
            logger.error("kv_cache_allocation_failed", session_id=session_id)
            del self._sessions[session_id]
            return

        logger.info(
            "session_started",
            session_id=session_id,
            position=cmd.position_in_pipeline,
            depth=cmd.pipeline_depth,
            is_head=is_head,
            is_tail=is_tail,
        )

        # Establish relay connections to peers
        if cmd.upstream:
            try:
                await self._relay_mgr.connect_to_peer(
                    relay_host=cmd.upstream.relay_host,
                    relay_port=cmd.upstream.relay_port,
                    relay_token=cmd.upstream.session_token,
                    session_id=session_id,
                    peer_node_id=cmd.upstream.node_id,
                )
            except Exception:
                logger.error("upstream_connect_failed", session_id=session_id, exc_info=True)

        if cmd.downstream:
            try:
                await self._relay_mgr.connect_to_peer(
                    relay_host=cmd.downstream.relay_host,
                    relay_port=cmd.downstream.relay_port,
                    relay_token=cmd.downstream.session_token,
                    session_id=session_id,
                    peer_node_id=cmd.downstream.node_id,
                )
            except Exception:
                logger.error("downstream_connect_failed", session_id=session_id, exc_info=True)

        # Start the session processing task
        if is_head:
            self._tasks[session_id] = asyncio.create_task(
                self._run_head_session(session)
            )
        else:
            self._tasks[session_id] = asyncio.create_task(
                self._run_middle_or_tail_session(session)
            )

    async def cancel_session(self, session_id: str) -> None:
        """Cancel an active session."""
        session = self._sessions.get(session_id)
        if session:
            session.cancelled = True
        task = self._tasks.get(session_id)
        if task and not task.done():
            task.cancel()

    async def _run_head_session(self, session: ActiveSession) -> None:
        """Run the head node session: embed tokens, run layers, send downstream."""
        try:
            # Step 0: Prefill
            token_ids = list(session.params.input_ids)
            logger.info("head_prefill_start", session_id=session.session_id, tokens=len(token_ids))

            # Embed tokens
            hidden_states = await self._engine.embed_tokens(token_ids)

            # Forward through our layers
            t0 = time.monotonic()
            result = await self._engine.forward(
                hidden_states,
                session_id=session.session_id,
                step=0,
                is_prefill=True,
            )
            latency = (time.monotonic() - t0) * 1000
            session.total_latency_ms += latency

            # Send to downstream
            await self._send_hidden_states(
                session, result.hidden_states, step=0, is_prefill=True
            )
            session.tokens_processed += len(token_ids)

            # Decode loop: receive from tail (via coordinator routing) or
            # in a full pipeline, the head just processes its layers for each step
            for step in range(1, session.params.max_tokens + 1):
                if session.cancelled:
                    break

                # Wait for hidden states from upstream (loop-back from tail via coordinator)
                # In practice, the head node receives the newly generated token from the
                # coordinator and re-embeds it. For now, we wait for a signal.
                upstream_data = await self._receive_hidden_states(session)
                if upstream_data is None:
                    break  # Session ended

                t0 = time.monotonic()
                result = await self._engine.forward(
                    upstream_data,
                    session_id=session.session_id,
                    step=step,
                    is_prefill=False,
                )
                latency = (time.monotonic() - t0) * 1000
                session.total_latency_ms += latency

                await self._send_hidden_states(
                    session, result.hidden_states, step=step, is_prefill=False
                )
                session.tokens_processed += 1
                session.step = step

        except asyncio.CancelledError:
            logger.info("head_session_cancelled", session_id=session.session_id)
        except Exception:
            logger.error("head_session_error", session_id=session.session_id, exc_info=True)
        finally:
            await self._cleanup_session(session)

    async def _run_middle_or_tail_session(self, session: ActiveSession) -> None:
        """Run a middle or tail node session: receive, process, forward/sample."""
        try:
            step = 0
            while not session.cancelled:
                # Receive hidden states from upstream
                hidden_states = await self._receive_hidden_states(session)
                if hidden_states is None:
                    break  # Session ended or upstream disconnected

                is_prefill = step == 0

                t0 = time.monotonic()
                result = await self._engine.forward(
                    hidden_states,
                    session_id=session.session_id,
                    step=step,
                    is_prefill=is_prefill,
                )
                latency = (time.monotonic() - t0) * 1000
                session.total_latency_ms += latency

                if session.is_tail:
                    # Run LM head and sample
                    sample_result = await self._engine.lm_head_sample(
                        result.hidden_states,
                        temperature=session.params.temperature,
                        top_p=session.params.top_p,
                        top_k=session.params.top_k,
                    )

                    session.tokens_processed += 1
                    session.step = step

                    # Notify via callback (streams token back to Coordinator)
                    if self._on_token_generated and sample_result.token_ids:
                        token = inference_pb2.GeneratedToken(
                            session_id=session.session_id,
                            step=step,
                            token_id=sample_result.token_ids[0],
                            token_text=(
                                sample_result.token_texts[0]
                                if sample_result.token_texts
                                else ""
                            ),
                            token_logprob=(
                                sample_result.token_logprobs[0]
                                if sample_result.token_logprobs
                                else 0.0
                            ),
                            is_eos=sample_result.is_eos,
                        )
                        try:
                            await self._on_token_generated(token)
                        except Exception:
                            logger.warning("token_callback_error", exc_info=True)

                    if sample_result.is_eos:
                        logger.info("eos_reached", session_id=session.session_id, step=step)
                        break

                    # Check stop sequence
                    if (
                        session.params.stop_sequence
                        and sample_result.token_texts
                        and session.params.stop_sequence in sample_result.token_texts[0]
                    ):
                        logger.info("stop_sequence_hit", session_id=session.session_id)
                        break

                    # For autoregressive: send the single-token embedding back to head node
                    # This is done by the Coordinator routing; we just send our output downstream
                    # (which for tail node is back to coordinator or head)
                    if sample_result.token_ids:
                        # Embed the new token and send to head node (via coordinator routing)
                        # In practice, the tail sends the token to coordinator, which tells
                        # the head to embed and continue. We signal via the callback.
                        pass

                else:
                    # Middle node: forward to downstream
                    await self._send_hidden_states(
                        session, result.hidden_states, step=step, is_prefill=is_prefill
                    )

                    if is_prefill:
                        seq_len = hidden_states.shape[1]
                        session.tokens_processed += seq_len
                    else:
                        session.tokens_processed += 1
                    session.step = step

                step += 1

        except asyncio.CancelledError:
            logger.info("session_cancelled", session_id=session.session_id)
        except Exception:
            logger.error("session_error", session_id=session.session_id, exc_info=True)
        finally:
            await self._cleanup_session(session)

    async def _send_hidden_states(
        self,
        session: ActiveSession,
        hidden_states: torch.Tensor,
        step: int,
        is_prefill: bool,
    ) -> None:
        """Serialize and send hidden states to the downstream worker via relay."""
        if session.downstream_node_id is None:
            return

        conn = self._relay_mgr.get_connection(session.downstream_node_id)
        if conn is None:
            raise ConnectionError(
                f"No relay connection to downstream {session.downstream_node_id}"
            )

        # Serialize tensor to bytes
        tensor_bytes = _tensor_to_bytes(hidden_states)

        # Compress if large enough
        compressed = False
        if len(tensor_bytes) > self._config.lz4_compress_threshold:
            tensor_bytes = lz4.frame.compress(tensor_bytes)
            compressed = True

        # Build metadata header
        shape = list(hidden_states.shape)
        meta = inference_pb2.TensorMeta(
            shape=shape,
            dtype="float16",
        )

        # Chunk into CHUNK_SIZE pieces
        total_chunks = (len(tensor_bytes) + CHUNK_SIZE - 1) // CHUNK_SIZE

        for i in range(total_chunks):
            start = i * CHUNK_SIZE
            end = min(start + CHUNK_SIZE, len(tensor_bytes))
            chunk_data = tensor_bytes[start:end]

            chunk = inference_pb2.HiddenStateChunk(
                session_id=session.session_id,
                step=step,
                chunk_index=i,
                total_chunks=total_chunks,
                tensor_data=chunk_data,
                meta=meta if i == 0 else None,
                compressed=compressed,
            )

            # Serialize the chunk message for relay transport
            frame = _serialize_chunk(chunk)
            await conn.send(frame)

        logger.debug(
            "hidden_states_sent",
            session_id=session.session_id,
            step=step,
            bytes=len(tensor_bytes),
            chunks=total_chunks,
            compressed=compressed,
        )

    async def _receive_hidden_states(
        self,
        session: ActiveSession,
    ) -> torch.Tensor | None:
        """Receive and reassemble hidden states from the upstream worker."""
        if session.upstream_node_id is None:
            return None

        conn = self._relay_mgr.get_connection(session.upstream_node_id)
        if conn is None:
            raise ConnectionError(
                f"No relay connection to upstream {session.upstream_node_id}"
            )

        # Receive all chunks for this step
        chunks: dict[int, bytes] = {}
        meta: inference_pb2.TensorMeta | None = None
        total_chunks = 1
        compressed = False

        while len(chunks) < total_chunks:
            frame = await conn.receive(timeout=120.0)
            chunk = _deserialize_chunk(frame)

            if chunk.session_id != session.session_id:
                logger.warning(
                    "session_id_mismatch",
                    expected=session.session_id,
                    received=chunk.session_id,
                )
                continue

            chunks[chunk.chunk_index] = chunk.tensor_data
            total_chunks = chunk.total_chunks
            compressed = chunk.compressed

            if chunk.meta is not None:
                meta = chunk.meta

        # Reassemble
        ordered_data = b"".join(chunks[i] for i in range(total_chunks))

        # Decompress if needed
        if compressed:
            ordered_data = lz4.frame.decompress(ordered_data)

        # Reconstruct tensor
        if meta is None:
            raise ValueError("No tensor metadata received")

        tensor = _bytes_to_tensor(ordered_data, meta.shape, meta.dtype)

        logger.debug(
            "hidden_states_received",
            session_id=session.session_id,
            shape=meta.shape,
            bytes=len(ordered_data),
        )

        return tensor

    async def _cleanup_session(self, session: ActiveSession) -> None:
        """Clean up resources for a completed/failed session."""
        session_id = session.session_id

        # Free KV cache
        self._engine.free_kv_cache(session_id)

        # Disconnect peers
        if session.upstream_node_id:
            await self._relay_mgr.disconnect_peer(session.upstream_node_id)
        if session.downstream_node_id:
            await self._relay_mgr.disconnect_peer(session.downstream_node_id)

        # Remove from tracking
        self._sessions.pop(session_id, None)
        self._tasks.pop(session_id, None)

        # Notify agent
        if self._on_session_complete:
            avg_latency = (
                session.total_latency_ms / max(1, session.tokens_processed)
            )
            try:
                await self._on_session_complete(
                    session_id,
                    session.tokens_processed,
                    avg_latency,
                )
            except Exception:
                logger.warning("session_complete_callback_error", exc_info=True)

        logger.info(
            "session_cleaned_up",
            session_id=session_id,
            tokens_processed=session.tokens_processed,
        )


# ======================================================================
# Serialization helpers
# ======================================================================

def _tensor_to_bytes(tensor: torch.Tensor) -> bytes:
    """Convert a PyTorch tensor to raw bytes (contiguous, CPU)."""
    t = tensor.contiguous().cpu()
    if t.dtype != torch.float16:
        t = t.to(torch.float16)
    # Use torch's untyped_storage for numpy-free byte access
    storage = t.untyped_storage()
    return bytes(storage)


def _bytes_to_tensor(data: bytes, shape: list[int], dtype: str) -> torch.Tensor:
    """Reconstruct a tensor from raw bytes."""
    torch_dtype = torch.float16 if dtype == "float16" else torch.float16
    t = torch.frombuffer(bytearray(data), dtype=torch_dtype)
    return t.reshape(shape).clone()


def _serialize_chunk(chunk: inference_pb2.HiddenStateChunk) -> bytes:
    """Serialize a HiddenStateChunk to bytes for relay transport.

    Wire format:
    - 4 bytes: header length (big-endian)
    - header bytes (JSON-encoded metadata)
    - remaining: tensor_data
    """
    import json

    header = {
        "session_id": chunk.session_id,
        "step": chunk.step,
        "chunk_index": chunk.chunk_index,
        "total_chunks": chunk.total_chunks,
        "compressed": chunk.compressed,
    }
    if chunk.meta is not None:
        header["meta"] = {
            "shape": chunk.meta.shape,
            "dtype": chunk.meta.dtype,
            "seq_lens": chunk.meta.seq_lens,
        }

    header_bytes = json.dumps(header).encode()
    return struct.pack(">I", len(header_bytes)) + header_bytes + chunk.tensor_data


def _deserialize_chunk(data: bytes) -> inference_pb2.HiddenStateChunk:
    """Deserialize bytes into a HiddenStateChunk."""
    import json

    header_len = struct.unpack(">I", data[:4])[0]
    header_bytes = data[4 : 4 + header_len]
    tensor_data = data[4 + header_len :]

    header = json.loads(header_bytes.decode())

    meta = None
    if "meta" in header:
        m = header["meta"]
        meta = inference_pb2.TensorMeta(
            shape=m.get("shape", []),
            dtype=m.get("dtype", "float16"),
            seq_lens=m.get("seq_lens", []),
        )

    return inference_pb2.HiddenStateChunk(
        session_id=header["session_id"],
        step=header["step"],
        chunk_index=header["chunk_index"],
        total_chunks=header["total_chunks"],
        tensor_data=tensor_data,
        meta=meta,
        compressed=header.get("compressed", False),
    )
