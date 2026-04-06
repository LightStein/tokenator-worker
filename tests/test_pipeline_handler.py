"""Tests for pipeline handler serialization."""

import torch

from worker.pipeline_handler import (
    _bytes_to_tensor,
    _deserialize_chunk,
    _serialize_chunk,
    _tensor_to_bytes,
)
from worker.proto.inference_pb2 import HiddenStateChunk, TensorMeta


def test_tensor_roundtrip():
    """Test tensor -> bytes -> tensor roundtrip preserves data."""
    original = torch.randn(1, 10, 8192, dtype=torch.float16)
    raw = _tensor_to_bytes(original)

    # Expected size: 1 * 10 * 8192 * 2 bytes = 163840
    assert len(raw) == 1 * 10 * 8192 * 2

    reconstructed = _bytes_to_tensor(raw, [1, 10, 8192], "float16")
    assert reconstructed.shape == original.shape
    assert reconstructed.dtype == torch.float16
    assert torch.allclose(original, reconstructed, atol=0.0)


def test_chunk_serialization():
    """Test chunk serialize/deserialize roundtrip."""
    chunk = HiddenStateChunk(
        session_id="test-session",
        step=3,
        chunk_index=0,
        total_chunks=2,
        tensor_data=b"\x00\x01\x02\x03",
        meta=TensorMeta(shape=[1, 1, 8192], dtype="float16"),
        compressed=False,
    )

    frame = _serialize_chunk(chunk)
    assert isinstance(frame, bytes)

    restored = _deserialize_chunk(frame)
    assert restored.session_id == "test-session"
    assert restored.step == 3
    assert restored.chunk_index == 0
    assert restored.total_chunks == 2
    assert restored.tensor_data == b"\x00\x01\x02\x03"
    assert restored.meta is not None
    assert restored.meta.shape == [1, 1, 8192]
    assert restored.meta.dtype == "float16"
    assert not restored.compressed


def test_chunk_without_meta():
    """Test serialization of chunks without metadata (non-first chunks)."""
    chunk = HiddenStateChunk(
        session_id="s1",
        step=0,
        chunk_index=1,
        total_chunks=3,
        tensor_data=b"data",
    )

    frame = _serialize_chunk(chunk)
    restored = _deserialize_chunk(frame)
    assert restored.meta is None
    assert restored.tensor_data == b"data"


def test_single_token_decode_size():
    """Verify single token hidden state is 16 KB as per spec."""
    hidden = torch.zeros(1, 1, 8192, dtype=torch.float16)
    raw = _tensor_to_bytes(hidden)
    assert len(raw) == 16384  # 16 KB
