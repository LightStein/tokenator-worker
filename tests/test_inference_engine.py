"""Tests for the inference engine (mock mode)."""

import asyncio
from pathlib import Path

import pytest
import torch

from worker.config import WorkerConfig
from worker.inference_engine import MockInferenceEngine, create_inference_engine


@pytest.fixture
def config():
    return WorkerConfig(mock_inference=True)


@pytest.fixture
def engine(config):
    return MockInferenceEngine(config)


async def test_mock_load_unload(engine):
    assert not engine.is_loaded()

    await engine.load_layers(
        model_id="test-model",
        layer_start=0,
        layer_end=13,
        includes_embedding=True,
        includes_lm_head=False,
        shard_paths={},
    )
    assert engine.is_loaded()
    assert engine.vram_used_mb() > 0

    await engine.unload()
    assert not engine.is_loaded()


async def test_mock_forward(engine):
    await engine.load_layers("test", 0, 13, True, False, {})

    hidden = torch.randn(1, 10, 8192, dtype=torch.float16)
    result = await engine.forward(hidden, session_id="s1", step=0, is_prefill=True)

    assert result.hidden_states.shape == (1, 10, 8192)
    assert result.hidden_states.dtype == torch.float16


async def test_mock_embed(engine):
    await engine.load_layers("test", 0, 13, True, False, {})

    emb = await engine.embed_tokens([1, 2, 3, 4, 5])
    assert emb.shape == (1, 5, 8192)
    assert emb.dtype == torch.float16


async def test_mock_lm_head_sample(engine):
    await engine.load_layers("test", 60, 79, False, True, {})

    hidden = torch.randn(1, 1, 8192, dtype=torch.float16)
    result = await engine.lm_head_sample(hidden, temperature=0.7, top_p=0.9, top_k=50)

    assert result.token_ids is not None
    assert len(result.token_ids) == 1
    assert result.token_texts is not None
    assert len(result.token_texts) == 1


async def test_mock_kv_cache(engine):
    await engine.load_layers("test", 0, 13, True, False, {})

    assert engine.active_sessions() == 0
    assert engine.max_sessions() > 0

    ok = engine.allocate_kv_cache("session1", 2048)
    assert ok
    assert engine.active_sessions() == 1
    assert engine.kv_cache_utilization() > 0

    engine.free_kv_cache("session1")
    assert engine.active_sessions() == 0


async def test_mock_kv_cache_limit(engine):
    await engine.load_layers("test", 0, 13, True, False, {})

    max_s = engine.max_sessions()
    # Allocate up to limit
    for i in range(max_s + 5):
        ok = engine.allocate_kv_cache(f"s{i}", 2048)
        if not ok:
            break

    assert engine.active_sessions() <= max_s


def test_factory_mock(config):
    engine = create_inference_engine(config)
    assert isinstance(engine, MockInferenceEngine)


def test_factory_real():
    config = WorkerConfig(mock_inference=False)
    engine = create_inference_engine(config)
    from worker.inference_engine import RealInferenceEngine
    assert isinstance(engine, RealInferenceEngine)
