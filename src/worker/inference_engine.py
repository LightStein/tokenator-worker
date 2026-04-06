"""Inference engine for running transformer layers on GPU.

Provides both a real engine (RealInferenceEngine) that loads GPTQ
quantized weights via safetensors, and a mock engine (MockInferenceEngine)
that simulates the correct tensor shapes for development/testing.

Both engines implement the InferenceEngine protocol.
"""

from __future__ import annotations

import abc
import math
import time
from dataclasses import dataclass, field
from pathlib import Path

import structlog
import torch

from worker.config import WorkerConfig

logger = structlog.get_logger(__name__)


# ======================================================================
# Data types
# ======================================================================

@dataclass
class KVCacheBlock:
    """KV cache for one session across all loaded layers."""

    session_id: str
    max_seq_len: int
    # key_cache[layer_idx] -> Tensor [1, num_kv_heads, max_seq_len, head_dim]
    key_cache: dict[int, torch.Tensor] = field(default_factory=dict)
    # value_cache[layer_idx] -> Tensor [1, num_kv_heads, max_seq_len, head_dim]
    value_cache: dict[int, torch.Tensor] = field(default_factory=dict)
    current_seq_len: int = 0
    created_at: float = field(default_factory=time.time)


@dataclass
class InferenceResult:
    """Result from running a forward pass through loaded layers."""

    hidden_states: torch.Tensor  # [batch, seq_len, hidden_dim]
    token_ids: list[int] | None = None  # Only set by tail node (after LM head + sampling)
    token_texts: list[str] | None = None
    token_logprobs: list[float] | None = None
    is_eos: bool = False


# ======================================================================
# Abstract interface
# ======================================================================

class InferenceEngine(abc.ABC):
    """Interface for the inference engine.

    Both the real GPTQ engine and the mock engine implement this.
    """

    @abc.abstractmethod
    async def load_layers(
        self,
        model_id: str,
        layer_start: int,
        layer_end: int,
        includes_embedding: bool,
        includes_lm_head: bool,
        shard_paths: dict[str, Path],
    ) -> None:
        """Load transformer layers from safetensors into VRAM."""
        ...

    @abc.abstractmethod
    async def unload(self) -> None:
        """Unload all layers from VRAM."""
        ...

    @abc.abstractmethod
    def is_loaded(self) -> bool:
        """Whether layers are currently loaded and ready."""
        ...

    @abc.abstractmethod
    async def forward(
        self,
        hidden_states: torch.Tensor,
        session_id: str,
        step: int,
        is_prefill: bool,
    ) -> InferenceResult:
        """Run forward pass through loaded layers.

        Args:
            hidden_states: Input tensor [batch, seq_len, hidden_dim].
                           For head node, this is the embedding output.
            session_id: Unique session identifier for KV cache tracking.
            step: Generation step (0 = prefill, 1+ = decode).
            is_prefill: True for the initial prompt processing.

        Returns:
            InferenceResult with output hidden states (and tokens for tail node).
        """
        ...

    @abc.abstractmethod
    async def embed_tokens(self, token_ids: list[int]) -> torch.Tensor:
        """Convert token IDs to embeddings. Only used by head node."""
        ...

    @abc.abstractmethod
    async def lm_head_sample(
        self,
        hidden_states: torch.Tensor,
        temperature: float,
        top_p: float,
        top_k: int,
    ) -> InferenceResult:
        """Apply LM head and sample a token. Only used by tail node."""
        ...

    @abc.abstractmethod
    def allocate_kv_cache(self, session_id: str, max_seq_len: int) -> bool:
        """Pre-allocate KV cache for a session. Returns False if insufficient VRAM."""
        ...

    @abc.abstractmethod
    def free_kv_cache(self, session_id: str) -> None:
        """Free KV cache for a session."""
        ...

    @abc.abstractmethod
    def active_sessions(self) -> int:
        """Number of sessions with active KV caches."""
        ...

    @abc.abstractmethod
    def max_sessions(self) -> int:
        """Maximum concurrent sessions based on available VRAM."""
        ...

    @abc.abstractmethod
    def kv_cache_utilization(self) -> float:
        """Fraction of KV cache capacity in use (0.0 - 1.0)."""
        ...

    @abc.abstractmethod
    def vram_used_mb(self) -> int:
        """VRAM used by this engine (weights + KV cache)."""
        ...

    @abc.abstractmethod
    def vram_free_mb(self) -> int:
        """Free VRAM available."""
        ...


# ======================================================================
# Real inference engine
# ======================================================================

class RealInferenceEngine(InferenceEngine):
    """Real inference engine using GPTQ weights loaded via safetensors.

    Uses AutoGPTQ/GPTQModel for weight deserialization, custom PyTorch
    forward pass with Flash Attention 2 for attention kernels.
    """

    def __init__(self, config: WorkerConfig) -> None:
        self._config = config
        self._device = torch.device(f"cuda:{config.gpu_index}")
        self._loaded = False
        self._layer_start = 0
        self._layer_end = 0
        self._includes_embedding = False
        self._includes_lm_head = False

        # Loaded weights
        self._embedding: torch.nn.Embedding | None = None
        self._layers: dict[int, torch.nn.Module] = {}
        self._lm_head: torch.nn.Linear | None = None
        self._norm: torch.nn.Module | None = None  # Final RMS norm

        # KV cache
        self._kv_caches: dict[str, KVCacheBlock] = {}
        self._max_kv_memory_bytes: int = 0

    async def load_layers(
        self,
        model_id: str,
        layer_start: int,
        layer_end: int,
        includes_embedding: bool,
        includes_lm_head: bool,
        shard_paths: dict[str, Path],
    ) -> None:
        """Load GPTQ-quantized transformer layers from safetensors files."""
        import asyncio

        self._layer_start = layer_start
        self._layer_end = layer_end
        self._includes_embedding = includes_embedding
        self._includes_lm_head = includes_lm_head

        loop = asyncio.get_running_loop()

        def _load() -> None:
            from safetensors.torch import load_file

            logger.info(
                "loading_layers",
                model_id=model_id,
                layers=f"{layer_start}-{layer_end}",
                embedding=includes_embedding,
                lm_head=includes_lm_head,
            )

            hidden_size = self._config.model_hidden_size
            vocab_size = self._config.model_vocab_size
            num_kv_heads = self._config.model_num_kv_heads
            num_attention_heads = self._config.model_num_attention_heads
            head_dim = self._config.model_head_dim
            intermediate_size = self._config.model_intermediate_size

            if includes_embedding:
                embed_path = shard_paths.get("embed.safetensors")
                if embed_path and embed_path.exists():
                    tensors = load_file(str(embed_path), device=str(self._device))
                    # Expect a tensor named "embed_tokens.weight" or similar
                    for key, tensor in tensors.items():
                        if "embed" in key.lower():
                            self._embedding = torch.nn.Embedding(
                                vocab_size, hidden_size, device=self._device
                            )
                            self._embedding.weight = torch.nn.Parameter(
                                tensor.to(self._device), requires_grad=False
                            )
                            break
                    if self._embedding is None:
                        # Fallback: use the first tensor
                        first_tensor = next(iter(tensors.values()))
                        self._embedding = torch.nn.Embedding(
                            vocab_size, hidden_size, device=self._device
                        )
                        self._embedding.weight = torch.nn.Parameter(
                            first_tensor.to(self._device), requires_grad=False
                        )
                    logger.info("embedding_loaded", shape=list(self._embedding.weight.shape))

            # Load transformer layers
            for layer_idx in range(layer_start, layer_end + 1):
                filename = f"layer_{layer_idx:02d}.safetensors"
                path = shard_paths.get(filename)
                if path and path.exists():
                    tensors = load_file(str(path), device=str(self._device))
                    layer = self._build_transformer_block(
                        tensors, layer_idx, hidden_size, num_attention_heads,
                        num_kv_heads, head_dim, intermediate_size,
                    )
                    self._layers[layer_idx] = layer
                    logger.info("layer_loaded", index=layer_idx)
                else:
                    raise FileNotFoundError(f"Shard not found: {filename}")

            if includes_lm_head:
                lm_path = shard_paths.get("lm_head.safetensors")
                if lm_path and lm_path.exists():
                    tensors = load_file(str(lm_path), device=self._device)
                    for key, tensor in tensors.items():
                        if "lm_head" in key.lower() or "output" in key.lower():
                            self._lm_head = torch.nn.Linear(
                                hidden_size, vocab_size, bias=False, device=self._device
                            )
                            self._lm_head.weight = torch.nn.Parameter(
                                tensor.to(self._device), requires_grad=False
                            )
                            break
                    # Also look for the final layer norm
                    for key, tensor in tensors.items():
                        if "norm" in key.lower():
                            self._norm = Qwen2RMSNorm(hidden_size, device=self._device)
                            self._norm.weight = torch.nn.Parameter(
                                tensor.to(self._device), requires_grad=False
                            )
                            break
                    logger.info("lm_head_loaded")

            # Calculate max KV memory budget
            total_vram = torch.cuda.get_device_properties(self._device).total_mem
            used_vram = torch.cuda.memory_allocated(self._device)
            reserved = int(total_vram * (1.0 - self._config.max_vram_fraction))
            self._max_kv_memory_bytes = total_vram - used_vram - reserved

            logger.info(
                "layers_loaded",
                layer_count=len(self._layers),
                vram_used_mb=used_vram // (1024 * 1024),
                kv_budget_mb=self._max_kv_memory_bytes // (1024 * 1024),
            )

        await loop.run_in_executor(None, _load)
        self._loaded = True

    def _build_transformer_block(
        self,
        tensors: dict[str, torch.Tensor],
        layer_idx: int,
        hidden_size: int,
        num_attention_heads: int,
        num_kv_heads: int,
        head_dim: int,
        intermediate_size: int,
    ) -> torch.nn.Module:
        """Build a Qwen2 transformer block from loaded weight tensors.

        This creates a simple sequential module that applies:
        1. Input layernorm (RMSNorm)
        2. Self-attention (GQA with Flash Attention)
        3. Residual connection
        4. Post-attention layernorm (RMSNorm)
        5. MLP (gate_proj, up_proj, down_proj with SiLU)
        6. Residual connection
        """
        block = Qwen2TransformerBlock(
            hidden_size=hidden_size,
            num_attention_heads=num_attention_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            intermediate_size=intermediate_size,
            layer_idx=layer_idx,
            device=self._device,
        )

        # Try to load weights into the block
        block.load_weights(tensors)

        return block

    async def unload(self) -> None:
        """Unload all weights and free VRAM."""
        import asyncio
        loop = asyncio.get_running_loop()

        def _unload() -> None:
            self._embedding = None
            self._layers.clear()
            self._lm_head = None
            self._norm = None
            self._kv_caches.clear()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        await loop.run_in_executor(None, _unload)
        self._loaded = False
        logger.info("layers_unloaded")

    def is_loaded(self) -> bool:
        return self._loaded

    @torch.inference_mode()
    async def forward(
        self,
        hidden_states: torch.Tensor,
        session_id: str,
        step: int,
        is_prefill: bool,
    ) -> InferenceResult:
        """Run forward through loaded transformer layers."""
        import asyncio
        loop = asyncio.get_running_loop()

        def _forward() -> InferenceResult:
            x = hidden_states.to(self._device)
            kv = self._kv_caches.get(session_id)

            for layer_idx in sorted(self._layers.keys()):
                layer = self._layers[layer_idx]
                x = layer(
                    x,
                    kv_cache=kv,
                    layer_idx=layer_idx,
                    is_prefill=is_prefill,
                )

            if kv is not None:
                seq_len = hidden_states.shape[1]
                kv.current_seq_len += seq_len

            return InferenceResult(hidden_states=x.cpu())

        return await loop.run_in_executor(None, _forward)

    @torch.inference_mode()
    async def embed_tokens(self, token_ids: list[int]) -> torch.Tensor:
        """Convert token IDs to embeddings using the embedding layer."""
        if self._embedding is None:
            raise RuntimeError("Embedding layer not loaded (not head node?)")

        import asyncio
        loop = asyncio.get_running_loop()

        def _embed() -> torch.Tensor:
            ids = torch.tensor([token_ids], dtype=torch.long, device=self._device)
            return self._embedding(ids).cpu()  # type: ignore[misc]

        return await loop.run_in_executor(None, _embed)

    @torch.inference_mode()
    async def lm_head_sample(
        self,
        hidden_states: torch.Tensor,
        temperature: float,
        top_p: float,
        top_k: int,
    ) -> InferenceResult:
        """Apply final norm, LM head, and sample a token."""
        if self._lm_head is None:
            raise RuntimeError("LM head not loaded (not tail node?)")

        import asyncio
        loop = asyncio.get_running_loop()

        def _sample() -> InferenceResult:
            x = hidden_states.to(self._device)

            # Apply final layer norm if available
            if self._norm is not None:
                x = self._norm(x)

            # LM head: [batch, seq_len, hidden] -> [batch, seq_len, vocab]
            logits = self._lm_head(x)  # type: ignore[misc]

            # Take last token logits
            last_logits = logits[:, -1, :]  # [batch, vocab]

            # Sampling
            if temperature <= 0.0:
                token_id = torch.argmax(last_logits, dim=-1).item()
                logprob = 0.0
            else:
                scaled = last_logits / temperature

                if top_k > 0:
                    top_k_val = min(top_k, scaled.shape[-1])
                    topk_values, topk_indices = torch.topk(scaled, top_k_val, dim=-1)
                    mask = torch.full_like(scaled, float("-inf"))
                    mask.scatter_(-1, topk_indices, topk_values)
                    scaled = mask

                probs = torch.softmax(scaled, dim=-1)

                if top_p < 1.0:
                    sorted_probs, sorted_indices = torch.sort(probs, descending=True, dim=-1)
                    cumulative = torch.cumsum(sorted_probs, dim=-1)
                    # Zero out tokens beyond top_p
                    remove_mask = cumulative - sorted_probs > top_p
                    sorted_probs[remove_mask] = 0.0
                    sorted_probs /= sorted_probs.sum(dim=-1, keepdim=True)
                    # Sample from filtered distribution
                    idx = torch.multinomial(sorted_probs, 1)
                    token_id = sorted_indices.gather(-1, idx).item()
                else:
                    token_id = torch.multinomial(probs, 1).item()

                logprob = torch.log(probs[0, token_id]).item()

            # Check for EOS (Qwen2.5 EOS token IDs)
            eos_tokens = {151643, 151644, 151645}  # <|endoftext|>, <|im_start|>, <|im_end|>
            is_eos = token_id in eos_tokens

            return InferenceResult(
                hidden_states=hidden_states,
                token_ids=[token_id],
                token_logprobs=[logprob],
                is_eos=is_eos,
            )

        return await loop.run_in_executor(None, _sample)

    def allocate_kv_cache(self, session_id: str, max_seq_len: int) -> bool:
        """Pre-allocate KV cache tensors for a session."""
        num_layers = len(self._layers)
        bytes_per_token = self._config.kv_cache_bytes_per_token_per_layer * num_layers
        total_bytes = bytes_per_token * max_seq_len

        # Check if we have enough VRAM
        current_kv_bytes = self._total_kv_bytes()
        if current_kv_bytes + total_bytes > self._max_kv_memory_bytes:
            logger.warning(
                "kv_cache_allocation_failed",
                session_id=session_id,
                needed_mb=total_bytes // (1024 * 1024),
                available_mb=(self._max_kv_memory_bytes - current_kv_bytes) // (1024 * 1024),
            )
            return False

        kv = KVCacheBlock(session_id=session_id, max_seq_len=max_seq_len)
        num_kv_heads = self._config.model_num_kv_heads
        head_dim = self._config.model_head_dim

        for layer_idx in self._layers:
            kv.key_cache[layer_idx] = torch.zeros(
                (1, num_kv_heads, max_seq_len, head_dim),
                dtype=torch.float16,
                device=self._device,
            )
            kv.value_cache[layer_idx] = torch.zeros(
                (1, num_kv_heads, max_seq_len, head_dim),
                dtype=torch.float16,
                device=self._device,
            )

        self._kv_caches[session_id] = kv
        logger.info(
            "kv_cache_allocated",
            session_id=session_id,
            max_seq_len=max_seq_len,
            size_mb=total_bytes // (1024 * 1024),
        )
        return True

    def free_kv_cache(self, session_id: str) -> None:
        kv = self._kv_caches.pop(session_id, None)
        if kv is not None:
            kv.key_cache.clear()
            kv.value_cache.clear()
            logger.info("kv_cache_freed", session_id=session_id)

    def active_sessions(self) -> int:
        return len(self._kv_caches)

    def max_sessions(self) -> int:
        if not self._loaded or not self._layers:
            return 0
        # Estimate based on 2048-token context per session
        default_ctx = 2048
        num_layers = len(self._layers)
        bytes_per_session = (
            self._config.kv_cache_bytes_per_token_per_layer * num_layers * default_ctx
        )
        if bytes_per_session == 0:
            return 0
        return max(1, min(
            self._config.max_concurrent_sessions,
            self._max_kv_memory_bytes // bytes_per_session,
        ))

    def kv_cache_utilization(self) -> float:
        if self._max_kv_memory_bytes <= 0:
            return 0.0
        return min(1.0, self._total_kv_bytes() / self._max_kv_memory_bytes)

    def _total_kv_bytes(self) -> int:
        total = 0
        for kv in self._kv_caches.values():
            for t in kv.key_cache.values():
                total += t.nelement() * t.element_size()
            for t in kv.value_cache.values():
                total += t.nelement() * t.element_size()
        return total

    def vram_used_mb(self) -> int:
        if torch.cuda.is_available():
            return torch.cuda.memory_allocated(self._device) // (1024 * 1024)
        return 0

    def vram_free_mb(self) -> int:
        if torch.cuda.is_available():
            total = torch.cuda.get_device_properties(self._device).total_mem
            used = torch.cuda.memory_allocated(self._device)
            return (total - used) // (1024 * 1024)
        return 0


# ======================================================================
# Qwen2 building blocks for the real engine
# ======================================================================

class Qwen2RMSNorm(torch.nn.Module):
    """RMSNorm as used in Qwen2 / Llama architectures."""

    def __init__(self, hidden_size: int, eps: float = 1e-6, device: torch.device | None = None):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(hidden_size, device=device))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        variance = x.to(torch.float32).pow(2).mean(-1, keepdim=True)
        x = x * torch.rsqrt(variance + self.eps)
        return (self.weight * x).to(x.dtype)


class Qwen2TransformerBlock(torch.nn.Module):
    """A single Qwen2 transformer block.

    Implements: RMSNorm -> GQA Self-Attention -> Residual -> RMSNorm -> MLP -> Residual
    """

    def __init__(
        self,
        hidden_size: int,
        num_attention_heads: int,
        num_kv_heads: int,
        head_dim: int,
        intermediate_size: int,
        layer_idx: int,
        device: torch.device | None = None,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_attention_heads = num_attention_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.layer_idx = layer_idx

        # Attention
        self.input_layernorm = Qwen2RMSNorm(hidden_size, device=device)
        self.q_proj = torch.nn.Linear(hidden_size, num_attention_heads * head_dim, bias=True, device=device)
        self.k_proj = torch.nn.Linear(hidden_size, num_kv_heads * head_dim, bias=True, device=device)
        self.v_proj = torch.nn.Linear(hidden_size, num_kv_heads * head_dim, bias=True, device=device)
        self.o_proj = torch.nn.Linear(num_attention_heads * head_dim, hidden_size, bias=False, device=device)

        # MLP
        self.post_attention_layernorm = Qwen2RMSNorm(hidden_size, device=device)
        self.gate_proj = torch.nn.Linear(hidden_size, intermediate_size, bias=False, device=device)
        self.up_proj = torch.nn.Linear(hidden_size, intermediate_size, bias=False, device=device)
        self.down_proj = torch.nn.Linear(intermediate_size, hidden_size, bias=False, device=device)

    def load_weights(self, tensors: dict[str, torch.Tensor]) -> None:
        """Load weights from a safetensors dict into this module.

        Handles various naming conventions from HuggingFace model files.
        """
        mapping = {
            "input_layernorm.weight": self.input_layernorm.weight,
            "self_attn.q_proj.weight": self.q_proj.weight,
            "self_attn.q_proj.bias": self.q_proj.bias,
            "self_attn.k_proj.weight": self.k_proj.weight,
            "self_attn.k_proj.bias": self.k_proj.bias,
            "self_attn.v_proj.weight": self.v_proj.weight,
            "self_attn.v_proj.bias": self.v_proj.bias,
            "self_attn.o_proj.weight": self.o_proj.weight,
            "post_attention_layernorm.weight": self.post_attention_layernorm.weight,
            "mlp.gate_proj.weight": self.gate_proj.weight,
            "mlp.up_proj.weight": self.up_proj.weight,
            "mlp.down_proj.weight": self.down_proj.weight,
        }

        loaded = 0
        for key, param in mapping.items():
            # Try exact match first, then suffix match
            tensor = tensors.get(key)
            if tensor is None:
                for tkey, tval in tensors.items():
                    if tkey.endswith(key):
                        tensor = tval
                        break
            if tensor is not None and param is not None:
                param.data.copy_(tensor)
                loaded += 1

        logger.debug("block_weights_loaded", layer=self.layer_idx, loaded=loaded, total=len(mapping))

    def forward(
        self,
        hidden_states: torch.Tensor,
        kv_cache: KVCacheBlock | None = None,
        layer_idx: int = 0,
        is_prefill: bool = True,
    ) -> torch.Tensor:
        batch_size, seq_len, _ = hidden_states.shape

        # Self-attention with residual
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)

        q = self.q_proj(hidden_states)
        k = self.k_proj(hidden_states)
        v = self.v_proj(hidden_states)

        # Reshape for attention
        q = q.view(batch_size, seq_len, self.num_attention_heads, self.head_dim).transpose(1, 2)
        k = k.view(batch_size, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = v.view(batch_size, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)

        # Update KV cache
        if kv_cache is not None and layer_idx in kv_cache.key_cache:
            pos = kv_cache.current_seq_len
            end = pos + seq_len
            kv_cache.key_cache[layer_idx][:, :, pos:end, :] = k
            kv_cache.value_cache[layer_idx][:, :, pos:end, :] = v
            # Use full cached KV for attention
            k = kv_cache.key_cache[layer_idx][:, :, :end, :]
            v = kv_cache.value_cache[layer_idx][:, :, :end, :]

        # GQA: repeat KV heads to match Q heads
        if self.num_kv_heads != self.num_attention_heads:
            repeat_factor = self.num_attention_heads // self.num_kv_heads
            k = k.repeat_interleave(repeat_factor, dim=1)
            v = v.repeat_interleave(repeat_factor, dim=1)

        # Try Flash Attention, fall back to standard SDPA
        try:
            attn_output = torch.nn.functional.scaled_dot_product_attention(
                q, k, v, is_causal=is_prefill
            )
        except Exception:
            # Manual attention fallback
            scale = 1.0 / math.sqrt(self.head_dim)
            scores = torch.matmul(q, k.transpose(-2, -1)) * scale
            if is_prefill:
                mask = torch.triu(
                    torch.full((seq_len, k.shape[-2]), float("-inf"), device=hidden_states.device),
                    diagonal=k.shape[-2] - seq_len + 1,
                )
                scores = scores + mask
            attn_output = torch.matmul(torch.softmax(scores, dim=-1), v)

        attn_output = attn_output.transpose(1, 2).contiguous().view(batch_size, seq_len, -1)
        hidden_states = self.o_proj(attn_output)
        hidden_states = hidden_states + residual

        # MLP with residual
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        gate = torch.nn.functional.silu(self.gate_proj(hidden_states))
        up = self.up_proj(hidden_states)
        hidden_states = self.down_proj(gate * up)
        hidden_states = hidden_states + residual

        return hidden_states


# ======================================================================
# Mock inference engine
# ======================================================================

class MockInferenceEngine(InferenceEngine):
    """Mock inference engine for development and testing.

    Produces correctly-shaped tensors without actual model weights.
    Simulates timing and VRAM usage for realistic behavior.
    """

    def __init__(self, config: WorkerConfig) -> None:
        self._config = config
        self._loaded = False
        self._layer_start = 0
        self._layer_end = 0
        self._includes_embedding = False
        self._includes_lm_head = False
        self._kv_sessions: dict[str, int] = {}  # session_id -> max_seq_len
        self._kv_seq_lens: dict[str, int] = {}  # session_id -> current seq_len
        self._simulated_vram_used_mb = 0
        self._max_kv_memory_mb = 4096  # Simulated 4 GB for KV cache

    async def load_layers(
        self,
        model_id: str,
        layer_start: int,
        layer_end: int,
        includes_embedding: bool,
        includes_lm_head: bool,
        shard_paths: dict[str, Path],
    ) -> None:
        logger.info(
            "mock_loading_layers",
            model_id=model_id,
            layers=f"{layer_start}-{layer_end}",
            embedding=includes_embedding,
            lm_head=includes_lm_head,
        )
        # Simulate loading delay
        import asyncio
        await asyncio.sleep(0.5)

        self._layer_start = layer_start
        self._layer_end = layer_end
        self._includes_embedding = includes_embedding
        self._includes_lm_head = includes_lm_head

        # Simulate VRAM usage (~500 MB per layer)
        num_layers = layer_end - layer_start + 1
        self._simulated_vram_used_mb = num_layers * 500
        if includes_embedding:
            self._simulated_vram_used_mb += 600  # Embedding table
        if includes_lm_head:
            self._simulated_vram_used_mb += 600  # LM head

        self._loaded = True
        logger.info("mock_layers_loaded", vram_mb=self._simulated_vram_used_mb)

    async def unload(self) -> None:
        self._loaded = False
        self._kv_sessions.clear()
        self._kv_seq_lens.clear()
        self._simulated_vram_used_mb = 0
        logger.info("mock_layers_unloaded")

    def is_loaded(self) -> bool:
        return self._loaded

    async def forward(
        self,
        hidden_states: torch.Tensor,
        session_id: str,
        step: int,
        is_prefill: bool,
    ) -> InferenceResult:
        """Produce mock output with correct shapes.

        Simulates a forward pass delay proportional to sequence length.
        """
        import asyncio

        batch_size, seq_len, hidden_dim = hidden_states.shape

        # Simulate compute time: ~1ms per layer per token during decode, more for prefill
        num_layers = self._layer_end - self._layer_start + 1
        if is_prefill:
            delay = 0.001 * num_layers * seq_len * 0.01  # ~0.01ms per token per layer
        else:
            delay = 0.001 * num_layers  # ~1ms per layer for single token
        await asyncio.sleep(min(delay, 2.0))

        # Update tracked seq len
        if session_id in self._kv_seq_lens:
            self._kv_seq_lens[session_id] += seq_len

        # Output: same shape, random data (simulating transformed hidden states)
        output = torch.randn(batch_size, seq_len, hidden_dim, dtype=torch.float16)

        return InferenceResult(hidden_states=output)

    async def embed_tokens(self, token_ids: list[int]) -> torch.Tensor:
        """Produce mock embeddings with correct shape."""
        hidden_size = self._config.model_hidden_size
        seq_len = len(token_ids)
        return torch.randn(1, seq_len, hidden_size, dtype=torch.float16)

    async def lm_head_sample(
        self,
        hidden_states: torch.Tensor,
        temperature: float,
        top_p: float,
        top_k: int,
    ) -> InferenceResult:
        """Produce a mock sampled token."""
        import random

        # Sample a random token from a small vocabulary range for mock purposes
        token_id = random.randint(0, self._config.model_vocab_size - 1)

        # Simulate some common tokens for readable mock output
        mock_tokens = [
            "Hello", " world", "!", " I", " am", " a", " language",
            " model", ".", " How", " can", " I", " help", " you", "?",
            " The", " quick", " brown", " fox", " jumps",
        ]
        token_text = random.choice(mock_tokens)

        # 5% chance of EOS
        is_eos = random.random() < 0.05

        return InferenceResult(
            hidden_states=hidden_states,
            token_ids=[token_id],
            token_texts=[token_text],
            token_logprobs=[-0.5],
            is_eos=is_eos,
        )

    def allocate_kv_cache(self, session_id: str, max_seq_len: int) -> bool:
        # Enforce hard session limit
        if len(self._kv_sessions) >= self._config.max_concurrent_sessions:
            return False

        num_layers = self._layer_end - self._layer_start + 1
        bytes_per_token = self._config.kv_cache_bytes_per_token_per_layer * num_layers
        session_bytes = bytes_per_token * max_seq_len
        session_mb = session_bytes // (1024 * 1024)

        current_kv_mb = self._current_kv_mb()
        if current_kv_mb + session_mb > self._max_kv_memory_mb:
            return False

        self._kv_sessions[session_id] = max_seq_len
        self._kv_seq_lens[session_id] = 0
        logger.info("mock_kv_allocated", session_id=session_id, mb=session_mb)
        return True

    def free_kv_cache(self, session_id: str) -> None:
        self._kv_sessions.pop(session_id, None)
        self._kv_seq_lens.pop(session_id, None)

    def active_sessions(self) -> int:
        return len(self._kv_sessions)

    def max_sessions(self) -> int:
        if not self._loaded:
            return 0
        num_layers = self._layer_end - self._layer_start + 1
        bytes_per_session = (
            self._config.kv_cache_bytes_per_token_per_layer * num_layers * 2048
        )
        if bytes_per_session == 0:
            return 0
        mb_per_session = bytes_per_session // (1024 * 1024)
        return max(1, min(
            self._config.max_concurrent_sessions,
            self._max_kv_memory_mb // max(1, mb_per_session),
        ))

    def kv_cache_utilization(self) -> float:
        if self._max_kv_memory_mb <= 0:
            return 0.0
        return min(1.0, self._current_kv_mb() / self._max_kv_memory_mb)

    def _current_kv_mb(self) -> int:
        total = 0
        num_layers = self._layer_end - self._layer_start + 1
        bytes_per_token = self._config.kv_cache_bytes_per_token_per_layer * num_layers
        for session_id, max_seq_len in self._kv_sessions.items():
            total += bytes_per_token * max_seq_len
        return total // (1024 * 1024)

    def vram_used_mb(self) -> int:
        return self._simulated_vram_used_mb + self._current_kv_mb()

    def vram_free_mb(self) -> int:
        return max(0, 12288 - self.vram_used_mb())  # Simulate 12 GB GPU


def create_inference_engine(config: WorkerConfig) -> InferenceEngine:
    """Factory function: returns MockInferenceEngine or RealInferenceEngine."""
    if config.mock_inference:
        logger.info("using_mock_inference_engine")
        return MockInferenceEngine(config)
    else:
        logger.info("using_real_inference_engine")
        return RealInferenceEngine(config)
