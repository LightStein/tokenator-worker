"""Persisted worker state management.

Stores node_id, auth, layer assignments, cached shards, and credits
in a JSON file at ~/.tokenator/state.json. The Coordinator is always
authoritative; this is for quick restarts and offline resilience.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import structlog

logger = structlog.get_logger(__name__)


@dataclass
class CachedShard:
    """Record of a shard file on disk."""

    filename: str
    sha256: str
    size_bytes: int
    last_used: float = 0.0  # Unix timestamp


@dataclass
class PersistedState:
    """All state that survives process restarts."""

    node_id: str = ""
    auth_token: str = ""
    coordinator_url: str = ""
    model_id: str = ""
    layer_start: int = -1
    layer_end: int = -1
    includes_embedding: bool = False
    includes_lm_head: bool = False
    cached_shards: list[CachedShard] = field(default_factory=list)
    total_credits_earned: int = 0
    last_heartbeat_ack: float = 0.0

    def has_assignment(self) -> bool:
        return self.layer_start >= 0 and self.layer_end >= 0

    def assigned_layer_range(self) -> list[int]:
        if not self.has_assignment():
            return []
        return list(range(self.layer_start, self.layer_end + 1))

    def cached_shard_filenames(self) -> list[str]:
        return [s.filename for s in self.cached_shards]


class StateManager:
    """Reads and writes the persisted state file."""

    def __init__(self, state_file: Path) -> None:
        self._path = state_file
        self._state = PersistedState()

    @property
    def state(self) -> PersistedState:
        return self._state

    def load(self) -> PersistedState:
        """Load state from disk. Returns default state if file is missing or corrupt."""
        if not self._path.exists():
            logger.info("state_file_not_found", path=str(self._path))
            return self._state
        try:
            raw = json.loads(self._path.read_text(encoding="utf-8"))
            # Reconstruct CachedShard objects
            shards = [CachedShard(**s) for s in raw.pop("cached_shards", [])]
            self._state = PersistedState(**raw, cached_shards=shards)
            logger.info(
                "state_loaded",
                node_id=self._state.node_id,
                layers=f"{self._state.layer_start}-{self._state.layer_end}",
                cached_shards=len(self._state.cached_shards),
            )
        except Exception:
            logger.warning("state_file_corrupt", path=str(self._path), exc_info=True)
            self._state = PersistedState()
        return self._state

    def save(self) -> None:
        """Atomically write state to disk."""
        tmp = self._path.with_suffix(".tmp")
        try:
            data = asdict(self._state)
            tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
            tmp.replace(self._path)
        except Exception:
            logger.error("state_save_failed", path=str(self._path), exc_info=True)
            if tmp.exists():
                tmp.unlink(missing_ok=True)

    def update_assignment(
        self,
        model_id: str,
        layer_start: int,
        layer_end: int,
        includes_embedding: bool,
        includes_lm_head: bool,
    ) -> None:
        self._state.model_id = model_id
        self._state.layer_start = layer_start
        self._state.layer_end = layer_end
        self._state.includes_embedding = includes_embedding
        self._state.includes_lm_head = includes_lm_head
        self.save()

    def update_node_id(self, node_id: str) -> None:
        self._state.node_id = node_id
        self.save()

    def update_heartbeat(self) -> None:
        self._state.last_heartbeat_ack = time.time()
        self.save()

    def add_cached_shard(self, filename: str, sha256: str, size_bytes: int) -> None:
        # Remove old entry if exists
        self._state.cached_shards = [
            s for s in self._state.cached_shards if s.filename != filename
        ]
        self._state.cached_shards.append(
            CachedShard(
                filename=filename,
                sha256=sha256,
                size_bytes=size_bytes,
                last_used=time.time(),
            )
        )
        self.save()

    def remove_cached_shard(self, filename: str) -> None:
        self._state.cached_shards = [
            s for s in self._state.cached_shards if s.filename != filename
        ]
        self.save()

    def touch_shard(self, filename: str) -> None:
        """Update last_used timestamp for LRU tracking."""
        for s in self._state.cached_shards:
            if s.filename == filename:
                s.last_used = time.time()
                break
        self.save()

    def add_credits(self, amount: int) -> None:
        self._state.total_credits_earned += amount
        self.save()
