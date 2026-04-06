"""Model shard download, verification, and cache management.

Downloads assigned layer files from the Model Registry via HTTPS.
Supports parallel downloads, SHA-256 verification, HTTP Range resume,
and LRU cache eviction.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path

import aiohttp
import structlog

from worker.config import WorkerConfig
from worker.state import StateManager

logger = structlog.get_logger(__name__)


@dataclass
class ShardManifestEntry:
    """A single entry from the shard manifest."""

    filename: str
    sha256: str
    size_bytes: int
    url: str  # Full download URL


@dataclass
class DownloadProgress:
    """Track progress of a shard download."""

    filename: str
    total_bytes: int
    downloaded_bytes: int = 0
    complete: bool = False
    error: str | None = None

    @property
    def fraction(self) -> float:
        if self.total_bytes <= 0:
            return 0.0
        return min(1.0, self.downloaded_bytes / self.total_bytes)


class ShardManager:
    """Manages downloading, verifying, and caching model shards.

    Shards are safetensors files, one per transformer layer, plus
    embed.safetensors and lm_head.safetensors.
    """

    def __init__(self, config: WorkerConfig, state_mgr: StateManager) -> None:
        self._config = config
        self._state_mgr = state_mgr
        self._manifest: dict[str, ShardManifestEntry] = {}
        self._download_progress: dict[str, DownloadProgress] = {}
        self._download_sem: asyncio.Semaphore = asyncio.Semaphore(
            config.max_concurrent_downloads
        )

    @property
    def download_progress(self) -> dict[str, DownloadProgress]:
        return dict(self._download_progress)

    def shard_dir(self, model_id: str) -> Path:
        """Return the directory for a specific model's shards."""
        d = self._config.shards_dir / model_id
        d.mkdir(parents=True, exist_ok=True)
        return d

    def layer_filename(self, layer_index: int) -> str:
        """Return the filename for a given layer index."""
        return f"layer_{layer_index:02d}.safetensors"

    def required_files(
        self,
        layer_start: int,
        layer_end: int,
        includes_embedding: bool,
        includes_lm_head: bool,
    ) -> list[str]:
        """Return the list of shard filenames needed for this assignment."""
        files = []
        if includes_embedding:
            files.append("embed.safetensors")
        for i in range(layer_start, layer_end + 1):
            files.append(self.layer_filename(i))
        if includes_lm_head:
            files.append("lm_head.safetensors")
        return files

    async def fetch_manifest(self, manifest_url: str, model_id: str) -> None:
        """Download and parse the shard manifest (JSON with filenames + checksums).

        Expected manifest format:
        {
            "model_id": "qwen2.5-72b-gptq-int4",
            "shards": {
                "embed.safetensors": {"sha256": "abc...", "size_bytes": 123456},
                "layer_00.safetensors": {"sha256": "def...", "size_bytes": 500000000},
                ...
            }
        }
        """
        logger.info("fetching_manifest", url=manifest_url)
        try:
            async with aiohttp.ClientSession() as session:
                async with session.get(manifest_url, timeout=aiohttp.ClientTimeout(total=30)) as resp:
                    resp.raise_for_status()
                    data = await resp.json()

            base_url = data.get("shard_base_url", "")
            for filename, info in data.get("shards", {}).items():
                url = info.get("url", f"{base_url}/{filename}")
                self._manifest[filename] = ShardManifestEntry(
                    filename=filename,
                    sha256=info["sha256"],
                    size_bytes=info["size_bytes"],
                    url=url,
                )
            logger.info("manifest_loaded", shard_count=len(self._manifest))
        except Exception:
            logger.error("manifest_fetch_failed", url=manifest_url, exc_info=True)
            raise

    def set_manifest_from_assignment(
        self,
        shard_base_url: str,
        layer_start: int,
        layer_end: int,
        includes_embedding: bool,
        includes_lm_head: bool,
    ) -> None:
        """Build a synthetic manifest from the assignment when no manifest URL is provided.

        Uses placeholder checksums -- real verification requires the actual manifest.
        """
        files = self.required_files(layer_start, layer_end, includes_embedding, includes_lm_head)
        for filename in files:
            url = f"{shard_base_url.rstrip('/')}/{filename}"
            self._manifest[filename] = ShardManifestEntry(
                filename=filename,
                sha256="",  # Unknown until manifest is fetched
                size_bytes=500_000_000,  # ~500 MB estimate per layer
                url=url,
            )

    def missing_shards(
        self,
        model_id: str,
        required: list[str],
    ) -> list[str]:
        """Return filenames of required shards not yet cached on disk."""
        shard_path = self.shard_dir(model_id)
        cached_on_disk = {f.name for f in shard_path.iterdir() if f.is_file()} if shard_path.exists() else set()
        cached_in_state = set(self._state_mgr.state.cached_shard_filenames())
        missing = []
        for filename in required:
            full_path = shard_path / filename
            if filename in cached_on_disk and full_path.exists():
                # Verify checksum if manifest entry exists
                manifest_entry = self._manifest.get(filename)
                if manifest_entry and manifest_entry.sha256:
                    if not self._verify_file(full_path, manifest_entry.sha256):
                        logger.warning("shard_checksum_mismatch", filename=filename)
                        full_path.unlink(missing_ok=True)
                        missing.append(filename)
                        continue
                # Mark as cached in state if not already
                if filename not in cached_in_state:
                    size = full_path.stat().st_size
                    checksum = manifest_entry.sha256 if manifest_entry else ""
                    self._state_mgr.add_cached_shard(filename, checksum, size)
                self._state_mgr.touch_shard(filename)
            else:
                missing.append(filename)
        return missing

    async def download_shards(
        self,
        model_id: str,
        filenames: list[str],
        on_progress: asyncio.coroutines | None = None,
    ) -> None:
        """Download multiple shard files in parallel (up to max_concurrent_downloads).

        Args:
            model_id: Model identifier for directory naming.
            filenames: Shard filenames to download.
            on_progress: Optional async callback(filename, downloaded, total).
        """
        if not filenames:
            logger.info("no_shards_to_download")
            return

        logger.info("downloading_shards", count=len(filenames), model_id=model_id)

        # Ensure cache doesn't exceed limits before downloading
        await self._evict_if_needed(model_id, filenames)

        tasks = [
            self._download_one(model_id, filename, on_progress)
            for filename in filenames
        ]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        errors = []
        for filename, result in zip(filenames, results):
            if isinstance(result, Exception):
                logger.error("shard_download_failed", filename=filename, error=str(result))
                errors.append((filename, result))

        if errors:
            failed = [f for f, _ in errors]
            raise RuntimeError(f"Failed to download shards: {failed}")

        logger.info("all_shards_downloaded", count=len(filenames))

    async def _download_one(
        self,
        model_id: str,
        filename: str,
        on_progress: asyncio.coroutines | None = None,
    ) -> None:
        """Download a single shard file with resume support."""
        async with self._download_sem:
            manifest_entry = self._manifest.get(filename)
            if manifest_entry is None:
                raise ValueError(f"No manifest entry for {filename}")

            shard_path = self.shard_dir(model_id) / filename
            partial_path = shard_path.with_suffix(".partial")

            # Track progress
            progress = DownloadProgress(
                filename=filename,
                total_bytes=manifest_entry.size_bytes,
            )
            self._download_progress[filename] = progress

            # Resume support: check if partial file exists
            resume_from = 0
            if partial_path.exists():
                resume_from = partial_path.stat().st_size
                progress.downloaded_bytes = resume_from
                logger.info("resuming_download", filename=filename, from_bytes=resume_from)

            headers = {}
            if resume_from > 0:
                headers["Range"] = f"bytes={resume_from}-"

            try:
                timeout = aiohttp.ClientTimeout(total=3600, sock_read=120)
                async with aiohttp.ClientSession() as session:
                    async with session.get(
                        manifest_entry.url,
                        headers=headers,
                        timeout=timeout,
                    ) as resp:
                        if resp.status == 416:
                            # Range not satisfiable -- file already complete
                            if partial_path.exists():
                                partial_path.rename(shard_path)
                                progress.complete = True
                                return
                        resp.raise_for_status()

                        mode = "ab" if resume_from > 0 and resp.status == 206 else "wb"
                        if mode == "wb":
                            progress.downloaded_bytes = 0

                        with open(partial_path, mode) as f:
                            async for chunk in resp.content.iter_chunked(
                                self._config.download_chunk_size
                            ):
                                f.write(chunk)
                                progress.downloaded_bytes += len(chunk)
                                if on_progress:
                                    try:
                                        await on_progress(
                                            filename,
                                            progress.downloaded_bytes,
                                            progress.total_bytes,
                                        )
                                    except Exception:
                                        pass

                # Verify checksum
                if manifest_entry.sha256:
                    if not self._verify_file(partial_path, manifest_entry.sha256):
                        partial_path.unlink(missing_ok=True)
                        progress.error = "checksum_mismatch"
                        raise RuntimeError(
                            f"SHA-256 mismatch for {filename}: expected {manifest_entry.sha256}"
                        )

                # Move to final location
                partial_path.rename(shard_path)
                progress.complete = True

                # Update state
                actual_size = shard_path.stat().st_size
                self._state_mgr.add_cached_shard(
                    filename, manifest_entry.sha256, actual_size
                )

                logger.info("shard_downloaded", filename=filename, size_mb=actual_size // (1024 * 1024))

            except Exception as exc:
                progress.error = str(exc)
                raise

    def _verify_file(self, path: Path, expected_sha256: str) -> bool:
        """Verify a file's SHA-256 checksum."""
        if not expected_sha256:
            return True
        h = hashlib.sha256()
        with open(path, "rb") as f:
            while True:
                chunk = f.read(8 * 1024 * 1024)
                if not chunk:
                    break
                h.update(chunk)
        actual = h.hexdigest()
        return actual == expected_sha256

    async def _evict_if_needed(self, model_id: str, incoming: list[str]) -> None:
        """Evict LRU cached shards if cache would exceed max_cache_gb."""
        max_bytes = int(self._config.max_cache_gb * 1024 * 1024 * 1024)

        # Calculate current cache size
        current_size = sum(s.size_bytes for s in self._state_mgr.state.cached_shards)

        # Estimate incoming size
        incoming_size = sum(
            self._manifest.get(f, ShardManifestEntry(f, "", 500_000_000, "")).size_bytes
            for f in incoming
        )

        if current_size + incoming_size <= max_bytes:
            return

        # Need to evict. Sort by last_used (oldest first), skip currently needed shards
        needed = set(incoming)
        evictable = sorted(
            [s for s in self._state_mgr.state.cached_shards if s.filename not in needed],
            key=lambda s: s.last_used,
        )

        bytes_to_free = (current_size + incoming_size) - max_bytes
        freed = 0
        for shard in evictable:
            if freed >= bytes_to_free:
                break
            # Delete the file
            for model_dir in self._config.shards_dir.iterdir():
                if model_dir.is_dir():
                    fp = model_dir / shard.filename
                    if fp.exists():
                        fp.unlink()
                        logger.info("shard_evicted", filename=shard.filename, size_mb=shard.size_bytes // (1024 * 1024))
            freed += shard.size_bytes
            self._state_mgr.remove_cached_shard(shard.filename)

        if freed > 0:
            logger.info("cache_eviction_complete", freed_mb=freed // (1024 * 1024))

    def get_shard_path(self, model_id: str, filename: str) -> Path:
        """Return the full path to a cached shard file."""
        return self.shard_dir(model_id) / filename

    def all_cached_filenames(self, model_id: str) -> list[str]:
        """Return filenames of all cached shards for a model."""
        d = self.shard_dir(model_id)
        if not d.exists():
            return []
        return [f.name for f in d.iterdir() if f.is_file() and f.suffix == ".safetensors"]
