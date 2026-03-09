"""
src/ingest/cache.py
-------------------
File-based JSON cache with staleness tracking.

No external dependencies beyond the Python standard library.
Each cached entry is stored as two files in a configurable directory:

    <cache_dir>/<key>.json        — the JSON payload
    <cache_dir>/<key>.meta.json   — metadata: {"timestamp": <unix float>}

Public API
----------
DataCache(cache_dir)
    .set(key, data)                          → None
    .get(key)                                → dict | None
    .is_stale(key, max_age_seconds)          → bool
    .get_with_staleness(key, max_age_seconds) → (dict | None, bool)
    .delete(key)                             → None
    .list_keys()                             → list[str]
    .clear()                                 → None
"""

from __future__ import annotations

import json
import logging
import os
import time
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

_DEFAULT_CACHE_DIR = Path(os.environ.get("TSY_CACHE_DIR", "/tmp/tsyganenko_cache"))


class DataCache:
    """
    Simple file-based JSON cache with per-entry timestamp tracking.

    Parameters
    ----------
    cache_dir : str | Path, optional
        Directory where cache files are stored.  Created on first use.
        Defaults to ``$TSY_CACHE_DIR`` or ``/tmp/tsyganenko_cache``.
    """

    def __init__(self, cache_dir: str | Path | None = None) -> None:
        self._dir = Path(cache_dir) if cache_dir is not None else _DEFAULT_CACHE_DIR
        self._dir.mkdir(parents=True, exist_ok=True)

    # ── internal helpers ───────────────────────────────────────────────────────

    def _data_path(self, key: str) -> Path:
        return self._dir / f"{key}.json"

    def _meta_path(self, key: str) -> Path:
        return self._dir / f"{key}.meta.json"

    def _write_json(self, path: Path, obj: Any) -> None:
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(obj, indent=2), encoding="utf-8")
        tmp.replace(path)  # atomic on POSIX

    def _read_json(self, path: Path) -> Any | None:
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (FileNotFoundError, json.JSONDecodeError) as exc:
            logger.debug("Cache read failed for %s: %s", path, exc)
            return None

    # ── public API ─────────────────────────────────────────────────────────────

    def set(self, key: str, data: Any) -> None:
        """Store *data* (JSON-serialisable) under *key* with the current timestamp."""
        self._write_json(self._data_path(key), data)
        self._write_json(self._meta_path(key), {"timestamp": time.time()})
        logger.debug("Cache set: key=%s", key)

    def get(self, key: str) -> Any | None:
        """
        Return the cached value for *key*, or ``None`` if not present.

        Does **not** check staleness — use :meth:`get_with_staleness` for that.
        """
        return self._read_json(self._data_path(key))

    def _get_timestamp(self, key: str) -> float | None:
        """Return the stored timestamp for *key*, or ``None`` if absent."""
        meta = self._read_json(self._meta_path(key))
        if meta is None:
            return None
        return meta.get("timestamp")

    def is_stale(self, key: str, max_age_seconds: float) -> bool:
        """
        Return ``True`` if the entry for *key* is older than *max_age_seconds*,
        or if the entry does not exist.

        Parameters
        ----------
        key : str
        max_age_seconds : float
            Maximum acceptable age in seconds.
        """
        ts = self._get_timestamp(key)
        if ts is None:
            return True
        age = time.time() - ts
        return age > max_age_seconds

    def get_with_staleness(
        self, key: str, max_age_seconds: float
    ) -> tuple[Any | None, bool]:
        """
        Return ``(data, is_stale)`` for *key*.

        If the key does not exist, returns ``(None, True)``.

        Parameters
        ----------
        key : str
        max_age_seconds : float
            Maximum acceptable age in seconds.

        Returns
        -------
        data : dict | None
        is_stale : bool
        """
        data = self.get(key)
        if data is None:
            return None, True
        stale = self.is_stale(key, max_age_seconds)
        return data, stale

    def delete(self, key: str) -> None:
        """Remove the cached entry for *key* (both data and metadata files)."""
        for path in (self._data_path(key), self._meta_path(key)):
            try:
                path.unlink()
            except FileNotFoundError:
                pass
        logger.debug("Cache delete: key=%s", key)

    def list_keys(self) -> list[str]:
        """Return a list of all keys currently in the cache."""
        keys: list[str] = []
        for p in self._dir.iterdir():
            if p.suffix == ".json" and not p.stem.endswith(".meta"):
                keys.append(p.stem)
        return sorted(keys)

    def clear(self) -> None:
        """Remove all entries from the cache directory."""
        for p in self._dir.iterdir():
            if p.suffix == ".json":
                try:
                    p.unlink()
                except FileNotFoundError:
                    pass
        logger.debug("Cache cleared: dir=%s", self._dir)
