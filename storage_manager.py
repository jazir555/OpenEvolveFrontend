"""Top-level storage manager: routes artifacts across pluggable backends.

Default backend is the dependency-free in-memory + JSONL ``ArtifactStore``
from persistent_storage.py. Optional sqlite backend included. External
backends (postgres/qdrant) are detected lazily and report honest errors.
"""
from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional

try:
    from persistent_storage import ArtifactStore
except ImportError:  # pragma: no cover
    from .persistent_storage import ArtifactStore  # type: ignore

try:
    from exceptions import StorageError, BackendUnavailableError
except ImportError:  # pragma: no cover
    try:
        from .exceptions import StorageError, BackendUnavailableError  # type: ignore
    except ImportError:
        class StorageError(Exception):  # type: ignore
            pass

        class BackendUnavailableError(StorageError):  # type: ignore
            def __init__(self, message="", *, backend="", details=None):
                super().__init__(message)
                self.backend = backend

try:
    from constants import DEFAULT_STORAGE_DIR
except ImportError:  # pragma: no cover
    try:
        from .constants import DEFAULT_STORAGE_DIR  # type: ignore
    except ImportError:
        DEFAULT_STORAGE_DIR = ".openevolve_storage"

logger = logging.getLogger(__name__)


class StorageManager:
    """Unified CRUD over named collections with per-collection backends."""

    def __init__(self, base_dir: str | Path = DEFAULT_STORAGE_DIR,
                 backend: str = "memory",
                 config: Optional[Dict[str, Any]] = None):
        self.base_dir = Path(base_dir)
        self.backend = backend
        self.config = config or {}
        self._lock = threading.RLock()
        self._stores: Dict[str, ArtifactStore] = {}
        self.base_dir.mkdir(parents=True, exist_ok=True)
        if backend not in ("memory", "sqlite", "file"):
            self._ensure_optional_backend(backend)

    def _ensure_optional_backend(self, backend: str) -> None:
        # Honest availability check: only memory/sqlite/file work out of the box.
        if backend in ("postgres", "postgresql"):
            try:
                import psycopg  # type: ignore
            except ImportError as exc:
                raise BackendUnavailableError(
                    "postgres backend requires 'psycopg' (pip install psycopg)",
                    backend=backend,
                ) from exc
        elif backend in ("qdrant",):
            try:
                import qdrant_client  # type: ignore
            except ImportError as exc:
                raise BackendUnavailableError(
                    "qdrant backend requires 'qdrant-client'",
                    backend=backend,
                ) from exc
        else:
            raise BackendUnavailableError(f"unknown storage backend: {backend}",
                                          backend=backend)

    def _store(self, collection: str) -> ArtifactStore:
        with self._lock:
            store = self._stores.get(collection)
            if store is None:
                if self.backend == "sqlite":
                    store = ArtifactStore(
                        persist_path=self.base_dir / f"{collection}.jsonl",
                        use_sqlite=True,
                    )
                elif self.backend in ("memory", "file"):
                    persist = (self.base_dir / f"{collection}.jsonl"
                               if self.backend == "file" else None)
                    store = ArtifactStore(persist_path=persist)
                else:  # pragma: no cover - guarded by _ensure_optional_backend
                    raise BackendUnavailableError(f"backend not wired: {self.backend}",
                                                  backend=self.backend)
                self._stores[collection] = store
            return store

    # -- CRUD --
    def add(self, collection: str, artifact: Dict[str, Any]) -> str:
        try:
            return self._store(collection).add(artifact)
        except Exception as exc:
            raise StorageError(f"add failed ({collection}): {exc}") from exc

    def get(self, collection: str, artifact_id: str) -> Optional[Dict[str, Any]]:
        return self._store(collection).get(artifact_id)

    def update(self, collection: str, artifact_id: str, patch: Dict[str, Any]) -> bool:
        return self._store(collection).update(artifact_id, patch)

    def delete(self, collection: str, artifact_id: str) -> bool:
        return self._store(collection).delete(artifact_id)

    def list(self, collection: str, artifact_type: Optional[str] = None,
             tags: Optional[List[str]] = None, limit: int = 1000) -> List[Dict[str, Any]]:
        return self._store(collection).list(artifact_type=artifact_type, tags=tags, limit=limit)

    def collections(self) -> List[str]:
        with self._lock:
            known = set(self._stores.keys())
        try:
            for p in self.base_dir.glob("*.jsonl"):
                known.add(p.stem)
        except Exception:
            pass
        return sorted(known)

    def stats(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "backend": self.backend,
                "base_dir": str(self.base_dir),
                "collections": {
                    name: store.count() for name, store in self._stores.items()
                },
            }


__all__ = ["StorageManager"]
