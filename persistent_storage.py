"""Top-level persistent storage: atomic JSON files + JSONL artifact log + SQLite KV.

Dependency-free default (stdlib sqlite3/json). No external service required.
"""
from __future__ import annotations

import json
import logging
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

try:
    from exceptions import StorageError, NotFoundError
except ImportError:  # pragma: no cover
    try:
        from .exceptions import StorageError, NotFoundError  # type: ignore
    except ImportError:
        class StorageError(Exception):  # type: ignore
            pass

        class NotFoundError(StorageError):  # type: ignore
            pass

try:
    from helpers import utcnow_iso, new_id
except ImportError:  # pragma: no cover
    try:
        from .helpers import utcnow_iso, new_id  # type: ignore
    except ImportError:
        from datetime import datetime as _dt, timezone as _tz
        import uuid as _uuid

        def utcnow_iso() -> str:  # type: ignore
            return _dt.now(_tz.utc).isoformat()

        def new_id(prefix: str = "oe") -> str:  # type: ignore
            return f"{prefix}_{_uuid.uuid4().hex[:12]}"

logger = logging.getLogger(__name__)


def _now() -> str:
    return utcnow_iso()


class PersistentKVStore:
    """Atomic JSON-file backed key-value store with thread safety."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._lock = threading.RLock()
        self._data: Dict[str, Any] = {}
        self._load()

    def _load(self) -> None:
        with self._lock:
            if self.path.exists():
                try:
                    self._data = json.loads(self.path.read_text(encoding="utf-8"))
                    if not isinstance(self._data, dict):
                        self._data = {}
                except Exception as exc:
                    raise StorageError(f"cannot load kv store {self.path}: {exc}") from exc

    def _flush(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        tmp.write_text(json.dumps(self._data, ensure_ascii=False, indent=2, default=str),
                       encoding="utf-8")
        tmp.replace(self.path)

    def get(self, key: str, default: Any = None) -> Any:
        with self._lock:
            return self._data.get(key, default)

    def set(self, key: str, value: Any) -> None:
        with self._lock:
            self._data[key] = value
            try:
                self._flush()
            except Exception as exc:
                raise StorageError(f"kv set failed: {exc}") from exc

    def delete(self, key: str) -> bool:
        with self._lock:
            if key not in self._data:
                return False
            del self._data[key]
            self._flush()
            return True

    def keys(self) -> List[str]:
        with self._lock:
            return list(self._data.keys())

    def __len__(self) -> int:
        with self._lock:
            return len(self._data)


class ArtifactStore:
    """JSONL append-only artifact store with in-memory index + sqlite KV option.

    Each artifact is a dict with at least ``id`` and ``type``. Supports CRUD,
    type/tag filtering, and full rewrite on update/delete (compaction).
    """

    def __init__(self, persist_path: Optional[str | Path] = None,
                 use_sqlite: bool = False):
        self.persist_path = Path(persist_path) if persist_path else None
        self.use_sqlite = use_sqlite
        self._lock = threading.RLock()
        self._items: Dict[str, Dict[str, Any]] = {}
        self._db: Optional[sqlite3.Connection] = None
        if self.persist_path and self.use_sqlite:
            self._init_sqlite(self.persist_path.with_suffix(".db"))
        if self.persist_path and not self.use_sqlite:
            self._load_jsonl()

    # -- sqlite --
    def _init_sqlite(self, db_path: Path) -> None:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(str(db_path), check_same_thread=False)
        self._db.execute(
            "CREATE TABLE IF NOT EXISTS artifacts (id TEXT PRIMARY KEY, data TEXT, updated_at TEXT)"
        )
        self._db.commit()
        for row in self._db.execute("SELECT data FROM artifacts"):
            try:
                art = json.loads(row[0])
                self._items[art["id"]] = art
            except Exception:
                continue

    # -- jsonl --
    def _load_jsonl(self) -> None:
        assert self.persist_path is not None
        if not self.persist_path.exists():
            return
        with self._lock:
            for line in self.persist_path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    art = json.loads(line)
                    if isinstance(art, dict) and "id" in art:
                        self._items[art["id"]] = art
                except Exception:
                    continue

    def _append_jsonl(self, artifact: Dict[str, Any]) -> None:
        assert self.persist_path is not None
        self.persist_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.persist_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(artifact, ensure_ascii=False, default=str) + "\n")

    def _rewrite_jsonl(self) -> None:
        assert self.persist_path is not None
        tmp = self.persist_path.with_suffix(self.persist_path.suffix + ".tmp")
        tmp.parent.mkdir(parents=True, exist_ok=True)
        with open(tmp, "w", encoding="utf-8") as fh:
            for art in self._items.values():
                fh.write(json.dumps(art, ensure_ascii=False, default=str) + "\n")
        tmp.replace(self.persist_path)

    def _sync_sqlite(self, artifact: Optional[Dict[str, Any]] = None,
                     delete_id: Optional[str] = None) -> None:
        if self._db is None:
            return
        if delete_id:
            self._db.execute("DELETE FROM artifacts WHERE id=?", (delete_id,))
        elif artifact is not None:
            self._db.execute(
                "INSERT OR REPLACE INTO artifacts (id, data, updated_at) VALUES (?, ?, ?)",
                (artifact["id"], json.dumps(artifact, default=str), _now()),
            )
        self._db.commit()

    # -- CRUD --
    def add(self, artifact: Dict[str, Any]) -> str:
        with self._lock:
            art = dict(artifact)
            aid = str(art.get("id") or new_id("art"))
            art["id"] = aid
            art.setdefault("created_at", _now())
            art["updated_at"] = _now()
            self._items[aid] = art
            try:
                if self.persist_path and not self.use_sqlite:
                    self._append_jsonl(art)
                elif self._db is not None:
                    self._sync_sqlite(art)
            except Exception as exc:
                raise StorageError(f"artifact persist failed: {exc}") from exc
            return aid

    def get(self, artifact_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            return self._items.get(artifact_id)

    def update(self, artifact_id: str, patch: Dict[str, Any]) -> bool:
        with self._lock:
            if artifact_id not in self._items:
                return False
            self._items[artifact_id].update(patch)
            self._items[artifact_id]["updated_at"] = _now()
            if self.persist_path and not self.use_sqlite:
                self._rewrite_jsonl()
            elif self._db is not None:
                self._sync_sqlite(self._items[artifact_id])
            return True

    def delete(self, artifact_id: str) -> bool:
        with self._lock:
            if artifact_id not in self._items:
                return False
            del self._items[artifact_id]
            if self.persist_path and not self.use_sqlite:
                self._rewrite_jsonl()
            elif self._db is not None:
                self._sync_sqlite(delete_id=artifact_id)
            return True

    def list(self, artifact_type: Optional[str] = None,
             tags: Optional[List[str]] = None, limit: int = 1000) -> List[Dict[str, Any]]:
        with self._lock:
            out: List[Dict[str, Any]] = []
            for art in self._items.values():
                if artifact_type and art.get("type") != artifact_type:
                    continue
                if tags:
                    have = set(art.get("tags", []) or [])
                    if not have.issuperset(set(tags)):
                        continue
                out.append(dict(art))
                if len(out) >= limit:
                    break
            return out

    def count(self) -> int:
        with self._lock:
            return len(self._items)

    def clear(self) -> None:
        with self._lock:
            self._items.clear()
            if self._db is not None:
                self._db.execute("DELETE FROM artifacts")
                self._db.commit()
            if self.persist_path and not self.use_sqlite and self.persist_path.exists():
                self.persist_path.write_text("", encoding="utf-8")


__all__ = ["PersistentKVStore", "ArtifactStore"]
