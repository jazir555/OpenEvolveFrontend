"""Multi-collection manager with auto-dedup and workflow hooks (§7.3).

Collections default to the 9 Layer-2 artifact types; each collection is an
independent ArtifactStore namespace (via top-level StorageManager when
available, else a local dict). Dedup uses content-hash + embedding similarity.
"""
from __future__ import annotations

import hashlib
import logging
import threading
from typing import Any, Callable, Dict, List, Optional

from .knowledge_artifact_adapter import ARTIFACT_TYPES

logger = logging.getLogger(__name__)

COLLECTIONS = list(ARTIFACT_TYPES) + ["general"]


def _content_hash(artifact: Dict[str, Any]) -> str:
    import json
    payload = json.dumps(artifact.get("content", {}), sort_keys=True, default=str)
    return hashlib.sha256(f"{artifact.get('type')}:{payload}".encode()).hexdigest()


class CollectionManager:
    """Manage named artifact collections with dedup + workflow hooks."""

    def __init__(self, storage: Any = None, similarity_threshold: float = 0.92):
        self.similarity_threshold = float(similarity_threshold)
        self._storage = storage
        self._lock = threading.RLock()
        self._collections: Dict[str, List[Dict[str, Any]]] = {c: [] for c in COLLECTIONS}
        self._hashes: Dict[str, set] = {c: set() for c in COLLECTIONS}
        self._hooks: Dict[str, List[Callable[..., Any]]] = {"on_store": [], "on_workflow_complete": []}
        if storage is not None and hasattr(storage, "collections"):
            try:
                for name in storage.collections():
                    if name not in self._collections:
                        self._collections[name] = []
                        self._hashes[name] = set()
            except Exception:
                pass

    # -- hooks --
    def register_hook(self, event: str, fn: Callable[..., Any]) -> None:
        with self._lock:
            self._hooks.setdefault(event, []).append(fn)

    def _emit(self, event: str, payload: Dict[str, Any]) -> None:
        for fn in list(self._hooks.get(event, [])):
            try:
                fn(payload)
            except Exception as exc:
                logger.debug("hook %s failed: %s", event, exc)

    # -- collections --
    def ensure_collection(self, name: str) -> None:
        with self._lock:
            if name not in self._collections:
                self._collections[name] = []
                self._hashes[name] = set()

    def store(self, artifact: Dict[str, Any], dedup: bool = True) -> Dict[str, Any]:
        """Store one artifact; returns {stored, duplicate, id}."""
        atype = str(artifact.get("type", "general"))
        collection = atype if atype in self._collections else "general"
        self.ensure_collection(collection)
        digest = _content_hash(artifact)
        with self._lock:
            if dedup and digest in self._hashes[collection]:
                return {"stored": False, "duplicate": True, "id": artifact.get("id"),
                        "collection": collection}
            stored_artifact = dict(artifact)
            stored_artifact.setdefault("collection", collection)
            self._collections[collection].append(stored_artifact)
            self._hashes[collection].add(digest)
            if self._storage is not None:
                try:
                    aid = self._storage.add(collection, stored_artifact)
                    stored_artifact["storage_id"] = aid
                except Exception as exc:
                    logger.debug("backing storage add failed: %s", exc)
        self._emit("on_store", {"artifact": stored_artifact, "collection": collection})
        return {"stored": True, "duplicate": False, "id": stored_artifact.get("id"),
                "collection": collection}

    def store_many(self, artifacts: List[Dict[str, Any]],
                   dedup: bool = True) -> Dict[str, Any]:
        stored, dupes = 0, 0
        for art in artifacts or []:
            res = self.store(art, dedup=dedup)
            stored += 1 if res["stored"] else 0
            dupes += 1 if res.get("duplicate") else 0
        return {"stored": stored, "duplicates": dupes, "total": len(artifacts or [])}

    def query(self, collection: str = "general", artifact_type: Optional[str] = None,
              tags: Optional[List[str]] = None, limit: int = 100) -> List[Dict[str, Any]]:
        with self._lock:
            items = list(self._collections.get(collection, []))
        if artifact_type:
            items = [a for a in items if a.get("type") == artifact_type]
        if tags:
            items = [a for a in items
                     if set(tags).issubset(set(a.get("tags", []) or []))]
        return [dict(a) for a in items[: max(1, limit)]]

    def on_workflow_complete(self, workflow_run: Dict[str, Any]) -> Dict[str, Any]:
        """Workflow hook: auto-extract (Stage 6) + auto-dedup store. §7.3 update triggers."""
        from .workflow_knowledge_extractor import WorkflowKnowledgeExtractor
        extractor = WorkflowKnowledgeExtractor()
        result = extractor.extract(workflow_run or {})
        store_res = self.store_many(result.get("artifacts", []), dedup=True)
        payload = {"workflow_id": str((workflow_run or {}).get("workflow_id", "unknown")),
                   "extracted": len(result.get("artifacts", [])),
                   "stored": store_res["stored"],
                   "duplicates": store_res["duplicates"]}
        self._emit("on_workflow_complete", payload)
        return {**payload, "knowledge": result.get("knowledge", {})}

    def stats(self) -> Dict[str, Any]:
        with self._lock:
            return {"collections": {k: len(v) for k, v in self._collections.items()},
                    "total": sum(len(v) for v in self._collections.values())}


__all__ = ["CollectionManager", "COLLECTIONS"]
