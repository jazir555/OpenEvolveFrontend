"""Pattern repository: store, embedding-similarity retrieval, application hooks.

Gap 8.1-8.3/8.5 + WS-007: replaces the stub JSONL-only behavior with a real
in-memory + JSONL-backed pattern store supporting keyword/embedding
similarity retrieval and application hooks. Extractor output (dicts or
objects) is wired in via :func:`ingest_extractor_output`.
"""
from __future__ import annotations

import json
import logging
import math
import os
import re
import time
import uuid
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, List, Optional

logger = logging.getLogger(__name__)

DEFAULT_STORE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                  ".workflow_knowledge_store.jsonl")


def _tokenize(text: str) -> Dict[str, float]:
    tokens = re.findall(r"[a-z0-9]+", str(text or "").lower())
    counts: Dict[str, float] = {}
    for tok in tokens:
        if len(tok) > 2:
            counts[tok] = counts.get(tok, 0.0) + 1.0
    norm = math.sqrt(sum(v * v for v in counts.values())) or 1.0
    return {k: v / norm for k, v in counts.items()}


def _cosine(a: Dict[str, float], b: Dict[str, float]) -> float:
    if not a or not b:
        return 0.0
    small, big = (a, b) if len(a) < len(b) else (b, a)
    return sum(v * big.get(k, 0.0) for k, v in small.items())


@dataclass
class StoredPattern:
    id: str = ""
    name: str = ""
    description: str = ""
    pattern_type: str = "general"
    embedding: Dict[str, float] = field(default_factory=dict)
    success_rate: float = 0.0
    usage_count: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)
    created_at: float = field(default_factory=time.time)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class PatternRepository:
    """Pattern store with similarity retrieval and application hooks."""

    def __init__(self, store_path: Optional[str] = None,
                 persist: bool = True) -> None:
        self.store_path = store_path or DEFAULT_STORE_PATH
        self.persist = persist
        self._patterns: Dict[str, StoredPattern] = {}
        self._hooks: Dict[str, List[Callable[..., Any]]] = {}
        if persist:
            self._load()

    # -- persistence -------------------------------------------------- #
    def _load(self) -> None:
        try:
            if not os.path.exists(self.store_path):
                return
            with open(self.store_path, "r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        data = json.loads(line)
                        self._patterns[data.get("id", "")] = StoredPattern(
                            **{k: v for k, v in data.items()
                               if k in StoredPattern.__dataclass_fields__})
                    except Exception:
                        continue
        except Exception as exc:
            logger.debug("pattern store load failed: %s", exc)

    def _save_one(self, pattern: StoredPattern) -> None:
        if not self.persist:
            return
        try:
            parent = os.path.dirname(self.store_path)
            if parent and not os.path.isdir(parent):
                os.makedirs(parent, exist_ok=True)
            with open(self.store_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(pattern.to_dict()) + "\n")
        except Exception as exc:
            logger.debug("pattern store append failed: %s", exc)

    # -- store -------------------------------------------------------- #
    def add_pattern(
        self,
        name: str,
        description: str = "",
        pattern_type: str = "general",
        success_rate: float = 0.0,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> StoredPattern:
        pattern = StoredPattern(
            id=f"pattern_{uuid.uuid4().hex[:12]}", name=name,
            description=description, pattern_type=pattern_type,
            embedding=_tokenize(f"{name} {description}"),
            success_rate=float(success_rate or 0.0),
            metadata=dict(metadata or {}))
        self._patterns[pattern.id] = pattern
        self._save_one(pattern)
        return pattern

    def ingest_extractor_output(self, artifacts: List[Any]) -> List[StoredPattern]:
        """Wire extractor output into the store.

        Accepts dicts (``name``/``title``, ``description``/``content``,
        ``pattern_type``/``artifact_type``) or objects with those attributes.
        Non-pattern artifacts are stored as generic patterns; unparseable
        entries are skipped. Returns the stored patterns.
        """
        stored = []
        for art in artifacts or []:
            try:
                if isinstance(art, dict):
                    name = str(art.get("name", art.get("title", "")))
                    desc = art.get("description", art.get("content", ""))
                    ptype = str(art.get("pattern_type",
                                        art.get("artifact_type", "general")))
                    srate = float(art.get("success_rate",
                                          art.get("effectiveness_score", 0.0)) or 0.0)
                    meta = {k: v for k, v in art.items()
                            if k not in ("name", "title", "description", "content")}
                else:
                    name = str(getattr(art, "name", getattr(art, "title", "")))
                    desc = getattr(art, "description", getattr(art, "content", ""))
                    ptype = str(getattr(art, "pattern_type",
                                        getattr(art, "artifact_type", "general")))
                    srate = float(getattr(art, "success_rate",
                                          getattr(art, "effectiveness_score", 0.0)) or 0.0)
                    meta = dict(getattr(art, "metadata", {}) or {})
                if not name and not desc:
                    continue
                stored.append(self.add_pattern(
                    name or str(desc)[:60], str(desc), ptype, srate, meta))
            except Exception:
                continue
        return stored

    def get(self, pattern_id: str) -> Optional[StoredPattern]:
        return self._patterns.get(pattern_id)

    def search_similar(self, query: str, top_k: int = 5,
                       pattern_type: Optional[str] = None) -> List[Dict[str, Any]]:
        """Embedding-similarity (token-vector cosine) retrieval."""
        q = _tokenize(query)
        scored = []
        for p in self._patterns.values():
            if pattern_type and p.pattern_type != pattern_type:
                continue
            sim = _cosine(q, p.embedding or _tokenize(f"{p.name} {p.description}"))
            # Blend in historical success as a small prior.
            blended = 0.85 * sim + 0.15 * float(p.success_rate or 0.0)
            scored.append({"pattern": p, "similarity": round(sim, 4),
                           "score": round(blended, 4)})
        scored.sort(key=lambda r: -r["score"])
        return scored[:max(1, top_k)]

    # -- application hooks -------------------------------------------- #
    def register_hook(self, event: str, fn: Callable[..., Any]) -> None:
        """Register an application hook (``on_retrieve`` / ``on_apply``)."""
        self._hooks.setdefault(event, []).append(fn)

    def _fire(self, event: str, payload: Dict[str, Any]) -> None:
        for fn in self._hooks.get(event, []):
            try:
                fn(payload)
            except Exception as exc:
                logger.debug("pattern hook %s failed: %s", event, exc)

    def retrieve_and_apply(self, query: str, context: Optional[Dict[str, Any]] = None,
                           top_k: int = 3) -> Dict[str, Any]:
        """Retrieve similar patterns and fire application hooks.

        Fires ``on_retrieve`` with the ranked hits, then ``on_apply`` per
        applied pattern (usage_count incremented). Returns the applied list.
        """
        hits = self.search_similar(query, top_k=top_k)
        self._fire("on_retrieve", {"query": query, "hits": hits, "context": context})
        applied = []
        for hit in hits:
            pattern = hit["pattern"]
            try:
                pattern.usage_count += 1
            except Exception:
                pass
            payload = {"pattern": pattern.to_dict(), "similarity": hit["similarity"],
                       "context": context}
            self._fire("on_apply", payload)
            applied.append(payload)
        return {"query": query, "applied": applied, "count": len(applied)}

    def stats(self) -> Dict[str, Any]:
        return {"patterns": len(self._patterns),
                "hooks": {k: len(v) for k, v in self._hooks.items()}}


_default_repository: Optional[PatternRepository] = None


def get_pattern_repository(store_path: Optional[str] = None) -> PatternRepository:
    global _default_repository
    if _default_repository is None:
        _default_repository = PatternRepository(store_path=store_path)
    return _default_repository
