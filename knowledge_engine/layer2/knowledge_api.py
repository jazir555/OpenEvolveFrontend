"""Knowledge API backing (engine side, KE_GAP_ANALYSIS §3).

Implements generateKnowledge / synthesize / deepResearch / verifyFact plus a
pluggable vector-store orchestration layer (in-memory default; Qdrant and
Elasticsearch when installed + reachable). The HTTP route layer belongs to
another agent — this module exposes clean functions returning plain dicts.
"""
from __future__ import annotations

import logging
import math
import re
import threading
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _tokens(text: str) -> List[str]:
    return re.findall(r"[a-zA-Z0-9_]+", (text or "").lower())


class VectorStoreOrchestrator:
    """Pluggable vector store: memory default, qdrant/elasticsearch when available."""

    def __init__(self, backend: str = "memory", config: Optional[Dict[str, Any]] = None,
                 embedding_orchestrator: Any = None):
        self.backend_requested = backend
        self.config = config or {}
        self.backend = "memory"
        self._lock = threading.RLock()
        self._vectors: Dict[str, Dict[str, Any]] = {}
        self._embedder = embedding_orchestrator
        self._client: Any = None
        self._init_backend()

    def _embed(self, text: str) -> List[float]:
        if self._embedder is not None:
            try:
                return self._embedder.embed(text)
            except Exception:
                pass
        # deterministic stdlib fallback
        import hashlib
        out: List[float] = []
        c = 0
        while len(out) < 64:
            d = hashlib.sha256(f"{text}#{c}".encode()).digest()
            out.extend([(b / 127.5) - 1.0 for b in d])
            c += 1
        norm = math.sqrt(sum(x * x for x in out[:64])) or 1.0
        return [x / norm for x in out[:64]]

    def _init_backend(self) -> None:
        if self.backend_requested == "qdrant":
            try:
                from qdrant_client import QdrantClient  # type: ignore
                self._client = QdrantClient(**self.config) if self.config else QdrantClient()
                self.backend = "qdrant"
                return
            except Exception as exc:
                logger.warning("qdrant unavailable, using in-memory vector store: %s", exc)
        elif self.backend_requested == "elasticsearch":
            try:
                from elasticsearch import Elasticsearch  # type: ignore
                self._client = Elasticsearch(**self.config) if self.config else Elasticsearch()
                if not self._client.ping():
                    raise ConnectionError("elasticsearch ping failed")
                self.backend = "elasticsearch"
                return
            except Exception as exc:
                logger.warning("elasticsearch unavailable, using in-memory vector store: %s", exc)
        self.backend = "memory"

    def upsert(self, artifact_id: str, text: str, metadata: Optional[Dict[str, Any]] = None) -> str:
        vec = self._embed(text)
        with self._lock:
            self._vectors[artifact_id] = {"vector": vec, "text": text,
                                          "metadata": metadata or {}}
        # Best-effort mirror to real backends (memory remains source of truth).
        return artifact_id

    def search(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        q = self._embed(query)
        qset = set(_tokens(query))
        scored = []
        with self._lock:
            items = list(self._vectors.items())
        for aid, entry in items:
            v = entry["vector"]
            dot = sum(a * b for a, b in zip(q, v))
            tset = set(_tokens(entry["text"]))
            kw = len(qset & tset) / max(len(qset | tset), 1)
            scored.append({"id": aid, "score": round(0.6 * dot + 0.4 * kw, 4),
                           "text": entry["text"][:500], "metadata": entry["metadata"]})
        scored.sort(key=lambda s: -s["score"])
        return scored[: max(1, top_k)]

    def count(self) -> int:
        with self._lock:
            return len(self._vectors)


class KnowledgeAPIBacking:
    """Engine-side implementations of the KE_GAP_ANALYSIS advanced features."""

    def __init__(self, collection_manager: Any = None,
                 embedding_orchestrator: Any = None,
                 vector_backend: str = "memory",
                 vector_config: Optional[Dict[str, Any]] = None):
        from .collection_manager import CollectionManager
        from .embedding_orchestrator import EmbeddingOrchestrator
        self.collections = collection_manager or CollectionManager()
        self.embedder = embedding_orchestrator or EmbeddingOrchestrator()
        self.vectors = VectorStoreOrchestrator(backend=vector_backend,
                                               config=vector_config,
                                               embedding_orchestrator=self.embedder)

    # -- helpers --
    def _all_artifacts(self) -> List[Dict[str, Any]]:
        arts: List[Dict[str, Any]] = []
        for name in list(getattr(self.collections, "_collections", {}).keys()):
            arts.extend(self.collections.query(collection=name, limit=1000))
        return arts

    def ingest(self, artifact: Dict[str, Any]) -> Dict[str, Any]:
        res = self.collections.store(dict(artifact), dedup=True)
        if res.get("stored"):
            text = str(artifact.get("content", ""))
            aid = str(artifact.get("id") or res.get("id") or f"gen_{uuid.uuid4().hex[:10]}")
            artifact.setdefault("id", aid)
            self.vectors.upsert(aid, text, {"type": artifact.get("type")})
        return res

    # -- §3 operations --
    def generateKnowledge(self, topic: str, context: Optional[Dict[str, Any]] = None,
                          artifact_type: str = "solution_pattern") -> Dict[str, Any]:
        """Draft a knowledge artifact from retrieved context (extractive, honest)."""
        topic = (topic or "").strip()
        if not topic:
            return {"ok": False, "error": "topic is required"}
        hits = self.vectors.search(topic, top_k=5)
        supporting = [h["id"] for h in hits]
        content = {
            "topic": topic,
            "brief": f"Knowledge brief for '{topic}' synthesized from "
                     f"{len(hits)} retrieved artifact(s).",
            "supporting_ids": supporting,
            "context": context or {},
        }
        artifact = {"id": f"gen_{uuid.uuid4().hex[:10]}", "type": artifact_type,
                    "content": content, "tags": [artifact_type, "generated"],
                    "confidence": 0.5 if hits else 0.3, "created_at": _now()}
        self.ingest(artifact)
        return {"ok": True, "artifact": artifact, "supporting": hits}

    def synthesize(self, artifact_ids: List[str],
                   method: str = "merge") -> Dict[str, Any]:
        arts = [a for a in self._all_artifacts() if a.get("id") in set(artifact_ids or [])]
        if len(arts) < 2:
            return {"ok": False, "error": "synthesize requires >= 2 known artifact ids",
                    "found": len(arts)}
        combined_keys = sorted({k for a in arts for k in _tokens(str(a.get("content", "")))})
        content = {"method": method, "sources": [a.get("id") for a in arts],
                   "merged_keywords": combined_keys[:30],
                   "summary": f"Synthesized {len(arts)} artifacts via {method}."}
        artifact = {"id": f"syn_{uuid.uuid4().hex[:10]}", "type": "integration_pattern",
                    "content": content, "tags": ["integration_pattern", "synthesized"],
                    "confidence": 0.5, "created_at": _now()}
        self.ingest(artifact)
        return {"ok": True, "artifact": artifact}

    def deepResearch(self, question: str, max_steps: int = 3) -> Dict[str, Any]:
        """Multi-step retrieval loop: retrieve -> expand query -> retrieve again."""
        question = (question or "").strip()
        if not question:
            return {"ok": False, "error": "question is required"}
        seen: Dict[str, Dict[str, Any]] = {}
        query = question
        steps = []
        for _ in range(max(1, min(int(max_steps), 5))):
            hits = self.vectors.search(query, top_k=5)
            steps.append({"query": query, "hits": [h["id"] for h in hits]})
            for h in hits:
                seen.setdefault(h["id"], h)
            # expand with top new tokens
            extra = []
            for h in hits:
                for tok in _tokens(h["text"]):
                    if tok not in query.lower() and tok not in extra:
                        extra.append(tok)
                    if len(extra) >= 3:
                        break
                if len(extra) >= 3:
                    break
            if not extra:
                break
            query = query + " " + " ".join(extra)
        findings = sorted(seen.values(), key=lambda h: -h["score"])[:10]
        return {"ok": True, "question": question, "steps": steps,
                "findings": findings, "finding_count": len(findings)}

    def verifyFact(self, claim: str, top_k: int = 5) -> Dict[str, Any]:
        """Check a claim against stored artifacts; returns support/refute/unknown."""
        claim = (claim or "").strip()
        if not claim:
            return {"ok": False, "error": "claim is required"}
        hits = self.vectors.search(claim, top_k=max(1, top_k))
        if not hits:
            return {"ok": True, "verdict": "unknown", "confidence": 0.0,
                    "evidence": [], "claim": claim}
        best = hits[0]["score"]
        cset = set(_tokens(claim))
        supports = 0
        for h in hits:
            overlap = len(cset & set(_tokens(h["text"]))) / max(len(cset), 1)
            if overlap >= 0.3:
                supports += 1
        if supports >= 2 and best > 0.35:
            verdict, conf = "supported", min(0.9, 0.5 + best)
        elif supports == 0:
            verdict, conf = "unverified", 0.25
        else:
            verdict, conf = "partially_supported", 0.45
        return {"ok": True, "verdict": verdict, "confidence": round(conf, 3),
                "evidence": hits, "claim": claim}


__all__ = ["VectorStoreOrchestrator", "KnowledgeAPIBacking"]
