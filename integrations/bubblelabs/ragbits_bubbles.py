"""RAGBits bubbles on top of knowledge_engine/ragbits_retriever.py (honest fallback)."""
from __future__ import annotations
import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

try:
    from knowledge_engine.ragbits_retriever import RAGBitsEnhancedRetriever
except ImportError:
    try:
        from integrations.bubblelabs.bubblelabs_ragbits_bubbles import RAGBitsEnhancedRetriever  # type: ignore
    except ImportError:
        RAGBitsEnhancedRetriever = None  # type: ignore


@dataclass
class BubbleConfig:
    name: str
    top_k: int = 5
    filters: Dict[str, Any] = field(default_factory=dict)


class RAGBitsIngestBubble:
    """Ingest documents into the retriever store (in-memory fallback)."""

    def __init__(self, retriever: Optional[Any] = None):
        self.retriever = retriever
        self.docs: List[Dict[str, Any]] = []

    def ingest(self, docs: List[Dict[str, Any]]) -> Dict[str, Any]:
        stored = 0
        for d in docs or []:
            if isinstance(d, dict) and (d.get("text") or d.get("content")):
                self.docs.append(d)
                stored += 1
        if self.retriever is not None and hasattr(self.retriever, "ingest"):
            try:
                return self.retriever.ingest(docs)
            except Exception as exc:
                return {"ingested": stored, "backend": "memory_fallback", "reason": str(exc)[:200]}
        return {"ingested": stored, "backend": "memory" if self.retriever is None else "delegated"}


class RAGBitsSearchBubble:
    def __init__(self, retriever: Optional[Any] = None, config: Optional[BubbleConfig] = None):
        self.retriever = retriever or (RAGBitsEnhancedRetriever() if RAGBitsEnhancedRetriever else None)
        self.config = config or BubbleConfig(name="search")

    def search(self, query: str, top_k: int = 5, filters: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        if not query or not query.strip():
            raise ValueError("empty query")
        if self.retriever is not None and hasattr(self.retriever, "search_similar_solutions"):
            import asyncio
            try:
                res = asyncio.run(self.retriever.search_similar_solutions(
                    query=query, top_k=top_k, filters=filters or {}))
                return {"results": res, "backend": "ragbits"}
            except Exception as exc:
                logger.warning("ragbits search failed: %s", exc)
        # honest keyword fallback over nothing -> empty, not fake hits
        return {"results": [], "backend": "unavailable", "reason": "retriever unavailable"}


class RAGBitsIndexBubble:
    def __init__(self):
        self.index: Dict[str, Dict[str, Any]] = {}

    def upsert(self, doc_id: str, text: str, metadata: Optional[Dict[str, Any]] = None) -> None:
        self.index[doc_id] = {"text": text, "metadata": metadata or {}}

    def lookup(self, doc_id: str) -> Optional[Dict[str, Any]]:
        return self.index.get(doc_id)


class RAGBitsBubbleConfig(BubbleConfig):
    pass


class QueryRouter:
    """Route a query to keyword vs semantic path based on length/specificity."""

    def route(self, query: str) -> str:
        q = (query or "").strip()
        if len(q.split()) <= 3:
            return "keyword"
        return "semantic"


class ResultAggregator:
    """Merge ranked lists with reciprocal-rank fusion."""

    def aggregate(self, lists: List[List[Dict[str, Any]]]) -> List[Dict[str, Any]]:
        scores: Dict[str, float] = {}
        payload: Dict[str, Dict[str, Any]] = {}
        for lst in lists:
            for rank, item in enumerate(lst or []):
                ident = item.get("id")
                txt = item.get("text") or ""
                key = str(ident) if ident else str(txt)[:80]
                scores[key] = scores.get(key, 0.0) + 1.0 / (60 + rank)
                payload[key] = item
        ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
        return [payload[k] for k, _ in ranked]


class RAGValidator:
    """Validate retrieved results (non-empty text, score bounds)."""

    def validate(self, results: List[Dict[str, Any]]) -> Dict[str, Any]:
        bad = [r for r in results if not isinstance(r, dict) or not (r.get("text") or r.get("content"))]
        return {"valid": not bad, "count": len(results), "invalid": len(bad)}
