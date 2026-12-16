"""Embedding orchestration with artifact-specific handling + safe fallbacks.

Priority: sentence-transformers (if installed) -> sklearn TF-IDF hashing ->
stdlib hashlib-based pseudo-embeddings (deterministic, always available).
Artifact type prefixes the text so solution_pattern vs critique_insight embed
differently even for identical bodies (§7.2 artifact-specific embeddings).
"""
from __future__ import annotations

import hashlib
import logging
import math
import re
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


def _tokens(text: str) -> List[str]:
    return re.findall(r"[a-zA-Z0-9_]+", (text or "").lower())


def _hash_embedding(text: str, dim: int = 384) -> List[float]:
    """Deterministic pseudo-embedding from SHA-256 chains (fallback only)."""
    out: List[float] = []
    counter = 0
    while len(out) < dim:
        digest = hashlib.sha256(f"{text}#{counter}".encode()).digest()
        for byte in digest:
            out.append((byte / 127.5) - 1.0)
            if len(out) >= dim:
                break
        counter += 1
    norm = math.sqrt(sum(x * x for x in out)) or 1.0
    return [x / norm for x in out]


class EmbeddingOrchestrator:
    """Pluggable embedding backend: 'auto' | 'sentence_transformers' | 'tfidf' | 'hash'."""

    def __init__(self, backend: str = "auto", dim: int = 384,
                 model_name: str = "all-MiniLM-L6-v2"):
        self.requested_backend = backend
        self.dim = int(dim)
        self.model_name = model_name
        self.active_backend = "hash"
        self._model: Any = None
        self._vectorizer: Any = None
        self._cache: Dict[str, List[float]] = {}
        self._init_backend()

    def _init_backend(self) -> None:
        want = self.requested_backend
        if want in ("auto", "sentence_transformers"):
            try:
                from sentence_transformers import SentenceTransformer  # type: ignore
                self._model = SentenceTransformer(self.model_name)
                try:
                    self.dim = int(self._model.get_sentence_embedding_dimension())
                except Exception:
                    pass
                self.active_backend = "sentence_transformers"
                return
            except Exception as exc:
                logger.debug("sentence-transformers unavailable: %s", exc)
                if want == "sentence_transformers":
                    logger.warning("falling back to tfidf/hash embeddings")
        if want in ("auto", "tfidf"):
            try:
                from sklearn.feature_extraction.text import HashingVectorizer  # type: ignore
                self._vectorizer = HashingVectorizer(n_features=self.dim, alternate_sign=False)
                self.active_backend = "tfidf"
                return
            except Exception as exc:
                logger.debug("sklearn unavailable: %s", exc)
        self.active_backend = "hash"

    def _key(self, artifact_type: str, text: str) -> str:
        return hashlib.sha256(f"{artifact_type}||{text}".encode()).hexdigest()

    def embed(self, text: str, artifact_type: str = "general") -> List[float]:
        prefixed = f"[{artifact_type}] {text or ''}"
        key = self._key(artifact_type, text or "")
        if key in self._cache:
            return self._cache[key]
        vec: Optional[List[float]] = None
        if self.active_backend == "sentence_transformers" and self._model is not None:
            try:
                import numpy as np  # type: ignore
                arr = self._model.encode([prefixed], normalize_embeddings=True)
                vec = [float(x) for x in np.asarray(arr[0]).tolist()]
            except Exception as exc:
                logger.debug("st embed failed, falling back: %s", exc)
                self.active_backend = "tfidf" if self._vectorizer is not None else "hash"
        if vec is None and self.active_backend == "tfidf" and self._vectorizer is not None:
            try:
                import numpy as np  # type: ignore
                mat = self._vectorizer.transform([prefixed])
                arr = np.asarray(mat.todense())[0]
                norm = float(np.linalg.norm(arr)) or 1.0
                vec = (arr / norm).tolist()
            except Exception as exc:
                logger.debug("tfidf embed failed, using hash: %s", exc)
                self.active_backend = "hash"
        if vec is None:
            vec = _hash_embedding(prefixed, self.dim)
        self._cache[key] = vec
        return vec

    def embed_artifact(self, artifact: Dict[str, Any]) -> List[float]:
        atype = str(artifact.get("type", "general"))
        content = artifact.get("content", "")
        text = content if isinstance(content, str) else str(content)
        return self.embed(text, artifact_type=atype)

    def similarity(self, a: List[float], b: List[float]) -> float:
        if not a or not b or len(a) != len(b):
            return 0.0
        dot = sum(x * y for x, y in zip(a, b))
        na = math.sqrt(sum(x * x for x in a)) or 1.0
        nb = math.sqrt(sum(y * y for y in b)) or 1.0
        return max(-1.0, min(1.0, dot / (na * nb)))

    def search(self, query: str, artifacts: List[Dict[str, Any]], top_k: int = 5,
               artifact_type: Optional[str] = None) -> List[Dict[str, Any]]:
        q = self.embed(query, artifact_type=artifact_type or "general")
        scored = []
        for art in artifacts:
            if artifact_type and art.get("type") != artifact_type:
                continue
            v = self.embed_artifact(art)
            text = str(art.get("content", ""))
            kw = len(set(_tokens(query)) & set(_tokens(text))) / max(
                len(set(_tokens(query)) | set(_tokens(text))), 1)
            hint = 0.0
            scored.append({
                "artifact": art,
                "score": round(0.7 * self.similarity(q, v) + 0.3 * kw + hint, 4),
            })
        scored.sort(key=lambda s: -s["score"])
        return scored[: max(1, int(top_k))]


__all__ = ["EmbeddingOrchestrator"]
