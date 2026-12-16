"""OpenEvolve shared helpers (top-level, dependency-free + optional numpy)."""
from __future__ import annotations

import hashlib
import json
import math
import re
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, Iterator, List, Sequence


def utcnow_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def new_id(prefix: str = "oe") -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


def stable_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="ignore")).hexdigest()


def chunk_text(text: str, max_chars: int = 4000, overlap: int = 200) -> List[str]:
    """Split text into overlapping chunks (defensive: never returns empty for non-empty input)."""
    if not text:
        return []
    text = str(text)
    chunks: List[str] = []
    start = 0
    step = max(1, max_chars - overlap)
    while start < len(text):
        chunks.append(text[start:start + max_chars])
        start += step
    return chunks


def tokenize(text: str) -> List[str]:
    return re.findall(r"[a-zA-Z0-9_]+", (text or "").lower())


def keyword_score(query: str, doc: str) -> float:
    """Jaccard-ish overlap score in [0, 1] between query and doc token sets."""
    q, d = set(tokenize(query)), set(tokenize(doc))
    if not q or not d:
        return 0.0
    return len(q & d) / len(q | d)


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return max(-1.0, min(1.0, dot / (na * nb)))


def safe_json_loads(payload: str, default: Any = None) -> Any:
    try:
        return json.loads(payload)
    except Exception:
        return default


def safe_json_dumps(obj: Any) -> str:
    try:
        return json.dumps(obj, ensure_ascii=False, default=str)
    except Exception:
        return "{}"


@contextmanager
def timed() -> Iterator[Dict[str, Any]]:
    """Usage: with timed() as t: ...; t['elapsed_ms'] available after."""
    state: Dict[str, Any] = {"started": time.time(), "elapsed_ms": 0.0}
    try:
        yield state
    finally:
        state["elapsed_ms"] = (time.time() - state["started"]) * 1000.0


def clamp(value: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, value))


def merge_dicts(*dicts: Dict[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for d in dicts:
        if isinstance(d, dict):
            out.update(d)
    return out


def batch(iterable: Iterable[Any], size: int) -> Iterator[List[Any]]:
    buf: List[Any] = []
    for item in iterable:
        buf.append(item)
        if len(buf) >= size:
            yield buf
            buf = []
    if buf:
        yield buf


__all__ = [
    "utcnow_iso",
    "new_id",
    "stable_hash",
    "chunk_text",
    "tokenize",
    "keyword_score",
    "cosine_similarity",
    "safe_json_loads",
    "safe_json_dumps",
    "timed",
    "clamp",
    "merge_dicts",
    "batch",
]
