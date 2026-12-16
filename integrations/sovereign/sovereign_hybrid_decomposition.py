"""Hybrid decomposition: semantic + dependency + complexity fusion."""
from __future__ import annotations
import re
from typing import Any, Dict, List, Optional


def _keywords(text: str) -> set:
    return set(re.findall(r"[a-z]{3,}", text.lower()))


class HybridDecomposition:
    """Merge semantic / dependency / complexity strategies with weights."""

    STRATEGIES = ("semantic", "dependency", "complexity")

    def __init__(self, weights: Optional[Dict[str, float]] = None, max_sub_problems: int = 8):
        w = weights or {"semantic": 0.4, "dependency": 0.35, "complexity": 0.25}
        total = sum(w.values()) or 1.0
        self.weights = {k: v / total for k, v in w.items()}
        self.max_sub_problems = max_sub_problems

    def decompose(self, problem: str, **_: Any) -> Dict[str, Any]:
        text = str(problem or "").strip()
        if not text:
            return {"strategy": "hybrid", "sub_problems": [], "scores": {}}
        sem = self._semantic(text)
        dep = self._dependency(text)
        com = self._complexity(text)
        fused = self._fuse(sem, dep, com)
        return {
            "strategy": "hybrid",
            "sub_problems": fused[: self.max_sub_problems],
            "scores": {"semantic": len(sem), "dependency": len(dep), "complexity": len(com)},
            "weights": self.weights,
        }

    def _semantic(self, text: str) -> List[Dict[str, Any]]:
        parts = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
        out = []
        for i, p in enumerate(parts):
            kw = _keywords(p)
            score = min(1.0, 0.3 + 0.1 * len(kw))
            out.append({"description": p, "score": score, "kind": "semantic", "idx": i})
        return out

    def _dependency(self, text: str) -> List[Dict[str, Any]]:
        markers = ["first", "then", "after", "next", "finally", "and then", "before"]
        chunks = re.split(r"(?<=[.!?;])\s+", text)
        out = []
        for i, c in enumerate(chunks):
            dep = any(m in c.lower() for m in markers)
            out.append({"description": c.strip(), "score": 0.8 if dep else 0.4,
                        "kind": "dependency", "idx": i, "has_marker": dep})
        return [c for c in out if c["description"]]

    def _complexity(self, text: str) -> List[Dict[str, Any]]:
        words = text.split()
        n = max(1, len(words))
        # longer text -> more, finer sub-problems
        k = max(1, min(self.max_sub_problems, n // 25 + 1))
        size = max(1, n // k)
        out = []
        for i in range(k):
            chunk = " ".join(words[i * size:(i + 1) * size])
            if chunk:
                out.append({"description": chunk, "score": min(1.0, len(chunk.split()) / 40.0),
                            "kind": "complexity", "idx": i})
        return out

    def _fuse(self, *groups: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        scored: Dict[str, float] = {}
        text_of: Dict[str, str] = {}
        for grp in groups:
            for item in grp:
                key = item["description"][:220]
                w = self.weights.get(item["kind"], 1 / 3)
                scored[key] = scored.get(key, 0.0) + w * float(item.get("score", 0.5))
                text_of[key] = item["description"]
        ranked = sorted(scored.items(), key=lambda kv: kv[1], reverse=True)
        out = []
        for i, (key, score) in enumerate(ranked):
            out.append({"id": f"sub_1.{i + 1}", "description": text_of[key],
                        "dependencies": [f"sub_1.{i}"] if i else [],
                        "fusion_score": round(score, 3)})
        return out or [{"id": "sub_1.1", "description": k, "dependencies": []} for k in text_of]
