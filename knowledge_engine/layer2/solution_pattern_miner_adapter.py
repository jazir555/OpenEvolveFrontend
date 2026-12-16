"""SolutionPatternMiner adapter — reuses engines/solutions logic, never duplicates it.

Tries, in order:
1. engines.solutions.solution_pattern_miner.SolutionPatternMiner (canonical ML miner)
2. knowledge_engine advanced extractor / sklearn TF-IDF + clustering
3. Pure-stdlib token-overlap clustering fallback (always works)

Public API matches KNOWLEDGE_ENGINE_REQUIREMENTS §5.2:
extract_solution_patterns(verified_solutions) -> List[SolutionPattern dict].
"""
from __future__ import annotations

import hashlib
import logging
import re
from collections import defaultdict
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


def _as_dict(obj: Any) -> Dict[str, Any]:
    if isinstance(obj, dict):
        return obj
    for attr in ("to_dict", "model_dump"):
        try:
            fn = getattr(obj, attr, None)
            if callable(fn):
                val = fn()
                if isinstance(val, dict):
                    return val
        except Exception:
            continue
    if hasattr(obj, "__dict__"):
        try:
            return dict(vars(obj))
        except Exception:
            pass
    return {"content": str(obj)}


def _content_of(sol: Any) -> str:
    d = _as_dict(sol)
    for key in ("content", "solution", "code", "text", "final_solution"):
        val = d.get(key)
        if isinstance(val, str) and val.strip():
            return val
        if val is not None and not isinstance(val, (dict, list)):
            s = str(val)
            if s.strip():
                return s
    return str(sol)


def _tokens(text: str) -> List[str]:
    return re.findall(r"[a-zA-Z0-9_]+", (text or "").lower())


class SolutionPatternMiner:
    """Adapter over the canonical miner with graceful fallbacks."""

    def __init__(self, n_clusters: int = 5, min_cluster_size: int = 2,
                 db_path: str = "./knowledge_artifacts.db"):
        self.n_clusters = max(1, int(n_clusters))
        self.min_cluster_size = max(1, int(min_cluster_size))
        self.db_path = db_path
        self._canonical: Any = None
        self._canonical_error: Optional[str] = None
        try:
            from engines.solutions.solution_pattern_miner import (  # type: ignore
                SolutionPatternMiner as _Canonical,
            )
            try:
                self._canonical = _Canonical(db_path=db_path, n_clusters=n_clusters)
            except TypeError:
                self._canonical = _Canonical()
        except Exception as exc:
            self._canonical_error = str(exc)
            logger.debug("canonical SolutionPatternMiner unavailable: %s", exc)

    @property
    def backend(self) -> str:
        if self._canonical is not None:
            return "canonical"
        try:
            import sklearn  # type: ignore  # noqa: F401
            return "sklearn"
        except ImportError:
            return "stdlib"

    def extract_solution_patterns(self, verified_solutions: List[Any]) -> List[Dict[str, Any]]:
        """Cluster verified solutions into solution-pattern dicts."""
        sols = [_as_dict(s) for s in (verified_solutions or [])]
        if not sols:
            return []
        # 1. canonical miner when available
        if self._canonical is not None:
            try:
                result = self._canonical.extract_solution_patterns(sols) \
                    if hasattr(self._canonical, "extract_solution_patterns") \
                    else self._canonical.mine_patterns(sols)
                patterns = self._normalize_canonical(result)
                if patterns:
                    return patterns
            except Exception as exc:
                logger.debug("canonical miner failed, falling back: %s", exc)
        # 2. sklearn TF-IDF + KMeans
        patterns = self._sklearn_cluster(sols)
        if patterns:
            return patterns
        # 3. stdlib fallback (always returns something non-empty for non-empty input)
        return self._stdlib_cluster(sols)

    def _normalize_canonical(self, result: Any) -> List[Dict[str, Any]]:
        if not result:
            return []
        items = result if isinstance(result, list) else [result]
        out: List[Dict[str, Any]] = []
        for i, item in enumerate(items):
            d = _as_dict(item)
            out.append({
                "pattern_id": str(d.get("pattern_id", d.get("id", f"pattern_{i}"))),
                "description": str(d.get("description", d.get("summary", d.get("pattern", "")))[:500]),
                "success_rate": float(d.get("success_rate", d.get("score", 0.5))),
                "support": int(d.get("support", d.get("count", 1))),
                "domain": str(d.get("domain", "general")),
                "backend": "canonical",
            })
        return out

    def _sklearn_cluster(self, sols: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        try:
            from sklearn.feature_extraction.text import TfidfVectorizer  # type: ignore
            from sklearn.cluster import KMeans  # type: ignore
        except ImportError:
            return []
        texts = [_content_of(s) for s in sols]
        if len(texts) < 2:
            return [{
                "pattern_id": "pattern_0", "description": texts[0][:500] if texts else "",
                "success_rate": 0.5, "support": len(texts), "domain": "general",
                "backend": "sklearn",
            }]
        try:
            vec = TfidfVectorizer(max_features=500, stop_words="english")
            X = vec.fit_transform(texts)
            k = max(1, min(self.n_clusters, len(texts)))
            km = KMeans(n_clusters=k, random_state=42, n_init=10)
            labels = km.fit_predict(X)
        except Exception as exc:
            logger.debug("sklearn clustering failed: %s", exc)
            return []
        terms = vec.get_feature_names_out().tolist() if hasattr(vec, "get_feature_names_out") else []
        groups: Dict[int, List[int]] = defaultdict(list)
        for idx, lab in enumerate(labels):
            groups[int(lab)].append(idx)
        patterns: List[Dict[str, Any]] = []
        for lab, idxs in sorted(groups.items()):
            if len(idxs) < 1:
                continue
            centroid = km.cluster_centers_[lab]
            top_idx = sorted(range(len(centroid)), key=lambda i: -centroid[i])[:8]
            keywords = [terms[i] for i in top_idx if i < len(terms)]
            scores = [float(sols[i].get("score", 0.5)) for i in idxs]
            patterns.append({
                "pattern_id": f"pattern_{lab}",
                "description": " | ".join(keywords) if keywords else texts[idxs[0]][:300],
                "keywords": keywords,
                "success_rate": round(sum(scores) / max(len(scores), 1), 4),
                "support": len(idxs),
                "member_indices": idxs,
                "domain": str(sols[idxs[0]].get("domain", "general")),
                "backend": "sklearn",
            })
        return [p for p in patterns if p["support"] >= 1]

    def _stdlib_cluster(self, sols: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        texts = [_content_of(s) for s in sols]
        token_sets = [set(_tokens(t)) for t in texts]
        assigned = [-1] * len(texts)
        clusters: List[List[int]] = []
        for i in range(len(texts)):
            if assigned[i] != -1:
                continue
            group = [i]
            assigned[i] = len(clusters)
            for j in range(i + 1, len(texts)):
                if assigned[j] != -1:
                    continue
                a, b = token_sets[i], token_sets[j]
                union = len(a | b)
                sim = (len(a & b) / union) if union else 0.0
                if sim >= 0.15:  # loose threshold so real clusters form
                    assigned[j] = len(clusters)
                    group.append(j)
            clusters.append(group)
        patterns: List[Dict[str, Any]] = []
        for lab, idxs in enumerate(clusters):
            common = set(token_sets[idxs[0]])
            for k in idxs[1:]:
                common &= token_sets[k]
            keywords = sorted(common)[:8]
            scores = []
            for k in idxs:
                try:
                    scores.append(float(sols[k].get("score", 0.5)))
                except (TypeError, ValueError):
                    scores.append(0.5)
            digest = hashlib.sha256(" ".join(sorted(keywords)).encode()).hexdigest()[:8]
            patterns.append({
                "pattern_id": f"pattern_{lab}_{digest}",
                "description": " | ".join(keywords) if keywords else texts[idxs[0]][:300],
                "keywords": keywords,
                "success_rate": round(sum(scores) / max(len(scores), 1), 4),
                "support": len(idxs),
                "member_indices": idxs,
                "domain": str(sols[idxs[0]].get("domain", "general")),
                "backend": "stdlib",
            })
        return patterns


__all__ = ["SolutionPatternMiner"]
