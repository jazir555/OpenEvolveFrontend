"""Quality → Gauntlet trigger layer + gauntlet effectiveness analytics.

Gap 5.1/5.2/5.5/INT.4: formal Coherence/Completeness gauntlet hooks and a
quality→gauntlet trigger that auto re-decomposes on quality failure.
Gap GAUNTLET_TODO §2.2/3.1 (engine side only): trend/anomaly/predictive
selection helpers operating on gauntlet history records — no service wiring.

All gauntlet_manager calls are defensive (try/except import + call) so this
module works with or without the manager/crewai/knowledge extras.
"""
from __future__ import annotations

import logging
import math
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional

logger = logging.getLogger(__name__)


def _get_gauntlet_manager():
    try:
        from gauntlet_manager import GauntletManager  # type: ignore
        return GauntletManager()
    except Exception as exc:
        logger.debug("gauntlet_manager unavailable: %s", exc)
        return None


def _quality_score(quality_result: Any) -> float:
    try:
        if isinstance(quality_result, dict):
            for key in ("overall_score", "score", "quality_score"):
                if key in quality_result:
                    return float(quality_result[key])
            scores = quality_result.get("scores", {})
            if isinstance(scores, dict) and scores:
                return float(sum(float(v) for v in scores.values()) / len(scores))
            return 0.0
        for attr in ("overall_score", "score"):
            v = getattr(quality_result, attr, None)
            if v is not None:
                return float(v)
    except Exception:
        pass
    return 0.0


def coherence_hook(content: Any, threshold: float = 0.7) -> Dict[str, Any]:
    """Formal Coherence gauntlet hook (Gap 5.x).

    Calls into gauntlet_manager defensively; falls back to a deterministic
    transition-based coherence estimate. Returns ``{passed, score, method}``.
    """
    text = content if isinstance(content, str) else str(
        getattr(content, "final_content", getattr(content, "solution_content", content)))
    try:
        manager = _get_gauntlet_manager()
        if manager is not None and hasattr(manager, "execute_gauntlet"):
            result = manager.execute_gauntlet("coherence", {"content": text})
            score = _quality_score(result)
            return {"passed": score >= threshold, "score": score, "method": "gauntlet_manager"}
    except Exception as exc:
        logger.debug("coherence gauntlet call failed: %s", exc)
    # Deterministic fallback: paragraph transition density.
    try:
        paras = [p for p in str(text).split("\n\n") if p.strip()]
        if len(paras) < 2:
            score = 0.6 if str(text).strip() else 0.0
        else:
            transitions = ("however", "therefore", "thus", "because", "since",
                           "furthermore", "moreover", "consequently", "first",
                           "second", "finally", "next", "then")
            lowered = str(text).lower()
            hits = sum(1 for t in transitions if t in lowered)
            score = min(1.0, 0.5 + 0.1 * hits)
        return {"passed": score >= threshold, "score": round(score, 4), "method": "fallback"}
    except Exception as exc:
        return {"passed": False, "score": 0.0, "method": "error", "error": str(exc)}


def completeness_hook(
    content: Any,
    required_elements: Optional[List[str]] = None,
    threshold: float = 0.7,
) -> Dict[str, Any]:
    """Formal Completeness gauntlet hook (Gap 5.x).

    Checks coverage of ``required_elements`` in the content (defensive
    gauntlet_manager call first, deterministic coverage fallback).
    """
    required = list(required_elements or [])
    text = content if isinstance(content, str) else str(
        getattr(content, "final_content", getattr(content, "solution_content", content)))
    try:
        manager = _get_gauntlet_manager()
        if manager is not None and hasattr(manager, "execute_gauntlet"):
            result = manager.execute_gauntlet(
                "completeness", {"content": text, "required": required})
            score = _quality_score(result)
            return {"passed": score >= threshold, "score": score,
                    "method": "gauntlet_manager"}
    except Exception as exc:
        logger.debug("completeness gauntlet call failed: %s", exc)
    try:
        if not required:
            score = 1.0 if str(text).strip() else 0.0
        else:
            lowered = str(text).lower()
            hits = sum(1 for el in required if str(el).lower() in lowered)
            score = hits / len(required)
        return {"passed": score >= threshold, "score": round(score, 4),
                "method": "fallback",
                "covered": hits if required else 0, "total": len(required)}
    except Exception as exc:
        return {"passed": False, "score": 0.0, "method": "error", "error": str(exc)}


def quality_to_gauntlet_trigger(
    quality_result: Any,
    solution: Any = None,
    quality_threshold: float = 0.7,
    redecompose_fn: Optional[Callable[..., Any]] = None,
    required_elements: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Route a quality result to gauntlet hooks; auto re-decompose on failure.

    Runs coherence + completeness hooks, then if the quality score (or any
    hook) is below ``quality_threshold`` invokes ``redecompose_fn`` (when
    provided) to re-decompose. Returns a dict with ``triggered``,
    ``hooks``, ``redecomposed`` and ``recomposition`` payload.
    """
    score = _quality_score(quality_result)
    hooks = {
        "coherence": coherence_hook(solution if solution is not None else quality_result),
        "completeness": completeness_hook(
            solution if solution is not None else quality_result, required_elements),
    }
    failed = score < quality_threshold or not all(
        h.get("passed", False) for h in hooks.values())
    out: Dict[str, Any] = {"triggered": failed, "quality_score": score,
                           "hooks": hooks, "redecomposed": False,
                           "recomposition": None}
    if failed and redecompose_fn is not None:
        try:
            out["recomposition"] = redecompose_fn(
                solution=solution, quality_result=quality_result, hooks=hooks)
            out["redecomposed"] = True
        except Exception as exc:
            out["recomposition"] = {"error": str(exc)}
    return out


# --------------------------------------------------------------------------- #
# Gauntlet effectiveness analytics over history records (engine side only)
# --------------------------------------------------------------------------- #
def _history_scores(records: List[Dict[str, Any]]) -> List[float]:
    scores = []
    for r in records or []:
        try:
            if isinstance(r, dict):
                for key in ("score", "quality_score", "overall_score", "pass_rate"):
                    if key in r:
                        scores.append(float(r[key]))
                        break
                else:
                    if r.get("passed") is not None:
                        scores.append(1.0 if r.get("passed") else 0.0)
        except Exception:
            continue
    return scores


def analyze_trends(history: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Trend analysis over gauntlet history records (GAUNTLET_TODO §2.2)."""
    scores = _history_scores(history)
    if not scores:
        return {"trend": "unknown", "count": 0}
    n = len(scores)
    half = max(1, n // 2)
    recent = sum(scores[-half:]) / len(scores[-half:])
    older = sum(scores[:half]) / len(scores[:half])
    delta = recent - older
    trend = "improving" if delta > 0.05 else ("declining" if delta < -0.05 else "stable")
    return {"trend": trend, "count": n, "recent_mean": round(recent, 4),
            "older_mean": round(older, 4), "delta": round(delta, 4)}


def detect_anomalies(
    history: List[Dict[str, Any]], z_threshold: float = 2.0
) -> Dict[str, Any]:
    """Anomaly detection over gauntlet history (z-score; GAUNTLET_TODO §2.2)."""
    scores = _history_scores(history)
    if len(scores) < 3:
        return {"anomalies": [], "count": len(scores)}
    mean = sum(scores) / len(scores)
    var = sum((s - mean) ** 2 for s in scores) / len(scores)
    std = math.sqrt(var) if var > 0 else 0.0
    anomalies = []
    for i, s in enumerate(scores):
        z = ((s - mean) / std) if std > 0 else 0.0
        if abs(z) >= z_threshold:
            anomalies.append({"index": i, "score": s, "z": round(z, 3)})
    return {"anomalies": anomalies, "count": len(scores),
            "mean": round(mean, 4), "std": round(std, 4)}


def predictive_gauntlet_selection(
    history_by_gauntlet: Dict[str, List[Dict[str, Any]]],
    candidate_gauntlets: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Predictive selection: rank gauntlets by historical failure-find rate.

    Gauntlets that historically surface the most failures (lowest pass rate
    with enough samples) rank first — they are the most informative to run
    next. Pure history-records computation; no service wiring.
    """
    ranking = []
    for name, records in (history_by_gauntlet or {}).items():
        if candidate_gauntlets is not None and name not in candidate_gauntlets:
            continue
        scores = _history_scores(records)
        if not scores:
            continue
        fail_rate = 1.0 - (sum(scores) / len(scores))
        ranking.append({"gauntlet": name, "failure_rate": round(fail_rate, 4),
                        "samples": len(scores)})
    ranking.sort(key=lambda r: (-r["failure_rate"], -r["samples"]))
    return {"ranking": ranking,
            "recommended": ranking[0]["gauntlet"] if ranking else None,
            "generated_at": datetime.now().isoformat()}


def analyze_gauntlet_effectiveness(
    history_by_gauntlet: Dict[str, List[Dict[str, Any]]],
) -> Dict[str, Any]:
    """Combined effectiveness report: trends + anomalies + selection."""
    per_gauntlet = {}
    for name, records in (history_by_gauntlet or {}).items():
        per_gauntlet[name] = {
            "trends": analyze_trends(records),
            "anomalies": detect_anomalies(records),
        }
    return {"per_gauntlet": per_gauntlet,
            "selection": predictive_gauntlet_selection(history_by_gauntlet)}
