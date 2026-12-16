"""Learning integration hooks: DecomposerUpdater, GauntletUpdater, FailureModelTrainer.

Per KE_REQUIREMENTS §7.4 — consume build_knowledge_base_update() payloads and
produce concrete config/recommendation deltas for downstream components.
All hooks are pure-data (no network) so engine tests stay green offline.
"""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
from typing import Any, Dict, List


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class DecomposerUpdater:
    """Turn solution patterns + mappings into decomposer guidance."""

    def build_update(self, kb_update: Dict[str, Any]) -> Dict[str, Any]:
        arts = kb_update.get("artifacts", []) if isinstance(kb_update, dict) else []
        patterns = [a for a in arts if a.get("type") == "solution_pattern"]
        mappings = [a for a in arts if a.get("type") == "problem_solution_mapping"]
        keyword_votes: Counter = Counter()
        for pat in patterns:
            content = pat.get("content", {})
            kws = content.get("keywords", content.get("patterns", []))
            if isinstance(kws, list):
                keyword_votes.update([str(k) for k in kws])
        return {
            "updated_at": _now(),
            "pattern_count": len(patterns),
            "mapping_count": len(mappings),
            "preferred_keywords": [k for k, _ in keyword_votes.most_common(10)],
            "decomposition_hints": [
                f"prefer pattern '{k}' ({c} votes)" for k, c in keyword_votes.most_common(5)
            ],
            "applied": False,  # engine/service layer flips this after applying
        }


class GauntletUpdater:
    """Turn effectiveness data into gauntlet config deltas."""

    def build_update(self, kb_update: Dict[str, Any]) -> Dict[str, Any]:
        arts = kb_update.get("artifacts", []) if isinstance(kb_update, dict) else []
        eff = [a for a in arts if a.get("type") == "gauntlet_effectiveness"]
        critiques = [a for a in arts if a.get("type") == "critique_insight"]
        deltas: List[Dict[str, Any]] = []
        for art in eff:
            content = art.get("content", {})
            rate = float(content.get("flaw_detection_rate", 0.0))
            gid = str(content.get("gauntlet_id", "default"))
            if rate < 0.1:
                deltas.append({"gauntlet_id": gid, "action": "tighten",
                               "reason": f"low detection rate {rate}"})
            elif rate > 2.0:
                deltas.append({"gauntlet_id": gid, "action": "review_thresholds",
                               "reason": f"very high finding volume {rate}"})
        if critiques and not eff:
            deltas.append({"gauntlet_id": "default", "action": "add_checks",
                           "reason": f"{len(critiques)} critique insights without gauntlet coverage"})
        return {"updated_at": _now(), "deltas": deltas, "applied": False}


class FailureModelTrainer:
    """Aggregate failure learnings into risk-model training rows."""

    def build_training_rows(self, kb_update: Dict[str, Any]) -> Dict[str, Any]:
        arts = kb_update.get("artifacts", []) if isinstance(kb_update, dict) else []
        failures = [a for a in arts if a.get("type") == "failure_learning"]
        rows: List[Dict[str, Any]] = []
        for art in failures:
            content = art.get("content", {})
            learnings = content.get("learnings", [])
            items = learnings if isinstance(learnings, list) else [learnings]
            for item in items:
                text = item if isinstance(item, str) else str(
                    item.get("error", item.get("lesson", "")))
                if text.strip():
                    rows.append({"text": text[:500], "label": "failure",
                                 "source": art.get("id", "")})
        return {
            "updated_at": _now(),
            "row_count": len(rows),
            "rows": rows,
            "model_note": "rows ready for sklearn/logistic risk-model fine-tuning",
        }


class ProcessOptimizerBridge:
    """Summarize resource/dependency artifacts into optimization suggestions."""

    def build_suggestions(self, kb_update: Dict[str, Any]) -> Dict[str, Any]:
        arts = kb_update.get("artifacts", []) if isinstance(kb_update, dict) else []
        suggestions = []
        for art in arts:
            if art.get("type") == "resource_utilization":
                suggestions.append("review resource hotspots from utilization artifact "
                                   f"{art.get('id')}")
            if art.get("type") == "dependency_analysis":
                suggestions.append("collapse redundant dependencies flagged in "
                                   f"{art.get('id')}")
        return {"updated_at": _now(), "suggestions": suggestions}


__all__ = ["DecomposerUpdater", "GauntletUpdater", "FailureModelTrainer",
           "ProcessOptimizerBridge"]
