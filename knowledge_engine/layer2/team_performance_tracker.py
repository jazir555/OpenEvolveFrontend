"""TeamPerformanceTracker + GauntletEffectivenessAnalyzer (KE_REQUIREMENTS §5.2/§7)."""
from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone
from typing import Any, Dict, List


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _as_dict(obj: Any) -> Dict[str, Any]:
    if isinstance(obj, dict):
        return obj
    if hasattr(obj, "__dict__"):
        try:
            return dict(vars(obj))
        except Exception:
            pass
    return {}


def _score_of(item: Any) -> float:
    d = _as_dict(item)
    for key in ("score", "quality_score", "final_score"):
        try:
            return float(d.get(key, 0.5))
        except (TypeError, ValueError):
            continue
    return 0.5


class TeamPerformanceTracker:
    """Aggregate per-team success rate, quality, efficiency, best problem types."""

    def extract_team_metrics(self, workflow_executions: List[Any]) -> List[Dict[str, Any]]:
        by_team: Dict[str, Dict[str, Any]] = defaultdict(
            lambda: {"scores": [], "successes": 0, "total": 0, "domains": defaultdict(int)})
        for wf in workflow_executions or []:
            d = _as_dict(wf)
            team_id = str(d.get("team_id", d.get("team", "default_team")))
            sols = d.get("solutions", [])
            sol_list = list(sols.values()) if isinstance(sols, dict) else (sols or [])
            entry = by_team[team_id]
            for sol in sol_list:
                s = _score_of(sol)
                entry["scores"].append(s)
                entry["total"] += 1
                if s >= 0.6:
                    entry["successes"] += 1
            domain = str(d.get("domain", "general"))
            entry["domains"][domain] += 1

        artifacts: List[Dict[str, Any]] = []
        for team_id, entry in by_team.items():
            scores = entry["scores"]
            avg = sum(scores) / len(scores) if scores else 0.0
            best_domains = sorted(entry["domains"].items(), key=lambda kv: -kv[1])[:3]
            artifacts.append({
                "id": f"team_{team_id}",
                "type": "team_performance",
                "content": {
                    "team_id": team_id,
                    "success_rate": round(entry["successes"] / max(entry["total"], 1), 4),
                    "avg_quality": round(avg, 4),
                    "total_solutions": entry["total"],
                    "best_domains": [d for d, _ in best_domains],
                    "resource_efficiency": round(avg / max(entry["total"], 1), 4),
                },
                "tags": ["team_performance", team_id],
                "confidence": 0.55,
                "created_at": _now(),
            })
        return artifacts

    def rank_teams(self, workflow_executions: List[Any]) -> List[Dict[str, Any]]:
        arts = self.extract_team_metrics(workflow_executions)
        return sorted(arts, key=lambda a: (
            -a["content"]["success_rate"], -a["content"]["avg_quality"]))


class GauntletEffectivenessAnalyzer:
    """Flaw detection rate, false-positive estimate, severity, gauntlet comparison."""

    def extract_gauntlet_metrics(self, workflow_executions: List[Any]) -> List[Dict[str, Any]]:
        by_gauntlet: Dict[str, Dict[str, Any]] = defaultdict(
            lambda: {"findings": 0, "confirmed": 0, "severities": [], "runs": 0})
        for wf in workflow_executions or []:
            d = _as_dict(wf)
            results = d.get("gauntlet_results", d.get("gauntlet", d.get("verifications", [])))
            items = results if isinstance(results, list) else [results] if results else []
            for item in items:
                g = _as_dict(item)
                gid = str(g.get("gauntlet_id", g.get("gauntlet", g.get("name", "default"))))
                entry = by_gauntlet[gid]
                entry["runs"] += 1
                findings = g.get("findings", g.get("flaws", []))
                n = len(findings) if isinstance(findings, list) else (1 if findings else 0)
                entry["findings"] += n
                if g.get("confirmed", g.get("passed", False) is False):
                    entry["confirmed"] += n
                sev = g.get("severity", g.get("avg_severity", 0.5))
                try:
                    entry["severities"].append(float(sev))
                except (TypeError, ValueError):
                    pass
        artifacts: List[Dict[str, Any]] = []
        for gid, entry in by_gauntlet.items():
            sevs = entry["severities"]
            artifacts.append({
                "id": f"gauntlet_{gid}",
                "type": "gauntlet_effectiveness",
                "content": {
                    "gauntlet_id": gid,
                    "runs": entry["runs"],
                    "flaw_detection_rate": round(entry["findings"] / max(entry["runs"], 1), 4),
                    "confirmed_rate": round(entry["confirmed"] / max(entry["findings"], 1), 4) if entry["findings"] else 0.0,
                    "avg_severity": round(sum(sevs) / len(sevs), 4) if sevs else 0.0,
                },
                "tags": ["gauntlet_effectiveness", gid],
                "confidence": 0.55,
                "created_at": _now(),
            })
        return artifacts


__all__ = ["TeamPerformanceTracker", "GauntletEffectivenessAnalyzer"]
