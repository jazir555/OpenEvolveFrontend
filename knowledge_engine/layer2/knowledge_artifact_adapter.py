"""KnowledgeArtifactAdapter — bridge WorkflowExecution data -> KnowledgeArtifact schema.

Covers the 9 Layer-2 artifact types from KNOWLEDGE_ENGINE_REQUIREMENTS §5.2:
solution_pattern, problem_solution_mapping, critique_insight, team_performance,
gauntlet_effectiveness, failure_learning, resource_utilization,
dependency_analysis, integration_pattern.
"""
from __future__ import annotations

import re
import threading
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

ARTIFACT_TYPES = [
    "solution_pattern",
    "problem_solution_mapping",
    "critique_insight",
    "team_performance",
    "gauntlet_effectiveness",
    "failure_learning",
    "resource_utilization",
    "dependency_analysis",
    "integration_pattern",
]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _as_dict(obj: Any) -> Dict[str, Any]:
    if isinstance(obj, dict):
        return obj
    for attr in ("to_dict", "asdict", "model_dump"):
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
    return {"value": obj}


def _tokens(text: str) -> List[str]:
    return re.findall(r"[a-zA-Z0-9_]+", (text or "").lower())


class KnowledgeArtifactAdapter:
    """Build and store knowledge artifacts from workflow executions."""

    ARTIFACT_TYPES = ARTIFACT_TYPES

    def __init__(self, storage: Any = None):
        self._storage = storage
        self._lock = threading.RLock()
        self._local: List[Dict[str, Any]] = []
        self._counter = 0

    # -- construction --
    def make_artifact(self, artifact_type: str, content: Dict[str, Any],
                      source: Optional[Dict[str, Any]] = None,
                      tags: Optional[List[str]] = None,
                      confidence: float = 0.5) -> Dict[str, Any]:
        if artifact_type not in ARTIFACT_TYPES:
            raise ValueError(f"unknown artifact type: {artifact_type}")
        with self._lock:
            self._counter += 1
            artifact = {
                "id": f"art_{self._counter:06d}",
                "type": artifact_type,
                "content": content,
                "source": source or {},
                "tags": tags or [artifact_type],
                "confidence": max(0.0, min(1.0, float(confidence))),
                "created_at": _now(),
                "updated_at": _now(),
            }
            self._local.append(artifact)
            if self._storage is not None:
                try:
                    self._storage.add(artifact)
                except Exception:
                    pass
            return dict(artifact)

    def extract_artifacts_from_workflow(self, workflow_execution: Any) -> List[Dict[str, Any]]:
        """Extract all 9 artifact types (where data exists) from a completed workflow."""
        wf = _as_dict(workflow_execution)
        artifacts: List[Dict[str, Any]] = []
        problem = str(wf.get("problem_statement", wf.get("problem", "")))
        solutions = wf.get("solutions", wf.get("sub_problem_solutions", {})) or {}
        critiques = wf.get("critiques", wf.get("critique_reports", [])) or []
        team = wf.get("team", wf.get("team_metrics", {})) or {}
        gauntlet = wf.get("gauntlet", wf.get("gauntlet_results", {})) or {}
        failures = wf.get("failures", wf.get("refinement_loops", [])) or []
        resources = wf.get("resources", wf.get("resource_usage", {})) or {}
        deps = wf.get("dependencies", {}) or {}
        workflow_id = str(wf.get("workflow_id", wf.get("id", "unknown")))

        def src() -> Dict[str, Any]:
            return {"workflow_id": workflow_id, "problem": problem[:500]}

        # 1. solution_pattern
        if solutions:
            texts = [str(v.get("content", v) if isinstance(v, dict) else v)
                     for v in (solutions.values() if isinstance(solutions, dict) else solutions)]
            joined = "\n".join(texts)
            toks = _tokens(joined)
            top = sorted(set(toks), key=lambda t: -toks.count(t))[:10] if toks else []
            artifacts.append(self.make_artifact(
                "solution_pattern",
                {"patterns": top, "solution_count": len(texts),
                 "avg_length": sum(len(t) for t in texts) / max(len(texts), 1)},
                source=src(), confidence=0.6))

        # 2. problem_solution_mapping
        if problem or solutions:
            artifacts.append(self.make_artifact(
                "problem_solution_mapping",
                {"problem_keywords": _tokens(problem)[:20],
                 "solution_keys": list(solutions.keys()) if isinstance(solutions, dict) else [],
                 "mapping": "problem -> solutions"},
                source=src(), confidence=0.55))

        # 3. critique_insight
        if critiques:
            items = critiques if isinstance(critiques, list) else [critiques]
            severities = [str(_as_dict(c).get("severity", "info")) for c in items]
            artifacts.append(self.make_artifact(
                "critique_insight",
                {"critique_count": len(items), "severities": severities,
                 "top_issues": [str(_as_dict(c).get("issue", _as_dict(c).get("finding", "")))[:300]
                                for c in items[:5]]},
                source=src(), confidence=0.6))

        # 4. team_performance
        if team:
            artifacts.append(self.make_artifact(
                "team_performance", {"metrics": _as_dict(team)}, source=src(), confidence=0.5))

        # 5. gauntlet_effectiveness
        if gauntlet:
            artifacts.append(self.make_artifact(
                "gauntlet_effectiveness", {"results": _as_dict(gauntlet)}, source=src(),
                confidence=0.5))

        # 6. failure_learning
        if failures:
            items = failures if isinstance(failures, list) else [failures]
            artifacts.append(self.make_artifact(
                "failure_learning",
                {"failure_count": len(items),
                 "learnings": [str(_as_dict(f).get("lesson", _as_dict(f).get("error", "")))[:300]
                               for f in items[:5]]},
                source=src(), confidence=0.55))

        # 7. resource_utilization
        if resources:
            artifacts.append(self.make_artifact(
                "resource_utilization", {"usage": _as_dict(resources)}, source=src(),
                confidence=0.5))

        # 8. dependency_analysis
        if deps:
            artifacts.append(self.make_artifact(
                "dependency_analysis", {"dependencies": _as_dict(deps)}, source=src(),
                confidence=0.5))

        # 9. integration_pattern (always producible: workflow topology summary)
        stages = wf.get("stages", [])
        artifacts.append(self.make_artifact(
            "integration_pattern",
            {"workflow_id": workflow_id, "stage_count": len(stages) if isinstance(stages, list) else 0,
             "has_team": bool(team), "has_gauntlet": bool(gauntlet)},
            source=src(), confidence=0.45))
        return artifacts

    def store_artifact(self, artifact: Dict[str, Any], backend: str = "local") -> Dict[str, Any]:
        """Store artifact in the appropriate backend (local default; ACE/RAGbits when available)."""
        if backend == "ace":
            try:
                from ace.skill_manager import SkillManager  # type: ignore
                mgr = SkillManager()
                if hasattr(mgr, "add_skill"):
                    mgr.add_skill(artifact)
                    return {"backend": "ace", "stored": True, "id": artifact.get("id")}
            except Exception as exc:
                return {"backend": "ace", "stored": False, "error": str(exc)}
        if backend == "ragbits":
            try:
                import ragbits  # type: ignore  # noqa: F401
                return {"backend": "ragbits", "stored": False,
                        "error": "ragbits vector-store wiring requires configured index"}
            except ImportError as exc:
                return {"backend": "ragbits", "stored": False, "error": str(exc)}
        if self._storage is not None:
            try:
                aid = self._storage.add(dict(artifact))
                return {"backend": "storage", "stored": True, "id": aid}
            except Exception as exc:
                return {"backend": "storage", "stored": False, "error": str(exc)}
        return {"backend": "local", "stored": True, "id": artifact.get("id")}

    def list_local(self, artifact_type: Optional[str] = None) -> List[Dict[str, Any]]:
        with self._lock:
            items = list(self._local)
        if artifact_type:
            items = [a for a in items if a.get("type") == artifact_type]
        return [dict(a) for a in items]


__all__ = ["KnowledgeArtifactAdapter", "ARTIFACT_TYPES"]
