"""WorkflowKnowledgeExtractor — Stage 6 hooks into Stages 0/3/5.

Per KNOWLEDGE_ENGINE_REQUIREMENTS §5.2:
- extract_from_stage_0(analyzed_context)
- extract_from_stage_3(sub_problem_solutions, critique_reports, verification_reports)
- extract_from_stage_5(refinement_loops)
- build_knowledge_base_update(all_artifacts) -> updater payloads
- extract(workflow_run: dict) -> ACE Stage-6 compatible result dict
"""
from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from .knowledge_artifact_adapter import KnowledgeArtifactAdapter
from .team_performance_tracker import TeamPerformanceTracker, GauntletEffectivenessAnalyzer

logger = logging.getLogger(__name__)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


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
    return {"value": obj}


class WorkflowKnowledgeExtractor:
    """Extract knowledge artifacts from decomposition-workflow stages."""

    def __init__(self, artifact_adapter: Optional[KnowledgeArtifactAdapter] = None,
                 storage: Any = None):
        self.adapter = artifact_adapter or KnowledgeArtifactAdapter(storage=storage)
        self.team_tracker = TeamPerformanceTracker()
        self.gauntlet_analyzer = GauntletEffectivenessAnalyzer()

    # -- Stage 0: problem analysis --
    def extract_from_stage_0(self, analyzed_context: Any) -> List[Dict[str, Any]]:
        ctx = _as_dict(analyzed_context)
        problem = str(ctx.get("problem_statement", ctx.get("problem", "")))
        domain = str(ctx.get("domain", ctx.get("domain_hint", "general")))
        complexity = ctx.get("complexity_score", ctx.get("complexity", 0.5))
        artifacts: List[Dict[str, Any]] = [
            self.adapter.make_artifact(
                "problem_solution_mapping",
                {"problem_keywords": problem.lower().split()[:20],
                 "domain": domain, "complexity": complexity,
                 "sub_problems": ctx.get("sub_problems", [])},
                source={"stage": 0, "domain": domain}, confidence=0.55),
            self.adapter.make_artifact(
                "dependency_analysis",
                {"problem": problem[:500], "domain": domain,
                 "estimated_parts": ctx.get("sub_problem_count",
                                            len(ctx.get("sub_problems", []) or []))},
                source={"stage": 0, "domain": domain}, confidence=0.45),
        ]
        return artifacts

    # -- Stage 3: solutions + critiques + verification --
    def extract_from_stage_3(self, sub_problem_solutions: Any = None,
                             critique_reports: Any = None,
                             verification_reports: Any = None,
                             workflow_id: str = "") -> List[Dict[str, Any]]:
        artifacts: List[Dict[str, Any]] = []
        sols = _as_dict(sub_problem_solutions) if isinstance(sub_problem_solutions, dict) \
            else (sub_problem_solutions or {})
        critiques = critique_reports if isinstance(critique_reports, list) \
            else ([critique_reports] if critique_reports else [])
        verifs = verification_reports if isinstance(verification_reports, list) \
            else ([verification_reports] if verification_reports else [])

        sol_list = list(sols.values()) if isinstance(sols, dict) else list(sols or [])
        if sol_list:
            from .solution_pattern_miner_adapter import SolutionPatternMiner
            miner = SolutionPatternMiner()
            for pat in miner.extract_solution_patterns(sol_list):
                artifacts.append(self.adapter.make_artifact(
                    "solution_pattern", pat,
                    source={"stage": 3, "workflow_id": workflow_id}, confidence=0.65))
        if critiques:
            artifacts.append(self.adapter.make_artifact(
                "critique_insight",
                {"critique_count": len(critiques),
                 "issues": [str(_as_dict(c).get("issue", _as_dict(c).get("finding", "")))[:300]
                            for c in critiques[:5]]},
                source={"stage": 3, "workflow_id": workflow_id}, confidence=0.6))
        if verifs:
            passed = sum(1 for v in verifs if _as_dict(v).get("passed", False))
            artifacts.append(self.adapter.make_artifact(
                "gauntlet_effectiveness",
                {"verifications": len(verifs), "passed": passed,
                 "pass_rate": passed / max(len(verifs), 1)},
                source={"stage": 3, "workflow_id": workflow_id}, confidence=0.55))
        # Team performance from stage-3 solutions (author/team attribution when present).
        team_arts = self.team_tracker.extract_team_metrics(
            [{"solutions": sol_list, "workflow_id": workflow_id}])
        artifacts.extend(team_arts)
        return artifacts

    # -- Stage 5: refinement loops / failure learning --
    def extract_from_stage_5(self, refinement_loops: Any = None,
                             workflow_id: str = "") -> List[Dict[str, Any]]:
        loops = refinement_loops if isinstance(refinement_loops, list) \
            else ([refinement_loops] if refinement_loops else [])
        if not loops:
            return []
        learnings = []
        for loop in loops:
            d = _as_dict(loop)
            learnings.append({
                "error": str(d.get("error", d.get("failure", "")))[:300],
                "fix": str(d.get("fix", d.get("resolution", "")))[:300],
                "iterations": d.get("iterations", 1),
            })
        return [self.adapter.make_artifact(
            "failure_learning",
            {"failure_count": len(loops), "learnings": learnings,
             "prevention": "track recurring error signatures across runs"},
            source={"stage": 5, "workflow_id": workflow_id}, confidence=0.6)]

    # -- combined update --
    def build_knowledge_base_update(self, all_artifacts: List[Dict[str, Any]]) -> Dict[str, Any]:
        by_type: Dict[str, List[Dict[str, Any]]] = {}
        for art in all_artifacts:
            by_type.setdefault(str(art.get("type", "unknown")), []).append(art)
        return {
            "generated_at": _now(),
            "artifact_count": len(all_artifacts),
            "by_type": {k: len(v) for k, v in by_type.items()},
            "decomposer_update": {
                "solution_patterns": len(by_type.get("solution_pattern", [])),
                "mappings": len(by_type.get("problem_solution_mapping", [])),
            },
            "gauntlet_update": {
                "effectiveness_reports": len(by_type.get("gauntlet_effectiveness", [])),
                "critique_insights": len(by_type.get("critique_insight", [])),
            },
            "failure_model_update": {
                "failure_learnings": len(by_type.get("failure_learning", [])),
            },
            "artifacts": all_artifacts,
        }

    # -- ACE Stage-6 entry point (dict in, dict out) --
    def extract(self, workflow_run: Dict[str, Any]) -> Dict[str, Any]:
        """Extract + summarize one workflow-run dict (used by ACEStage6Integration)."""
        import uuid
        run = dict(workflow_run or {})
        workflow_id = str(run.get("workflow_id", run.get("id", "unknown")))
        artifacts: List[Dict[str, Any]] = []
        try:
            artifacts.extend(self.extract_from_stage_0({
                "problem_statement": run.get("problem_statement", run.get("problem", "")),
                "domain": run.get("domain", "general"),
                "complexity": run.get("complexity_score", 0.5),
            }))
        except Exception as exc:
            logger.debug("stage-0 extraction failed: %s", exc)
        try:
            artifacts.extend(self.extract_from_stage_3(
                run.get("solutions", run.get("sub_problem_solutions")),
                run.get("critiques", run.get("critique_reports")),
                run.get("verifications", run.get("verification_reports")),
                workflow_id=workflow_id))
        except Exception as exc:
            logger.debug("stage-3 extraction failed: %s", exc)
        try:
            artifacts.extend(self.extract_from_stage_5(
                run.get("refinement_loops", run.get("failures")), workflow_id=workflow_id))
        except Exception as exc:
            logger.debug("stage-5 extraction failed: %s", exc)
        # Always emit at least a run-summary artifact so Stage 6 never echoes empty.
        if not artifacts:
            artifacts.append(self.adapter.make_artifact(
                "integration_pattern",
                {"workflow_id": workflow_id,
                 "final_solution_length": len(str(run.get("final_solution", ""))),
                 "note": "run summary (no stage detail present)"},
                source={"stage": 6, "workflow_id": workflow_id}, confidence=0.4))
        stored = 0
        for art in artifacts:
            try:
                res = self.adapter.store_artifact(art)
                if res.get("stored"):
                    stored += 1
            except Exception:
                continue
        update = self.build_knowledge_base_update(artifacts)
        return {
            "artifact_id": f"wke_{uuid.uuid4().hex[:12]}",
            "stored_artifacts": stored,
            "knowledge": {
                "artifact_count": len(artifacts),
                "by_type": update["by_type"],
                "summary": f"extracted {len(artifacts)} artifacts from workflow {workflow_id}",
            },
            "artifacts": artifacts,
            "knowledge_base_update": update,
        }


__all__ = ["WorkflowKnowledgeExtractor"]
