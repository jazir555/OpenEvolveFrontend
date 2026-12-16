"""Gap-wiring tests: one coverage test per implementation-agent item.

Uses only tmp dirs for runtime artifacts (no data/ or *.jsonl writes).
"""
from __future__ import annotations

import os
import sys
import types

import pytest

pytestmark = pytest.mark.timeout(120)


def _problem(**kw):
    base = dict(id="p1", title="Build a fast API service",
                description=("Build a fast API service with low latency and "
                             "strong security for production use."),
                constraints=[], success_criteria=[],
                domain_context=None, complexity_score=None)
    base.update(kw)
    return types.SimpleNamespace(**base)


def _import_workflow_engine():
    """Import workflow_engine with the repo-root-first recipe (see e2e test).

    ``engines/other/utils.py`` shadows the root ``utils/`` package when
    ``engines/other`` leads ``sys.path``; repo root must come first.
    """
    here = os.path.dirname(os.path.abspath(__file__))
    repo_root = os.path.abspath(os.path.join(here, "..", ".."))
    if here not in sys.path:
        sys.path.insert(0, here)
    if repo_root in sys.path:
        sys.path.remove(repo_root)
    sys.path.insert(0, repo_root)
    import workflow_engine  # noqa: E402
    return workflow_engine


# 1. Reassembly wiring -----------------------------------------------------
def test_reassembly_routing_conflict_path():
    from sovereign_solution_orchestration import orchestrate_stage4_stage5
    a = types.SimpleNamespace(sub_problem_id="sp1", solution_content="alpha design",
                              id="s1")
    b = types.SimpleNamespace(sub_problem_id="sp1", solution_content="beta design",
                              id="s2")
    out = orchestrate_stage4_stage5([a, b], success_criteria=[])
    assert out["path"] == "reassembly"
    assert out["result"]["reassembled"] is True
    assert out["result"]["resolved_conflicts"] >= 1


def test_reassembly_direct_path():
    from sovereign_solution_orchestration import orchestrate_stage4_stage5
    a = types.SimpleNamespace(sub_problem_id="sp1", solution_content="alpha",
                              id="s1")
    out = orchestrate_stage4_stage5([a], success_criteria=[])
    assert out["path"] == "direct"


# 2. Resume API -------------------------------------------------------------
def test_resume_run_restart_simulation(tmp_path):
    from workflow_persistence import WorkflowRunStore, save_checkpoint, resume_run
    store = WorkflowRunStore(db_path=str(tmp_path / "runs.db"))
    store.init_database()
    state = types.SimpleNamespace(
        workflow_id="wf-1", tenant_id="t1", status="running",
        current_stage="stage2", problem_statement="do things",
        workflow_type="sovereign", start_time=1.0, end_time=None,
        progress=0.4)
    save_checkpoint(store, state)
    # Simulate restart: brand-new store object on the same file.
    store2 = WorkflowRunStore(db_path=str(tmp_path / "runs.db"))
    restored = resume_run(store2, "wf-1")
    assert restored is not None
    assert restored.workflow_id == "wf-1"
    assert restored.status == "resumed"
    assert resume_run(store2, "missing") is None


def test_sovereign_snapshot_continue(tmp_path, monkeypatch):
    import sovereign_persistence as sp
    monkeypatch.setattr(sp, "MIGRATIONS", {})
    db = sp.SovereignDatabase(db_path=str(tmp_path / "sov.db"))
    db.save_run_snapshot("run-1", {"stage": "s2", "progress": 0.5}, stage="s2")
    # Simulate restart with a fresh connection object.
    db2 = sp.SovereignDatabase.__new__(sp.SovereignDatabase)
    db2.db_path = str(tmp_path / "sov.db")
    db2.logger = db.logger
    snap = db2.continue_run("run-1", stage="s3")
    assert snap["continued_from_stage"] == "s3"
    assert snap["resume_count"] == 1
    assert db2.continue_run("nope") is None


# 3. Red/Blue loop -----------------------------------------------------------
class _FakeFindings:
    def __init__(self, n):
        self.findings = [{"id": f"f{i}", "description": f"issue {i}"}
                         for i in range(n)]


class _FakeRed:
    def __init__(self, counts):
        self.counts = list(counts)

    def assess_content(self, content, content_type="solution"):
        n = self.counts.pop(0) if self.counts else 0
        return _FakeFindings(n)


def test_iterative_critique_loop_converges():
    from red_team import iterative_critique_loop, apply_blue_patch
    out = iterative_critique_loop(_FakeRed([2, 0]), "solution text",
                                  max_rounds=3, agreement_threshold=0.8)
    assert out["converged"] is True
    assert out["rounds_executed"] == 2
    assert "blue-patch" in out["final_content"]
    patched = apply_blue_patch({"a": 1}, [{"description": "x"}])
    assert patched["blue_patches"] == ["x"]


def test_team_manager_red_blue_loop():
    from team_manager import TeamManager
    tm = TeamManager.__new__(TeamManager)
    out = tm.run_red_blue_loop(
        "content", max_rounds=2,
        blue_patch_fn=lambda c, f: c + f" [fixed {len(f)}]")
    assert out["rounds_executed"] >= 1
    assert "final_agreement" in out


# 4. Adaptive selection -------------------------------------------------------
def test_adaptive_selection_research_domain():
    from adaptive_strategy_selector import select_strategy_for_problem
    p = _problem()
    p.domain_context = types.SimpleNamespace(domain="research science")
    assert select_strategy_for_problem(p, enable_adaptive=False) == "research"


def test_adaptive_selection_history_wins():
    from adaptive_strategy_selector import (
        select_strategy_for_problem, StrategyPerformanceTracker)
    trk = StrategyPerformanceTracker()
    for _ in range(6):
        trk.record_attempt("semantic", True, 0.95)
    trk.record_attempt("hierarchical", False, 0.1)
    p = _problem()  # prior would be hierarchical
    assert select_strategy_for_problem(p, enable_adaptive=True,
                                       tracker=trk) == "semantic"


# 5. SubProblem fields ---------------------------------------------------------
def test_subproblem_first_class_fields_and_enrichment():
    from decomposition_engine import (SubProblem, enrich_subproblem,
                                      parse_team_assignment,
                                      parse_gauntlet_assignment)
    sp = SubProblem(id="s1", metadata={
        "complexity_score": 7.0, "priority": 2,
        "assigned_team": {"team_id": "team-a"},
        "validation_gauntlet": {"gauntlet_name": "gold"},
        "domain": "research", "required_capabilities": ["solver"],
    })
    enrich_subproblem(sp, _problem())
    assert sp.complexity_score == 7.0
    assert sp.priority == 2
    assert sp.assigned_team == "team-a"
    assert sp.validation_gauntlet == "gold"
    assert sp.estimated_resources  # auto resource estimation ran
    assert float(sp.estimated_effort) > 0
    assert parse_team_assignment("x") == "x"
    assert parse_team_assignment({"name": "n"}) == "n"
    assert parse_team_assignment(None) is None
    assert parse_gauntlet_assignment({"id": "g"}) == "g"


# 6. Constraint validation ------------------------------------------------------
def test_constraint_validation_flags_overrun():
    from decomposition_engine import (DecompositionEngine,
                                      validate_subproblem_constraints)
    eng = DecompositionEngine()
    plan = eng.decompose(_problem(success_criteria=["ship it"]))
    assert ("violations" in plan.metadata["constraint_validation"])
    from decomposition_engine import SubProblem
    sp = SubProblem(id="s9", estimated_effort=10.0, constraints=[
        {"id": "c1", "type": "time", "severity": "hard",
         "description": "must finish within 5 hours"}])
    viols = validate_subproblem_constraints([sp])
    assert len(viols) == 1 and viols[0]["sub_problem_id"] == "s9"


# 7. ValidationResult use --------------------------------------------------------
def test_validation_result_invoked():
    from sovereign_solution_orchestration import validate_against_success_criteria
    crit = [types.SimpleNamespace(description="fast API service with low latency")]
    sol = types.SimpleNamespace(solution_content="fast API service with low latency")
    vr = validate_against_success_criteria(sol, crit)
    assert vr.is_valid is True and vr.confidence == 1.0
    bad = types.SimpleNamespace(solution_content="unrelated potatoes")
    vr2 = validate_against_success_criteria(bad, crit)
    assert vr2.is_valid is False


# 8. Team balancing ---------------------------------------------------------------
def test_team_balancing_and_auto_assignment():
    from team_manager import TeamManager
    tm = TeamManager.__new__(TeamManager)
    alloc = tm.balance_workload(["t1", "t2", "t3"],
                                [types.SimpleNamespace(name="a", tasks=[]),
                                 types.SimpleNamespace(name="b", tasks=[])])
    assert sum(len(v) for v in alloc.values()) == 3
    sps = [types.SimpleNamespace(id="sp1", assigned_team=None, metadata={},
                                 required_capabilities=None)]
    mapping = tm.auto_assign_teams(sps)
    assert mapping["sp1"]
    out = tm.auto_assess_quality(
        [types.SimpleNamespace(id="sol1", solution_content="some content here")])
    assert "sol1" in out


# 9. Quality → gauntlet --------------------------------------------------------------
def test_quality_gauntlet_trigger_and_redecompose():
    import gauntlet_integration as gi
    ok = gi.completeness_hook("alpha beta gamma", ["alpha", "beta"])
    assert ok["passed"] is True and ok["score"] == 1.0
    coh = gi.coherence_hook("short text")
    assert "score" in coh
    calls = []
    out = gi.quality_to_gauntlet_trigger(
        {"overall_score": 0.1}, solution="tiny",
        redecompose_fn=lambda **kw: calls.append(kw) or {"plan": "new"})
    assert out["triggered"] is True and out["redecomposed"] is True
    good_content = ("First, we build alpha. However the design must scale, "
                        "therefore we add caching because latency matters.\n\n"
                        "Finally we verify alpha end to end and ship.")
    ok2 = gi.quality_to_gauntlet_trigger({"overall_score": 1.0},
                                         solution=good_content,
                                         required_elements=["alpha"])
    assert ok2["triggered"] is False


# 10. Research strategy -----------------------------------------------------------------
def test_research_strategy():
    from decomposition_engine import DecompositionEngine, ResearchDecomposition
    eng = DecompositionEngine()
    assert eng.select_strategy(_problem(), "research") == "research"
    plan = eng.decompose(_problem(), "research")
    assert plan.strategy == "research" and len(plan.sub_problems) >= 2
    assert ResearchDecomposition().decompose(_problem())


# 11. Concurrency --------------------------------------------------------------------------------
def test_concurrent_decomposition_and_health():
    from decomposition_engine import (decompose_concurrent_sync, health_check)
    plans = decompose_concurrent_sync([_problem(id="a"), _problem(id="b")],
                                      timeout=30.0)
    assert len(plans) == 2 and all(p.sub_problems for p in plans)
    h = health_check()
    assert h["healthy"] is True and h["decompose_ok"] is True


# 12. Problem analyzer graph -----------------------------------------------------------------------
def test_problem_analyzer_graph():
    from problem_analyzer import ProblemAnalyzer
    an = ProblemAnalyzer.__new__(ProblemAnalyzer)
    an.openevolve_client = None
    p = _problem(constraints=[types.SimpleNamespace(description="budget cap")],
                 success_criteria=[types.SimpleNamespace(description="ship fast")],
                 stakeholders=["ops"])
    g = an.build_relationship_graph(problem=p)
    assert g["node_count"] > 1 and g["edge_count"] > 0
    types_present = {n["type"] for n in g["nodes"]}
    assert {"constraint", "criterion", "stakeholder"} <= types_present
    rels = {e["relationship"] for e in g["edges"]}
    assert "constrains" in rels and "measures" in rels


# 13. RBAC wiring -------------------------------------------------------------------------------------
def test_rbac_permissive_default_and_deny_closed():
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "security"))
    import rbac_enhanced as rbac
    rbac.configure_sovereign_rbac(None)
    os.environ.pop("SOVEREIGN_RBAC_CONFIGURED", None)
    assert rbac.is_rbac_configured() is False
    assert rbac.check_sovereign_permission(object(), "sovereign:execute") is True

    class _DenyAll:
        def has_permission(self, user, permission):
            return False

    rbac.configure_sovereign_rbac(_DenyAll())
    assert rbac.is_rbac_configured() is True
    assert rbac.check_sovereign_permission(object(), "sovereign:execute") is False
    with pytest.raises(rbac.AuthorizationError):
        @rbac.require_sovereign_permission("sovereign:execute")
        def _guarded(user):
            return "ran"
        _guarded(object())
    rbac.configure_sovereign_rbac(None)


# 14. Pattern repository ---------------------------------------------------------------------------------
def test_pattern_repository(tmp_path):
    from pattern_repository import PatternRepository
    repo = PatternRepository(store_path=str(tmp_path / "p.jsonl"), persist=True)
    repo.ingest_extractor_output([
        {"name": "retry-pattern", "description": "retry failed gauntlet runs",
         "artifact_type": "solution_pattern", "success_rate": 0.9},
        {"title": "unrelated", "content": "cooking recipes for pasta",
         "artifact_type": "note"},
    ])
    hits = repo.search_similar("retry failed gauntlet runs", top_k=2)
    assert hits and hits[0]["pattern"].name == "retry-pattern"
    fired = []
    repo.register_hook("on_apply", lambda payload: fired.append(payload))
    out = repo.retrieve_and_apply("retry failed runs")
    assert out["count"] >= 1 and len(fired) == out["count"]
    # persistence round-trip without touching repo data/
    repo2 = PatternRepository(store_path=str(tmp_path / "p.jsonl"), persist=True)
    assert repo2.stats()["patterns"] == 2


# 16. Workflow-engine entry points (reassembly stage / resume / RBAC gate) --
def test_engine_reassembly_stage_entry():
    we = _import_workflow_engine()
    a = types.SimpleNamespace(sub_problem_id="sp1", solution_content="aaa",
                              id="s1")
    b = types.SimpleNamespace(sub_problem_id="sp1", solution_content="bbb",
                              id="s2")
    out = we.run_reassembly_stage([a, b])
    assert out["path"] == "reassembly"
    assert out["result"]["reassembled"] is True


def test_engine_resume_entry_and_rbac_gate(tmp_path):
    we = _import_workflow_engine()
    assert we._sovereign_check_entry_permission(None) is True
    from workflow_persistence import WorkflowRunStore, save_checkpoint
    db_path = str(tmp_path / "eng_runs.db")
    store = WorkflowRunStore(db_path=db_path)
    store.init_database()
    save_checkpoint(store, types.SimpleNamespace(
        workflow_id="w-eng", tenant_id="t", status="running",
        current_stage="s1", problem_statement="p", workflow_type="sovereign",
        start_time=1.0, end_time=None, progress=0.2))
    restored = we.resume_sovereign_run("w-eng", db_path=db_path)
    assert restored is not None and restored.status == "resumed"


# 15. Gauntlet effectiveness -------------------------------------------------------------------------------
def test_gauntlet_effectiveness():
    import gauntlet_integration as gi
    hist = {"g1": [{"score": 0.2}, {"score": 0.1}, {"score": 0.3},
                   {"score": 0.9}, {"score": 0.2}, {"score": 0.1}],
            "g2": [{"score": 0.5}, {"score": 0.5}, {"score": 0.5}]}
    rep = gi.analyze_gauntlet_effectiveness(hist)
    assert rep["selection"]["recommended"] in ("g1", "g2")
    assert rep["per_gauntlet"]["g1"]["trends"]["count"] == 6
    anom = gi.detect_anomalies(hist["g1"], z_threshold=2.0)
    assert anom["count"] == 6
    assert gi.predictive_gauntlet_selection(hist)["ranking"][0]["gauntlet"] == "g1"
