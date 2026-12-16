"""
Offline tests for mdap_engine (incl. GAP-B section 1.5 perf/QA classes).

Run with:
    python -m pytest engines/other/test_mdap_engine.py -q -p no:pytest_ethereum
"""

import os
import sys
import types

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.abspath(os.path.join(_HERE, "..", ".."))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
if _REPO_ROOT in sys.path:
    sys.path.remove(_REPO_ROOT)
sys.path.insert(0, _REPO_ROOT)

import mdap_engine as md  # noqa: E402


def _team(*model_ids):
    members = [types.SimpleNamespace(model_id=m, problem_type_specialization=None,
                                     performance_metrics=None) for m in model_ids]
    return types.SimpleNamespace(
        name="t", members=members,
        content_analysis_system_prompt=None, decomposition_system_prompt=None,
        solver_system_prompt=None, assembler_system_prompt=None,
        gold_team_system_prompt=None,
    )


def _voter_factory(answers):
    """Voter cycling through canned (raw, candidate) answers."""
    it = iter(answers)
    def voter(prompt, system_prompt, schema, step):
        return next(it)
    return voter


def test_orchestrator_k_ahead_voting():
    answers = [('{"v": 1}', {"v": 1})] * 3 + [('{"v": 2}', {"v": 2})]
    orch = md.MDAPOrchestrator(_team("m1"), md.MDAPConfig(k_min=2, k_max=5),
                               voter=_voter_factory(answers))
    task = md.MDAPTask(task_id="t1", description="d", steps=[md.MDAPStep(step_id="s1", prompt="p")])
    result = orch.execute_task(task)
    step = result.step_results["s1"]
    assert step.status == "success"
    assert step.vote_result.winner == {"v": 1}


def test_orchestrator_redflags_bad_outputs():
    bad = ("x" * 5000, {"v": 9})  # exceeds default max length -> red-flagged
    answers = [bad, bad] + [('{"v": 1}', {"v": 1})] * 3
    orch = md.MDAPOrchestrator(_team("m1"), md.MDAPConfig(k_min=2, k_max=5),
                               voter=_voter_factory(answers))
    task = md.MDAPTask(task_id="t2", description="d", steps=[md.MDAPStep(step_id="s1", prompt="p")])
    result = orch.execute_task(task)
    assert result.step_results["s1"].vote_result.winner == {"v": 1}
    assert result.step_results["s1"].vote_result.red_flags >= 2


def test_cache_stats_and_benefit():
    cache = md.MDAPCache(max_size=10, ttl_seconds=60)
    cache.set("a", 1)
    assert cache.get("a") == 1
    assert cache.get("missing") is None
    stats = cache.get_stats()
    assert stats["hit_count"] == 1 and stats["miss_count"] == 1
    assert abs(stats["hit_rate"] - 0.5) < 1e-9
    assert md.calculate_cache_benefit_factor(stats) > 0


def test_adaptive_threshold_manager():
    mgr = md.AdaptiveThresholdManager(initial_k=3, min_k=1, max_k=10)
    # repeated failures push k up
    for _ in range(5):
        mgr.update_threshold({"success": False, "confidence": 0.3, "complexity": 5.0})
    assert mgr.current_k > 3
    assert mgr.get_optimal_k_for_task(9.0, "critical") >= mgr.current_k
    assert mgr.get_optimal_k_for_task(1.0, "routine") <= mgr.get_optimal_k_for_task(9.0, "critical")


def test_orchestrator_adaptive_k_smoke():
    answers = [('{"v": 1}', {"v": 1})] * 10
    orch = md.MDAPOrchestrator(_team("m1"), md.MDAPConfig(k_min=2, k_max=4, adaptive_k=True),
                               voter=_voter_factory(answers))
    task = md.MDAPTask(task_id="t3", description="d", steps=[md.MDAPStep(step_id="s1", prompt="p")])
    result = orch.execute_task(task)
    assert result.step_results["s1"].status == "success"
    assert orch._adaptive is not None


def test_load_balancer_prefers_less_loaded():
    agents = [types.SimpleNamespace(model_id="gpt-4"), types.SimpleNamespace(model_id="claude-sonnet")]
    lb = md.MDAPLoadBalancer(agents)
    lb.update_agent_stats("gpt-4", True, 1.0)
    lb.update_agent_stats("gpt-4", True, 1.0)
    pick = lb.select_optimal_agent(task_complexity=5.0, task_type="analysis")
    assert pick.model_id == "claude-sonnet"  # less loaded


def test_convergence_monitor():
    mon = md.ConvergenceMonitor()
    out = mon.monitor_convergence(["a", "a", "a", "b"], current_iteration=4, k_threshold=2)
    assert out["leading_candidate"] == "a"
    assert out["confidence"] == 0.75
    assert out["has_achieved_k_ahead"] is True
    out2 = mon.monitor_convergence([str(i) for i in range(12)], current_iteration=12, k_threshold=3)
    assert out2["is_stagnant"] is True
    assert md.calculate_consensus_strength({"a": 5}) == 1.0


def test_error_pattern_analyzer_clusters():
    analyzer = md.ErrorPatternAnalyzer()
    flagged = [
        {"response": "token_limit_exceeded response too long", "reason": "token_limit_exceeded"},
        {"response": "token_limit_exceeded response too long again", "reason": "token_limit_exceeded"},
        {"response": "missing required key schema format invalid", "reason": "missing required key: x"},
    ]
    report = analyzer.analyze_error_patterns(flagged)
    assert len(report["pattern_clusters"]) >= 2
    assert report["recommendations"]
    causes = set(report["root_causes"].values())
    assert "complexity mismatch" in causes


def test_reliability_metrics():
    metrics = md.MDAPReliabilityMetrics()
    assert metrics.get_reliability_report()["error"]
    metrics.record_task_metrics("t1", "analysis", "m1", True, 0.9, False, 0.5, 0.8)
    metrics.record_task_metrics("t1", "analysis", "m1", False, 0.4, True, 1.5, 0.2)
    report = metrics.get_reliability_report()
    assert report["overall_metrics"]["total_tasks"] == 2
    assert report["overall_metrics"]["success_rate"] == 0.5
    assert report["agent_performance"]["m1"]["total_tasks"] == 2


def test_parallelization_helpers():
    plan = md.optimize_mdap_parallelization(task_size=1000, available_workers=8)
    assert plan["optimal_workers"] >= 1
    assert plan["k_value"] >= 1
    assert 1.0 <= plan["estimated_speedup"] <= 8.0
    assert md.calculate_estimated_speedup(1, 100) == 1.0
