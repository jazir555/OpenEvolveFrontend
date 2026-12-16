"""
End-to-end OFFLINE test for ``run_sovereign_workflow`` (GAP-D).

Drives the REAL top-level orchestrator through Stages 0-6
(content analysis -> decomposition -> manual review/auto-approval ->
sub-problem solving loop -> reassembly -> final gauntlets -> knowledge
extraction) with a deterministic mock chat function. No API keys/network.

Run with:
    python -m pytest engines/other/test_sovereign_workflow_e2e.py -q -p no:pytest_ethereum
"""

import asyncio
import json
import os
import sys
import types
from unittest.mock import patch

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.abspath(os.path.join(_HERE, "..", ".."))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
if _REPO_ROOT in sys.path:
    sys.path.remove(_REPO_ROOT)
sys.path.insert(0, _REPO_ROOT)

import workflow_engine as we  # noqa: E402
from workflow_structures import GauntletRoundRule, WorkflowState  # noqa: E402


# ---------------------------------------------------------------------------
def _member(model_id="mock-model"):
    attrs = dict(
        model_id=model_id, api_key="", api_base="", temperature=0.0, top_p=1.0,
        max_tokens=512, frequency_penalty=0.0, presence_penalty=0.0, seed=None,
        n=1, logit_bias=None, reasoning_effort=None, stop_sequences=None,
        logprobs=None, top_logprobs=None, response_format=None, stream=False,
        user=None, max_retries=1, timeout=10, organization=None,
        response_model=None, tools=None, tool_choice=None,
        system_fingerprint=None, deployment_id=None, encoding_format=None,
        max_input_tokens=None, stop_token=None, best_of=None,
        logprobs_offset=None, suffix=None, presence_penalty_range=None,
        frequency_penalty_range=None, stop_token_id=None,
        response_json_format=None, max_output_tokens=None, stream_options=None,
        logprobs_type=None, top_k=None, repetition_penalty=None,
        length_penalty=None, early_stopping=None, num_beams=None,
        do_sample=None, temperature_fallback=None, top_p_fallback=None,
        max_time=None, return_full_text=None, tokenizer_config=None,
        model_kwargs=None,
    )
    return types.SimpleNamespace(**attrs)


def _team(name, role="Blue"):
    return types.SimpleNamespace(
        name=name, role=role, members=[_member()],
        # every prompt-template attribute the engine reads directly
        content_analysis_system_prompt=None, content_analysis_user_prompt_template=None,
        decomposition_system_prompt=None, decomposition_user_prompt_template=None,
        solver_system_prompt=None, solver_user_prompt_template=None,
        assembler_system_prompt=None, assembler_user_prompt_template=None,
        gold_team_system_prompt=None, gold_team_user_prompt_template=None,
        red_team_system_prompt=None, red_team_user_prompt_template=None,
    )


def _gauntlet(name):
    return types.SimpleNamespace(
        name=name, team_name="solver-team",
        rounds=[GauntletRoundRule(
            round_number=1, quorum_required_approvals=1, quorum_from_panel_size=1,
            min_overall_confidence=0.5)],
        gauntlet_type="standard",
        generation_mode="single_candidate", attack_modes=[], description=None,
        gauntlet_config=None, red_flags={}, metadata={},
    )


# ---------------------------------------------------------------------------
class _MockChat:
    """Context-aware deterministic chat mock.

    - decomposition prompts -> JSON array of 2 sub-problems (1.2 depends on 1.1)
    - analysis prompts -> JSON context dict
    - everything else -> approving report / solution JSON
    ``reject_first_final_red`` makes the first critique-style call fail so the
    self-healing resume path is exercised.
    """

    def __init__(self, reject_first_critique=False, reject_first_final=False):
        self.calls = 0
        self.critique_calls = 0
        self.final_calls = 0
        self.reject_first_critique = reject_first_critique
        self.reject_first_final = reject_first_final

    def __call__(self, **kwargs):
        self.calls += 1
        messages = kwargs.get("messages") or []
        blob = " ".join(str(m.get("content", "")) for m in messages if isinstance(m, dict)).lower()
        if "decompose" in blob and "sub-problem" in blob and "expert problem decomposer" in blob:
            return json.dumps([
                {"id": "sub_1.1", "description": "First part: compute the core value.",
                 "dependencies": [], "ai_suggested_evolution_mode": "standard",
                 "ai_suggested_complexity_score": 3,
                 "ai_suggested_evaluation_prompt": "Check correctness of part 1."},
                {"id": "sub_1.2", "description": "Second part: format the core value.",
                 "dependencies": ["sub_1.1"], "ai_suggested_evolution_mode": "standard",
                 "ai_suggested_complexity_score": 2,
                 "ai_suggested_evaluation_prompt": "Check correctness of part 2."},
            ])
        if "content analyzer" in blob or "analyze the following problem statement" in blob:
            return json.dumps({
                "domain": "general", "keywords": ["test"], "estimated_complexity": 3,
                "potential_challenges": [], "required_expertise": ["general"],
                "summary": "A trivial offline test problem.",
            })
        if "critique" in blob or "adversarial" in blob or "judge" in blob or "evaluate" in blob or "score" in blob:
            self.critique_calls += 1
            if "final_solution" in blob or "final solution" in blob:
                self.final_calls += 1
                if self.reject_first_final and self.final_calls == 1:
                    return json.dumps({
                        "score": 0.1, "justification": "Final assembly rejected once.",
                        "targeted_feedback": ["sub_1.1"],
                        "problematic_sub_problems": ["sub_1.1"],
                    })
            if self.reject_first_critique and self.critique_calls == 1:
                return json.dumps({
                    "score": 0.1, "justification": "Rejecting first attempt.",
                    "targeted_feedback": ["sub_1.1"],
                    "problematic_sub_problems": ["sub_1.1"],
                })
            return json.dumps({
                "score": 0.95, "justification": "Approved.",
                "targeted_feedback": [], "problematic_sub_problems": [],
            })
        return json.dumps({
            "solution": "def solve():\n    return 42",
            "score": 0.95, "justification": "Done.",
            "targeted_feedback": [], "problematic_sub_problems": [],
        })


def _run_workflow(mock, *, evolution_ok=True, auto_approve=True, **ws_overrides):
    teams = {n: _team(n) for n in
             ("analyzer-team", "planner-team", "solver-team", "patcher-team", "assembler-team")}
    gauntlets = {n: _gauntlet(n) for n in
                 ("sub-red", "sub-gold", "final-red", "final-gold", "solver-gen")}
    ws = WorkflowState(
        workflow_id="e2e-sovereign-1",
        workflow_type="Sovereign-Grade Decomposition",
        problem_statement="Compute and format the answer to everything.",
        current_stage="INITIALIZING",
        openevolve_parameters={"auto_approve": True} if auto_approve else {},
    )
    for _k, _v in ws_overrides.items():
        setattr(ws, _k, _v)

    def _fake_evolution(**kwargs):
        if evolution_ok:
            return {"success": True, "best_solution": "FINAL ASSEMBLED SOLUTION"}
        return {"success": False, "best_solution": None}

    async def _drive():
        await we.run_sovereign_workflow(
            ws,
            teams["analyzer-team"], teams["planner-team"], teams["solver-team"],
            teams["patcher-team"], teams["assembler-team"],
            gauntlets["sub-red"], gauntlets["sub-gold"],
            gauntlets["final-red"], gauntlets["final-gold"],
            gauntlets["solver-gen"],
            max_refinement_loops=3,
            auto_approve=auto_approve if auto_approve else None,
            enable_crewai=False,
            red_team=_team("red-team", role="Red"), gold_team=_team("gold-team", role="Gold"),
        )

    with patch.object(we, "_request_openai_compatible_chat", mock), \
         patch.object(we, "run_unified_evolution", _fake_evolution), \
         patch.dict(os.environ, {}, clear=False):
        os.environ.pop("crewai_API_KEY", None)
        asyncio.run(_drive())
    return ws


# ---------------------------------------------------------------------------
def test_run_sovereign_workflow_end_to_end_offline():
    ws = _run_workflow(_MockChat())
    assert ws.status == "completed", f"status={ws.status} stage={ws.current_stage}"
    assert ws.final_solution is not None and ws.final_solution.content
    assert set(ws.solved_sub_problem_ids) == {"sub_1.1", "sub_1.2"}
    assert ws.progress == 1.0


def test_run_sovereign_workflow_reassembly_fallback_when_evolution_fails():
    ws = _run_workflow(_MockChat(), evolution_ok=False)
    assert ws.status == "completed", f"status={ws.status} stage={ws.current_stage}"
    assert ws.final_solution is not None and ws.final_solution.content


def test_run_sovereign_workflow_self_healing_resume_after_final_rejection():
    # First final-gauntlet critique rejects the assembly; the headless
    # self-healing resume must re-enter solving and still complete.
    ws = _run_workflow(_MockChat(reject_first_final=True))
    assert ws.status == "completed", f"status={ws.status} stage={ws.current_stage}"
    assert ws.final_solution is not None and ws.final_solution.content


def test_run_ai_decomposition_maker_recursive_path():
    # GAP-C: with maker_enabled, Stage 1 must use recursive (P1,P2,C)
    # decomposition and persist the tree in analyzed_context.
    import maker_engine as me

    calls = {"n": 0}

    def _maker_chat(**kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            return json.dumps({"atomic": False, "p1": "step one", "p2": "step two",
                               "composition": "step two after step one", "complexity": 6})
        return json.dumps({"atomic": True, "complexity": 2})

    planner = _team("planner-team")
    with patch.object(me, "_request_openai_compatible_chat", _maker_chat):
        plan = we.run_ai_decomposition(
            "Do the whole thing", {"maker_enabled": True, "maker_config": {}}, planner)
    assert plan.maker_enabled is True
    assert [sp.id for sp in plan.sub_problems] == ["sub_1.1", "sub_1.2"]
    assert plan.sub_problems[1].dependencies == ["sub_1.1"]
    assert plan.analyzed_context["maker_tree"]["composition"] == "step two after step one"


def test_ace_stage6_integration_extracts_and_stores():
    # GAP-H: ACEStage6Integration must really extract/store, not echo input.
    from ace_stage6_integration import ACEStage6Integration
    ace = ACEStage6Integration()
    result = ace.process({
        "problem_statement": "Add two numbers",
        "final_solution": "def add(a, b): return a + b",
        "domain": "general",
    })
    assert result["result"] == "processed"
    assert result["stored_artifacts"] >= 1
    assert result["artifact_id"]


def test_run_sovereign_workflow_records_ace_stage6(monkeypatch):
    monkeypatch.delenv("OPENEVEOLVE_ENABLE_DISTRIBUTED_GENERATION", raising=False)
    ws = _run_workflow(_MockChat())
    assert ws.status == "completed"
    ace = ws.openevolve_metrics.get("ace_stage6")
    assert ace is not None and ace["result"] == "processed"


def test_run_sovereign_workflow_distributed_autowired(monkeypatch):
    # GAP-G: distributed=True (no OPENEVEOLVE_ENABLE_* env) must engage the
    # distributed generation path and still complete end-to-end.
    monkeypatch.delenv("OPENEVEOLVE_ENABLE_DISTRIBUTED_GENERATION", raising=False)
    monkeypatch.delenv("OPENEVOLVE_ENABLE_DISTRIBUTED_GENERATION", raising=False)
    monkeypatch.delenv("OPENEVEOLVE_ENABLE_PARALLEL_GENERATION", raising=False)
    ws = _run_workflow(_MockChat(), distributed=True, distributed_backend="",
                       parallel_evaluations=2)
    assert ws.status == "completed", f"status={ws.status} stage={ws.current_stage}"
    assert set(ws.solved_sub_problem_ids) == {"sub_1.1", "sub_1.2"}
    assert ws.distributed_backend  # auto-filled by the orchestrator


def test_build_refinement_plan_orders_by_severity_and_widens_on_uncertainty():
    # GAP-E (§3.8): severity-ranked rework order + uncertainty widening.
    ws = WorkflowState(
        workflow_id="refine-1", workflow_type="Sovereign-Grade Decomposition",
        problem_statement="p", current_stage="Final Verification",
    )
    ws.sub_problem_solutions = {"sub_1.1": object(), "sub_1.2": object(), "sub_1.3": object()}
    report = types.SimpleNamespace(
        overall_score=0.1,
        flaw_severity_scores={"sub_1.2": 0.9, "sub_1.1": 0.3},
    )
    ordered = we._build_refinement_plan(ws, ["sub_1.1", "sub_1.2"], reports=[report])
    assert ordered[0] == "sub_1.2"  # highest severity first
    assert set(ordered) == {"sub_1.1", "sub_1.2", "sub_1.3"}  # widened (low confidence)
    plan = ws.openevolve_metrics["refinement_plans"][0]
    assert plan["uncertainty_widened"] is True
    assert plan["severity_by_sub_problem"]["sub_1.2"] == 0.9


def test_run_sovereign_workflow_self_healing_with_refinement_enabled():
    ws = _run_workflow(_MockChat(reject_first_final=True), auto_refine_enabled=True)
    assert ws.status == "completed", f"status={ws.status} stage={ws.current_stage}"
    assert ws.openevolve_metrics.get("refinement_plans")


def test_sgd_orchestrator_agent_and_close_workflow_sync():
    # GAP-F (§7.3.1): SGDOrchestratorAgent delegates sync/close to the manager.
    import crewai_integration as ci

    class _FakeManager:
        def __init__(self):
            self.calls = []
        def initialize_workflow_sync(self, ws):
            self.calls.append(("init", ws.workflow_id)); return True
        def close_workflow_sync(self, ws):
            self.calls.append(("close", ws.workflow_id)); return True

    fake = _FakeManager()
    agent = ci.SGDOrchestratorAgent(manager=fake)
    ws = types.SimpleNamespace(workflow_id="wf-1", status="running")
    assert agent.sync_once(ws) is True
    ws.status = "completed"
    assert agent.sync_once(ws) is True
    assert fake.calls == [("init", "wf-1"), ("close", "wf-1")]

    # Real manager close_workflow_sync marks the record closed.
    manager = ci.CrewAIIntegrationManager()
    mgr_ws = types.SimpleNamespace(crewai_workflow_id="wf-9")
    manager.active_workflows["wf-9"] = {"status": "active"}
    assert manager.close_workflow_sync(mgr_ws) is True
    assert manager.active_workflows["wf-9"]["status"] == "closed"
    assert manager.close_workflow_sync(types.SimpleNamespace(crewai_workflow_id="nope")) is False


def test_run_lean_verification_unavailable_api_is_guarded():
    # GAP-F (§7.7): missing Lean API must return False, not crash.
    import asyncio as _asyncio
    ws = types.SimpleNamespace(status="running", rejected_sub_problems={})
    with patch.object(we, "MathematicalVerificationAPI", None):
        result = _asyncio.run(we.run_lean_verification({}, ws, "sub_1.1", []))
    assert result is False
    assert ws.status == "running"  # not failed by the guard


def test_run_sovereign_workflow_psv_hook_opt_in(monkeypatch):
    # GAP-F (§7.8): psv_enabled runs PSV self-play and records metrics.
    import psv_selfplay

    class _FakePSVManager:
        async def run_batch_episodes(self, n):
            return {"episodes": [object() for _ in range(n)]}
        async def close(self):
            return None

    monkeypatch.setattr(psv_selfplay, "create_psv_manager", lambda **kw: _FakePSVManager())
    ws = _run_workflow(
        _MockChat(),
        openevolve_parameters={"auto_approve": True, "psv_enabled": True, "psv": {"episodes": 2}},
    )
    assert ws.status == "completed"
    assert ws.openevolve_metrics["psv"]["episodes_run"] == 2


def test_extract_workflow_knowledge_kernel_compatible():
    # Stage-6 primary extraction must build kernel KnowledgeArtifacts
    # (legacy id=/domain=/problem_type= kwargs are mapped by the factory).
    stored = []

    class _FakeKM:
        def store_knowledge_artifact(self, artifact):
            stored.append(artifact)

    sp = types.SimpleNamespace(
        id="sub_1.1", description="part one", ai_suggested_evolution_mode="standard",
        ai_suggested_complexity_score=3, solver_team_name="solver-team")
    attempt = types.SimpleNamespace(
        content="code", solution_approach="direct", quality_metrics={"correctness": 0.9},
        generated_by_model="mock-model")
    ws = WorkflowState(
        workflow_id="stage6-1", workflow_type="Sovereign-Grade Decomposition",
        problem_statement="p", current_stage="completed",
        decomposition_plan=types.SimpleNamespace(
            sub_problems=[sp], analyzed_context={"domain": "general"}),
        sub_problem_solutions={"sub_1.1": attempt},
        solved_sub_problem_ids={"sub_1.1"},
        final_solution=types.SimpleNamespace(content="final code"),
    )
    ws.all_critique_reports = [types.SimpleNamespace(
        is_approved=False, solution_attempt_id="sub_1.1",
        identified_flaws=[{"type": "bug"}], flaw_severity_scores={},
        suggested_improvements=["fix"], gauntlet_name="sub-red")]
    ws.all_verification_reports = [types.SimpleNamespace(
        is_approved=True, gauntlet_name="sub-gold", average_score=0.9)]
    artifacts = we._extract_workflow_knowledge(ws, _FakeKM())
    types_seen = {a.artifact_type for a in artifacts}
    assert "solution_pattern" in types_seen
    assert "critique_insight" in types_seen
    assert len(stored) == len(artifacts) >= 3
    assert all(a.source_stage == 6 for a in artifacts)


def test_knowledge_manager_constructible_inside_running_loop(tmp_path):
    # KnowledgeEngine.__init__ must not asyncio.run() under a live loop.
    import asyncio as _asyncio

    async def _make():
        from knowledge_manager import KnowledgeManager
        return KnowledgeManager(storage_path=str(tmp_path / "kb"))

    km = _asyncio.run(_make())
    assert km is not None and km.engine is not None


def test_run_sovereign_workflow_without_auto_approve_waits_for_review():
    # UI path preserved: without auto-approval the orchestrator must stop at
    # Manual Review (panel returns "pending") and NOT complete. The panel is
    # mocked here (widget rendering is covered by test_ui_components) so this
    # test is isolated from other suites' global ui_shim replacements.
    with patch.object(we, "render_manual_review_panel",
                      side_effect=lambda plan: ("pending", plan)):
        ws = _run_workflow(_MockChat(), auto_approve=False)
    assert ws.status == "awaiting_user_input"
    assert ws.current_stage == "Manual Review & Override"
    assert ws.decomposition_plan is not None
    assert len(ws.decomposition_plan.sub_problems) == 2
