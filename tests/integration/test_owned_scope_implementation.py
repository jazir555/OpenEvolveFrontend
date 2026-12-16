"""Tests for the implementation-agent owned scope (12 items). Offline-safe."""
import sys
import pytest


def test_01_sovereign_llm_hooks_fallback():
    from integrations.sovereign.sovereign_decomposition_strategy import SovereignDecompositionStrategy
    s = SovereignDecompositionStrategy(use_llm=True, deep_mode=True)  # no client configured
    out = s.decompose("First do A. Then do B. Finally do C.")
    assert out["sub_problems"], "heuristic fallback must produce sub-problems"
    assert out["llm_available"] is False
    assert "guardrails" in out
    a = s.analyze_with_llm("test problem")
    assert a["llm_available"] is False and "reason" in a
    g = s.gauntlet_hooks("test", subs=[{"id": "sub_1.1"}])
    assert g["hooks"], "gauntlet hooks must fall back to heuristic checks"


def test_02_hybrid_decomposition_and_selection():
    from integrations.sovereign.sovereign_hybrid_decomposition import HybridDecomposition
    h = HybridDecomposition()
    out = h.decompose("First gather data. Then train the model. Finally evaluate it.")
    assert out["strategy"] == "hybrid"
    assert len(out["sub_problems"]) >= 1
    assert abs(sum(h.weights.values()) - 1.0) < 1e-9
    assert out["sub_problems"][0]["id"] == "sub_1.1"
    assert out["sub_problems"][0].get("dependencies") == []


def test_03_sovereign_reliability():
    from integrations.sovereign.sovereign_reliability import (
        CircuitBreaker, with_retry, track_cost, get_metrics, graceful_degrade,
    )
    cb = CircuitBreaker(threshold=2, timeout_s=60.0, name="t")
    with pytest.raises(ZeroDivisionError):
        cb.call(lambda: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        cb.call(lambda: 1 / 0)
    with pytest.raises(RuntimeError, match="circuit_open"):
        cb.call(lambda: "never")
    calls = {"n": 0}

    @with_retry(max_attempts=3, base_delay_s=0.0)
    def flaky():
        calls["n"] += 1
        if calls["n"] < 3:
            raise ValueError("flake")
        return "ok"

    assert flaky() == "ok"
    c = track_cost("op", tokens=10, unit_cost=0.01)
    assert c["operation_cost"] == pytest.approx(0.1)
    assert get_metrics(), "real metrics must be emitted"
    r = graceful_degrade(lambda: 1 / 0, lambda: "fallback")
    assert r == {"result": "fallback", "degraded": True, "reason": r["reason"]}


def test_04_bubblelabs_imports_from_root():
    import integrations.bubblelabs.parameter_sync_manager as pm
    import integrations.bubblelabs.ui_shim as shim
    import integrations.bubblelabs.workflow_structures as ws
    assert hasattr(pm, "ParameterSyncManager")
    assert hasattr(shim, "ui")
    assert hasattr(ws, "WorkflowState")


def test_05_param_sync_conflicts_transport():
    from integrations.bubblelabs.parameter_sync_manager import (
        ParameterSyncManager, InMemoryTransport)
    try:
        from integrations.bubblelabs.ui_shim import ui
    except ImportError:
        from ui_shim import ui  # type: ignore
    ui.session_state.clear()
    m = ParameterSyncManager()
    t = InMemoryTransport()
    m.set_transport(t)
    seen = []
    m.subscribe(seen.append)
    r = m.propagate("temperature", 0.7)
    assert r["delivered"] is True and r["transport"] == "InMemoryTransport"
    assert t.deliveries == [("temperature", 0.7)]
    assert seen and seen[0].name == "temperature"
    with pytest.raises(ValueError):
        m.propagate("temperature", 99.0)  # out of range
    with pytest.raises(ValueError):
        m.propagate("nope", 1)  # unknown
    # conflict detection + resolution policies
    m._to_bubblelabs["temperature"] = 0.1
    assert m.detect_conflicts() == ["temperature"]
    out = m.resolve_conflicts("ui_wins")
    assert out["resolved"] == {"temperature": 0.7}
    m._to_bubblelabs["temperature"] = 0.2
    out = m.resolve_conflicts("bubblelabs_wins")
    assert ui.session_state["temperature"] == 0.2
    with pytest.raises(ValueError):
        m.resolve_conflicts("bogus")


def test_06_ragbits_bubbles():
    from integrations.bubblelabs.ragbits_bubbles import (
        RAGBitsIngestBubble, RAGBitsSearchBubble, RAGBitsIndexBubble,
        QueryRouter, ResultAggregator, RAGValidator)
    ing = RAGBitsIngestBubble()
    assert ing.ingest([{"text": "hello"}, {"nope": 1}])["ingested"] == 1
    s = RAGBitsSearchBubble(retriever=None)
    # honest unavailable, never fake hits
    assert s.search("some query")["results"] == []
    with pytest.raises(ValueError):
        s.search("   ")
    idx = RAGBitsIndexBubble()
    idx.upsert("d1", "text one")
    assert idx.lookup("d1")["text"] == "text one"
    assert QueryRouter().route("a b") == "keyword"
    assert QueryRouter().route("this is a longer semantic query here") == "semantic"
    agg = ResultAggregator().aggregate([[{"id": "a", "text": "x"}], [{"id": "b", "text": "y"}, {"id": "a", "text": "x"}]])
    assert [d["id"] for d in agg] == ["a", "b"]
    v = RAGValidator().validate([{"text": "ok"}, {"zzz": 1}])
    assert v == {"valid": False, "count": 2, "invalid": 1}


def test_07_crewai_wiring():
    sys.path.insert(0, "engines/other")
    from crewai_integration import CrewAIIntegrationManager, CrewAIConfig, ExecutionMethod
    mgr = CrewAIIntegrationManager(CrewAIConfig(enable_learning=True, enable_zero_error=True))
    assert mgr.set_execution_method("roma_mdap_maker") == ExecutionMethod.ROMA_MDAP_MAKER
    with pytest.raises(ValueError):
        mgr.set_execution_method("bogus")
    mgr.set_execution_method("standard")
    mgr.active_workflows["w1"] = {"tasks": ["t"]}
    assert mgr.snapshot("w1", "s1") == 1
    mgr.active_workflows["w1"] = {"tasks": []}
    assert mgr.rollback("w1", 1) is True
    assert mgr.active_workflows["w1"] == {"tasks": ["t"]}
    assert mgr.rollback("w1", 99) is False
    assert mgr.list_versions("w1") == [{"version": 1, "label": "s1",
                                        "created_at": mgr.list_versions("w1")[0]["created_at"]}]
    out = mgr.execute_with_method("t", "desc")
    assert out["execution_method"] == "standard"
    assert out["learning_delegated"] is True  # ace bridge exists in repo
    assert out["zero_error_delegated"] is True  # workflow exists in repo


def test_08_datapizza_auth_rate_limit_breaker():
    import integrations.other.datapizza_api_server as dp
    key = dp.register_api_key("test")
    assert isinstance(key, str) and len(key) > 10

    class Req:
        headers = {"x-api-key": "wrong"}
        query_params = {}
        client = None

    with pytest.raises(Exception):
        dp._require_api_key(Req())
    rl = dp._RateLimiter(max_requests=2, window_s=60.0)
    assert rl.allowed("x") and rl.allowed("x") and not rl.allowed("x")
    br = dp._CircuitBreaker(threshold=1, timeout_s=60.0)
    with pytest.raises(Exception):
        br.call(lambda: 1 / 0)


def test_09_cav_nlp_primary():
    sys.path.insert(0, "engines/other")
    from z3_cav_nlp_integration import Z3CAVNLPIntegration, CAV_PRIMARY_DEFAULT
    assert CAV_PRIMARY_DEFAULT is True
    z = Z3CAVNLPIntegration()
    h = z.health()
    assert h["primary"] == "cav_nlp" and "cav_available" in h and "legacy_available" in h
    out = z.formalize("x > 0")
    assert out["path"] in ("cav_nlp", "legacy", "none")
    legacy = Z3CAVNLPIntegration(primary=False, use_cav_nlp=False)
    out2 = legacy.formalize("x > 0")
    assert out2["path"] in ("legacy", "none")


def test_10_rese_stages_mcts_risk_shims():
    from rese.integrations.stages import STAGE_MAP, run_gate
    from rese.pipeline_adapter import requirements
    assert len(STAGE_MAP) == 9
    req = requirements()
    assert req["required_env"] and isinstance(req["missing"], list)
    assert req["ready"] == (not req["missing"])
    with pytest.raises(ValueError):
        from rese.integrations.stages import run_stage
        run_stage(99, {})
    with pytest.raises(ValueError):
        run_gate("phi9", {})
    from rese.mcts_protocols import MCTSProtocol
    m = MCTSProtocol(max_iterations=20)
    res = m.search(0, expand_fn=lambda s: [s + 1, s + 2],
                   rollout_fn=lambda s: float(s))
    assert res["best_state"] == 2 and res["root_visits"] == 20
    from rese.risk import LLMRiskAnalyzer, uncertainpy_quantify
    with pytest.raises(RuntimeError, match="uncertainpy not installed"):
        uncertainpy_quantify([1.0, 2.0])
    no_client = LLMRiskAnalyzer.__new__(LLMRiskAnalyzer)
    with pytest.raises(RuntimeError, match="LLM client unavailable"):
        no_client.analyze("hypothesis")
    from rese.lean_dito_shim import lean4_check, dito_prove
    with pytest.raises(RuntimeError, match="lean4_unavailable"):
        lean4_check("theorem t : True")
    with pytest.raises(RuntimeError, match="dito_unavailable"):
        dito_prove({})


def test_11_guardrails_remediation_lmql():
    from integrations.guardrails.sovereign_remediation import (
        apply_guardrails, Remediation, lmql_constrained_generate,
        guard_decomposition, DetectSecretsValidator)
    from integrations.guardrails.validators import PIIValidator
    ok = apply_guardrails("clean text", [PIIValidator()], on_violation=Remediation.FILTER)
    assert ok.passed is True
    bad = apply_guardrails("call me at test@example.com", [PIIValidator()],
                           on_violation=Remediation.FILTER)
    assert bad.passed is False and "REDACTED" in str(bad.output)
    sec = apply_guardrails("key sk-abcdefgh12345678", [DetectSecretsValidator()],
                           on_violation=Remediation.REFRAIN)
    assert sec.passed is False and sec.output == "[WITHHELD]"
    with pytest.raises(ValueError):
        apply_guardrails("sk-abcdefgh12345678", [DetectSecretsValidator()],
                         on_violation=Remediation.EXCEPTION)
    shim = lmql_constrained_generate("prompt", ["c"])
    assert shim["lmql_available"] is False and "lmql" in shim["reason"]
    g = guard_decomposition([{"id": "s1", "description": "clean step"}])
    assert g["guarded"] is True and len(g["sub_problems"]) == 1


def test_12_stub_integrations_real():
    sys.path.insert(0, "engines/other")
    sys.path.insert(0, "engines/decomposition")
    sys.path.insert(0, "engines/knowledge")
    sys.path.insert(0, "engines/plugins")
    from decomposition_recomposition_integration import SolutionSolver, quick_solve
    assert quick_solve("p").success is True
    from external_knowledge_integration import LocalKnowledgeConnector
    c = LocalKnowledgeConnector(documents=[{"content": "z3 solver proofs"}, {"content": "unrelated cooking"}])
    hits = c.query({"query": "z3 solver", "limit": 5})
    assert hits and hits[0].relevance_score >= 0.5
    assert c.validate_connection() is True
