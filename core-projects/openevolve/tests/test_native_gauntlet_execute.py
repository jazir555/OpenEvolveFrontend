"""Native gauntlet integration tests (in-process, no HTTP, no API keys).

Exercises the native LoongFlowGauntletEvaluator library wiring that the
service layer calls via engines/other/gauntlet_manager.execute_gauntlet_native.
"""
import asyncio
import sys
from pathlib import Path

import pytest

from openevolve.gauntlets.loongflow_gauntlet import (
    LoongFlowGauntletConfig,
    LoongFlowGauntletEvaluator,
)
from openevolve.gauntlets.multi_round_orchestrator import (
    MultiRoundConfig,
    MultiRoundGauntletOrchestrator,
)


SOLUTION = """
def mean(values):
    if not values:
        raise ValueError("empty")
    return sum(values) / len(values)
"""
PROBLEM = "Compute the mean of a list of numbers"


def test_native_evaluator_importable():
    assert LoongFlowGauntletEvaluator is not None


def test_native_evaluator_in_process():
    cfg = LoongFlowGauntletConfig(quality_threshold=0.1, max_evaluations=10)
    ev = LoongFlowGauntletEvaluator(config=cfg)
    out = asyncio.run(ev.evaluate(solution=SOLUTION, problem=PROBLEM, domain="code", context={}))
    assert hasattr(out, "overall_score") or hasattr(out, "score")
    score = float(getattr(out, "overall_score", getattr(out, "score", 0.0)))
    assert 0.0 <= score <= 1.0


def test_native_multi_round_orchestrator_wiring():
    async def _go():
        orch = MultiRoundGauntletOrchestrator(config=MultiRoundConfig())
        state = await orch.execute_full_gauntlet(
            solution=SOLUTION, problem=PROBLEM, domain="code", context={"language": "python"}
        )
        return state
    state = asyncio.run(_go())
    assert state is not None
    assert getattr(state, "round1_result", None) is not None


def test_native_execute_signature_matches_service_contract():
    # Contract documented for the service agent: engines/other/gauntlet_manager
    # .execute_gauntlet_native(solution, problem="", domain="general",
    # context=None, config=None) -> dict with the keys below.
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "engines" / "other"))
    import gauntlet_manager as gm
    import inspect
    sig = inspect.signature(gm.execute_gauntlet_native)
    assert list(sig.parameters) == ["solution", "problem", "domain", "context", "config"]
    assert gm.NATIVE_GAUNTLET_AVAILABLE in (True, False)
    res = gm.execute_gauntlet_native(SOLUTION, PROBLEM, domain="code", context={"quality_threshold": 0.0})
    for key in ("passed", "overall_score", "confidence", "feedback",
                "strengths", "weaknesses", "suggestions",
                "native_available", "evaluation_time"):
        assert key in res
    # Honest degradation: native unavailable -> structured error, never fake pass.
    if not res.get("native_available"):
        assert res["passed"] is False and "error" in res
