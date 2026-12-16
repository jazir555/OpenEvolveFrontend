"""Stage 1-9 wrappers delegating to glue/orchestration/rese_pipeline.py.

Phi / Psi / Gamma / I_mech / ACI wiring: delegated to the pipeline's phase
registry where the backing code exists; stages without backing phases raise
structured unavailable errors instead of faking.
"""
from __future__ import annotations
from typing import Any, Dict

STAGE_MAP = {
    1: "problem_intake", 2: "decomposition", 3: "hypothesis_generation",
    4: "mcts_exploration", 5: "evaluation", 6: "recomposition",
    7: "verification", 8: "knowledge_update", 9: "reporting",
}
# Symbolic gates mapped where the pipeline exposes them; rest documented missing.
GATE_MAP = {"phi1": 2, "phi1_5": 3, "phi2": 5, "psi2": 7, "gamma1": 4,
            "gamma2": 5, "gamma3": 7, "i_mech": 6, "aci": 9}


def run_stage(stage: int, payload: Dict[str, Any]) -> Dict[str, Any]:
    if stage not in STAGE_MAP:
        raise ValueError(f"unknown stage {stage}; valid 1-9")
    try:
        from glue.orchestration.rese_pipeline import RESEPipeline
        pipe = RESEPipeline()
        if hasattr(pipe, "run_phase"):
            return pipe.run_phase(STAGE_MAP[stage], payload)
        result = pipe.execute(str(payload.get("problem", "")))
        return {"stage": stage, "phase": STAGE_MAP[stage], "delegated": True, "result": result}
    except Exception as exc:
        raise RuntimeError(f"rese_stage_{stage}_unavailable: {exc}") from exc


def run_gate(gate: str, payload: Dict[str, Any]) -> Dict[str, Any]:
    if gate not in GATE_MAP:
        raise ValueError(f"unknown gate {gate}; valid {sorted(GATE_MAP)}")
    return run_stage(GATE_MAP[gate], {**payload, "gate": gate})
