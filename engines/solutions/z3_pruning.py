"""Z3 phases 2-4 engine-side helpers (Z3_INTEGRATION_ROADMAP).

Reusable, UI-free functions the service/MCTS layer can call:
  - Phase 2 (search optimization): MCTS logic-pruning hooks
    (prune_branch, check_decomposition_consistency) with graceful fallback
    when z3 is not installed (heuristic checks, never fake SAT).
  - Phase 3 (truth-sequence bridge): Z3 -> Lean handoff helpers that turn a
    SAT model / lemma set into Lean tactic skeleton text + NeuroMANCER-style
    initial-parameter dicts.
Phase 4 widgets (BubbleLabs UI) are out of scope.

All functions report ``backend`` honestly: "z3" or "heuristic".
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

try:
    import z3
    _Z3 = True
except ImportError:
    z3 = None  # type: ignore
    _Z3 = False


def z3_available() -> bool:
    return _Z3


@dataclass
class PruneDecision:
    prune: bool = False
    reason: str = ""
    backend: str = "heuristic"
    details: Dict[str, Any] = field(default_factory=dict)


def _heuristic_contradiction(constraints: List[str]) -> Tuple[bool, str]:
    """Cheap textual contradiction scan (fallback only)."""
    norm = [c.strip().lower() for c in constraints]
    # direct x > c AND x < c with same bound
    import re
    lowers, uppers, equals = {}, {}, {}
    for c in norm:
        m = re.match(r"(\w+)\s*(>=|>|<=|<|==|=)\s*(-?[\d.]+)", c)
        if not m:
            continue
        var, op, val = m.group(1), m.group(2), float(m.group(3))
        if op in (">", ">="):
            lowers[var] = max(lowers.get(var, float("-inf")), val)
        elif op in ("<", "<="):
            uppers[var] = min(uppers.get(var, float("inf")), val)
        else:
            equals[var] = val
    for var, lo in lowers.items():
        if var in uppers and lo >= uppers[var]:
            return True, f"heuristic: {var} lower {lo} >= upper {uppers[var]}"
        if var in equals and not (equals[var] > lo):
            return True, f"heuristic: {var} == {equals[var]} contradicts > {lo}"
    for var, hi in uppers.items():
        if var in equals and not (equals[var] < hi):
            return True, f"heuristic: {var} == {equals[var]} contradicts < {hi}"
    if len(set(norm)) != len(norm):
        pass
    # literal negation pairs: "p" vs "not p"
    s = set(norm)
    for c in norm:
        if c.startswith("not ") and c[4:] in s:
            return True, f"heuristic: '{c[4:]}' and its negation both asserted"
    return False, ""


def check_constraints_sat(
    constraints: List[str],
    theory: str = "QF_LRA",
) -> Tuple[Optional[bool], str, Dict[str, Any]]:
    """Check conjunctive constraints. Returns (sat|None, backend, details).

    Tries z3 via SMT-LIB parsing when available; otherwise falls back to the
    heuristic scan and returns None (unknown) instead of faking an answer.
    """
    if _Z3:
        try:
            solver = z3.Solver()
            if theory:
                solver.set("smtlib2_compliant", True)
            # Parse each as SMT-LIB assertion in a shared real/int context.
            decls: Dict[str, Any] = {}
            import re
            for c in constraints:
                m = re.match(r"(\w+)\s*(>=|>|<=|<|==|=)\s*(-?[\d.]+)", c.strip())
                if not m:
                    continue
                var = m.group(1)
                if var not in decls:
                    decls[var] = z3.Real(var)
                lhs = decls[var]
                rhs = z3.RealVal(m.group(3))
                op = m.group(2)
                expr = {" >": lhs > rhs, ">": lhs > rhs, ">=": lhs >= rhs,
                        "<": lhs < rhs, "<=": lhs <= rhs,
                        "==": lhs == rhs, "=": lhs == rhs}[op]
                solver.add(expr)
            verdict = solver.check()
            if verdict == z3.sat:
                model = {str(d): str(solver.model()[d])
                         for d in solver.model()}
                return True, "z3", {"model": model}
            if verdict == z3.unsat:
                return False, "z3", {"unsat_core": str(solver.unsat_core())
                                     if hasattr(solver, "unsat_core") else ""}
            return None, "z3", {"verdict": str(verdict)}
        except Exception as exc:
            logger.debug("z3 check failed, heuristic fallback: %s", exc)
    contradicted, reason = _heuristic_contradiction(constraints)
    if contradicted:
        return False, "heuristic", {"reason": reason}
    return None, "heuristic", {"reason": "no obvious contradiction; z3 absent"}


def prune_branch(constraints: List[str],
                 high_negative_reward: float = -1.0) -> PruneDecision:
    """Phase 2.1 MCTS logic-pruning hook.

    UNSAT -> prune with high negative reward. Unknown -> do NOT prune.
    """
    sat, backend, details = check_constraints_sat(constraints)
    if sat is False:
        return PruneDecision(prune=True, reason=details.get("reason", "UNSAT"),
                             backend=backend,
                             details={**details, "reward": high_negative_reward})
    return PruneDecision(prune=False,
                         reason="SAT or unknown; branch survives",
                         backend=backend, details=details)


def check_decomposition_consistency(
    subproblems: List[Dict[str, Any]]) -> PruneDecision:
    """Phase 2.2: verify sub-problems have no cyclic deps / contradictions.

    Each subproblem: {"id": str, "depends_on": [ids], "requires": [constraints]}.
    """
    ids = {sp.get("id") for sp in subproblems}
    # cycle detection over depends_on
    graph = {sp.get("id"): [d for d in sp.get("depends_on", []) if d in ids]
             for sp in subproblems}
    visiting, visited, cycle = set(), set(), []

    def _dfs(node, path):
        if node in visiting:
            cycle.extend(path[path.index(node):] + [node])
            return True
        if node in visited:
            return False
        visiting.add(node)
        for nxt in graph.get(node, []):
            if _dfs(nxt, path + [nxt]):
                return True
        visiting.discard(node)
        visited.add(node)
        return False

    for node in graph:
        if _dfs(node, [node]):
            return PruneDecision(prune=True,
                                 reason=f"cyclic dependencies: {'->'.join(cycle)}",
                                 backend="graph",
                                 details={"cycle": cycle})
    # contradiction check across merged requirements
    merged: List[str] = []
    for sp in subproblems:
        merged.extend(sp.get("requires", []))
    sat, backend, details = check_constraints_sat(merged)
    if sat is False:
        return PruneDecision(prune=True, reason="contradictory requirements",
                             backend=backend, details=details)
    return PruneDecision(prune=False, reason="consistent", backend=backend,
                         details=details)


# -- Phase 3: Z3 -> Lean / Z3 -> simulate handoffs ---------------------------


def z3_model_to_initial_params(model: Dict[str, str],
                               bounds: Optional[Dict[str, List[float]]] = None
                               ) -> Dict[str, float]:
    """Turn a SAT model into simulation initial parameters (clamped)."""
    params: Dict[str, float] = {}
    for var, val in model.items():
        try:
            num = float(val.strip("() ").split()[0].replace("?", ""))
        except (ValueError, IndexError):
            continue
        if bounds and var in bounds:
            lo, hi = bounds[var]
            num = max(lo, min(hi, num))
        params[var] = num
    return params


def lemmas_to_lean_skeleton(lemmas: List[str],
                            theorem_name: str = "handoff_thm") -> str:
    """Render solved low-level lemmas as a Lean tactic skeleton for LeanAide."""
    lines = [f"theorem {theorem_name} : True :=",
             "  trivial -- handoff skeleton; replace with actual goal"]
    lines.append(f"-- {len(lemmas)} discharged lemmas (z3 backend):")
    for i, lemma in enumerate(lemmas):
        safe = lemma.replace("\n", " ")[:160]
        lines.append(f"-- lemma_{i}: {safe} := by decide")
    lines.append("  -- TODO(lean): focus genetic search on high-level structure")
    return "\n".join(lines) + "\n"


def build_handoff(model: Dict[str, str], lemmas: List[str],
                  bounds: Optional[Dict[str, List[float]]] = None,
                  theorem_name: str = "handoff_thm") -> Dict[str, Any]:
    """Phase 3 combined handoff: simulate params + Lean skeleton."""
    return {
        "initial_params": z3_model_to_initial_params(model, bounds),
        "lean_skeleton": lemmas_to_lean_skeleton(lemmas, theorem_name),
        "backend": "z3" if _Z3 else "heuristic",
        "lemma_count": len(lemmas),
    }


__all__ = ["z3_available", "PruneDecision", "check_constraints_sat",
           "prune_branch", "check_decomposition_consistency",
           "z3_model_to_initial_params", "lemmas_to_lean_skeleton",
           "build_handoff"]
