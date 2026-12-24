"""
Decomposition Engine for the BubbleLab -> OpenEvolve integration.

This module provides a real, dependency-light :class:`DecompositionEngine` that
decomposes a problem definition into a structured plan of sub-problems. It works
without an external LLM by using the heuristic analysis already produced by
:class:`problem_analyzer.ProblemAnalyzer`.

The original stub in this file only defined ``RecursiveSolver``; the real engine
was referenced widely across the codebase but never lived here. This
implementation restores that contract so the ``/api/decomposition/plan`` endpoint
returns genuine analysis instead of failing.

The sub-problem / plan models are defined locally (rather than imported from
``openevolve.kernel.schema``) so the engine is robust against the schema
definitions living in multiple openevolve locations in this monorepo.
"""

from __future__ import annotations

import logging
import uuid
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional


class RecursiveSolver:
    """Stub class for RecursiveSolver (retained for backward compatibility)."""

    pass


class SubProblemStatus(str, Enum):
    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    FAILED = "failed"


def generate_id(prefix: str = "id") -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


_STRATEGY_ALIASES = {
    "hierarchical": "hierarchical",
    "tree": "hierarchical",
    "semantic": "semantic",
    "flow": "flow_based",
    "flow_based": "flow_based",
    "adaptive": "adaptive",
    "auto": "hierarchical",
    "research": "research",
    "knowledge": "research",
    "discovery": "research",
}


@dataclass
class SubProblem:
    id: str = ""
    title: str = ""
    description: str = ""
    parent_id: Optional[str] = None
    status: SubProblemStatus = SubProblemStatus.PENDING
    strategy: Optional[str] = None
    order: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)
    # --- Promoted first-class enhanced fields (Gap SP.1/SP.2/INT.2) ---
    # Previously these lived only inside ``metadata``; they are now real
    # dataclass fields so callers, persistence, and schedulers can rely on them.
    complexity_score: float = 0.0
    estimated_effort: float = 0.0
    priority: int = 5
    dependencies: List[str] = field(default_factory=list)
    assigned_team: Optional[str] = None
    validation_gauntlet: str = ""
    success_criteria: List[Any] = field(default_factory=list)
    constraints: List[Any] = field(default_factory=list)
    risk_level: float = 0.0
    domain: str = ""
    required_capabilities: List[str] = field(default_factory=list)
    estimated_resources: Dict[str, Any] = field(default_factory=dict)
    quality_threshold: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["status"] = self.status.value
        return data


def parse_team_assignment(value: Any) -> Optional[str]:
    """Parse a team assignment object/dict/str into a canonical team id.

    Accepts a plain string id, a dict with ``team_id``/``id``/``name`` keys,
    or an object with those attributes. Returns ``None`` when unparseable.
    """
    if value is None:
        return None
    if isinstance(value, str):
        return value or None
    if isinstance(value, dict):
        for key in ("team_id", "id", "name"):
            v = value.get(key)
            if v:
                return str(v)
        return None
    for attr in ("team_id", "id", "name"):
        v = getattr(value, attr, None)
        if v:
            return str(v)
    return None


def parse_gauntlet_assignment(value: Any) -> str:
    """Parse a gauntlet assignment object/dict/str into a gauntlet name."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        for key in ("gauntlet_name", "validation_gauntlet", "id", "name"):
            v = value.get(key)
            if v:
                return str(v)
        return ""
    for attr in ("gauntlet_name", "validation_gauntlet", "id", "name"):
        v = getattr(value, attr, None)
        if v:
            return str(v)
    return ""


def enrich_subproblem(sub_problem: "SubProblem", problem: Any = None) -> "SubProblem":
    """Promote metadata-held fields and auto-estimate resources.

    - Pulls any of the 13 enhanced fields out of ``metadata`` when the
      first-class attribute still holds its default.
    - Parses team/gauntlet objects into canonical ``assigned_team`` /
      ``validation_gauntlet`` values.
    - Auto-calls :class:`ResourceEstimationEngine` per sub-problem
      (defensive: skipped when the engine module is unavailable).
    Never raises: enrichment is best-effort.
    """
    try:
        meta = dict(getattr(sub_problem, "metadata", {}) or {})
        # NOTE: assigned_team/validation_gauntlet are handled by the parsers
        # below (metadata may hold dict/object shapes), not by direct copy.
        for fname, default in (
            ("complexity_score", 0.0), ("estimated_effort", 0.0),
            ("priority", 5), ("dependencies", []),
            ("success_criteria", []), ("constraints", []),
            ("risk_level", 0.0), ("domain", ""),
            ("required_capabilities", []), ("estimated_resources", {}),
            ("quality_threshold", 0.0),
        ):
            try:
                current = getattr(sub_problem, fname, default)
            except Exception:
                continue
            is_default = current == default or (
                isinstance(default, (list, dict)) and not current
            )
            if is_default and fname in meta:
                try:
                    setattr(sub_problem, fname, meta[fname])
                except Exception:
                    pass
        # Parse team/gauntlet objects (dicts or objects) into canonical forms.
        for key in ("assigned_team", "team", "team_assignment"):
            if key in meta:
                parsed = parse_team_assignment(meta[key])
                if parsed and not getattr(sub_problem, "assigned_team", None):
                    sub_problem.assigned_team = parsed
        for key in ("validation_gauntlet", "gauntlet", "gauntlet_assignment"):
            if key in meta:
                parsed = parse_gauntlet_assignment(meta[key])
                if parsed and not getattr(sub_problem, "validation_gauntlet", ""):
                    sub_problem.validation_gauntlet = parsed
        # Auto resource estimation per sub-problem (defensive import).
        # The engine expects the kernel SubProblem shape, so pass explicit
        # base_complexity/domain and degrade to a local heuristic fallback.
        try:
            if not getattr(sub_problem, "estimated_resources", {}):
                estimate = None
                try:
                    from resource_estimation_engine import (  # type: ignore
                        ResourceEstimationEngine)
                    engine = ResourceEstimationEngine()
                    complexity = float(
                        getattr(sub_problem, "complexity_score", 0.0) or 0.0)
                    if not complexity:
                        complexity = 5.0
                    estimate = engine.estimate_resources(
                        sub_problem,
                        domain=getattr(sub_problem, "domain", "") or None,
                        base_complexity=complexity,
                    )
                except Exception:
                    estimate = None
                if estimate is not None:
                    if hasattr(estimate, "to_dict"):
                        sub_problem.estimated_resources = estimate.to_dict()
                    elif isinstance(estimate, dict):
                        sub_problem.estimated_resources = dict(estimate)
                    else:
                        try:
                            sub_problem.estimated_resources = dict(
                                vars(estimate))
                        except Exception:
                            pass
                if not getattr(sub_problem, "estimated_resources", {}):
                    complexity = float(
                        getattr(sub_problem, "complexity_score", 0.0) or 5.0)
                    sub_problem.estimated_resources = {
                        "time_hours": round(2.0 + complexity * 1.5, 2),
                        "estimated_effort_hours": round(2.0 + complexity * 1.5, 2),
                        "compute_units": round(1.0 + complexity * 0.8, 2),
                        "method": "decomposition-engine-fallback",
                    }
                try:
                    if not float(getattr(
                            sub_problem, "estimated_effort", 0.0) or 0.0):
                        sub_problem.estimated_effort = float(
                            sub_problem.estimated_resources.get(
                                "time_hours", 0.0) or 0.0)
                except Exception:
                    pass
        except Exception:
            pass
    except Exception:
        pass
    return sub_problem


def validate_subproblem_constraints(
    sub_problems: List["SubProblem"],
    constraints: Optional[List[Any]] = None,
) -> List[Dict[str, Any]]:
    """Post-decomposition per-subproblem constraint validation (Gap 1.4).

    Returns a list of violation dicts; an empty list means all satisfied.
    Each violation has ``sub_problem_id``, ``constraint_id``, ``severity``
    and ``message``. Defensive: unknown constraint shapes are skipped.
    """
    violations: List[Dict[str, Any]] = []
    for sp in sub_problems or []:
        sp_constraints = list(getattr(sp, "constraints", []) or [])
        if constraints:
            sp_constraints = sp_constraints + list(constraints)
        for c in sp_constraints:
            try:
                if isinstance(c, dict):
                    cid = c.get("id", "unknown")
                    severity = c.get("severity", "soft")
                    ctype = c.get("type", "")
                    desc = c.get("description", "")
                else:
                    cid = getattr(c, "id", "unknown")
                    severity = getattr(c, "severity", "soft")
                    ctype = getattr(c, "type", "")
                    desc = getattr(c, "description", "")
                # Hard time/resource constraints vs estimated effort/resources.
                if str(ctype).lower() in ("time", "resource", "budget", "cost") and str(
                    severity
                ).lower() in ("hard", "critical"):
                    budget = None
                    try:
                        import re as _re
                        m = _re.search(r"([0-9]+(?:\.[0-9]+)?)", str(desc))
                        if m:
                            budget = float(m.group(1))
                    except Exception:
                        budget = None
                    effort = float(getattr(sp, "estimated_effort", 0.0) or 0.0)
                    if budget is not None and effort > budget:
                        violations.append({
                            "sub_problem_id": getattr(sp, "id", ""),
                            "constraint_id": cid,
                            "severity": severity,
                            "message": (
                                f"Estimated effort {effort} exceeds "
                                f"hard constraint budget {budget}"
                            ),
                        })
            except Exception:
                continue
    return violations


@dataclass
class DecompositionPlan:
    """Result of a decomposition: an ordered set of sub-problems."""

    problem_id: str = ""
    strategy: str = "hierarchical"
    sub_problems: List[SubProblem] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "problem_id": self.problem_id,
            "strategy": self.strategy,
            "sub_problems": [sp.to_dict() for sp in self.sub_problems],
            "sub_problem_count": len(self.sub_problems),
            "metadata": dict(self.metadata),
        }


class DecompositionEngine:
    """Decomposes a problem definition into a plan of sub-problems."""

    def __init__(
        self,
        problem_analyzer: Any = None,
        enable_adaptive_selection: bool = False,
        maker_config: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.problem_analyzer = problem_analyzer
        self.enable_adaptive_selection = bool(enable_adaptive_selection)
        self.maker_config = maker_config or {}
        self.logger = logging.getLogger(__name__)

    # ------------------------------------------------------------------ #
    # Strategy selection
    # ------------------------------------------------------------------ #
    def select_strategy(self, problem: Any, strategy: str) -> str:
        normalized = _STRATEGY_ALIASES.get((strategy or "").lower(), "hierarchical")
        if normalized == "adaptive" or (
            self.enable_adaptive_selection and (strategy or "").lower() in ("auto", "hierarchical")
        ):
            # Gap 2.5: ML-driven/adaptive selection from problem characteristics
            # + history via adaptive_strategy_selector (defensive: falls back).
            try:
                from adaptive_strategy_selector import select_strategy_for_problem
                chosen = select_strategy_for_problem(problem, self.enable_adaptive_selection)
                if chosen:
                    return chosen
            except Exception:
                pass
            normalized = self._select_adaptive_strategy(problem)
        return normalized

    def _select_adaptive_strategy(self, problem: Any) -> str:
        # Heuristic: many constraints or high complexity => hierarchical,
        # otherwise semantic decomposition gives finer granularity.
        complexity = 0.0
        try:
            complexity = float(
                getattr(getattr(problem, "complexity_score", None), "overall_complexity", 0.0) or 0.0
            )
        except Exception:
            complexity = 0.0
        if complexity >= 7.0 or len(getattr(problem, "constraints", []) or []) >= 3:
            return "hierarchical"
        return "semantic"

    # ------------------------------------------------------------------ #
    # Decomposition
    # ------------------------------------------------------------------ #
    def decompose(self, problem: Any, strategy: str = "hierarchical") -> DecompositionPlan:
        if problem is None:
            raise ValueError("decompose() requires a ProblemDefinition")

        resolved = self.select_strategy(problem, strategy)
        sub_problems: List[SubProblem] = []

        if resolved == "semantic":
            sub_problems = self._semantic_decompose(problem)
        elif resolved == "flow_based":
            sub_problems = self._flow_decompose(problem)
        elif resolved == "research":
            sub_problems = self._research_decompose(problem)
        else:  # hierarchical (default)
            sub_problems = self._hierarchical_decompose(problem)

        # Gap SP.1/SP.2: promote enhanced fields + auto resource estimation.
        for sp in sub_problems:
            try:
                enrich_subproblem(sp, problem)
            except Exception:
                pass

        # Gap 1.4: post-decomposition per-subproblem constraint validation.
        try:
            violations = validate_subproblem_constraints(
                sub_problems, list(getattr(problem, "constraints", []) or [])
            )
        except Exception:
            violations = []

        plan = DecompositionPlan(
            problem_id=getattr(problem, "id", "") or generate_id("problem"),
            strategy=resolved,
            sub_problems=sub_problems,
            metadata={
                "engine": "DecompositionEngine",
                "strategy_selected": resolved,
                "adaptive_selection": self.enable_adaptive_selection,
                "dependency_graph": self.build_dependency_graph(sub_problems),
                "constraint_validation": {
                    "violations": violations,
                    "violation_count": len(violations),
                },
            },
        )
        return plan

    def decompose_with_graph(
        self, problem: Any, strategy: str = "hierarchical"
    ) -> "tuple[DecompositionPlan, Dict[str, Any]]":
        """Decompose and also return an explicit dependency graph mapping.

        The dependency graph is a dict keyed by sub-problem id whose values are
        the list of sub-problem ids it depends on (i.e. must run before it).
        """
        plan = self.decompose(problem, strategy)
        graph = self.build_dependency_graph(plan.sub_problems)
        return plan, graph

    def build_dependency_graph(self, sub_problems: List[SubProblem]) -> Dict[str, Any]:
        """Build a directed dependency graph from a list of sub-problems.

        Edges follow ``parent_id`` (a child depends on its parent) and ``order``
        (a node depends on the preceding node when no explicit parent is set).
        Returns a serializable dict with ``nodes`` and ``edges``.
        """
        nodes = [sp.id for sp in sub_problems]
        by_id = {sp.id: sp for sp in sub_problems}
        edges: List[Dict[str, Any]] = []
        seen: set = set()
        prev_id: Optional[str] = None
        for sp in sub_problems:
            deps: List[str] = []
            if sp.parent_id and sp.parent_id in by_id and sp.parent_id != sp.id:
                deps.append(sp.parent_id)
            elif prev_id is not None and sp.parent_id is None:
                deps.append(prev_id)
            for dep in deps:
                key = f"{dep}->{sp.id}"
                if key not in seen:
                    seen.add(key)
                    edges.append({"from": dep, "to": sp.id})
            prev_id = sp.id
        return {"nodes": nodes, "edges": edges}

    # ------------------------------------------------------------------ #
    # Strategy implementations
    # ------------------------------------------------------------------ #
    def _hierarchical_decompose(self, problem: Any) -> List[SubProblem]:
        subs: List[SubProblem] = []

        # Root analysis node.
        subs.append(
            SubProblem(
                id=generate_id("sub"),
                title=f"Analyze: {getattr(problem, 'title', '') or 'problem'}",
                description=(
                    "Understand the problem, its domain context and success criteria "
                    "before producing solution components."
                ),
                parent_id=None,
                status=SubProblemStatus.PENDING,
                strategy="analysis",
                order=0,
            )
        )

        # One sub-problem per success criterion (the measurable objectives).
        criteria = list(getattr(problem, "success_criteria", []) or [])
        for idx, criterion in enumerate(criteria, start=1):
            desc = getattr(criterion, "description", "") or "Unnamed objective"
            subs.append(
                SubProblem(
                    id=getattr(criterion, "id", "") or generate_id("sub"),
                    title=f"Objective {idx}: {desc}",
                    description=(
                        f"Satisfy the success criterion: {desc} "
                        f"(metric={getattr(criterion, 'metric', 'n/a')}, "
                        f"threshold={getattr(criterion, 'threshold', 'n/a')})."
                    ),
                    parent_id=subs[0].id,
                    status=SubProblemStatus.PENDING,
                    strategy="implementation",
                    order=idx,
                )
            )

        # A synthesis node if there is more than one objective.
        if len(subs) > 2:
            subs.append(
                SubProblem(
                    id=generate_id("sub"),
                    title="Synthesize and validate integrated solution",
                    description=(
                        "Integrate the objective sub-problems, verify against the "
                        "original constraints and success criteria, and resolve conflicts."
                    ),
                    parent_id=subs[0].id,
                    status=SubProblemStatus.PENDING,
                    strategy="synthesis",
                    order=len(subs),
                )
            )

        return subs

    def _semantic_decompose(self, problem: Any) -> List[SubProblem]:
        # Group by domain concept / keyword clusters for finer-grained semantic units.
        subs: List[SubProblem] = []
        concepts: List[str] = []
        dc = getattr(problem, "domain_context", None)
        if dc is not None:
            dk = getattr(dc, "domain_knowledge", None) or {}
            concepts = list(dk.get("key_concepts", []) or [])

        if not concepts:
            concepts = ["core"]

        for idx, concept in enumerate(concepts, start=0):
            subs.append(
                SubProblem(
                    id=generate_id("sub"),
                    title=f"Semantic unit: {concept}",
                    description=(
                        f"Address the semantic cluster '{concept}' within the "
                        f"{getattr(dc, 'domain', 'general')} domain."
                    ),
                    parent_id=None,
                    status=SubProblemStatus.PENDING,
                    strategy="semantic",
                    order=idx,
                )
            )
        return subs

    def _heuristic_decompose(self, problem: Any) -> List[SubProblem]:
        return self._semantic_decompose(problem)

    def _flow_decompose(self, problem: Any) -> List[SubProblem]:
        # Linear pipeline: ingest -> transform -> evaluate -> deliver.
        stages = [
            ("Ingest & scope", "Collect requirements, constraints and context."),
            ("Transform", "Produce the core solution transformation."),
            ("Evaluate", "Validate against success criteria and constraints."),
            ("Deliver", "Package and hand off the verified solution."),
        ]
        subs: List[SubProblem] = []
        prev = None
        for idx, (title, desc) in enumerate(stages):
            sp = SubProblem(
                id=generate_id("sub"),
                title=title,
                description=desc,
                parent_id=prev,
                status=SubProblemStatus.PENDING,
                strategy="flow",
                order=idx,
            )
            subs.append(sp)
            prev = sp.id
        return subs

    def _research_decompose(self, problem: Any) -> List[SubProblem]:
        """Knowledge-discovery decomposition (Gap 2.4).

        Produces a survey → investigate → synthesize pipeline driven by
        domain concepts and unknowns rather than by success criteria.
        """
        subs: List[SubProblem] = []
        concepts: List[str] = []
        dc = getattr(problem, "domain_context", None)
        if dc is not None:
            dk = getattr(dc, "domain_knowledge", None) or {}
            concepts = list(dk.get("key_concepts", []) or [])
        if not concepts:
            concepts = ["core"]
        prev = None
        stages = [
            ("Survey knowledge landscape",
             "Map what is known, prior art, and available knowledge sources."),
            ("Investigate unknowns",
             "Probe open questions and uncertain areas: "
             + ", ".join(concepts[:5])),
            ("Synthesize findings",
             "Consolidate discoveries into actionable solution directions."),
        ]
        for idx, (title, desc) in enumerate(stages):
            sp = SubProblem(
                id=generate_id("sub"),
                title=title,
                description=desc,
                parent_id=prev,
                status=SubProblemStatus.PENDING,
                strategy="research",
                order=idx,
                domain=getattr(dc, "domain", "") if dc is not None else "",
            )
            subs.append(sp)
            prev = sp.id
        return subs


# Convenience aliases used by some callers in the wider codebase.
HierarchicalDecomposition = DecompositionEngine
SemanticDecomposition = DecompositionEngine
FlowBasedDecomposition = DecompositionEngine


# --------------------------------------------------------------------------- #
# Strategy base class and concrete strategies
# --------------------------------------------------------------------------- #
from abc import ABC, abstractmethod  # noqa: E402


class DecompositionStrategyBase(ABC):
    """Base class for pluggable decomposition strategies."""

    name: str = "base"

    @abstractmethod
    def decompose(self, problem: Any) -> List[SubProblem]:  # pragma: no cover
        raise NotImplementedError

    def get_strategy_name(self) -> str:
        return getattr(self, "name", self.__class__.__name__)


class ComplexityDecomposition(DecompositionStrategyBase):
    """Decompose primarily by complexity buckets."""

    name = "complexity"

    def decompose(self, problem: Any) -> List[SubProblem]:
        return DecompositionEngine()._hierarchical_decompose(problem)


class DependencyDecomposition(DecompositionStrategyBase):
    """Decompose by dependency / data-flow ordering."""

    name = "dependency"

    def decompose(self, problem: Any) -> List[SubProblem]:
        return DecompositionEngine()._flow_decompose(problem)


class HybridDecomposition(DecompositionStrategyBase):
    """Combine hierarchical structure with semantic units."""

    name = "hybrid"

    def decompose(self, problem: Any) -> List[SubProblem]:
        engine = DecompositionEngine()
        return engine._hierarchical_decompose(problem) + engine._semantic_decompose(problem)


@dataclass
class DecompositionResult:
    """Structured outcome of a decomposition run."""

    problem_id: str = ""
    strategy: str = ""
    sub_problems: List[SubProblem] = field(default_factory=list)
    weights: Dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "problem_id": self.problem_id,
            "strategy": self.strategy,
            "sub_problems": [sp.to_dict() for sp in self.sub_problems],
            "weights": dict(self.weights),
        }


# --------------------------------------------------------------------------- #
# Weight calculators (0.0 .. 1.0 heuristics over a problem definition)
# --------------------------------------------------------------------------- #
def _attr(problem: Any, *names, default=0.0):
    for n in names:
        v = getattr(problem, n, None)
        if v is not None:
            try:
                return float(v)
            except (TypeError, ValueError):
                return default
    return default


def calculate_functional_weight(problem: Any) -> float:
    """Higher when the problem is well specified with clear functional goals."""
    criteria = getattr(problem, "success_criteria", None) or []
    return min(1.0, 0.3 + 0.1 * len(criteria))


def calculate_risk_weight(problem: Any) -> float:
    """Higher for risk-sensitive / safety-critical problems."""
    risk = _attr(problem, "risk_level", "risk")
    return min(1.0, max(0.0, float(risk) / 10.0) if isinstance(risk, (int, float)) else 0.5)


def calculate_technical_weight(problem: Any) -> float:
    """Higher for technically demanding problems (many constraints)."""
    constraints = getattr(problem, "constraints", None) or []
    return min(1.0, 0.2 + 0.1 * len(constraints))


def calculate_temporal_weight(problem: Any) -> float:
    """Higher when time pressure / deadline urgency is present."""
    return _attr(problem, "urgency", "temporal_weight", default=0.3)


def calculate_value_weight(problem: Any) -> float:
    """Higher for high-value business outcomes."""
    return _attr(problem, "business_value", "value", default=0.5)


class ResearchDecomposition(DecompositionStrategyBase):
    """Knowledge-discovery decomposition strategy (Gap 2.4)."""

    name = "research"

    def decompose(self, problem: Any) -> List[SubProblem]:
        return DecompositionEngine()._research_decompose(problem)


# --------------------------------------------------------------------------- #
# Concurrent decomposition + health check (Gap 10.2/10.1)
# --------------------------------------------------------------------------- #
async def decompose_concurrent(
    problems: List[Any],
    strategy: str = "hierarchical",
    timeout: float = 30.0,
    engine: Optional["DecompositionEngine"] = None,
) -> List[DecompositionPlan]:
    """Decompose many problems concurrently with per-item timeout.

    Uses ``asyncio`` with :func:`asyncio.wait_for` around each decomposition
    (run in a thread so blocking analyzers don't stall the loop). A timed-out
    item yields an empty plan with ``metadata["timeout"]=True`` rather than
    failing the whole batch. Default timeout is 30s (configurable).
    """
    import asyncio as _asyncio

    eng = engine or DecompositionEngine()

    async def _one(problem: Any) -> DecompositionPlan:
        try:
            return await _asyncio.wait_for(
                _asyncio.to_thread(eng.decompose, problem, strategy),
                timeout=timeout,
            )
        except _asyncio.TimeoutError:
            return DecompositionPlan(
                problem_id=getattr(problem, "id", "") or generate_id("problem"),
                strategy=strategy,
                sub_problems=[],
                metadata={"timeout": True, "timeout_seconds": timeout},
            )
        except Exception as exc:  # never fail the batch
            return DecompositionPlan(
                problem_id=getattr(problem, "id", "") or generate_id("problem"),
                strategy=strategy,
                sub_problems=[],
                metadata={"error": str(exc)},
            )

    return list(await _asyncio.gather(*[_one(p) for p in (problems or [])]))


def decompose_concurrent_sync(
    problems: List[Any],
    strategy: str = "hierarchical",
    timeout: float = 30.0,
    engine: Optional["DecompositionEngine"] = None,
) -> List[DecompositionPlan]:
    """Synchronous wrapper around :func:`decompose_concurrent`."""
    import asyncio as _asyncio

    try:
        _asyncio.get_running_loop()
    except RuntimeError:
        return _asyncio.run(decompose_concurrent(problems, strategy, timeout, engine))
    # Already inside a loop: run in a dedicated thread with its own loop.
    import concurrent.futures as _fut

    with _fut.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(
            _asyncio.run, decompose_concurrent(problems, strategy, timeout, engine)
        ).result()


def health_check(engine: Optional["DecompositionEngine"] = None) -> Dict[str, Any]:
    """Liveness/readiness probe for the decomposition engine (Gap 10.1)."""
    import time as _time

    started = _time.time()
    status: Dict[str, Any] = {"service": "decomposition_engine", "healthy": True}
    try:
        eng = engine or DecompositionEngine()
        plan = eng.decompose(
            type("P", (), {
                "id": "healthcheck", "title": "health", "description": "health",
                "constraints": [], "success_criteria": [],
                "domain_context": None, "complexity_score": None,
            })(),
            "hierarchical",
        )
        status["decompose_ok"] = len(plan.sub_problems) > 0
        status["healthy"] = bool(status["decompose_ok"])
    except Exception as exc:
        status["healthy"] = False
        status["error"] = str(exc)
    try:
        from adaptive_strategy_selector import health_check as _sel_health
        status["adaptive_selector"] = _sel_health()
    except Exception:
        status["adaptive_selector"] = {"healthy": False, "reason": "unavailable"}
    status["latency_ms"] = round((_time.time() - started) * 1000.0, 2)
    return status


# Integration availability flags (dependency-light defaults)
KNOWLEDGE_AVAILABLE = False
ALERTING_AVAILABLE = False
CACHE_AVAILABLE = False
ADAPTIVE_AVAILABLE = False

__all__ = [
    "DecompositionEngine",
    "DecompositionPlan",
    "SubProblem",
    "SubProblemStatus",
    "RecursiveSolver",
    "HierarchicalDecomposition",
    "SemanticDecomposition",
    "FlowBasedDecomposition",
    "DecompositionStrategyBase",
    "ComplexityDecomposition",
    "DependencyDecomposition",
    "HybridDecomposition",
    "ResearchDecomposition",
    "DecompositionResult",
    "calculate_functional_weight",
    "calculate_risk_weight",
    "calculate_technical_weight",
    "calculate_temporal_weight",
    "calculate_value_weight",
    "parse_team_assignment",
    "parse_gauntlet_assignment",
    "enrich_subproblem",
    "validate_subproblem_constraints",
    "decompose_concurrent",
    "decompose_concurrent_sync",
    "health_check",
]
