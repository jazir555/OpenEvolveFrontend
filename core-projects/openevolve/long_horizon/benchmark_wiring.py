"""Benchmark wiring for long_horizon (benchmark-wiring-only change).

Connects engines/solutions/benchmark_extensions.py helpers to the batch and
evolution paths of this package without touching orchestration semantics:

  wire_learning_benchmark(engine)      -> LearningCurveBenchmark fed from
                                          LearningEngine._outcomes scores
  wire_ab_harness(engine, ...)         -> delegates to LearningEngine.run_ab_test
                                          when available, else local ABHarness
  batch_scores_from_orchestrator(...)  -> pulls per-batch score lists from a
                                          WorkflowOrchestrator run summary

If engines/solutions is not importable from this context, the wiring degrades
to documented TBD (functions raise with a clear message; nothing is faked).
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

try:
    from engines.solutions.benchmark_extensions import (  # type: ignore
        LearningCurveBenchmark,
        AdaptationBenchmark,
        ABHarness,
        consistency_variance_report,
        difference_in_differences,
        LocalBenchmarkRunner,
        BatchResult,
    )
    _HELPERS = True
except ImportError as _exc:  # pragma: no cover
    _HELPERS = False
    _IMPORT_ERROR = str(_exc)


def _need_helpers() -> None:
    if not _HELPERS:  # pragma: no cover
        raise RuntimeError(
            "benchmark_extensions not importable; add engines/ to sys.path "
            f"({_IMPORT_ERROR}). Nothing was faked.")


def wire_learning_benchmark(engine: Any) -> Any:
    """Build a LearningCurveBenchmark from a LearningEngine's outcomes."""
    _need_helpers()
    bench = LearningCurveBenchmark()
    outcomes = getattr(engine, "_outcomes", []) or []
    by_batch: Dict[str, List[float]] = {}
    for o in outcomes:
        key = getattr(o, "batch_id", None) or getattr(o, "strategy_used", "b0")
        by_batch.setdefault(str(key), []).append(
            float(getattr(o, "performance_score", 0.0)))
    for batch_id, scores in sorted(by_batch.items()):
        bench.add_scores(batch_id, scores)
    return bench


async def wire_ab_harness(engine: Any, test_name: str, hypothesis: str,
                          control_strategy: str, treatment_strategy: str,
                          test_context: Dict[str, Any],
                          sample_size: Optional[int] = None) -> Any:
    """A/B via LearningEngine.run_ab_test when present, else local harness."""
    run_ab = getattr(engine, "run_ab_test", None)
    if callable(run_ab):
        try:
            return await run_ab(test_name, hypothesis, control_strategy,
                                treatment_strategy, test_context, sample_size)
        except Exception as exc:
            logger.debug("engine run_ab_test failed, local fallback: %s", exc)
    _need_helpers()
    harness = ABHarness()
    outcomes = getattr(engine, "_outcomes", []) or []
    control = [float(o.performance_score) for o in outcomes
               if getattr(o, "strategy_used", "") == control_strategy]
    treatment = [float(o.performance_score) for o in outcomes
                 if getattr(o, "strategy_used", "") == treatment_strategy]
    return harness.evaluate(control, treatment)


def batch_scores_from_orchestrator(summary: Dict[str, Any]) -> List[BatchResult]:
    """Convert an orchestrator run summary into BatchResults.

    Expected summary shape: {"batches": [{"batch_id": str, "scores": [...]}]}.
    Unknown shapes return [] (documented, not fabricated).
    """
    _need_helpers()
    results = []
    batches = summary.get("batches", []) if isinstance(summary, dict) else []
    for b in batches:
        if isinstance(b, dict) and "scores" in b:
            results.append(BatchResult(
                batch_id=str(b.get("batch_id", "batch")),
                scores=[float(s) for s in b["scores"]]))
    return results


__all__ = ["wire_learning_benchmark", "wire_ab_harness",
           "batch_scores_from_orchestrator"]
