"""Benchmarking extensions (BENCHMARKING_GUIDE + long_horizon).

Implements: learning/adaptation benchmarks, consistency-variance analysis,
A/B harness, Bayesian exploration (UCB/Thompson helpers) and causal-inference
helpers (ATE via IPW + difference-in-differences). All wired to accept batch
score dicts so long_horizon WorkflowOrchestrator / LearningEngine can feed
real evolution outcomes.

Infra honesty: helpers that need Redis/Celery raise InfraMissingError with a
clear message instead of faking distribution; local in-process backends are
provided for everything else. No Redis/Celery imports at module load.
"""
from __future__ import annotations

import logging
import math
import random
import statistics
import threading
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)


class InfraMissingError(RuntimeError):
    """Raised when an op needs absent infra (Redis/Celery) instead of faking."""


def require_distributed(backend: str = "redis") -> None:
    backends = {"redis": "redis", "celery": "celery"}
    name = backends.get(backend, backend)
    try:
        __import__(name)
    except ImportError:
        raise InfraMissingError(
            f"distributed backend {name!r} is not installed. "
            f"Install {name} and configure a broker to run distributed "
            f"benchmarks; use the local in-process runners otherwise.")


# -- generic batch protocol -----------------------------------------------------

@dataclass
class BatchResult:
    batch_id: str = ""
    scores: List[float] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def mean(self) -> float:
        return sum(self.scores) / len(self.scores) if self.scores else 0.0


# -- 1. learning / adaptation benchmarks ------------------------------------------

class LearningCurveBenchmark:
    """Measures improvement slope + sample efficiency over batch sequence."""

    def __init__(self):
        self.batches: List[BatchResult] = []

    def add_batch(self, batch: BatchResult) -> None:
        self.batches.append(batch)

    def add_scores(self, batch_id: str, scores: List[float]) -> None:
        self.add_batch(BatchResult(batch_id=batch_id, scores=list(scores)))

    def report(self) -> Dict[str, Any]:
        means = [b.mean for b in self.batches]
        if not means:
            return {"n_batches": 0}
        # least-squares slope of mean-vs-batch-index
        n = len(means)
        xs = list(range(n))
        xbar, ybar = sum(xs) / n, sum(means) / n
        denom = sum((x - xbar) ** 2 for x in xs) or 1.0
        slope = sum((x - xbar) * (y - ybar) for x, y in zip(xs, means)) / denom
        return {
            "n_batches": n,
            "first_mean": means[0], "last_mean": means[-1],
            "improvement": means[-1] - means[0],
            "slope_per_batch": slope,
            "adapted": means[-1] > means[0],
            "sample_efficiency": (means[-1] - means[0]) / n,
        }


class AdaptationBenchmark:
    """Regime-shift adaptation: how fast mean recovers after a shift batch."""

    def __init__(self, shift_at: int = 3):
        self.shift_at = shift_at
        self.pre: List[float] = []
        self.post: List[BatchResult] = []

    def add_batch(self, batch: BatchResult) -> None:
        if len(self.pre) + len(self.post) < self.shift_at:
            self.pre.extend(batch.scores)
        else:
            self.post.append(batch)

    def report(self) -> Dict[str, Any]:
        pre_mean = sum(self.pre) / len(self.pre) if self.pre else 0.0
        post_means = [b.mean for b in self.post]
        recovered_at = next((i for i, m in enumerate(post_means)
                             if m >= pre_mean), None)
        return {"pre_shift_mean": pre_mean, "post_means": post_means,
                "recovered_after_batches": recovered_at,
                "adapted": recovered_at is not None}


# -- 2. consistency / variance ----------------------------------------------------

def consistency_variance_report(runs: Dict[str, List[float]]) -> Dict[str, Any]:
    """Per-config mean/std + coefficient of variation + pairwise spread."""
    out: Dict[str, Any] = {}
    for name, scores in runs.items():
        mean = sum(scores) / len(scores) if scores else 0.0
        std = statistics.pstdev(scores) if len(scores) > 1 else 0.0
        out[name] = {"mean": mean, "std": std, "n": len(scores),
                     "cv": (std / abs(mean)) if mean else 0.0,
                     "min": min(scores) if scores else 0.0,
                     "max": max(scores) if scores else 0.0}
    means = [v["mean"] for v in out.values()]
    out["_spread"] = {"range": max(means) - min(means) if means else 0.0,
                      "configs": len(out)}
    return out


# -- 3. A/B harness -----------------------------------------------------------------

@dataclass
class ABResult:
    control_mean: float = 0.0
    treatment_mean: float = 0.0
    delta: float = 0.0
    pooled_se: float = 0.0
    z: float = 0.0
    significant_95: bool = False
    n_control: int = 0
    n_treatment: int = 0


def _normal_cdf(x: float) -> float:
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


class ABHarness:
    """Deterministic A/B harness over batch score streams (no scipy needed)."""

    def __init__(self, seed: int = 42):
        self.rng = random.Random(seed)

    def assign(self, item_id: str) -> str:
        h = abs(hash(item_id + str(self.rng.randint(0, 10 ** 9)))) % 2
        return "treatment" if h else "control"

    def evaluate(self, control: List[float],
                 treatment: List[float]) -> ABResult:
        nc, nt = len(control), len(treatment)
        if nc < 2 or nt < 2:
            raise ValueError("need >= 2 samples per arm")
        mc = sum(control) / nc
        mt = sum(treatment) / nt
        vc = statistics.pvariance(control)
        vt = statistics.pvariance(treatment)
        se = math.sqrt(vc / nc + vt / nt)
        if se > 0:
            z = (mt - mc) / se
        else:
            # Zero variance: any nonzero mean gap is perfectly significant.
            z = math.inf if (mt - mc) > 0 else (
                -math.inf if (mt - mc) < 0 else 0.0)
        return ABResult(control_mean=mc, treatment_mean=mt, delta=mt - mc,
                        pooled_se=se, z=z,
                        significant_95=abs(z) > 1.96,
                        n_control=nc, n_treatment=nt)

    def run_batch_harness(
        self,
        control_fn: Callable[[], float],
        treatment_fn: Callable[[], float],
        n: int = 100,
    ) -> ABResult:
        return self.evaluate([control_fn() for _ in range(n)],
                             [treatment_fn() for _ in range(n)])


# -- 4. Bayesian exploration ----------------------------------------------------------

class UCBExplorer:
    """UCB1 arm selection over strategy arms."""

    def __init__(self, arms: List[str], c: float = 2.0):
        self.arms = list(arms)
        self.c = c
        self.counts: Dict[str, int] = {a: 0 for a in self.arms}
        self.rewards: Dict[str, float] = {a: 0.0 for a in self.arms}
        self.t = 0

    def select(self) -> str:
        for a in self.arms:
            if self.counts[a] == 0:
                return a
        total = self.t
        def _ucb(a):
            mean = self.rewards[a] / self.counts[a]
            return mean + math.sqrt(self.c * math.log(total) / self.counts[a])
        return max(self.arms, key=_ucb)

    def update(self, arm: str, reward: float) -> None:
        self.counts[arm] += 1
        self.rewards[arm] += reward
        self.t += 1


class ThompsonExplorer:
    """Beta-Bernoulli Thompson sampling for [0,1] rewards."""

    def __init__(self, arms: List[str], seed: int = 42):
        self.arms = list(arms)
        self.rng = random.Random(seed)
        self.alpha: Dict[str, float] = {a: 1.0 for a in self.arms}
        self.beta: Dict[str, float] = {a: 1.0 for a in self.arms}

    def select(self) -> str:
        return max(self.arms,
                   key=lambda a: self.rng.betavariate(self.alpha[a], self.beta[a]))

    def update(self, arm: str, reward: float) -> None:
        reward = max(0.0, min(1.0, reward))
        self.alpha[arm] += reward
        self.beta[arm] += 1.0 - reward


# -- 5. causal inference helpers -------------------------------------------------------

def ate_ipw(outcomes: List[float], treated: List[bool],
            propensity: List[float]) -> Dict[str, float]:
    """Inverse-propensity-weighted ATE for binary treatment."""
    if not (len(outcomes) == len(treated) == len(propensity)):
        raise ValueError("length mismatch")
    w1 = [y / max(p, 1e-6) for y, t, p in zip(outcomes, treated, propensity) if t]
    w0 = [y / max(1 - p, 1e-6) for y, t, p in zip(outcomes, treated, propensity)
          if not t]
    if not w1 or not w0:
        raise ValueError("need both treated and control units")
    ate = sum(w1) / len(w1) - sum(w0) / len(w0)
    # NOTE: normalized (Hájek) variant would divide by sum of weights; we use
    # the Horvitz-Thompson form and document it.
    return {"ate_horvitz_thompson": ate, "n_treated": len(w1),
            "n_control": len(w0)}


def difference_in_differences(pre_t: List[float], post_t: List[float],
                              pre_c: List[float],
                              post_c: List[float]) -> Dict[str, float]:
    """2x2 DiD estimator for a batch-level intervention."""
    def _m(x):
        return sum(x) / len(x) if x else 0.0
    did = (_m(post_t) - _m(pre_t)) - (_m(post_c) - _m(pre_c))
    return {"did": did, "treated_change": _m(post_t) - _m(pre_t),
            "control_change": _m(post_c) - _m(pre_c)}


# -- distributed runners (honest infra gating) --------------------------------------------

class LocalBenchmarkRunner:
    """In-process runner: executes fn over items sequentially."""

    def run(self, fn: Callable[[Any], float], items: List[Any]) -> BatchResult:
        return BatchResult(batch_id="local", scores=[fn(i) for i in items])


class DistributedBenchmarkRunner:
    """Placeholder that requires Redis/Celery; never fakes distribution."""

    def __init__(self, backend: str = "redis"):
        require_distributed(backend)
        self.backend = backend

    def run(self, fn: Callable[[Any], float], items: List[Any]) -> BatchResult:
        raise InfraMissingError(
            "Distributed dispatch for benchmarks is not implemented in this "
            "tree; configure the infra owner path. Use LocalBenchmarkRunner.")


__all__ = ["InfraMissingError", "require_distributed", "BatchResult",
           "LearningCurveBenchmark", "AdaptationBenchmark",
           "consistency_variance_report", "ABResult", "ABHarness",
           "UCBExplorer", "ThompsonExplorer", "ate_ipw",
           "difference_in_differences", "LocalBenchmarkRunner",
           "DistributedBenchmarkRunner"]
