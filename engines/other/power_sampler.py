"""Jackknife-corrected power sampler + 5-stage harness (harness sketch).

Stages: generator -> evaluator -> reweighter -> controller -> instrumentation.
The sampler estimates a success-power statistic zeta_hat with jackknife bias
correction and variance, and publishes K_t / M_t / H_t schedules
(compute budget, model-capacity, horizon) for the controller stage.

Stdlib only. No service/UI imports.
"""
from __future__ import annotations

import logging
import math
import random
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

logger = logging.getLogger(__name__)


# -- schedules ----------------------------------------------------------------

def schedule_Kt(t: int, K0: float = 1.0, decay: float = 0.02,
                floor: float = 0.1) -> float:
    """Compute-budget schedule: exponential decay to a floor."""
    return max(K0 * math.exp(-decay * t), floor)


def schedule_Mt(t: int, M0: float = 1.0, growth: float = 0.05,
                cap: float = 4.0) -> float:
    """Model-capacity schedule: saturating growth."""
    return min(M0 * (1 + growth * t), cap)


def schedule_Ht(t: int, H0: int = 8, step_every: int = 4,
                Hmax: int = 64) -> int:
    """Horizon schedule: stepwise doubling up to Hmax."""
    return min(H0 * (2 ** (t // max(step_every, 1))), Hmax)


# -- jackknife power sampler ---------------------------------------------------

@dataclass
class PowerEstimate:
    zeta_hat: float = 0.0       # bias-corrected estimate
    zeta_raw: float = 0.0       # uncorrected mean
    bias: float = 0.0           # estimated bias removed
    variance: float = 0.0       # jackknife variance estimate
    n: int = 0
    details: Dict[str, Any] = field(default_factory=dict)


class JackknifePowerSampler:
    """Estimates E[statistic] with delete-one jackknife bias correction.

    statistic_fn: maps a sample -> float in [0, 1] (e.g. task success).
    """

    def __init__(self, statistic_fn: Optional[Callable[[Any], float]] = None,
                 seed: int = 42):
        self.statistic_fn = statistic_fn or (lambda s: float(bool(s)))
        self.seed = seed
        self._samples: List[float] = []
        self._lock = threading.RLock()

    def observe(self, sample: Any) -> None:
        with self._lock:
            self._samples.append(float(self.statistic_fn(sample)))

    def observe_many(self, samples: List[Any]) -> None:
        for s in samples:
            self.observe(s)

    def estimate(self) -> PowerEstimate:
        with self._lock:
            vals = list(self._samples)
        n = len(vals)
        if n == 0:
            return PowerEstimate()
        raw = sum(vals) / n
        if n < 2:
            return PowerEstimate(zeta_hat=raw, zeta_raw=raw, n=n)
        # leave-one-out means
        loo = [(sum(vals) - v) / (n - 1) for v in vals]
        loo_mean = sum(loo) / n
        bias = (n - 1) * (loo_mean - raw)
        zeta_hat = raw - bias
        var = sum((l - loo_mean) ** 2 for l in loo) * (n - 1) / n
        return PowerEstimate(zeta_hat=max(0.0, min(1.0, zeta_hat)),
                             zeta_raw=raw, bias=bias, variance=var, n=n,
                             details={"loo_mean": loo_mean})


# -- 5-stage harness ------------------------------------------------------------

@dataclass
class HarnessEvent:
    stage: str = ""
    t: int = 0
    payload: Dict[str, Any] = field(default_factory=dict)
    timestamp: float = field(default_factory=time.time)


class PowerHarness:
    """generator -> evaluator -> reweighter -> controller -> instrumentation."""

    def __init__(self,
                 generator: Optional[Callable[[int, Dict[str, Any]], Any]] = None,
                 evaluator: Optional[Callable[[Any], float]] = None,
                 seed: int = 42):
        self.rng = random.Random(seed)
        self.generator = generator or (lambda t, ctx: self.rng.random() < 0.5)
        self.evaluator = evaluator or (lambda s: 1.0 if s else 0.0)
        self.sampler = JackknifePowerSampler(statistic_fn=self.evaluator,
                                             seed=seed)
        self.weights: List[float] = []
        self.events: List[HarnessEvent] = []
        self._lock = threading.RLock()

    def _emit(self, stage: str, t: int, **payload) -> None:
        with self._lock:
            self.events.append(HarnessEvent(stage=stage, t=t, payload=payload))

    def run_step(self, t: int, batch: int = 16) -> Dict[str, Any]:
        Kt, Mt, Ht = schedule_Kt(t), schedule_Mt(t), schedule_Ht(t)
        ctx = {"K_t": Kt, "M_t": Mt, "H_t": Ht}
        # 1. generator
        samples = [self.generator(t, ctx) for _ in range(batch)]
        self._emit("generator", t, batch=batch, schedules=ctx)
        # 2. evaluator
        scores = [self.evaluator(s) for s in samples]
        self.sampler.observe_many(samples)
        self._emit("evaluator", t, mean_score=sum(scores) / max(len(scores), 1))
        # 3. reweighter (importance tilt toward recent success)
        est = self.sampler.estimate()
        w = [0.5 + 0.5 * s for s in scores]
        with self._lock:
            self.weights = w
        self._emit("reweighter", t, zeta_hat=est.zeta_hat)
        # 4. controller (adjust next-step budget by estimate)
        next_K = Kt * (1.0 + 0.1 * (est.zeta_hat - 0.5))
        self._emit("controller", t, next_K=next_K)
        # 5. instrumentation
        summary = {"t": t, "K_t": Kt, "M_t": Mt, "H_t": Ht,
                   "zeta_hat": est.zeta_hat, "zeta_raw": est.zeta_raw,
                   "variance": est.variance, "n": est.n, "next_K": next_K}
        self._emit("instrumentation", t,
                   **{k: v for k, v in summary.items() if k != "t"})
        return summary

    def run(self, steps: int = 5, batch: int = 16) -> List[Dict[str, Any]]:
        return [self.run_step(t, batch) for t in range(steps)]

    def get_events(self, stage: Optional[str] = None) -> List[HarnessEvent]:
        with self._lock:
            return [e for e in self.events if stage is None or e.stage == stage]


__all__ = ["schedule_Kt", "schedule_Mt", "schedule_Ht", "PowerEstimate",
           "JackknifePowerSampler", "HarnessEvent", "PowerHarness"]
