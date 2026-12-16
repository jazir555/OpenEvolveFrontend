"""Tests for jackknife power sampler + 5-stage harness."""
import os
import sys

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '../..'))
if _ROOT not in sys.path:
    sys.path.append(_ROOT)


from engines.other.power_sampler import (
    schedule_Kt,
    schedule_Mt,
    schedule_Ht,
    JackknifePowerSampler,
    PowerHarness,
)


def test_schedules_monotone():
    assert schedule_Kt(0) >= schedule_Kt(10) >= 0.1
    assert schedule_Mt(10) >= schedule_Mt(0)
    assert schedule_Ht(8) >= schedule_Ht(0) and schedule_Ht(100) <= 64


def test_jackknife_recovers_mean():
    s = JackknifePowerSampler()
    s.observe_many([1, 1, 1, 0])
    est = s.estimate()
    assert est.n == 4
    assert abs(est.zeta_raw - 0.75) < 1e-9
    assert 0.0 <= est.zeta_hat <= 1.0
    assert est.variance >= 0.0


def test_empty_estimate():
    assert JackknifePowerSampler().estimate().n == 0


def test_harness_five_stages():
    h = PowerHarness(seed=0)
    summaries = h.run(steps=3, batch=8)
    stages = {e.stage for e in h.get_events()}
    assert stages == {"generator", "evaluator", "reweighter", "controller",
                      "instrumentation"}
    assert len(summaries) == 3
    assert all("zeta_hat" in s and "K_t" in s for s in summaries)

