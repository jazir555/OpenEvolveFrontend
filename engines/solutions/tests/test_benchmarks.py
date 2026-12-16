"""Tests for benchmark extensions + long_horizon wiring."""
import os
import sys

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../..'))
if _ROOT not in sys.path:
    sys.path.append(_ROOT)

import pytest


from engines.solutions.benchmark_extensions import (
    LearningCurveBenchmark,
    AdaptationBenchmark,
    consistency_variance_report,
    ABHarness,
    UCBExplorer,
    ThompsonExplorer,
    ate_ipw,
    difference_in_differences,
    LocalBenchmarkRunner,
    DistributedBenchmarkRunner,
    InfraMissingError,
)


def test_learning_curve():
    b = LearningCurveBenchmark()
    b.add_scores("b0", [0.1, 0.2])
    b.add_scores("b1", [0.5, 0.6])
    r = b.report()
    assert r["adapted"] and r["slope_per_batch"] > 0


def test_adaptation_recovery():
    a = AdaptationBenchmark(shift_at=1)
    a.add_batch(__import__("engines.solutions.benchmark_extensions",
                           fromlist=["BatchResult"]).BatchResult("b0", [0.9]))
    a.add_batch(__import__("engines.solutions.benchmark_extensions",
                           fromlist=["BatchResult"]).BatchResult("b1", [0.1]))
    a.add_batch(__import__("engines.solutions.benchmark_extensions",
                           fromlist=["BatchResult"]).BatchResult("b2", [0.95]))
    r = a.report()
    assert r["adapted"] and r["recovered_after_batches"] == 1


def test_consistency_variance():
    rep = consistency_variance_report({"a": [1.0, 1.1, 0.9], "b": [0.5, 0.5]})
    assert rep["a"]["mean"] == pytest.approx(1.0)
    assert rep["_spread"]["configs"] == 2


def test_ab_harness_detects_shift():
    h = ABHarness(seed=1)
    res = h.evaluate([0.5] * 30, [0.8] * 30)
    assert res.significant_95 and res.delta == pytest.approx(0.3)
    with pytest.raises(ValueError):
        h.evaluate([0.5], [0.6])


def test_explorers():
    u = UCBExplorer(["a", "b"])
    assert u.select() == "a"
    u.update("a", 1.0)
    assert u.select() == "b"
    t = ThompsonExplorer(["a", "b"], seed=0)
    t.update("a", 1.0)
    assert t.select() in ("a", "b")


def test_causal_helpers():
    ate = ate_ipw([1.0, 0.0, 1.0, 0.0], [True, True, False, False],
                  [0.5, 0.5, 0.5, 0.5])
    assert "ate_horvitz_thompson" in ate
    did = difference_in_differences([1.0], [3.0], [1.0], [1.5])
    assert did["did"] == pytest.approx(1.5)


def test_distributed_honest():
    try:
        import redis  # noqa
        have_redis = True
    except ImportError:
        have_redis = False
    if not have_redis:
        with pytest.raises(InfraMissingError):
            DistributedBenchmarkRunner("redis")
    r = LocalBenchmarkRunner().run(lambda x: float(x), [1, 2, 3])
    assert r.mean == pytest.approx(2.0)


def test_long_horizon_wiring_importable():
    _lh = os.path.abspath(os.path.join(
        os.path.dirname(__file__),
        "../../../core-projects/openevolve/long_horizon"))
    if _lh not in sys.path:
        sys.path.append(_lh)
    import benchmark_wiring as bw
    assert hasattr(bw, "wire_learning_benchmark")

