"""Tests for CostTracker (service-callable core, Stripe/UI excluded)."""
import os
import sys

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../..'))
if _ROOT not in sys.path:
    sys.path.append(_ROOT)

import pytest


from engines.solutions.cost_tracker import (
    CostTracker,
    BudgetExceededError,
    InsufficientCreditsError,
    get_cost_tracker,
)


def test_credits_and_usage():
    ct = CostTracker()
    ct.add_credits("acme", 100.0)
    rec = ct.record_usage("acme", "evolve_run", 10, 2.0)
    assert rec.cost == pytest.approx(20.0)
    assert ct.get_credit_balance("acme") == pytest.approx(80.0)


def test_insufficient_credits():
    ct = CostTracker()
    ct.add_credits("b", 5.0)
    with pytest.raises(InsufficientCreditsError):
        ct.record_usage("b", "op", 10, 2.0)


def test_enforced_budget_blocks():
    ct = CostTracker()
    ct.add_credits("c", 1000.0)
    ct.set_budget("c", 10.0, enforce=True)
    ct.record_usage("c", "op1", 2, 2.0)
    with pytest.raises(BudgetExceededError):
        ct.record_usage("c", "op2", 10, 2.0)


def test_soft_budget_warns_not_blocks():
    ct = CostTracker()
    ct.add_credits("d", 1000.0)
    ct.set_budget("d", 5.0, enforce=False)
    ct.record_usage("d", "op", 10, 2.0)
    status = ct.check_budget("d")
    assert status["over"] is True
    assert ct.get_spend("d") == pytest.approx(20.0)


def test_module_functions_share_singleton():
    from engines.solutions import cost_tracker as m
    m._default_tracker = None
    m.add_credits("svc", 50.0)
    m.record_usage("svc", "op", 5, 2.0, debit_credits=True)
    assert m.get_credit_balance("svc") == pytest.approx(40.0)
    assert m.check_budget("svc")["spent"] == pytest.approx(10.0)
    m._default_tracker = None

