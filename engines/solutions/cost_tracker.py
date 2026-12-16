"""CostTracker: budget limits + credit model (WEB_DESIGN_EVOLUTION Day 10/23).

Reusable accounting core the service layer can call. Service billing UI and
Stripe integration are explicitly OUT of scope (another agent owns the
service tree); this module exposes pure functions + a thread-safe class:

  record_usage(tracker, ...) / check_budget(...) / get_credit_balance(...)
  CostTracker(...): add_credits, record_usage, check_budget, balances,
  latest invoice-style summary.

No network, no Stripe, no UI imports. Service layer wraps these calls.
"""
from __future__ import annotations

import logging
import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


class BudgetExceededError(Exception):
    """Raised when usage would exceed an enforced budget limit."""


class InsufficientCreditsError(Exception):
    """Raised when a debit exceeds the available credit balance."""


@dataclass
class UsageRecord:
    record_id: str = ""
    tenant_id: str = "default"
    operation: str = ""
    units: float = 0.0
    unit_cost: float = 0.0
    timestamp: datetime = field(default_factory=datetime.utcnow)

    @property
    def cost(self) -> float:
        return self.units * self.unit_cost

    def to_dict(self) -> Dict[str, Any]:
        return {"record_id": self.record_id, "tenant_id": self.tenant_id,
                "operation": self.operation, "units": self.units,
                "unit_cost": self.unit_cost, "cost": round(self.cost, 6),
                "timestamp": self.timestamp.isoformat()}


@dataclass
class Budget:
    tenant_id: str = "default"
    limit: float = float("inf")  # max spend per period
    period: str = "monthly"
    enforce: bool = True  # when False, only warn


class CostTracker:
    """Thread-safe budget + credit ledger.

    Credits model: tenants hold a prepaid credit balance; usage debits it.
    Budgets model: per-period spend caps that warn or block.
    """

    def __init__(self):
        self._balances: Dict[str, float] = {}
        self._budgets: Dict[str, Budget] = {}
        self._records: List[UsageRecord] = []
        self._spend: Dict[str, float] = {}  # tenant -> spend this period
        self._lock = threading.RLock()

    # -- credits ---------------------------------------------------------
    def add_credits(self, tenant_id: str, amount: float) -> float:
        if amount < 0:
            raise ValueError("credit amount must be non-negative")
        with self._lock:
            self._balances[tenant_id] = self._balances.get(tenant_id, 0.0) + amount
            return self._balances[tenant_id]

    def get_credit_balance(self, tenant_id: str) -> float:
        with self._lock:
            return self._balances.get(tenant_id, 0.0)

    # -- budgets ----------------------------------------------------------
    def set_budget(self, tenant_id: str, limit: float,
                   period: str = "monthly", enforce: bool = True) -> Budget:
        budget = Budget(tenant_id=tenant_id, limit=limit, period=period,
                        enforce=enforce)
        with self._lock:
            self._budgets[tenant_id] = budget
        return budget

    def get_budget(self, tenant_id: str) -> Optional[Budget]:
        with self._lock:
            return self._budgets.get(tenant_id)

    def reset_period(self, tenant_id: Optional[str] = None) -> None:
        with self._lock:
            if tenant_id is None:
                self._spend.clear()
            else:
                self._spend.pop(tenant_id, None)

    # -- usage -------------------------------------------------------------
    def record_usage(self, tenant_id: str, operation: str, units: float,
                     unit_cost: float, debit_credits: bool = True) -> UsageRecord:
        if units < 0 or unit_cost < 0:
            raise ValueError("units and unit_cost must be non-negative")
        cost = units * unit_cost
        with self._lock:
            budget = self._budgets.get(tenant_id)
            if budget is not None and budget.enforce:
                if self._spend.get(tenant_id, 0.0) + cost > budget.limit:
                    raise BudgetExceededError(
                        f"tenant {tenant_id!r} budget {budget.limit} exceeded")
            if debit_credits:
                balance = self._balances.get(tenant_id, 0.0)
                if balance < cost:
                    raise InsufficientCreditsError(
                        f"tenant {tenant_id!r} has {balance:.4f} credits, "
                        f"needs {cost:.4f}")
                self._balances[tenant_id] = balance - cost
            record = UsageRecord(record_id=uuid.uuid4().hex[:12],
                                 tenant_id=tenant_id, operation=operation,
                                 units=units, unit_cost=unit_cost)
            self._records.append(record)
            self._spend[tenant_id] = self._spend.get(tenant_id, 0.0) + cost
            if budget is not None and not budget.enforce:
                if self._spend[tenant_id] > budget.limit:
                    logger.warning("tenant %s over soft budget %s", tenant_id,
                                   budget.limit)
            return record

    def check_budget(self, tenant_id: str) -> Dict[str, Any]:
        with self._lock:
            budget = self._budgets.get(tenant_id)
            spent = self._spend.get(tenant_id, 0.0)
            limit = budget.limit if budget else float("inf")
            return {"tenant_id": tenant_id, "spent": round(spent, 6),
                    "limit": limit,
                    "remaining": (round(limit - spent, 6)
                                  if limit != float("inf") else float("inf")),
                    "over": spent > limit,
                    "enforce": budget.enforce if budget else False}

    def get_spend(self, tenant_id: str) -> float:
        with self._lock:
            return self._spend.get(tenant_id, 0.0)

    def get_records(self, tenant_id: Optional[str] = None) -> List[Dict[str, Any]]:
        with self._lock:
            records = [r for r in self._records
                       if tenant_id is None or r.tenant_id == tenant_id]
            return [r.to_dict() for r in records]

    def get_summary(self, tenant_id: str) -> Dict[str, Any]:
        return {"tenant_id": tenant_id,
                "credit_balance": self.get_credit_balance(tenant_id),
                "budget": self.check_budget(tenant_id),
                "records": len(self.get_records(tenant_id))}


# -- module-level service-callable functions (default shared tracker) ------
_default_tracker: Optional[CostTracker] = None
_default_lock = threading.Lock()


def get_cost_tracker() -> CostTracker:
    global _default_tracker
    with _default_lock:
        if _default_tracker is None:
            _default_tracker = CostTracker()
        return _default_tracker


def record_usage(tenant_id: str, operation: str, units: float,
                 unit_cost: float, **kwargs) -> UsageRecord:
    """Service entrypoint: record billable usage for a tenant."""
    return get_cost_tracker().record_usage(tenant_id, operation, units,
                                            unit_cost, **kwargs)


def check_budget(tenant_id: str) -> Dict[str, Any]:
    """Service entrypoint: budget status for a tenant."""
    return get_cost_tracker().check_budget(tenant_id)


def get_credit_balance(tenant_id: str) -> float:
    """Service entrypoint: credit balance for a tenant."""
    return get_cost_tracker().get_credit_balance(tenant_id)


def add_credits(tenant_id: str, amount: float) -> float:
    """Service entrypoint: top up tenant credits (Stripe webhook calls this)."""
    return get_cost_tracker().add_credits(tenant_id, amount)


__all__ = ["CostTracker", "UsageRecord", "Budget", "BudgetExceededError",
           "InsufficientCreditsError", "get_cost_tracker", "record_usage",
           "check_budget", "get_credit_balance", "add_credits"]
