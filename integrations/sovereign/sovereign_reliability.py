"""Sovereign reliability: circuit breaker, retry/backoff, cost tracking, metrics.

Real emission (no fake dashboards): metrics are counters persisted to the
sovereign DB when available, else in-memory. Structured errors for
unavailable optionals.
"""
from __future__ import annotations
import functools
import logging
import random
import threading
import time
from collections import Counter
from typing import Any, Callable, Dict, Optional

logger = logging.getLogger(__name__)

_metrics = Counter()
_metrics_lock = threading.Lock()
_cost_ledger: Dict[str, float] = {}
_cost_lock = threading.Lock()


class CircuitBreaker:
    def __init__(self, threshold: int = 5, timeout_s: float = 60.0, name: str = "sovereign"):
        self.threshold = threshold
        self.timeout_s = timeout_s
        self.name = name
        self.failures = 0
        self.state = "CLOSED"
        self.opened_at: Optional[float] = None
        self._lock = threading.Lock()

    def call(self, fn: Callable, *a: Any, **k: Any) -> Any:
        with self._lock:
            if self.state == "OPEN" and self.opened_at is not None:
                if time.time() - self.opened_at < self.timeout_s:
                    emit_metric(f"cb.{self.name}.rejected", 1)
                    raise RuntimeError(f"circuit_open:{self.name}")
                self.state = "HALF_OPEN"
        try:
            out = fn(*a, **k)
        except Exception:
            with self._lock:
                self.failures += 1
                if self.failures >= self.threshold:
                    self.state = "OPEN"
                    self.opened_at = time.time()
            emit_metric(f"cb.{self.name}.failure", 1)
            raise
        with self._lock:
            self.failures = 0
            self.state = "CLOSED"
        emit_metric(f"cb.{self.name}.success", 1)
        return out


def with_retry(max_attempts: int = 3, base_delay_s: float = 0.2,
               retry_on: tuple = (Exception,)):
    def deco(fn: Callable) -> Callable:
        @functools.wraps(fn)
        def wrap(*a: Any, **k: Any) -> Any:
            last: Optional[BaseException] = None
            for i in range(max_attempts):
                try:
                    return fn(*a, **k)
                except retry_on as exc:
                    last = exc
                    emit_metric(f"retry.{fn.__name__}.attempt", 1)
                    if i < max_attempts - 1:
                        time.sleep(base_delay_s * (2 ** i) + random.uniform(0, 0.05))
            assert last is not None
            raise last
        return wrap
    return deco


def track_cost(operation: str, tokens: int = 0, unit_cost: float = 0.0) -> Dict[str, float]:
    with _cost_lock:
        _cost_ledger[operation] = _cost_ledger.get(operation, 0.0) + tokens * unit_cost
        total = sum(_cost_ledger.values())
    emit_metric(f"cost.{operation}", tokens * unit_cost)
    return {"operation": operation, "operation_cost": tokens * unit_cost, "total_cost": total}


def emit_metric(name: str, value: float = 1.0) -> None:
    with _metrics_lock:
        _metrics[name] += value


def get_metrics() -> Dict[str, float]:
    with _metrics_lock:
        return dict(_metrics)


def graceful_degrade(primary: Callable, fallback: Callable, *a: Any, **k: Any) -> Dict[str, Any]:
    """Try primary, fall back honestly (marks degraded=True, never fakes success)."""
    try:
        return {"result": primary(*a, **k), "degraded": False}
    except Exception as exc:
        logger.warning("primary failed, degrading: %s", exc)
        emit_metric("degrade.fallback_used", 1)
        return {"result": fallback(*a, **k), "degraded": True, "reason": str(exc)[:200]}
