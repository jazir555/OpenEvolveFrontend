"""Liquidity metrics and cost calculations per TREASURY.md spec.

Haircuts (normal / stress):
  cash: 0% / 0% | t-bills: 5% / 5% | commercial paper: 10% / 50%
Costs (annual, bps of amount):
  cash drag ~500bps | t-bills 0 | CP -100 (earns premium) |
  credit-line commitment 10bps on undrawn | usage 50bps on drawn.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

NORMAL_HAIRCUTS = {"cash": 0.0, "t_bills": 0.05, "commercial_paper": 0.10}
STRESS_HAIRCUTS = {"cash": 0.0, "t_bills": 0.05, "commercial_paper": 0.50}

# Annual cost rates in bps applied to balances (t-bills = risk-free baseline).
COST_BPS = {
    "cash": 500.0,
    "t_bills": 0.0,
    "commercial_paper": -100.0,
    "credit_commitment": 10.0,  # on undrawn line
    "credit_usage": 50.0,       # on drawn amount
}


@dataclass
class LiquidityMetrics:
    liquidity_days: float = 0.0
    stress_liquidity_days: float = 0.0
    annual_cost_bps: float = 0.0
    liquidity_ratio: float = 0.0
    concentration_risk: float = 0.0  # HHI 0..10000
    total_liquid_assets: float = 0.0
    details: Dict[str, Any] = field(default_factory=dict)


class LiquidityCalculator:
    """Calculates liquidity metrics and costs."""

    def __init__(self, cost_bps: Optional[Dict[str, float]] = None):
        self.cost_bps = dict(COST_BPS)
        if cost_bps:
            self.cost_bps.update(cost_bps)

    # -- core metrics ----------------------------------------------------
    def calculate_liquidity_days(
        self,
        cash: float,
        t_bills: float,
        commercial_paper: float,
        credit_line_undrawn: float,
        daily_burn_rate: float,
        stress_mode: bool = False,
        credit_line_available: bool = True,
    ) -> float:
        if daily_burn_rate <= 0:
            return float("inf")
        haircuts = STRESS_HAIRCUTS if stress_mode else NORMAL_HAIRCUTS
        liquid = (
            cash * (1 - haircuts["cash"])
            + t_bills * (1 - haircuts["t_bills"])
            + commercial_paper * (1 - haircuts["commercial_paper"])
        )
        if credit_line_available:
            liquid += credit_line_undrawn
        return max(liquid / daily_burn_rate, 0.0)

    def calculate_annual_cost(
        self,
        cash: float,
        t_bills: float,
        commercial_paper: float,
        credit_line_total: float,
        credit_line_used: float,
    ) -> float:
        """Annual liquidity cost in bps of total liquidity base."""
        base = cash + t_bills + commercial_paper + credit_line_total
        if base <= 0:
            return 0.0
        undrawn = max(credit_line_total - credit_line_used, 0.0)
        cost = (
            cash * self.cost_bps["cash"]
            + t_bills * self.cost_bps["t_bills"]
            + commercial_paper * self.cost_bps["commercial_paper"]
            + undrawn * self.cost_bps["credit_commitment"]
            + credit_line_used * self.cost_bps["credit_usage"]
        )
        return cost / base

    def calculate_comprehensive_metrics(
        self,
        cash: float,
        t_bills: float,
        commercial_paper: float,
        credit_line_total: float,
        credit_line_used: float,
        daily_burn_rate: float,
        current_assets: float = 0.0,
        current_liabilities: float = 0.0,
    ) -> LiquidityMetrics:
        undrawn = max(credit_line_total - credit_line_used, 0.0)
        days = self.calculate_liquidity_days(
            cash, t_bills, commercial_paper, undrawn, daily_burn_rate,
            stress_mode=False)
        stress_days = self.calculate_liquidity_days(
            cash, t_bills, commercial_paper, undrawn, daily_burn_rate,
            stress_mode=True)
        cost = self.calculate_annual_cost(
            cash, t_bills, commercial_paper, credit_line_total, credit_line_used)
        ratio = (current_assets / current_liabilities) if current_liabilities > 0 else 0.0
        total = cash + t_bills + commercial_paper + credit_line_total
        hhi = 0.0
        if total > 0:
            shares = [cash / total, t_bills / total,
                      commercial_paper / total, credit_line_total / total]
            hhi = sum(s * s for s in shares) * 10000.0
        return LiquidityMetrics(
            liquidity_days=days,
            stress_liquidity_days=stress_days,
            annual_cost_bps=cost,
            liquidity_ratio=ratio,
            concentration_risk=hhi,
            total_liquid_assets=total,
            details={
                "cash": cash, "t_bills": t_bills,
                "commercial_paper": commercial_paper,
                "credit_line_total": credit_line_total,
                "credit_line_used": credit_line_used,
            },
        )

    def validate_liquidity_constraints(
        self,
        metrics: LiquidityMetrics,
        min_liquidity_days: float = 90.0,
        max_cost_bps: float = 100.0,
    ) -> Tuple[bool, Dict[str, Any]]:
        checks = {
            "liquidity_days_ok": metrics.liquidity_days >= min_liquidity_days,
            "cost_ok": metrics.annual_cost_bps <= max_cost_bps,
        }
        return all(checks.values()), {
            **checks,
            "liquidity_days": metrics.liquidity_days,
            "annual_cost_bps": metrics.annual_cost_bps,
        }


__all__ = ["LiquidityCalculator", "LiquidityMetrics", "NORMAL_HAIRCUTS",
           "STRESS_HAIRCUTS", "COST_BPS"]
