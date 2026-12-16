"""LiquidityCrisisEvolver per TREASURY.md spec.

Generates allocation variants across risk profiles (conservative/balanced/
aggressive), simulates each day-by-day through stress scenarios, scores by
survival + cost + credit-line discipline, and returns the most robust strategy.
"""
from __future__ import annotations

import asyncio
import logging
import random
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from finance.verticals.treasury.liquidity_calculator import (
    LiquidityCalculator,
    LiquidityMetrics,
)
from finance.verticals.treasury.scenario_generator import (
    LiquidityScenario,
    LiquidityScenarioGenerator,
)

logger = logging.getLogger(__name__)


@dataclass
class CashFlowProfile:
    daily_burn_rate: float = 1_000_000.0
    volatility_std: float = 200_000.0
    seasonal_patterns: Dict[str, float] = field(default_factory=dict)
    capex_schedule: List[Dict[str, Any]] = field(default_factory=list)


@dataclass
class LiquidityConstraints:
    min_liquidity_days: float = 90.0
    max_liquidity_cost: float = 50.0  # bps
    max_drawdown_credit_line: float = 0.5


@dataclass
class AllocationCandidate:
    cash: float = 0.0
    t_bills: float = 0.0
    commercial_paper: float = 0.0
    credit_line_total: float = 0.0

    def total(self) -> float:
        return self.cash + self.t_bills + self.commercial_paper + self.credit_line_total

    def to_dict(self) -> Dict[str, float]:
        return {"cash": self.cash, "t_bills": self.t_bills,
                "commercial_paper": self.commercial_paper,
                "credit_line_total": self.credit_line_total}


@dataclass
class ScenarioOutcome:
    scenario: str = ""
    success: bool = True
    default_day: Optional[int] = None
    survival_days: int = 0
    max_credit_drawdown: float = 0.0


@dataclass
class EvolverResult:
    allocation: AllocationCandidate = field(default_factory=AllocationCandidate)
    liquidity_days: float = 0.0
    stress_liquidity_days: float = 0.0
    annual_cost: float = 0.0
    robustness_score: float = 0.0
    stress_test_results: Dict[str, ScenarioOutcome] = field(default_factory=dict)
    metrics: Optional[LiquidityMetrics] = None


RISK_PROFILES = {
    "conservative": {"cash": 0.35, "t_bills": 0.40, "commercial_paper": 0.05, "credit": 0.20},
    "balanced": {"cash": 0.25, "t_bills": 0.40, "commercial_paper": 0.15, "credit": 0.20},
    "aggressive": {"cash": 0.10, "t_bills": 0.45, "commercial_paper": 0.30, "credit": 0.15},
}


class LiquidityCrisisEvolver:
    """Evolves robust liquidity allocations via scenario simulation."""

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or {}
        self.n_variants = int(self.config.get("n_variants", 100))
        self.n_top_candidates = int(self.config.get("n_top_candidates", 10))
        self.seed = self.config.get("seed", 42)
        self.calculator = LiquidityCalculator()
        self.scenario_gen = LiquidityScenarioGenerator()

    # -- variant generation ---------------------------------------------
    def generate_variants(
        self, total_liquidity: float,
        rng: Optional[random.Random] = None,
    ) -> List[AllocationCandidate]:
        rng = rng or random.Random(self.seed)
        profiles = list(RISK_PROFILES)
        variants: List[AllocationCandidate] = []
        for i in range(self.n_variants):
            base = RISK_PROFILES[profiles[i % len(profiles)]]
            weights = {
                k: max(v + rng.uniform(-0.08, 0.08), 0.01)
                for k, v in base.items()
            }
            s = sum(weights.values())
            variants.append(AllocationCandidate(
                cash=total_liquidity * weights["cash"] / s,
                t_bills=total_liquidity * weights["t_bills"] / s,
                commercial_paper=total_liquidity * weights["commercial_paper"] / s,
                credit_line_total=total_liquidity * weights["credit"] / s,
            ))
        return variants

    # -- day-by-day simulation ------------------------------------------
    def simulate_scenario(
        self,
        allocation: AllocationCandidate,
        profile: CashFlowProfile,
        scenario: LiquidityScenario,
        rng: Optional[random.Random] = None,
    ) -> ScenarioOutcome:
        rng = rng or random.Random(self.seed)
        cash = allocation.cash
        tbills = allocation.t_bills
        cp = allocation.commercial_paper
        credit_total = allocation.credit_line_total
        credit_drawn = 0.0
        max_drawdown = 0.0
        # T-bills settle T+1: sales become available next day.
        tbill_pipeline = 0.0
        for day in range(scenario.duration_days):
            cash += tbill_pipeline
            tbill_pipeline = 0.0
            outflow = profile.daily_burn_rate * scenario.outflow_on(day)
            if profile.volatility_std > 0:
                outflow += rng.gauss(0, profile.volatility_std)
            outflow = max(outflow, 0.0)
            remaining = outflow
            # 1. cash first
            use = min(cash, remaining)
            cash -= use
            remaining -= use
            # 2. sell T-bills (available tomorrow)
            if remaining > 0 and tbills > 0:
                use = min(tbills, remaining)
                tbills -= use
                tbill_pipeline += use * 0.95  # 5% haircut on sale
                remaining -= use
            # 3. sell CP if market open
            if remaining > 0 and not scenario.cp_frozen_on(day) and cp > 0:
                use = min(cp, remaining)
                cp -= use * 0.5 if False else use  # full use; haircut in metrics
                remaining -= use
            # 4. draw credit if accessible
            if remaining > 0 and not scenario.credit_frozen_on(day):
                room = credit_total - credit_drawn
                use = min(room, remaining)
                credit_drawn += use
                remaining -= use
            max_drawdown = max(max_drawdown,
                               credit_drawn / credit_total if credit_total > 0 else 0.0)
            if remaining > 1e-6:
                return ScenarioOutcome(scenario=scenario.name, success=False,
                                       default_day=day, survival_days=day,
                                       max_credit_drawdown=max_drawdown)
        return ScenarioOutcome(scenario=scenario.name, success=True,
                               survival_days=scenario.duration_days,
                               max_credit_drawdown=max_drawdown)

    def score_candidate(
        self,
        allocation: AllocationCandidate,
        profile: CashFlowProfile,
        scenarios: List[LiquidityScenario],
        constraints: LiquidityConstraints,
    ) -> tuple:
        outcomes = [self.simulate_scenario(allocation, profile, s) for s in scenarios]
        survival = sum(1 for o in outcomes if o.success) / max(len(outcomes), 1)
        undrawn = allocation.credit_line_total
        metrics = self.calculator.calculate_comprehensive_metrics(
            cash=allocation.cash, t_bills=allocation.t_bills,
            commercial_paper=allocation.commercial_paper,
            credit_line_total=allocation.credit_line_total,
            credit_line_used=0.0, daily_burn_rate=profile.daily_burn_rate)
        cost_ok = 1.0 if metrics.annual_cost_bps <= constraints.max_liquidity_cost else max(
            0.0, 1.0 - (metrics.annual_cost_bps - constraints.max_liquidity_cost) / 200.0)
        max_dd = max((o.max_credit_drawdown for o in outcomes), default=0.0)
        dd_ok = 1.0 if max_dd <= constraints.max_drawdown_credit_line else max(
            0.0, 1.0 - (max_dd - constraints.max_drawdown_credit_line))
        days_ok = min(metrics.stress_liquidity_days / max(constraints.min_liquidity_days, 1), 1.0)
        robustness = 0.45 * survival + 0.20 * cost_ok + 0.15 * dd_ok + 0.20 * days_ok
        return robustness, outcomes, metrics

    async def evolve_liquidity_strategy(
        self,
        cash_flow_profile: CashFlowProfile,
        constraints: LiquidityConstraints,
        scenarios: Optional[List[LiquidityScenario]] = None,
        total_liquidity: Optional[float] = None,
    ) -> EvolverResult:
        scenarios = scenarios or self.scenario_gen.generate_all_scenarios()
        total = total_liquidity or (cash_flow_profile.daily_burn_rate
                                    * constraints.min_liquidity_days * 1.5)
        variants = await asyncio.to_thread(self.generate_variants, total)
        scored = []
        for alloc in variants:
            robustness, outcomes, metrics = self.score_candidate(
                alloc, cash_flow_profile, scenarios, constraints)
            scored.append((robustness, alloc, outcomes, metrics))
        scored.sort(key=lambda t: t[0], reverse=True)
        best_score, best_alloc, best_outcomes, best_metrics = scored[0]
        return EvolverResult(
            allocation=best_alloc,
            liquidity_days=best_metrics.liquidity_days,
            stress_liquidity_days=best_metrics.stress_liquidity_days,
            annual_cost=best_metrics.annual_cost_bps,
            robustness_score=best_score,
            stress_test_results={o.scenario: o for o in best_outcomes},
            metrics=best_metrics,
        )


__all__ = ["CashFlowProfile", "LiquidityConstraints", "AllocationCandidate",
           "ScenarioOutcome", "EvolverResult", "LiquidityCrisisEvolver",
           "RISK_PROFILES"]
