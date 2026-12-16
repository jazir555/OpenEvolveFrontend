"""InsuranceReserveEvolver per INSURANCE.md spec.

Evolves reserve portfolios: generate variants -> backtest through stress
scenarios with RBCCalculator -> select best worst-case RBC portfolio that
satisfies duration / credit / concentration constraints.
"""
from __future__ import annotations

import asyncio
import logging
import random
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional

from finance.verticals.insurance.rbc_calculator import (
    Bond, CreditRating, Portfolio, RBCCalculator, rating_rank,
)
from finance.verticals.insurance.scenario_generator import (
    StressScenario, StressScenarioGenerator,
)

logger = logging.getLogger(__name__)


@dataclass
class PortfolioConstraints:
    max_duration: float = 7.0
    min_credit_quality: str = "BBB-"
    max_concentration: float = 0.30
    min_diversification: int = 20
    max_single_bond: float = 0.05
    liquidity_requirement: float = 0.10


@dataclass
class EvolverResult:
    portfolio: Portfolio = field(default_factory=Portfolio)
    min_rbc_ratio: float = 0.0
    regulatory_compliant: bool = False
    stress_test_results: Dict[str, Any] = field(default_factory=dict)
    details: Dict[str, Any] = field(default_factory=dict)


_RATINGS_POOL = ["AAA", "AA", "A", "A", "BBB", "BBB", "BB"]
_SECTORS = ["Government", "Corporate", "Municipal", "MBS", "Financial"]


def _min_rank(min_quality: str) -> int:
    base = min_quality.rstrip("+-")
    try:
        return _RATINGS_POOL_RANK[base]
    except KeyError:
        from finance.verticals.insurance.rbc_calculator import RATING_ORDER
        try:
            return RATING_ORDER.index(base)
        except ValueError:
            return 3


_RATINGS_POOL_RANK = {"AAA": 0, "AA": 1, "A": 2, "BBB": 3, "BB": 4, "B": 5, "CCC": 6}


class InsuranceReserveEvolver:
    """Evolution engine for insurance reserve portfolios."""

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or {}
        self.max_iterations = int(self.config.get("max_iterations", 100))
        self.population_size = int(self.config.get("population_size", 50))
        self.mutation_rate = float(self.config.get("mutation_rate", 0.1))
        self.seed = self.config.get("seed", 42)
        self.calculator = RBCCalculator()
        self.scenario_gen = StressScenarioGenerator()

    # -- population ------------------------------------------------------
    def _random_bond(self, rng: random.Random, value: float,
                     min_quality: str) -> Bond:
        worst = _min_rank(min_quality)
        allowed = ["AAA", "AA", "A", "BBB", "BB", "B", "CCC"][: worst + 1] or ["AAA"]
        rating = rng.choice([r for r in _RATINGS_POOL if r in allowed] or ["AAA"])
        duration = rng.uniform(1.0, 10.0)
        sector = rng.choice(_SECTORS)
        return Bond(
            ticker=f"BND{rng.randint(1000, 9999)}",
            rating=CreditRating[rating],
            par_value=value, market_value=value, book_value=value,
            duration=duration, convexity=duration * duration * 0.6,
            yield_to_maturity=0.03 + duration * 0.002,
            sector=sector, coupon_rate=0.035,
            maturity_date=datetime.now() + timedelta(days=int(duration * 365)),
        )

    def _random_portfolio(self, rng: random.Random, total: float,
                          constraints: PortfolioConstraints) -> Portfolio:
        n = max(rng.randint(constraints.min_diversification - 5,
                            constraints.min_diversification + 10), 5)
        per = total * (1 - constraints.liquidity_requirement) / n
        bonds = [self._random_bond(rng, per * rng.uniform(0.5, 1.5),
                                   constraints.min_credit_quality)
                 for _ in range(n)]
        cash = total * constraints.liquidity_requirement
        return Portfolio(bonds=bonds, cash=cash,
                         total_value=sum(b.market_value for b in bonds) + cash)

    def _mutate(self, rng: random.Random, portfolio: Portfolio,
                constraints: PortfolioConstraints) -> Portfolio:
        bonds = list(portfolio.bonds)
        for i in range(len(bonds)):
            if rng.random() < self.mutation_rate:
                scale = rng.uniform(0.7, 1.3)
                b = bonds[i]
                bonds[i] = Bond(
                    ticker=b.ticker, rating=b.rating,
                    par_value=b.par_value * scale,
                    market_value=b.market_value * scale,
                    book_value=b.book_value * scale,
                    duration=max(0.5, b.duration * rng.uniform(0.85, 1.15)),
                    convexity=b.convexity, yield_to_maturity=b.yield_to_maturity,
                    sector=b.sector, coupon_rate=b.coupon_rate,
                    maturity_date=b.maturity_date)
        return Portfolio(bonds=bonds, cash=portfolio.cash,
                         total_value=sum(b.market_value for b in bonds) + portfolio.cash)

    # -- fitness ----------------------------------------------------------
    def _constraint_penalty(self, portfolio: Portfolio,
                            constraints: PortfolioConstraints) -> float:
        penalty = 0.0
        if portfolio.bonds:
            avg_dur = sum(b.duration * b.market_value for b in portfolio.bonds
                          ) / max(sum(b.market_value for b in portfolio.bonds), 1.0)
            if avg_dur > constraints.max_duration:
                penalty += (avg_dur - constraints.max_duration) * 10.0
            worst_allowed = _min_rank(constraints.min_credit_quality)
            for b in portfolio.bonds:
                from finance.verticals.insurance.rbc_calculator import RATING_ORDER
                try:
                    r = RATING_ORDER.index(b.rating_str())
                except ValueError:
                    r = 99
                if r > worst_allowed:
                    penalty += 25.0
            total = portfolio.total_value or 1.0
            by_sector: Dict[str, float] = {}
            for b in portfolio.bonds:
                by_sector[b.sector] = by_sector.get(b.sector, 0.0) + b.market_value
            for v in by_sector.values():
                if v / total > constraints.max_concentration:
                    penalty += (v / total - constraints.max_concentration) * 100.0
            for b in portfolio.bonds:
                if b.market_value / total > constraints.max_single_bond:
                    penalty += 5.0
            if len(portfolio.bonds) < constraints.min_diversification:
                penalty += (constraints.min_diversification - len(portfolio.bonds)) * 2.0
        liq = portfolio.cash / (portfolio.total_value or 1.0)
        if liq < constraints.liquidity_requirement:
            penalty += (constraints.liquidity_requirement - liq) * 100.0
        return penalty

    def _fitness(self, portfolio: Portfolio, liabilities: float,
                 minimum_rbc: float, constraints: PortfolioConstraints,
                 scenarios: List[StressScenario]) -> tuple:
        base = self.calculator.calculate_detailed(
            portfolio.total_value, liabilities, portfolio)
        stressed = [self.calculator.stress_test_rbc(
            portfolio, s.shocks, liabilities, s.claims_surge) for s in scenarios]
        min_rbc = min([base.rbc_ratio] + [s["rbc_ratio"] for s in stressed])
        penalty = self._constraint_penalty(portfolio, constraints)
        bonus = 50.0 if min_rbc >= minimum_rbc else 0.0
        return min_rbc - penalty + bonus, min_rbc, stressed

    async def evolve_reserve_portfolio(
        self,
        reserve_requirements: Dict[str, Any],
        constraints: Optional[PortfolioConstraints] = None,
        scenarios: Optional[List[StressScenario]] = None,
    ) -> EvolverResult:
        constraints = constraints or PortfolioConstraints()
        scenarios = scenarios or self.scenario_gen.generate_all_scenarios()
        liabilities = float(reserve_requirements.get("policy_liabilities", 1e9))
        minimum_rbc = float(reserve_requirements.get("minimum_rbc", 350))
        total = liabilities * 1.5  # TAC target supports 350%+ RBC
        rng = random.Random(self.seed)

        def _run():
            population = [self._random_portfolio(rng, total, constraints)
                          for _ in range(self.population_size)]
            best, best_fit, best_stressed, best_min = None, float("-inf"), [], 0.0
            for _ in range(self.max_iterations):
                scored = [(self._fitness(p, liabilities, minimum_rbc, constraints,
                                         scenarios), p) for p in population]
                scored.sort(key=lambda t: t[0][0], reverse=True)
                (fit, min_rbc, stressed), top = scored[0]
                if fit > best_fit:
                    best, best_fit, best_stressed, best_min = top, fit, stressed, min_rbc
                elites = [p for _, p in scored[: max(2, self.population_size // 5)]]
                nxt = list(elites)
                while len(nxt) < self.population_size:
                    parent = rng.choice(elites)
                    nxt.append(self._mutate(rng, parent, constraints))
                population = nxt
            return best, best_min, best_stressed

        best, min_rbc, stressed = await asyncio.to_thread(_run)
        scenario_names = [s.name for s in scenarios]
        results = {name: {"rbc_ratio_final": r["rbc_ratio"],
                          "loss_percentage": r["loss_percentage"],
                          "compliant": r["compliant"]}
                   for name, r in zip(scenario_names, stressed)}
        return EvolverResult(
            portfolio=best, min_rbc_ratio=min_rbc,
            regulatory_compliant=min_rbc >= minimum_rbc,
            stress_test_results=results,
            details={"liabilities": liabilities, "minimum_rbc": minimum_rbc,
                     "scenarios": scenario_names})


__all__ = ["PortfolioConstraints", "EvolverResult", "InsuranceReserveEvolver"]
