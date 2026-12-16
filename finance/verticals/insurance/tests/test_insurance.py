"""Tests for the insurance vertical (INSURANCE.md)."""
import asyncio
import os
import sys

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../..'))
if _ROOT not in sys.path:
    sys.path.append(_ROOT)

import pytest


from finance.verticals.insurance import (
    Bond,
    CreditRating,
    Portfolio,
    PortfolioConstraints,
    RBCCalculator,
    StressScenarioGenerator,
    InsuranceReserveEvolver,
)


def _sample_portfolio() -> Portfolio:
    bonds = [
        Bond(ticker="US10Y", rating=CreditRating.AAA, par_value=100_000_000,
             market_value=105_000_000, book_value=100_000_000, duration=6.5,
             sector="Government"),
        Bond(ticker="CORP1", rating=CreditRating.A, par_value=200_000_000,
             market_value=205_000_000, book_value=200_000_000, duration=5.0,
             sector="Corporate"),
    ]
    return Portfolio(bonds=bonds, cash=20_000_000,
                     total_value=330_000_000)


class TestRBCCalculator:
    def test_ratio_formula(self):
        calc = RBCCalculator()
        ratio = calc.calculate(1_500_000_000, 1_000_000_000,
                               _sample_portfolio())
        assert ratio > 0

    def test_detailed_breakdown(self):
        calc = RBCCalculator()
        result = calc.calculate_detailed(1_500_000_000, 1_000_000_000,
                                         _sample_portfolio())
        assert result.tac == pytest.approx(500_000_000)
        assert result.c1_risk > 0
        assert "action_level" in result.details

    def test_action_levels(self):
        assert "Compliant" in RBCCalculator.action_level(400)
        assert "Mandatory" in RBCCalculator.action_level(50)

    def test_capital_required(self):
        capital = RBCCalculator().calculate_capital_required(1_000_000_000, 350.0)
        assert capital == pytest.approx(1_000_000_000 * 0.02 * 3.5)

    def test_stress_reduces_rbc(self):
        calc = RBCCalculator()
        portfolio = _sample_portfolio()
        base = calc.calculate_detailed(
            portfolio.total_value, 200_000_000, portfolio)
        stressed = calc.stress_test_rbc(
            portfolio, {"corporate_spread": 400}, 200_000_000)
        assert stressed["rbc_ratio"] < base.rbc_ratio
        assert stressed["loss_percentage"] > 0


class TestStressScenarios:
    def test_all_scenarios(self):
        scenarios = StressScenarioGenerator().generate_all_scenarios()
        assert len(scenarios) == 6

    def test_custom(self):
        s = StressScenarioGenerator().generate_custom_scenario(
            "my", equity_shock=-0.25, spread_shock_bps=300)
        assert s.shocks["equity_shock"] == -0.25


class TestEvolver:
    def test_evolve_small(self):
        async def _run():
            evolver = InsuranceReserveEvolver(
                config={"max_iterations": 3, "population_size": 6,
                        "seed": 3})
            return await evolver.evolve_reserve_portfolio(
                {"policy_liabilities": 100_000_000, "minimum_rbc": 150},
                PortfolioConstraints(min_diversification=6))

        result = asyncio.run(_run())
        assert result.min_rbc_ratio > 0
        assert len(result.stress_test_results) == 6
        assert len(result.portfolio.bonds) >= 1

