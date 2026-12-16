"""Comprehensive tests for the treasury vertical (TREASURY.md)."""
import asyncio
import os
import sys

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../..'))
if _ROOT not in sys.path:
    sys.path.append(_ROOT)

import pytest


from finance.verticals.treasury import (
    CashFlowProfile,
    LiquidityConstraints,
    LiquidityCalculator,
    LiquidityScenarioGenerator,
    LiquidityCrisisEvolver,
)


class TestLiquidityCalculator:
    def setup_method(self):
        self.calc = LiquidityCalculator()

    def test_liquidity_days_normal(self):
        days = self.calc.calculate_liquidity_days(
            cash=100_000_000, t_bills=50_000_000, commercial_paper=30_000_000,
            credit_line_undrawn=200_000_000, daily_burn_rate=1_000_000)
        assert days == pytest.approx(100 + 47.5 + 27 + 200, rel=1e-6)

    def test_liquidity_days_stress_cp_haircut(self):
        normal = self.calc.calculate_liquidity_days(
            cash=0, t_bills=0, commercial_paper=100_000_000,
            credit_line_undrawn=0, daily_burn_rate=1_000_000)
        stress = self.calc.calculate_liquidity_days(
            cash=0, t_bills=0, commercial_paper=100_000_000,
            credit_line_undrawn=0, daily_burn_rate=1_000_000, stress_mode=True)
        assert normal == pytest.approx(90.0)
        assert stress == pytest.approx(50.0)

    def test_annual_cost_cash_drag(self):
        cost = self.calc.calculate_annual_cost(
            cash=100_000_000, t_bills=0, commercial_paper=0,
            credit_line_total=0, credit_line_used=0)
        assert cost == pytest.approx(500.0)

    def test_comprehensive_metrics(self):
        m = self.calc.calculate_comprehensive_metrics(
            cash=100_000_000, t_bills=50_000_000, commercial_paper=30_000_000,
            credit_line_total=200_000_000, credit_line_used=20_000_000,
            daily_burn_rate=1_000_000,
            current_assets=500_000_000, current_liabilities=200_000_000)
        assert m.liquidity_days > 0
        assert m.stress_liquidity_days < m.liquidity_days
        assert m.liquidity_ratio == pytest.approx(2.5)
        assert m.concentration_risk > 0
        assert m.total_liquid_assets == pytest.approx(380_000_000)

    def test_validate_constraints(self):
        m = self.calc.calculate_comprehensive_metrics(
            cash=100_000_000, t_bills=50_000_000, commercial_paper=30_000_000,
            credit_line_total=200_000_000, credit_line_used=20_000_000,
            daily_burn_rate=1_000_000)
        ok, details = self.calc.validate_liquidity_constraints(m, 90, 200)
        assert ok and details["liquidity_days_ok"]


class TestScenarioGenerator:
    def test_all_scenarios(self):
        gen = LiquidityScenarioGenerator()
        scenarios = gen.generate_all_scenarios()
        assert len(scenarios) == 6
        names = {s.name for s in scenarios}
        assert {"gfc_credit_freeze", "combined_stress"} <= names

    def test_gfc_freezes(self):
        s = LiquidityScenarioGenerator().generate_gfc_credit_freeze()
        assert s.cp_frozen_on(10) and s.credit_frozen_on(20)
        assert not s.credit_frozen_on(100)

    def test_custom_scenario(self):
        s = LiquidityScenarioGenerator().generate_custom_scenario(
            name="custom", outflow_pattern="gradual_increase",
            outflow_parameters={"start": 1.0, "peak": 3.0, "peak_day": 30})
        assert s.outflow_on(0) == pytest.approx(1.0)
        assert s.outflow_on(30) == pytest.approx(3.0)


class TestIntegration:
    def test_full_treasury_workflow(self):
        async def _run():
            evolver = LiquidityCrisisEvolver(
                config={"n_variants": 20, "seed": 7})
            profile = CashFlowProfile(daily_burn_rate=1_000_000,
                                      volatility_std=50_000)
            constraints = LiquidityConstraints(min_liquidity_days=60,
                                               max_liquidity_cost=200)
            result = await evolver.evolve_liquidity_strategy(profile, constraints)
            assert result.robustness_score > 0
            assert result.allocation.total() > 0
            assert len(result.stress_test_results) == 6
            return result

        result = asyncio.run(_run())
        print(f"robustness={result.robustness_score:.2f} "
              f"days={result.liquidity_days:.1f} cost={result.annual_cost:.1f}bps")

    def test_simulation_default_on_insolvency(self):
        evolver = LiquidityCrisisEvolver(config={"n_variants": 4, "seed": 1})
        from finance.verticals.treasury.liquidity_evolver import AllocationCandidate
        alloc = AllocationCandidate(cash=1_000, t_bills=0, commercial_paper=0,
                                    credit_line_total=0)
        profile = CashFlowProfile(daily_burn_rate=1_000_000, volatility_std=0)
        scenario = LiquidityScenarioGenerator().generate_capex_surprise()
        outcome = evolver.simulate_scenario(alloc, profile, scenario)
        assert not outcome.success and outcome.default_day == 0

