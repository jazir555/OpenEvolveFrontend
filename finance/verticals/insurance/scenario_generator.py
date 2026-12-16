"""Regulatory stress scenarios per INSURANCE.md spec."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List


@dataclass
class StressScenario:
    name: str = ""
    description: str = ""
    shocks: Dict[str, float] = field(default_factory=dict)
    claims_surge: float = 0.0
    duration_months: int = 12

    def to_dict(self) -> Dict[str, Any]:
        return {"name": self.name, "description": self.description,
                "shocks": dict(self.shocks), "claims_surge": self.claims_surge,
                "duration_months": self.duration_months}


class StressScenarioGenerator:
    """Historical + regulatory + insurance-specific scenarios."""

    def gfc_plus_covid(self) -> StressScenario:
        return StressScenario(
            name="gfc_plus_covid",
            description="2008 GFC compounded with 2020 COVID equity drawdown.",
            shocks={"corporate_spread": 400, "equity_shock": -0.35,
                    "rate_shock_bps": -150},
            claims_surge=0.10, duration_months=18)

    def rate_shock_up(self) -> StressScenario:
        return StressScenario(
            name="rate_shock_up", description="+300bps parallel shift.",
            shocks={"rate_shock_bps": 300, "corporate_spread": 100},
            duration_months=12)

    def rate_shock_down(self) -> StressScenario:
        return StressScenario(
            name="rate_shock_down", description="-300bps parallel shift.",
            shocks={"rate_shock_bps": -300}, duration_months=12)

    def credit_downgrade_cascade(self) -> StressScenario:
        return StressScenario(
            name="credit_downgrade_cascade",
            description="Downgrade cascade with default surge.",
            shocks={"corporate_spread": 500, "equity_shock": -0.20},
            claims_surge=0.05, duration_months=12)

    def mortality_surge(self) -> StressScenario:
        return StressScenario(
            name="mortality_surge",
            description="Pandemic-style mortality surge raising claims.",
            shocks={"equity_shock": -0.15},
            claims_surge=0.25, duration_months=24)

    def natural_catastrophe(self) -> StressScenario:
        return StressScenario(
            name="natural_catastrophe",
            description="Major hurricane / catastrophe loss event.",
            shocks={"equity_shock": -0.10, "corporate_spread": 150},
            claims_surge=0.30, duration_months=6)

    def generate_custom_scenario(
        self, name: str, description: str = "",
        equity_shock: float = 0.0, spread_shock_bps: float = 0.0,
        rate_shock_bps: float = 0.0, claims_surge: float = 0.0,
        duration_months: int = 12,
    ) -> StressScenario:
        return StressScenario(
            name=name, description=description,
            shocks={"equity_shock": equity_shock,
                    "corporate_spread": spread_shock_bps,
                    "rate_shock_bps": rate_shock_bps},
            claims_surge=claims_surge, duration_months=duration_months)

    def generate_all_scenarios(self) -> List[StressScenario]:
        return [self.gfc_plus_covid(), self.rate_shock_up(),
                self.rate_shock_down(), self.credit_downgrade_cascade(),
                self.mortality_surge(), self.natural_catastrophe()]


__all__ = ["StressScenario", "StressScenarioGenerator"]
