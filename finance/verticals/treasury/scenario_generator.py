"""Stress scenario generation per TREASURY.md spec.

Each scenario defines: duration, daily outflow multiplier path, CP / credit
market status windows, and a recovery pattern. Scenarios are grounded in
2008 GFC (CP + credit freeze), 2020 COVID (revenue shock), supplier
cascades, and capex surprises.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional


@dataclass
class LiquidityScenario:
    name: str
    description: str = ""
    duration_days: int = 60
    outflow_multiplier: float = 1.5  # constant part
    outflow_pattern: str = "flat"   # flat | gradual_increase | spike_recovery
    outflow_parameters: Dict[str, Any] = field(default_factory=dict)
    cp_freeze_start: Optional[int] = None
    cp_freeze_duration: int = 0
    credit_freeze_start: Optional[int] = None
    credit_freeze_duration: int = 0
    recovery: str = "linear"

    def outflow_on(self, day: int) -> float:
        """Outflow multiplier for a given crisis day."""
        params = self.outflow_parameters
        if self.outflow_pattern == "gradual_increase":
            start = float(params.get("start", 1.0))
            peak = float(params.get("peak", 3.0))
            peak_day = max(int(params.get("peak_day", self.duration_days)), 1)
            frac = min(day / peak_day, 1.0)
            return start + (peak - start) * frac
        if self.outflow_pattern == "spike_recovery":
            peak = float(params.get("peak", 4.0))
            decay = float(params.get("decay", 0.05))
            return 1.0 + (peak - 1.0) * max(0.0, 1.0 - decay * day)
        return self.outflow_multiplier

    def cp_frozen_on(self, day: int) -> bool:
        if self.cp_freeze_start is None:
            return False
        return self.cp_freeze_start <= day < self.cp_freeze_start + self.cp_freeze_duration

    def credit_frozen_on(self, day: int) -> bool:
        if self.credit_freeze_start is None:
            return False
        return self.credit_freeze_start <= day < self.credit_freeze_start + self.credit_freeze_duration

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name, "description": self.description,
            "duration_days": self.duration_days,
            "outflow_multiplier": self.outflow_multiplier,
            "outflow_pattern": self.outflow_pattern,
            "cp_freeze": [self.cp_freeze_start, self.cp_freeze_duration],
            "credit_freeze": [self.credit_freeze_start, self.credit_freeze_duration],
            "recovery": self.recovery,
        }


class LiquidityScenarioGenerator:
    """Generates realistic treasury stress scenarios."""

    def generate_gfc_credit_freeze(self) -> LiquidityScenario:
        return LiquidityScenario(
            name="gfc_credit_freeze",
            description="2008-style: CP market freezes, credit lines freeze, "
                        "suppliers demand cash payment.",
            duration_days=120,
            outflow_multiplier=2.0,
            outflow_pattern="gradual_increase",
            outflow_parameters={"start": 1.2, "peak": 3.0, "peak_day": 45},
            cp_freeze_start=0, cp_freeze_duration=120,
            credit_freeze_start=10, credit_freeze_duration=80,
        )

    def generate_supplier_cascade(self) -> LiquidityScenario:
        return LiquidityScenario(
            name="supplier_cascade",
            description="Major supplier defaults; others demand advance payment.",
            duration_days=60,
            outflow_multiplier=2.5,
            outflow_pattern="spike_recovery",
            outflow_parameters={"peak": 4.0, "decay": 0.04},
        )

    def generate_cp_market_freeze(self) -> LiquidityScenario:
        return LiquidityScenario(
            name="cp_market_freeze",
            description="CP market seizes; forced to use credit line.",
            duration_days=90,
            outflow_multiplier=1.5,
            cp_freeze_start=0, cp_freeze_duration=90,
        )

    def generate_revenue_shock(
        self, duration_days: int = 90, shock_severity: float = 0.5
    ) -> LiquidityScenario:
        peak = 1.0 + shock_severity * 3.0
        return LiquidityScenario(
            name="revenue_shock",
            description=f"Sudden {shock_severity:.0%} revenue drop, fixed costs remain.",
            duration_days=duration_days,
            outflow_multiplier=peak,
            outflow_pattern="spike_recovery",
            outflow_parameters={"peak": peak, "decay": 0.02},
        )

    def generate_capex_surprise(self) -> LiquidityScenario:
        return LiquidityScenario(
            name="capex_surprise",
            description="Urgent unplanned spend on top of normal operations.",
            duration_days=30,
            outflow_multiplier=3.0,
            outflow_pattern="spike_recovery",
            outflow_parameters={"peak": 5.0, "decay": 0.15},
        )

    def generate_combined_stress(self) -> LiquidityScenario:
        return LiquidityScenario(
            name="combined_stress",
            description="Worst case: revenue shock + CP freeze + partial credit freeze.",
            duration_days=120,
            outflow_multiplier=2.5,
            outflow_pattern="gradual_increase",
            outflow_parameters={"start": 1.5, "peak": 4.0, "peak_day": 60},
            cp_freeze_start=0, cp_freeze_duration=120,
            credit_freeze_start=30, credit_freeze_duration=60,
        )

    def generate_custom_scenario(
        self,
        name: str,
        description: str = "",
        duration_days: int = 60,
        outflow_pattern: str = "gradual_increase",
        outflow_parameters: Optional[Dict[str, Any]] = None,
        cp_freeze_start: Optional[int] = None,
        cp_freeze_duration: int = 0,
        credit_freeze_start: Optional[int] = None,
        credit_freeze_duration: int = 0,
    ) -> LiquidityScenario:
        return LiquidityScenario(
            name=name, description=description, duration_days=duration_days,
            outflow_pattern=outflow_pattern,
            outflow_parameters=outflow_parameters or {},
            cp_freeze_start=cp_freeze_start,
            cp_freeze_duration=cp_freeze_duration,
            credit_freeze_start=credit_freeze_start,
            credit_freeze_duration=credit_freeze_duration,
        )

    def generate_all_scenarios(self) -> List[LiquidityScenario]:
        return [
            self.generate_gfc_credit_freeze(),
            self.generate_supplier_cascade(),
            self.generate_cp_market_freeze(),
            self.generate_revenue_shock(),
            self.generate_capex_surprise(),
            self.generate_combined_stress(),
        ]


__all__ = ["LiquidityScenario", "LiquidityScenarioGenerator"]
