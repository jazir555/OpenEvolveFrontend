"""RBC calculations per NAIC standards (INSURANCE.md spec).

RBC ratio = Total Adjusted Capital / RBC Required * 100, minimum 350%.
C1 (fixed income) factors by rating; C2 equity 30% common / 15% preferred;
action levels per NAIC thresholds.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional


class CreditRating(Enum):
    AAA = "AAA"
    AA = "AA"
    A = "A"
    BBB = "BBB"
    BB = "BB"
    B = "B"
    CCC = "CCC"


RATING_ORDER = ["AAA", "AA", "A", "BBB", "BB", "B", "CCC"]

# C1 bond factors (simplified NAIC-style per-rating capital charges).
C1_FACTORS = {
    "AAA": 0.004, "AA": 0.006, "A": 0.010,
    "BBB": 0.025, "BB": 0.060, "B": 0.120, "CCC": 0.250,
}

EQUITY_C1_COMMON = 0.30
EQUITY_C1_PREFERRED = 0.15
REAL_ESTATE_C3 = 0.10


def rating_rank(rating: str) -> int:
    try:
        return RATING_ORDER.index(rating)
    except ValueError:
        return len(RATING_ORDER)


@dataclass
class Bond:
    ticker: str = ""
    rating: Any = CreditRating.A
    par_value: float = 0.0
    market_value: float = 0.0
    book_value: float = 0.0
    duration: float = 5.0
    convexity: float = 0.0
    yield_to_maturity: float = 0.04
    sector: str = "Corporate"
    coupon_rate: float = 0.04
    maturity_date: Optional[datetime] = None

    def rating_str(self) -> str:
        return self.rating.value if isinstance(self.rating, CreditRating) else str(self.rating)


@dataclass
class Portfolio:
    bonds: List[Bond] = field(default_factory=list)
    cash: float = 0.0
    equities_common: float = 0.0
    equities_preferred: float = 0.0
    real_estate: float = 0.0
    total_value: float = 0.0

    def __post_init__(self):
        if self.total_value <= 0:
            self.total_value = (sum(b.market_value for b in self.bonds)
                                + self.cash + self.equities_common
                                + self.equities_preferred + self.real_estate)


@dataclass
class RBCResult:
    rbc_ratio: float = 0.0
    tac: float = 0.0
    rbc_required: float = 0.0
    c1_risk: float = 0.0
    c2_risk: float = 0.0
    c3_risk: float = 0.0
    details: Dict[str, Any] = field(default_factory=dict)


class RBCCalculator:
    """NAIC-style RBC calculator with stress testing."""

    MIN_RBC = 350.0

    def _c_charges(self, portfolio: Portfolio) -> Dict[str, float]:
        c1 = sum(b.book_value * C1_FACTORS.get(b.rating_str(), 0.25)
                 for b in portfolio.bonds)
        c2 = (portfolio.equities_common * EQUITY_C1_COMMON
              + portfolio.equities_preferred * EQUITY_C1_PREFERRED)
        c3 = portfolio.real_estate * REAL_ESTATE_C3
        return {"c1": c1, "c2": c2, "c3": c3}

    @staticmethod
    def action_level(rbc_ratio: float) -> str:
        if rbc_ratio >= 350:
            return "Compliant (no action required)"
        if rbc_ratio >= 250:
            return "Monitoring zone"
        if rbc_ratio >= 200:
            return "Company action level"
        if rbc_ratio >= 150:
            return "Regulatory action level"
        if rbc_ratio >= 100:
            return "Authorized control level"
        return "Mandatory control level"

    def calculate(self, portfolio_value: float, liabilities: float,
                  portfolio: Optional[Portfolio] = None) -> float:
        return self.calculate_detailed(portfolio_value, liabilities, portfolio).rbc_ratio

    def calculate_detailed(
        self,
        portfolio_value: float,
        liabilities: float,
        portfolio: Optional[Portfolio] = None,
    ) -> RBCResult:
        portfolio = portfolio or Portfolio(total_value=portfolio_value)
        charges = self._c_charges(portfolio)
        # Covariance adjustment (NAIC-style square-root aggregation).
        rbc_required = ((charges["c1"] ** 2 + charges["c2"] ** 2
                         + charges["c3"] ** 2) ** 0.5)
        rbc_required = max(rbc_required, 1.0)  # avoid div-by-zero
        tac = max(portfolio_value - liabilities, 0.0)
        ratio = tac / rbc_required * 100.0
        return RBCResult(
            rbc_ratio=ratio, tac=tac, rbc_required=rbc_required,
            c1_risk=charges["c1"], c2_risk=charges["c2"], c3_risk=charges["c3"],
            details={
                "action_level": self.action_level(ratio),
                "compliant": ratio >= self.MIN_RBC,
                "portfolio_value": portfolio_value,
                "liabilities": liabilities,
            },
        )

    def calculate_capital_required(self, liabilities: float,
                                   target_rbc_ratio: float = 350.0) -> float:
        """Minimum total adjusted capital for a target RBC ratio.

        Uses a representative 2% blended C-charge when no portfolio given.
        """
        rbc_required = liabilities * 0.02
        return rbc_required * target_rbc_ratio / 100.0

    def stress_test_rbc(
        self,
        portfolio: Portfolio,
        scenario_shocks: Dict[str, float],
        liabilities: float,
        claims_surge: float = 0.0,
    ) -> Dict[str, Any]:
        spread_bps = float(scenario_shocks.get("corporate_spread", 0.0))
        equity_shock = float(scenario_shocks.get("equity_shock", 0.0))
        rate_bps = float(scenario_shocks.get("rate_shock_bps", 0.0))
        loss = 0.0
        for b in portfolio.bonds:
            if b.rating_str() not in ("AAA", "AA") or spread_bps:
                # spread widening hits non-govvies by duration
                if b.sector != "Government":
                    loss += b.market_value * (spread_bps / 10000.0) * b.duration
            loss += b.market_value * abs(rate_bps / 10000.0) * b.duration * 0.5
        loss += portfolio.equities_common * abs(min(equity_shock, 0.0))
        stressed_value = max(portfolio.total_value - loss, 0.0)
        stressed_liab = liabilities * (1.0 + claims_surge)
        result = self.calculate_detailed(stressed_value, stressed_liab, portfolio)
        loss_pct = loss / portfolio.total_value * 100.0 if portfolio.total_value else 0.0
        return {
            "rbc_ratio": result.rbc_ratio,
            "loss_percentage": loss_pct,
            "compliant": result.rbc_ratio >= self.MIN_RBC,
            "tac": result.tac,
            "rbc_required": result.rbc_required,
            "action_level": self.action_level(result.rbc_ratio),
        }


__all__ = ["CreditRating", "Bond", "Portfolio", "RBCResult", "RBCCalculator",
           "RATING_ORDER", "C1_FACTORS", "rating_rank"]
