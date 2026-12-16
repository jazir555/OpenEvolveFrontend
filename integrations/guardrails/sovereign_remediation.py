"""Remediation layer over the existing guardrails validators.

Reuses :mod:`integrations.guardrails.validators` (Range/Length/Regex/PII/
Toxicity) and adds what the Sovereign path needs:

- :class:`Remediation` actions: REASK / FIX / FILTER / REFRAIN / EXCEPTION
- :class:`DetectSecretsValidator` (no secret detector exists in validators.py)
- :func:`apply_guardrails` — validate + remediate a value, honestly reported
- :func:`lmql_constrained_generate` — token-level constraints only when the
  ``lmql`` package is installed; otherwise an honest unavailable shim
- :func:`guard_decomposition` — defensive wiring for the sovereign
  decomposition path (never raises on guardrail infra failure; marks
  ``guarded=False`` with a reason instead of faking a pass)
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

try:
    from integrations.guardrails.validators import (
        RangeValidator, LengthValidator, RegexValidator,
        PIIValidator, ToxicityValidator, ValidationResult,
    )
except ImportError:  # flat-layout fallback
    from validators import (  # type: ignore
        RangeValidator, LengthValidator, RegexValidator,
        PIIValidator, ToxicityValidator, ValidationResult,
    )


class Remediation(str, Enum):
    REASK = "REASK"
    FIX = "FIX"
    FILTER = "FILTER"
    REFRAIN = "REFRAIN"
    EXCEPTION = "EXCEPTION"


_SECRET_PATTERNS = [
    re.compile(p, re.I) for p in (
        r"sk-[A-Za-z0-9]{8,}",
        r"api[_-]?key\s*[:=]\s*\S+",
        r"aws_.{0,20}secret",
        r"-----BEGIN [A-Z ]*PRIVATE KEY-----",
        r"gh[pousr]_[A-Za-z0-9]{8,}",
    )
]


class DetectSecretsValidator:
    """Secret-like string detector (absent from validators.py)."""
    name = "DetectSecrets"

    def validate(self, output: Any, correlation_id: Optional[str] = None) -> ValidationResult:
        from integrations.guardrails.validators import ValidationSeverity
        s = str(output or "")
        hit = next((p.pattern for p in _SECRET_PATTERNS if p.search(s)), None)
        if hit:
            return ValidationResult(False, self.name, f"secret-like pattern: {hit[:60]}",
                                    ValidationSeverity.CRITICAL, correlation_id=correlation_id,
                                    details={"pattern": hit[:120]})
        return ValidationResult(True, self.name, "no secrets detected",
                                correlation_id=correlation_id)

    def fix(self, output: Any, validation_result: ValidationResult) -> Optional[Any]:
        return "[WITHHELD: secret detected]"


@dataclass
class RemediationOutcome:
    passed: bool
    output: Any
    remediation: Remediation
    violations: List[str] = field(default_factory=list)
    guarded: bool = True
    reason: str = ""


def apply_guardrails(value: Any, validators: Optional[List[Any]] = None,
                     on_violation: Remediation = Remediation.FILTER,
                     correlation_id: Optional[str] = None) -> RemediationOutcome:
    """Validate ``value`` and apply remediation. Never fakes a pass."""
    validators = validators if validators is not None else [
        RangeValidator(), LengthValidator(), PIIValidator(), DetectSecretsValidator(),
    ]
    violations: List[str] = []
    out = value
    action = on_violation
    for v in validators:
        try:
            res = v.validate(out, correlation_id) if "correlation_id" in getattr(v.validate, "__code__", {}).co_varnames else v.validate(out)
        except TypeError:
            res = v.validate(out)
        if getattr(res, "is_valid", True):
            continue
        violations.append(f"{getattr(res, 'validator_name', type(v).__name__)}: {getattr(res, 'message', '')}")
        if action == Remediation.EXCEPTION:
            raise ValueError(f"guardrail {violations[-1]}")
        if action == Remediation.REFRAIN:
            return RemediationOutcome(False, "[WITHHELD]", action, violations)
        if action == Remediation.REASK:
            return RemediationOutcome(False, out, action, violations)
        # FIX / FILTER: attempt fix, else redact marker
        try:
            fixed = v.fix(out, res)
            if fixed is not None:
                out = fixed
        except Exception:
            logger.exception("guardrail fix failed for %s", type(v).__name__)
    return RemediationOutcome(not violations, out, Remediation.FIX if violations else Remediation.FILTER,
                              violations)


def lmql_constrained_generate(prompt: str, constraints: Optional[List[str]] = None,
                              generate_fn=None) -> Dict[str, Any]:
    """Token-level constrained decoding only when the real LMQL lib is present.

    The repo also ships ``integrations/lmql`` (a KG query adapter, importable
    as top-level ``lmql`` under pytest). That is NOT token-level constrained
    decoding, so availability requires the ``lmql.query``/``lmql.model``
    entry points; otherwise an honest unavailable shim is returned.
    """
    try:
        import lmql  # type: ignore
    except ImportError:
        return {"lmql_available": False,
                "reason": "lmql package not installed; constraint decoding unavailable",
                "prompt": prompt[:500], "constraints": constraints or []}
    if not (hasattr(lmql, "query") and hasattr(lmql, "model")):
        return {"lmql_available": False,
                "reason": f"imported lmql has no token-level API (got {getattr(lmql, '__file__', '?')}); "
                          "constraint decoding unavailable",
                "prompt": prompt[:500], "constraints": constraints or []}
    if generate_fn is None:
        return {"lmql_available": True, "reason": "no generate_fn supplied",
                "constraints": constraints or []}
    return {"lmql_available": True, "output": generate_fn(prompt), "constraints": constraints or []}


def guard_decomposition(sub_problems: List[Dict[str, Any]],
                        remediation: Remediation = Remediation.FILTER) -> Dict[str, Any]:
    """Defensive sovereign-path wiring: guard each sub-problem description."""
    guarded_items: List[Dict[str, Any]] = []
    blocked = 0
    try:
        for sp in sub_problems:
            desc = sp.get("description", "")
            oc = apply_guardrails(desc, [PIIValidator(), DetectSecretsValidator()],
                                  on_violation=remediation)
            item = dict(sp)
            if not oc.passed and oc.remediation in (Remediation.REFRAIN, Remediation.REASK):
                blocked += 1
                continue
            item["description"] = oc.output
            item["guard_remediation"] = oc.remediation.value
            guarded_items.append(item)
        return {"guarded": True, "sub_problems": guarded_items, "blocked": blocked}
    except Exception as exc:  # guardrail infra must never break decomposition
        logger.exception("guard_decomposition failed open (marked unguarded)")
        return {"guarded": False, "reason": str(exc)[:200], "sub_problems": sub_problems, "blocked": 0}
