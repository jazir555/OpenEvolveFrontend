"""Lean 4 substrate + DITO ATP thin shims.

Status (honest): no spec'd interfaces found in-repo for a Lean 4 substrate or
DITO ATP service, so these are intentionally unavailable with structured
errors describing exactly what is missing.
"""
from __future__ import annotations
from typing import Any, Dict

MISSING = (
    "No Lean 4 substrate interface spec found (expected: lean4 system config + "
    "compile/check entry point). No DITO ATP interface spec found (expected: "
    "ATP endpoint + proof-obligation schema). Provide specs to enable these shims."
)


def lean4_check(_proof: str) -> Dict[str, Any]:
    raise RuntimeError(f"lean4_unavailable: {MISSING}")


def dito_prove(_obligation: Dict[str, Any]) -> Dict[str, Any]:
    raise RuntimeError(f"dito_unavailable: {MISSING}")
