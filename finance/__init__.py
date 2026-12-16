"""
Finance domain examples and utilities for OpenEvolve.
"""

from __future__ import annotations

from typing import Any

__all__ = ['insurance_example', 'FinanceOptimizer']


def __getattr__(name: str) -> Any:
    """Lazily re-export the documented ``FinanceOptimizer``.

    The real implementation lives in :mod:`openevolve.domain` (core
    domain optimizers). A lazy accessor keeps ``import finance`` cheap for
    vertical-only consumers while guaranteeing the documented
    ``get_default_config`` / metrics / sub-domain / evaluate API is
    reachable from this package. Package import is used; no ``sys.path``
    mutation.
    """
    if name == "FinanceOptimizer":
        from openevolve.domain import FinanceOptimizer as _FinanceOptimizer

        return _FinanceOptimizer
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
