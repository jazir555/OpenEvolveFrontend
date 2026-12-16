"""
OpenEvolve Multi Round Orchestrator - re-exports from core-projects.

Shadowing fix: the core module uses ``from .llm_judge import ...`` (relative)
and its dependencies use absolute ``from openevolve.config import ...``.
Both forms resolve to this root stub package unless package aliasing is set
up first.  This shim therefore extends ``openevolve.gauntlets.__path__``
with the core directory and moves core to the front of
``openevolve.__path__`` before loading the core file under the private dotted
name ``openevolve.gauntlets._core_multi_round_orchestrator`` (correct
``__package__`` for relative imports).  No ``sys.path`` mutation.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

_CORE_GAUNTLETS = (
    Path(__file__).resolve().parent.parent.parent
    / "core-projects" / "openevolve" / "openevolve" / "gauntlets"
)
_CORE_PKG = _CORE_GAUNTLETS.parent
_CORE_FILE = _CORE_GAUNTLETS / "multi_round_orchestrator.py"
_PRIVATE_NAME = "openevolve.gauntlets._core_multi_round_orchestrator"


def _ensure_aliasing() -> None:
    try:
        import openevolve.gauntlets as _parent

        _core_str = str(_CORE_GAUNTLETS)
        if _CORE_GAUNTLETS.is_dir() and _core_str not in list(
            getattr(_parent, "__path__", [])
        ):
            _parent.__path__.append(_core_str)
    except Exception:
        pass
    try:
        import openevolve as _grandparent

        _core_pkg_str = str(_CORE_PKG)
        _path = list(getattr(_grandparent, "__path__", []))
        if _CORE_PKG.is_dir():
            if _core_pkg_str in _path:
                _path.remove(_core_pkg_str)
            _path.insert(0, _core_pkg_str)
            try:
                _grandparent.__path__[:] = _path
            except Exception:
                _grandparent.__path__ = _path
    except Exception:
        pass
    try:
        _cached = sys.modules.get("openevolve.config")
        if _cached is not None and not hasattr(_cached, "LLMConfig"):
            del sys.modules["openevolve.config"]
    except Exception:
        pass


_ensure_aliasing()

try:
    if _PRIVATE_NAME in sys.modules:
        core_module = sys.modules[_PRIVATE_NAME]
    else:
        spec = importlib.util.spec_from_file_location(
            _PRIVATE_NAME, str(_CORE_FILE)
        )
        if spec is None or spec.loader is None:
            raise ImportError(
                "Could not load core-projects multi_round_orchestrator module"
            )
        core_module = importlib.util.module_from_spec(spec)
        sys.modules[_PRIVATE_NAME] = core_module
        spec.loader.exec_module(core_module)

    MultiRoundGauntletOrchestrator = core_module.MultiRoundGauntletOrchestrator
    GauntletState = core_module.GauntletState
    FusedArtifacts = core_module.FusedArtifacts
    PerformanceMetrics = core_module.PerformanceMetrics
    MultiRoundConfig = core_module.MultiRoundConfig
    Round1Result = core_module.Round1Result
    Round2Result = core_module.Round2Result
    Round3Result = core_module.Round3Result
    RoundStatus = core_module.RoundStatus
    create_multi_round_orchestrator = core_module.create_multi_round_orchestrator

    __all__ = [
        "MultiRoundGauntletOrchestrator",
        "GauntletState",
        "FusedArtifacts",
        "PerformanceMetrics",
        "MultiRoundConfig",
        "Round1Result",
        "Round2Result",
        "Round3Result",
        "RoundStatus",
        "create_multi_round_orchestrator",
    ]
except (ImportError, AttributeError) as e:
    import warnings

    warnings.warn(f"Core projects not available: {e}")

    from dataclasses import dataclass
    from enum import Enum

    class RoundStatus(Enum):
        """Round status enum (stub)."""

        PENDING = "pending"
        RUNNING = "running"
        COMPLETED = "completed"
        FAILED = "failed"
        SKIPPED = "skipped"

    class MultiRoundGauntletOrchestrator:
        """Multi round gauntlet orchestrator (stub)."""

    class GauntletState:
        """Gauntlet state (stub)."""

    class FusedArtifacts:
        """Fused artifacts (stub)."""

    @dataclass
    class PerformanceMetrics:
        """Performance metrics (stub)."""

        total_duration_seconds: float = 0.0
        average_round_duration: float = 0.0
        peak_memory_mb: float = 0.0

    @dataclass
    class MultiRoundConfig:
        """Multi round config (stub)."""

    @dataclass
    class Round1Result:
        """Round 1 result (stub)."""

    @dataclass
    class Round2Result:
        """Round 2 result (stub)."""

    @dataclass
    class Round3Result:
        """Round 3 result (stub)."""

    def create_multi_round_orchestrator(config=None):
        """Create multi-round orchestrator (stub)."""
        return MultiRoundGauntletOrchestrator()

    __all__ = [
        "MultiRoundGauntletOrchestrator",
        "GauntletState",
        "FusedArtifacts",
        "PerformanceMetrics",
        "MultiRoundConfig",
        "Round1Result",
        "Round2Result",
        "Round3Result",
        "RoundStatus",
        "create_multi_round_orchestrator",
    ]
