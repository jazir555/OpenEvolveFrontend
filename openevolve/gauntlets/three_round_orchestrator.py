"""
OpenEvolve Three Round Orchestrator - re-exports from core-projects.

Same shadowing fix as ``multi_round_orchestrator.py``: extend
``openevolve.gauntlets.__path__`` with the core directory and prefer core
for absolute ``openevolve.*`` imports before loading the core file under the
private dotted name ``openevolve.gauntlets._core_three_round_orchestrator``.
No ``sys.path`` mutation.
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
_CORE_FILE = _CORE_GAUNTLETS / "three_round_orchestrator.py"
_PRIVATE_NAME = "openevolve.gauntlets._core_three_round_orchestrator"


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
                "Could not load core-projects three_round_orchestrator module"
            )
        core_module = importlib.util.module_from_spec(spec)
        sys.modules[_PRIVATE_NAME] = core_module
        spec.loader.exec_module(core_module)

    ThreeRoundGauntletOrchestrator = core_module.ThreeRoundGauntletOrchestrator
    ThreeRoundConfig = core_module.ThreeRoundConfig
    FullGauntletResult = core_module.FullGauntletResult
    Round1Result = core_module.Round1Result
    Round2Result = core_module.Round2Result
    Round3Result = core_module.Round3Result
    GauntletRound = core_module.GauntletRound
    create_strict_config = core_module.create_strict_config
    create_lenient_config = core_module.create_lenient_config
    create_balanced_config = core_module.create_balanced_config
    create_domain_config = core_module.create_domain_config

    __all__ = [
        "ThreeRoundGauntletOrchestrator",
        "ThreeRoundConfig",
        "FullGauntletResult",
        "Round1Result",
        "Round2Result",
        "Round3Result",
        "GauntletRound",
        "create_strict_config",
        "create_lenient_config",
        "create_balanced_config",
        "create_domain_config",
    ]
except (ImportError, AttributeError) as e:
    import warnings

    warnings.warn(f"Core projects not available: {e}")

    from dataclasses import dataclass
    from enum import Enum

    class GauntletRound(Enum):
        """Gauntlet round enum (stub)."""

        ROUND1 = "round1"
        ROUND2 = "round2"
        ROUND3 = "round3"

    class ThreeRoundGauntletOrchestrator:
        """Three round gauntlet orchestrator (stub)."""

    @dataclass
    class ThreeRoundConfig:
        """Three round config (stub)."""

    @dataclass
    class FullGauntletResult:
        """Full gauntlet result (stub)."""

    @dataclass
    class Round1Result:
        """Round 1 result (stub)."""

    @dataclass
    class Round2Result:
        """Round 2 result (stub)."""

    @dataclass
    class Round3Result:
        """Round 3 result (stub)."""

    def create_strict_config():
        """Create strict config (stub)."""
        return ThreeRoundConfig()

    def create_lenient_config():
        """Create lenient config (stub)."""
        return ThreeRoundConfig()

    def create_balanced_config():
        """Create balanced config (stub)."""
        return ThreeRoundConfig()

    def create_domain_config(domain):
        """Create domain config (stub)."""
        return ThreeRoundConfig()

    __all__ = [
        "ThreeRoundGauntletOrchestrator",
        "ThreeRoundConfig",
        "FullGauntletResult",
        "Round1Result",
        "Round2Result",
        "Round3Result",
        "GauntletRound",
        "create_strict_config",
        "create_lenient_config",
        "create_balanced_config",
        "create_domain_config",
    ]
