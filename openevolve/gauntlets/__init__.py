"""
OpenEvolve Gauntlets package - delegates to core-projects implementation.

Resolves the root/core shadowing problem: ``openevolve`` is a pkgutil-style
package whose ``__path__`` contains both the root ``openevolve/`` directory
and ``core-projects/openevolve/openevolve/``.  Because the root directory
comes first, ``import openevolve.gauntlets.llm_judge`` would otherwise resolve
to this root stub package (which has no ``llm_judge.py``) instead of the real
core module.  This shim therefore:

1. Appends the core ``gauntlets/`` directory to this subpackage's
   ``__path__`` so core-only submodules (``llm_judge``, ``loongflow_gauntlet``,
   ``red_team``, ``gold_team``) are found via the normal import system.
2. Moves the core ``openevolve/`` directory to the front of the parent
   ``openevolve.__path__`` so absolute imports used by core
   (``from openevolve.config import ...``) resolve to core rather than the
   root stub ``config.py`` (which lacks ``LLMConfig``).
3. Evicts a previously cached root-stub ``openevolve.config`` (it lacks
   ``LLMConfig``) so the next import picks up core.
4. Loads the core orchestrator modules under private dotted names with the
   correct ``__package__`` so their relative imports (``from .llm_judge``)
   work, then re-exports the public names.

No ``sys.path`` mutation is performed at import time.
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
_CORE_INTEGRATIONS = _CORE_PKG / "integrations"

# 1. Extend this subpackage's search path with the core gauntlets directory.
if _CORE_GAUNTLETS.is_dir():
    _core_gauntlets_str = str(_CORE_GAUNTLETS)
    try:
        if _core_gauntlets_str not in __path__:  # type: ignore[name-defined]
            __path__.append(_core_gauntlets_str)  # type: ignore[name-defined]
    except NameError:
        pass

# 2. Prefer core for absolute ``openevolve.*`` imports.
try:
    import openevolve as _parent_pkg

    _core_pkg_str = str(_CORE_PKG)
    _parent_path = list(getattr(_parent_pkg, "__path__", []))
    if _CORE_PKG.is_dir():
        if _core_pkg_str in _parent_path:
            _parent_path.remove(_core_pkg_str)
        _parent_path.insert(0, _core_pkg_str)
        try:
            _parent_pkg.__path__[:] = _parent_path
        except Exception:
            _parent_pkg.__path__ = _parent_path
except Exception:
    pass

# 3. Evict a cached root-stub config so core config is used.
try:
    _cached_config = sys.modules.get("openevolve.config")
    if _cached_config is not None and not hasattr(_cached_config, "LLMConfig"):
        del sys.modules["openevolve.config"]
except Exception:
    pass

# 3b. If openevolve.integrations was already loaded from root, extend it.
try:
    _integrations_mod = sys.modules.get("openevolve.integrations")
    if (
        _integrations_mod is not None
        and _CORE_INTEGRATIONS.is_dir()
        and hasattr(_integrations_mod, "__path__")
    ):
        _core_int_str = str(_CORE_INTEGRATIONS)
        if _core_int_str not in list(_integrations_mod.__path__):
            _integrations_mod.__path__.append(_core_int_str)
except Exception:
    pass


def _load_core_submodule(private_name: str, filename: str):
    """Load a core gauntlets file under a private dotted name.

    Using a dotted name under ``openevolve.gauntlets`` gives the module the
    correct ``__package__`` so relative imports work, while avoiding a name
    clash with this shim's own public submodules.
    """
    if private_name in sys.modules:
        return sys.modules[private_name]
    module_path = _CORE_GAUNTLETS / filename
    spec = importlib.util.spec_from_file_location(private_name, str(module_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load core gauntlets module {filename}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[private_name] = module
    spec.loader.exec_module(module)
    return module


try:
    # Core-only submodules (no root counterpart): normal imports find core
    # via the extended __path__ above.
    from openevolve.gauntlets.llm_judge import (  # noqa: E402
        GauntletJudge,
        JudgeVerdict,
        build_judge_ensemble,
        probe_solution,
        robustness_from_probes,
        verify_solution,
    )
    from openevolve.gauntlets.loongflow_gauntlet import (  # noqa: E402
        LoongFlowGauntletEvaluator,
        LoongFlowGauntletConfig,
        GauntletEvaluationResult,
    )
    from openevolve.gauntlets.red_team import (  # noqa: E402
        RedTeamEvaluator,
        RedTeamResult,
    )
    from openevolve.gauntlets.gold_team import (  # noqa: E402
        GoldTeamEvaluator,
        GoldTeamResult,
    )

    # Orchestrators have root shims with the same public name, so load the
    # core files under private names to avoid circular self-imports.
    _core_multi = _load_core_submodule(
        "openevolve.gauntlets._core_multi_round_orchestrator",
        "multi_round_orchestrator.py",
    )
    MultiRoundGauntletOrchestrator = _core_multi.MultiRoundGauntletOrchestrator
    GauntletState = _core_multi.GauntletState
    FusedArtifacts = _core_multi.FusedArtifacts

    _core_three = _load_core_submodule(
        "openevolve.gauntlets._core_three_round_orchestrator",
        "three_round_orchestrator.py",
    )
    ThreeRoundGauntletOrchestrator = _core_three.ThreeRoundGauntletOrchestrator
    ThreeRoundConfig = _core_three.ThreeRoundConfig
    FullGauntletResult = _core_three.FullGauntletResult
    Round1Result = _core_three.Round1Result
    Round2Result = _core_three.Round2Result
    Round3Result = _core_three.Round3Result

    # Legacy aliases for backward compatibility
    GauntletOrchestrator = MultiRoundGauntletOrchestrator
    ThreeRoundOrchestrator = ThreeRoundGauntletOrchestrator
    MultiRoundOrchestrator = MultiRoundGauntletOrchestrator

    __all__ = [
        "LoongFlowGauntletEvaluator",
        "LoongFlowGauntletConfig",
        "GauntletEvaluationResult",
        "ThreeRoundGauntletOrchestrator",
        "ThreeRoundConfig",
        "FullGauntletResult",
        "Round1Result",
        "Round2Result",
        "Round3Result",
        "MultiRoundGauntletOrchestrator",
        "GauntletState",
        "FusedArtifacts",
        "GauntletOrchestrator",
        "ThreeRoundOrchestrator",
        "MultiRoundOrchestrator",
        "GauntletJudge",
        "JudgeVerdict",
        "build_judge_ensemble",
        "probe_solution",
        "robustness_from_probes",
        "verify_solution",
        "RedTeamEvaluator",
        "RedTeamResult",
        "GoldTeamEvaluator",
        "GoldTeamResult",
    ]
except (ImportError, AttributeError) as e:
    import warnings

    warnings.warn(f"Core projects not available: {e}")

    from typing import Any, Dict, List, Optional

    class GauntletOrchestrator:
        """Gauntlet orchestrator (stub)."""

    class ThreeRoundOrchestrator:
        """Three round orchestrator (stub)."""

    class MultiRoundOrchestrator:
        """Multi round orchestrator (stub)."""

    class LoongFlowGauntletEvaluator:
        """LoongFlow gauntlet evaluator (stub)."""

    class LoongFlowGauntletConfig:
        """LoongFlow gauntlet config (stub)."""

    class GauntletEvaluationResult:
        """Gauntlet evaluation result (stub)."""

    class ThreeRoundGauntletOrchestrator:
        """Three round gauntlet orchestrator (stub)."""

    class ThreeRoundConfig:
        """Three round config (stub)."""

    class FullGauntletResult:
        """Full gauntlet result (stub)."""

    class Round1Result:
        """Round 1 result (stub)."""

    class Round2Result:
        """Round 2 result (stub)."""

    class Round3Result:
        """Round 3 result (stub)."""

    class GauntletState:
        """Gauntlet state (stub)."""

    class FusedArtifacts:
        """Fused artifacts (stub)."""

    __all__ = [
        "GauntletOrchestrator",
        "ThreeRoundOrchestrator",
        "MultiRoundOrchestrator",
        "LoongFlowGauntletEvaluator",
        "LoongFlowGauntletConfig",
        "GauntletEvaluationResult",
        "ThreeRoundGauntletOrchestrator",
        "ThreeRoundConfig",
        "FullGauntletResult",
        "Round1Result",
        "Round2Result",
        "Round3Result",
        "GauntletState",
        "FusedArtifacts",
    ]
