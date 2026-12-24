"""
OpenEvolve Unified Package

This package provides unified APIs for the OpenEvolve system.

Shadowing fix: ``openevolve`` may be imported as the root pkgutil-style
package (root directory first in ``__path__``) or as the core package,
depending on ``sys.path`` order.  When the root package wins, plain
submodule imports would resolve ``openevolve.unified.config`` to the root
glue ``config.py`` (which lacks ``OpenEvolveConfig``, ``enable_loongflow``,
...) and core-only modules (``config_validator``, ``config_mapper``,
``defaults``, ``strategy_selector``, ``presets``) would be missing entirely —
breaking core import chains such as
``openevolve.config -> runtime_config -> openevolve.unified.config_validator``.

This shim therefore, in order, and without any ``sys.path`` mutation:

1. Appends the core ``unified/`` directory to this subpackage's ``__path__``
   so core-only submodules are found by the normal import system.
2. Evicts a previously cached glue ``openevolve.unified.config`` module.
3. Resolves the canonical core ``config.py`` by explicit file path and
   registers it in ``sys.modules`` under ``openevolve.unified.config``
   BEFORE any relative ``from .config import ...`` runs, so the canonical
   classes are re-exported regardless of ``sys.path`` order.
4. Re-exports the glue evolution API (root-only module) plus the core
   config/defaults/validator/selector names.  If the core implementation is
   unavailable, the glue names are kept as an honest fallback.
"""

from __future__ import annotations

import importlib
import importlib.util
import sys
from pathlib import Path

_ROOT_UNIFIED = Path(__file__).resolve().parent
_CORE_UNIFIED = (
    _ROOT_UNIFIED.parents[1]
    / "core-projects" / "openevolve" / "openevolve" / "unified"
)
_CORE_CONFIG_FILE = _CORE_UNIFIED / "config.py"
_CONFIG_MODULE_NAME = "openevolve.unified.config"


def _core_unified_available() -> bool:
    return _CORE_UNIFIED.is_dir() and _CORE_CONFIG_FILE.is_file()


# 1. Extend this subpackage's search path with the core unified directory
#    (appended: root stays first so root-only modules keep resolving).
if _CORE_UNIFIED.is_dir():
    _core_str = str(_CORE_UNIFIED)
    try:
        if _core_str not in list(__path__):  # type: ignore[name-defined]
            __path__.append(_core_str)  # type: ignore[name-defined]
    except NameError:
        pass

# 2. Evict a previously cached glue config so the core module registered
#    below becomes the canonical ``openevolve.unified.config``.
if _core_unified_available():
    try:
        _cached = sys.modules.get(_CONFIG_MODULE_NAME)
        if _cached is not None:
            _cached_file = getattr(_cached, "__file__", "") or ""
            if _cached_file and Path(_cached_file).resolve().parent != _CORE_UNIFIED:
                del sys.modules[_CONFIG_MODULE_NAME]
    except Exception:
        pass

# 3. Resolve the canonical core config by explicit file path and register it
#    under the expected name before any attribute access / relative import.
if _core_unified_available() and _CONFIG_MODULE_NAME not in sys.modules:
    try:
        _spec = importlib.util.spec_from_file_location(
            _CONFIG_MODULE_NAME, str(_CORE_CONFIG_FILE)
        )
        if _spec is not None and _spec.loader is not None:
            _module = importlib.util.module_from_spec(_spec)
            sys.modules[_CONFIG_MODULE_NAME] = _module
            _spec.loader.exec_module(_module)
    except Exception:
        sys.modules.pop(_CONFIG_MODULE_NAME, None)

# 4a. Glue-layer evolution API (root-only module; self-contained).
from .unified_evolution_api import (  # noqa: E402
    UnifiedEvolutionAPI,
    EvolutionResult,
    UnifiedEvolutionConfig as _GlueUnifiedEvolutionConfig,
    EvolutionMode as _GlueEvolutionMode,
    DomainType as _GlueDomainType,
    PESConfig as _GluePESConfig,
    ProgressUpdate,
    StrategyUsed,
    create_unified_api,
    evolve,
    quick_evolve,
    evolve_no_gauntlet,
    evolve_batch,
)

# 4b. Canonical config classes: resolved from the registered core module when
#     available, falling back to the glue config classes otherwise.
_config_module = importlib.import_module(".config", __name__)

_UnifiedConfigTargets = (
    # Core canonical names first: they win when present.
    "UnifiedEvolutionConfig",
    "EvolutionMode",
    "DomainType",
    "PESConfig",
    "CommonConfig",
    "LLMConfig",
    "LLMModelConfig",
    "DatabaseConfig",
    "EvaluatorConfig",
    "QDConfig",
    "MOConfig",
    "AdversarialConfig",
    "OpenEvolveConfig",
    "CMAESConfig",
)
for _name in _UnifiedConfigTargets:
    if hasattr(_config_module, _name):
        globals()[_name] = getattr(_config_module, _name)

# Keep glue names for anything the active config module does not define.
if "UnifiedEvolutionConfig" not in globals():
    UnifiedEvolutionConfig = _GlueUnifiedEvolutionConfig  # noqa: F811
if "EvolutionMode" not in globals():
    EvolutionMode = _GlueEvolutionMode  # noqa: F811
if "DomainType" not in globals():
    DomainType = _GlueDomainType  # noqa: F811
if "PESConfig" not in globals():
    PESConfig = _GluePESConfig  # noqa: F811

# 4c. Core-only submodules (config_mapper, config_validator, defaults,
#     strategy_selector) resolve via the extended ``__path__``.
try:
    from .config_mapper import ConfigMapper  # noqa: E402
except ImportError:
    ConfigMapper = None  # type: ignore[assignment]

try:
    from .config_validator import ConfigValidator  # noqa: E402
except ImportError:
    ConfigValidator = None  # type: ignore[assignment]

try:
    from .defaults import (  # noqa: E402
        get_finance_config,
        get_trading_config,
        get_scientific_config,
        get_engineering_config,
        get_pharmaceutical_config,
        get_web_design_config,
        get_domain_config,
        list_domains,
    )
except ImportError:  # pragma: no cover - core unavailable
    get_finance_config = None  # type: ignore[assignment]
    get_trading_config = None  # type: ignore[assignment]
    get_scientific_config = None  # type: ignore[assignment]
    get_engineering_config = None  # type: ignore[assignment]
    get_pharmaceutical_config = None  # type: ignore[assignment]
    get_web_design_config = None  # type: ignore[assignment]
    get_domain_config = None  # type: ignore[assignment]
    list_domains = None  # type: ignore[assignment]

try:
    from .strategy_selector import EnsembleStrategySelector  # noqa: E402
except ImportError:
    EnsembleStrategySelector = None  # type: ignore[assignment]

# Export symbols
__all__ = [
    # Glue evolution API
    "UnifiedEvolutionAPI",
    "EvolutionResult",
    "ProgressUpdate",
    "StrategyUsed",
    "create_unified_api",
    "evolve",
    "quick_evolve",
    "evolve_no_gauntlet",
    "evolve_batch",
    # Canonical config classes
    "UnifiedEvolutionConfig",
    "EvolutionMode",
    "DomainType",
    "PESConfig",
    "CommonConfig",
    "LLMConfig",
    "LLMModelConfig",
    "DatabaseConfig",
    "EvaluatorConfig",
    "QDConfig",
    "MOConfig",
    "AdversarialConfig",
    "OpenEvolveConfig",
    "CMAESConfig",
    # Core helpers
    "ConfigMapper",
    "ConfigValidator",
    "EnsembleStrategySelector",
    "get_finance_config",
    "get_trading_config",
    "get_scientific_config",
    "get_engineering_config",
    "get_pharmaceutical_config",
    "get_web_design_config",
    "get_domain_config",
    "list_domains",
]
