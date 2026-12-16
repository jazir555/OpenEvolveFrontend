"""
OpenEvolve Domain module
Re-exports domain optimizers from core-projects for unified interface.

Packaging note: the real implementation lives in
``core-projects/openevolve/openevolve/domain``. This shim extends ``__path__``
to that directory (package import, no ``sys.path`` mutation) and executes the
core ``__init__`` inside this module so relative imports (``..unified``,
``.base``) resolve correctly. Falls back to lightweight local implementations
with the documented base API if core is unavailable.
"""
from __future__ import annotations

import sys
from pathlib import Path
import importlib.util
from pkgutil import extend_path

__path__ = extend_path(__path__, __name__)

_core_domain_dir = (
    Path(__file__).resolve().parents[2]
    / "core-projects"
    / "openevolve"
    / "openevolve"
    / "domain"
)
if _core_domain_dir.is_dir() and str(_core_domain_dir) not in __path__:
    __path__.append(str(_core_domain_dir))

_core_init = _core_domain_dir / "__init__.py"

_loaded = False
if _core_init.is_file():
    try:
        _spec = importlib.util.spec_from_file_location(
            __name__, _core_init, submodule_search_locations=list(__path__)
        )
        if _spec is not None and _spec.loader is not None:
            _current = sys.modules.get(__name__)
            if _current is not None:
                _spec.loader.exec_module(_current)
                _loaded = True
    except Exception:
        _loaded = False

if not _loaded:
    # Fallback: minimal local implementations with the documented base API
    # (docs/knowledge_engine/DOMAIN_OPTIMIZERS.md:904-917).
    from typing import Any, Dict, List, Optional
    from ..unified.config import UnifiedEvolutionConfig

    class DomainOptimizer:
        """Domain optimizer base class (fallback)."""

        domain_name: str = "general"

        def __init__(self, sub_domain: str = "general"):
            self.sub_domain = sub_domain
            self.sub_domain_configs: Dict[str, UnifiedEvolutionConfig] = {}
            self.config = self.get_default_config()

        def get_default_config(self) -> UnifiedEvolutionConfig:
            return UnifiedEvolutionConfig()

        def get_recommended_system(self) -> str:
            return "openevolve"

        def get_recommended_mode(self) -> str:
            return "standard"

        def get_domain_metrics(self) -> List[str]:
            return ["fitness"]

        def evaluate_solution(
            self,
            solution: str,
            problem: str,
            constraints: Optional[Dict[str, Any]] = None,
        ) -> Dict[str, float]:
            return {"fitness": 0.5}

        async def optimize(
            self,
            problem: str,
            constraints: Optional[Dict[str, Any]] = None,
            **kwargs: Any,
        ) -> Dict[str, Any]:
            return {
                "best_solution": None,
                "domain": self.domain_name,
                "sub_domain": self.sub_domain,
                "success": False,
                "reason": "core-projects domain implementation unavailable",
            }

        def get_sub_domain_config(
            self, sub_domain: str
        ) -> UnifiedEvolutionConfig:
            if sub_domain in self.sub_domain_configs:
                return self.sub_domain_configs[sub_domain]
            return self.get_default_config()

        def list_sub_domains(self) -> List[str]:
            return list(self.sub_domain_configs.keys()) or ["general"]

    class FinanceOptimizer(DomainOptimizer):
        domain_name = "finance"

    class TradingOptimizer(DomainOptimizer):
        domain_name = "trading"

    class ScienceOptimizer(DomainOptimizer):
        domain_name = "science"

    class EngineeringOptimizer(DomainOptimizer):
        domain_name = "engineering"

    class PharmaOptimizer(DomainOptimizer):
        domain_name = "pharma"

    class WebDesignOptimizer(DomainOptimizer):
        domain_name = "web_design"

    def detect_domain(problem_description: str) -> str:
        return "general"

    def get_optimizer(
        domain: str, sub_domain: str = "general"
    ) -> DomainOptimizer:
        return DomainOptimizer(sub_domain)

    async def optimize_by_domain(
        problem: str,
        domain: str | None = None,
        sub_domain: str = "general",
        constraints: dict | None = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        return {}

    async def optimize_multi_domain(
        problem: str,
        domains: list,
        sub_domain: str = "general",
        constraints: dict | None = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        return {}

    try:
        from ..unified.config import EvolutionMode, DomainType
    except Exception:  # pragma: no cover - enum fallback
        class EvolutionMode:  # type: ignore[no-redef]
            STANDARD = "standard"
            PES = "pes"
            QD = "qd"
            MO = "mo"
            ADVERSARIAL = "adversarial"

        class DomainType:  # type: ignore[no-redef]
            GENERAL = "general"
            FINANCE = "finance"
            TRADING = "trading"
            SCIENCE = "science"
            ENGINEERING = "engineering"
            PHARMA = "pharma"
            WEB = "web"
            WEB_DESIGN = "web_design"

    __all__ = [
        "FinanceOptimizer",
        "TradingOptimizer",
        "ScienceOptimizer",
        "EngineeringOptimizer",
        "PharmaOptimizer",
        "WebDesignOptimizer",
        "DomainOptimizer",
        "detect_domain",
        "get_optimizer",
        "optimize_by_domain",
        "optimize_multi_domain",
        "EvolutionMode",
        "DomainType",
    ]

try:
    del _spec, _current  # type: ignore[name-defined]
except Exception:
    pass
try:
    del _core_init, _core_domain_dir, _loaded
except Exception:
    pass
