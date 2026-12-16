"""OpenEvolve Integrations module.

Re-exports LoongFlow integration adapters from
``core-projects/openevolve/openevolve/integrations`` (package import, no
``sys.path`` mutation). Falls back to defensive stubs if core is unavailable.
"""
from __future__ import annotations

from pathlib import Path
from pkgutil import extend_path

__path__ = extend_path(__path__, __name__)

_core_dir = (
    Path(__file__).resolve().parents[2]
    / "core-projects"
    / "openevolve"
    / "openevolve"
    / "integrations"
)
if _core_dir.is_dir() and str(_core_dir) not in __path__:
    __path__.append(str(_core_dir))

try:
    from .loongflow_checker import LoongFlowChecker
    from .openevolve_fallback import OpenEvolveFallbackAdapter
    from .loongflow_adapter import LoongFlowAdapter

    __all__ = [
        "LoongFlowAdapter",
        "LoongFlowChecker",
        "OpenEvolveFallbackAdapter",
    ]
except Exception:  # pragma: no cover - core unavailable fallback
    from typing import Any, Dict, List, Optional

    class LoongFlowChecker:
        """LoongFlow availability checker (fallback)."""

        @staticmethod
        def is_installed() -> bool:
            return False

        @staticmethod
        def get_version() -> Optional[str]:
            return None

        @staticmethod
        def check_requirements() -> List[str]:
            return ["core-projects integrations unavailable"]

        @staticmethod
        def is_available(requirement_check: bool = False) -> bool:
            return False

        @staticmethod
        def get_diagnostics() -> Dict[str, Any]:
            return {
                "installed": False,
                "version": None,
                "available": False,
                "issues": ["core-projects integrations unavailable"],
                "components": {},
            }

        @staticmethod
        def print_diagnostics() -> None:
            print("LoongFlow Availability Diagnostics")
            print("  installed: False (core fallback)")

    class OpenEvolveFallbackAdapter:
        """OpenEvolve-native fallback adapter (fallback)."""

        def __init__(self, config: Optional[Dict[str, Any]] = None):
            self.openevolve_config = config or {}

    class LoongFlowAdapter:
        """Graceful LoongFlow adapter with OpenEvolve fallback (fallback)."""

        def __init__(self, config: Optional[Dict[str, Any]] = None):
            self.config = config or {}
            self.fallback_adapter = OpenEvolveFallbackAdapter(self.config)
            self.mode = "openevolve-only"

        def get_status(self) -> Dict[str, Any]:
            return {
                "mode": self.mode,
                "using_loongflow": False,
                "capabilities": {"system": "openevolve-fallback"},
            }

        def is_available(self) -> bool:
            return False

    __all__ = [
        "LoongFlowAdapter",
        "LoongFlowChecker",
        "OpenEvolveFallbackAdapter",
    ]

try:
    del _core_dir
except Exception:
    pass
