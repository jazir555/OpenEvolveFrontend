"""Z3 + CAV-NLP integration: CAV-NLP is the primary formalization path.

Flag-gated cutover (env ``CAV_NLP_PRIMARY``, default ``1`` = primary where
available). When CAV is unavailable or fails, falls back to the legacy
``z3_leanaide_bridge`` path and reports which path served the request.
No fake proofs: every result carries ``path`` (``cav_nlp``/``legacy``) and
``verified`` honestly derived from the backend.
"""
from __future__ import annotations

import logging
import os
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)

CAV_PRIMARY_DEFAULT = os.environ.get("CAV_NLP_PRIMARY", "1") == "1"


def _load_cav():
    try:
        from integrations.bubblelabs.unified_math_service import UnifiedMathService  # type: ignore
        return UnifiedMathService()
    except Exception:
        pass
    try:
        import integrations.bubblelabs.z3_cav_nlp_integration as m  # type: ignore
        return m
    except Exception as exc:
        raise RuntimeError(f"cav_nlp_unavailable: {exc}") from exc


def _load_legacy_bridge():
    try:
        from integrations.z3.robust_z3_leanaide_integration import RobustZ3LeanAideIntegration  # type: ignore
        return RobustZ3LeanAideIntegration()
    except Exception as exc:
        raise RuntimeError(f"legacy_bridge_unavailable: {exc}") from exc


class Z3CAVNLPIntegration:
    """Primary CAV-NLP formalizer with legacy fallback."""

    def __init__(self, use_cav_nlp: bool = True, primary: Optional[bool] = None,
                 math_service: Optional[Any] = None):
        self.primary = CAV_PRIMARY_DEFAULT if primary is None else bool(primary)
        self.use_cav_nlp = bool(use_cav_nlp)
        self.math_service = math_service
        self._cav = None
        self._legacy = None

    @property
    def cav(self):
        if self._cav is None:
            svc = self.math_service or _load_cav()
            self._cav = svc
        return self._cav

    @property
    def legacy_bridge(self):
        if self._legacy is None:
            self._legacy = _load_legacy_bridge()
        return self._legacy

    def formalize(self, statement: str, **kwargs: Any) -> Dict[str, Any]:
        """Formalize via CAV-NLP first (when primary), else legacy bridge."""
        if self.use_cav_nlp and self.primary:
            try:
                return {"path": "cav_nlp", **self._formalize_cav(statement, **kwargs)}
            except Exception as exc:
                logger.warning("CAV primary failed, legacy fallback: %s", exc)
                try:
                    return {"path": "legacy", "fallback_reason": str(exc)[:200],
                            **self._formalize_legacy(statement, **kwargs)}
                except Exception as exc2:
                    return {"path": "none", "verified": False,
                            "error": f"cav: {exc}; legacy: {exc2}"[:500]}
        try:
            return {"path": "legacy", **self._formalize_legacy(statement, **kwargs)}
        except Exception as exc:
            return {"path": "none", "verified": False, "error": str(exc)[:500]}

    def _formalize_cav(self, statement: str, **kwargs: Any) -> Dict[str, Any]:
        cav = self.cav
        for attr in ("formalize", "formalize_statement", "nl_to_formal", "process"):
            if hasattr(cav, attr):
                out = getattr(cav, attr)(statement, **kwargs) if kwargs else getattr(cav, attr)(statement)
                if isinstance(out, dict):
                    out.setdefault("verified", False)
                    return out
                return {"formal": out, "verified": False}
        # CAV present but no formalizer entry point: honest, not fake
        raise RuntimeError("cav_nlp_unavailable: no formalizer entry point on math service")

    def _formalize_legacy(self, statement: str, **kwargs: Any) -> Dict[str, Any]:
        bridge = self.legacy_bridge
        for attr in ("verify", "formalize", "prove", "check"):
            if hasattr(bridge, attr):
                out = getattr(bridge, attr)(statement)
                if isinstance(out, dict):
                    out.setdefault("verified", False)
                    return out
                return {"formal": out, "verified": False}
        raise RuntimeError("legacy_bridge_unavailable: no verify/formalize entry point")

    def health(self) -> Dict[str, Any]:
        try:
            self.cav
            cav_ok = True
        except Exception as exc:
            cav_ok = str(exc)[:200]
        try:
            self.legacy_bridge
            legacy_ok = True
        except Exception as exc:
            legacy_ok = str(exc)[:200]
        return {"primary": "cav_nlp" if self.primary else "legacy",
                "cav_available": cav_ok, "legacy_available": legacy_ok}
