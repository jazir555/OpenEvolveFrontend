"""Sovereign Decomposition Strategy module.

Heuristic decomposition strategy with optional sovereign LLM-first
(Deep Mode) hooks. When ``use_llm=True`` (or ``deep_mode=True``) and an
OpenEvolve client is available, analysis / decomposition / gauntlet-hook
proposals are requested from the LLM; otherwise the deterministic heuristic
path is used. No fake results: LLM unavailability surfaces as
``llm_available=False`` with heuristic output.
"""
from __future__ import annotations

import logging
import re
from typing import Any, Dict, List, Optional, Union

logger = logging.getLogger(__name__)


class SovereignDecompositionStrategy:
    """Decompose a problem into sequential sub-problems."""

    def __init__(
        self,
        max_sub_problems: int = 8,
        use_llm: bool = False,
        deep_mode: bool = False,
        openevolve_client: Optional[Any] = None,
    ):
        self.max_sub_problems = max_sub_problems
        self.use_llm = bool(use_llm or deep_mode)
        self.deep_mode = bool(deep_mode)
        self.openevolve_client = openevolve_client
        if self.use_llm and self.openevolve_client is None:
            try:  # lazy optional client; heuristic fallback when absent
                from openevolve_client import OpenEvolveClient  # type: ignore

                self.openevolve_client = OpenEvolveClient()
            except Exception:
                self.openevolve_client = None

    # -- public API -----------------------------------------------------
    def decompose(
        self,
        problem: Union[str, Dict[str, Any], None] = None,
        *,
        description: str = "",
        use_llm: Optional[bool] = None,
        deep_mode: Optional[bool] = None,
    ) -> Dict[str, Any]:
        if isinstance(problem, dict):
            text = str(problem.get("description") or problem.get("problem_statement") or description or "")
        elif problem is not None:
            text = str(problem)
        else:
            text = description
        text = text.strip()
        want_llm = self.use_llm if use_llm is None else bool(use_llm)
        want_llm = want_llm or (self.deep_mode if deep_mode is None else bool(deep_mode))
        llm_used = False
        analyzer: Dict[str, Any] = {}
        if want_llm and text:
            analyzer = self.analyze_with_llm(text)
            llm_used = bool(analyzer.get("llm_available"))
            if llm_used and analyzer.get("sub_problems"):
                subs = analyzer["sub_problems"][: self.max_sub_problems]
                norm = [
                    {
                        "id": s.get("id", f"sub_1.{i + 1}"),
                        "description": s.get("description", ""),
                        "dependencies": s.get("dependencies", []),
                    }
                    for i, s in enumerate(subs)
                ]
                try:
                    from integrations.guardrails.sovereign_remediation import guard_decomposition as _gd
                    _g = _gd(norm)
                    norm = _g.get("sub_problems", norm)
                    _ginfo: Dict[str, Any] = {"guarded": _g.get("guarded", False),
                                              "blocked": _g.get("blocked", 0)}
                except Exception as exc:
                    _ginfo = {"guarded": False, "reason": str(exc)[:200]}
                return {
                    "problem": text,
                    "strategy": "sovereign_llm_deep" if (self.deep_mode or deep_mode) else "sovereign_llm",
                    "sub_problems": norm,
                    "analyzer": analyzer,
                    "llm_available": True,
                    "gauntlet_hooks": self.gauntlet_hooks(text, subs=norm),
                    "guardrails": _ginfo,
                }
        parts = self._split(text) if text else []
        sub_problems: List[Dict[str, Any]] = []
        for i, part in enumerate(parts[: self.max_sub_problems]):
            sub_problems.append({
                "id": f"sub_1.{i + 1}",
                "description": part,
                "dependencies": [f"sub_1.{i}"] if i > 0 else [],
            })
        if not sub_problems and text:
            sub_problems = [{"id": "sub_1.1", "description": text, "dependencies": []}]
        guarded: Dict[str, Any] = {"guarded": False, "reason": "guardrails disabled"}
        try:
            from integrations.guardrails.sovereign_remediation import guard_decomposition
            guarded = guard_decomposition(sub_problems)
            sub_problems = guarded.get("sub_problems", sub_problems)
        except Exception as exc:  # defensive: guardrails never break decomposition
            guarded = {"guarded": False, "reason": str(exc)[:200]}
        return {
            "problem": text,
            "strategy": "sovereign_heuristic",
            "sub_problems": sub_problems,
            "llm_available": llm_used,
            "llm_requested": want_llm,
            "guardrails": {"guarded": guarded.get("guarded", False),
                           "blocked": guarded.get("blocked", 0),
                           "reason": guarded.get("reason", "")},
        }

    def analyze_with_llm(self, text: str) -> Dict[str, Any]:
        """LLM-backed problem analysis; honest unavailable marker when no client."""
        if self.openevolve_client is None:
            return {"llm_available": False, "reason": "no_openevolve_client", "text": text[:500]}
        try:
            result = self.openevolve_client.evolve(
                content=f"Analyze and decompose into ordered sub-problems (max {self.max_sub_problems}). "
                f"Reply with numbered list, one sub-problem per line.\n\n{text[:4000]}",
                evolution_mode="standard",
                content_type="analysis",
                max_iterations=1,
                temperature=0.3,
                max_tokens=800,
            )
            body = getattr(result, "best_code", "") or ""
            if getattr(result, "success", False) and body:
                lines = [ln.strip("0123456789. )-\t") for ln in body.strip().splitlines() if ln.strip()]
                subs = [
                    {"id": f"sub_1.{i + 1}", "description": ln, "dependencies": [f"sub_1.{i}"] if i else []}
                    for i, ln in enumerate(lines[: self.max_sub_problems]) if ln
                ]
                return {"llm_available": True, "sub_problems": subs, "raw": body[:2000]}
            return {"llm_available": False, "reason": "llm_empty_result"}
        except Exception as exc:  # heuristic fallback, never fake
            logger.warning("Sovereign LLM analysis failed, heuristic fallback: %s", exc)
            return {"llm_available": False, "reason": str(exc)[:200]}

    def decompose_with_llm(self, text: str) -> Dict[str, Any]:
        """Explicit LLM decomposer entry point (falls back to heuristic dict)."""
        out = self.decompose(text, use_llm=True)
        return out

    def gauntlet_hooks(self, text: str, subs: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
        """Propose gauntlet validation hooks for sub-problems via LLM when available."""
        subs = subs or []
        if self.openevolve_client is None:
            return {"llm_available": False, "hooks": [
                {"sub_problem_id": s.get("id"), "checks": ["heuristic_self_review"]}
                for s in subs
            ]}
        try:
            result = self.openevolve_client.evolve(
                content="Propose one validation check per sub-problem id. Reply 'id: check' per line.\n"
                + "\n".join(f"{s.get('id')}: {s.get('description','')[:160]}" for s in subs),
                evolution_mode="standard", content_type="analysis",
                max_iterations=1, temperature=0.2, max_tokens=400,
            )
            body = getattr(result, "best_code", "") or ""
            hooks = []
            for line in body.splitlines():
                if ":" in line:
                    sid, check = line.split(":", 1)
                    hooks.append({"sub_problem_id": sid.strip(), "checks": [check.strip()]})
            return {"llm_available": True, "hooks": hooks or [
                {"sub_problem_id": s.get("id"), "checks": ["llm_empty_fallback_review"]} for s in subs]}
        except Exception as exc:
            return {"llm_available": False, "reason": str(exc)[:200], "hooks": [
                {"sub_problem_id": s.get("id"), "checks": ["heuristic_self_review"]} for s in subs]}

    @staticmethod
    def _split(text: str) -> List[str]:
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
        parts: List[str] = []
        for sentence in sentences:
            for chunk in re.split(r"\s+and then\s+|;\s+then\s+", sentence):
                chunk = chunk.strip()
                if chunk:
                    parts.append(chunk)
        return parts
