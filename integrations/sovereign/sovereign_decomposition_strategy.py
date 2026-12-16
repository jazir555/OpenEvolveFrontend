"""Sovereign Decomposition Strategy module.

Heuristic decomposition strategy: splits a problem statement into ordered
sub-problems on sentence boundaries and explicit conjunctions. This is the
offline/deterministic strategy; the full engines/decomposition strategies
(SEMANTIC/ROMA/HYBRID) handle LLM-driven decomposition.
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Union


class SovereignDecompositionStrategy:
    """Decompose a problem into sequential sub-problems."""

    def __init__(self, max_sub_problems: int = 8):
        self.max_sub_problems = max_sub_problems

    def decompose(
        self,
        problem: Union[str, Dict[str, Any], None] = None,
        *,
        description: str = "",
    ) -> Dict[str, Any]:
        if isinstance(problem, dict):
            text = str(problem.get("description") or problem.get("problem_statement") or description or "")
        elif problem is not None:
            text = str(problem)
        else:
            text = description
        text = text.strip()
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
        return {
            "problem": text,
            "strategy": "sovereign_heuristic",
            "sub_problems": sub_problems,
        }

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
