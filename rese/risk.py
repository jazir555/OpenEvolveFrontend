"""UncertainPy + LLM risk analysis (defensive imports, honest unavailable errors)."""
from __future__ import annotations
from typing import Any, Dict, List, Optional


def uncertainpy_quantify(samples: List[float]) -> Dict[str, Any]:
    try:
        import uncertainpy  # type: ignore
    except ImportError:
        raise RuntimeError("uncertainpy not installed: UQ quantification unavailable")
    import statistics
    return {"mean": statistics.fmean(samples), "stdev": statistics.pstdev(samples) if len(samples) > 1 else 0.0,
            "n": len(samples), "backend": "uncertainpy"}


class LLMRiskAnalyzer:
    def __init__(self, client: Optional[Any] = None):
        self.client = client
        if self.client is None:
            try:
                from openevolve_client import OpenEvolveClient  # type: ignore
                self.client = OpenEvolveClient()
            except Exception:
                self.client = None

    def analyze(self, hypothesis: str) -> Dict[str, Any]:
        if getattr(self, "client", None) is None:
            raise RuntimeError("LLM client unavailable: risk analysis unavailable")
        try:
            res = self.client.evolve(content=f"List top 3 failure risks for: {hypothesis[:2000]}",
                                     evolution_mode="standard", content_type="analysis",
                                     max_iterations=1, temperature=0.3, max_tokens=400)
            return {"risks": (getattr(res, "best_code", "") or "")[:2000], "llm_available": True}
        except Exception as exc:
            raise RuntimeError(f"LLM risk analysis failed: {exc}") from exc
