"""Adapter delegating to glue/orchestration/rese_pipeline.py (single source of truth)."""
from __future__ import annotations
from typing import Any, Dict


REQUIRED_ENV = (
    "PIPELINE_TIMEOUT_MS", "PHASE_I_TIMEOUT_MS", "PHASE_II_TIMEOUT_MS",
    "PHASE_III_TIMEOUT_MS", "PHASE_IV_TIMEOUT_MS", "MAX_RETRIES",
    "RETRY_INITIAL_DELAY_MS", "RETRY_MAX_DELAY_MS",
)


def requirements() -> Dict[str, Any]:
    """Document the env config the glue pipeline mandates (explicit-config law)."""
    import os as _os
    missing = [k for k in REQUIRED_ENV if not _os.environ.get(k)]
    return {"required_env": list(REQUIRED_ENV), "missing": missing,
            "ready": not missing}


class RESEPipelineAdapter:
    def __init__(self, **kwargs: Any):
        req = requirements()
        if req["missing"]:
            raise RuntimeError(
                "rese_pipeline_unconfigured: missing env: " + ", ".join(req["missing"]))
        try:
            from glue.orchestration.rese_pipeline import RESEPipeline
        except ImportError:
            from glue.orchestration.rese_pipeline import RESEPipeline  # type: ignore
        self._pipeline = RESEPipeline(**kwargs) if kwargs else RESEPipeline()

    def execute(self, problem: str, **kwargs: Any) -> Dict[str, Any]:
        return self._pipeline.execute(problem, **kwargs)

    def get_stats(self) -> Dict[str, Any]:
        return self._pipeline.get_stats()
