"""
ACE Stage 6 Integration Module (GAP-H: was an echo stub).

Stage 6 (Knowledge Extraction & Learning) integration for the ACE framework:
extracts learnable patterns from a completed workflow run via
``ACEWorkflowKnowledgeExtractor`` and persists them as knowledge artifacts.

Author: OpenEvolve Team
Date: 2026-02-06 (rewired 2026-12-13)
"""
from __future__ import annotations

import logging
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)


class ACEStage6Integration:
    """ACE Stage 6: workflow -> learned-pattern knowledge artifacts."""

    def __init__(self, extractor: Any = None):
        self.extractor = extractor
        self.extractor_source = "injected" if extractor is not None else None
        if self.extractor is None:
            # Preferred: Layer-2 WorkflowKnowledgeExtractor (real Stage 0/3/5 logic).
            try:
                from knowledge_engine.layer2.workflow_knowledge_extractor import (
                    WorkflowKnowledgeExtractor,
                )
                self.extractor = WorkflowKnowledgeExtractor()
                self.extractor_source = "knowledge_engine.layer2"
            except Exception as exc:
                logger.debug("ACE Stage6: layer2 extractor unavailable (%s)", exc)
        if self.extractor is None:
            try:
                from ace_workflow_knowledge_extractor import ACEWorkflowKnowledgeExtractor
                self.extractor = ACEWorkflowKnowledgeExtractor()
                self.extractor_source = "ace_workflow_knowledge_extractor"
            except Exception as exc:  # pragma: no cover - missing module fallback
                logger.warning("ACE Stage6: extractor unavailable (%s)", exc)
                self.extractor = None

    def process(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """Extract + store Stage-6 knowledge for one workflow-run dict."""
        if self.extractor is None:
            return {"result": "unavailable", "data": input_data}
        try:
            extracted = self.extractor.extract(input_data)
        except Exception as exc:
            logger.warning("ACE Stage6 extraction failed: %s", exc)
            return {"result": "error", "error": str(exc), "data": input_data}
        return {
            "result": "processed",
            "artifact_id": extracted.get("artifact_id"),
            "stored_artifacts": extracted.get("stored_artifacts"),
            "knowledge": extracted.get("knowledge"),
            "data": input_data,
        }

    def process_workflow_state(self, workflow_state: Any) -> Dict[str, Any]:
        """Adapt a WorkflowState (or compatible object) to a run dict and process it."""
        final = getattr(workflow_state, "final_solution", None)
        final_text = getattr(final, "content", "") or (str(final) if final else "")
        params = getattr(workflow_state, "openevolve_parameters", None) or {}
        run = {
            "problem_statement": getattr(workflow_state, "problem_statement", ""),
            "final_solution": final_text,
            "domain": params.get("domain_hint", "general") if isinstance(params, dict) else "general",
            "workflow_id": getattr(workflow_state, "workflow_id", ""),
        }
        return self.process(run)
