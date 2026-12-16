"""
BubbleLabs integration endpoints (docs/integrations/BUBBLELABS_TECHNICAL_INTEGRATION_SPEC.md §1).

Mounted at ``/api``::

    POST /api/content-analyze   - deterministic content analysis
    POST /api/decompose         - problem decomposition (real engine or 503)

Both endpoints require Bearer auth (``Authorization: Bearer <key>`` or
``X-API-Key``) validated by the global auth service: unknown/expired/revoked
credentials yield 401, missing credentials yield 401. No anonymous access —
this matches the integration spec's service-to-service contract.

No simulated results: ``content-analyze`` performs real deterministic text
analysis (counts, keyword extraction, code-vs-text heuristics); ``decompose``
drives the REAL decomposition engine modules and returns HTTP 503 with a
structured error when they are unavailable.
"""

from __future__ import annotations

import re
from collections import Counter
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import structlog
from fastapi import APIRouter, Depends, HTTPException, Request, status
from pydantic import BaseModel, Field

try:  # pragma: no cover - import-style fallback
    from ..core.auth import require_credentials
except ImportError:  # pragma: no cover
    from core.auth import require_credentials  # type: ignore[no-redef]

logger = structlog.get_logger()
router = APIRouter()

_STOPWORDS = frozenset(
    "a an the and or but if then else for of to in on at with by from as is are "
    "was were be been it its this that these those we you he she they them his "
    "her our your their not no yes do does did will would can could should have "
    "has had may might must shall being over under between into through during "
    "each other more most such only own same so than too very just about also".split()
)

_CODE_HINTS = re.compile(
    r"(def |class |import |function\(|=>|#include|package |fn |SELECT |\{|\} ENG|;\n|\(\)|=>)",
)


class ContentAnalyzeRequest(BaseModel):
    content: str = Field(..., min_length=1, description="Content to analyze")
    analysisType: str = Field(default="text", description="text | code | document | protocol")
    language: Optional[str] = Field(default="en")
    analysisDepth: str = Field(default="deep", description="shallow | deep | comprehensive")


class DecomposeRequest(BaseModel):
    problem_statement: str = Field(..., min_length=1)
    title: Optional[str] = None
    strategy: Optional[str] = None
    domain: Optional[str] = None
    domain_hint: Optional[str] = None


async def require_bearer(request: Request) -> Dict[str, Any]:
    """Strict Bearer/API-key auth for BubbleLabs service endpoints."""
    ctx = require_credentials(request)
    return {"user_id": ctx.user_id, "tenant_id": ctx.tenant_id, "method": ctx.method}


def _analyze_content(content: str, analysis_type: str, language: str, depth: str) -> Dict[str, Any]:
    words = re.findall(r"[A-Za-z_][A-Za-z0-9_]*", content.lower())
    meaningful = [w for w in words if w not in _STOPWORDS and len(w) > 2]
    freq = Counter(meaningful)
    lines = content.splitlines()
    code_signals = len(_CODE_HINTS.findall(content))
    looks_like_code = code_signals >= 2 or (
        analysis_type == "code"
    )
    keywords = [
        {"term": term, "count": count}
        for term, count in freq.most_common(10 if depth == "shallow" else 25)
    ]
    return {
        "analysisType": analysis_type,
        "language": language or "en",
        "analysisDepth": depth,
        "content_type": "code" if looks_like_code else "text",
        "stats": {
            "characters": len(content),
            "words": len(words),
            "lines": len(lines),
            "unique_terms": len(freq),
            "code_signals": code_signals,
        },
        "keywords": keywords,
        "summary": (
            f"Analyzed {len(words)} words across {len(lines)} lines; "
            f"top term '{keywords[0]['term']}' ({keywords[0]['count']}x)."
            if keywords
            else "No significant terms found."
        ),
    }


@router.post("/content-analyze", status_code=status.HTTP_200_OK)
async def content_analyze(
    payload: ContentAnalyzeRequest, identity: Dict[str, Any] = Depends(require_bearer)
) -> Dict[str, Any]:
    """Deterministic content analysis (real computation, no LLM calls)."""
    analysis = _analyze_content(
        payload.content, payload.analysisType, payload.language or "en", payload.analysisDepth
    )
    logger.info(
        "bubble_content_analyzed",
        user_id=identity["user_id"],
        content_type=analysis["content_type"],
    )
    return {
        "success": True,
        "analysis": analysis,
        "analyzed_at": datetime.now(timezone.utc).isoformat(),
    }


def _decompose_with_engine(payload: DecomposeRequest) -> Dict[str, Any]:
    """Drive the real decomposition engine. Raises HTTPException(503) when absent."""
    try:
        from .decomposition import (  # noqa: PLC0415
            DecompositionEngine,
            ProblemAnalyzer,
            _ensure_decomposition_available,
            _json_safe,
        )
    except ImportError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Decomposition engine unavailable: {exc}",
        )
    try:
        _ensure_decomposition_available()
    except HTTPException:
        raise
    except Exception as exc:  # pragma: no cover - defensive
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Decomposition engine unavailable: {exc}",
        )
    analyzer = ProblemAnalyzer()
    engine = DecompositionEngine()
    problem = payload.problem_statement
    if hasattr(analyzer, "analyze_problem"):
        analysis = analyzer.analyze_problem(problem)
    elif hasattr(analyzer, "analyze"):
        analysis = analyzer.analyze(problem)
    else:  # pragma: no cover - engine API drift
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Decomposition engine API not supported by installed modules",
        )
    if hasattr(engine, "decompose"):
        plan = engine.decompose(problem, strategy=payload.strategy)
    elif hasattr(engine, "create_plan"):
        plan = engine.create_plan(problem, analysis)
    else:  # pragma: no cover - engine API drift
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Decomposition engine API not supported by installed modules",
        )
    return _json_safe({"analysis": analysis, "plan": plan})


@router.post("/decompose", status_code=status.HTTP_200_OK)
async def decompose(
    payload: DecomposeRequest, identity: Dict[str, Any] = Depends(require_bearer)
) -> Dict[str, Any]:
    """Problem decomposition via the real engine (honest 503 when unavailable)."""
    try:
        result = _decompose_with_engine(payload)
    except HTTPException:
        raise
    except Exception as exc:  # pragma: no cover - defensive
        logger.error("bubble_decompose_failed", error=str(exc))
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Decomposition failed: {exc}",
        )
    logger.info("bubble_decomposed", user_id=identity["user_id"])
    return {
        "success": True,
        "decomposition": result,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
