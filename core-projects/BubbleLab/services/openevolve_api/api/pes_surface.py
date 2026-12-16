"""
PES workflow/evolution/checkpoint surface (docs/api/API.md).

Mounted at ``/api/pes-enhanced`` (alongside the upstream
``openevolve_pes_enhanced`` router)::

    POST /api/pes-enhanced/workflow/execute  - run a PES workflow
    GET  /api/pes-enhanced/workflow/{id}     - workflow status + real result
    POST /api/pes-enhanced/evolution/run     - run a PES evolution
    POST /api/pes-enhanced/checkpoint        - persist a state checkpoint
    GET  /api/pes-enhanced/checkpoint/{id}   - read a checkpoint

Wiring (honest, never simulated):

  * ``workflow/execute`` and ``evolution/run`` drive the REAL OpenEvolve
    engine through ``core.openevolve_bridge.run_openevolve_workflow`` in a
    background thread (same pattern as the workflows/gauntlets routers).
    The stored record transitions only on the real engine outcome.
  * When the bridge is not importable, both endpoints return HTTP 503 with
    the standardized error envelope (code BL-1006) naming the missing
    dependency — never fabricated plans, summaries, or scores.
  * Checkpoints are a real persistent store (SQLite ``settings`` table with
    an in-memory cache): whatever snapshot the caller supplies is what is
    returned, byte for byte.

A module-level ``_drive_engine`` seam wraps the bridge call so tests can
verify router behavior deterministically without running the engine.
"""

from __future__ import annotations

import os
import threading
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, Optional

import structlog
from fastapi import APIRouter, HTTPException, status
from pydantic import BaseModel, Field

logger = structlog.get_logger()
router = APIRouter()

try:
    from ..core.openevolve_bridge import run_openevolve_workflow

    BRIDGE_AVAILABLE = True
    _BRIDGE_IMPORT_ERROR: Optional[str] = None
except ImportError as _bridge_import_error:  # pragma: no cover - env dependent
    run_openevolve_workflow = None  # type: ignore[assignment]
    BRIDGE_AVAILABLE = False
    _BRIDGE_IMPORT_ERROR = str(_bridge_import_error)

try:  # pragma: no cover - import-style fallback
    from ..database import get_setting, set_setting
except ImportError:  # pragma: no cover
    from database import get_setting, set_setting  # type: ignore[no-redef]


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


# In-memory registries (process-local view; checkpoints also persist to DB).
_workflows: Dict[str, Dict[str, Any]] = {}
_evolution_runs: Dict[str, Dict[str, Any]] = {}
_checkpoints_cache: Dict[str, Dict[str, Any]] = {}


def _drive_engine(request: Dict[str, Any]) -> Dict[str, Any]:
    """Seam around the real engine call (monkeypatchable in tests)."""
    assert run_openevolve_workflow is not None
    return run_openevolve_workflow(request)


def _require_bridge() -> None:
    if not BRIDGE_AVAILABLE or run_openevolve_workflow is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=(
                "PES engine unavailable: "
                f"{_BRIDGE_IMPORT_ERROR or 'openevolve bridge not importable'}"
            ),
        )


def _background_drive(kind: str, record_id: str, request: Dict[str, Any]) -> None:
    """Run the real engine off-thread; record only the genuine outcome."""
    store = _workflows if kind == "workflow" else _evolution_runs
    try:
        result = _drive_engine(request)
        record = store.get(record_id)
        if record is not None:
            record["status"] = "completed"
            record["result"] = result
            record["updated_at"] = _now_iso()
            logger.info("pes_surface_completed", kind=kind, record_id=record_id)
    except Exception as exc:  # engine failure is a real outcome, not a crash
        record = store.get(record_id)
        if record is not None:
            record["status"] = "failed"
            record["error"] = str(exc)
            record["updated_at"] = _now_iso()
        logger.warning(
            "pes_surface_engine_failed", kind=kind, record_id=record_id, error=str(exc)
        )


class WorkflowExecuteRequest(BaseModel):
    query: str = Field(..., min_length=1)
    maxIterations: Optional[int] = Field(default=5, ge=1, le=100)
    enableCheckpointing: Optional[bool] = Field(default=True)
    timeout: Optional[int] = Field(default=300000, ge=1000)
    metadata: Dict[str, Any] = Field(default_factory=dict)


class EvolutionRunRequest(BaseModel):
    problem_statement: str = Field(..., min_length=1)
    config: Dict[str, Any] = Field(default_factory=dict)
    metadata: Dict[str, Any] = Field(default_factory=dict)


class CheckpointCreate(BaseModel):
    workflow_id: Optional[str] = None
    run_id: Optional[str] = None
    state: Dict[str, Any] = Field(default_factory=dict)
    label: Optional[str] = None


@router.post("/workflow/execute", status_code=status.HTTP_202_ACCEPTED)
async def workflow_execute(payload: WorkflowExecuteRequest) -> Dict[str, Any]:
    """Execute a PES workflow through the real OpenEvolve engine."""
    _require_bridge()
    workflow_id = f"peswf_{uuid.uuid4().hex[:12]}"
    now = _now_iso()
    _workflows[workflow_id] = {
        "workflowId": workflow_id,
        "status": "running",
        "query": payload.query,
        "maxIterations": payload.maxIterations,
        "enableCheckpointing": payload.enableCheckpointing,
        "metadata": payload.metadata,
        "result": None,
        "error": None,
        "created_at": now,
        "updated_at": now,
    }
    threading.Thread(
        target=_background_drive,
        args=(
            "workflow",
            workflow_id,
            {
                "problem_statement": payload.query,
                "context": payload.metadata,
                "system": "pes-workflow",
            },
        ),
        daemon=True,
    ).start()
    logger.info("pes_surface_workflow_started", workflow_id=workflow_id)
    return {"workflowId": workflow_id, "status": "running"}


@router.get("/workflow/{workflow_id}")
async def workflow_status(workflow_id: str) -> Dict[str, Any]:
    """Return a PES workflow record (real engine outcome when finished)."""
    record = _workflows.get(workflow_id)
    if record is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"PES workflow '{workflow_id}' not found",
        )
    return record


@router.post("/evolution/run", status_code=status.HTTP_202_ACCEPTED)
async def evolution_run(payload: EvolutionRunRequest) -> Dict[str, Any]:
    """Start a PES evolution through the real OpenEvolve engine."""
    _require_bridge()
    run_id = f"pesrun_{uuid.uuid4().hex[:12]}"
    now = _now_iso()
    _evolution_runs[run_id] = {
        "run_id": run_id,
        "status": "running",
        "problem_statement": payload.problem_statement,
        "config": payload.config,
        "metadata": payload.metadata,
        "result": None,
        "error": None,
        "created_at": now,
        "updated_at": now,
    }
    threading.Thread(
        target=_background_drive,
        args=(
            "evolution",
            run_id,
            {
                "problem_statement": payload.problem_statement,
                "context": payload.metadata,
                "system": "pes-evolution",
            },
        ),
        daemon=True,
    ).start()
    logger.info("pes_surface_evolution_started", run_id=run_id)
    return {"run_id": run_id, "status": "running"}


@router.post("/checkpoint", status_code=status.HTTP_201_CREATED)
async def checkpoint_create(payload: CheckpointCreate) -> Dict[str, Any]:
    """Persist a caller-supplied state checkpoint (real durable store)."""
    checkpoint_id = f"ckpt_{uuid.uuid4().hex[:12]}"
    record = {
        "id": checkpoint_id,
        "workflow_id": payload.workflow_id,
        "run_id": payload.run_id,
        "state": payload.state,
        "label": payload.label,
        "created_at": _now_iso(),
    }
    _checkpoints_cache[checkpoint_id] = record
    try:
        set_setting(f"pes_checkpoint:{checkpoint_id}", record)
    except Exception as exc:  # pragma: no cover - defensive
        logger.warning("pes_surface_checkpoint_persist_failed", error=str(exc))
    logger.info("pes_surface_checkpoint_created", checkpoint_id=checkpoint_id)
    return record


@router.get("/checkpoint/{checkpoint_id}")
async def checkpoint_get(checkpoint_id: str) -> Dict[str, Any]:
    """Read a persisted checkpoint byte-for-byte."""
    record = _checkpoints_cache.get(checkpoint_id)
    if record is None:
        try:
            stored = get_setting(f"pes_checkpoint:{checkpoint_id}")
        except Exception:  # pragma: no cover - defensive
            stored = None
        if isinstance(stored, dict) and stored:
            _checkpoints_cache[checkpoint_id] = stored
            record = stored
    if record is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Checkpoint '{checkpoint_id}' not found",
        )
    return record


def bridge_available() -> bool:
    """Test hook: whether the real engine backing is importable."""
    return bool(BRIDGE_AVAILABLE and run_openevolve_workflow is not None)
