"""
Evolution API Routes for OpenEvolve

Self-contained FastAPI router implementing the BubbleLab SDK contract for
evolution runs:

  POST   /api/evolution/runs                -> start a run
  GET    /api/evolution/runs                -> list runs
  GET    /api/evolution/runs/{run_id}       -> get a run
  POST   /api/evolution/runs/{run_id}/stop  -> stop a run
  GET    /api/evolution/runs/{run_id}/designs     -> persisted designs
  POST   /api/evolution/runs/{run_id}/designs     -> record a design
  GET    /api/evolution/runs/{run_id}/result      -> persisted result
  POST   /api/evolution/designs/{design_id}/scores -> record a judge score
  GET    /api/evolution/designs/{design_id}/scores -> judge scores
  POST   /api/evolution/designs/{design_id}/screenshots -> record screenshot
  GET    /api/evolution/designs/{design_id}/screenshots -> screenshots

Run/design state persists in SQLite (docs/schema/evolution.md tables) as
well as the process-local registry. New runs drive the REAL OpenEvolve
engine through ``core.openevolve_bridge`` in a background thread; when the
bridge is unavailable the endpoint returns HTTP 503 (honest, never
simulated). A module-level ``_drive_engine`` seam wraps the bridge call so
tests can verify router behavior deterministically.
"""

import threading
import uuid
from datetime import datetime, timezone
from typing import Optional

import structlog
from fastapi import APIRouter, HTTPException, status

try:
    from ..core.openevolve_bridge import run_openevolve_workflow

    BRIDGE_AVAILABLE = True
    _BRIDGE_IMPORT_ERROR: Optional[str] = None
except ImportError as _bridge_import_error:  # pragma: no cover - env dependent
    run_openevolve_workflow = None  # type: ignore[assignment]
    BRIDGE_AVAILABLE = False
    _BRIDGE_IMPORT_ERROR = str(_bridge_import_error)

try:
    from ..database import (
        get_evolution_request,
        get_evolution_result,
        list_evolution_designs,
        list_evolution_requests,
        list_evolution_screenshots,
        list_judge_scores,
        save_evolution_design,
        save_evolution_request,
        save_evolution_result,
        save_evolution_screenshot,
        save_judge_score,
    )
except ImportError:  # pragma: no cover - absolute import fallback
    from database import (  # type: ignore[no-redef]
        get_evolution_request,
        get_evolution_result,
        list_evolution_designs,
        list_evolution_requests,
        list_evolution_screenshots,
        list_judge_scores,
        save_evolution_design,
        save_evolution_request,
        save_evolution_result,
        save_evolution_screenshot,
        save_judge_score,
    )

logger = structlog.get_logger()

router = APIRouter()

# In-memory run store keyed by run_id (process-local view of persisted rows).
_evolution_runs: dict[str, dict] = {}


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _drive_engine(request: dict) -> dict:
    """Seam around the real engine call (monkeypatchable in tests)."""
    assert run_openevolve_workflow is not None
    return run_openevolve_workflow(request)


def _require_bridge() -> None:
    if not BRIDGE_AVAILABLE or run_openevolve_workflow is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=(
                "Evolution engine unavailable: "
                f"{_BRIDGE_IMPORT_ERROR or 'openevolve bridge not importable'}"
            ),
        )


def _background_drive(run_id: str, request: dict) -> None:
    """Run the real engine off-thread; record only the genuine outcome."""
    try:
        result = _drive_engine(request)
        run = _evolution_runs.get(run_id)
        if run is not None and run.get("status") == "running":
            run["status"] = "completed"
            run["updated_at"] = _now_iso()
            run["result"] = result if isinstance(result, dict) else {"output": result}
            try:
                save_evolution_result(run_id, {"request_id": run_id, "summary": run["result"]})
                save_evolution_request(
                    run_id,
                    {
                        "user_id": run.get("user_id", "anonymous"),
                        "content": run.get("problem_statement", ""),
                        "mode": run.get("config", {}).get("mode", "standard"),
                        "parameters": run.get("config", {}),
                        "constraints": run.get("config", {}).get("constraints", []),
                        "created_at": run.get("created_at"),
                    },
                )
            except Exception:  # pragma: no cover - persistence is best-effort
                pass
            logger.info("evolution_run_completed", run_id=run_id)
    except Exception as exc:
        run = _evolution_runs.get(run_id)
        if run is not None and run.get("status") == "running":
            run["status"] = "failed"
            run["updated_at"] = _now_iso()
            run["error"] = str(exc)
        logger.warning("evolution_run_engine_failed", run_id=run_id, error=str(exc))


def _get_run_or_404(run_id: str) -> dict:
    run = _evolution_runs.get(run_id)
    if run is None:
        # Fall back to persisted state so restarts keep history readable.
        try:
            persisted = get_evolution_request(run_id)
        except Exception:  # pragma: no cover - defensive
            persisted = None
        if persisted is not None:
            result = None
            try:
                result = get_evolution_result(run_id)
            except Exception:  # pragma: no cover - defensive
                pass
            return {
                "run_id": run_id,
                "status": (result or {}).get("summary", {}).get("status", "unknown")
                if result
                else "unknown",
                "problem_statement": persisted.get("content", ""),
                "config": persisted.get("parameters", {}),
                "created_at": persisted.get("created_at"),
                "updated_at": persisted.get("updated_at"),
                "result": (result or {}).get("summary"),
                "persisted": True,
            }
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Evolution run '{run_id}' not found",
        )
    return run


@router.post("/runs", status_code=status.HTTP_202_ACCEPTED)
async def create_evolution_run(payload: dict) -> dict:
    """Start an evolution run on the real engine (honest 503 when unavailable)."""
    problem_statement = payload.get("problem_statement")
    if not problem_statement:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="'problem_statement' is required",
        )
    _require_bridge()

    run_id = f"evo_{uuid.uuid4().hex[:12]}"
    now = _now_iso()
    config = payload.get("config", {}) or {}
    run = {
        "run_id": run_id,
        "status": "running",
        "problem_statement": problem_statement,
        "config": config,
        "user_id": payload.get("user_id", "anonymous"),
        "created_at": now,
        "updated_at": now,
        "result": None,
    }
    _evolution_runs[run_id] = run
    try:
        save_evolution_request(
            run_id,
            {
                "user_id": run["user_id"],
                "content": problem_statement,
                "mode": config.get("mode", "standard"),
                "parameters": config,
                "constraints": config.get("constraints", []),
                "created_at": now,
            },
        )
    except Exception:  # pragma: no cover - persistence is best-effort
        pass

    threading.Thread(
        target=_background_drive,
        args=(run_id, {"problem_statement": problem_statement, "context": config}),
        daemon=True,
    ).start()

    logger.info("evolution_run_started", run_id=run_id)
    return {"run_id": run_id, "status": "running"}


@router.get("/runs")
async def list_evolution_runs(
    status_filter: Optional[str] = None,
) -> dict:
    """List runs (in-memory first, then persisted history)."""
    runs = list(_evolution_runs.values())
    if status_filter:
        runs = [r for r in runs if r.get("status") == status_filter]
    try:
        for persisted in list_evolution_requests():
            if persisted["id"] not in _evolution_runs:
                runs.append(
                    {
                        "run_id": persisted["id"],
                        "status": "unknown",
                        "problem_statement": persisted.get("content", ""),
                        "config": persisted.get("parameters", {}),
                        "created_at": persisted.get("created_at"),
                        "updated_at": persisted.get("updated_at"),
                        "persisted": True,
                    }
                )
    except Exception:  # pragma: no cover - defensive
        pass
    return {"runs": runs, "total": len(runs)}


@router.get("/runs/{run_id}")
async def get_evolution_run(run_id: str) -> dict:
    """Get a single evolution run."""
    return _get_run_or_404(run_id)


@router.post("/runs/{run_id}/stop")
async def stop_evolution_run(run_id: str) -> dict:
    """Stop an evolution run."""
    run = _get_run_or_404(run_id)
    if run.get("persisted"):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Run '{run_id}' is not running (persisted history record)",
        )
    if run.get("status") not in ("running", "pending"):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Run '{run_id}' is not running (status={run.get('status')})",
        )
    run["status"] = "stopped"
    run["updated_at"] = _now_iso()
    try:
        save_evolution_result(run_id, {"request_id": run_id, "summary": {"status": "stopped"}})
    except Exception:  # pragma: no cover - persistence is best-effort
        pass
    logger.info("evolution_run_stopped", run_id=run_id)
    return {"run_id": run_id, "status": "stopped"}


@router.get("/runs/{run_id}/designs")
async def get_run_designs(run_id: str) -> dict:
    """List persisted designs for a run."""
    _get_run_or_404(run_id)
    try:
        designs = list_evolution_designs(run_id)
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Design store unavailable: {exc}",
        )
    return {"designs": designs, "total": len(designs)}


@router.post("/runs/{run_id}/designs", status_code=status.HTTP_201_CREATED)
async def record_design(run_id: str, payload: dict) -> dict:
    """Record a design against a run (persists immediately)."""
    _get_run_or_404(run_id)
    design_id = payload.get("id") or f"des_{uuid.uuid4().hex[:12]}"
    try:
        save_evolution_design(
            design_id,
            {
                "request_id": run_id,
                "generation": int(payload.get("generation", 0)),
                "html": payload.get("html", ""),
                "css": payload.get("css", ""),
                "metadata": payload.get("metadata", {}),
            },
        )
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Design store unavailable: {exc}",
        )
    return {"id": design_id, "request_id": run_id}


@router.get("/runs/{run_id}/result")
async def get_run_result(run_id: str) -> dict:
    """Return the persisted result for a run."""
    run = _get_run_or_404(run_id)
    if run.get("result") is not None:
        return {"run_id": run_id, "result": run["result"]}
    try:
        stored = get_evolution_result(run_id)
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Result store unavailable: {exc}",
        )
    if stored is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No result recorded for run '{run_id}'",
        )
    return {"run_id": run_id, "result": stored.get("summary")}


@router.post("/designs/{design_id}/scores", status_code=status.HTTP_201_CREATED)
async def record_judge_score(design_id: str, payload: dict) -> dict:
    """Record a judge score for a design (persists immediately)."""
    score_id = payload.get("id") or f"js_{uuid.uuid4().hex[:12]}"
    try:
        save_judge_score(
            score_id,
            {
                "design_id": design_id,
                "agent": payload.get("agent", "judge"),
                "score": float(payload.get("score", 0.0)),
                "reasoning": payload.get("reasoning", ""),
                "highlights": payload.get("highlights", []),
                "issues": payload.get("issues", []),
                "recommendations": payload.get("recommendations", []),
            },
        )
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Score store unavailable: {exc}",
        )
    return {"id": score_id, "design_id": design_id}


@router.get("/designs/{design_id}/scores")
async def get_judge_scores(design_id: str) -> dict:
    """List judge scores for a design."""
    try:
        scores = list_judge_scores(design_id)
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Score store unavailable: {exc}",
        )
    return {"scores": scores, "total": len(scores)}


@router.post("/designs/{design_id}/screenshots", status_code=status.HTTP_201_CREATED)
async def record_screenshot(design_id: str, payload: dict) -> dict:
    """Record screenshot metadata for a design (persists immediately)."""
    screenshot_id = payload.get("id") or f"shot_{uuid.uuid4().hex[:12]}"
    try:
        save_evolution_screenshot(
            screenshot_id,
            {
                "design_id": design_id,
                "asset_id": payload.get("asset_id"),
                "kind": payload.get("kind", "full"),
                "width": payload.get("width"),
                "height": payload.get("height"),
            },
        )
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Screenshot store unavailable: {exc}",
        )
    return {"id": screenshot_id, "design_id": design_id}


@router.get("/designs/{design_id}/screenshots")
async def get_screenshots(design_id: str) -> dict:
    """List screenshot metadata for a design."""
    try:
        shots = list_evolution_screenshots(design_id)
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Screenshot store unavailable: {exc}",
        )
    return {"screenshots": shots, "total": len(shots)}
