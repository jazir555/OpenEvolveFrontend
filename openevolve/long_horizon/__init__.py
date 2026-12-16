"""OpenEvolve Long Horizon module.

Re-exports the long-horizon agentic framework from
``core-projects/openevolve/long_horizon`` (package import, no ``sys.path``
mutation). Heavy backends (``pymongo``/``neo4j``) are optional: if they cannot
be imported, defensive placeholders are exposed so ``import`` succeeds and
database-backed tests skip gracefully instead of failing at collection.
"""
from __future__ import annotations

from pathlib import Path
from pkgutil import extend_path

__path__ = extend_path(__path__, __name__)

_core_dir = (
    Path(__file__).resolve().parents[2]
    / "core-projects"
    / "openevolve"
    / "long_horizon"
)
if _core_dir.is_dir() and str(_core_dir) not in __path__:
    __path__.append(str(_core_dir))

try:
    from .state_manager import StateManager
    from .workflow_orchestrator import WorkflowOrchestrator
    from .temporal_context import TemporalContextManager
    from .learning_engine import LearningEngine
    from .checkpoint_replay import (
        CheckpointManager,
        ReplayEngine,
        CheckpointValidator,
    )

    def create_framework(config: dict | None = None) -> dict:
        from .state_manager import StateManager as _SM
        from .workflow_orchestrator import WorkflowOrchestrator as _WO
        from .temporal_context import TemporalContextManager as _TC
        from .learning_engine import LearningEngine as _LE
        from .checkpoint_replay import (
            CheckpointManager as _CM,
            ReplayEngine as _RE,
        )

        state_manager = _SM(config=config)
        workflow_orchestrator = _WO(
            state_manager=state_manager, config=config
        )
        temporal_context = _TC(config=config)
        learning_engine = _LE(config=config)
        checkpoint_manager = _CM(
            state_manager=state_manager, config=config
        )
        replay_engine = _RE(state_manager=state_manager, config=config)
        return {
            "state_manager": state_manager,
            "workflow_orchestrator": workflow_orchestrator,
            "temporal_context": temporal_context,
            "learning_engine": learning_engine,
            "checkpoint_manager": checkpoint_manager,
            "replay_engine": replay_engine,
        }

    __all__ = [
        "StateManager",
        "WorkflowOrchestrator",
        "TemporalContextManager",
        "LearningEngine",
        "CheckpointManager",
        "ReplayEngine",
        "CheckpointValidator",
        "create_framework",
    ]
except Exception:  # pragma: no cover - missing optional backends
    from typing import Any

    class _UnavailableBackend:
        """Placeholder when optional backends (pymongo/neo4j) are missing."""

        _backend_error = "long_horizon backend unavailable (pymongo/neo4j missing)"

        def __init__(self, *args: Any, **kwargs: Any):
            raise RuntimeError(self._backend_error)

    class StateManager(_UnavailableBackend):
        """State persistence (placeholder without pymongo)."""

    class WorkflowOrchestrator(_UnavailableBackend):
        """Workflow orchestration (placeholder)."""

    class TemporalContextManager(_UnavailableBackend):
        """Temporal context (placeholder)."""

    class LearningEngine(_UnavailableBackend):
        """Learning engine (placeholder)."""

    class CheckpointManager(_UnavailableBackend):
        """Checkpoint manager (placeholder)."""

    class ReplayEngine(_UnavailableBackend):
        """Replay engine (placeholder)."""

    class CheckpointValidator(_UnavailableBackend):
        """Checkpoint validator (placeholder)."""

    def create_framework(config: dict | None = None) -> dict:
        raise RuntimeError(
            "long_horizon backend unavailable (pymongo/neo4j missing)"
        )

    __all__ = [
        "StateManager",
        "WorkflowOrchestrator",
        "TemporalContextManager",
        "LearningEngine",
        "CheckpointManager",
        "ReplayEngine",
        "CheckpointValidator",
        "create_framework",
    ]

try:
    del _core_dir
except Exception:
    pass
