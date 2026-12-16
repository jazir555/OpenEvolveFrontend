"""
Flat-layout shim for ``collaboration_manager``.

The canonical implementation lives in ``engines/orchestration/collaboration_manager.py``
but the flat ``engines/other`` scripts import it as a top-level module
(e.g. ``ui_components.render_manual_review_panel``). Without this shim that
import fails headless. Re-export the canonical singleton when importable;
otherwise provide a minimal in-memory fallback implementing the API surface
the UI uses (sessions + audit events).
"""
from __future__ import annotations

import os
import sys
import threading
import uuid
from datetime import datetime
from typing import Any, Dict, List, Optional

try:
    _orch = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "orchestration")
    if os.path.isdir(_orch) and _orch not in sys.path:
        sys.path.insert(0, _orch)
    from collaboration_manager import CollaborationManager, collaboration_manager  # noqa: F401
except Exception:  # pragma: no cover - fallback path
    class CollaborationManager:  # type: ignore[no-redef]
        """Minimal in-memory collaboration sessions/audit (headless fallback)."""

        def __init__(self):
            self._lock = threading.Lock()
            self._sessions: Dict[str, Dict[str, Any]] = {}
            self._audit: Dict[str, List[Dict[str, Any]]] = {}

        def initialize_collaborative_session(self, user_id: str, doc_id: str) -> Dict[str, Any]:
            session_id = f"session_{uuid.uuid4().hex[:12]}"
            with self._lock:
                self._sessions[session_id] = {
                    "session_id": session_id, "user_id": user_id, "doc_id": doc_id,
                    "created_at": datetime.now().isoformat(), "participants": [user_id],
                }
                self._audit.setdefault(session_id, [])
            return {"session_id": session_id}

        def join_collaborative_session(self, session_id: str, user_id: str) -> Dict[str, Any]:
            with self._lock:
                sess = self._sessions.get(session_id)
                if sess is None:
                    return {"success": False, "error": "session not found"}
                if user_id not in sess["participants"]:
                    sess["participants"].append(user_id)
            return {"success": True, "session_id": session_id}

        def get_session_state(self, session_id: str) -> Optional[Dict[str, Any]]:
            with self._lock:
                sess = self._sessions.get(session_id)
                return dict(sess) if sess else None

        def record_audit_event(self, session_id: str, event_type: str, details: Optional[Dict[str, Any]] = None) -> None:
            with self._lock:
                self._audit.setdefault(session_id, []).append({
                    "event_type": event_type,
                    "details": details or {},
                    "timestamp": datetime.now().isoformat(),
                })

        def get_audit_log(self, session_id: str) -> List[Dict[str, Any]]:
            with self._lock:
                return list(self._audit.get(session_id, []))

    collaboration_manager = CollaborationManager()  # type: ignore[no-redef]

__all__ = ["CollaborationManager", "collaboration_manager"]
