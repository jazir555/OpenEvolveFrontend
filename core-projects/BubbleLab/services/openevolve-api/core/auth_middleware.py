"""
Global authentication enforcement (docs/api/AUTHENTICATION.md).

A single ASGI middleware protects every API router (workflows, teams,
gauntlets, decomposition, evolution, adversarial, knowledge, ragbits,
sovereign, crewai, rese, bubblelabs) instead of editing a dozen routers:

  * Credentials presented -> ALWAYS validated (401 AUTH-106/107/108/102/103
    on unknown/expired/revoked keys or bad JWTs).
  * No credentials + enforcement on (OPENEVOLVE_AUTH_ENABLED=true) -> 401
    AUTH-101 on protected paths.
  * No credentials + enforcement off (default) -> anonymous, request passes
    through with ``request.state.auth_*`` populated for downstream use and
    audit logging.

Public paths (health, docs, metrics, gateway health, SSE stream) never
require credentials. The middleware fails open on internal errors so auth
can never crash legitimate traffic.
"""

from __future__ import annotations

import json as _json
import time as _time

from starlette.types import ASGIApp, Message, Receive, Scope, Send

try:  # pragma: no cover - import-style fallback
    from .auth import authenticate_request, enforcement_enabled
    from .errors import error_envelope
except ImportError:  # pragma: no cover
    from core.auth import authenticate_request, enforcement_enabled  # type: ignore[no-redef]
    from core.errors import error_envelope  # type: ignore[no-redef]


_PUBLIC_PREFIXES = (
    "/health",
    "/docs",
    "/redoc",
    "/openapi.json",
    "/metrics",
    "/gateway/health",
    "/gateway/stats",
    "/stream/",
    "/favicon.ico",
)

_PROTECTED_PREFIXES = (
    "/api/",
    "/pipeline/",
    "/admin/",
    "/ws/",
    "/bubblelabs/",
    "/sovereign/",
    "/openevolve/",
)


def is_protected(path: str) -> bool:
    if path in ("/", "/health", "/metrics", "/docs", "/redoc", "/openapi.json"):
        return False
    for public in _PUBLIC_PREFIXES:
        if path == public or path.startswith(public + "/"):
            return False
    for prefix in _PROTECTED_PREFIXES:
        if path.startswith(prefix):
            return True
    return False


class AuthMiddleware:
    """ASGI middleware enforcing authentication on protected paths."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return

        path: str = scope.get("path", "")
        if not is_protected(path):
            await self.app(scope, receive, send)
            return

        try:
            from starlette.requests import Request as _Request

            ctx = authenticate_request(_Request(scope, receive=receive))
        except Exception:  # pragma: no cover - fail open
            await self.app(scope, receive, send)
            return

        # Stash identity for downstream handlers and audit logging.
        try:
            state = scope.setdefault("state", {})
            if isinstance(state, dict):
                state["auth_user"] = ctx.user_id
                state["auth_tenant"] = ctx.tenant_id
                state["auth_method"] = ctx.method
                state["auth_authenticated"] = ctx.authenticated
        except Exception:  # pragma: no cover - defensive
            pass

        if ctx.authenticated:
            await self.app(scope, receive, send)
            return

        # Credentials were presented but invalid -> always 401 (real path).
        # Missing credentials -> 401 only when enforcement is enabled.
        presented_invalid = ctx.method in ("api_key", "db_key", "jwt", "oauth", "contract")
        if not presented_invalid and not enforcement_enabled():
            await self.app(scope, receive, send)
            return

        status = ctx.status_code or 401
        correlation_id = str(scope.get("correlation_id", "") or "")
        body = _json.dumps(
            error_envelope(status, ctx.error or "Unauthorized", "", correlation_id)
        ).encode()
        await send(
            {
                "type": "http.response.start",
                "status": status,
                "headers": [(b"content-type", b"application/json")],
            }
        )
        await send({"type": "http.response.body", "body": body})
