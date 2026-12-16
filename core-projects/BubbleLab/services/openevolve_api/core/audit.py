"""
Persistent audit logging (docs/security/SECURITY_GAP_ANALYSIS.md §1).

An ASGI middleware records every API request — auth decision plus mutations
(POST/PUT/PATCH/DELETE always; GET/others when they fail auth or error) —
into the ``audit_logs`` SQLite table. Logging is best-effort and never
breaks request handling.
"""

from __future__ import annotations

from starlette.types import ASGIApp, Message, Receive, Scope, Send

try:  # pragma: no cover - import-style fallback
    from .auth import authenticate_request
except ImportError:  # pragma: no cover
    from core.auth import authenticate_request  # type: ignore[no-redef]

try:  # pragma: no cover - import-style fallback
    from ..database import log_audit
except ImportError:  # pragma: no cover
    from database import log_audit  # type: ignore[no-redef]


class AuditMiddleware:
    """ASGI middleware persisting auth decisions and mutations."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return

        method: str = scope.get("method", "")
        path: str = scope.get("path", "")
        audited = (
            path.startswith("/api/")
            or path.startswith("/pipeline/")
            or path.startswith("/admin/")
            or path.startswith("/bubblelabs/")
            or path.startswith("/sovereign/")
            or path.startswith("/openevolve/")
        )
        if not audited:
            await self.app(scope, receive, send)
            return

        try:
            from starlette.requests import Request as _Request

            ctx = authenticate_request(_Request(scope, receive=receive))
            user_id = ctx.user_id
            tenant_id = ctx.tenant_id
            auth_result = (
                f"{ctx.method}:{'ok' if ctx.authenticated else 'denied'}"
            )
            if not ctx.authenticated:
                auth_result += f":{ctx.error or 'unauthorized'}"
        except Exception:  # pragma: no cover - defensive
            user_id, tenant_id, auth_result = "anonymous", "default", "error"

        correlation_id = str(scope.get("correlation_id", "") or "")
        if not correlation_id:
            try:
                correlation_id = dict(scope.get("headers", [])).get(
                    b"x-correlation-id", b""
                ).decode("latin1")
            except Exception:  # pragma: no cover - defensive
                correlation_id = ""

        status_code = 500

        async def send_wrapper(message: Message) -> None:
            nonlocal status_code
            if message.get("type") == "http.response.start":
                status_code = message.get("status", status_code)
            await send(message)

        try:
            await self.app(scope, receive, send_wrapper)
        finally:
            try:
                is_mutation = method in ("POST", "PUT", "PATCH", "DELETE")
                if is_mutation or status_code >= 400:
                    log_audit(
                        method=method,
                        path=path,
                        status=status_code,
                        user_id=user_id,
                        tenant_id=tenant_id,
                        auth_result=auth_result,
                        correlation_id=correlation_id,
                        detail=f"status={status_code}",
                    )
            except Exception:  # pragma: no cover - defensive
                pass
