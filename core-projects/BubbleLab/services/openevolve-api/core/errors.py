"""
Standardized error envelope + correlation IDs + security headers.

Implements docs/api/ERROR_CODES.md and docs/api/AUTHENTICATION.md edge cases:

  * Every error response uses the envelope::

        {"success": False, "code": ..., "message": ..., "detail": ...,
         "correlationId": ..., "documentationUrl": ..., "timestamp": ...}

    ``detail`` is kept as a legacy alias of ``message`` so existing clients
    and tests that read ``resp.json()["detail"]`` keep working.
  * ``X-Correlation-ID``: accepted inbound, generated when absent, echoed on
    every response; ``request.state.correlation_id`` available to handlers.
  * ``Strict-Transport-Security`` + optional HTTPS redirect, active only when
    ``OPENEVOLVE_HSTS_ENABLED=true`` / ``OPENEVOLVE_HTTPS_REDIRECT=true``
    (off by default so localhost development and TestClient keep working).
"""

from __future__ import annotations

import os
import time
import uuid
from typing import Any, Callable

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.types import ASGIApp, Message, Receive, Scope, Send


def _doc_url(code: str) -> str:
    return f"https://docs.bubblelab.io/errors/{code}"


def _timestamp() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def code_for_status(status: int, detail: str = "") -> str:
    """Map an HTTP status to the documented BL-*/AUTH-*/RATE-*/VAL-* code."""
    text = (detail or "").lower()
    if status == 401:
        if "expired" in text and "key" in text:
            return "AUTH-107"
        if "revoked" in text:
            return "AUTH-108"
        if "invalid" in text and ("token" in text or "jwt" in text):
            return "AUTH-102"
        if "expired" in text and ("token" in text or "jwt" in text):
            return "AUTH-103"
        if "key" in text:
            return "AUTH-106"
        if "required" in text or "missing" in text:
            return "AUTH-101"
        return "AUTH-100"
    if status == 403:
        return "AUTH-104"
    if status == 429:
        return "RATE-100"
    if status in (400, 422):
        return "VAL-100"
    if status == 404:
        return "BL-2001"
    if status == 501:
        return "BL-1006"
    if status == 502:
        return "BL-1005"
    if status == 503:
        return "BL-1001"
    if 500 <= status < 600:
        return "BL-1000"
    return f"BL-{status}"


def error_envelope(
    status: int,
    message: str,
    code: str = "",
    correlation_id: str = "",
    details: Any = None,
) -> dict:
    code = code or code_for_status(status, message)
    body: dict = {
        "success": False,
        "code": code,
        "message": message,
        "detail": message,  # legacy alias
        "correlationId": correlation_id,
        "documentationUrl": _doc_url(code),
        "timestamp": _timestamp(),
    }
    if details is not None:
        body["details"] = details
    return body


def install_exception_handlers(app: FastAPI) -> None:
    """Register envelope handlers for HTTP/validation/unexpected errors."""

    def _correlation_id(request: Request) -> str:
        return getattr(request.state, "correlation_id", "") or ""

    async def _http_handler(request: Request, exc: StarletteHTTPException):
        status = int(getattr(exc, "status_code", 500) or 500)
        message = str(getattr(exc, "detail", None) or "Request failed")
        return JSONResponse(
            status_code=status,
            content=error_envelope(status, message, "", _correlation_id(request)),
        )

    async def _validation_handler(request: Request, exc: RequestValidationError):
        try:
            details = exc.errors()
            first = details[0] if details else {}
            loc = ".".join(str(p) for p in first.get("loc", []) if p != "body")
            message = f"{first.get('msg', 'Validation failed')}"
            if loc:
                message += f" ({loc})"
        except Exception:  # pragma: no cover - defensive
            details, message = [], "Validation failed"
        return JSONResponse(
            status_code=422,
            content=error_envelope(
                422, message, "VAL-100", _correlation_id(request), details
            ),
        )

    async def _unhandled_handler(request: Request, exc: Exception):
        import structlog as _structlog

        _structlog.get_logger().error(
            "unhandled_exception",
            path=str(request.url.path),
            error=str(exc),
            error_type=type(exc).__name__,
        )
        return JSONResponse(
            status_code=500,
            content=error_envelope(
                500, "Internal server error", "BL-1000", _correlation_id(request)
            ),
        )

    # Starlette HTTPException must be registered for the base class so both
    # fastapi.HTTPException and starlette.HTTPException are enveloped.
    app.add_exception_handler(StarletteHTTPException, _http_handler)  # type: ignore[arg-type]
    try:
        from fastapi.exceptions import HTTPException as _FastAPIHTTPException

        app.add_exception_handler(_FastAPIHTTPException, _http_handler)  # type: ignore[arg-type]
    except Exception:  # pragma: no cover - defensive
        pass
    app.add_exception_handler(RequestValidationError, _validation_handler)  # type: ignore[arg-type]
    app.add_exception_handler(Exception, _unhandled_handler)


class CorrelationIdMiddleware:
    """Accept/generate ``X-Correlation-ID`` and echo it on every response."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return
        try:
            incoming = dict(scope.get("headers", [])).get(b"x-correlation-id", b"").decode(
                "latin1"
            )
        except Exception:  # pragma: no cover - defensive
            incoming = ""
        correlation_id = incoming.strip() or uuid.uuid4().hex[:16]
        scope["correlation_id"] = correlation_id
        # Expose on request.state for handlers/exception handlers.
        try:
            state = scope.setdefault("state", {})
            if isinstance(state, dict):
                state["correlation_id"] = correlation_id
        except Exception:  # pragma: no cover - defensive
            pass

        async def send_wrapper(message: Message) -> None:
            if message.get("type") == "http.response.start":
                raw = list(message.get("headers", []))
                raw.append((b"x-correlation-id", correlation_id.encode("latin1")))
                message = {**message, "headers": raw}
            await send(message)

        await self.app(scope, receive, send_wrapper)


def hsts_enabled() -> bool:
    return os.getenv("OPENEVOLVE_HSTS_ENABLED", "").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def https_redirect_enabled() -> bool:
    return os.getenv("OPENEVOLVE_HTTPS_REDIRECT", "").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


class SecurityHeadersMiddleware:
    """HSTS header + optional HTTPS redirect. Inactive unless configured."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return
        if not hsts_enabled() and not https_redirect_enabled():
            await self.app(scope, receive, send)
            return

        if https_redirect_enabled() and scope.get("scheme", "http") != "https":
            from urllib.parse import quote as _quote

            host = dict(scope.get("headers", [])).get(b"host", b"localhost").decode(
                "latin1"
            )
            path = _quote(scope.get("path", "/"), safe="/%:@!$&'()*+,;=")
            query = scope.get("query_string", b"").decode("latin1")
            location = f"https://{host}{path}"
            if query:
                location += f"?{query}"
            await send(
                {
                    "type": "http.response.start",
                    "status": 307,
                    "headers": [
                        (b"location", location.encode("latin1")),
                        (b"strict-transport-security", b"max-age=31536000"),
                    ],
                }
            )
            await send({"type": "http.response.body", "body": b""})
            return

        async def send_wrapper(message: Message) -> None:
            if message.get("type") == "http.response.start":
                raw = list(message.get("headers", []))
                raw.append(
                    (
                        b"strict-transport-security",
                        b"max-age=31536000; includeSubDomains",
                    )
                )
                message = {**message, "headers": raw}
            await send(message)

        await self.app(scope, receive, send_wrapper)


def cors_origins(default: list | None = None) -> list:
    """Env-configurable CORS origins (docs/api/AUTHENTICATION.md edge cases)."""
    raw = os.getenv("OPENEVOLVE_CORS_ORIGINS", "").strip()
    if raw:
        origins = [o.strip() for o in raw.split(",") if o.strip()]
        if origins:
            return origins
    return default or ["http://localhost:5173", "http://localhost:3000"]
