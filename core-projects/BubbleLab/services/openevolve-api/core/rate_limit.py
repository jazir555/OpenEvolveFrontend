"""
Global rate-limit middleware with tier limits (docs/api/RATE_LIMITING.md).

Per-API-key (or client-IP for anonymous) sliding-window limits:

  * anonymous tier : OPENEVOLVE_RATE_LIMIT_ANON_PER_MIN  (default 600)
  * authenticated  : OPENEVOLVE_RATE_LIMIT_AUTH_PER_MIN  (default 2000)
  * RESE surfaces  : RESE_RATE_LIMIT_PER_MIN             (default 60, per spec)

Every response carries ``X-RateLimit-Limit`` / ``X-RateLimit-Remaining`` /
``X-RateLimit-Reset``; 429 responses add ``Retry-After`` and use the
standardized error envelope (code RATE-100).

The middleware never breaks traffic when misconfigured: any internal error
fails open (request passes through without headers).
"""

from __future__ import annotations

import os
import threading
import time
from typing import Dict, List, Tuple

from starlette.types import ASGIApp, Message, Receive, Scope, Send

try:  # pragma: no cover - import-style fallback
    from .auth import authenticate_request
except ImportError:  # pragma: no cover
    from core.auth import authenticate_request  # type: ignore[no-redef]


def _int_env(name: str, default: int) -> int:
    try:
        return max(1, int(os.getenv(name, str(default))))
    except (ValueError, TypeError):
        return default


def limits_for(authenticated: bool, path: str) -> Tuple[int, str]:
    """Return (limit_per_minute, bucket) for a request."""
    if path.startswith("/pipeline") or path.startswith("/ws/pipeline") or path.startswith(
        "/api/v1/pipeline"
    ) or path.startswith("/admin"):
        return _int_env("RESE_RATE_LIMIT_PER_MIN", 60), "rese-pipeline"
    if authenticated:
        return _int_env("OPENEVOLVE_RATE_LIMIT_AUTH_PER_MIN", 2000), "api-auth"
    return _int_env("OPENEVOLVE_RATE_LIMIT_ANON_PER_MIN", 600), "api-anon"


class _SlidingWindowLimiter:
    """Thread-safe in-memory sliding-window limiter (per key)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._hits: Dict[str, List[float]] = {}

    def check(
        self, key: str, limit: int, window_seconds: float = 60.0
    ) -> Tuple[bool, int, int]:
        """Return (allowed, remaining, reset_epoch_seconds)."""
        now = time.time()
        window_start = now - window_seconds
        with self._lock:
            hits = self._hits.setdefault(key, [])
            hits[:] = [t for t in hits if t > window_start]
            if len(hits) >= limit:
                oldest = hits[0] if hits else now
                retry_after = max(1, int(oldest + window_seconds - now))
                reset_at = int(oldest + window_seconds)
                return False, 0, reset_at
            hits.append(now)
            remaining = limit - len(hits)
            reset_at = int(hits[0] + window_seconds) if hits else int(now + window_seconds)
            return True, remaining, reset_at

    def reset(self, key: str | None = None) -> None:
        with self._lock:
            if key is None:
                self._hits.clear()
            else:
                self._hits.pop(key, None)


LIMITER = _SlidingWindowLimiter()


def reset_limiter(key: str | None = None) -> None:
    """Test helper: clear rate-limit state."""
    LIMITER.reset(key)


class RateLimitMiddleware:
    """ASGI middleware enforcing per-key rate limits with standard headers."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return

        path: str = scope.get("path", "")
        # Only rate-limit API traffic; docs/health/metrics stay unlimited.
        if not (
            path.startswith("/api/")
            or path.startswith("/pipeline/")
            or path.startswith("/admin/")
            or path.startswith("/ws/")
            or path.startswith("/bubblelabs/")
            or path.startswith("/sovereign/")
            or path.startswith("/openevolve/")
        ):
            await self.app(scope, receive, send)
            return

        try:
            from starlette.requests import Request as _Request

            request = _Request(scope, receive=receive)
            ctx = authenticate_request(request)
            # Tier by PRESENTED credentials: open-mode anonymous and legacy
            # pass-through traffic stays on the anonymous tier.
            has_credentials = ctx.method not in ("none", "legacy")
            limit, bucket = limits_for(has_credentials, path)
            identity = (
                f"{bucket}:{ctx.method}:{ctx.user_id}"
                if has_credentials
                else f"{bucket}:anon:{scope.get('client', ['?'])[0]}"
            )
            allowed, remaining, reset_at = LIMITER.check(identity, limit)
        except Exception:  # pragma: no cover - fail open
            await self.app(scope, receive, send)
            return

        if not allowed:
            import json as _json

            retry_after = max(1, reset_at - int(time.time()))
            body = _json.dumps(
                {
                    "success": False,
                    "code": "RATE-100",
                    "message": "Rate limit exceeded",
                    "detail": "Rate limit exceeded",
                    "correlationId": "",
                    "documentationUrl": "https://docs.bubblelab.io/errors/RATE-100",
                    "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                }
            ).encode()
            headers = [
                (b"content-type", b"application/json"),
                (b"x-ratelimit-limit", str(limit).encode()),
                (b"x-ratelimit-remaining", b"0"),
                (b"x-ratelimit-reset", str(reset_at).encode()),
                (b"retry-after", str(retry_after).encode()),
                (b"x-ratelimit-bucket", bucket.encode()),
            ]
            await send(
                {"type": "http.response.start", "status": 429, "headers": headers}
            )
            await send({"type": "http.response.body", "body": body})
            return

        async def send_wrapper(message: Message) -> None:
            if message.get("type") == "http.response.start":
                raw = list(message.get("headers", []))
                raw.extend(
                    [
                        (b"x-ratelimit-limit", str(limit).encode()),
                        (b"x-ratelimit-remaining", str(remaining).encode()),
                        (b"x-ratelimit-reset", str(reset_at).encode()),
                        (b"x-ratelimit-bucket", bucket.encode()),
                    ]
                )
                message = {**message, "headers": raw}
            await send(message)

        await self.app(scope, receive, send_wrapper)
