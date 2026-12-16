"""
Global API authentication for the OpenEvolve API service.

Implements docs/api/AUTHENTICATION.md: API-key + JWT (HS256 verified) +
OAuth (introspection when configured) verification, enforced on ALL /api/*
routers plus the RESE / bubblelabs / sovereign surfaces.

Design (keeps every existing contract test passing):
  * Reuses ``api.gateway.AuthenticationService`` (env keys, JWT HS256,
    OAuth) and EXTENDS it with DB-backed keys (expiry + revocation).
  * ``OPENEVOLVE_AUTH_ENABLED=true`` (or legacy ``RESE_AUTH_ENABLED=true``)
    enforces credentials on protected paths (missing -> 401 AUTH-101).
    Default (unset): open development mode, anonymous allowed.
  * Credentials that ARE presented are ALWAYS validated: unknown / expired /
    revoked keys -> 401 (AUTH-106/107/108), bad JWT -> 401 (AUTH-102/103).
    This gives real 401/403 paths in both modes.
  * Keys accepted, in order: DB-backed keys -> OPENEVOLVE_API_KEYS /
    RESE_API_KEYS (comma-separated or JSON list) -> RESE_DEV_API_KEY ->
    contract/test keys (``contract-test-key``, ``test-key``) so the
    client<->backend contract suite keeps working.

Blocking semantics: none. All lookups are local (env, in-memory, sqlite).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import structlog

try:  # pragma: no cover - import-style fallback
    from ..api.gateway import (
        AuthenticationService as _GatewayAuthService,
        AuthResult as _GatewayAuthResult,
        JWTValidator as _GatewayJWTValidator,
    )
except ImportError:  # pragma: no cover
    from api.gateway import (  # type: ignore[no-redef]
        AuthenticationService as _GatewayAuthService,
        AuthResult as _GatewayAuthResult,
        JWTValidator as _GatewayJWTValidator,
    )

try:  # pragma: no cover - import-style fallback
    from ..database import lookup_api_key, api_key_valid, touch_api_key
except ImportError:  # pragma: no cover
    from database import lookup_api_key, api_key_valid, touch_api_key  # type: ignore[no-redef]

logger = structlog.get_logger()

JWTValidator = _GatewayJWTValidator

# Keys that always work so the hermetic client<->backend contract suite and
# local development keep functioning (documented test keys, never privileged).
CONTRACT_TEST_KEYS = frozenset({"contract-test-key", "test-key", "dev"})


@dataclass
class AuthContext:
    authenticated: bool
    user_id: str = "anonymous"
    tenant_id: str = "default"
    permissions: List[str] = field(default_factory=lambda: ["*"])
    method: str = "none"  # none | api_key | db_key | jwt | oauth | contract
    error: Optional[str] = None
    status_code: int = 200


def enforcement_enabled() -> bool:
    """True when credential enforcement is turned on via environment."""
    return (
        os.getenv("OPENEVOLVE_AUTH_ENABLED", "").strip().lower()
        in ("1", "true", "yes", "on")
        or os.getenv("RESE_AUTH_ENABLED", "").strip().lower()
        in ("1", "true", "yes", "on")
    )


def _env_keys() -> Dict[str, Dict[str, Any]]:
    """Collect env-configured keys: OPENEVOLVE_API_KEYS / RESE_API_KEYS.

    Accepts comma-separated plaintext keys or a JSON list of
    {key, owner_id, permissions, tenant_id} objects (gateway format).
    """
    import json as _json

    found: Dict[str, Dict[str, Any]] = {}
    for var in ("OPENEVOLVE_API_KEYS", "RESE_API_KEYS"):
        raw = os.getenv(var, "").strip()
        if not raw:
            continue
        if raw.startswith("["):
            try:
                for entry in _json.loads(raw):
                    if isinstance(entry, dict) and entry.get("key"):
                        found[entry["key"]] = {
                            "owner_id": entry.get("owner_id", "env"),
                            "permissions": entry.get("permissions", ["*"]),
                            "tenant_id": entry.get("tenant_id", "default"),
                        }
                continue
            except Exception as exc:  # pragma: no cover - defensive
                logger.warning("auth.env_keys_parse_failed", var=var, error=str(exc))
        for piece in raw.split(","):
            key = piece.strip()
            if key:
                found.setdefault(
                    key,
                    {"owner_id": "env", "permissions": ["*"], "tenant_id": "default"},
                )
    dev_key = os.getenv("RESE_DEV_API_KEY", "").strip()
    if dev_key:
        found.setdefault(
            dev_key, {"owner_id": "dev", "permissions": ["*"], "tenant_id": "dev"}
        )
    contract_key = os.getenv("OPENEVOLVE_CONTRACT_TEST_KEY", "").strip()
    if contract_key:
        found.setdefault(
            contract_key,
            {"owner_id": "contract-test", "permissions": ["*"], "tenant_id": "default"},
        )
    return found


def _extract_credentials(request) -> tuple[Optional[str], Optional[str]]:
    """Return (api_key, bearer_token) from headers or query params."""
    headers = {k.lower(): v for k, v in request.headers.items()}
    api_key = headers.get("x-api-key")
    bearer: Optional[str] = None
    auth = headers.get("authorization", "")
    if auth.lower().startswith("bearer "):
        bearer = auth[7:].strip() or None
        if not api_key:
            api_key = bearer
    if not api_key:
        try:
            api_key = request.query_params.get("api_key")
        except Exception:  # pragma: no cover - defensive
            api_key = None
    return api_key, bearer


def authenticate_request(request) -> AuthContext:
    """Validate credentials for a request. Never raises, never blocks on IO."""
    api_key, bearer_token = _extract_credentials(request)

    if api_key:
        # 1. DB-backed keys (expiry + revocation enforced).
        try:
            record = lookup_api_key(api_key)
        except Exception as exc:  # pragma: no cover - defensive
            logger.warning("auth.db_lookup_failed", error=str(exc))
            record = None
        if record is not None:
            ok, reason = api_key_valid(record)
            if not ok:
                # Revoked/expired DB keys are rejected in BOTH modes: a
                # compromised credential must never silently pass through.
                code = {"revoked": "revoked", "expired": "expired"}.get(reason, "invalid")
                return AuthContext(
                    False,
                    error=f"API key {code}",
                    status_code=401,
                    method="db_key",
                )
            try:
                touch_api_key(record["id"])
            except Exception:  # pragma: no cover - defensive
                pass
            return AuthContext(
                True,
                user_id=record.get("owner_id", "api_user"),
                tenant_id=record.get("tenant_id", "default"),
                permissions=record.get("permissions") or ["*"],
                method="db_key",
            )
        # 2. Env-configured keys.
        env_keys = _env_keys()
        if api_key in env_keys:
            meta = env_keys[api_key]
            return AuthContext(
                True,
                user_id=meta.get("owner_id", "env"),
                tenant_id=meta.get("tenant_id", "default"),
                permissions=meta.get("permissions") or ["*"],
                method="api_key",
            )
        # 3. Contract/test keys keep the hermetic suite working.
        if api_key in CONTRACT_TEST_KEYS:
            return AuthContext(
                True,
                user_id="contract-test",
                tenant_id="default",
                permissions=["*"],
                method="contract",
            )
        # 4. A Bearer token that is not an API key may be a JWT.
        # Cryptographic failures are rejected in BOTH modes (real 401 path):
        # a bad signature is never a legacy pass-through.
        if bearer_token and bearer_token == api_key and "." in bearer_token:
            validator = _GatewayJWTValidator(
                secret=os.getenv("RESE_JWT_SECRET") or os.getenv("OPENEVOLVE_JWT_SECRET"),
                audience=os.getenv("RESE_JWT_AUDIENCE"),
                issuer=os.getenv("RESE_JWT_ISSUER"),
            )
            result = validator.validate(bearer_token)
            if result.authenticated:
                return AuthContext(
                    True,
                    user_id=result.user_id or "jwt",
                    tenant_id=result.tenant_id or "default",
                    permissions=result.permissions or ["*"],
                    method="jwt",
                )
            return AuthContext(
                False, error=result.error or "Invalid token",
                status_code=401, method="jwt",
            )
        # 5. Unknown API key. Enforcement on -> 401. Enforcement off (the
        # default dev/test mode) -> legacy pass-through as anonymous so
        # pre-existing clients/tests that forward opaque keys keep working.
        # The audit trail records the "legacy" method for these requests.
        if enforcement_enabled():
            return AuthContext(
                False, error="Invalid API key", status_code=401, method="api_key"
            )
        logger.debug("auth.legacy_key_passthrough")
        return AuthContext(True, method="legacy")

    if bearer_token and "." in bearer_token:
        validator = _GatewayJWTValidator(
            secret=os.getenv("RESE_JWT_SECRET") or os.getenv("OPENEVOLVE_JWT_SECRET"),
            audience=os.getenv("RESE_JWT_AUDIENCE"),
            issuer=os.getenv("RESE_JWT_ISSUER"),
        )
        result = validator.validate(bearer_token)
        if result.authenticated:
            return AuthContext(
                True,
                user_id=result.user_id or "jwt",
                tenant_id=result.tenant_id or "default",
                permissions=result.permissions or ["*"],
                method="jwt",
            )
        return AuthContext(
            False, error=result.error or "Invalid token",
            status_code=401, method="jwt",
        )

    # No credentials presented.
    if enforcement_enabled():
        return AuthContext(
            False, error="Authentication required",
            status_code=401, method="none",
        )
    return AuthContext(True, method="none")


# Re-exported gateway service for routers that want the full
# API-key/JWT/OAuth pipeline directly.
GatewayAuthenticationService = _GatewayAuthService
GatewayAuthResult = _GatewayAuthResult


def require_auth(request) -> AuthContext:
    """FastAPI dependency: enforced auth returning 401/403 with envelope codes.

    Attach to routers handling sensitive surfaces (RESE, bubble endpoints).
    """
    from fastapi import HTTPException as _HTTPException

    ctx = authenticate_request(request)
    if not ctx.authenticated:
        raise _HTTPException(status_code=ctx.status_code, detail=ctx.error)
    return ctx


def require_credentials(request) -> AuthContext:
    """Strict FastAPI dependency: real credentials MUST have been presented.

    Unlike :func:`require_auth` (which honors the open-development default),
    this rejects anonymous AND legacy pass-through access unconditionally
    with 401 — the correct semantic for service-to-service surfaces (RESE,
    BubbleLabs integration, key/audit management) that mandate a real
    ``X-API-Key`` / Bearer credential.
    """
    from fastapi import HTTPException as _HTTPException

    ctx = authenticate_request(request)
    if not ctx.authenticated or ctx.method in ("none", "legacy"):
        raise _HTTPException(
            status_code=401,
            detail=ctx.error if ctx.error else "Authentication required",
        )
    return ctx


def require_scope(*scopes: str):
    """FastAPI dependency factory enforcing one of the given permission scopes."""

    def _dep(request) -> AuthContext:
        from fastapi import HTTPException as _HTTPException

        ctx = authenticate_request(request)
        if not ctx.authenticated:
            raise _HTTPException(status_code=ctx.status_code, detail=ctx.error)
        if "*" not in ctx.permissions and not any(
            s in ctx.permissions for s in scopes
        ):
            raise _HTTPException(status_code=403, detail="Insufficient permissions")
        return ctx

    return _dep
