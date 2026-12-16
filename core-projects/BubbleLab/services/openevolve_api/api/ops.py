"""
Operational endpoints: persistent audit log + DB-backed API key management.

Mounted at ``/api``::

    GET  /api/audit/logs        - recent audit rows (auth decisions + mutations)
    GET  /api/auth/keys         - list DB-backed keys (metadata only, no secrets)
    POST /api/auth/keys         - create a key (plaintext returned ONCE)
    POST /api/auth/keys/{id}/revoke - revoke a key

All endpoints require valid credentials (401 otherwise). Key creation returns
the plaintext key exactly once; only its SHA-256 hash is persisted.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import structlog
from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from pydantic import BaseModel, Field

try:  # pragma: no cover - import-style fallback
    from ..core.auth import require_credentials
    from ..database import (
        create_api_key,
        list_api_keys,
        query_audit,
        revoke_api_key,
    )
except ImportError:  # pragma: no cover
    from core.auth import require_credentials  # type: ignore[no-redef]
    from database import (  # type: ignore[no-redef]
        create_api_key,
        list_api_keys,
        query_audit,
        revoke_api_key,
    )

logger = structlog.get_logger()
router = APIRouter()


async def _require_identity(request: Request) -> Dict[str, Any]:
    ctx = require_credentials(request)
    return {"user_id": ctx.user_id, "tenant_id": ctx.tenant_id}


@router.get("/audit/logs")
async def get_audit_logs(
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    identity: Dict[str, Any] = Depends(_require_identity),
) -> Dict[str, Any]:
    """Return recent persistent audit rows, newest first."""
    try:
        rows = query_audit(limit=limit, offset=offset)
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Audit log unavailable: {exc}",
        )
    return {"logs": rows, "total": len(rows), "limit": limit, "offset": offset}


class CreateKeyRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=100)
    owner_id: Optional[str] = Field(default="api_user")
    permissions: List[str] = Field(default_factory=lambda: ["*"])
    tenant_id: Optional[str] = Field(default="default")
    expires_at: Optional[str] = Field(default=None)


@router.get("/auth/keys")
async def get_api_keys(
    identity: Dict[str, Any] = Depends(_require_identity),
) -> Dict[str, Any]:
    """List DB-backed API keys (metadata only — never hashes or plaintext)."""
    try:
        keys = list_api_keys()
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Key store unavailable: {exc}",
        )
    return {"keys": keys, "total": len(keys)}


@router.post("/auth/keys", status_code=status.HTTP_201_CREATED)
async def post_api_key(
    payload: CreateKeyRequest,
    identity: Dict[str, Any] = Depends(_require_identity),
) -> Dict[str, Any]:
    """Create a DB-backed API key. The plaintext ``key`` is returned ONCE."""
    try:
        record = create_api_key(
            name=payload.name,
            owner_id=payload.owner_id or "api_user",
            permissions=payload.permissions or ["*"],
            tenant_id=payload.tenant_id or "default",
            expires_at=payload.expires_at,
        )
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Key creation failed: {exc}",
        )
    logger.info("ops_api_key_created", key_id=record["id"], by=identity["user_id"])
    # Return the plaintext key ONCE plus safe metadata only — never the hash.
    return {
        "id": record["id"],
        "key": record.pop("plaintext"),
        "key_prefix": record.get("key_prefix"),
        "name": record.get("name"),
        "owner_id": record.get("owner_id"),
        "permissions": record.get("permissions"),
        "tenant_id": record.get("tenant_id"),
        "expires_at": record.get("expires_at"),
        "revoked": record.get("revoked", False),
        "created_at": record.get("created_at"),
    }


@router.post("/auth/keys/{key_id}/revoke")
async def revoke_key(
    key_id: str, identity: Dict[str, Any] = Depends(_require_identity)
) -> Dict[str, Any]:
    """Revoke a DB-backed API key with immediate effect."""
    try:
        revoked = revoke_api_key(key_id)
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Key revocation failed: {exc}",
        )
    if not revoked:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"API key '{key_id}' not found",
        )
    logger.info("ops_api_key_revoked", key_id=key_id, by=identity["user_id"])
    return {"revoked": True, "id": key_id}
