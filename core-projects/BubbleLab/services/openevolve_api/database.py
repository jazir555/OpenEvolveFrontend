"""
Database module for OpenEvolve API

Provides SQLite-based persistent storage for teams, gauntlets, and settings.
"""

import sqlite3
import json
from datetime import datetime
from pathlib import Path
from typing import Optional, Any, Dict, List
from contextlib import contextmanager
import structlog

logger = structlog.get_logger()

# Database path
DB_PATH = Path(__file__).parent / "data" / "openevolve.db"
DB_PATH.parent.mkdir(parents=True, exist_ok=True)


@contextmanager
def get_db():
    """Get database connection context manager."""
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    try:
        yield conn
    finally:
        conn.close()


def init_db():
    """Initialize database with required tables."""
    with get_db() as conn:
        cursor = conn.cursor()
        
        # Teams table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS teams (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                description TEXT,
                members TEXT NOT NULL,  -- JSON array
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                user_id TEXT DEFAULT 'anonymous',
                tenant_id TEXT DEFAULT 'default'
            )
        """)
        
        # Gauntlets table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS gauntlets (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                description TEXT,
                rounds TEXT NOT NULL,  -- JSON array
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                user_id TEXT DEFAULT 'anonymous',
                tenant_id TEXT DEFAULT 'default'
            )
        """)
        
        # Settings table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS settings (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
        """)

        # DB-backed API keys (expiry + revocation)
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS api_keys (
                id TEXT PRIMARY KEY,
                key_hash TEXT UNIQUE NOT NULL,
                key_prefix TEXT NOT NULL,
                name TEXT NOT NULL,
                owner_id TEXT NOT NULL DEFAULT 'api_user',
                permissions TEXT NOT NULL DEFAULT '["*"]',
                tenant_id TEXT NOT NULL DEFAULT 'default',
                expires_at TEXT,
                revoked INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL,
                last_used_at TEXT
            )
        """)
        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_api_keys_hash
            ON api_keys(key_hash)
        """)

        # Persistent audit log (auth decisions + mutations)
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS audit_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts TEXT NOT NULL,
                correlation_id TEXT NOT NULL DEFAULT '',
                method TEXT NOT NULL,
                path TEXT NOT NULL,
                status INTEGER NOT NULL DEFAULT 0,
                user_id TEXT NOT NULL DEFAULT 'anonymous',
                tenant_id TEXT NOT NULL DEFAULT 'default',
                auth_result TEXT NOT NULL DEFAULT 'anonymous',
                detail TEXT NOT NULL DEFAULT ''
            )
        """)
        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_audit_logs_ts
            ON audit_logs(ts)
        """)
        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_audit_logs_path
            ON audit_logs(path)
        """)

        # Evolution schema (docs/schema/evolution.md)
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS evolution_requests (
                id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL DEFAULT 'anonymous',
                content TEXT NOT NULL DEFAULT '',
                mode TEXT NOT NULL DEFAULT 'standard',
                parameters TEXT NOT NULL DEFAULT '{}',
                constraints TEXT NOT NULL DEFAULT '[]',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
        """)
        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_evolution_requests_user
            ON evolution_requests(user_id)
        """)
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS evolution_designs (
                id TEXT PRIMARY KEY,
                request_id TEXT NOT NULL,
                generation INTEGER NOT NULL DEFAULT 0,
                html TEXT NOT NULL DEFAULT '',
                css TEXT NOT NULL DEFAULT '',
                metadata TEXT NOT NULL DEFAULT '{}',
                created_at TEXT NOT NULL
            )
        """)
        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_evolution_designs_request_gen
            ON evolution_designs(request_id, generation)
        """)
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS evolution_judge_scores (
                id TEXT PRIMARY KEY,
                design_id TEXT NOT NULL,
                agent TEXT NOT NULL DEFAULT 'judge',
                score REAL NOT NULL DEFAULT 0.0,
                reasoning TEXT NOT NULL DEFAULT '',
                highlights TEXT NOT NULL DEFAULT '[]',
                issues TEXT NOT NULL DEFAULT '[]',
                recommendations TEXT NOT NULL DEFAULT '[]',
                created_at TEXT NOT NULL
            )
        """)
        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_evolution_judge_scores_design
            ON evolution_judge_scores(design_id)
        """)
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS evolution_results (
                id TEXT PRIMARY KEY,
                request_id TEXT NOT NULL,
                best_design_id TEXT,
                summary TEXT NOT NULL DEFAULT '{}',
                created_at TEXT NOT NULL
            )
        """)
        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_evolution_results_request
            ON evolution_results(request_id)
        """)
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS evolution_screenshots (
                id TEXT PRIMARY KEY,
                design_id TEXT NOT NULL,
                asset_id TEXT,
                kind TEXT NOT NULL DEFAULT 'full',
                width INTEGER,
                height INTEGER,
                created_at TEXT NOT NULL
            )
        """)
        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_evolution_screenshots_design
            ON evolution_screenshots(design_id)
        """)

        conn.commit()
        logger.info("database_initialized", db_path=str(DB_PATH))


# Team storage operations

def save_team(team_id: str, team_data: Dict[str, Any]) -> None:
    """Save or update a team."""
    with get_db() as conn:
        cursor = conn.cursor()
        cursor.execute("""
            INSERT OR REPLACE INTO teams (
                id, name, description, members, created_at, updated_at, user_id, tenant_id
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            team_id,
            team_data.get("name", ""),
            team_data.get("description", ""),
            json.dumps(team_data.get("members", [])),
            team_data.get("created_at", datetime.utcnow().isoformat()),
            datetime.utcnow().isoformat(),
            team_data.get("user_id", "anonymous"),
            team_data.get("tenant_id", "default")
        ))
        conn.commit()
        logger.debug("team_saved", team_id=team_id)


def get_team(team_id: str) -> Optional[Dict[str, Any]]:
    """Get a team by ID."""
    with get_db() as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM teams WHERE id = ?", (team_id,))
        row = cursor.fetchone()
        if row:
            return _row_to_team(dict(row))
        return None


def get_all_teams() -> List[Dict[str, Any]]:
    """Get all teams."""
    with get_db() as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM teams ORDER BY created_at DESC")
        return [_row_to_team(dict(row)) for row in cursor.fetchall()]


def delete_team(team_id: str) -> bool:
    """Delete a team."""
    with get_db() as conn:
        cursor = conn.cursor()
        cursor.execute("DELETE FROM teams WHERE id = ?", (team_id,))
        conn.commit()
        deleted = cursor.rowcount > 0
        if deleted:
            logger.debug("team_deleted", team_id=team_id)
        return deleted


def _row_to_team(row: Dict[str, Any]) -> Dict[str, Any]:
    """Convert database row to team dict."""
    return {
        "id": row["id"],
        "name": row["name"],
        "description": row["description"],
        "members": json.loads(row["members"]),
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
        "user_id": row["user_id"],
        "tenant_id": row["tenant_id"]
    }


# Gauntlet storage operations

def save_gauntlet(gauntlet_id: str, gauntlet_data: Dict[str, Any]) -> None:
    """Save or update a gauntlet."""
    with get_db() as conn:
        cursor = conn.cursor()
        cursor.execute("""
            INSERT OR REPLACE INTO gauntlets (
                id, name, description, rounds, created_at, updated_at, user_id, tenant_id
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            gauntlet_id,
            gauntlet_data.get("name", ""),
            gauntlet_data.get("description", ""),
            json.dumps(gauntlet_data.get("rounds", [])),
            gauntlet_data.get("created_at", datetime.utcnow().isoformat()),
            datetime.utcnow().isoformat(),
            gauntlet_data.get("user_id", "anonymous"),
            gauntlet_data.get("tenant_id", "default")
        ))
        conn.commit()
        logger.debug("gauntlet_saved", gauntlet_id=gauntlet_id)


def get_gauntlet(gauntlet_id: str) -> Optional[Dict[str, Any]]:
    """Get a gauntlet by ID."""
    with get_db() as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM gauntlets WHERE id = ?", (gauntlet_id,))
        row = cursor.fetchone()
        if row:
            return _row_to_gauntlet(dict(row))
        return None


def get_all_gauntlets() -> List[Dict[str, Any]]:
    """Get all gauntlets."""
    with get_db() as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM gauntlets ORDER BY created_at DESC")
        return [_row_to_gauntlet(dict(row)) for row in cursor.fetchall()]


def delete_gauntlet(gauntlet_id: str) -> bool:
    """Delete a gauntlet."""
    with get_db() as conn:
        cursor = conn.cursor()
        cursor.execute("DELETE FROM gauntlets WHERE id = ?", (gauntlet_id,))
        conn.commit()
        deleted = cursor.rowcount > 0
        if deleted:
            logger.debug("gauntlet_deleted", gauntlet_id=gauntlet_id)
        return deleted


def _row_to_gauntlet(row: Dict[str, Any]) -> Dict[str, Any]:
    """Convert database row to gauntlet dict."""
    return {
        "id": row["id"],
        "name": row["name"],
        "description": row["description"],
        "rounds": json.loads(row["rounds"]),
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
        "user_id": row["user_id"],
        "tenant_id": row["tenant_id"]
    }


# Settings storage operations

def get_setting(key: str, default: Any = None) -> Any:
    """Get a setting value."""
    with get_db() as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT value FROM settings WHERE key = ?", (key,))
        row = cursor.fetchone()
        if row:
            try:
                return json.loads(row["value"])
            except json.JSONDecodeError:
                return row["value"]
        return default


def set_setting(key: str, value: Any) -> None:
    """Set a setting value."""
    with get_db() as conn:
        cursor = conn.cursor()
        cursor.execute("""
            INSERT OR REPLACE INTO settings (key, value, updated_at)
            VALUES (?, ?, ?)
        """, (
            key,
            json.dumps(value),
            datetime.utcnow().isoformat()
        ))
        conn.commit()
        logger.debug("setting_saved", key=key)


# ============================================================================
# API keys (DB-backed, with expiry + revocation)
# ============================================================================

def _sha256_hex(value: str) -> str:
    import hashlib

    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def create_api_key(
    name: str,
    owner_id: str = "api_user",
    permissions: Optional[list] = None,
    tenant_id: str = "default",
    expires_at: Optional[str] = None,
    plaintext: Optional[str] = None,
) -> Dict[str, Any]:
    """Create a DB-backed API key. Returns the record INCLUDING plaintext once."""
    import secrets as _secrets
    import uuid as _uuid

    raw = plaintext or f"bl_{_secrets.token_urlsafe(32)}"
    now = datetime.utcnow().isoformat()
    record = {
        "id": f"key_{_uuid.uuid4().hex[:12]}",
        "key_hash": _sha256_hex(raw),
        "key_prefix": raw[:8],
        "name": name,
        "owner_id": owner_id,
        "permissions": permissions or ["*"],
        "tenant_id": tenant_id,
        "expires_at": expires_at,
        "revoked": False,
        "created_at": now,
        "last_used_at": None,
        "plaintext": raw,
    }
    with get_db() as conn:
        cursor = conn.cursor()
        cursor.execute(
            """
            INSERT INTO api_keys (
                id, key_hash, key_prefix, name, owner_id, permissions,
                tenant_id, expires_at, revoked, created_at, last_used_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                record["id"],
                record["key_hash"],
                record["key_prefix"],
                record["name"],
                record["owner_id"],
                json.dumps(record["permissions"]),
                record["tenant_id"],
                record["expires_at"],
                0,
                record["created_at"],
                None,
            ),
        )
        conn.commit()
    logger.debug("api_key_created", key_id=record["id"], name=name)
    return record


def lookup_api_key(raw_key: str) -> Optional[Dict[str, Any]]:
    """Look up an API key by its plaintext value. Returns None when unknown."""
    digest = _sha256_hex(raw_key)
    with get_db() as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM api_keys WHERE key_hash = ?", (digest,))
        row = cursor.fetchone()
        if not row:
            return None
        data = dict(row)
    try:
        data["permissions"] = json.loads(data.get("permissions") or '["*"]')
    except (json.JSONDecodeError, TypeError):
        data["permissions"] = ["*"]
    data["revoked"] = bool(data.get("revoked"))
    return data


def api_key_valid(record: Optional[Dict[str, Any]]) -> tuple[bool, str]:
    """Check expiry/revocation. Returns (ok, reason)."""
    if not record:
        return False, "unknown"
    if record.get("revoked"):
        return False, "revoked"
    expires_at = record.get("expires_at")
    if expires_at:
        try:
            exp = datetime.fromisoformat(str(expires_at).replace("Z", "+00:00"))
            now = datetime.now(exp.tzinfo) if exp.tzinfo else datetime.utcnow()
            if now >= exp:
                return False, "expired"
        except (ValueError, TypeError):
            pass
    return True, "ok"


def touch_api_key(key_id: str) -> None:
    """Update last_used_at for a key (best-effort)."""
    try:
        with get_db() as conn:
            cursor = conn.cursor()
            cursor.execute(
                "UPDATE api_keys SET last_used_at = ? WHERE id = ?",
                (datetime.utcnow().isoformat(), key_id),
            )
            conn.commit()
    except Exception:  # pragma: no cover - defensive
        pass


def list_api_keys() -> List[Dict[str, Any]]:
    """List API keys WITHOUT hashes/plaintext (safe for admin listing)."""
    with get_db() as conn:
        cursor = conn.cursor()
        cursor.execute(
            "SELECT id, key_prefix, name, owner_id, permissions, tenant_id,"
            " expires_at, revoked, created_at, last_used_at"
            " FROM api_keys ORDER BY created_at DESC"
        )
        rows = [dict(r) for r in cursor.fetchall()]
    for data in rows:
        try:
            data["permissions"] = json.loads(data.get("permissions") or '["*"]')
        except (json.JSONDecodeError, TypeError):
            data["permissions"] = ["*"]
        data["revoked"] = bool(data.get("revoked"))
    return rows


def revoke_api_key(key_id: str) -> bool:
    """Revoke an API key. Returns True when a row was updated."""
    with get_db() as conn:
        cursor = conn.cursor()
        cursor.execute("UPDATE api_keys SET revoked = 1 WHERE id = ?", (key_id,))
        conn.commit()
        return cursor.rowcount > 0


# ============================================================================
# Audit log (persistent auth-decision + mutation record)
# ============================================================================

def log_audit(
    method: str,
    path: str,
    status: int,
    user_id: str = "anonymous",
    tenant_id: str = "default",
    auth_result: str = "anonymous",
    correlation_id: str = "",
    detail: str = "",
) -> None:
    """Append one audit row (best-effort; never raises)."""
    try:
        with get_db() as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                INSERT INTO audit_logs (
                    ts, correlation_id, method, path, status,
                    user_id, tenant_id, auth_result, detail
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    datetime.utcnow().isoformat(),
                    correlation_id,
                    method,
                    path,
                    status,
                    user_id,
                    tenant_id,
                    auth_result,
                    detail[:2000],
                ),
            )
            conn.commit()
    except Exception:  # pragma: no cover - defensive
        logger.warning("audit_log_failed", method=method, path=path)


def query_audit(limit: int = 100, offset: int = 0) -> List[Dict[str, Any]]:
    """Return recent audit rows, newest first."""
    with get_db() as conn:
        cursor = conn.cursor()
        cursor.execute(
            "SELECT * FROM audit_logs ORDER BY id DESC LIMIT ? OFFSET ?",
            (max(1, min(limit, 500)), max(0, offset)),
        )
        return [dict(r) for r in cursor.fetchall()]


# ============================================================================
# Evolution schema (docs/schema/evolution.md): requests / designs /
# judge scores / results / screenshots. Run state persists here.
# ============================================================================

def save_evolution_request(request_id: str, data: Dict[str, Any]) -> None:
    with get_db() as conn:
        cursor = conn.cursor()
        cursor.execute(
            """
            INSERT OR REPLACE INTO evolution_requests (
                id, user_id, content, mode, parameters, constraints,
                created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                request_id,
                data.get("user_id", "anonymous"),
                data.get("content", ""),
                data.get("mode", "standard"),
                json.dumps(data.get("parameters", {})),
                json.dumps(data.get("constraints", [])),
                data.get("created_at", datetime.utcnow().isoformat()),
                datetime.utcnow().isoformat(),
            ),
        )
        conn.commit()


def get_evolution_request(request_id: str) -> Optional[Dict[str, Any]]:
    with get_db() as conn:
        cursor = conn.cursor()
        cursor.execute(
            "SELECT * FROM evolution_requests WHERE id = ?", (request_id,)
        )
        row = cursor.fetchone()
        if not row:
            return None
        data = dict(row)
    for key in ("parameters", "constraints"):
        try:
            data[key] = json.loads(data.get(key) or ("{}" if key == "parameters" else "[]"))
        except (json.JSONDecodeError, TypeError):
            data[key] = {} if key == "parameters" else []
    return data


def list_evolution_requests(limit: int = 100) -> List[Dict[str, Any]]:
    with get_db() as conn:
        cursor = conn.cursor()
        cursor.execute(
            "SELECT * FROM evolution_requests ORDER BY created_at DESC LIMIT ?",
            (max(1, min(limit, 500)),),
        )
        rows = [dict(r) for r in cursor.fetchall()]
    for data in rows:
        for key in ("parameters", "constraints"):
            try:
                data[key] = json.loads(data.get(key) or ("{}" if key == "parameters" else "[]"))
            except (json.JSONDecodeError, TypeError):
                data[key] = {} if key == "parameters" else []
    return rows


def save_evolution_design(design_id: str, data: Dict[str, Any]) -> None:
    with get_db() as conn:
        cursor = conn.cursor()
        cursor.execute(
            """
            INSERT OR REPLACE INTO evolution_designs (
                id, request_id, generation, html, css, metadata, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                design_id,
                data.get("request_id", ""),
                int(data.get("generation", 0)),
                data.get("html", ""),
                data.get("css", ""),
                json.dumps(data.get("metadata", {})),
                data.get("created_at", datetime.utcnow().isoformat()),
            ),
        )
        conn.commit()


def list_evolution_designs(request_id: str) -> List[Dict[str, Any]]:
    with get_db() as conn:
        cursor = conn.cursor()
        cursor.execute(
            "SELECT * FROM evolution_designs WHERE request_id = ?"
            " ORDER BY generation ASC",
            (request_id,),
        )
        rows = [dict(r) for r in cursor.fetchall()]
    for data in rows:
        try:
            data["metadata"] = json.loads(data.get("metadata") or "{}")
        except (json.JSONDecodeError, TypeError):
            data["metadata"] = {}
    return rows


def save_judge_score(score_id: str, data: Dict[str, Any]) -> None:
    with get_db() as conn:
        cursor = conn.cursor()
        cursor.execute(
            """
            INSERT OR REPLACE INTO evolution_judge_scores (
                id, design_id, agent, score, reasoning, highlights,
                issues, recommendations, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                score_id,
                data.get("design_id", ""),
                data.get("agent", "judge"),
                float(data.get("score", 0.0)),
                data.get("reasoning", ""),
                json.dumps(data.get("highlights", [])),
                json.dumps(data.get("issues", [])),
                json.dumps(data.get("recommendations", [])),
                data.get("created_at", datetime.utcnow().isoformat()),
            ),
        )
        conn.commit()


def list_judge_scores(design_id: str) -> List[Dict[str, Any]]:
    with get_db() as conn:
        cursor = conn.cursor()
        cursor.execute(
            "SELECT * FROM evolution_judge_scores WHERE design_id = ?"
            " ORDER BY created_at ASC",
            (design_id,),
        )
        rows = [dict(r) for r in cursor.fetchall()]
    for data in rows:
        for key in ("highlights", "issues", "recommendations"):
            try:
                data[key] = json.loads(data.get(key) or "[]")
            except (json.JSONDecodeError, TypeError):
                data[key] = []
    return rows


def save_evolution_result(result_id: str, data: Dict[str, Any]) -> None:
    with get_db() as conn:
        cursor = conn.cursor()
        cursor.execute(
            """
            INSERT OR REPLACE INTO evolution_results (
                id, request_id, best_design_id, summary, created_at
            ) VALUES (?, ?, ?, ?, ?)
            """,
            (
                result_id,
                data.get("request_id", ""),
                data.get("best_design_id"),
                json.dumps(data.get("summary", {})),
                data.get("created_at", datetime.utcnow().isoformat()),
            ),
        )
        conn.commit()


def get_evolution_result(request_id: str) -> Optional[Dict[str, Any]]:
    with get_db() as conn:
        cursor = conn.cursor()
        cursor.execute(
            "SELECT * FROM evolution_results WHERE request_id = ?"
            " ORDER BY created_at DESC LIMIT 1",
            (request_id,),
        )
        row = cursor.fetchone()
        if not row:
            return None
        data = dict(row)
    try:
        data["summary"] = json.loads(data.get("summary") or "{}")
    except (json.JSONDecodeError, TypeError):
        data["summary"] = {}
    return data


def save_evolution_screenshot(screenshot_id: str, data: Dict[str, Any]) -> None:
    with get_db() as conn:
        cursor = conn.cursor()
        cursor.execute(
            """
            INSERT OR REPLACE INTO evolution_screenshots (
                id, design_id, asset_id, kind, width, height, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                screenshot_id,
                data.get("design_id", ""),
                data.get("asset_id"),
                data.get("kind", "full"),
                data.get("width"),
                data.get("height"),
                data.get("created_at", datetime.utcnow().isoformat()),
            ),
        )
        conn.commit()


def list_evolution_screenshots(design_id: str) -> List[Dict[str, Any]]:
    with get_db() as conn:
        cursor = conn.cursor()
        cursor.execute(
            "SELECT * FROM evolution_screenshots WHERE design_id = ?"
            " ORDER BY created_at ASC",
            (design_id,),
        )
        return [dict(r) for r in cursor.fetchall()]


# Initialize on module load
init_db()
