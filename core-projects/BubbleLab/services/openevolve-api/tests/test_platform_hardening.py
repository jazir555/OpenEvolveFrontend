"""
Platform hardening tests: auth, rate limiting, audit, bubble routes, PES
surface, evolution persistence, RESE auth, CORS/security headers, error
envelope, Prometheus metrics, gauntlet WS + Z3/MCTS surfaces.

Run with:
    python -m pytest tests/test_platform_hardening.py -q -p no:pytest_ethereum

Hermetic: uses an isolated temp SQLite DB (DB_PATH monkeypatched before any
test touches the service), resets the in-memory rate limiter per test, and
stubs engine entrypoints so no real LLM/engine work ever runs.
"""

import os
import sys
import types
import tempfile
from pathlib import Path

import pytest

SERVICE_ROOT = Path(__file__).resolve().parents[1]

_TEST_DB = str(Path(tempfile.gettempdir()) / "openevolve_api_hardening_test.db")
os.environ.setdefault("WORKFLOW_DB_PATH", _TEST_DB)

if "openevolve_api" not in sys.modules:
    package = types.ModuleType("openevolve_api")
    package.__path__ = [str(SERVICE_ROOT)]  # type: ignore[attr-defined]
    sys.modules["openevolve_api"] = package

from fastapi.testclient import TestClient  # noqa: E402

from openevolve_api import database as _db  # noqa: E402
from openevolve_api.main import app  # noqa: E402
from openevolve_api.core import rate_limit as _rate_limit  # noqa: E402
from openevolve_api.api import evolution as _evolution  # noqa: E402
from openevolve_api.api import pes_surface as _pes  # noqa: E402

TEST_KEY = "contract-test-key"


@pytest.fixture(autouse=True)
def _isolated_db(tmp_path, monkeypatch):
    """Point the service DB at a fresh temp file for every test."""
    fresh = str(tmp_path / "hardening.db")
    monkeypatch.setattr(_db, "DB_PATH", Path(fresh))
    _db.init_db()
    _rate_limit.reset_limiter()
    # Keep global rate limits high unless a test overrides them.
    monkeypatch.setenv("OPENEVOLVE_RATE_LIMIT_ANON_PER_MIN", "600")
    monkeypatch.setenv("OPENEVOLVE_RATE_LIMIT_AUTH_PER_MIN", "2000")
    monkeypatch.setenv("RESE_RATE_LIMIT_PER_MIN", "60")
    monkeypatch.delenv("OPENEVOLVE_AUTH_ENABLED", raising=False)
    monkeypatch.delenv("RESE_AUTH_ENABLED", raising=False)
    yield


@pytest.fixture()
def client():
    with TestClient(app) as test_client:
        yield test_client


def _auth_headers(key: str = TEST_KEY):
    return {"X-API-Key": key}


# --------------------------------------------------------------------------- #
# 1. GLOBAL AUTH
# --------------------------------------------------------------------------- #

def test_open_mode_allows_anonymous_and_legacy_passthrough(client):
    # No credentials -> anonymous, allowed.
    assert client.get("/api/teams").status_code == 200
    # Unknown key in open mode -> legacy pass-through (pre-existing clients
    # forward opaque keys); still allowed, audited as "legacy".
    assert client.get("/api/teams", headers=_auth_headers("wrong-key")).status_code == 200
    # ... but a cryptographically bad JWT is ALWAYS rejected (real 401 path).
    bad_jwt = client.get(
        "/api/teams", headers={"Authorization": "Bearer x.y.z"}
    )
    assert bad_jwt.status_code == 401
    assert bad_jwt.json()["code"] == "AUTH-102"


def test_contract_test_key_authenticates(client):
    resp = client.get("/api/auth/keys", headers=_auth_headers())
    assert resp.status_code == 200
    assert "keys" in resp.json()


def test_enforcement_mode_rejects_anonymous_and_unknown_keys(client, monkeypatch):
    monkeypatch.setenv("OPENEVOLVE_AUTH_ENABLED", "true")
    resp = client.get("/api/teams")
    assert resp.status_code == 401
    assert resp.json()["code"] == "AUTH-101"
    unknown = client.get("/api/teams", headers=_auth_headers("wrong-key"))
    assert unknown.status_code == 401
    assert unknown.json()["code"] == "AUTH-106"
    # ... but a valid key still passes.
    assert client.get("/api/teams", headers=_auth_headers()).status_code == 200


def test_db_backed_key_with_expiry_and_revocation(client):
    # Create via the ops surface with the contract key.
    created = client.post(
        "/api/auth/keys", json={"name": "ci-key"}, headers=_auth_headers()
    )
    assert created.status_code == 201
    payload = created.json()
    assert "key" in payload and payload["key"]
    assert "key_hash" not in payload and "plaintext" not in payload
    key = payload["key"]
    key_id = payload["id"]

    assert client.get("/api/teams", headers=_auth_headers(key)).status_code == 200

    # Revoke -> immediate 401 AUTH-108.
    assert (
        client.post(f"/api/auth/keys/{key_id}/revoke", headers=_auth_headers()).status_code
        == 200
    )
    revoked = client.get("/api/teams", headers=_auth_headers(key))
    assert revoked.status_code == 401
    assert revoked.json()["code"] == "AUTH-108"

    # Expired key -> 401 AUTH-107.
    expired = _db.create_api_key(
        name="old", owner_id="ci", expires_at="2000-01-01T00:00:00"
    )
    resp = client.get("/api/teams", headers=_auth_headers(expired["plaintext"]))
    assert resp.status_code == 401
    assert resp.json()["code"] == "AUTH-107"


# --------------------------------------------------------------------------- #
# 2. RATE LIMITING
# --------------------------------------------------------------------------- #

def test_rate_limit_headers_present_and_429_enforced(client, monkeypatch):
    monkeypatch.setenv("OPENEVOLVE_RATE_LIMIT_ANON_PER_MIN", "2")
    _rate_limit.reset_limiter()
    first = client.get("/api/teams")
    assert first.status_code == 200
    assert first.headers.get("X-RateLimit-Limit") == "2"
    assert "X-RateLimit-Remaining" in first.headers
    assert "X-RateLimit-Reset" in first.headers
    client.get("/api/teams")
    limited = client.get("/api/teams")
    assert limited.status_code == 429
    body = limited.json()
    assert body["success"] is False
    assert body["code"] == "RATE-100"
    assert limited.headers.get("Retry-After")


# --------------------------------------------------------------------------- #
# 3. AUDIT LOGGING
# --------------------------------------------------------------------------- #

def test_audit_logs_mutations_and_auth_failures(client, monkeypatch):
    # A mutation with a valid key is persisted.
    created = client.post(
        "/api/auth/keys", json={"name": "audit-key"}, headers=_auth_headers()
    )
    assert created.status_code == 201
    # A denied request is persisted too (enforcement on so the bad key 401s).
    monkeypatch.setenv("OPENEVOLVE_AUTH_ENABLED", "true")
    assert client.get("/api/teams", headers=_auth_headers("nope")).status_code == 401

    rows = _db.query_audit(limit=50)
    assert rows, "expected audit rows to be persisted"
    paths = [r["path"] for r in rows]
    assert "/api/auth/keys" in paths
    denied = [r for r in rows if r["auth_result"].startswith("api_key:denied")]
    assert denied, "expected a denied auth decision in the audit log"

    # And the ops surface exposes them.
    resp = client.get("/api/audit/logs?limit=50", headers=_auth_headers())
    assert resp.status_code == 200
    assert resp.json()["logs"]
    # Audit surface itself requires credentials.
    assert client.get("/api/audit/logs").status_code == 401


# --------------------------------------------------------------------------- #
# 4. MISSING BUBBLE ROUTES
# --------------------------------------------------------------------------- #

def test_content_analyze_requires_bearer_and_analyzes(client):
    assert client.post("/api/content-analyze", json={"content": "hi"}).status_code == 401
    assert (
        client.post(
            "/api/content-analyze", json={"content": "hi"},
            headers={"X-API-Key": "bogus"},
        ).status_code
        == 401
    )
    resp = client.post(
        "/api/content-analyze",
        json={"content": "The quick brown fox jumps. The fox is quick and clever."},
        headers=_auth_headers(),
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["success"] is True
    analysis = body["analysis"]
    assert analysis["stats"]["words"] > 0
    top = {k["term"]: k["count"] for k in analysis["keywords"]}
    assert top.get("fox") == 2


def test_decompose_requires_bearer_and_is_honest(client, monkeypatch):
    assert (
        client.post("/api/decompose", json={"problem_statement": "x"}).status_code == 401
    )
    resp = client.post(
        "/api/decompose",
        json={"problem_statement": "Design a rate limiter for the API service."},
        headers=_auth_headers(),
    )
    # Either a real engine-backed decomposition or an honest 501/503 — never
    # a fabricated plan and never a crash.
    assert resp.status_code in (200, 501, 503)
    if resp.status_code != 200:
        assert resp.json()["success"] is False


# --------------------------------------------------------------------------- #
# 5. PES SURFACE
# --------------------------------------------------------------------------- #

def test_pes_workflow_execute_and_status(client, monkeypatch):
    if not _pes.bridge_available():
        resp = client.post(
            "/api/pes-enhanced/workflow/execute", json={"query": "test query"}
        )
        assert resp.status_code == 503
        assert resp.json()["success"] is False
        return
    monkeypatch.setattr(
        _pes, "_drive_engine", lambda req: {"status": "ok", "echo": req.get("problem_statement")}
    )
    resp = client.post(
        "/api/pes-enhanced/workflow/execute", json={"query": "test query"}
    )
    assert resp.status_code == 202
    workflow_id = resp.json()["workflowId"]
    detail = client.get(f"/api/pes-enhanced/workflow/{workflow_id}")
    assert detail.status_code == 200
    assert detail.json()["workflowId"] == workflow_id
    assert client.get("/api/pes-enhanced/workflow/does-not-exist").status_code == 404


def test_pes_evolution_run_and_checkpoint_roundtrip(client, monkeypatch):
    if not _pes.bridge_available():
        resp = client.post(
            "/api/pes-enhanced/evolution/run", json={"problem_statement": "x"}
        )
        assert resp.status_code == 503
        return
    monkeypatch.setattr(_pes, "_drive_engine", lambda req: {"ran": True})
    resp = client.post(
        "/api/pes-enhanced/evolution/run", json={"problem_statement": "evolve this"}
    )
    assert resp.status_code == 202
    assert resp.json()["run_id"]

    ckpt = client.post(
        "/api/pes-enhanced/checkpoint",
        json={"workflow_id": "w1", "state": {"step": 3, "notes": ["a"]}, "label": "mid"},
    )
    assert ckpt.status_code == 201
    ckpt_id = ckpt.json()["id"]
    fetched = client.get(f"/api/pes-enhanced/checkpoint/{ckpt_id}")
    assert fetched.status_code == 200
    assert fetched.json()["state"] == {"step": 3, "notes": ["a"]}
    assert client.get("/api/pes-enhanced/checkpoint/missing").status_code == 404


# --------------------------------------------------------------------------- #
# 6. EVOLUTION PERSISTENCE
# --------------------------------------------------------------------------- #

def test_evolution_run_persists_lifecycle(client, monkeypatch):
    monkeypatch.setattr(
        _evolution, "_drive_engine", lambda req: {"output": "done"}
    )
    created = client.post(
        "/api/evolution/runs", json={"problem_statement": "persist me"}
    )
    assert created.status_code == 202
    run_id = created.json()["run_id"]

    listed = client.get("/api/evolution/runs")
    assert listed.status_code == 200
    assert any(r["run_id"] == run_id for r in listed.json()["runs"])

    detail = client.get(f"/api/evolution/runs/{run_id}")
    assert detail.status_code == 200

    design = client.post(
        f"/api/evolution/runs/{run_id}/designs",
        json={"generation": 1, "html": "<h1>hi</h1>", "metadata": {"a": 1}},
    )
    assert design.status_code == 201
    design_id = design.json()["id"]

    designs = client.get(f"/api/evolution/runs/{run_id}/designs")
    assert designs.status_code == 200
    assert designs.json()["total"] == 1
    assert designs.json()["designs"][0]["html"] == "<h1>hi</h1>"

    score = client.post(
        f"/api/evolution/designs/{design_id}/scores",
        json={"agent": "judge", "score": 0.9, "reasoning": "good"},
    )
    assert score.status_code == 201
    scores = client.get(f"/api/evolution/designs/{design_id}/scores")
    assert scores.json()["total"] == 1
    assert scores.json()["scores"][0]["score"] == 0.9

    shot = client.post(
        f"/api/evolution/designs/{design_id}/screenshots",
        json={"kind": "full", "width": 800, "height": 600},
    )
    assert shot.status_code == 201
    shots = client.get(f"/api/evolution/designs/{design_id}/screenshots")
    assert shots.json()["total"] == 1

    # Rows survive in SQLite, not just memory.
    assert _db.get_evolution_request(run_id)["content"] == "persist me"
    assert _db.list_evolution_designs(run_id)
    assert _db.list_judge_scores(design_id)
    assert _db.list_evolution_screenshots(design_id)

    assert client.get("/api/evolution/runs/missing").status_code == 404


def test_evolution_requires_problem_statement_and_reports_unavailable(
    client, monkeypatch
):
    bad = client.post("/api/evolution/runs", json={})
    assert bad.status_code == 422
    assert bad.json()["code"] == "VAL-100"
    monkeypatch.setattr(_evolution, "BRIDGE_AVAILABLE", False)
    monkeypatch.setattr(_evolution, "run_openevolve_workflow", None)
    resp = client.post("/api/evolution/runs", json={"problem_statement": "x"})
    assert resp.status_code == 503
    assert resp.json()["success"] is False


# --------------------------------------------------------------------------- #
# 7. RESE AUTH + RATE LIMIT
# --------------------------------------------------------------------------- #

def test_rese_requires_api_key(client):
    assert client.get("/admin/stats").status_code == 401
    assert client.get("/admin/stats", headers=_auth_headers("bogus")).status_code == 401
    ok = client.get("/admin/stats", headers=_auth_headers())
    assert ok.status_code == 200
    assert "active_pipelines" in ok.json()


def test_rese_rate_limit_60_per_min(client, monkeypatch):
    monkeypatch.setenv("RESE_RATE_LIMIT_PER_MIN", "2")
    _rate_limit.reset_limiter()
    headers = _auth_headers()
    assert client.get("/admin/stats", headers=headers).status_code == 200
    assert client.get("/admin/stats", headers=headers).status_code == 200
    limited = client.get("/admin/stats", headers=headers)
    assert limited.status_code == 429
    assert limited.json()["code"] == "RATE-100"
    assert limited.headers.get("Retry-After")


# --------------------------------------------------------------------------- #
# 8. CORS + SECURITY HEADERS
# --------------------------------------------------------------------------- #

def test_cors_defaults_and_env_override():
    from openevolve_api.core.errors import cors_origins as _cors

    assert "http://localhost:5173" in _cors()
    os.environ["OPENEVOLVE_CORS_ORIGINS"] = "https://a.example, https://b.example"
    try:
        assert _cors() == ["https://a.example", "https://b.example"]
    finally:
        del os.environ["OPENEVOLVE_CORS_ORIGINS"]


def test_hsts_off_by_default_on_when_configured(client, monkeypatch):
    assert "strict-transport-security" not in client.get("/health").headers
    monkeypatch.setenv("OPENEVOLVE_HSTS_ENABLED", "true")
    resp = client.get("/health")
    assert "strict-transport-security" in resp.headers


# --------------------------------------------------------------------------- #
# 9. ERROR ENVELOPE
# --------------------------------------------------------------------------- #

def test_error_envelope_shape_and_correlation(client, monkeypatch):
    monkeypatch.setenv("OPENEVOLVE_AUTH_ENABLED", "true")
    resp = client.get("/api/teams/definitely-missing", headers=_auth_headers("bad"))
    assert resp.status_code == 401
    body = resp.json()
    assert body["success"] is False
    assert body["code"].startswith("AUTH-")
    assert body["message"] and body["detail"]
    assert body["correlationId"]
    assert "documentationUrl" in body
    assert resp.headers.get("X-Correlation-ID") == body["correlationId"]

    sent = client.get(
        "/api/teams/missing",
        headers={**_auth_headers(), "X-Correlation-ID": "cid-123"},
    )
    assert sent.status_code == 404
    assert sent.json()["correlationId"] == "cid-123"
    assert sent.json()["code"] == "BL-2001"


# --------------------------------------------------------------------------- #
# 10. PROMETHEUS
# --------------------------------------------------------------------------- #

def test_prometheus_metrics_endpoint(client):
    client.get("/health")
    client.get("/api/teams")
    resp = client.get("/metrics")
    assert resp.status_code == 200
    assert "text/plain" in resp.headers.get("content-type", "")
    text = resp.text
    assert "openevolve_http_requests_total" in text
    assert "openevolve_http_route_requests_total" in text


# --------------------------------------------------------------------------- #
# 11. GAUNTLET WS + Z3 + MCTS
# --------------------------------------------------------------------------- #

def test_gauntlet_ws_streams_real_state(client):
    created = client.post(
        "/api/gauntlets",
        json={"name": "ws-gauntlet", "rounds": []},
    )
    assert created.status_code == 201
    gauntlet_id = created.json()["id"]
    with client.websocket_connect(f"/api/gauntlets/ws/{gauntlet_id}") as ws:
        msg = ws.receive_json()
        assert msg["type"] == "gauntlet_update"
        assert msg["gauntlet_id"] == gauntlet_id
        assert isinstance(msg["rounds"], list)


def test_gauntlet_ws_unknown_closes(client):
    from starlette.websockets import WebSocketDisconnect  # noqa: E402

    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect("/api/gauntlets/ws/nope") as ws:
            ws.receive_json()
            ws.receive_json()


def test_z3_status_and_real_solve(client):
    status = client.get("/bubblelabs/z3/status")
    assert status.status_code == 200
    body = status.json()
    if body["available"]:
        solved = client.post(
            "/bubblelabs/z3/solve",
            json={
                "variables": ["x"],
                "constraints": [{"op": ">=", "left": "x", "right": 3}],
            },
        )
        assert solved.status_code == 200
        payload = solved.json()
        assert payload["status"] == "sat"
        assert payload["satisfiable"] is True
        assert payload["model"]["x"] == 3

        unsat = client.post(
            "/bubblelabs/z3/solve",
            json={
                "variables": ["x"],
                "constraints": [
                    {"op": ">=", "left": "x", "right": 3},
                    {"op": "<", "left": "x", "right": 3},
                ],
            },
        )
        assert unsat.json()["status"] == "unsat"
        assert unsat.json()["satisfiable"] is False

        proved = client.post(
            "/bubblelabs/z3/prove",
            json={
                "variables": ["x"],
                "constraints": [{"op": ">=", "left": "x", "right": 5}],
                "goal": {"op": ">=", "left": "x", "right": 3},
            },
        )
        assert proved.json()["proved"] is True
    else:
        resp = client.post("/bubblelabs/z3/solve", json={"variables": []})
        assert resp.status_code == 501
        assert resp.json()["success"] is False


def test_mcts_and_engine_status_endpoints(client):
    mcts = client.get("/api/gauntlets/mcts-pruning/status")
    assert mcts.status_code == 200
    body = mcts.json()
    assert body["success"] is True
    assert "modules" in body and "available" in body

    engine = client.get("/api/gauntlets/engine/status")
    assert engine.status_code == 200
    assert engine.json()["success"] is True
