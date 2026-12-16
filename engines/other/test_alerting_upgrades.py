"""Tests for alerting upgrades: SQLite store, escalation, rules DSL,
incident aggregation, Prometheus export."""
import os
import sys

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '../..'))
if _ROOT not in sys.path:
    sys.path.append(_ROOT)
from datetime import datetime, timedelta


from engines.other.alerting_system import (
    AlertManager,
    InMemoryAlertStore,
    SQLiteAlertStore,
    EscalationPolicy,
    AlertEscalator,
    compile_alert_rule,
    filter_alerts,
    aggregate_incidents,
    alerts_to_prometheus,
)


def _manager():
    return AlertManager(storage=InMemoryAlertStore())


def test_sqlite_roundtrip(tmp_path):
    store = SQLiteAlertStore(db_path=str(tmp_path / "alerts.db"))
    mgr = AlertManager(storage=store)
    a = mgr.create_alert("disk full", "root at 99%", severity="error",
                         component="storage")
    assert store.get_alert(a.id).title == "disk full"
    assert len(store.get_alerts_by_severity("error")) == 1
    assert len(store.get_alerts_by_component("storage")) == 1
    assert store.delete_alert(a.id) is True
    assert store.get_alert(a.id) is None


def test_escalation_after_timeout():
    mgr = _manager()
    a = mgr.create_alert("db down", "primary unreachable", severity="error",
                         component="db")
    a.first_seen = datetime.now() - timedelta(hours=5)
    a.last_seen = a.first_seen
    mgr.storage.update_alert(a)
    esc = AlertEscalator([EscalationPolicy(name="p1", min_severity="error",
                                           after_seconds=60,
                                           bump_to="critical")])
    applied = esc.escalate_overdue(mgr)
    assert len(applied) == 1
    updated = mgr.get_alert(a.id)
    assert updated.severity == "critical"
    assert updated.status == "escalated"


def test_escalation_skips_fresh_and_resolved():
    mgr = _manager()
    a = mgr.create_alert("blip", "transient", severity="error",
                         component="net")
    mgr.resolve_alert(a.id, "op")
    esc = AlertEscalator([EscalationPolicy(after_seconds=0)])
    assert esc.escalate_overdue(mgr) == []


def test_rules_dsl():
    mgr = _manager()
    mgr.create_alert("c1", "d", severity="critical", component="db")
    mgr.create_alert("c2", "d", severity="info", component="db")
    alerts = mgr.get_all_alerts()
    assert len(filter_alerts(alerts, "severity == 'critical'")) == 1
    assert len(filter_alerts(
        alerts, "component == 'db' and severity != 'critical'")) == 1
    assert len(filter_alerts(
        alerts, "not (severity == 'info' or severity == 'warning')")) == 1
    pred = compile_alert_rule("occurrences > 2")
    assert any(pred(a) is False for a in alerts)


def test_rules_dsl_rejects_garbage():
    import pytest
    with pytest.raises(ValueError):
        compile_alert_rule("severity ==")
    with pytest.raises(ValueError):
        compile_alert_rule("__import__('os')")


def test_incident_aggregation():
    mgr = _manager()
    for i in range(3):
        mgr.create_alert(f"same-{i}", "d", severity="warning",
                         component="api")
    incidents = aggregate_incidents(mgr.get_all_alerts(), window_seconds=3600)
    assert len(incidents) == 1
    assert incidents[0].count == 3
    assert incidents[0].group == "api"


def test_prometheus_export():
    mgr = _manager()
    mgr.create_alert("x", "d", severity="critical", component="db")
    text = alerts_to_prometheus(mgr.get_all_alerts())
    assert "alerts_by_severity" in text
    assert 'severity="critical"' in text
    assert text.endswith("\n")

