"""
Alerting System for OpenEvolve Frontend

Provides comprehensive alerting capabilities with multiple notification channels:
- In-memory alert storage
- Persistent alert storage (JSON file)
- Email notifications (via SMTP)
- Slack notifications (via webhook)
- Generic webhook notifications
- Alert aggregation and deduplication
- Alert severity levels and routing

Features:
- Alert persistence across restarts
- Multiple notification channels
- Alert history and analytics
- Alert escalation rules
- Graceful degradation when services unavailable
"""
from __future__ import annotations


import json
import logging
import smtplib
import hashlib
import threading
import time
from datetime import datetime, timedelta
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple
from dataclasses import dataclass, field, asdict
from enum import Enum
import requests
from functools import wraps


logger = logging.getLogger(__name__)


class AlertSeverity(Enum):
    """Alert severity levels."""
    INFO = "info"
    WARNING = "warning"
    ERROR = "error"
    CRITICAL = "critical"


class AlertStatus(Enum):
    """Alert status tracking."""
    OPEN = "open"
    ACKNOWLEDGED = "acknowledged"
    RESOLVED = "resolved"
    ESCALATED = "escalated"


class NotificationChannel(Enum):
    """Available notification channels."""
    EMAIL = "email"
    SLACK = "slack"
    WEBHOOK = "webhook"
    CONSOLE = "console"


@dataclass
class Alert:
    """Represents a single alert."""
    id: str
    title: str
    description: str
    severity: str
    status: str
    source: str
    component: str
    created_at: datetime
    updated_at: datetime
    acknowledged_at: Optional[datetime] = None
    resolved_at: Optional[datetime] = None
    acknowledged_by: Optional[str] = None
    resolved_by: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    tags: List[str] = field(default_factory=list)
    occurrences: int = 1
    first_seen: Optional[datetime] = None
    last_seen: Optional[datetime] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary, handling datetime serialization."""
        data = asdict(self)
        # Convert datetime objects to ISO strings
        for key, value in data.items():
            if isinstance(value, datetime):
                data[key] = value.isoformat()
        return data

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'Alert':
        """Create Alert from dictionary."""
        # Convert ISO strings back to datetime
        for key in ['created_at', 'updated_at', 'acknowledged_at', 'resolved_at', 'first_seen', 'last_seen']:
            if key in data and isinstance(data[key], str):
                try:
                    data[key] = datetime.fromisoformat(data[key])
                except (ValueError, TypeError):
                    data[key] = None
        return cls(**data)


@dataclass
class NotificationConfig:
    """Configuration for notification channels."""
    # Email configuration
    email_enabled: bool = False
    smtp_server: str = "smtp.gmail.com"
    smtp_port: int = 587
    smtp_username: str = ""
    smtp_password: str = ""
    email_from: str = ""
    email_to: List[str] = field(default_factory=list)

    # Slack configuration
    slack_enabled: bool = False
    slack_webhook_url: str = ""

    # Generic webhook configuration
    webhook_enabled: bool = False
    webhook_url: str = ""
    webhook_headers: Dict[str, str] = field(default_factory=dict)

    # Console logging
    console_enabled: bool = True

    # Alert deduplication
    deduplication_window: int = 300  # 5 minutes in seconds


class AlertStore:
    """Base class for alert storage."""

    def __init__(self, db_path: Optional[str] = None):
        """Initialize AlertStore.

        Args:
            db_path: Optional path to database file for persistent storage
        """
        self._alerts = {}
        self.db_path = db_path
        if db_path:
            # Load from database if path provided
            self._load_from_db()

    def _load_from_db(self):
        """Load alerts from database file."""
        if self.db_path and Path(self.db_path).exists():
            try:
                with open(self.db_path, 'r') as f:
                    data = json.load(f)
                    for alert_data in data:
                        alert = Alert.from_dict(alert_data)
                        self._alerts[alert.id] = alert
            except Exception as e:
                logger.warning(f"Failed to load alerts from {self.db_path}: {e}")

    def _save_to_db(self):
        """Save alerts to database file."""
        if self.db_path:
            try:
                with open(self.db_path, 'w') as f:
                    alerts_data = [alert.to_dict() for alert in self._alerts.values()]
                    json.dump(alerts_data, f, indent=2)
            except Exception as e:
                logger.error(f"Failed to save alerts to {self.db_path}: {e}")

    def save_alert(self, alert) -> bool:
        """Save an alert.

        Args:
            alert: Either an Alert object or a dict with alert data

        Returns:
            True if alert was saved successfully
        """
        # Handle both Alert objects and dicts
        if isinstance(alert, dict):
            # Create Alert from dict
            alert_id = alert.get('alert_id') or alert.get('id', str(hashlib.md5(str(alert).encode()).hexdigest()))
            alert_obj = Alert(
                id=alert_id,
                title=alert.get('title', alert.get('message', '')),
                description=alert.get('description', alert.get('message', '')),
                severity=alert.get('severity', 'info'),
                status=alert.get('status', 'open'),
                source=alert.get('source', 'unknown'),
                component=alert.get('component', 'unknown'),
                created_at=datetime.now(),
                updated_at=datetime.now(),
                metadata=alert.get('metadata', {}),
                tags=alert.get('tags', [])
            )
            alert = alert_obj

        # Default implementation using in-memory storage
        self._alerts[alert.id] = alert
        if self.db_path:
            self._save_to_db()
        return True

    def get_alert(self, alert_id: str) -> Optional[Alert]:
        """Get an alert by ID."""
        return self._alerts.get(alert_id)

    def get_all_alerts(self) -> List[Alert]:
        """Get all alerts."""
        return list(self._alerts.values())

    def update_alert(self, alert: Alert) -> bool:
        """Update an alert."""
        # Default implementation using in-memory storage
        if not hasattr(self, '_alerts'):
            self._alerts = {}
        if alert.id in self._alerts:
            self._alerts[alert.id] = alert
            return True
        return False

    def delete_alert(self, alert_id: str) -> bool:
        """Delete an alert."""
        # Default implementation using in-memory storage
        if not hasattr(self, '_alerts'):
            self._alerts = {}
        if alert_id in self._alerts:
            del self._alerts[alert_id]
            return True
        return False

    def get_alerts_by_severity(self, severity: str) -> List[Alert]:
        """Get alerts by severity."""
        # Default implementation using in-memory storage
        if not hasattr(self, '_alerts'):
            self._alerts = {}
        return [alert for alert in self._alerts.values() if alert.severity == severity]

    def get_alerts_by_component(self, component: str) -> List[Alert]:
        """Get alerts by component."""
        # Default implementation using in-memory storage
        if not hasattr(self, '_alerts'):
            self._alerts = {}
        return [alert for alert in self._alerts.values() if alert.component == component]


class InMemoryAlertStore(AlertStore):
    """In-memory alert storage with thread safety."""

    def __init__(self):
        self.alerts: Dict[str, Alert] = {}
        self.lock = threading.RLock()

    def save_alert(self, alert: Alert) -> bool:
        with self.lock:
            self.alerts[alert.id] = alert
            return True

    def get_alert(self, alert_id: str) -> Optional[Alert]:
        with self.lock:
            return self.alerts.get(alert_id)

    def get_all_alerts(self) -> List[Alert]:
        with self.lock:
            return list(self.alerts.values())

    def update_alert(self, alert: Alert) -> bool:
        with self.lock:
            if alert.id in self.alerts:
                self.alerts[alert.id] = alert
                return True
            return False

    def delete_alert(self, alert_id: str) -> bool:
        with self.lock:
            if alert_id in self.alerts:
                del self.alerts[alert_id]
                return True
            return False

    def get_alerts_by_severity(self, severity: str) -> List[Alert]:
        with self.lock:
            return [a for a in self.alerts.values() if a.severity == severity]

    def get_alerts_by_component(self, component: str) -> List[Alert]:
        with self.lock:
            return [a for a in self.alerts.values() if a.component == component]


class PersistentAlertStore(AlertStore):
    """Persistent alert storage with JSON file backend."""

    def __init__(self, storage_path: str = "alerts.json"):
        self.storage_path = Path(storage_path)
        self.in_memory_store = InMemoryAlertStore()
        self.lock = threading.RLock()
        self._load()

    def _load(self):
        """Load alerts from disk."""
        if self.storage_path.exists():
            try:
                with open(self.storage_path, 'r') as f:
                    data = json.load(f)
                for alert_data in data:
                    alert = Alert.from_dict(alert_data)
                    self.in_memory_store.alerts[alert.id] = alert
                logger.info(f"Loaded {len(self.in_memory_store.alerts)} alerts from {self.storage_path}")
            except Exception as e:
                logger.error(f"Failed to load alerts: {e}")

    def _save(self):
        """Save alerts to disk."""
        try:
            alerts = [alert.to_dict() for alert in self.in_memory_store.get_all_alerts()]
            with open(self.storage_path, 'w') as f:
                json.dump(alerts, f, indent=2, default=str)
        except Exception as e:
            logger.error(f"Failed to save alerts: {e}")

    def save_alert(self, alert: Alert) -> bool:
        result = self.in_memory_store.save_alert(alert)
        if result:
            self._save()
        return result

    def get_alert(self, alert_id: str) -> Optional[Alert]:
        return self.in_memory_store.get_alert(alert_id)

    def get_all_alerts(self) -> List[Alert]:
        return self.in_memory_store.get_all_alerts()

    def update_alert(self, alert: Alert) -> bool:
        result = self.in_memory_store.update_alert(alert)
        if result:
            self._save()
        return result

    def delete_alert(self, alert_id: str) -> bool:
        result = self.in_memory_store.delete_alert(alert_id)
        if result:
            self._save()
        return result

    def get_alerts_by_severity(self, severity: str) -> List[Alert]:
        return self.in_memory_store.get_alerts_by_severity(severity)

    def get_alerts_by_component(self, component: str) -> List[Alert]:
        return self.in_memory_store.get_alerts_by_component(component)


class NotificationService:
    """Handles sending notifications to various channels."""

    def __init__(self, config: NotificationConfig):
        self.config = config

    def send_notification(self, alert: Alert, channels: List[NotificationChannel]) -> bool:
        """Send notification through specified channels."""
        success = True

        for channel in channels:
            try:
                if channel == NotificationChannel.EMAIL and self.config.email_enabled:
                    self._send_email(alert)
                elif channel == NotificationChannel.SLACK and self.config.slack_enabled:
                    self._send_slack(alert)
                elif channel == NotificationChannel.WEBHOOK and self.config.webhook_enabled:
                    self._send_webhook(alert)
                elif channel == NotificationChannel.CONSOLE and self.config.console_enabled:
                    self._log_to_console(alert)
            except Exception as e:
                logger.error(f"Failed to send {channel.value} notification: {e}")
                success = False

        return success

    def _send_email(self, alert: Alert):
        """Send email notification."""
        if not self.config.smtp_username or not self.config.smtp_password:
            logger.warning("Email credentials not configured")
            return

        msg = MIMEMultipart('alternative')
        msg['Subject'] = f"[{alert.severity.upper()}] {alert.title}"
        msg['From'] = self.config.email_from
        msg['To'] = ', '.join(self.config.email_to)

        # Create email body
        body = f"""
Alert: {alert.title}
Severity: {alert.severity}
Component: {alert.component}
Source: {alert.source}
Description: {alert.description}
Created: {alert.created_at.isoformat()}
Tags: {', '.join(alert.tags)}
"""

        msg.attach(MIMEText(body, 'plain'))

        # Send email
        with smtplib.SMTP(self.config.smtp_server, self.config.smtp_port) as server:
            server.starttls()
            server.login(self.config.smtp_username, self.config.smtp_password)
            server.send_message(msg)

        logger.info(f"Email notification sent for alert {alert.id}")

    def _send_slack(self, alert: Alert):
        """Send Slack notification via webhook."""
        if not self.config.slack_webhook_url:
            logger.warning("Slack webhook URL not configured")
            return

        # Color mapping for severity
        colors = {
            'info': '#36a64f',
            'warning': '#ff9900',
            'error': '#ff0000',
            'critical': '#990000'
        }

        attachment = {
            'color': colors.get(alert.severity, '#808080'),
            'title': f"[{alert.severity.upper()}] {alert.title}",
            'text': alert.description,
            'fields': [
                {'title': 'Component', 'value': alert.component, 'short': True},
                {'title': 'Source', 'value': alert.source, 'short': True},
                {'title': 'Created', 'value': alert.created_at.strftime('%Y-%m-%d %H:%M:%S'), 'short': True},
                {'title': 'Occurrences', 'value': str(alert.occurrences), 'short': True},
            ],
            'footer': 'OpenEvolve Alerting System',
            'ts': int(alert.created_at.timestamp())
        }

        payload = {'attachments': [attachment]}

        response = requests.post(self.config.slack_webhook_url, json=payload)
        response.raise_for_status()

        logger.info(f"Slack notification sent for alert {alert.id}")

    def _send_webhook(self, alert: Alert):
        """Send generic webhook notification."""
        if not self.config.webhook_url:
            logger.warning("Webhook URL not configured")
            return

        payload = {
            'alert_id': alert.id,
            'title': alert.title,
            'description': alert.description,
            'severity': alert.severity,
            'status': alert.status,
            'source': alert.source,
            'component': alert.component,
            'created_at': alert.created_at.isoformat(),
            'tags': alert.tags,
            'metadata': alert.metadata
        }

        response = requests.post(
            self.config.webhook_url,
            json=payload,
            headers=self.config.webhook_headers
        )
        response.raise_for_status()

        logger.info(f"Webhook notification sent for alert {alert.id}")

    def _log_to_console(self, alert: Alert):
        """Log alert to console."""
        severity_emoji = {
            'info': 'ℹ️',
            'warning': '[WARN]',
            'error': '[FAIL]',
            'critical': '🚨'
        }
        emoji = severity_emoji.get(alert.severity, '📢')

        logger.info(
            f"{emoji} [{alert.severity.upper()}] {alert.title} "
            f"(Component: {alert.component}, Source: {alert.source})"
        )
        logger.info(f"  Description: {alert.description}")
        logger.info(f"  Tags: {', '.join(alert.tags)}")


class AlertManager:
    """
    Main alert management system.

    Features:
    - Create and track alerts
    - Alert deduplication
    - Alert escalation
    - Multi-channel notifications
    - Alert history and analytics
    """

    def __init__(
        self,
        storage: Optional[AlertStore] = None,
        notification_config: Optional[NotificationConfig] = None
    ):
        """
        Initialize alert manager.

        Args:
            storage: Alert storage backend (defaults to PersistentAlertStore)
            notification_config: Notification channel configuration
        """
        self.storage = storage or PersistentAlertStore()
        self.notification_config = notification_config or NotificationConfig()
        self.notification_service = NotificationService(self.notification_config)
        self.alert_dedup_cache: Dict[str, Tuple[Alert, datetime]] = {}

    def create_alert(
        self,
        title: str,
        description: str,
        severity: str = "warning",
        source: str = "system",
        component: str = "general",
        tags: Optional[List[str]] = None,
        metadata: Optional[Dict[str, Any]] = None,
        notify_channels: Optional[List[NotificationChannel]] = None
    ) -> Alert:
        """
        Create a new alert.

        Args:
            title: Alert title
            description: Alert description
            severity: Alert severity (info, warning, error, critical)
            source: Alert source
            component: Component that generated the alert
            tags: Optional tags for categorization
            metadata: Optional additional metadata
            notify_channels: Notification channels to use

        Returns:
            Created Alert object
        """
        alert_id = self._generate_alert_id(title, component)

        now = datetime.now()

        # Check for duplicate alert
        dedup_key = self._deduplication_key(title, component, severity)
        if dedup_key in self.alert_dedup_cache:
            existing_alert, first_seen = self.alert_dedup_cache[dedup_key]
            time_since_first = (now - first_seen).total_seconds()

            if time_since_first < self.notification_config.deduplication_window:
                # Update existing alert instead of creating new one
                existing_alert.occurrences += 1
                existing_alert.last_seen = now
                existing_alert.updated_at = now
                self.storage.update_alert(existing_alert)
                logger.info(f"Updated existing alert {existing_alert.id} (occurrence #{existing_alert.occurrences})")
                return existing_alert

        # Create new alert
        alert = Alert(
            id=alert_id,
            title=title,
            description=description,
            severity=severity,
            status=AlertStatus.OPEN.value,
            source=source,
            component=component,
            created_at=now,
            updated_at=now,
            first_seen=now,
            last_seen=now,
            tags=tags or [],
            metadata=metadata or {}
        )

        # Save alert
        self.storage.save_alert(alert)

        # Add to deduplication cache
        self.alert_dedup_cache[dedup_key] = (alert, now)

        # Send notifications
        if notify_channels:
            self.notification_service.send_notification(alert, notify_channels)
        elif self.notification_config.console_enabled:
            self.notification_service.send_notification(alert, [NotificationChannel.CONSOLE])

        logger.info(f"Created alert {alert.id}: {title}")
        return alert

    def acknowledge_alert(self, alert_id: str, acknowledged_by: str) -> bool:
        """Acknowledge an alert."""
        alert = self.storage.get_alert(alert_id)
        if not alert:
            return False

        alert.status = AlertStatus.ACKNOWLEDGED.value
        alert.acknowledged_at = datetime.now()
        alert.acknowledged_by = acknowledged_by
        alert.updated_at = datetime.now()

        return self.storage.update_alert(alert)

    def resolve_alert(self, alert_id: str, resolved_by: str) -> bool:
        """Resolve an alert."""
        alert = self.storage.get_alert(alert_id)
        if not alert:
            return False

        alert.status = AlertStatus.RESOLVED.value
        alert.resolved_at = datetime.now()
        alert.resolved_by = resolved_by
        alert.updated_at = datetime.now()

        # Remove from deduplication cache
        dedup_key = self._deduplication_key(alert.title, alert.component, alert.severity)
        self.alert_dedup_cache.pop(dedup_key, None)

        return self.storage.update_alert(alert)

    def get_alert(self, alert_id: str) -> Optional[Alert]:
        """Get alert by ID."""
        return self.storage.get_alert(alert_id)

    def get_all_alerts(
        self,
        severity: Optional[str] = None,
        component: Optional[str] = None,
        status: Optional[str] = None
    ) -> List[Alert]:
        """Get all alerts with optional filtering."""
        alerts = self.storage.get_all_alerts()

        if severity:
            alerts = [a for a in alerts if a.severity == severity]
        if component:
            alerts = [a for a in alerts if a.component == component]
        if status:
            alerts = [a for a in alerts if a.status == status]

        return sorted(alerts, key=lambda a: a.created_at, reverse=True)

    def get_alert_stats(self) -> Dict[str, Any]:
        """Get alert statistics."""
        alerts = self.storage.get_all_alerts()

        severity_counts = {}
        status_counts = {}
        component_counts = {}

        for alert in alerts:
            severity_counts[alert.severity] = severity_counts.get(alert.severity, 0) + 1
            status_counts[alert.status] = status_counts.get(alert.status, 0) + 1
            component_counts[alert.component] = component_counts.get(alert.component, 0) + 1

        return {
            'total': len(alerts),
            'by_severity': severity_counts,
            'by_status': status_counts,
            'by_component': component_counts
        }

    def _generate_alert_id(self, title: str, component: str) -> str:
        """Generate unique alert ID."""
        timestamp = datetime.now().strftime('%Y%m%d%H%M%S')
        hash_input = f"{title}:{component}:{timestamp}".encode()
        hash_suffix = hashlib.md5(hash_input).hexdigest()[:8]
        return f"alert-{timestamp}-{hash_suffix}"

    def _deduplication_key(self, title: str, component: str, severity: str) -> str:
        """Generate deduplication key for alert."""
        return f"{component}:{severity}:{title.lower()}"


# Global alert manager instance
_global_alert_manager: Optional[AlertManager] = None


def get_alert_manager(
    storage: Optional[AlertStore] = None,
    config: Optional[NotificationConfig] = None
) -> AlertManager:
    """Get or create global alert manager instance."""
    global _global_alert_manager
    if _global_alert_manager is None:
        _global_alert_manager = AlertManager(storage, config)
    return _global_alert_manager


def reset_alert_manager():
    """Reset global alert manager instance."""
    global _global_alert_manager
    _global_alert_manager = None


# =============================================================================
# ADAPTIVE MDAP ALERT HELPERS
# =============================================================================

def create_adaptive_classification_alert(
    subproblem_id: str,
    complexity_score: float,
    latency_ms: float,
    threshold_ms: float = 100.0
) -> Optional[Alert]:
    """
    Create alert for slow adaptive classification.
    
    Args:
        subproblem_id: Sub-problem ID
        complexity_score: Computed complexity score
        latency_ms: Classification latency
        threshold_ms: Alert threshold in milliseconds
        
    Returns:
        Alert if threshold exceeded, None otherwise
    """
    if latency_ms < threshold_ms:
        return None
    
    manager = get_alert_manager()
    
    severity = AlertSeverity.WARNING if latency_ms < threshold_ms * 2 else AlertSeverity.ERROR
    
    return manager.create_alert(
        title="Adaptive Classification Slow",
        description=f"Classification for {subproblem_id} took {latency_ms:.1f}ms (threshold: {threshold_ms}ms)",
        severity=severity.value,
        source="adaptive_mdap",
        component="classifier",
        tags=["adaptive_mdap", "classification", "performance"],
        metadata={
            "subproblem_id": subproblem_id,
            "complexity_score": complexity_score,
            "latency_ms": latency_ms,
            "threshold_ms": threshold_ms
        }
    )


def create_adaptive_allocation_alert(
    subproblem_id: str,
    strategy: str,
    n_agents: int,
    complexity_score: float
) -> Alert:
    """
    Create alert for adaptive resource allocation.
    
    Args:
        subproblem_id: Sub-problem ID
        strategy: Allocated strategy
        n_agents: Number of agents
        complexity_score: Complexity score
        
    Returns:
        Created alert
    """
    manager = get_alert_manager()
    
    return manager.create_alert(
        title=f"Adaptive Allocation: {strategy}",
        description=f"Allocated {n_agents} agents for {subproblem_id} (complexity: {complexity_score:.3f})",
        severity=AlertSeverity.INFO.value,
        source="adaptive_mdap",
        component="allocator",
        tags=["adaptive_mdap", "allocation", "resource"],
        metadata={
            "subproblem_id": subproblem_id,
            "strategy": strategy,
            "n_agents": n_agents,
            "complexity_score": complexity_score
        }
    )


def create_adaptive_high_complexity_alert(
    subproblem_id: str,
    complexity_score: float,
    description: str
) -> Alert:
    """
    Create alert for high complexity sub-problem.
    
    Args:
        subproblem_id: Sub-problem ID
        complexity_score: Complexity score (>0.8 is very high)
        description: Sub-problem description
        
    Returns:
        Created alert
    """
    manager = get_alert_manager()
    
    severity = AlertSeverity.WARNING if complexity_score > 0.8 else AlertSeverity.INFO
    
    return manager.create_alert(
        title="High Complexity Sub-Problem Detected",
        description=f"{subproblem_id} has complexity {complexity_score:.3f}: {description[:100]}...",
        severity=severity.value,
        source="adaptive_mdap",
        component="classifier",
        tags=["adaptive_mdap", "complexity", "high_complexity"],
        metadata={
            "subproblem_id": subproblem_id,
            "complexity_score": complexity_score,
            "description": description
        }
    )


# ---------------------------------------------------------------------------
# UPGRADES (ALERTING Next Steps): DB backend, escalation, rules DSL,
# incident aggregation, Prometheus export. Dashboard UI stays out of scope.
# ---------------------------------------------------------------------------

import re as _re
import sqlite3 as _sqlite3


class SQLiteAlertStore(AlertStore):
    """SQLite-backed alert storage (same interface as other stores)."""

    _SCHEMA = """
    CREATE TABLE IF NOT EXISTS alerts (
        id TEXT PRIMARY KEY,
        data TEXT NOT NULL
    )
    """

    def __init__(self, db_path: str = "alerts.db"):
        self.db_path = db_path
        self._local = threading.local()
        self._init_schema()

    def _conn(self) -> "_sqlite3.Connection":
        conn = getattr(self._local, "conn", None)
        if conn is None:
            conn = _sqlite3.connect(self.db_path, check_same_thread=False)
            conn.execute(self._SCHEMA)
            conn.commit()
            self._local.conn = conn
        return conn

    def _init_schema(self) -> None:
        self._conn()

    def save_alert(self, alert: Alert) -> bool:
        try:
            self._conn().execute(
                "INSERT OR REPLACE INTO alerts (id, data) VALUES (?, ?)",
                (alert.id, json.dumps(alert.to_dict())))
            self._conn().commit()
            return True
        except Exception as exc:
            logger.error("SQLite save failed: %s", exc)
            return False

    def get_alert(self, alert_id: str) -> Optional[Alert]:
        row = self._conn().execute(
            "SELECT data FROM alerts WHERE id = ?", (alert_id,)).fetchone()
        return Alert.from_dict(json.loads(row[0])) if row else None

    def get_all_alerts(self) -> List[Alert]:
        rows = self._conn().execute("SELECT data FROM alerts").fetchall()
        return [Alert.from_dict(json.loads(r[0])) for r in rows]

    def update_alert(self, alert: Alert) -> bool:
        return self.save_alert(alert)

    def delete_alert(self, alert_id: str) -> bool:
        cur = self._conn().execute("DELETE FROM alerts WHERE id = ?",
                                   (alert_id,))
        self._conn().commit()
        return cur.rowcount > 0

    def get_alerts_by_severity(self, severity: str) -> List[Alert]:
        return [a for a in self.get_all_alerts() if a.severity == severity]

    def get_alerts_by_component(self, component: str) -> List[Alert]:
        return [a for a in self.get_all_alerts() if a.component == component]


_SEVERITY_RANK = {"info": 0, "warning": 1, "error": 2, "critical": 3}
_RANK_SEVERITY = {v: k for k, v in _SEVERITY_RANK.items()}


@dataclass
class EscalationPolicy:
    """Escalate alerts of >= min_severity left open longer than after_seconds."""
    name: str = "default"
    min_severity: str = "error"
    after_seconds: float = 3600.0
    bump_to: Optional[str] = None  # e.g. error -> critical
    notify_channels: List[NotificationChannel] = field(default_factory=list)


@dataclass
class EscalationRecord:
    alert_id: str = ""
    policy: str = ""
    at: datetime = field(default_factory=datetime.now)
    from_severity: str = ""
    to_severity: str = ""


class AlertEscalator:
    """Applies EscalationPolicies to a manager's open alerts."""

    def __init__(self, policies: Optional[List[EscalationPolicy]] = None):
        self.policies = policies or [EscalationPolicy()]
        self.history: List[EscalationRecord] = []
        self._lock = threading.Lock()

    def escalate_overdue(self, manager: "AlertManager",
                         now: Optional[datetime] = None) -> List[EscalationRecord]:
        now = now or datetime.now()
        applied: List[EscalationRecord] = []
        for alert in manager.get_all_alerts():
            if alert.status not in (AlertStatus.OPEN.value,):
                continue
            age = (now - (alert.last_seen or alert.created_at)).total_seconds()
            for policy in self.policies:
                if (_SEVERITY_RANK.get(alert.severity, 0)
                        >= _SEVERITY_RANK.get(policy.min_severity, 0)
                        and age >= policy.after_seconds):
                    to_sev = policy.bump_to or alert.severity
                    record = EscalationRecord(
                        alert_id=alert.id, policy=policy.name, at=now,
                        from_severity=alert.severity, to_severity=to_sev)
                    alert.severity = to_sev
                    alert.status = AlertStatus.ESCALATED.value
                    alert.updated_at = now
                    manager.storage.update_alert(alert)
                    if policy.notify_channels:
                        manager.notification_service.send_notification(
                            alert, policy.notify_channels)
                    with self._lock:
                        self.history.append(record)
                    applied.append(record)
                    break
        return applied


# -- Rules DSL: "severity == 'critical' and (component == 'x' or occurrences > 3)"
_TOKEN_RE = _re.compile(
    r"\s*(\(|\)|==|!=|>=|<=|>|<|\band\b|\bor\b|\bnot\b"
    r"|[A-Za-z_][A-Za-z0-9_.]*|'[^']*'|\"[^\"]*\"|-?\d+(?:\.\d+)?)")


def _tokenize(rule: str) -> List[str]:
    tokens = [t for t in _TOKEN_RE.findall(rule) if t.strip()]
    if not tokens or "".join(tokens).replace(" ", "") != rule.replace(" ", ""):
        raise ValueError(f"invalid rule syntax near: {rule!r}")
    return tokens


def compile_alert_rule(rule: str):
    """Compile a small boolean DSL into a predicate over Alert objects."""
    tokens = _tokenize(rule)
    pos = [0]

    def _peek():
        return tokens[pos[0]] if pos[0] < len(tokens) else None

    def _next():
        tok = tokens[pos[0]]
        pos[0] += 1
        return tok

    def _parse_expr():
        node = _parse_term()
        while _peek() == "or":
            _next()
            rhs = _parse_term()
            node = (lambda l=node, r=rhs: lambda a: l(a) or r(a))()
        return node

    def _parse_term():
        node = _parse_factor()
        while _peek() == "and":
            _next()
            rhs = _parse_factor()
            node = (lambda l=node, r=rhs: lambda a: l(a) and r(a))()
        return node

    def _parse_factor():
        if _peek() == "not":
            _next()
            inner = _parse_factor()
            return lambda a: not inner(a)
        if _peek() == "(":
            _next()
            node = _parse_expr()
            if _next() != ")":
                raise ValueError("missing closing paren")
            return node
        return _parse_comparison()

    def _literal(tok: str):
        if (tok.startswith("'") and tok.endswith("'")) or (
                tok.startswith('"') and tok.endswith('"')):
            return tok[1:-1]
        try:
            return float(tok) if "." in tok else int(tok)
        except ValueError:
            raise ValueError(f"bad literal {tok!r}")

    def _field(alert: Alert, name: str):
        if "." in name:
            head, rest = name.split(".", 1)
            base = getattr(alert, head, None)
            if isinstance(base, dict):
                return base.get(rest)
            return getattr(base, rest, None) if base else None
        return getattr(alert, name, None)

    def _parse_comparison():
        fname = _next()
        if not _re.fullmatch(r"[A-Za-z_][A-Za-z0-9_.]*", fname):
            raise ValueError(f"expected field, got {fname!r}")
        op = _next()
        if op not in ("==", "!=", ">", ">=", "<", "<="):
            raise ValueError(f"expected operator, got {op!r}")
        value = _literal(_next())

        def _pred(alert: Alert, _f=fname, _o=op, _v=value):
            actual = _field(alert, _f)
            try:
                if _o == "==":
                    return actual == _v
                if _o == "!=":
                    return actual != _v
                if actual is None:
                    return False
                if _o == ">":
                    return actual > _v
                if _o == ">=":
                    return actual >= _v
                if _o == "<":
                    return actual < _v
                return actual <= _v
            except TypeError:
                return False
        return _pred

    try:
        pred = _parse_expr()
    except IndexError:
        raise ValueError(f"truncated rule: {rule!r}")
    if pos[0] != len(tokens):
        raise ValueError(f"trailing tokens in rule: {tokens[pos[0]:]}")
    return pred


def filter_alerts(alerts: List[Alert], rule: str) -> List[Alert]:
    """Filter alerts with the rules DSL."""
    pred = compile_alert_rule(rule)
    return [a for a in alerts if pred(a)]


# -- Incident aggregation ------------------------------------------------------

@dataclass
class Incident:
    incident_id: str = ""
    group: str = ""
    count: int = 0
    first_seen: Optional[datetime] = None
    last_seen: Optional[datetime] = None
    max_severity: str = "info"
    member_ids: List[str] = field(default_factory=list)


def aggregate_incidents(alerts: List[Alert], window_seconds: float = 3600.0,
                        group_by: str = "component") -> List[Incident]:
    """Group alerts into incidents by (group key, time window)."""
    def _key(a: Alert) -> str:
        return str(getattr(a, group_by, "unknown") or "unknown")

    buckets: Dict[tuple, List[Alert]] = {}
    for alert in sorted(alerts,
                        key=lambda a: a.first_seen or a.created_at):
        ts = (alert.first_seen or alert.created_at).timestamp()
        window = int(ts // max(window_seconds, 1))
        buckets.setdefault((_key(alert), window), []).append(alert)
    incidents = []
    for (group, window), members in buckets.items():
        sevs = [_SEVERITY_RANK.get(m.severity, 0) for m in members]
        incidents.append(Incident(
            incident_id=hashlib.md5(f"{group}:{window}".encode()).hexdigest()[:12],
            group=group, count=len(members),
            first_seen=min(m.first_seen or m.created_at for m in members),
            last_seen=max(m.last_seen or m.updated_at for m in members),
            max_severity=_RANK_SEVERITY[max(sevs)] if sevs else "info",
            member_ids=[m.id for m in members]))
    return sorted(incidents, key=lambda i: i.count, reverse=True)


# -- Prometheus export ------------------------------------------------------------

def alerts_to_prometheus(alerts: List[Alert],
                         job: str = "openevolve_alerts") -> str:
    """Render alert counts in Prometheus text exposition format."""
    by_sev: Dict[str, int] = {}
    by_status: Dict[str, int] = {}
    by_component: Dict[str, int] = {}
    for a in alerts:
        by_sev[a.severity] = by_sev.get(a.severity, 0) + 1
        by_status[a.status] = by_status.get(a.status, 0) + 1
        by_component[a.component] = by_component.get(a.component, 0) + 1
    lines = []
    for metric, groups in (("alerts_by_severity", by_sev),
                           ("alerts_by_status", by_status),
                           ("alerts_by_component", by_component)):
        label = metric.split("_")[-1].rstrip("s")
        lines.append(f"# HELP {metric} OpenEvolve alert counts.")
        lines.append(f"# TYPE {metric} gauge")
        for key, count in sorted(groups.items()):
            safe = str(key).replace('"', '_')
            lines.append(f'{metric}{{job="{job}",{label}="{safe}"}} {count}')
    return "\n".join(lines) + "\n"


__all__ = [
    'Alert',
    'AlertSeverity',
    'AlertStatus',
    'NotificationChannel',
    'NotificationConfig',
    'AlertStore',
    'InMemoryAlertStore',
    'PersistentAlertStore',
    'NotificationService',
    'AlertManager',
    'get_alert_manager',
    'reset_alert_manager',
    'SQLiteAlertStore',
    'EscalationPolicy',
    'EscalationRecord',
    'AlertEscalator',
    'compile_alert_rule',
    'filter_alerts',
    'Incident',
    'aggregate_incidents',
    'alerts_to_prometheus',
]
