"""
Tests for the notifications stub.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone

from learnovax.notifications import (
    _build_email_body,
    _format_deadline,
    send_sla_notification,
)


# --- helpers --------------------------------------------------------------

def _reload_observability_with_log_file(monkeypatch, log_file):
    """The observability logger is a module-level singleton; clear handlers
    so a fresh LEARNOVAX_LOG_FILE actually takes effect."""
    import logging as stdlib_logging
    monkeypatch.setenv("LEARNOVAX_LOG_FILE", str(log_file))
    cached = stdlib_logging.getLogger("learnovax.agent_activity")
    for h in list(cached.handlers):
        cached.removeHandler(h)
        h.close()
    import importlib
    from learnovax import observability
    importlib.reload(observability)
    from learnovax import notifications
    importlib.reload(notifications)
    return notifications


# --- helpers tests --------------------------------------------------------

def test_format_deadline_string_passthrough() -> None:
    assert _format_deadline("2026-05-10T12:00:00Z") == "2026-05-10T12:00:00Z"


def test_format_deadline_datetime_to_isoformat() -> None:
    dt = datetime(2026, 5, 10, 12, 0, tzinfo=timezone.utc)
    assert _format_deadline(dt) == dt.isoformat()


def test_format_deadline_empty_string() -> None:
    assert "(no deadline set)" in _format_deadline("")


def test_build_email_body_includes_assessment_and_deadline() -> None:
    subject, body = _build_email_body("assess_xyz", "2026-05-10T12:00:00Z")
    assert "assess_xyz" in subject
    assert "assess_xyz" in body
    assert "2026-05-10T12:00:00Z" in body
    assert "OVERDUE" in body  # body warns about the overdue flag


# --- send_sla_notification ------------------------------------------------


def test_send_sla_returns_record_with_notification_id() -> None:
    record = send_sla_notification(
        email="ops@example.com",
        assessment_id="assess_001",
        deadline="2026-05-10T12:00:00Z",
    )
    assert record["notification_id"].startswith("notif_")
    assert record["status"] == "stubbed"
    assert record["email"] == "ops@example.com"
    assert record["assessment_id"] == "assess_001"
    assert record["deadline"] == "2026-05-10T12:00:00Z"


def test_send_sla_emits_log_event(tmp_path, monkeypatch) -> None:
    """The directive: prove the trigger works by logging the email content."""
    log_file = tmp_path / "agent_activity.log"
    notifications = _reload_observability_with_log_file(monkeypatch, log_file)

    notifications.send_sla_notification(
        email="ops@example.com",
        assessment_id="assess_xyz",
        deadline="2026-05-10T12:00:00Z",
    )

    events = [json.loads(line) for line in log_file.read_text().splitlines() if line.strip()]
    sla_events = [e for e in events if e.get("event") == "sla_notification"]
    assert len(sla_events) == 1
    e = sla_events[0]
    assert e["channel"] == "email"
    assert e["to"] == "ops@example.com"
    assert e["assessment_id"] == "assess_xyz"
    assert "assess_xyz" in e["subject"]
    assert "assess_xyz" in e["body"]
    assert e["delivery_status"] == "stubbed"
    assert "notification_id" in e
    assert "queued_at" in e


def test_send_sla_handles_datetime_deadline(tmp_path, monkeypatch) -> None:
    log_file = tmp_path / "agent_activity.log"
    notifications = _reload_observability_with_log_file(monkeypatch, log_file)

    deadline_dt = datetime(2026, 6, 1, 9, 0, tzinfo=timezone.utc)
    record = notifications.send_sla_notification(
        email="ops@example.com",
        assessment_id="assess_dt",
        deadline=deadline_dt,
    )
    assert deadline_dt.isoformat() == record["deadline"]


def test_send_sla_emits_via_log_agent_activity_decorator(tmp_path, monkeypatch) -> None:
    """The function is wrapped with @log_agent_activity, so each call should
    also produce an ingress + egress pair on top of the sla_notification event."""
    log_file = tmp_path / "agent_activity.log"
    notifications = _reload_observability_with_log_file(monkeypatch, log_file)

    notifications.send_sla_notification(
        email="ops@example.com",
        assessment_id="assess_001",
        deadline="2026-05-10T12:00:00Z",
    )

    events = [json.loads(line) for line in log_file.read_text().splitlines() if line.strip()]
    decorator_events = [e for e in events if e.get("agent") == "notifications.send_sla"
                        and e.get("direction") in ("ingress", "egress")]
    # ingress + egress
    assert len(decorator_events) == 2
    directions = {e["direction"] for e in decorator_events}
    assert directions == {"ingress", "egress"}
