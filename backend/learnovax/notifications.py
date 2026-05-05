"""
Notification stub.

For now this is a logging-only stub so the trigger path is exercised end-to-end
without an SMTP/SES/SendGrid integration. Every notification emits a
structured event into agent_activity.log with `event="sla_notification"` so the
Observability page can render a notifications timeline and the Feedback Agent
can correlate notifications with their downstream action items.

When you wire a real provider (recommend AWS SES or SendGrid for transactional
mail), keep this function signature stable — callers expect:
    send_sla_notification(email, assessment_id, deadline) -> dict[str, Any]
returning {"notification_id", "status", "email", "assessment_id"}.
"""
from __future__ import annotations

import logging
import uuid
from datetime import datetime, timezone
from typing import Any

from .observability import _emit, log_agent_activity

log = logging.getLogger(__name__)


def _format_deadline(deadline: str | datetime) -> str:
    """Coerce an ISO string or datetime into a human-readable form for the body."""
    if isinstance(deadline, datetime):
        return deadline.isoformat()
    return str(deadline) if deadline else "(no deadline set)"


def _build_email_body(assessment_id: str, deadline: str) -> tuple[str, str]:
    """Return (subject, body) for the SLA reminder email."""
    subject = f"[LearnovaX SLA] Assessment {assessment_id} awaits your review"
    body = (
        f"Hello,\n\n"
        f"Assessment {assessment_id} is pending Admin review.\n"
        f"Review deadline: {deadline}\n\n"
        f"Please log into the LearnovaX Admin console to complete the "
        f"granular one-by-one verification before the deadline. After the "
        f"deadline the assessment will be flagged OVERDUE on the "
        f"Observability page.\n\n"
        f"— LearnovaX (automated notification)\n"
    )
    return subject, body


@log_agent_activity("notifications.send_sla")
def send_sla_notification(
    email: str,
    assessment_id: str,
    deadline: str | datetime,
) -> dict[str, Any]:
    """
    Send an SLA reminder for a pending Assessment.

    Stub behavior: emits a structured `sla_notification` event into
    agent_activity.log. Returns a record with the generated notification_id
    so the caller (typically a periodic SLA-checker or the Assessment Agent)
    can correlate downstream events.

    Replace the body of this function with a real provider call when ready.
    Keep the return shape stable.
    """
    notification_id = f"notif_{uuid.uuid4().hex[:12]}"
    deadline_str = _format_deadline(deadline)
    subject, body = _build_email_body(assessment_id, deadline_str)

    _emit({
        "agent": "notifications.send_sla",
        "direction": "event",
        "event": "sla_notification",
        "notification_id": notification_id,
        "channel": "email",
        "to": email,
        "subject": subject,
        "body": body,
        "assessment_id": assessment_id,
        "deadline": deadline_str,
        "delivery_status": "stubbed",
        "queued_at": datetime.now(timezone.utc).isoformat(),
    })

    log.info(
        "SLA notification queued (stub): id=%s to=%s assessment=%s deadline=%s",
        notification_id, email, assessment_id, deadline_str,
    )
    return {
        "notification_id": notification_id,
        "status": "stubbed",
        "email": email,
        "assessment_id": assessment_id,
        "deadline": deadline_str,
    }
