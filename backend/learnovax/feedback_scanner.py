"""
Log scanner for the Feedback Agent (Agent 11).

Scans agent_activity.log for the two event types that drive the Self-Healing
loop:
  - `unclear_feedback`  — emitted by KB Chat Agent when an engineer marks
                           an answer as Unclear.
  - `milestone_approved` — emitted by Buddy Agent on weekly approval; we
                           filter to only those carrying a non-empty
                           `buddy_comment` (silent approvals carry no
                           signal worth analyzing).

The scanner is deliberately a swap-in point: when events move to a real
bus (Kafka, Postgres LISTEN/NOTIFY, etc.), keep the function signature
stable and replace the file-walking body. Callers shouldn't care.

A note on engagement filtering: agent_activity.log carries an
`engagement_id` context field (set by `set_context()`), but it's only
populated when the calling agent wired it up. We filter on
`engagement_id` *if present* in the line; lines without it are skipped
unless `engagement_id is None` (audit-everything mode). This is the
right tradeoff — broader scans risk leaking data across engagements.
"""
from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Literal

log = logging.getLogger(__name__)

DEFAULT_LOG_PATH = os.getenv("LEARNOVAX_LOG_FILE", "agent_activity.log")

EventKind = Literal["unclear_feedback", "milestone_approved"]


@dataclass
class FeedbackEvent:
    """Normalized shape across the two event sources we ingest."""
    kind: EventKind
    event_id: str            # answer_id (Agent 04) | approval_id (Agent 09)
    raw: dict[str, Any]      # full original log line — context for the LLM

    # ---- common fields surfaced for convenience ----
    engagement_id: str = ""
    engineer_name: str = ""

    # ---- unclear_feedback specifics ----
    user_note: str = ""
    citations: list[dict[str, str]] | None = None
    answer_id: str = ""

    # ---- milestone_approved specifics ----
    buddy_comment: str = ""
    week_number: int | None = None
    pathway_id: str = ""

    @property
    def signal_text(self) -> str:
        """The free-text signal the LLM analyzes for RCA. For unclear_feedback
        it's the user_note; for milestone_approved it's the buddy_comment."""
        return self.user_note or self.buddy_comment or ""

    @property
    def cited_ids(self) -> list[str]:
        """doc_id / task_id tokens already attached to the event, if any."""
        if self.citations:
            return [c.get("id", "") for c in self.citations if c.get("id")]
        return []


def audit_feedback_events(
    engagement_id: str | None = None,
    *,
    log_path: str | Path | None = None,
    since: str | None = None,
    require_buddy_comment: bool = True,
) -> list[FeedbackEvent]:
    """
    Scan agent_activity.log and return the filtered feedback events.

    Args:
      engagement_id: If provided, only events with matching engagement_id
                     pass the filter. If None, returns events across all
                     engagements (audit-mode).
      log_path:      Path to the log file. Defaults to
                     $LEARNOVAX_LOG_FILE or "agent_activity.log".
      since:         ISO 8601 timestamp; events older than this are skipped.
                     Use the last successful run's max_seen_timestamp to
                     avoid re-processing the same events.
      require_buddy_comment:
                     When True (default), milestone_approved events without
                     a non-empty buddy_comment are filtered out. The directive
                     calls for this — silent approvals carry no signal.
    """
    path = Path(log_path or DEFAULT_LOG_PATH)
    if not path.exists():
        log.warning("audit_feedback_events: log file %s does not exist", path)
        return []

    events: list[FeedbackEvent] = []
    for line_no, line in _iter_log_lines(path):
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            # Tolerate malformed lines — log rotation can interleave partial writes.
            continue
        if not isinstance(rec, dict):
            continue

        event_kind = rec.get("event")
        if event_kind not in ("unclear_feedback", "milestone_approved"):
            continue

        # Engagement filter
        rec_eng = rec.get("engagement_id", "")
        if engagement_id is not None and rec_eng and rec_eng != engagement_id:
            continue
        if engagement_id is not None and not rec_eng:
            # Lines without an engagement_id can't be safely attributed —
            # skip when filtering to one engagement.
            continue

        # since filter
        if since and rec.get("timestamp", "") and rec["timestamp"] < since:
            continue

        ev = _parse_event(rec, event_kind)
        if ev is None:
            continue
        if event_kind == "milestone_approved" and require_buddy_comment:
            if not ev.buddy_comment.strip():
                continue
        events.append(ev)

    log.info(
        "audit_feedback_events: scanned %s, found %d events (engagement=%s)",
        path, len(events), engagement_id or "ALL",
    )
    return events


def _iter_log_lines(path: Path) -> Iterator[tuple[int, str]]:
    """Yield (line_no, line) tolerating the file disappearing mid-scan."""
    try:
        with path.open("r", encoding="utf-8") as f:
            for i, line in enumerate(f, start=1):
                line = line.strip()
                if line:
                    yield i, line
    except FileNotFoundError:
        return
    except OSError as e:
        log.warning("could not read %s: %s", path, e)
        return


def _parse_event(rec: dict[str, Any], kind: EventKind) -> FeedbackEvent | None:
    """Normalize a raw log record into a FeedbackEvent. Returns None if the
    record is missing required fields."""
    if kind == "unclear_feedback":
        answer_id = rec.get("answer_id") or rec.get("feedback_id")
        if not answer_id:
            return None
        return FeedbackEvent(
            kind="unclear_feedback",
            event_id=str(answer_id),
            raw=rec,
            engagement_id=rec.get("engagement_id", ""),
            user_note=str(rec.get("user_note", "")),
            citations=list(rec.get("citations") or []),
            answer_id=str(answer_id),
        )
    # milestone_approved
    approval_id = rec.get("approval_id") or rec.get("entry_id")
    if not approval_id:
        return None
    week = rec.get("week_number")
    try:
        week_num: int | None = int(week) if week is not None else None
    except (TypeError, ValueError):
        week_num = None
    return FeedbackEvent(
        kind="milestone_approved",
        event_id=str(approval_id),
        raw=rec,
        engagement_id=rec.get("engagement_id", ""),
        engineer_name=str(rec.get("engineer_name", "")),
        buddy_comment=str(rec.get("buddy_comment", "")),
        week_number=week_num,
        pathway_id=str(rec.get("pathway_id", "")),
    )
