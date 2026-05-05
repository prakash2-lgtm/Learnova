"""
Tests for the feedback log scanner.
"""
from __future__ import annotations

import json
from pathlib import Path

from learnovax.feedback_scanner import (
    FeedbackEvent,
    audit_feedback_events,
)


# ---- helpers --------------------------------------------------------------

def _write_log(tmp_path: Path, lines: list[dict]) -> Path:
    log_file = tmp_path / "agent_activity.log"
    log_file.write_text("\n".join(json.dumps(l) for l in lines) + "\n")
    return log_file


def _unclear(answer_id, *, engagement_id="e1", user_note="vague compliance section",
             citations=None):
    return {
        "agent": "kb_chat.run", "direction": "event",
        "event": "unclear_feedback",
        "feedback_id": f"fb_{answer_id}",
        "answer_id": answer_id,
        "engagement_id": engagement_id,
        "user_note": user_note,
        "citations": citations or [{"id": "doc_x111aabbccdd", "type": "Compliance Guide", "title": "ISO 26262"}],
        "needs_action_by": "feedback_agent",
    }


def _approval(approval_id, *, engagement_id="e1", buddy_comment="solid week", week=1):
    return {
        "agent": "buddy_agent.approve_weekly_milestone", "direction": "event",
        "event": "milestone_approved",
        "approval_id": approval_id,
        "engagement_id": engagement_id,
        "engineer_name": "Alice",
        "week_number": week,
        "buddy_comment": buddy_comment,
        "approval_latency_seconds": 3600,
        "pathway_id": "path_abc",
        "previous_current_week": week,
        "new_current_week": week + 1,
    }


# ---- happy path -----------------------------------------------------------

def test_scanner_pulls_unclear_feedback_events(tmp_path: Path) -> None:
    log_file = _write_log(tmp_path, [
        _unclear("ans_001"),
        _unclear("ans_002"),
        # Unrelated event — should be filtered out
        {"event": "rag_confidence", "engagement_id": "e1", "confidence": 0.8},
    ])
    events = audit_feedback_events("e1", log_path=log_file)

    assert len(events) == 2
    for ev in events:
        assert ev.kind == "unclear_feedback"
        assert ev.engagement_id == "e1"
        assert "ans_" in ev.event_id


def test_scanner_pulls_milestone_approved_events_with_comment(tmp_path: Path) -> None:
    log_file = _write_log(tmp_path, [
        _approval("appr_001", buddy_comment="ECU diag is unclear in the Spec"),
    ])
    events = audit_feedback_events("e1", log_path=log_file)

    assert len(events) == 1
    assert events[0].kind == "milestone_approved"
    assert events[0].buddy_comment == "ECU diag is unclear in the Spec"
    assert events[0].engineer_name == "Alice"


def test_scanner_filters_milestone_approved_without_comment(tmp_path: Path) -> None:
    """Silent approvals (no buddy_comment) carry no signal worth analyzing."""
    log_file = _write_log(tmp_path, [
        _approval("appr_silent", buddy_comment=""),
        _approval("appr_silent_ws", buddy_comment="   "),
        _approval("appr_real", buddy_comment="Spec is missing some key info"),
    ])
    events = audit_feedback_events("e1", log_path=log_file)

    assert len(events) == 1
    assert events[0].event_id == "appr_real"


def test_scanner_can_include_silent_approvals_when_flag_off(tmp_path: Path) -> None:
    """For a complete audit, callers can opt to include silent approvals."""
    log_file = _write_log(tmp_path, [
        _approval("appr_silent", buddy_comment=""),
        _approval("appr_real", buddy_comment="comment"),
    ])
    events = audit_feedback_events("e1", log_path=log_file, require_buddy_comment=False)
    assert len(events) == 2


# ---- engagement filtering -----------------------------------------------

def test_scanner_filters_by_engagement_id(tmp_path: Path) -> None:
    log_file = _write_log(tmp_path, [
        _unclear("ans_e1", engagement_id="e1"),
        _unclear("ans_e2", engagement_id="e2"),
    ])
    events = audit_feedback_events("e1", log_path=log_file)
    assert len(events) == 1
    assert events[0].event_id == "ans_e1"


def test_scanner_skips_lines_without_engagement_when_filtering(tmp_path: Path) -> None:
    """Lines without engagement_id can't be safely attributed."""
    log_file = _write_log(tmp_path, [
        _unclear("ans_with_eng", engagement_id="e1"),
        {**_unclear("ans_no_eng"), "engagement_id": ""},
    ])
    events = audit_feedback_events("e1", log_path=log_file)
    assert len(events) == 1
    assert events[0].event_id == "ans_with_eng"


def test_scanner_audit_mode_returns_all(tmp_path: Path) -> None:
    """engagement_id=None is audit-everything mode."""
    log_file = _write_log(tmp_path, [
        _unclear("ans_e1", engagement_id="e1"),
        _unclear("ans_e2", engagement_id="e2"),
    ])
    events = audit_feedback_events(None, log_path=log_file)
    assert len(events) == 2


# ---- robustness ----------------------------------------------------------

def test_scanner_tolerates_malformed_lines(tmp_path: Path) -> None:
    log_file = tmp_path / "agent_activity.log"
    log_file.write_text(
        json.dumps(_unclear("ans_001")) + "\n"
        + "this is not json\n"
        + "{partially_truncated\n"
        + json.dumps(_unclear("ans_002")) + "\n"
    )
    events = audit_feedback_events("e1", log_path=log_file)
    assert len(events) == 2


def test_scanner_returns_empty_when_log_missing(tmp_path: Path) -> None:
    events = audit_feedback_events("e1", log_path=tmp_path / "does-not-exist.log")
    assert events == []


def test_scanner_skips_records_without_required_ids(tmp_path: Path) -> None:
    """unclear_feedback needs answer_id; milestone_approved needs approval_id."""
    log_file = _write_log(tmp_path, [
        # Missing answer_id and feedback_id
        {"event": "unclear_feedback", "engagement_id": "e1", "user_note": "x"},
        # Valid milestone_approved
        _approval("appr_real", buddy_comment="real comment"),
    ])
    events = audit_feedback_events("e1", log_path=log_file)
    assert len(events) == 1
    assert events[0].kind == "milestone_approved"


def test_scanner_handles_since_timestamp(tmp_path: Path) -> None:
    log_file = _write_log(tmp_path, [
        {**_unclear("ans_old"), "timestamp": "2026-04-01T00:00:00+00:00"},
        {**_unclear("ans_new"), "timestamp": "2026-05-01T00:00:00+00:00"},
    ])
    events = audit_feedback_events(
        "e1", log_path=log_file, since="2026-04-15T00:00:00+00:00",
    )
    assert len(events) == 1
    assert events[0].event_id == "ans_new"


# ---- shape ---------------------------------------------------------------

def test_feedback_event_signal_text_unifies_user_note_and_buddy_comment() -> None:
    ev_unclear = FeedbackEvent(
        kind="unclear_feedback", event_id="ans_x", raw={},
        user_note="this section is vague",
    )
    ev_buddy = FeedbackEvent(
        kind="milestone_approved", event_id="appr_x", raw={},
        buddy_comment="needs more code examples",
    )
    assert ev_unclear.signal_text == "this section is vague"
    assert ev_buddy.signal_text == "needs more code examples"


def test_feedback_event_cited_ids_extracts_from_citations() -> None:
    ev = FeedbackEvent(
        kind="unclear_feedback", event_id="ans_x", raw={},
        citations=[
            {"id": "doc_aaaa11112222", "type": "x", "title": "y"},
            {"id": "task_bbbb33334444", "type": "x", "title": "y"},
        ],
    )
    assert "doc_aaaa11112222" in ev.cited_ids
    assert "task_bbbb33334444" in ev.cited_ids
