"""
Tests for the Claude-powered RCA engine.
"""
from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

import pytest

from learnovax.feedback_rca import (
    RCAResult,
    VALID_GAP_KINDS,
    _gather_seen_ids,
    _validate_gaps,
    run_rca,
)
from learnovax.feedback_scanner import FeedbackEvent


# ---- helpers --------------------------------------------------------------

def _ev_unclear(event_id="ans_aaa", *, user_note="vague compliance section",
                citations=None):
    return FeedbackEvent(
        kind="unclear_feedback", event_id=event_id,
        raw={"answer_id": event_id, "user_note": user_note,
             "citations": citations or []},
        engagement_id="e1",
        user_note=user_note,
        answer_id=event_id,
        citations=citations or [
            {"id": "doc_aaaa11112222", "type": "Compliance Guide", "title": "ISO"},
        ],
    )


def _ev_buddy(event_id="appr_xxx", *, buddy_comment="ECU diag spec is outdated"):
    return FeedbackEvent(
        kind="milestone_approved", event_id=event_id,
        raw={"approval_id": event_id, "buddy_comment": buddy_comment},
        engagement_id="e1",
        engineer_name="Alice",
        buddy_comment=buddy_comment,
        week_number=2,
        pathway_id="path_demo",
    )


def _claude_msg(text: str) -> MagicMock:
    block = MagicMock()
    block.type = "text"
    block.text = text
    msg = MagicMock()
    msg.content = [block]
    return msg


def _claude_returning(text: str):
    cli = MagicMock()
    cli.messages.create = MagicMock(return_value=_claude_msg(text))
    return cli


def _well_formed_response(*, source_id="doc_aaaa11112222", role="QA",
                          gap_kind="outdated_doc", severity=7,
                          summary="ISO 26262 doc no longer reflects 2024 amendments",
                          fix="Refresh sections 4.2 and 7 against the latest amendment",
                          evidence_event_ids=None):
    return json.dumps({
        "gaps": [{
            "source_id":      source_id,
            "anchor_role":    role,
            "gap_kind":       gap_kind,
            "severity_score": severity,
            "summary":        summary,
            "suggested_fix":  fix,
            "evidence_event_ids": evidence_event_ids or ["ans_aaa"],
        }]
    })


# ---- _gather_seen_ids ----------------------------------------------------

def test_gather_seen_ids_pulls_from_citations() -> None:
    events = [_ev_unclear()]
    seen = _gather_seen_ids(events)
    assert "doc_aaaa11112222" in seen


def test_gather_seen_ids_pulls_from_user_note_text() -> None:
    events = [_ev_unclear(user_note="The doc_bbbb55556666 is wrong")]
    seen = _gather_seen_ids(events)
    assert "doc_bbbb55556666" in seen


def test_gather_seen_ids_pulls_from_buddy_comment() -> None:
    events = [_ev_buddy(buddy_comment="task_cccc77778888 has stale acceptance criteria")]
    seen = _gather_seen_ids(events)
    assert "task_cccc77778888" in seen


# ---- _validate_gaps ------------------------------------------------------

def test_validator_accepts_well_formed_response() -> None:
    raw = _well_formed_response()
    gaps, err = _validate_gaps(raw, [_ev_unclear()])
    assert err is None
    assert len(gaps) == 1
    g = gaps[0]
    assert g.source_id == "doc_aaaa11112222"
    assert g.severity_score == 7
    assert g.gap_kind == "outdated_doc"


def test_validator_drops_fabricated_source_ids() -> None:
    """Claude can't invent doc_ids that didn't appear in the events."""
    raw = _well_formed_response(source_id="doc_fabricated_99999999")
    gaps, _ = _validate_gaps(raw, [_ev_unclear()])
    assert len(gaps) == 1
    assert gaps[0].source_id == ""        # blanked out


def test_validator_normalizes_invalid_gap_kind() -> None:
    raw = _well_formed_response(gap_kind="totally_made_up_kind")
    gaps, _ = _validate_gaps(raw, [_ev_unclear()])
    assert gaps[0].gap_kind == "ambiguous_doc"


def test_validator_blanks_invalid_role() -> None:
    raw = _well_formed_response(role="ChiefBeliever")
    gaps, _ = _validate_gaps(raw, [_ev_unclear()])
    assert gaps[0].anchor_role == ""


def test_validator_drops_severity_out_of_range() -> None:
    raw = _well_formed_response(severity=11)
    gaps, err = _validate_gaps(raw, [_ev_unclear()])
    assert gaps == []
    assert "no valid gaps" in err


def test_validator_truncates_oversized_text_fields() -> None:
    big_summary = "x" * 1000
    big_fix = "y" * 1000
    raw = _well_formed_response(summary=big_summary, fix=big_fix)
    gaps, _ = _validate_gaps(raw, [_ev_unclear()])
    assert len(gaps[0].summary) == 200
    assert len(gaps[0].suggested_fix) == 500


def test_validator_drops_evidence_ids_not_in_batch() -> None:
    """Cross-reference evidence_event_ids against the actual events."""
    raw = _well_formed_response(evidence_event_ids=["ans_aaa", "ans_fabricated"])
    gaps, _ = _validate_gaps(raw, [_ev_unclear("ans_aaa")])
    assert "ans_aaa" in gaps[0].evidence_event_ids
    assert "ans_fabricated" not in gaps[0].evidence_event_ids


def test_validator_drops_entry_without_summary() -> None:
    raw = json.dumps({"gaps": [{
        "source_id": "doc_aaaa11112222", "anchor_role": "QA",
        "gap_kind": "outdated_doc", "severity_score": 5,
        "summary": "", "suggested_fix": "do something",
        "evidence_event_ids": ["ans_aaa"],
    }]})
    gaps, err = _validate_gaps(raw, [_ev_unclear()])
    assert gaps == []


def test_validator_returns_decode_error_on_malformed_json() -> None:
    gaps, err = _validate_gaps("not json {{", [_ev_unclear()])
    assert gaps == []
    assert "JSONDecodeError" in err


def test_validator_handles_missing_gaps_key() -> None:
    gaps, err = _validate_gaps(json.dumps({"other": "stuff"}), [_ev_unclear()])
    assert gaps == []
    assert "missing or non-list" in err


# ---- run_rca orchestration -----------------------------------------------

def test_run_rca_returns_empty_for_empty_input() -> None:
    """No API call when no events to analyze."""
    out = run_rca([])
    assert out == []


def test_run_rca_calls_claude_and_returns_validated_gaps() -> None:
    raw = _well_formed_response()
    fake = _claude_returning(raw)
    with patch("learnovax.feedback_rca._claude_client", return_value=fake):
        out = run_rca([_ev_unclear()])
    assert len(out) == 1
    assert out[0].source_id == "doc_aaaa11112222"
    fake.messages.create.assert_called_once()


def test_run_rca_returns_inconclusive_placeholder_when_validation_fails() -> None:
    """Claude returned text but nothing parseable — surface a soft fallback."""
    fake = _claude_returning("garbage that won't parse")
    with patch("learnovax.feedback_rca._claude_client", return_value=fake):
        out = run_rca([_ev_unclear()])
    assert len(out) == 1
    assert out[0].severity_score == 3
    assert "Evidence inconclusive" in out[0].summary


def test_run_rca_returns_placeholder_on_anthropic_error() -> None:
    """If ANTHROPIC_API_KEY isn't set or call fails, surface a placeholder."""
    with patch("learnovax.feedback_rca._claude_client",
               side_effect=RuntimeError("no api key")):
        out = run_rca([_ev_unclear()])
    assert len(out) == 1
    assert out[0].severity_score == 3
    assert "claude_error" in out[0].suggested_fix


def test_run_rca_collapses_multiple_events_into_one_gap() -> None:
    """Multiple events about the same artifact should produce one gap."""
    raw = json.dumps({"gaps": [{
        "source_id":      "doc_aaaa11112222",
        "anchor_role":    "QA",
        "gap_kind":       "outdated_doc",
        "severity_score": 6,
        "summary":        "Spec not updated for new requirement",
        "suggested_fix":  "Refresh against latest amendment",
        "evidence_event_ids": ["ans_aaa", "appr_xxx"],
    }]})
    fake = _claude_returning(raw)
    events = [_ev_unclear("ans_aaa"), _ev_buddy("appr_xxx")]
    with patch("learnovax.feedback_rca._claude_client", return_value=fake):
        out = run_rca(events)
    assert len(out) == 1
    assert set(out[0].evidence_event_ids) == {"ans_aaa", "appr_xxx"}
