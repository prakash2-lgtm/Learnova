"""
Tests for the Feedback Agent (Agent 11).

Mocks the scanner, RCA, and graph so the suite runs offline.
"""
from __future__ import annotations

import asyncio
import json
from unittest.mock import patch

import pytest

from learnovax.feedback_agent import run_feedback_agent
from learnovax.feedback_rca import RCAResult
from learnovax.feedback_scanner import FeedbackEvent


# ---- helpers --------------------------------------------------------------

def _ev(kind="unclear_feedback", event_id="ans_x"):
    return FeedbackEvent(kind=kind, event_id=event_id, raw={}, engagement_id="e1")


def _gap(*, source_id="doc_aaaa11112222", role="QA", severity=7,
         gap_kind="outdated_doc", summary="ISO doc outdated",
         fix="refresh sections", evidence=("ans_x",)):
    return RCAResult(
        source_id=source_id,
        anchor_role=role,
        gap_kind=gap_kind,
        severity_score=severity,
        summary=summary,
        suggested_fix=fix,
        evidence_event_ids=list(evidence),
    )


class _FakeGraph:
    add_calls: list[dict] = []
    link_doc_calls: list[dict] = []
    link_role_calls: list[dict] = []

    def __init__(self, *a, **kw): pass
    def __enter__(self): return self
    def __exit__(self, *exc): return None

    def add_knowledge_gap(self, **kw):
        _FakeGraph.add_calls.append(kw)
        return {"gap_id": kw["gap_id"], "status": "OPEN"}

    def link_gap_to_document(self, **kw):
        _FakeGraph.link_doc_calls.append(kw)

    def link_gap_to_role(self, **kw):
        _FakeGraph.link_role_calls.append(kw)


@pytest.fixture
def reset_fake_graph():
    _FakeGraph.add_calls = []
    _FakeGraph.link_doc_calls = []
    _FakeGraph.link_role_calls = []
    yield _FakeGraph
    _FakeGraph.add_calls = []
    _FakeGraph.link_doc_calls = []
    _FakeGraph.link_role_calls = []


def _run(state):
    return asyncio.run(run_feedback_agent(state))


# ---- input validation ----------------------------------------------------

def test_agent_returns_error_without_engagement_id() -> None:
    state = _run({})
    assert "error" in state
    assert "engagement_id" in state["error"]


# ---- empty path (no events) ----------------------------------------------

def test_agent_no_events_returns_zero_summary(reset_fake_graph) -> None:
    with (
        patch("learnovax.feedback_agent.audit_feedback_events", return_value=[]),
        patch("learnovax.feedback_agent.LearnovaXGraph", _FakeGraph),
    ):
        state = _run({"engagement_id": "e1"})

    assert "error" not in state
    assert state["output"]["events_scanned"] == 0
    assert state["output"]["gaps_identified"] == 0
    # No graph writes when nothing to do
    assert _FakeGraph.add_calls == []


# ---- happy path (events → RCA → persist → emit) -------------------------

def test_agent_happy_path_persists_gaps_and_links_to_doc(reset_fake_graph) -> None:
    events = [_ev("unclear_feedback", "ans_001"), _ev("milestone_approved", "appr_002")]
    gaps = [_gap()]

    with (
        patch("learnovax.feedback_agent.audit_feedback_events", return_value=events),
        patch("learnovax.feedback_agent.run_rca", return_value=gaps),
        patch("learnovax.feedback_agent.LearnovaXGraph", _FakeGraph),
    ):
        state = _run({"engagement_id": "e1"})

    assert "error" not in state
    out = state["output"]
    assert out["events_scanned"] == 2
    assert out["events_by_kind"]["unclear_feedback"] == 1
    assert out["events_by_kind"]["milestone_approved"] == 1
    assert out["gaps_identified"] == 1
    assert out["max_severity"] == 7

    # Graph add called once
    assert len(_FakeGraph.add_calls) == 1
    add = _FakeGraph.add_calls[0]
    assert add["gap_kind"] == "outdated_doc"
    assert add["severity_score"] == 7
    assert add["status"] == "OPEN"

    # Linked to the doc (since source_id starts with "doc_")
    assert len(_FakeGraph.link_doc_calls) == 1
    link = _FakeGraph.link_doc_calls[0]
    assert link["doc_id"] == "doc_aaaa11112222"
    assert link["anchor_role"] == "QA"
    # No role-link since source_id is concrete
    assert _FakeGraph.link_role_calls == []


def test_agent_links_to_role_when_no_concrete_source_id(reset_fake_graph) -> None:
    """When Claude can't pin a doc, the gap anchors to the role instead."""
    gaps = [_gap(source_id="", role="Architect")]
    with (
        patch("learnovax.feedback_agent.audit_feedback_events", return_value=[_ev()]),
        patch("learnovax.feedback_agent.run_rca", return_value=gaps),
        patch("learnovax.feedback_agent.LearnovaXGraph", _FakeGraph),
    ):
        _run({"engagement_id": "e1"})

    assert _FakeGraph.link_doc_calls == []
    assert len(_FakeGraph.link_role_calls) == 1
    assert _FakeGraph.link_role_calls[0]["role_title"] == "Architect"


def test_agent_unanchored_gap_still_persists_for_manual_triage(reset_fake_graph) -> None:
    """If neither source_id nor role, the gap node is still created."""
    gaps = [_gap(source_id="", role="")]
    with (
        patch("learnovax.feedback_agent.audit_feedback_events", return_value=[_ev()]),
        patch("learnovax.feedback_agent.run_rca", return_value=gaps),
        patch("learnovax.feedback_agent.LearnovaXGraph", _FakeGraph),
    ):
        state = _run({"engagement_id": "e1"})

    assert state["output"]["gaps_identified"] == 1
    assert len(_FakeGraph.add_calls) == 1
    assert _FakeGraph.link_doc_calls == []
    assert _FakeGraph.link_role_calls == []


def test_agent_persists_evidence_event_ids_as_json_string(reset_fake_graph) -> None:
    gaps = [_gap(evidence=("ans_001", "appr_002", "ans_003"))]
    with (
        patch("learnovax.feedback_agent.audit_feedback_events", return_value=[_ev()]),
        patch("learnovax.feedback_agent.run_rca", return_value=gaps),
        patch("learnovax.feedback_agent.LearnovaXGraph", _FakeGraph),
    ):
        _run({"engagement_id": "e1"})

    add = _FakeGraph.add_calls[0]
    decoded = json.loads(add["evidence_event_ids"])
    assert decoded == ["ans_001", "appr_002", "ans_003"]


def test_agent_severity_histogram_aggregates_correctly(reset_fake_graph) -> None:
    gaps = [
        _gap(severity=7, source_id="doc_a"),
        _gap(severity=7, source_id="doc_b"),
        _gap(severity=4, source_id="doc_c"),
    ]
    with (
        patch("learnovax.feedback_agent.audit_feedback_events", return_value=[_ev()]),
        patch("learnovax.feedback_agent.run_rca", return_value=gaps),
        patch("learnovax.feedback_agent.LearnovaXGraph", _FakeGraph),
    ):
        state = _run({"engagement_id": "e1"})

    hist = state["output"]["severity_histogram"]
    assert hist[7] == 2
    assert hist[4] == 1
    assert state["output"]["max_severity"] == 7


# ---- dry_run mode --------------------------------------------------------

def test_agent_dry_run_does_not_touch_graph(reset_fake_graph) -> None:
    with (
        patch("learnovax.feedback_agent.audit_feedback_events", return_value=[_ev()]),
        patch("learnovax.feedback_agent.run_rca", return_value=[_gap()]),
        patch("learnovax.feedback_agent.LearnovaXGraph", _FakeGraph),
    ):
        state = _run({"engagement_id": "e1", "dry_run": True})

    assert state["output"]["dry_run"] is True
    assert state["output"]["gaps_identified"] == 1
    # Graph was not touched
    assert _FakeGraph.add_calls == []
    assert _FakeGraph.link_doc_calls == []


# ---- observability ------------------------------------------------------

def test_agent_emits_content_gap_identified_event(
    tmp_path, monkeypatch, reset_fake_graph,
) -> None:
    """Per directive: content_gap_identified event with severity_score and suggested_fix."""
    import logging as stdlib_logging

    log_file = tmp_path / "agent_activity.log"
    monkeypatch.setenv("LEARNOVAX_LOG_FILE", str(log_file))
    cached = stdlib_logging.getLogger("learnovax.agent_activity")
    for h in list(cached.handlers):
        cached.removeHandler(h)
        h.close()

    import importlib
    from learnovax import observability
    importlib.reload(observability)
    from learnovax import feedback_agent
    importlib.reload(feedback_agent)

    with (
        patch("learnovax.feedback_agent.audit_feedback_events", return_value=[_ev()]),
        patch("learnovax.feedback_agent.run_rca", return_value=[_gap(severity=8)]),
        patch("learnovax.feedback_agent.LearnovaXGraph", _FakeGraph),
    ):
        asyncio.run(feedback_agent.run_feedback_agent({"engagement_id": "e1"}))

    events = [json.loads(l) for l in log_file.read_text().splitlines() if l.strip()]
    gap_events = [e for e in events if e.get("event") == "content_gap_identified"]
    assert len(gap_events) == 1
    e = gap_events[0]
    # Directive-required fields
    assert e["severity_score"] == 8
    assert e["suggested_fix"]
    assert e["needs_action_by"] == "content_steward"
    # Plus traceability
    assert "gap_id" in e
    assert "evidence_event_ids" in e


def test_agent_emits_dry_run_flag_in_event(
    tmp_path, monkeypatch, reset_fake_graph,
) -> None:
    """Dry-run events should carry dry_run=True so consumers can filter them out."""
    import logging as stdlib_logging

    log_file = tmp_path / "agent_activity.log"
    monkeypatch.setenv("LEARNOVAX_LOG_FILE", str(log_file))
    cached = stdlib_logging.getLogger("learnovax.agent_activity")
    for h in list(cached.handlers):
        cached.removeHandler(h)
        h.close()

    import importlib
    from learnovax import observability
    importlib.reload(observability)
    from learnovax import feedback_agent
    importlib.reload(feedback_agent)

    with (
        patch("learnovax.feedback_agent.audit_feedback_events", return_value=[_ev()]),
        patch("learnovax.feedback_agent.run_rca", return_value=[_gap()]),
        patch("learnovax.feedback_agent.LearnovaXGraph", _FakeGraph),
    ):
        asyncio.run(feedback_agent.run_feedback_agent({
            "engagement_id": "e1", "dry_run": True,
        }))

    events = [json.loads(l) for l in log_file.read_text().splitlines() if l.strip()]
    gap_events = [e for e in events if e.get("event") == "content_gap_identified"]
    assert all(e["dry_run"] is True for e in gap_events)
