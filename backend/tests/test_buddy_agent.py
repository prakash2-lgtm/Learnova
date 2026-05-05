"""
Tests for the Buddy Agent (Agent 09).

Mocks LearnovaXGraph; the real persistence happens through
update_pathway_progress which we capture and assert on.
"""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from unittest.mock import patch

import pytest

from learnovax.buddy_agent import (
    AlreadyApprovedError,
    MilestoneNotFoundError,
    OutOfOrderApprovalError,
    PathwayNotFoundError,
    WEEK_SLA_DAYS,
    _recompute_sla_compliance,
    approve_weekly_milestone,
    fetch_pending_milestones,
)


# ---- helpers --------------------------------------------------------------

def _buddy_review(week: int, entry_id: str | None = None) -> dict:
    return {
        "entry_id": entry_id or f"pe_buddy_review_w{week}",
        "week":     week,
        "title":    f"Buddy Review — End of Week {week}",
    }


def _make_pathway(
    *,
    pathway_id: str = "path_abc",
    engineer_name: str = "Alice",
    current_week: int = 1,
    statuses: dict | None = None,
    created_at: str | None = None,
) -> dict:
    payload = {
        "pathway_id":           pathway_id,
        "engineer_name":        engineer_name,
        "engineer_persona":     "Architect",
        "created_at":           created_at or datetime.now(timezone.utc).isoformat(),
        "current_week":         current_week,
        "total_resource_count": 28,
        "sla_compliance_score": 1.0,
        "weeks":                {1: [], 2: [], 3: [], 4: []},
        "buddy_reviews":        [_buddy_review(w) for w in (1, 2, 3, 4)],
    }
    if statuses:
        payload["milestone_statuses"] = statuses
    return {
        "pathway_id":           pathway_id,
        "engineer_name":        engineer_name,
        "created_at":           payload["created_at"],
        "total_resource_count": 28,
        "sla_compliance_score": 1.0,
        "current_week":         current_week,
        "payload":              json.dumps(payload),
    }


class _FakeGraph:
    """Captures both reads and writes."""
    next_pathway: dict | None = None
    progress_calls: list[dict] = []

    def __init__(self, *a, **kw): pass
    def __enter__(self): return self
    def __exit__(self, *exc): return None

    def fetch_pathway_for_engineer(self, name):
        return _FakeGraph.next_pathway

    def update_pathway_progress(
        self, pathway_id, current_week, payload, sla_compliance_score=None,
    ):
        _FakeGraph.progress_calls.append({
            "pathway_id":           pathway_id,
            "current_week":         current_week,
            "payload":              payload,
            "sla_compliance_score": sla_compliance_score,
        })


@pytest.fixture
def fake_graph():
    _FakeGraph.next_pathway = None
    _FakeGraph.progress_calls = []
    yield _FakeGraph
    _FakeGraph.next_pathway = None
    _FakeGraph.progress_calls = []


def _patch_graph():
    return patch("learnovax.buddy_agent.LearnovaXGraph", _FakeGraph)


# ============================================================ fetch_pending_milestones


def test_fetch_returns_milestones_with_default_pending_status(fake_graph) -> None:
    _FakeGraph.next_pathway = _make_pathway()
    with _patch_graph():
        out = fetch_pending_milestones("e1", "Alice")

    assert out["pathway_id"] == "path_abc"
    assert out["current_week"] == 1
    assert len(out["milestones"]) == 4
    # All start as PENDING since no status was set yet
    for m in out["milestones"]:
        assert m["status"] == "PENDING"
        assert m["approved_at"] is None
        assert m["approved_by"] is None


def test_fetch_surfaces_already_approved_status(fake_graph) -> None:
    statuses = {
        "pe_buddy_review_w1": {
            "status": "ACTIVE",
            "approved_at": "2026-05-01T12:00:00+00:00",
            "approved_by": "Buddy_01",
            "buddy_comment": "All looks good.",
            "pending_since": "2026-05-01T08:00:00+00:00",
        }
    }
    _FakeGraph.next_pathway = _make_pathway(statuses=statuses, current_week=2)
    with _patch_graph():
        out = fetch_pending_milestones("e1", "Alice")

    w1 = next(m for m in out["milestones"] if m["week"] == 1)
    assert w1["status"] == "ACTIVE"
    assert w1["approved_by"] == "Buddy_01"
    assert w1["buddy_comment"] == "All looks good."


def test_fetch_returns_next_milestone_week(fake_graph) -> None:
    _FakeGraph.next_pathway = _make_pathway(current_week=2)
    with _patch_graph():
        out = fetch_pending_milestones("e1", "Alice")
    assert out["next_milestone_week"] == 2


def test_fetch_raises_when_no_pathway_exists(fake_graph) -> None:
    _FakeGraph.next_pathway = None
    with _patch_graph():
        with pytest.raises(PathwayNotFoundError, match="no pathway"):
            fetch_pending_milestones("e1", "Ghost")


# ============================================================ approve_weekly_milestone


def test_approve_happy_path_returns_egress_with_next_unlock_date(fake_graph) -> None:
    _FakeGraph.next_pathway = _make_pathway(current_week=1)
    with _patch_graph():
        result = approve_weekly_milestone(
            "e1", "Alice", week_number=1,
            buddy_comment="Great progress on the glossary.",
            buddy_username="Buddy_01",
        )
    # Required by directive
    assert "next_unlock_date" in result
    assert result["approved_week"] == 1
    assert result["new_current_week"] == 2
    assert result["previous_current_week"] == 1
    assert result["approved_by"] == "Buddy_01"
    assert result["buddy_comment"] == "Great progress on the glossary."
    assert result["milestone_entry_id"] == "pe_buddy_review_w1"
    assert result["approval_latency_seconds"] >= 0
    assert result["is_final_milestone"] is False


def test_approve_persists_status_and_advances_current_week(fake_graph) -> None:
    _FakeGraph.next_pathway = _make_pathway(current_week=1)
    with _patch_graph():
        approve_weekly_milestone("e1", "Alice", week_number=1)

    assert len(_FakeGraph.progress_calls) == 1
    call = _FakeGraph.progress_calls[0]
    assert call["pathway_id"] == "path_abc"
    assert call["current_week"] == 2

    saved = json.loads(call["payload"])
    assert saved["current_week"] == 2
    statuses = saved["milestone_statuses"]
    assert statuses["pe_buddy_review_w1"]["status"] == "ACTIVE"
    assert "approved_at" in statuses["pe_buddy_review_w1"]


def test_approve_final_milestone_caps_current_week_at_4(fake_graph) -> None:
    """Approving Week 4 doesn't push current_week to 5."""
    _FakeGraph.next_pathway = _make_pathway(current_week=4)
    with _patch_graph():
        result = approve_weekly_milestone("e1", "Alice", week_number=4)

    assert result["new_current_week"] == 4
    assert result["is_final_milestone"] is True
    saved = json.loads(_FakeGraph.progress_calls[0]["payload"])
    assert saved["current_week"] == 4


def test_approve_refuses_out_of_order_week(fake_graph) -> None:
    """Buddy can't approve Week 3 while engineer is still on Week 1."""
    _FakeGraph.next_pathway = _make_pathway(current_week=1)
    with _patch_graph():
        with pytest.raises(OutOfOrderApprovalError, match="cannot approve"):
            approve_weekly_milestone("e1", "Alice", week_number=3)
    # Nothing should have been persisted
    assert _FakeGraph.progress_calls == []


def test_approve_refuses_already_active_milestone(fake_graph) -> None:
    statuses = {
        "pe_buddy_review_w1": {
            "status": "ACTIVE",
            "approved_at": "2026-05-01T12:00:00+00:00",
            "approved_by": "Buddy_01",
        }
    }
    # current_week is 2 because Week 1 already approved; we replay an attempt
    # at Week 1 to assert AlreadyApproved (not OutOfOrder) wins for that case.
    pw = _make_pathway(current_week=1, statuses=statuses)
    _FakeGraph.next_pathway = pw
    with _patch_graph():
        with pytest.raises(AlreadyApprovedError, match="already ACTIVE"):
            approve_weekly_milestone("e1", "Alice", week_number=1)


def test_approve_validates_week_number_in_1_to_4(fake_graph) -> None:
    _FakeGraph.next_pathway = _make_pathway()
    with _patch_graph():
        with pytest.raises(ValueError, match="week_number must be 1..4"):
            approve_weekly_milestone("e1", "Alice", week_number=5)
        with pytest.raises(ValueError):
            approve_weekly_milestone("e1", "Alice", week_number=0)


def test_approve_raises_when_pathway_missing(fake_graph) -> None:
    _FakeGraph.next_pathway = None
    with _patch_graph():
        with pytest.raises(PathwayNotFoundError):
            approve_weekly_milestone("e1", "Ghost", week_number=1)


def test_approve_raises_when_milestone_entry_not_in_manifest(fake_graph) -> None:
    """Defensive: if Pathway payload is missing the buddy_review for that week."""
    pw = _make_pathway(current_week=1)
    payload = json.loads(pw["payload"])
    payload["buddy_reviews"] = [_buddy_review(w) for w in (2, 3, 4)]   # no week 1
    pw["payload"] = json.dumps(payload)
    _FakeGraph.next_pathway = pw
    with _patch_graph():
        with pytest.raises(MilestoneNotFoundError):
            approve_weekly_milestone("e1", "Alice", week_number=1)


def test_approve_truncates_overlong_buddy_comment(fake_graph) -> None:
    _FakeGraph.next_pathway = _make_pathway()
    with _patch_graph():
        result = approve_weekly_milestone(
            "e1", "Alice", week_number=1, buddy_comment="x" * 5000,
        )
    assert len(result["buddy_comment"]) == 2000


def test_approve_strips_whitespace_from_comment(fake_graph) -> None:
    _FakeGraph.next_pathway = _make_pathway()
    with _patch_graph():
        result = approve_weekly_milestone(
            "e1", "Alice", week_number=1, buddy_comment="   solid effort   ",
        )
    assert result["buddy_comment"] == "solid effort"


def test_approve_records_approval_latency_from_pending_since(fake_graph) -> None:
    """Latency should be computed against the milestone's pending_since timestamp."""
    one_hour_ago = (datetime.now(timezone.utc) - timedelta(hours=1)).isoformat()
    statuses = {
        "pe_buddy_review_w1": {
            "status": "PENDING",
            "pending_since": one_hour_ago,
        }
    }
    _FakeGraph.next_pathway = _make_pathway(current_week=1, statuses=statuses)
    with _patch_graph():
        result = approve_weekly_milestone("e1", "Alice", week_number=1)

    # Should be approximately 3600 seconds, with a small tolerance
    assert 3500 < result["approval_latency_seconds"] < 3700


def test_approve_falls_back_to_pathway_created_at_for_latency(fake_graph) -> None:
    """If no pending_since was ever stamped, latency is measured from pathway creation."""
    created = (datetime.now(timezone.utc) - timedelta(hours=2)).isoformat()
    _FakeGraph.next_pathway = _make_pathway(current_week=1, created_at=created)
    with _patch_graph():
        result = approve_weekly_milestone("e1", "Alice", week_number=1)
    assert 7000 < result["approval_latency_seconds"] < 7300  # ~7200s


# ============================================================ observability event


def test_approve_emits_milestone_approved_event(tmp_path, monkeypatch, fake_graph) -> None:
    """Per directive: emit milestone_approved with comment, engineer_name, latency."""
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
    from learnovax import buddy_agent
    importlib.reload(buddy_agent)

    _FakeGraph.next_pathway = _make_pathway(current_week=2)
    with patch("learnovax.buddy_agent.LearnovaXGraph", _FakeGraph):
        buddy_agent.approve_weekly_milestone(
            "e1", "Alice", week_number=2,
            buddy_comment="System-logic comprehension is solid.",
        )

    events = [json.loads(l) for l in log_file.read_text().splitlines() if l.strip()]
    appr = [e for e in events if e.get("event") == "milestone_approved"]
    assert len(appr) == 1
    e = appr[0]
    # Directive-required fields
    assert e["engineer_name"] == "Alice"
    assert e["buddy_comment"] == "System-logic comprehension is solid."
    assert "approval_latency_seconds" in e
    assert e["week_number"] == 2
    assert e["new_current_week"] == 3
    assert "next_unlock_date" in e


# ============================================================ SLA recompute


def test_sla_compliance_all_pending_within_window_is_one() -> None:
    now = datetime.now(timezone.utc)
    buddy_reviews = [_buddy_review(w) for w in (1, 2, 3, 4)]
    statuses = {
        f"pe_buddy_review_w{w}": {
            "status": "PENDING",
            "pending_since": (now - timedelta(days=1)).isoformat(),
        }
        for w in (1, 2, 3, 4)
    }
    assert _recompute_sla_compliance(buddy_reviews, statuses, now) == 1.0


def test_sla_compliance_lapsed_pending_drops_score() -> None:
    now = datetime.now(timezone.utc)
    buddy_reviews = [_buddy_review(w) for w in (1, 2)]
    statuses = {
        "pe_buddy_review_w1": {
            "status": "PENDING",
            "pending_since": (now - timedelta(days=WEEK_SLA_DAYS + 1)).isoformat(),
        },
        "pe_buddy_review_w2": {
            "status": "PENDING",
            "pending_since": (now - timedelta(days=1)).isoformat(),
        },
    }
    score = _recompute_sla_compliance(buddy_reviews, statuses, now)
    assert score == 0.5


def test_sla_compliance_active_milestones_count_as_compliant() -> None:
    now = datetime.now(timezone.utc)
    buddy_reviews = [_buddy_review(w) for w in (1, 2)]
    statuses = {
        "pe_buddy_review_w1": {"status": "ACTIVE"},
        "pe_buddy_review_w2": {
            "status": "PENDING",
            "pending_since": (now - timedelta(days=WEEK_SLA_DAYS + 5)).isoformat(),
        },
    }
    score = _recompute_sla_compliance(buddy_reviews, statuses, now)
    assert score == 0.5    # one active, one lapsed


def test_sla_compliance_empty_pathway_is_one() -> None:
    score = _recompute_sla_compliance([], {}, datetime.now(timezone.utc))
    assert score == 1.0


def test_approve_updates_sla_compliance_score_in_persistence(fake_graph) -> None:
    """The SLA score on the Pathway node should be refreshed by every approval."""
    _FakeGraph.next_pathway = _make_pathway(current_week=1)
    with _patch_graph():
        approve_weekly_milestone("e1", "Alice", week_number=1)
    call = _FakeGraph.progress_calls[0]
    assert call["sla_compliance_score"] is not None
    # 1 active + 3 fresh-pending = 1.0
    assert call["sla_compliance_score"] == 1.0
