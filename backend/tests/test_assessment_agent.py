"""
Tests for the Assessment Agent (Agent 06).

Mocks LearnovaXGraph, the synthesizer, and the SLA notification stub.
"""
from __future__ import annotations

import asyncio
import json
from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock, patch

import pytest

from learnovax.assessment_agent import (
    NUM_DEBUG_TASKS,
    NUM_MCQS,
    SLA_HOURS,
    publish_assessment,
    run_assessment_agent,
    update_assessment_question,
)
from learnovax.assessment_synth import QuestionSynthResult


# ---- helpers --------------------------------------------------------------

def _mcq(*, sids, multi_hop=False):
    return {
        "question": "What does the spec require for X?",
        "options": {"A": "a", "B": "b", "C": "c", "D": "d"},
        "correct": "A",
        "explanation": "Per the spec.",
        "difficulty": "Medium",
        "multi_hop": multi_hop,
        "source_ids": sids,
    }


def _debug(*, sids):
    return {
        "title": "Find the bug",
        "language": "python",
        "snippet": "def f(): return 1/0",
        "flaw_description": "div by zero",
        "suggested_fix": "guard the divisor",
        "difficulty": "Medium",
        "source_ids": sids,
    }


def _make_synth_result():
    """Full synth result with 10 MCQs (3 multi-hop) + 2 debug tasks."""
    mcqs = (
        [_mcq(sids=["doc_aaa", "task_aaa"], multi_hop=True) for _ in range(3)]
        + [_mcq(sids=["doc_bbb"]) for _ in range(7)]
    )
    return QuestionSynthResult(
        mcqs=mcqs,
        debug_tasks=[_debug(sids=["doc_aaa"]), _debug(sids=["task_aaa"])],
        source="ollama",
        latency_ms=120.0,
    )


def _seeds():
    """Standard set of seed data for the agent's retrieve stage."""
    return {
        "engineer":   {"name": "Alice", "persona": "Architect", "experience": 8, "is_locked": False},
        "skill_gaps": [{"skill": "AUTOSAR", "category": "Industrial Standard"}],
        "documents":  [
            {"doc_id": "doc_aaa", "type": "Feature Spec", "title": "X", "content": "..."},
            {"doc_id": "doc_bbb", "type": "Compliance Guide", "title": "Y", "content": "..."},
        ],
        "tasks": [
            {"task_id": "task_aaa", "issue_type": "Bug", "title": "Fix it",
             "description": "...", "status": "To Do", "priority": "High"},
        ],
        "admin": {
            "username": "Buddy_01",
            "email": "ops-lead@cognite.com",
            "notification_prefs": "{}",
        },
    }


# ---- input validation -----------------------------------------------------

def test_agent_returns_error_without_engagement_id() -> None:
    state = asyncio.run(run_assessment_agent({"engineer_name": "Alice"}))
    assert "error" in state
    assert "engagement_id" in state["error"]


def test_agent_returns_error_without_engineer_name() -> None:
    state = asyncio.run(run_assessment_agent({"engagement_id": "e1"}))
    assert "error" in state
    assert "engineer_name" in state["error"]


def test_agent_returns_error_when_engineer_missing() -> None:
    """Graph reports the engineer doesn't exist → agent surfaces a clean error."""
    with (
        patch("learnovax.assessment_agent._gather_seeds",
              side_effect=LookupError("Engineer 'Ghost' not found in engagement e1")),
    ):
        state = asyncio.run(run_assessment_agent({
            "engagement_id": "e1", "engineer_name": "Ghost",
        }))
    assert "error" in state
    assert "Ghost" in state["error"]


def test_agent_returns_error_when_no_source_artifacts() -> None:
    seeds = _seeds()
    seeds["documents"] = []
    seeds["tasks"] = []
    with patch("learnovax.assessment_agent._gather_seeds", return_value=seeds):
        state = asyncio.run(run_assessment_agent({
            "engagement_id": "e1", "engineer_name": "Alice",
        }))
    assert "error" in state
    assert "no source artifacts" in state["error"]


# ---- happy path -----------------------------------------------------------

def test_agent_happy_path_returns_pending_assessment() -> None:
    seeds = _seeds()
    synth = _make_synth_result()

    persisted: dict = {}
    notification = {
        "notification_id": "notif_xyz", "status": "stubbed",
        "email": "ops-lead@cognite.com", "assessment_id": "...",
        "deadline": "...",
    }

    def fake_persist(eng, base, aid, name, ps, rd, payload_json):
        persisted.update({
            "assessment_id": aid, "engineer_name": name,
            "pending_since": ps, "review_deadline": rd,
            "payload": payload_json,
        })

    with (
        patch("learnovax.assessment_agent._gather_seeds", return_value=seeds),
        patch("learnovax.assessment_agent.synthesize_questions", return_value=synth),
        patch("learnovax.assessment_agent._persist_assessment", side_effect=fake_persist),
        patch("learnovax.assessment_agent.send_sla_notification", return_value=notification),
    ):
        state = asyncio.run(run_assessment_agent({
            "engagement_id": "e1", "engineer_name": "Alice",
        }))

    assert "error" not in state, state.get("error")
    out = state["output"]

    assert out["assessment_id"].startswith("assess_")
    assert out["status"] == "PENDING"
    assert out["persona"] == "Architect"
    assert out["difficulty"] == "High"           # Architect → High
    assert out["engineer_name"] == "Alice"

    # Assessment was persisted with the right id and payload
    assert persisted["assessment_id"] == out["assessment_id"]
    assert persisted["engineer_name"] == "Alice"
    payload = json.loads(persisted["payload"])
    assert len(payload["mcqs"]) == NUM_MCQS
    assert len(payload["debug_tasks"]) == NUM_DEBUG_TASKS

    # Summary surfaces multi-hop + traceability
    s = out["summary"]
    assert s["mcq_count"] == NUM_MCQS
    assert s["debug_task_count"] == NUM_DEBUG_TASKS
    assert s["multi_hop_count"] == 3
    assert s["multi_hop_floor_met"] is True

    # Source IDs union
    assert set(out["question_source_ids"]) == {"doc_aaa", "doc_bbb", "task_aaa"}


def test_agent_review_deadline_is_5_hours_in_future() -> None:
    seeds = _seeds()
    synth = _make_synth_result()
    with (
        patch("learnovax.assessment_agent._gather_seeds", return_value=seeds),
        patch("learnovax.assessment_agent.synthesize_questions", return_value=synth),
        patch("learnovax.assessment_agent._persist_assessment", return_value=None),
        patch("learnovax.assessment_agent.send_sla_notification",
              return_value={"notification_id": "n1"}),
    ):
        state = asyncio.run(run_assessment_agent({
            "engagement_id": "e1", "engineer_name": "Alice",
        }))

    pending = datetime.fromisoformat(state["output"]["pending_since"])
    deadline = datetime.fromisoformat(state["output"]["review_deadline"])
    delta = deadline - pending
    # Allow a tiny epsilon for clock skew between the two now() calls
    assert abs(delta.total_seconds() - SLA_HOURS * 3600) < 1.0


def test_agent_sla_hours_can_be_overridden() -> None:
    seeds = _seeds()
    synth = _make_synth_result()
    with (
        patch("learnovax.assessment_agent._gather_seeds", return_value=seeds),
        patch("learnovax.assessment_agent.synthesize_questions", return_value=synth),
        patch("learnovax.assessment_agent._persist_assessment", return_value=None),
        patch("learnovax.assessment_agent.send_sla_notification",
              return_value={"notification_id": "n1"}),
    ):
        state = asyncio.run(run_assessment_agent({
            "engagement_id": "e1", "engineer_name": "Alice", "sla_hours": 24,
        }))

    pending = datetime.fromisoformat(state["output"]["pending_since"])
    deadline = datetime.fromisoformat(state["output"]["review_deadline"])
    assert abs((deadline - pending).total_seconds() - 24 * 3600) < 1.0


def test_agent_calls_sla_notification_with_admin_email_and_deadline() -> None:
    seeds = _seeds()
    synth = _make_synth_result()
    captured = {}

    def fake_send(email, assessment_id, deadline):
        captured.update({"email": email, "aid": assessment_id, "deadline": deadline})
        return {"notification_id": "notif_x", "status": "stubbed",
                "email": email, "assessment_id": assessment_id, "deadline": deadline}

    with (
        patch("learnovax.assessment_agent._gather_seeds", return_value=seeds),
        patch("learnovax.assessment_agent.synthesize_questions", return_value=synth),
        patch("learnovax.assessment_agent._persist_assessment", return_value=None),
        patch("learnovax.assessment_agent.send_sla_notification", side_effect=fake_send),
    ):
        asyncio.run(run_assessment_agent({
            "engagement_id": "e1", "engineer_name": "Alice",
        }))

    assert captured["email"] == "ops-lead@cognite.com"
    assert captured["aid"].startswith("assess_")


def test_agent_skips_sla_when_no_admin_present() -> None:
    seeds = _seeds()
    seeds["admin"] = None
    synth = _make_synth_result()

    with (
        patch("learnovax.assessment_agent._gather_seeds", return_value=seeds),
        patch("learnovax.assessment_agent.synthesize_questions", return_value=synth),
        patch("learnovax.assessment_agent._persist_assessment", return_value=None),
        patch("learnovax.assessment_agent.send_sla_notification") as mock_send,
    ):
        state = asyncio.run(run_assessment_agent({
            "engagement_id": "e1", "engineer_name": "Alice",
        }))

    mock_send.assert_not_called()
    assert state["output"]["sla_notification"]["status"] == "skipped"


def test_agent_continues_when_sla_notification_fails() -> None:
    """SLA failure shouldn't fail the whole assessment — it's surfaced in output."""
    seeds = _seeds()
    synth = _make_synth_result()

    with (
        patch("learnovax.assessment_agent._gather_seeds", return_value=seeds),
        patch("learnovax.assessment_agent.synthesize_questions", return_value=synth),
        patch("learnovax.assessment_agent._persist_assessment", return_value=None),
        patch("learnovax.assessment_agent.send_sla_notification",
              side_effect=RuntimeError("smtp down")),
    ):
        state = asyncio.run(run_assessment_agent({
            "engagement_id": "e1", "engineer_name": "Alice",
        }))

    assert "error" not in state
    assert state["output"]["sla_notification"]["status"] == "failed"
    assert "smtp down" in state["output"]["sla_notification"]["error"]


# ---- observability event --------------------------------------------------

def test_agent_emits_traceability_event_with_question_source_ids(
    tmp_path, monkeypatch,
) -> None:
    """The directive: log Question_Source_IDs for traceability."""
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
    from learnovax import assessment_agent
    importlib.reload(assessment_agent)

    seeds = _seeds()
    synth = _make_synth_result()
    with (
        patch("learnovax.assessment_agent._gather_seeds", return_value=seeds),
        patch("learnovax.assessment_agent.synthesize_questions", return_value=synth),
        patch("learnovax.assessment_agent._persist_assessment", return_value=None),
        patch("learnovax.assessment_agent.send_sla_notification",
              return_value={"notification_id": "n1"}),
    ):
        asyncio.run(assessment_agent.run_assessment_agent({
            "engagement_id": "e1", "engineer_name": "Alice",
        }))

    events = [json.loads(line) for line in log_file.read_text().splitlines() if line.strip()]
    synth_events = [e for e in events if e.get("event") == "assessment_synthesized"]
    assert len(synth_events) == 1
    e = synth_events[0]
    assert "question_source_ids" in e
    assert set(e["question_source_ids"]) == {"doc_aaa", "doc_bbb", "task_aaa"}
    assert e["multi_hop_count"] == 3
    assert e["multi_hop_floor_met"] is True


# ============================================================ Admin overrides


class _FakeGraphForAdmin:
    """In-memory graph stand-in that supports the admin-override methods."""

    def __init__(self, *a, **kw):
        # Test installs the assessment record before constructing
        self._record = _FakeGraphForAdmin._next_record
        self._payload_json = _FakeGraphForAdmin._next_payload
        self._status = self._record["status"]

    def __enter__(self): return self
    def __exit__(self, *exc): return None

    def fetch_assessment(self, aid):
        if self._record is None or self._record.get("assessment_id") != aid:
            return None
        return {
            **self._record,
            "status": self._status,
            "payload": self._payload_json,
        }

    def update_assessment_payload(self, aid, payload):
        self._payload_json = payload
        # mirror back so tests can read the latest
        _FakeGraphForAdmin._last_payload = payload

    def update_assessment_status(self, aid, status):
        self._status = status
        _FakeGraphForAdmin._last_status = status

    # Class-level slots so each test can prime the next instance
    _next_record: dict | None = None
    _next_payload: str = "{}"
    _last_payload: str = "{}"
    _last_status: str = ""


def _prime_fake_graph(record, payload):
    _FakeGraphForAdmin._next_record = record
    _FakeGraphForAdmin._next_payload = payload
    _FakeGraphForAdmin._last_payload = payload
    _FakeGraphForAdmin._last_status = record["status"]


def test_update_assessment_question_edits_mcq_in_place() -> None:
    record = {"assessment_id": "assess_xyz", "status": "PENDING",
              "engineer_name": "Alice", "pending_since": "", "review_deadline": ""}
    initial = {"mcqs": [_mcq(sids=["doc_aaa"]) for _ in range(3)],
               "debug_tasks": [_debug(sids=["doc_aaa"])]}
    _prime_fake_graph(record, json.dumps(initial))

    with patch("learnovax.assessment_agent.LearnovaXGraph", _FakeGraphForAdmin):
        result = update_assessment_question(
            engagement_id="e1",
            assessment_id="assess_xyz",
            question_kind="mcq",
            index=1,
            updates={"question": "Edited question?", "correct": "C"},
        )

    assert result["question"] == "Edited question?"
    assert result["correct"] == "C"
    assert result["edited_by_admin"] is True
    # Other questions untouched
    saved = json.loads(_FakeGraphForAdmin._last_payload)
    assert saved["mcqs"][0]["question"] == "What does the spec require for X?"
    assert saved["mcqs"][1]["question"] == "Edited question?"


def test_update_assessment_question_silently_drops_unknown_fields() -> None:
    record = {"assessment_id": "assess_xyz", "status": "PENDING",
              "engineer_name": "Alice", "pending_since": "", "review_deadline": ""}
    initial = {"mcqs": [_mcq(sids=["doc_aaa"])], "debug_tasks": [_debug(sids=["doc_aaa"])]}
    _prime_fake_graph(record, json.dumps(initial))

    with patch("learnovax.assessment_agent.LearnovaXGraph", _FakeGraphForAdmin):
        result = update_assessment_question(
            engagement_id="e1", assessment_id="assess_xyz",
            question_kind="mcq", index=0,
            updates={"question": "OK", "evil_field": "should be dropped"},
        )

    assert "evil_field" not in result
    assert result["question"] == "OK"


def test_update_assessment_question_rejects_invalid_kind() -> None:
    with pytest.raises(ValueError, match="question_kind"):
        update_assessment_question(
            engagement_id="e1", assessment_id="x",
            question_kind="something_else", index=0, updates={},
        )


def test_update_assessment_question_raises_on_unknown_assessment() -> None:
    _prime_fake_graph(
        {"assessment_id": "actual", "status": "PENDING", "engineer_name": "Alice",
         "pending_since": "", "review_deadline": ""},
        "{}",
    )
    with patch("learnovax.assessment_agent.LearnovaXGraph", _FakeGraphForAdmin):
        with pytest.raises(LookupError, match="not found"):
            update_assessment_question(
                engagement_id="e1", assessment_id="missing",
                question_kind="mcq", index=0, updates={"question": "x"},
            )


def test_update_assessment_question_raises_on_index_out_of_range() -> None:
    record = {"assessment_id": "assess_xyz", "status": "PENDING",
              "engineer_name": "Alice", "pending_since": "", "review_deadline": ""}
    payload = {"mcqs": [_mcq(sids=["doc_aaa"])], "debug_tasks": [_debug(sids=["doc_aaa"])]}
    _prime_fake_graph(record, json.dumps(payload))

    with patch("learnovax.assessment_agent.LearnovaXGraph", _FakeGraphForAdmin):
        with pytest.raises(LookupError, match="out of range"):
            update_assessment_question(
                engagement_id="e1", assessment_id="assess_xyz",
                question_kind="mcq", index=99, updates={"question": "x"},
            )


def test_publish_assessment_flips_pending_to_active() -> None:
    record = {"assessment_id": "assess_xyz", "status": "PENDING",
              "engineer_name": "Alice", "pending_since": "", "review_deadline": ""}
    _prime_fake_graph(record, "{}")

    with patch("learnovax.assessment_agent.LearnovaXGraph", _FakeGraphForAdmin):
        result = publish_assessment(engagement_id="e1", assessment_id="assess_xyz")

    assert result["status"] == "ACTIVE"
    assert result["changed"] is True
    assert _FakeGraphForAdmin._last_status == "ACTIVE"


def test_publish_assessment_is_idempotent_when_already_active() -> None:
    record = {"assessment_id": "assess_xyz", "status": "ACTIVE",
              "engineer_name": "Alice", "pending_since": "", "review_deadline": ""}
    _prime_fake_graph(record, "{}")

    with patch("learnovax.assessment_agent.LearnovaXGraph", _FakeGraphForAdmin):
        result = publish_assessment(engagement_id="e1", assessment_id="assess_xyz")

    assert result["status"] == "ACTIVE"
    assert result["changed"] is False


def test_publish_assessment_refuses_overdue_status() -> None:
    record = {"assessment_id": "assess_xyz", "status": "OVERDUE",
              "engineer_name": "Alice", "pending_since": "", "review_deadline": ""}
    _prime_fake_graph(record, "{}")

    with patch("learnovax.assessment_agent.LearnovaXGraph", _FakeGraphForAdmin):
        with pytest.raises(ValueError, match="cannot publish from status"):
            publish_assessment(engagement_id="e1", assessment_id="assess_xyz")


def test_publish_assessment_refuses_unknown_assessment() -> None:
    _prime_fake_graph(
        {"assessment_id": "real", "status": "PENDING", "engineer_name": "Alice",
         "pending_since": "", "review_deadline": ""},
        "{}",
    )
    with patch("learnovax.assessment_agent.LearnovaXGraph", _FakeGraphForAdmin):
        with pytest.raises(LookupError, match="not found"):
            publish_assessment(engagement_id="e1", assessment_id="ghost")


# ---- technical_asset top-up in _gather_seeds -----------------------------

def test_gather_seeds_tops_up_technical_assets_when_missing() -> None:
    """If the persona-relevance pass missed all technical_assets, the agent
    should top them up so debug tasks have raw material."""
    from learnovax.assessment_agent import _gather_seeds

    code_doc = {
        "doc_id": "doc_code_x", "type": "technical_asset",
        "title": "Diag Handler", "filename": "diag.cpp",
        "content": "void handle() {}",
    }
    spec_doc = {
        "doc_id": "doc_spec_x", "type": "Feature Spec",
        "title": "Spec", "content": "body",
    }

    class _FakeG:
        def __enter__(self): return self
        def __exit__(self, *exc): return None
        def fetch_engineer(self, name):
            return {"name": "Alice", "persona": "QA", "experience": 3, "is_locked": False}
        def engineer_skill_gap(self, name):
            return []
        def fetch_relevant_documents(self, name, min_relevance, limit):
            # Persona-relevance pass returns ONLY a non-code doc
            return [spec_doc]
        def list_documents_by_type(self, type_, limit):
            assert type_ == "technical_asset"
            return [code_doc]
        @property
        def conn(self):
            class _Conn:
                def execute(self, q, p):
                    class _R:
                        def has_next(self): return False
                        def get_next(self): return None
                        def get_column_names(self): return []
                    return _R()
            return _Conn()
        def get_admin_for_engagement(self, eid):
            return {"username": "Buddy_01", "email": "x@x.com"}

    with patch("learnovax.assessment_agent.LearnovaXGraph", return_value=_FakeG()):
        seeds = _gather_seeds("e1", "Alice", "/tmp")

    doc_ids = [d["doc_id"] for d in seeds["documents"]]
    assert "doc_code_x" in doc_ids, "technical_asset should have been topped up"
    assert "doc_spec_x" in doc_ids, "original docs should still be present"
    # Top-ups go to the front so the LLM sees them first.
    assert doc_ids.index("doc_code_x") < doc_ids.index("doc_spec_x")


def test_gather_seeds_falls_back_gracefully_when_topup_unavailable() -> None:
    """If list_documents_by_type isn't implemented, gather_seeds keeps working."""
    from learnovax.assessment_agent import _gather_seeds

    spec_doc = {"doc_id": "doc_spec_x", "type": "Feature Spec",
                "title": "Spec", "content": "body"}

    class _FakeG:
        def __enter__(self): return self
        def __exit__(self, *exc): return None
        def fetch_engineer(self, name):
            return {"name": "Alice", "persona": "Developer", "experience": 5, "is_locked": False}
        def engineer_skill_gap(self, name): return []
        def fetch_relevant_documents(self, *a, **kw): return [spec_doc]
        def list_documents_by_type(self, type_, limit):
            raise AttributeError("not implemented in this wrapper")
        @property
        def conn(self):
            class _Conn:
                def execute(self, q, p):
                    class _R:
                        def has_next(self): return False
                        def get_next(self): return None
                        def get_column_names(self): return []
                    return _R()
            return _Conn()
        def get_admin_for_engagement(self, eid):
            return {"username": "Buddy_01", "email": "x@x.com"}

    with patch("learnovax.assessment_agent.LearnovaXGraph", return_value=_FakeG()):
        seeds = _gather_seeds("e1", "Alice", "/tmp")
    # Original doc still there; agent didn't crash
    assert any(d["doc_id"] == "doc_spec_x" for d in seeds["documents"])
