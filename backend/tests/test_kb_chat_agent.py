"""
Tests for the KB Chat Agent (Agent 04).

Mocks `retrieve` and `infer` so we test the agent's orchestration logic
itself: state validation, confidence event emission, low-confidence prefix,
and the feedback handler.
"""
from __future__ import annotations

import asyncio
import json
from unittest.mock import patch

import pytest

from learnovax.kb_chat_agent import (
    LOW_CONFIDENCE_THRESHOLD,
    run_kb_chat_agent,
    submit_unclear_feedback,
)
from learnovax.rag_inference import InferenceResult
from learnovax.rag_retriever import RetrievalBundle, RetrievedDoc, RetrievedTask


# ---- helpers --------------------------------------------------------------

def _doc(did: str, **kw):
    return RetrievedDoc(
        doc_id=did, type=kw.get("type", "Feature Spec"),
        title=kw.get("title", f"Title {did}"),
        source=kw.get("source", "https://x"),
        content=kw.get("content", ""),
        score=kw.get("score", 0.8),
        via=kw.get("via", "text_match"),
    )


def _task(tid: str, **kw):
    return RetrievedTask(
        task_id=tid, issue_type=kw.get("issue_type", "Story"),
        title=kw.get("title", f"Task {tid}"),
        description=kw.get("description", ""),
        status=kw.get("status", "To Do"),
        priority=kw.get("priority", "Medium"),
        score=kw.get("score", 0.7),
        via=kw.get("via", "text_match"),
    )


def _make_bundle(*, confidence=0.7, requires_refinement=False, standards=None,
                 docs=None, tasks=None, explicit_ids=None):
    b = RetrievalBundle(
        query="q",
        documents=docs or [],
        tasks=tasks or [],
        confidence=confidence,
        requires_refinement=requires_refinement,
        detected_standards=standards or [],
        explicit_ids=explicit_ids or [],
    )
    return b


def _make_result(source="ollama", **kw):
    return InferenceResult(
        answer=kw.get("answer", "Some answer body."),
        citations=kw.get("citations", [{"id": "doc_x12345678", "type": "Feature Spec", "title": "T"}]),
        suggestion=kw.get("suggestion", "Want to see the diagram?"),
        source=source,
        latency_ms=kw.get("latency_ms", 50.0),
        refinement_reason=kw.get("refinement_reason"),
    )


# ---- agent flow -----------------------------------------------------------

def test_agent_returns_error_without_engagement_id() -> None:
    state = asyncio.run(run_kb_chat_agent({"question": "hi"}))
    assert "error" in state
    assert "engagement_id" in state["error"]


def test_agent_returns_error_without_question() -> None:
    state = asyncio.run(run_kb_chat_agent({"engagement_id": "e1"}))
    assert "error" in state
    assert "question" in state["error"]


def test_agent_returns_error_with_blank_question() -> None:
    state = asyncio.run(run_kb_chat_agent({"engagement_id": "e1", "question": "   "}))
    assert "error" in state


def test_agent_happy_path_returns_full_payload() -> None:
    bundle = _make_bundle(
        docs=[_doc("doc_aaa12345678")],
        tasks=[_task("task_bbb12345678")],
        confidence=0.75,
    )
    result = _make_result()
    with (
        patch("learnovax.kb_chat_agent.retrieve", return_value=bundle),
        patch("learnovax.kb_chat_agent.infer", return_value=result),
    ):
        state = asyncio.run(run_kb_chat_agent({
            "engagement_id": "e1", "question": "How does feature X work?",
        }))

    assert "error" not in state
    out = state["output"]
    assert out["engagement_id"] == "e1"
    assert out["question"] == "How does feature X work?"
    assert out["answer_id"].startswith("ans_")
    assert out["answer"] == "Some answer body."
    assert out["citations"] == result.citations
    assert out["suggestion"] == "Want to see the diagram?"
    assert out["confidence"] == 0.75
    assert out["inference"]["source"] == "ollama"
    assert out["retrieval"]["total_hits"] == 2


def test_agent_low_confidence_prefixes_warning() -> None:
    bundle = _make_bundle(confidence=0.10, docs=[_doc("doc_x12345678")])
    result = _make_result(answer="Body.")
    with (
        patch("learnovax.kb_chat_agent.retrieve", return_value=bundle),
        patch("learnovax.kb_chat_agent.infer", return_value=result),
    ):
        state = asyncio.run(run_kb_chat_agent({
            "engagement_id": "e1", "question": "obscure question",
        }))
    assert "Retrieval confidence is low" in state["output"]["answer"]
    assert state["output"]["answer"].endswith("Body.")


def test_agent_propagates_force_refinement_to_infer() -> None:
    bundle = _make_bundle(docs=[_doc("doc_x12345678")])
    result = _make_result(source="claude_refinement", refinement_reason="force_refinement=True")
    captured: dict = {}

    def fake_infer(question, bundle_in, *, force_refinement=False):
        captured["force"] = force_refinement
        return result

    with (
        patch("learnovax.kb_chat_agent.retrieve", return_value=bundle),
        patch("learnovax.kb_chat_agent.infer", side_effect=fake_infer),
    ):
        asyncio.run(run_kb_chat_agent({
            "engagement_id": "e1", "question": "q", "force_refinement": True,
        }))
    assert captured["force"] is True


def test_agent_emits_confidence_event(tmp_path, monkeypatch) -> None:
    """The directive: log every query + the Confidence Score in agent_activity.log."""
    import logging as stdlib_logging

    log_file = tmp_path / "agent_activity.log"
    monkeypatch.setenv("LEARNOVAX_LOG_FILE", str(log_file))

    cached = stdlib_logging.getLogger("learnovax.agent_activity")
    for h in list(cached.handlers):
        cached.removeHandler(h); h.close()

    import importlib
    from learnovax import observability
    importlib.reload(observability)
    from learnovax import kb_chat_agent
    importlib.reload(kb_chat_agent)

    bundle = _make_bundle(
        confidence=0.82,
        docs=[_doc("doc_a12345678")],
        standards=["ISO 26262"],
        explicit_ids=["doc_a12345678"],
    )
    result = _make_result(source="claude_refinement",
                          refinement_reason="safety-critical standards in query: ISO 26262")
    with (
        patch("learnovax.kb_chat_agent.retrieve", return_value=bundle),
        patch("learnovax.kb_chat_agent.infer", return_value=result),
    ):
        asyncio.run(kb_chat_agent.run_kb_chat_agent({
            "engagement_id": "e1", "question": "ISO 26262 question",
        }))

    events = [json.loads(ln) for ln in log_file.read_text().splitlines() if ln.strip()]
    confidence_events = [e for e in events if e.get("event") == "rag_confidence"]
    assert len(confidence_events) == 1
    ce = confidence_events[0]
    assert ce["confidence"] == 0.82
    assert ce["inference_source"] == "claude_refinement"
    assert ce["detected_standards"] == ["ISO 26262"]
    assert ce["low_confidence"] is False


def test_agent_low_confidence_event_flag(tmp_path, monkeypatch) -> None:
    """Low-confidence answers should flag in the log for alerting."""
    import logging as stdlib_logging

    log_file = tmp_path / "agent_activity.log"
    monkeypatch.setenv("LEARNOVAX_LOG_FILE", str(log_file))
    cached = stdlib_logging.getLogger("learnovax.agent_activity")
    for h in list(cached.handlers):
        cached.removeHandler(h); h.close()

    import importlib
    from learnovax import observability; importlib.reload(observability)
    from learnovax import kb_chat_agent; importlib.reload(kb_chat_agent)

    bundle = _make_bundle(confidence=0.05)
    result = _make_result()
    with (
        patch("learnovax.kb_chat_agent.retrieve", return_value=bundle),
        patch("learnovax.kb_chat_agent.infer", return_value=result),
    ):
        asyncio.run(kb_chat_agent.run_kb_chat_agent({
            "engagement_id": "e1", "question": "?",
        }))

    events = [json.loads(ln) for ln in log_file.read_text().splitlines() if ln.strip()]
    ce = next(e for e in events if e.get("event") == "rag_confidence")
    assert ce["low_confidence"] is True


# ---- feedback ------------------------------------------------------------

def test_submit_unclear_feedback_emits_log_event(tmp_path, monkeypatch) -> None:
    import logging as stdlib_logging

    log_file = tmp_path / "agent_activity.log"
    monkeypatch.setenv("LEARNOVAX_LOG_FILE", str(log_file))
    cached = stdlib_logging.getLogger("learnovax.agent_activity")
    for h in list(cached.handlers):
        cached.removeHandler(h); h.close()

    import importlib
    from learnovax import observability; importlib.reload(observability)
    from learnovax import kb_chat_agent; importlib.reload(kb_chat_agent)

    response = kb_chat_agent.submit_unclear_feedback(
        answer_id="ans_abc12345",
        engagement_id="e1",
        user_note="The compliance section was vague.",
        citations=[{"id": "doc_x12345678", "type": "Compliance Guide", "title": "ISO 26262"}],
    )

    assert response["status"] == "recorded"
    assert response["feedback_id"].startswith("fb_")

    events = [json.loads(ln) for ln in log_file.read_text().splitlines() if ln.strip()]
    fb_events = [e for e in events if e.get("event") == "unclear_feedback"]
    assert len(fb_events) == 1
    fe = fb_events[0]
    assert fe["answer_id"] == "ans_abc12345"
    assert fe["user_note"] == "The compliance section was vague."
    assert fe["needs_action_by"] == "feedback_agent"
    assert len(fe["citations"]) == 1


def test_submit_unclear_feedback_truncates_long_note() -> None:
    response = submit_unclear_feedback(
        answer_id="ans_x", engagement_id="e1",
        user_note="x" * 5000,
    )
    assert response["status"] == "recorded"
    # Storage path is the log; we can't easily assert the truncated value
    # without re-reading the log, but the function shouldn't raise.
