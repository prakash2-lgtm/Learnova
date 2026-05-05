"""
Tests for the JIT challenge synthesis module.
"""
from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

import pytest

from learnovax.assessment_synth import (
    DIFFICULTY_BY_PERSONA,
    MIN_MULTI_HOP,
    NUM_DEBUG_TASKS,
    NUM_MCQS,
    QuestionSynthResult,
    _validate_payload,
    build_context,
    synthesize_questions,
)


# ---------- helpers --------------------------------------------------------

def _doc(did="doc_aa11bb22cc33", t="Feature Spec", title="Onboarding", content="body"):
    return {"doc_id": did, "type": t, "title": title, "content": content}


def _task(tid="task_aa11bb22cc33", it="Story", title="Build it", desc="body"):
    return {
        "task_id": tid, "issue_type": it, "title": title, "description": desc,
        "status": "To Do", "priority": "Medium",
    }


def _mcq(*, sids, correct="A", multi_hop=False, difficulty="Medium"):
    return {
        "question": "What is X?",
        "options": {"A": "a", "B": "b", "C": "c", "D": "d"},
        "correct": correct,
        "explanation": "Because the spec says so.",
        "difficulty": difficulty,
        "multi_hop": multi_hop,
        "source_ids": sids,
    }


def _debug(*, sids, language="python", difficulty="Medium"):
    return {
        "title": "Find the bug",
        "language": language,
        "snippet": "def f():\n    return 1/0",
        "flaw_description": "Divide by zero",
        "suggested_fix": "Guard the divisor",
        "difficulty": difficulty,
        "source_ids": sids,
    }


def _full_payload():
    """Build a payload that satisfies every validator constraint."""
    doc_ids = ["doc_111", "doc_222", "doc_333", "doc_444", "doc_555"]
    task_ids = ["task_aaa", "task_bbb", "task_ccc"]
    mcqs = []
    # First 3 multi-hop (one doc + one task each)
    for i in range(3):
        mcqs.append(_mcq(sids=[doc_ids[i % 5], task_ids[i % 3]], multi_hop=True))
    # Remaining 7 are doc-only
    for i in range(7):
        mcqs.append(_mcq(sids=[doc_ids[i % 5]], multi_hop=False))
    debug_tasks = [
        _debug(sids=[doc_ids[0]]),
        _debug(sids=[task_ids[0]]),
    ]
    return {"mcqs": mcqs, "debug_tasks": debug_tasks}, set(doc_ids), set(task_ids)


# ---------- difficulty calibration ----------------------------------------

def test_difficulty_by_persona_covers_all_personas() -> None:
    """Every persona seeded by seeding_agent must have a difficulty mapping."""
    expected = {"Architect", "Developer", "QA", "PO", "BA", "Scrum Master"}
    assert expected.issubset(set(DIFFICULTY_BY_PERSONA.keys()))


def test_architect_is_high_developer_is_medium() -> None:
    assert DIFFICULTY_BY_PERSONA["Architect"] == "High"
    assert DIFFICULTY_BY_PERSONA["Developer"] == "Medium"


# ---------- context builder -----------------------------------------------

def test_build_context_includes_doc_and_task_blocks() -> None:
    docs = [_doc("doc_x111", title="Spec X")]
    tasks = [_task("task_y222", title="Build X")]
    ctx = build_context(docs, tasks)
    assert "[doc_x111]" in ctx
    assert "[task_y222]" in ctx
    assert "DOCUMENTS" in ctx
    assert "TASKS" in ctx


# ---------- validator: happy path -----------------------------------------

def test_validate_full_valid_payload_returns_no_error() -> None:
    payload, doc_ids, task_ids = _full_payload()
    result, err = _validate_payload(json.dumps(payload), doc_ids, task_ids)
    assert err is None
    assert len(result["mcqs"]) == NUM_MCQS
    assert len(result["debug_tasks"]) == NUM_DEBUG_TASKS


def test_validate_recomputes_multi_hop_from_source_ids() -> None:
    """The model can lie about multi_hop=True with only doc sources; we recompute."""
    doc_ids = {"doc_111", "doc_222"}
    task_ids = {"task_aaa"}
    bad = _mcq(sids=["doc_111", "doc_222"], multi_hop=True)   # claims true, no task
    good = _mcq(sids=["doc_111", "task_aaa"], multi_hop=False)  # claims false, IS multi-hop
    payload = {
        "mcqs": [bad, good] + [_mcq(sids=["doc_111"]) for _ in range(8)],
        "debug_tasks": [_debug(sids=["doc_111"]), _debug(sids=["task_aaa"])],
    }
    result, _ = _validate_payload(json.dumps(payload), doc_ids, task_ids)
    assert result["mcqs"][0]["multi_hop"] is False  # corrected
    assert result["mcqs"][1]["multi_hop"] is True   # corrected


# ---------- validator: error paths ----------------------------------------

def test_validate_malformed_json_returns_decode_error() -> None:
    result, err = _validate_payload("not json {{", set(), set())
    assert result is None
    assert "JSONDecodeError" in err


def test_validate_filters_invalid_source_ids() -> None:
    payload = {
        "mcqs": [_mcq(sids=["doc_real", "doc_fake_999"]) for _ in range(NUM_MCQS)],
        "debug_tasks": [_debug(sids=["doc_real"])] * NUM_DEBUG_TASKS,
    }
    result, _ = _validate_payload(json.dumps(payload), {"doc_real"}, set())
    assert result is not None
    for mcq in result["mcqs"]:
        assert "doc_fake_999" not in mcq["source_ids"]
        assert "doc_real" in mcq["source_ids"]


def test_validate_drops_mcqs_with_invalid_options() -> None:
    payload = {
        "mcqs": [
            # missing option D
            {"question": "?", "options": {"A": "a", "B": "b", "C": "c"},
             "correct": "A", "explanation": "x", "difficulty": "Medium",
             "multi_hop": False, "source_ids": ["doc_111"]},
        ] + [_mcq(sids=["doc_111"]) for _ in range(NUM_MCQS - 1)],
        "debug_tasks": [_debug(sids=["doc_111"]) for _ in range(NUM_DEBUG_TASKS)],
    }
    result, err = _validate_payload(json.dumps(payload), {"doc_111"}, set())
    # The malformed MCQ was dropped → only 9 valid → soft-issue
    assert len(result["mcqs"]) == NUM_MCQS - 1
    assert err is not None and "valid MCQs" in err


def test_validate_flags_multi_hop_floor_violation() -> None:
    """If <3 MCQs are multi-hop, validator raises an issue."""
    doc_ids = {"doc_111"}
    task_ids = {"task_aaa"}
    # Only 2 multi-hop MCQs (need 3)
    mcqs = (
        [_mcq(sids=["doc_111", "task_aaa"]) for _ in range(2)]
        + [_mcq(sids=["doc_111"]) for _ in range(8)]
    )
    payload = {
        "mcqs": mcqs,
        "debug_tasks": [_debug(sids=["doc_111"]) for _ in range(NUM_DEBUG_TASKS)],
    }
    result, err = _validate_payload(json.dumps(payload), doc_ids, task_ids)
    assert result is not None
    assert err is not None
    assert "multi-hop" in err.lower()


# ---------- synthesize_questions orchestration ----------------------------

def _ollama_resp(content: str) -> MagicMock:
    r = MagicMock()
    r.json.return_value = {"message": {"role": "assistant", "content": content}}
    r.raise_for_status.return_value = None
    return r


def _ollama_client(resp):
    c = MagicMock()
    c.__enter__ = MagicMock(return_value=c)
    c.__exit__ = MagicMock(return_value=None)
    c.post = MagicMock(return_value=resp)
    return c


def _claude_msg(text: str) -> MagicMock:
    block = MagicMock()
    block.type = "text"
    block.text = text
    msg = MagicMock()
    msg.content = [block]
    return msg


def test_synthesize_uses_ollama_on_valid_output() -> None:
    payload, doc_ids, task_ids = _full_payload()
    docs = [_doc(d) for d in doc_ids]
    tasks = [_task(t) for t in task_ids]

    with patch("httpx.Client", return_value=_ollama_client(_ollama_resp(json.dumps(payload)))):
        result = synthesize_questions("Architect", [], docs, tasks)

    assert result.source == "ollama"
    assert result.fallback_reason is None
    assert len(result.mcqs) == NUM_MCQS
    assert len(result.debug_tasks) == NUM_DEBUG_TASKS
    multi_hop = sum(1 for q in result.mcqs if q["multi_hop"])
    assert multi_hop >= MIN_MULTI_HOP


def test_synthesize_falls_back_to_claude_on_bad_json() -> None:
    payload, doc_ids, task_ids = _full_payload()
    docs = [_doc(d) for d in doc_ids]
    tasks = [_task(t) for t in task_ids]

    fake_claude = MagicMock()
    fake_claude.messages.create = MagicMock(return_value=_claude_msg(json.dumps(payload)))

    with (
        patch("httpx.Client", return_value=_ollama_client(_ollama_resp("not valid {{"))),
        patch("learnovax.assessment_synth._claude_client", return_value=fake_claude),
    ):
        result = synthesize_questions("Developer", [], docs, tasks)

    assert result.source == "claude_fallback"
    assert "JSONDecodeError" in result.fallback_reason
    fake_claude.messages.create.assert_called_once()


def test_synthesize_falls_back_when_ollama_misses_multi_hop_floor() -> None:
    """Ollama returns parseable but only 1 multi-hop → trigger Claude."""
    doc_ids = {"doc_111"}
    task_ids = {"task_aaa"}
    docs = [_doc("doc_111")]
    tasks = [_task("task_aaa")]
    weak = {
        "mcqs": [_mcq(sids=["doc_111", "task_aaa"])] + [_mcq(sids=["doc_111"]) for _ in range(9)],
        "debug_tasks": [_debug(sids=["doc_111"])] * NUM_DEBUG_TASKS,
    }
    full, _, _ = _full_payload()

    fake_claude = MagicMock()
    fake_claude.messages.create = MagicMock(return_value=_claude_msg(json.dumps(full)))

    with (
        patch("httpx.Client", return_value=_ollama_client(_ollama_resp(json.dumps(weak)))),
        patch("learnovax.assessment_synth._claude_client", return_value=fake_claude),
    ):
        result = synthesize_questions("QA", [], docs, tasks)

    assert result.source == "claude_fallback"
    assert "multi-hop" in result.fallback_reason.lower()


def test_synthesize_raises_when_no_source_artifacts() -> None:
    with pytest.raises(ValueError, match="at least one source artifact"):
        synthesize_questions("Developer", [], [], [])


# ---------- technical_asset prioritization ---------------------------------

def test_build_context_separates_technical_assets_into_code_block() -> None:
    docs = [
        {"doc_id": "doc_spec_1", "type": "Feature Spec",
         "title": "Onboarding Spec", "content": "spec body"},
        {"doc_id": "doc_code_1", "type": "technical_asset",
         "title": "ECU Diag Handler", "filename": "ecu_diag_handler.cpp",
         "content": "void handle_diag() { /* ... */ }"},
    ]
    tasks = [_task("task_1")]
    ctx = build_context(docs, tasks)

    assert "=== CODE ARTIFACTS" in ctx
    assert "doc_id=" not in ctx        # no leak from internal repr
    assert "[doc_code_1]" in ctx
    assert "filename='ecu_diag_handler.cpp'" in ctx
    # Spec doc still in plain DOCUMENTS block, not duplicated in CODE block
    assert ctx.count("[doc_code_1]") == 1


def test_build_context_omits_code_block_when_no_technical_assets() -> None:
    docs = [
        {"doc_id": "doc_spec_1", "type": "Feature Spec",
         "title": "X", "content": "body"},
    ]
    tasks = []
    ctx = build_context(docs, tasks)
    assert "CODE ARTIFACTS" not in ctx
