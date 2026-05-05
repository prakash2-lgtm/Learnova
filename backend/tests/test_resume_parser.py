"""
Tests for the Resume Parser Agent.

We mock pdfminer (PDF extraction), the xAI HTTP call, and the graph layer.
The miner module's _normalize and the agent's _extract_name_for_graph are
tested directly without mocks.
"""
from __future__ import annotations

import asyncio
from unittest.mock import patch

import pytest

from learnovax.resume_miner import SKILL_CATEGORIES, _normalize
from learnovax.resume_parser_agent import (
    _extract_name_for_graph,
    run_resume_parser_agent,
)


# --------------------------------------------------------------------- name

def test_extract_name_uses_explicit_hint() -> None:
    assert _extract_name_for_graph("anything", "Alice Wonderland") == "Alice Wonderland"


def test_extract_name_picks_first_clean_line() -> None:
    text = "\n\nJane Doe\nSoftware Engineer\njane@example.com\n"
    assert _extract_name_for_graph(text, None) == "Jane Doe"


def test_extract_name_skips_email_lines() -> None:
    text = "jane@example.com\nJane Doe\n+1 555 1234\n"
    assert _extract_name_for_graph(text, None) == "Jane Doe"


def test_extract_name_skips_lines_with_digits() -> None:
    text = "555-1234\nResume v2\nJohn Smith\n"
    assert _extract_name_for_graph(text, None) == "John Smith"


def test_extract_name_falls_back_to_unknown() -> None:
    text = "skills, projects, contact info\n"
    assert _extract_name_for_graph(text, None) == "Unknown Candidate"


# ------------------------------------------------------------------- miner

def test_normalize_coerces_off_vocab_category() -> None:
    raw = {
        "name": "Test",
        "years_experience": 4,
        "skills": [{"skill": "Python", "category": "made-up", "confidence": 0.9, "evidence": "x"}],
    }
    out = _normalize(raw)
    assert out["skills"][0]["category"] == "Other"


def test_normalize_clamps_confidence_to_unit_interval() -> None:
    raw = {
        "skills": [
            {"skill": "A", "category": "Programming Language", "confidence": 1.7},
            {"skill": "B", "category": "Programming Language", "confidence": -0.5},
        ]
    }
    out = _normalize(raw)
    confidences = {s["skill"]: s["confidence"] for s in out["skills"]}
    assert confidences == {"A": 1.0, "B": 0.0}


def test_normalize_dedupes_keeping_higher_confidence() -> None:
    raw = {
        "skills": [
            {"skill": "Python", "category": "Programming Language", "confidence": 0.4},
            {"skill": "python", "category": "Programming Language", "confidence": 0.9},
        ]
    }
    out = _normalize(raw)
    assert len(out["skills"]) == 1
    assert out["skills"][0]["confidence"] == 0.9


def test_skill_categories_includes_industrial_buckets() -> None:
    # The Architect's directive specifically called out "Industrial Data".
    assert "Industrial Data" in SKILL_CATEGORIES
    assert "Cloud Architecture" in SKILL_CATEGORIES
    assert "Industrial Standard" in SKILL_CATEGORIES


# -------------------------------------------------------------- agent flow

@pytest.fixture
def mock_profile() -> dict:
    return {
        "name": "Jane Doe",
        "years_experience": 7,
        "skills": [
            {"skill": "Python",   "category": "Programming Language", "confidence": 0.95, "evidence": "5 yrs"},
            {"skill": "AUTOSAR",  "category": "Industrial Standard",  "confidence": 0.85, "evidence": "ECU work"},
            {"skill": "AWS",      "category": "Cloud Architecture",   "confidence": 0.7,  "evidence": "lambda"},
        ],
        "projects": [
            {"name": "ECU Validation Suite", "description": "QA harness", "skills_used": ["Python", "AUTOSAR"]},
        ],
    }


def test_resume_parser_agent_happy_path(mock_profile, tmp_path) -> None:
    """End-to-end agent run with all external calls mocked."""
    from learnovax.hybrid_miner import MiningResult

    # Track what the graph wrapper saw so we can assert on it.
    graph_calls: list[tuple[str, dict]] = []

    class FakeGraph:
        def __init__(self, engagement_id, *args, **kwargs):
            graph_calls.append(("__init__", {"engagement_id": engagement_id}))
        def __enter__(self): return self
        def __exit__(self, *exc): return None
        def add_engineer(self, **kw):     graph_calls.append(("add_engineer", kw))
        def add_skill(self, **kw):        graph_calls.append(("add_skill", kw))
        def link_engineer_skill(self, **kw): graph_calls.append(("link_engineer_skill", kw))

    fake_mining = MiningResult(
        profile=mock_profile, source="ollama", ollama_latency_ms=120.0,
    )

    with (
        patch("learnovax.resume_parser_agent.extract_text_from_pdf",
              return_value="Jane Doe\nSenior Engineer\nWorked on ECUs and Python pipelines."),
        patch("learnovax.resume_parser_agent.mask_pii", side_effect=lambda t: t),
        patch("learnovax.resume_parser_agent.mine_resume_hybrid",
              return_value=fake_mining),
        patch("learnovax.resume_parser_agent.LearnovaXGraph", FakeGraph),
    ):
        state = asyncio.run(run_resume_parser_agent({
            "engagement_id": "cognite-pilot-001",
            "resume_path": str(tmp_path / "fake.pdf"),
            "persona_hint": "Architect",
        }))

    assert "error" not in state
    output = state["output"]
    assert output["engineer"]["name"] == "Jane Doe"
    assert output["engineer"]["persona"] == "Architect"
    assert output["engineer"]["years_experience"] == 7
    assert output["summary"]["total_skills"] == 3
    assert output["summary"]["verified_skills"] == 0          # ← directive
    assert output["summary"]["candidate_skills"] == 3         # ← directive
    assert output["summary"]["high_confidence_skills"] == 3   # all >= 0.7

    # Verify the graph was called correctly.
    op_names = [op for op, _ in graph_calls]
    assert op_names.count("add_engineer") == 1
    assert op_names.count("add_skill") == 3
    assert op_names.count("link_engineer_skill") == 3

    # Every link must be Candidate, never Verified.
    for op, kw in graph_calls:
        if op == "link_engineer_skill":
            assert kw["status"] == "Candidate", \
                f"All HAS_SKILL edges must be Candidate at parse time, got {kw['status']}"


def test_resume_parser_agent_uses_name_hint_over_pdf_text(mock_profile, tmp_path) -> None:
    """The candidate_name_hint should win over whatever's in the PDF header."""
    captured: dict = {}

    class FakeGraph:
        def __init__(self, *a, **kw): pass
        def __enter__(self): return self
        def __exit__(self, *exc): return None
        def add_engineer(self, **kw): captured.update(kw)
        def add_skill(self, **kw): pass
        def link_engineer_skill(self, **kw): pass

    from learnovax.hybrid_miner import MiningResult
    fake_mining = MiningResult(profile=mock_profile, source="ollama")

    with (
        patch("learnovax.resume_parser_agent.extract_text_from_pdf",
              return_value="Some Other Name\nResume\n"),
        patch("learnovax.resume_parser_agent.mask_pii", side_effect=lambda t: t),
        patch("learnovax.resume_parser_agent.mine_resume_hybrid",
              return_value=fake_mining),
        patch("learnovax.resume_parser_agent.LearnovaXGraph", FakeGraph),
    ):
        state = asyncio.run(run_resume_parser_agent({
            "engagement_id": "eng-1",
            "resume_path": str(tmp_path / "fake.pdf"),
            "candidate_name_hint": "The Real Person",
        }))

    assert state["output"]["engineer"]["name"] == "The Real Person"
    assert captured["name"] == "The Real Person"


def test_resume_parser_agent_pii_masks_before_llm(mock_profile, tmp_path) -> None:
    """The LLM must receive the MASKED text, not the raw PDF text."""
    from learnovax.hybrid_miner import MiningResult

    raw_text = "Jane Doe\njane@example.com\n555-1234\nDid Python work."
    masked_text = "Jane Doe\n<EMAIL_ADDRESS>\n<PHONE_NUMBER>\nDid Python work."
    seen_by_llm: list[str] = []

    def fake_miner(text):
        seen_by_llm.append(text)
        return MiningResult(profile=mock_profile, source="ollama")

    class FakeGraph:
        def __init__(self, *a, **kw): pass
        def __enter__(self): return self
        def __exit__(self, *exc): return None
        def add_engineer(self, **kw): pass
        def add_skill(self, **kw): pass
        def link_engineer_skill(self, **kw): pass

    with (
        patch("learnovax.resume_parser_agent.extract_text_from_pdf", return_value=raw_text),
        patch("learnovax.resume_parser_agent.mask_pii", return_value=masked_text),
        patch("learnovax.resume_parser_agent.mine_resume_hybrid", side_effect=fake_miner),
        patch("learnovax.resume_parser_agent.LearnovaXGraph", FakeGraph),
    ):
        asyncio.run(run_resume_parser_agent({
            "engagement_id": "eng-1",
            "resume_path": str(tmp_path / "fake.pdf"),
        }))

    assert seen_by_llm == [masked_text]
    assert "jane@example.com" not in seen_by_llm[0]
    assert "555-1234" not in seen_by_llm[0]


def test_resume_parser_agent_returns_error_without_engagement_id(tmp_path) -> None:
    state = asyncio.run(run_resume_parser_agent({
        "resume_path": str(tmp_path / "x.pdf"),
    }))
    assert "error" in state
    assert "engagement_id" in state["error"]


def test_resume_parser_agent_returns_error_without_resume(tmp_path) -> None:
    state = asyncio.run(run_resume_parser_agent({
        "engagement_id": "eng-1",
    }))
    assert "error" in state
    assert "resume_path" in state["error"] or "resume_bytes" in state["error"]


def test_resume_parser_agent_surfaces_fallback_provenance(mock_profile, tmp_path) -> None:
    """When the hybrid miner falls back to Claude, that must show up in output.mining."""
    from learnovax.hybrid_miner import MiningResult

    fake_mining = MiningResult(
        profile=mock_profile,
        source="claude_repair",
        ollama_latency_ms=200.0,
        fallback_latency_ms=850.0,
        fallback_reason="JSON Decode Error",
        validation_issues=[{"field": "<root>", "severity": "hard", "reason": "JSONDecodeError"}],
    )

    class FakeGraph:
        def __init__(self, *a, **kw): pass
        def __enter__(self): return self
        def __exit__(self, *exc): return None
        def add_engineer(self, **kw): pass
        def add_skill(self, **kw): pass
        def link_engineer_skill(self, **kw): pass

    with (
        patch("learnovax.resume_parser_agent.extract_text_from_pdf",
              return_value="Jane Doe\nresume body"),
        patch("learnovax.resume_parser_agent.mask_pii", side_effect=lambda t: t),
        patch("learnovax.resume_parser_agent.mine_resume_hybrid",
              return_value=fake_mining),
        patch("learnovax.resume_parser_agent.LearnovaXGraph", FakeGraph),
    ):
        state = asyncio.run(run_resume_parser_agent({
            "engagement_id": "eng-1",
            "resume_path": str(tmp_path / "fake.pdf"),
        }))

    assert "error" not in state
    mining = state["output"]["mining"]
    assert mining["source"] == "claude_repair"
    assert mining["fallback_reason"] == "JSON Decode Error"
    assert mining["fallback_latency_ms"] == 850.0
    assert mining["ollama_latency_ms"] == 200.0
    # Skills still all Candidate — invariant survives the refactor.
    assert all(s["status"] == "Candidate" for s in state["output"]["skills"])
