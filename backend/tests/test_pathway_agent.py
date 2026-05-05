"""
Tests for the Pathway Agent (Agent 03).

Mocks LearnovaXGraph; the deterministic planner is tested in
test_pathway_planner.py so this file focuses on orchestration: input
validation, intelligence ingestion, persistence, and the
`pathway_synthesized` observability event with total_resource_count and
sla_compliance_score.
"""
from __future__ import annotations

import asyncio
import json
from unittest.mock import patch

import pytest

from learnovax.pathway_agent import DOC_TYPES, run_pathway_agent


# ---------- helpers --------------------------------------------------------

def _doc(did, type_, title="Title", content=None, **kw):
    body = content if content is not None else f"# {title}\n\nbody"
    rec = {"doc_id": did, "type": type_, "content": body, "source": ""}
    rec.update(kw)
    return rec


def _engagement_docs():
    """Per-type document map matching what list_documents_by_type returns."""
    return {
        "Project Glossary":     [_doc("doc_glos", "Project Glossary", "Project Glossary")],
        "Compliance Guide":     [_doc("doc_iso", "Compliance Guide", "Compliance Guide: ISO 26262")],
        "Runbook":              [_doc("doc_rb", "Runbook", "Runbook: ECU diag",
                                      content="# AUTOSAR DEM\n\nautosar")],
        "Feature Spec":         [_doc(f"doc_feat{i}", "Feature Spec", f"F{i}") for i in range(3)],
        "Architecture Spec":    [_doc("doc_arch", "Architecture Spec", "ECU subsystem")],
        "Architecture Diagram": [_doc("doc_dia", "Architecture Diagram", "Topology")],
        "technical_asset":      [_doc("doc_code", "technical_asset", "diag.cpp",
                                      filename="diag.cpp")],
        "TTS Script":           [_doc("doc_tts", "TTS Script",
                                      content="# Client Handoff - Executive Brief\n\nbody",
                                      audio_path="/data/x/audio/exec.mp3")],
        "PRD":                  [_doc("doc_prd", "PRD", "PRD X")],
        "Sprint Retrospective": [_doc("doc_retro", "Sprint Retrospective", "Sprint 1")],
    }


class _FakeGraph:
    """Fake LearnovaXGraph that supports the methods the pathway agent uses.

    Class-level slots let each test prime the next instance — same shared-state
    pattern as the media agent tests."""
    next_engineer: dict | None = None
    next_skill_gaps: list = []
    next_docs_by_type: dict = {}
    next_tasks_rows: list = []
    add_pathway_calls: list = []
    link_calls: list = []

    def __init__(self, *a, **kw):
        pass

    def __enter__(self): return self
    def __exit__(self, *exc): return None

    def fetch_engineer(self, name):
        return _FakeGraph.next_engineer

    def engineer_skill_gap(self, name):
        return list(_FakeGraph.next_skill_gaps)

    def list_documents_by_type(self, type_, limit=200):
        return list(_FakeGraph.next_docs_by_type.get(type_, []))

    @property
    def conn(self):
        rows = list(_FakeGraph.next_tasks_rows)

        class _Conn:
            def execute(self, q, p):
                class _Result:
                    def __init__(self, rows):
                        self._rows = rows
                        self._i = 0
                    def has_next(self):
                        return self._i < len(self._rows)
                    def get_next(self):
                        r = self._rows[self._i]
                        self._i += 1
                        # Match the column order in the agent's task query
                        return [
                            r["task_id"], r["issue_type"], r["title"],
                            r["description"], r["status"], r["priority"],
                            r.get("relevance_score", 0.7),
                        ]
                    def get_column_names(self):
                        return [
                            "task_id", "issue_type", "title", "description",
                            "status", "priority", "relevance_score",
                        ]
                return _Result(rows)
        return _Conn()

    def add_pathway(self, **kw):
        _FakeGraph.add_pathway_calls.append(kw)
        return kw

    def link_engineer_pathway(self, **kw):
        _FakeGraph.link_calls.append(kw)


def _prime(*, engineer, docs_by_type, tasks=(), skill_gaps=()):
    _FakeGraph.next_engineer = engineer
    _FakeGraph.next_skill_gaps = list(skill_gaps)
    _FakeGraph.next_docs_by_type = docs_by_type
    _FakeGraph.next_tasks_rows = list(tasks)
    _FakeGraph.add_pathway_calls = []
    _FakeGraph.link_calls = []


def _run_agent(state):
    with patch("learnovax.pathway_agent.LearnovaXGraph", _FakeGraph):
        return asyncio.run(run_pathway_agent(state))


# ---------- input validation ----------------------------------------------

def test_agent_returns_error_without_engagement_id() -> None:
    state = asyncio.run(run_pathway_agent({"engineer_name": "Alice"}))
    assert "error" in state
    assert "engagement_id" in state["error"]


def test_agent_returns_error_without_engineer_name() -> None:
    state = asyncio.run(run_pathway_agent({"engagement_id": "e1"}))
    assert "error" in state
    assert "engineer_name" in state["error"]


def test_agent_returns_error_when_engineer_missing() -> None:
    _prime(engineer=None, docs_by_type=_engagement_docs())
    state = _run_agent({"engagement_id": "e1", "engineer_name": "Ghost"})
    assert "error" in state
    assert "Ghost" in state["error"]


def test_agent_returns_error_when_engagement_seems_unseeded() -> None:
    """No glossary, no compliance, no architecture spec → bail with a clear message."""
    docs = {dt: [] for dt in DOC_TYPES}
    _prime(
        engineer={"name": "Alice", "persona": "Architect", "experience": 8, "is_locked": False},
        docs_by_type=docs,
    )
    state = _run_agent({"engagement_id": "e1", "engineer_name": "Alice"})
    assert "error" in state
    assert "seeding agent" in state["error"]


# ---------- happy path -----------------------------------------------------

def test_agent_happy_path_returns_4_week_pathway() -> None:
    _prime(
        engineer={"name": "Alice", "persona": "Architect", "experience": 8, "is_locked": False},
        docs_by_type=_engagement_docs(),
        tasks=[
            {"task_id": "task_bug1", "issue_type": "Bug", "title": "Bug",
             "description": "x", "status": "To Do", "priority": "Highest"},
            {"task_id": "task_st1", "issue_type": "Story", "title": "Story",
             "description": "x", "status": "To Do", "priority": "Medium"},
        ],
        skill_gaps=[{"skill": "AUTOSAR", "category": "Industrial Standard"}],
    )

    state = _run_agent({
        "engagement_id": "e1", "engineer_name": "Alice",
        "first_assessment_id": "assess_w2",
    })

    assert "error" not in state, state.get("error")
    out = state["output"]

    assert out["pathway_id"].startswith("path_")
    assert out["engineer_name"] == "Alice"
    assert out["engineer_persona"] == "Architect"
    assert out["current_week"] == 1
    assert set(out["weeks"].keys()) == {1, 2, 3, 4}

    s = out["summary"]
    assert s["total_resource_count"] > 0
    # Resources don't include buddy_reviews
    week_totals = sum(s["week_entry_counts"].values())
    assert week_totals == s["total_resource_count"] + s["buddy_review_count"]
    # Four buddy reviews — one per week
    assert s["buddy_review_count"] == 4
    # SLA score starts at 1.0 (all checkpoints fresh)
    assert s["sla_compliance_score"] == 1.0
    assert s["has_first_assessment_pinned"] is True


def test_agent_persists_pathway_node_and_followup_edge() -> None:
    _prime(
        engineer={"name": "Alice", "persona": "Developer", "experience": 5, "is_locked": False},
        docs_by_type=_engagement_docs(),
        tasks=[],
    )
    state = _run_agent({"engagement_id": "e1", "engineer_name": "Alice"})

    assert "error" not in state
    # add_pathway called once with the right shape
    assert len(_FakeGraph.add_pathway_calls) == 1
    call = _FakeGraph.add_pathway_calls[0]
    assert call["engineer_name"] == "Alice"
    assert call["current_week"] == 1
    payload = json.loads(call["payload"])
    assert "weeks" in payload
    assert "buddy_reviews" in payload
    assert payload["engineer_persona"] == "Developer"
    # FOLLOWS_PATHWAY edge created
    assert len(_FakeGraph.link_calls) == 1
    link = _FakeGraph.link_calls[0]
    assert link["engineer_name"] == "Alice"
    assert link["pathway_id"] == call["pathway_id"]


def test_agent_handles_missing_first_assessment_id() -> None:
    _prime(
        engineer={"name": "Alice", "persona": "Developer", "experience": 5, "is_locked": False},
        docs_by_type=_engagement_docs(),
        tasks=[],
    )
    state = _run_agent({"engagement_id": "e1", "engineer_name": "Alice"})
    assert "error" not in state
    # No assessment quizzes in any week
    for week_entries in state["output"]["weeks"].values():
        for entry in week_entries:
            assert entry["kind"] != "assessment"


def test_agent_uses_list_documents_by_type_for_each_doc_type() -> None:
    """Confirm the agent leans on list_documents_by_type rather than reinventing."""
    docs = _engagement_docs()
    _prime(
        engineer={"name": "Alice", "persona": "Developer", "experience": 5, "is_locked": False},
        docs_by_type=docs,
        tasks=[],
    )
    seen_types: list[str] = []
    original = _FakeGraph.list_documents_by_type

    def spy(self, type_, limit=200):
        seen_types.append(type_)
        return original(self, type_, limit)

    with patch.object(_FakeGraph, "list_documents_by_type", spy):
        _run_agent({"engagement_id": "e1", "engineer_name": "Alice"})

    # All 10 doc types in the catalog were queried
    assert set(seen_types) == set(DOC_TYPES)


# ---------- observability event -------------------------------------------

def test_agent_emits_pathway_synthesized_with_required_metrics(
    tmp_path, monkeypatch,
) -> None:
    """Per directive: egress total_resource_count + sla_compliance_score."""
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
    from learnovax import pathway_agent
    importlib.reload(pathway_agent)

    _prime(
        engineer={"name": "Alice", "persona": "Architect", "experience": 8, "is_locked": False},
        docs_by_type=_engagement_docs(),
        tasks=[],
    )

    with patch("learnovax.pathway_agent.LearnovaXGraph", _FakeGraph):
        asyncio.run(pathway_agent.run_pathway_agent({
            "engagement_id": "e1", "engineer_name": "Alice",
        }))

    events = [json.loads(l) for l in log_file.read_text().splitlines() if l.strip()]
    synth_events = [e for e in events if e.get("event") == "pathway_synthesized"]
    assert len(synth_events) == 1
    e = synth_events[0]
    assert "total_resource_count" in e
    assert "sla_compliance_score" in e
    assert e["sla_compliance_score"] == 1.0
    assert e["buddy_review_count"] == 4
    assert e["total_resource_count"] > 0
    assert "engineer_persona" in e
    assert "week_entry_counts" in e


def test_agent_emits_mode_counts_for_observability_dashboard(
    tmp_path, monkeypatch,
) -> None:
    """Read vs Listen split should land in the egress so the page can chart it."""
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
    from learnovax import pathway_agent
    importlib.reload(pathway_agent)

    _prime(
        engineer={"name": "Alice", "persona": "Developer", "experience": 5, "is_locked": False},
        docs_by_type=_engagement_docs(),
        tasks=[],
    )

    with patch("learnovax.pathway_agent.LearnovaXGraph", _FakeGraph):
        asyncio.run(pathway_agent.run_pathway_agent({
            "engagement_id": "e1", "engineer_name": "Alice",
        }))

    events = [json.loads(l) for l in log_file.read_text().splitlines() if l.strip()]
    e = next(e for e in events if e.get("event") == "pathway_synthesized")
    mc = e["mode_counts"]
    assert mc["Read"] >= 1     # docs without audio
    assert mc["Listen"] >= 1   # the TTS Script
    assert mc["Checkpoint"] == 4
