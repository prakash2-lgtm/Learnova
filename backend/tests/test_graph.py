"""
End-to-end test for LearnovaXGraph.

Runs against a real Kuzu database in a temp dir. Validates:
  - schema initialization is idempotent
  - add_engineer / add_role / add_skill / add_document upserts
  - link_* relationships
  - fetch_relevant_documents returns docs sorted by relevance_score
  - engineer_skill_gap reports missing mandatory skills
"""
from __future__ import annotations

import os
from pathlib import Path

import pytest

from learnovax.graph import LearnovaXGraph


@pytest.fixture()
def graph(tmp_path: Path) -> LearnovaXGraph:
    g = LearnovaXGraph(engagement_id="cognite-pilot-001", base_dir=tmp_path)
    yield g
    g.close()


def test_schema_init_is_idempotent(tmp_path: Path) -> None:
    g1 = LearnovaXGraph(engagement_id="eng-1", base_dir=tmp_path)
    g1.close()
    # Re-opening must not fail; CREATE ... IF NOT EXISTS guards us.
    g2 = LearnovaXGraph(engagement_id="eng-1", base_dir=tmp_path)
    g2.close()


def test_add_engineer_persists(graph: LearnovaXGraph) -> None:
    graph.add_engineer(name="Alice", persona="QA", experience=5)
    rows = graph.conn.execute("MATCH (e:Engineer {name: 'Alice'}) RETURN e.persona, e.experience")
    while rows.has_next():
        persona, exp = rows.get_next()
        assert persona == "QA"
        assert exp == 5


def test_relevant_documents_ordered_by_score(graph: LearnovaXGraph) -> None:
    # Set up: one engineer, their role, two docs with different relevance scores.
    graph.add_engineer(name="Bob", persona="QA", experience=3)
    graph.add_role(title="QA", vertical="automotive")
    graph.add_document(
        doc_id="d-low", type="briefing", content="...", source="wiki", mermaid_code=""
    )
    graph.add_document(
        doc_id="d-high", type="briefing", content="...", source="wiki", mermaid_code=""
    )
    graph.link_document_role("d-low", "QA", relevance_score=0.3)
    graph.link_document_role("d-high", "QA", relevance_score=0.95)

    docs = graph.fetch_relevant_documents("Bob")
    assert [d["doc_id"] for d in docs] == ["d-high", "d-low"]
    assert docs[0]["relevance_score"] == pytest.approx(0.95)


def test_relevant_documents_respects_threshold(graph: LearnovaXGraph) -> None:
    graph.add_engineer(name="Carol", persona="Developer", experience=4)
    graph.add_role(title="Developer", vertical="automotive")
    graph.add_document(doc_id="d1", type="spec", content="x", source="wiki")
    graph.add_document(doc_id="d2", type="spec", content="x", source="wiki")
    graph.link_document_role("d1", "Developer", relevance_score=0.4)
    graph.link_document_role("d2", "Developer", relevance_score=0.8)

    docs = graph.fetch_relevant_documents("Carol", min_relevance=0.5)
    assert [d["doc_id"] for d in docs] == ["d2"]


def test_skill_gap_lists_unverified_mandatory_skills(graph: LearnovaXGraph) -> None:
    graph.add_engineer(name="Dan", persona="Architect", experience=10)
    graph.add_role(title="Architect", vertical="automotive")
    graph.add_skill(name="AUTOSAR", category="industrial-standard")
    graph.add_skill(name="ISO 26262", category="industrial-standard")
    graph.add_skill(name="Python", category="language")

    graph.link_role_skill("Architect", "AUTOSAR", is_mandatory=True)
    graph.link_role_skill("Architect", "ISO 26262", is_mandatory=True)
    graph.link_role_skill("Architect", "Python", is_mandatory=False)

    # Dan has Python verified, AUTOSAR only candidate, ISO 26262 not at all.
    graph.link_engineer_skill("Dan", "Python", status="Verified", score=0.9)
    graph.link_engineer_skill("Dan", "AUTOSAR", status="Candidate", score=0.5)

    gaps = {row["skill"] for row in graph.engineer_skill_gap("Dan")}
    assert gaps == {"AUTOSAR", "ISO 26262"}


def test_search_agent_skills_default_to_candidate() -> None:
    """Per Architect directive: every skill the Search Agent yields is Candidate."""
    from learnovax.search_agent import _normalize_skills
    matrix = {
        "personas": {
            "QA":        [{"skill": "Selenium", "status": "Mandatory", "category": "test"}],
            "Developer": [{"skill": "Python",   "status": "Mandatory", "category": "lang"}],
            "Architect": [{"skill": "AUTOSAR",  "status": "Mandatory", "category": "std"}],
        }
    }
    flat = _normalize_skills(matrix, vertical="automotive")
    assert len(flat) == 3
    assert all(s["status"] == "Candidate" for s in flat)
    assert all(s["is_mandatory"] is True for s in flat)
