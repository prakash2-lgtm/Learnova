"""
Tests for the G-RAG retriever module.
"""
from __future__ import annotations

from unittest.mock import patch

import pytest

from learnovax.rag_retriever import (
    KNOWN_STANDARDS,
    SAFETY_CRITICAL_STANDARDS,
    RetrievalBundle,
    RetrievedDoc,
    RetrievedTask,
    _compute_confidence,
    _doc_title_from_content,
    _text_score,
    extract_entities,
    retrieve,
)


# --- entity extraction ----------------------------------------------------

def test_extract_doc_id() -> None:
    e = extract_entities("Tell me about doc_a1b2c3d4e5f6")
    assert e["doc_ids"] == ["doc_a1b2c3d4e5f6"]
    assert e["task_ids"] == []


def test_extract_task_id() -> None:
    e = extract_entities("What's the status of task_deadbeef1234?")
    assert e["task_ids"] == ["task_deadbeef1234"]


def test_extract_known_standards_case_insensitive() -> None:
    e = extract_entities("How does autosar relate to ISO 26262?")
    assert "AUTOSAR" in e["standards"]
    assert "ISO 26262" in e["standards"]


def test_extract_no_entities() -> None:
    e = extract_entities("How do I deploy the service?")
    assert e == {"doc_ids": [], "task_ids": [], "standards": []}


def test_safety_critical_subset() -> None:
    """Sanity check that the refinement trigger list is a subset of known."""
    for s in SAFETY_CRITICAL_STANDARDS:
        assert s in KNOWN_STANDARDS


# --- title extraction -----------------------------------------------------

def test_title_from_h1() -> None:
    md = "# Feature Spec: Onboarding\n\nBody text..."
    assert _doc_title_from_content(md, "Feature Spec") == "Feature Spec: Onboarding"


def test_title_falls_back_to_type_when_no_h1() -> None:
    assert _doc_title_from_content("just body text", "Runbook") == "Runbook"


# --- text scoring ---------------------------------------------------------

def test_text_score_full_overlap() -> None:
    assert _text_score("AUTOSAR diagnostic events", "AUTOSAR diagnostic events here") == 1.0


def test_text_score_no_overlap() -> None:
    assert _text_score("xyzzy plugh", "completely unrelated content") == 0.0


def test_text_score_partial() -> None:
    score = _text_score("AUTOSAR python kafka", "We use Python heavily.")
    assert 0.0 < score < 1.0


def test_text_score_ignores_short_tokens() -> None:
    """Tokens < 3 chars are noise; should be filtered."""
    s = _text_score("a b c d", "anything goes here")
    assert s == 0.0


# --- confidence math ------------------------------------------------------

def test_confidence_zero_when_empty() -> None:
    bundle = RetrievalBundle(query="x")
    assert _compute_confidence(bundle) == 0.0


def test_confidence_id_anchored_dominates() -> None:
    """An explicit ID hit should be high-confidence even with one source."""
    bundle = RetrievalBundle(
        query="doc_abc",
        documents=[RetrievedDoc(
            doc_id="doc_abc12345678", type="x", title="t", source="", content="", score=1.0,
        )],
        explicit_ids=["doc_abc12345678"],
    )
    c = _compute_confidence(bundle)
    # 0.45 (anchored) + 0.40 * 1.0 (top) + 0.15 * (1/6) ≈ 0.875
    assert c > 0.8


def test_confidence_text_only_is_capped() -> None:
    """Pure text-match retrieval shouldn't exceed ~0.55 for one weak hit."""
    bundle = RetrievalBundle(
        query="something",
        documents=[RetrievedDoc(
            doc_id="doc_123", type="x", title="t", source="", content="", score=0.4,
        )],
    )
    c = _compute_confidence(bundle)
    assert 0.0 < c < 0.5


# --- retrieve() orchestration ---------------------------------------------


class _FakeGraph:
    """Mock for LearnovaXGraph capable of supporting the retriever's calls."""

    def __init__(self, *a, **kw):
        self.docs: dict[str, dict] = {}
        self.tasks: dict[str, dict] = {}
        # simple keyword index: list of (doc, keywords)
        self.doc_keywords: list[tuple[dict, list[str]]] = []
        self.task_keywords: list[tuple[dict, list[str]]] = []
        self.expansions_for_task: dict[str, list[dict]] = {}
        self.expansions_for_doc: dict[str, dict] = {}

    def __enter__(self): return self
    def __exit__(self, *exc): return None

    def fetch_document(self, did):
        return dict(self.docs[did]) if did in self.docs else None

    def fetch_task(self, tid):
        return dict(self.tasks[tid]) if tid in self.tasks else None

    def search_documents_by_text(self, q, limit=20):
        ql = q.lower()
        return [d for d, kws in self.doc_keywords if any(k in ql for k in kws)][:limit]

    def search_tasks_by_text(self, q, limit=20):
        ql = q.lower()
        return [t for t, kws in self.task_keywords if any(k in ql for k in kws)][:limit]

    def expand_neighbors_for_task(self, tid, limit_per_persona=3):
        return self.expansions_for_task.get(tid, [])

    def expand_neighbors_for_document(self, did, limit=8):
        return self.expansions_for_doc.get(did, {"documents": [], "tasks": []})


def _doc_row(doc_id, type_="Feature Spec", content="# Title\n\nbody"):
    return {
        "doc_id": doc_id, "type": type_, "content": content,
        "source": "https://example.com", "mermaid_code": "",
    }


def _task_row(task_id, issue_type="Story", title="A ticket", description="body"):
    return {
        "task_id": task_id, "issue_type": issue_type, "title": title,
        "description": description, "status": "To Do", "priority": "Medium",
    }


def test_retrieve_explicit_doc_id_gets_id_match() -> None:
    g = _FakeGraph()
    g.docs["doc_abc12345678"] = _doc_row("doc_abc12345678", content="# Spec\n\nABS feature")

    with patch("learnovax.rag_retriever.LearnovaXGraph", return_value=g):
        bundle = retrieve("Tell me about doc_abc12345678", engagement_id="e1")

    assert len(bundle.documents) == 1
    assert bundle.documents[0].via == "id_match"
    assert bundle.documents[0].score == 1.0
    assert bundle.confidence > 0.5  # id-anchored should be high


def test_retrieve_text_search_finds_matches() -> None:
    g = _FakeGraph()
    g.doc_keywords = [
        (_doc_row("doc_111", content="# AUTOSAR DEM\n\nDiag events..."), ["autosar", "dem"]),
        (_doc_row("doc_222", content="# Unrelated\n\nfoo"),               ["foo"]),
    ]
    with patch("learnovax.rag_retriever.LearnovaXGraph", return_value=g):
        bundle = retrieve("How do I configure AUTOSAR DEM?", engagement_id="e1")

    ids = {d.doc_id for d in bundle.documents}
    assert "doc_111" in ids
    assert "doc_222" not in ids


def test_retrieve_safety_critical_sets_refinement_flag() -> None:
    g = _FakeGraph()
    with patch("learnovax.rag_retriever.LearnovaXGraph", return_value=g):
        bundle = retrieve("How does ISO 26262 affect testing?", engagement_id="e1")

    assert "ISO 26262" in bundle.detected_standards
    assert bundle.requires_refinement is True


def test_retrieve_non_safety_critical_no_refinement() -> None:
    g = _FakeGraph()
    with patch("learnovax.rag_retriever.LearnovaXGraph", return_value=g):
        bundle = retrieve("How do I run unit tests?", engagement_id="e1")

    assert bundle.requires_refinement is False


def test_retrieve_graph_expansion_from_task_seed() -> None:
    """A Jira ticket seed should pull in the related Spec via graph expansion."""
    g = _FakeGraph()
    g.task_keywords = [(_task_row("task_aaa11122233", title="Implement feature X"), ["feature"])]
    g.expansions_for_task["task_aaa11122233"] = [
        {**_doc_row("doc_spec_1", type_="Feature Spec",
                    content="# Feature X spec\n\nbody"),
         "via_role": "Developer", "combined_score": 0.9},
    ]
    with patch("learnovax.rag_retriever.LearnovaXGraph", return_value=g):
        bundle = retrieve("Tell me about the feature work", engagement_id="e1")

    assert any(t.task_id == "task_aaa11122233" for t in bundle.tasks)
    assert any(d.doc_id == "doc_spec_1" and d.via == "graph_expand" for d in bundle.documents)


def test_retrieve_empty_query_returns_empty_bundle() -> None:
    bundle = retrieve("", engagement_id="e1")
    assert bundle.total_hits == 0
    assert bundle.confidence == 0.0


def test_retrieved_doc_to_citation_shape() -> None:
    d = RetrievedDoc(doc_id="doc_x", type="Runbook", title="Deploy", source="x", content="")
    assert d.to_citation() == {"id": "doc_x", "type": "Runbook", "title": "Deploy"}


def test_retrieved_task_to_citation_shape() -> None:
    t = RetrievedTask(
        task_id="task_y", issue_type="Bug", title="Fix x",
        description="", status="To Do", priority="High",
    )
    assert t.to_citation() == {"id": "task_y", "type": "Jira Bug", "title": "Fix x"}
