"""
Tests for the RAG inference engine.

Mocks Ollama (httpx) and Claude (anthropic SDK) so the suite runs offline.
"""
from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from learnovax.rag_inference import (
    _build_context,
    _parse_llm_output,
    infer,
)
from learnovax.rag_retriever import RetrievalBundle, RetrievedDoc, RetrievedTask


# ---- helpers --------------------------------------------------------------

def _bundle_with_docs(*doc_ids, requires_refinement=False, standards=()) -> RetrievalBundle:
    docs = [
        RetrievedDoc(
            doc_id=did, type="Feature Spec", title=f"Title for {did}",
            source="https://x", content=f"# Title for {did}\n\ncontent {did}",
            score=0.8, via="text_match",
        )
        for did in doc_ids
    ]
    return RetrievalBundle(
        query="q", documents=docs, requires_refinement=requires_refinement,
        detected_standards=list(standards), confidence=0.7,
    )


def _bundle_with_tasks(*task_ids) -> RetrievalBundle:
    tasks = [
        RetrievedTask(
            task_id=tid, issue_type="Bug", title=f"Bug {tid}",
            description=f"desc {tid}", status="To Do", priority="High",
            score=0.7, via="text_match",
        )
        for tid in task_ids
    ]
    return RetrievalBundle(query="q", tasks=tasks, confidence=0.6)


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


def _claude_message(text: str) -> MagicMock:
    block = MagicMock(); block.type = "text"; block.text = text
    msg = MagicMock(); msg.content = [block]
    return msg


def _claude_client_returning(text: str):
    cli = MagicMock()
    cli.messages.create = MagicMock(return_value=_claude_message(text))
    return cli


# ---- context builder -----------------------------------------------------

def test_build_context_includes_doc_and_task_blocks() -> None:
    bundle = _bundle_with_docs("doc_1abc12345678")
    bundle.tasks = [RetrievedTask(
        task_id="task_xyz12345678", issue_type="Story", title="Build it",
        description="story body", status="In Progress", priority="High", score=0.5,
    )]
    ctx = _build_context(bundle)
    assert "[doc_1abc12345678]" in ctx
    assert "[task_xyz12345678]" in ctx
    assert "DOCUMENTS" in ctx
    assert "TASKS" in ctx


def test_build_context_surfaces_detected_standards() -> None:
    bundle = _bundle_with_docs("doc_x12345678", standards=["ISO 26262"])
    ctx = _build_context(bundle)
    assert "ISO 26262" in ctx


# ---- output parsing ------------------------------------------------------

def test_parse_extracts_sources_and_suggestion() -> None:
    bundle = _bundle_with_docs("doc_1abc12345678", "doc_2def12345678")
    raw = (
        "The system uses an event-driven model.\n\n"
        "Detail goes here.\n\n"
        "SOURCES: doc_1abc12345678, doc_2def12345678\n"
        "SUGGEST: Would you like to see the architecture diagram?"
    )
    body, citations, suggestion = _parse_llm_output(raw, bundle)
    assert "event-driven model" in body
    assert "SOURCES:" not in body
    assert "SUGGEST:" not in body
    cited_ids = {c["id"] for c in citations}
    assert cited_ids == {"doc_1abc12345678", "doc_2def12345678"}
    assert suggestion == "Would you like to see the architecture diagram?"


def test_parse_handles_none_suggestion() -> None:
    bundle = _bundle_with_docs("doc_aaaa12345678")
    raw = "Answer body.\nSOURCES: doc_aaaa12345678\nSUGGEST: none"
    _, _, suggestion = _parse_llm_output(raw, bundle)
    assert suggestion is None


def test_parse_drops_hallucinated_citations() -> None:
    """Anything the LLM cites that isn't in the bundle gets discarded."""
    bundle = _bundle_with_docs("doc_real12345678")
    raw = (
        "Body.\n"
        "SOURCES: doc_real12345678, doc_fake99999999\n"
        "SUGGEST: none"
    )
    _, citations, _ = _parse_llm_output(raw, bundle)
    assert {c["id"] for c in citations} == {"doc_real12345678"}


def test_parse_falls_back_to_top_hits_if_no_sources_line() -> None:
    bundle = _bundle_with_docs("doc_1aaa12345678", "doc_2bbb12345678")
    raw = "An answer with no trailers at all."
    _, citations, suggestion = _parse_llm_output(raw, bundle)
    assert len(citations) >= 1
    assert suggestion is None


# ---- infer() routing -----------------------------------------------------

def test_infer_uses_ollama_for_normal_query() -> None:
    bundle = _bundle_with_docs("doc_x12345678")
    raw = "Answer.\nSOURCES: doc_x12345678\nSUGGEST: none"
    with patch("httpx.Client", return_value=_ollama_client(_ollama_resp(raw))):
        result = infer("How do I deploy?", bundle)
    assert result.source == "ollama"
    assert result.refinement_reason is None
    assert "Answer" in result.answer


def test_infer_uses_claude_when_refinement_required() -> None:
    bundle = _bundle_with_docs(
        "doc_x12345678", requires_refinement=True, standards=["ISO 26262"]
    )
    raw = "Compliance answer.\nSOURCES: doc_x12345678\nSUGGEST: none"
    fake_claude = _claude_client_returning(raw)
    with (
        patch("httpx.Client", return_value=_ollama_client(_ollama_resp("should not be used"))),
        patch("learnovax.rag_inference._claude_client", return_value=fake_claude),
    ):
        result = infer("Walk me through ISO 26262 ASIL-D requirements", bundle)
    assert result.source == "claude_refinement"
    assert "ISO 26262" in result.refinement_reason
    # Ollama should not have been called when refinement is required upfront.
    fake_claude.messages.create.assert_called_once()


def test_infer_force_refinement_overrides_default_routing() -> None:
    bundle = _bundle_with_docs("doc_y12345678")  # no standards, default = Ollama
    raw = "Forced answer.\nSOURCES: doc_y12345678\nSUGGEST: none"
    fake_claude = _claude_client_returning(raw)
    with patch("learnovax.rag_inference._claude_client", return_value=fake_claude):
        result = infer("anything", bundle, force_refinement=True)
    assert result.source == "claude_refinement"
    assert result.refinement_reason == "force_refinement=True"


def test_infer_falls_back_to_claude_when_ollama_unreachable() -> None:
    import httpx

    bundle = _bundle_with_docs("doc_z12345678")
    raw = "Fallback answer.\nSOURCES: doc_z12345678\nSUGGEST: none"

    bad_client = MagicMock()
    bad_client.__enter__ = MagicMock(return_value=bad_client)
    bad_client.__exit__ = MagicMock(return_value=None)
    bad_client.post = MagicMock(side_effect=httpx.ConnectError("refused"))

    fake_claude = _claude_client_returning(raw)
    with (
        patch("httpx.Client", return_value=bad_client),
        patch("learnovax.rag_inference._claude_client", return_value=fake_claude),
    ):
        result = infer("anything", bundle)

    assert result.source == "claude_refinement"
    assert "ConnectError" in result.refinement_reason
