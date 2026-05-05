"""
Hybrid inference engine for the KB Chat Agent.

Two paths:
    1. Ollama (Llama 3) — local, fast, default.
    2. Claude (Sonnet 4.6) — used when the retrieval bundle's
       `requires_refinement` flag is set (safety-critical compliance topics)
       OR when the user explicitly opts in via `force_refinement=True`.

The output shape is identical regardless of path so the agent doesn't care
which LLM produced it. Code-snippet docs are summarized inline so the LLM
gets a cleaner context window.
"""
from __future__ import annotations

import json
import logging
import os
import re
import time
from dataclasses import dataclass
from typing import Literal

import httpx

from .observability import _emit, log_agent_activity
from .rag_retriever import RetrievalBundle, RetrievedDoc, RetrievedTask

log = logging.getLogger(__name__)

OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.1")
ANTHROPIC_FALLBACK_MODEL = os.getenv("ANTHROPIC_FALLBACK_MODEL", "claude-sonnet-4-6")
ANTHROPIC_API_KEY_ENV = "ANTHROPIC_API_KEY"

InferenceSource = Literal["ollama", "claude_refinement"]

# Per-doc context budget (in chars). Big enough to capture the gist but small
# enough that 8 cited docs don't blow the context window.
PER_DOC_CHAR_BUDGET = 1500
PER_TASK_CHAR_BUDGET = 600


@dataclass
class InferenceResult:
    answer: str
    citations: list[dict[str, str]]
    suggestion: str | None
    source: InferenceSource
    latency_ms: float
    refinement_reason: str | None = None


_BASE_SYSTEM = """You are LearnovaX's senior technical assistant for engineers ramping up on a client engagement.

Answer the user's question using ONLY the provided context. If the context is insufficient,
say so explicitly — do not fabricate.

You MUST end your response with these two lines (exactly):
SOURCES: <comma-separated list of the source IDs you used>
SUGGEST: <ONE short follow-up the user might want next, OR "none">

The source IDs are doc_xxx and task_xxx tokens from the context. Cite only sources you
actually used. If you reference a code snippet from a technical_asset, explain how it
relates to any PRD or compliance standard mentioned in the context.

Use clear, direct prose. Do not use first person. Do not greet the user. Do not apologize.
"""

_REFINEMENT_SYSTEM = _BASE_SYSTEM + """

This question involves safety-critical compliance reasoning. Cross-reference EVERY relevant
document in the context before answering. When standards (e.g., ISO 26262, IEC 62304)
appear, name the specific clause/section if the context provides it, and never paraphrase
a requirement loosely. If two sources disagree, say so and cite both.
"""


# ============================================================ helpers


def _build_context(bundle: RetrievalBundle, *, max_docs: int = 8, max_tasks: int = 5) -> str:
    """Pack the retrieval bundle into a single context string for the LLM."""
    parts: list[str] = []
    if bundle.detected_standards:
        parts.append(f"Detected standards in question: {', '.join(bundle.detected_standards)}")
        parts.append("")

    parts.append("=== DOCUMENTS ===")
    for d in bundle.documents[:max_docs]:
        parts.append(f"[{d.doc_id}] type={d.type} title={d.title!r} via={d.via} score={d.score:.2f}")
        # For technical_assets, the content IS code — keep it intact up to budget.
        snippet = (d.content or "")[:PER_DOC_CHAR_BUDGET]
        parts.append(snippet)
        if d.mermaid_code:
            parts.append(f"(this document includes a Mermaid diagram, type={d.type})")
        parts.append("")

    parts.append("=== TASKS (Jira tickets) ===")
    for t in bundle.tasks[:max_tasks]:
        parts.append(
            f"[{t.task_id}] {t.issue_type} priority={t.priority} status={t.status} "
            f"title={t.title!r} via={t.via} score={t.score:.2f}"
        )
        parts.append((t.description or "")[:PER_TASK_CHAR_BUDGET])
        parts.append("")

    return "\n".join(parts)


# Match SOURCES: and SUGGEST: as the LAST occurrence in the answer, since the
# LLM may quote the format earlier when explaining itself.
_SOURCES_RE = re.compile(r"^SOURCES:\s*(.+?)\s*$", re.MULTILINE)
_SUGGEST_RE = re.compile(r"^SUGGEST:\s*(.+?)\s*$", re.MULTILINE)
_ID_TOKEN_RE = re.compile(r"\b(?:doc|task)_[a-f0-9]{8,}\b")


def _parse_llm_output(
    raw: str, bundle: RetrievalBundle
) -> tuple[str, list[dict[str, str]], str | None]:
    """
    Pull out the SOURCES and SUGGEST trailers, validate cited IDs against
    the bundle, and return (answer_body, citations, suggestion).

    Defensive: if the LLM forgets the trailers or cites IDs we didn't surface,
    we fall back to the bundle's top citations and emit a "none" suggestion.
    """
    sources_match = list(_SOURCES_RE.finditer(raw))
    suggest_match = list(_SUGGEST_RE.finditer(raw))

    cited_ids: list[str] = []
    if sources_match:
        cited_ids = _ID_TOKEN_RE.findall(sources_match[-1].group(1))

    suggestion: str | None = None
    if suggest_match:
        s = suggest_match[-1].group(1).strip()
        suggestion = None if s.lower() == "none" else s

    # Strip the trailers from the body.
    body = raw
    if sources_match:
        body = body[: sources_match[-1].start()].rstrip()
    elif suggest_match:
        body = body[: suggest_match[-1].start()].rstrip()
    body = body.strip()

    # Validate citations against the bundle. Anything the LLM hallucinated
    # gets dropped; if NOTHING remains, we synthesize from the top hits.
    valid_ids = {d.doc_id for d in bundle.documents} | {t.task_id for t in bundle.tasks}
    cited_ids = [cid for cid in cited_ids if cid in valid_ids]

    if not cited_ids:
        cited_ids = [c["id"] for c in bundle.all_citations()[:5]]

    citations = []
    by_id = {d.doc_id: d.to_citation() for d in bundle.documents}
    by_id.update({t.task_id: t.to_citation() for t in bundle.tasks})
    for cid in cited_ids:
        if cid in by_id:
            citations.append(by_id[cid])

    return body, citations, suggestion


# ============================================================ Ollama path


def _call_ollama(system: str, user: str, timeout: float = 120.0) -> tuple[str, float]:
    payload = {
        "model": OLLAMA_MODEL,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "stream": False,
        "options": {"temperature": 0.2},
    }
    start = time.perf_counter()
    with httpx.Client(timeout=timeout) as client:
        resp = client.post(f"{OLLAMA_HOST}/api/chat", json=payload)
        resp.raise_for_status()
        data = resp.json()
    latency_ms = (time.perf_counter() - start) * 1000
    return data.get("message", {}).get("content", "").strip(), latency_ms


# ============================================================ Claude path


def _claude_client():
    try:
        import anthropic
    except ImportError as e:
        raise RuntimeError("anthropic package not installed") from e
    api_key = os.getenv(ANTHROPIC_API_KEY_ENV)
    if not api_key:
        raise RuntimeError(f"Set {ANTHROPIC_API_KEY_ENV} for Claude refinement")
    return anthropic.Anthropic(api_key=api_key)


def _call_claude(system: str, user: str, max_tokens: int = 2048) -> tuple[str, float]:
    client = _claude_client()
    start = time.perf_counter()
    msg = client.messages.create(
        model=ANTHROPIC_FALLBACK_MODEL,
        max_tokens=max_tokens,
        system=system,
        messages=[{"role": "user", "content": user}],
    )
    latency_ms = (time.perf_counter() - start) * 1000
    text = "".join(b.text for b in msg.content if b.type == "text").strip()
    return text, latency_ms


def _emit_refinement(reason: str, latency_ms: float) -> None:
    _emit({
        "agent": "kb_chat.infer",
        "direction": "event",
        "event": "claude_refinement",
        "refinement_reason": reason,
        "claude_latency_ms": round(latency_ms, 2),
    })


# ============================================================ Orchestrator


@log_agent_activity("kb_chat.infer")
def infer(
    question: str,
    bundle: RetrievalBundle,
    *,
    force_refinement: bool = False,
) -> InferenceResult:
    """
    Run inference. Refinement triggers if:
      - The retrieval bundle says so (safety-critical standards detected), OR
      - The caller explicitly forced it.
    """
    use_refinement = force_refinement or bundle.requires_refinement
    refinement_reason: str | None = None

    context = _build_context(bundle)
    user_prompt = (
        f"Question: {question}\n\n"
        f"Retrieval confidence: {bundle.confidence:.2f}\n"
        f"--- Context ---\n{context}\n--- End context ---\n\n"
        "Answer the question using the context above. Remember to end with "
        "the SOURCES: and SUGGEST: lines."
    )

    if use_refinement:
        if bundle.requires_refinement:
            refinement_reason = (
                f"safety-critical standards in query: {', '.join(bundle.detected_standards)}"
            )
        else:
            refinement_reason = "force_refinement=True"
        raw, latency_ms = _call_claude(_REFINEMENT_SYSTEM, user_prompt)
        _emit_refinement(refinement_reason, latency_ms)
        source: InferenceSource = "claude_refinement"
    else:
        try:
            raw, latency_ms = _call_ollama(_BASE_SYSTEM, user_prompt)
            source = "ollama"
        except Exception as e:
            # Ollama down: fall through to Claude. Same as the hybrid miner pattern.
            log.warning("Ollama unreachable, falling back to Claude refinement: %s", e)
            refinement_reason = f"ollama_error: {type(e).__name__}: {e}"
            raw, latency_ms = _call_claude(_BASE_SYSTEM, user_prompt)
            _emit_refinement(refinement_reason, latency_ms)
            source = "claude_refinement"

    body, citations, suggestion = _parse_llm_output(raw, bundle)
    return InferenceResult(
        answer=body,
        citations=citations,
        suggestion=suggestion,
        source=source,
        latency_ms=latency_ms,
        refinement_reason=refinement_reason,
    )
