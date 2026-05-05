"""
Comprehensive KB Chat Agent (Agent 04) for LearnovaX.

Responsibility: Answer engineer questions over the engagement KB using
Graph-Augmented Retrieval (G-RAG) plus a hybrid LLM inference engine.

Pipeline:
    1. Retrieve   — rag_retriever.retrieve() runs entity extraction → seed
                    text/ID search → graph expansion. Produces a bundle
                    with confidence score and refinement flag.
    2. Infer      — rag_inference.infer() routes to Ollama (default) or
                    Claude (safety-critical compliance, or when forced).
    3. Shape      — Pull citations, validate, attach proactive suggestion.
    4. Log        — @log_agent_activity captures ingress/egress; an extra
                    "rag.confidence" event records the retrieval confidence
                    and inference source for the Observability page.

Feedback path: `submit_unclear_feedback()` records an "Unclear" flag tied
to the trace_id of the original answer, so Agent 11 (Feedback Agent) can
later pick the entry up and update source documentation.
"""
from __future__ import annotations

import asyncio
import logging
import time
import uuid
from typing import Any, TypedDict

from .observability import _emit, log_agent_activity, set_context
from .rag_inference import InferenceResult, infer
from .rag_retriever import RetrievalBundle, retrieve

log = logging.getLogger(__name__)

# Confidence floor: below this, we explicitly tell the user retrieval was
# weak. The Observability page can also alert on the same threshold.
LOW_CONFIDENCE_THRESHOLD = 0.30


class KBChatState(TypedDict, total=False):
    # ---- inputs ----
    engagement_id: str
    question: str
    persona_hint: str            # optional — bias retrieval toward a persona later
    force_refinement: bool       # caller can demand the Claude path
    base_dir: str                # for tests; defaults to /data

    # ---- outputs ----
    output: dict[str, Any]
    error: str


@log_agent_activity("kb_chat.run")
async def run_kb_chat_agent(state: KBChatState) -> KBChatState:
    """LangGraph-compatible node. See module docstring for pipeline."""
    engagement_id = state.get("engagement_id")
    question = (state.get("question") or "").strip()
    if not engagement_id:
        return {**state, "error": "engagement_id is required"}
    if not question:
        return {**state, "error": "question is required"}

    set_context(engagement_id=engagement_id)
    base_dir = state.get("base_dir", "/data")
    force_refinement = bool(state.get("force_refinement", False))

    # Generate a stable answer_id so feedback can reference this exact answer.
    answer_id = f"ans_{uuid.uuid4().hex[:12]}"

    # --- 1. Retrieve ---
    try:
        bundle = await asyncio.to_thread(
            retrieve, question, engagement_id=engagement_id, base_dir=base_dir
        )
    except Exception as e:
        log.exception("retrieval failed")
        return {**state, "error": f"retrieval_failed: {e}"}

    # --- 2. Infer ---
    try:
        result = await asyncio.to_thread(
            infer, question, bundle, force_refinement=force_refinement
        )
    except Exception as e:
        log.exception("inference failed")
        return {**state, "error": f"inference_failed: {e}"}

    # --- 3. Confidence event (observability page consumes this) ---
    _emit({
        "agent": "kb_chat.run",
        "direction": "event",
        "event": "rag_confidence",
        "answer_id": answer_id,
        "confidence": bundle.confidence,
        "inference_source": result.source,
        "refinement_reason": result.refinement_reason,
        "retrieval_total_hits": bundle.total_hits,
        "detected_standards": bundle.detected_standards,
        "explicit_ids": bundle.explicit_ids,
        "low_confidence": bundle.confidence < LOW_CONFIDENCE_THRESHOLD,
    })

    # --- 4. Shape final answer ---
    answer_text = result.answer
    if bundle.confidence < LOW_CONFIDENCE_THRESHOLD:
        answer_text = (
            "*(Retrieval confidence is low — this answer may be incomplete.)*\n\n"
            + answer_text
        )

    output = {
        "answer_id":        answer_id,
        "engagement_id":    engagement_id,
        "question":         question,
        "answer":           answer_text,
        "citations":        result.citations,
        "suggestion":       result.suggestion,
        "confidence":       bundle.confidence,
        "inference": {
            "source":             result.source,
            "latency_ms":         result.latency_ms,
            "refinement_reason":  result.refinement_reason,
        },
        "retrieval": {
            "total_hits":         bundle.total_hits,
            "documents_returned": len(bundle.documents),
            "tasks_returned":     len(bundle.tasks),
            "detected_standards": bundle.detected_standards,
            "explicit_ids":       bundle.explicit_ids,
        },
    }
    return {**state, "output": output}


# ============================================================ Feedback


@log_agent_activity("kb_chat.feedback_unclear")
def submit_unclear_feedback(
    answer_id: str,
    engagement_id: str,
    *,
    user_note: str = "",
    citations: list[dict[str, str]] | None = None,
) -> dict[str, Any]:
    """
    Record an 'Unclear' flag against an answer. Agent 11 (Feedback Agent)
    consumes the resulting log event to update source documentation.

    We don't write to the graph here — the Feedback Agent owns that side
    effect. We just emit a structured event with everything needed to act:
      - the answer_id for traceability
      - the user's note (optional free text)
      - the citation list so the Feedback Agent knows which sources are suspect
    """
    set_context(engagement_id=engagement_id)
    feedback_id = f"fb_{uuid.uuid4().hex[:12]}"
    payload = {
        "agent": "kb_chat.run",
        "direction": "event",
        "event": "unclear_feedback",
        "feedback_id": feedback_id,
        "answer_id": answer_id,
        "user_note": user_note[:1000],
        "citations": citations or [],
        "timestamp_received": time.time(),
        # Sentinel field so Agent 11 can filter the log easily:
        "needs_action_by": "feedback_agent",
    }
    _emit(payload)
    return {"feedback_id": feedback_id, "status": "recorded"}
