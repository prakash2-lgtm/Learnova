"""
FastAPI backend for LearnovaX.

Every endpoint that triggers an agent is wrapped so its input (Ingress) and
output (Egress) hit `agent_activity.log` via the observability module.
The Observability Page in the frontend is then a tail of that log.
"""
from __future__ import annotations

import logging
import uuid
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from .assessment_agent import (
    publish_assessment,
    run_assessment_agent,
    update_assessment_question,
)
from .buddy_agent import (
    AlreadyApprovedError,
    MilestoneNotFoundError,
    OutOfOrderApprovalError,
    PathwayNotFoundError,
    approve_weekly_milestone,
    fetch_pending_milestones,
)
from .feedback_agent import run_feedback_agent
from .graph import LearnovaXGraph
from .kb_chat_agent import run_kb_chat_agent, submit_unclear_feedback
from .media_agent import run_media_agent
from .observability import log_agent_activity, set_context
from .pathway_agent import run_pathway_agent
from .resume_parser_agent import run_resume_parser_agent
from .search_agent import run_search_agent
from .seeding_agent import run_seeding_agent

log = logging.getLogger(__name__)

app = FastAPI(title="LearnovaX API", version="0.1.0")

# CORS — the Next.js dev server runs on :3000 and the FastAPI server on :8000.
# In production, replace allow_origins with the deployed frontend host.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------- middleware

@app.middleware("http")
async def trace_context_middleware(request: Request, call_next):
    """
    Bind a trace_id (and engagement_id if present) to the contextvars before
    the route handler runs, so every nested agent call inherits them.
    """
    trace_id = request.headers.get("x-trace-id") or uuid.uuid4().hex
    engagement_id = request.headers.get("x-engagement-id")
    set_context(engagement_id=engagement_id, trace_id=trace_id)
    response = await call_next(request)
    response.headers["x-trace-id"] = trace_id
    return response


# ------------------------------------------------------------------- schemas

class EngineerIn(BaseModel):
    name: str
    persona: str = Field(..., description="QA | Developer | Architect")
    experience: int
    is_locked: bool = False


class SearchRequest(BaseModel):
    engagement_id: str
    company_url: str
    job_board_urls: list[str] = Field(default_factory=list)


# -------------------------------------------------------------------- routes

@app.post("/engagements/{engagement_id}/engineers")
@log_agent_activity("api.add_engineer")
def api_add_engineer(engagement_id: str, body: EngineerIn) -> dict[str, Any]:
    set_context(engagement_id=engagement_id)
    with LearnovaXGraph(engagement_id) as g:
        return g.add_engineer(
            name=body.name,
            persona=body.persona,
            experience=body.experience,
            is_locked=body.is_locked,
        )


@app.get("/engagements/{engagement_id}/engineers/{name}/relevant-documents")
@log_agent_activity("api.fetch_relevant_documents")
def api_fetch_relevant_documents(
    engagement_id: str, name: str, min_relevance: float = 0.0, limit: int = 50
) -> list[dict[str, Any]]:
    set_context(engagement_id=engagement_id)
    with LearnovaXGraph(engagement_id) as g:
        return g.fetch_relevant_documents(name, min_relevance=min_relevance, limit=limit)


@app.post("/agents/search")
@log_agent_activity("api.run_search_agent")
async def api_run_search_agent(body: SearchRequest) -> dict[str, Any]:
    set_context(engagement_id=body.engagement_id)
    state = await run_search_agent({
        "engagement_id": body.engagement_id,
        "company_url": body.company_url,
        "job_board_urls": body.job_board_urls,
    })
    if "error" in state:
        raise HTTPException(status_code=502, detail=state["error"])
    return state["output"]


@app.post("/agents/resume-parser")
@log_agent_activity("api.run_resume_parser")
async def api_run_resume_parser(
    engagement_id: str = Form(...),
    persona_hint: str | None = Form(None),
    candidate_name_hint: str | None = Form(None),
    resume: UploadFile = File(...),
) -> dict[str, Any]:
    """
    Multipart upload: send the PDF as `resume`, with engagement_id (and optional
    persona/name hints) as form fields. The agent reads bytes directly so no
    temp file is written.
    """
    set_context(engagement_id=engagement_id)
    if resume.content_type not in ("application/pdf", "application/octet-stream"):
        raise HTTPException(status_code=415, detail=f"Expected PDF, got {resume.content_type}")
    pdf_bytes = await resume.read()
    if not pdf_bytes:
        raise HTTPException(status_code=400, detail="Empty file")

    state = await run_resume_parser_agent({
        "engagement_id": engagement_id,
        "resume_bytes": pdf_bytes,
        "persona_hint": persona_hint or "Developer",
        "candidate_name_hint": candidate_name_hint or "",
    })
    if "error" in state:
        raise HTTPException(status_code=502, detail=state["error"])
    return state["output"]


class SeedingRequest(BaseModel):
    engagement_id: str
    # Caller can pass either the Search Agent's output verbatim under
    # `search_output`, OR provide vertical/crawl_text/source_url directly
    # for testing or re-seeding.
    search_output: dict[str, Any] | None = None
    vertical: str | None = None
    crawl_text: str | None = None
    source_url: str | None = None


@app.post("/agents/seeding")
@log_agent_activity("api.run_seeding_agent")
async def api_run_seeding_agent(body: SeedingRequest) -> dict[str, Any]:
    """
    Generate the full ramp-up KB for an engagement and seed it into FalkorDB.
    Long-running endpoint (30+ LLM calls); consider running async/background
    in production via a job queue rather than holding the HTTP connection open.
    """
    set_context(engagement_id=body.engagement_id)
    state_in: dict[str, Any] = {"engagement_id": body.engagement_id}
    if body.search_output is not None:
        state_in["search_output"] = body.search_output
    if body.vertical:
        state_in["vertical"] = body.vertical
    if body.crawl_text:
        state_in["crawl_text"] = body.crawl_text
    if body.source_url:
        state_in["source_url"] = body.source_url

    state = await run_seeding_agent(state_in)
    if "error" in state:
        raise HTTPException(status_code=502, detail=state["error"])
    return state["output"]


class KBChatRequest(BaseModel):
    engagement_id: str
    question: str
    persona_hint: str | None = None
    force_refinement: bool = False


@app.post("/agents/kb-chat")
@log_agent_activity("api.run_kb_chat")
async def api_run_kb_chat(body: KBChatRequest) -> dict[str, Any]:
    set_context(engagement_id=body.engagement_id)
    state = await run_kb_chat_agent({
        "engagement_id": body.engagement_id,
        "question": body.question,
        "persona_hint": body.persona_hint or "",
        "force_refinement": body.force_refinement,
    })
    if "error" in state:
        raise HTTPException(status_code=502, detail=state["error"])
    return state["output"]


class UnclearFeedbackRequest(BaseModel):
    engagement_id: str
    answer_id: str
    user_note: str = ""
    citations: list[dict[str, str]] = Field(default_factory=list)


@app.post("/agents/kb-chat/feedback/unclear")
@log_agent_activity("api.kb_chat_feedback_unclear")
def api_kb_chat_feedback_unclear(body: UnclearFeedbackRequest) -> dict[str, Any]:
    """Mark an answer as 'Unclear'. The Feedback Agent (Agent 11) picks
    this up from agent_activity.log."""
    return submit_unclear_feedback(
        answer_id=body.answer_id,
        engagement_id=body.engagement_id,
        user_note=body.user_note,
        citations=body.citations,
    )


class MediaRequest(BaseModel):
    engagement_id: str
    voice: str = "rex"
    force_resynth: bool = False


@app.post("/agents/media")
@log_agent_activity("api.run_media_agent")
async def api_run_media_agent(body: MediaRequest) -> dict[str, Any]:
    """Synthesize TTS audio for every TTS Script Document in the engagement."""
    set_context(engagement_id=body.engagement_id)
    state = await run_media_agent({
        "engagement_id": body.engagement_id,
        "voice":         body.voice,
        "force_resynth": body.force_resynth,
    })
    if "error" in state:
        raise HTTPException(status_code=502, detail=state["error"])
    return state["output"]


# ============================================================ Assessment Agent

class AssessmentRequest(BaseModel):
    engagement_id: str
    engineer_name: str
    sla_hours: int | None = None


@app.post("/agents/assessment")
@log_agent_activity("api.run_assessment_agent")
async def api_run_assessment_agent(body: AssessmentRequest) -> dict[str, Any]:
    """Generate a JIT assessment for an Engineer; returns the PENDING draft."""
    set_context(engagement_id=body.engagement_id)
    state_in: dict[str, Any] = {
        "engagement_id": body.engagement_id,
        "engineer_name": body.engineer_name,
    }
    if body.sla_hours is not None:
        state_in["sla_hours"] = body.sla_hours
    state = await run_assessment_agent(state_in)
    if "error" in state:
        raise HTTPException(status_code=502, detail=state["error"])
    return state["output"]


class UpdateQuestionRequest(BaseModel):
    engagement_id: str
    assessment_id: str
    question_kind: str    # "mcq" | "debug_task"
    index: int
    updates: dict[str, Any]


@app.patch("/agents/assessment/question")
@log_agent_activity("api.update_assessment_question")
def api_update_assessment_question(body: UpdateQuestionRequest) -> dict[str, Any]:
    """Admin Override: edit one question in a PENDING Assessment."""
    try:
        return update_assessment_question(
            engagement_id=body.engagement_id,
            assessment_id=body.assessment_id,
            question_kind=body.question_kind,
            index=body.index,
            updates=body.updates,
        )
    except LookupError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


class PublishAssessmentRequest(BaseModel):
    engagement_id: str
    assessment_id: str


@app.post("/agents/assessment/publish")
@log_agent_activity("api.publish_assessment")
def api_publish_assessment(body: PublishAssessmentRequest) -> dict[str, Any]:
    """Admin Override: flip a PENDING Assessment to ACTIVE."""
    try:
        return publish_assessment(
            engagement_id=body.engagement_id,
            assessment_id=body.assessment_id,
        )
    except LookupError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=409, detail=str(e))


# ============================================================ Pathway Agent

class PathwayRequest(BaseModel):
    engagement_id: str
    engineer_name: str
    first_assessment_id: str | None = None


@app.post("/agents/pathway")
@log_agent_activity("api.run_pathway_agent")
async def api_run_pathway_agent(body: PathwayRequest) -> dict[str, Any]:
    """Synthesize the 4-week ramp-up Pathway for an Engineer."""
    set_context(engagement_id=body.engagement_id)
    state_in: dict[str, Any] = {
        "engagement_id": body.engagement_id,
        "engineer_name": body.engineer_name,
    }
    if body.first_assessment_id:
        state_in["first_assessment_id"] = body.first_assessment_id
    state = await run_pathway_agent(state_in)
    if "error" in state:
        raise HTTPException(status_code=502, detail=state["error"])
    return state["output"]


# ============================================================ Buddy Agent

class BuddyMilestonesRequest(BaseModel):
    engagement_id: str
    engineer_name: str


@app.get("/agents/buddy/milestones")
@log_agent_activity("api.fetch_pending_milestones")
def api_fetch_pending_milestones(
    engagement_id: str, engineer_name: str,
) -> dict[str, Any]:
    """List the engineer's pathway milestones with current status."""
    set_context(engagement_id=engagement_id)
    try:
        return fetch_pending_milestones(engagement_id, engineer_name)
    except PathwayNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))


class BuddyApprovalRequest(BaseModel):
    engagement_id: str
    engineer_name: str
    week_number: int
    buddy_comment: str = ""
    buddy_username: str = "Buddy_01"
    next_unlock_days: int = 7


@app.post("/agents/buddy/approve")
@log_agent_activity("api.approve_weekly_milestone")
def api_approve_weekly_milestone(body: BuddyApprovalRequest) -> dict[str, Any]:
    """Approve a weekly milestone — flips PENDING to ACTIVE, advances the week."""
    set_context(engagement_id=body.engagement_id)
    try:
        return approve_weekly_milestone(
            engagement_id=body.engagement_id,
            engineer_name=body.engineer_name,
            week_number=body.week_number,
            buddy_comment=body.buddy_comment,
            buddy_username=body.buddy_username,
            next_unlock_days=body.next_unlock_days,
        )
    except PathwayNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except MilestoneNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except OutOfOrderApprovalError as e:
        raise HTTPException(status_code=409, detail=str(e))
    except AlreadyApprovedError as e:
        raise HTTPException(status_code=409, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


# ============================================================ Feedback Agent

class FeedbackRequest(BaseModel):
    engagement_id: str
    since: str | None = None
    dry_run: bool = False


@app.post("/agents/feedback")
@log_agent_activity("api.run_feedback_agent")
async def api_run_feedback_agent(body: FeedbackRequest) -> dict[str, Any]:
    """Run the Self-Healing loop for an engagement."""
    set_context(engagement_id=body.engagement_id)
    state_in: dict[str, Any] = {
        "engagement_id": body.engagement_id,
        "dry_run":       body.dry_run,
    }
    if body.since:
        state_in["since"] = body.since
    state = await run_feedback_agent(state_in)
    if "error" in state:
        raise HTTPException(status_code=502, detail=state["error"])
    return state["output"]


# ============================================================ Observability + Content Health

import json as _json
import os as _os
from pathlib import Path as _Path


@app.get("/observability/tail")
def api_observability_tail(
    n: int = Query(200, ge=1, le=2000),
    engagement_id: str | None = None,
    event: str | None = None,
) -> dict[str, Any]:
    """Return the last `n` lines of agent_activity.log as parsed JSON records.
    Optional filters by engagement_id or event name. The frontend polls this
    every few seconds for the Observability Tail view."""
    log_path = _Path(_os.getenv("LEARNOVAX_LOG_FILE", "agent_activity.log"))
    if not log_path.exists():
        return {"records": [], "total_returned": 0, "log_path": str(log_path)}

    # Read tail efficiently — for files that fit in memory this is fine; for
    # huge logs you'd want a proper seek-from-end implementation.
    try:
        lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError as e:
        raise HTTPException(status_code=500, detail=f"could not read log: {e}")

    records: list[dict[str, Any]] = []
    # Walk from end, parse, filter, until we have n.
    for line in reversed(lines):
        line = line.strip()
        if not line:
            continue
        try:
            rec = _json.loads(line)
        except _json.JSONDecodeError:
            continue
        if engagement_id and rec.get("engagement_id") != engagement_id:
            continue
        if event and rec.get("event") != event:
            continue
        records.append(rec)
        if len(records) >= n:
            break
    records.reverse()       # show in chronological order in the UI
    return {"records": records, "total_returned": len(records),
            "log_path": str(log_path)}


@app.get("/content-health/gaps")
def api_list_knowledge_gaps(engagement_id: str) -> dict[str, Any]:
    """List all KnowledgeGap nodes for an engagement, ordered by severity desc.
    Frontend uses this for the Content Health tab."""
    set_context(engagement_id=engagement_id)
    with LearnovaXGraph(engagement_id) as g:
        # Inline Cypher — only one caller so far. Lift to a wrapper method
        # if a second caller appears.
        result = g.conn.execute(
            """
            MATCH (gap:KnowledgeGap)
            OPTIONAL MATCH (gap)-[:NEEDS_UPDATE_DOC]->(d:Document)
            OPTIONAL MATCH (gap)-[:NEEDS_UPDATE_ROLE]->(r:Role)
            RETURN gap.gap_id AS gap_id, gap.gap_kind AS gap_kind,
                   gap.severity_score AS severity_score,
                   gap.summary AS summary, gap.suggested_fix AS suggested_fix,
                   gap.evidence_event_ids AS evidence_event_ids,
                   gap.created_at AS created_at, gap.status AS status,
                   d.doc_id AS anchor_doc_id, r.title AS anchor_role
            ORDER BY gap.severity_score DESC
            """,
            {},
        )
        from .graph import _rows
        rows = _rows(result)
    return {
        "engagement_id": engagement_id,
        "gap_count": len(rows),
        "gaps": rows,
    }


@app.get("/healthz")
def healthz() -> dict[str, str]:
    return {"status": "ok"}
