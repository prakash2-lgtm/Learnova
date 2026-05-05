"""
Assessment Agent (Agent 06) for the LearnovaX LangGraph mesh.

Responsibility: Generate a Just-In-Time skill assessment for one Engineer in
one engagement, persist it as a PENDING `Assessment` node, and fire an SLA
notification to the Admin so the HITL review window starts.

Pipeline:
    1. Retrieve   — engineer's persona + skill gaps + 3-5 high-relevance
                    Documents and 3-5 high-relevance Tasks.
    2. Synthesize — 10 MCQs + 2 Logic Debugging tasks via the hybrid
                    Ollama → Claude pipeline (assessment_synth.py).
                    Difficulty calibrated by persona; ≥3 MCQs are multi-hop.
    3. Persist    — Assessment node with status='PENDING', payload=JSON,
                    review_deadline = now + SLA_HOURS, pending_since = now.
    4. SLA        — notifications.send_sla_notification() against the email
                    on the engagement's Admin node.
    5. Egress     — observability event including question_source_ids for
                    full traceability per the directive.

Plus admin-side helpers for the HITL workflow:
    - update_assessment_question(): edit one question in place.
    - publish_assessment(): flip PENDING → ACTIVE after admin approval.
"""
from __future__ import annotations

import asyncio
import json
import logging
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any, TypedDict

from .assessment_synth import (
    DIFFICULTY_BY_PERSONA,
    MIN_MULTI_HOP,
    NUM_DEBUG_TASKS,
    NUM_MCQS,
    QuestionSynthResult,
    synthesize_questions,
)
from .graph import LearnovaXGraph
from .notifications import send_sla_notification
from .observability import _emit, log_agent_activity, set_context

log = logging.getLogger(__name__)

# SLA window from PENDING creation to expected admin review. Per directive: 5h.
SLA_HOURS = 5

# How many seed Documents and Tasks we feed into the synthesis prompt. The
# directive says "3-5"; we go with 5 of each so the LLM has enough variety
# to satisfy the multi-hop floor.
NUM_SEED_DOCS = 5
NUM_SEED_TASKS = 5


class AssessmentAgentState(TypedDict, total=False):
    # ---- inputs ----
    engagement_id: str
    engineer_name: str
    base_dir: str          # for tests; defaults to /data
    sla_hours: int         # override the default SLA window

    # ---- outputs ----
    output: dict[str, Any]
    error: str


# ============================================================ retrieval


def _gather_seeds(
    engagement_id: str,
    engineer_name: str,
    base_dir: str,
) -> dict[str, Any]:
    """
    Collect everything the synthesizer needs in one graph session.

    Returns:
      - engineer:    Engineer node row (including persona)
      - skill_gaps:  list of {skill, category} from engineer_skill_gap()
      - documents:   top-N persona-relevant docs (proxy for "recently read"
                     until a real READ-edge tracker is wired in)
      - tasks:       Tasks linked to the engineer's role via TASK_RELEVANT_TO,
                     ranked by relevance score
      - admin:       Admin node row (for the SLA email recipient)
    """
    with LearnovaXGraph(engagement_id, base_dir=base_dir) as g:
        engineer = g.fetch_engineer(engineer_name)
        if engineer is None:
            raise LookupError(f"Engineer {engineer_name!r} not found in engagement {engagement_id}")

        skill_gaps = g.engineer_skill_gap(engineer_name)
        # fetch_relevant_documents already joins via Engineer.persona == Role.title
        # and orders by relevance_score DESC. That ordering is our proxy for
        # "recently read" — when the front-end wires up read-tracking, swap
        # this for a query against the new READ edge.
        docs = g.fetch_relevant_documents(
            engineer_name, min_relevance=0.5, limit=NUM_SEED_DOCS,
        )
        # The directive specifies that Logic Debugging tasks must be derived
        # from technical_asset nodes. The persona-relevance ranking can
        # squeeze technical_assets out of the top-N for personas like QA
        # whose technical_asset weight is lower (0.75). Top up by listing
        # technical_assets for this engagement and merging in any that
        # weren't already included — they go to the front so the LLM
        # encounters them prominently in the prompt.
        try:
            code_docs = g.list_documents_by_type("technical_asset", limit=10)
            existing_ids = {d.get("doc_id") for d in docs}
            extras = [d for d in code_docs if d.get("doc_id") not in existing_ids]
            # Front-load the merged extras; cap total to avoid context bloat.
            docs = (extras[:3] + docs)[:NUM_SEED_DOCS + 3]
        except Exception as e:
            # If list_documents_by_type isn't available in the wrapper yet,
            # fall back gracefully — the existing docs may still include
            # technical_assets via the relevance-ranked path.
            log.warning("technical_asset top-up skipped: %s", e)
        # Tasks: we don't have an Engineer→Role edge yet, so we route via
        # the engineer's persona. Same logic as fetch_relevant_documents,
        # but for tasks. This is one cypher query, kept inline rather than
        # added to graph.py until we have a second caller.
        result = g.conn.execute(
            """
            MATCH (e:Engineer {name: $name})
            MATCH (r:Role) WHERE r.title = e.persona
            MATCH (t:Task)-[rel:TASK_RELEVANT_TO]->(r)
            WHERE rel.relevance_score >= 0.5
            RETURN t.task_id        AS task_id,
                   t.issue_type     AS issue_type,
                   t.title          AS title,
                   t.description    AS description,
                   t.status         AS status,
                   t.priority       AS priority,
                   rel.relevance_score AS relevance_score
            ORDER BY rel.relevance_score DESC
            LIMIT $lim
            """,
            {"name": engineer_name, "lim": NUM_SEED_TASKS},
        )
        from .graph import _rows
        tasks = _rows(result)

        admin = g.get_admin_for_engagement(engagement_id)

    return {
        "engineer":   engineer,
        "skill_gaps": skill_gaps,
        "documents":  docs,
        "tasks":      tasks,
        "admin":      admin,
    }


# ============================================================ persistence


def _persist_assessment(
    engagement_id: str,
    base_dir: str,
    assessment_id: str,
    engineer_name: str,
    pending_since: str,
    review_deadline: str,
    payload_json: str,
) -> None:
    with LearnovaXGraph(engagement_id, base_dir=base_dir) as g:
        g.add_assessment(
            assessment_id=assessment_id,
            engineer_name=engineer_name,
            status="PENDING",
            pending_since=pending_since,
            review_deadline=review_deadline,
            payload=payload_json,
        )


# ============================================================ main agent


@log_agent_activity("assessment_agent.run")
async def run_assessment_agent(state: AssessmentAgentState) -> AssessmentAgentState:
    """
    LangGraph-compatible node. See module docstring for pipeline.
    """
    engagement_id = state.get("engagement_id")
    engineer_name = state.get("engineer_name")
    if not engagement_id:
        return {**state, "error": "engagement_id is required"}
    if not engineer_name:
        return {**state, "error": "engineer_name is required"}

    set_context(engagement_id=engagement_id)
    base_dir = state.get("base_dir", "/data")
    sla_hours = int(state.get("sla_hours") or SLA_HOURS)

    # --- 1. Retrieve ---
    try:
        seeds = await asyncio.to_thread(
            _gather_seeds, engagement_id, engineer_name, base_dir
        )
    except LookupError as e:
        return {**state, "error": str(e)}
    except Exception as e:
        log.exception("seed retrieval failed")
        return {**state, "error": f"retrieval_failed: {e}"}

    documents = seeds["documents"]
    tasks = seeds["tasks"]
    if not documents and not tasks:
        return {**state, "error": (
            "no source artifacts found for this engineer; ensure the seeding "
            "agent has run and the engineer's persona is set correctly"
        )}

    persona = seeds["engineer"].get("persona") or "Developer"

    # --- 2. Synthesize ---
    try:
        synth: QuestionSynthResult = await asyncio.to_thread(
            synthesize_questions,
            persona,
            seeds["skill_gaps"],
            documents,
            tasks,
        )
    except Exception as e:
        log.exception("question synthesis failed")
        return {**state, "error": f"synthesis_failed: {e}"}

    # --- 3. Persist ---
    assessment_id = f"assess_{uuid.uuid4().hex[:12]}"
    now = datetime.now(timezone.utc)
    pending_since = now.isoformat()
    review_deadline = (now + timedelta(hours=sla_hours)).isoformat()

    payload = {
        "engineer_name":    engineer_name,
        "persona":          persona,
        "difficulty":       DIFFICULTY_BY_PERSONA.get(persona, "Medium"),
        "mcqs":             synth.mcqs,
        "debug_tasks":      synth.debug_tasks,
        "synth_source":     synth.source,
        "synth_latency_ms": synth.latency_ms,
        "synth_fallback_reason": synth.fallback_reason,
    }
    payload_json = json.dumps(payload)

    try:
        await asyncio.to_thread(
            _persist_assessment,
            engagement_id, base_dir, assessment_id, engineer_name,
            pending_since, review_deadline, payload_json,
        )
    except Exception as e:
        log.exception("assessment persistence failed")
        return {**state, "error": f"persist_failed: {e}"}

    # --- 4. SLA notification ---
    notification_record: dict[str, Any] | None = None
    admin = seeds["admin"]
    if admin and admin.get("email"):
        try:
            notification_record = await asyncio.to_thread(
                send_sla_notification,
                admin["email"],
                assessment_id,
                review_deadline,
            )
        except Exception as e:
            # SLA failure shouldn't fail the whole assessment — surface in egress.
            log.warning("SLA notification failed (non-fatal): %s", e)
            notification_record = {"status": "failed", "error": str(e)}
    else:
        log.warning("No admin email on engagement %s; SLA notification skipped", engagement_id)
        notification_record = {"status": "skipped", "reason": "no_admin_email"}

    # --- 5. Observability event with traceability per directive ---
    question_source_ids = _collect_source_ids(synth)
    multi_hop_count = sum(1 for q in synth.mcqs if q.get("multi_hop"))
    _emit({
        "agent": "assessment_agent.run",
        "direction": "event",
        "event": "assessment_synthesized",
        "assessment_id":       assessment_id,
        "engineer_name":       engineer_name,
        "persona":             persona,
        "difficulty":          DIFFICULTY_BY_PERSONA.get(persona, "Medium"),
        "synth_source":        synth.source,
        "mcq_count":           len(synth.mcqs),
        "debug_task_count":    len(synth.debug_tasks),
        "multi_hop_count":     multi_hop_count,
        "multi_hop_floor_met": multi_hop_count >= MIN_MULTI_HOP,
        "question_source_ids": question_source_ids,   # ← directive
        "review_deadline":     review_deadline,
        "sla_notification_id": (notification_record or {}).get("notification_id"),
    })

    output = {
        "assessment_id":   assessment_id,
        "engagement_id":   engagement_id,
        "engineer_name":   engineer_name,
        "persona":         persona,
        "difficulty":      DIFFICULTY_BY_PERSONA.get(persona, "Medium"),
        "status":          "PENDING",
        "pending_since":   pending_since,
        "review_deadline": review_deadline,
        "summary": {
            "mcq_count":           len(synth.mcqs),
            "debug_task_count":    len(synth.debug_tasks),
            "multi_hop_count":     multi_hop_count,
            "multi_hop_floor_met": multi_hop_count >= MIN_MULTI_HOP,
            "synth_source":        synth.source,
            "synth_latency_ms":    synth.latency_ms,
            "fallback_reason":     synth.fallback_reason,
            "seed_documents":      len(documents),
            "seed_tasks":          len(tasks),
            "skill_gap_count":     len(seeds["skill_gaps"]),
        },
        "questions": {
            "mcqs":        synth.mcqs,
            "debug_tasks": synth.debug_tasks,
        },
        "question_source_ids": question_source_ids,
        "sla_notification":    notification_record,
        "admin": {
            "username": (admin or {}).get("username"),
            "email":    (admin or {}).get("email"),
        } if admin else None,
    }
    return {**state, "output": output}


def _collect_source_ids(synth: QuestionSynthResult) -> list[str]:
    """De-duplicated, order-preserving union of source_ids across all questions."""
    seen: set[str] = set()
    out: list[str] = []
    for q in synth.mcqs:
        for sid in q.get("source_ids", []):
            if sid not in seen:
                seen.add(sid)
                out.append(sid)
    for t in synth.debug_tasks:
        for sid in t.get("source_ids", []):
            if sid not in seen:
                seen.add(sid)
                out.append(sid)
    return out


# ============================================================ Admin Override


@log_agent_activity("assessment_agent.update_question")
def update_assessment_question(
    engagement_id: str,
    assessment_id: str,
    question_kind: str,                # "mcq" | "debug_task"
    index: int,
    updates: dict[str, Any],
    *,
    base_dir: str = "/data",
) -> dict[str, Any]:
    """
    Edit one question in a draft Assessment. The Admin Override flow uses this
    to fix wording, swap a wrong answer key, or replace a flawed snippet.

    `updates` is a partial dict of fields to overwrite on the target question.
    Unknown keys are silently dropped to keep the schema clean. We do NOT
    re-run validation against the source bundle here — admin edits are
    trusted by definition. The original synth_source / multi_hop flag are
    preserved unless the admin explicitly overrides them.

    Returns the updated question record. Raises LookupError if the assessment
    or the question index doesn't exist; ValueError if question_kind is
    unrecognized.
    """
    if question_kind not in ("mcq", "debug_task"):
        raise ValueError(f"question_kind must be 'mcq' or 'debug_task', got {question_kind!r}")

    set_context(engagement_id=engagement_id)
    with LearnovaXGraph(engagement_id, base_dir=base_dir) as g:
        record = g.fetch_assessment(assessment_id)
        if record is None:
            raise LookupError(f"Assessment {assessment_id} not found")
        try:
            payload = json.loads(record.get("payload") or "{}")
        except json.JSONDecodeError as e:
            raise RuntimeError(f"corrupt payload on assessment {assessment_id}: {e}") from e

        bucket_key = "mcqs" if question_kind == "mcq" else "debug_tasks"
        bucket = payload.get(bucket_key) or []
        if not (0 <= index < len(bucket)):
            raise LookupError(
                f"index {index} out of range for {bucket_key} "
                f"(have {len(bucket)} questions)"
            )

        # Allowed editable fields per kind. Keys outside this allow-list
        # are silently dropped — we don't let the admin add arbitrary keys
        # that might break the front-end renderer.
        if question_kind == "mcq":
            allowed = {"question", "options", "correct", "explanation", "difficulty"}
        else:
            allowed = {
                "title", "language", "snippet", "flaw_description",
                "suggested_fix", "difficulty",
            }
        clean_updates = {k: v for k, v in updates.items() if k in allowed}
        if not clean_updates:
            log.warning(
                "update_assessment_question: no recognized fields in updates=%r",
                updates,
            )
        bucket[index].update(clean_updates)
        bucket[index]["edited_by_admin"] = True
        payload[bucket_key] = bucket

        g.update_assessment_payload(assessment_id, json.dumps(payload))

    _emit({
        "agent": "assessment_agent.update_question",
        "direction": "event",
        "event": "admin_edit",
        "assessment_id": assessment_id,
        "question_kind": question_kind,
        "index": index,
        "updated_fields": sorted(clean_updates.keys()),
    })
    return bucket[index]


@log_agent_activity("assessment_agent.publish")
def publish_assessment(
    engagement_id: str,
    assessment_id: str,
    *,
    base_dir: str = "/data",
) -> dict[str, Any]:
    """
    Flip an Assessment from PENDING → ACTIVE. This is the admin's "approved
    and ready to deliver" gesture in the HITL flow.

    Idempotent: publishing an already-ACTIVE assessment is a no-op.
    Refuses to publish DRAFT or OVERDUE assessments — those need different
    workflows (DRAFT must transition to PENDING via the synth flow first;
    OVERDUE means the SLA already lapsed and policy may dictate a re-run).
    """
    set_context(engagement_id=engagement_id)
    with LearnovaXGraph(engagement_id, base_dir=base_dir) as g:
        record = g.fetch_assessment(assessment_id)
        if record is None:
            raise LookupError(f"Assessment {assessment_id} not found")

        current = record.get("status")
        if current == "ACTIVE":
            return {"assessment_id": assessment_id, "status": "ACTIVE", "changed": False}
        if current not in ("PENDING",):
            raise ValueError(
                f"cannot publish from status={current!r}; "
                f"only PENDING -> ACTIVE is supported here"
            )

        g.update_assessment_status(assessment_id, "ACTIVE")

    _emit({
        "agent": "assessment_agent.publish",
        "direction": "event",
        "event": "assessment_published",
        "assessment_id": assessment_id,
        "from_status": current,
        "to_status": "ACTIVE",
    })
    return {"assessment_id": assessment_id, "status": "ACTIVE", "changed": True}
