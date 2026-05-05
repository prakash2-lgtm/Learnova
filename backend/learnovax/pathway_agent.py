"""
Pathway Agent (Agent 03) for the LearnovaX LangGraph mesh.

Responsibility: Synthesize a 4-week ramp-up timeline for one Engineer in one
engagement, persisting it as a `Pathway` node linked to the Engineer via a
`FOLLOWS_PATHWAY` edge. The week-by-week resource selection is rule-based
(see `pathway_planner.py`) so the output is deterministic and auditable.

Pipeline:
    1. Ingest    — pull the engineer's persona + skill gaps, plus all
                   engagement artifacts (Documents by type, Tasks, the
                   first Assessment if one exists) using the existing
                   list_documents_by_type / fetch_engineer / engineer_skill_gap
                   methods on the graph wrapper.
    2. Plan      — pathway_planner.build_pathway() applies the per-week rules
                   and returns a flat list of PathwayEntry objects.
    3. Persist   — Pathway node + FOLLOWS_PATHWAY edge from Engineer.
    4. Observe   — egress includes total_resource_count and
                   sla_compliance_score; an `event="pathway_synthesized"`
                   line carries the same plus weekly entry counts.

Inputs: engagement_id, engineer_name, optional first_assessment_id (if the
caller has just generated an assessment they want pinned to Week 2).
"""
from __future__ import annotations

import asyncio
import json
import logging
import uuid
from datetime import datetime, timezone
from typing import Any, TypedDict

from .graph import LearnovaXGraph
from .observability import _emit, log_agent_activity, set_context
from .pathway_planner import (
    PathwayEntry,
    build_pathway,
    compute_sla_compliance,
    group_by_week,
)

log = logging.getLogger(__name__)

# Document types we pull individually from the graph. Mirrors the seeding
# agent's catalog so we capture every type the Engagement Twin produces.
DOC_TYPES = (
    "Project Glossary",
    "Compliance Guide",
    "Runbook",
    "Feature Spec",
    "Architecture Spec",
    "Architecture Diagram",
    "technical_asset",
    "TTS Script",
    "PRD",
    "Sprint Retrospective",
)


class PathwayAgentState(TypedDict, total=False):
    # ---- inputs ----
    engagement_id: str
    engineer_name: str
    first_assessment_id: str       # optional; if present, pinned to Week 2
    base_dir: str                  # for tests; defaults to /data

    # ---- outputs ----
    output: dict[str, Any]
    error: str


# ============================================================ ingestion


def _ingest_engagement(
    engagement_id: str,
    engineer_name: str,
    base_dir: str,
) -> dict[str, Any]:
    """
    One-shot read of everything the planner needs. We open a single graph
    connection and run all the fetches in sequence — there's no benefit to
    parallelism since FalkorDB is single-threaded per-graph anyway, and
    this keeps the audit trail clean.
    """
    with LearnovaXGraph(engagement_id, base_dir=base_dir) as g:
        engineer = g.fetch_engineer(engineer_name)
        if engineer is None:
            raise LookupError(
                f"Engineer {engineer_name!r} not found in engagement {engagement_id}"
            )
        skill_gaps = g.engineer_skill_gap(engineer_name)

        # list_documents_by_type is the wrapper's existing capability —
        # the prior round confirmed it's wired in for FalkorDB. We use it
        # once per document type so the planner can apply per-week rules
        # without filtering one big list. Each call is cheap (single-graph
        # pattern match).
        docs_by_type: dict[str, list[dict[str, Any]]] = {}
        for doc_type in DOC_TYPES:
            try:
                docs_by_type[doc_type] = g.list_documents_by_type(doc_type, limit=200)
            except Exception as e:
                # If the wrapper hasn't shipped this method for some doc_type
                # variant, surface the gap but don't fail the run.
                log.warning("list_documents_by_type failed for %r: %s", doc_type, e)
                docs_by_type[doc_type] = []

        # Tasks: route via the engineer's persona using the same TASK_RELEVANT_TO
        # path the Assessment Agent uses. We pull a generous batch (50) so the
        # planner can sort/select; only ~5 land in Week 3.
        result = g.conn.execute(
            """
            MATCH (e:Engineer {name: $en})
            MATCH (r:Role) WHERE r.title = e.persona
            MATCH (t:Task)-[rel:TASK_RELEVANT_TO]->(r)
            RETURN t.task_id        AS task_id,
                   t.issue_type     AS issue_type,
                   t.title          AS title,
                   t.description    AS description,
                   t.status         AS status,
                   t.priority       AS priority,
                   rel.relevance_score AS relevance_score
            ORDER BY rel.relevance_score DESC
            LIMIT 50
            """,
            {"en": engineer_name},
        )
        from .graph import _rows
        tasks = _rows(result)

    return {
        "engineer":              engineer,
        "skill_gaps":            skill_gaps,
        "glossary":              docs_by_type["Project Glossary"],
        "compliance":            docs_by_type["Compliance Guide"],
        "runbooks":              docs_by_type["Runbook"],
        "feature_specs":         docs_by_type["Feature Spec"],
        "architecture_specs":    docs_by_type["Architecture Spec"],
        "architecture_diagrams": docs_by_type["Architecture Diagram"],
        "technical_assets":      docs_by_type["technical_asset"],
        "tts_scripts":           docs_by_type["TTS Script"],
        "prds":                  docs_by_type["PRD"],
        "retrospectives":        docs_by_type["Sprint Retrospective"],
        "tasks":                 tasks,
    }


# ============================================================ persistence


def _persist_pathway(
    engagement_id: str,
    base_dir: str,
    pathway_id: str,
    engineer_name: str,
    created_at: str,
    total_resource_count: int,
    sla_compliance_score: float,
    payload_json: str,
) -> None:
    with LearnovaXGraph(engagement_id, base_dir=base_dir) as g:
        g.add_pathway(
            pathway_id=pathway_id,
            engineer_name=engineer_name,
            created_at=created_at,
            total_resource_count=total_resource_count,
            sla_compliance_score=sla_compliance_score,
            current_week=1,                           # always start at Week 1
            payload=payload_json,
        )
        g.link_engineer_pathway(
            engineer_name=engineer_name,
            pathway_id=pathway_id,
            started_at=created_at,
        )


# ============================================================ main agent


@log_agent_activity("pathway_agent.run")
async def run_pathway_agent(state: PathwayAgentState) -> PathwayAgentState:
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
    first_assessment_id = state.get("first_assessment_id") or None

    # --- 1. Ingest ---
    try:
        intel = await asyncio.to_thread(
            _ingest_engagement, engagement_id, engineer_name, base_dir,
        )
    except LookupError as e:
        return {**state, "error": str(e)}
    except Exception as e:
        log.exception("intelligence ingestion failed")
        return {**state, "error": f"ingest_failed: {e}"}

    # Sanity: at minimum we need the glossary + some compliance + some
    # architecture spec for Weeks 1 and 2 to exist meaningfully.
    if not intel["glossary"] and not intel["compliance"] and not intel["architecture_specs"]:
        return {**state, "error": (
            "engagement has no Project Glossary, Compliance Guides, or "
            "Architecture Specs — has the seeding agent run for this engagement?"
        )}

    # --- 2. Plan ---
    entries: list[PathwayEntry] = build_pathway(
        glossary=intel["glossary"],
        compliance=intel["compliance"],
        runbooks=intel["runbooks"],
        feature_specs=intel["feature_specs"],
        architecture_specs=intel["architecture_specs"],
        architecture_diagrams=intel["architecture_diagrams"],
        technical_assets=intel["technical_assets"],
        tts_scripts=intel["tts_scripts"],
        prds=intel["prds"],
        retrospectives=intel["retrospectives"],
        tasks=intel["tasks"],
        first_assessment_id=first_assessment_id,
    )
    weekly_manifest = group_by_week(entries)

    # --- 3. Compute observability metrics ---
    # Per directive: total_resource_count and sla_compliance_score in egress.
    total_resource_count = sum(
        1 for e in entries if e.kind != "buddy_review"
    )
    sla_compliance_score = compute_sla_compliance(entries)

    # Mode counts for the Observability page (Read vs Listen split)
    mode_counts: dict[str, int] = {}
    for e in entries:
        mode_counts[e.mode] = mode_counts.get(e.mode, 0) + 1

    # Buddy_Review milestones — surfaced explicitly so Agent 09 (Buddy) can
    # iterate them to flip statuses without having to re-parse the manifest.
    buddy_reviews = [
        {"entry_id": e.entry_id, "week": e.week, "title": e.title}
        for e in entries if e.kind == "buddy_review"
    ]

    # --- 4. Persist ---
    pathway_id = f"path_{uuid.uuid4().hex[:12]}"
    created_at = datetime.now(timezone.utc).isoformat()

    payload = {
        "pathway_id":               pathway_id,
        "engineer_name":            engineer_name,
        "engineer_persona":         intel["engineer"].get("persona"),
        "engineer_experience":      intel["engineer"].get("experience"),
        "skill_gap_count":          len(intel["skill_gaps"]),
        "skill_gaps":               intel["skill_gaps"],
        "created_at":               created_at,
        "total_resource_count":     total_resource_count,
        "sla_compliance_score":     sla_compliance_score,
        "current_week":             1,
        "weeks":                    weekly_manifest,
        "buddy_reviews":            buddy_reviews,
    }
    payload_json = json.dumps(payload)

    try:
        await asyncio.to_thread(
            _persist_pathway,
            engagement_id, base_dir, pathway_id, engineer_name, created_at,
            total_resource_count, sla_compliance_score, payload_json,
        )
    except Exception as e:
        log.exception("pathway persistence failed")
        return {**state, "error": f"persist_failed: {e}"}

    # --- 5. Observability event with the metrics from the directive ---
    _emit({
        "agent": "pathway_agent.run",
        "direction": "event",
        "event": "pathway_synthesized",
        "pathway_id":            pathway_id,
        "engineer_name":         engineer_name,
        "engineer_persona":      intel["engineer"].get("persona"),
        "total_resource_count":  total_resource_count,
        "sla_compliance_score":  sla_compliance_score,
        "buddy_review_count":    len(buddy_reviews),
        "mode_counts":           mode_counts,
        "week_entry_counts":     {str(w): len(weekly_manifest.get(w, [])) for w in (1, 2, 3, 4)},
        "first_assessment_pinned": first_assessment_id,
    })

    output = {
        "pathway_id":           pathway_id,
        "engagement_id":        engagement_id,
        "engineer_name":        engineer_name,
        "engineer_persona":     intel["engineer"].get("persona"),
        "created_at":           created_at,
        "current_week":         1,
        "summary": {
            "total_resource_count": total_resource_count,
            "sla_compliance_score": sla_compliance_score,
            "buddy_review_count":   len(buddy_reviews),
            "skill_gap_count":      len(intel["skill_gaps"]),
            "mode_counts":          mode_counts,
            "week_entry_counts":    {
                w: len(weekly_manifest.get(w, [])) for w in (1, 2, 3, 4)
            },
            "has_first_assessment_pinned": first_assessment_id is not None,
        },
        "weeks":         weekly_manifest,
        "buddy_reviews": buddy_reviews,
    }
    return {**state, "output": output}
