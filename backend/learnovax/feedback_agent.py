"""
Feedback Agent (Agent 11) for the LearnovaX platform.

Implements the Self-Healing loop:
  1. Scan agent_activity.log for unclear_feedback + milestone_approved events
  2. Use Claude RCA to identify which doc_id / task_id is the source of confusion
  3. Persist KnowledgeGap nodes linked via NEEDS_UPDATE rels
  4. Emit content_gap_identified events for HITL notification
  5. Wrap with @log_agent_activity for observability

This agent is read-only against the live KB — it never edits Documents in
place. Content stewards work the KnowledgeGap queue down through their own
UI / process.
"""
from __future__ import annotations

import asyncio
import json
import logging
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, TypedDict

from .feedback_rca import RCAResult, run_rca
from .feedback_scanner import FeedbackEvent, audit_feedback_events
from .graph import LearnovaXGraph
from .observability import _emit, log_agent_activity, set_context

log = logging.getLogger(__name__)


class FeedbackAgentState(TypedDict, total=False):
    # ---- inputs ----
    engagement_id: str           # required
    log_path: str                # override agent_activity.log location
    since: str                   # ISO 8601 cutoff for incremental scans
    base_dir: str                # for tests; defaults to /data
    dry_run: bool                # if True, skip graph writes (for previewing)

    # ---- outputs ----
    output: dict[str, Any]
    error: str


@log_agent_activity("feedback_agent.run")
async def run_feedback_agent(state: FeedbackAgentState) -> FeedbackAgentState:
    engagement_id = state.get("engagement_id")
    if not engagement_id:
        return {**state, "error": "engagement_id is required"}

    set_context(engagement_id=engagement_id)
    log_path = state.get("log_path")
    since = state.get("since")
    base_dir = state.get("base_dir", "/data")
    dry_run = bool(state.get("dry_run", False))

    # --- 1. Scan ---
    try:
        events = await asyncio.to_thread(
            audit_feedback_events,
            engagement_id, log_path=log_path, since=since,
        )
    except Exception as e:
        log.exception("feedback scan failed")
        return {**state, "error": f"scan_failed: {e}"}

    if not events:
        # No-op egress so callers can still inspect the result
        output = {
            "engagement_id":    engagement_id,
            "events_scanned":   0,
            "gaps_identified":  0,
            "gaps":             [],
            "dry_run":          dry_run,
        }
        return {**state, "output": output}

    # --- 2. RCA ---
    try:
        gaps = await asyncio.to_thread(run_rca, events)
    except Exception as e:
        log.exception("RCA failed")
        return {**state, "error": f"rca_failed: {e}"}

    # --- 3. Persist + 4. Emit ---
    persisted_gaps: list[dict[str, Any]] = []
    now_iso = datetime.now(timezone.utc).isoformat()

    if dry_run:
        # Skip graph writes entirely; still emit observability events so
        # the dashboard can preview what would happen.
        for gap in gaps:
            persisted_gaps.append(_render_gap(gap, gap_id=f"dryrun_{uuid.uuid4().hex[:8]}",
                                              created_at=now_iso))
            _emit_content_gap(gap, gap_id=persisted_gaps[-1]["gap_id"], dry_run=True)
    else:
        try:
            persisted_gaps = await asyncio.to_thread(
                _persist_and_emit_all,
                engagement_id, base_dir, gaps, now_iso,
            )
        except Exception as e:
            log.exception("gap persistence failed")
            return {**state, "error": f"persist_failed: {e}"}

    # --- 5. Egress summary ---
    severity_histogram: dict[int, int] = {}
    for g in persisted_gaps:
        sev = g["severity_score"]
        severity_histogram[sev] = severity_histogram.get(sev, 0) + 1

    output = {
        "engagement_id":     engagement_id,
        "events_scanned":    len(events),
        "events_by_kind": {
            "unclear_feedback":   sum(1 for e in events if e.kind == "unclear_feedback"),
            "milestone_approved": sum(1 for e in events if e.kind == "milestone_approved"),
        },
        "gaps_identified":   len(persisted_gaps),
        "gaps":              persisted_gaps,
        "severity_histogram": severity_histogram,
        "max_severity":      max((g["severity_score"] for g in persisted_gaps), default=0),
        "dry_run":           dry_run,
    }
    return {**state, "output": output}


# ============================================================ helpers


def _persist_and_emit_all(
    engagement_id: str,
    base_dir: str,
    gaps: list[RCAResult],
    now_iso: str,
) -> list[dict[str, Any]]:
    """Persist every gap in one graph session and emit observability events."""
    rendered: list[dict[str, Any]] = []
    with LearnovaXGraph(engagement_id, base_dir=base_dir) as g:
        for gap in gaps:
            gap_id = f"gap_{uuid.uuid4().hex[:12]}"
            g.add_knowledge_gap(
                gap_id=gap_id,
                gap_kind=gap.gap_kind,
                severity_score=gap.severity_score,
                summary=gap.summary,
                suggested_fix=gap.suggested_fix,
                evidence_event_ids=json.dumps(gap.evidence_event_ids),
                created_at=now_iso,
                status="OPEN",
            )
            # Link to a Document if we have a concrete source_id; otherwise
            # to the anchor_role if Claude tagged one. If neither, the
            # KnowledgeGap is unanchored — surfaces in the dashboard for
            # manual triage.
            if gap.source_id.startswith("doc_"):
                try:
                    g.link_gap_to_document(
                        gap_id=gap_id, doc_id=gap.source_id,
                        anchor_role=gap.anchor_role,
                    )
                except Exception as e:
                    # Document missing or other graph issue — log but don't
                    # fail the whole batch.
                    log.warning("link_gap_to_document failed for %s: %s", gap_id, e)
            elif gap.anchor_role:
                try:
                    g.link_gap_to_role(
                        gap_id=gap_id, role_title=gap.anchor_role,
                        gap_kind=gap.gap_kind,
                    )
                except Exception as e:
                    log.warning("link_gap_to_role failed for %s: %s", gap_id, e)

            rendered_gap = _render_gap(gap, gap_id=gap_id, created_at=now_iso)
            rendered.append(rendered_gap)
            _emit_content_gap(gap, gap_id=gap_id, dry_run=False)
    return rendered


def _render_gap(gap: RCAResult, *, gap_id: str, created_at: str) -> dict[str, Any]:
    return {
        "gap_id":              gap_id,
        "source_id":           gap.source_id,
        "anchor_role":         gap.anchor_role,
        "gap_kind":            gap.gap_kind,
        "severity_score":      gap.severity_score,
        "summary":             gap.summary,
        "suggested_fix":       gap.suggested_fix,
        "evidence_event_ids":  gap.evidence_event_ids,
        "created_at":          created_at,
        "status":              "OPEN",
    }


def _emit_content_gap(gap: RCAResult, *, gap_id: str, dry_run: bool) -> None:
    """Per directive: structured content_gap_identified event with severity_score
    and suggested_fix for HITL routing."""
    _emit({
        "agent": "feedback_agent.run",
        "direction": "event",
        "event": "content_gap_identified",
        "gap_id":               gap_id,
        "source_id":            gap.source_id,
        "anchor_role":          gap.anchor_role,
        "gap_kind":             gap.gap_kind,
        "severity_score":       gap.severity_score,
        "summary":              gap.summary,
        "suggested_fix":        gap.suggested_fix,
        "evidence_event_ids":   gap.evidence_event_ids,
        "needs_action_by":      "content_steward",
        "dry_run":              dry_run,
    })
