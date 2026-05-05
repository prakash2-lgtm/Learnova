"""
Buddy Agent (Agent 09) for the LearnovaX platform.

Responsibility: Human-in-the-Loop controller for the 4-week ramp-up Pathway.
The Buddy reviews each week's required entries, then approves the weekly
milestone — flipping the buddy_review entry from PENDING to ACTIVE and
unlocking the next week.

Public API:

    fetch_pending_milestones(engagement_id, engineer_name) -> dict
        Return the engineer's current Pathway with milestone status surfaced.

    approve_weekly_milestone(
        engagement_id, engineer_name, week_number,
        buddy_comment="", buddy_username="Buddy_01",
        next_unlock_days=7,
    ) -> dict
        Approve the buddy_review for `week_number`, increment current_week,
        emit a milestone_approved event, and return the next_unlock_date.

Design notes:
  - Milestone state lives inside Pathway.payload (under buddy_reviews) — the
    Pathway Agent already produces this shape, so we don't introduce a new
    node type. We add a `status` ("PENDING" | "ACTIVE") and `pending_since`
    timestamp to each entry the first time it's touched.
  - Sequential progression: refuses to approve Week N unless current_week == N,
    so buddies can't accidentally skip weeks.
  - SLA compliance score is recomputed on every approval — the fraction of
    buddy_reviews currently within their 7-day window (PENDING + within window)
    or already ACTIVE.
"""
from __future__ import annotations

import json
import logging
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any

from .graph import LearnovaXGraph
from .observability import _emit, log_agent_activity, set_context

log = logging.getLogger(__name__)

# Per-week SLA window for buddy review. Anything older than this without an
# approval is considered "lapsed" and degrades sla_compliance_score.
WEEK_SLA_DAYS = 7

# How far ahead to surface the engineer's next-week unlock date in the egress.
DEFAULT_NEXT_UNLOCK_DAYS = 7


class BuddyAgentError(Exception):
    """Domain errors callers might want to catch by class."""


class PathwayNotFoundError(BuddyAgentError):
    """No Pathway exists for the given engineer."""


class MilestoneNotFoundError(BuddyAgentError):
    """The requested week's buddy_review entry is missing from the manifest."""


class OutOfOrderApprovalError(BuddyAgentError):
    """Approval requested for a week other than current_week."""


class AlreadyApprovedError(BuddyAgentError):
    """The milestone is already ACTIVE."""


# ============================================================ retrieval


@log_agent_activity("buddy_agent.fetch_pending_milestones")
def fetch_pending_milestones(
    engagement_id: str,
    engineer_name: str,
    *,
    base_dir: str = "/data",
) -> dict[str, Any]:
    """
    Return the engineer's current Pathway with milestone state surfaced.

    The Pathway Agent stores buddy_reviews without a status field; we
    materialize "PENDING" (or "ACTIVE" if already approved on a prior call)
    so callers always see a consistent state shape. We also derive a
    `next_milestone_week` so the dashboard knows which week the buddy is
    being asked to review next.
    """
    set_context(engagement_id=engagement_id)

    pathway = _fetch_pathway(engagement_id, engineer_name, base_dir)
    payload = _decode_payload(pathway)

    raw_buddy = payload.get("buddy_reviews", []) or []
    statuses = payload.get("milestone_statuses", {}) or {}

    enriched: list[dict[str, Any]] = []
    for br in raw_buddy:
        entry_id = br.get("entry_id", "")
        state = statuses.get(entry_id, {}) or {}
        enriched.append({
            **br,
            "status":         state.get("status", "PENDING"),
            "pending_since":  state.get("pending_since"),
            "approved_at":    state.get("approved_at"),
            "approved_by":    state.get("approved_by"),
            "buddy_comment":  state.get("buddy_comment"),
        })

    current_week = int(pathway.get("current_week") or 1)
    pending = [m for m in enriched if m["status"] == "PENDING" and m.get("week") == current_week]
    next_milestone_week = (
        pending[0]["week"] if pending
        else (current_week + 1 if current_week < 4 else None)
    )

    return {
        "pathway_id":          pathway["pathway_id"],
        "engineer_name":       pathway["engineer_name"],
        "current_week":        current_week,
        "next_milestone_week": next_milestone_week,
        "milestones":          enriched,
        "pathway_summary": {
            "total_resource_count": pathway.get("total_resource_count"),
            "sla_compliance_score": pathway.get("sla_compliance_score"),
        },
    }


# ============================================================ approval


@log_agent_activity("buddy_agent.approve_weekly_milestone")
def approve_weekly_milestone(
    engagement_id: str,
    engineer_name: str,
    week_number: int,
    *,
    buddy_comment: str = "",
    buddy_username: str = "Buddy_01",
    next_unlock_days: int = DEFAULT_NEXT_UNLOCK_DAYS,
    base_dir: str = "/data",
) -> dict[str, Any]:
    """
    Approve the buddy_review milestone for `week_number`.

    Pipeline:
      1. Fetch the engineer's pathway and locate the milestone entry.
      2. Validate it's the current week and not already ACTIVE.
      3. Stamp the milestone ACTIVE; record approved_at, approved_by, comment.
      4. Increment current_week unless it's already 4 (final review).
      5. Recompute sla_compliance_score from milestone state.
      6. Persist via update_pathway_progress (MATCH+SET, not MERGE — typos
         should fail silently rather than orphan a half-formed Pathway).
      7. Emit milestone_approved event with approval_latency_seconds.
      8. Return the egress dict including next_unlock_date.
    """
    set_context(engagement_id=engagement_id)

    if week_number not in (1, 2, 3, 4):
        raise ValueError(f"week_number must be 1..4, got {week_number}")

    pathway = _fetch_pathway(engagement_id, engineer_name, base_dir)
    payload = _decode_payload(pathway)
    pathway_id = pathway["pathway_id"]
    current_week = int(pathway.get("current_week") or 1)

    # ---- 2. Validate sequencing ----
    if week_number != current_week:
        raise OutOfOrderApprovalError(
            f"engineer is on week {current_week}; cannot approve week "
            f"{week_number} out of order"
        )

    # ---- 1. Locate the milestone entry by week ----
    buddy_reviews: list[dict[str, Any]] = payload.get("buddy_reviews") or []
    target_entry = next(
        (br for br in buddy_reviews if br.get("week") == week_number), None,
    )
    if target_entry is None:
        raise MilestoneNotFoundError(
            f"no buddy_review milestone for week {week_number} on "
            f"pathway {pathway_id}"
        )
    entry_id = target_entry["entry_id"]

    # ---- Statuses live in payload.milestone_statuses keyed by entry_id ----
    statuses: dict[str, dict[str, Any]] = payload.get("milestone_statuses") or {}
    existing = statuses.get(entry_id, {}) or {}
    if existing.get("status") == "ACTIVE":
        raise AlreadyApprovedError(
            f"milestone {entry_id} (week {week_number}) is already ACTIVE"
        )

    # ---- 3. Stamp the milestone ACTIVE ----
    now = datetime.now(timezone.utc)
    now_iso = now.isoformat()
    pending_since_iso = existing.get("pending_since") or pathway.get("created_at") or now_iso
    pending_since_dt = _parse_iso_or_now(pending_since_iso)
    approval_latency_seconds = max(0.0, (now - pending_since_dt).total_seconds())

    statuses[entry_id] = {
        "status":         "ACTIVE",
        "pending_since":  pending_since_iso,
        "approved_at":    now_iso,
        "approved_by":    buddy_username,
        "buddy_comment":  (buddy_comment or "").strip()[:2000],
        "approval_latency_seconds": round(approval_latency_seconds, 2),
    }
    payload["milestone_statuses"] = statuses

    # ---- 4. Increment current_week (cap at 4) ----
    new_current_week = min(current_week + 1, 4)
    payload["current_week"] = new_current_week

    # ---- 5. Recompute SLA compliance ----
    sla_score = _recompute_sla_compliance(buddy_reviews, statuses, now)
    payload["sla_compliance_score"] = sla_score

    # ---- 6. Persist ----
    payload_json = json.dumps(payload)
    _persist_progress(
        engagement_id, base_dir, pathway_id,
        new_current_week, payload_json, sla_score,
    )

    # ---- 7. Observability event with the directive's required fields ----
    next_unlock_date = (now + timedelta(days=next_unlock_days)).isoformat()
    is_final = (week_number == 4)

    _emit({
        "agent": "buddy_agent.approve_weekly_milestone",
        "direction": "event",
        "event": "milestone_approved",
        "approval_id":          f"appr_{uuid.uuid4().hex[:12]}",
        "pathway_id":           pathway_id,
        "engineer_name":        engineer_name,
        "approved_by":          buddy_username,
        "week_number":          week_number,
        "entry_id":             entry_id,
        "buddy_comment":        statuses[entry_id]["buddy_comment"],
        "approval_latency_seconds": round(approval_latency_seconds, 2),
        "previous_current_week": current_week,
        "new_current_week":     new_current_week,
        "next_unlock_date":     next_unlock_date,
        "is_final_milestone":   is_final,
        "sla_compliance_score": sla_score,
    })

    # ---- 8. Egress dict ----
    return {
        "pathway_id":          pathway_id,
        "engineer_name":       engineer_name,
        "approved_week":       week_number,
        "previous_current_week": current_week,
        "new_current_week":    new_current_week,
        "milestone_entry_id":  entry_id,
        "approved_by":         buddy_username,
        "approved_at":         now_iso,
        "buddy_comment":       statuses[entry_id]["buddy_comment"],
        "approval_latency_seconds": round(approval_latency_seconds, 2),
        "next_unlock_date":    next_unlock_date,
        "is_final_milestone":  is_final,
        "sla_compliance_score": sla_score,
    }


# ============================================================ helpers


def _fetch_pathway(
    engagement_id: str, engineer_name: str, base_dir: str,
) -> dict[str, Any]:
    """Wrap fetch_pathway_for_engineer with a clean domain exception."""
    with LearnovaXGraph(engagement_id, base_dir=base_dir) as g:
        pathway = g.fetch_pathway_for_engineer(engineer_name)
    if pathway is None:
        raise PathwayNotFoundError(
            f"no pathway found for engineer {engineer_name!r} in "
            f"engagement {engagement_id!r}"
        )
    return pathway


def _persist_progress(
    engagement_id: str,
    base_dir: str,
    pathway_id: str,
    current_week: int,
    payload_json: str,
    sla_compliance_score: float,
) -> None:
    with LearnovaXGraph(engagement_id, base_dir=base_dir) as g:
        g.update_pathway_progress(
            pathway_id=pathway_id,
            current_week=current_week,
            payload=payload_json,
            sla_compliance_score=sla_compliance_score,
        )


def _decode_payload(pathway: dict[str, Any]) -> dict[str, Any]:
    """Pull the JSON payload out of the Pathway row, defaulting to empty."""
    raw = pathway.get("payload") or "{}"
    try:
        return json.loads(raw) if isinstance(raw, str) else dict(raw)
    except json.JSONDecodeError as e:
        # Defensive: a corrupt payload shouldn't crash the buddy flow. Log
        # loudly and fall back to an empty dict so the caller can recover
        # by re-running the Pathway Agent.
        log.error(
            "Pathway %s has corrupt payload: %s. Falling back to empty.",
            pathway.get("pathway_id"), e,
        )
        return {}


def _parse_iso_or_now(iso: str) -> datetime:
    try:
        dt = datetime.fromisoformat(iso)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt
    except (ValueError, TypeError):
        return datetime.now(timezone.utc)


def _recompute_sla_compliance(
    buddy_reviews: list[dict[str, Any]],
    statuses: dict[str, dict[str, Any]],
    now: datetime,
) -> float:
    """
    Fraction of milestones whose SLA hasn't lapsed.
    A milestone is "in compliance" if it's already ACTIVE OR if it's still
    PENDING but within the WEEK_SLA_DAYS window from pending_since.
    """
    if not buddy_reviews:
        return 1.0
    cutoff = now - timedelta(days=WEEK_SLA_DAYS)
    in_compliance = 0
    for br in buddy_reviews:
        entry_id = br.get("entry_id", "")
        s = statuses.get(entry_id, {}) or {}
        if s.get("status") == "ACTIVE":
            in_compliance += 1
            continue
        # PENDING — check if still within the SLA window.
        ps_iso = s.get("pending_since")
        if not ps_iso:
            # Never touched yet — assume created with the pathway, treat as fresh.
            in_compliance += 1
            continue
        ps_dt = _parse_iso_or_now(ps_iso)
        if ps_dt >= cutoff:
            in_compliance += 1
    return round(in_compliance / len(buddy_reviews), 3)
