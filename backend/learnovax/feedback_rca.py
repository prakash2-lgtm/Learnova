"""
Root Cause Analysis engine for the Feedback Agent.

Uses Claude (Anthropic API) to analyze a batch of feedback events and
identify the underlying source of confusion. The directive specifies Claude
specifically (no Ollama path) — RCA needs the better reasoning tier and
runs at low frequency (once per engagement scan), so the cost is justified.

Output shape (one entry per identified gap):
  {
    "source_id":      "doc_xxx" | "task_xxx",   # explicit; "" if unclear
    "anchor_role":    "Architect" | "Developer" | ... | "",
    "gap_kind":       "outdated_doc" | "missing_info" | "ambiguous_doc"
                      | "missing_doc" | "wrong_persona_routing",
    "severity_score": 1-10,
    "summary":        "one-line description",
    "suggested_fix":  "concrete remediation hint",
    "evidence_event_ids": ["ans_xxx", "appr_yyy"],
  }

The validator filters out:
  - source_ids the events didn't actually mention (no fabricating)
  - severity scores outside 1-10
  - empty summaries

If validation strips a gap empty, we surface a soft "evidence inconclusive"
gap at severity 3 rather than fabricating one — the dashboard sees the
event was received but no concrete action item could be derived.
"""
from __future__ import annotations

import json
import logging
import os
import re
import time
from dataclasses import dataclass
from typing import Any

from .feedback_scanner import FeedbackEvent
from .observability import _emit, log_agent_activity

log = logging.getLogger(__name__)

ANTHROPIC_FALLBACK_MODEL = os.getenv("ANTHROPIC_FALLBACK_MODEL", "claude-sonnet-4-6")
ANTHROPIC_API_KEY_ENV = "ANTHROPIC_API_KEY"

VALID_GAP_KINDS = (
    "outdated_doc", "missing_info", "ambiguous_doc",
    "missing_doc", "wrong_persona_routing",
)
VALID_ROLES = ("Architect", "Developer", "QA", "PO", "BA", "Scrum Master")

DOC_ID_PATTERN = re.compile(r"\bdoc_[a-f0-9]{8,}\b")
TASK_ID_PATTERN = re.compile(r"\btask_[a-f0-9]{8,}\b")


@dataclass
class RCAResult:
    """One identified gap, ready for graph persistence + log emission."""
    source_id: str               # doc_xxx | task_xxx | ""
    anchor_role: str             # one of VALID_ROLES | ""
    gap_kind: str                # one of VALID_GAP_KINDS
    severity_score: int          # 1..10
    summary: str
    suggested_fix: str
    evidence_event_ids: list[str]


# ============================================================ prompts


_SYSTEM_PROMPT = f"""You are LearnovaX's content quality engineer running root cause analysis
on user feedback signals. You will receive a batch of structured events from
the platform's activity log, each tied to specific source artifacts.

Your job: identify which Documents or Tasks are the source of confusion,
and what kind of gap each represents. Be conservative — if the evidence
doesn't tie to a specific doc_xxx or task_xxx token, return an empty
source_id rather than guessing.

Valid gap_kind values:
  - "outdated_doc"    — the doc was correct once but the project has moved on
  - "missing_info"    — the doc exists but doesn't cover the question
  - "ambiguous_doc"   — the doc is unclear or contradicts another source
  - "missing_doc"     — there is no doc at all for this concept
  - "wrong_persona_routing" — content exists but isn't reaching the right persona

Severity scoring (1-10):
  - 1-3:  minor wording or formatting issue
  - 4-6:  causes confusion but engineer can recover (typical case)
  - 7-8:  blocks progress until resolved
  - 9-10: safety/compliance critical (ISO 26262, IEC 62304, etc.)

Return ONLY valid JSON matching this exact schema, no prose, no markdown fences:
{{
  "gaps": [
    {{
      "source_id":      "doc_xxx" or "task_xxx" or "",
      "anchor_role":    "Architect" | "Developer" | "QA" | "PO" | "BA" | "Scrum Master" | "",
      "gap_kind":       one of {list(VALID_GAP_KINDS)},
      "severity_score": 1-10,
      "summary":        "one-line description, max 200 chars",
      "suggested_fix":  "concrete remediation hint, max 500 chars",
      "evidence_event_ids": ["ans_xxx", "appr_yyy", ...]
    }}
  ]
}}

Multiple events about the same artifact should collapse into one gap whose
evidence_event_ids lists every contributing event. Distinct gaps go in
separate array entries.
"""


def _build_user_prompt(events: list[FeedbackEvent]) -> str:
    parts = ["Analyze the following feedback events and identify content gaps.\n"]
    for ev in events:
        parts.append(f"--- event_id={ev.event_id} kind={ev.kind} ---")
        if ev.kind == "unclear_feedback":
            parts.append(f"  engineer flagged answer_id={ev.answer_id} as Unclear")
            parts.append(f"  user_note: {ev.user_note!r}")
            if ev.cited_ids:
                parts.append(f"  citations the answer used: {', '.join(ev.cited_ids)}")
        else:  # milestone_approved
            parts.append(
                f"  buddy approved week {ev.week_number} for "
                f"engineer={ev.engineer_name!r} on pathway {ev.pathway_id}"
            )
            parts.append(f"  buddy_comment: {ev.buddy_comment!r}")
        parts.append("")
    parts.append(
        "For each distinct content gap, return one entry. If multiple events "
        "point at the same artifact, collapse into one entry whose "
        "evidence_event_ids lists every contributing event."
    )
    return "\n".join(parts)


# ============================================================ Claude


def _claude_client():
    try:
        import anthropic
    except ImportError as e:
        raise RuntimeError("anthropic package not installed") from e
    api_key = os.getenv(ANTHROPIC_API_KEY_ENV)
    if not api_key:
        raise RuntimeError(f"Set {ANTHROPIC_API_KEY_ENV} for the Feedback Agent's RCA pass")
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


# ============================================================ validation


def _strip_fences(text: str) -> str:
    t = text.strip()
    if t.startswith("```"):
        first_nl = t.find("\n")
        if first_nl != -1:
            t = t[first_nl + 1:]
        if t.endswith("```"):
            t = t[:-3]
    return t.strip()


def _gather_seen_ids(events: list[FeedbackEvent]) -> set[str]:
    """Every doc_xxx / task_xxx token mentioned anywhere in the event batch.
    The validator uses this to filter Claude's source_id claims — anything
    not present here was fabricated and gets dropped."""
    seen: set[str] = set()
    for ev in events:
        seen.update(ev.cited_ids)
        # Free-text scan for ids the model might have inferred from the body
        text = (ev.user_note or "") + " " + (ev.buddy_comment or "")
        seen.update(DOC_ID_PATTERN.findall(text))
        seen.update(TASK_ID_PATTERN.findall(text))
        # Also scan the raw event for any mentioned ids
        raw_str = json.dumps(ev.raw)
        seen.update(DOC_ID_PATTERN.findall(raw_str))
        seen.update(TASK_ID_PATTERN.findall(raw_str))
    seen.discard("")
    return seen


def _validate_gaps(
    raw: str, events: list[FeedbackEvent],
) -> tuple[list[RCAResult], str | None]:
    """Parse + validate Claude's output. Returns (gaps, soft_error_or_None)."""
    try:
        data = json.loads(_strip_fences(raw))
    except json.JSONDecodeError as e:
        return [], f"JSONDecodeError: {e.msg}"

    raw_gaps = data.get("gaps")
    if not isinstance(raw_gaps, list):
        return [], "missing or non-list 'gaps'"

    seen_ids = _gather_seen_ids(events)
    valid_event_ids = {ev.event_id for ev in events}
    out: list[RCAResult] = []

    for entry in raw_gaps:
        if not isinstance(entry, dict):
            continue
        # severity
        try:
            sev = int(entry.get("severity_score", 0))
        except (TypeError, ValueError):
            continue
        if not (1 <= sev <= 10):
            continue
        # gap_kind
        gap_kind = entry.get("gap_kind", "")
        if gap_kind not in VALID_GAP_KINDS:
            gap_kind = "ambiguous_doc"
        # source_id — drop anything we didn't actually see
        source_id = str(entry.get("source_id", "")).strip()
        if source_id and source_id not in seen_ids:
            log.info("RCA: dropping fabricated source_id=%s", source_id)
            source_id = ""
        # role
        role = str(entry.get("anchor_role", "")).strip()
        if role and role not in VALID_ROLES:
            role = ""
        # text fields with caps
        summary = str(entry.get("summary", "")).strip()[:200]
        fix = str(entry.get("suggested_fix", "")).strip()[:500]
        if not summary:
            continue
        # evidence_event_ids — drop anything not in our batch
        ev_ids_raw = entry.get("evidence_event_ids") or []
        if not isinstance(ev_ids_raw, list):
            ev_ids_raw = []
        ev_ids = [str(e) for e in ev_ids_raw if str(e) in valid_event_ids]

        out.append(RCAResult(
            source_id=source_id,
            anchor_role=role,
            gap_kind=gap_kind,
            severity_score=sev,
            summary=summary,
            suggested_fix=fix,
            evidence_event_ids=ev_ids,
        ))

    if not out:
        return [], "no valid gaps after cleaning"
    return out, None


# ============================================================ orchestrator


@log_agent_activity("feedback.run_rca")
def run_rca(events: list[FeedbackEvent]) -> list[RCAResult]:
    """
    Run Claude RCA over the batch and return validated gaps.

    Empty input returns empty output without making an API call. If Claude
    returns nothing the validator can use (malformed JSON, no parseable
    gaps, all gaps filtered out), surface a soft "evidence inconclusive"
    placeholder so the Observability dashboard sees the events were
    received but no concrete action item was produced.
    """
    if not events:
        return []

    system = _SYSTEM_PROMPT
    user = _build_user_prompt(events)

    try:
        raw, latency_ms = _call_claude(system, user)
    except Exception as e:
        # Keep the agent runnable in environments where ANTHROPIC_API_KEY
        # isn't set (CI, local dev). Surface a soft inconclusive gap so the
        # caller sees something to act on.
        log.warning("RCA Claude call failed (%s); surfacing inconclusive placeholder", e)
        return [_inconclusive_placeholder(events, reason=f"claude_error: {type(e).__name__}")]

    gaps, soft_error = _validate_gaps(raw, events)
    if not gaps:
        log.info("RCA produced no valid gaps: %s", soft_error)
        return [_inconclusive_placeholder(events, reason=soft_error or "no gaps")]
    return gaps


def _inconclusive_placeholder(
    events: list[FeedbackEvent], *, reason: str,
) -> RCAResult:
    """Soft fallback when Claude can't produce a concrete gap. Severity 3 so
    the dashboard sees it but it doesn't drown out real findings."""
    return RCAResult(
        source_id="",
        anchor_role="",
        gap_kind="ambiguous_doc",
        severity_score=3,
        summary=f"Evidence inconclusive ({len(events)} events reviewed)",
        suggested_fix=(
            f"RCA could not isolate a specific source artifact. Reason: {reason}. "
            "Manual review of the underlying events is recommended."
        ),
        evidence_event_ids=[ev.event_id for ev in events],
    )
