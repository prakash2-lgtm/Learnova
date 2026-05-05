"""
Deterministic pathway planning for the Pathway Agent (Agent 03).

The 4-week structure is rule-based, not LLM-generated — the directive
specifies exactly what each week must include, so a deterministic planner
gives stable, auditable output and avoids LLM cost / variance for what is
fundamentally a routing task. The LLM is reserved for higher-judgment work
(synthesis, reasoning) elsewhere in the platform.

Each week is a list of `PathwayEntry` dicts. Resource selection rules:

  Week 1 — Onboarding & Compliance
    REQUIRED: 1 Project Glossary, 1 Executive Audio Briefing
    PLUS:     all Compliance Guides, vertical-specific runbooks

  Week 2 — System Logic
    REQUIRED: all Architecture Specs, all Architecture Diagrams,
              the first MCQ Assessment as the week's exit gate
    PLUS:     a curated set of Feature Specs

  Week 3 — Application
    REQUIRED: at least 5 Jira Tasks, plus the Logic Debugging tasks
              (these live inside the Assessment payload, exposed as
              individual entries)
    PLUS:     remaining Runbooks, remaining Feature Specs

  Week 4 — Mastery
    REQUIRED: PRD review, Sprint Retrospective walk-through,
              final Buddy Checkpoint

Every week ends with a Buddy_Review milestone (mode='Checkpoint') that
must be marked ACTIVE by the Buddy Agent before the engineer progresses.
The first MCQ Assessment also surfaces as a Buddy_Review on Week 2.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Literal

log = logging.getLogger(__name__)

EntryMode = Literal["Read", "Listen", "Practice", "Quiz", "Checkpoint"]
EntryKind = Literal["document", "task", "assessment", "buddy_review"]


@dataclass
class PathwayEntry:
    """One actionable item in the 4-week timeline."""
    entry_id: str            # unique within the pathway
    week: int                # 1..4
    title: str
    mode: EntryMode          # Read | Listen | Practice | Quiz | Checkpoint
    kind: EntryKind          # what graph node/payload this points at
    ref_id: str              # doc_id | task_id | assessment_id | "" for synthetic checkpoints
    rationale: str           # why this lands here (audit trail)
    required: bool = True

    def to_json(self) -> dict[str, Any]:
        return {
            "entry_id":  self.entry_id,
            "week":      self.week,
            "title":     self.title,
            "mode":      self.mode,
            "kind":      self.kind,
            "ref_id":    self.ref_id,
            "rationale": self.rationale,
            "required":  self.required,
        }


# ---------------------------------------------------------- entry builders

def _doc_entry(
    doc: dict[str, Any], *, week: int, rationale: str,
    required: bool = True, force_mode: EntryMode | None = None,
) -> PathwayEntry:
    """
    Multimodal routing per the directive: if a document has an audio_path,
    surface it as a 'Listen' task; otherwise it's 'Read'. `force_mode`
    overrides for special cases (e.g. Quiz for assessments).
    """
    if force_mode is not None:
        mode = force_mode
    elif doc.get("audio_path"):
        mode = "Listen"
    else:
        mode = "Read"
    title = (
        _extract_h1(doc.get("content", "")) or doc.get("type", "Document")
    )
    return PathwayEntry(
        entry_id=f"pe_{doc['doc_id']}",
        week=week,
        title=title,
        mode=mode,
        kind="document",
        ref_id=doc["doc_id"],
        rationale=rationale,
        required=required,
    )


def _task_entry(task: dict[str, Any], *, week: int, rationale: str) -> PathwayEntry:
    return PathwayEntry(
        entry_id=f"pe_{task['task_id']}",
        week=week,
        title=f"{task.get('issue_type', 'Task')}: {task.get('title', '')}",
        mode="Practice",
        kind="task",
        ref_id=task["task_id"],
        rationale=rationale,
    )


def _assessment_entry(
    assessment_id: str, *, week: int, title: str, rationale: str,
) -> PathwayEntry:
    return PathwayEntry(
        entry_id=f"pe_{assessment_id}",
        week=week,
        title=title,
        mode="Quiz",
        kind="assessment",
        ref_id=assessment_id,
        rationale=rationale,
    )


def _buddy_review(week: int) -> PathwayEntry:
    """End-of-week HITL checkpoint. The Buddy Agent flips it to ACTIVE."""
    return PathwayEntry(
        entry_id=f"pe_buddy_review_w{week}",
        week=week,
        title=f"Buddy Review — End of Week {week}",
        mode="Checkpoint",
        kind="buddy_review",
        ref_id="",
        rationale=(
            f"Mandatory HITL gate: Buddy Agent must mark Week {week} ACTIVE "
            "before the engineer can progress to the next week."
        ),
        required=True,
    )


def _extract_h1(content: str) -> str:
    """Pull the first markdown H1, if any. Used for human-friendly titles."""
    if not content:
        return ""
    for line in content.splitlines():
        s = line.strip()
        if s.startswith("# "):
            return s[2:].strip()[:200]
    return ""


# ---------------------------------------------------------- TTS routing

def _find_executive_briefing(tts_scripts: list[dict[str, Any]]) -> dict[str, Any] | None:
    """
    The seeding agent's TTS_SCRIPT_PURPOSES set guarantees a
    'Client Handoff - Executive Brief' script per engagement. We match by
    title prefix rather than exact equality so minor wording shifts are
    tolerated.
    """
    for s in tts_scripts:
        title = _extract_h1(s.get("content", "")) or ""
        # Seeding stores the title as the script's H1 (which is the purpose label)
        if "Executive" in title and "Brief" in title:
            return s
        # Belt and braces: also check the source field for any tag the seeding
        # agent may have stamped.
        if "Executive Brief" in str(s.get("source", "")):
            return s
    # If no exact match, fall back to the first available TTS script — better
    # to surface *something* listenable than to drop the requirement entirely.
    return tts_scripts[0] if tts_scripts else None


# ============================================================ planner


def _split_runbooks_for_vertical(
    runbooks: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """
    Vertical-keyword runbooks (those carrying AUTOSAR / ISO 26262 / etc. in
    title or content) belong in Week 1's compliance block. Remaining runbooks
    are operational and belong in Week 3.
    """
    keywords = (
        "autosar", "iso 26262", "iec 62304", "iso 13485",
        "pci-dss", "soc 2", "iec 62443",
    )
    compliance_rb, operational_rb = [], []
    for r in runbooks:
        haystack = (r.get("content", "") + " " + _extract_h1(r.get("content", ""))).lower()
        if any(kw in haystack for kw in keywords):
            compliance_rb.append(r)
        else:
            operational_rb.append(r)
    return compliance_rb, operational_rb


def build_pathway(
    *,
    glossary: list[dict[str, Any]],
    compliance: list[dict[str, Any]],
    runbooks: list[dict[str, Any]],
    feature_specs: list[dict[str, Any]],
    architecture_specs: list[dict[str, Any]],
    architecture_diagrams: list[dict[str, Any]],
    technical_assets: list[dict[str, Any]],
    tts_scripts: list[dict[str, Any]],
    prds: list[dict[str, Any]],
    retrospectives: list[dict[str, Any]],
    tasks: list[dict[str, Any]],
    first_assessment_id: str | None,
) -> list[PathwayEntry]:
    """
    Apply the per-week rules and return a flat list of PathwayEntry
    objects ordered by week. The orchestrator then groups by week for
    the manifest.
    """
    entries: list[PathwayEntry] = []
    compliance_rb, operational_rb = _split_runbooks_for_vertical(runbooks)

    # ============================================ Week 1: Onboarding & Compliance
    # Required: Project Glossary + Executive Audio Briefing.
    for d in glossary:
        entries.append(_doc_entry(
            d, week=1,
            rationale="Week 1 / Onboarding: Project Glossary is required reading on day one.",
        ))
    exec_brief = _find_executive_briefing(tts_scripts)
    if exec_brief:
        entries.append(_doc_entry(
            exec_brief, week=1,
            rationale="Week 1 / Onboarding: Executive Audio Briefing — listen first.",
            force_mode="Listen",   # TTS scripts always Listen even if synth fails
        ))
    # Plus: all compliance guides + vertical-keyword runbooks
    for d in compliance:
        entries.append(_doc_entry(
            d, week=1,
            rationale="Week 1 / Compliance: industry standard the engineer must internalize early.",
        ))
    for d in compliance_rb:
        entries.append(_doc_entry(
            d, week=1,
            rationale="Week 1 / Compliance: vertical-specific runbook (AUTOSAR / ISO 26262 / etc.).",
            required=False,
        ))
    entries.append(_buddy_review(week=1))

    # ============================================ Week 2: System Logic
    for d in architecture_specs:
        entries.append(_doc_entry(
            d, week=2,
            rationale="Week 2 / System Logic: Architecture Spec — required for systems literacy.",
        ))
    for d in architecture_diagrams:
        entries.append(_doc_entry(
            d, week=2,
            rationale="Week 2 / System Logic: Mermaid diagram for the corresponding subsystem.",
        ))
    # Curated subset of feature specs — first 5 by graph order. Heuristic
    # could be improved with persona-relevance once we wire it through,
    # but keep deterministic for now.
    for d in feature_specs[:5]:
        entries.append(_doc_entry(
            d, week=2,
            rationale="Week 2 / System Logic: Feature Spec for one of the core capabilities.",
            required=False,
        ))
    if first_assessment_id:
        entries.append(_assessment_entry(
            first_assessment_id, week=2,
            title="MCQ Assessment — System Logic Checkpoint",
            rationale=(
                "Week 2 / System Logic: first MCQ Assessment, gated by the Buddy "
                "Review. The engineer must answer before progressing to Week 3."
            ),
        ))
    entries.append(_buddy_review(week=2))

    # ============================================ Week 3: Application
    # Tasks ordered by priority then issue_type so Bugs surface first, then
    # Stories, then Epics — matches the directive's "application" framing.
    priority_rank = {"Highest": 0, "High": 1, "Medium": 2, "Low": 3}
    issue_rank = {"Bug": 0, "Story": 1, "Epic": 2}
    sorted_tasks = sorted(
        tasks,
        key=lambda t: (
            priority_rank.get(t.get("priority", "Medium"), 4),
            issue_rank.get(t.get("issue_type", "Story"), 3),
        ),
    )
    for t in sorted_tasks[:5]:
        entries.append(_task_entry(
            t, week=3,
            rationale=(
                f"Week 3 / Application: {t.get('issue_type', 'Task')} at "
                f"{t.get('priority', 'Medium')} priority — engineer applies "
                f"the systems knowledge from Week 2."
            ),
        ))
    # Logic Debugging entries: surface the technical_assets the Assessment
    # Agent's debug tasks were derived from. Even without the full
    # Assessment.payload, the engineer can practice on the source code.
    for d in technical_assets:
        entries.append(_doc_entry(
            d, week=3,
            rationale=(
                "Week 3 / Application: technical_asset code — the source for "
                "Logic Debugging tasks. Read carefully; the assessment will "
                "ask about flaws in this code."
            ),
            required=False,
        ))
    # Operational runbooks
    for d in operational_rb:
        entries.append(_doc_entry(
            d, week=3,
            rationale="Week 3 / Application: operational runbook — day-to-day reference.",
            required=False,
        ))
    # Remaining feature specs
    for d in feature_specs[5:]:
        entries.append(_doc_entry(
            d, week=3,
            rationale="Week 3 / Application: additional Feature Spec for breadth.",
            required=False,
        ))
    entries.append(_buddy_review(week=3))

    # ============================================ Week 4: Mastery
    for d in prds:
        entries.append(_doc_entry(
            d, week=4,
            rationale="Week 4 / Mastery: review the Product Requirements Document end-to-end.",
        ))
    for d in retrospectives:
        entries.append(_doc_entry(
            d, week=4,
            rationale="Week 4 / Mastery: walk through the Sprint Retrospective template.",
            required=False,
        ))
    # Final Buddy Checkpoint — directive mentions this explicitly for Week 4.
    entries.append(_buddy_review(week=4))

    return entries


def group_by_week(entries: list[PathwayEntry]) -> dict[int, list[dict[str, Any]]]:
    """Pivot the flat list into a {week_number: [entry_dicts]} map for the manifest."""
    out: dict[int, list[dict[str, Any]]] = {1: [], 2: [], 3: [], 4: []}
    for e in entries:
        out.setdefault(e.week, []).append(e.to_json())
    return out


def compute_sla_compliance(entries: list[PathwayEntry]) -> float:
    """
    SLA compliance = fraction of buddy_review milestones currently within
    their SLA window. At creation time every checkpoint is fresh, so this
    starts at 1.0; a later periodic SLA-checker will recompute it as time
    advances and any checkpoints lapse.
    """
    checkpoints = [e for e in entries if e.kind == "buddy_review"]
    if not checkpoints:
        return 1.0
    # All four checkpoints fresh on creation
    return 1.0
