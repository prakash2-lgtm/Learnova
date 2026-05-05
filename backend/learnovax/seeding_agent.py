"""
Engagement Seeding Agent for the LearnovaX LangGraph mesh.

Responsibility: Given the Search Agent's crawl output, generate the full
ramp-up KB *and* SDLC environment for an engagement, then seed it into
FalkorDB.

Pipeline:
    Step 1 — Vertical Intelligence:
        Detect vertical; for automotive, prioritize ISO 26262 + AUTOSAR
        in compliance docs, runbooks, and Jira tickets.
    Step 2 — Multi-Source Synthesis:
        30 markdown docs (10 Feature Specs, 1 Glossary, 8 Compliance Guides,
        7 Runbooks, 4 Architecture Specs) + 3 Mermaid diagrams + 4 TTS scripts.
    Step 2b — SDLC Artifact Expansion:
        12-15 Jira tickets (Epics/Stories/Bugs) as Task nodes,
        3 technical_asset Documents (README + code snippet + CI/CD config),
        2 PRDs and 2 Sprint Retrospective templates.
    Step 3 — Graph & Role Logic:
        Documents -> RELEVANT_TO -> Role for all 6 personas
        (Architect, Developer, QA, PO, BA, Scrum Master).
        Tasks    -> TASK_RELEVANT_TO -> Role for the same 6 personas.
        Default Admin (e.g. 'Buddy_01') is upserted using state's
        `admin_email_hint` so HITL and SLA tracking have an inbox.
    Step 4 — Media Assets & Connection Vault:
        Mermaid + TTS as before; plus a `connection_vault` JSON for the
        frontend Config Page (Jira/GitHub/Confluence/Jenkins, all SIMULATED).
    Step 5 — Observability:
        @log_agent_activity wraps the entrypoint. Egress includes a complete
        kb_manifest (docs + tasks + technical assets) and the connection_vault.

Inputs come either from a SearchAgentState dict (preferred — direct LangGraph
hand-off) or from explicit (vertical, crawl_text, source_url) fields.
"""
from __future__ import annotations

import asyncio
import json
import logging
import re
import uuid
from pathlib import Path
from typing import Any, TypedDict

from .graph import LearnovaXGraph
from .observability import log_agent_activity, set_context
from .seeding_plan import (
    JIRA_DISTRIBUTION,
    JIRA_PRIORITIES,
    JIRA_STATUSES,
    JIRA_TICKET_TOTAL,
    KB_PLAN,
    NUM_MERMAID_DIAGRAMS,
    NUM_PRDS,
    NUM_SPRINT_RETROS,
    NUM_TTS_SCRIPTS,
    PERSONAS,
    TTS_SCRIPT_PURPOSES,
    VERTICAL_TICKET_FLOOR,
    build_connection_vault,
    compliance_topics_for,
    relevance_for,
    task_relevance_for,
    technical_assets_for,
)
from .seeding_synth import (
    SynthResult,
    architecture_spec_prompt,
    cicd_prompt,
    code_snippet_prompt,
    compliance_guide_prompt,
    feature_spec_prompt,
    jira_ticket_prompt,
    mermaid_diagram_prompt,
    prd_prompt,
    project_glossary_prompt,
    readme_prompt,
    retrospective_prompt,
    runbook_prompt,
    synthesize_text,
    tts_script_prompt,
)
from .tts import synthesize_briefing

log = logging.getLogger(__name__)


class SeedingAgentState(TypedDict, total=False):
    # ---- inputs ----
    engagement_id: str
    # Either pass the full Search Agent output (under 'search_output') OR
    # the three primitives directly:
    search_output: dict[str, Any]
    vertical: str
    crawl_text: str
    source_url: str
    # Optional: where to write TTS placeholders. Defaults to /data/{engagement_id}/audio
    audio_dir: str
    # Admin defaults — used to upsert a Default Admin for HITL & SLA flows.
    # If admin_email_hint is omitted, the default admin is still created
    # but with a placeholder email and a warning logged so the operator
    # knows to set a real address before SLA notifications go live.
    admin_username: str        # defaults to "Buddy_01"
    admin_email_hint: str      # defaults to "buddy_01@learnovax.local"

    # ---- outputs ----
    output: dict[str, Any]
    error: str


# --------------------------------------------------------------------- helpers


def _slugify(text: str, max_len: int = 60) -> str:
    text = re.sub(r"[^a-zA-Z0-9]+", "-", text).strip("-").lower()
    return text[:max_len] or "untitled"


_TITLE_RE = re.compile(r"^#\s+(.+?)\s*$", re.MULTILINE)


def _extract_title(markdown: str, fallback: str) -> str:
    m = _TITLE_RE.search(markdown)
    if m:
        return m.group(1).strip()
    return fallback


_MERMAID_FENCE = re.compile(r"```mermaid\s*\n(.*?)```", re.DOTALL)


def _extract_mermaid(content: str) -> str:
    """Pull the inner mermaid source out of a ```mermaid ... ``` block."""
    m = _MERMAID_FENCE.search(content)
    return m.group(1).strip() if m else content.strip()


def _diagram_focuses(vertical: str) -> list[str]:
    """The three Mermaid diagrams' focus areas. Tuned per vertical."""
    if vertical == "automotive":
        return [
            "the high-level vehicle E/E architecture and ECU communication topology",
            "the AUTOSAR software layering on a representative ECU",
            "the V-model development & validation flow including ISO 26262 work products",
        ]
    if vertical == "medical":
        return [
            "the device's clinical workflow and data path from sensor to clinician",
            "the IEC 62304 software lifecycle gates",
            "the deployment architecture across hospital network zones",
        ]
    if vertical == "fintech":
        return [
            "the transaction flow from client initiation to settlement",
            "the service topology and PCI-DSS scope boundary",
            "the data lineage from ingestion to ledger to reporting",
        ]
    if vertical == "industrial-iot":
        return [
            "the OT/IT segmentation and data flow from PLCs to cloud analytics",
            "the IEC 62443 zones and conduits model applied to the system",
            "the edge-to-cloud deployment topology",
        ]
    # general-saas default
    return [
        "the system context (C4 level 1) showing users and external systems",
        "the service-level deployment and request flow",
        "the data model and storage layout for the core domain",
    ]


# --------------------------------------------------------- main agent function


@log_agent_activity("seeding_agent.run")
async def run_seeding_agent(state: SeedingAgentState) -> SeedingAgentState:
    """LangGraph-compatible node. See module docstring for pipeline."""
    engagement_id = state.get("engagement_id")
    if not engagement_id:
        return {**state, "error": "engagement_id is required"}

    # --- Step 1: vertical intelligence ---
    if "search_output" in state:
        so = state["search_output"]
        vertical = so.get("vertical", "general-saas")
        crawl_text = so.get("crawl_text") or _crawl_text_from_search(so)
        source_url = so.get("company_url", "")
    else:
        vertical = state.get("vertical", "general-saas")
        crawl_text = state.get("crawl_text", "")
        source_url = state.get("source_url", "")

    if not crawl_text or not crawl_text.strip():
        return {**state, "error": "crawl_text is required (either directly or via search_output)"}

    set_context(engagement_id=engagement_id)
    audio_dir = Path(state.get("audio_dir") or f"/data/{engagement_id}/audio")

    log.info("Seeding engagement=%s vertical=%s", engagement_id, vertical)

    # --- Steps 2 + 4: Synthesize all artifacts. We run synthesis in a worker
    # thread because the Ollama/Claude HTTP calls are sync; this keeps the
    # event loop responsive and lets us parallelize across docs.
    try:
        artifacts = await asyncio.to_thread(
            _synthesize_all, vertical, crawl_text, source_url
        )
    except Exception as e:
        log.exception("synthesis failed")
        return {**state, "error": f"synthesis_failed: {e}"}

    # --- Step 4 (continued): TTS placeholders to disk ---
    audio_dir.mkdir(parents=True, exist_ok=True)
    for tts_artifact in artifacts["tts_scripts"]:
        out_path = audio_dir / f"{_slugify(tts_artifact['title'])}.mp3"
        try:
            tts_artifact["audio_path"] = str(
                synthesize_briefing(tts_artifact["content"], out_path, voice="rex")
            )
        except Exception as e:
            log.warning("TTS synthesis failed for %s: %s", tts_artifact["title"], e)
            tts_artifact["audio_path"] = None

    # --- Step 3: Graph writes ---
    admin_username = state.get("admin_username") or "Buddy_01"
    admin_email_hint = state.get("admin_email_hint") or ""
    try:
        manifest = await asyncio.to_thread(
            _write_to_graph, engagement_id, artifacts, source_url,
            admin_username, admin_email_hint,
        )
    except Exception as e:
        log.exception("graph write failed")
        return {**state, "error": f"graph_write_failed: {e}"}

    doc_manifest = manifest["documents"]
    task_manifest = manifest["tasks"]
    admin_record = manifest["admin"]

    # --- Step 4 (final): Connection Vault for the Config Page ---
    connection_vault = build_connection_vault()

    # --- Step 5: Egress payload includes the KB Manifest + Connection Vault ---
    output = {
        "engagement_id": engagement_id,
        "vertical": vertical,
        "source_url": source_url,
        "summary": {
            "total_documents":   len(doc_manifest),
            "total_tasks":       len(task_manifest),
            "by_type":           _count_by(doc_manifest, "type"),
            "by_issue_type":     _count_by(task_manifest, "issue_type"),
            "synthesis_sources": _count_by(
                [{"src": a["synth_source"]} for a in artifacts["all"]], "src"
            ),
            "fallback_count":    sum(
                1 for a in artifacts["all"] if a["synth_source"] != "ollama"
            ),
            "diagrams_generated": NUM_MERMAID_DIAGRAMS,
            "tts_scripts_generated": NUM_TTS_SCRIPTS,
            "vertical_floor_addressed": _count_vertical_floor(task_manifest, vertical),
            "admin_provisioned":  admin_record is not None,
        },
        "kb_manifest": {
            "documents": doc_manifest,
            "tasks":     task_manifest,
        },
        "connection_vault": connection_vault,
        "admin": admin_record,
    }
    return {**state, "output": output}


def _count_vertical_floor(task_manifest: list[dict[str, Any]], vertical: str) -> int:
    """How many tickets in the manifest actually mention the vertical's
    primary standards in their title/labels — used by the Observability page
    to show a 'floor met' badge on the engagement card."""
    from .seeding_plan import VERTICAL_TICKET_FLOOR
    _, kws = VERTICAL_TICKET_FLOOR.get(vertical, (0, ()))
    if not kws:
        return 0
    kws_lower = tuple(k.lower() for k in kws)
    count = 0
    for t in task_manifest:
        title = t.get("title", "").lower()
        labels = " ".join(t.get("labels", [])).lower()
        if any(kw in title or kw in labels for kw in kws_lower):
            count += 1
    return count


# ----------------------------------------------------- synthesis orchestration


def _synthesize_all(vertical: str, crawl_text: str, source_url: str) -> dict[str, Any]:
    """Generate all 30 docs + 3 diagrams + 4 TTS scripts + SDLC artifacts.
    Returns a dict grouped by category, plus an `all` flat list for accounting."""
    artifacts: dict[str, list[dict[str, Any]]] = {
        "feature_specs":      [],
        "project_glossary":   [],
        "compliance_guides":  [],
        "runbooks":           [],
        "architecture_specs": [],
        "mermaid_diagrams":   [],
        "tts_scripts":        [],
        # SDLC additions:
        "jira_tickets":       [],
        "technical_assets":   [],
        "prds":               [],
        "retrospectives":     [],
    }
    flat: list[dict[str, Any]] = []
    feature_titles: list[str] = []  # to prevent duplicate Feature Specs

    # Vertical floor: how many runbooks must address AUTOSAR/ISO 26262 etc.?
    # The directive says 1 runbook for automotive. We pin it to runbook #0.
    runbook_floor_count, vertical_keywords = VERTICAL_TICKET_FLOOR.get(
        vertical, (0, ())
    )
    runbooks_needing_vertical_pin = 1 if vertical_keywords else 0

    for category in KB_PLAN:
        for i in range(category.count):
            label = f"{category.type} {i+1}/{category.count}"
            if category.type == "Feature Spec":
                sys_p, usr_p = feature_spec_prompt(crawl_text, vertical)
                # Tell the model what's already been used
                if feature_titles:
                    usr_p += f"\n\nAlready written features (do not repeat): {', '.join(feature_titles)}"
                res = synthesize_text(sys_p, usr_p, doc_label=label)
                title = _extract_title(res.content, fallback=f"Feature Spec {i+1}")
                feature_titles.append(title)
                bucket = "feature_specs"

            elif category.type == "Project Glossary":
                sys_p, usr_p = project_glossary_prompt(crawl_text, vertical, feature_titles)
                res = synthesize_text(sys_p, usr_p, doc_label=label)
                title = _extract_title(res.content, fallback="Project Glossary")
                bucket = "project_glossary"

            elif category.type == "Compliance Guide":
                topic = compliance_topics_for(vertical, n=8)[i]
                sys_p, usr_p = compliance_guide_prompt(topic, vertical)
                res = synthesize_text(sys_p, usr_p, doc_label=label)
                title = _extract_title(res.content, fallback=f"Compliance Guide: {topic}")
                bucket = "compliance_guides"

            elif category.type == "Runbook":
                sys_p, usr_p = runbook_prompt(crawl_text, vertical, i)
                # Vertical floor: pin runbook #0 to address the vertical's
                # primary standard, satisfying the directive's "1 Runbook
                # specifically addresses AUTOSAR or ISO 26262" requirement.
                if i < runbooks_needing_vertical_pin:
                    pin_topic = vertical_keywords[0]
                    usr_p += (
                        f"\n\nIMPORTANT: This runbook MUST specifically address "
                        f"{pin_topic}. Use {pin_topic} in the title."
                    )
                res = synthesize_text(sys_p, usr_p, doc_label=label)
                title = _extract_title(res.content, fallback=f"Runbook {i+1}")
                bucket = "runbooks"

            elif category.type == "Architecture Spec":
                sys_p, usr_p = architecture_spec_prompt(crawl_text, vertical, i)
                res = synthesize_text(sys_p, usr_p, doc_label=label)
                title = _extract_title(res.content, fallback=f"Architecture Spec {i+1}")
                bucket = "architecture_specs"

            else:
                continue

            artifact = _make_artifact(
                doc_type=category.type,
                title=title,
                content=res.content,
                source_url=source_url if category.source_hint != "synthesis" else "",
                synth=res,
            )
            artifacts[bucket].append(artifact)
            flat.append(artifact)

    # --- Step 4: Mermaid diagrams ---
    for focus in _diagram_focuses(vertical):
        sys_p, usr_p = mermaid_diagram_prompt(crawl_text, vertical, focus)
        res = synthesize_text(sys_p, usr_p, doc_label=f"Diagram: {focus[:30]}")
        mermaid_code = _extract_mermaid(res.content)
        artifact = _make_artifact(
            doc_type="Architecture Diagram",
            title=f"Diagram: {focus.split(' ', 6)[1].title() if len(focus.split()) > 1 else focus[:50]}",
            content=focus,                        # human-readable description
            mermaid_code=mermaid_code,
            source_url=source_url,
            synth=res,
        )
        artifacts["mermaid_diagrams"].append(artifact)
        flat.append(artifact)

    # --- Step 4: TTS scripts ---
    for label, desc in TTS_SCRIPT_PURPOSES:
        sys_p, usr_p = tts_script_prompt(label, desc, vertical, crawl_text)
        res = synthesize_text(sys_p, usr_p, doc_label=f"TTS: {label}")
        artifact = _make_artifact(
            doc_type="TTS Script",
            title=label,
            content=res.content,
            source_url=source_url,
            synth=res,
        )
        artifacts["tts_scripts"].append(artifact)
        flat.append(artifact)

    # ----- SDLC: Jira tickets ----------------------------------------------
    artifacts["jira_tickets"] = _synthesize_jira_tickets(vertical, crawl_text)

    # ----- SDLC: technical assets (README, code snippet, CI/CD) ------------
    for asset in technical_assets_for(vertical):
        if asset.label == "README":
            sys_p, usr_p = readme_prompt(crawl_text, vertical)
        elif "Code Snippet" in asset.label:
            sys_p, usr_p = code_snippet_prompt(crawl_text, vertical, asset.description)
        else:
            sys_p, usr_p = cicd_prompt(crawl_text, vertical, asset.description, asset.filename)
        res = synthesize_text(sys_p, usr_p, doc_label=f"Tech Asset: {asset.label}")
        artifact = _make_artifact(
            doc_type="technical_asset",
            title=asset.label,
            content=res.content,
            source_url=source_url,
            synth=res,
        )
        artifact["filename"] = asset.filename
        artifacts["technical_assets"].append(artifact)
        flat.append(artifact)

    # ----- SDLC: PRDs ------------------------------------------------------
    for i in range(NUM_PRDS):
        sys_p, usr_p = prd_prompt(crawl_text, vertical, i)
        res = synthesize_text(sys_p, usr_p, doc_label=f"PRD {i+1}/{NUM_PRDS}")
        title = _extract_title(res.content, fallback=f"PRD {i+1}")
        artifact = _make_artifact(
            doc_type="PRD",
            title=title,
            content=res.content,
            source_url=source_url,
            synth=res,
        )
        artifacts["prds"].append(artifact)
        flat.append(artifact)

    # ----- SDLC: Sprint Retrospective templates ----------------------------
    for i in range(NUM_SPRINT_RETROS):
        sys_p, usr_p = retrospective_prompt(vertical, i)
        res = synthesize_text(sys_p, usr_p, doc_label=f"Retro {i+1}/{NUM_SPRINT_RETROS}")
        title = _extract_title(res.content, fallback=f"Sprint Retrospective {i+1}")
        artifact = _make_artifact(
            doc_type="Sprint Retrospective",
            title=title,
            content=res.content,
            source_url="",
            synth=res,
        )
        artifacts["retrospectives"].append(artifact)
        flat.append(artifact)

    artifacts["all"] = flat
    return artifacts


# ----- Jira ticket synthesis (separate helper because it has its own
#       structured-JSON validation + vertical floor logic) -------------------


def _synthesize_jira_tickets(vertical: str, crawl_text: str) -> list[dict[str, Any]]:
    """
    Generate JIRA_TICKET_TOTAL tickets with the JIRA_DISTRIBUTION mix and
    enforce the vertical floor (e.g., for automotive: ≥3 tickets must mention
    AUTOSAR or ISO 26262).
    """
    floor_count, vertical_keywords = VERTICAL_TICKET_FLOOR.get(vertical, (0, ()))
    keywords_lower = tuple(k.lower() for k in vertical_keywords)

    # Plan: pin the first `floor_count` tickets to a specific keyword. If
    # automotive: pin first ticket as a Bug (per directive — "critical
    # ISO 26262 compliance bug"), then use rotating keywords for the rest.
    ticket_plan: list[tuple[str, str | None]] = []   # (issue_type, must_address)

    if floor_count > 0:
        # First pinned ticket is a Bug to satisfy "critical ISO 26262 bug".
        ticket_plan.append(("Bug", vertical_keywords[0]))
        for i in range(1, floor_count):
            kw = vertical_keywords[i % len(vertical_keywords)]
            # Mix issue types for the rest of the pinned floor
            it = ("Story", "Epic", "Story", "Bug")[i % 4]
            ticket_plan.append((it, kw))

    # Fill remainder up to JIRA_TICKET_TOTAL respecting the distribution.
    distribution_remaining = dict(JIRA_DISTRIBUTION)
    # Decrement what the floor has already consumed.
    for it, _ in ticket_plan:
        distribution_remaining[it] = max(0, distribution_remaining.get(it, 0) - 1)
    for it, count in distribution_remaining.items():
        for _ in range(count):
            ticket_plan.append((it, None))

    # Trim/pad to exactly JIRA_TICKET_TOTAL (defensive — should already match).
    ticket_plan = ticket_plan[:JIRA_TICKET_TOTAL]
    while len(ticket_plan) < JIRA_TICKET_TOTAL:
        ticket_plan.append(("Story", None))

    tickets: list[dict[str, Any]] = []
    for seq, (issue_type, must_address) in enumerate(ticket_plan, start=1):
        sys_p, usr_p = jira_ticket_prompt(
            issue_type=issue_type,
            vertical=vertical,
            crawl_text=crawl_text,
            must_address=must_address,
            seq=seq,
        )
        res = synthesize_text(sys_p, usr_p, doc_label=f"Jira {issue_type} #{seq}")
        parsed = _parse_jira_json(res.content)
        # Hard-overlay the planned issue_type — the model can drift.
        parsed["issue_type"] = issue_type
        # Defensive defaults
        parsed.setdefault("status", "To Do")
        parsed.setdefault("priority", "Medium" if issue_type != "Bug" else "High")
        parsed.setdefault("title", f"{issue_type} #{seq}")
        parsed.setdefault("description", "")
        parsed.setdefault("labels", [])
        parsed.setdefault("acceptance_criteria", [])
        if parsed["status"] not in JIRA_STATUSES:
            parsed["status"] = "To Do"
        if parsed["priority"] not in JIRA_PRIORITIES:
            parsed["priority"] = "Medium"
        # If pinned: hoist priority for compliance bugs.
        if must_address and issue_type == "Bug":
            parsed["priority"] = "Highest"
            if must_address.lower() not in parsed["title"].lower():
                parsed["title"] = f"[{must_address}] {parsed['title']}"

        ticket = {
            "task_id":     f"task_{uuid.uuid4().hex[:12]}",
            "issue_type":  issue_type,
            "title":       parsed["title"][:200],
            "description": parsed["description"],
            "status":      parsed["status"],
            "priority":    parsed["priority"],
            "labels":      parsed["labels"],
            "acceptance_criteria": parsed["acceptance_criteria"],
            "must_address": must_address,
            "synth_source": res.source,
            "synth_latency_ms": res.latency_ms,
        }
        tickets.append(ticket)

    # Guarantee the vertical floor is met: if the LLM stripped the keyword
    # from a pinned ticket title/description, force it.
    if floor_count > 0:
        addressing = [
            t for t in tickets
            if any(kw in (t["title"] + " " + t["description"]).lower() for kw in keywords_lower)
        ]
        if len(addressing) < floor_count:
            log.warning(
                "Vertical floor not met: %d/%d tickets address %s; injecting",
                len(addressing), floor_count, vertical_keywords,
            )
            # Patch the first N tickets that were planned to be pinned.
            for i in range(floor_count - len(addressing)):
                target = tickets[i]
                kw = vertical_keywords[i % len(vertical_keywords)]
                if kw.lower() not in target["title"].lower():
                    target["title"] = f"[{kw}] {target['title']}"
                target["labels"] = list({*target["labels"], kw, "compliance"})

    return tickets


def _parse_jira_json(raw: str) -> dict[str, Any]:
    """
    Best-effort JSON parse for Jira ticket output. The LLM is instructed to
    return raw JSON, but we strip code fences if present and fall back to a
    minimal stub if parsing fails entirely.
    """
    text = raw.strip()
    if text.startswith("```"):
        # Strip opening fence with optional language tag
        first_nl = text.find("\n")
        if first_nl != -1:
            text = text[first_nl + 1:]
        if text.endswith("```"):
            text = text[:-3].strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        log.warning("Jira ticket JSON parse failed; using stub. raw=%s", raw[:200])
        return {}


def _make_artifact(
    *,
    doc_type: str,
    title: str,
    content: str,
    source_url: str,
    synth: SynthResult,
    mermaid_code: str = "",
) -> dict[str, Any]:
    return {
        "doc_id":        f"doc_{uuid.uuid4().hex[:12]}",
        "type":          doc_type,
        "title":         title,
        "content":       content,
        "source_url":    source_url,
        "mermaid_code":  mermaid_code,
        "synth_source":  synth.source,
        "synth_latency_ms": synth.latency_ms,
        "synth_fallback_reason": synth.fallback_reason,
    }


# --------------------------------------------------------------- graph writes


def _write_to_graph(
    engagement_id: str,
    artifacts: dict[str, Any],
    source_url: str,
    admin_username: str = "Buddy_01",
    admin_email_hint: str = "",
) -> dict[str, Any]:
    """
    Persist Document nodes + RELEVANT_TO edges, Task nodes + TASK_RELEVANT_TO
    edges. Ensures Role nodes for all 6 personas exist (idempotent). Upserts
    a Default Admin (e.g. 'Buddy_01') so the engagement has a HITL inbox for
    Assessment SLA notifications. Returns the KB Manifest split into
    documents and tasks, plus the admin record.
    """
    doc_manifest: list[dict[str, Any]] = []
    task_manifest: list[dict[str, Any]] = []
    admin_record: dict[str, Any] | None = None

    with LearnovaXGraph(engagement_id) as g:
        # Idempotent role upsert — needed before edges can land.
        for persona in PERSONAS:
            g.add_role(title=persona, vertical="")

        # ----- Default Admin (HITL inbox for Assessment SLA flows) -----
        # Idempotent: if an Admin with this username already exists, MERGE
        # updates the email/prefs but doesn't duplicate. We create one
        # regardless of whether admin_email_hint was provided — without an
        # admin node, downstream agents (Assessment, Feedback) have no
        # inbox to notify and SLA tracking can't begin.
        existing = g.get_admin_for_engagement(engagement_id)
        if existing is None:
            email = admin_email_hint or f"{admin_username.lower()}@learnovax.local"
            if not admin_email_hint:
                log.warning(
                    "Default Admin %s created with placeholder email %s; "
                    "set admin_email_hint in seeding state before SLA "
                    "notifications go live.",
                    admin_username, email,
                )
            admin_record = g.add_admin(
                username=admin_username,
                email=email,
                notification_prefs={
                    "channels":          ["email"],
                    "sla_reminder":      True,
                    "digest_frequency":  "immediate",
                    "quiet_hours_utc":   None,
                },
            )
        else:
            admin_record = existing

        # ----- Documents (KB + SDLC docs) -----
        for artifact in artifacts["all"]:
            g.add_document(
                doc_id=artifact["doc_id"],
                type=artifact["type"],
                content=artifact["content"],
                source=source_url or artifact["source_url"],
                mermaid_code=artifact["mermaid_code"],
            )
            persona_relevance: dict[str, float] = {}
            for persona in PERSONAS:
                score = relevance_for(artifact["type"], persona)
                if score > 0.0:
                    g.link_document_role(
                        doc_id=artifact["doc_id"],
                        role_title=persona,
                        relevance_score=score,
                    )
                    persona_relevance[persona] = score
            entry = {
                "doc_id":            artifact["doc_id"],
                "type":              artifact["type"],
                "title":             artifact["title"],
                "source_url":        artifact["source_url"] or source_url,
                "synth_source":      artifact["synth_source"],
                "persona_relevance": persona_relevance,
                "has_mermaid":       bool(artifact["mermaid_code"]),
            }
            if artifact.get("filename"):
                entry["filename"] = artifact["filename"]
            doc_manifest.append(entry)

        # ----- Tasks (Jira tickets) -----
        for ticket in artifacts.get("jira_tickets", []):
            g.add_task(
                task_id=ticket["task_id"],
                issue_type=ticket["issue_type"],
                title=ticket["title"],
                description=ticket["description"],
                status=ticket["status"],
                priority=ticket["priority"],
                payload=json.dumps({
                    "labels": ticket["labels"],
                    "acceptance_criteria": ticket["acceptance_criteria"],
                    "must_address": ticket["must_address"],
                }),
            )
            persona_relevance = {}
            for persona in PERSONAS:
                score = task_relevance_for(ticket["issue_type"], persona)
                if score > 0.0:
                    g.link_task_role(
                        task_id=ticket["task_id"],
                        role_title=persona,
                        relevance_score=score,
                    )
                    persona_relevance[persona] = score
            task_manifest.append({
                "task_id":           ticket["task_id"],
                "issue_type":        ticket["issue_type"],
                "title":             ticket["title"],
                "status":            ticket["status"],
                "priority":          ticket["priority"],
                "labels":            ticket["labels"],
                "must_address":      ticket["must_address"],
                "synth_source":      ticket["synth_source"],
                "persona_relevance": persona_relevance,
            })

    return {"documents": doc_manifest, "tasks": task_manifest, "admin": admin_record}


# --------------------------------------------------------------------- helpers


def _count_by(items: list[dict[str, Any]], key: str) -> dict[str, int]:
    out: dict[str, int] = {}
    for it in items:
        v = str(it.get(key, ""))
        out[v] = out.get(v, 0) + 1
    return out


def _crawl_text_from_search(search_output: dict[str, Any]) -> str:
    """
    The current Search Agent doesn't surface raw crawl_text in its output JSON
    (it's masked and consumed in-process). If you wire that through later,
    this helper handles it. For now, fall back to a synthesized hint built
    from skills + standards.
    """
    parts: list[str] = []
    if "vertical" in search_output:
        parts.append(f"Vertical: {search_output['vertical']}.")
    if "vertical_standards_hint" in search_output:
        stds = ", ".join(search_output["vertical_standards_hint"])
        if stds:
            parts.append(f"Industrial standards in scope: {stds}.")
    if "skills" in search_output:
        skills = [s.get("skill") for s in search_output["skills"][:30]]
        skills = [s for s in skills if s]
        if skills:
            parts.append("Required skills observed in market scan: " + ", ".join(skills) + ".")
    return "\n".join(parts) if parts else ""
