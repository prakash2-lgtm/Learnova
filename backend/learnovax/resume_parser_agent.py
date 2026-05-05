"""
Resume Parser Agent for the LearnovaX LangGraph mesh.

Responsibility: Given a candidate's resume PDF, produce a structured profile
and persist it into the FalkorDB graph as an Engineer node + HAS_SKILL edges
(all status='Candidate' for the Admin's granular one-by-one verification).

Flow:
    1. extract_text_from_pdf       (pdfminer.six)        -> raw resume text
    2. mask_pii                    (Presidio)            -> sanitized text
    3. mine_resume_hybrid          (Ollama -> Claude)    -> structured profile
       a. Primary: Ollama / Llama 3 (local)
       b. Validate against strict schema
       c. Fallback to Claude API to repair, then re-extract if needed
       Each fallback is logged as a `fallback_to_claude` event.
    4. Graph writes                (LearnovaXGraph)      -> Engineer + HAS_SKILL

PII is masked BEFORE the text reaches the LLM and BEFORE anything is stored.
The candidate's name is the one piece of PII we need to preserve as the
Engineer.name primary key — see `_extract_name_for_graph` for how that's
handled out-of-band.
"""
from __future__ import annotations

import asyncio
import logging
import re
from pathlib import Path
from typing import Any, TypedDict

from .graph import LearnovaXGraph
from .hybrid_miner import mine_resume_hybrid
from .observability import log_agent_activity, set_context
from .pii import mask_pii
from .resume_extractor import extract_text_from_pdf

log = logging.getLogger(__name__)

# Map our SKILL_CATEGORIES to a default persona for ramp-up routing. The Admin
# can override during the granular verification step.
DEFAULT_PERSONA = "Developer"


class ResumeParserState(TypedDict, total=False):
    # ---- inputs ----
    engagement_id: str
    resume_path: str           # filesystem path to PDF, OR
    resume_bytes: bytes        # raw PDF bytes (for FastAPI uploads)
    candidate_name_hint: str   # optional override; useful when resume header is unclear
    persona_hint: str          # QA | Developer | Architect; defaults to Developer

    # ---- outputs ----
    output: dict[str, Any]
    error: str


# ---------------------------------------------------------------------------
# Name extraction is intentionally separate from the PII-masking pipeline.
# We need the candidate's real name as the Engineer.name primary key, but we
# do NOT want it leaking into the LLM prompt (which would defeat masking) or
# into agent_activity.log payloads. So:
#   - Extract the name from the FIRST FEW LINES of raw text using a
#     conservative regex / heuristic, OR honor an explicit candidate_name_hint.
#   - Then mask the FULL text before it goes anywhere else.
#
# Heuristic: a resume's name is almost always on the first non-empty line,
# 2–4 words, mostly letters, no digits, no email symbols.
# ---------------------------------------------------------------------------

_NAME_LINE = re.compile(r"^[A-Z][A-Za-z'\-]+(?:\s+[A-Z][A-Za-z'\-]+){1,3}$")


def _extract_name_for_graph(raw_text: str, hint: str | None) -> str:
    if hint and hint.strip():
        return hint.strip()
    for line in raw_text.splitlines()[:10]:
        line = line.strip()
        if not line:
            continue
        if "@" in line or any(ch.isdigit() for ch in line):
            continue
        if _NAME_LINE.match(line):
            return line
    return "Unknown Candidate"


def _persist_to_graph(
    engagement_id: str,
    profile: dict[str, Any],
    persona: str,
    candidate_name: str,
) -> dict[str, Any]:
    """
    Sync graph writes. Called from the async agent via `asyncio.to_thread`
    because the FalkorDB client is synchronous (Phase 1 — no batching, per
    the Architect's directive; we'll move to Redis pipelining in Phase 2).
    """
    skills_written: list[dict[str, Any]] = []
    with LearnovaXGraph(engagement_id) as g:
        # 1. Engineer node — upsert.
        g.add_engineer(
            name=candidate_name,
            persona=persona,
            experience=int(profile.get("years_experience", 0)),
            is_locked=False,
        )
        # 2. Skills + HAS_SKILL edges. Every edge is Candidate; the Admin
        #    Granular One-by-One UI promotes individual edges to Verified.
        for s in profile.get("skills", []):
            g.add_skill(name=s["skill"], category=s["category"])
            g.link_engineer_skill(
                engineer_name=candidate_name,
                skill_name=s["skill"],
                status="Candidate",       # ← directive: never Verified at this stage
                score=float(s["confidence"]),
            )
            skills_written.append({
                "skill": s["skill"],
                "category": s["category"],
                "confidence": s["confidence"],
                "status": "Candidate",
            })
    return {"skills_written": skills_written, "count": len(skills_written)}


@log_agent_activity("resume_parser.run")
async def run_resume_parser_agent(state: ResumeParserState) -> ResumeParserState:
    """LangGraph-compatible node: takes state, returns state with `output`."""
    engagement_id = state.get("engagement_id")
    if not engagement_id:
        return {**state, "error": "engagement_id is required"}

    resume_path = state.get("resume_path")
    resume_bytes = state.get("resume_bytes")
    if not resume_path and not resume_bytes:
        return {**state, "error": "either resume_path or resume_bytes is required"}

    set_context(engagement_id=engagement_id)
    persona = state.get("persona_hint") or DEFAULT_PERSONA

    # 1. Extract — synchronous CPU work, push off the event loop.
    try:
        source: Any = resume_bytes if resume_bytes else Path(resume_path)  # type: ignore[arg-type]
        raw_text = await asyncio.to_thread(extract_text_from_pdf, source)
    except Exception as e:
        log.exception("PDF extraction failed")
        return {**state, "error": f"pdf_extraction_failed: {e}"}

    # 2. Pull the candidate name BEFORE masking (we need it as graph PK).
    candidate_name = _extract_name_for_graph(raw_text, state.get("candidate_name_hint"))

    # 3. PII mask — must happen before the LLM call AND before any storage.
    masked_text = await asyncio.to_thread(mask_pii, raw_text)

    # 4. Mine — masked text only. Hybrid: Ollama primary, Claude fallback.
    try:
        mining = await asyncio.to_thread(mine_resume_hybrid, masked_text)
        profile = mining.profile
    except Exception as e:
        log.exception("resume miner failed (both Ollama and Claude paths exhausted)")
        return {**state, "error": f"resume_miner_failed: {e}"}

    # 5. Persist to graph — sequential writes (Phase 1).
    try:
        write_summary = await asyncio.to_thread(
            _persist_to_graph, engagement_id, profile, persona, candidate_name
        )
    except Exception as e:
        log.exception("graph write failed")
        return {**state, "error": f"graph_write_failed: {e}"}

    output = {
        "engagement_id": engagement_id,
        "engineer": {
            "name": candidate_name,
            "persona": persona,
            "years_experience": profile.get("years_experience", 0),
        },
        "skills": write_summary["skills_written"],
        "projects": profile.get("projects", []),
        "summary": {
            "total_skills": write_summary["count"],
            "total_projects": len(profile.get("projects", [])),
            "by_category": _count_by(write_summary["skills_written"], "category"),
            "high_confidence_skills": sum(
                1 for s in write_summary["skills_written"] if s["confidence"] >= 0.7
            ),
            # Every skill is Candidate at this stage — surfaced explicitly so
            # the Observability page can show "0 / N verified" at a glance.
            "verified_skills": 0,
            "candidate_skills": write_summary["count"],
        },
        # Hybrid mining provenance — exposed for the Observability page.
        "mining": {
            "source": mining.source,                  # ollama | claude_repair | claude_reextract
            "ollama_latency_ms": mining.ollama_latency_ms,
            "fallback_latency_ms": mining.fallback_latency_ms,
            "fallback_reason": mining.fallback_reason,
            "validation_issues": mining.validation_issues,
        },
    }
    return {**state, "output": output}


def _count_by(items: list[dict[str, Any]], key: str) -> dict[str, int]:
    out: dict[str, int] = {}
    for it in items:
        v = it.get(key, "Other")
        out[v] = out.get(v, 0) + 1
    return out
