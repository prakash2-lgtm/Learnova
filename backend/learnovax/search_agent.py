"""
Search Agent (Mode A) for the LearnovaX LangGraph mesh.

Responsibility: Pre-SOW Market-Aligned Discovery for a target company.

Flow:
    1. crawl_company       (Playwright)         -> raw text + vertical hint
    2. extract_requirement_matrix  (xAI API)    -> personas × skills
    3. mask_pii_in_obj     (Presidio)           -> sanitized output
    4. tag every skill with status='Candidate'  -> Granular One-by-One admin gate

Returns a structured dict ready to (a) be returned via FastAPI and (b) be
ingested into the Kuzu graph by a downstream "Graph Loader" agent.

Designed as a LangGraph node:
    - input:  SearchAgentState (TypedDict-ish dict)
    - output: SearchAgentState with `output` populated
This keeps it composable inside a larger LangGraph mesh (Recon -> Search ->
Loader -> Verifier...).
"""
from __future__ import annotations

import logging
from typing import Any, TypedDict

from .crawler import crawl_company
from .observability import log_agent_activity, set_context
from .pii import mask_pii_in_obj
from .skill_miner import PERSONAS, extract_requirement_matrix

log = logging.getLogger(__name__)


class SearchAgentState(TypedDict, total=False):
    # ---- inputs ----
    engagement_id: str
    company_url: str
    job_board_urls: list[str]

    # ---- outputs ----
    output: dict[str, Any]
    error: str


def _normalize_skills(matrix: dict[str, Any], vertical: str) -> list[dict[str, Any]]:
    """
    Flatten the per-persona structure into a list of skill records, every one
    tagged status='Candidate' as required by the Architect's directives.
    """
    flat: list[dict[str, Any]] = []
    personas = matrix.get("personas", {})
    for persona in PERSONAS:
        for item in personas.get(persona, []):
            skill_name = item.get("skill")
            if not skill_name:
                continue
            requirement = item.get("status", "Good-to-have")
            flat.append({
                "skill": skill_name,
                "category": item.get("category", "general"),
                "persona": persona,
                "vertical": vertical,
                # Mandatory vs Good-to-have from the LLM:
                "requirement": requirement,
                "is_mandatory": requirement == "Mandatory",
                # Verification status in the engineer's profile — always Candidate
                # at this stage; the Admin's Granular One-by-One review promotes
                # them to 'Verified' in the graph layer.
                "status": "Candidate",
            })
    return flat


@log_agent_activity("search_agent.run")
async def run_search_agent(state: SearchAgentState) -> SearchAgentState:
    """LangGraph-compatible node: takes state, returns state with `output`."""
    engagement_id = state.get("engagement_id", "unknown")
    company_url = state.get("company_url")
    if not company_url:
        return {**state, "error": "company_url is required"}

    set_context(engagement_id=engagement_id)
    job_board_urls = state.get("job_board_urls", [])

    # 1. Crawl
    crawl = await crawl_company(company_url, job_board_urls)

    # 2. Mine skills via xAI
    try:
        matrix = extract_requirement_matrix(crawl.raw_text)
    except Exception as e:
        log.exception("skill miner failed")
        return {**state, "error": f"skill_miner_failed: {e}"}

    vertical = matrix.get("vertical") or crawl.detected_vertical
    skills = _normalize_skills(matrix, vertical)

    # 3. Build the output dict
    output = {
        "engagement_id": engagement_id,
        "company_url": company_url,
        "vertical": vertical,
        "vertical_standards_hint": crawl.vertical_standards,
        "pages_visited": crawl.pages_visited,
        "skills": skills,
        "summary": {
            "total_skills": len(skills),
            "mandatory": sum(1 for s in skills if s["is_mandatory"]),
            "good_to_have": sum(1 for s in skills if not s["is_mandatory"]),
            "by_persona": {
                p: sum(1 for s in skills if s["persona"] == p) for p in PERSONAS
            },
        },
    }

    # 4. PII masking — applied to the WHOLE output tree as a final pass so any
    # email/phone/name accidentally pulled into a skill description gets nuked
    # before the JSON is returned over FastAPI or written to the graph.
    output = mask_pii_in_obj(output)

    return {**state, "output": output}
