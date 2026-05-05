"""
Resume miner — semantic extraction via xAI (Grok-4 family).

Distinct from `skill_miner.py`, which extracts MARKET requirements from a
company URL. This module extracts the ENGINEER's actual skills, projects, and
experience from their resume. The two outputs meet in the graph: market skills
become Role.REQUIRES_SKILL edges, resume skills become Engineer.HAS_SKILL edges
(both Candidate until Admin verifies).

The categorization requirement ("Industrial Data", "Cloud Architecture", etc.)
is enforced via the system prompt — the model returns a category per skill,
which becomes Skill.category in the graph.
"""
from __future__ import annotations

import json
import logging
import os
from typing import Any

import httpx

from .observability import log_agent_activity

log = logging.getLogger(__name__)

XAI_BASE_URL = os.getenv("XAI_BASE_URL", "https://api.x.ai/v1")
XAI_MODEL = os.getenv("XAI_MODEL", "grok-4-latest")
XAI_API_KEY_ENV = "XAI_API_KEY"

# Canonical category vocabulary. Constraining the LLM to a fixed list prevents
# the graph from filling up with synonyms like "cloud", "Cloud", "Cloud Tech",
# "cloud-architecture" — all of which would create distinct Skill.category
# values and break aggregations on the Observability page.
SKILL_CATEGORIES = (
    "Programming Language",
    "Framework",
    "Cloud Architecture",
    "Industrial Data",
    "Industrial Standard",   # AUTOSAR, ISO 26262, IEC 62304, etc.
    "Data Engineering",
    "Machine Learning",
    "DevOps",
    "Database",
    "Testing & QA",
    "Security",
    "Domain Knowledge",
    "Soft Skill",
    "Other",
)

_SYSTEM_PROMPT = f"""You are a precise resume parser for an engineering ramp-up platform.

Given the resume text, extract:
  1. The candidate's name (or "Unknown" if absent).
  2. Total years of professional experience as an integer (best estimate from dates).
  3. A list of SKILLS the candidate genuinely demonstrates. For each skill provide:
       - skill: canonical name (e.g. "Python", "AWS Lambda", "AUTOSAR", "Apache Kafka")
       - category: MUST be exactly one of: {", ".join(SKILL_CATEGORIES)}
       - confidence: float 0.0–1.0 reflecting how strongly the resume evidences the skill
                     (1.0 = explicit project + years of use; 0.3 = listed in a "skills" blob only)
       - evidence: short string (<120 chars) quoting or paraphrasing the supporting resume snippet
  4. A list of PROJECTS with: name, description (<200 chars), skills_used (list of skill names
     that must also appear in the skills list above).

Rules:
  - Do NOT invent skills not evidenced in the text.
  - Do NOT extract skills from a "looking to learn" or "interested in" section.
  - Deduplicate: "AWS" and "Amazon Web Services" are the same skill — pick one canonical form.
  - For industrial standards (AUTOSAR, ISO 26262, IEC 62304, MISRA, IEC 62443) use category="Industrial Standard".
  - Return ONLY valid JSON matching this schema, no prose, no markdown:

{{
  "name": "string",
  "years_experience": 0,
  "skills": [
    {{"skill": "string", "category": "string", "confidence": 0.0, "evidence": "string"}}
  ],
  "projects": [
    {{"name": "string", "description": "string", "skills_used": ["string"]}}
  ]
}}
"""


@log_agent_activity("resume_miner.extract")
def extract_resume_profile(
    resume_text: str,
    *,
    api_key: str | None = None,
    model: str | None = None,
    timeout: float = 60.0,
) -> dict[str, Any]:
    """
    Call the xAI API to extract a structured profile from `resume_text`.

    The returned dict is shaped like the schema in the system prompt. Skill
    categories are validated against SKILL_CATEGORIES — anything off-vocab is
    coerced to "Other" so the graph stays clean.
    """
    if not resume_text or not resume_text.strip():
        raise ValueError("resume_text is empty")

    key = api_key or os.getenv(XAI_API_KEY_ENV)
    if not key:
        raise RuntimeError(f"Set {XAI_API_KEY_ENV} env var or pass api_key=")

    payload = {
        "model": model or XAI_MODEL,
        "messages": [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": resume_text},
        ],
        "temperature": 0.0,
        "response_format": {"type": "json_object"},
    }
    headers = {
        "Authorization": f"Bearer {key}",
        "Content-Type": "application/json",
    }

    with httpx.Client(timeout=timeout) as client:
        resp = client.post(f"{XAI_BASE_URL}/chat/completions", json=payload, headers=headers)
        resp.raise_for_status()
        data = resp.json()

    try:
        content = data["choices"][0]["message"]["content"]
        parsed = json.loads(content)
    except (KeyError, IndexError, json.JSONDecodeError) as e:
        raise RuntimeError(f"Could not parse xAI response: {e}; raw={data!r}") from e

    return _normalize(parsed)


def _normalize(parsed: dict[str, Any]) -> dict[str, Any]:
    """Defensive cleanup so downstream code can trust the shape."""
    parsed.setdefault("name", "Unknown")
    parsed["years_experience"] = int(parsed.get("years_experience") or 0)

    valid_categories = set(SKILL_CATEGORIES)
    skills = []
    for s in parsed.get("skills") or []:
        skill_name = (s.get("skill") or "").strip()
        if not skill_name:
            continue
        category = s.get("category") or "Other"
        if category not in valid_categories:
            log.warning("Off-vocab category %r for skill %r, coercing to Other", category, skill_name)
            category = "Other"
        confidence = float(s.get("confidence") or 0.0)
        confidence = max(0.0, min(1.0, confidence))
        skills.append({
            "skill": skill_name,
            "category": category,
            "confidence": confidence,
            "evidence": (s.get("evidence") or "")[:120],
        })

    # Dedupe by case-insensitive skill name, keeping highest confidence.
    by_name: dict[str, dict[str, Any]] = {}
    for s in skills:
        k = s["skill"].lower()
        if k not in by_name or s["confidence"] > by_name[k]["confidence"]:
            by_name[k] = s
    parsed["skills"] = list(by_name.values())

    parsed["projects"] = [
        {
            "name": (p.get("name") or "").strip(),
            "description": (p.get("description") or "")[:200],
            "skills_used": [str(x) for x in (p.get("skills_used") or [])],
        }
        for p in (parsed.get("projects") or [])
        if (p.get("name") or "").strip()
    ]
    return parsed
