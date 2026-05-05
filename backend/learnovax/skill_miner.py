"""
xAI-backed skill miner.

The user's brief said "Grok-1 (xAI) API". Grok-1 is the open-weights release
from March 2024 and is not exposed as a hosted API by xAI. xAI's hosted API
uses the OpenAI-compatible Chat Completions endpoint at api.x.ai with current
models (grok-4 family). We make the model name configurable so you can move
between hosted xAI, a self-hosted Grok-1 deployment, or any other
OpenAI-compatible endpoint without touching the calling code.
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

PERSONAS = ("QA", "Developer", "Architect")

_SYSTEM_PROMPT = """You are a precise skills extraction agent for an engineering ramp-up platform.
You will be given raw text scraped from a company website and/or job postings.
Extract the technical skills required for three personas: QA, Developer, Architect.

For each skill, classify it as either:
  - "Mandatory" — explicitly required, listed under "must have", "required", or appearing in core role responsibilities
  - "Good-to-have" — listed under "nice to have", "preferred", "plus", or appearing in optional sections

Also detect the engineering vertical (e.g. "automotive", "fintech", "healthcare",
"industrial-iot", "general-saas"). If the text mentions ECUs, vehicles, AUTOSAR,
ISO 26262, or similar -> vertical is "automotive" and you MUST surface those
industrial standards as mandatory skills for the relevant personas.

Return ONLY valid JSON matching this exact schema, no prose, no markdown fences:
{
  "vertical": "string",
  "personas": {
    "QA":        [{"skill": "string", "status": "Mandatory" | "Good-to-have", "category": "string"}],
    "Developer": [{"skill": "string", "status": "Mandatory" | "Good-to-have", "category": "string"}],
    "Architect": [{"skill": "string", "status": "Mandatory" | "Good-to-have", "category": "string"}]
  }
}
"""


@log_agent_activity("skill_miner.extract")
def extract_requirement_matrix(
    raw_text: str,
    *,
    api_key: str | None = None,
    model: str | None = None,
    timeout: float = 60.0,
) -> dict[str, Any]:
    """
    Call the xAI API to extract a Requirement Matrix from `raw_text`.

    Returns a dict shaped like the schema in the system prompt. Raises
    RuntimeError if the API key is missing or the response can't be parsed.
    """
    key = api_key or os.getenv(XAI_API_KEY_ENV)
    if not key:
        raise RuntimeError(f"Set {XAI_API_KEY_ENV} env var or pass api_key=")

    # Cap input size — xAI accepts large contexts but we don't want a single
    # crawl page to blow the budget. 60k chars ≈ 15k tokens, plenty for one URL.
    text = (raw_text or "")[:60_000]

    payload = {
        "model": model or XAI_MODEL,
        "messages": [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": text},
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

    # Defensive: ensure all three personas exist even if the model omits one.
    parsed.setdefault("vertical", "general-saas")
    parsed.setdefault("personas", {})
    for p in PERSONAS:
        parsed["personas"].setdefault(p, [])
    return parsed
