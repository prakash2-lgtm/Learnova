"""
Hybrid LLM Mining Strategy for resume parsing.

Pipeline:
    1. Primary:  Ollama (Llama 3) — local, free, fast (when warm).
    2. Validate: strict schema check via `profile_schema.validate_profile`.
    3. Fallback: Anthropic Claude API.
        a. First try to REPAIR the broken Ollama output (cheap, preserves
           whatever signal Llama 3 did extract).
        b. If repair still fails validation, RE-EXTRACT from the raw text.

Each fallback is logged via the observability decorator with explicit
`fallback_reason` and `fallback_latency_ms` fields so the Observability
page can flag and alert on these events.

Configuration (env vars):
    OLLAMA_HOST              default "http://localhost:11434"
    OLLAMA_MODEL             default "llama3.1"   (Llama 3 family)
    ANTHROPIC_API_KEY        required for fallback
    ANTHROPIC_FALLBACK_MODEL default "claude-sonnet-4-6"

The orchestrator is the single export `mine_resume_hybrid()`. The existing
`extract_resume_profile()` in `resume_miner.py` is preserved as a third
backstop for environments where neither Ollama nor Claude is available
(e.g. pure xAI deployments) — see resume_parser_agent.py for wiring.
"""
from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import dataclass, field
from typing import Any, Literal

from .observability import _emit, log_agent_activity
from .profile_schema import (
    SKILL_CATEGORIES,
    VALID_PERSONAS,
    ValidationOutcome,
    validate_profile,
)

log = logging.getLogger(__name__)

OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.1")
ANTHROPIC_FALLBACK_MODEL = os.getenv("ANTHROPIC_FALLBACK_MODEL", "claude-sonnet-4-6")
ANTHROPIC_API_KEY_ENV = "ANTHROPIC_API_KEY"

MinerSource = Literal[
    "ollama",
    "claude_repair",
    "claude_reextract",
]


@dataclass
class MiningResult:
    """Provenance-rich result so the agent can log what actually happened."""
    profile: dict[str, Any]
    source: MinerSource
    ollama_latency_ms: float = 0.0
    fallback_latency_ms: float = 0.0
    fallback_reason: str | None = None        # e.g. "JSON Decode Error"
    validation_issues: list[dict[str, Any]] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Schema dict shared with both miners — same shape as profile_schema models,
# expressed as plain JSON Schema for Ollama's `format` parameter.
# ---------------------------------------------------------------------------

_RESUME_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": ["name", "years_experience", "skills"],
    "properties": {
        "name": {"type": "string"},
        "years_experience": {"type": "integer", "minimum": 0, "maximum": 80},
        "persona": {"type": ["string", "null"], "enum": [*VALID_PERSONAS, None]},
        "skills": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["skill", "category", "confidence"],
                "properties": {
                    "skill": {"type": "string"},
                    "category": {"type": "string", "enum": list(SKILL_CATEGORIES)},
                    "confidence": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                    "evidence": {"type": "string"},
                },
            },
        },
        "projects": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["name"],
                "properties": {
                    "name": {"type": "string"},
                    "description": {"type": "string"},
                    "skills_used": {"type": "array", "items": {"type": "string"}},
                },
            },
        },
    },
}


_SYSTEM_PROMPT = f"""You are a precise resume parser for an engineering ramp-up platform.

Extract the candidate's profile from the resume text.

Rules:
  - "name": full name from the resume header. Use "Unknown" if not present.
  - "years_experience": integer best-estimate of total professional years.
  - "persona": one of {list(VALID_PERSONAS)} OR null if unclear.
  - "skills": every skill genuinely evidenced. For each:
      - "category" MUST be exactly one of: {", ".join(SKILL_CATEGORIES)}
      - "confidence" 0.0-1.0 (1.0 = explicit project + years; 0.3 = listed only)
      - "evidence" short supporting snippet, <120 chars
  - For industrial standards (AUTOSAR, ISO 26262, IEC 62304, MISRA, IEC 62443)
    use category="Industrial Standard".
  - Do NOT invent skills not in the text.
  - Deduplicate: "AWS" and "Amazon Web Services" are the same skill.

Return ONLY valid JSON matching the provided schema. No prose, no markdown fences.
"""


# ============================================================ Primary: Ollama


def _call_ollama(resume_text: str, timeout: float = 120.0) -> tuple[str, float]:
    """Call local Ollama. Returns (raw_response_text, latency_ms)."""
    import httpx

    payload = {
        "model": OLLAMA_MODEL,
        "messages": [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": resume_text},
        ],
        "stream": False,
        "format": _RESUME_JSON_SCHEMA,
        "options": {"temperature": 0},
    }
    start = time.perf_counter()
    with httpx.Client(timeout=timeout) as client:
        resp = client.post(f"{OLLAMA_HOST}/api/chat", json=payload)
        resp.raise_for_status()
        data = resp.json()
    latency_ms = (time.perf_counter() - start) * 1000
    content = data.get("message", {}).get("content", "")
    if not content:
        raise RuntimeError(f"Ollama returned empty content: {data!r}")
    return content, latency_ms


# ============================================================ Fallback: Claude


def _claude_client():
    """Lazy import so anthropic SDK isn't required for non-fallback paths."""
    try:
        import anthropic
    except ImportError as e:
        raise RuntimeError(
            "anthropic package not installed; pip install anthropic"
        ) from e
    api_key = os.getenv(ANTHROPIC_API_KEY_ENV)
    if not api_key:
        raise RuntimeError(f"Set {ANTHROPIC_API_KEY_ENV} for Claude fallback")
    return anthropic.Anthropic(api_key=api_key)


def _call_claude_repair(broken_output: str, issues: list[dict[str, Any]]) -> tuple[str, float]:
    """
    Ask Claude to fix the broken JSON. Cheaper than re-extracting because
    Claude only sees the broken output + the validator's complaints.
    """
    client = _claude_client()
    issues_text = "\n".join(f"  - {i['field']}: {i['reason']}" for i in issues)
    prompt = f"""The following output was supposed to be valid JSON matching this schema:

{json.dumps(_RESUME_JSON_SCHEMA, indent=2)}

But validation failed with these issues:
{issues_text}

Here is the broken output:
---
{broken_output}
---

Fix the issues and return ONLY the corrected JSON object — no prose, no markdown
fences, no explanation. If a field is unrecoverable, supply a sensible default
(empty string for strings, 0 for years_experience, [] for arrays).
"""
    start = time.perf_counter()
    msg = client.messages.create(
        model=ANTHROPIC_FALLBACK_MODEL,
        max_tokens=4096,
        messages=[{"role": "user", "content": prompt}],
    )
    latency_ms = (time.perf_counter() - start) * 1000
    text = "".join(block.text for block in msg.content if block.type == "text")
    return text.strip(), latency_ms


def _call_claude_reextract(resume_text: str) -> tuple[str, float]:
    """Re-perform extraction from raw text. Used when repair also fails."""
    client = _claude_client()
    prompt = f"""{_SYSTEM_PROMPT}

The output must conform to this JSON schema:

{json.dumps(_RESUME_JSON_SCHEMA, indent=2)}

Resume text:
---
{resume_text}
---

Return ONLY the JSON object."""
    start = time.perf_counter()
    msg = client.messages.create(
        model=ANTHROPIC_FALLBACK_MODEL,
        max_tokens=4096,
        messages=[{"role": "user", "content": prompt}],
    )
    latency_ms = (time.perf_counter() - start) * 1000
    text = "".join(block.text for block in msg.content if block.type == "text")
    return text.strip(), latency_ms


def _strip_code_fences(text: str) -> str:
    """Models occasionally wrap JSON in ```json ... ``` despite instructions."""
    t = text.strip()
    if t.startswith("```"):
        # remove opening fence (with or without language tag) and closing fence
        first_nl = t.find("\n")
        if first_nl != -1:
            t = t[first_nl + 1 :]
        if t.endswith("```"):
            t = t[: -3]
    return t.strip()


# ============================================================ Orchestrator


def _emit_fallback(reason: str, latency_ms: float, issues: list[dict[str, Any]],
                   stage: str) -> None:
    """
    Dedicated structured event for fallback transitions, clearly flagged so
    the Observability page can filter on `event='fallback_to_claude'`.
    """
    _emit({
        "agent": "resume_miner.hybrid",
        "direction": "event",
        "event": "fallback_to_claude",
        "stage": stage,                        # "repair" | "reextract"
        "fallback_reason": reason,
        "fallback_latency_ms": round(latency_ms, 2),
        "ollama_validation_issues": issues,
    })


@log_agent_activity("resume_miner.hybrid")
def mine_resume_hybrid(resume_text: str) -> MiningResult:
    """
    Hybrid mining entrypoint. Always returns a MiningResult — never raises
    for "model didn't cooperate" cases, only for "no path worked at all".
    """
    if not resume_text or not resume_text.strip():
        raise ValueError("resume_text is empty")

    ollama_raw: str | None = None
    ollama_latency_ms: float = 0.0
    ollama_outcome: ValidationOutcome | None = None
    fallback_reason: str | None = None

    # ---- Stage 1: Ollama primary ----
    try:
        ollama_raw, ollama_latency_ms = _call_ollama(resume_text)
        ollama_raw = _strip_code_fences(ollama_raw)
        ollama_outcome = validate_profile(ollama_raw)
        if ollama_outcome.is_valid:
            return MiningResult(
                profile=ollama_outcome.profile,
                source="ollama",
                ollama_latency_ms=ollama_latency_ms,
                validation_issues=[
                    {"field": i.field, "severity": i.severity.value, "reason": i.reason}
                    for i in ollama_outcome.issues
                ],
            )
        fallback_reason = ollama_outcome.raw_error or "Schema Validation Error"
    except Exception as e:
        # Ollama unreachable, timeout, or non-JSON response.
        fallback_reason = f"{type(e).__name__}: {e}"
        log.warning("Ollama primary call failed: %s", fallback_reason)

    issues_payload: list[dict[str, Any]] = []
    if ollama_outcome and ollama_outcome.issues:
        issues_payload = [
            {"field": i.field, "severity": i.severity.value, "reason": i.reason}
            for i in ollama_outcome.issues
        ]

    # ---- Stage 2: Claude repair (only if we have something to repair) ----
    if ollama_raw is not None and issues_payload:
        try:
            repair_start = time.perf_counter()
            repaired_raw, repair_latency = _call_claude_repair(ollama_raw, issues_payload)
            repaired_raw = _strip_code_fences(repaired_raw)
            repair_outcome = validate_profile(repaired_raw)
            if repair_outcome.is_valid:
                _emit_fallback(fallback_reason, repair_latency, issues_payload, stage="repair")
                return MiningResult(
                    profile=repair_outcome.profile,
                    source="claude_repair",
                    ollama_latency_ms=ollama_latency_ms,
                    fallback_latency_ms=repair_latency,
                    fallback_reason=fallback_reason,
                    validation_issues=issues_payload,
                )
            log.warning("Claude repair still invalid: %s", repair_outcome.raw_error)
        except Exception as e:
            log.warning("Claude repair call failed: %s", e)

    # ---- Stage 3: Claude re-extract from raw text ----
    reextract_raw, reextract_latency = _call_claude_reextract(resume_text)
    reextract_raw = _strip_code_fences(reextract_raw)
    reextract_outcome = validate_profile(reextract_raw)
    if not reextract_outcome.is_valid:
        # Last resort failure: surface every issue we collected.
        all_issues = [
            {"field": i.field, "severity": i.severity.value, "reason": i.reason}
            for i in reextract_outcome.issues
        ]
        raise RuntimeError(
            f"Hybrid mining failed at re-extract stage: {reextract_outcome.raw_error}; "
            f"issues={all_issues}"
        )
    _emit_fallback(
        fallback_reason or "Ollama unavailable",
        reextract_latency,
        issues_payload,
        stage="reextract",
    )
    return MiningResult(
        profile=reextract_outcome.profile,
        source="claude_reextract",
        ollama_latency_ms=ollama_latency_ms,
        fallback_latency_ms=reextract_latency,
        fallback_reason=fallback_reason or "Ollama unavailable",
        validation_issues=issues_payload,
    )
