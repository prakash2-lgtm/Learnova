"""
JIT challenge synthesis for the Assessment Agent.

Produces:
  - 10 MCQs (multiple-choice questions, 4 options each)
  - 2  Logic Debugging tasks (small code snippets with intentional flaws)

Difficulty is calibrated by persona via DIFFICULTY_BY_PERSONA. Multi-hop
questions are enforced by labeling specific question slots as multi-hop in
the prompt — at least 3 of the 10 MCQs must reference BOTH a Document and
a Task source.

The same Ollama-primary / Claude-fallback strategy from the resume miner
applies: local Llama 3 first, Claude when the structured output is broken
or Ollama is unreachable.
"""
from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import dataclass
from typing import Any, Literal

import httpx

from .observability import _emit, log_agent_activity

log = logging.getLogger(__name__)

OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.1")
ANTHROPIC_FALLBACK_MODEL = os.getenv("ANTHROPIC_FALLBACK_MODEL", "claude-sonnet-4-6")
ANTHROPIC_API_KEY_ENV = "ANTHROPIC_API_KEY"

# Persona → difficulty label. Architects get the toughest synthesis questions;
# Devs get applied-engineering medium; QA gets compliance-and-edge-case medium;
# the PO/BA/Scrum personas don't typically take engineering assessments, but
# we keep entries so the dispatch never KeyErrors on them.
DIFFICULTY_BY_PERSONA: dict[str, str] = {
    "Architect":    "High",
    "Developer":    "Medium",
    "QA":           "Medium",
    "PO":           "Low",
    "BA":           "Low",
    "Scrum Master": "Low",
}

NUM_MCQS = 10
NUM_DEBUG_TASKS = 2
MIN_MULTI_HOP = 3   # at least N MCQs must cite both a Document and a Task


SynthSource = Literal["ollama", "claude_fallback"]


@dataclass
class QuestionSynthResult:
    """All questions for one Assessment, plus provenance for observability."""
    mcqs: list[dict[str, Any]]
    debug_tasks: list[dict[str, Any]]
    source: SynthSource
    latency_ms: float
    fallback_reason: str | None = None


# =========================================================== context shaping


PER_DOC_CHAR_BUDGET = 1200    # short enough to fit ~5 docs + 5 tasks in one prompt
PER_TASK_CHAR_BUDGET = 500
PER_CODE_CHAR_BUDGET = 1800   # code snippets need more room than prose


def build_context(
    documents: list[dict[str, Any]],
    tasks: list[dict[str, Any]],
) -> str:
    """
    Pack the seed docs/tasks into a single context block for the LLM.

    technical_asset documents are split into their own CODE ARTIFACTS block —
    the directive specifically says debug tasks should be derived from them,
    so we make them visually distinct in the prompt and give them a larger
    char budget to keep code intact.
    """
    parts: list[str] = []

    # Split docs by type so technical_assets get their own block.
    code_docs = [d for d in documents if d.get("type") == "technical_asset"]
    other_docs = [d for d in documents if d.get("type") != "technical_asset"]

    parts.append("=== DOCUMENTS ===")
    for d in other_docs:
        parts.append(
            f"[{d['doc_id']}] type={d.get('type', 'Document')} "
            f"title={d.get('title', '')!r}"
        )
        parts.append((d.get("content") or "")[:PER_DOC_CHAR_BUDGET])
        parts.append("")

    if code_docs:
        parts.append("=== CODE ARTIFACTS (use these for Logic Debugging tasks) ===")
        for d in code_docs:
            filename = d.get("filename") or d.get("title", "")
            parts.append(
                f"[{d['doc_id']}] type=technical_asset "
                f"title={d.get('title', '')!r} filename={filename!r}"
            )
            parts.append((d.get("content") or "")[:PER_CODE_CHAR_BUDGET])
            parts.append("")

    parts.append("=== TASKS (Jira tickets) ===")
    for t in tasks:
        parts.append(
            f"[{t['task_id']}] {t.get('issue_type', 'Story')} "
            f"priority={t.get('priority', '')} "
            f"title={t.get('title', '')!r}"
        )
        parts.append((t.get("description") or "")[:PER_TASK_CHAR_BUDGET])
        parts.append("")
    return "\n".join(parts)


# =========================================================== prompts


_SYSTEM_PROMPT = f"""You are LearnovaX's senior assessment author for engineering ramp-up.

You will be given an engineer's persona, their identified skill gaps, and a set
of source artifacts (Documents and Jira Tasks) they have recently engaged with.
Generate a fresh assessment that probes whether they've internalized the
material.

Hard requirements:
  - Produce EXACTLY {NUM_MCQS} multiple-choice questions and EXACTLY {NUM_DEBUG_TASKS}
    Logic Debugging tasks.
  - At least {MIN_MULTI_HOP} of the MCQs MUST be multi-hop: the correct answer
    requires synthesizing information from BOTH a Document AND a Task. Mark
    these with `"multi_hop": true` and ensure `source_ids` contains at least
    one doc_xxx AND one task_xxx token.
  - Every question MUST list `source_ids` — the doc_xxx and/or task_xxx tokens
    from the context that justify the question and answer. Do not invent IDs.
  - Each MCQ has exactly 4 options labelled "A", "B", "C", "D" and exactly one
    correct answer.
  - Each Logic Debugging task includes a short code snippet with an intentional
    flaw, and the candidate must identify the flaw and propose a fix. Derive
    the snippet from the CODE ARTIFACTS block (technical_asset documents)
    when present — adapt or extend their code rather than inventing a fresh
    snippet, and put the doc_id of the source artifact in `source_ids`.
    Match the language of the source technical_asset.

Difficulty calibration:
  - High     → require synthesis, edge cases, trade-off reasoning.
  - Medium   → require correct application of the source material.
  - Low      → require recall and basic interpretation.

Return ONLY valid JSON matching this exact schema, no prose, no markdown fences:
{{
  "mcqs": [
    {{
      "question": "string",
      "options": {{"A": "string", "B": "string", "C": "string", "D": "string"}},
      "correct": "A"|"B"|"C"|"D",
      "explanation": "string (1-2 sentences citing the sources)",
      "difficulty": "High"|"Medium"|"Low",
      "multi_hop": true|false,
      "source_ids": ["doc_xxx", "task_xxx"]
    }}
  ],
  "debug_tasks": [
    {{
      "title": "string",
      "language": "string (e.g. python, cpp, yaml, groovy)",
      "snippet": "string (the flawed code)",
      "flaw_description": "string (what's wrong)",
      "suggested_fix": "string (a minimal fix)",
      "difficulty": "High"|"Medium"|"Low",
      "source_ids": ["doc_xxx" or "task_xxx"]
    }}
  ]
}}
"""


def _build_user_prompt(
    persona: str,
    difficulty: str,
    skill_gaps: list[dict[str, Any]],
    context: str,
) -> str:
    gaps_text = (
        ", ".join(f"{g['skill']} ({g.get('category', '')})" for g in skill_gaps)
        if skill_gaps else "(no specific gaps identified — focus on the source artifacts)"
    )
    return (
        f"Engineer persona: {persona}\n"
        f"Target difficulty: {difficulty}\n"
        f"Identified skill gaps: {gaps_text}\n\n"
        f"Source artifacts the engineer has engaged with:\n"
        f"---\n{context}\n---\n\n"
        f"Generate the assessment per the schema. Remember: at least "
        f"{MIN_MULTI_HOP} MCQs must be multi-hop with source_ids spanning "
        f"both a doc_xxx AND a task_xxx token."
    )


# =========================================================== LLM clients


def _call_ollama(system: str, user: str, timeout: float = 180.0) -> tuple[str, float]:
    payload = {
        "model": OLLAMA_MODEL,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "stream": False,
        "options": {"temperature": 0.3},
        "format": "json",   # Ollama JSON mode
    }
    start = time.perf_counter()
    with httpx.Client(timeout=timeout) as client:
        resp = client.post(f"{OLLAMA_HOST}/api/chat", json=payload)
        resp.raise_for_status()
        data = resp.json()
    latency_ms = (time.perf_counter() - start) * 1000
    return data.get("message", {}).get("content", "").strip(), latency_ms


def _claude_client():
    try:
        import anthropic
    except ImportError as e:
        raise RuntimeError("anthropic package not installed") from e
    api_key = os.getenv(ANTHROPIC_API_KEY_ENV)
    if not api_key:
        raise RuntimeError(f"Set {ANTHROPIC_API_KEY_ENV} for Claude fallback")
    return anthropic.Anthropic(api_key=api_key)


def _call_claude(system: str, user: str, max_tokens: int = 4096) -> tuple[str, float]:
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


def _emit_fallback(reason: str, latency_ms: float) -> None:
    _emit({
        "agent": "assessment.synth",
        "direction": "event",
        "event": "fallback_to_claude",
        "fallback_reason": reason,
        "fallback_latency_ms": round(latency_ms, 2),
    })


# =========================================================== validation


def _strip_fences(text: str) -> str:
    t = text.strip()
    if t.startswith("```"):
        first_nl = t.find("\n")
        if first_nl != -1:
            t = t[first_nl + 1:]
        if t.endswith("```"):
            t = t[:-3]
    return t.strip()


def _validate_payload(
    raw: str,
    valid_doc_ids: set[str],
    valid_task_ids: set[str],
) -> tuple[dict[str, Any] | None, str | None]:
    """
    Parse + validate. Returns (payload, error_reason). On success the payload
    is normalized: invalid source_ids are filtered out, multi_hop is recomputed
    from source_ids so the model can't lie about it.
    """
    try:
        data = json.loads(_strip_fences(raw))
    except json.JSONDecodeError as e:
        return None, f"JSONDecodeError: {e.msg}"

    mcqs = data.get("mcqs") or []
    debug_tasks = data.get("debug_tasks") or []
    if not isinstance(mcqs, list) or not isinstance(debug_tasks, list):
        return None, "mcqs / debug_tasks must be lists"

    valid_letters = {"A", "B", "C", "D"}
    valid_diff = {"High", "Medium", "Low"}
    valid_ids = valid_doc_ids | valid_task_ids

    cleaned_mcqs: list[dict[str, Any]] = []
    for q in mcqs:
        if not isinstance(q, dict):
            continue
        opts = q.get("options")
        if not isinstance(opts, dict) or set(opts.keys()) != valid_letters:
            continue
        if q.get("correct") not in valid_letters:
            continue
        sids = [s for s in (q.get("source_ids") or []) if s in valid_ids]
        # Recompute multi_hop from authoritative source_ids — don't trust the model.
        is_multi_hop = (
            any(s in valid_doc_ids for s in sids)
            and any(s in valid_task_ids for s in sids)
        )
        cleaned_mcqs.append({
            "question":     str(q.get("question", "")).strip(),
            "options":      {k: str(v) for k, v in opts.items()},
            "correct":      q["correct"],
            "explanation":  str(q.get("explanation", "")).strip(),
            "difficulty":   q.get("difficulty") if q.get("difficulty") in valid_diff else "Medium",
            "multi_hop":    is_multi_hop,
            "source_ids":   sids,
        })

    cleaned_debug: list[dict[str, Any]] = []
    for t in debug_tasks:
        if not isinstance(t, dict):
            continue
        sids = [s for s in (t.get("source_ids") or []) if s in valid_ids]
        cleaned_debug.append({
            "title":            str(t.get("title", "")).strip(),
            "language":         str(t.get("language", "python")).strip().lower(),
            "snippet":          str(t.get("snippet", "")),
            "flaw_description": str(t.get("flaw_description", "")).strip(),
            "suggested_fix":    str(t.get("suggested_fix", "")).strip(),
            "difficulty":       t.get("difficulty") if t.get("difficulty") in valid_diff else "Medium",
            "source_ids":       sids,
        })

    issues: list[str] = []
    if len(cleaned_mcqs) < NUM_MCQS:
        issues.append(f"only {len(cleaned_mcqs)}/{NUM_MCQS} valid MCQs after cleaning")
    if len(cleaned_debug) < NUM_DEBUG_TASKS:
        issues.append(f"only {len(cleaned_debug)}/{NUM_DEBUG_TASKS} valid debug tasks")
    multi_hop_count = sum(1 for q in cleaned_mcqs if q["multi_hop"])
    if multi_hop_count < MIN_MULTI_HOP:
        issues.append(
            f"only {multi_hop_count}/{MIN_MULTI_HOP} multi-hop MCQs "
            f"(need source_ids spanning both a doc and a task)"
        )

    if issues:
        return {"mcqs": cleaned_mcqs, "debug_tasks": cleaned_debug}, "; ".join(issues)
    return {"mcqs": cleaned_mcqs, "debug_tasks": cleaned_debug}, None


# =========================================================== orchestrator


@log_agent_activity("assessment.synth")
def synthesize_questions(
    persona: str,
    skill_gaps: list[dict[str, Any]],
    documents: list[dict[str, Any]],
    tasks: list[dict[str, Any]],
) -> QuestionSynthResult:
    """
    Generate the assessment via Ollama; fall back to Claude on JSON / validation
    failure. Always returns a result — the caller handles a partial set if
    even Claude couldn't satisfy the multi-hop floor.
    """
    if not documents and not tasks:
        raise ValueError("synthesize_questions requires at least one source artifact")

    difficulty = DIFFICULTY_BY_PERSONA.get(persona, "Medium")
    context = build_context(documents, tasks)
    system = _SYSTEM_PROMPT
    user = _build_user_prompt(persona, difficulty, skill_gaps, context)
    valid_doc_ids = {d["doc_id"] for d in documents}
    valid_task_ids = {t["task_id"] for t in tasks}

    fallback_reason: str | None = None
    ollama_latency_ms = 0.0

    # ---- Stage 1: Ollama ----
    try:
        raw, ollama_latency_ms = _call_ollama(system, user)
        payload, err = _validate_payload(raw, valid_doc_ids, valid_task_ids)
        if err is None and payload is not None:
            return QuestionSynthResult(
                mcqs=payload["mcqs"],
                debug_tasks=payload["debug_tasks"],
                source="ollama",
                latency_ms=ollama_latency_ms,
            )
        fallback_reason = err or "Ollama produced unparseable output"
    except Exception as e:
        fallback_reason = f"{type(e).__name__}: {e}"
        log.warning("Ollama assessment synth failed: %s", fallback_reason)

    # ---- Stage 2: Claude fallback ----
    raw, claude_latency = _call_claude(system, user)
    _emit_fallback(fallback_reason or "ollama failure", claude_latency)
    payload, err = _validate_payload(raw, valid_doc_ids, valid_task_ids)
    if payload is None:
        raise RuntimeError(f"Claude fallback also failed validation: {err}")
    if err:
        # Claude got most of it but missed a constraint; surface the partial
        # set with the warning recorded so admins see it during review.
        log.warning("Claude assessment synth had soft issues: %s", err)
    return QuestionSynthResult(
        mcqs=payload["mcqs"],
        debug_tasks=payload["debug_tasks"],
        source="claude_fallback",
        latency_ms=claude_latency,
        fallback_reason=fallback_reason,
    )
