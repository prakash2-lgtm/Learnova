"""
Tests for the Hybrid LLM Mining Strategy orchestrator.

Mocks both Ollama (httpx POST) and the Claude SDK so no network is touched.
Also verifies that fallback events are emitted into agent_activity.log with
the required fields (event=fallback_to_claude, fallback_reason, latency).
"""
from __future__ import annotations

import json
import os
from unittest.mock import MagicMock, patch

import pytest


VALID_PROFILE = {
    "name": "Jane Doe",
    "years_experience": 5,
    "persona": "Developer",
    "skills": [
        {"skill": "Python", "category": "Programming Language",
         "confidence": 0.9, "evidence": "5 yrs"},
        {"skill": "AUTOSAR", "category": "Industrial Standard",
         "confidence": 0.8, "evidence": "ECU work"},
    ],
    "projects": [
        {"name": "ECU Suite", "description": "QA harness", "skills_used": ["Python"]},
    ],
}


# ---------- helpers --------------------------------------------------------

def _make_ollama_response(content: str) -> MagicMock:
    """Mock httpx Response with .json() returning Ollama's chat envelope."""
    resp = MagicMock()
    resp.json.return_value = {"message": {"role": "assistant", "content": content}}
    resp.raise_for_status.return_value = None
    return resp


def _make_claude_message(text: str) -> MagicMock:
    """Mock Anthropic Message — content is a list of content blocks."""
    block = MagicMock()
    block.type = "text"
    block.text = text
    msg = MagicMock()
    msg.content = [block]
    return msg


def _ollama_client_returning(response: MagicMock):
    """Build a context-manager-style httpx.Client mock."""
    client = MagicMock()
    client.__enter__ = MagicMock(return_value=client)
    client.__exit__ = MagicMock(return_value=None)
    client.post = MagicMock(return_value=response)
    return client


def _ollama_client_raising(exc: Exception):
    client = MagicMock()
    client.__enter__ = MagicMock(return_value=client)
    client.__exit__ = MagicMock(return_value=None)
    client.post = MagicMock(side_effect=exc)
    return client


def _claude_client_returning(text: str):
    """Build a mock anthropic.Anthropic client whose messages.create returns `text`."""
    fake_anthropic_client = MagicMock()
    fake_anthropic_client.messages.create = MagicMock(return_value=_make_claude_message(text))
    return fake_anthropic_client


# ---------- happy path ------------------------------------------------------

def test_ollama_valid_json_no_fallback() -> None:
    from learnovax import hybrid_miner

    ollama_resp = _make_ollama_response(json.dumps(VALID_PROFILE))
    with patch("httpx.Client", return_value=_ollama_client_returning(ollama_resp)):
        result = hybrid_miner.mine_resume_hybrid("Jane Doe\nPython for 5 years")

    assert result.source == "ollama"
    assert result.fallback_reason is None
    assert result.profile["name"] == "Jane Doe"
    assert len(result.profile["skills"]) == 2
    # No claude calls happened.


def test_ollama_with_code_fences_is_stripped() -> None:
    """Models occasionally wrap JSON in ```json``` despite the system prompt."""
    from learnovax import hybrid_miner

    fenced = "```json\n" + json.dumps(VALID_PROFILE) + "\n```"
    ollama_resp = _make_ollama_response(fenced)
    with patch("httpx.Client", return_value=_ollama_client_returning(ollama_resp)):
        result = hybrid_miner.mine_resume_hybrid("Jane Doe\nPython.")
    assert result.source == "ollama"


# ---------- fallback: repair ------------------------------------------------

def test_ollama_bad_json_falls_back_to_claude_repair() -> None:
    from learnovax import hybrid_miner

    bad_json = '{"name": "Jane", years_experience: oops}'   # malformed
    ollama_resp = _make_ollama_response(bad_json)
    fake_claude = _claude_client_returning(json.dumps(VALID_PROFILE))

    with (
        patch("httpx.Client", return_value=_ollama_client_returning(ollama_resp)),
        patch("learnovax.hybrid_miner._claude_client", return_value=fake_claude),
    ):
        result = hybrid_miner.mine_resume_hybrid("Jane Doe\nPython.")

    assert result.source == "claude_repair"
    assert result.fallback_reason == "JSON Decode Error"
    assert result.fallback_latency_ms > 0
    # Repair was called exactly once (we don't expect re-extract on success).
    assert fake_claude.messages.create.call_count == 1


def test_ollama_schema_violation_falls_back_to_claude_repair() -> None:
    from learnovax import hybrid_miner

    # Valid JSON, but missing a required field.
    bad = dict(VALID_PROFILE)
    del bad["years_experience"]
    ollama_resp = _make_ollama_response(json.dumps(bad))
    fake_claude = _claude_client_returning(json.dumps(VALID_PROFILE))

    with (
        patch("httpx.Client", return_value=_ollama_client_returning(ollama_resp)),
        patch("learnovax.hybrid_miner._claude_client", return_value=fake_claude),
    ):
        result = hybrid_miner.mine_resume_hybrid("Jane Doe\nPython.")

    assert result.source == "claude_repair"
    assert result.fallback_reason == "Schema Validation Error"
    assert any("years_experience" in i["field"] for i in result.validation_issues)


# ---------- fallback: re-extract --------------------------------------------

def test_repair_failure_then_reextract_succeeds() -> None:
    from learnovax import hybrid_miner

    ollama_resp = _make_ollama_response("garbage{{{")
    # First Claude call (repair) returns more garbage; second call (re-extract) succeeds.
    fake_claude = MagicMock()
    fake_claude.messages.create = MagicMock(side_effect=[
        _make_claude_message("still not json {{"),
        _make_claude_message(json.dumps(VALID_PROFILE)),
    ])

    with (
        patch("httpx.Client", return_value=_ollama_client_returning(ollama_resp)),
        patch("learnovax.hybrid_miner._claude_client", return_value=fake_claude),
    ):
        result = hybrid_miner.mine_resume_hybrid("Jane Doe\nPython.")

    assert result.source == "claude_reextract"
    assert result.fallback_reason == "JSON Decode Error"
    assert fake_claude.messages.create.call_count == 2


def test_ollama_unreachable_skips_repair_goes_to_reextract() -> None:
    """When we have no Ollama output at all, repair has nothing to repair."""
    from learnovax import hybrid_miner
    import httpx

    fake_claude = _claude_client_returning(json.dumps(VALID_PROFILE))

    with (
        patch("httpx.Client",
              return_value=_ollama_client_raising(httpx.ConnectError("connection refused"))),
        patch("learnovax.hybrid_miner._claude_client", return_value=fake_claude),
    ):
        result = hybrid_miner.mine_resume_hybrid("Jane Doe\nPython.")

    assert result.source == "claude_reextract"
    assert "ConnectError" in result.fallback_reason
    # Only one Claude call (re-extract), repair was skipped because no Ollama output.
    assert fake_claude.messages.create.call_count == 1


# ---------- log event verification ------------------------------------------

def test_fallback_event_logged_with_required_fields(tmp_path, monkeypatch) -> None:
    """
    The Architect's directive: agent_activity.log must clearly flag a
    'Fallback to Claude' event with latency and reason.
    """
    import logging as stdlib_logging

    log_file = tmp_path / "agent_activity.log"
    monkeypatch.setenv("LEARNOVAX_LOG_FILE", str(log_file))

    # The 'learnovax.agent_activity' logger is a singleton in stdlib logging —
    # reloading observability.py won't rebuild its handlers because of the
    # `if not _logger.handlers` guard. Clear handlers first.
    cached = stdlib_logging.getLogger("learnovax.agent_activity")
    for h in list(cached.handlers):
        cached.removeHandler(h)
        h.close()

    import importlib

    from learnovax import observability
    importlib.reload(observability)
    from learnovax import hybrid_miner
    importlib.reload(hybrid_miner)

    bad_json = '{"name": "Jane", "broken": '
    ollama_resp = _make_ollama_response(bad_json)
    fake_claude = _claude_client_returning(json.dumps(VALID_PROFILE))

    with (
        patch("httpx.Client", return_value=_ollama_client_returning(ollama_resp)),
        patch("learnovax.hybrid_miner._claude_client", return_value=fake_claude),
    ):
        hybrid_miner.mine_resume_hybrid("Jane Doe\nPython.")

    # Read every JSON line and find the fallback event.
    events = [json.loads(ln) for ln in log_file.read_text().splitlines() if ln.strip()]
    fallbacks = [e for e in events if e.get("event") == "fallback_to_claude"]
    assert len(fallbacks) == 1, f"expected 1 fallback event, got {len(fallbacks)}: {events}"
    fb = fallbacks[0]
    # Required fields per the directive:
    assert fb["fallback_reason"] == "JSON Decode Error"
    assert fb["fallback_latency_ms"] > 0
    assert fb["stage"] == "repair"
    assert fb["agent"] == "resume_miner.hybrid"
