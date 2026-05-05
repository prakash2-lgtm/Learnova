"""
Media Agent (Agent 05) for the LearnovaX LangGraph mesh.

Responsibility: Take all TTS Script Documents the Seeding Agent created for
an engagement, synthesize each one to an MP3 via the configured TTS provider
(xAI when wired up; placeholder otherwise), and update the corresponding
Document node with the resulting `audio_path`.

Pipeline:
    1. Query    — graph.list_documents_by_type('TTS Script') for the engagement.
    2. Cache    — for each script, compute the deterministic output path
                  ({base_dir}/{engagement_id}/audio/{slug}.mp3). If the file
                  already exists AND the graph row already points to it, skip.
    3. Synth    — call get_tts().synthesize(text, voice='rex', out_path=...).
    4. Persist  — graph.update_document_audio_path(doc_id, path).
    5. Egress   — manifest of every script with cache_hit, audio_path,
                  duration_seconds, api_latency_ms; per the directive,
                  Audio Duration and API Latency are surfaced for the
                  Observability page.

The TTS provider is resolved by `tts.get_tts()` — production picks up
XAI_TTS_BASE_URL/XAI_TTS_API_KEY env vars; dev falls back to the
LocalPlaceholderTTS. Tests can inject a fake by passing `provider=`
directly through state, since asyncio.to_thread can't easily monkeypatch
a module-level singleton.
"""
from __future__ import annotations

import asyncio
import logging
import re
import time
from pathlib import Path
from typing import Any, TypedDict

from .graph import LearnovaXGraph
from .observability import log_agent_activity, set_context
from .tts import (
    XAI_TTS_DEFAULT_VOICE,
    LocalPlaceholderTTS,
    TTSProvider,
    TTSResult,
    get_tts,
)

log = logging.getLogger(__name__)

TTS_SCRIPT_DOC_TYPE = "TTS Script"


class MediaAgentState(TypedDict, total=False):
    # ---- inputs ----
    engagement_id: str
    base_dir: str          # defaults to /data
    voice: str             # defaults to 'rex'
    force_resynth: bool    # bypass cache (re-run after script edits)
    provider: TTSProvider  # test-only DI; production code does not pass this

    # ---- outputs ----
    output: dict[str, Any]
    error: str


# --------------------------------------------------------------------- helpers

# Same slug rule as the seeding agent so re-runs converge on the same path.
_SLUG_RE = re.compile(r"[^a-zA-Z0-9]+")
_TITLE_RE = re.compile(r"^#\s+(.+?)\s*$", re.MULTILINE)


def _slugify(text: str, max_len: int = 80) -> str:
    return _SLUG_RE.sub("-", text).strip("-").lower()[:max_len] or "untitled"


def _extract_title(content: str, fallback: str) -> str:
    """TTS scripts are plain text without H1, so fall back to the doc_id."""
    if content:
        for line in content.splitlines():
            s = line.strip()
            if s.startswith("# "):
                return s[2:].strip()[:200]
    return fallback


def _expected_audio_path(audio_dir: Path, title: str) -> Path:
    """Deterministic output path. Stable across re-runs ⇒ cache works."""
    return audio_dir / f"{_slugify(title)}.mp3"


def _cache_hit(expected_path: Path, current_audio_path: str | None) -> bool:
    """
    Cache hit requires BOTH:
      - the expected audio file exists on disk, AND
      - the graph already records that path on the Document.
    Either alone isn't enough: if the file exists but the graph doesn't
    know about it (e.g. a partial earlier run), we still update the graph.
    """
    return (
        expected_path.exists()
        and current_audio_path is not None
        and current_audio_path == str(expected_path)
    )


# --------------------------------------------------------- main agent function

@log_agent_activity("media_agent.run")
async def run_media_agent(state: MediaAgentState) -> MediaAgentState:
    """LangGraph-compatible node. See module docstring for pipeline."""
    engagement_id = state.get("engagement_id")
    if not engagement_id:
        return {**state, "error": "engagement_id is required"}

    set_context(engagement_id=engagement_id)
    base_dir = Path(state.get("base_dir") or "/data")
    audio_dir = base_dir / engagement_id / "audio"
    voice = state.get("voice") or XAI_TTS_DEFAULT_VOICE
    force_resynth = bool(state.get("force_resynth", False))
    provider: TTSProvider = state.get("provider") or get_tts()

    audio_dir.mkdir(parents=True, exist_ok=True)

    # --- 1. Query TTS scripts ---
    try:
        scripts = await asyncio.to_thread(_list_tts_scripts, engagement_id, base_dir)
    except Exception as e:
        log.exception("query failed")
        return {**state, "error": f"query_failed: {e}"}

    # --- 2-4. Synthesize, cache, persist ---
    try:
        results = await asyncio.to_thread(
            _process_scripts, engagement_id, base_dir, scripts,
            audio_dir, voice, force_resynth, provider,
        )
    except Exception as e:
        log.exception("synthesis failed")
        return {**state, "error": f"synthesis_failed: {e}"}

    # --- 5. Egress ---
    cache_hits = sum(1 for r in results if r["cache_hit"])
    synthesized = sum(1 for r in results if not r["cache_hit"] and not r.get("error"))
    failures = sum(1 for r in results if r.get("error"))

    output = {
        "engagement_id": engagement_id,
        "voice":         voice,
        "audio_dir":     str(audio_dir),
        "summary": {
            "total_scripts": len(results),
            "cache_hits":    cache_hits,
            "synthesized":   synthesized,
            "failures":      failures,
            "total_duration_seconds": round(
                sum(r["duration_seconds"] for r in results), 2,
            ),
            "total_api_latency_ms":   round(
                sum(r["api_latency_ms"] for r in results), 2,
            ),
            "providers_used": _count_by(results, "provider"),
        },
        "media_manifest": results,
    }
    return {**state, "output": output}


# ------------------------------------------------------------------- internals


def _list_tts_scripts(engagement_id: str, base_dir: Path) -> list[dict[str, Any]]:
    with LearnovaXGraph(engagement_id, base_dir=base_dir) as g:
        return g.list_documents_by_type(TTS_SCRIPT_DOC_TYPE)


def _process_scripts(
    engagement_id: str,
    base_dir: Path,
    scripts: list[dict[str, Any]],
    audio_dir: Path,
    voice: str,
    force_resynth: bool,
    provider: TTSProvider,
) -> list[dict[str, Any]]:
    """
    Synthesize each script (or skip if cache-hit). Sequential — Phase 1
    requirement plus TTS providers usually rate-limit per-key anyway.
    """
    out: list[dict[str, Any]] = []
    # Open one graph connection for ALL the per-script audio_path updates.
    with LearnovaXGraph(engagement_id, base_dir=base_dir) as g:
        for script in scripts:
            entry = _process_one_script(
                g, script, audio_dir, voice, force_resynth, provider,
            )
            out.append(entry)
    return out


def _process_one_script(
    g: LearnovaXGraph,
    script: dict[str, Any],
    audio_dir: Path,
    voice: str,
    force_resynth: bool,
    provider: TTSProvider,
) -> dict[str, Any]:
    doc_id = script["doc_id"]
    content = script.get("content") or ""
    current_audio = script.get("audio_path") or None
    title = _extract_title(content, fallback=doc_id)
    expected = _expected_audio_path(audio_dir, title)

    base_entry: dict[str, Any] = {
        "doc_id":            doc_id,
        "title":             title,
        "audio_path":        str(expected),
        "cache_hit":         False,
        "provider":          "",
        "duration_seconds":  0.0,
        "api_latency_ms":    0.0,
        "bytes_written":     0,
        "voice":             voice,
    }

    # --- cache check ---
    if not force_resynth and _cache_hit(expected, current_audio):
        # Probe the file size for completeness in the manifest.
        try:
            base_entry["bytes_written"] = expected.stat().st_size
        except OSError:
            pass
        base_entry["cache_hit"] = True
        base_entry["provider"] = "cache"
        return base_entry

    # --- synthesize ---
    if not content.strip():
        base_entry["error"] = "empty_script_content"
        return base_entry

    try:
        result: TTSResult = provider.synthesize(content, voice=voice, out_path=expected)
    except Exception as e:
        log.exception("provider.synthesize failed for %s", doc_id)
        base_entry["error"] = f"{type(e).__name__}: {e}"
        return base_entry

    # --- persist audio_path on the graph ---
    try:
        g.update_document_audio_path(doc_id, str(result.path))
    except Exception as e:
        log.exception("graph update failed for %s", doc_id)
        base_entry["error"] = f"graph_update_failed: {e}"
        # Audio file is on disk; we just couldn't record it. Surface for retry.
        base_entry["audio_path"] = str(result.path)
        base_entry["provider"] = result.provider
        return base_entry

    base_entry.update({
        "audio_path":       str(result.path),
        "provider":         result.provider,
        "duration_seconds": result.duration_seconds,
        "api_latency_ms":   result.api_latency_ms,
        "bytes_written":    result.bytes_written,
        "voice":            result.voice,
    })
    return base_entry


def _count_by(items: list[dict[str, Any]], key: str) -> dict[str, int]:
    out: dict[str, int] = {}
    for it in items:
        v = str(it.get(key, ""))
        if v:
            out[v] = out.get(v, 0) + 1
    return out
