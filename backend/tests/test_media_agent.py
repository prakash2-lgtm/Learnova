"""
Tests for the Media Agent (Agent 05).

Mocks LearnovaXGraph and the TTS provider. Validates:
  - state validation (engagement_id required)
  - cache hit when audio file + graph audio_path agree
  - cache bypass when force_resynth=True
  - graph audio_path is updated after synthesis
  - manifest includes duration + api_latency for the Observability page
  - audio output lives under /data/{engagement_id}/audio/
  - filenames are slugified from the script title
"""
from __future__ import annotations

import asyncio
from pathlib import Path
from unittest.mock import patch

import pytest

from learnovax.media_agent import (
    TTS_SCRIPT_DOC_TYPE,
    _slugify,
    run_media_agent,
)
from learnovax.tts import TTSResult


# ---- helpers --------------------------------------------------------------

def _script(doc_id: str, *, title: str = "Briefing", body: str = None,
            audio_path: str | None = None) -> dict:
    """Build a graph-row dict for a TTS Script Document."""
    body = body or f"# {title}\n\nThis is the spoken script body. " * 5
    return {
        "doc_id":       doc_id,
        "type":         TTS_SCRIPT_DOC_TYPE,
        "content":      body,
        "source":       "https://example.com",
        "mermaid_code": "",
        "audio_path":   audio_path,
    }


class _FakeGraph:
    """In-memory stand-in for the FalkorDB wrapper."""
    instances: list["_FakeGraph"] = []

    def __init__(self, engagement_id, *args, **kwargs):
        self.engagement_id = engagement_id
        self.scripts: list[dict] = []   # tests pre-populate this
        self.audio_path_updates: list[tuple[str, str]] = []
        _FakeGraph.instances.append(self)

    def __enter__(self): return self
    def __exit__(self, *exc): return None

    def list_documents_by_type(self, doc_type, limit=200):
        return [dict(s) for s in self.scripts if s["type"] == doc_type]

    def update_document_audio_path(self, doc_id, audio_path):
        self.audio_path_updates.append((doc_id, audio_path))
        # Reflect the update in our state so subsequent reads see it.
        for s in self.scripts:
            if s["doc_id"] == doc_id:
                s["audio_path"] = audio_path


@pytest.fixture
def reset_fake_graph():
    _FakeGraph.instances.clear()
    yield
    _FakeGraph.instances.clear()


class _FakeProvider:
    """Tracks calls; writes a tiny stub mp3."""

    def __init__(self):
        self.calls: list[dict] = []

    def synthesize(self, text, *, voice, out_path):
        self.calls.append({"text_len": len(text), "voice": voice, "path": str(out_path)})
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(b"FAKE_MP3_DATA")
        return TTSResult(
            path=out_path, voice=voice, provider="fake",
            duration_seconds=42.0,
            bytes_written=13,
            api_latency_ms=120.5,
        )


def _seed_graph_and_run(scripts: list[dict], tmp_path: Path,
                        *, force_resynth: bool = False, provider=None):
    """Helper: install scripts on a FakeGraph, run the agent, return state.

    The agent opens the graph twice (once for listing, once for updates).
    A real FalkorDB connection pool would yield equivalent state across
    those calls; we mimic that by sharing one underlying _FakeGraph and
    handing back wrapper objects that point at the same data.
    """
    provider = provider or _FakeProvider()
    shared_state = {"scripts": [dict(s) for s in scripts], "updates": []}

    def _factory(engagement_id, *a, **kw):
        g = _FakeGraph(engagement_id, *a, **kw)
        # Tie this instance to the shared state so writes from one
        # call are visible to the next.
        g.scripts = shared_state["scripts"]
        g.audio_path_updates = shared_state["updates"]
        return g

    with patch("learnovax.media_agent.LearnovaXGraph", side_effect=_factory):
        state = asyncio.run(run_media_agent({
            "engagement_id": "eng-1",
            "base_dir":      str(tmp_path),
            "voice":         "rex",
            "force_resynth": force_resynth,
            "provider":      provider,
        }))
    return state, provider


# ---- slug helper --------------------------------------------------------

def test_slugify_handles_punctuation_and_spaces() -> None:
    assert _slugify("Client Handoff - Executive Brief") == "client-handoff-executive-brief"


def test_slugify_handles_unicode_punctuation() -> None:
    # Em-dash should be treated like other non-alphanumerics
    out = _slugify("SME Overview — Architecture")
    assert "—" not in out
    assert out.startswith("sme-overview")


# ---- state validation -----------------------------------------------------

def test_agent_returns_error_without_engagement_id() -> None:
    state = asyncio.run(run_media_agent({}))
    assert "error" in state
    assert "engagement_id" in state["error"]


# ---- happy path -----------------------------------------------------------

def test_agent_synthesizes_all_scripts_when_none_cached(reset_fake_graph, tmp_path: Path) -> None:
    scripts = [
        _script("doc_a", title="Client Handoff"),
        _script("doc_b", title="SME Overview"),
        _script("doc_c", title="Architect Brief"),
    ]
    state, provider = _seed_graph_and_run(scripts, tmp_path)

    assert "error" not in state
    summary = state["output"]["summary"]
    assert summary["total_scripts"] == 3
    assert summary["synthesized"] == 3
    assert summary["cache_hits"] == 0
    assert summary["failures"] == 0
    # Each script took 42s and 120.5ms in the fake provider.
    assert summary["total_duration_seconds"] == round(42.0 * 3, 2)
    assert summary["total_api_latency_ms"] == round(120.5 * 3, 2)
    # Provider was called once per script
    assert len(provider.calls) == 3


def test_audio_files_land_under_engagement_audio_directory(
    reset_fake_graph, tmp_path: Path,
) -> None:
    scripts = [_script("doc_a", title="Client Handoff Executive Brief")]
    state, _ = _seed_graph_and_run(scripts, tmp_path)

    audio_dir = tmp_path / "eng-1" / "audio"
    assert audio_dir.exists()
    expected = audio_dir / "client-handoff-executive-brief.mp3"
    assert expected.exists()
    assert state["output"]["audio_dir"] == str(audio_dir)
    assert state["output"]["media_manifest"][0]["audio_path"] == str(expected)


def test_graph_audio_path_is_updated_after_synthesis(reset_fake_graph, tmp_path: Path) -> None:
    scripts = [_script("doc_a", title="Brief")]
    _seed_graph_and_run(scripts, tmp_path)

    g = _FakeGraph.instances[0]
    assert len(g.audio_path_updates) == 1
    doc_id, path = g.audio_path_updates[0]
    assert doc_id == "doc_a"
    assert path.endswith("brief.mp3")
    assert "/eng-1/audio/" in path


# ---- cache ----------------------------------------------------------------

def test_agent_skips_synthesis_on_cache_hit(reset_fake_graph, tmp_path: Path) -> None:
    """Pre-create the audio file AND record audio_path on the graph."""
    audio_dir = tmp_path / "eng-1" / "audio"
    audio_dir.mkdir(parents=True)
    cached_file = audio_dir / "brief.mp3"
    cached_file.write_bytes(b"PREVIOUS_RUN_DATA")

    scripts = [_script("doc_a", title="Brief", audio_path=str(cached_file))]
    state, provider = _seed_graph_and_run(scripts, tmp_path)

    summary = state["output"]["summary"]
    assert summary["cache_hits"] == 1
    assert summary["synthesized"] == 0
    # Provider must not have been invoked.
    assert provider.calls == []
    # Cached file is untouched.
    assert cached_file.read_bytes() == b"PREVIOUS_RUN_DATA"

    entry = state["output"]["media_manifest"][0]
    assert entry["cache_hit"] is True
    assert entry["provider"] == "cache"
    assert entry["bytes_written"] == len(b"PREVIOUS_RUN_DATA")


def test_force_resynth_bypasses_cache(reset_fake_graph, tmp_path: Path) -> None:
    audio_dir = tmp_path / "eng-1" / "audio"
    audio_dir.mkdir(parents=True)
    cached_file = audio_dir / "brief.mp3"
    cached_file.write_bytes(b"PREVIOUS_RUN_DATA")

    scripts = [_script("doc_a", title="Brief", audio_path=str(cached_file))]
    state, provider = _seed_graph_and_run(scripts, tmp_path, force_resynth=True)

    summary = state["output"]["summary"]
    assert summary["cache_hits"] == 0
    assert summary["synthesized"] == 1
    # Provider WAS invoked
    assert len(provider.calls) == 1
    # File was overwritten by the fake provider.
    assert cached_file.read_bytes() == b"FAKE_MP3_DATA"


def test_disk_only_partial_state_is_not_a_cache_hit(reset_fake_graph, tmp_path: Path) -> None:
    """If the file exists but the graph doesn't know, we still re-synthesize so
    the graph row gets updated."""
    audio_dir = tmp_path / "eng-1" / "audio"
    audio_dir.mkdir(parents=True)
    (audio_dir / "brief.mp3").write_bytes(b"orphan_file")

    # audio_path on graph is None — partial state
    scripts = [_script("doc_a", title="Brief", audio_path=None)]
    state, provider = _seed_graph_and_run(scripts, tmp_path)

    assert state["output"]["summary"]["cache_hits"] == 0
    assert state["output"]["summary"]["synthesized"] == 1
    assert len(provider.calls) == 1
    # And the graph now has the path recorded
    g = _FakeGraph.instances[0]
    assert len(g.audio_path_updates) == 1


# ---- error handling -------------------------------------------------------

def test_provider_failure_is_recorded_per_script_not_fatal(reset_fake_graph, tmp_path: Path) -> None:
    """One script failing should not abort the whole batch."""

    class _FlakyProvider:
        def __init__(self):
            self.calls = 0

        def synthesize(self, text, *, voice, out_path):
            self.calls += 1
            if self.calls == 1:
                raise RuntimeError("provider explosion")
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_bytes(b"OK")
            return TTSResult(
                path=out_path, voice=voice, provider="fake",
                duration_seconds=10.0, bytes_written=2, api_latency_ms=50.0,
            )

    scripts = [
        _script("doc_a", title="First"),
        _script("doc_b", title="Second"),
    ]
    state, _ = _seed_graph_and_run(scripts, tmp_path, provider=_FlakyProvider())

    summary = state["output"]["summary"]
    assert summary["failures"] == 1
    assert summary["synthesized"] == 1

    manifest = state["output"]["media_manifest"]
    failed = next(m for m in manifest if "error" in m)
    succeeded = next(m for m in manifest if "error" not in m)
    assert "provider explosion" in failed["error"]
    assert succeeded["duration_seconds"] == 10.0


def test_empty_script_content_records_error(reset_fake_graph, tmp_path: Path) -> None:
    scripts = [_script("doc_a", title="Brief", body="   ")]
    state, provider = _seed_graph_and_run(scripts, tmp_path)
    entry = state["output"]["media_manifest"][0]
    assert entry["error"] == "empty_script_content"
    # No synthesis call should have been made.
    assert provider.calls == []


# ---- manifest shape & observability ---------------------------------------

def test_manifest_includes_duration_and_api_latency_per_directive(
    reset_fake_graph, tmp_path: Path,
) -> None:
    scripts = [_script("doc_a", title="Brief")]
    state, _ = _seed_graph_and_run(scripts, tmp_path)
    entry = state["output"]["media_manifest"][0]

    # Architect's directive: Audio Duration + API Latency in the egress.
    assert "duration_seconds" in entry
    assert "api_latency_ms" in entry
    assert entry["duration_seconds"] == 42.0
    assert entry["api_latency_ms"] == 120.5


def test_summary_aggregates_provider_breakdown(reset_fake_graph, tmp_path: Path) -> None:
    """When some scripts hit cache and others synthesize, the summary should
    show the mix so the Observability page can render a stacked bar chart."""
    audio_dir = tmp_path / "eng-1" / "audio"
    audio_dir.mkdir(parents=True)
    cached = audio_dir / "first.mp3"
    cached.write_bytes(b"CACHED")

    scripts = [
        _script("doc_a", title="First", audio_path=str(cached)),
        _script("doc_b", title="Second"),
    ]
    state, _ = _seed_graph_and_run(scripts, tmp_path)
    providers_used = state["output"]["summary"]["providers_used"]
    assert providers_used.get("cache") == 1
    assert providers_used.get("fake") == 1


def test_no_scripts_returns_empty_manifest(reset_fake_graph, tmp_path: Path) -> None:
    state, _ = _seed_graph_and_run([], tmp_path)
    assert "error" not in state
    assert state["output"]["summary"]["total_scripts"] == 0
    assert state["output"]["media_manifest"] == []
