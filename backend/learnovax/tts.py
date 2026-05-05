"""
TTS (Text-to-Speech) for KB video/audio briefings.

⚠️ NOTE: xAI does not currently publish a public TTS API with a 'rex' voice.
The architect's directive is implemented as a swappable Protocol — drop in
ElevenLabs, OpenAI TTS, Azure Speech, Google Cloud TTS, or xAI when ready,
and Agent 05 (Media Agent) keeps working without code changes.

Two providers ship in this module:
  - LocalPlaceholderTTS — dev default; writes a .txt placeholder so the
    pipeline runs end-to-end without network/credentials.
  - XaiTTSProvider     — the production stub. The xAI endpoint is read from
    XAI_TTS_BASE_URL / XAI_TTS_API_KEY env vars; if either is unset, the
    factory falls back to LocalPlaceholderTTS.

The canonical entrypoint is `get_tts().synthesize()` returning a TTSResult.
The older `synthesize_briefing()` helper is kept as a thin compat shim so
modules that pre-date the Media Agent (e.g. seeding_agent.py's inline
call) keep working.
"""
from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

log = logging.getLogger(__name__)

XAI_TTS_BASE_URL_ENV = "XAI_TTS_BASE_URL"
XAI_TTS_API_KEY_ENV = "XAI_TTS_API_KEY"
XAI_TTS_DEFAULT_VOICE = "rex"


@dataclass
class TTSResult:
    """Output of a TTS synthesis call. All providers must return this shape."""
    path: Path
    voice: str
    provider: str            # "xai" | "placeholder" | "elevenlabs" | ...
    duration_seconds: float  # 0.0 if unknown (placeholder); estimated or measured otherwise
    bytes_written: int
    api_latency_ms: float    # time spent in the provider's HTTP call (0 for placeholder)


class TTSProvider(Protocol):
    def synthesize(self, text: str, *, voice: str, out_path: Path) -> TTSResult:
        """Write spoken audio of `text` to `out_path` and return a TTSResult."""
        ...


# Heuristic for estimated duration when the provider doesn't tell us:
# average English speech is ~150 words/minute = 2.5 wps.
_WORDS_PER_SECOND_DEFAULT = 2.5


def _estimate_duration_seconds(text: str) -> float:
    if not text:
        return 0.0
    word_count = len(text.split())
    return round(word_count / _WORDS_PER_SECOND_DEFAULT, 2)


# ---------------------------------------------------------- placeholder

class LocalPlaceholderTTS:
    """Dev-only: writes a text file that stands in for the audio asset."""

    def synthesize(self, text: str, *, voice: str, out_path: Path) -> TTSResult:
        out_path = out_path.with_suffix(".placeholder.txt")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        body = f"[TTS placeholder — voice={voice}]\n\n{text}"
        out_path.write_text(body, encoding="utf-8")
        log.warning(
            "TTS placeholder written to %s. Wire a real provider for prod.",
            out_path,
        )
        return TTSResult(
            path=out_path,
            voice=voice,
            provider="placeholder",
            duration_seconds=_estimate_duration_seconds(text),
            bytes_written=len(body.encode("utf-8")),
            api_latency_ms=0.0,
        )


# ---------------------------------------------------------- xAI provider stub

class XaiTTSProvider:
    """
    Production stub for xAI TTS. Activated when both XAI_TTS_BASE_URL and
    XAI_TTS_API_KEY env vars are set; otherwise the factory falls back to
    LocalPlaceholderTTS. Endpoint and request shape are placeholder until
    xAI publishes a TTS API — once they do, the only diff should be in
    the `synthesize()` body.
    """

    def __init__(self, base_url: str, api_key: str) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key

    def synthesize(self, text: str, *, voice: str, out_path: Path) -> TTSResult:
        import httpx

        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"text": text, "voice": voice, "format": "mp3"}
        headers = {"Authorization": f"Bearer {self.api_key}"}

        start = time.perf_counter()
        with httpx.Client(timeout=120.0) as client:
            resp = client.post(
                f"{self.base_url}/v1/audio/speech",
                json=payload, headers=headers,
            )
            resp.raise_for_status()
            audio_bytes = resp.content
            try:
                duration = float(resp.headers.get("X-Audio-Duration", "0") or 0)
            except ValueError:
                duration = 0.0
        latency_ms = (time.perf_counter() - start) * 1000

        out_path.write_bytes(audio_bytes)
        if duration <= 0:
            duration = _estimate_duration_seconds(text)
        return TTSResult(
            path=out_path,
            voice=voice,
            provider="xai",
            duration_seconds=duration,
            bytes_written=len(audio_bytes),
            api_latency_ms=round(latency_ms, 2),
        )


# ---------------------------------------------------------- factory

def get_tts(provider: TTSProvider | None = None) -> TTSProvider:
    """
    Factory used by the Media Agent. Resolution order:
      1. Explicit override (for tests and DI).
      2. xAI if both env vars are set.
      3. LocalPlaceholderTTS as the dev default.
    """
    if provider is not None:
        return provider
    base_url = os.getenv(XAI_TTS_BASE_URL_ENV)
    api_key = os.getenv(XAI_TTS_API_KEY_ENV)
    if base_url and api_key:
        log.info("Using XaiTTSProvider (base=%s)", base_url)
        return XaiTTSProvider(base_url=base_url, api_key=api_key)
    return LocalPlaceholderTTS()


# ---------------------------------------------------------- compat shim

def synthesize_briefing(
    text: str,
    out_path: Path,
    voice: str = XAI_TTS_DEFAULT_VOICE,
    *,
    provider: TTSProvider | None = None,
) -> Path:
    """
    Backwards-compatible helper used by older modules (seeding_agent.py).
    New code should use the Media Agent or call `get_tts().synthesize()`
    directly to receive the full TTSResult.
    """
    return get_tts(provider).synthesize(text, voice=voice, out_path=out_path).path
