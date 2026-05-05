"""
Tests for the TTS module.
"""
from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from learnovax.tts import (
    XAI_TTS_API_KEY_ENV,
    XAI_TTS_BASE_URL_ENV,
    LocalPlaceholderTTS,
    TTSResult,
    XaiTTSProvider,
    _estimate_duration_seconds,
    get_tts,
    synthesize_briefing,
)


# --- duration estimation ---------------------------------------------------

def test_estimate_duration_zero_for_empty() -> None:
    assert _estimate_duration_seconds("") == 0.0


def test_estimate_duration_scales_with_word_count() -> None:
    short = _estimate_duration_seconds("one two three")        # 3 words -> 1.2s
    long = _estimate_duration_seconds(" ".join(["word"] * 150)) # 150 words -> 60s
    assert short < long
    assert 50 < long < 70  # ~150wpm = 60s


# --- placeholder provider --------------------------------------------------

def test_placeholder_writes_file_and_returns_result(tmp_path: Path) -> None:
    p = LocalPlaceholderTTS()
    out = tmp_path / "brief.mp3"
    result = p.synthesize("Hello world this is a test briefing.", voice="rex", out_path=out)

    assert result.provider == "placeholder"
    assert result.voice == "rex"
    assert result.path.exists()
    # Placeholder swaps the extension, so we shouldn't expect .mp3 at the end.
    assert result.path.suffix == ".txt"
    assert "placeholder" in result.path.name
    assert result.api_latency_ms == 0.0
    assert result.duration_seconds > 0
    assert result.bytes_written > 0


def test_placeholder_includes_voice_in_body(tmp_path: Path) -> None:
    p = LocalPlaceholderTTS()
    result = p.synthesize("hello", voice="rex", out_path=tmp_path / "x.mp3")
    body = result.path.read_text()
    assert "voice=rex" in body
    assert "hello" in body


# --- xAI provider stub -----------------------------------------------------

def _xai_resp(audio_bytes: bytes, duration_header: str | None = None) -> MagicMock:
    r = MagicMock()
    r.content = audio_bytes
    r.headers = {"X-Audio-Duration": duration_header} if duration_header else {}
    r.raise_for_status.return_value = None
    return r


def _xai_client(resp):
    c = MagicMock()
    c.__enter__ = MagicMock(return_value=c)
    c.__exit__ = MagicMock(return_value=None)
    c.post = MagicMock(return_value=resp)
    return c


def test_xai_provider_writes_audio_bytes_and_records_duration(tmp_path: Path) -> None:
    fake_audio = b"\xff\xfb\x90\x44" + b"\x00" * 1024  # MP3-ish header + filler
    out = tmp_path / "out.mp3"
    p = XaiTTSProvider(base_url="https://api.x.ai", api_key="sk-test")

    with patch("httpx.Client", return_value=_xai_client(_xai_resp(fake_audio, "12.5"))):
        result = p.synthesize("hi there", voice="rex", out_path=out)

    assert result.provider == "xai"
    assert result.path.exists()
    assert result.path.read_bytes() == fake_audio
    assert result.duration_seconds == 12.5
    assert result.bytes_written == len(fake_audio)
    assert result.api_latency_ms > 0


def test_xai_provider_falls_back_to_estimate_when_no_duration_header(tmp_path: Path) -> None:
    fake_audio = b"\xff\xfb" + b"\x00" * 256
    p = XaiTTSProvider(base_url="https://api.x.ai", api_key="sk-test")
    text = " ".join(["word"] * 75)  # ~30s estimated

    with patch("httpx.Client", return_value=_xai_client(_xai_resp(fake_audio))):
        result = p.synthesize(text, voice="rex", out_path=tmp_path / "out.mp3")

    # Should have used the estimator (~30s), not 0
    assert 25 < result.duration_seconds < 35


# --- factory ---------------------------------------------------------------

def test_factory_returns_explicit_provider_when_given() -> None:
    custom = LocalPlaceholderTTS()
    assert get_tts(custom) is custom


def test_factory_returns_placeholder_when_env_unset(monkeypatch) -> None:
    monkeypatch.delenv(XAI_TTS_BASE_URL_ENV, raising=False)
    monkeypatch.delenv(XAI_TTS_API_KEY_ENV, raising=False)
    assert isinstance(get_tts(), LocalPlaceholderTTS)


def test_factory_returns_xai_when_env_set(monkeypatch) -> None:
    monkeypatch.setenv(XAI_TTS_BASE_URL_ENV, "https://api.x.ai")
    monkeypatch.setenv(XAI_TTS_API_KEY_ENV, "sk-fake")
    provider = get_tts()
    assert isinstance(provider, XaiTTSProvider)
    assert provider.base_url == "https://api.x.ai"


def test_factory_falls_back_to_placeholder_if_only_one_env_var_set(monkeypatch) -> None:
    monkeypatch.setenv(XAI_TTS_BASE_URL_ENV, "https://api.x.ai")
    monkeypatch.delenv(XAI_TTS_API_KEY_ENV, raising=False)
    assert isinstance(get_tts(), LocalPlaceholderTTS)


# --- backwards-compat shim -------------------------------------------------

def test_synthesize_briefing_returns_path(tmp_path: Path) -> None:
    """Older modules use this shim; it must keep returning a Path."""
    out = tmp_path / "x.mp3"
    p = synthesize_briefing("hello", out, voice="rex", provider=LocalPlaceholderTTS())
    assert isinstance(p, Path)
    assert p.exists()
