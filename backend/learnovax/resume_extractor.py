"""
Resume text extraction using pdfminer.six.

Kept as a small, dependency-light module so the LangGraph node can stay focused
on orchestration. Extraction is synchronous (pdfminer is CPU-bound, not IO-bound)
but the agent calls it via `asyncio.to_thread` so the event loop isn't blocked.
"""
from __future__ import annotations

import logging
import re
from io import BytesIO
from pathlib import Path

log = logging.getLogger(__name__)

# Hard cap on resume text we'll feed to the LLM. Resumes longer than this are
# almost always noise (scanned image PDFs that OCR'd badly, or someone pasting
# their entire portfolio). Truncating keeps token spend predictable.
MAX_RESUME_CHARS = 40_000


def extract_text_from_pdf(source: str | Path | bytes) -> str:
    """
    Extract text from a PDF given a filesystem path or raw bytes.

    Returns cleaned text (collapsed whitespace, no zero-width chars).
    Raises ValueError if the PDF yields no extractable text — that usually
    means a scanned/image-only resume that needs OCR upstream.
    """
    # Lazy import — pdfminer is heavy and not needed by every test.
    from pdfminer.high_level import extract_text

    if isinstance(source, (str, Path)):
        raw = extract_text(str(source))
    elif isinstance(source, (bytes, bytearray)):
        raw = extract_text(BytesIO(source))
    else:
        raise TypeError(f"source must be path or bytes, got {type(source).__name__}")

    cleaned = _clean(raw)
    if not cleaned.strip():
        raise ValueError(
            "PDF yielded no extractable text. Likely a scanned/image PDF — "
            "route through OCR (e.g. Tesseract or Azure Document Intelligence) before parsing."
        )

    if len(cleaned) > MAX_RESUME_CHARS:
        log.warning(
            "Resume text truncated from %d to %d chars", len(cleaned), MAX_RESUME_CHARS
        )
        cleaned = cleaned[:MAX_RESUME_CHARS]
    return cleaned


# Characters pdfminer leaves behind that confuse downstream LLMs.
_ZERO_WIDTH = re.compile(r"[\u200b\u200c\u200d\ufeff]")
_MULTI_NL = re.compile(r"\n{3,}")
_TRAILING_WS = re.compile(r"[ \t]+\n")


def _clean(text: str) -> str:
    if not text:
        return ""
    text = _ZERO_WIDTH.sub("", text)
    text = _TRAILING_WS.sub("\n", text)
    text = _MULTI_NL.sub("\n\n", text)
    return text.strip()
