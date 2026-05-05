"""
PII masking using Microsoft Presidio.

Presidio is heavyweight (spaCy + transformers). We import lazily so unit tests
and dev environments without the analyzer model don't pay the cost.
"""
from __future__ import annotations

import logging
from functools import lru_cache
from typing import Any

log = logging.getLogger(__name__)

# Entities that are typically masked from external content before passing to an LLM
# or surfacing in any agent output. Tune to your compliance posture.
DEFAULT_ENTITIES = [
    "PERSON",
    "EMAIL_ADDRESS",
    "PHONE_NUMBER",
    "CREDIT_CARD",
    "IBAN_CODE",
    "US_SSN",
    "US_PASSPORT",
    "IP_ADDRESS",
    "LOCATION",
]


@lru_cache(maxsize=1)
def _engines():
    """Build the analyzer/anonymizer once. Raises ImportError if Presidio is missing."""
    from presidio_analyzer import AnalyzerEngine
    from presidio_anonymizer import AnonymizerEngine
    return AnalyzerEngine(), AnonymizerEngine()


def mask_pii(text: str, language: str = "en", entities: list[str] | None = None) -> str:
    """
    Return `text` with detected PII replaced by tokens like <PERSON>, <EMAIL_ADDRESS>.

    Falls back to returning the original text (with a warning) if Presidio
    isn't installed — the caller's pipeline keeps running, but the failure
    is visible in agent_activity.log.
    """
    if not text:
        return text
    try:
        analyzer, anonymizer = _engines()
    except Exception as e:
        log.warning("Presidio unavailable, skipping PII masking: %s", e)
        return text

    results = analyzer.analyze(
        text=text,
        language=language,
        entities=entities or DEFAULT_ENTITIES,
    )
    if not results:
        return text
    return anonymizer.anonymize(text=text, analyzer_results=results).text


def mask_pii_in_obj(obj: Any) -> Any:
    """Recursively mask PII in any string fields of a dict/list/scalar tree."""
    if isinstance(obj, str):
        return mask_pii(obj)
    if isinstance(obj, dict):
        return {k: mask_pii_in_obj(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [mask_pii_in_obj(v) for v in obj]
    return obj
