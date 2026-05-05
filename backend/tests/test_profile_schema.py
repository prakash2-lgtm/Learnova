"""
Tests for profile_schema.validate_profile.

Covers all the failure modes the orchestrator branches on so we don't ship a
validator that silently accepts garbage or rejects valid output.
"""
from __future__ import annotations

import json

from learnovax.profile_schema import (
    IssueSeverity,
    validate_profile,
)


# Minimum valid payload reused across tests.
def _ok_payload(**overrides):
    base = {
        "name": "Jane Doe",
        "years_experience": 5,
        "persona": "Developer",
        "skills": [
            {"skill": "Python", "category": "Programming Language",
             "confidence": 0.9, "evidence": "5 yrs"},
        ],
        "projects": [],
    }
    base.update(overrides)
    return base


def test_valid_payload_passes() -> None:
    out = validate_profile(_ok_payload())
    assert out.is_valid
    assert out.profile is not None
    assert out.hard_issues == []
    assert out.profile["name"] == "Jane Doe"


def test_valid_payload_as_json_string_passes() -> None:
    out = validate_profile(json.dumps(_ok_payload()))
    assert out.is_valid


def test_malformed_json_returns_hard_issue() -> None:
    out = validate_profile("{name: not valid json")
    assert not out.is_valid
    assert out.raw_error == "JSON Decode Error"
    assert len(out.hard_issues) == 1
    assert "JSONDecodeError" in out.hard_issues[0].reason


def test_missing_required_field_returns_hard_issue() -> None:
    payload = _ok_payload()
    del payload["years_experience"]
    out = validate_profile(payload)
    assert not out.is_valid
    fields = {i.field for i in out.hard_issues}
    assert "years_experience" in fields


def test_invalid_persona_returns_hard_issue() -> None:
    out = validate_profile(_ok_payload(persona="CEO"))
    assert not out.is_valid


def test_null_persona_is_soft_issue_only() -> None:
    """Persona is allowed to be null — agent's persona_hint will fill in."""
    out = validate_profile(_ok_payload(persona=None))
    assert out.is_valid
    soft = [i for i in out.issues if i.severity == IssueSeverity.SOFT]
    assert any(i.field == "persona" for i in soft)


def test_confidence_out_of_range_is_hard_issue() -> None:
    out = validate_profile(_ok_payload(skills=[
        {"skill": "X", "category": "Programming Language", "confidence": 1.5},
    ]))
    assert not out.is_valid


def test_off_vocab_category_is_soft_issue_and_coerced() -> None:
    out = validate_profile(_ok_payload(skills=[
        {"skill": "X", "category": "Programming Language", "confidence": 0.5},
        {"skill": "Y", "category": "made-up-bucket", "confidence": 0.5},
    ]))
    # Pydantic accepts the string; our soft check coerces it.
    assert out.is_valid
    soft = [i for i in out.issues if i.severity == IssueSeverity.SOFT]
    assert any("category" in i.field for i in soft)
    coerced = [s for s in out.profile["skills"] if s["skill"] == "Y"][0]
    assert coerced["category"] == "Other"


def test_negative_years_experience_is_hard_issue() -> None:
    out = validate_profile(_ok_payload(years_experience=-3))
    assert not out.is_valid


def test_empty_skill_name_is_hard_issue() -> None:
    out = validate_profile(_ok_payload(skills=[
        {"skill": "", "category": "Programming Language", "confidence": 0.5},
    ]))
    assert not out.is_valid


def test_non_dict_input_returns_hard_issue() -> None:
    out = validate_profile(123)  # type: ignore[arg-type]
    assert not out.is_valid
    assert out.raw_error == "Type Error"
