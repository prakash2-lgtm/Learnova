"""
Schema validation for resume-mining output.

The Architect's directive: "checks the Ollama output against our required schema
(name, persona, skills list, and years of experience)". This module owns that
schema and exposes a single `validate_profile()` entry point.

Design choices:
  - Pydantic v2 models give us field-level errors and clear failure messages.
  - We accept `persona` either as one of {"QA", "Developer", "Architect"} OR
    as missing/None — if missing we tag it as a soft validation issue rather
    than a hard failure, because some resumes don't clearly map to a persona
    and we'd rather let the agent's persona_hint win.
  - Skills are validated as a list with required fields per item. Categories
    are checked against the canonical vocabulary from `resume_miner.py` so
    the local model can't pollute the graph with one-off labels.
  - The validator returns a `ValidationOutcome` with `(profile, issues)` so
    the orchestrator can decide: zero issues → accept; any HARD issue →
    fall back to Claude with the issue list as repair context.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field, ValidationError, field_validator

from .resume_miner import SKILL_CATEGORIES

VALID_PERSONAS = ("QA", "Developer", "Architect")


class IssueSeverity(str, Enum):
    HARD = "hard"      # cannot proceed — trigger Claude fallback
    SOFT = "soft"      # acceptable, but worth logging


@dataclass
class ValidationIssue:
    field: str
    severity: IssueSeverity
    reason: str


@dataclass
class ValidationOutcome:
    is_valid: bool                       # True iff zero HARD issues
    profile: dict[str, Any] | None       # normalized profile if parseable
    issues: list[ValidationIssue] = field(default_factory=list)
    raw_error: str | None = None         # short summary for the log

    @property
    def hard_issues(self) -> list[ValidationIssue]:
        return [i for i in self.issues if i.severity == IssueSeverity.HARD]


# --- Pydantic models that mirror the schema the LLM must return ---


class _SkillItem(BaseModel):
    skill: str = Field(min_length=1, max_length=200)
    category: str = Field(min_length=1)
    confidence: float = Field(ge=0.0, le=1.0)
    evidence: str = Field(default="", max_length=240)


class _ProjectItem(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    description: str = Field(default="", max_length=400)
    skills_used: list[str] = Field(default_factory=list)


class _ResumeProfile(BaseModel):
    """The shape the LLM must produce. Persona is optional (see module docstring)."""
    name: str = Field(default="Unknown", max_length=200)
    years_experience: int = Field(ge=0, le=80)
    persona: str | None = None
    skills: list[_SkillItem]
    projects: list[_ProjectItem] = Field(default_factory=list)

    @field_validator("persona")
    @classmethod
    def _persona_in_vocab(cls, v: str | None) -> str | None:
        if v is None or v == "":
            return None
        if v not in VALID_PERSONAS:
            raise ValueError(f"persona must be one of {VALID_PERSONAS} or null, got {v!r}")
        return v


def validate_profile(raw: str | dict[str, Any]) -> ValidationOutcome:
    """
    Validate raw LLM output against the resume profile schema.

    Args:
        raw: Either a JSON string or an already-parsed dict.

    Returns:
        ValidationOutcome. Check `.is_valid` first; if False, `.hard_issues`
        explains why and the caller should fall back to Claude.
    """
    # Step 1: parse JSON if needed.
    if isinstance(raw, str):
        try:
            data = json.loads(raw)
        except json.JSONDecodeError as e:
            return ValidationOutcome(
                is_valid=False,
                profile=None,
                issues=[ValidationIssue(
                    field="<root>",
                    severity=IssueSeverity.HARD,
                    reason=f"JSONDecodeError: {e.msg} at line {e.lineno} col {e.colno}",
                )],
                raw_error="JSON Decode Error",
            )
    elif isinstance(raw, dict):
        data = raw
    else:
        return ValidationOutcome(
            is_valid=False, profile=None,
            issues=[ValidationIssue("<root>", IssueSeverity.HARD,
                                    f"expected str or dict, got {type(raw).__name__}")],
            raw_error="Type Error",
        )

    # Step 2: pydantic validation.
    try:
        model = _ResumeProfile.model_validate(data)
    except ValidationError as e:
        issues = [
            ValidationIssue(
                field=".".join(str(p) for p in err["loc"]),
                severity=IssueSeverity.HARD,
                reason=f"{err['type']}: {err['msg']}",
            )
            for err in e.errors()
        ]
        return ValidationOutcome(
            is_valid=False, profile=None, issues=issues, raw_error="Schema Validation Error"
        )

    # Step 3: soft checks against our category vocabulary. Off-vocab categories
    # are repaired (coerced to "Other") rather than failing — same policy as
    # `resume_miner._normalize` so behavior is consistent across miners.
    profile = model.model_dump()
    soft_issues: list[ValidationIssue] = []
    valid_cats = set(SKILL_CATEGORIES)
    for i, s in enumerate(profile["skills"]):
        if s["category"] not in valid_cats:
            soft_issues.append(ValidationIssue(
                field=f"skills[{i}].category",
                severity=IssueSeverity.SOFT,
                reason=f"off-vocab category {s['category']!r}, coerced to 'Other'",
            ))
            profile["skills"][i]["category"] = "Other"

    if profile["persona"] is None:
        soft_issues.append(ValidationIssue(
            field="persona",
            severity=IssueSeverity.SOFT,
            reason="persona missing; agent's persona_hint will be used",
        ))

    return ValidationOutcome(
        is_valid=True, profile=profile, issues=soft_issues, raw_error=None,
    )
