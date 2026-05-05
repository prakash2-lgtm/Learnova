"""
Tests for the deterministic pathway planner.

These tests pin down the per-week rules from the directive — break a rule,
break a test.
"""
from __future__ import annotations

import pytest

from learnovax.pathway_planner import (
    PathwayEntry,
    _split_runbooks_for_vertical,
    build_pathway,
    compute_sla_compliance,
    group_by_week,
)


# ---------- helpers --------------------------------------------------------

def _doc(did, type_, title="Title", content=None, audio_path=None, **kw):
    body = content if content is not None else f"# {title}\n\nbody"
    rec = {"doc_id": did, "type": type_, "content": body, "source": ""}
    if audio_path:
        rec["audio_path"] = audio_path
    rec.update(kw)
    return rec


def _task(tid, *, issue_type="Story", title="Build it",
          priority="Medium", description="body"):
    return {
        "task_id": tid, "issue_type": issue_type, "title": title,
        "description": description, "status": "To Do", "priority": priority,
    }


def _full_engagement(*, with_audio_brief=True, with_assessment_id=True):
    """A reasonably complete engagement seed for the planner."""
    glossary = [_doc("doc_glos1", "Project Glossary", "Project Glossary")]
    compliance = [
        _doc("doc_iso1", "Compliance Guide", "Compliance Guide: ISO 26262"),
        _doc("doc_aut1", "Compliance Guide", "Compliance Guide: AUTOSAR"),
    ]
    runbooks = [
        _doc("doc_rb_aut", "Runbook", "Runbook: AUTOSAR DEM walkthrough",
             content="# Runbook AUTOSAR DEM\n\nautosar specifics"),
        _doc("doc_rb_op",  "Runbook", "Runbook: deploy service",
             content="# Runbook deploy\n\nkubectl etc"),
    ]
    feature_specs = [_doc(f"doc_feat{i}", "Feature Spec", f"Feature {i}")
                     for i in range(7)]
    arch_specs = [_doc("doc_arch1", "Architecture Spec", "ECU subsystem")]
    arch_diagrams = [_doc("doc_dia1", "Architecture Diagram", "ECU topology")]
    technical_assets = [
        _doc("doc_code1", "technical_asset", "ecu_diag.cpp", filename="ecu_diag.cpp"),
        _doc("doc_code2", "technical_asset", "Jenkinsfile",   filename="Jenkinsfile"),
        _doc("doc_code3", "technical_asset", "README",        filename="README.md"),
    ]
    tts_scripts = []
    if with_audio_brief:
        tts_scripts.append(_doc(
            "doc_tts1", "TTS Script",
            content="# Client Handoff - Executive Brief\n\nspoken text",
            audio_path="/data/eng-1/audio/exec-brief.mp3",
        ))
    prds = [_doc("doc_prd1", "PRD", "PRD: capability X")]
    retros = [_doc("doc_retro1", "Sprint Retrospective", "Sprint 1 Retrospective")]

    tasks = [
        _task("task_bug1", issue_type="Bug",   priority="Highest", title="Critical ISO 26262 bug"),
        _task("task_st1",  issue_type="Story", priority="High",    title="Build endpoint"),
        _task("task_st2",  issue_type="Story", priority="Medium",  title="Wire dashboard"),
        _task("task_ep1",  issue_type="Epic",  priority="High",    title="Vertical bring-up"),
        _task("task_st3",  issue_type="Story", priority="Low",     title="Polish"),
        _task("task_ep2",  issue_type="Epic",  priority="Medium",  title="Telemetry rollout"),
    ]
    aid = "assess_w2_first" if with_assessment_id else None

    return dict(
        glossary=glossary, compliance=compliance, runbooks=runbooks,
        feature_specs=feature_specs, architecture_specs=arch_specs,
        architecture_diagrams=arch_diagrams, technical_assets=technical_assets,
        tts_scripts=tts_scripts, prds=prds, retrospectives=retros,
        tasks=tasks, first_assessment_id=aid,
    )


# ---------- Week 1 rules ---------------------------------------------------

def test_week1_includes_project_glossary() -> None:
    entries = build_pathway(**_full_engagement())
    week1_refs = {e.ref_id for e in entries if e.week == 1}
    assert "doc_glos1" in week1_refs


def test_week1_includes_executive_audio_brief_as_listen() -> None:
    entries = build_pathway(**_full_engagement())
    audio_entry = next(
        (e for e in entries if e.ref_id == "doc_tts1"), None,
    )
    assert audio_entry is not None
    assert audio_entry.week == 1
    assert audio_entry.mode == "Listen"


def test_week1_includes_all_compliance_guides() -> None:
    entries = build_pathway(**_full_engagement())
    week1_refs = {e.ref_id for e in entries if e.week == 1}
    assert "doc_iso1" in week1_refs
    assert "doc_aut1" in week1_refs


def test_week1_includes_vertical_keyword_runbook_not_operational() -> None:
    """AUTOSAR runbook should land in Week 1; deploy runbook should not."""
    entries = build_pathway(**_full_engagement())
    week1_refs = {e.ref_id for e in entries if e.week == 1}
    assert "doc_rb_aut" in week1_refs
    assert "doc_rb_op" not in week1_refs


def test_week1_ends_with_buddy_review() -> None:
    entries = build_pathway(**_full_engagement())
    week1 = [e for e in entries if e.week == 1]
    assert week1[-1].kind == "buddy_review"
    assert "Week 1" in week1[-1].title


# ---------- Week 2 rules ---------------------------------------------------

def test_week2_includes_architecture_specs_and_diagrams() -> None:
    entries = build_pathway(**_full_engagement())
    week2_refs = {e.ref_id for e in entries if e.week == 2}
    assert "doc_arch1" in week2_refs
    assert "doc_dia1" in week2_refs


def test_week2_includes_first_mcq_assessment_when_provided() -> None:
    entries = build_pathway(**_full_engagement())
    quiz = next((e for e in entries if e.kind == "assessment"), None)
    assert quiz is not None
    assert quiz.week == 2
    assert quiz.ref_id == "assess_w2_first"
    assert quiz.mode == "Quiz"


def test_week2_skips_assessment_entry_when_none_provided() -> None:
    entries = build_pathway(**_full_engagement(with_assessment_id=False))
    quizzes = [e for e in entries if e.kind == "assessment"]
    assert quizzes == []


def test_week2_ends_with_buddy_review() -> None:
    entries = build_pathway(**_full_engagement())
    week2 = [e for e in entries if e.week == 2]
    assert week2[-1].kind == "buddy_review"


def test_week2_caps_feature_specs_at_5() -> None:
    """Curated subset for Week 2; remaining specs cascade to Week 3."""
    entries = build_pathway(**_full_engagement())
    feat_w2 = [
        e for e in entries
        if e.week == 2 and e.kind == "document" and e.ref_id.startswith("doc_feat")
    ]
    assert len(feat_w2) == 5


# ---------- Week 3 rules ---------------------------------------------------

def test_week3_contains_jira_tasks() -> None:
    entries = build_pathway(**_full_engagement())
    task_entries = [e for e in entries if e.week == 3 and e.kind == "task"]
    assert len(task_entries) >= 5
    for e in task_entries:
        assert e.mode == "Practice"


def test_week3_orders_tasks_bug_first_by_priority() -> None:
    entries = build_pathway(**_full_engagement())
    task_entries = [e for e in entries if e.week == 3 and e.kind == "task"]
    # Highest-priority bug should be first.
    assert task_entries[0].ref_id == "task_bug1"


def test_week3_includes_technical_assets_for_logic_debugging() -> None:
    entries = build_pathway(**_full_engagement())
    week3_refs = {e.ref_id for e in entries if e.week == 3}
    assert "doc_code1" in week3_refs
    assert "doc_code2" in week3_refs
    assert "doc_code3" in week3_refs


def test_week3_includes_remaining_feature_specs() -> None:
    entries = build_pathway(**_full_engagement())
    feat_w3 = [
        e for e in entries
        if e.week == 3 and e.kind == "document" and e.ref_id.startswith("doc_feat")
    ]
    # 7 feature specs, 5 to Week 2 → 2 to Week 3
    assert len(feat_w3) == 2


def test_week3_includes_operational_runbooks() -> None:
    entries = build_pathway(**_full_engagement())
    week3_refs = {e.ref_id for e in entries if e.week == 3}
    assert "doc_rb_op" in week3_refs


def test_week3_ends_with_buddy_review() -> None:
    entries = build_pathway(**_full_engagement())
    week3 = [e for e in entries if e.week == 3]
    assert week3[-1].kind == "buddy_review"


# ---------- Week 4 rules ---------------------------------------------------

def test_week4_includes_prd_and_retrospective() -> None:
    entries = build_pathway(**_full_engagement())
    week4_refs = {e.ref_id for e in entries if e.week == 4}
    assert "doc_prd1" in week4_refs
    assert "doc_retro1" in week4_refs


def test_week4_ends_with_final_buddy_checkpoint() -> None:
    entries = build_pathway(**_full_engagement())
    week4 = [e for e in entries if e.week == 4]
    assert week4[-1].kind == "buddy_review"
    assert week4[-1].week == 4


# ---------- multimodal routing --------------------------------------------

def test_doc_with_audio_path_becomes_listen_task() -> None:
    eng = _full_engagement()
    # Add audio_path to the glossary doc
    eng["glossary"][0]["audio_path"] = "/data/eng-1/audio/glossary.mp3"
    entries = build_pathway(**eng)
    glossary_entry = next(e for e in entries if e.ref_id == "doc_glos1")
    assert glossary_entry.mode == "Listen"


def test_doc_without_audio_path_becomes_read_task() -> None:
    entries = build_pathway(**_full_engagement())
    glossary_entry = next(e for e in entries if e.ref_id == "doc_glos1")
    assert glossary_entry.mode == "Read"


def test_tts_script_always_listen_even_without_audio_path() -> None:
    """TTS scripts are forced to Listen so missing audio_path doesn't demote them."""
    eng = _full_engagement()
    # Strip the audio_path
    eng["tts_scripts"][0].pop("audio_path")
    entries = build_pathway(**eng)
    audio_entry = next((e for e in entries if e.ref_id == "doc_tts1"), None)
    assert audio_entry is not None
    assert audio_entry.mode == "Listen"


# ---------- buddy reviews + SLA -------------------------------------------

def test_pathway_has_exactly_four_buddy_reviews() -> None:
    entries = build_pathway(**_full_engagement())
    buddy = [e for e in entries if e.kind == "buddy_review"]
    assert len(buddy) == 4
    assert {e.week for e in buddy} == {1, 2, 3, 4}


def test_buddy_reviews_are_marked_required() -> None:
    entries = build_pathway(**_full_engagement())
    for e in entries:
        if e.kind == "buddy_review":
            assert e.required is True


def test_compute_sla_compliance_starts_at_one_at_creation() -> None:
    entries = build_pathway(**_full_engagement())
    score = compute_sla_compliance(entries)
    assert score == 1.0


# ---------- runbook split helper ------------------------------------------

def test_runbook_split_routes_autosar_to_compliance() -> None:
    rbs = [
        _doc("doc_rb1", "Runbook", "Runbook: AUTOSAR DEM",
             content="# AUTOSAR\n\nthis is autosar related"),
        _doc("doc_rb2", "Runbook", "Runbook: Deploy",
             content="# Deploy\n\nkubectl"),
    ]
    compl, ops = _split_runbooks_for_vertical(rbs)
    assert "doc_rb1" in [r["doc_id"] for r in compl]
    assert "doc_rb2" in [r["doc_id"] for r in ops]


def test_runbook_split_with_no_compliance_runbooks() -> None:
    rbs = [
        _doc("doc_rb1", "Runbook", "Runbook: Deploy",
             content="# Deploy\n\nplain text"),
    ]
    compl, ops = _split_runbooks_for_vertical(rbs)
    assert compl == []
    assert len(ops) == 1


# ---------- group_by_week --------------------------------------------------

def test_group_by_week_pivots_correctly() -> None:
    entries = build_pathway(**_full_engagement())
    grouped = group_by_week(entries)
    assert set(grouped.keys()) == {1, 2, 3, 4}
    for week, items in grouped.items():
        for item in items:
            assert item["week"] == week


# ---------- entry shape ---------------------------------------------------

def test_entries_serialize_with_required_fields() -> None:
    entries = build_pathway(**_full_engagement())
    keys_required = {"entry_id", "week", "title", "mode", "kind", "ref_id",
                     "rationale", "required"}
    for e in entries:
        assert keys_required.issubset(e.to_json().keys())
