"""
Tests for the four KnowledgeGap methods on LearnovaXGraph.

Strategy mirrors test_graph_pathway.py: instantiate LearnovaXGraph via __new__
(bypassing __init__'s real DB open) and assign a CapturingConn that records
every Cypher query + parameter dict. This pins the exact Cypher emitted —
critical because the directive specifies portable patterns (MERGE for
idempotent upserts, MATCH+MERGE for relationships).
"""
from __future__ import annotations

import json
import inspect

import pytest

from learnovax.graph import LearnovaXGraph


class _Result:
    def __init__(self, rows: list[list], cols: list[str]):
        self._rows, self._cols, self._i = rows, cols, 0

    def has_next(self) -> bool:
        return self._i < len(self._rows)

    def get_next(self):
        r = self._rows[self._i]; self._i += 1
        return r

    def get_column_names(self) -> list[str]:
        return self._cols


class _CapturingConn:
    def __init__(self):
        self.calls: list[dict] = []
        self._next_rows: list[list] = []
        self._next_cols: list[str] = []

    def stage(self, rows, cols):
        self._next_rows = rows; self._next_cols = cols

    def execute(self, query: str, params: dict | None = None):
        self.calls.append({"query": query, "params": dict(params or {})})
        rows, cols = self._next_rows, self._next_cols
        self._next_rows, self._next_cols = [], []
        return _Result(rows, cols)


def _make_graph() -> tuple[LearnovaXGraph, _CapturingConn]:
    g = LearnovaXGraph.__new__(LearnovaXGraph)
    conn = _CapturingConn()
    g.conn = conn
    return g, conn


# ============================================================ schema DDL


def test_schema_includes_knowledge_gap_node_table() -> None:
    src = inspect.getsource(LearnovaXGraph._init_schema)
    assert "CREATE NODE TABLE IF NOT EXISTS KnowledgeGap(" in src
    assert "PRIMARY KEY (gap_id)" in src
    # Per directive: 7 properties on the node (plus the PK)
    for col in (
        "gap_id STRING",
        "gap_kind STRING",
        "severity_score INT64",
        "summary STRING",
        "suggested_fix STRING",
        "evidence_event_ids STRING",
        "created_at STRING",
        "status STRING",
    ):
        assert col in src, f"KnowledgeGap DDL missing column {col!r}"


def test_schema_includes_needs_update_doc_rel() -> None:
    src = inspect.getsource(LearnovaXGraph._init_schema)
    assert "CREATE REL TABLE IF NOT EXISTS NEEDS_UPDATE_DOC(" in src
    assert "FROM KnowledgeGap TO Document" in src
    assert "anchor_role STRING" in src


def test_schema_includes_needs_update_role_rel() -> None:
    src = inspect.getsource(LearnovaXGraph._init_schema)
    assert "CREATE REL TABLE IF NOT EXISTS NEEDS_UPDATE_ROLE(" in src
    assert "FROM KnowledgeGap TO Role" in src
    assert "gap_kind STRING" in src


# ============================================================ add_knowledge_gap


def test_add_knowledge_gap_uses_merge_for_idempotency() -> None:
    g, conn = _make_graph()
    g.add_knowledge_gap(
        gap_id="gap_abc12345",
        gap_kind="outdated_doc",
        severity_score=7,
        summary="ISO 26262 doc no longer reflects 2024 amendments",
        suggested_fix="Refresh sections 4.2 and 7",
        evidence_event_ids='["ans_001","ans_002"]',
        created_at="2026-05-04T18:00:00+00:00",
        status="OPEN",
    )
    assert len(conn.calls) == 1
    query = conn.calls[0]["query"]
    assert "MERGE (g:KnowledgeGap {gap_id:" in query
    # SET must touch every property the directive lists
    for prop in (
        "g.gap_kind",
        "g.severity_score",
        "g.summary",
        "g.suggested_fix",
        "g.evidence_event_ids",
        "g.created_at",
        "g.status",
    ):
        assert prop in query, f"missing SET for {prop}"


def test_add_knowledge_gap_passes_all_parameters() -> None:
    g, conn = _make_graph()
    g.add_knowledge_gap(
        gap_id="gap_xyz",
        gap_kind="missing_info",
        severity_score=4,
        summary="Runbook silent on diagnostic event masks",
        suggested_fix="Add a section on DEM event masks",
        evidence_event_ids='["appr_w2_alice"]',
        created_at="2026-05-04T18:00:00+00:00",
        status="OPEN",
    )
    p = conn.calls[0]["params"]
    assert p["gid"] == "gap_xyz"
    assert p["kind"] == "missing_info"
    assert p["sev"] == 4
    assert "diagnostic" in p["summary"]
    assert "DEM event masks" in p["fix"]
    assert p["evidence"] == '["appr_w2_alice"]'
    assert p["status"] == "OPEN"


def test_add_knowledge_gap_returns_summary_dict() -> None:
    g, _ = _make_graph()
    out = g.add_knowledge_gap(
        gap_id="gap_z",
        gap_kind="ambiguous_doc",
        severity_score=5,
        summary="Spec contradicts the architecture diagram on persistence",
        suggested_fix="Reconcile the spec against the diagram",
        evidence_event_ids="[]",
        created_at="2026-05-04T18:00:00+00:00",
    )
    assert out == {
        "gap_id": "gap_z",
        "gap_kind": "ambiguous_doc",
        "severity_score": 5,
        "status": "OPEN",   # default per signature
    }


def test_add_knowledge_gap_rejects_severity_out_of_range() -> None:
    g, _ = _make_graph()
    with pytest.raises(ValueError, match="severity_score must be 1..10"):
        g.add_knowledge_gap(
            gap_id="g", gap_kind="missing_info", severity_score=11,
            summary="x", suggested_fix="y",
            evidence_event_ids="[]", created_at="t",
        )


def test_add_knowledge_gap_coerces_severity_to_int() -> None:
    g, conn = _make_graph()
    g.add_knowledge_gap(
        gap_id="g", gap_kind="missing_info", severity_score=5,
        summary="x", suggested_fix="y",
        evidence_event_ids="[]", created_at="t",
    )
    assert isinstance(conn.calls[0]["params"]["sev"], int)


def test_add_knowledge_gap_evidence_stays_string_no_double_encoding() -> None:
    """Per directive: evidence_event_ids is a stringified JSON array.
    The method must NOT re-encode an already-stringified payload."""
    g, conn = _make_graph()
    raw = '["ans_001","appr_w2_alice"]'
    g.add_knowledge_gap(
        gap_id="g", gap_kind="missing_info", severity_score=5,
        summary="x", suggested_fix="y",
        evidence_event_ids=raw, created_at="t",
    )
    captured = conn.calls[0]["params"]["evidence"]
    assert captured == raw
    assert not captured.startswith('"[')


# ============================================================ link_gap_to_document


def test_link_gap_to_document_uses_match_then_merge() -> None:
    g, conn = _make_graph()
    g.link_gap_to_document(
        gap_id="gap_abc", doc_id="doc_xyz", anchor_role="QA",
    )
    query = conn.calls[0]["query"]
    assert "MATCH (g:KnowledgeGap {gap_id:" in query
    assert "(d:Document {doc_id:" in query
    assert "MERGE (g)-[r:NEEDS_UPDATE_DOC]->(d)" in query
    assert "r.anchor_role" in query


def test_link_gap_to_document_passes_parameters() -> None:
    g, conn = _make_graph()
    g.link_gap_to_document(gap_id="gap_a", doc_id="doc_b", anchor_role="Architect")
    p = conn.calls[0]["params"]
    assert p["gid"] == "gap_a"
    assert p["did"] == "doc_b"
    assert p["ar"] == "Architect"


def test_link_gap_to_document_anchor_role_defaults_to_empty() -> None:
    g, conn = _make_graph()
    g.link_gap_to_document(gap_id="g", doc_id="d")
    assert conn.calls[0]["params"]["ar"] == ""


# ============================================================ link_gap_to_role


def test_link_gap_to_role_uses_match_then_merge() -> None:
    g, conn = _make_graph()
    g.link_gap_to_role(gap_id="gap_a", role_title="Developer", gap_kind="missing_info")
    query = conn.calls[0]["query"]
    assert "MATCH (g:KnowledgeGap {gap_id:" in query
    assert "(r:Role {title:" in query
    assert "MERGE (g)-[rel:NEEDS_UPDATE_ROLE]->(r)" in query
    assert "rel.gap_kind" in query


def test_link_gap_to_role_passes_parameters() -> None:
    g, conn = _make_graph()
    g.link_gap_to_role(gap_id="g1", role_title="QA", gap_kind="ambiguous_doc")
    p = conn.calls[0]["params"]
    assert p["gid"] == "g1"
    assert p["rt"] == "QA"
    assert p["gk"] == "ambiguous_doc"


# ============================================================ directive-named aliases


def test_link_gap_document_alias_delegates_to_canonical() -> None:
    """The directive uses the shorthand `link_gap_document`. Both should work."""
    g, conn = _make_graph()
    g.link_gap_document(gap_id="g", doc_id="d", anchor_role="Architect")
    assert len(conn.calls) == 1
    assert "MERGE (g)-[r:NEEDS_UPDATE_DOC]->(d)" in conn.calls[0]["query"]


def test_link_gap_role_alias_delegates_to_canonical() -> None:
    g, conn = _make_graph()
    g.link_gap_role(gap_id="g", role_title="Developer", gap_kind="missing_info")
    assert len(conn.calls) == 1
    assert "MERGE (g)-[rel:NEEDS_UPDATE_ROLE]->(r)" in conn.calls[0]["query"]


# ============================================================ fetch_knowledge_gap


_ALL_GAP_COLS = [
    "gap_id", "gap_kind", "severity_score", "summary",
    "suggested_fix", "evidence_event_ids", "created_at", "status",
]


def test_fetch_returns_full_row_when_found() -> None:
    g, conn = _make_graph()
    conn.stage(
        rows=[[
            "gap_abc", "outdated_doc", 7,
            "ISO 26262 doc outdated",
            "Refresh sections 4.2 and 7",
            '["ans_001","ans_002"]',
            "2026-05-04T18:00:00+00:00",
            "OPEN",
        ]],
        cols=_ALL_GAP_COLS,
    )
    out = g.fetch_knowledge_gap("gap_abc")
    assert out is not None
    # All directive-required properties surface
    for col in _ALL_GAP_COLS:
        assert col in out
    assert out["severity_score"] == 7
    assert out["evidence_event_ids"] == '["ans_001","ans_002"]'
    # The string is JSON-decodable — round-trip safety
    assert json.loads(out["evidence_event_ids"]) == ["ans_001", "ans_002"]


def test_fetch_returns_none_when_missing() -> None:
    g, conn = _make_graph()
    conn.stage(rows=[], cols=_ALL_GAP_COLS)
    assert g.fetch_knowledge_gap("gap_does_not_exist") is None


def test_fetch_passes_id_param() -> None:
    g, conn = _make_graph()
    conn.stage(rows=[], cols=_ALL_GAP_COLS)
    g.fetch_knowledge_gap("gap_xyz")
    assert conn.calls[0]["params"] == {"gid": "gap_xyz"}


# ============================================================ decorator presence


def test_all_four_methods_have_log_agent_activity_decorator() -> None:
    for fn in (
        LearnovaXGraph.add_knowledge_gap,
        LearnovaXGraph.link_gap_to_document,
        LearnovaXGraph.link_gap_to_role,
        LearnovaXGraph.fetch_knowledge_gap,
    ):
        assert hasattr(fn, "__wrapped__"), \
            f"{fn.__name__} appears not to be decorated with @log_agent_activity"


def test_decorator_labels_are_correctly_named() -> None:
    """Per the project convention each decorator carries the canonical agent name."""
    for fn, expected_label in (
        (LearnovaXGraph.add_knowledge_gap,    "graph.add_knowledge_gap"),
        (LearnovaXGraph.link_gap_to_document, "graph.link_gap_to_document"),
        (LearnovaXGraph.link_gap_to_role,     "graph.link_gap_to_role"),
        (LearnovaXGraph.fetch_knowledge_gap,  "graph.fetch_knowledge_gap"),
    ):
        body = inspect.getsource(fn)
        assert f'"{expected_label}"' in body, \
            f"{fn.__name__} missing or mismatched decorator label: expected {expected_label}"
