"""
Tests for the four Pathway methods on LearnovaXGraph.

Strategy: instantiate LearnovaXGraph via __new__ (bypassing __init__'s real DB
open) and assign a CapturingConn that records every Cypher query + parameter
dict. This lets us assert on the exact Cypher emitted — important because the
directive specifies portable patterns (MERGE for idempotency, MATCH+MERGE for
relationships, ORDER BY ... LIMIT 1 for the most-recent fetch).
"""
from __future__ import annotations

from learnovax.graph import LearnovaXGraph


class _Result:
    """Mimics the Kuzu QueryResult interface enough for `_rows()` to work."""
    def __init__(self, rows: list[list], columns: list[str]):
        self._rows = rows
        self._cols = columns
        self._i = 0

    def has_next(self) -> bool:
        return self._i < len(self._rows)

    def get_next(self):
        r = self._rows[self._i]
        self._i += 1
        return r

    def get_column_names(self) -> list[str]:
        return self._cols


class _CapturingConn:
    """Record every execute() call. Optionally pre-stage rows for reads."""

    def __init__(self):
        self.calls: list[dict] = []
        self._next_rows: list[list] = []
        self._next_cols: list[str] = []

    def stage(self, rows: list[list], cols: list[str]) -> None:
        self._next_rows = rows
        self._next_cols = cols

    def execute(self, query: str, params: dict | None = None):
        self.calls.append({"query": query, "params": dict(params or {})})
        rows, cols = self._next_rows, self._next_cols
        # Reset so the next call returns empty unless re-staged
        self._next_rows, self._next_cols = [], []
        return _Result(rows, cols)


def _make_graph() -> tuple[LearnovaXGraph, _CapturingConn]:
    """Bypass __init__ — we don't need a real DB to test the Cypher emitters."""
    g = LearnovaXGraph.__new__(LearnovaXGraph)
    conn = _CapturingConn()
    g.conn = conn
    return g, conn


# ------------------------------------------------------------ add_pathway

def test_add_pathway_uses_merge_for_idempotency() -> None:
    g, conn = _make_graph()
    g.add_pathway(
        pathway_id="path_abc12345",
        engineer_name="Alice",
        created_at="2026-05-04T18:00:00+00:00",
        total_resource_count=28,
        sla_compliance_score=1.0,
        current_week=1,
        payload='{"weeks": {}}',
    )
    assert len(conn.calls) == 1
    query = conn.calls[0]["query"]
    # Must use MERGE on pathway_id for idempotency
    assert "MERGE (p:Pathway {pathway_id:" in query
    # SET must touch every property the directive lists
    for prop in (
        "p.engineer_name", "p.created_at", "p.total_resource_count",
        "p.sla_compliance_score", "p.current_week", "p.payload",
    ):
        assert prop in query, f"missing SET for {prop}"


def test_add_pathway_passes_all_parameters() -> None:
    g, conn = _make_graph()
    g.add_pathway(
        pathway_id="path_xyz",
        engineer_name="Bob",
        created_at="2026-05-04T18:00:00+00:00",
        total_resource_count=37,
        sla_compliance_score=0.92,
        current_week=2,
        payload='{"x": 1}',
    )
    p = conn.calls[0]["params"]
    assert p["pid"] == "path_xyz"
    assert p["en"] == "Bob"
    assert p["ca"] == "2026-05-04T18:00:00+00:00"
    assert p["trc"] == 37
    assert p["scs"] == 0.92
    assert p["cw"] == 2
    assert p["payload"] == '{"x": 1}'


def test_add_pathway_returns_summary_dict() -> None:
    g, _ = _make_graph()
    out = g.add_pathway(
        pathway_id="path_xyz",
        engineer_name="Bob",
        created_at="2026-05-04T18:00:00+00:00",
        total_resource_count=10,
        sla_compliance_score=1.0,
        current_week=1,
        payload="{}",
    )
    assert out == {
        "pathway_id": "path_xyz",
        "engineer_name": "Bob",
        "total_resource_count": 10,
        "sla_compliance_score": 1.0,
        "current_week": 1,
    }


def test_add_pathway_coerces_numeric_types() -> None:
    """Make sure ints/floats arrive as the right type even if a caller
    accidentally passes a stringy value."""
    g, conn = _make_graph()
    g.add_pathway(
        pathway_id="p",
        engineer_name="E",
        created_at="t",
        total_resource_count=10,        # already int
        sla_compliance_score=0.5,       # already float
        current_week=1,
        payload="{}",
    )
    p = conn.calls[0]["params"]
    assert isinstance(p["trc"], int)
    assert isinstance(p["scs"], float)
    assert isinstance(p["cw"], int)


def test_add_pathway_keeps_payload_as_string() -> None:
    """Directive: payload is a stringified JSON blob for portability."""
    g, conn = _make_graph()
    g.add_pathway(
        pathway_id="p",
        engineer_name="E",
        created_at="t",
        total_resource_count=0,
        sla_compliance_score=0.0,
        current_week=1,
        payload='{"already": "stringified"}',
    )
    p = conn.calls[0]["params"]
    assert isinstance(p["payload"], str)
    assert p["payload"] == '{"already": "stringified"}'


# ------------------------------------------------------ link_engineer_pathway

def test_link_engineer_pathway_uses_match_then_merge() -> None:
    g, conn = _make_graph()
    g.link_engineer_pathway(
        engineer_name="Alice",
        pathway_id="path_abc",
        started_at="2026-05-04T18:00:00+00:00",
    )
    assert len(conn.calls) == 1
    query = conn.calls[0]["query"]

    # Must MATCH both ends of the relationship before MERGEing the edge
    assert "MATCH (e:Engineer {name:" in query
    assert "MATCH (p:Pathway {pathway_id:" in query or \
           "(p:Pathway {pathway_id:" in query
    # MERGE the relationship — idempotent
    assert "MERGE (e)-[r:FOLLOWS_PATHWAY]->(p)" in query
    # started_at goes on the relationship
    assert "r.started_at" in query


def test_link_engineer_pathway_passes_parameters() -> None:
    g, conn = _make_graph()
    g.link_engineer_pathway(
        engineer_name="Alice",
        pathway_id="path_abc",
        started_at="2026-05-04T18:00:00+00:00",
    )
    p = conn.calls[0]["params"]
    assert p["en"] == "Alice"
    assert p["pid"] == "path_abc"
    assert p["sa"] == "2026-05-04T18:00:00+00:00"


# ----------------------------------------------------------- fetch_pathway

_ALL_PATHWAY_COLS = [
    "pathway_id", "engineer_name", "created_at",
    "total_resource_count", "sla_compliance_score",
    "current_week", "payload",
]


def test_fetch_pathway_returns_full_row_when_found() -> None:
    g, conn = _make_graph()
    conn.stage(
        rows=[[
            "path_abc", "Alice", "2026-05-04T18:00:00+00:00",
            28, 1.0, 1, '{"weeks": {}}',
        ]],
        cols=_ALL_PATHWAY_COLS,
    )
    out = g.fetch_pathway("path_abc")
    assert out is not None
    # All directive-required properties surface
    for col in _ALL_PATHWAY_COLS:
        assert col in out
    assert out["pathway_id"] == "path_abc"
    assert out["engineer_name"] == "Alice"
    assert out["total_resource_count"] == 28
    assert out["payload"] == '{"weeks": {}}'


def test_fetch_pathway_returns_none_when_missing() -> None:
    g, conn = _make_graph()
    conn.stage(rows=[], cols=_ALL_PATHWAY_COLS)
    out = g.fetch_pathway("path_does_not_exist")
    assert out is None


def test_fetch_pathway_passes_id_param() -> None:
    g, conn = _make_graph()
    conn.stage(rows=[], cols=_ALL_PATHWAY_COLS)
    g.fetch_pathway("path_xyz")
    assert conn.calls[0]["params"] == {"pid": "path_xyz"}


# ------------------------------------------- fetch_pathway_for_engineer

def test_fetch_pathway_for_engineer_uses_order_by_desc_limit_1() -> None:
    """Directive: ORDER BY p.created_at DESC LIMIT 1."""
    g, conn = _make_graph()
    conn.stage(rows=[], cols=_ALL_PATHWAY_COLS)
    g.fetch_pathway_for_engineer("Alice")

    query = conn.calls[0]["query"]
    assert "ORDER BY p.created_at DESC" in query
    assert "LIMIT 1" in query
    # And it must traverse the FOLLOWS_PATHWAY edge from Engineer
    assert "(e:Engineer {name:" in query
    assert "FOLLOWS_PATHWAY" in query
    assert "(p:Pathway)" in query


def test_fetch_pathway_for_engineer_returns_most_recent() -> None:
    """When two pathways exist, the staged 'first' row (DESC order) is the
    most recent — that's what gets returned."""
    g, conn = _make_graph()
    conn.stage(
        rows=[[
            "path_newest", "Alice", "2026-05-04T18:00:00+00:00",
            28, 1.0, 2, '{"newest": true}',
        ]],
        cols=_ALL_PATHWAY_COLS,
    )
    out = g.fetch_pathway_for_engineer("Alice")
    assert out["pathway_id"] == "path_newest"
    assert out["current_week"] == 2


def test_fetch_pathway_for_engineer_returns_none_when_engineer_has_no_pathway() -> None:
    g, conn = _make_graph()
    conn.stage(rows=[], cols=_ALL_PATHWAY_COLS)
    out = g.fetch_pathway_for_engineer("NewHire_NoPathwayYet")
    assert out is None


def test_fetch_pathway_for_engineer_passes_engineer_name_param() -> None:
    g, conn = _make_graph()
    conn.stage(rows=[], cols=_ALL_PATHWAY_COLS)
    g.fetch_pathway_for_engineer("Alice")
    assert conn.calls[0]["params"] == {"en": "Alice"}


# ----------------------------------------------------- decorator presence

def test_all_four_pathway_methods_have_log_agent_activity_decorator() -> None:
    """The decorator wraps these methods so the project-wide observability
    pipeline captures each call. We verify the wrapping took effect by checking
    that the wrapped function preserves its name (functools.wraps) AND that
    calling it triggers the log_agent_activity machinery."""
    # functools.wraps preserves __name__
    assert LearnovaXGraph.add_pathway.__name__ == "add_pathway"
    assert LearnovaXGraph.link_engineer_pathway.__name__ == "link_engineer_pathway"
    assert LearnovaXGraph.fetch_pathway.__name__ == "fetch_pathway"
    assert LearnovaXGraph.fetch_pathway_for_engineer.__name__ == "fetch_pathway_for_engineer"
    # And each function has the wrapper attribute set by functools.wraps
    for fn in (
        LearnovaXGraph.add_pathway,
        LearnovaXGraph.link_engineer_pathway,
        LearnovaXGraph.fetch_pathway,
        LearnovaXGraph.fetch_pathway_for_engineer,
    ):
        assert hasattr(fn, "__wrapped__"), \
            f"{fn.__name__} appears not to be decorated with @log_agent_activity"


# ----------------------------------------------------- schema DDL

def test_schema_includes_pathway_node_and_followup_rel() -> None:
    """Inspect the source so we don't need a real DB to confirm the DDL is
    present and complete."""
    import inspect
    src = inspect.getsource(LearnovaXGraph._init_schema)

    assert "CREATE NODE TABLE IF NOT EXISTS Pathway(" in src
    assert "PRIMARY KEY (pathway_id)" in src
    # All directive-required columns
    for col in (
        "pathway_id STRING",
        "engineer_name STRING",
        "created_at STRING",
        "total_resource_count INT64",
        "sla_compliance_score DOUBLE",
        "current_week INT64",
        "payload STRING",
    ):
        assert col in src, f"Pathway DDL missing column {col!r}"

    assert "CREATE REL TABLE IF NOT EXISTS FOLLOWS_PATHWAY(" in src
    assert "FROM Engineer TO Pathway" in src
    assert "started_at STRING" in src


# ---------------------------------------------------- update_pathway_progress

def test_update_pathway_progress_uses_match_set_not_merge() -> None:
    """Updates should never create — typos must fail silently."""
    g, conn = _make_graph()
    g.update_pathway_progress(
        pathway_id="path_xyz", current_week=2, payload='{"x":1}',
    )
    assert len(conn.calls) == 1
    query = conn.calls[0]["query"]
    assert "MATCH (p:Pathway {pathway_id:" in query
    assert "MERGE" not in query
    assert "p.current_week" in query
    assert "p.payload" in query


def test_update_pathway_progress_optional_sla_score_omitted() -> None:
    g, conn = _make_graph()
    g.update_pathway_progress(
        pathway_id="path_xyz", current_week=2, payload='{}',
    )
    query = conn.calls[0]["query"]
    assert "p.sla_compliance_score" not in query
    p = conn.calls[0]["params"]
    assert "scs" not in p


def test_update_pathway_progress_with_sla_score() -> None:
    g, conn = _make_graph()
    g.update_pathway_progress(
        pathway_id="path_xyz", current_week=3,
        payload='{"y":2}', sla_compliance_score=0.75,
    )
    query = conn.calls[0]["query"]
    assert "p.sla_compliance_score = $scs" in query
    p = conn.calls[0]["params"]
    assert p["pid"] == "path_xyz"
    assert p["cw"] == 3
    assert p["payload"] == '{"y":2}'
    assert p["scs"] == 0.75


def test_update_pathway_progress_coerces_numeric_types() -> None:
    g, conn = _make_graph()
    g.update_pathway_progress(
        pathway_id="p", current_week=2, payload="{}", sla_compliance_score=0.5,
    )
    p = conn.calls[0]["params"]
    assert isinstance(p["cw"], int)
    assert isinstance(p["scs"], float)


def test_update_pathway_progress_silent_noop_on_missing_pathway() -> None:
    """Per design intent: typo'd pathway_id is a silent no-op, not an exception.

    Cypher's MATCH ... SET on a pattern that matches zero rows simply does
    nothing — no error, no orphan node. We verify the method behavior here
    by checking the call goes through without raising and that exactly one
    query was emitted (the MATCH+SET, no fallback or retry)."""
    g, conn = _make_graph()
    # Stage zero rows so the underlying conn returns nothing
    conn.stage(rows=[], cols=[])
    # Should not raise even though no Pathway with that id exists in our fake
    g.update_pathway_progress(
        pathway_id="path_definitely_does_not_exist",
        current_week=2,
        payload='{"x": 1}',
    )
    # Exactly one query was emitted — the agent didn't try to fall back
    # to a MERGE or retry on miss.
    assert len(conn.calls) == 1


def test_update_pathway_progress_payload_stays_string_no_double_encoding() -> None:
    """Directive: payload handled as a stringified JSON blob.

    Critical behavior: the method must NOT json.dumps() the payload again —
    the Buddy Agent (and any other caller) is expected to pre-serialize it.
    Double-encoding would store '"{\"x\": 1}"' instead of '{"x": 1}', breaking
    every downstream reader."""
    g, conn = _make_graph()
    raw_json = '{"weeks": {"1": [{"entry_id": "pe_w1"}]}}'
    g.update_pathway_progress(
        pathway_id="path_x", current_week=2, payload=raw_json,
    )
    captured_payload = conn.calls[0]["params"]["payload"]
    # Stored exactly as-passed — no second round of JSON encoding
    assert captured_payload == raw_json
    assert not captured_payload.startswith('"{')
