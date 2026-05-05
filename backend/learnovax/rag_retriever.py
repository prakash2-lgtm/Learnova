"""
Graph-Augmented Retrieval (G-RAG) for the KB Chat Agent.

Three-stage retrieval:
    1. Entity extraction — find explicit references to doc_ids, task_ids,
       and named standards (AUTOSAR, ISO 26262, ...) in the user query.
    2. Seed retrieval — text search across Documents + Tasks for the
       remaining query terms; direct lookup for any IDs found in stage 1.
    3. Graph expansion — for each seed, pull related artifacts via the
       graph's persona-routing edges (Document↔Document, Document↔Task).

The retriever produces a `RetrievalBundle` with documents, tasks, and a
confidence score in [0,1]. The bundle is what the inference stage
consumes — the agent never reads the graph directly.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Any

from .graph import LearnovaXGraph
from .observability import log_agent_activity

log = logging.getLogger(__name__)


# Standards / acronyms we treat as first-class entity hits. Sourced from the
# COMPLIANCE_PRIORITY table in seeding_plan but flattened here so we can
# match without a vertical context.
KNOWN_STANDARDS: tuple[str, ...] = (
    "AUTOSAR", "ISO 26262", "ASPICE", "MISRA C", "ISO 21434", "UNECE WP.29",
    "AEC-Q100", "SOTIF", "ISO 21448",
    "IEC 62304", "ISO 13485", "ISO 14971", "FDA 21 CFR Part 820",
    "HIPAA", "GDPR", "IEC 60601", "MDR",
    "PCI-DSS", "SOC 2", "ISO 27001", "PSD2", "SOX", "FFIEC", "GLBA",
    "IEC 62443", "OPC-UA", "NIST SP 800-82", "NERC CIP", "IEC 61508",
    "OWASP", "NIST CSF", "CCPA",
)

# Standards that warrant the Claude refinement path (compliance reasoning).
SAFETY_CRITICAL_STANDARDS: tuple[str, ...] = (
    "ISO 26262", "AUTOSAR", "IEC 62304", "ISO 13485", "IEC 62443",
    "PCI-DSS", "FDA 21 CFR Part 820", "HIPAA",
)

DOC_ID_PATTERN = re.compile(r"\bdoc_[a-f0-9]{8,}\b")
TASK_ID_PATTERN = re.compile(r"\btask_[a-f0-9]{8,}\b")


@dataclass
class RetrievedDoc:
    doc_id: str
    type: str
    title: str
    source: str
    content: str
    mermaid_code: str = ""
    score: float = 0.0
    via: str = ""              # provenance: "id_match" | "text_match" | "graph_expand"

    def to_citation(self) -> dict[str, str]:
        return {"id": self.doc_id, "type": self.type, "title": self.title}


@dataclass
class RetrievedTask:
    task_id: str
    issue_type: str
    title: str
    description: str
    status: str
    priority: str
    score: float = 0.0
    via: str = ""

    def to_citation(self) -> dict[str, str]:
        return {
            "id": self.task_id,
            "type": f"Jira {self.issue_type}",
            "title": self.title,
        }


@dataclass
class RetrievalBundle:
    query: str
    documents: list[RetrievedDoc] = field(default_factory=list)
    tasks: list[RetrievedTask] = field(default_factory=list)
    detected_standards: list[str] = field(default_factory=list)
    explicit_ids: list[str] = field(default_factory=list)
    confidence: float = 0.0
    requires_refinement: bool = False

    @property
    def total_hits(self) -> int:
        return len(self.documents) + len(self.tasks)

    def all_citations(self) -> list[dict[str, str]]:
        return [d.to_citation() for d in self.documents] + \
               [t.to_citation() for t in self.tasks]


# ---------------------------------------------------------- entity extraction


def extract_entities(query: str) -> dict[str, list[str]]:
    """Pull explicit references and known standards out of the query."""
    doc_ids = list(set(DOC_ID_PATTERN.findall(query)))
    task_ids = list(set(TASK_ID_PATTERN.findall(query)))
    lower = query.lower()
    standards = [s for s in KNOWN_STANDARDS if s.lower() in lower]
    return {
        "doc_ids":   doc_ids,
        "task_ids":  task_ids,
        "standards": standards,
    }


def _doc_title_from_content(content: str, fallback_type: str) -> str:
    """Pull the H1 from a markdown doc; otherwise use the type."""
    if not content:
        return fallback_type
    for line in content.splitlines():
        s = line.strip()
        if s.startswith("# "):
            return s[2:].strip()[:200]
    return fallback_type


# ---------------------------------------------------------- main retriever


@log_agent_activity("rag.retrieve")
def retrieve(
    query: str,
    *,
    engagement_id: str,
    base_dir: str = "/data",
    max_seed_docs: int = 6,
    max_seed_tasks: int = 4,
    max_expand_per_seed: int = 4,
) -> RetrievalBundle:
    """
    Run the three-stage G-RAG retrieval and return a bundle ready for the
    inference engine.
    """
    bundle = RetrievalBundle(query=query)
    if not query or not query.strip():
        return bundle

    entities = extract_entities(query)
    bundle.explicit_ids = entities["doc_ids"] + entities["task_ids"]
    bundle.detected_standards = entities["standards"]
    bundle.requires_refinement = any(
        s in SAFETY_CRITICAL_STANDARDS for s in entities["standards"]
    )

    docs_by_id: dict[str, RetrievedDoc] = {}
    tasks_by_id: dict[str, RetrievedTask] = {}

    with LearnovaXGraph(engagement_id, base_dir=base_dir) as g:
        # --- Stage 1: explicit ID lookups (highest confidence)
        for did in entities["doc_ids"]:
            d = g.fetch_document(did)
            if d:
                docs_by_id[did] = _to_retrieved_doc(d, score=1.0, via="id_match")
        for tid in entities["task_ids"]:
            t = g.fetch_task(tid)
            if t:
                tasks_by_id[tid] = _to_retrieved_task(t, score=1.0, via="id_match")

        # --- Stage 2: text-search seeds for remaining query terms
        # Strip out the IDs we've already resolved so they don't pollute the
        # text-search query.
        cleaned = DOC_ID_PATTERN.sub(" ", query)
        cleaned = TASK_ID_PATTERN.sub(" ", cleaned).strip()
        if cleaned:
            text_docs = g.search_documents_by_text(cleaned, limit=max_seed_docs)
            for d in text_docs:
                if d["doc_id"] not in docs_by_id:
                    docs_by_id[d["doc_id"]] = _to_retrieved_doc(
                        d, score=_text_score(cleaned, d.get("content", "")), via="text_match"
                    )
            text_tasks = g.search_tasks_by_text(cleaned, limit=max_seed_tasks)
            for t in text_tasks:
                if t["task_id"] not in tasks_by_id:
                    tasks_by_id[t["task_id"]] = _to_retrieved_task(
                        t, score=_text_score(cleaned, t.get("title", "") + " " + t.get("description", "")),
                        via="text_match",
                    )

        # --- Stage 3: graph expansion from each seed.
        #     For tasks: pull related docs (Spec, Compliance, etc.).
        #     For docs:  pull sibling docs + related tasks.
        #     New nodes are scored at 0.5 × seed_score so they can't outrank
        #     direct hits but still show up in the citation list.
        seed_tasks = list(tasks_by_id.values())
        for seed_task in seed_tasks:
            for d in g.expand_neighbors_for_task(seed_task.task_id, limit_per_persona=3):
                if d["doc_id"] not in docs_by_id:
                    docs_by_id[d["doc_id"]] = _to_retrieved_doc(
                        d, score=seed_task.score * float(d.get("combined_score", 0.5)) * 0.5,
                        via="graph_expand",
                    )

        seed_docs = [d for d in docs_by_id.values() if d.via != "graph_expand"]
        for seed_doc in seed_docs[:max_expand_per_seed]:
            neighbors = g.expand_neighbors_for_document(seed_doc.doc_id, limit=4)
            for d in neighbors["documents"]:
                if d["doc_id"] not in docs_by_id:
                    docs_by_id[d["doc_id"]] = _to_retrieved_doc(
                        d, score=seed_doc.score * 0.5, via="graph_expand"
                    )
            for t in neighbors["tasks"]:
                if t["task_id"] not in tasks_by_id:
                    tasks_by_id[t["task_id"]] = _to_retrieved_task(
                        t, score=seed_doc.score * 0.5, via="graph_expand"
                    )

    bundle.documents = sorted(docs_by_id.values(), key=lambda d: d.score, reverse=True)
    bundle.tasks = sorted(tasks_by_id.values(), key=lambda t: t.score, reverse=True)
    bundle.confidence = _compute_confidence(bundle)
    return bundle


def _to_retrieved_doc(row: dict[str, Any], *, score: float, via: str) -> RetrievedDoc:
    return RetrievedDoc(
        doc_id=row["doc_id"],
        type=row.get("type", "Document"),
        title=_doc_title_from_content(row.get("content", ""), row.get("type", "Document")),
        source=row.get("source", ""),
        content=row.get("content", ""),
        mermaid_code=row.get("mermaid_code", "") or "",
        score=float(score),
        via=via,
    )


def _to_retrieved_task(row: dict[str, Any], *, score: float, via: str) -> RetrievedTask:
    return RetrievedTask(
        task_id=row["task_id"],
        issue_type=row.get("issue_type", "Story"),
        title=row.get("title", ""),
        description=row.get("description", ""),
        status=row.get("status", ""),
        priority=row.get("priority", ""),
        score=float(score),
        via=via,
    )


def _text_score(query: str, content: str) -> float:
    """
    Lightweight text-overlap score in [0,1]. Counts how many distinct query
    tokens (≥3 chars) appear in content, normalized by the number of tokens
    in the query. Good enough for seed ranking; the LLM does the real work.
    """
    if not content or not query:
        return 0.0
    tokens = {t.lower() for t in re.findall(r"\w+", query) if len(t) >= 3}
    if not tokens:
        return 0.0
    content_lower = content.lower()
    hits = sum(1 for t in tokens if t in content_lower)
    return min(1.0, hits / len(tokens))


def _compute_confidence(bundle: RetrievalBundle) -> float:
    """
    Confidence is the agent's self-reported certainty about the retrieval.
    Combines three signals, each in [0,1]:
      - coverage    : how many sources surfaced (0 → none; 1 → ≥6)
      - top_score   : best individual hit's score
      - id_anchored : did the user reference a specific doc/task by ID?

    Weighting is intentional: explicit ID hits dominate (the user asked
    about a *specific* artifact), top_score next, raw coverage last.
    """
    coverage = min(1.0, bundle.total_hits / 6.0)
    if bundle.documents or bundle.tasks:
        top = max(
            [d.score for d in bundle.documents] + [t.score for t in bundle.tasks]
        )
    else:
        top = 0.0
    id_anchored = 1.0 if bundle.explicit_ids else 0.0
    return round(0.45 * id_anchored + 0.40 * top + 0.15 * coverage, 3)
