"""
LearnovaXGraph — Kuzu-backed graph layer for the LearnovaX platform.

Status note (Apr–May 2026): The upstream Kuzu project was archived by Kùzu Inc
on 2025-10-10 (acquired by Apple per EU filings). The `kuzu` PyPI package still
installs and works for development, but for new production work you should
evaluate a maintained alternative (FalkorDB, the Ladybug or bighorn forks, or
Neo4j embedded). To keep migration cheap, all Kuzu-specific calls live in this
single class — swap the backend by reimplementing the public methods.

Schema
------
Nodes:
    Engineer(name PK, persona, experience, is_locked)
    Role(title PK, vertical)              -- composite identity is (title, vertical),
                                              but we use title as PK for simplicity;
                                              callers should pass unique titles
                                              like "QA-Automotive" if they need
                                              the same title across verticals.
    Document(doc_id PK, type, content, source, mermaid_code)
    Skill(name PK, category)

Relationships:
    HAS_SKILL       (Engineer)->(Skill)   {status, score}
    RELEVANT_TO     (Document)->(Role)    {relevance_score}
    REQUIRES_SKILL  (Role)->(Skill)       {is_mandatory}
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Iterable, Literal

import kuzu

from .observability import log_agent_activity

log = logging.getLogger(__name__)

SkillStatus = Literal["Candidate", "Verified"]


class LearnovaXGraph:
    """Thin, opinionated wrapper around a Kuzu database for one engagement."""

    # ------------------------------------------------------------------ init

    def __init__(self, engagement_id: str, base_dir: str | Path = "/data") -> None:
        """
        Open (or create) a Kuzu database under {base_dir}/{engagement_id}/graph.kuzu.

        Kuzu 0.11+ uses a single-file format; older versions use a directory.
        We let the kuzu library decide — it accepts a path either way.
        """
        if not engagement_id or "/" in engagement_id or ".." in engagement_id:
            raise ValueError(f"Invalid engagement_id: {engagement_id!r}")

        self.engagement_id = engagement_id
        self.db_dir = Path(base_dir) / engagement_id
        self.db_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.db_dir / "graph.kuzu"

        self.db = kuzu.Database(str(self.db_path))
        self.conn = kuzu.Connection(self.db)
        self._init_schema()

    # ----------------------------------------------------------------- schema

    def _init_schema(self) -> None:
        """Create tables if they don't exist. Idempotent."""
        ddl = [
            # --- node tables ---
            """
            CREATE NODE TABLE IF NOT EXISTS Engineer(
                name STRING,
                persona STRING,
                experience INT64,
                is_locked BOOLEAN,
                PRIMARY KEY (name)
            )
            """,
            """
            CREATE NODE TABLE IF NOT EXISTS Role(
                title STRING,
                vertical STRING,
                PRIMARY KEY (title)
            )
            """,
            """
            CREATE NODE TABLE IF NOT EXISTS Document(
                doc_id STRING,
                type STRING,
                content STRING,
                source STRING,
                mermaid_code STRING,
                audio_path STRING,
                PRIMARY KEY (doc_id)
            )
            """,
            """
            CREATE NODE TABLE IF NOT EXISTS Skill(
                name STRING,
                category STRING,
                PRIMARY KEY (name)
            )
            """,
            # --- Task: Jira-shaped tickets (Epics, Stories, Bugs). The full
            # Jira JSON payload is stringified in `payload` for round-tripping;
            # title/issue_type/status/priority are first-class for queries.
            """
            CREATE NODE TABLE IF NOT EXISTS Task(
                task_id STRING,
                issue_type STRING,
                title STRING,
                description STRING,
                status STRING,
                priority STRING,
                payload STRING,
                PRIMARY KEY (task_id)
            )
            """,
            # --- Admin: Human-in-the-loop reviewer for the engagement.
            # Per-engagement isolation is enforced at the graph-name level
            # (one DB per engagement), so within a given graph an Admin
            # node IS the admin for that engagement. notification_prefs is
            # a stringified JSON blob to keep schema flat (Kuzu/FalkorDB
            # don't have a JSON column type).
            """
            CREATE NODE TABLE IF NOT EXISTS Admin(
                username STRING,
                email STRING,
                notification_prefs STRING,
                PRIMARY KEY (username)
            )
            """,
            # --- Assessment: skill assessments awaiting Admin HITL review.
            # status flows DRAFT -> PENDING -> ACTIVE; OVERDUE is a derived
            # state (PENDING + review_deadline in the past). Timestamps
            # are stored as ISO 8601 strings — Kuzu has TIMESTAMP but
            # FalkorDB stores temporal values as strings, so STRING is the
            # portable choice. `payload` carries the assessment's question
            # set as JSON (same pattern as Task.payload). `engineer_name`
            # links back to the Engineer node for whom the assessment was
            # generated; we use a plain property rather than a relationship
            # because Assessment is functionally owned by exactly one
            # Engineer (1:1 ownership) and queries always go via that
            # engineer.
            """
            CREATE NODE TABLE IF NOT EXISTS Assessment(
                assessment_id STRING,
                engineer_name STRING,
                status STRING,
                pending_since STRING,
                review_deadline STRING,
                payload STRING,
                PRIMARY KEY (assessment_id)
            )
            """,
            # --- Pathway: 4-week ramp-up timeline for one Engineer.
            # The full week-by-week manifest lives in `payload` as JSON
            # (entries reference doc_id / task_id / assessment_id and a
            # mode of "Read" or "Listen" for multimodal routing). Top-level
            # properties expose what the Observability page wants without
            # parsing the JSON: total_resource_count, sla_compliance_score,
            # and current_week.
            """
            CREATE NODE TABLE IF NOT EXISTS Pathway(
                pathway_id STRING,
                engineer_name STRING,
                created_at STRING,
                total_resource_count INT64,
                sla_compliance_score DOUBLE,
                current_week INT64,
                payload STRING,
                PRIMARY KEY (pathway_id)
            )
            """,
            # --- KnowledgeGap: a piece of source content the platform has
            # determined needs updating, based on RCA over the agent
            # activity log. The Feedback Agent (Agent 11) creates these;
            # human content stewards work them down via NEEDS_UPDATE
            # relationships. `severity_score` is 1-10 (10 = blocking),
            # `evidence_event_ids` is a JSON list of source event ids,
            # `suggested_fix` is the Claude-generated remediation hint.
            """
            CREATE NODE TABLE IF NOT EXISTS KnowledgeGap(
                gap_id STRING,
                gap_kind STRING,
                severity_score INT64,
                summary STRING,
                suggested_fix STRING,
                evidence_event_ids STRING,
                created_at STRING,
                status STRING,
                PRIMARY KEY (gap_id)
            )
            """,
            # --- rel tables ---
            """
            CREATE REL TABLE IF NOT EXISTS HAS_SKILL(
                FROM Engineer TO Skill,
                status STRING,
                score DOUBLE
            )
            """,
            """
            CREATE REL TABLE IF NOT EXISTS FOLLOWS_PATHWAY(
                FROM Engineer TO Pathway,
                started_at STRING
            )
            """,
            # NEEDS_UPDATE: a KnowledgeGap is anchored to either a Document
            # (specific source content needs revision) or a Role (a whole
            # persona's curriculum has a hole). We use two parallel rel
            # tables since Cypher's typed schemas don't allow union endpoints.
            """
            CREATE REL TABLE IF NOT EXISTS NEEDS_UPDATE_DOC(
                FROM KnowledgeGap TO Document,
                anchor_role STRING
            )
            """,
            """
            CREATE REL TABLE IF NOT EXISTS NEEDS_UPDATE_ROLE(
                FROM KnowledgeGap TO Role,
                gap_kind STRING
            )
            """,
            """
            CREATE REL TABLE IF NOT EXISTS RELEVANT_TO(
                FROM Document TO Role,
                relevance_score DOUBLE
            )
            """,
            """
            CREATE REL TABLE IF NOT EXISTS REQUIRES_SKILL(
                FROM Role TO Skill,
                is_mandatory BOOLEAN
            )
            """,
            # Task -> Role for SDLC artifact persona mapping. Same edge label
            # as Document->Role so a single fetch_relevant_artifacts query
            # could union both, but with a different FROM type so Cypher
            # MATCH stays unambiguous.
            """
            CREATE REL TABLE IF NOT EXISTS TASK_RELEVANT_TO(
                FROM Task TO Role,
                relevance_score DOUBLE
            )
            """,
        ]
        for stmt in ddl:
            self.conn.execute(stmt)

    # --------------------------------------------------------- write helpers

    @log_agent_activity("graph.add_engineer")
    def add_engineer(
        self,
        name: str,
        persona: str,
        experience: int,
        is_locked: bool = False,
    ) -> dict[str, Any]:
        """Upsert an Engineer node. Returns the stored properties."""
        self.conn.execute(
            """
            MERGE (e:Engineer {name: $name})
            SET e.persona = $persona,
                e.experience = $experience,
                e.is_locked = $is_locked
            """,
            {
                "name": name,
                "persona": persona,
                "experience": int(experience),
                "is_locked": bool(is_locked),
            },
        )
        return {
            "name": name,
            "persona": persona,
            "experience": experience,
            "is_locked": is_locked,
        }

    @log_agent_activity("graph.add_role")
    def add_role(self, title: str, vertical: str) -> dict[str, Any]:
        self.conn.execute(
            "MERGE (r:Role {title: $title}) SET r.vertical = $vertical",
            {"title": title, "vertical": vertical},
        )
        return {"title": title, "vertical": vertical}

    @log_agent_activity("graph.add_skill")
    def add_skill(self, name: str, category: str) -> dict[str, Any]:
        self.conn.execute(
            "MERGE (s:Skill {name: $name}) SET s.category = $category",
            {"name": name, "category": category},
        )
        return {"name": name, "category": category}

    @log_agent_activity("graph.add_document")
    def add_document(
        self,
        doc_id: str,
        type: str,
        content: str,
        source: str,
        mermaid_code: str = "",
    ) -> dict[str, Any]:
        self.conn.execute(
            """
            MERGE (d:Document {doc_id: $doc_id})
            SET d.type = $type,
                d.content = $content,
                d.source = $source,
                d.mermaid_code = $mermaid_code
            """,
            {
                "doc_id": doc_id,
                "type": type,
                "content": content,
                "source": source,
                "mermaid_code": mermaid_code,
            },
        )
        return {"doc_id": doc_id, "type": type, "source": source}

    @log_agent_activity("graph.link_engineer_skill")
    def link_engineer_skill(
        self,
        engineer_name: str,
        skill_name: str,
        status: SkillStatus = "Candidate",
        score: float = 0.0,
    ) -> None:
        """All skills found by the Search Agent should default to status='Candidate'."""
        if status not in ("Candidate", "Verified"):
            raise ValueError(f"status must be Candidate|Verified, got {status!r}")
        self.conn.execute(
            """
            MATCH (e:Engineer {name: $en}), (s:Skill {name: $sn})
            MERGE (e)-[r:HAS_SKILL]->(s)
            SET r.status = $status, r.score = $score
            """,
            {"en": engineer_name, "sn": skill_name, "status": status, "score": float(score)},
        )

    @log_agent_activity("graph.link_role_skill")
    def link_role_skill(
        self, role_title: str, skill_name: str, is_mandatory: bool
    ) -> None:
        self.conn.execute(
            """
            MATCH (r:Role {title: $rt}), (s:Skill {name: $sn})
            MERGE (r)-[rel:REQUIRES_SKILL]->(s)
            SET rel.is_mandatory = $im
            """,
            {"rt": role_title, "sn": skill_name, "im": bool(is_mandatory)},
        )

    @log_agent_activity("graph.link_document_role")
    def link_document_role(
        self, doc_id: str, role_title: str, relevance_score: float
    ) -> None:
        self.conn.execute(
            """
            MATCH (d:Document {doc_id: $did}), (r:Role {title: $rt})
            MERGE (d)-[rel:RELEVANT_TO]->(r)
            SET rel.relevance_score = $rs
            """,
            {"did": doc_id, "rt": role_title, "rs": float(relevance_score)},
        )

    @log_agent_activity("graph.add_task")
    def add_task(
        self,
        task_id: str,
        issue_type: str,
        title: str,
        description: str,
        status: str,
        priority: str,
        payload: str = "",
    ) -> dict[str, Any]:
        """
        Upsert a Task node (Jira-shaped ticket).

        `payload` is the full Jira-style JSON serialized as a string, for
        round-tripping into the Jira connector when status flips from
        SIMULATED to LIVE in the connection vault.
        """
        self.conn.execute(
            """
            MERGE (t:Task {task_id: $tid})
            SET t.issue_type = $it,
                t.title = $title,
                t.description = $desc,
                t.status = $status,
                t.priority = $prio,
                t.payload = $payload
            """,
            {
                "tid": task_id,
                "it": issue_type,
                "title": title,
                "desc": description,
                "status": status,
                "prio": priority,
                "payload": payload,
            },
        )
        return {
            "task_id": task_id, "issue_type": issue_type, "title": title,
            "status": status, "priority": priority,
        }

    @log_agent_activity("graph.link_task_role")
    def link_task_role(
        self, task_id: str, role_title: str, relevance_score: float
    ) -> None:
        self.conn.execute(
            """
            MATCH (t:Task {task_id: $tid}), (r:Role {title: $rt})
            MERGE (t)-[rel:TASK_RELEVANT_TO]->(r)
            SET rel.relevance_score = $rs
            """,
            {"tid": task_id, "rt": role_title, "rs": float(relevance_score)},
        )

    # ------------------------------------------------- Admin / HITL helpers

    @log_agent_activity("graph.add_admin")
    def add_admin(
        self,
        username: str,
        email: str,
        notification_prefs: dict[str, Any] | str | None = None,
    ) -> dict[str, Any]:
        """
        Upsert an Admin node. notification_prefs is stored as a JSON string
        (no JSON type in Kuzu/FalkorDB); pass either a dict (we serialize)
        or a pre-serialized string.
        """
        if notification_prefs is None:
            prefs_str = "{}"
        elif isinstance(notification_prefs, str):
            prefs_str = notification_prefs
        else:
            import json
            prefs_str = json.dumps(notification_prefs)

        self.conn.execute(
            """
            MERGE (a:Admin {username: $un})
            SET a.email = $email,
                a.notification_prefs = $prefs
            """,
            {"un": username, "email": email, "prefs": prefs_str},
        )
        return {
            "username": username,
            "email": email,
            "notification_prefs": prefs_str,
        }

    @log_agent_activity("graph.get_admin_for_engagement")
    def get_admin_for_engagement(
        self, engagement_id: str
    ) -> dict[str, Any] | None:
        """
        Return the Admin associated with this engagement.

        Per-engagement isolation is enforced at the graph-name layer (one
        FalkorDB graph per engagement_id), so within a given LearnovaXGraph
        instance there is by convention one Admin node — typically named
        'Buddy_01'. We return the lexicographically-first Admin if multiple
        exist, with a deterministic ORDER BY so callers get a stable answer.

        Returns None if no Admin has been created yet (e.g. the seeding
        agent hasn't run, or it ran without an admin_email_hint).

        The `engagement_id` argument is accepted for callsite clarity but
        not used in the query itself — the connection is already scoped
        to the engagement's graph.
        """
        result = self.conn.execute(
            """
            MATCH (a:Admin)
            RETURN a.username AS username, a.email AS email,
                   a.notification_prefs AS notification_prefs
            ORDER BY a.username
            LIMIT 1
            """,
            {},
        )
        rows = _rows(result)
        return rows[0] if rows else None

    @log_agent_activity("graph.add_assessment")
    def add_assessment(
        self,
        assessment_id: str,
        status: str,
        engineer_name: str = "",
        pending_since: str | None = None,
        review_deadline: str | None = None,
        payload: str = "",
    ) -> dict[str, Any]:
        """
        Upsert an Assessment node. Timestamps are ISO 8601 strings;
        `payload` carries the question set as a JSON string.

        Valid statuses: DRAFT | PENDING | ACTIVE | OVERDUE.
        We don't enforce that here at the schema level (Kuzu/FalkorDB
        don't have CHECK constraints) — callers should validate before
        calling. OVERDUE is also a derived state and is typically set
        by a periodic SLA-tracking job rather than by a state machine.
        """
        valid = {"DRAFT", "PENDING", "ACTIVE", "OVERDUE"}
        if status not in valid:
            raise ValueError(f"status must be one of {sorted(valid)}, got {status!r}")
        self.conn.execute(
            """
            MERGE (a:Assessment {assessment_id: $aid})
            SET a.engineer_name = $en,
                a.status = $status,
                a.pending_since = $ps,
                a.review_deadline = $rd,
                a.payload = $payload
            """,
            {
                "aid": assessment_id,
                "en": engineer_name,
                "status": status,
                "ps": pending_since or "",
                "rd": review_deadline or "",
                "payload": payload,
            },
        )
        return {
            "assessment_id": assessment_id,
            "engineer_name": engineer_name,
            "status": status,
            "pending_since": pending_since,
            "review_deadline": review_deadline,
        }

    @log_agent_activity("graph.update_assessment_status")
    def update_assessment_status(
        self,
        assessment_id: str,
        status: str,
    ) -> None:
        """Transition an Assessment's status. Uses MATCH+SET (not MERGE)
        because we only ever want to update an EXISTING assessment — creating
        a half-formed Assessment from a typo'd id would be a bug, not a
        feature. Silent no-op if the id doesn't exist; callers can verify
        with fetch_assessment first if they need a strong guarantee."""
        valid = {"DRAFT", "PENDING", "ACTIVE", "OVERDUE"}
        if status not in valid:
            raise ValueError(f"status must be one of {sorted(valid)}, got {status!r}")
        self.conn.execute(
            "MATCH (a:Assessment {assessment_id: $aid}) SET a.status = $status",
            {"aid": assessment_id, "status": status},
        )

    @log_agent_activity("graph.fetch_assessment")
    def fetch_assessment(self, assessment_id: str) -> dict[str, Any] | None:
        result = self.conn.execute(
            """
            MATCH (a:Assessment {assessment_id: $aid})
            RETURN a.assessment_id AS assessment_id,
                   a.engineer_name AS engineer_name,
                   a.status AS status,
                   a.pending_since AS pending_since,
                   a.review_deadline AS review_deadline,
                   a.payload AS payload
            """,
            {"aid": assessment_id},
        )
        rows = _rows(result)
        return rows[0] if rows else None

    @log_agent_activity("graph.update_assessment_payload")
    def update_assessment_payload(self, assessment_id: str, payload: str) -> None:
        """Update the question-set payload on an Assessment. Used by the
        Admin Override flow to persist edits to individual questions."""
        self.conn.execute(
            "MATCH (a:Assessment {assessment_id: $aid}) SET a.payload = $payload",
            {"aid": assessment_id, "payload": payload},
        )

    @log_agent_activity("graph.fetch_engineer")
    def fetch_engineer(self, engineer_name: str) -> dict[str, Any] | None:
        result = self.conn.execute(
            """
            MATCH (e:Engineer {name: $name})
            RETURN e.name AS name, e.persona AS persona,
                   e.experience AS experience, e.is_locked AS is_locked
            """,
            {"name": engineer_name},
        )
        rows = _rows(result)
        return rows[0] if rows else None

    # ---------------------------------------------- Pathway helpers

    @log_agent_activity("graph.add_pathway")
    def add_pathway(
        self,
        pathway_id: str,
        engineer_name: str,
        created_at: str,
        total_resource_count: int,
        sla_compliance_score: float,
        current_week: int,
        payload: str,
    ) -> dict[str, Any]:
        """
        Upsert a Pathway node. Idempotent: re-running with the same
        pathway_id replaces the manifest in place. Use a fresh
        pathway_id when you want a *new* pathway (e.g. the engineer's
        persona changed and you regenerate from scratch).
        """
        self.conn.execute(
            """
            MERGE (p:Pathway {pathway_id: $pid})
            SET p.engineer_name = $en,
                p.created_at = $ca,
                p.total_resource_count = $trc,
                p.sla_compliance_score = $scs,
                p.current_week = $cw,
                p.payload = $payload
            """,
            {
                "pid": pathway_id, "en": engineer_name, "ca": created_at,
                "trc": int(total_resource_count),
                "scs": float(sla_compliance_score),
                "cw": int(current_week),
                "payload": payload,
            },
        )
        return {
            "pathway_id": pathway_id,
            "engineer_name": engineer_name,
            "total_resource_count": total_resource_count,
            "sla_compliance_score": sla_compliance_score,
            "current_week": current_week,
        }

    @log_agent_activity("graph.link_engineer_pathway")
    def link_engineer_pathway(
        self, engineer_name: str, pathway_id: str, started_at: str,
    ) -> None:
        """Create the FOLLOWS_PATHWAY edge. Idempotent via MERGE."""
        self.conn.execute(
            """
            MATCH (e:Engineer {name: $en}), (p:Pathway {pathway_id: $pid})
            MERGE (e)-[r:FOLLOWS_PATHWAY]->(p)
            SET r.started_at = $sa
            """,
            {"en": engineer_name, "pid": pathway_id, "sa": started_at},
        )

    @log_agent_activity("graph.update_pathway_progress")
    def update_pathway_progress(
        self,
        pathway_id: str,
        current_week: int,
        payload: str,
        sla_compliance_score: float | None = None,
    ) -> None:
        """
        Update a Pathway's progress fields after a Buddy Review approval.

        Uses MATCH+SET (not MERGE) — we only ever update an existing pathway.
        A typo'd id should fail silently, not create a half-formed Pathway.
        Callers can verify with `fetch_pathway` first if they need a strong
        guarantee. `sla_compliance_score` is optional so the periodic SLA
        checker can update it independently of the buddy approval flow.
        """
        if sla_compliance_score is None:
            self.conn.execute(
                """
                MATCH (p:Pathway {pathway_id: $pid})
                SET p.current_week = $cw,
                    p.payload = $payload
                """,
                {"pid": pathway_id, "cw": int(current_week), "payload": payload},
            )
        else:
            self.conn.execute(
                """
                MATCH (p:Pathway {pathway_id: $pid})
                SET p.current_week = $cw,
                    p.payload = $payload,
                    p.sla_compliance_score = $scs
                """,
                {
                    "pid": pathway_id, "cw": int(current_week),
                    "payload": payload, "scs": float(sla_compliance_score),
                },
            )

    # --------------------------------------------- KnowledgeGap helpers

    @log_agent_activity("graph.add_knowledge_gap")
    def add_knowledge_gap(
        self,
        gap_id: str,
        gap_kind: str,
        severity_score: int,
        summary: str,
        suggested_fix: str,
        evidence_event_ids: str,
        created_at: str,
        status: str = "OPEN",
    ) -> dict[str, Any]:
        """
        Idempotent upsert of a KnowledgeGap node.

        gap_kind values: "outdated_doc" | "missing_info" | "ambiguous_doc"
                         | "missing_doc" | "wrong_persona_routing"
        status values:   "OPEN" | "ACKNOWLEDGED" | "RESOLVED" | "DISMISSED"

        We don't enforce these at the schema level — Kuzu / FalkorDB don't
        support CHECK constraints — so callers must validate before calling.
        """
        if not (1 <= int(severity_score) <= 10):
            raise ValueError(f"severity_score must be 1..10, got {severity_score}")
        self.conn.execute(
            """
            MERGE (g:KnowledgeGap {gap_id: $gid})
            SET g.gap_kind = $kind,
                g.severity_score = $sev,
                g.summary = $summary,
                g.suggested_fix = $fix,
                g.evidence_event_ids = $evidence,
                g.created_at = $ca,
                g.status = $status
            """,
            {
                "gid": gap_id, "kind": gap_kind,
                "sev": int(severity_score),
                "summary": summary, "fix": suggested_fix,
                "evidence": evidence_event_ids,
                "ca": created_at, "status": status,
            },
        )
        return {
            "gap_id": gap_id,
            "gap_kind": gap_kind,
            "severity_score": int(severity_score),
            "status": status,
        }

    @log_agent_activity("graph.link_gap_to_document")
    def link_gap_to_document(
        self, gap_id: str, doc_id: str, anchor_role: str = "",
    ) -> None:
        """Anchor a KnowledgeGap to the Document that needs updating.
        MATCH+MERGE — both endpoints must already exist."""
        self.conn.execute(
            """
            MATCH (g:KnowledgeGap {gap_id: $gid}), (d:Document {doc_id: $did})
            MERGE (g)-[r:NEEDS_UPDATE_DOC]->(d)
            SET r.anchor_role = $ar
            """,
            {"gid": gap_id, "did": doc_id, "ar": anchor_role},
        )

    @log_agent_activity("graph.link_gap_to_role")
    def link_gap_to_role(
        self, gap_id: str, role_title: str, gap_kind: str = "",
    ) -> None:
        """Anchor a KnowledgeGap to a Role (cross-cutting curriculum hole)."""
        self.conn.execute(
            """
            MATCH (g:KnowledgeGap {gap_id: $gid}), (r:Role {title: $rt})
            MERGE (g)-[rel:NEEDS_UPDATE_ROLE]->(r)
            SET rel.gap_kind = $gk
            """,
            {"gid": gap_id, "rt": role_title, "gk": gap_kind},
        )

    @log_agent_activity("graph.fetch_knowledge_gap")
    def fetch_knowledge_gap(self, gap_id: str) -> dict[str, Any] | None:
        result = self.conn.execute(
            """
            MATCH (g:KnowledgeGap {gap_id: $gid})
            RETURN g.gap_id AS gap_id, g.gap_kind AS gap_kind,
                   g.severity_score AS severity_score, g.summary AS summary,
                   g.suggested_fix AS suggested_fix,
                   g.evidence_event_ids AS evidence_event_ids,
                   g.created_at AS created_at, g.status AS status
            """,
            {"gid": gap_id},
        )
        rows = _rows(result)
        return rows[0] if rows else None

    # ---- directive-shorthand aliases ----
    # The directive uses `link_gap_document` / `link_gap_role`; the canonical
    # names with explicit `_to_` are kept above for self-documentation. These
    # aliases let callers write against either name. Aliases delegate rather
    # than duplicate Cypher so a fix in one place flows everywhere.
    def link_gap_document(
        self, gap_id: str, doc_id: str, anchor_role: str = "",
    ) -> None:
        return self.link_gap_to_document(
            gap_id=gap_id, doc_id=doc_id, anchor_role=anchor_role,
        )

    def link_gap_role(
        self, gap_id: str, role_title: str, gap_kind: str = "",
    ) -> None:
        return self.link_gap_to_role(
            gap_id=gap_id, role_title=role_title, gap_kind=gap_kind,
        )

    @log_agent_activity("graph.fetch_pathway")
    def fetch_pathway(self, pathway_id: str) -> dict[str, Any] | None:
        result = self.conn.execute(
            """
            MATCH (p:Pathway {pathway_id: $pid})
            RETURN p.pathway_id AS pathway_id,
                   p.engineer_name AS engineer_name,
                   p.created_at AS created_at,
                   p.total_resource_count AS total_resource_count,
                   p.sla_compliance_score AS sla_compliance_score,
                   p.current_week AS current_week,
                   p.payload AS payload
            """,
            {"pid": pathway_id},
        )
        rows = _rows(result)
        return rows[0] if rows else None

    @log_agent_activity("graph.fetch_pathway_for_engineer")
    def fetch_pathway_for_engineer(
        self, engineer_name: str,
    ) -> dict[str, Any] | None:
        """Return the most recently created Pathway for this engineer, or None."""
        result = self.conn.execute(
            """
            MATCH (e:Engineer {name: $en})-[:FOLLOWS_PATHWAY]->(p:Pathway)
            RETURN p.pathway_id AS pathway_id,
                   p.engineer_name AS engineer_name,
                   p.created_at AS created_at,
                   p.total_resource_count AS total_resource_count,
                   p.sla_compliance_score AS sla_compliance_score,
                   p.current_week AS current_week,
                   p.payload AS payload
            ORDER BY p.created_at DESC
            LIMIT 1
            """,
            {"en": engineer_name},
        )
        rows = _rows(result)
        return rows[0] if rows else None

    # -------------------------------------------------------- read / queries

    @log_agent_activity("graph.fetch_relevant_documents")
    def fetch_relevant_documents(
        self,
        engineer_name: str,
        min_relevance: float = 0.0,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        """
        Return Documents most relevant to the *Role* matching the engineer's persona,
        ranked by relevance_score DESC.

        Modeling decision: Engineer.persona is the link to Role.title (e.g. persona='QA'
        matches Role.title='QA'). If you later add an explicit (Engineer)-[:HAS_ROLE]->(Role)
        edge, swap the MATCH below.
        """
        result = self.conn.execute(
            """
            MATCH (e:Engineer {name: $en})
            MATCH (r:Role) WHERE r.title = e.persona
            MATCH (d:Document)-[rel:RELEVANT_TO]->(r)
            WHERE rel.relevance_score >= $min_rel
            RETURN d.doc_id        AS doc_id,
                   d.type          AS type,
                   d.source        AS source,
                   d.mermaid_code  AS mermaid_code,
                   r.title         AS role_title,
                   r.vertical      AS vertical,
                   rel.relevance_score AS relevance_score
            ORDER BY rel.relevance_score DESC
            LIMIT $lim
            """,
            {"en": engineer_name, "min_rel": float(min_relevance), "lim": int(limit)},
        )
        return _rows(result)

    @log_agent_activity("graph.engineer_skill_gap")
    def engineer_skill_gap(self, engineer_name: str) -> list[dict[str, Any]]:
        """
        For an engineer, list mandatory skills required by their role that they
        do not yet have at status='Verified'. Useful for the ramp-up plan.
        """
        result = self.conn.execute(
            """
            MATCH (e:Engineer {name: $en})
            MATCH (r:Role) WHERE r.title = e.persona
            MATCH (r)-[req:REQUIRES_SKILL]->(s:Skill)
            WHERE req.is_mandatory = true
              AND NOT EXISTS {
                MATCH (e)-[h:HAS_SKILL]->(s)
                WHERE h.status = 'Verified'
              }
            RETURN s.name AS skill, s.category AS category
            ORDER BY s.category, s.name
            """,
            {"en": engineer_name},
        )
        return _rows(result)

    # ------------------------------------------ G-RAG retrieval methods

    @log_agent_activity("graph.search_documents_by_text")
    def search_documents_by_text(
        self, query: str, limit: int = 20
    ) -> list[dict[str, Any]]:
        """
        Naive substring search over Document.content + Document.type. Cheap
        and correct — fine for engagements with ≤thousands of docs. Swap for
        FalkorDB's full-text index (`db.idx.fulltext.queryNodes`) once you
        index Document.content.
        """
        like = f"(?i).*{_escape_regex(query)}.*"
        result = self.conn.execute(
            """
            MATCH (d:Document)
            WHERE d.content =~ $like OR d.type =~ $like
            RETURN d.doc_id AS doc_id, d.type AS type, d.source AS source,
                   d.mermaid_code AS mermaid_code, d.content AS content
            LIMIT $lim
            """,
            {"like": like, "lim": int(limit)},
        )
        return _rows(result)

    @log_agent_activity("graph.search_tasks_by_text")
    def search_tasks_by_text(
        self, query: str, limit: int = 20
    ) -> list[dict[str, Any]]:
        like = f"(?i).*{_escape_regex(query)}.*"
        result = self.conn.execute(
            """
            MATCH (t:Task)
            WHERE t.title =~ $like OR t.description =~ $like
            RETURN t.task_id AS task_id, t.issue_type AS issue_type,
                   t.title AS title, t.description AS description,
                   t.status AS status, t.priority AS priority
            LIMIT $lim
            """,
            {"like": like, "lim": int(limit)},
        )
        return _rows(result)

    @log_agent_activity("graph.fetch_document")
    def fetch_document(self, doc_id: str) -> dict[str, Any] | None:
        result = self.conn.execute(
            """
            MATCH (d:Document {doc_id: $did})
            RETURN d.doc_id AS doc_id, d.type AS type, d.content AS content,
                   d.source AS source, d.mermaid_code AS mermaid_code
            """,
            {"did": doc_id},
        )
        rows = _rows(result)
        return rows[0] if rows else None

    @log_agent_activity("graph.list_documents_by_type")
    def list_documents_by_type(
        self, doc_type: str, limit: int = 200
    ) -> list[dict[str, Any]]:
        """
        List all Documents of a given type for this engagement. Used by the
        Media Agent to find every TTS Script that needs synthesis.
        """
        result = self.conn.execute(
            """
            MATCH (d:Document {type: $dt})
            RETURN d.doc_id AS doc_id, d.type AS type, d.content AS content,
                   d.source AS source, d.mermaid_code AS mermaid_code,
                   d.audio_path AS audio_path
            LIMIT $lim
            """,
            {"dt": doc_type, "lim": int(limit)},
        )
        return _rows(result)

    @log_agent_activity("graph.update_document_audio_path")
    def update_document_audio_path(self, doc_id: str, audio_path: str) -> None:
        """
        Set the audio_path property on an existing Document. Idempotent —
        safe to call repeatedly with the same path (cache-hit path).
        """
        self.conn.execute(
            """
            MATCH (d:Document {doc_id: $did})
            SET d.audio_path = $ap
            """,
            {"did": doc_id, "ap": audio_path},
        )

    @log_agent_activity("graph.fetch_task")
    def fetch_task(self, task_id: str) -> dict[str, Any] | None:
        result = self.conn.execute(
            """
            MATCH (t:Task {task_id: $tid})
            RETURN t.task_id AS task_id, t.issue_type AS issue_type,
                   t.title AS title, t.description AS description,
                   t.status AS status, t.priority AS priority,
                   t.payload AS payload
            """,
            {"tid": task_id},
        )
        rows = _rows(result)
        return rows[0] if rows else None

    @log_agent_activity("graph.expand_neighbors_for_task")
    def expand_neighbors_for_task(
        self, task_id: str, limit_per_persona: int = 3
    ) -> list[dict[str, Any]]:
        """
        Given a Task, find Documents that are RELEVANT_TO any persona this
        Task is also TASK_RELEVANT_TO. This is the core G-RAG move: a Jira
        ticket about a feature pulls in the matching Feature Spec / PRD /
        Compliance Guide.

        Returns documents ranked by the *product* of (task→role weight) and
        (doc→role weight), so a doc that's strongly relevant to a strongly-
        related role surfaces first.
        """
        result = self.conn.execute(
            """
            MATCH (t:Task {task_id: $tid})-[tr:TASK_RELEVANT_TO]->(r:Role)
            MATCH (d:Document)-[dr:RELEVANT_TO]->(r)
            WITH d, r, tr.relevance_score AS tr_w, dr.relevance_score AS dr_w
            RETURN d.doc_id        AS doc_id,
                   d.type          AS type,
                   d.source        AS source,
                   d.mermaid_code  AS mermaid_code,
                   d.content       AS content,
                   r.title         AS via_role,
                   tr_w * dr_w     AS combined_score
            ORDER BY combined_score DESC
            LIMIT $lim
            """,
            {"tid": task_id, "lim": int(limit_per_persona * 6)},
        )
        return _rows(result)

    @log_agent_activity("graph.expand_neighbors_for_document")
    def expand_neighbors_for_document(
        self, doc_id: str, limit: int = 8
    ) -> dict[str, list[dict[str, Any]]]:
        """
        For a Document, find OTHER documents and Tasks that share at least
        one Role audience. Used to follow up "tell me about feature X" with
        the Jira tickets, runbooks, and architecture specs that mention it.
        """
        # Sibling documents
        sibling_docs = _rows(self.conn.execute(
            """
            MATCH (d:Document {doc_id: $did})-[:RELEVANT_TO]->(r:Role)<-[:RELEVANT_TO]-(other:Document)
            WHERE other.doc_id <> $did
            WITH other, count(DISTINCT r) AS shared_roles
            RETURN other.doc_id AS doc_id, other.type AS type, other.source AS source,
                   other.mermaid_code AS mermaid_code, other.content AS content,
                   shared_roles
            ORDER BY shared_roles DESC
            LIMIT $lim
            """,
            {"did": doc_id, "lim": int(limit)},
        ))
        # Related tasks via shared role
        related_tasks = _rows(self.conn.execute(
            """
            MATCH (d:Document {doc_id: $did})-[:RELEVANT_TO]->(r:Role)<-[:TASK_RELEVANT_TO]-(t:Task)
            WITH t, count(DISTINCT r) AS shared_roles
            RETURN t.task_id AS task_id, t.issue_type AS issue_type,
                   t.title AS title, t.description AS description,
                   t.status AS status, t.priority AS priority,
                   shared_roles
            ORDER BY shared_roles DESC
            LIMIT $lim
            """,
            {"did": doc_id, "lim": int(limit)},
        ))
        return {"documents": sibling_docs, "tasks": related_tasks}

    # ------------------------------------------------------------- lifecycle

    def close(self) -> None:
        # kuzu connections/db are closed by GC, but explicit is nicer.
        try:
            del self.conn
        except Exception:
            pass
        try:
            del self.db
        except Exception:
            pass

    def __enter__(self) -> "LearnovaXGraph":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def _rows(result) -> list[dict[str, Any]]:
    """Convert a Kuzu QueryResult to a list of dicts."""
    cols = result.get_column_names()
    out: list[dict[str, Any]] = []
    while result.has_next():
        row = result.get_next()
        out.append(dict(zip(cols, row)))
    return out


def _escape_regex(s: str) -> str:
    """Escape a user-supplied string for safe use inside a Cypher =~ regex.

    Cypher's regex is Java/PCRE-style. We escape the metacharacters so a query
    like 'AUTOSAR (v4)' doesn't blow up the parser or injection-attack the DB.
    """
    import re
    return re.escape(s)
