# LearnovaX — Unified Repo

End-to-end multi-agent ramp-up platform. **8 agents on a LangGraph mesh**,
backed by FalkorDB and a hybrid Ollama + Claude LLM strategy, fronted by a
Next.js + Tailwind console.

```
learnovax_unified/
├── backend/                          ← Python 3.12 / FastAPI / 8 agents
│   ├── learnovax/                       (30 modules)
│   │   ├── api.py                        FastAPI surface
│   │   ├── search_agent.py               Agent 01: market discovery
│   │   ├── resume_parser_agent.py        Agent 02: resume mining
│   │   ├── seeding_agent.py              Agent 03 (KB): KB + SDLC synthesis
│   │   ├── pathway_agent.py              Agent 03 (Pathway): 4-week strategist
│   │   ├── kb_chat_agent.py              Agent 04: G-RAG chat
│   │   ├── media_agent.py                Agent 05: TTS synthesis
│   │   ├── assessment_agent.py           Agent 06: JIT challenge generation
│   │   ├── buddy_agent.py                Agent 09: HITL milestone approvals
│   │   ├── feedback_agent.py             Agent 11: Self-Healing RCA loop
│   │   ├── graph.py                      LearnovaXGraph wrapper
│   │   └── ... (helpers: tts, notifications, observability, ...)
│   ├── tests/                           319 tests, all passing
│   └── requirements.txt
├── frontend/                         ← Next.js 15 + Tailwind + TypeScript
│   ├── src/
│   │   ├── app/                          6 views (one per directive bullet)
│   │   ├── components/                   shared UI primitives + sidebar
│   │   └── lib/                          typed API client + engagement context
│   ├── package.json
│   └── tailwind.config.js
├── Makefile                          ← `make dev-backend`, `make dev-frontend`, ...
└── README.md
```

## Prerequisites

  - **Python 3.12+**
  - **Node.js 20+** and npm
  - **FalkorDB** running (default `redis://localhost:6379`) — or substitute
    your own graph wrapper by editing `backend/learnovax/graph.py`.
  - **Ollama** running locally with a `llama3.1` model pulled
    (`ollama pull llama3.1`) — used as the primary LLM tier.
  - **Anthropic API key** — used for the Claude fallback and the Feedback
    Agent's RCA pass.

## Quick start (3 terminals)

```bash
# --- Terminal 1: install everything ---
make install
# Or step-by-step:
#   cd backend  && pip install -r requirements.txt
#   cd frontend && npm install

# --- Terminal 2: backend ---
export ANTHROPIC_API_KEY="sk-ant-..."        # required for Claude paths
export OLLAMA_HOST="http://localhost:11434"  # default
make dev-backend
# → FastAPI on http://localhost:8000

# --- Terminal 3: frontend ---
make dev-frontend
# → Next.js on http://localhost:3000
```

Open http://localhost:3000 — you'll land on the Config page.

## End-to-end demo flow

The console is wired top-down: each view feeds the next. Run them in order
the first time to see the full Self-Healing loop come alive.

1. **Config** (`/`)
   - Set an Engagement ID (e.g. `cognite-pilot-001`) and Engineer Name (e.g. `Alice`).
     Both persist in `localStorage` and seed every other view.
   - Run **Search Agent** against a company URL — gives you a vertical and a
     skills inventory.
   - Run **Seeding Agent** — synthesizes 30 KB docs, 13 Jira tickets, 4 TTS
     scripts, and provisions the default Admin (`Buddy_01`).
   - Connection Vault renders below with simulated Jira/GitHub/Confluence/Jenkins.

2. **Pathway** (`/pathway`)
   - Click **Build Pathway**. The Pathway Agent (Agent 03) deterministically
     builds a 4-week timeline from the seeded KB + tasks.
   - Click any timeline entry: documents render in Read mode (Markdown) or
     Listen mode (audio player) based on the entry's `mode` field — which is
     itself derived from the document's `audio_path`.
   - Try the **KB Chat** panel: ask &ldquo;What does ISO 26262 ASIL-D require?&rdquo;
     The retrieval bundle, citations, and confidence score all surface.
     Click **Mark unclear** on any answer — that fires the Feedback Agent's
     ingest later.

3. **Assessments** (`/assessment`)
   - Click **Generate Assessment**. 10 MCQs + 2 Logic Debugging tasks generated
     by Agent 06 with the multi-hop floor enforced.
   - Take it; reveal answers; edit any question (admin override) and **Publish**
     (PENDING → ACTIVE).

4. **Buddy Dashboard** (`/buddy`)
   - 4 milestone cards, one per week. SLA countdown ticks in real time. Add a
     buddy comment and approve the current week — `current_week` advances
     and the next milestone unlocks.

5. **Content Health** (`/content-health`)
   - Click **Run Feedback Agent**. It scans `agent_activity.log` for the
     `unclear_feedback` and `milestone_approved` events generated above, runs
     Claude RCA, and persists `KnowledgeGap` nodes. The severity heatmap and
     gap queue render below.

6. **Observability** (`/observability`)
   - Live tail of `agent_activity.log`. Polls every 3s. Filter by event name
     (e.g. `assessment_synthesized`, `content_gap_identified`) or agent prefix.

## Compatibility audit

Every agent's egress shape is mirrored in `frontend/src/lib/types.ts`. The
audit lives there: each TypeScript interface is a one-to-one map of the
Pydantic / dict shape the backend returns. Notable fields the UI explicitly
renders:

| Field | Where it surfaces |
|---|---|
| `mode` (Read/Listen/Practice/Quiz/Checkpoint) | Pathway timeline pills + entry detail pane |
| `audio_path` | Listen-mode rendering with HTML5 `<audio>` |
| `multi_hop` flag | "multi-hop" badge on each MCQ |
| `source_ids` | Source-id chips under every MCQ + debug task |
| `question_source_ids` | Traceability chip strip on the Assessment summary |
| `confidence` | KB Chat answer footer |
| `citations` | Inline chips on every chat answer |
| `severity_score` | Color-coded heatmap + per-gap badge |
| `evidence_event_ids` | Evidence chip strip on each KnowledgeGap |
| `sla_compliance_score` | Pathway summary + Buddy Dashboard header |
| `next_unlock_date` | Surfaces in the buddy approval response |
| `approval_latency_seconds` | Feeds the SLA chart in Observability |

If a field exists in the backend egress but NOT in `types.ts`, the UI won't
break — it's just not rendered. To add coverage, extend the interface in
`types.ts` and surface in the relevant page.

## Backend tests

```bash
cd backend
python -m pytest tests/ --ignore=tests/test_graph.py
# 319 passed
```

The `test_graph.py` file is excluded because it requires a live Kùzu instance
on disk; everything else mocks the graph and runs offline.

## Configuration / environment variables

| Variable | Default | Purpose |
|---|---|---|
| `ANTHROPIC_API_KEY` | (unset — required) | Claude refinement + RCA |
| `ANTHROPIC_FALLBACK_MODEL` | `claude-sonnet-4-6` | Override the model |
| `OLLAMA_HOST` | `http://localhost:11434` | Ollama endpoint |
| `OLLAMA_MODEL` | `llama3.1` | Ollama model tag |
| `XAI_TTS_BASE_URL` | (unset) | Activates the xAI TTS provider in `tts.py` (placeholder otherwise) |
| `XAI_TTS_API_KEY` | (unset) | xAI TTS API key |
| `LEARNOVAX_LOG_FILE` | `agent_activity.log` | Path to the structured log |
| `LEARNOVAX_API_URL` | `http://localhost:8000` | Frontend dev rewrite target (rare to change) |

## Architecture notes worth knowing

  - **Per-engagement isolation**: one FalkorDB graph per `engagement_id`. The
    `LearnovaXGraph` wrapper opens / creates the right graph on construction,
    so cross-engagement reads are physically impossible.
  - **Hybrid LLM**: every synthesis path runs Ollama first; Claude is the
    fallback (resume mining, assessment generation, KB chat refinement) or
    the primary tier (Feedback Agent RCA — needs better reasoning).
  - **Idempotency**: every graph write uses `MERGE` for upserts and `MATCH+SET`
    for true updates. Re-running any agent is safe.
  - **Observability**: every agent entrypoint and every graph write are wrapped
    with `@log_agent_activity`, producing ingress/egress framing plus
    domain-specific events. The Observability view is a live tail of that
    log; the Self-Healing loop is also driven from it.

## Production hardening (not in this repo)

  - Replace `agent_activity.log` with a real event bus (Kafka, Postgres
    LISTEN/NOTIFY, etc.). The Feedback Agent's `audit_feedback_events()` is
    the swap-in point.
  - Replace `notifications.py` stub with SES/SendGrid. Keep the function
    signature stable.
  - Wire a static-file route for `/data/{engagement_id}/audio/*` so the
    Pathway page can stream MP3s directly. The placeholder `<audio src>` in
    the UI is the hook.
  - Implement actual click-tracking for "recently read" — currently the
    Assessment + Pathway agents proxy this through persona-relevance scores.
  - Containerize. Two `Dockerfile`s + a docker-compose with FalkorDB,
    Ollama, and the two services would land this in 30-50 lines.

## Per-agent docs (for deeper dives)

Each agent has a self-documenting docstring at the top of its module.
The earlier per-agent zips (in your downloads) include focused READMEs:

  - `learnovax_seeding.zip`, `learnovax_assessment_final.zip`,
    `learnovax_pathway.zip`, `learnovax_buddy.zip`, `learnovax_feedback.zip`,
    `learnovax_hitl_infra.zip`, `learnovax_pathway_graph.zip`,
    `learnovax_update_pathway.zip`, `learnovax_knowledge_gap_graph.zip`

Tests for each agent live next to the agent module, and the same tests pass
both in the per-agent bundles and inside this monorepo.
