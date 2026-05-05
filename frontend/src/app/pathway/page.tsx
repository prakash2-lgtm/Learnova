"use client";

import { useEffect, useState } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import {
  Badge, Button, Card, CardBody, CardHeader, EmptyState,
  FormField, Spinner, TextInput,
} from "@/components/ui";
import {
  askKbChat, flagUnclear, runPathway, ApiError,
} from "@/lib/api";
import { useEngagement } from "@/lib/engagement";
import type {
  KBChatResponse, PathwayAgentResponse, PathwayEntry,
} from "@/lib/types";

export default function PathwayPage() {
  const { engagementId, engineerName } = useEngagement();
  const [pathway, setPathway] = useState<PathwayAgentResponse | null>(null);
  const [building, setBuilding] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const [selected, setSelected] = useState<PathwayEntry | null>(null);

  const onBuild = async () => {
    setErr(null); setBuilding(true);
    try {
      setPathway(await runPathway({ engagement_id: engagementId, engineer_name: engineerName }));
    } catch (e) {
      setErr(e instanceof ApiError ? e.message : String(e));
    } finally { setBuilding(false); }
  };

  if (!engagementId || !engineerName) {
    return (
      <Card>
        <CardBody>
          <EmptyState title="Set engagement + engineer first"
            description="Go to the Config page to set the engagement_id and engineer_name." />
        </CardBody>
      </Card>
    );
  }

  return (
    <div className="space-y-6">
      <div className="flex items-end justify-between">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-slate-900">
            Pathway — {engineerName}
          </h1>
          <p className="text-slate-600 text-sm mt-1">
            4-week ramp-up timeline. Resources auto-route to Read or Listen mode based on
            <code className="mx-1 text-pink-700 bg-slate-100 px-1.5 rounded">audio_path</code>.
          </p>
        </div>
        <Button onClick={onBuild} loading={building}>
          {pathway ? "Rebuild Pathway" : "Build Pathway"}
        </Button>
      </div>

      {err && <div className="rounded-md bg-red-50 px-3 py-2 text-sm text-red-700">{err}</div>}

      {pathway && (
        <PathwaySummary p={pathway} />
      )}

      {pathway && (
        <div className="grid grid-cols-12 gap-6">
          {/* Timeline column */}
          <div className="col-span-7 space-y-4">
            {[1, 2, 3, 4].map((week) => (
              <WeekColumn
                key={week}
                week={week}
                entries={pathway.weeks[String(week)] || []}
                isCurrent={pathway.current_week === week}
                onSelect={setSelected}
                selectedId={selected?.entry_id}
              />
            ))}
          </div>

          {/* Detail / chat column */}
          <div className="col-span-5">
            <DetailPane entry={selected} />
            <div className="mt-4">
              <KBChatPanel />
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

function PathwaySummary({ p }: { p: PathwayAgentResponse }) {
  const summary = p.summary;
  return (
    <Card>
      <CardBody>
        <div className="grid grid-cols-6 gap-3">
          <Stat label="Persona" value={p.engineer_persona || "—"} />
          <Stat label="Current week" value={p.current_week} />
          <Stat label="Resources" value={summary.total_resource_count} />
          <Stat label="Buddy reviews" value={summary.buddy_review_count} />
          <Stat label="SLA score" value={summary.sla_compliance_score.toFixed(2)} />
          <Stat label="Skill gaps" value={summary.skill_gap_count} />
        </div>
        <div className="mt-3 flex flex-wrap gap-2">
          {Object.entries(summary.mode_counts).map(([mode, n]) => (
            <Badge key={mode} color={modeColor(mode)}>{mode}: {n}</Badge>
          ))}
        </div>
      </CardBody>
    </Card>
  );
}

function Stat({ label, value }: { label: string; value: string | number }) {
  return (
    <div className="rounded-md border border-slate-200 px-3 py-2">
      <div className="text-xs text-slate-500 uppercase tracking-widest">{label}</div>
      <div className="text-lg font-semibold text-slate-900 truncate">{value}</div>
    </div>
  );
}

function modeColor(mode: string): "slate" | "blue" | "purple" | "green" | "amber" {
  switch (mode) {
    case "Read":       return "blue";
    case "Listen":     return "purple";
    case "Practice":   return "green";
    case "Quiz":       return "amber";
    case "Checkpoint": return "slate";
    default: return "slate";
  }
}

function WeekColumn({
  week, entries, isCurrent, onSelect, selectedId,
}: {
  week: number; entries: PathwayEntry[]; isCurrent: boolean;
  onSelect: (e: PathwayEntry) => void; selectedId?: string;
}) {
  return (
    <Card className={isCurrent ? "ring-2 ring-brand-400" : ""}>
      <CardHeader
        title={`Week ${week}`}
        description={WEEK_LABELS[week - 1]}
        action={isCurrent ? <Badge color="green">Current</Badge> : undefined}
      />
      <CardBody>
        {entries.length === 0 ? (
          <EmptyState title="No entries for this week" />
        ) : (
          <ul className="space-y-2">
            {entries.map((e) => (
              <li key={e.entry_id}>
                <button
                  onClick={() => onSelect(e)}
                  className={`w-full text-left rounded-md border px-3 py-2 transition ${
                    selectedId === e.entry_id
                      ? "border-brand-400 bg-brand-50"
                      : "border-slate-200 hover:bg-slate-50"
                  }`}
                >
                  <div className="flex items-center justify-between gap-3">
                    <div className="min-w-0">
                      <div className="text-sm font-medium text-slate-900 truncate">{e.title}</div>
                      <div className="text-xs text-slate-500 mt-0.5 truncate">{e.rationale}</div>
                    </div>
                    <div className="flex shrink-0 items-center gap-2">
                      <Badge color={modeColor(e.mode)}>{e.mode}</Badge>
                      {!e.required && <Badge>optional</Badge>}
                    </div>
                  </div>
                </button>
              </li>
            ))}
          </ul>
        )}
      </CardBody>
    </Card>
  );
}

const WEEK_LABELS = [
  "Onboarding & Compliance",
  "System Logic",
  "Application",
  "Mastery",
];

function DetailPane({ entry }: { entry: PathwayEntry | null }) {
  if (!entry) {
    return (
      <Card>
        <CardBody>
          <EmptyState title="Pick an entry" description="Click a timeline item to load it." />
        </CardBody>
      </Card>
    );
  }
  return (
    <Card>
      <CardHeader
        title={entry.title}
        description={`Week ${entry.week} • ${entry.kind} • ref ${entry.ref_id || "(synthetic)"}`}
        action={<Badge color={modeColor(entry.mode)}>{entry.mode}</Badge>}
      />
      <CardBody>
        {entry.kind === "buddy_review" && (
          <div className="rounded-md bg-amber-50 p-3 text-sm text-amber-900">
            <div className="font-semibold">Buddy Review checkpoint</div>
            <div className="text-xs mt-1">
              The Buddy must approve this milestone in the Buddy Dashboard before the engineer
              can advance to Week {entry.week + 1}.
            </div>
          </div>
        )}
        {entry.kind === "document" && entry.mode === "Listen" && (
          <AudioPlaceholder entry={entry} />
        )}
        {entry.kind === "document" && entry.mode === "Read" && (
          <ReadModeNotice entry={entry} />
        )}
        {entry.kind === "task" && (
          <div className="text-sm text-slate-700">
            Practice task. Engineers work this in their issue tracker; the
            <code className="mx-1 text-pink-700 bg-slate-100 px-1 rounded text-xs">{entry.ref_id}</code>
            handle is the Jira ticket id.
          </div>
        )}
        {entry.kind === "assessment" && (
          <div className="text-sm text-slate-700">
            Quiz checkpoint — open the <a href="/assessment" className="text-brand-600 hover:underline">
            Assessment Center</a> to take it.
          </div>
        )}
        <div className="mt-4 text-xs text-slate-500">
          <span className="uppercase tracking-widest">Rationale</span>
          <div className="mt-1 text-slate-700">{entry.rationale}</div>
        </div>
      </CardBody>
    </Card>
  );
}

// Placeholder note — fetching full doc content would require a doc-by-id endpoint.
// Instead we point operators at the KB Chat to ask about this doc directly.
function ReadModeNotice({ entry }: { entry: PathwayEntry }) {
  return (
    <div className="prose-doc">
      <h3>Read mode</h3>
      <p>
        This document ({entry.ref_id}) renders as Markdown when fetched from the graph.
        For the demo, ask the KB Chat panel below: <em>{`"Summarize ${entry.ref_id}"`}</em>.
      </p>
      <p className="text-xs text-slate-500">
        In production: render <code>Document.content</code> via{" "}
        <a href="https://github.com/remarkjs/react-markdown" target="_blank" rel="noopener">react-markdown</a>{" "}
        with remark-gfm.
      </p>
    </div>
  );
}

function AudioPlaceholder({ entry }: { entry: PathwayEntry }) {
  return (
    <div>
      <div className="rounded-md bg-purple-50 p-3 text-sm text-purple-900">
        <div className="font-semibold">Listen mode</div>
        <div className="text-xs mt-1">
          The Media Agent synthesized audio for this script. In production the
          <code className="mx-1 px-1 bg-purple-100 rounded">audio_path</code>
          on the document points to an MP3 served from
          <code className="mx-1 px-1 bg-purple-100 rounded">/data/{`{engagement_id}`}/audio/&lt;slug&gt;.mp3</code>.
        </div>
      </div>
      <audio
        controls
        className="mt-3 w-full"
        // The browser can't reach /data/* directly; production would route via a static-file endpoint.
        src={`/api/static/audio/${entry.ref_id}.mp3`}
      >
        Your browser does not support the audio element.
      </audio>
    </div>
  );
}

// =============================== KB Chat ===============================

interface ChatTurn {
  question: string;
  answer: KBChatResponse | null;
  loading: boolean;
  error: string | null;
}

function KBChatPanel() {
  const { engagementId } = useEngagement();
  const [turns, setTurns] = useState<ChatTurn[]>([]);
  const [draft, setDraft] = useState("");
  const [forceRefinement, setForceRefinement] = useState(false);

  const onAsk = async () => {
    const q = draft.trim();
    if (!q) return;
    setDraft("");
    const idx = turns.length;
    setTurns((t) => [...t, { question: q, answer: null, loading: true, error: null }]);
    try {
      const r = await askKbChat({
        engagement_id: engagementId, question: q, force_refinement: forceRefinement,
      });
      setTurns((t) => t.map((x, i) => i === idx ? { ...x, answer: r, loading: false } : x));
    } catch (e) {
      const msg = e instanceof ApiError ? e.message : String(e);
      setTurns((t) => t.map((x, i) => i === idx ? { ...x, error: msg, loading: false } : x));
    }
  };

  const onMarkUnclear = async (turn: ChatTurn) => {
    if (!turn.answer) return;
    try {
      await flagUnclear({
        engagement_id: engagementId,
        answer_id: turn.answer.answer_id,
        user_note: `Engineer flagged answer to: ${turn.question}`,
        citations: turn.answer.citations,
      });
      // Quick toast — but UI library doesn't ship one yet; alert is fine for v1
      alert("Flagged. The Feedback Agent will pick this up.");
    } catch (e) {
      alert(e instanceof Error ? e.message : String(e));
    }
  };

  return (
    <Card>
      <CardHeader title="KB Chat (Agent 04)"
                  description="G-RAG over the engagement's KB. Ollama primary; Claude on safety-critical compliance topics." />
      <CardBody>
        <div className="space-y-3 max-h-96 overflow-y-auto">
          {turns.length === 0 ? (
            <div className="text-sm text-slate-500 italic">
              Ask anything about the KB — try &ldquo;What does ISO 26262 ASIL-D require?&rdquo;
            </div>
          ) : (
            turns.map((t, i) => <ChatTurnCard key={i} turn={t} onMarkUnclear={onMarkUnclear} />)
          )}
        </div>

        <div className="mt-4 space-y-2">
          <TextInput
            value={draft}
            onChange={(e) => setDraft(e.target.value)}
            onKeyDown={(e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); onAsk(); } }}
            placeholder="Ask the KB Chat agent..."
          />
          <div className="flex items-center justify-between">
            <label className="flex items-center gap-2 text-xs text-slate-600">
              <input type="checkbox" checked={forceRefinement}
                     onChange={(e) => setForceRefinement(e.target.checked)} />
              Force Claude refinement
            </label>
            <Button onClick={onAsk} disabled={!draft.trim()}>Ask</Button>
          </div>
        </div>
      </CardBody>
    </Card>
  );
}

function ChatTurnCard({
  turn, onMarkUnclear,
}: { turn: ChatTurn; onMarkUnclear: (t: ChatTurn) => void }) {
  return (
    <div className="space-y-2">
      <div className="rounded-md bg-slate-100 px-3 py-2 text-sm font-medium">{turn.question}</div>
      {turn.loading && (
        <div className="flex items-center gap-2 text-sm text-slate-500"><Spinner /> thinking...</div>
      )}
      {turn.error && (
        <div className="rounded-md bg-red-50 px-3 py-2 text-sm text-red-700">{turn.error}</div>
      )}
      {turn.answer && (
        <div className="rounded-md border border-slate-200 px-3 py-2">
          <div className="prose-doc">
            <ReactMarkdown remarkPlugins={[remarkGfm]}>{turn.answer.answer}</ReactMarkdown>
          </div>
          {turn.answer.citations.length > 0 && (
            <div className="mt-2 pt-2 border-t border-slate-200">
              <div className="text-[10px] uppercase text-slate-500 tracking-widest mb-1">Sources</div>
              <div className="flex flex-wrap gap-1.5">
                {turn.answer.citations.map((c) => (
                  <Badge key={c.id} color="blue">
                    {c.id} · {c.title.slice(0, 40)}
                  </Badge>
                ))}
              </div>
            </div>
          )}
          {turn.answer.suggestion && (
            <div className="mt-2 text-xs text-slate-600 italic">→ {turn.answer.suggestion}</div>
          )}
          <div className="mt-2 flex items-center justify-between text-[11px] text-slate-500">
            <div>
              Confidence {turn.answer.confidence.toFixed(2)} ·
              source {turn.answer.inference.source} ·
              {turn.answer.inference.latency_ms.toFixed(0)}ms
            </div>
            <button onClick={() => onMarkUnclear(turn)}
                    className="text-red-600 hover:underline">
              Mark unclear
            </button>
          </div>
        </div>
      )}
    </div>
  );
}
