"use client";

import { useEffect, useRef, useState } from "react";
import {
  Badge, Button, Card, CardBody, CardHeader, EmptyState,
  FormField, Spinner, TextInput,
} from "@/components/ui";
import { fetchLogTail, ApiError } from "@/lib/api";
import { useEngagement } from "@/lib/engagement";
import type { LogRecord } from "@/lib/types";

const POLL_INTERVAL_MS = 3000;

export default function ObservabilityPage() {
  const { engagementId } = useEngagement();
  const [records, setRecords] = useState<LogRecord[]>([]);
  const [paused, setPaused] = useState(false);
  const [eventFilter, setEventFilter] = useState("");
  const [agentFilter, setAgentFilter] = useState("");
  const [scopeToEngagement, setScopeToEngagement] = useState(true);
  const [err, setErr] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const [logPath, setLogPath] = useState<string>("");
  const expandedIdx = useRef<Set<number>>(new Set());

  const refresh = async () => {
    setLoading(true); setErr(null);
    try {
      const r = await fetchLogTail({
        n: 250,
        engagement_id: scopeToEngagement && engagementId ? engagementId : undefined,
        event: eventFilter || undefined,
      });
      setRecords(r.records);
      setLogPath(r.log_path);
    } catch (e) {
      setErr(e instanceof ApiError ? e.message : String(e));
    } finally { setLoading(false); }
  };

  useEffect(() => { refresh(); /* eslint-disable-next-line */ }, [
    scopeToEngagement, engagementId, eventFilter,
  ]);

  useEffect(() => {
    if (paused) return;
    const t = setInterval(refresh, POLL_INTERVAL_MS);
    return () => clearInterval(t);
    /* eslint-disable-next-line */
  }, [paused, scopeToEngagement, engagementId, eventFilter]);

  const filtered = agentFilter
    ? records.filter((r) => String(r.agent || "").includes(agentFilter))
    : records;

  return (
    <div className="space-y-6">
      <div className="flex items-end justify-between">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-slate-900">Observability Tail</h1>
          <p className="text-slate-600 text-sm mt-1">
            Live tail of <span className="font-mono">{logPath || "agent_activity.log"}</span>.
            Polling every {POLL_INTERVAL_MS / 1000}s.
          </p>
        </div>
        <div className="flex items-center gap-2">
          {loading && <Spinner />}
          <Button variant="secondary" onClick={() => setPaused((p) => !p)}>
            {paused ? "Resume" : "Pause"}
          </Button>
          <Button onClick={refresh} loading={loading}>Refresh</Button>
        </div>
      </div>

      <Card>
        <CardHeader title="Filters" />
        <CardBody>
          <div className="grid grid-cols-3 gap-4">
            <FormField label="Event name" hint="e.g. assessment_synthesized, content_gap_identified">
              <TextInput value={eventFilter} onChange={(e) => setEventFilter(e.target.value)}
                         placeholder="(any)" />
            </FormField>
            <FormField label="Agent prefix" hint="Substring match against the agent field">
              <TextInput value={agentFilter} onChange={(e) => setAgentFilter(e.target.value)}
                         placeholder="(any)" />
            </FormField>
            <FormField label="Engagement scope">
              <label className="flex items-center gap-2 mt-2 text-sm">
                <input type="checkbox" checked={scopeToEngagement}
                       onChange={(e) => setScopeToEngagement(e.target.checked)} />
                Scope to {engagementId || "(no engagement)"}
              </label>
            </FormField>
          </div>
        </CardBody>
      </Card>

      {err && <div className="rounded-md bg-red-50 px-3 py-2 text-sm text-red-700">{err}</div>}

      <Card>
        <CardHeader title={`Records (${filtered.length})`} />
        <CardBody>
          {filtered.length === 0 ? (
            <EmptyState
              title="No records yet"
              description="Run an agent to generate activity. The console polls every few seconds." />
          ) : (
            <ul className="divide-y divide-slate-100 -mx-2">
              {filtered.map((r, i) => (
                <LogRow key={i} record={r} />
              ))}
            </ul>
          )}
        </CardBody>
      </Card>
    </div>
  );
}

function LogRow({ record }: { record: LogRecord }) {
  const [expanded, setExpanded] = useState(false);
  const direction = String(record.direction || "");
  const event = String(record.event || "");
  const agent = String(record.agent || "");

  return (
    <li className="px-2 py-1.5 hover:bg-slate-50">
      <div className="flex items-start gap-2 cursor-pointer" onClick={() => setExpanded(!expanded)}>
        <DirectionPill direction={direction} />
        <div className="min-w-0 flex-1">
          <div className="flex items-center gap-2 text-sm">
            <span className="font-mono text-slate-700">{agent}</span>
            {event && <Badge color={eventColor(event)}>{event}</Badge>}
            {record.engagement_id ? (
              <Badge>{String(record.engagement_id)}</Badge>
            ) : null}
          </div>
          <div className="text-xs text-slate-500 truncate font-mono mt-0.5">
            {summarize(record)}
          </div>
        </div>
        <button className="text-xs text-brand-600 hover:underline shrink-0">
          {expanded ? "collapse" : "expand"}
        </button>
      </div>
      {expanded && (
        <pre className="mt-2 ml-7 rounded-md bg-slate-900 text-slate-100 p-3 text-[11px] font-mono overflow-x-auto">
          <code>{JSON.stringify(record, null, 2)}</code>
        </pre>
      )}
    </li>
  );
}

function DirectionPill({ direction }: { direction: string }) {
  const map: Record<string, { label: string; cls: string }> = {
    ingress: { label: "→",  cls: "bg-blue-100 text-blue-700" },
    egress:  { label: "←",  cls: "bg-green-100 text-green-700" },
    event:   { label: "•",  cls: "bg-purple-100 text-purple-700" },
  };
  const m = map[direction] || { label: "·", cls: "bg-slate-100 text-slate-600" };
  return (
    <span className={`inline-flex h-5 w-5 items-center justify-center rounded-full text-xs font-bold shrink-0 ${m.cls}`}>
      {m.label}
    </span>
  );
}

function eventColor(event: string): "slate" | "blue" | "green" | "amber" | "red" | "purple" {
  if (event === "fallback_to_claude")     return "purple";
  if (event === "claude_refinement")      return "purple";
  if (event === "rag_confidence")         return "blue";
  if (event === "unclear_feedback")       return "amber";
  if (event === "assessment_synthesized") return "green";
  if (event === "milestone_approved")     return "green";
  if (event === "sla_notification")       return "amber";
  if (event === "content_gap_identified") return "red";
  if (event === "pathway_synthesized")    return "blue";
  return "slate";
}

function summarize(r: LogRecord): string {
  // Heuristic one-line summary so the row is glance-able.
  if (r.event === "rag_confidence") {
    return `confidence ${r.confidence ?? "?"}, source ${r.inference_source ?? "?"}`;
  }
  if (r.event === "assessment_synthesized") {
    return `assessment ${r.assessment_id} for ${r.engineer_name}, multi-hop ${r.multi_hop_count}/${r.multi_hop_floor_met ? "met" : "missed"}`;
  }
  if (r.event === "milestone_approved") {
    return `week ${r.week_number} approved by ${r.approved_by}, latency ${r.approval_latency_seconds}s`;
  }
  if (r.event === "content_gap_identified") {
    return `severity ${r.severity_score}, source ${r.source_id || "(unanchored)"}`;
  }
  if (r.event === "pathway_synthesized") {
    return `${r.total_resource_count} resources, SLA ${r.sla_compliance_score}`;
  }
  if (r.event === "sla_notification") {
    return `to ${r.to}, deadline ${r.deadline}`;
  }
  if (r.direction === "egress" && r.duration_ms !== undefined) {
    return `egress in ${r.duration_ms}ms`;
  }
  return JSON.stringify(r).slice(0, 200);
}
