"use client";

import { useEffect, useState } from "react";
import {
  Badge, Button, Card, CardBody, CardHeader, EmptyState,
} from "@/components/ui";
import { fetchKnowledgeGaps, runFeedback, ApiError } from "@/lib/api";
import { useEngagement } from "@/lib/engagement";
import type { KnowledgeGap } from "@/lib/types";

export default function ContentHealthPage() {
  const { engagementId } = useEngagement();
  const [gaps, setGaps] = useState<KnowledgeGap[]>([]);
  const [loading, setLoading] = useState(false);
  const [running, setRunning] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const [runResult, setRunResult] = useState<{
    events_scanned: number; gaps_identified: number;
  } | null>(null);

  const refresh = async () => {
    if (!engagementId) return;
    setLoading(true); setErr(null);
    try {
      const r = await fetchKnowledgeGaps(engagementId);
      setGaps(r.gaps);
    } catch (e) {
      setErr(e instanceof ApiError ? e.message : String(e));
    } finally { setLoading(false); }
  };

  useEffect(() => { refresh(); /* eslint-disable-next-line */ }, [engagementId]);

  const onRunFeedback = async (dryRun: boolean) => {
    setRunning(true); setErr(null); setRunResult(null);
    try {
      const r = await runFeedback({ engagement_id: engagementId, dry_run: dryRun });
      setRunResult({ events_scanned: r.events_scanned, gaps_identified: r.gaps_identified });
      if (!dryRun) await refresh();
    } catch (e) {
      setErr(e instanceof ApiError ? e.message : String(e));
    } finally { setRunning(false); }
  };

  if (!engagementId) {
    return (
      <Card><CardBody>
        <EmptyState title="Set engagement_id first"
          description="Configure an engagement on the Config page." />
      </CardBody></Card>
    );
  }

  // Severity histogram for the strip
  const histogram: Record<number, number> = {};
  for (const g of gaps) {
    histogram[g.severity_score] = (histogram[g.severity_score] || 0) + 1;
  }
  const maxSev = Math.max(0, ...gaps.map((g) => g.severity_score));

  return (
    <div className="space-y-6">
      <div className="flex items-end justify-between">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-slate-900">Content Health</h1>
          <p className="text-slate-600 text-sm mt-1">
            Self-Healing loop. The Feedback Agent (Agent 11) audits unclear answers and buddy
            comments, runs Claude RCA, and pins KnowledgeGap nodes to the affected docs/roles.
          </p>
        </div>
        <div className="flex gap-2">
          <Button variant="secondary" onClick={() => onRunFeedback(true)} loading={running}>
            Dry-run Feedback
          </Button>
          <Button onClick={() => onRunFeedback(false)} loading={running}>
            Run Feedback Agent
          </Button>
        </div>
      </div>

      {err && <div className="rounded-md bg-red-50 px-3 py-2 text-sm text-red-700">{err}</div>}
      {runResult && (
        <Card className="bg-blue-50 border-blue-200">
          <CardBody>
            <div className="text-sm">
              Scanned <strong>{runResult.events_scanned}</strong> events,
              identified <strong>{runResult.gaps_identified}</strong> content gaps.
            </div>
          </CardBody>
        </Card>
      )}

      {/* Severity overview */}
      <Card>
        <CardHeader title="Severity Overview"
                    description="1 = minor. 5-6 = typical. 7-8 = blocking. 9-10 = safety/compliance critical." />
        <CardBody>
          <div className="grid grid-cols-10 gap-1.5">
            {Array.from({ length: 10 }, (_, i) => {
              const sev = i + 1;
              const n = histogram[sev] || 0;
              const intensity = Math.min(1, n / Math.max(1, maxSev));
              return (
                <div key={sev}
                     className="text-center rounded-md border border-slate-200 py-2"
                     style={{
                       background: n > 0
                         ? `rgba(${sevColor(sev)}, ${0.15 + intensity * 0.45})`
                         : undefined,
                     }}>
                  <div className="text-xs text-slate-500">{sev}</div>
                  <div className="text-lg font-bold">{n}</div>
                </div>
              );
            })}
          </div>
          <div className="mt-3 grid grid-cols-3 gap-3 text-sm">
            <div>Total gaps: <strong>{gaps.length}</strong></div>
            <div>Max severity: <strong>{maxSev}</strong></div>
            <div>Open: <strong>{gaps.filter((g) => g.status === "OPEN").length}</strong></div>
          </div>
        </CardBody>
      </Card>

      {/* Gap list */}
      <Card>
        <CardHeader title="KnowledgeGap Queue"
                    description="Ordered by severity. Each gap links to the source artifact via NEEDS_UPDATE_*." />
        <CardBody>
          {loading ? (
            <div className="text-sm text-slate-500">Loading…</div>
          ) : gaps.length === 0 ? (
            <EmptyState title="No gaps yet"
              description="Run the Feedback Agent to scan agent_activity.log and identify them." />
          ) : (
            <ul className="space-y-3">
              {gaps.map((g) => <GapItem key={g.gap_id} g={g} />)}
            </ul>
          )}
        </CardBody>
      </Card>
    </div>
  );
}

function GapItem({ g }: { g: KnowledgeGap }) {
  let evidenceIds: string[] = [];
  try { evidenceIds = JSON.parse(g.evidence_event_ids || "[]"); } catch { /* tolerate */ }

  return (
    <li className="rounded-md border border-slate-200 p-4">
      <div className="flex items-start justify-between gap-3">
        <div className="min-w-0">
          <div className="flex items-center gap-2 mb-1">
            <Badge color={severityBadgeColor(g.severity_score)}>severity {g.severity_score}</Badge>
            <Badge>{g.gap_kind}</Badge>
            <Badge color={g.status === "OPEN" ? "amber" : "green"}>{g.status}</Badge>
          </div>
          <div className="text-sm font-medium text-slate-900">{g.summary}</div>
          <div className="text-xs text-slate-500 mt-0.5">
            Created {g.created_at} · gap_id <span className="font-mono">{g.gap_id}</span>
          </div>
        </div>
      </div>

      <div className="mt-3 rounded-md bg-slate-50 p-3 text-sm">
        <div className="text-[10px] uppercase tracking-widest text-slate-500 mb-1">
          Suggested fix
        </div>
        <div className="text-slate-800">{g.suggested_fix || "(none)"}</div>
      </div>

      <div className="mt-3 flex flex-wrap items-center gap-2 text-xs">
        {g.anchor_doc_id && (
          <Badge color="blue">anchor doc {g.anchor_doc_id}</Badge>
        )}
        {g.anchor_role && (
          <Badge color="purple">anchor role {g.anchor_role}</Badge>
        )}
        {!g.anchor_doc_id && !g.anchor_role && (
          <Badge color="amber">unanchored — manual triage</Badge>
        )}
      </div>

      {evidenceIds.length > 0 && (
        <div className="mt-2 flex flex-wrap items-center gap-1.5">
          <span className="text-[10px] uppercase tracking-widest text-slate-500">
            evidence ({evidenceIds.length})
          </span>
          {evidenceIds.slice(0, 6).map((id) => (
            <Badge key={id}>{id}</Badge>
          ))}
          {evidenceIds.length > 6 && <Badge>+{evidenceIds.length - 6} more</Badge>}
        </div>
      )}
    </li>
  );
}

function sevColor(sev: number): string {
  if (sev >= 9) return "220, 38, 38";   // red-600
  if (sev >= 7) return "234, 88, 12";   // orange-600
  if (sev >= 4) return "234, 179, 8";   // yellow-500
  return "16, 185, 129";                 // emerald-500
}

function severityBadgeColor(sev: number): "red" | "amber" | "green" {
  if (sev >= 7) return "red";
  if (sev >= 4) return "amber";
  return "green";
}
