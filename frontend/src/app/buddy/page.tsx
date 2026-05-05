"use client";

import { useEffect, useState } from "react";
import {
  Badge, Button, Card, CardBody, CardHeader, EmptyState,
  FormField, TextArea, TextInput,
} from "@/components/ui";
import {
  approveBuddyMilestone, fetchBuddyMilestones, ApiError,
} from "@/lib/api";
import { useEngagement } from "@/lib/engagement";
import type { BuddyMilestone, BuddyMilestonesResponse } from "@/lib/types";

export default function BuddyPage() {
  const { engagementId, engineerName } = useEngagement();
  const [data, setData] = useState<BuddyMilestonesResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [err, setErr] = useState<string | null>(null);
  const [now, setNow] = useState(Date.now());

  // Tick clock every second so SLA countdown stays live
  useEffect(() => {
    const t = setInterval(() => setNow(Date.now()), 1000);
    return () => clearInterval(t);
  }, []);

  const refresh = async () => {
    if (!engagementId || !engineerName) return;
    setLoading(true); setErr(null);
    try {
      setData(await fetchBuddyMilestones(engagementId, engineerName));
    } catch (e) {
      setErr(e instanceof ApiError ? e.message : String(e));
    } finally { setLoading(false); }
  };

  useEffect(() => { refresh(); /* eslint-disable-next-line */ }, [engagementId, engineerName]);

  if (!engagementId || !engineerName) {
    return (
      <Card><CardBody>
        <EmptyState title="Set engagement + engineer first"
          description="Pick an engagement_id and engineer_name on the Config page." />
      </CardBody></Card>
    );
  }

  return (
    <div className="space-y-6">
      <div className="flex items-end justify-between">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-slate-900">Buddy Dashboard</h1>
          <p className="text-slate-600 text-sm mt-1">
            HITL gate for the 4-week pathway. Approve the engineer's current week to advance.
          </p>
        </div>
        <Button variant="secondary" onClick={refresh} loading={loading}>Refresh</Button>
      </div>

      {err && <div className="rounded-md bg-red-50 px-3 py-2 text-sm text-red-700">{err}</div>}

      {data && (
        <>
          <Card>
            <CardBody>
              <div className="grid grid-cols-4 gap-3">
                <Stat label="Engineer" value={data.engineer_name} />
                <Stat label="Pathway" value={data.pathway_id} />
                <Stat label="Current week" value={data.current_week} />
                <Stat label="SLA score" value={
                  data.pathway_summary.sla_compliance_score?.toFixed(2) ?? "—"
                } />
              </div>
            </CardBody>
          </Card>

          <div className="grid grid-cols-2 gap-6">
            {data.milestones.map((m) => (
              <MilestoneCard
                key={m.entry_id}
                m={m} now={now}
                isCurrent={data.current_week === m.week}
                onApprove={refresh}
              />
            ))}
          </div>
        </>
      )}
    </div>
  );
}

function Stat({ label, value }: { label: string; value: React.ReactNode }) {
  return (
    <div className="rounded-md border border-slate-200 px-3 py-2">
      <div className="text-xs text-slate-500 uppercase tracking-widest">{label}</div>
      <div className="text-sm font-semibold text-slate-900 truncate font-mono">{value}</div>
    </div>
  );
}

const SLA_HOURS = 5;

function MilestoneCard({
  m, now, isCurrent, onApprove,
}: {
  m: BuddyMilestone; now: number; isCurrent: boolean; onApprove: () => void;
}) {
  const { engagementId, engineerName } = useEngagement();
  const [comment, setComment] = useState("");
  const [submitting, setSubmitting] = useState(false);
  const [showRationale, setShowRationale] = useState(false);

  const isActive = m.status === "ACTIVE";

  // SLA countdown: pending_since + 5h
  const slaInfo = (() => {
    if (isActive) return null;
    if (!m.pending_since) {
      return { lapsed: false, msUntilDeadline: SLA_HOURS * 3600 * 1000, label: "fresh" };
    }
    const since = Date.parse(m.pending_since);
    const deadline = since + SLA_HOURS * 3600 * 1000;
    const ms = deadline - now;
    return { lapsed: ms < 0, msUntilDeadline: ms, label: formatCountdown(Math.abs(ms)) };
  })();

  const onSubmit = async () => {
    if (!comment.trim()) {
      alert("Please add a buddy comment before approving — the Feedback Agent uses it.");
      return;
    }
    setSubmitting(true);
    try {
      await approveBuddyMilestone({
        engagement_id: engagementId,
        engineer_name: engineerName,
        week_number: m.week,
        buddy_comment: comment,
        buddy_username: "Buddy_01",
      });
      setComment("");
      onApprove();
    } catch (e) {
      alert(e instanceof ApiError ? e.message : String(e));
    } finally { setSubmitting(false); }
  };

  return (
    <Card className={
      isActive ? "ring-1 ring-green-300" :
      isCurrent ? "ring-2 ring-brand-400" : ""
    }>
      <CardHeader
        title={m.title}
        description={`Week ${m.week} milestone`}
        action={
          <Badge color={isActive ? "green" : (slaInfo?.lapsed ? "red" : "amber")}>
            {isActive ? "ACTIVE" : (slaInfo?.lapsed ? "OVERDUE" : "PENDING")}
          </Badge>
        }
      />
      <CardBody>
        {isActive ? (
          <div className="space-y-2">
            <div className="text-sm text-slate-700">
              Approved by <span className="font-mono">{m.approved_by}</span>{" "}
              at <span className="font-mono">{m.approved_at}</span>.
            </div>
            {m.buddy_comment && (
              <div className="rounded-md bg-slate-50 px-3 py-2 text-sm">
                <div className="text-[10px] uppercase tracking-widest text-slate-500 mb-0.5">
                  Buddy comment
                </div>
                <div>{m.buddy_comment}</div>
              </div>
            )}
          </div>
        ) : (
          <>
            <div className="rounded-md border border-slate-200 px-3 py-2 mb-3">
              <div className="text-xs text-slate-500 uppercase tracking-widest mb-0.5">
                SLA Countdown ({SLA_HOURS}h window)
              </div>
              {slaInfo?.lapsed ? (
                <div className="text-red-700 font-semibold">
                  Overdue by {slaInfo.label}
                </div>
              ) : (
                <div className="font-mono">{slaInfo?.label} remaining</div>
              )}
            </div>

            {isCurrent ? (
              <div className="space-y-2">
                <FormField label="Buddy comment" hint="Required. Feeds the Self-Healing loop.">
                  <TextArea rows={3} value={comment} onChange={(e) => setComment(e.target.value)}
                            placeholder="What did the engineer learn? What was unclear? What needs updating?" />
                </FormField>
                <Button onClick={onSubmit} loading={submitting}>
                  Approve Week {m.week}
                </Button>
              </div>
            ) : (
              <div className="text-xs text-slate-500 italic">
                Locked. Engineer is on Week {m.week === 1 ? 1 : m.week - 1};
                this milestone unlocks once the prior week is approved.
              </div>
            )}
          </>
        )}
      </CardBody>
    </Card>
  );
}

function formatCountdown(ms: number): string {
  const totalSec = Math.floor(ms / 1000);
  const h = Math.floor(totalSec / 3600);
  const m = Math.floor((totalSec % 3600) / 60);
  const s = totalSec % 60;
  return `${String(h).padStart(2, "0")}:${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}`;
}
