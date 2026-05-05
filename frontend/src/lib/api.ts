// Centralized API client. All requests go to /api/* which Next.js rewrites
// to the FastAPI backend (see next.config.js).

import type {
  AssessmentResponse, BuddyApprovalResponse, BuddyMilestonesResponse,
  ContentHealthResponse, KBChatResponse, LogTailResponse,
  MediaAgentResponse, PathwayAgentResponse, SearchAgentResponse,
  SeedingAgentResponse,
} from "./types";

const BASE = "/api";

class ApiError extends Error {
  constructor(public status: number, message: string) { super(message); }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${BASE}${path}`, {
    ...init,
    headers: { "Content-Type": "application/json", ...(init?.headers || {}) },
  });
  if (!res.ok) {
    let detail: string;
    try { const j = await res.json(); detail = j.detail || JSON.stringify(j); }
    catch { detail = await res.text(); }
    throw new ApiError(res.status, `${res.status}: ${detail}`);
  }
  return res.json() as Promise<T>;
}

// ---------- Search Agent ----------
export const runSearch = (body: { engagement_id: string; company_url: string }) =>
  request<SearchAgentResponse>("/agents/search", {
    method: "POST", body: JSON.stringify(body),
  });

// ---------- Seeding Agent ----------
export const runSeeding = (body: {
  engagement_id: string;
  vertical?: string;
  crawl_text?: string;
  source_url?: string;
  search_output?: SearchAgentResponse;
  admin_username?: string;
  admin_email_hint?: string;
}) =>
  request<SeedingAgentResponse>("/agents/seeding", {
    method: "POST", body: JSON.stringify(body),
  });

// ---------- Pathway Agent ----------
export const runPathway = (body: {
  engagement_id: string; engineer_name: string; first_assessment_id?: string;
}) =>
  request<PathwayAgentResponse>("/agents/pathway", {
    method: "POST", body: JSON.stringify(body),
  });

// ---------- KB Chat Agent ----------
export const askKbChat = (body: {
  engagement_id: string; question: string;
  persona_hint?: string; force_refinement?: boolean;
}) =>
  request<KBChatResponse>("/agents/kb-chat", {
    method: "POST", body: JSON.stringify(body),
  });

export const flagUnclear = (body: {
  engagement_id: string; answer_id: string;
  user_note?: string; citations?: Array<{ id: string; type: string; title: string }>;
}) =>
  request<{ feedback_id: string; status: string }>(
    "/agents/kb-chat/feedback/unclear",
    { method: "POST", body: JSON.stringify(body) },
  );

// ---------- Assessment Agent ----------
export const runAssessment = (body: {
  engagement_id: string; engineer_name: string; sla_hours?: number;
}) =>
  request<AssessmentResponse>("/agents/assessment", {
    method: "POST", body: JSON.stringify(body),
  });

export const updateAssessmentQuestion = (body: {
  engagement_id: string; assessment_id: string;
  question_kind: "mcq" | "debug_task"; index: number;
  updates: Record<string, unknown>;
}) =>
  request<Record<string, unknown>>("/agents/assessment/question", {
    method: "PATCH", body: JSON.stringify(body),
  });

export const publishAssessment = (body: {
  engagement_id: string; assessment_id: string;
}) =>
  request<{ assessment_id: string; status: string; changed: boolean }>(
    "/agents/assessment/publish",
    { method: "POST", body: JSON.stringify(body) },
  );

// ---------- Media Agent ----------
export const runMedia = (body: {
  engagement_id: string; voice?: string; force_resynth?: boolean;
}) =>
  request<MediaAgentResponse>("/agents/media", {
    method: "POST", body: JSON.stringify(body),
  });

// ---------- Buddy Agent ----------
export const fetchBuddyMilestones = (engagement_id: string, engineer_name: string) =>
  request<BuddyMilestonesResponse>(
    `/agents/buddy/milestones?engagement_id=${encodeURIComponent(engagement_id)}` +
    `&engineer_name=${encodeURIComponent(engineer_name)}`,
  );

export const approveBuddyMilestone = (body: {
  engagement_id: string; engineer_name: string; week_number: number;
  buddy_comment?: string; buddy_username?: string; next_unlock_days?: number;
}) =>
  request<BuddyApprovalResponse>("/agents/buddy/approve", {
    method: "POST", body: JSON.stringify(body),
  });

// ---------- Feedback Agent / Content Health ----------
export const runFeedback = (body: {
  engagement_id: string; since?: string; dry_run?: boolean;
}) =>
  request<{ engagement_id: string; events_scanned: number;
            gaps_identified: number; gaps: unknown[] }>(
    "/agents/feedback",
    { method: "POST", body: JSON.stringify(body) },
  );

export const fetchKnowledgeGaps = (engagement_id: string) =>
  request<ContentHealthResponse>(
    `/content-health/gaps?engagement_id=${encodeURIComponent(engagement_id)}`,
  );

// ---------- Observability ----------
export const fetchLogTail = (
  opts: { n?: number; engagement_id?: string; event?: string } = {},
) => {
  const params = new URLSearchParams();
  if (opts.n) params.set("n", String(opts.n));
  if (opts.engagement_id) params.set("engagement_id", opts.engagement_id);
  if (opts.event) params.set("event", opts.event);
  return request<LogTailResponse>(`/observability/tail?${params}`);
};

export { ApiError };
