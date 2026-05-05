// Types matching the Python agent egress payloads. Every field here was
// audited against backend/learnovax/*.py so the UI renders without surprises.

// ---------- Search Agent ----------
export interface SearchAgentResponse {
  engagement_id: string;
  vertical: string;                       // automotive | medical | fintech | industrial-iot | general-saas
  vertical_standards_hint: string[];
  company_url: string;
  skills: Array<{ skill: string; category: string; status: string }>;
  total_skills: number;
  pii_redactions: number;
}

// ---------- Seeding Agent ----------
export interface SeedingAgentResponse {
  engagement_id: string;
  vertical: string;
  source_url: string;
  summary: {
    total_documents: number;
    total_tasks: number;
    by_type: Record<string, number>;
    by_issue_type: Record<string, number>;
    synthesis_sources: Record<string, number>;
    fallback_count: number;
    diagrams_generated: number;
    tts_scripts_generated: number;
    vertical_floor_addressed: number;
    admin_provisioned: boolean;
  };
  kb_manifest: {
    documents: Array<{
      doc_id: string;
      type: string;
      title: string;
      source_url: string;
      synth_source: string;
      persona_relevance: Record<string, number>;
      has_mermaid: boolean;
      filename?: string;
    }>;
    tasks: Array<{
      task_id: string;
      issue_type: string;     // Bug | Story | Epic
      title: string;
      status: string;
      priority: string;
      labels: string[];
      must_address: string | null;
      synth_source: string;
      persona_relevance: Record<string, number>;
    }>;
  };
  connection_vault: {
    jira:       ConnectionConfig;
    github:     ConnectionConfig;
    confluence: ConnectionConfig;
    jenkins:    ConnectionConfig;
  };
  admin: { username: string; email: string; notification_prefs: string } | null;
}

export interface ConnectionConfig {
  service: string;
  base_url: string;
  status: string;            // SIMULATED | LIVE
  auth_kind: string;         // Bearer | OAuth2 | etc.
  credentials: Record<string, string>;
  setup_steps: string[];
}

// ---------- Pathway Agent ----------
export type PathwayMode = "Read" | "Listen" | "Practice" | "Quiz" | "Checkpoint";
export type PathwayKind = "document" | "task" | "assessment" | "buddy_review";

export interface PathwayEntry {
  entry_id: string;
  week: number;
  title: string;
  mode: PathwayMode;
  kind: PathwayKind;
  ref_id: string;
  rationale: string;
  required: boolean;
}

export interface PathwayAgentResponse {
  pathway_id: string;
  engagement_id: string;
  engineer_name: string;
  engineer_persona: string | null;
  created_at: string;
  current_week: number;
  summary: {
    total_resource_count: number;
    sla_compliance_score: number;
    buddy_review_count: number;
    skill_gap_count: number;
    mode_counts: Record<string, number>;
    week_entry_counts: Record<string, number>;
    has_first_assessment_pinned: boolean;
  };
  weeks: Record<string, PathwayEntry[]>;   // keys: "1" | "2" | "3" | "4"
  buddy_reviews: Array<{ entry_id: string; week: number; title: string }>;
}

// ---------- KB Chat Agent ----------
export interface KBChatResponse {
  answer_id: string;
  engagement_id: string;
  question: string;
  answer: string;
  citations: Array<{ id: string; type: string; title: string }>;
  suggestion: string | null;
  confidence: number;
  inference: {
    source: "ollama" | "claude_refinement";
    latency_ms: number;
    refinement_reason: string | null;
  };
  retrieval: {
    total_hits: number;
    documents_returned: number;
    tasks_returned: number;
    detected_standards: string[];
    explicit_ids: string[];
  };
}

// ---------- Assessment Agent ----------
export interface AssessmentMCQ {
  question: string;
  options: { A: string; B: string; C: string; D: string };
  correct: "A" | "B" | "C" | "D";
  explanation: string;
  difficulty: "High" | "Medium" | "Low";
  multi_hop: boolean;
  source_ids: string[];
  edited_by_admin?: boolean;
}

export interface DebugTask {
  title: string;
  language: string;
  snippet: string;
  flaw_description: string;
  suggested_fix: string;
  difficulty: "High" | "Medium" | "Low";
  source_ids: string[];
  edited_by_admin?: boolean;
}

export interface AssessmentResponse {
  assessment_id: string;
  engagement_id: string;
  engineer_name: string;
  persona: string;
  difficulty: "High" | "Medium" | "Low";
  status: "DRAFT" | "PENDING" | "ACTIVE" | "OVERDUE";
  pending_since: string;
  review_deadline: string;
  summary: {
    mcq_count: number;
    debug_task_count: number;
    multi_hop_count: number;
    multi_hop_floor_met: boolean;
    synth_source: "ollama" | "claude_fallback";
    synth_latency_ms: number;
    fallback_reason: string | null;
    seed_documents: number;
    seed_tasks: number;
    skill_gap_count: number;
  };
  questions: { mcqs: AssessmentMCQ[]; debug_tasks: DebugTask[] };
  question_source_ids: string[];
  sla_notification: {
    notification_id?: string; status: string;
    email?: string; assessment_id?: string;
    deadline?: string; reason?: string; error?: string;
  } | null;
  admin: { username: string | null; email: string | null } | null;
}

// ---------- Buddy Agent ----------
export interface BuddyMilestone {
  entry_id: string;
  week: number;
  title: string;
  status: "PENDING" | "ACTIVE";
  pending_since: string | null;
  approved_at: string | null;
  approved_by: string | null;
  buddy_comment: string | null;
}

export interface BuddyMilestonesResponse {
  pathway_id: string;
  engineer_name: string;
  current_week: number;
  next_milestone_week: number | null;
  milestones: BuddyMilestone[];
  pathway_summary: {
    total_resource_count: number | null;
    sla_compliance_score: number | null;
  };
}

export interface BuddyApprovalResponse {
  pathway_id: string;
  engineer_name: string;
  approved_week: number;
  previous_current_week: number;
  new_current_week: number;
  milestone_entry_id: string;
  approved_by: string;
  approved_at: string;
  buddy_comment: string;
  approval_latency_seconds: number;
  next_unlock_date: string;
  is_final_milestone: boolean;
  sla_compliance_score: number;
}

// ---------- Feedback Agent / Content Health ----------
export interface KnowledgeGap {
  gap_id: string;
  gap_kind: string;
  severity_score: number;
  summary: string;
  suggested_fix: string;
  evidence_event_ids: string;     // stringified JSON array
  created_at: string;
  status: string;
  anchor_doc_id: string | null;
  anchor_role: string | null;
}

export interface ContentHealthResponse {
  engagement_id: string;
  gap_count: number;
  gaps: KnowledgeGap[];
}

// ---------- Observability log records ----------
// Free shape — agent_activity.log carries arbitrary structured records.
export type LogRecord = Record<string, unknown> & {
  agent?: string;
  direction?: "ingress" | "egress" | "event";
  event?: string;
  engagement_id?: string;
  timestamp?: string;
};

export interface LogTailResponse {
  records: LogRecord[];
  total_returned: number;
  log_path: string;
}

// ---------- Media Agent ----------
export interface MediaAgentResponse {
  engagement_id: string;
  voice: string;
  audio_dir: string;
  summary: {
    total_scripts: number;
    cache_hits: number;
    synthesized: number;
    failures: number;
    total_duration_seconds: number;
    total_api_latency_ms: number;
    providers_used: Record<string, number>;
  };
  media_manifest: Array<{
    doc_id: string; title: string; audio_path: string;
    cache_hit: boolean; provider: string; voice: string;
    duration_seconds: number; api_latency_ms: number;
    bytes_written: number; error?: string;
  }>;
}
