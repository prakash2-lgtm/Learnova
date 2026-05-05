"use client";

import { useState } from "react";
import {
  Badge, Button, Card, CardBody, CardHeader, EmptyState,
  FormField, TextArea, TextInput,
} from "@/components/ui";
import {
  publishAssessment, runAssessment, updateAssessmentQuestion, ApiError,
} from "@/lib/api";
import { useEngagement } from "@/lib/engagement";
import type { AssessmentMCQ, AssessmentResponse, DebugTask } from "@/lib/types";

export default function AssessmentPage() {
  const { engagementId, engineerName } = useEngagement();
  const [generating, setGenerating] = useState(false);
  const [assessment, setAssessment] = useState<AssessmentResponse | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const [answers, setAnswers] = useState<Record<number, string>>({});
  const [showAnswers, setShowAnswers] = useState(false);

  const onGenerate = async () => {
    setErr(null); setGenerating(true); setAnswers({}); setShowAnswers(false);
    try {
      setAssessment(await runAssessment({
        engagement_id: engagementId, engineer_name: engineerName,
      }));
    } catch (e) {
      setErr(e instanceof ApiError ? e.message : String(e));
    } finally { setGenerating(false); }
  };

  const onPublish = async () => {
    if (!assessment) return;
    try {
      const r = await publishAssessment({
        engagement_id: engagementId, assessment_id: assessment.assessment_id,
      });
      setAssessment({ ...assessment, status: r.status as AssessmentResponse["status"] });
    } catch (e) {
      alert(e instanceof Error ? e.message : String(e));
    }
  };

  if (!engagementId || !engineerName) {
    return (
      <Card><CardBody>
        <EmptyState title="Set engagement + engineer first"
          description="Configure those on the Config page to generate an assessment." />
      </CardBody></Card>
    );
  }

  const score = assessment && showAnswers
    ? assessment.questions.mcqs.reduce((acc, q, i) =>
        acc + (answers[i] === q.correct ? 1 : 0), 0)
    : 0;

  return (
    <div className="space-y-6">
      <div className="flex items-end justify-between">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-slate-900">
            Assessment Center
          </h1>
          <p className="text-slate-600 text-sm mt-1">
            10 MCQs + 2 Logic Debugging tasks. Multi-hop floor enforced (≥3 questions
            cite both a Document and a Task).
          </p>
        </div>
        <Button onClick={onGenerate} loading={generating}>
          {assessment ? "Generate New Assessment" : "Generate Assessment"}
        </Button>
      </div>

      {err && <div className="rounded-md bg-red-50 px-3 py-2 text-sm text-red-700">{err}</div>}

      {assessment && (
        <>
          <AssessmentSummary a={assessment} onPublish={onPublish} />
          <Card>
            <CardHeader title="MCQs"
              description="Click an option, then 'Reveal Answers' to see the correct ones and explanations." />
            <CardBody>
              <div className="space-y-5">
                {assessment.questions.mcqs.map((q, i) => (
                  <MCQItem
                    key={i} index={i} q={q}
                    selected={answers[i]}
                    onSelect={(v) => setAnswers((a) => ({ ...a, [i]: v }))}
                    revealed={showAnswers}
                    engagementId={engagementId}
                    assessmentId={assessment.assessment_id}
                    onEdited={(updated) => {
                      const mcqs = [...assessment.questions.mcqs];
                      mcqs[i] = { ...mcqs[i], ...updated } as AssessmentMCQ;
                      setAssessment({
                        ...assessment,
                        questions: { ...assessment.questions, mcqs },
                      });
                    }}
                  />
                ))}
              </div>
              <div className="mt-5 flex items-center justify-between border-t border-slate-200 pt-4">
                <Button variant="secondary" onClick={() => setShowAnswers(true)}
                        disabled={showAnswers}>
                  Reveal Answers
                </Button>
                {showAnswers && (
                  <div className="text-sm">
                    Score:{" "}
                    <span className="font-bold text-brand-700">
                      {score} / {assessment.questions.mcqs.length}
                    </span>
                  </div>
                )}
              </div>
            </CardBody>
          </Card>

          <Card>
            <CardHeader title="Logic Debugging" description="Find the flaw. Suggest a fix." />
            <CardBody>
              <div className="space-y-5">
                {assessment.questions.debug_tasks.map((t, i) => (
                  <DebugItem
                    key={i} index={i} t={t} revealed={showAnswers}
                    engagementId={engagementId}
                    assessmentId={assessment.assessment_id}
                    onEdited={(updated) => {
                      const dt = [...assessment.questions.debug_tasks];
                      dt[i] = { ...dt[i], ...updated } as DebugTask;
                      setAssessment({
                        ...assessment,
                        questions: { ...assessment.questions, debug_tasks: dt },
                      });
                    }}
                  />
                ))}
              </div>
            </CardBody>
          </Card>
        </>
      )}
    </div>
  );
}

function AssessmentSummary({ a, onPublish }: {
  a: AssessmentResponse; onPublish: () => void;
}) {
  return (
    <Card>
      <CardBody>
        <div className="grid grid-cols-6 gap-3">
          <Stat label="Status" value={
            <Badge color={a.status === "ACTIVE" ? "green" : a.status === "PENDING" ? "amber" : "slate"}>
              {a.status}
            </Badge>
          } />
          <Stat label="Persona" value={a.persona} />
          <Stat label="Difficulty" value={a.difficulty} />
          <Stat label="MCQs" value={a.summary.mcq_count} />
          <Stat label="Multi-hop" value={
            <span>
              {a.summary.multi_hop_count}
              <Badge color={a.summary.multi_hop_floor_met ? "green" : "red"}>
                floor {a.summary.multi_hop_floor_met ? "met" : "missed"}
              </Badge>
            </span>
          } />
          <Stat label="LLM" value={
            <Badge color={a.summary.synth_source === "ollama" ? "blue" : "purple"}>
              {a.summary.synth_source}
            </Badge>
          } />
        </div>

        <div className="mt-3 flex items-center justify-between border-t border-slate-200 pt-3">
          <div className="text-xs text-slate-500">
            Review deadline: <span className="font-mono">{a.review_deadline}</span>
          </div>
          {a.status === "PENDING" && (
            <Button onClick={onPublish}>Publish (PENDING → ACTIVE)</Button>
          )}
        </div>

        {a.question_source_ids.length > 0 && (
          <div className="mt-3 pt-3 border-t border-slate-200">
            <div className="text-[10px] uppercase tracking-widest text-slate-500 mb-1">
              question_source_ids — full traceability
            </div>
            <div className="flex flex-wrap gap-1.5">
              {a.question_source_ids.map((id) => (
                <Badge key={id} color="blue">{id}</Badge>
              ))}
            </div>
          </div>
        )}
      </CardBody>
    </Card>
  );
}

function Stat({ label, value }: { label: string; value: React.ReactNode }) {
  return (
    <div className="rounded-md border border-slate-200 px-3 py-2">
      <div className="text-xs text-slate-500 uppercase tracking-widest">{label}</div>
      <div className="text-sm font-semibold text-slate-900 truncate">{value}</div>
    </div>
  );
}

// ============================================================ MCQ

function MCQItem({
  index, q, selected, onSelect, revealed,
  engagementId, assessmentId, onEdited,
}: {
  index: number; q: AssessmentMCQ;
  selected: string | undefined; onSelect: (v: string) => void; revealed: boolean;
  engagementId: string; assessmentId: string;
  onEdited: (updated: Partial<AssessmentMCQ>) => void;
}) {
  const [editing, setEditing] = useState(false);
  return (
    <div className="rounded-md border border-slate-200 p-4">
      <div className="flex items-start justify-between gap-3 mb-2">
        <div className="text-sm font-medium text-slate-900">
          {index + 1}. {q.question}
          {q.edited_by_admin && <Badge color="purple">edited</Badge>}
        </div>
        <div className="flex items-center gap-2 shrink-0">
          {q.multi_hop && <Badge color="amber">multi-hop</Badge>}
          <Badge color={q.difficulty === "High" ? "red" : q.difficulty === "Medium" ? "amber" : "green"}>
            {q.difficulty}
          </Badge>
          <Button variant="ghost" onClick={() => setEditing(!editing)}>
            {editing ? "Cancel" : "Edit"}
          </Button>
        </div>
      </div>

      {editing ? (
        <MCQEditor
          q={q} engagementId={engagementId} assessmentId={assessmentId} index={index}
          onDone={(updated) => { onEdited(updated); setEditing(false); }}
        />
      ) : (
        <>
          <div className="space-y-1.5">
            {(["A", "B", "C", "D"] as const).map((letter) => {
              const isCorrect = revealed && q.correct === letter;
              const isWrong = revealed && selected === letter && q.correct !== letter;
              return (
                <label
                  key={letter}
                  className={`flex items-start gap-2 rounded-md border px-3 py-1.5 text-sm cursor-pointer transition ${
                    isCorrect ? "border-green-400 bg-green-50" :
                    isWrong   ? "border-red-400 bg-red-50" :
                    selected === letter ? "border-brand-400 bg-brand-50" :
                    "border-slate-200 hover:bg-slate-50"
                  }`}
                >
                  <input type="radio" name={`mcq-${index}`} value={letter}
                         checked={selected === letter}
                         onChange={() => onSelect(letter)} />
                  <span className="font-mono text-xs text-slate-500 mt-0.5">{letter}.</span>
                  <span>{q.options[letter]}</span>
                </label>
              );
            })}
          </div>
          {revealed && (
            <div className="mt-2 rounded-md bg-slate-50 px-3 py-2 text-sm text-slate-700">
              <span className="font-semibold">Explanation:</span> {q.explanation}
            </div>
          )}
          {q.source_ids.length > 0 && (
            <div className="mt-2 flex flex-wrap items-center gap-1.5">
              <span className="text-[10px] uppercase tracking-widest text-slate-500">sources</span>
              {q.source_ids.map((id) => <Badge key={id} color="blue">{id}</Badge>)}
            </div>
          )}
        </>
      )}
    </div>
  );
}

function MCQEditor({
  q, engagementId, assessmentId, index, onDone,
}: {
  q: AssessmentMCQ; engagementId: string; assessmentId: string; index: number;
  onDone: (updated: Partial<AssessmentMCQ>) => void;
}) {
  const [question, setQuestion] = useState(q.question);
  const [options, setOptions] = useState(q.options);
  const [correct, setCorrect] = useState(q.correct);
  const [explanation, setExplanation] = useState(q.explanation);
  const [saving, setSaving] = useState(false);

  const onSave = async () => {
    setSaving(true);
    try {
      await updateAssessmentQuestion({
        engagement_id: engagementId, assessment_id: assessmentId,
        question_kind: "mcq", index,
        updates: { question, options, correct, explanation },
      });
      onDone({ question, options, correct, explanation, edited_by_admin: true });
    } catch (e) {
      alert(e instanceof Error ? e.message : String(e));
    } finally { setSaving(false); }
  };

  return (
    <div className="space-y-2">
      <FormField label="Question">
        <TextArea value={question} onChange={(e) => setQuestion(e.target.value)} rows={2} />
      </FormField>
      {(["A", "B", "C", "D"] as const).map((L) => (
        <FormField key={L} label={`Option ${L}`}>
          <TextInput value={options[L]} onChange={(e) =>
            setOptions((o) => ({ ...o, [L]: e.target.value }))} />
        </FormField>
      ))}
      <FormField label="Correct answer">
        <select className="block w-full rounded-md border border-slate-300 bg-white px-3 py-2 text-sm"
                value={correct} onChange={(e) => setCorrect(e.target.value as "A" | "B" | "C" | "D")}>
          {(["A", "B", "C", "D"] as const).map((L) => (
            <option key={L} value={L}>{L}</option>
          ))}
        </select>
      </FormField>
      <FormField label="Explanation">
        <TextArea value={explanation} onChange={(e) => setExplanation(e.target.value)} rows={2} />
      </FormField>
      <Button onClick={onSave} loading={saving}>Save</Button>
    </div>
  );
}

// ============================================================ Debug

function DebugItem({
  index, t, revealed, engagementId, assessmentId, onEdited,
}: {
  index: number; t: DebugTask; revealed: boolean;
  engagementId: string; assessmentId: string;
  onEdited: (updated: Partial<DebugTask>) => void;
}) {
  const [editing, setEditing] = useState(false);
  const [draftFix, setDraftFix] = useState("");

  return (
    <div className="rounded-md border border-slate-200 p-4">
      <div className="flex items-start justify-between gap-3 mb-2">
        <div className="text-sm font-medium">{index + 1}. {t.title}</div>
        <div className="flex items-center gap-2">
          <Badge color="purple">{t.language}</Badge>
          <Badge color={t.difficulty === "High" ? "red" : "amber"}>{t.difficulty}</Badge>
          {t.edited_by_admin && <Badge color="purple">edited</Badge>}
          <Button variant="ghost" onClick={() => setEditing(!editing)}>
            {editing ? "Cancel" : "Edit"}
          </Button>
        </div>
      </div>

      {editing ? (
        <DebugEditor
          t={t} engagementId={engagementId} assessmentId={assessmentId} index={index}
          onDone={(updated) => { onEdited(updated); setEditing(false); }}
        />
      ) : (
        <>
          <pre className="rounded-md bg-slate-900 text-slate-100 p-3 text-xs font-mono overflow-x-auto">
            <code>{t.snippet}</code>
          </pre>
          <FormField label="Your suggested fix">
            <TextArea rows={3} value={draftFix} onChange={(e) => setDraftFix(e.target.value)}
                      placeholder="What's broken, and what would you change?" />
          </FormField>
          {revealed && (
            <div className="mt-2 rounded-md bg-amber-50 px-3 py-2 text-sm text-amber-900">
              <div><span className="font-semibold">Flaw:</span> {t.flaw_description}</div>
              <div><span className="font-semibold">Fix:</span> {t.suggested_fix}</div>
            </div>
          )}
          {t.source_ids.length > 0 && (
            <div className="mt-2 flex flex-wrap items-center gap-1.5">
              <span className="text-[10px] uppercase tracking-widest text-slate-500">sources</span>
              {t.source_ids.map((id) => <Badge key={id} color="blue">{id}</Badge>)}
            </div>
          )}
        </>
      )}
    </div>
  );
}

function DebugEditor({
  t, engagementId, assessmentId, index, onDone,
}: {
  t: DebugTask; engagementId: string; assessmentId: string; index: number;
  onDone: (updated: Partial<DebugTask>) => void;
}) {
  const [title, setTitle] = useState(t.title);
  const [snippet, setSnippet] = useState(t.snippet);
  const [flaw, setFlaw] = useState(t.flaw_description);
  const [fix, setFix] = useState(t.suggested_fix);
  const [saving, setSaving] = useState(false);

  const onSave = async () => {
    setSaving(true);
    try {
      await updateAssessmentQuestion({
        engagement_id: engagementId, assessment_id: assessmentId,
        question_kind: "debug_task", index,
        updates: { title, snippet, flaw_description: flaw, suggested_fix: fix },
      });
      onDone({ title, snippet, flaw_description: flaw, suggested_fix: fix,
               edited_by_admin: true });
    } catch (e) {
      alert(e instanceof Error ? e.message : String(e));
    } finally { setSaving(false); }
  };

  return (
    <div className="space-y-2">
      <FormField label="Title"><TextInput value={title} onChange={(e) => setTitle(e.target.value)} /></FormField>
      <FormField label="Snippet">
        <TextArea rows={6} className="font-mono text-xs"
                  value={snippet} onChange={(e) => setSnippet(e.target.value)} />
      </FormField>
      <FormField label="Flaw description">
        <TextArea rows={2} value={flaw} onChange={(e) => setFlaw(e.target.value)} />
      </FormField>
      <FormField label="Suggested fix">
        <TextArea rows={2} value={fix} onChange={(e) => setFix(e.target.value)} />
      </FormField>
      <Button onClick={onSave} loading={saving}>Save</Button>
    </div>
  );
}
