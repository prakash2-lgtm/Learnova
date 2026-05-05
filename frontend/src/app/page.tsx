"use client";

import { useState } from "react";
import {
  Badge, Button, Card, CardBody, CardHeader, EmptyState,
  FormField, TextInput, TextArea,
} from "@/components/ui";
import { runSearch, runSeeding, ApiError } from "@/lib/api";
import { useEngagement } from "@/lib/engagement";
import type { SearchAgentResponse, SeedingAgentResponse } from "@/lib/types";

export default function ConfigPage() {
  const { engagementId, engineerName, setEngagementId, setEngineerName } = useEngagement();

  // ---- Search Agent state ----
  const [companyUrl, setCompanyUrl] = useState("https://www.cognite.com");
  const [searchLoading, setSearchLoading] = useState(false);
  const [searchResult, setSearchResult] = useState<SearchAgentResponse | null>(null);
  const [searchError, setSearchError] = useState<string | null>(null);

  // ---- Seeding Agent state ----
  const [vertical, setVertical] = useState<string>("automotive");
  const [crawlText, setCrawlText] = useState("");
  const [adminEmail, setAdminEmail] = useState("");
  const [seedLoading, setSeedLoading] = useState(false);
  const [seedResult, setSeedResult] = useState<SeedingAgentResponse | null>(null);
  const [seedError, setSeedError] = useState<string | null>(null);

  const onRunSearch = async () => {
    setSearchError(null); setSearchLoading(true); setSearchResult(null);
    try {
      const r = await runSearch({ engagement_id: engagementId, company_url: companyUrl });
      setSearchResult(r);
      // Auto-fill seeding form from search output
      if (r.vertical) setVertical(r.vertical);
    } catch (e) {
      setSearchError(e instanceof ApiError ? e.message : String(e));
    } finally { setSearchLoading(false); }
  };

  const onRunSeeding = async () => {
    setSeedError(null); setSeedLoading(true); setSeedResult(null);
    try {
      const r = await runSeeding({
        engagement_id: engagementId,
        vertical,
        crawl_text: crawlText || undefined,
        source_url: companyUrl,
        admin_email_hint: adminEmail || undefined,
      });
      setSeedResult(r);
    } catch (e) {
      setSeedError(e instanceof ApiError ? e.message : String(e));
    } finally { setSeedLoading(false); }
  };

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold tracking-tight text-slate-900">Engagement Config</h1>
        <p className="text-slate-600 text-sm mt-1">
          Kick off the Search Agent (vertical detection + skill mining) and Seeding Agent
          (KB synthesis + SDLC artifacts), and provision the default Admin (Buddy_01) for HITL.
        </p>
      </div>

      {/* Engagement identity card */}
      <Card>
        <CardHeader title="Engagement Identity"
                    description="Used by every agent to scope the per-engagement graph (one DB per engagement_id)." />
        <CardBody>
          <div className="grid grid-cols-2 gap-4">
            <FormField label="Engagement ID" hint='Stable identifier; e.g. "cognite-pilot-001".'>
              <TextInput value={engagementId} onChange={(e) => setEngagementId(e.target.value)}
                         placeholder="cognite-pilot-001" />
            </FormField>
            <FormField label="Engineer Name" hint="The person being onboarded; lookups key off this.">
              <TextInput value={engineerName} onChange={(e) => setEngineerName(e.target.value)}
                         placeholder="Alice" />
            </FormField>
          </div>
        </CardBody>
      </Card>

      {/* Search Agent */}
      <Card>
        <CardHeader title="Search Agent"
                    description="Crawls a company URL, detects the vertical, and mines required skills." />
        <CardBody>
          <FormField label="Company URL">
            <TextInput value={companyUrl} onChange={(e) => setCompanyUrl(e.target.value)} />
          </FormField>
          <Button onClick={onRunSearch} loading={searchLoading} disabled={!engagementId || !companyUrl}>
            Run Search Agent
          </Button>
          {searchError && (
            <div className="mt-3 rounded-md bg-red-50 px-3 py-2 text-sm text-red-700">{searchError}</div>
          )}

          {searchResult && (
            <div className="mt-5 grid grid-cols-3 gap-3">
              <Stat label="Vertical" value={searchResult.vertical} />
              <Stat label="Skills mined" value={searchResult.total_skills} />
              <Stat label="PII redactions" value={searchResult.pii_redactions} />
              <div className="col-span-3">
                <div className="text-xs text-slate-500 uppercase tracking-widest mb-2">
                  Vertical Standards Hint
                </div>
                <div className="flex flex-wrap gap-2">
                  {searchResult.vertical_standards_hint.map((s) => (
                    <Badge key={s} color="blue">{s}</Badge>
                  ))}
                </div>
              </div>
              <div className="col-span-3">
                <div className="text-xs text-slate-500 uppercase tracking-widest mb-2">
                  Sample skills (first 12)
                </div>
                <div className="flex flex-wrap gap-1.5">
                  {searchResult.skills.slice(0, 12).map((s, i) => (
                    <Badge key={i}>{s.skill}</Badge>
                  ))}
                </div>
              </div>
            </div>
          )}
        </CardBody>
      </Card>

      {/* Seeding Agent */}
      <Card>
        <CardHeader title="Seeding Agent"
                    description="Synthesizes 30 docs + 13 Jira tickets + 4 TTS scripts; provisions default Admin." />
        <CardBody>
          <div className="grid grid-cols-2 gap-4">
            <FormField label="Vertical" hint="Drives which compliance standards land in the KB.">
              <select value={vertical} onChange={(e) => setVertical(e.target.value)}
                      className="block w-full rounded-md border border-slate-300 bg-white px-3 py-2 text-sm">
                <option value="automotive">automotive</option>
                <option value="medical">medical</option>
                <option value="fintech">fintech</option>
                <option value="industrial-iot">industrial-iot</option>
                <option value="general-saas">general-saas</option>
              </select>
            </FormField>
            <FormField label="Admin email hint" hint="SLA notifications go here (default placeholder otherwise).">
              <TextInput value={adminEmail} onChange={(e) => setAdminEmail(e.target.value)}
                         placeholder="ops-lead@example.com" />
            </FormField>
          </div>
          <FormField label="Crawl text"
                     hint="Optional. Paste raw context for the LLM if you didn't run Search first.">
            <TextArea rows={4} value={crawlText} onChange={(e) => setCrawlText(e.target.value)} />
          </FormField>
          <Button onClick={onRunSeeding} loading={seedLoading} disabled={!engagementId}>
            Run Seeding Agent
          </Button>
          {seedError && (
            <div className="mt-3 rounded-md bg-red-50 px-3 py-2 text-sm text-red-700">{seedError}</div>
          )}

          {seedResult && (
            <div className="mt-5 space-y-4">
              <div className="grid grid-cols-4 gap-3">
                <Stat label="Documents" value={seedResult.summary.total_documents} />
                <Stat label="Jira tasks" value={seedResult.summary.total_tasks} />
                <Stat label="Diagrams" value={seedResult.summary.diagrams_generated} />
                <Stat label="TTS scripts" value={seedResult.summary.tts_scripts_generated} />
              </div>
              {seedResult.admin && (
                <Card className="bg-green-50 border-green-200">
                  <CardBody>
                    <div className="text-xs text-green-700 uppercase tracking-widest mb-1">
                      Default Admin Provisioned
                    </div>
                    <div className="font-mono text-sm text-slate-900">
                      {seedResult.admin.username} &middot; {seedResult.admin.email}
                    </div>
                  </CardBody>
                </Card>
              )}
              <ConnectionVault vault={seedResult.connection_vault} />
            </div>
          )}
        </CardBody>
      </Card>
    </div>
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

function ConnectionVault({ vault }: { vault: SeedingAgentResponse["connection_vault"] }) {
  const services = Object.entries(vault) as Array<[string, SeedingAgentResponse["connection_vault"]["jira"]]>;
  return (
    <Card>
      <CardHeader title="Connection Vault"
                  description="Per-engagement integration credentials (currently SIMULATED placeholders)." />
      <CardBody>
        <div className="grid grid-cols-2 gap-3">
          {services.map(([name, conn]) => (
            <div key={name} className="rounded-md border border-slate-200 p-3">
              <div className="flex items-center justify-between">
                <div className="text-sm font-semibold capitalize">{name}</div>
                <Badge color={conn.status === "LIVE" ? "green" : "amber"}>{conn.status}</Badge>
              </div>
              <div className="text-xs text-slate-500 font-mono mt-1 truncate">{conn.base_url}</div>
              <div className="text-xs text-slate-500 mt-1">Auth: {conn.auth_kind}</div>
            </div>
          ))}
        </div>
      </CardBody>
    </Card>
  );
}
