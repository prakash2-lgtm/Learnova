"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { useEngagement } from "@/lib/engagement";

const NAV = [
  { href: "/",              label: "Config",         hint: "Search + Seeding" },
  { href: "/pathway",       label: "Pathway",        hint: "4-week timeline + KB Chat" },
  { href: "/assessment",    label: "Assessments",    hint: "MCQs + debug tasks" },
  { href: "/buddy",         label: "Buddy Dashboard", hint: "Milestones + SLA" },
  { href: "/content-health", label: "Content Health", hint: "Knowledge gaps" },
  { href: "/observability", label: "Observability",  hint: "Live log tail" },
];

export default function Sidebar() {
  const pathname = usePathname();
  const { engagementId, engineerName } = useEngagement();

  return (
    <aside className="flex w-64 shrink-0 flex-col border-r border-slate-200 bg-white">
      <div className="border-b border-slate-200 px-5 py-4">
        <Link href="/" className="block">
          <div className="flex items-center gap-2">
            <div className="h-8 w-8 rounded-md bg-brand-600 text-white grid place-items-center text-sm font-bold">L</div>
            <div>
              <div className="text-sm font-bold tracking-tight text-slate-900">LearnovaX</div>
              <div className="text-[10px] uppercase text-slate-500 tracking-widest">Agent Console</div>
            </div>
          </div>
        </Link>
      </div>

      <nav className="flex-1 px-3 py-4">
        {NAV.map((item) => {
          const active = pathname === item.href;
          return (
            <Link
              key={item.href}
              href={item.href}
              className={`mb-1 block rounded-md px-3 py-2 text-sm transition ${
                active
                  ? "bg-brand-50 text-brand-700 font-semibold"
                  : "text-slate-700 hover:bg-slate-100"
              }`}
            >
              <div>{item.label}</div>
              <div className="text-xs text-slate-500 font-normal">{item.hint}</div>
            </Link>
          );
        })}
      </nav>

      <div className="border-t border-slate-200 px-4 py-3 text-xs">
        <div className="text-slate-500 uppercase tracking-widest mb-1">Engagement</div>
        <div className="text-slate-900 font-mono truncate">
          {engagementId || <span className="text-slate-400">— not set —</span>}
        </div>
        {engineerName && (
          <>
            <div className="text-slate-500 uppercase tracking-widest mt-2 mb-1">Engineer</div>
            <div className="text-slate-900 truncate">{engineerName}</div>
          </>
        )}
      </div>
    </aside>
  );
}
