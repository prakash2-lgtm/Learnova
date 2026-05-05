"use client";

import { createContext, useContext, useEffect, useState } from "react";

interface EngagementCtx {
  engagementId: string;
  engineerName: string;
  setEngagementId: (s: string) => void;
  setEngineerName: (s: string) => void;
}

const Ctx = createContext<EngagementCtx | null>(null);

const KEY_ENG = "lx.engagement_id";
const KEY_ENGINEER = "lx.engineer_name";

export function EngagementProvider({ children }: { children: React.ReactNode }) {
  const [engagementId, setEngagementIdState] = useState<string>("");
  const [engineerName, setEngineerNameState] = useState<string>("");

  // Hydrate from localStorage on first render
  useEffect(() => {
    if (typeof window === "undefined") return;
    setEngagementIdState(localStorage.getItem(KEY_ENG) || "");
    setEngineerNameState(localStorage.getItem(KEY_ENGINEER) || "");
  }, []);

  const setEngagementId = (s: string) => {
    setEngagementIdState(s);
    if (typeof window !== "undefined") localStorage.setItem(KEY_ENG, s);
  };
  const setEngineerName = (s: string) => {
    setEngineerNameState(s);
    if (typeof window !== "undefined") localStorage.setItem(KEY_ENGINEER, s);
  };

  return (
    <Ctx.Provider value={{ engagementId, engineerName, setEngagementId, setEngineerName }}>
      {children}
    </Ctx.Provider>
  );
}

export function useEngagement() {
  const ctx = useContext(Ctx);
  if (!ctx) throw new Error("useEngagement must be used inside <EngagementProvider>");
  return ctx;
}
