import {
  AgentName,
  AgentRunStatus,
  CriticScoreEvent,
  DoneEvent,
  RetryEvent,
  SourcesEvent,
} from "@/lib/api";

export type NavSection = "home" | "research" | "evaluations" | "documents";
export type ResultTab = "answer" | "sources" | "traces" | "evaluation";

export interface AgentRowState {
  status: AgentRunStatus;
  latency_ms: number | null;
}

export interface AgentTraceRecord {
  agent: AgentName;
  label: string;
  status: AgentRunStatus;
  latency_ms: number | null;
  inputSummary: string;
  outputSummary: string;
  error?: string | null;
}

export interface RecentResearchSession {
  id: string;
  query: string;
  answer: string;
  agents: Record<AgentName, AgentRowState>;
  criticScore: CriticScoreEvent | null;
  retryHistory: RetryEvent[];
  sources: SourcesEvent | null;
  doneInfo: DoneEvent | null;
  pipelineError: string | null;
  createdAt: string;
}

export function formatDuration(
  ms: number | null | undefined,
  preferOneDecimal = false
): string {
  if (ms === null || ms === undefined) return "—";
  if (ms < 1000) return `${Math.round(ms)}ms`;
  const secs = ms / 1000;
  if (preferOneDecimal || secs >= 10) {
    return `${secs.toFixed(1)}s`;
  }
  return `${secs.toFixed(2)}s`;
}

export const INITIAL_AGENTS: Record<AgentName, AgentRowState> = {
  search: { status: "idle", latency_ms: null },
  reader: { status: "idle", latency_ms: null },
  critic: { status: "idle", latency_ms: null },
  synthesizer: { status: "idle", latency_ms: null },
};

const RECENT_SESSIONS_KEY = "research_recent_sessions_v1";

export function loadRecentSessions(): RecentResearchSession[] {
  if (typeof window === "undefined") return [];
  try {
    const raw = window.sessionStorage.getItem(RECENT_SESSIONS_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    return Array.isArray(parsed) ? (parsed as RecentResearchSession[]) : [];
  } catch {
    return [];
  }
}

export function saveRecentSessions(items: RecentResearchSession[]): void {
  if (typeof window === "undefined") return;
  try {
    window.sessionStorage.setItem(
      RECENT_SESSIONS_KEY,
      JSON.stringify(items.slice(0, 15))
    );
  } catch {
    // Ignore storage quota errors
  }
}
