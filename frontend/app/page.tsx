"use client";

<<<<<<< HEAD
import { useCallback, useEffect, useRef, useState } from "react";
import {
  AlertTriangle,
  ArrowRight,
  Loader2,
  Menu,
  Search,
  X,
} from "lucide-react";
import { CriticScorecard } from "@/components/CriticScorecard";
import { DocumentUpload } from "@/components/DocumentUpload";
import { EvaluationView } from "@/components/EvaluationView";
import { ExecutionStrip } from "@/components/ExecutionStrip";
import { ExecutionWaterfall } from "@/components/ExecutionWaterfall";
import { HexagonLogo } from "@/components/HexagonLogo";
import { HomeView } from "@/components/HomeView";
import { ResearchResultsPanel } from "@/components/ResearchResultsPanel";
import { Sidebar } from "@/components/Sidebar";
=======
import { useCallback, useEffect, useState } from "react";
import { AlertTriangle, Eye, EyeOff, KeyRound, Loader2, Search } from "lucide-react";
import { AnswerPanel } from "@/components/AnswerPanel";
import { CriticScorecard } from "@/components/CriticScorecard";
import { DocumentUpload } from "@/components/DocumentUpload";
import { EvaluationView } from "@/components/EvaluationView";
import { AgentRowState, ExecutionStrip } from "@/components/ExecutionStrip";
import { ExecutionWaterfall } from "@/components/ExecutionWaterfall";
import { HexagonLogo } from "@/components/HexagonLogo";
>>>>>>> hf/main
import { ToastContainer } from "@/components/ToastContainer";
import {
  AgentName,
  CriticScoreEvent,
  DoneEvent,
<<<<<<< HEAD
  HealthResponse,
=======
>>>>>>> hf/main
  IndexStats,
  RetryEvent,
  SourcesEvent,
  ToastItem,
<<<<<<< HEAD
  getHealth,
=======
>>>>>>> hf/main
  getIndexStats,
  getStoredAdminKey,
  setStoredAdminKey,
  streamResearch,
} from "@/lib/api";
<<<<<<< HEAD
import {
  AgentRowState,
  INITIAL_AGENTS,
  NavSection,
  RecentResearchSession,
  ResultTab,
  loadRecentSessions,
  saveRecentSessions,
} from "@/lib/researchTypes";

export default function HomePage() {
  const [activeSection, setActiveSection] = useState<NavSection>("research");
  const [mobileSidebarOpen, setMobileSidebarOpen] = useState(false);

  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [stats, setStats] = useState<IndexStats | null>(null);
  const [adminApiKey, setAdminApiKey] = useState("");
  const [toasts, setToasts] = useState<ToastItem[]>([]);

  // Research workspace state
  const [query, setQuery] = useState("");
  const [submittedQuery, setSubmittedQuery] = useState("");
  const [isResearching, setIsResearching] = useState(false);
  const [liveElapsedMs, setLiveElapsedMs] = useState<number | null>(null);
  const [activeResultTab, setActiveResultTab] = useState<ResultTab>("answer");

  const [agents, setAgents] =
    useState<Record<AgentName, AgentRowState>>(INITIAL_AGENTS);
  const [criticScore, setCriticScore] = useState<CriticScoreEvent | null>(null);
  const [retryHistory, setRetryHistory] = useState<RetryEvent[]>([]);
  const [sources, setSources] = useState<SourcesEvent | null>(null);
  const [answer, setAnswer] = useState("");
  const [doneInfo, setDoneInfo] = useState<DoneEvent | null>(null);
  const [pipelineError, setPipelineError] = useState<string | null>(null);

  const [recentSessions, setRecentSessions] = useState<RecentResearchSession[]>([]);
  const [activeSessionId, setActiveSessionId] = useState<string | null>(null);

  const queryInputRef = useRef<HTMLInputElement | null>(null);
=======

type ActiveTab = "research" | "documents" | "evaluation";

const INITIAL_AGENTS: Record<AgentName, AgentRowState> = {
  search: { status: "idle", latency_ms: null },
  reader: { status: "idle", latency_ms: null },
  critic: { status: "idle", latency_ms: null },
  synthesizer: { status: "idle", latency_ms: null },
};

export default function HomePage() {
  const [activeTab, setActiveTab] = useState<ActiveTab>("research");
  const [stats, setStats] = useState<IndexStats | null>(null);
  const [adminApiKey, setAdminApiKey] = useState("");
  const [headerKeyOpen, setHeaderKeyOpen] = useState(false);
  const [showHeaderKey, setShowHeaderKey] = useState(false);
  const [toasts, setToasts] = useState<ToastItem[]>([]);

  // Research tab state
  const [query, setQuery] = useState("");
  const [isResearching, setIsResearching] = useState(false);
  const [agents, setAgents] =
    useState<Record<AgentName, AgentRowState>>(INITIAL_AGENTS);
  const [criticScore, setCriticScore] = useState<CriticScoreEvent | null>(null);
  const [retryInfo, setRetryInfo] = useState<RetryEvent | null>(null);
  const [sources, setSources] = useState<SourcesEvent | null>(null);
  const [answer, setAnswer] = useState("");
  const [doneInfo, setDoneInfo] = useState<DoneEvent | null>(null);
>>>>>>> hf/main

  const dismissToast = useCallback((id: string) => {
    setToasts((prev) => prev.filter((t) => t.id !== id));
  }, []);

  const addToast = useCallback(
    (type: "success" | "error", title: string, message?: string) => {
      const id = `${Date.now()}-${Math.random().toString(36).slice(2, 7)}`;
      setToasts((prev) => [...prev, { id, type, title, message }]);
      setTimeout(() => {
        setToasts((prev) => prev.filter((t) => t.id !== id));
      }, 5000);
    },
    []
  );

<<<<<<< HEAD
  const refreshSystemStatus = useCallback(async () => {
    try {
      const [statsRes, healthRes] = await Promise.allSettled([
        getIndexStats(),
        getHealth(),
      ]);
      if (statsRes.status === "fulfilled") setStats(statsRes.value);
      if (healthRes.status === "fulfilled") setHealth(healthRes.value);
    } catch {
      // Keep UI interactive while backend connects
=======
  const refreshStats = useCallback(async () => {
    try {
      const data = await getIndexStats();
      setStats(data);
    } catch {
      // Keep workbench functional while backend connects
>>>>>>> hf/main
    }
  }, []);

  useEffect(() => {
    setAdminApiKey(getStoredAdminKey());
<<<<<<< HEAD
    setRecentSessions(loadRecentSessions());
    refreshSystemStatus();
  }, [refreshSystemStatus]);

  useEffect(() => {
    if (!isResearching) {
      setLiveElapsedMs(null);
      return;
    }
    const start = performance.now();
    setLiveElapsedMs(0);
    const id = window.setInterval(() => {
      setLiveElapsedMs(Math.round(performance.now() - start));
    }, 100);
    return () => window.clearInterval(id);
  }, [isResearching]);
=======
    refreshStats();
  }, [refreshStats]);
>>>>>>> hf/main

  const handleAdminKeyChange = useCallback((value: string) => {
    setAdminApiKey(value);
    setStoredAdminKey(value);
  }, []);

<<<<<<< HEAD
  const executeResearch = useCallback(
    async (rawQuery: string) => {
      const trimmed = rawQuery.trim();
      if (trimmed.length < 3) {
        addToast("error", "Query too short", "Enter at least 3 characters.");
        return;
      }
      if (trimmed.length > 500) {
        addToast(
          "error",
          "Query too long",
          "Queries are limited to 500 characters."
        );
        return;
      }

      setActiveSection("research");
      setActiveResultTab("answer");
      setActiveSessionId(null);
      setQuery(trimmed);
      setSubmittedQuery(trimmed);
      setIsResearching(true);

      const liveAgents: Record<AgentName, AgentRowState> = {
        search: { status: "running", latency_ms: null },
        reader: { status: "running", latency_ms: null },
        critic: { status: "idle", latency_ms: null },
        synthesizer: { status: "idle", latency_ms: null },
      };
      let liveCritic: CriticScoreEvent | null = null;
      const liveRetries: RetryEvent[] = [];
      let liveSources: SourcesEvent | null = null;
      let liveAnswer = "";
      let liveDone: DoneEvent | null = null;
      let liveErr: string | null = null;

      setAgents(liveAgents);
      setCriticScore(null);
      setRetryHistory([]);
      setSources(null);
      setAnswer("");
      setDoneInfo(null);
      setPipelineError(null);

      try {
        await streamResearch(trimmed, {
          onAgentStatus: (ev) => {
            liveAgents[ev.agent] = {
              status: ev.status,
              latency_ms: ev.latency_ms,
            };
            setAgents({ ...liveAgents });
          },
          onCriticScore: (score) => {
            liveCritic = score;
            setCriticScore(score);
          },
          onRetry: (retry) => {
            liveRetries.push(retry);
            setRetryHistory([...liveRetries]);
          },
          onSources: (src) => {
            liveSources = src;
            setSources(src);
          },
          onToken: (tok) => {
            liveAnswer += tok;
            setAnswer(liveAnswer);
          },
          onDone: (done) => {
            liveDone = done;
            setDoneInfo(done);
          },
          onError: (msg) => {
            liveErr = msg;
            setPipelineError(msg);
            addToast("error", "Pipeline error", msg);
          },
        });

        if (liveAnswer.trim()) {
          const sessionId = `${Date.now()}-${Math.random()
            .toString(36)
            .slice(2, 6)}`;
          const entry: RecentResearchSession = {
            id: sessionId,
            query: trimmed,
            answer: liveAnswer,
            agents: { ...liveAgents },
            criticScore: liveCritic,
            retryHistory: [...liveRetries],
            sources: liveSources,
            doneInfo: liveDone,
            pipelineError: liveErr,
            createdAt: new Date().toISOString(),
          };
          setActiveSessionId(sessionId);
          setRecentSessions((prev) => {
            const deduped = prev.filter(
              (p) => p.query.toLowerCase() !== trimmed.toLowerCase()
            );
            const updated = [entry, ...deduped].slice(0, 15);
            saveRecentSessions(updated);
            return updated;
          });
        }
      } catch (err) {
        const msg = err instanceof Error ? err.message : "Research failed";
        setPipelineError(msg);
        addToast("error", "Research failed", msg);
      } finally {
        setIsResearching(false);
      }
    },
    [addToast]
  );

  const handleResearchSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    await executeResearch(query);
  };

  const handleNewResearch = useCallback(() => {
    if (isResearching) return;
    setActiveSection("research");
    setActiveResultTab("answer");
    setActiveSessionId(null);
    setQuery("");
    setSubmittedQuery("");
    setAgents(INITIAL_AGENTS);
    setCriticScore(null);
    setRetryHistory([]);
    setSources(null);
    setAnswer("");
    setDoneInfo(null);
    setPipelineError(null);
    setTimeout(() => queryInputRef.current?.focus(), 40);
  }, [isResearching]);

  const handleSelectSession = useCallback(
    (session: RecentResearchSession) => {
      if (isResearching) return;
      setActiveSection("research");
      setActiveResultTab("answer");
      setActiveSessionId(session.id);
      setQuery(session.query);
      setSubmittedQuery(session.query);
      setAgents(session.agents);
      setCriticScore(session.criticScore);
      setRetryHistory(session.retryHistory);
      setSources(session.sources);
      setAnswer(session.answer);
      setDoneInfo(session.doneInfo);
      setPipelineError(session.pipelineError);
    },
    [isResearching]
  );

  const latestRetry =
    retryHistory.length > 0 ? retryHistory[retryHistory.length - 1] : null;

  return (
    <div className="flex min-h-screen text-[#F4F4F5]">
      <Sidebar
        activeSection={activeSection}
        onSelectSection={setActiveSection}
        onNewResearch={handleNewResearch}
        recentSessions={recentSessions}
        activeSessionId={activeSessionId}
        onSelectSession={handleSelectSession}
        stats={stats}
        adminApiKey={adminApiKey}
        onAdminKeyChange={handleAdminKeyChange}
        mobileOpen={mobileSidebarOpen}
        onCloseMobile={() => setMobileSidebarOpen(false)}
      />

      <div className="flex min-w-0 flex-1 flex-col">
        {/* Mobile Header Bar */}
        <div className="flex items-center justify-between border-b border-white/[0.07] bg-[#0E0E12]/90 px-4 py-3 backdrop-blur-md lg:hidden">
          <button
            type="button"
            onClick={() => setMobileSidebarOpen(true)}
            className="inline-flex items-center gap-2 rounded-lg border border-white/[0.08] bg-[#141418] px-2.5 py-1.5 text-xs text-[#E4E4E7]"
            aria-label="Open navigation menu"
          >
            <Menu className="h-4 w-4" />
            <span>Menu</span>
          </button>
          <div className="flex items-center gap-2">
            <HexagonLogo className="h-4 w-4" />
            <span className="text-xs font-semibold text-white">
              Research Assistant
            </span>
          </div>
          <span className="font-mono text-[11px] text-[#71717A] tabular-nums">
            {stats ? `${stats.chunk_count}c` : "—"}
          </span>
        </div>

        {/* Persistent Ephemeral Storage Banner */}
        {stats?.is_ephemeral && (
          <div className="border-b border-amber-500/25 bg-amber-500/10 px-4 py-2">
            <div className="mx-auto flex max-w-[1220px] items-center justify-center gap-2 text-xs text-amber-200">
              <AlertTriangle className="h-3.5 w-3.5 shrink-0 text-[#F59E0B]" />
              <span>Index resets on restart — uploads are session-only.</span>
            </div>
          </div>
        )}

        {/* Main Workspace Container */}
        <main className="mx-auto w-full max-w-[1220px] flex-1 px-5 pb-9 pt-8 sm:px-8 lg:pt-12">
          {activeSection === "home" && (
            <HomeView
              health={health}
              stats={stats}
              recentSessions={recentSessions}
              onStartPrompt={(q) => void executeResearch(q)}
              onNavigate={setActiveSection}
              onSelectSession={handleSelectSession}
            />
          )}

          {activeSection === "research" && (
            <div className="space-y-5">
              {/* Heading & Subtitle */}
              <header className="space-y-2.5 pb-2 pt-1">
                <div className="flex items-center gap-3">
                  <h1 className="text-2xl font-semibold tracking-tight text-white sm:text-[28px]">
                    Research Assistant
                  </h1>
                  <span className="rounded-full border border-white/[0.1] bg-[#1A1A20] px-2.5 py-0.5 text-[11px] font-medium text-[#A1A1AA]">
                    Beta
                  </span>
                </div>
                <p className="text-sm text-[#A1A1AA]">
                  A multi-agent research system that searches, analyzes, criticizes, and synthesizes answers.
                </p>
              </header>

              {/* Query Command Input */}
              <form
                onSubmit={handleResearchSubmit}
                className="panel-surface flex w-full items-center gap-2.5 rounded-2xl px-4 py-2 transition-colors focus-within:border-white/25"
              >
                <Search className="h-4 w-4 shrink-0 text-[#71717A]" />
                <input
                  ref={queryInputRef}
=======
  const handleResearchSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    const trimmed = query.trim();
    if (trimmed.length < 3) {
      addToast("error", "Query too short", "Enter at least 3 characters.");
      return;
    }
    if (trimmed.length > 500) {
      addToast(
        "error",
        "Query too long",
        "Queries are limited to 500 characters."
      );
      return;
    }

    setIsResearching(true);
    setAgents({
      search: { status: "running", latency_ms: null },
      reader: { status: "running", latency_ms: null },
      critic: { status: "idle", latency_ms: null },
      synthesizer: { status: "idle", latency_ms: null },
    });
    setCriticScore(null);
    setRetryInfo(null);
    setSources(null);
    setAnswer("");
    setDoneInfo(null);

    try {
      await streamResearch(trimmed, {
        onAgentStatus: (ev) => {
          setAgents((prev) => ({
            ...prev,
            [ev.agent]: { status: ev.status, latency_ms: ev.latency_ms },
          }));
        },
        onCriticScore: (score) => setCriticScore(score),
        onRetry: (retry) => setRetryInfo(retry),
        onSources: (src) => setSources(src),
        onToken: (tok) => setAnswer((prev) => prev + tok),
        onDone: (done) => setDoneInfo(done),
        onError: (msg) => {
          addToast("error", "Pipeline error", msg);
        },
      });
    } catch (err) {
      const msg = err instanceof Error ? err.message : "Research failed";
      addToast("error", "Research failed", msg);
    } finally {
      setIsResearching(false);
    }
  };

  return (
    <div className="min-h-screen text-[#F1F5F9]">
      {/* Persistent Ephemeral Storage Banner */}
      {stats?.is_ephemeral && (
        <div className="border-b border-amber-500/30 bg-amber-500/10 px-4 py-1.5">
          <div className="mx-auto flex max-w-[1380px] items-center justify-center gap-2 font-mono text-[11px] text-amber-200">
            <AlertTriangle className="h-3.5 w-3.5 shrink-0 text-[#F59E0B]" />
            <span>Index resets on restart — uploads are session-only.</span>
          </div>
        </div>
      )}

      {/* Frosted Top Navigation Bar */}
      <header className="sticky top-0 z-30 border-b border-slate-400/[0.14] bg-[#0B0E14]/80 backdrop-blur-md">
        <div className="mx-auto flex h-14 max-w-[1380px] items-center justify-between gap-4 px-6">
          {/* Left: Emerald Hexagon Mark + Stack Pill */}
          <div className="flex min-w-0 items-center gap-2.5">
            <HexagonLogo className="h-5 w-5 shrink-0" />
            <span className="hidden rounded-full border border-slate-400/[0.14] bg-[#161C2C] px-2.5 py-0.5 font-mono text-[11px] text-[#64748B] sm:inline-flex">
              LangGraph · Groq · ChromaDB
            </span>
          </div>

          {/* Center: Indigo-Accented Active Tab */}
          <nav
            aria-label="Primary Tabs"
            className="flex h-full items-stretch gap-6"
          >
            {[
              { id: "research" as ActiveTab, label: "Research" },
              { id: "documents" as ActiveTab, label: "Documents" },
              { id: "evaluation" as ActiveTab, label: "Evaluation" },
            ].map(({ id, label }) => {
              const active = activeTab === id;
              return (
                <button
                  key={id}
                  type="button"
                  onClick={() => setActiveTab(id)}
                  className={`inline-flex items-center border-b-2 px-1 text-xs font-medium transition-colors ${
                    active
                      ? "border-[#6366F1] text-[#F1F5F9]"
                      : "border-transparent text-[#64748B] hover:text-[#94A3B8]"
                  }`}
                >
                  {label}
                </button>
              );
            })}
          </nav>

          {/* Right: Pill Chunk Counter + Admin Key Button */}
          <div className="relative flex shrink-0 items-center gap-2.5">
            <span className="hidden rounded-full border border-slate-400/[0.14] bg-[#161C2C] px-3 py-1 font-mono text-[11px] text-[#94A3B8] tabular-nums sm:inline-flex">
              {stats ? `${stats.chunk_count} chunks` : "connecting..."}
            </span>
            <button
              type="button"
              onClick={() => setHeaderKeyOpen((prev) => !prev)}
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-400/[0.14] bg-[#111622] px-2.5 py-1.5 font-mono text-[11px] text-[#94A3B8] transition-colors hover:bg-[#161C2C] hover:text-[#F1F5F9]"
            >
              <span
                className={`h-1.5 w-1.5 rounded-full ${
                  adminApiKey ? "bg-[#10B981]" : "bg-[#64748B]"
                }`}
              />
              <KeyRound className="h-3 w-3" />
              <span className="hidden sm:inline">
                {adminApiKey ? "Key Set" : "Admin Key"}
              </span>
            </button>

            {headerKeyOpen && (
              <div className="panel-surface absolute right-0 top-12 z-40 w-72 rounded-xl p-3.5 shadow-2xl">
                <p className="mb-1.5 font-mono text-[10px] uppercase tracking-wider text-[#94A3B8]">
                  Admin X-API-Key (sessionStorage)
                </p>
                <div className="relative">
                  <input
                    type={showHeaderKey ? "text" : "password"}
                    value={adminApiKey}
                    onChange={(e) => handleAdminKeyChange(e.target.value)}
                    placeholder="RESEARCH_API_KEY"
                    autoComplete="off"
                    className="w-full rounded-lg border border-slate-400/[0.14] bg-[#161C2C] py-1.5 pl-2.5 pr-8 font-mono text-xs text-[#F1F5F9] placeholder-[#64748B] focus:border-indigo-500/50 focus:outline-none focus:ring-2 focus:ring-indigo-500/30"
                  />
                  <button
                    type="button"
                    onClick={() => setShowHeaderKey((prev) => !prev)}
                    className="absolute right-2 top-1/2 -translate-y-1/2 text-[#64748B] hover:text-[#F1F5F9]"
                    aria-label="Toggle API key visibility"
                  >
                    {showHeaderKey ? (
                      <EyeOff className="h-3.5 w-3.5" />
                    ) : (
                      <Eye className="h-3.5 w-3.5" />
                    )}
                  </button>
                </div>
              </div>
            )}
          </div>
        </div>
      </header>

      {/* Main Content Container */}
      <main className="mx-auto max-w-[1380px] px-6 py-6">
        {activeTab === "research" && (
          <div className="space-y-6">
            <div>
              {/* Hero Title Block */}
              <div className="mb-5 flex items-center gap-3.5 border-b border-slate-400/15 pb-5">
                <HexagonLogo className="h-7 w-7 shrink-0" />
                <div>
                  <h1 className="font-mono text-2xl font-bold tracking-wider text-[#F1F5F9]">
                    RESEARCH ASSISTANT
                  </h1>
                  <p className="mt-0.5 text-xs tracking-wide text-[#64748B]">
                    Multi-Agent · RAG · Critic · RAGAS
                  </p>
                </div>
              </div>

              {/* Elevated Command Query Bar */}
              <form
                onSubmit={handleResearchSubmit}
                className="panel-surface flex w-full items-center gap-2.5 rounded-xl px-4 py-2 transition-all focus-within:border-indigo-500/50 focus-within:ring-2 focus-within:ring-indigo-500/30"
              >
                <Search className="h-4 w-4 shrink-0 text-[#64748B]" />
                <input
>>>>>>> hf/main
                  type="text"
                  value={query}
                  onChange={(e) => setQuery(e.target.value)}
                  disabled={isResearching}
                  maxLength={500}
                  placeholder="Ask anything — web + documents"
<<<<<<< HEAD
                  aria-label="Research query"
                  className="min-w-0 flex-1 bg-transparent py-1.5 text-sm text-white placeholder-[#71717A] focus:outline-none disabled:cursor-not-allowed disabled:opacity-60"
                />
                {query.length >= 350 && (
                  <span className="shrink-0 font-mono text-[11px] text-[#71717A] tabular-nums">
                    {query.length}/500
                  </span>
                )}
                {query.length > 0 && !isResearching && (
                  <button
                    type="button"
                    onClick={() => {
                      setQuery("");
                      queryInputRef.current?.focus();
                    }}
                    className="rounded-md p-1 text-[#71717A] transition-colors hover:bg-white/[0.06] hover:text-white"
                    aria-label="Clear query"
                  >
                    <X className="h-3.5 w-3.5" />
                  </button>
                )}
                <button
                  type="submit"
                  disabled={isResearching || !query.trim()}
                  className="inline-flex shrink-0 items-center justify-center gap-1.5 rounded-xl bg-[#F4F4F5] px-4 py-2 text-xs font-semibold text-[#09090B] transition-colors hover:bg-white disabled:cursor-not-allowed disabled:opacity-45"
=======
                  className="min-w-0 flex-1 bg-transparent py-1.5 text-sm text-[#F1F5F9] placeholder-[#64748B] focus:outline-none disabled:cursor-not-allowed disabled:opacity-60"
                />
                {query.length >= 350 && (
                  <span className="shrink-0 font-mono text-[11px] text-[#64748B] tabular-nums">
                    {query.length}/500
                  </span>
                )}
                <button
                  type="submit"
                  disabled={isResearching || !query.trim()}
                  className="inline-flex shrink-0 items-center justify-center gap-1.5 rounded-lg bg-gradient-to-b from-[#6366F1] to-[#4F46E5] px-4 py-2 text-xs font-medium text-white shadow-sm transition-all hover:shadow-[0_4px_16px_rgba(99,102,241,0.3)] disabled:cursor-not-allowed disabled:opacity-45"
>>>>>>> hf/main
                >
                  {isResearching ? (
                    <>
                      <Loader2 className="h-3.5 w-3.5 animate-spin" />
<<<<<<< HEAD
                      <span>Researching</span>
                    </>
                  ) : (
                    <>
                      <span>Research</span>
                      <ArrowRight className="h-3.5 w-3.5" />
                    </>
                  )}
                </button>
              </form>

              {/* Horizontal Agent Execution Pipeline */}
              <ExecutionStrip
                agents={agents}
                retryInfo={latestRetry}
                doneInfo={doneInfo}
                sources={sources}
                indexChunkCount={stats?.chunk_count ?? null}
                liveElapsedMs={liveElapsedMs}
                isResearching={isResearching}
              />

              {/* Central Tabbed Results + Right Information Panel */}
              <div className="grid items-start gap-5 xl:grid-cols-[minmax(0,1fr)_330px]">
                <div className="min-w-0">
                  <ResearchResultsPanel
                    activeTab={activeResultTab}
                    onTabChange={setActiveResultTab}
                    query={submittedQuery || query}
                    answer={answer}
                    isStreaming={isResearching}
                    agents={agents}
                    criticScore={criticScore}
                    retryHistory={retryHistory}
                    sources={sources}
                    doneInfo={doneInfo}
                    pipelineError={pipelineError}
                    onCopySuccess={() =>
                      addToast("success", "Copied to clipboard")
                    }
                  />
                </div>

                <aside className="space-y-5 xl:sticky xl:top-6">
                  <ExecutionWaterfall
                    agents={agents}
                    doneInfo={doneInfo}
                  />
                  <CriticScorecard scorecard={criticScore} />
                </aside>
              </div>
            </div>
          )}

          {activeSection === "documents" && (
            <DocumentUpload
              apiKey={adminApiKey}
              onApiKeyChange={handleAdminKeyChange}
              stats={stats}
              onStatsUpdated={refreshSystemStatus}
              onToast={addToast}
            />
          )}

          {activeSection === "evaluations" && (
            <EvaluationView
              apiKey={adminApiKey}
              onApiKeyChange={handleAdminKeyChange}
              onToast={addToast}
            />
          )}
        </main>
      </div>
=======
                      Running
                    </>
                  ) : (
                    "Research"
                  )}
                </button>
              </form>
            </div>

            {/* Research Grid with Sticky Right Inspector */}
            <div className="grid items-start gap-6 lg:grid-cols-[minmax(0,1fr)_340px]">
              {/* Left Column: Execution Strip + Answer Surface */}
              <div className="min-w-0 space-y-4">
                <ExecutionStrip
                  agents={agents}
                  retryInfo={retryInfo}
                  doneInfo={doneInfo}
                  sources={sources}
                  indexChunkCount={stats?.chunk_count ?? null}
                />
                <AnswerPanel
                  answer={answer}
                  isStreaming={isResearching}
                  doneInfo={doneInfo}
                  sources={sources}
                />
              </div>

              {/* Right Sticky Inspector */}
              <aside className="space-y-5 lg:sticky lg:top-20">
                <ExecutionWaterfall
                  agents={agents}
                  doneInfo={doneInfo}
                  sources={sources}
                  indexChunkCount={stats?.chunk_count ?? null}
                />
                <CriticScorecard scorecard={criticScore} />
              </aside>
            </div>
          </div>
        )}

        {activeTab === "documents" && (
          <DocumentUpload
            apiKey={adminApiKey}
            onApiKeyChange={handleAdminKeyChange}
            stats={stats}
            onStatsUpdated={refreshStats}
            onToast={addToast}
          />
        )}

        {activeTab === "evaluation" && (
          <EvaluationView
            apiKey={adminApiKey}
            onApiKeyChange={handleAdminKeyChange}
            onToast={addToast}
          />
        )}
      </main>
>>>>>>> hf/main

      <ToastContainer toasts={toasts} onDismiss={dismissToast} />
    </div>
  );
}
