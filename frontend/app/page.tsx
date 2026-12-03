"use client";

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
import { ToastContainer } from "@/components/ToastContainer";
import {
  AgentName,
  CriticScoreEvent,
  DoneEvent,
  HealthResponse,
  IndexStats,
  RetryEvent,
  SourcesEvent,
  ToastItem,
  getHealth,
  getIndexStats,
  getStoredAdminKey,
  setStoredAdminKey,
  streamResearch,
} from "@/lib/api";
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
    }
  }, []);

  useEffect(() => {
    setAdminApiKey(getStoredAdminKey());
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

  const handleAdminKeyChange = useCallback((value: string) => {
    setAdminApiKey(value);
    setStoredAdminKey(value);
  }, []);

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
        <main className="mx-auto w-full max-w-[1220px] flex-1 px-5 py-7 sm:px-8">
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
              <header className="space-y-1.5">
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
                  type="text"
                  value={query}
                  onChange={(e) => setQuery(e.target.value)}
                  disabled={isResearching}
                  maxLength={500}
                  placeholder="Ask anything — web + documents"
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
                >
                  {isResearching ? (
                    <>
                      <Loader2 className="h-3.5 w-3.5 animate-spin" />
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
                    sources={sources}
                    indexChunkCount={stats?.chunk_count ?? null}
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

      <ToastContainer toasts={toasts} onDismiss={dismissToast} />
    </div>
  );
}
