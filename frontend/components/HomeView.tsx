"use client";

import { ArrowRight, Database, FlaskConical, Search, Sparkles } from "lucide-react";
import { HealthResponse, IndexStats } from "@/lib/api";
import { NavSection, RecentResearchSession } from "@/lib/researchTypes";

interface HomeViewProps {
  health: HealthResponse | null;
  stats: IndexStats | null;
  recentSessions: RecentResearchSession[];
  onStartPrompt: (query: string) => void;
  onNavigate: (section: NavSection) => void;
  onSelectSession: (session: RecentResearchSession) => void;
}

const SAMPLE_PROMPTS = [
  "What is the ReAct framework for LLM agents?",
  "How does Flash Attention reduce transformer memory usage?",
  "What are the main failure modes of RAG systems?",
  "How does RAGAS evaluate faithfulness and context recall?",
];

export function HomeView({
  health,
  stats,
  recentSessions,
  onStartPrompt,
  onNavigate,
  onSelectSession,
}: HomeViewProps) {
  return (
    <div className="space-y-8">
      <header className="space-y-2">
        <div className="flex items-center gap-3">
          <h1 className="text-3xl font-semibold tracking-tight text-white">
            Research Assistant
          </h1>
          <span className="rounded-full border border-white/[0.1] bg-[#1A1A20] px-2.5 py-0.5 text-xs font-medium text-[#A1A1AA]">
            Beta
          </span>
        </div>
        <p className="max-w-2xl text-sm text-[#A1A1AA]">
          A multi-agent research system that searches, analyzes, criticizes, and synthesizes answers with source verification.
        </p>
      </header>

      {/* Live System Cards (derived purely from /api/health & /api/index/stats) */}
      <section className="grid gap-4 sm:grid-cols-3">
        <div className="panel-surface rounded-2xl p-5">
          <p className="text-xs text-[#71717A]">Active model</p>
          <p className="mt-1.5 truncate font-mono text-sm font-medium text-white">
            {health?.model || "Connecting..."}
          </p>
          <p className="mt-2 text-xs text-[#A1A1AA]">
            {health ? `API ${health.status}` : "Checking /api/health"}
          </p>
        </div>

        <div className="panel-surface rounded-2xl p-5">
          <p className="text-xs text-[#71717A]">Knowledge base</p>
          <p className="mt-1.5 font-mono text-sm font-medium text-white tabular-nums">
            {stats ? `${stats.document_count} docs · ${stats.chunk_count} chunks` : "—"}
          </p>
          <p className="mt-2 text-xs text-[#A1A1AA]">
            {stats
              ? stats.is_ephemeral
                ? "Ephemeral session storage"
                : "ChromaDB persistent storage"
              : "Checking /api/index/stats"}
          </p>
        </div>

        <div className="panel-surface rounded-2xl p-5">
          <p className="text-xs text-[#71717A]">Pipeline architecture</p>
          <p className="mt-1.5 text-sm font-medium text-white">
            Search ∥ Reader → Critic → Synthesize
          </p>
          <p className="mt-2 text-xs text-[#A1A1AA]">
            Max 2 retries · 0.6 LLM + 0.4 verified blend
          </p>
        </div>
      </section>

      {/* Starter Prompts */}
      <section className="panel-surface rounded-2xl p-6">
        <div className="mb-4 flex items-center justify-between gap-2">
          <h2 className="flex items-center gap-2 text-sm font-medium text-white">
            <Sparkles className="h-4 w-4 text-violet-300" />
            Try a research query
          </h2>
          <button
            type="button"
            onClick={() => onNavigate("research")}
            className="inline-flex items-center gap-1 text-xs text-[#A1A1AA] transition-colors hover:text-white"
          >
            Open workspace
            <ArrowRight className="h-3.5 w-3.5" />
          </button>
        </div>

        <div className="grid gap-2.5 sm:grid-cols-2">
          {SAMPLE_PROMPTS.map((prompt) => (
            <button
              key={prompt}
              type="button"
              onClick={() => onStartPrompt(prompt)}
              className="flex items-center justify-between gap-3 rounded-xl border border-white/[0.08] bg-[#1A1A20]/70 px-4 py-3 text-left text-xs text-[#E4E4E7] transition-colors hover:border-white/[0.16] hover:bg-[#202028]"
            >
              <span className="flex items-center gap-2.5">
                <Search className="h-3.5 w-3.5 shrink-0 text-[#71717A]" />
                <span>{prompt}</span>
              </span>
              <ArrowRight className="h-3.5 w-3.5 shrink-0 text-[#71717A]" />
            </button>
          ))}
        </div>
      </section>

      {/* Quick Navigation + Recent Sessions */}
      <div className="grid gap-4 sm:grid-cols-2">
        <button
          type="button"
          onClick={() => onNavigate("documents")}
          className="panel-surface flex items-center justify-between rounded-2xl p-5 text-left transition-colors hover:border-white/[0.16]"
        >
          <div className="flex items-center gap-3">
            <div className="flex h-10 w-10 items-center justify-center rounded-xl border border-white/[0.08] bg-[#1A1A20]">
              <Database className="h-4 w-4 text-sky-300" />
            </div>
            <div>
              <p className="text-sm font-medium text-white">Document library</p>
              <p className="text-xs text-[#A1A1AA]">
                Upload PDFs or scrape URLs into ChromaDB
              </p>
            </div>
          </div>
          <ArrowRight className="h-4 w-4 text-[#71717A]" />
        </button>

        <button
          type="button"
          onClick={() => onNavigate("evaluations")}
          className="panel-surface flex items-center justify-between rounded-2xl p-5 text-left transition-colors hover:border-white/[0.16]"
        >
          <div className="flex items-center gap-3">
            <div className="flex h-10 w-10 items-center justify-center rounded-xl border border-white/[0.08] bg-[#1A1A20]">
              <FlaskConical className="h-4 w-4 text-emerald-300" />
            </div>
            <div>
              <p className="text-sm font-medium text-white">Evaluations</p>
              <p className="text-xs text-[#A1A1AA]">
                Inspect 30-question RAGAS benchmark & run quick eval
              </p>
            </div>
          </div>
          <ArrowRight className="h-4 w-4 text-[#71717A]" />
        </button>
      </div>

      {recentSessions.length > 0 && (
        <section className="panel-surface rounded-2xl p-6">
          <h2 className="mb-3 text-sm font-medium text-white">Recent research</h2>
          <div className="divide-y divide-white/[0.06]">
            {recentSessions.slice(0, 4).map((s) => (
              <button
                key={s.id}
                type="button"
                onClick={() => onSelectSession(s)}
                className="flex w-full items-center justify-between gap-4 py-2.5 text-left text-xs transition-colors hover:text-white"
              >
                <span className="truncate text-[#D4D4D8]">{s.query}</span>
                <span className="shrink-0 font-mono text-[11px] text-[#71717A] tabular-nums">
                  {s.criticScore ? `score ${s.criticScore.final_score.toFixed(2)}` : "open"}
                </span>
              </button>
            ))}
          </div>
        </section>
      )}
    </div>
  );
}
