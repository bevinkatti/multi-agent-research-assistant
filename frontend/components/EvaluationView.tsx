"use client";

import { useEffect, useState } from "react";
<<<<<<< HEAD
import {
  Activity,
  BarChart3,
  Eye,
  EyeOff,
  Info,
  KeyRound,
  Loader2,
  Play,
} from "lucide-react";
=======
import { Activity, BarChart3, Eye, EyeOff, Info, KeyRound, Loader2, Play } from "lucide-react";
>>>>>>> hf/main
import {
  EvalProgressEvent,
  EvalReport,
  getLatestEvaluation,
  streamEvaluation,
} from "@/lib/api";

interface EvaluationViewProps {
  apiKey: string;
  onApiKeyChange: (val: string) => void;
  onToast: (type: "success" | "error", title: string, message?: string) => void;
}

function formatScore(val: number | null | undefined): string {
  if (val === null || val === undefined) return "Pending";
  return val.toFixed(3);
}

function formatCategory(cat: string): string {
  return cat
    .split("_")
    .map((w) => w.charAt(0).toUpperCase() + w.slice(1))
    .join(" ");
}

export function EvaluationView({
  apiKey,
  onApiKeyChange,
  onToast,
}: EvaluationViewProps) {
  const [report, setReport] = useState<EvalReport | null>(null);
  const [loading, setLoading] = useState(true);
  const [showKey, setShowKey] = useState(false);

  const [isRunning, setIsRunning] = useState(false);
  const [progress, setProgress] = useState<EvalProgressEvent | null>(null);
  const [scoringMessage, setScoringMessage] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    getLatestEvaluation()
      .then((data) => {
        if (active) setReport(data);
      })
      .catch((err) => {
        if (active) {
          onToast(
            "error",
            "Failed to load benchmark",
            err instanceof Error ? err.message : "Could not fetch /api/evaluate/latest"
          );
        }
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, [onToast]);

  const handleQuickEval = async () => {
    if (!apiKey.trim()) {
      onToast(
        "error",
        "Admin API Key required",
        "Enter RESEARCH_API_KEY to run live RAGAS evaluation."
      );
      return;
    }

    setIsRunning(true);
    setProgress(null);
    setScoringMessage(null);

    try {
      await streamEvaluation("quick", apiKey.trim(), {
        onProgress: (ev) => setProgress(ev),
        onScoring: (msg) => setScoringMessage(msg),
        onComplete: (newReport) => {
          setReport(newReport);
          setScoringMessage(null);
          onToast(
            "success",
            "Quick Eval Complete",
            `Evaluated ${newReport.summary.successful_questions}/${newReport.benchmark_info.total_questions} questions.`
          );
        },
        onError: (msg) => {
          onToast("error", "Evaluation error", msg);
        },
      });
    } catch (err) {
      onToast(
        "error",
        "Evaluation failed",
        err instanceof Error ? err.message : "Request failed"
      );
    } finally {
      setIsRunning(false);
      setScoringMessage(null);
    }
  };

  const summary = report?.summary;
  const breakdownEntries = Object.entries(report?.category_breakdown || {});

  return (
    <div className="space-y-6">
<<<<<<< HEAD
      <header className="space-y-1.5">
        <h1 className="text-2xl font-semibold tracking-tight text-white">
          Evaluations
        </h1>
        <p className="text-sm text-[#A1A1AA]">
          RAGAS 30-question benchmark across AI/ML and cross-domain evaluation sets.
        </p>
      </header>

      {/* Controls Card */}
      <section className="panel-surface flex flex-col justify-between gap-4 rounded-2xl p-5 sm:flex-row sm:items-end">
        <div className="flex-1 space-y-1.5">
          <label className="flex items-center gap-1.5 text-xs text-[#A1A1AA]">
            <KeyRound className="h-3.5 w-3.5 text-[#A78BFA]" />
=======
      {/* Controls Card */}
      <section className="panel-surface flex flex-col justify-between gap-4 rounded-xl p-5 sm:flex-row sm:items-end">
        <div className="flex-1 space-y-1.5">
          <label className="flex items-center gap-1.5 font-mono text-[11px] text-[#94A3B8]">
            <KeyRound className="h-3 w-3 text-indigo-400" />
>>>>>>> hf/main
            Admin API Key (sessionStorage)
          </label>
          <div className="relative max-w-md">
            <input
              type={showKey ? "text" : "password"}
              value={apiKey}
              onChange={(e) => onApiKeyChange(e.target.value)}
              placeholder="Enter RESEARCH_API_KEY to run live quick eval"
              autoComplete="off"
<<<<<<< HEAD
              className="w-full rounded-xl border border-white/[0.08] bg-[#1A1A20] py-2 pl-3.5 pr-10 font-mono text-xs text-white placeholder-[#71717A] transition-colors focus:border-white/25 focus:outline-none"
=======
              className="w-full rounded-lg border border-slate-400/[0.14] bg-[#161C2C] py-2 pl-3 pr-10 font-mono text-xs text-[#F1F5F9] placeholder-[#64748B] transition-all focus:border-indigo-500/50 focus:outline-none focus:ring-2 focus:ring-indigo-500/30"
>>>>>>> hf/main
            />
            <button
              type="button"
              onClick={() => setShowKey((prev) => !prev)}
<<<<<<< HEAD
              className="absolute right-3 top-1/2 -translate-y-1/2 text-[#71717A] hover:text-white"
=======
              className="absolute right-2.5 top-1/2 -translate-y-1/2 text-[#64748B] hover:text-[#F1F5F9]"
>>>>>>> hf/main
              aria-label={showKey ? "Hide API key" : "Show API key"}
            >
              {showKey ? (
                <EyeOff className="h-3.5 w-3.5" />
              ) : (
                <Eye className="h-3.5 w-3.5" />
              )}
            </button>
          </div>
        </div>

        <button
          type="button"
          onClick={handleQuickEval}
          disabled={isRunning}
<<<<<<< HEAD
          className="inline-flex shrink-0 items-center justify-center gap-2 rounded-xl bg-[#F4F4F5] px-4 py-2 text-xs font-medium text-[#09090B] transition-colors hover:bg-white disabled:cursor-not-allowed disabled:opacity-50"
=======
          className="inline-flex shrink-0 items-center justify-center gap-2 rounded-lg bg-gradient-to-b from-[#6366F1] to-[#4F46E5] px-4 py-2 text-xs font-medium text-white shadow-sm transition-all hover:shadow-[0_4px_16px_rgba(99,102,241,0.3)] disabled:cursor-not-allowed disabled:opacity-50"
>>>>>>> hf/main
        >
          {isRunning ? (
            <>
              <Loader2 className="h-3.5 w-3.5 animate-spin" />
              Running Eval...
            </>
          ) : (
            <>
              <Play className="h-3.5 w-3.5" />
              Run Quick Eval (5 Qs)
            </>
          )}
        </button>
      </section>

      {/* Live SSE Progress */}
      {isRunning && (
<<<<<<< HEAD
        <section className="panel-surface space-y-2.5 rounded-2xl p-5">
          <div className="flex items-center justify-between font-mono text-xs tabular-nums">
            <span className="flex items-center gap-2 text-[#A78BFA]">
=======
        <section className="panel-surface space-y-2.5 rounded-xl p-5">
          <div className="flex items-center justify-between font-mono text-xs tabular-nums">
            <span className="flex items-center gap-2 text-indigo-300">
>>>>>>> hf/main
              <Activity className="h-3.5 w-3.5 animate-pulse" />
              {scoringMessage
                ? scoringMessage
                : progress
                ? `Question ${progress.index}/${progress.total} · ${formatCategory(
                    progress.category
                  )}`
                : "Starting evaluation stream..."}
            </span>
            {progress && (
<<<<<<< HEAD
              <span className="text-[#A1A1AA]">
=======
              <span className="text-[#94A3B8]">
>>>>>>> hf/main
                {Math.round((progress.index / progress.total) * 100)}%
              </span>
            )}
          </div>
          {progress && (
            <>
<<<<<<< HEAD
              <p className="truncate text-xs text-white">{progress.question}</p>
              <div className="h-1.5 w-full overflow-hidden rounded-full bg-[#1A1A20]">
                <div
                  className="h-full rounded-full bg-gradient-to-r from-[#8B5CF6] via-[#38BDF8] to-[#34D399] transition-all duration-300"
=======
              <p className="truncate text-xs text-[#F1F5F9]">
                {progress.question}
              </p>
              <div className="h-1.5 w-full overflow-hidden rounded-full bg-[#161C2C]">
                <div
                  className="h-full rounded-full bg-gradient-to-r from-[#6366F1] to-[#10B981] transition-all duration-300"
>>>>>>> hf/main
                  style={{
                    width: `${Math.round(
                      (progress.index / progress.total) * 100
                    )}%`,
                  }}
                />
              </div>
            </>
          )}
        </section>
      )}

      {/* KPI Stat Cards */}
      <section className="grid grid-cols-2 gap-4 lg:grid-cols-4">
        {[
<<<<<<< HEAD
          { label: "Faithfulness", value: summary?.faithfulness },
          { label: "Answer Relevancy", value: summary?.answer_relevancy },
          { label: "Context Recall", value: summary?.context_recall },
          {
            label: "Overall Score",
            value: summary?.overall_ragas_score,
            primary: true,
          },
        ].map((stat) => (
          <div key={stat.label} className="panel-surface rounded-2xl p-5">
            <p className="text-xs text-[#A1A1AA]">{stat.label}</p>
            <p
              className={`mt-2 font-mono text-2xl font-semibold tabular-nums ${
                stat.primary ? "text-[#34D399]" : "text-white"
=======
          {
            label: "Faithfulness",
            value: summary?.faithfulness,
            accent: "border-t-[#38BDF8]",
          },
          {
            label: "Answer Relevancy",
            value: summary?.answer_relevancy,
            accent: "border-t-[#A78BFA]",
          },
          {
            label: "Context Recall",
            value: summary?.context_recall,
            accent: "border-t-[#F59E0B]",
          },
          {
            label: "Overall Score",
            value: summary?.overall_ragas_score,
            accent: "border-t-[#10B981]",
            primary: true,
          },
        ].map((stat) => (
          <div
            key={stat.label}
            className={`panel-surface rounded-xl border-t-2 ${stat.accent} p-5`}
          >
            <p className="font-mono text-[10px] uppercase tracking-[0.12em] text-[#94A3B8]">
              {stat.label}
            </p>
            <p
              className={`mt-2 font-mono text-2xl font-semibold tabular-nums ${
                stat.primary ? "text-[#10B981]" : "text-[#F1F5F9]"
>>>>>>> hf/main
              }`}
            >
              {loading ? "—" : formatScore(stat.value)}
            </p>
          </div>
        ))}
      </section>

      {/* Category Breakdown Card */}
<<<<<<< HEAD
      <section className="panel-surface rounded-2xl p-6">
        <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
          <h2 className="flex items-center gap-2 text-sm font-medium text-white">
            <BarChart3 className="h-4 w-4 text-[#A1A1AA]" />
            Category breakdown
          </h2>
          {report && (
            <span className="font-mono text-[11px] text-[#71717A] tabular-nums">
=======
      <section className="panel-surface rounded-xl p-6">
        <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
          <h2 className="flex items-center gap-2 font-mono text-[11px] font-medium uppercase tracking-[0.12em] text-[#94A3B8]">
            <BarChart3 className="h-3.5 w-3.5 text-indigo-400" />
            Category Breakdown
          </h2>
          {report && (
            <span className="font-mono text-[11px] text-[#64748B] tabular-nums">
>>>>>>> hf/main
              {report.benchmark_info.total_questions} benchmark questions ·{" "}
              {report.config?.llm_model || "llama-3.3-70b-versatile"}
            </span>
          )}
        </div>

<<<<<<< HEAD
        <div className="overflow-x-auto rounded-xl border border-white/[0.08]">
          <table className="w-full border-collapse text-left text-xs">
            <thead className="bg-[#1A1A20]">
              <tr className="border-b border-white/[0.08] font-mono text-[10px] uppercase tracking-wider text-[#A1A1AA]">
=======
        <div className="overflow-x-auto rounded-lg border border-slate-400/[0.14]">
          <table className="w-full border-collapse text-left text-xs">
            <thead className="bg-[#161C2C]">
              <tr className="border-b border-slate-400/[0.14] font-mono text-[10px] uppercase tracking-wider text-[#94A3B8]">
>>>>>>> hf/main
                <th className="px-4 py-3 font-medium">Category</th>
                <th className="px-4 py-3 font-medium">Questions</th>
                <th className="px-4 py-3 font-medium">Overall Score</th>
                <th className="px-4 py-3 text-right font-medium">Avg Latency</th>
              </tr>
            </thead>
<<<<<<< HEAD
            <tbody className="divide-y divide-white/[0.06]">
=======
            <tbody className="divide-y divide-slate-400/[0.1]">
>>>>>>> hf/main
              {loading ? (
                <tr>
                  <td
                    colSpan={4}
<<<<<<< HEAD
                    className="px-4 py-8 text-center font-mono text-[#71717A]"
=======
                    className="px-4 py-8 text-center font-mono text-[#64748B]"
>>>>>>> hf/main
                  >
                    Loading benchmark results...
                  </td>
                </tr>
              ) : breakdownEntries.length === 0 ? (
                <tr>
                  <td
                    colSpan={4}
<<<<<<< HEAD
                    className="px-4 py-8 text-center font-mono text-[#71717A]"
=======
                    className="px-4 py-8 text-center font-mono text-[#64748B]"
>>>>>>> hf/main
                  >
                    No category data available.
                  </td>
                </tr>
              ) : (
                breakdownEntries.map(([cat, stats]) => (
<<<<<<< HEAD
                  <tr key={cat} className="hover:bg-white/[0.02]">
                    <td className="px-4 py-3 font-medium text-white">
                      {formatCategory(cat)}
                    </td>
                    <td className="px-4 py-3 font-mono text-[#A1A1AA] tabular-nums">
=======
                  <tr key={cat} className="hover:bg-[#161C2C]/45">
                    <td className="px-4 py-3 font-medium text-[#F1F5F9]">
                      {formatCategory(cat)}
                    </td>
                    <td className="px-4 py-3 font-mono text-[#94A3B8] tabular-nums">
>>>>>>> hf/main
                      {stats.count}
                    </td>
                    <td className="px-4 py-3 font-mono tabular-nums">
                      {stats.overall !== null && stats.overall !== undefined ? (
<<<<<<< HEAD
                        <span className="inline-flex items-center gap-1.5 text-[#34D399]">
                          <span className="h-1.5 w-1.5 rounded-full bg-[#34D399]" />
                          {stats.overall.toFixed(3)}
                        </span>
                      ) : (
                        <span className="text-[#71717A]">
=======
                        <span className="inline-flex items-center gap-1.5 text-[#10B981]">
                          <span className="h-1.5 w-1.5 rounded-full bg-[#10B981]" />
                          {stats.overall.toFixed(3)}
                        </span>
                      ) : (
                        <span className="text-[#64748B]">
>>>>>>> hf/main
                          Pending offline eval
                        </span>
                      )}
                    </td>
<<<<<<< HEAD
                    <td className="px-4 py-3 text-right font-mono text-[#A1A1AA] tabular-nums">
=======
                    <td className="px-4 py-3 text-right font-mono text-[#94A3B8] tabular-nums">
>>>>>>> hf/main
                      {stats.avg_latency_ms !== null &&
                      stats.avg_latency_ms !== undefined
                        ? `${(stats.avg_latency_ms / 1000).toFixed(1)}s`
                        : "—"}
                    </td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>

<<<<<<< HEAD
        <p className="mt-4 flex items-start gap-2 rounded-xl border border-white/[0.07] bg-[#0E0E12] px-3.5 py-2.5 text-[11px] leading-relaxed text-[#71717A]">
          <Info className="mt-0.5 h-3.5 w-3.5 shrink-0 text-[#A78BFA]" />
=======
        <p className="mt-4 flex items-start gap-2 rounded-lg border border-slate-400/[0.12] bg-[#0D111A] px-3.5 py-2.5 text-[11px] leading-relaxed text-[#64748B]">
          <Info className="mt-0.5 h-3.5 w-3.5 shrink-0 text-indigo-400" />
>>>>>>> hf/main
          <span>
            Benchmark covers AI/ML research topics (LLM agents, RAG,
            transformers, evaluation) alongside a 10-question cross-domain set.
            Performance on other specialised domains may vary.
          </span>
        </p>
      </section>
    </div>
  );
}
