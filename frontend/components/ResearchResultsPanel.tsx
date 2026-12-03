"use client";

import { useState } from "react";
import {
  AlertCircle,
  Check,
  Copy,
  ExternalLink,
  FileText,
  Globe,
  RefreshCw,
} from "lucide-react";
import { AnswerPanel } from "@/components/AnswerPanel";
import {
  AgentName,
  CriticScoreEvent,
  DoneEvent,
  RetryEvent,
  SourcesEvent,
} from "@/lib/api";
import {
  AgentRowState,
  ResultTab,
  formatDuration,
} from "@/lib/researchTypes";

interface ResearchResultsPanelProps {
  activeTab: ResultTab;
  onTabChange: (tab: ResultTab) => void;
  query: string;
  answer: string;
  isStreaming: boolean;
  agents: Record<AgentName, AgentRowState>;
  criticScore: CriticScoreEvent | null;
  retryHistory: RetryEvent[];
  sources: SourcesEvent | null;
  doneInfo: DoneEvent | null;
  pipelineError: string | null;
  onCopySuccess: () => void;
}

function getDomain(rawUrl: string): string {
  try {
    return new URL(rawUrl).hostname.replace(/^www\./, "");
  } catch {
    return rawUrl;
  }
}

const EVAL_DIMENSIONS: Array<{ key: string; label: string }> = [
  { key: "faithfulness", label: "Faithfulness" },
  { key: "relevance", label: "Relevance" },
  { key: "groundedness", label: "Groundedness" },
  { key: "consistency", label: "Consistency" },
  { key: "hallucination_safety", label: "Hallucination safety" },
];

export function ResearchResultsPanel({
  activeTab,
  onTabChange,
  query,
  answer,
  isStreaming,
  agents,
  criticScore,
  retryHistory,
  sources,
  doneInfo,
  pipelineError,
  onCopySuccess,
}: ResearchResultsPanelProps) {
  const [copied, setCopied] = useState(false);
  const [highlightedSource, setHighlightedSource] = useState<number | null>(null);

  const webCount = sources?.web?.length ?? 0;
  const docCount = sources?.documents?.length ?? 0;
  const totalSources = webCount + docCount;

  const handleCopy = async () => {
    if (!answer) return;
    try {
      await navigator.clipboard.writeText(answer);
      setCopied(true);
      onCopySuccess();
      setTimeout(() => setCopied(false), 2000);
    } catch {
      // Clipboard fallback ignored cleanly
    }
  };

  const handleCitationClick = (citeNum: number) => {
    setHighlightedSource(citeNum);
    onTabChange("sources");
  };

  const buildTraceRows = () => {
    const queryLabel = query ? `"${query}"` : "—";
    const lastRetry =
      retryHistory.length > 0 ? retryHistory[retryHistory.length - 1] : null;
    const searchInput = lastRetry
      ? `${queryLabel} (retried #${lastRetry.attempt}: ${lastRetry.reason})`
      : queryLabel;

    return [
      {
        agent: "SearchAgent",
        status: agents.search.status,
        latency_ms: agents.search.latency_ms,
        input: searchInput,
        output:
          agents.search.status === "done"
            ? `${webCount} Tavily web snippet(s) gathered and synthesized`
            : agents.search.status === "failed"
            ? pipelineError || "Web search failed or unavailable"
            : agents.search.status === "running"
            ? "Querying Tavily web search and synthesizing findings..."
            : "Pending",
      },
      {
        agent: "ReaderAgent",
        status: agents.reader.status,
        latency_ms: agents.reader.latency_ms,
        input: queryLabel,
        output:
          agents.reader.status === "done"
            ? docCount > 0
              ? `${docCount} ChromaDB chunk(s) retrieved and synthesized`
              : "0 relevant document chunks indexed or retrieved"
            : agents.reader.status === "failed"
            ? pipelineError || "Vector retrieval failed"
            : agents.reader.status === "running"
            ? "Querying ChromaDB embeddings..."
            : "Pending",
      },
      {
        agent: "CriticAgent",
        status: agents.critic.status,
        latency_ms: agents.critic.latency_ms,
        input: "SearchAgent summary + ReaderAgent summary + raw retrieved snippets",
        output:
          criticScore
            ? `Final ${criticScore.final_score.toFixed(2)} (${
                criticScore.passed ? "PASS" : "RETRY"
              }) · LLM ${criticScore.llm_score.toFixed(2)} · Verified ${criticScore.verified_score.toFixed(2)}`
            : agents.critic.status === "running"
            ? "Running 5-dimension LLM judge + heuristic source cross-check..."
            : agents.critic.status === "failed"
            ? "Critique failed"
            : "Pending",
      },
      {
        agent: "Synthesizer",
        status: agents.synthesizer.status,
        latency_ms: agents.synthesizer.latency_ms,
        input: "Validated findings + minified Critic scorecard",
        output:
          agents.synthesizer.status === "done"
            ? `${answer.length} characters streamed${
                doneInfo?.cached ? " (replayed from TTLCache)" : ""
              }`
            : agents.synthesizer.status === "running"
            ? "Streaming final markdown response..."
            : agents.synthesizer.status === "failed"
            ? pipelineError || "Synthesis failed"
            : "Pending",
      },
    ];
  };

  return (
    <section className="panel-surface flex flex-col rounded-2xl">
      {/* Tabs & Actions Bar */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-white/[0.08] px-5 pt-2 sm:px-6">
        <nav aria-label="Result tabs" className="flex items-center gap-5 sm:gap-6">
          {(
            [
              { id: "answer" as ResultTab, label: "Answer" },
              { id: "sources" as ResultTab, label: "Sources", count: totalSources },
              { id: "traces" as ResultTab, label: "Agent traces" },
              { id: "evaluation" as ResultTab, label: "Evaluation" },
            ] as Array<{ id: ResultTab; label: string; count?: number }>
          ).map(({ id, label, count }) => {
            const active = activeTab === id;
            return (
              <button
                key={id}
                type="button"
                onClick={() => onTabChange(id)}
                className={`relative inline-flex items-center gap-2 border-b-2 pb-3 pt-2.5 text-xs font-medium transition-colors sm:text-[13px] ${
                  active
                    ? "border-white text-white"
                    : "border-transparent text-[#71717A] hover:text-[#D4D4D8]"
                }`}
              >
                <span>{label}</span>
                {typeof count === "number" && count > 0 && (
                  <span className="rounded-full bg-white/[0.08] px-1.5 py-0.5 font-mono text-[10px] leading-none text-[#E4E4E7] tabular-nums">
                    {count}
                  </span>
                )}
              </button>
            );
          })}
        </nav>

        <div className="flex items-center gap-2 pb-1.5">
          {answer && (
            <button
              type="button"
              onClick={handleCopy}
              title="Copy answer markdown"
              className="inline-flex items-center gap-1.5 rounded-lg border border-white/[0.08] bg-[#1A1A20] px-2.5 py-1 text-[11px] font-medium text-[#D4D4D8] transition-colors hover:border-white/[0.16] hover:text-white"
            >
              {copied ? (
                <>
                  <Check className="h-3 w-3 text-[#34D399]" />
                  <span>Copied</span>
                </>
              ) : (
                <>
                  <Copy className="h-3 w-3 text-[#A1A1AA]" />
                  <span>Copy</span>
                </>
              )}
            </button>
          )}
        </div>
      </div>

      {/* Pipeline Error Banner (if stream returned an error) */}
      {pipelineError && (
        <div className="mx-5 mt-5 flex items-start gap-2.5 rounded-xl border border-rose-500/30 bg-rose-500/10 px-4 py-3 text-xs text-rose-200 sm:mx-6">
          <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-rose-400" />
          <div className="min-w-0 flex-1 break-words">{pipelineError}</div>
        </div>
      )}

      {/* Tab Body */}
      <div className="p-5 sm:p-6">
        {activeTab === "answer" && (
          <AnswerPanel
            answer={answer}
            isStreaming={isStreaming}
            onCitationClick={handleCitationClick}
          />
        )}

        {activeTab === "sources" && (
          <div className="space-y-6">
            {totalSources === 0 ? (
              <div className="py-12 text-center">
                <p className="text-sm text-[#A1A1AA]">No sources collected yet.</p>
                <p className="mt-1 text-xs text-[#71717A]">
                  Web snippets from SearchAgent and document chunks from ReaderAgent will appear here.
                </p>
              </div>
            ) : (
              <>
                {webCount > 0 && (
                  <div className="space-y-3">
                    <div className="flex items-center justify-between">
                      <h3 className="flex items-center gap-2 text-xs font-medium uppercase tracking-wider text-[#A1A1AA]">
                        <Globe className="h-3.5 w-3.5 text-sky-400" />
                        Web sources ({webCount})
                      </h3>
                    </div>
                    <div className="space-y-2.5">
                      {sources?.web.map((item, idx) => {
                        const citeIdx = idx + 1;
                        const isHighlighted = highlightedSource === citeIdx;
                        return (
                          <div
                            key={`${item.url}-${idx}`}
                            className={`rounded-xl border p-4 transition-colors ${
                              isHighlighted
                                ? "border-violet-400/50 bg-[#1B1B24]"
                                : "border-white/[0.08] bg-[#1A1A20]/70 hover:border-white/[0.15]"
                            }`}
                          >
                            <div className="flex items-start justify-between gap-3">
                              <div className="min-w-0 flex-1">
                                <div className="flex items-center gap-2">
                                  <span className="inline-flex h-5 min-w-[22px] items-center justify-center rounded border border-white/[0.12] bg-[#141418] px-1.5 font-mono text-[10px] font-medium text-[#E4E4E7] tabular-nums">
                                    [{citeIdx}]
                                  </span>
                                  <a
                                    href={item.url}
                                    target="_blank"
                                    rel="noopener noreferrer"
                                    className="inline-flex min-w-0 items-center gap-1.5 text-sm font-medium text-white hover:text-sky-300"
                                  >
                                    <span className="truncate">
                                      {item.title || item.url}
                                    </span>
                                    <ExternalLink className="h-3.5 w-3.5 shrink-0 text-[#71717A]" />
                                  </a>
                                </div>
                                <p className="mt-1 font-mono text-[11px] text-[#71717A]">
                                  {getDomain(item.url)}
                                </p>
                              </div>
                              <span className="shrink-0 rounded-full border border-white/[0.08] bg-[#141418] px-2 py-0.5 font-mono text-[11px] text-[#A1A1AA] tabular-nums">
                                score {item.score.toFixed(2)}
                              </span>
                            </div>
                            {item.snippet && (
                              <p className="mt-2.5 text-xs leading-relaxed text-[#D4D4D8]">
                                {item.snippet}
                              </p>
                            )}
                          </div>
                        );
                      })}
                    </div>
                  </div>
                )}

                {docCount > 0 && (
                  <div className="space-y-3">
                    <h3 className="flex items-center gap-2 text-xs font-medium uppercase tracking-wider text-[#A1A1AA]">
                      <FileText className="h-3.5 w-3.5 text-violet-400" />
                      Document chunks ({docCount})
                    </h3>
                    <div className="space-y-2.5">
                      {sources?.documents.map((doc, idx) => (
                        <div
                          key={`${doc.chunk_id}-${idx}`}
                          className="rounded-xl border border-white/[0.08] bg-[#1A1A20]/70 p-4"
                        >
                          <div className="flex items-center justify-between gap-3">
                            <span className="truncate font-mono text-xs font-medium text-white">
                              {doc.source}{" "}
                              <span className="text-[#71717A]">· {doc.chunk_id}</span>
                            </span>
                            <span className="shrink-0 rounded-full border border-white/[0.08] bg-[#141418] px-2 py-0.5 font-mono text-[11px] text-[#A1A1AA] tabular-nums">
                              sim {doc.score.toFixed(2)}
                            </span>
                          </div>
                          <p className="mt-2 text-xs leading-relaxed text-[#D4D4D8]">
                            {doc.preview}
                          </p>
                        </div>
                      ))}
                    </div>
                  </div>
                )}
              </>
            )}
          </div>
        )}

        {activeTab === "traces" && (
          <div className="space-y-4">
            {retryHistory.length > 0 && (
              <div className="rounded-xl border border-amber-500/25 bg-amber-500/10 p-3.5">
                <p className="flex items-center gap-1.5 text-xs font-medium text-amber-300">
                  <RefreshCw className="h-3.5 w-3.5" />
                  Conditional retry routing triggered ({retryHistory.length}/2)
                </p>
                <ul className="mt-2 space-y-1 text-xs text-amber-100/90">
                  {retryHistory.map((r) => (
                    <li key={r.attempt} className="font-mono text-[11px]">
                      Attempt {r.attempt}: {r.reason}
                    </li>
                  ))}
                </ul>
              </div>
            )}

            <div className="space-y-2.5">
              {buildTraceRows().map((row) => (
                <div
                  key={row.agent}
                  className="rounded-xl border border-white/[0.08] bg-[#1A1A20]/70 p-4"
                >
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex items-center gap-2.5">
                      <span className="text-sm font-medium text-white">
                        {row.agent}
                      </span>
                      <span
                        className={`rounded-full px-2 py-0.5 font-mono text-[10px] uppercase ${
                          row.status === "done"
                            ? "bg-emerald-500/15 text-[#34D399]"
                            : row.status === "running"
                            ? "bg-violet-500/15 text-violet-300"
                            : row.status === "failed"
                            ? "bg-rose-500/15 text-rose-300"
                            : "bg-white/[0.06] text-[#71717A]"
                        }`}
                      >
                        {row.status}
                      </span>
                    </div>
                    <span className="font-mono text-xs text-[#A1A1AA] tabular-nums">
                      {formatDuration(row.latency_ms)}
                    </span>
                  </div>

                  <dl className="mt-3 space-y-1.5 text-xs">
                    <div className="flex gap-2">
                      <dt className="w-14 shrink-0 text-[#71717A]">Input</dt>
                      <dd className="min-w-0 flex-1 break-words text-[#D4D4D8]">
                        {row.input}
                      </dd>
                    </div>
                    <div className="flex gap-2">
                      <dt className="w-14 shrink-0 text-[#71717A]">Output</dt>
                      <dd className="min-w-0 flex-1 break-words text-[#A1A1AA]">
                        {row.output}
                      </dd>
                    </div>
                  </dl>
                </div>
              ))}
            </div>
          </div>
        )}

        {activeTab === "evaluation" && (
          <div>
            {!criticScore ? (
              <div className="py-12 text-center">
                <p className="text-sm text-[#A1A1AA]">
                  No Critic evaluation available yet.
                </p>
                <p className="mt-1 text-xs text-[#71717A]">
                  Run a query to view LLM Score, Verified Score, and 5-dimension explanations.
                </p>
              </div>
            ) : (
              <div className="space-y-5">
                <div className="grid grid-cols-1 gap-3 sm:grid-cols-3 tabular-nums">
                  <div className="rounded-xl border border-white/[0.08] bg-[#1A1A20] p-4">
                    <p className="text-xs text-[#A1A1AA]">Overall (0.6 / 0.4)</p>
                    <div className="mt-1.5 flex items-center gap-2.5">
                      <span className="font-mono text-2xl font-semibold text-white">
                        {criticScore.final_score.toFixed(2)}
                      </span>
                      <span
                        className={`rounded-md border px-2 py-0.5 font-mono text-[10px] font-semibold uppercase ${
                          criticScore.passed
                            ? "border-emerald-500/30 bg-emerald-500/15 text-[#34D399]"
                            : "border-amber-500/30 bg-amber-500/15 text-[#F59E0B]"
                        }`}
                      >
                        {criticScore.passed ? "PASS" : "RETRY"}
                      </span>
                    </div>
                  </div>

                  <div className="rounded-xl border border-white/[0.08] bg-[#1A1A20] p-4">
                    <p className="text-xs text-[#A1A1AA]">LLM score</p>
                    <p className="mt-1.5 font-mono text-2xl font-semibold text-white">
                      {criticScore.llm_score.toFixed(2)}
                    </p>
                  </div>

                  <div className="rounded-xl border border-white/[0.08] bg-[#1A1A20] p-4">
                    <p className="text-xs text-[#A1A1AA]">Verified score</p>
                    <p className="mt-1.5 font-mono text-2xl font-semibold text-white">
                      {criticScore.verified_score.toFixed(2)}
                    </p>
                  </div>
                </div>

                <div className="space-y-3">
                  {EVAL_DIMENSIONS.map(({ key, label }) => {
                    const dim = criticScore.dimensions?.[key];
                    const val = dim?.score ?? 0;
                    const pct = Math.max(0, Math.min(100, Math.round(val * 100)));
                    return (
                      <div
                        key={key}
                        className="rounded-xl border border-white/[0.08] bg-[#1A1A20]/60 p-3.5"
                      >
                        <div className="flex items-center justify-between text-xs">
                          <span className="font-medium text-white">{label}</span>
                          <span className="font-mono font-semibold text-[#E4E4E7] tabular-nums">
                            {val.toFixed(2)}
                          </span>
                        </div>
                        <div className="mt-2 h-1.5 w-full overflow-hidden rounded-full bg-[#0E0E12]">
                          <div
                            className="h-full rounded-full bg-gradient-to-r from-[#8B5CF6] via-[#38BDF8] to-[#34D399]"
                            style={{ width: `${pct}%` }}
                          />
                        </div>
                        {dim?.explanation && (
                          <p className="mt-2 text-xs text-[#A1A1AA]">
                            {dim.explanation}
                          </p>
                        )}
                      </div>
                    );
                  })}
                </div>

                <p className="text-xs text-[#71717A]">
                  LLM scores are self-assessed; Verified scores use source cross-checking.
                </p>
              </div>
            )}
          </div>
        )}
      </div>
    </section>
  );
}
