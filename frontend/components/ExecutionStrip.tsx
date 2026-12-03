"use client";

import {
  ArrowRight,
  Check,
  Clock,
  FileSearch,
  Globe,
  Loader2,
  RefreshCw,
  ShieldCheck,
  Sparkles,
  X,
  Zap,
} from "lucide-react";
import {
  AgentName,
  DoneEvent,
  RetryEvent,
  SourcesEvent,
} from "@/lib/api";
import { AgentRowState, formatDuration } from "@/lib/researchTypes";

interface ExecutionStripProps {
  agents: Record<AgentName, AgentRowState>;
  retryInfo: RetryEvent | null;
  doneInfo: DoneEvent | null;
  sources: SourcesEvent | null;
  indexChunkCount: number | null;
  liveElapsedMs: number | null;
  isResearching: boolean;
}

const STAGES: Array<{
  key: AgentName;
  label: string;
  Icon: typeof Globe;
  accentRing: string;
  accentText: string;
}> = [
  {
    key: "search",
    label: "Search",
    Icon: Globe,
    accentRing: "border-violet-400/35 bg-violet-500/10",
    accentText: "text-violet-300",
  },
  {
    key: "reader",
    label: "Reader",
    Icon: FileSearch,
    accentRing: "border-sky-400/35 bg-sky-500/10",
    accentText: "text-sky-300",
  },
  {
    key: "critic",
    label: "Critic",
    Icon: ShieldCheck,
    accentRing: "border-amber-400/35 bg-amber-500/10",
    accentText: "text-amber-300",
  },
  {
    key: "synthesizer",
    label: "Synthesize",
    Icon: Sparkles,
    accentRing: "border-emerald-400/35 bg-emerald-500/10",
    accentText: "text-emerald-300",
  },
];

export function ExecutionStrip({
  agents,
  retryInfo,
  doneInfo,
  sources,
  indexChunkCount,
  liveElapsedMs,
  isResearching,
}: ExecutionStripProps) {
  const isReaderEmpty =
    agents.reader.status === "done" &&
    (sources ? sources.documents.length === 0 : indexChunkCount === 0);

  const totalLabel = doneInfo
    ? formatDuration(doneInfo.total_latency_ms, true)
    : isResearching && liveElapsedMs !== null
    ? formatDuration(liveElapsedMs, true)
    : "—";

  return (
    <div className="panel-surface flex flex-wrap items-center justify-between gap-4 rounded-2xl px-4 py-3 sm:px-5">
      <div className="flex flex-wrap items-center gap-x-3 gap-y-2.5 sm:gap-x-5">
        {STAGES.map(({ key, label, Icon, accentRing, accentText }, idx) => {
          const state = agents[key];
          const isRunning = state.status === "running";
          const isDone = state.status === "done";
          const isFailed = state.status === "failed";
          const readerMutedEmpty = key === "reader" && isReaderEmpty;

          const subtext =
            state.status === "running"
              ? "Running"
              : isFailed
              ? "Failed"
              : readerMutedEmpty
              ? `${formatDuration(state.latency_ms)} · 0 chunks`
              : state.latency_ms !== null
              ? formatDuration(state.latency_ms)
              : "Idle";

          return (
            <div key={key} className="flex items-center gap-3 sm:gap-4">
              {idx > 0 && (
                <ArrowRight
                  className="hidden h-3.5 w-3.5 text-[#52525B] sm:block"
                  aria-hidden="true"
                />
              )}

              <div className="flex items-center gap-2.5">
                <div
                  className={`flex h-8 w-8 shrink-0 items-center justify-center rounded-full border transition-colors ${
                    isRunning
                      ? `${accentRing} ${accentText}`
                      : isFailed
                      ? "border-rose-500/40 bg-rose-500/10 text-rose-400"
                      : isDone && key === "synthesizer"
                      ? "border-emerald-500/40 bg-emerald-500/15 text-emerald-400"
                      : isDone
                      ? "border-white/[0.12] bg-[#1A1A20] text-[#E4E4E7]"
                      : "border-white/[0.08] bg-[#1A1A20]/70 text-[#71717A]"
                  }`}
                >
                  {isRunning ? (
                    <Loader2 className="h-3.5 w-3.5 animate-spin" />
                  ) : isFailed ? (
                    <X className="h-3.5 w-3.5" />
                  ) : isDone && key === "synthesizer" ? (
                    <Check className="h-3.5 w-3.5" strokeWidth={2.4} />
                  ) : (
                    <Icon className="h-3.5 w-3.5" />
                  )}
                </div>

                <div className="leading-tight">
                  <div className="flex items-center gap-1.5">
                    <span
                      className={`text-xs font-medium ${
                        state.status === "idle"
                          ? "text-[#A1A1AA]"
                          : "text-[#F4F4F5]"
                      }`}
                    >
                      {label}
                    </span>
                    {isDone && key !== "synthesizer" && !readerMutedEmpty && (
                      <Check
                        className="h-3 w-3 text-emerald-400/90"
                        strokeWidth={2.5}
                      />
                    )}
                  </div>
                  <p className="mt-0.5 font-mono text-[11px] text-[#71717A] tabular-nums">
                    {subtext}
                  </p>
                </div>
              </div>
            </div>
          );
        })}
      </div>

      {/* Total Pill + Retry / Cached Indicators */}
      <div className="flex flex-wrap items-center gap-2">
        {retryInfo && (
          <span
            title={retryInfo.reason}
            className="inline-flex items-center gap-1 rounded-full border border-amber-500/30 bg-amber-500/10 px-2.5 py-1 font-mono text-[11px] text-amber-300 tabular-nums"
          >
            <RefreshCw className="h-3 w-3" />
            Retry {retryInfo.attempt}/2
          </span>
        )}
        {doneInfo?.cached && (
          <span className="inline-flex items-center gap-1 rounded-full border border-sky-400/25 bg-sky-500/10 px-2.5 py-1 font-mono text-[11px] text-sky-300">
            <Zap className="h-3 w-3" />
            Cached
          </span>
        )}
        <div className="inline-flex items-center gap-1.5 rounded-full border border-white/[0.08] bg-[#1A1A20] px-3 py-1 font-mono text-xs text-[#E4E4E7] tabular-nums">
          <Clock className="h-3.5 w-3.5 text-[#A1A1AA]" />
          <span className="text-[#A1A1AA]">Total</span>
          <span className="font-medium text-white">{totalLabel}</span>
        </div>
      </div>
    </div>
  );
}
