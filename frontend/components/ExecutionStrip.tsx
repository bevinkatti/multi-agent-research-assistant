"use client";

<<<<<<< HEAD
import {
  ArrowRight,
  BookOpen,
  Clock,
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
=======
import { Check, RefreshCw, Zap } from "lucide-react";
import {
  AgentName,
  AgentRunStatus,
>>>>>>> hf/main
  DoneEvent,
  RetryEvent,
  SourcesEvent,
} from "@/lib/api";
<<<<<<< HEAD
import { AgentRowState, formatDuration } from "@/lib/researchTypes";
=======

export interface AgentRowState {
  status: AgentRunStatus;
  latency_ms: number | null;
}

export function formatDuration(
  ms: number | null | undefined,
  preferOneDecimal = false
): string {
  if (ms === null || ms === undefined) return "";
  if (ms < 1000) return `${Math.round(ms)}ms`;
  const secs = ms / 1000;
  if (preferOneDecimal || secs >= 10) {
    return `${secs.toFixed(1)}s`;
  }
  return `${secs.toFixed(2)}s`;
}
>>>>>>> hf/main

interface ExecutionStripProps {
  agents: Record<AgentName, AgentRowState>;
  retryInfo: RetryEvent | null;
  doneInfo: DoneEvent | null;
  sources: SourcesEvent | null;
  indexChunkCount: number | null;
<<<<<<< HEAD
  liveElapsedMs: number | null;
  isResearching: boolean;
=======
>>>>>>> hf/main
}

const STAGES: Array<{
  key: AgentName;
  label: string;
<<<<<<< HEAD
  Icon: typeof Globe;
  accentRing: string;
  accentText: string;
=======
  dotColor: string;
  checkColor: string;
>>>>>>> hf/main
}> = [
  {
    key: "search",
    label: "Search",
<<<<<<< HEAD
    Icon: Globe,
    accentRing: "border-violet-400/35 bg-violet-500/10",
    accentText: "text-violet-300",
=======
    dotColor: "bg-[#38BDF8]",
    checkColor: "text-[#38BDF8]",
>>>>>>> hf/main
  },
  {
    key: "reader",
    label: "Reader",
<<<<<<< HEAD
    Icon: BookOpen,
    accentRing: "border-sky-400/35 bg-sky-500/10",
    accentText: "text-sky-300",
=======
    dotColor: "bg-[#A78BFA]",
    checkColor: "text-[#A78BFA]",
>>>>>>> hf/main
  },
  {
    key: "critic",
    label: "Critic",
<<<<<<< HEAD
    Icon: ShieldCheck,
    accentRing: "border-amber-400/35 bg-amber-500/10",
    accentText: "text-amber-300",
=======
    dotColor: "bg-[#F59E0B]",
    checkColor: "text-[#F59E0B]",
>>>>>>> hf/main
  },
  {
    key: "synthesizer",
    label: "Synthesize",
<<<<<<< HEAD
    Icon: Sparkles,
    accentRing: "border-emerald-400/35 bg-emerald-500/10",
    accentText: "text-emerald-300",
=======
    dotColor: "bg-[#10B981]",
    checkColor: "text-[#10B981]",
>>>>>>> hf/main
  },
];

export function ExecutionStrip({
  agents,
  retryInfo,
  doneInfo,
  sources,
  indexChunkCount,
<<<<<<< HEAD
  liveElapsedMs,
  isResearching,
=======
>>>>>>> hf/main
}: ExecutionStripProps) {
  const isReaderEmpty =
    agents.reader.status === "done" &&
    (sources ? sources.documents.length === 0 : indexChunkCount === 0);

<<<<<<< HEAD
  const totalLabel = doneInfo
    ? formatDuration(doneInfo.total_latency_ms, true)
    : isResearching && liveElapsedMs !== null
    ? formatDuration(liveElapsedMs, true)
    : "—";

  return (
    <div className="panel-surface flex flex-wrap items-center justify-between gap-4 rounded-2xl px-4 py-3 sm:px-5">
      <div className="flex flex-wrap items-center gap-x-3 gap-y-2.5 sm:gap-x-5">
        {STAGES.map(({ key, label, Icon, accentRing, accentText }, idx) => {
=======
  return (
    <div className="panel-surface flex min-h-[42px] flex-wrap items-center justify-between gap-x-4 gap-y-2 rounded-xl px-4 py-2">
      <div className="flex flex-wrap items-center gap-x-3 gap-y-1.5">
        {STAGES.map(({ key, label, dotColor, checkColor }, idx) => {
>>>>>>> hf/main
          const state = agents[key];
          const isRunning = state.status === "running";
          const isDone = state.status === "done";
          const isFailed = state.status === "failed";
          const readerMutedEmpty = key === "reader" && isReaderEmpty;

<<<<<<< HEAD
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
                      : isDone
                      ? "border-emerald-500/40 bg-emerald-500/15 text-emerald-400"
                      : "border-white/[0.08] bg-[#1A1A20]/70 text-[#71717A]"
                  }`}
                >
                  {isRunning ? (
                    <Loader2 className="h-3.5 w-3.5 animate-spin" />
                  ) : isFailed ? (
                    <X className="h-3.5 w-3.5" />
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
                  </div>
                  <p className="mt-0.5 font-mono text-[11px] text-[#71717A] tabular-nums">
                    {subtext}
                  </p>
                </div>
=======
          return (
            <div key={key} className="flex items-center gap-3">
              {idx > 0 && (
                <span
                  className="text-xs text-slate-700"
                  aria-hidden="true"
                >
                  ·
                </span>
              )}
              <div className="flex items-center gap-1.5 font-mono text-xs">
                {isRunning ? (
                  <span
                    className={`h-2 w-2 animate-pulse rounded-full ${dotColor}`}
                  />
                ) : isFailed ? (
                  <span className="h-2 w-2 rounded-full bg-rose-400" />
                ) : readerMutedEmpty ? (
                  <span className="h-1.5 w-1.5 rounded-full bg-[#64748B]" />
                ) : isDone ? (
                  <Check
                    className={`h-3.5 w-3.5 ${checkColor}`}
                    strokeWidth={2.25}
                  />
                ) : (
                  <span className="h-1.5 w-1.5 rounded-full bg-slate-700" />
                )}

                <span
                  className={
                    isRunning
                      ? "font-medium text-[#F1F5F9]"
                      : isFailed
                      ? "text-rose-300"
                      : readerMutedEmpty
                      ? "text-[#64748B]"
                      : isDone
                      ? "text-[#CBD5E1]"
                      : "text-[#64748B]"
                  }
                >
                  {label}
                </span>

                {readerMutedEmpty ? (
                  <span className="text-[11px] text-[#64748B] tabular-nums">
                    0 chunks
                  </span>
                ) : (
                  state.latency_ms !== null && (
                    <span className="text-[11px] text-[#64748B] tabular-nums">
                      {formatDuration(state.latency_ms)}
                    </span>
                  )
                )}
>>>>>>> hf/main
              </div>
            </div>
          );
        })}
      </div>

<<<<<<< HEAD
      {/* Total Pill + Retry / Cached Indicators */}
      <div className="flex flex-wrap items-center gap-2">
        {retryInfo && (
          <span
            title={retryInfo.reason}
            className="inline-flex items-center gap-1 rounded-full border border-amber-500/30 bg-amber-500/10 px-2.5 py-1 font-mono text-[11px] text-amber-300 tabular-nums"
=======
      <div className="flex items-center gap-3 font-mono text-[11px] tabular-nums">
        {retryInfo && (
          <span
            title={retryInfo.reason}
            className="inline-flex items-center gap-1 rounded-md border border-amber-500/30 bg-amber-500/10 px-2 py-0.5 text-[#F59E0B]"
>>>>>>> hf/main
          >
            <RefreshCw className="h-3 w-3" />
            Retry {retryInfo.attempt}/2
          </span>
        )}
        {doneInfo?.cached && (
<<<<<<< HEAD
          <span className="inline-flex items-center gap-1 rounded-full border border-sky-400/25 bg-sky-500/10 px-2.5 py-1 font-mono text-[11px] text-sky-300">
=======
          <span className="inline-flex items-center gap-1 rounded-md border border-indigo-400/25 bg-indigo-500/10 px-2 py-0.5 text-indigo-300">
>>>>>>> hf/main
            <Zap className="h-3 w-3" />
            Cached
          </span>
        )}
<<<<<<< HEAD
        <div className="inline-flex items-center gap-1.5 rounded-full border border-white/[0.08] bg-[#1A1A20] px-3 py-1 font-mono text-xs text-[#E4E4E7] tabular-nums">
          <Clock className="h-3.5 w-3.5 text-[#A1A1AA]" />
          <span className="text-[#A1A1AA]">Total</span>
          <span className="font-medium text-white">{totalLabel}</span>
        </div>
=======
        {doneInfo && (
          <span className="text-[#94A3B8]">
            {formatDuration(doneInfo.total_latency_ms, true)} total
          </span>
        )}
>>>>>>> hf/main
      </div>
    </div>
  );
}
