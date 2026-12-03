"use client";

<<<<<<< HEAD
import { Box, Check, Loader2, X } from "lucide-react";
import { AgentName, DoneEvent } from "@/lib/api";
import { AgentRowState, formatDuration } from "@/lib/researchTypes";
=======
import { AgentName, DoneEvent, SourcesEvent } from "@/lib/api";
import { AgentRowState, formatDuration } from "@/components/ExecutionStrip";
>>>>>>> hf/main

interface ExecutionWaterfallProps {
  agents: Record<AgentName, AgentRowState>;
  doneInfo: DoneEvent | null;
<<<<<<< HEAD
=======
  sources?: SourcesEvent | null;
  indexChunkCount?: number | null;
>>>>>>> hf/main
}

const TRACE_ROWS: Array<{
  key: AgentName;
  label: string;
<<<<<<< HEAD
  barGradient: string;
=======
  barColor: string;
  dotColor: string;
>>>>>>> hf/main
}> = [
  {
    key: "search",
    label: "SearchAgent",
<<<<<<< HEAD
    barGradient: "bg-gradient-to-r from-[#6366F1] to-[#A78BFA]",
=======
    barColor: "bg-[#38BDF8]",
    dotColor: "bg-[#38BDF8]",
>>>>>>> hf/main
  },
  {
    key: "reader",
    label: "ReaderAgent",
<<<<<<< HEAD
    barGradient: "bg-gradient-to-r from-[#8B5CF6] to-[#38BDF8]",
=======
    barColor: "bg-[#A78BFA]",
    dotColor: "bg-[#A78BFA]",
>>>>>>> hf/main
  },
  {
    key: "critic",
    label: "CriticAgent",
<<<<<<< HEAD
    barGradient: "bg-gradient-to-r from-[#F59E0B] to-[#FBBF24]",
=======
    barColor: "bg-[#F59E0B]",
    dotColor: "bg-[#F59E0B]",
>>>>>>> hf/main
  },
  {
    key: "synthesizer",
    label: "Synthesizer",
<<<<<<< HEAD
    barGradient: "bg-gradient-to-r from-[#10B981] to-[#34D399]",
=======
    barColor: "bg-[#10B981]",
    dotColor: "bg-[#10B981]",
>>>>>>> hf/main
  },
];

export function ExecutionWaterfall({
  agents,
  doneInfo,
<<<<<<< HEAD
=======
  sources = null,
  indexChunkCount = null,
>>>>>>> hf/main
}: ExecutionWaterfallProps) {
  const durations: Record<AgentName, number> = {
    search: agents.search.latency_ms ?? 0,
    reader: agents.reader.latency_ms ?? 0,
    critic: agents.critic.latency_ms ?? 0,
    synthesizer: agents.synthesizer.latency_ms ?? 0,
  };

  const anyActive = Object.values(agents).some((a) => a.status !== "idle");
  const maxDuration = Math.max(1, ...Object.values(durations));
<<<<<<< HEAD

  return (
    <section className="panel-surface rounded-2xl p-5">
      <div className="mb-4 flex items-center justify-between gap-2">
        <h2 className="flex items-center gap-2 text-sm font-medium text-[#F4F4F5]">
          <Box className="h-4 w-4 text-[#A1A1AA]" />
          <span>Execution trace</span>
        </h2>
        <span className="font-mono text-xs text-[#A1A1AA] tabular-nums">
=======
  const isReaderEmpty =
    agents.reader.status === "done" &&
    (sources ? sources.documents.length === 0 : indexChunkCount === 0);

  return (
    <section className="panel-surface select-none rounded-xl p-5">
      <div className="mb-4 flex items-center justify-between">
        <h2 className="font-mono text-[11px] font-medium uppercase tracking-[0.12em] text-[#94A3B8]">
          Execution Trace
        </h2>
        <span className="font-mono text-xs text-[#94A3B8] tabular-nums">
>>>>>>> hf/main
          {doneInfo
            ? formatDuration(doneInfo.total_latency_ms, true)
            : anyActive
            ? "live"
            : "—"}
        </span>
      </div>

<<<<<<< HEAD
      <div className="space-y-3">
        {TRACE_ROWS.map(({ key, label, barGradient }) => {
=======
      {/* Per-agent bars anchored at left (0%) using sqrt scaling so sub-50ms stages remain visible */}
      <div className="space-y-3.5">
        {TRACE_ROWS.map(({ key, label, barColor, dotColor }) => {
>>>>>>> hf/main
          const state = agents[key];
          const isRunning = state.status === "running";
          const isDone = state.status === "done";
          const isFailed = state.status === "failed";
          const dur = durations[key];
<<<<<<< HEAD
=======
          const readerMutedEmpty = key === "reader" && isReaderEmpty;
>>>>>>> hf/main

          const widthPct =
            state.status === "idle"
              ? 0
              : isRunning && state.latency_ms === null
<<<<<<< HEAD
              ? 42
              : Math.min(
                  100,
                  Math.max(10, Math.round(Math.sqrt(dur / maxDuration) * 100))
                );

          return (
            <div
              key={key}
              className="grid grid-cols-[120px_minmax(0,1fr)_56px] items-center gap-3"
            >
              <div className="flex min-w-0 items-center gap-2">
                {isRunning ? (
                  <Loader2 className="h-3.5 w-3.5 shrink-0 animate-spin text-[#A78BFA]" />
                ) : isFailed ? (
                  <X className="h-3.5 w-3.5 shrink-0 text-rose-400" />
                ) : isDone ? (
                  <Check
                    className="h-3.5 w-3.5 shrink-0 text-[#34D399]"
                    strokeWidth={2.4}
                  />
                ) : (
                  <span className="mx-1 h-1.5 w-1.5 shrink-0 rounded-full bg-[#3F3F46]" />
                )}
                <span
                  className={`truncate text-xs ${
                    state.status === "idle"
                      ? "text-[#71717A]"
                      : "text-[#E4E4E7]"
                  }`}
                >
                  {label}
                </span>
              </div>

              <div className="h-1.5 w-full overflow-hidden rounded-full bg-[#1A1A20]">
                {widthPct > 0 && (
                  <div
                    className={`h-full rounded-full transition-all duration-300 ${
                      isFailed
                        ? "bg-rose-400/80"
                        : isRunning
                        ? `${barGradient} animate-pulse opacity-75`
                        : barGradient
                    }`}
=======
              ? 45
              : Math.min(
                  100,
                  Math.max(12, Math.round(Math.sqrt(dur / maxDuration) * 100))
                );

          const barTone = isFailed
            ? "bg-rose-400/80"
            : isRunning
            ? `${barColor} opacity-75 animate-pulse`
            : readerMutedEmpty
            ? "bg-[#A78BFA]/45"
            : isDone
            ? barColor
            : "bg-transparent";

          return (
            <div key={key} className="space-y-1.5">
              <div className="flex items-center justify-between gap-2 text-xs">
                <div className="flex items-center gap-2">
                  <span
                    className={`h-2 w-2 rounded-full ${
                      isRunning
                        ? `${dotColor} animate-pulse`
                        : isFailed
                        ? "bg-rose-400"
                        : readerMutedEmpty
                        ? "bg-[#A78BFA]/50"
                        : isDone
                        ? dotColor
                        : "bg-slate-700"
                    }`}
                  />
                  <span
                    className={`font-mono text-xs ${
                      state.status === "idle"
                        ? "text-[#64748B]"
                        : "text-[#F1F5F9]"
                    }`}
                  >
                    {label}
                  </span>
                </div>

                <span className="font-mono text-[11px] text-[#94A3B8] tabular-nums">
                  {state.latency_ms !== null ? (
                    readerMutedEmpty ? (
                      <>
                        <span className="text-[#64748B]">no docs · </span>
                        {formatDuration(state.latency_ms)}
                      </>
                    ) : (
                      formatDuration(state.latency_ms)
                    )
                  ) : isRunning ? (
                    "running"
                  ) : (
                    "idle"
                  )}
                </span>
              </div>

              <div className="h-1.5 w-full overflow-hidden rounded-full bg-[#161C2C]">
                {widthPct > 0 && (
                  <div
                    className={`h-full rounded-full transition-all duration-300 ${barTone}`}
>>>>>>> hf/main
                    style={{ width: `${widthPct}%` }}
                  />
                )}
              </div>
<<<<<<< HEAD

              <span className="text-right font-mono text-[11px] text-[#A1A1AA] tabular-nums">
                {state.latency_ms !== null
                  ? formatDuration(state.latency_ms)
                  : isRunning
                  ? "..."
                  : "—"}
              </span>
=======
>>>>>>> hf/main
            </div>
          );
        })}
      </div>
    </section>
  );
}
