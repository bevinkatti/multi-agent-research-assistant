"use client";

import { Box, Check, Loader2, X } from "lucide-react";
import { AgentName, DoneEvent, SourcesEvent } from "@/lib/api";
import { AgentRowState, formatDuration } from "@/lib/researchTypes";

interface ExecutionWaterfallProps {
  agents: Record<AgentName, AgentRowState>;
  doneInfo: DoneEvent | null;
  sources?: SourcesEvent | null;
  indexChunkCount?: number | null;
}

const TRACE_ROWS: Array<{
  key: AgentName;
  label: string;
  barGradient: string;
}> = [
  {
    key: "search",
    label: "SearchAgent",
    barGradient: "bg-gradient-to-r from-[#6366F1] to-[#A78BFA]",
  },
  {
    key: "reader",
    label: "ReaderAgent",
    barGradient: "bg-gradient-to-r from-[#8B5CF6] to-[#38BDF8]",
  },
  {
    key: "critic",
    label: "CriticAgent",
    barGradient: "bg-gradient-to-r from-[#F59E0B] to-[#FBBF24]",
  },
  {
    key: "synthesizer",
    label: "Synthesizer",
    barGradient: "bg-gradient-to-r from-[#10B981] to-[#34D399]",
  },
];

export function ExecutionWaterfall({
  agents,
  doneInfo,
  sources = null,
  indexChunkCount = null,
}: ExecutionWaterfallProps) {
  const durations: Record<AgentName, number> = {
    search: agents.search.latency_ms ?? 0,
    reader: agents.reader.latency_ms ?? 0,
    critic: agents.critic.latency_ms ?? 0,
    synthesizer: agents.synthesizer.latency_ms ?? 0,
  };

  const anyActive = Object.values(agents).some((a) => a.status !== "idle");
  const maxDuration = Math.max(1, ...Object.values(durations));
  const isReaderEmpty =
    agents.reader.status === "done" &&
    (sources ? sources.documents.length === 0 : indexChunkCount === 0);

  return (
    <section className="panel-surface rounded-2xl p-5">
      <div className="mb-4 flex items-center justify-between gap-2">
        <h2 className="flex items-center gap-2 text-sm font-medium text-[#F4F4F5]">
          <Box className="h-4 w-4 text-[#A1A1AA]" />
          <span>Execution trace</span>
        </h2>
        <span className="font-mono text-xs text-[#A1A1AA] tabular-nums">
          {doneInfo
            ? formatDuration(doneInfo.total_latency_ms, true)
            : anyActive
            ? "live"
            : "—"}
        </span>
      </div>

      <div className="space-y-3">
        {TRACE_ROWS.map(({ key, label, barGradient }) => {
          const state = agents[key];
          const isRunning = state.status === "running";
          const isDone = state.status === "done";
          const isFailed = state.status === "failed";
          const dur = durations[key];
          const readerMutedEmpty = key === "reader" && isReaderEmpty;

          const widthPct =
            state.status === "idle"
              ? 0
              : isRunning && state.latency_ms === null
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
                    className={`h-3.5 w-3.5 shrink-0 ${
                      readerMutedEmpty ? "text-[#71717A]" : "text-[#34D399]"
                    }`}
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
                        : readerMutedEmpty
                        ? "bg-violet-400/40"
                        : barGradient
                    }`}
                    style={{ width: `${widthPct}%` }}
                  />
                )}
              </div>

              <span className="text-right font-mono text-[11px] text-[#A1A1AA] tabular-nums">
                {state.latency_ms !== null
                  ? formatDuration(state.latency_ms)
                  : isRunning
                  ? "..."
                  : "—"}
              </span>
            </div>
          );
        })}
      </div>
    </section>
  );
}
