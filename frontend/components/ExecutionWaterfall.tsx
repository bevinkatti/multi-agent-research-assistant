"use client";

import { AgentName, DoneEvent, SourcesEvent } from "@/lib/api";
import { AgentRowState, formatDuration } from "@/components/ExecutionStrip";

interface ExecutionWaterfallProps {
  agents: Record<AgentName, AgentRowState>;
  doneInfo: DoneEvent | null;
  sources?: SourcesEvent | null;
  indexChunkCount?: number | null;
}

const TRACE_ROWS: Array<{
  key: AgentName;
  label: string;
  barColor: string;
  dotColor: string;
}> = [
  {
    key: "search",
    label: "SearchAgent",
    barColor: "bg-[#38BDF8]",
    dotColor: "bg-[#38BDF8]",
  },
  {
    key: "reader",
    label: "ReaderAgent",
    barColor: "bg-[#A78BFA]",
    dotColor: "bg-[#A78BFA]",
  },
  {
    key: "critic",
    label: "CriticAgent",
    barColor: "bg-[#F59E0B]",
    dotColor: "bg-[#F59E0B]",
  },
  {
    key: "synthesizer",
    label: "Synthesizer",
    barColor: "bg-[#10B981]",
    dotColor: "bg-[#10B981]",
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
    <section className="panel-surface select-none rounded-xl p-5">
      <div className="mb-4 flex items-center justify-between">
        <h2 className="font-mono text-[11px] font-medium uppercase tracking-[0.12em] text-[#94A3B8]">
          Execution Trace
        </h2>
        <span className="font-mono text-xs text-[#94A3B8] tabular-nums">
          {doneInfo
            ? formatDuration(doneInfo.total_latency_ms, true)
            : anyActive
            ? "live"
            : "—"}
        </span>
      </div>

      {/* Per-agent bars anchored at left (0%) using sqrt scaling so sub-50ms stages remain visible */}
      <div className="space-y-3.5">
        {TRACE_ROWS.map(({ key, label, barColor, dotColor }) => {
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
                    style={{ width: `${widthPct}%` }}
                  />
                )}
              </div>
            </div>
          );
        })}
      </div>
    </section>
  );
}
