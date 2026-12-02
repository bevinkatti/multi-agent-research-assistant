"use client";

import { Check, RefreshCw, Zap } from "lucide-react";
import {
  AgentName,
  AgentRunStatus,
  DoneEvent,
  RetryEvent,
  SourcesEvent,
} from "@/lib/api";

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

interface ExecutionStripProps {
  agents: Record<AgentName, AgentRowState>;
  retryInfo: RetryEvent | null;
  doneInfo: DoneEvent | null;
  sources: SourcesEvent | null;
  indexChunkCount: number | null;
}

const STAGES: Array<{
  key: AgentName;
  label: string;
  dotColor: string;
  checkColor: string;
}> = [
  {
    key: "search",
    label: "Search",
    dotColor: "bg-[#38BDF8]",
    checkColor: "text-[#38BDF8]",
  },
  {
    key: "reader",
    label: "Reader",
    dotColor: "bg-[#A78BFA]",
    checkColor: "text-[#A78BFA]",
  },
  {
    key: "critic",
    label: "Critic",
    dotColor: "bg-[#F59E0B]",
    checkColor: "text-[#F59E0B]",
  },
  {
    key: "synthesizer",
    label: "Synthesize",
    dotColor: "bg-[#10B981]",
    checkColor: "text-[#10B981]",
  },
];

export function ExecutionStrip({
  agents,
  retryInfo,
  doneInfo,
  sources,
  indexChunkCount,
}: ExecutionStripProps) {
  const isReaderEmpty =
    agents.reader.status === "done" &&
    (sources ? sources.documents.length === 0 : indexChunkCount === 0);

  return (
    <div className="panel-surface flex min-h-[42px] flex-wrap items-center justify-between gap-x-4 gap-y-2 rounded-xl px-4 py-2">
      <div className="flex flex-wrap items-center gap-x-3 gap-y-1.5">
        {STAGES.map(({ key, label, dotColor, checkColor }, idx) => {
          const state = agents[key];
          const isRunning = state.status === "running";
          const isDone = state.status === "done";
          const isFailed = state.status === "failed";
          const readerMutedEmpty = key === "reader" && isReaderEmpty;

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
              </div>
            </div>
          );
        })}
      </div>

      <div className="flex items-center gap-3 font-mono text-[11px] tabular-nums">
        {retryInfo && (
          <span
            title={retryInfo.reason}
            className="inline-flex items-center gap-1 rounded-md border border-amber-500/30 bg-amber-500/10 px-2 py-0.5 text-[#F59E0B]"
          >
            <RefreshCw className="h-3 w-3" />
            Retry {retryInfo.attempt}/2
          </span>
        )}
        {doneInfo?.cached && (
          <span className="inline-flex items-center gap-1 rounded-md border border-indigo-400/25 bg-indigo-500/10 px-2 py-0.5 text-indigo-300">
            <Zap className="h-3 w-3" />
            Cached
          </span>
        )}
        {doneInfo && (
          <span className="text-[#94A3B8]">
            {formatDuration(doneInfo.total_latency_ms, true)} total
          </span>
        )}
      </div>
    </div>
  );
}
