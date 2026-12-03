"use client";

import { Sparkles } from "lucide-react";
import { CriticScoreEvent } from "@/lib/api";

interface CriticScorecardProps {
  scorecard: CriticScoreEvent | null;
}

const DIMENSION_LABELS: Array<{ key: string; label: string }> = [
  { key: "faithfulness", label: "Faithfulness" },
  { key: "relevance", label: "Relevance" },
  { key: "groundedness", label: "Groundedness" },
  { key: "consistency", label: "Consistency" },
  { key: "hallucination_safety", label: "Hallucination safety" },
];

export function CriticScorecard({ scorecard }: CriticScorecardProps) {
  return (
    <section className="panel-surface rounded-2xl p-5">
      <div className="mb-4 flex items-center justify-between gap-2">
        <h2 className="flex items-center gap-2 text-sm font-medium text-[#F4F4F5]">
          <Sparkles className="h-4 w-4 text-[#A1A1AA]" />
          <span>Evaluation (Critic)</span>
        </h2>

        {scorecard ? (
          <div className="flex items-center gap-2 font-mono text-xs tabular-nums">
            <span className="text-sm font-semibold text-white">
              {scorecard.final_score.toFixed(2)}
            </span>
            <span
              className={`rounded-md border px-2 py-0.5 text-[10px] font-semibold uppercase tracking-wider ${
                scorecard.passed
                  ? "border-emerald-500/30 bg-emerald-500/15 text-[#34D399]"
                  : "border-amber-500/30 bg-amber-500/15 text-[#F59E0B]"
              }`}
            >
              {scorecard.passed ? "PASS" : "RETRY"}
            </span>
          </div>
        ) : (
          <span className="font-mono text-xs text-[#71717A]">—</span>
        )}
      </div>

      {!scorecard ? (
        <p className="text-xs leading-relaxed text-[#71717A]">
          Awaiting CriticAgent 5-dimension evaluation and source cross-check.
        </p>
      ) : (
        <>
          <div className="mb-4 grid grid-cols-2 gap-2.5 tabular-nums">
            <div className="rounded-xl border border-white/[0.08] bg-[#1A1A20] px-3.5 py-2.5">
              <p className="text-[11px] text-[#A1A1AA]">LLM score</p>
              <p className="mt-1 font-mono text-xl font-semibold text-white">
                {scorecard.llm_score.toFixed(2)}
              </p>
            </div>
            <div className="rounded-xl border border-white/[0.08] bg-[#1A1A20] px-3.5 py-2.5">
              <p className="text-[11px] text-[#A1A1AA]">Verified</p>
              <p className="mt-1 font-mono text-xl font-semibold text-white">
                {scorecard.verified_score.toFixed(2)}
              </p>
            </div>
          </div>

          <div className="space-y-3">
            {DIMENSION_LABELS.map(({ key, label }) => {
              const dim = scorecard.dimensions?.[key];
              const val = dim?.score ?? 0;
              const pct = Math.max(0, Math.min(100, Math.round(val * 100)));

              return (
                <div key={key} className="space-y-1.5">
                  <div className="flex items-center justify-between text-xs">
                    <span className="text-[#D4D4D8]">{label}</span>
                    <span className="font-mono text-[11px] font-medium text-[#E4E4E7] tabular-nums">
                      {val.toFixed(2)}
                    </span>
                  </div>
                  <div className="h-1.5 w-full overflow-hidden rounded-full bg-[#1A1A20]">
                    <div
                      className="h-full rounded-full bg-gradient-to-r from-[#8B5CF6] via-[#38BDF8] to-[#34D399] transition-all duration-500"
                      style={{ width: `${pct}%` }}
                    />
                  </div>
                </div>
              );
            })}
          </div>

          <p className="mt-4 border-t border-white/[0.07] pt-3 text-[11px] leading-relaxed text-[#71717A]">
            LLM scores are self-assessed; Verified scores use source
            cross-checking.
          </p>
        </>
      )}
    </section>
  );
}
