"use client";

import { useRef, useState } from "react";
import ReactMarkdown from "react-markdown";
import rehypeKatex from "rehype-katex";
import remarkGfm from "remark-gfm";
import remarkMath from "remark-math";
import { ChevronDown, ChevronRight, ExternalLink, FileText, Globe } from "lucide-react";
import { DoneEvent, SourcesEvent } from "@/lib/api";
import { formatDuration } from "@/components/ExecutionStrip";

interface AnswerPanelProps {
  answer: string;
  isStreaming: boolean;
  doneInfo: DoneEvent | null;
  sources: SourcesEvent | null;
}

/**
 * Normalize LaTeX delimiters (\(...\), \[...\], and standalone LaTeX [...] blocks)
 * plus citation markers (【1†L1-L4】 / [1]) outside fenced and inline code blocks.
 */
function normalizeMathAndCitations(markdown: string): string {
  if (!markdown) return "";

  const segments = markdown.split(/(```[\s\S]*?```|`[^`\n]+`)/g);
  return segments
    .map((segment, index) => {
      // Odd segments are code blocks or inline code — preserve untouched
      if (index % 2 === 1) return segment;

      // 1. Normalize \[ ... \] display math -> $$ ... $$
      let out = segment.replace(
        /\\\[([\s\S]*?)\\\]/g,
        (_m, expr: string) => `\n$$\n${expr.trim()}\n$$\n`
      );

      // 2. Normalize \( ... \) inline math -> $...$
      out = out.replace(
        /\\\(([\s\S]*?)\\\)/g,
        (_m, expr: string) => `$${expr.trim()}$`
      );

      // 3. Normalize standalone single-bracket LaTeX display lines like [ QK^T / \sqrt{d_k} ]
      out = out.replace(
        /^[ \t]*\[[ \t]*([^\n\]]*(?:\\[a-zA-Z]+|[_^])[^\n\]]*)[ \t]*\][ \t]*$/gm,
        (_m, expr: string) => `\n$$\n${expr.trim()}\n$$\n`
      );

      // 4. Normalize OpenAI/gpt-oss bracket citations 【1†L1-L4】 -> [1](#cite-1)
      out = out.replace(/【([^】]+)】/g, (_full, inner: string) => {
        const nums = inner.match(/\d+/g);
        if (!nums || nums.length === 0) return "";
        return nums.map((n) => `[${n}](#cite-${n})`).join("");
      });

      // 5. Comma-separated numeric citations [1, 2]
      out = out.replace(
        /\[(\d{1,2}(?:\s*,\s*\d{1,2})+)\](?!\(|:)/g,
        (_full, group: string) =>
          group
            .split(",")
            .map((n) => n.trim())
            .filter(Boolean)
            .map((n) => `[${n}](#cite-${n})`)
            .join("")
      );

      // 6. Standalone [1] citations (excluding [1](url) and [1]: ref)
      out = out.replace(
        /(?<!\\)\[(\d{1,2})\](?!\(|:)/g,
        "[$1](#cite-$1)"
      );

      return out;
    })
    .join("");
}

export function AnswerPanel({
  answer,
  isStreaming,
  doneInfo,
  sources,
}: AnswerPanelProps) {
  const [sourcesOpen, setSourcesOpen] = useState(false);
  const sourcesRef = useRef<HTMLDivElement | null>(null);

  const webCount = sources?.web?.length ?? 0;
  const docCount = sources?.documents?.length ?? 0;
  const totalSources = webCount + docCount;

  const formattedAnswer = normalizeMathAndCitations(answer);

  const handleCitationClick = () => {
    setSourcesOpen(true);
    setTimeout(() => {
      sourcesRef.current?.scrollIntoView({ behavior: "smooth", block: "nearest" });
    }, 50);
  };

  return (
    <section className="panel-surface rounded-xl p-6">
      <div className="mb-5 flex flex-wrap items-center justify-between gap-2 border-b border-slate-400/[0.12] pb-3.5">
        <div className="flex items-center gap-2.5">
          <span className="font-mono text-[11px] font-medium uppercase tracking-[0.12em] text-[#94A3B8]">
            Synthesized Answer
          </span>
          {isStreaming && (
            <span className="inline-flex items-center gap-1.5 rounded-full border border-emerald-500/25 bg-emerald-500/10 px-2 py-0.5 font-mono text-[10px] text-[#10B981]">
              <span className="h-1.5 w-1.5 animate-pulse rounded-full bg-[#10B981]" />
              streaming
            </span>
          )}
        </div>

        {doneInfo && (
          <div className="flex items-center gap-2.5 font-mono text-[11px] text-[#64748B] tabular-nums">
            {doneInfo.cached && (
              <span className="rounded-md border border-indigo-400/25 bg-indigo-500/10 px-2 py-0.5 text-indigo-300">
                ⚡ Cached
              </span>
            )}
            <span>{formatDuration(doneInfo.total_latency_ms, true)}</span>
          </div>
        )}
      </div>

      {answer ? (
        <article className="markdown-body">
          <ReactMarkdown
            remarkPlugins={[remarkGfm, remarkMath]}
            rehypePlugins={[rehypeKatex]}
            components={{
              a: ({ href, children, ...props }) => {
                if (href && href.startsWith("#cite-")) {
                  return (
                    <sup className="ml-0.5 inline-block align-baseline">
                      <button
                        type="button"
                        onClick={handleCitationClick}
                        title="View source"
                        className="rounded border border-slate-400/20 bg-[#161C2C] px-1.5 py-0 font-mono text-[10px] leading-[1.4] text-indigo-300 transition-colors hover:border-indigo-400/50 hover:text-white tabular-nums"
                      >
                        {children}
                      </button>
                    </sup>
                  );
                }
                return (
                  <a
                    href={href}
                    target="_blank"
                    rel="noopener noreferrer"
                    {...props}
                  >
                    {children}
                  </a>
                );
              },
            }}
          >
            {formattedAnswer}
          </ReactMarkdown>
          {isStreaming && (
            <span className="ml-1 inline-block h-4 w-1.5 animate-pulse rounded-sm bg-[#6366F1] align-middle" />
          )}
        </article>
      ) : (
        <div className="py-14 text-center">
          <p className="font-mono text-xs text-[#64748B]">
            {isStreaming
              ? "Running SearchAgent and ReaderAgent in parallel, verifying with CriticAgent..."
              : "Ask a research question above to run SearchAgent, ReaderAgent, CriticAgent, and Synthesizer."}
          </p>
        </div>
      )}

      {sources && totalSources > 0 && (
        <div
          ref={sourcesRef}
          className="mt-7 border-t border-slate-400/[0.12] pt-4"
        >
          <button
            type="button"
            onClick={() => setSourcesOpen((prev) => !prev)}
            className="flex w-full items-center justify-between rounded-lg bg-[#161C2C]/70 px-3.5 py-2.5 text-left text-xs transition-colors hover:bg-[#161C2C]"
            aria-expanded={sourcesOpen}
          >
            <span className="flex items-center gap-2 font-mono font-medium text-[#F1F5F9] tabular-nums">
              {sourcesOpen ? (
                <ChevronDown className="h-3.5 w-3.5 text-indigo-400" />
              ) : (
                <ChevronRight className="h-3.5 w-3.5 text-[#94A3B8]" />
              )}
              Sources ({totalSources})
            </span>
            <span className="font-mono text-[11px] text-[#94A3B8] tabular-nums">
              <span className="text-[#38BDF8]">{webCount} web</span>
              <span className="mx-1.5 text-[#64748B]">·</span>
              <span className="text-[#A78BFA]">{docCount} chunks</span>
            </span>
          </button>

          {sourcesOpen && (
            <div className="mt-3 divide-y divide-slate-400/[0.12] rounded-lg border border-slate-400/[0.12] bg-[#0D111A]">
              {sources.web.map((item, idx) => (
                <div key={`${item.url}-${idx}`} className="p-3.5">
                  <div className="flex items-baseline justify-between gap-3">
                    <a
                      href={item.url}
                      target="_blank"
                      rel="noopener noreferrer"
                      className="inline-flex min-w-0 items-center gap-1.5 text-xs font-medium text-[#F1F5F9] hover:text-[#38BDF8]"
                    >
                      <Globe className="h-3.5 w-3.5 shrink-0 text-[#38BDF8]" />
                      <span className="font-mono text-[11px] text-[#94A3B8] tabular-nums">
                        [{idx + 1}]
                      </span>
                      <span className="truncate">{item.title || item.url}</span>
                      <ExternalLink className="h-3 w-3 shrink-0 text-[#64748B]" />
                    </a>
                    <span className="shrink-0 font-mono text-[11px] text-[#64748B] tabular-nums">
                      {item.score.toFixed(2)}
                    </span>
                  </div>
                  <p className="mt-1 truncate font-mono text-[11px] text-[#64748B]">
                    {item.url}
                  </p>
                  {item.snippet && (
                    <p className="mt-1.5 text-xs leading-relaxed text-[#94A3B8]">
                      {item.snippet}
                    </p>
                  )}
                </div>
              ))}

              {sources.documents.map((doc, idx) => (
                <div key={`${doc.chunk_id}-${idx}`} className="p-3.5">
                  <div className="flex items-baseline justify-between gap-3">
                    <span className="inline-flex min-w-0 items-center gap-1.5 font-mono text-xs text-[#F1F5F9]">
                      <FileText className="h-3.5 w-3.5 shrink-0 text-[#A78BFA]" />
                      <span className="truncate">{doc.source}</span>
                      <span className="text-[#64748B]">· {doc.chunk_id}</span>
                    </span>
                    <span className="shrink-0 font-mono text-[11px] text-[#64748B] tabular-nums">
                      sim {doc.score.toFixed(2)}
                    </span>
                  </div>
                  <p className="mt-1.5 text-xs leading-relaxed text-[#94A3B8]">
                    {doc.preview}
                  </p>
                </div>
              ))}
            </div>
          )}
        </div>
      )}
    </section>
  );
}
