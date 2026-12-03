"use client";

import { useRef, useState } from "react";
import {
  AlertTriangle,
  Database,
  Eye,
  EyeOff,
  FileUp,
  KeyRound,
  Link2,
  Loader2,
  Trash2,
} from "lucide-react";
import { IndexStats, IngestResponse, ingestDocuments } from "@/lib/api";

interface DocumentUploadProps {
  apiKey: string;
  onApiKeyChange: (val: string) => void;
  stats: IndexStats | null;
  onStatsUpdated: () => Promise<void>;
  onToast: (type: "success" | "error", title: string, message?: string) => void;
}

export function DocumentUpload({
  apiKey,
  onApiKeyChange,
  stats,
  onStatsUpdated,
  onToast,
}: DocumentUploadProps) {
  const [showKey, setShowKey] = useState(false);
  const [selectedFiles, setSelectedFiles] = useState<File[]>([]);
  const [urlsInput, setUrlsInput] = useState("");
  const [isDragging, setIsDragging] = useState(false);
  const [isUploading, setIsUploading] = useState(false);
  const [progressPct, setProgressPct] = useState(0);
  const [lastResult, setLastResult] = useState<IngestResponse | null>(null);

  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const handleFilesSelected = (files: FileList | null) => {
    if (!files) return;
    const pdfs = Array.from(files).filter((f) =>
      f.name.toLowerCase().endsWith(".pdf")
    );
    if (pdfs.length !== files.length) {
      onToast("error", "Unsupported file skipped", "Only .pdf files are accepted.");
    }
    if (pdfs.length > 0) {
      setSelectedFiles((prev) => {
        const names = new Set(prev.map((p) => p.name));
        return [...prev, ...pdfs.filter((p) => !names.has(p.name))];
      });
    }
  };

  const handleDrop = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setIsDragging(false);
    handleFilesSelected(e.dataTransfer.files);
  };

  const handleIngest = async (e: React.FormEvent) => {
    e.preventDefault();
    const urls = urlsInput
      .split(/\r?\n/)
      .map((u) => u.trim())
      .filter(Boolean);

    if (selectedFiles.length === 0 && urls.length === 0) {
      onToast("error", "Nothing to ingest", "Drop a PDF or enter a URL first.");
      return;
    }

    if (!apiKey.trim()) {
      onToast(
        "error",
        "Admin API Key required",
        "Enter RESEARCH_API_KEY in the Admin API Key field."
      );
      return;
    }

    setIsUploading(true);
    setProgressPct(10);

    try {
      const response = await ingestDocuments(
        selectedFiles,
        urls,
        apiKey.trim(),
        (pct) => setProgressPct(pct)
      );
      setProgressPct(100);
      setLastResult(response);
      setSelectedFiles([]);
      setUrlsInput("");
      await onStatsUpdated();

      onToast(
        "success",
        "Documents ingested",
        `Added ${response.total_chunks_added} new chunk(s) across ${response.successful_sources}/${response.total_sources} source(s).`
      );
    } catch (err) {
      const msg = err instanceof Error ? err.message : "Ingestion failed";
      onToast("error", "Ingestion failed", msg);
    } finally {
      setIsUploading(false);
      setTimeout(() => setProgressPct(0), 600);
    }
  };

  return (
    <div className="space-y-6">
      <header className="space-y-1.5">
        <h1 className="text-2xl font-semibold tracking-tight text-white">
          Document library
        </h1>
        <p className="text-sm text-[#A1A1AA]">
          Upload PDFs or scrape web articles into ChromaDB for ReaderAgent retrieval.
        </p>
      </header>

      {stats?.is_ephemeral && (
        <div className="flex items-center gap-2.5 rounded-xl border border-amber-500/30 bg-amber-500/10 px-4 py-2.5 text-xs text-amber-200">
          <AlertTriangle className="h-4 w-4 shrink-0 text-[#F59E0B]" />
          <span>Index resets on restart — uploads are session-only.</span>
        </div>
      )}

      <div className="grid items-start gap-6 xl:grid-cols-[minmax(0,1fr)_330px]">
        {/* Left: Ingestion Card */}
        <form
          onSubmit={handleIngest}
          className="panel-surface space-y-5 rounded-2xl p-6"
        >
          <div className="flex items-center justify-between border-b border-white/[0.08] pb-3.5">
            <h2 className="text-sm font-medium text-white">
              Ingest PDFs & Web Articles
            </h2>
            <span className="font-mono text-[11px] text-[#71717A] tabular-nums">
              512-char chunks · 50 overlap
            </span>
          </div>

          <div>
            <label className="mb-1.5 flex items-center gap-1.5 text-xs text-[#A1A1AA]">
              <KeyRound className="h-3.5 w-3.5 text-[#A78BFA]" />
              Admin API Key (sessionStorage)
            </label>
            <div className="relative">
              <input
                type={showKey ? "text" : "password"}
                value={apiKey}
                onChange={(e) => onApiKeyChange(e.target.value)}
                placeholder="Enter RESEARCH_API_KEY to authorize uploads"
                autoComplete="off"
                className="w-full rounded-xl border border-white/[0.08] bg-[#1A1A20] py-2.5 pl-3.5 pr-10 font-mono text-xs text-white placeholder-[#71717A] transition-colors focus:border-white/25 focus:outline-none"
              />
              <button
                type="button"
                onClick={() => setShowKey((prev) => !prev)}
                className="absolute right-3 top-1/2 -translate-y-1/2 text-[#71717A] hover:text-white"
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

          <div>
            <div
              onDragOver={(e) => {
                e.preventDefault();
                setIsDragging(true);
              }}
              onDragLeave={() => setIsDragging(false)}
              onDrop={handleDrop}
              onClick={() => fileInputRef.current?.click()}
              role="button"
              tabIndex={0}
              onKeyDown={(e) => {
                if (e.key === "Enter" || e.key === " ") {
                  fileInputRef.current?.click();
                }
              }}
              className={`flex cursor-pointer flex-col items-center justify-center rounded-2xl border border-dashed px-4 py-8 text-center transition-colors ${
                isDragging
                  ? "border-violet-400/60 bg-violet-500/10"
                  : "border-white/[0.12] bg-[#0E0E12] hover:border-white/25 hover:bg-[#1A1A20]/50"
              }`}
            >
              <FileUp className="mb-2.5 h-6 w-6 text-[#A78BFA]" />
              <p className="text-xs font-medium text-white">
                Drag & drop PDF files here, or click to browse
              </p>
              <p className="mt-1 font-mono text-[11px] text-[#71717A]">
                Max 25 MB per file · embedded with all-MiniLM-L6-v2
              </p>
              <input
                ref={fileInputRef}
                type="file"
                accept=".pdf,application/pdf"
                multiple
                onChange={(e) => handleFilesSelected(e.target.files)}
                className="hidden"
              />
            </div>

            {selectedFiles.length > 0 && (
              <ul className="mt-3 divide-y divide-white/[0.06] rounded-xl border border-white/[0.08] bg-[#1A1A20]">
                {selectedFiles.map((file) => (
                  <li
                    key={file.name}
                    className="flex items-center justify-between px-3.5 py-2.5 font-mono text-[11px]"
                  >
                    <span className="truncate text-white">
                      {file.name}{" "}
                      <span className="text-[#71717A] tabular-nums">
                        ({(file.size / 1024).toFixed(0)} KB)
                      </span>
                    </span>
                    <button
                      type="button"
                      onClick={() =>
                        setSelectedFiles((prev) =>
                          prev.filter((f) => f.name !== file.name)
                        )
                      }
                      className="text-[#71717A] hover:text-rose-400"
                      aria-label={`Remove ${file.name}`}
                    >
                      <Trash2 className="h-3.5 w-3.5" />
                    </button>
                  </li>
                ))}
              </ul>
            )}
          </div>

          <div>
            <label className="mb-1.5 flex items-center gap-1.5 text-xs text-[#A1A1AA]">
              <Link2 className="h-3.5 w-3.5 text-sky-300" />
              Article or PDF URLs (one per line)
            </label>
            <textarea
              rows={3}
              value={urlsInput}
              onChange={(e) => setUrlsInput(e.target.value)}
              placeholder={
                "https://arxiv.org/pdf/1706.03762\nhttps://lilianweng.github.io/posts/2023-06-23-agent/"
              }
              className="w-full rounded-xl border border-white/[0.08] bg-[#1A1A20] p-3 font-mono text-xs text-white placeholder-[#71717A] transition-colors focus:border-white/25 focus:outline-none"
            />
          </div>

          {isUploading && (
            <div className="space-y-1.5">
              <div className="flex justify-between font-mono text-[11px] text-[#A1A1AA] tabular-nums">
                <span>Indexing into ChromaDB...</span>
                <span>{progressPct}%</span>
              </div>
              <div className="h-1.5 w-full overflow-hidden rounded-full bg-[#1A1A20]">
                <div
                  className="h-full rounded-full bg-gradient-to-r from-[#8B5CF6] via-[#38BDF8] to-[#34D399] transition-all duration-300"
                  style={{ width: `${progressPct}%` }}
                />
              </div>
            </div>
          )}

          <button
            type="submit"
            disabled={isUploading}
            className="inline-flex items-center justify-center gap-2 rounded-xl bg-[#F4F4F5] px-4 py-2 text-xs font-medium text-[#09090B] transition-colors hover:bg-white disabled:cursor-not-allowed disabled:opacity-50"
          >
            {isUploading ? (
              <>
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
                Ingesting...
              </>
            ) : (
              "Ingest documents"
            )}
          </button>

          {lastResult && (
            <div className="rounded-xl border border-white/[0.08] bg-[#0E0E12] p-3.5 font-mono text-xs">
              <p className="text-[#34D399] tabular-nums">
                Last ingest: +{lastResult.total_chunks_added} chunks (
                {lastResult.successful_sources}/{lastResult.total_sources}{" "}
                sources)
              </p>
              <div className="mt-2 space-y-1">
                {lastResult.details.map((d, i) => (
                  <p
                    key={`${d.source}-${i}`}
                    className={`truncate text-[11px] tabular-nums ${
                      d.success ? "text-[#A1A1AA]" : "text-rose-300"
                    }`}
                  >
                    {d.success ? "✓" : "✕"} {d.source} —{" "}
                    {d.success ? `${d.chunks_added} added` : d.error}
                  </p>
                ))}
              </div>
            </div>
          )}
        </form>

        {/* Right Panel: Index Status */}
        <aside className="panel-surface space-y-5 rounded-2xl p-5 xl:sticky xl:top-6">
          <div className="flex items-center justify-between">
            <h2 className="flex items-center gap-2 text-sm font-medium text-white">
              <Database className="h-4 w-4 text-[#A1A1AA]" />
              Index status
            </h2>
            {stats && (
              <span
                className={`rounded-md border px-2 py-0.5 font-mono text-[10px] font-semibold uppercase tracking-wider ${
                  stats.is_ephemeral
                    ? "border-amber-500/30 bg-amber-500/15 text-[#F59E0B]"
                    : "border-emerald-500/30 bg-emerald-500/15 text-[#34D399]"
                }`}
              >
                {stats.is_ephemeral ? "Ephemeral" : "Persistent"}
              </span>
            )}
          </div>

          <div className="grid grid-cols-2 gap-2.5 tabular-nums">
            <div className="rounded-xl border border-white/[0.08] bg-[#1A1A20] px-3.5 py-2.5">
              <p className="text-[11px] text-[#A1A1AA]">Documents</p>
              <p className="mt-1 font-mono text-xl font-semibold text-white">
                {stats?.document_count ?? 0}
              </p>
            </div>
            <div className="rounded-xl border border-white/[0.08] bg-[#1A1A20] px-3.5 py-2.5">
              <p className="text-[11px] text-[#A1A1AA]">Total chunks</p>
              <p className="mt-1 font-mono text-xl font-semibold text-white">
                {stats?.chunk_count ?? 0}
              </p>
            </div>
          </div>

          <dl className="space-y-2.5 border-t border-white/[0.07] pt-4 font-mono text-xs">
            <div className="flex items-center justify-between gap-3">
              <dt className="text-[#71717A]">Storage mode</dt>
              <dd className="text-[#F4F4F5]">
                {stats
                  ? stats.is_ephemeral
                    ? "Ephemeral (/tmp)"
                    : "ChromaDB Disk"
                  : "—"}
              </dd>
            </div>
            <div className="flex items-center justify-between gap-3">
              <dt className="shrink-0 text-[#71717A]">Path</dt>
              <dd className="truncate text-[#A1A1AA]">
                {stats?.storage_path || "—"}
              </dd>
            </div>
            <div className="flex items-center justify-between gap-3">
              <dt className="shrink-0 text-[#71717A]">Last updated</dt>
              <dd className="truncate text-[#A1A1AA] tabular-nums">
                {stats?.last_updated
                  ? new Date(stats.last_updated).toLocaleString()
                  : "Never"}
              </dd>
            </div>
            <div className="flex items-center justify-between gap-3">
              <dt className="shrink-0 text-[#71717A]">Embeddings</dt>
              <dd className="text-[#A1A1AA] tabular-nums">
                {stats?.embedding_model || "all-MiniLM-L6-v2"} (
                {stats?.embedding_dim ?? 384}d)
              </dd>
            </div>
          </dl>
        </aside>
      </div>
    </div>
  );
}
