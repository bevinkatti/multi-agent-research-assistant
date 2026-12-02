export type AgentName = "search" | "reader" | "critic" | "synthesizer";
export type AgentRunStatus = "idle" | "running" | "done" | "failed";

export interface AgentStatusEvent {
  agent: AgentName;
  status: Exclude<AgentRunStatus, "idle">;
  latency_ms: number | null;
}

export interface DimensionScore {
  score: number;
  explanation: string;
  passed: boolean;
}

export interface CriticScoreEvent {
  llm_score: number;
  verified_score: number;
  final_score: number;
  dimensions: {
    faithfulness?: DimensionScore;
    relevance?: DimensionScore;
    groundedness?: DimensionScore;
    consistency?: DimensionScore;
    hallucination_safety?: DimensionScore;
    [key: string]: DimensionScore | undefined;
  };
  passed: boolean;
}

export interface RetryEvent {
  attempt: number;
  reason: string;
}

export interface WebSourceItem {
  title: string;
  url: string;
  snippet: string;
  score: number;
}

export interface DocumentSourceItem {
  source: string;
  chunk_id: string;
  preview: string;
  score: number;
}

export interface SourcesEvent {
  web: WebSourceItem[];
  documents: DocumentSourceItem[];
}

export interface DoneEvent {
  total_latency_ms: number;
  cached: boolean;
}

export interface IndexStats {
  document_count: number;
  chunk_count: number;
  last_updated: string | null;
  storage_path: string;
  is_ephemeral: boolean;
  embedding_dim?: number;
  embedding_model?: string;
}

export interface HealthResponse {
  status: string;
  version: string;
  model: string;
  index_size: number;
  document_count: number;
  is_ephemeral: boolean;
  storage_path: string;
  uptime_seconds: number;
}

export interface IngestDetail {
  source: string;
  success: boolean;
  chunks_loaded?: number;
  chunks_added: number;
  error?: string | null;
}

export interface IngestResponse {
  request_id: string;
  total_sources: number;
  successful_sources: number;
  total_chunks_added: number;
  index_size: number;
  stats?: IndexStats;
  details: IngestDetail[];
}

export interface CategoryBreakdownItem {
  count: number;
  faithfulness?: number | null;
  answer_relevancy?: number | null;
  context_recall?: number | null;
  overall: number | null;
  avg_latency_ms: number | null;
  status?: string;
}

export interface EvalReport {
  benchmark_info: {
    total_questions: number;
    successful_questions: number;
    pending_questions?: number;
    failed_questions: number;
    categories: string[];
    status?: string;
    note?: string;
    disclaimer?: string;
  };
  summary: {
    successful_questions: number;
    total_time_seconds: number;
    avg_latency_ms: number;
    overall_ragas_score: number | null;
    faithfulness: number | null;
    answer_relevancy: number | null;
    context_recall: number | null;
  };
  category_breakdown: Record<string, CategoryBreakdownItem>;
  questions?: Array<{
    question_id: number;
    question: string;
    category: string;
    scores: {
      overall: number | null;
    };
    latency_ms: number | null;
    success: boolean;
    status?: string;
  }>;
  config?: {
    llm_model: string;
    embedding_model: string;
    chunk_size: number;
    chunk_overlap: number;
  };
}

export interface EvalProgressEvent {
  index: number;
  total: number;
  question: string;
  category: string;
  status: "running" | "done" | "failed";
  latency_ms: number | null;
}

export interface ToastItem {
  id: string;
  type: "success" | "error";
  title: string;
  message?: string;
}

export const ADMIN_KEY_STORAGE_KEY = "research_admin_api_key";

export function getStoredAdminKey(): string {
  if (typeof window === "undefined") return "";
  try {
    return window.sessionStorage.getItem(ADMIN_KEY_STORAGE_KEY) || "";
  } catch {
    return "";
  }
}

export function setStoredAdminKey(value: string): void {
  if (typeof window === "undefined") return;
  try {
    if (value) {
      window.sessionStorage.setItem(ADMIN_KEY_STORAGE_KEY, value);
    } else {
      window.sessionStorage.removeItem(ADMIN_KEY_STORAGE_KEY);
    }
  } catch {
    // Ignore storage quota / privacy mode errors
  }
}

async function parseErrorMessage(response: Response): Promise<string> {
  const fallback = `Request failed (${response.status})`;
  try {
    const text = await response.text();
    if (!text) return fallback;
    const parsed = JSON.parse(text) as { detail?: string; error?: string; message?: string };
    return parsed.detail || parsed.error || parsed.message || text;
  } catch {
    return fallback;
  }
}

async function streamSSE(
  url: string,
  init: RequestInit,
  onEvent: (event: string, data: unknown) => void
): Promise<void> {
  const response = await fetch(url, init);
  if (!response.ok) {
    const errMsg = await parseErrorMessage(response);
    throw new Error(errMsg);
  }
  if (!response.body) {
    throw new Error("Streaming response body is unavailable.");
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder("utf-8");
  let buffer = "";

  const processFrame = (frame: string) => {
    const trimmed = frame.trim();
    if (!trimmed) return;

    let eventName = "message";
    const dataLines: string[] = [];

    for (const rawLine of trimmed.split(/\r?\n/)) {
      if (rawLine.startsWith(":")) continue;
      if (rawLine.startsWith("event:")) {
        eventName = rawLine.slice(6).trim();
      } else if (rawLine.startsWith("data:")) {
        dataLines.push(rawLine.slice(5).trimStart());
      }
    }

    if (dataLines.length === 0) return;
    const payloadText = dataLines.join("\n");
    try {
      const parsed = JSON.parse(payloadText);
      onEvent(eventName, parsed);
    } catch {
      onEvent(eventName, { raw: payloadText });
    }
  };

  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    buffer = buffer.replace(/\r\n/g, "\n");

    let sepIdx = buffer.indexOf("\n\n");
    while (sepIdx !== -1) {
      const frame = buffer.slice(0, sepIdx);
      buffer = buffer.slice(sepIdx + 2);
      processFrame(frame);
      sepIdx = buffer.indexOf("\n\n");
    }
  }

  buffer += decoder.decode();
  if (buffer.trim()) {
    processFrame(buffer);
  }
}

export async function getHealth(): Promise<HealthResponse> {
  const res = await fetch("/api/health", { cache: "no-store" });
  if (!res.ok) throw new Error(await parseErrorMessage(res));
  return res.json() as Promise<HealthResponse>;
}

export async function getIndexStats(): Promise<IndexStats> {
  const res = await fetch("/api/index/stats", { cache: "no-store" });
  if (!res.ok) throw new Error(await parseErrorMessage(res));
  return res.json() as Promise<IndexStats>;
}

export interface ResearchStreamHandlers {
  onAgentStatus?: (data: AgentStatusEvent) => void;
  onCriticScore?: (data: CriticScoreEvent) => void;
  onRetry?: (data: RetryEvent) => void;
  onSources?: (data: SourcesEvent) => void;
  onToken?: (content: string) => void;
  onDone?: (data: DoneEvent) => void;
  onError?: (message: string) => void;
}

export async function streamResearch(
  query: string,
  handlers: ResearchStreamHandlers,
  signal?: AbortSignal
): Promise<void> {
  await streamSSE(
    "/api/research",
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ query }),
      signal,
    },
    (event, data) => {
      const payload = data as Record<string, unknown>;
      switch (event) {
        case "agent_status":
          handlers.onAgentStatus?.(payload as unknown as AgentStatusEvent);
          break;
        case "critic_score":
          handlers.onCriticScore?.(payload as unknown as CriticScoreEvent);
          break;
        case "retry":
          handlers.onRetry?.(payload as unknown as RetryEvent);
          break;
        case "sources":
          handlers.onSources?.(payload as unknown as SourcesEvent);
          break;
        case "token":
          handlers.onToken?.(String(payload.content || ""));
          break;
        case "done":
          handlers.onDone?.(payload as unknown as DoneEvent);
          break;
        case "error":
          handlers.onError?.(String(payload.message || "Research pipeline error"));
          break;
      }
    }
  );
}

export function ingestDocuments(
  files: File[],
  urls: string[],
  apiKey: string,
  onProgress?: (percent: number) => void
): Promise<IngestResponse> {
  return new Promise((resolve, reject) => {
    const formData = new FormData();
    files.forEach((f) => formData.append("files", f));
    if (urls.length > 0) {
      formData.append("urls", urls.join("\n"));
    }

    const xhr = new XMLHttpRequest();
    xhr.open("POST", "/api/ingest");
    if (apiKey) {
      xhr.setRequestHeader("X-API-Key", apiKey);
    }

    xhr.upload.onprogress = (ev) => {
      if (ev.lengthComputable && onProgress) {
        const pct = Math.min(85, Math.round((ev.loaded / ev.total) * 85));
        onProgress(pct);
      }
    };

    xhr.onload = () => {
      if (xhr.status >= 200 && xhr.status < 300) {
        onProgress?.(100);
        try {
          resolve(JSON.parse(xhr.responseText) as IngestResponse);
        } catch {
          reject(new Error("Invalid JSON response from /api/ingest"));
        }
      } else {
        try {
          const parsed = JSON.parse(xhr.responseText) as { detail?: string };
          reject(new Error(parsed.detail || `Ingest failed (${xhr.status})`));
        } catch {
          reject(new Error(`Ingest failed (${xhr.status})`));
        }
      }
    };

    xhr.onerror = () => reject(new Error("Network error during document ingestion."));
    xhr.send(formData);
  });
}

export async function getLatestEvaluation(): Promise<EvalReport> {
  const res = await fetch("/api/evaluate/latest", { cache: "no-store" });
  if (!res.ok) throw new Error(await parseErrorMessage(res));
  return res.json() as Promise<EvalReport>;
}

export interface EvalStreamHandlers {
  onStart?: (data: { mode?: string; total_questions: number }) => void;
  onProgress?: (data: EvalProgressEvent) => void;
  onScoring?: (message: string) => void;
  onComplete?: (report: EvalReport) => void;
  onError?: (message: string) => void;
}

export async function streamEvaluation(
  mode: "quick" | "full",
  apiKey: string,
  handlers: EvalStreamHandlers,
  signal?: AbortSignal
): Promise<void> {
  await streamSSE(
    "/api/evaluate",
    {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        "X-API-Key": apiKey,
      },
      body: JSON.stringify({ mode, skip_ragas: false }),
      signal,
    },
    (event, data) => {
      const payload = data as Record<string, unknown>;
      switch (event) {
        case "start":
          handlers.onStart?.(payload as { mode?: string; total_questions: number });
          break;
        case "progress":
          handlers.onProgress?.(payload as unknown as EvalProgressEvent);
          break;
        case "scoring":
          handlers.onScoring?.(String(payload.message || "Computing RAGAS metrics..."));
          break;
        case "complete":
          handlers.onComplete?.(payload as unknown as EvalReport);
          break;
        case "error":
          handlers.onError?.(String(payload.message || "Evaluation failed"));
          break;
      }
    }
  );
}
