# ============================================================
# tools/chroma_store.py
#
# ChromaDB PersistentClient vector store with:
# - Startup writability probe on primary path (/data/chroma)
# - Honest fallback to /tmp/chroma with is_ephemeral flag
# - sentence-transformers embeddings (all-MiniLM-L6-v2, 384-dim)
# - Duplicate chunk prevention via chunk_id checks
# - Typed result schema (RetrievalResult, SearchResponse)
# - Accurate document_count, chunk_count, and last_updated stats
# ============================================================

import asyncio
import os
import tempfile
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

# Disable Chroma telemetry before importing chromadb
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")
os.environ.setdefault("CHROMA_ANONYMIZED_TELEMETRY", "False")

import chromadb
from chromadb.config import Settings as ChromaSettings
from sentence_transformers import SentenceTransformer

from config import settings
from logger import get_logger, AgentCallLogger
from tools.pdf_loader import Chunk

logger = get_logger(__name__)


# ── Typed Schema ───────────────────────────────────────────────────────────────

@dataclass
class RetrievalResult:
    """A single retrieved chunk with its cosine similarity score."""
    chunk_id: str
    text: str
    source: str
    score: float
    chunk_index: int
    metadata: dict = field(default_factory=dict)

    def __repr__(self) -> str:
        return (
            f"RetrievalResult(score={self.score:.3f}, "
            f"source={self.source!r}, chunk={self.chunk_index})"
        )


@dataclass
class SearchResponse:
    """Response returned to the agent layer after retrieval."""
    query: str
    results: list[RetrievalResult] = field(default_factory=list)
    success: bool = True
    error: Optional[str] = None

    def to_context_string(self, max_chunk_chars: int = 400) -> str:
        """
        Formats retrieved chunks into a lean LLM-ready context string.
        Each chunk is truncated to max_chunk_chars for prompt efficiency.
        """
        if not self.success:
            return f"Retrieval failed: {self.error}"
        if not self.results:
            return "No relevant documents found in the knowledge base."

        parts = []
        for i, r in enumerate(self.results, 1):
            snippet = r.text.strip()[:max_chunk_chars]
            parts.append(
                f"[{i}] Source: {r.source} (similarity: {r.score:.2f})\n"
                f"    {snippet}\n"
            )
        return "\n".join(parts)


# ── Storage Path Probe ─────────────────────────────────────────────────────────

def _probe_writable(directory: Path) -> None:
    """Create directory if needed and verify write/delete access via probe file."""
    directory.mkdir(parents=True, exist_ok=True)
    probe_file = directory / f".write_probe_{uuid.uuid4().hex}"
    probe_file.write_text("ok", encoding="utf-8")
    probe_file.unlink()


def resolve_chroma_storage_path(
    primary_path: Optional[str] = None,
    fallback_path: Optional[str] = None,
) -> tuple[Path, bool]:
    """
    Probe primary storage path (/data/chroma) at runtime.
    If writable: return (primary_path, is_ephemeral=False).
    If not writable: log warning via structlog, fall back to /tmp/chroma,
    and return (fallback_path, is_ephemeral=True).
    """
    primary = Path(primary_path or settings.chroma_persist_dir)
    fallback = Path(fallback_path or settings.chroma_fallback_dir)

    try:
        _probe_writable(primary)
        logger.info(
            "chroma_storage_ready",
            storage_path=str(primary),
            is_ephemeral=False,
        )
        return primary, False
    except Exception as exc:
        logger.warning(
            "chroma_primary_storage_unwritable_falling_back",
            primary_path=str(primary),
            fallback_path=str(fallback),
            error=str(exc),
            is_ephemeral=True,
        )
        try:
            _probe_writable(fallback)
            return fallback, True
        except Exception:
            os_temp_fallback = Path(tempfile.gettempdir()) / "chroma"
            _probe_writable(os_temp_fallback)
            return os_temp_fallback, True


# ── Shared Encoder Cache ───────────────────────────────────────────────────────

_encoder_cache: dict[str, SentenceTransformer] = {}


def load_embedding_model(model_name: str = settings.embedding_model) -> SentenceTransformer:
    """
    Load and warm-up SentenceTransformer once per process.
    Prefers local HF cache for instant offline startup, falling back to hub download.
    """
    if model_name in _encoder_cache:
        return _encoder_cache[model_name]

    logger.info("loading_embedding_model", model=model_name)
    try:
        encoder = SentenceTransformer(model_name, local_files_only=True)
    except Exception:
        encoder = SentenceTransformer(model_name)

    # Warm up PyTorch tokenizer & forward pass so first request pays zero cold-start
    encoder.encode(["warmup"], convert_to_numpy=True, show_progress_bar=False)
    _encoder_cache[model_name] = encoder
    logger.info(
        "embedding_model_warmed",
        model=model_name,
        dim=encoder.get_embedding_dimension(),
    )
    return encoder


# ── ChromaDB Vector Store ──────────────────────────────────────────────────────

class ChromaVectorStore:
    """
    ChromaDB PersistentClient-backed vector store for semantic chunk retrieval.
    Uses precomputed L2-normalized all-MiniLM-L6-v2 embeddings with cosine space.
    """

    def __init__(
        self,
        primary_path: Optional[str] = None,
        fallback_path: Optional[str] = None,
        collection_name: Optional[str] = None,
        encoder: Optional[SentenceTransformer] = None,
    ):
        self.storage_path, self.is_ephemeral = resolve_chroma_storage_path(
            primary_path=primary_path,
            fallback_path=fallback_path,
        )
        self.collection_name = collection_name or settings.chroma_collection_name
        self._encoder = encoder or load_embedding_model(settings.embedding_model)
        self._dim = self._encoder.get_embedding_dimension()

        self._client = chromadb.PersistentClient(
            path=str(self.storage_path),
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

        # Hydrate stats from persisted collection metadata
        self._document_sources: set[str] = set()
        self._last_updated: Optional[str] = None
        self._sync_metadata_from_collection()

        logger.info(
            "chroma_vector_store_initialized",
            storage_path=str(self.storage_path),
            is_ephemeral=self.is_ephemeral,
            document_count=len(self._document_sources),
            chunk_count=self._collection.count(),
        )

    def _sync_metadata_from_collection(self) -> None:
        """Read existing metadatas from ChromaDB to hydrate document count & timestamp."""
        count = self._collection.count()
        if count == 0:
            self._document_sources = set()
            self._last_updated = None
            return

        records = self._collection.get(include=["metadatas"])
        metadatas = records.get("metadatas") or []
        sources: set[str] = set()
        timestamps: list[str] = []

        for meta in metadatas:
            if not meta:
                continue
            src = meta.get("source")
            if src:
                sources.add(str(src))
            ts = meta.get("ingested_at")
            if ts:
                timestamps.append(str(ts))

        self._document_sources = sources
        self._last_updated = max(timestamps) if timestamps else None

    def _embed(self, texts: list[str]) -> list[list[float]]:
        """Encode texts into L2-normalized 384-dim float lists."""
        vectors = self._encoder.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
            batch_size=32,
        )
        return vectors.tolist()

    # ── Public API ─────────────────────────────────────────────────────────────

    async def add_chunks(self, chunks: list[Chunk]) -> int:
        """
        Embed and upsert non-duplicate chunks into ChromaDB.
        Returns the number of newly added chunks.
        """
        if not chunks:
            return 0

        with AgentCallLogger(
            logger, "ChromaVectorStore.add_chunks", f"{len(chunks)} chunks"
        ) as call_log:
            # Deduplicate within the incoming batch first
            seen_in_batch: set[str] = set()
            unique_chunks: list[Chunk] = []
            for c in chunks:
                if c.chunk_id not in seen_in_batch:
                    seen_in_batch.add(c.chunk_id)
                    unique_chunks.append(c)

            candidate_ids = [c.chunk_id for c in unique_chunks]
            existing = await asyncio.to_thread(
                self._collection.get, ids=candidate_ids, include=[]
            )
            existing_ids = set(existing.get("ids") or [])
            new_chunks = [c for c in unique_chunks if c.chunk_id not in existing_ids]

            if not new_chunks:
                logger.info("all_chunks_already_indexed", skipped=len(chunks))
                call_log.set_output("0 new chunks (all duplicates)")
                return 0

            texts = [c.text for c in new_chunks]
            embeddings = await asyncio.to_thread(self._embed, texts)
            now_iso = datetime.now(timezone.utc).isoformat()

            metadatas = [
                {
                    "source": str(c.source),
                    "doc_id": str(c.doc_id),
                    "chunk_index": int(c.chunk_index),
                    "ingested_at": now_iso,
                }
                for c in new_chunks
            ]
            ids = [c.chunk_id for c in new_chunks]

            # Add in safe batches for SQLite parameter limits
            batch_size = 200
            for start_idx in range(0, len(new_chunks), batch_size):
                end_idx = start_idx + batch_size
                await asyncio.to_thread(
                    self._collection.add,
                    ids=ids[start_idx:end_idx],
                    embeddings=embeddings[start_idx:end_idx],
                    documents=texts[start_idx:end_idx],
                    metadatas=metadatas[start_idx:end_idx],
                )

            for c in new_chunks:
                self._document_sources.add(str(c.source))
            self._last_updated = now_iso

            added = len(new_chunks)
            skipped = len(chunks) - added
            logger.info(
                "chunks_added_chroma",
                added=added,
                skipped=skipped,
                total_chunks=self._collection.count(),
            )
            call_log.set_output(f"Added {added} chunks, skipped {skipped} duplicates")
            return added

    async def search(
        self,
        query: str,
        k: int = 3,
        min_score: float = 0.0,
    ) -> SearchResponse:
        """
        Semantic search over ChromaDB chunks using precomputed cosine embeddings.
        """
        with AgentCallLogger(logger, "ChromaVectorStore.search", query) as call_log:
            total = self._collection.count()
            if total == 0:
                return SearchResponse(query=query, results=[], success=True)

            try:
                query_embedding = await asyncio.to_thread(self._embed, [query])
                actual_k = min(k, total)

                raw = await asyncio.to_thread(
                    self._collection.query,
                    query_embeddings=query_embedding,
                    n_results=actual_k,
                    include=["documents", "metadatas", "distances"],
                )

                ids_list = (raw.get("ids") or [[]])[0]
                docs_list = (raw.get("documents") or [[]])[0]
                metas_list = (raw.get("metadatas") or [[]])[0]
                dists_list = (raw.get("distances") or [[]])[0]

                results: list[RetrievalResult] = []
                for chunk_id, text, meta, dist in zip(
                    ids_list, docs_list, metas_list, dists_list
                ):
                    similarity = max(0.0, min(1.0, 1.0 - float(dist)))
                    if similarity < min_score:
                        continue
                    meta_dict = meta or {}
                    results.append(
                        RetrievalResult(
                            chunk_id=str(chunk_id),
                            text=str(text),
                            source=str(meta_dict.get("source", "unknown")),
                            score=similarity,
                            chunk_index=int(meta_dict.get("chunk_index", 0)),
                            metadata=meta_dict,
                        )
                    )

                results.sort(key=lambda r: r.score, reverse=True)
                call_log.set_output(
                    f"{len(results)} results, top score={results[0].score:.3f}"
                    if results
                    else "0 results"
                )
                return SearchResponse(query=query, results=results, success=True)

            except Exception as exc:
                logger.error("chroma_search_failed", query=query, error=str(exc))
                return SearchResponse(
                    query=query,
                    success=False,
                    error=f"Search failed: {str(exc)}",
                )

    async def save(self) -> None:
        """PersistentClient persists writes automatically; kept for lifecycle parity."""
        return None

    def get_stats(self) -> dict:
        """
        Return index stats matching GET /api/index/stats contract:
        document_count, chunk_count, last_updated, storage_path, is_ephemeral.
        """
        chunk_count = self._collection.count()
        return {
            "document_count": len(self._document_sources),
            "chunk_count": chunk_count,
            "last_updated": self._last_updated,
            "storage_path": str(self.storage_path),
            "is_ephemeral": self.is_ephemeral,
            "embedding_dim": self._dim,
            "embedding_model": settings.embedding_model,
        }

    def clear(self) -> None:
        """Clear all documents from the collection (primarily for tests)."""
        self._client.delete_collection(self.collection_name)
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        self._document_sources = set()
        self._last_updated = None
        logger.info("chroma_vector_store_cleared")
