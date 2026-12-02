# ============================================================
# config.py — Project-wide settings (Pydantic BaseSettings)
# Reads from environment variables / .env file automatically.
# Import: from config import settings
# ============================================================

from functools import lru_cache
import os
import tempfile
from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """
    Single source of truth for all configuration.
    Values are loaded from .env or environment variables.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # --- LLM Providers ---
    groq_api_key: str = Field(default="", description="Groq API key")
    google_api_key: str = Field(default="", description="Google Gemini API key (optional fallback)")
    anthropic_api_key: str = Field(default="", description="Anthropic API key (optional)")
    deepseek_api_key: str = Field(default="", description="DeepSeek API key (optional)")
    qwen_api_key: str = Field(default="", description="Qwen API key (optional)")

    # --- Web Search ---
    tavily_api_key: str = Field(default="", description="Tavily API key")

    # --- Admin Security ---
    research_api_key: str = Field(
        default="",
        description="Admin API key for X-API-Key protected routes (/api/ingest, /api/evaluate)",
    )

    # --- Model Configuration ---
    default_llm_provider: str = Field(default="groq")
    groq_model_name: str = Field(default="llama-3.3-70b-versatile")
    google_model_name: str = Field(default="gemini-2.0-flash")
    deepseek_model_name: str = Field(default="deepseek/deepseek-chat")
    qwen_model_name: str = Field(default="qwen/qwen3-next-80b-a3b-instruct:free")

    # --- Agent Behavior ---
    agent_timeout_seconds: int = Field(default=30)
    max_retries: int = Field(default=3)
    retry_base_delay: float = Field(default=1.0)
    max_orchestrator_retries: int = Field(default=2)

    # --- Vector Store (ChromaDB) ---
    chroma_persist_dir: str = Field(default="/data/chroma")
    chroma_fallback_dir: str = Field(
        default_factory=lambda: os.path.join(tempfile.gettempdir(), "chroma")
    )
    chroma_collection_name: str = Field(default="research_documents")
    embedding_model: str = Field(default="all-MiniLM-L6-v2")
    chunk_size: int = Field(default=512)
    chunk_overlap: int = Field(default=50)

    # --- Evaluation ---
    eval_output_path: str = Field(default="./eval/benchmark_results.json")

    # --- FastAPI & Performance ---
    api_host: str = Field(default="0.0.0.0")
    api_port: int = Field(default=7860)
    log_level: str = Field(default="INFO")
    rate_limit_research: str = Field(default="5/minute")
    cache_maxsize: int = Field(default=50)
    cache_ttl_seconds: int = Field(default=300)

    @field_validator(
        "groq_api_key",
        "google_api_key",
        "anthropic_api_key",
        "deepseek_api_key",
        "qwen_api_key",
        "tavily_api_key",
        "research_api_key",
        mode="before",
    )
    @classmethod
    def _clean_api_key(cls, v: object) -> str:
        if v is None:
            return ""
        s = str(v).strip()
        if s.startswith("#"):
            return ""
        return s

    def get_llm_model_name(self) -> str:
        """Returns the primary model name based on provider setting."""
        if self.default_llm_provider == "groq":
            return self.groq_model_name
        if self.default_llm_provider == "google":
            return self.google_model_name
        if self.default_llm_provider == "deepseek":
            return self.deepseek_model_name
        if self.default_llm_provider == "qwen":
            return self.qwen_model_name
        return self.groq_model_name


@lru_cache()
def get_settings() -> Settings:
    """Cached settings instance — parsed once per process."""
    return Settings()


settings = get_settings()
