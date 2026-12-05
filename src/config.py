"""
Central configuration.

Everything tunable lives here so experiments are reproducible. Reads from a .env
file but every field has a default so the app still imports without one.
"""

import os

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # DRA_ENV_FILE picks another env file; set it empty to read none (the test
    # suite does, so a local .env can't change test results).
    model_config = SettingsConfigDict(
        env_file=os.environ.get("DRA_ENV_FILE", ".env") or None, extra="ignore"
    )

    # API keys (set in .env)
    gemini_api_key: str = ""
    gemini_api_keys: str = ""  # comma-separated extras for rotation
    tavily_api_key: str = ""

    # Database (matches the docker-compose Postgres+pgvector service, host port 5433)
    database_url: str = "postgresql://research:research@localhost:5433/research"

    # Model registry
    primary_provider: str = "gemini"  # "gemini" | "ollama"
    gemini_model: str = "gemini-2.5-flash"
    ollama_model: str = "qwen2.5:7b"  # fits RTX 4050 6GB, good at JSON
    ollama_base_url: str = "http://localhost:11434"

    # Local embedding model (384 dims -> matches vector(384) in migrations/001_init.sql).
    # bge-small-en-v1.5 reads 512 tokens, so a whole 500-token chunk is embedded.
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_dim: int = 384
    # Instruction BGE models expect in front of retrieval queries (not passages).
    embedding_query_prefix: str = "Represent this sentence for searching relevant passages: "

    # Cross-encoder reranker (local, lazy-loaded; skips if download fails)
    reranker_model: str = "BAAI/bge-reranker-base"

    # RAG knobs
    chunk_size_tokens: int = 500
    chunk_overlap_tokens: int = 50
    # Whole pages are chunked; this only guards against pathological pages
    # (a 200k-character page is ~75 chunks).
    max_page_chars: int = 200_000
    # Don't re-read a URL stored within this many days.
    refetch_after_days: float = 7.0
    retrieval_k: int = 5
    overfetch_k: int = 20
    rrf_k: int = 60
    memory_hit_threshold: float = 0.78

    max_subquestions: int = 6
    max_corrective_retries: int = 1

    # How many agent runs in flight at once during eval
    eval_concurrency: int = 2

    # Cost & latency budget
    max_tokens_per_query: int = 120_000

    # DEBUG | INFO | WARNING | ERROR
    log_level: str = "INFO"

    # Observability (optional; no-ops if blank)
    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""
    langfuse_host: str = "http://localhost:3000"

    @property
    def gemini_key_list(self) -> list[str]:
        """All Gemini keys to rotate over (extras + the single key)."""
        keys = [k.strip() for k in self.gemini_api_keys.split(",") if k.strip()]
        if self.gemini_api_key and self.gemini_api_key not in keys:
            keys.append(self.gemini_api_key)
        return keys


settings = Settings()
