"""
utils/config.py
---------------
Centralised configuration for Role 2.
All environment variables are read here once so every other module
just does:  from utils.config import config
"""

import os
from dataclasses import dataclass, field
from dotenv import load_dotenv

load_dotenv()


@dataclass
class Config:
    # ── Embedding model (MUST match Role 1's choice) ──────────────────────
    embedding_model: str = field(
        default_factory=lambda: os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
    )

    # ── ChromaDB (Role 1's database) ───────────────────────────────────────
    chroma_path: str = field(
        default_factory=lambda: os.getenv("CHROMA_PATH", "../role1/chroma_db")
    )
    chroma_collection: str = field(
        default_factory=lambda: os.getenv("CHROMA_COLLECTION", "stg_chunks")
    )

    # ── Retrieval parameters ───────────────────────────────────────────────
    top_k: int = field(
        default_factory=lambda: int(os.getenv("TOP_K", "5"))
    )
    rerank_top_n: int = field(
        default_factory=lambda: int(os.getenv("RERANK_TOP_N", "3"))
    )

    # ── LLM provider (shared with Role 3) ─────────────────────────────────
    llm_provider: str = field(
        default_factory=lambda: os.getenv("LLM_PROVIDER", "gpt")
    )
    openai_api_key: str = field(
        default_factory=lambda: os.getenv("OPENAI_API_KEY", "")
    )
    openai_model: str = field(
        default_factory=lambda: os.getenv("OPENAI_MODEL", "gpt-3.5-turbo")
    )
    ollama_model: str = field(
        default_factory=lambda: os.getenv("OLLAMA_MODEL", "llama3")
    )
    ollama_base_url: str = field(
        default_factory=lambda: os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    )

    # ── Context window limits (tokens) ────────────────────────────────────
    # GPT-3.5-turbo has 4096 tokens; reserve 500 for output + 200 for system.
    max_context_tokens: int = field(
        default_factory=lambda: int(os.getenv("MAX_CONTEXT_TOKENS", "3000"))
    )

    # ── Cross-encoder for re-ranking ──────────────────────────────────────
    cross_encoder_model: str = field(
        default_factory=lambda: os.getenv(
            "CROSS_ENCODER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2"
        )
    )

    # ── Query expansion ───────────────────────────────────────────────────
    multi_query_count: int = field(
        default_factory=lambda: int(os.getenv("MULTI_QUERY_COUNT", "3"))
    )
    use_synonym_expansion: bool = field(
        default_factory=lambda: os.getenv("USE_SYNONYM_EXPANSION", "true").lower() == "true"
    )
    use_multi_query: bool = field(
        default_factory=lambda: os.getenv("USE_MULTI_QUERY", "true").lower() == "true"
    )
    use_reranking: bool = field(
        default_factory=lambda: os.getenv("USE_RERANKING", "true").lower() == "true"
    )

    def validate(self) -> None:
        """Raise if the configuration is clearly wrong."""
        if self.llm_provider == "gpt" and not self.openai_api_key:
            raise ValueError(
                "OPENAI_API_KEY is not set but LLM_PROVIDER=gpt. "
                "Set it in your .env file."
            )
        if self.top_k < 1:
            raise ValueError("TOP_K must be at least 1.")
        if self.rerank_top_n > self.top_k:
            raise ValueError("RERANK_TOP_N cannot exceed TOP_K.")


# Singleton — import this everywhere
config = Config()