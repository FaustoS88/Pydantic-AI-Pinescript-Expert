"""Centralised configuration for the PineScript Expert agent.

All magic numbers and hardcoded values live here. Override via
environment variables or by editing the presets below.
"""

from __future__ import annotations

import os

from dotenv import load_dotenv

# The only load_dotenv(): every script imports config, directly or through db
load_dotenv()

# ---------------------------------------------------------------------------
# LLM settings
# ---------------------------------------------------------------------------

DEFAULT_MODEL = os.getenv("PINESCRIPT_MODEL", "openai:gpt-6-luna")
LLM_SETTINGS: dict[str, float] = {"max_tokens": int(os.getenv("PINESCRIPT_MAX_TOKENS", "4000"))}
# Sent only when set: the default model takes no temperature
if temperature := os.getenv("PINESCRIPT_TEMPERATURE"):
    LLM_SETTINGS["temperature"] = float(temperature)

# ---------------------------------------------------------------------------
# Embedding settings
# ---------------------------------------------------------------------------

EMBEDDING_MODEL = os.getenv("PINESCRIPT_EMBEDDING_MODEL", "text-embedding-3-small")
VECTOR_SEARCH_LIMIT = int(os.getenv("PINESCRIPT_VECTOR_SEARCH_LIMIT", "8"))

# ---------------------------------------------------------------------------
# Advanced RAG settings
# ---------------------------------------------------------------------------

# Hybrid search: weight between vector (1.0) and full-text (0.0)
HYBRID_SEARCH_ALPHA = float(os.getenv("PINESCRIPT_HYBRID_ALPHA", "0.5"))

# Similarity threshold (cosine): discard results below this score
SIMILARITY_THRESHOLD = float(os.getenv("PINESCRIPT_SIMILARITY_THRESHOLD", "0.3"))

# Candidates from each search, vector and full-text, before MMR
RETRIEVAL_CANDIDATES = int(os.getenv("PINESCRIPT_RETRIEVAL_CANDIDATES", "15"))

# Chunks given to the agent per search, after MMR
RERANK_TOP_N = int(os.getenv("PINESCRIPT_RERANK_TOP_N", "15"))

# MMR diversity parameter (1.0 = pure relevance, 0.0 = pure diversity)
MMR_LAMBDA = float(os.getenv("PINESCRIPT_MMR_LAMBDA", "0.7"))

# Chunking parameters
CHUNK_SIZE = int(os.getenv("PINESCRIPT_CHUNK_SIZE", "1000"))
CHUNK_OVERLAP = int(os.getenv("PINESCRIPT_CHUNK_OVERLAP", "100"))

# ---------------------------------------------------------------------------
# Tier 2 — Contextual Retrieval settings
# ---------------------------------------------------------------------------

# LLM model for generating contextual prefixes (any OpenRouter-compatible ID)
CONTEXTUAL_MODEL: str = os.getenv("PINESCRIPT_CONTEXTUAL_MODEL", "openai/gpt-6-luna")

# Max characters from the source page fed to the LLM for context
MAX_PAGE_CONTEXT_CHARS: int = int(os.getenv("PINESCRIPT_MAX_PAGE_CONTEXT_CHARS", "8000"))

# ---------------------------------------------------------------------------
# OpenRouter settings
# ---------------------------------------------------------------------------

OPENROUTER_BASE_URL = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
OPENROUTER_DEFAULT_MODEL = os.getenv("OPENROUTER_MODEL", "openai/gpt-6-luna")

# ---------------------------------------------------------------------------
# Database
# ---------------------------------------------------------------------------

DEFAULT_DATABASE_URL = os.getenv(
    "DATABASE_URL", "postgresql://postgres:postgres@localhost:54322/postgres"
)

# ---------------------------------------------------------------------------
# Pydantic AI v2 — Thinking capability
# ---------------------------------------------------------------------------

THINKING_EFFORT = os.getenv("PINESCRIPT_THINKING_EFFORT", "low")  # low | medium | high

# ---------------------------------------------------------------------------
# Model presets — quick switch for testing with different providers
# ---------------------------------------------------------------------------

MODEL_PRESETS = {
    "default": "openai/gpt-6-luna",
    "astra": "openai/gpt-6.3-astra",
    "opus": "anthropic/claude-opus-5.5",
    "flash": "google/gemini-3.8-flash",
}

# ---------------------------------------------------------------------------
# API keys, read when used rather than at import like the settings above
# ---------------------------------------------------------------------------


def configured_key(name: str) -> str | None:
    """The key in env var `name`, or None when it is missing or a template placeholder."""
    value = os.getenv(name)
    if not value or "your_" in value.lower() or value == "sk-...":
        return None
    return value
