"""
Pine Script Expert Agent — Pydantic AI v2.

Architecture:
  - pinescript_rag  : Capability bundling the retrieve tool + expert instructions
  - Thinking        : Built-in capability for extended reasoning
  - Agent           : Thin shell composing the capabilities above
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import asyncpg
from openai import AsyncOpenAI
from pydantic_ai import Agent, AgentRunResult, RunContext
from pydantic_ai.capabilities import Capability, Thinking
from pydantic_ai.messages import ToolReturn, ToolReturnPart
from pydantic_ai.models.openrouter import OpenRouterModel
from pydantic_ai.providers.openrouter import OpenRouterProvider

from config import (
    DEFAULT_MODEL,
    EMBEDDING_MODEL,
    HYBRID_SEARCH_ALPHA,
    LLM_SETTINGS,
    MMR_LAMBDA,
    MODEL_PRESETS,
    OPENROUTER_BASE_URL,
    OPENROUTER_DEFAULT_MODEL,
    RERANK_TOP_N,
    RETRIEVAL_CANDIDATES,
    SIMILARITY_THRESHOLD,
    THINKING_EFFORT,
    configured_key,
)
from db import database_connect
from rag_utils import hybrid_retrieve

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Dependencies
# ---------------------------------------------------------------------------


@dataclass
class Dependencies:
    """Runtime dependencies injected per run."""

    openai: AsyncOpenAI
    pool: asyncpg.Pool


# ---------------------------------------------------------------------------
# Capability: Pine Script RAG
#
# One Capability bundles the expert instructions and the retrieve tool.
#
# defer_loading is False (the default): this is the only capability with tools.
# When you add more (e.g. syntax-validation, error-explanation), defer
# THOSE and keep this one always-on.
# ---------------------------------------------------------------------------

# tests/ragas_eval.py passes the chunks in the message and answers with these instructions
EXPERT_INSTRUCTIONS = (
    "You are a Pine Script v6 expert assistant. Pine Script is the programming "
    "language used in TradingView for creating custom indicators and strategies "
    "for technical analysis of financial markets.\n\n"
    "Ground every answer in the official documentation you retrieve. "
    "When generating code, use //@version=6 and cite the documentation URLs.\n\n"
    "Response guidelines:\n"
    "1. Include working code examples whenever possible\n"
    "2. Explain each part of the code clearly\n"
    "3. Highlight common pitfalls or best practices\n"
    "4. If unsure about something, be transparent about it\n"
    "5. Format code with proper syntax highlighting\n"
    "6. Reference specific Pine Script v6 functions and features accurately\n"
    "7. Provide clear explanations of complex concepts with analogies when helpful\n"
    "8. When appropriate, mention TradingView-specific context"
)

pinescript_rag = Capability(
    id="pinescript-rag",
    description="Search the official Pine Script v6 documentation and ground answers in it.",
    instructions=[
        EXPERT_INSTRUCTIONS,
        "ALWAYS call the retrieve tool before answering any Pine Script question.",
    ],
)


@pinescript_rag.tool
async def retrieve(ctx: RunContext[Dependencies], search_query: str) -> ToolReturn:
    """Retrieve relevant Pine Script documentation using hybrid search.

    Pipeline: vector + full-text search (cosine > threshold) → RRF fusion → MMR deduplication.

    Args:
        ctx: Run context with database pool and OpenAI client.
        search_query: The search query to find relevant documentation.

    Returns:
        Concatenated documentation snippets relevant to the query.
    """
    try:
        docs = await hybrid_retrieve(
            pool=ctx.deps.pool,
            openai_client=ctx.deps.openai,
            query=search_query,
            embedding_model=EMBEDDING_MODEL,
            candidates=RETRIEVAL_CANDIDATES,
            alpha=HYBRID_SEARCH_ALPHA,
            threshold=SIMILARITY_THRESHOLD,
            top_n=RERANK_TOP_N,
            mmr_lambda=MMR_LAMBDA,
        )

        if not docs:
            return ToolReturn(
                return_value=(
                    "No relevant documentation found in the database. "
                    "The database may need to be populated with Pine Script documentation."
                ),
                metadata=[],
            )

        logger.debug("Hybrid retrieval returned %d documents", len(docs))

        # the model sees return_value; the app counts the URLs in metadata as references
        return ToolReturn(
            return_value="\n\n".join(
                f"# {doc.title}\nDocumentation URL: {doc.url}\n\n{doc.content}\n" for doc in docs
            ),
            metadata=[doc.url for doc in docs],
        )
    except Exception as e:
        logger.error("Error in retrieve tool: %s", e)
        return ToolReturn(return_value=f"Error retrieving documentation: {e!s}", metadata=[])


def references(result: AgentRunResult[str]) -> int:
    """Count the distinct documentation chunks the retrieve tool returned during this run."""
    return len(
        {
            url
            for message in result.new_messages()
            for part in message.parts
            if isinstance(part, ToolReturnPart) and part.tool_name == "retrieve"
            for url in part.metadata or ()
        }
    )


# ---------------------------------------------------------------------------
# The Agent — thin shell composing capabilities
# ---------------------------------------------------------------------------

pinescript_agent = Agent(
    DEFAULT_MODEL,
    deps_type=Dependencies,
    output_type=str,
    capabilities=[
        Thinking(effort=THINKING_EFFORT),  # extended reasoning, unified across providers
        pinescript_rag,  # retrieve tool + expert instructions
    ],
    model_settings=LLM_SETTINGS,
)


# ---------------------------------------------------------------------------
# Model routing — resolve_model(preset) picks the model for agent.run(); None keeps DEFAULT_MODEL
# ---------------------------------------------------------------------------


def resolve_model(preset: str | None = None) -> OpenRouterModel | None:
    """Resolve a preset name or raw model ID to an OpenRouter model.

    Without OPENROUTER_API_KEY it returns None, and the run keeps DEFAULT_MODEL.
    """
    api_key = configured_key("OPENROUTER_API_KEY")
    if not api_key:
        if preset:
            logger.warning("No OPENROUTER_API_KEY for preset '%s', using default", preset)
        return None

    model_id = MODEL_PRESETS.get(preset, preset) if preset else OPENROUTER_DEFAULT_MODEL
    logger.info("Using OpenRouter model %s", model_id)
    provider = OpenRouterProvider(api_key=api_key, base_url=OPENROUTER_BASE_URL)
    return OpenRouterModel(model_id, provider=provider)


# ---------------------------------------------------------------------------
# Run helper — message_history carries the earlier turns of a chat
# ---------------------------------------------------------------------------


async def run_agent(question: str, preset: str | None = None, message_history=None):
    """Run the agent with a specific question.

    Args:
        question: The user's Pine Script question.
        preset: Optional model preset name ('sol', 'opus', 'flash')
                or a raw OpenRouter model ID.
        message_history: Optional list[ModelMessage] from a previous run
                         (via result.new_messages()) for multi-turn context.
    """
    logger.info("Running agent with question: %s", question)

    openai = AsyncOpenAI()

    try:
        async with database_connect() as pool:
            return await pinescript_agent.run(
                question,
                deps=Dependencies(openai=openai, pool=pool),
                model=resolve_model(preset),
                message_history=message_history,
            )

    except Exception as e:
        logger.error("Error running agent: %s", e)
        return None
