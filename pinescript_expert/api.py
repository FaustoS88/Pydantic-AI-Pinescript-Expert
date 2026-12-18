"""A small API for programs that need the documentation search or the offline check."""

from __future__ import annotations

from dataclasses import dataclass

import asyncpg
from openai import AsyncOpenAI

from .config import DEFAULT_DATABASE_URL
from .rag_utils import hybrid_retrieve


@dataclass(frozen=True)
class Document:
    """One relevant section of the Pine Script documentation."""

    url: str
    title: str
    content: str


async def retrieve(
    query: str,
    *,
    limit: int = 5,
    pool: asyncpg.Pool | None = None,
    openai_client: AsyncOpenAI | None = None,
) -> list[Document]:
    """Return the documentation chunks that best match a query, using the Expert's hybrid search.

    The results keep the order of the hybrid search, from the most relevant chunk to the
    least. A result holds the documentation URL, the page title and the chunk text.

    Without `pool`, the call connects to `DATABASE_URL`; without `openai_client`, it uses
    `OPENAI_API_KEY` for the embeddings. It opens every resource it is not given and
    closes it before returning. A resource passed in stays open for the caller.
    """
    if limit < 1:
        raise ValueError("limit must be at least 1")

    created_pool = None
    created_client = None
    try:
        if pool is None:
            pool = await asyncpg.create_pool(DEFAULT_DATABASE_URL, min_size=1, max_size=1)
            created_pool = pool
        if openai_client is None:
            openai_client = AsyncOpenAI()
            created_client = openai_client
        docs = await hybrid_retrieve(
            pool=pool, openai_client=openai_client, query=query, top_n=limit
        )
    finally:
        try:
            if created_client is not None:
                await created_client.close()
        finally:
            if created_pool is not None:
                await created_pool.close()

    return [Document(url=doc.url, title=doc.title, content=doc.content) for doc in docs]
