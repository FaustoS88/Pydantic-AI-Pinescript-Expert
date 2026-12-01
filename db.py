#!/usr/bin/env python3
"""The pgvector database: schema, connection, and commands to set it up, inspect it and clear it.

Usage: python db.py {init,count,list,view,search,clear}  (python db.py -h for details)
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

import asyncpg
import pydantic_core
from openai import AsyncOpenAI

from config import DEFAULT_DATABASE_URL, EMBEDDING_MODEL, configured_key

logger = logging.getLogger(__name__)

# SQL to create the database schema with pgvector extension
DB_SCHEMA = """
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS pinescript_docs (
  id serial PRIMARY KEY,
  url text NOT NULL UNIQUE,
  title text NOT NULL,
  content text NOT NULL,
  embedding vector(1536) NOT NULL,
  search_vector tsvector,
  chunk_index       INTEGER DEFAULT 0,
  content_type      TEXT    DEFAULT 'reference',
  contextual_prefix TEXT
);

-- Use cosine ops (not L2) — OpenAI embeddings are normalized for cosine similarity
CREATE INDEX IF NOT EXISTS idx_pinescript_docs_embedding
  ON pinescript_docs USING hnsw (embedding vector_cosine_ops);

-- GIN index for full-text search (BM25-style)
CREATE INDEX IF NOT EXISTS idx_pinescript_docs_search
  ON pinescript_docs USING gin (search_vector);
"""

# Migration SQL to upgrade existing tables with tsvector + cosine index
DB_MIGRATION = """
-- Add search_vector column if it doesn't exist
DO $$
BEGIN
  IF NOT EXISTS (
    SELECT 1 FROM information_schema.columns
    WHERE table_name = 'pinescript_docs' AND column_name = 'search_vector'
  ) THEN
    ALTER TABLE pinescript_docs ADD COLUMN search_vector tsvector;
  END IF;
END $$;

-- Populate search_vector from existing title + content
UPDATE pinescript_docs
SET search_vector = to_tsvector('english', coalesce(title, '') || ' ' || coalesce(content, ''))
WHERE search_vector IS NULL;

-- Create GIN index for full-text search
CREATE INDEX IF NOT EXISTS idx_pinescript_docs_search
  ON pinescript_docs USING gin (search_vector);

-- Replace an HNSW index built without cosine ops; a cosine one stays as it is
DO $$
BEGIN
  IF EXISTS (
    SELECT 1 FROM pg_indexes
    WHERE schemaname = current_schema()
      AND indexname = 'idx_pinescript_docs_embedding'
      AND indexdef NOT LIKE '%vector_cosine_ops%'
  ) THEN
    DROP INDEX idx_pinescript_docs_embedding;
  END IF;
END $$;
CREATE INDEX IF NOT EXISTS idx_pinescript_docs_embedding
  ON pinescript_docs USING hnsw (embedding vector_cosine_ops);

-- Tier 2: metadata columns (idempotent)
ALTER TABLE pinescript_docs ADD COLUMN IF NOT EXISTS chunk_index       INTEGER DEFAULT 0;
ALTER TABLE pinescript_docs ADD COLUMN IF NOT EXISTS content_type      TEXT    DEFAULT 'reference';
ALTER TABLE pinescript_docs ADD COLUMN IF NOT EXISTS contextual_prefix TEXT;
"""


@asynccontextmanager
async def database_connect(create_db: bool = False) -> AsyncGenerator[asyncpg.Pool, None]:
    """Connect to the pgvector database."""
    db_url = os.getenv("DATABASE_URL", DEFAULT_DATABASE_URL)
    logger.info("Connecting to database")
    try:
        pool = await asyncpg.create_pool(db_url)
    except Exception as e:
        logger.error("Error connecting to database: %s", e)
        raise
    logger.info("Database connection established")
    try:
        yield pool
    finally:
        await pool.close()
        logger.info("Database connection closed")


# Function to validate the schema (can be called to ensure DB is ready)
async def validate_schema(pool):
    """Validate that the database schema is correctly set up.

    Args:
        pool: Database connection pool

    Returns:
        bool: Whether the schema is valid
    """
    try:
        # Check if pgvector extension is installed
        extension_exists = await pool.fetchval(
            "SELECT 1 FROM pg_extension WHERE extname = 'vector'"
        )
        if not extension_exists:
            print("Error: pgvector extension is not installed")
            return False

        # Check if the pinescript_docs table exists
        table_exists = await pool.fetchval(
            "SELECT 1 FROM information_schema.tables WHERE table_name = 'pinescript_docs'"
        )
        if not table_exists:
            print("Error: pinescript_docs table does not exist")
            return False

        # Check if the embedding index exists
        index_exists = await pool.fetchval(
            "SELECT 1 FROM pg_indexes WHERE indexname = 'idx_pinescript_docs_embedding'"
        )
        if not index_exists:
            print("Warning: idx_pinescript_docs_embedding index does not exist")
            # Not returning False here as missing index is not critical

        return True
    except Exception as e:
        print(f"Error validating schema: {e}")
        return False


# Function to create the schema
async def create_schema(pool):
    """Create the database schema.

    Args:
        pool: Database connection pool

    Returns:
        bool: Whether the schema was created successfully
    """
    try:
        async with pool.acquire() as conn, conn.transaction():
            await conn.execute(DB_SCHEMA)
        logger.info("Database schema created successfully")
        return True
    except Exception as e:
        logger.error("Error creating schema: %s", e)
        return False


async def run_migration(pool):
    """Run migration to add tsvector column and update indexes.

    Safe to run multiple times — all operations are idempotent.

    Args:
        pool: Database connection pool

    Returns:
        bool: Whether the migration ran successfully
    """
    try:
        async with pool.acquire() as conn, conn.transaction():
            await conn.execute(DB_MIGRATION)
        logger.info("Migration completed successfully")
        return True
    except Exception as e:
        logger.error("Error running migration: %s", e)
        return False


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------


async def init_database(pool):
    """Create the schema, then list the tables and extensions the database has."""
    logger.info("Creating schema...")
    await pool.execute(DB_SCHEMA)
    logger.info("Schema created successfully")

    tables = await pool.fetch(
        "SELECT table_name FROM information_schema.tables WHERE table_schema = 'public'"
    )
    logger.info("Tables in database:")
    for table in tables:
        logger.info("  - %s", table["table_name"])

    extensions = await pool.fetch("SELECT extname FROM pg_extension")
    logger.info("Extensions in database:")
    for ext in extensions:
        logger.info("  - %s", ext["extname"])

    if any(ext["extname"] == "vector" for ext in extensions):
        logger.info("Vector extension is installed")
    else:
        logger.warning("Vector extension is NOT installed — please install pgvector")

    logger.info("Database initialization complete")


async def count_entries(pool):
    """Count the number of entries in the database"""
    count = await pool.fetchval("SELECT COUNT(*) FROM pinescript_docs")
    print(f"Database contains {count} documentation sections")


async def list_titles(pool, limit=20):
    """List document titles in the database"""
    rows = await pool.fetch(
        "SELECT id, title, url FROM pinescript_docs ORDER BY id LIMIT $1", limit
    )

    print(f"Sample of {len(rows)} document titles:")
    for row in rows:
        print(f"[{row['id']}] {row['title']}")
        print(f"    URL: {row['url']}")
        print()


async def view_document(pool, doc_id):
    """View a specific document by ID"""
    row = await pool.fetchrow(
        "SELECT id, title, url, content FROM pinescript_docs WHERE id = $1", doc_id
    )

    if not row:
        print(f"No document found with ID {doc_id}")
        return

    print(f"Document #{row['id']}: {row['title']}")
    print(f"URL: {row['url']}")
    print("\nContent:")
    print("=" * 80)
    print(row["content"])
    print("=" * 80)


async def search(pool, query):
    """Print the 5 chunks closest to the query by vector"""
    openai_api_key = configured_key("OPENAI_API_KEY")
    if not openai_api_key:
        print("Error: OPENAI_API_KEY is not set or has a placeholder value")
        return

    openai = AsyncOpenAI(api_key=openai_api_key)

    # Generate embedding for query
    print(f"Generating embedding for query: '{query}'")
    embedding = await openai.embeddings.create(
        input=query,
        model=EMBEDDING_MODEL,
    )
    embedding_vector = embedding.data[0].embedding
    embedding_json = pydantic_core.to_json(embedding_vector).decode()

    print("Searching database...")
    rows = await pool.fetch(
        """
        SELECT id, url, title, content,
               1 - (embedding <=> $1) AS similarity
        FROM pinescript_docs
        ORDER BY similarity DESC
        LIMIT 5
        """,
        embedding_json,
    )

    print(f"\nTop {len(rows)} results for '{query}':")
    print("=" * 80)
    for i, row in enumerate(rows):
        print(f"Result #{i + 1} [Similarity: {row['similarity']:.4f}]")
        print(f"Title: {row['title']}")
        print(f"URL: {row['url']}")
        print(f"Content Preview: {row['content'][:150]}...")
        print("-" * 80)


async def clear_table(pool):
    """Delete every row of pinescript_docs, after the user types DELETE"""
    if not await validate_schema(pool):
        print("Database schema is not valid, please run `python db.py init` first.")
        return

    count = await pool.fetchval("SELECT COUNT(*) FROM pinescript_docs")
    if count == 0:
        print("Database is already empty.")
        return

    print(f"Found {count} records in the database.")
    print("This operation will delete ALL records from the pinescript_docs table.")
    if input("Type 'DELETE' to confirm deletion: ").upper() != "DELETE":
        print("Operation cancelled.")
        return

    await pool.execute("DELETE FROM pinescript_docs")
    new_count = await pool.fetchval("SELECT COUNT(*) FROM pinescript_docs")
    print(f"Successfully deleted {count} records.")
    print(f"Database now contains {new_count} records.")


async def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Set up, inspect and clear the pgvector database.")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("init", help="create the pgvector extension, the table and its indexes")
    commands.add_parser("count", help="count the stored chunks")
    commands.add_parser("list", help="list chunk titles and URLs").add_argument(
        "limit", type=int, nargs="?", default=20, help="how many (default 20)"
    )
    commands.add_parser("view", help="print one chunk").add_argument("id", type=int)
    commands.add_parser(
        "search", help="print the 5 chunks closest to a query by vector"
    ).add_argument("query", nargs="+")
    commands.add_parser("clear", help="delete every chunk, after you type DELETE")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    async with database_connect() as pool:
        if args.command == "init":
            await init_database(pool)
        elif args.command == "count":
            await count_entries(pool)
        elif args.command == "list":
            await list_titles(pool, args.limit)
        elif args.command == "view":
            await view_document(pool, args.id)
        elif args.command == "search":
            await search(pool, " ".join(args.query))
        elif args.command == "clear":
            await clear_table(pool)


if __name__ == "__main__":
    asyncio.run(main())
