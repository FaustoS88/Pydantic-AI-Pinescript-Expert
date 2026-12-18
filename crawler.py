"""Crawl the Pine Script v6 docs into the pgvector table.

Pages come over plain HTTP by default. With --browser, Crawl4AI renders them in a
headless browser first (pip install ".[browser]", then crawl4ai-setup). Both ways
the page goes through html2text and the code-aware split.

Usage:
    # Standard crawl (code-aware split, no LLM prefix):
    python crawler.py [--browser] [--clear]

    # Contextual crawl (code-aware split + LLM prefix per chunk):
    python crawler.py --contextual [--browser] [--clear]
    # Cost: 1 LLM call per chunk via OpenRouter

--clear deletes the rows this crawl did not write, only after every page and chunk is stored.
The script exits 1 when a page or chunk fails, or when nothing is stored.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import re
import sys
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager

import asyncpg
import html2text
import httpx
import pydantic_core
from bs4 import BeautifulSoup, Tag
from openai import AsyncOpenAI

from db import create_schema, database_connect, run_migration
from pinescript_expert.config import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    CONTEXTUAL_MODEL,
    EMBEDDING_MODEL,
    MAX_PAGE_CONTEXT_CHARS,
    OPENROUTER_BASE_URL,
    configured_key,
)
from pinescript_expert.rag_utils import (
    code_aware_split,
    detect_content_type,
    generate_contextual_prefix,
    prepend_chunk_header,
)

logger = logging.getLogger("crawler")

BASE_URL = "https://www.tradingview.com/pine-script-docs"

# Chunks per embeddings request, far below OpenAI's limits of 2,048 texts and 300,000 tokens
EMBEDDING_BATCH_SIZE = 100

# html2text converter
H2T = html2text.HTML2Text()
H2T.ignore_links = False
H2T.ignore_images = True
H2T.body_width = 0  # no wrapping
H2T.unicode_snob = True

Fetch = Callable[[str], Awaitable[str]]


@asynccontextmanager
async def open_fetcher(browser: bool) -> AsyncIterator[Fetch]:
    """Yield a function that returns a page's HTML, over plain HTTP or through Crawl4AI."""
    if not browser:
        async with httpx.AsyncClient(
            headers={"User-Agent": "PineScriptDocsCrawler/1.0"},
            timeout=30,
            follow_redirects=True,
        ) as client:

            async def fetch_http(url: str) -> str:
                resp = await client.get(url)
                resp.raise_for_status()
                return resp.text

            yield fetch_http
        return

    try:
        from crawl4ai import AsyncWebCrawler, BrowserConfig, CacheMode, CrawlerRunConfig
    except ImportError:
        logger.error('--browser needs Crawl4AI: pip install ".[browser]", then crawl4ai-setup')
        sys.exit(1)

    run_config = CrawlerRunConfig(cache_mode=CacheMode.BYPASS)
    async with AsyncWebCrawler(config=BrowserConfig(headless=True)) as crawler:

        async def fetch_browser(url: str) -> str:
            result = await crawler.arun(url=url, config=run_config)
            if not result.success or (result.status_code or 0) >= 400:
                raise RuntimeError(
                    f"status {result.status_code}: {result.error_message or 'no error message'}"
                )
            return result.html

        yield fetch_browser


async def fetch_doc_urls(fetch: Fetch) -> list[str]:
    """Fetch all doc page URLs from the welcome page navigation."""
    soup = BeautifulSoup(await fetch(f"{BASE_URL}/welcome/"), "html.parser")
    urls: set[str] = set()

    # Find nav/sidebar links
    for nav in soup.find_all(["nav", "div"], class_=["toc", "sidebar"]):
        for a in nav.find_all("a", href=True):
            href = a["href"].split("#")[0].split("?")[0]
            if not href:
                continue
            if href.startswith("/pine-script-docs"):
                full = f"https://www.tradingview.com{href}"
            elif href.startswith(BASE_URL):
                full = href
            else:
                continue
            urls.add(full.rstrip("/") + "/")

    # Also scan all links in the page body matching the docs pattern
    for a in soup.find_all("a", href=True):
        href = a["href"].split("#")[0].split("?")[0]
        if href.startswith("/pine-script-docs/") and "/welcome" not in href:
            full = f"https://www.tradingview.com{href}"
            urls.add(full.rstrip("/") + "/")

    return sorted(urls)


def example_code(block: Tag) -> str:
    """Return the code of a pine-colorizer block, static or rendered by a browser."""
    code = block.find("code") or block
    for br in code.find_all("br"):
        br.replace_with("\n")
    return code.get_text().replace("\xa0", " ").strip("\n")


async def fetch_page_markdown(fetch: Fetch, url: str) -> tuple[str, str]:
    """Fetch a page and convert to markdown. Returns (title, markdown)."""
    soup = BeautifulSoup(await fetch(url), "html.parser")

    # Extract title
    h1 = soup.find("h1")
    title = h1.get_text(strip=True) if h1 else url.rstrip("/").split("/")[-1].capitalize()

    # Get main content area
    main = soup.find("main") or soup.find("article") or soup.find("div", class_="content")
    if not main:
        main = soup.body

    # Remove nav elements
    for nav in main.find_all(["nav", "header", "footer"]):
        nav.decompose()

    # html2text does not keep the lines of an example: a marker stands in for it meanwhile
    examples: list[str] = []
    for block in main.find_all("div", class_="pine-colorizer"):
        marker = soup.new_tag("p")
        marker.string = f"[[pine-example-{len(examples)}]]"
        examples.append(example_code(block))
        block.replace_with(marker)

    markdown = re.sub(
        r"\[\[pine-example-(\d+)\]\]",
        lambda match: f"```pine\n{examples[int(match[1])]}\n```",
        H2T.handle(str(main)),
    )
    return title, markdown


def split_into_sections(markdown: str, url: str, page_title: str) -> list[dict]:
    """Split markdown into chunks with headers, using code-aware chunking.

    Returns dicts with keys: url, title, content (the chunk with its header),
    raw_chunk, chunk_index, content_type.
    """
    sections: list[dict] = []
    lines = markdown.split("\n")

    # Remove page title line if present
    if lines and lines[0].startswith("# "):
        lines = lines[1:]

    # First pass: heading-based sections
    raw_sections: list[dict[str, str]] = []
    current_section: str | None = None
    current_content: list[str] = []

    for line in lines:
        if line.startswith(("## ", "### ")):
            if current_section and current_content:
                content = "\n".join(current_content).strip()
                if content:
                    raw_sections.append({"title": current_section, "content": content})
            current_section = line.lstrip("#").strip()
            current_content = []
        elif current_section:
            current_content.append(line)
        else:
            current_content.append(line)

    # Save last section
    if current_section and current_content:
        content = "\n".join(current_content).strip()
        if content:
            raw_sections.append({"title": current_section, "content": content})

    # Pre-heading content
    if not current_section and current_content:
        content = "\n".join(current_content).strip()
        if content:
            raw_sections.append({"title": page_title, "content": content})

    # Whole doc fallback
    if not raw_sections and lines:
        content = "\n".join(lines).strip()
        if content:
            raw_sections.append({"title": page_title, "content": content})

    # Second pass: code-aware split + contextual headers + content type detection
    chunk_idx = 0
    for raw in raw_sections:
        section_title = raw["title"]
        # code_aware_split never splits inside a fenced code block
        chunks = code_aware_split(
            raw["content"], chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP
        )
        for chunk in chunks:
            if not chunk.strip():
                continue
            enriched = prepend_chunk_header(page_title, section_title, chunk)
            section_id = re.sub(r"[^a-z0-9]+", "-", section_title.lower())
            sections.append(
                {
                    "url": f"{url}#{section_id}-{chunk_idx}",
                    "title": f"{page_title} - {section_title}",
                    "content": enriched,
                    "raw_chunk": chunk,  # stored for contextual prefix generation
                    "chunk_index": chunk_idx,
                    "content_type": detect_content_type(chunk),
                }
            )
            chunk_idx += 1

    return sections


async def generate_embeddings(
    openai_client: AsyncOpenAI, texts: list[str]
) -> list[list[float] | None]:
    """Embed the texts in batches, in order; each text of a failed batch gives None."""
    embeddings: list[list[float] | None] = []
    for start in range(0, len(texts), EMBEDDING_BATCH_SIZE):
        batch = texts[start : start + EMBEDDING_BATCH_SIZE]
        try:
            resp = await openai_client.embeddings.create(input=batch, model=EMBEDDING_MODEL)
            if len(resp.data) != len(batch):
                raise ValueError(f"{len(resp.data)} embeddings for {len(batch)} texts")
            embeddings += [d.embedding for d in sorted(resp.data, key=lambda d: d.index)]
        except Exception as exc:
            logger.warning("Embedding error, %d chunks skipped: %s", len(batch), exc)
            embeddings += [None] * len(batch)
    return embeddings


async def process_and_store(
    pool: asyncpg.Pool,
    openai_client: AsyncOpenAI,
    sem: asyncio.Semaphore,
    url: str,
    title: str,
    markdown: str,
    contextual_client: AsyncOpenAI | None = None,
) -> tuple[list[str], int]:
    """Process a page: split → (optional contextual prefix) → embed → upsert.

    Returns the URLs of the chunks stored and the number of failures;
    a page that yields no chunks counts as one failure.
    """
    sections = split_into_sections(markdown, url, title)
    if not sections:
        return [], 1

    # Tier 2: LLM contextual prefix (opt-in via --contextual)
    async def request_prefix(section: dict) -> str | None:
        async with sem:
            try:
                return await generate_contextual_prefix(
                    chunk=section["raw_chunk"],
                    page_title=title,
                    full_page_content=markdown,
                    openai_client=contextual_client,
                    model=CONTEXTUAL_MODEL,
                )
            except Exception as exc:
                logger.warning("Contextual prefix failed for %s, chunk skipped: %s", url, exc)
                return None

    prefixes: list[str | None] = [None] * len(sections)
    if contextual_client is not None:
        prefixes = await asyncio.gather(*(request_prefix(section) for section in sections))

    failed = 0
    to_embed: list[tuple[dict, str | None, str]] = []
    for section, prefix in zip(sections, prefixes, strict=True):
        embed_content = section["content"]  # default: header + chunk
        if contextual_client is not None:
            if prefix is None:
                failed += 1
                continue
            # Enriched content used for embedding: context marker + chunk
            embed_content = f"[Context: {prefix}]\n\n{section['raw_chunk']}"

        embedding_text = f"title: {section['title']}\n\ncontent: {embed_content}"
        to_embed.append((section, prefix, embedding_text))

    stored: list[str] = []
    embeddings = await generate_embeddings(openai_client, [text for _, _, text in to_embed])
    for (section, contextual_prefix, _), embedding in zip(to_embed, embeddings, strict=True):
        if not embedding:
            failed += 1
            continue

        embedding_json = pydantic_core.to_json(embedding).decode()
        await pool.execute(
            """
            INSERT INTO pinescript_docs
              (url, title, content, embedding, search_vector,
               chunk_index, content_type, contextual_prefix)
            VALUES ($1, $2, $3, $4,
                    to_tsvector('english', coalesce($2, '') || ' ' || coalesce($3, '')),
                    $5, $6, $7)
            ON CONFLICT (url) DO UPDATE SET
              content           = EXCLUDED.content,
              embedding         = EXCLUDED.embedding,
              search_vector     = EXCLUDED.search_vector,
              chunk_index       = EXCLUDED.chunk_index,
              content_type      = EXCLUDED.content_type,
              contextual_prefix = EXCLUDED.contextual_prefix
            """,
            section["url"],
            section["title"],
            section["content"],
            embedding_json,
            section["chunk_index"],
            section["content_type"],
            contextual_prefix,
        )
        stored.append(section["url"])

    return stored, failed


async def run_crawl(clear: bool = False, contextual: bool = False, browser: bool = False) -> None:
    openai_api_key = configured_key("OPENAI_API_KEY")
    if not openai_api_key:
        logger.error("OPENAI_API_KEY not set")
        sys.exit(1)

    # Embedding client — always uses OpenAI directly
    openai_client = AsyncOpenAI(api_key=openai_api_key)
    sem = asyncio.Semaphore(5)

    # Contextual prefix client — uses OpenRouter for cheaper LLM access
    contextual_client: AsyncOpenAI | None = None
    if contextual:
        openrouter_key = configured_key("OPENROUTER_API_KEY")
        if not openrouter_key:
            logger.error("--contextual needs OPENROUTER_API_KEY")
            sys.exit(1)
        contextual_client = AsyncOpenAI(
            api_key=openrouter_key,
            base_url=OPENROUTER_BASE_URL,
        )
        logger.info(
            "Contextual mode ENABLED — model: %s, max_page_chars: %d",
            CONTEXTUAL_MODEL,
            MAX_PAGE_CONTEXT_CHARS,
        )

    async with open_fetcher(browser) as fetch:
        # Step 1: collect URLs
        logger.info("Collecting documentation URLs...")
        urls = await fetch_doc_urls(fetch)
        logger.info("Found %d documentation pages", len(urls))

        if not urls:
            logger.error("No URLs found!")
            sys.exit(1)

        # Step 2: crawl + process + store
        async with database_connect() as pool:
            await create_schema(pool)
            await run_migration(pool)

            stored_urls: list[str] = []
            failures = 0
            for i, url in enumerate(urls, 1):
                try:
                    logger.info("[%d/%d] Crawling: %s", i, len(urls), url)
                    title, markdown = await fetch_page_markdown(fetch, url)

                    if not markdown or len(markdown) < 50:
                        logger.warning("  → Empty or too short, skipping")
                        failures += 1
                        continue

                    stored, failed = await process_and_store(
                        pool,
                        openai_client,
                        sem,
                        url,
                        title,
                        markdown,
                        contextual_client=contextual_client,
                    )
                    stored_urls += stored
                    failures += failed
                    logger.info("  → %d chunks stored (total: %d)", len(stored), len(stored_urls))

                    # Rate limit: 1 second between pages
                    await asyncio.sleep(1)

                except Exception as exc:
                    logger.error("  → Error: %s", exc)
                    failures += 1

            # --clear runs last, so a failed crawl leaves the old rows in place
            if clear and stored_urls and not failures:
                status = await pool.execute(
                    "DELETE FROM pinescript_docs WHERE url <> ALL($1::text[])", stored_urls
                )
                logger.info("--clear removed the rows this crawl did not write (%s)", status)

            final_count = await pool.fetchval("SELECT COUNT(*) FROM pinescript_docs")
            logger.info("Crawl finished — %d total chunks in database", final_count)

    if failures or not stored_urls:
        logger.error(
            "Pages or chunks failed: %d, chunks stored: %d%s",
            failures,
            len(stored_urls),
            "; --clear deleted nothing" if clear else "",
        )
        sys.exit(1)


async def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Crawl the Pine Script v6 docs into the database.")
    parser.add_argument(
        "--browser",
        action="store_true",
        help='render the pages with Crawl4AI (pip install ".[browser]", then crawl4ai-setup)',
    )
    parser.add_argument(
        "--contextual",
        action="store_true",
        help="add an LLM prefix to each chunk via OpenRouter (needs OPENROUTER_API_KEY)",
    )
    parser.add_argument(
        "--clear",
        action="store_true",
        help="delete the rows this crawl did not write, once every page and chunk is stored",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s — %(message)s",
        datefmt="%H:%M:%S",
    )
    await run_crawl(clear=args.clear, contextual=args.contextual, browser=args.browser)


if __name__ == "__main__":
    asyncio.run(main())
