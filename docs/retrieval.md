# Retrieval

How [`crawler.py`](../crawler.py) builds the index and how the agent searches it. The chunking and the search are in [`pinescript_expert/rag_utils.py`](../pinescript_expert/rag_utils.py), the table in [`db.py`](../db.py). The numbers below are the defaults; [`.env.example`](../.env.example) lists the variables that change them.

## Building the index

1. **Pages.** The crawler collects the page links from the welcome page of the documentation and fetches each page over plain HTTP, or through Crawl4AI with `--browser`.
2. **Markdown.** html2text converts the page. Each code example of the site becomes a fenced `pine` block with its lines as they are.
3. **Sections.** The page is split at its `##` and `###` headings, and the index holds the text under them. A page without headings is one section.
4. **Chunks.** A section longer than 1,000 characters is split. Prose is split at paragraphs, then lines, sentences and spaces, with an overlap of 100 characters. A fenced code block stays whole, even when it is longer than a chunk.
5. **Header.** Each chunk starts with its place in the documentation, `Document: PineScript v6 Reference | Section: <page> > <section>` (the page alone when both have the same title), so its embedding carries the context.
6. **Embedding.** `text-embedding-3-small` embeds the title, the header and the chunk, in 1,536 dimensions.

### Contextual Retrieval

With `--contextual`, a model writes one sentence about each chunk before the embedding, after [Anthropic's Contextual Retrieval](https://www.anthropic.com/news/contextual-retrieval). It reads the first 8,000 characters of the page and the first 600 of the chunk. The embedding is then computed on the title, that sentence and the chunk, without the header; the text given to the agent is the same as without `--contextual`. It takes one request per chunk through OpenRouter, up to 5 at a time; a chunk whose request fails is skipped, and the crawler then exits with 1.

### The table

Each chunk is one row of `pinescript_docs`, with an HNSW index on the embedding (cosine) and a GIN index on the full-text vector.

| Column | Content |
|--------|---------|
| `url` | Page URL with a fragment made of the section and the position of the chunk, unique |
| `title` | Page and section |
| `content` | The chunk with its header |
| `embedding` | The embedding, `vector(1536)` |
| `search_vector` | Full-text vector of the title and the content, English configuration |
| `chunk_index` | Position of the chunk in the page |
| `content_type` | `reference`, `example` or `tutorial`, from the code blocks, the keywords and the length |
| `contextual_prefix` | The sentence written with `--contextual` |

The search reads `url`, `title`, `content`, `embedding` and `search_vector`; the last three columns describe the chunk.

## Searching

`hybrid_retrieve` runs each time the agent calls its `retrieve` tool:

1. **Candidates.** The 15 chunks closest to the query by vector, plus up to 15 chunks that contain any of its words, ranked by Postgres full-text search (`ts_rank`). An exact name such as `table.cell` can bring a chunk that the vectors place further away.
2. **Threshold.** Candidates with a cosine similarity of 0.3 or less are left out.
3. **Rank fusion.** Each candidate scores `alpha / (60 + vector rank) + (1 - alpha) / (60 + text rank)`, with `alpha` 0.5. Both ranks run over all the candidates left, whichever search found them.
4. **MMR.** Up to 15 chunks are picked one at a time, by `lambda * relevance - (1 - lambda) * similarity to the picked chunks`, with `lambda` 0.7. The relevance is the fused score divided by the highest one, and the similarity is the highest cosine similarity to a chunk already picked.

The agent receives the title, the URL and the text of each picked chunk. `python db.py search` runs the vector search alone.
