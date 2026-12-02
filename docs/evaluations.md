# Evaluations

The current results are in the [README](../README.md#evaluation), and [`tests/README.md`](../tests/README.md) has the commands that print them. This page records the runs of March 2026 behind two defaults: chunks of up to 1,000 characters and 15 chunks per search.

## March 2026

Faithfulness over the 40 questions of [`tests/ragas_testset.json`](../tests/ragas_testset.json), one run per row:

| Chunks | Search | Chunks per question | Faithfulness |
|--------|--------|---------------------|--------------|
| By heading, 2,452 characters on average | Vector | 8 | 0.779 |
| By heading, 2,452 characters on average | Hybrid | 5 | 0.677 |
| Up to 500 characters | Vector | 8 | 0.621 |
| Up to 500 characters | Hybrid | 5 | 0.561 |
| Up to 500 characters | Hybrid | 15 | 0.711 |
| Up to 1,000 characters | Hybrid | 15 | 0.774 |
| Up to 1,000 characters | Hybrid and cross-encoder reranking | 15 | 0.745 |
| Up to 1,000 characters, contextual | Vector | 8 | 0.746 |
| Up to 1,000 characters, contextual | Hybrid | 15 | 0.833 |

- **Size and number of chunks.** With chunks of up to 500 characters, going from 5 to 15 chunks per question raised Faithfulness from 0.561 to 0.711, and chunks of up to 1,000 characters brought it to 0.774, level with the longer chunks by heading (0.779).
- **Reranking.** The cross-encoder `ms-marco-MiniLM-L-6-v2` scored lower in this run than the same search without it, and the agent's search has no reranker.
- **Contextual Retrieval.** Hybrid search on the contextual index has the highest score of the table. That index also keeps code blocks whole, so the gain belongs to both changes together. Every crawl keeps code blocks whole; the contextual sentences are optional, because they take one model request per chunk.

## Reading these numbers

- They do not compare with the README. The answers and the RAGAS judge were `gpt-4.1-mini`, the indexes were built in March 2026, and the hybrid search took its candidates from the vector search alone, with the full-text score reordering them.
- One run per row and 40 questions: small differences between rows can come from the models.
- Faithfulness is the share of the statements in an answer that the chunks support. It does not measure whether the code is right.
