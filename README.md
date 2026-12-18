<h1 align="center">Pine Script Expert</h1>

<p align="center">
  <em>Answers and Pine Script v6 code grounded in the official documentation.</em>
</p>

<p align="center">
  <a href="https://github.com/FaustoS88/Pydantic-AI-Pinescript-Expert/actions/workflows/ci.yml?query=branch%3Amain"><img src="https://img.shields.io/github/actions/workflow/status/FaustoS88/Pydantic-AI-Pinescript-Expert/ci.yml?branch=main&style=flat-square&label=CI" alt="CI"></a>
  <a href="https://github.com/FaustoS88/Pydantic-AI-Pinescript-Expert/actions/workflows/github-code-scanning/codeql?query=branch%3Amain"><img src="https://img.shields.io/github/actions/workflow/status/FaustoS88/Pydantic-AI-Pinescript-Expert/github-code-scanning%2Fcodeql?branch=main&style=flat-square&label=CodeQL" alt="CodeQL"></a>
  <a href="https://github.com/FaustoS88/Pydantic-AI-Pinescript-Expert/releases"><img src="https://img.shields.io/github/v/release/FaustoS88/Pydantic-AI-Pinescript-Expert?style=flat-square" alt="Release"></a>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/python-3.11%2B-blue?style=flat-square" alt="Python 3.11+"></a>
  <a href="LICENSE"><img src="https://img.shields.io/github/license/FaustoS88/Pydantic-AI-Pinescript-Expert?style=flat-square" alt="MIT license"></a>
  <a href="https://ai.pydantic.dev/"><img src="https://img.shields.io/badge/built%20with-Pydantic%20AI-e92063?style=flat-square" alt="Built with Pydantic AI"></a>
  <a href="https://www.tradingview.com/pine-script-docs/"><img src="https://img.shields.io/badge/Pine%20Script-v6-2962ff?style=flat-square" alt="Pine Script v6"></a>
  <a href="#star-history"><img src="https://img.shields.io/github/stars/FaustoS88/Pydantic-AI-Pinescript-Expert?style=flat-square" alt="GitHub stars"></a>
</p>

<p align="center">
  <a href="#quick-start">Quick Start</a> · <a href="#usage">Usage</a> · <a href="#how-it-works">How It Works</a> · <a href="#evaluation">Evaluation</a> · <a href="#configuration">Configuration</a> · <a href="#troubleshooting">Troubleshooting</a>
</p>

A [Pydantic AI](https://ai.pydantic.dev/) agent that answers questions about Pine Script v6, TradingView's language for indicators and strategies, and writes Pine Script code. It looks up the official documentation, indexed in PostgreSQL with pgvector, through a retrieval tool (RAG).

<table>
  <tr>
    <td><img src="assets/asset1.png" alt="Streamlit chat: a question about an EMA and Bollinger Bands strategy and the Pine Script v6 answer" width="400"></td>
    <td><img src="assets/asset2.png" alt="Streamlit chat with the status sidebar and example queries, answering a question on RSI" width="400"></td>
  </tr>
</table>

## Features

- Answers and Pine Script code grounded in the v6 documentation. Hybrid search combines vector and full-text results by rank fusion, then MMR drops near-duplicates.
- Three interfaces: a Streamlit web UI that keeps the chat history between sessions, an interactive shell, and single queries from the command line.
- OpenAI by default, or any OpenRouter model, with presets for common choices.
- Answers evaluated on recent Pine Script features, with and without the documents, and with RAGAS (results below).
- Optional OpenTelemetry traces of every answer to Grafana, Logfire or Langfuse Cloud; the Grafana dashboard shows time, tokens and cost.

## Quick Start

You need Python 3.11 or later, PostgreSQL with the pgvector extension, and an OpenAI API key for embeddings and the default model. An OpenRouter API key is optional, for the other model providers. Docker is optional; the steps below use it to run PostgreSQL.

1. **Clone the repository**

   ```bash
   git clone https://github.com/FaustoS88/Pydantic-AI-Pinescript-Expert.git
   cd Pydantic-AI-Pinescript-Expert
   ```

2. **Start PostgreSQL with pgvector**

   ```bash
   docker run --name pinescript-pgvector \
     -e POSTGRES_PASSWORD=postgres \
     -p 54322:5432 \
     -v pinescript_pgdata:/var/lib/postgresql/data \
     -d pgvector/pgvector:pg16
   ```

3. **Install the dependencies and create your `.env`**

   ```bash
   python -m venv venv
   source venv/bin/activate  # on Windows: venv\Scripts\activate
   pip install .
   cp -n .env.example .env   # then add your API keys
   ```

   `pip install .` installs the `pinescript_expert` package and its dependencies. The scripts
   run from this folder.

4. **Initialize the database**

   ```bash
   python db.py init
   ```

5. **Build the index of the Pine Script documentation**

   ```bash
   python crawler.py
   ```

   The crawler fetches the pages over plain HTTP. With `--browser` it renders them in a headless browser through Crawl4AI instead: install it with `pip install ".[browser]"`, then download its browser once with `crawl4ai-setup`.

6. **Ask questions** in the web UI or in the terminal

   ```bash
   streamlit run streamlit_ui.py   # web UI
   python run.py interactive       # terminal
   ```

## Usage

### Web Interface

The chat history is saved to `chat_history.pkl` and reloaded at the next start. The sidebar has a button that clears it.

### Interactive Shell

Each answer sees the earlier turns. Type `clear` to forget the conversation and `exit` to quit.

### Single Query Mode

```bash
python run.py query "How do I calculate RSI in Pine Script?"
```

### Python API

The `pinescript_expert` package provides the documentation search and the offline Pine check to
other Python programs. After `pip install .`, another program can import it:

```python
import asyncio

from pinescript_expert import check, retrieve

findings = check(
    """//@version=6
indicator("EMA")
plot(ta.ema(close, 20))
"""
)
for finding in findings:
    print(finding.line, finding.column, finding.code, finding.message)

documents = asyncio.run(retrieve("How does request.security work?", limit=5))
for document in documents:
    print(document.title, document.url)
```

`check` returns `Finding` objects with `message`, `line`, `column` and `code`. It applies the same
offline rules as the Expert, without a network connection.

`retrieve` is async and runs the same hybrid search as the agent. It returns up to `limit`
`Document` objects, ordered by relevance, with `url`, `title` and `content`. The search reads
`DATABASE_URL` and `OPENAI_API_KEY` from the environment. A caller that already has an asyncpg
pool or an `AsyncOpenAI` client can pass `pool=` or `openai_client=`; `retrieve` leaves those
open. Resources it opens itself are closed before it returns. The other retrieval settings are
those in `pinescript_expert/config.py`.

### Database Inspection

```bash
# Validate the schema and count the stored chunks
python run.py check

# List the first 20 chunks, with their ids
python db.py list

# Print one chunk by its id
python db.py view 508

# Print the 5 chunks closest to a query by vector
python db.py search "how to use request.security for different timeframes"
```

## How It Works

### Retrieval Pipeline

- **Search**: full-text and vector search with a similarity threshold, merged by rank fusion, then MMR to drop near-duplicates
- **Chunks**: recursive chunking with overlap, fenced code blocks never split, a header with the context of each chunk, content type and metadata columns
- **Contextual Retrieval** (optional, `--contextual`): an LLM writes a prefix for each chunk at crawl time

[`docs/retrieval.md`](docs/retrieval.md) follows the pipeline step by step, and [`docs/evaluations.md`](docs/evaluations.md) has the measurements behind the chunk size and the number of chunks.

### Rebuilding the Index

Both commands fetch over plain HTTP; add `--browser` to render the pages through Crawl4AI.

```bash
# Standard crawl (no LLM prefix, about 3 minutes)
python crawler.py --clear

# Contextual re-crawl (one LLM call per chunk, up to 5 in parallel)
python crawler.py --contextual --clear
```

### Key Components

- **`pinescript_expert/`**: the installable package. `check` and `retrieve` are its public API;
  the package also holds the settings, the offline rules and the hybrid search
- **`agent.py`**: the Pydantic AI agent, its `retrieve` tool and the model selection
- **`crawler.py`**: fetches the documentation, splits it into chunks and stores them with their embeddings
- **`db.py`**: the database schema and connection, plus the commands to set up, inspect and clear it (`python db.py -h`)
- **`run.py`**: the `query`, `interactive` and `check` commands
- **`streamlit_ui.py`**: the web UI
- **`observability.py`** and **`grafana/`**: the traces and metrics, and the Grafana stack that shows them
- **`tests/`**: the offline tests and the two evaluations, described in [`tests/README.md`](tests/README.md)

## Evaluation

### New Pine Script features

[`tests/new_features_eval.py`](tests/new_features_eval.py) asks the model 31 questions, each about one feature of the Pine Script release notes from November 2024 to November 2026, five times with the retrieved documents and five times without.

| Right answers | Without documents | With documents |
|---------------|-------------------|----------------|
| Round 1 | 21 of 31 | 27 of 31 |
| Round 2 | 16 of 31 | 29 of 31 |
| Round 3 | 18 of 31 | 28 of 31 |
| Round 4 | 19 of 31 | 28 of 31 |
| Round 5 | 19 of 31 | 27 of 31 |
| Right in most rounds | 19 of 31 | 28 of 31 |
| Released in 2024, all rounds | 34 of 35 | 35 of 35 |
| Released in 2025, all rounds | 39 of 45 | 43 of 45 |
| Released in 2026, all rounds | 20 of 75 | 61 of 75 |

The columns are close on the features of 2024 and 2025 and differ on those of 2026. The questions come from release notes that the index holds, so the table is about new features, not about Pine Script code in general.

Measured on 2 December 2026 with `python tests/new_features_eval.py --rounds 5`, on an index built with step 5 of the [Quick Start](#quick-start), with the default settings and `gpt-6-luna` as answer model. An answer is right when its script contains the feature, found with a regular expression; no script is compiled.

### RAGAS

[RAGAS](https://docs.ragas.io/) scores the answers to the 40 questions of [`tests/ragas_testset.json`](tests/ragas_testset.json), ten for each category: function lookup, conceptual, code generation and complex multi-concept.

| Retrieval | Faithfulness | Context Relevance | Command |
|-----------|--------------|-------------------|---------|
| Vector search, 8 chunks | 0.3979 | 0.8125 | `python tests/ragas_eval.py --retrieval baseline` |
| Hybrid search, 15 chunks, as in the agent | 0.4211 | 0.8562 | `python tests/ragas_eval.py --retrieval tier1` |

Measured on the same day and index, one run per row, with `gpt-6-luna` as answer model and as judge.

- **Context Relevance** says whether the retrieved chunks are about the question. Hybrid search scores higher in this run.
- **Faithfulness** is the share of the statements in an answer that the retrieved chunks support. The judge also counts the choices of a script, such as a length or a plot color, and no document states those: with hybrid search the command prints 0.67 for the conceptual questions and 0.30 for code generation. Faithfulness does not measure whether the code is right, and on it the two rows are too close to rank.

In both tables each answer is one direct call to the model, with the agent's instructions and, in all but the column without documents, the retrieved chunks in the message. [`tests/README.md`](tests/README.md) has the steps to rerun them.

## Configuration

### Model Presets

Switch between LLM providers using the `--model` flag. Presets are defined in
`pinescript_expert/config.py`:

| Preset    | Model                       |
|-----------|-----------------------------|
| `default` | `openai/gpt-6-luna`         |
| `astra`   | `openai/gpt-6.3-astra`      |
| `opus`    | `anthropic/claude-opus-5.5` |
| `flash`   | `google/gemini-3.8-flash`   |

Since December 2026 the answers default to `gpt-6-luna`, with and without OpenRouter. OpenAI shuts down the snapshots of the earlier defaults, `gpt-4.1-mini-2025-04-14` and `gpt-4o-mini-2024-07-18`, on 14 January 2027.

Models that reason run with effort `low`, and each model request has up to 4,000 output tokens, reasoning included. `PINESCRIPT_THINKING_EFFORT` and `PINESCRIPT_MAX_TOKENS` change them.

```bash
# Use a preset
python run.py query "How to use request.security?" --model astra
python run.py interactive --model opus

# Or pass any OpenRouter model ID directly
python run.py query "Explain ta.sma()" --model "anthropic/claude-sonnet-5.5"
```

All presets route through [OpenRouter](https://openrouter.ai/) — add your API key to `.env` as `OPENROUTER_API_KEY`. Without this key, the agent answers with the default OpenAI model.

### Settings

Every variable, with its default and what it does, is in [`.env.example`](.env.example). Only `OPENAI_API_KEY` is required.

### Tracing

The Expert can send a trace of every answer over OTLP: the agent run, each model request with its tokens and cost, and each `retrieve` call, with the time each step took. Tracing stays off until one of the OTLP endpoints below is set. The tracing setup uses the `observability` extra:

```bash
pip install ".[observability]"
```

#### Grafana

`OTEL_EXPORTER_OTLP_ENDPOINT` sends traces and metrics to Grafana:

```bash
docker compose -f grafana/compose.yaml up -d
OTEL_EXPORTER_OTLP_ENDPOINT=http://localhost:4318 python run.py query "How do I plot a moving average?"
```

The compose file starts [`grafana/otel-lgtm`](https://github.com/grafana/docker-otel-lgtm), a development image with the OpenTelemetry Collector, Tempo, Prometheus and Grafana. Grafana opens at http://localhost:3000 on the PineScript Expert dashboard. Tempo computes the dashboard's panels from the traces: the duration of each step, the input and output tokens and the estimated cost. A table lists the answers and opens the trace of each one. Prometheus also receives the token and cost metrics, as the histograms `gen_ai_client_token_usage` and `operation_cost`.

#### Logfire and Langfuse Cloud

`OBSERVABILITY_OTLP_TRACES_ENDPOINT` adds one more destination for those spans, over OTLP/HTTP, and takes the full traces URL. `OBSERVABILITY_OTLP_TRACES_HEADERS` is optional and uses OpenTelemetry's comma-separated `key=value` header syntax. The second destination receives traces only, not metrics; Grafana, when set, keeps both. It works with or without `OTEL_EXPORTER_OTLP_ENDPOINT`: with both set, every span goes to both, while with only the new endpoint the Expert still traces and answers. `OTEL_EXPORTER_OTLP_HEADERS` and `OTEL_EXPORTER_OTLP_TRACES_HEADERS` stay on the Grafana path.

The examples need no Logfire or Langfuse SDK. They set `OTEL_SERVICE_NAME=pinescript-expert`; with Grafana also configured, its dashboard is filtered on that service.

The trace of one answer shows the agent run, its two model requests and the `retrieve` step. This is how it looks in Langfuse Cloud:

<img src="assets/langfuse-trace.png" alt="Langfuse Cloud trace of one answer: the agent run, two chat spans and the retrieve step, with their durations, tokens and cost" width="900">

For Logfire (US region; for the EU, use `https://logfire-eu.pydantic.dev/v1/traces`):

```bash
OTEL_SERVICE_NAME=pinescript-expert \
OBSERVABILITY_OTLP_TRACES_ENDPOINT=https://logfire-us.pydantic.dev/v1/traces \
OBSERVABILITY_OTLP_TRACES_HEADERS="Authorization=<your write token>" \
python run.py query "How do I plot a moving average?"
```

For Langfuse Cloud in the EU (for the US, use `https://us.cloud.langfuse.com/api/public/otel/v1/traces`):

```bash
OTEL_SERVICE_NAME=pinescript-expert \
OBSERVABILITY_OTLP_TRACES_ENDPOINT=https://cloud.langfuse.com/api/public/otel/v1/traces \
OBSERVABILITY_OTLP_TRACES_HEADERS="Authorization=Bearer <your secret key>,langfuse-project-id=<your project ID>,x-langfuse-ingestion-version=4" \
python run.py query "How do I plot a moving average?"
```

The [Logfire OTLP guide](https://pydantic.dev/docs/logfire/guides/alternative-clients/) and the [Langfuse OTLP guide](https://langfuse.com/integrations/native/opentelemetry) document the headers and the other regional endpoints. Logfire and Langfuse both accept OTLP/HTTP with protocol buffers; the `x-langfuse-ingestion-version=4` header enables real-time ingestion.

To check the export, run one question and open its trace in the destination you configured: the Grafana dashboard lists the answers and opens them in Tempo; in Logfire, use the project's Live view; in Langfuse, open Traces. With both `OTEL_EXPORTER_OTLP_ENDPOINT` and the second endpoint set, the same trace ID appears in both destinations.

The traces hold the questions, the answers and the retrieved documentation, and go only to the OTLP endpoints set in the environment. The cost comes from the prices Pydantic AI knows: for a model without one, that panel stays empty. Pydantic AI does not trace the embedding of each search, so its time falls inside the `retrieve` step and its tokens and cost are not counted. The Grafana stack keeps its data in the container, and it goes away with `docker compose -f grafana/compose.yaml down`.

## Troubleshooting

- **Database status**: `python run.py check` validates the schema and counts the stored chunks.
- **Docker**: make sure Docker is running and port 54322 is free, or map another port and set it in `DATABASE_URL`.
- **Database connection**: check `DATABASE_URL` in `.env`.
- **pgvector**: `python db.py init` creates the `vector` extension and lists the installed ones. It needs a server that has pgvector, such as the image of the Quick Start.
- **Embeddings**: make sure your OpenAI API key is valid and has quota left.

## Star History

[![Star History Chart](https://api.star-history.com/svg?repos=faustos88/pydantic-ai-pinescript-expert&type=date&legend=top-left)](https://www.star-history.com/?repos=faustos88%2Fpydantic-ai-pinescript-expert&type=date&legend=top-left)

## Contributors

[![Contributors](https://contrib.rocks/image?repo=FaustoS88/Pydantic-AI-Pinescript-Expert)](https://github.com/FaustoS88/Pydantic-AI-Pinescript-Expert/graphs/contributors)

## Contributing

Issues and pull requests are welcome. [CONTRIBUTING.md](CONTRIBUTING.md) has the setup, the checks and what a pull request should say.

## Related Projects

- [tickerflow](https://github.com/FaustoS88/tickerflow) — One async Python call for crypto, stocks, and forex OHLCV data with automatic provider fallback, pandas DataFrame support, and Pydantic AI agent integration.

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

Pine Script Expert is an independent project, not affiliated with or endorsed by TradingView. Pine Script and TradingView are trademarks of TradingView, Inc.

## Acknowledgments

- [Archon V1](https://github.com/coleam00/Archon/tree/e2805b875/iterations/v1-single-agent) by [Cole Medin](https://github.com/coleam00), the Pydantic AI docs agent that inspired this project
- [Pydantic AI](https://ai.pydantic.dev/) for the agent framework and the RAG example the database layer follows
- [Crawl4AI](https://github.com/unclecode/crawl4ai) for crawling the docs
- [TradingView](https://www.tradingview.com/) for Pine Script and its documentation
- [pgvector](https://github.com/pgvector/pgvector) for vector search
- [OpenAI](https://openai.com/) and [OpenRouter](https://openrouter.ai/) for the models
- [Streamlit](https://streamlit.io/) for the web interface
- This product includes software developed by UncleCode (https://x.com/unclecode) as part of the Crawl4AI project (https://github.com/unclecode/crawl4ai).
