# PineScript Expert

[![GitHub Stars](https://img.shields.io/github/stars/FaustoS88/Pydantic-AI-Pinescript-Expert?style=social)](https://github.com/FaustoS88/Pydantic-AI-Pinescript-Expert)
[![GitHub Forks](https://img.shields.io/github/forks/FaustoS88/Pydantic-AI-Pinescript-Expert?style=social)](https://github.com/FaustoS88/Pydantic-AI-Pinescript-Expert/network/members)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

A Retrieval-Augmented Generation (RAG) AI Agent built with Pydantic AI that serves as an expert on Pine Script v6, TradingView's programming language for custom indicators and strategies. This agent leverages vector search technology and large language models to provide accurate, context-aware answers and generate working code examples.

## Features

- **Comprehensive Pine Script Knowledge**: Access the entire Pine Script v6 documentation through natural language queries
- **Code Generation**: Creates custom indicators and strategies based on user requirements
- **Interactive Interfaces**: Multiple ways to interact with the expert:
  - Web-based UI built with Streamlit
  - Interactive command-line interface
  - Single query execution for scripting
- **Multi-Provider Support**: Use either OpenAI or OpenRouter models as the LLM backend
- **Vector Search**: Utilizes pgvector for efficient semantic retrieval of relevant documentation
- **Full Documentation Processing**: Custom crawler that processes and analyzes TradingView's Pine Script documentation
- **Persistent Chat History**: Remember conversation context in the Streamlit UI
- **Extensive API**: Integrate with other systems using the Pydantic AI based architecture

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

## Screenshots

<table>
  <tr>
    <td><img src="https://raw.githubusercontent.com/FaustoS88/Pydantic-AI-Pinescript-Expert/main/assets/asset1.png" alt="Asset 1" width="400"></td>
    <td><img src="https://raw.githubusercontent.com/FaustoS88/Pydantic-AI-Pinescript-Expert/main/assets/asset2.png" alt="Asset 2" width="400"></td>
  </tr>
</table>

## Prerequisites

- **Python 3.11+**
- **PostgreSQL** with pgvector extension
- **OpenAI API key** (required for embeddings and default LLM)
- **OpenRouter API key** (optional, for alternative LLM providers)
- **Docker** (optional, for running PostgreSQL with pgvector)

## Quick Start

1. **Clone the repository**

   ```bash
   git clone https://github.com/FaustoS88/Pydantic-AI-Pinescript-Expert.git
   cd Pydantic-AI-Pinescript-Expert
   ```

2. **Setup PostgreSQL with pgvector using Docker**

```bash
# Create a directory for Docker volume if it doesn't exist
mkdir -p ~/pinescript_postgres_data

# Run PostgreSQL with pgvector on port 54322 (different from standard 5432)
docker run --name pinescript-pgvector \
  -e POSTGRES_PASSWORD=postgres \
  -p 54322:5432 \
  -v ~/pinescript_postgres_data:/var/lib/postgresql/data \
  -d pgvector/pgvector:pg16
   ```
   
3. **Install the dependencies and create your `.env`**

   ```bash
   python -m venv venv
   source venv/bin/activate  # on Windows: venv\Scripts\activate
   pip install .
   cp -n .env.example .env   # then add your API keys
   ```

   `pip install .` installs the dependencies only; the scripts run from this folder.

4. **Initialize the database**

   ```bash
   python db.py init
   ```

5. **Populate the database with Pine Script documentation**

   ```bash
   python crawler.py
   ```

   The crawler fetches the pages over plain HTTP. With `--browser` it renders them in a headless browser through Crawl4AI instead: install it with `pip install ".[browser]"`, then download its browser once with `crawl4ai-setup`.

6. **Start using the Streamlit UI**

   ```bash
   streamlit run streamlit_ui.py
   ```

   Or, for CLI interface:

   ```bash
   python run.py interactive
   ```

## Usage Examples

### Web Interface

Start the Streamlit interface to interact with the agent through a web UI:

```bash
streamlit run streamlit_ui.py
```

### Command Line Interface

Launch an interactive shell for conversational access to the agent:

```bash
python run.py interactive
```

Example session:
```
Ask any question about Pine Script v6.
Type 'clear' to forget the conversation, 'exit' to quit.

> How do I create a simple moving average crossover strategy?

To create a simple moving average crossover strategy in Pine Script v6, you'll need to:

1. Set up your indicator or strategy
2. Calculate two moving averages of different lengths
3. Determine crossover conditions
4. Generate buy/sell signals
5. Optionally add plotting for visualization

Here's a complete example:

```pine
//@version=6
strategy("Simple MA Crossover Strategy", overlay=true)

// Input parameters
fastLength = input.int(9, "Fast MA Length")
slowLength = input.int(21, "Slow MA Length")

// Calculate moving averages
fastMA = ta.sma(close, fastLength)
slowMA = ta.sma(close, slowLength)

// Determine crossover conditions
buySignal = ta.crossover(fastMA, slowMA)
sellSignal = ta.crossunder(fastMA, slowMA)

// Execute strategy
if (buySignal)
    strategy.entry("Buy", strategy.long)
    
if (sellSignal)
    strategy.entry("Sell", strategy.short)

// Plot moving averages
plot(fastMA, "Fast MA", color=color.blue)
plot(slowMA, "Slow MA", color=color.red)

// Plot buy/sell signals
plotshape(buySignal, "Buy Signal", shape.triangleup, location.belowbar, color.green, size=size.small)
plotshape(sellSignal, "Sell Signal", shape.triangledown, location.abovebar, color.red, size=size.small)
```

Key components explained:
- We use `ta.sma()` to calculate the simple moving averages
- `ta.crossover()` and `ta.crossunder()` detect when the fast MA crosses above or below the slow MA
- `strategy.entry()` executes buy and sell orders when crossovers occur
- `plot()` and `plotshape()` visualize the MAs and signals on the chart

You can customize this by changing:
- MA types (SMA, EMA, WMA, etc.)
- Length parameters
- Adding additional conditions
- Adding stop-loss and take-profit levels

> 
```

### Single Query Mode

Use the agent for a one-time query:

```bash
python run.py query "How do I calculate RSI in Pine Script?"
```

### Database Inspection

The project includes tools to inspect the vector database:

```bash
# Count documents in the database
python db.py count

# List document titles (first 20)
python db.py list

# View a specific document
python db.py view 508

# Test search functionality
python db.py search "how to use request.security for different timeframes"
```

## Retrieval Pipeline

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

## Key Components

- **`agent.py`**: the Pydantic AI agent, its `retrieve` tool and the model selection
- **`rag_utils.py`**: chunking and hybrid search
- **`crawler.py`**: fetches the documentation, splits it into chunks and stores them with their embeddings
- **`db.py`**: the database schema and connection, plus the commands to set up, inspect and clear it (`python db.py -h`)
- **`config.py`**: the settings, read from the environment and `.env`, and the model presets
- **`run.py`**: the `query`, `interactive` and `check` commands
- **`streamlit_ui.py`**: the web UI
- **`tests/`**: the offline tests and the two evaluations, described in [`tests/README.md`](tests/README.md)

## Advanced Configuration

### Model Presets

Switch between LLM providers using the `--model` flag. Presets are defined in `config.py`:

| Preset    | Model                       |
|-----------|-----------------------------|
| `default` | `openai/gpt-6-luna`         |
| `sol`     | `openai/gpt-6.2-sol`        |
| `opus`    | `anthropic/claude-opus-5.5` |
| `flash`   | `google/gemini-3.8-flash`   |

Since December 2026 the answers default to `gpt-6-luna`, with and without OpenRouter. OpenAI shuts down the snapshots of the earlier defaults, `gpt-4.1-mini-2025-04-14` and `gpt-4o-mini-2024-07-18`, on 14 January 2027.

Models that reason run with effort `low`, and each model request has up to 4,000 output tokens, reasoning included. `PINESCRIPT_THINKING_EFFORT` and `PINESCRIPT_MAX_TOKENS` change them.

```bash
# Use a preset
python run.py query "How to use request.security?" --model sol
python run.py interactive --model opus

# Or pass any OpenRouter model ID directly
python run.py query "Explain ta.sma()" --model "anthropic/claude-sonnet-5.5"
```

All presets route through [OpenRouter](https://openrouter.ai/) — add your API key to `.env` as `OPENROUTER_API_KEY`. Without this key, the agent answers with the default OpenAI model.

### Settings

Every variable, with its default and what it does, is in [`.env.example`](.env.example). Only `OPENAI_API_KEY` is required.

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

Contributions are welcome!

## Related Projects

- [tickerflow](https://github.com/FaustoS88/tickerflow) — One async Python call for crypto, stocks, and forex OHLCV data with automatic provider fallback, pandas DataFrame support, and Pydantic AI agent integration.

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Acknowledgments

- [Archon V1](https://github.com/coleam00/Archon/tree/e2805b875/iterations/v1-single-agent) by [Cole Medin](https://github.com/coleam00), the Pydantic AI docs agent that inspired this project
- [Pydantic AI](https://ai.pydantic.dev/) for the agent framework and the RAG example the database layer follows
- [Crawl4AI](https://github.com/unclecode/crawl4ai) for crawling the docs
- [TradingView](https://www.tradingview.com/) for Pine Script and its documentation
- [pgvector](https://github.com/pgvector/pgvector) for vector search
- [OpenAI](https://openai.com/) and [OpenRouter](https://openrouter.ai/) for the models
- [Streamlit](https://streamlit.io/) for the web interface
- This product includes software developed by UncleCode (https://x.com/unclecode) as part of the Crawl4AI project (https://github.com/unclecode/crawl4ai).
