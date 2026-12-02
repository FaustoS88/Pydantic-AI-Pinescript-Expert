# Evaluation

Two scripts measure the Expert against a real database and real models. The offline tests (`pytest`) need neither.

| Script | What it measures |
|--------|------------------|
| `ragas_eval.py` | Faithfulness and Context Relevance of 40 answers, scored by [RAGAS](https://docs.ragas.io/) |
| `new_features_eval.py` | Right answers on 31 recent Pine Script features, with and without the retrieved documents |

---

## Prerequisites

1. The database of the [Quick Start](../README.md#quick-start), steps 1 to 5. Both scripts read `DATABASE_URL`, from the `.env` file or the environment, with the same default as the app.
2. The two keys in the same `.env`: `OPENAI_API_KEY`, a key of OpenAI itself, for the embeddings and the RAGAS judge, and `OPENROUTER_API_KEY` for the answers.
3. RAGAS, for `ragas_eval.py` only. The table in the README was measured with these versions on Python 3.12:

   ```bash
   pip install "ragas==0.4.4" "langchain-openai==1.8.5"
   ```

Run the commands below from the project root.

---

## RAGAS

```bash
python tests/ragas_eval.py --retrieval baseline
python tests/ragas_eval.py --retrieval tier1
```

| `--retrieval` | Search | Chunks per question |
|---------------|--------|---------------------|
| `baseline` (default) | Vector search, L2 distance, no threshold | 8 |
| `tier1` | Hybrid vector and full-text search, similarity threshold, rank fusion, MMR: the search of the agent | 15 |

For each question of `ragas_testset.json` the script embeds the question, retrieves the chunks, and writes the answer with one direct call to the model: the agent's instructions, the chunks and the question, with no tool calls. RAGAS then scores all the answers. Both models are `gpt-6-luna`; `OPENROUTER_MODEL` changes the answer model and `JUDGE_MODEL` in the script changes the judge.

The two commands together take less than half an hour and cost less than a dollar.

### Reading the scores

| Metric | What it measures |
|--------|------------------|
| **Faithfulness** | Share of the statements in the answer that the retrieved chunks support |
| **Context Relevance (NV)** | Whether the retrieved chunks are about the question |

Both go from 0 to 1. On code questions Faithfulness counts the choices of the script (a length, a color, a threshold) as statements, and the chunks cannot support them, so a right script can score low. A low Context Relevance says that the search returns chunks about something else.

| Category | Questions about |
|----------|-----------------|
| `function_lookup` | One function |
| `conceptual` | Language concepts and types |
| `code_generation` | A script to write |
| `complex` | Several topics together |

### Results file

The report goes to the terminal and to `results/` (gitignored), in `<retrieval>_YYYYMMDD.json` unless `--output` names another file:

```json
{
  "meta": {
    "date": "...", "questions": 40, "embedding_model": "...", "retrieval_limit": 15,
    "retrieval_method": "...", "generation_model": "...", "judge_model": "...", "db_url": "..."
  },
  "results": {
    "overall": { "faithfulness": 0.0, "nv_context_relevance": 0.0 },
    "by_category": { "function_lookup": { "faithfulness": 0.0, "nv_context_relevance": 0.0 } },
    "worst_performers": [ { "question": "...", "faithfulness": 0.0, "context_precision": 0.0 } ],
    "per_question": [
      {
        "id": 1, "question": "...", "category": "...", "answer": "...", "num_contexts": 15,
        "faithfulness": 0.0, "nv_context_relevance": 0.0
      }
    ]
  }
}
```

`worst_performers` holds the five lowest Context Relevance scores, under the key `context_precision`.

---

## New features

```bash
python tests/new_features_eval.py
```

Each question of `new_features_testset.json` is about one feature of the Pine Script release notes, with the month it came out (`released`), the regular expression that finds the feature in a script (`pattern`) and a short script that has it (`accepted`). The script retrieves the chunks once per question with the search of the agent, then asks the model each question three times with them and three times without, through the same direct call as above. `--rounds` changes how many times; the table in the [README](../README.md#new-pine-script-features) comes from `--rounds 5`.

An answer is right when its first Pine script, comments excluded, matches the pattern. The scripts are not compiled, so a right answer can still hold another error.

The questions age: when a new model has learned these features, the column without documents rises, and newer features have to take their place.

The output ends with the right answers per round, in most rounds, and per release year. The answers go to `results/new_features_YYYYMMDD.json`. If a request keeps failing the run stops and the file holds the answers received until then.

`pytest tests/test_new_features_eval.py` checks every pattern against its `accepted` script, without requests.
