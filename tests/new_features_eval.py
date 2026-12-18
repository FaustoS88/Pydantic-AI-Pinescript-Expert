"""Answers questions on recent Pine Script features with and without the retrieved documents.

Usage:
    python tests/new_features_eval.py [--rounds 3] [--output results/new_features_YYYYMMDD.json]

Every question of tests/new_features_testset.json asks for one feature of the Pine Script release
notes. An answer is right when its script contains the feature, found with the regular expression
of the question; no script is compiled.

Prerequisites:
    OPENAI_API_KEY env var (embeddings of the questions)
    OPENROUTER_API_KEY env var (answers)
    DATABASE_URL pointing to the database of the Quick Start
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import asyncpg
import httpx
from openai import AsyncOpenAI

# Make the project root importable when run as `python tests/new_features_eval.py`
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pinescript_expert.config import (
    DEFAULT_DATABASE_URL,
    OPENROUTER_DEFAULT_MODEL,
    RERANK_TOP_N,
)
from tests.ragas_eval import RESULTS_DIR, SCRIPT_DIR, generate_answer, retrieve_contexts_tier1

TESTSET_PATH = SCRIPT_DIR / "new_features_testset.json"
WITHOUT, WITH = "without documents", "with documents"
COLUMNS = [WITHOUT, WITH]
REQUESTS_AT_ONCE = 4
ATTEMPTS = 3


def answer_script(answer: str) -> str:
    """The first Pine script of the answer, without its comments; empty when there is none."""
    for block in re.findall(r"```[^\n]*\n(.*?)```", answer, re.S):
        if re.search(r"^\s*(indicator|strategy|library)\s*\(", block, re.M):
            return re.sub(r"(?<!:)//.*", "", block)  # the // of a URL stays
    return ""


def is_right(pattern: str, answer: str) -> bool:
    return re.search(pattern, answer_script(answer), re.M) is not None


def build_report(rows: list[dict[str, Any]], rounds: int) -> str:
    """One line per round, one for the questions right in most rounds, one per release year."""

    def count(key: str, value: Any) -> list[str]:
        cells = []
        for column in COLUMNS:
            marks = [r["right"] for r in rows if r["documents"] == column and r[key] == value]
            cells.append(f"{sum(marks)} of {len(marks)}")
        return cells

    def most_rounds() -> list[str]:
        ids = {r["id"] for r in rows}
        cells = []
        for column in COLUMNS:
            right = [
                sum(r["right"] for r in rows if r["documents"] == column and r["id"] == i)
                for i in ids
            ]
            cells.append(f"{sum(n > rounds / 2 for n in right)} of {len(ids)}")
        return cells

    lines = [("right answers", *COLUMNS)]
    lines += [(f"round {n}", *count("round", n)) for n in range(1, rounds + 1)]
    lines.append(("right in most rounds", *most_rounds()))
    lines += [
        (f"released in {year}, all rounds", *count("year", year))
        for year in sorted({r["year"] for r in rows})
    ]
    return "\n".join(f"{name:<32}{a:>20}{b:>20}" for name, a, b in lines)


async def run_evaluation(output_path: Path, rounds: int) -> None:
    testset = json.loads(TESTSET_PATH.read_text())

    pool = await asyncpg.create_pool(DEFAULT_DATABASE_URL)
    openai_client = AsyncOpenAI()
    contexts = {
        entry["id"]: await retrieve_contexts_tier1(entry["question"], openai_client, pool)
        for entry in testset
    }
    await pool.close()

    slots = asyncio.Semaphore(REQUESTS_AT_ONCE)
    rows: list[dict[str, Any]] = []

    async def answer(entry: dict[str, Any], documents: str, number: int) -> None:
        chunks = contexts[entry["id"]] if documents == WITH else []
        async with slots:
            for _ in range(ATTEMPTS):
                text = await generate_answer(entry["question"], chunks, http_client) or ""
                if not text.startswith("[ERROR]"):
                    break
            else:
                raise RuntimeError(f"No answer to question {entry['id']}: {text}")
        rows.append(
            {
                "id": entry["id"],
                "year": entry["released"][:4],
                "round": number,
                "documents": documents,
                "right": is_right(entry["pattern"], text),
                "answer": text,
            }
        )

    meta = {
        "date": datetime.now(UTC).strftime("%Y-%m-%d"),
        "questions": len(testset),
        "rounds": rounds,
        "generation_model": OPENROUTER_DEFAULT_MODEL,
        "retrieval_limit": RERANK_TOP_N,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        async with httpx.AsyncClient() as http_client:
            await asyncio.gather(
                *(
                    answer(entry, documents, number)
                    for number in range(1, rounds + 1)
                    for documents in COLUMNS
                    for entry in testset
                )
            )
    finally:
        # The answers received before a failure are kept too
        output_path.write_text(json.dumps({"meta": meta, "answers": rows}, indent=2))

    for key, value in meta.items():
        print(f"{key}: {value}")
    print(build_report(rows, rounds))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Answer questions on recent features with and without the documents."
    )
    parser.add_argument("--rounds", type=int, default=3, help="Answers per question and column")
    parser.add_argument(
        "--output",
        type=Path,
        default=RESULTS_DIR / f"new_features_{datetime.now(UTC).strftime('%Y%m%d')}.json",
        help="Path for the JSON results file",
    )
    args = parser.parse_args()

    asyncio.run(run_evaluation(args.output, args.rounds))


if __name__ == "__main__":
    main()
