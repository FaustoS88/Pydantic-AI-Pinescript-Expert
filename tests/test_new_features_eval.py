"""Tests for the patterns and the report of the new features evaluation, without requests."""

from __future__ import annotations

import json
import re
from unittest.mock import AsyncMock, patch

import pytest

from tests.new_features_eval import (
    TESTSET_PATH,
    WITH,
    WITHOUT,
    build_report,
    is_right,
    run_evaluation,
)

TESTSET = json.loads(TESTSET_PATH.read_text())
PATTERNS = {entry["id"]: entry["pattern"] for entry in TESTSET}
MATRIX_OF_PIVOTS = """indicator("t")
type Pivot
    {fields}
var pivots = matrix.new<Pivot>()
pivots.sort({arguments})
"""


def fenced(script: str) -> str:
    return f"Here it is.\n\n```pine\n{script}\n```\n"


@pytest.mark.parametrize("entry", TESTSET, ids=lambda entry: str(entry["id"]))
def test_a_script_with_the_feature_is_right_and_one_without_it_is_not(entry):
    assert is_right(entry["pattern"], fenced(entry["accepted"]))
    assert not is_right(entry["pattern"], fenced('indicator("t")\nplot(close)'))


@pytest.mark.parametrize(
    ("fields", "arguments", "right"),
    [
        ("int bar\n    float price", '0, order.ascending, "price"', True),
        ("int bar\n    float price", "0, order.ascending, sort_field = 1", True),
        # sort_field is 0 by default, the first field of the type
        ("float price\n    int bar", "0, order.ascending", True),
        ("int bar\n    float price", "0, order.ascending", False),
    ],
)
def test_a_matrix_is_sorted_by_the_price_field(fields, arguments, right):
    script = MATRIX_OF_PIVOTS.format(fields=fields, arguments=arguments)
    assert is_right(PATTERNS[26], fenced(script)) is right


@pytest.mark.parametrize(
    ("question", "code"),
    [
        (1, "plot(array.get(a, array.size(a) - 2))"),
        (2, 'label.new(bar_index, high, "x", text_formatting = text.format_bold)'),
        (8, "plot(bid)"),
        (14, "plot(ta.sma(close, 50), linestyle = plot.linestyle_dashed)"),
        (21, "plot(volume_row.up_price(footprint.get_row_by_price(f, close)))"),
        (23, 't = """one line"""\n\n\n\nplot(close)'),
        (24, 'array.sort(a, order.ascending, sort_by = "price")'),
        (25, "i = array.sort_indices(a, order.ascending, sort_field.price)"),
        (25, 'i = array.sort_indices(a, sort_by = "price")'),
        (28, "var once = false\nonce := true"),
        (29, 'i = array.binary_search(a, Pivot.new(0, 10.0), "price")'),
        (30, "i = array.binary_search_rightmost(prices, close)"),
    ],
)
def test_a_partial_or_wrong_use_of_the_feature_is_not_right(question, code):
    assert not is_right(PATTERNS[question], fenced(f'indicator("t")\n{code}'))


@pytest.mark.parametrize(
    "answer",
    [
        'Use syminfo.isin, as in `indicator("t")`.',
        fenced('indicator("t")\nplot(close) // syminfo.isin'),
        fenced('//@description syminfo.isin\nindicator("t")\nplot(close)'),
        fenced("syminfo.isin") + fenced('indicator("t")\nplot(close)'),
    ],
    ids=["prose", "comment", "annotation", "block that is not a script"],
)
def test_only_the_code_of_the_script_counts(answer):
    assert not is_right(PATTERNS[16], answer)


def test_code_after_a_url_counts():
    label = 'label.new(bar_index, high, tooltip = "https://example.com", text = syminfo.isin)'
    assert is_right(PATTERNS[16], fenced(f'indicator("t")\n{label}'))


def test_report_counts_rounds_majority_and_years():
    marks = {  # (id, year, documents): right in rounds 1, 2 and 3
        (1, "2025", WITHOUT): [True, False, True],
        (2, "2026", WITHOUT): [False, False, True],
        (1, "2025", WITH): [True, True, True],
        (2, "2026", WITH): [True, True, False],
    }
    rows = [
        {"id": i, "year": year, "documents": documents, "round": number, "right": right}
        for (i, year, documents), rounds in marks.items()
        for number, right in enumerate(rounds, 1)
    ]
    report = [re.split(r"\s{2,}", line) for line in build_report(rows, 3).splitlines()]
    assert report == [
        ["right answers", WITHOUT, WITH],
        ["round 1", "1 of 2", "2 of 2"],
        ["round 2", "0 of 2", "2 of 2"],
        ["round 3", "2 of 2", "1 of 2"],
        ["right in most rounds", "1 of 2", "2 of 2"],
        ["released in 2025, all rounds", "2 of 3", "3 of 3"],
        ["released in 2026, all rounds", "1 of 3", "2 of 3"],
    ]


async def _run(output, generate):
    with (
        patch("tests.new_features_eval.asyncpg.create_pool", AsyncMock()),
        patch("tests.new_features_eval.AsyncOpenAI"),
        patch("tests.new_features_eval.retrieve_contexts_tier1", AsyncMock(return_value=["chunk"])),
        patch("tests.new_features_eval.generate_answer", generate),
    ):
        await run_evaluation(output, rounds=2)
    return json.loads(output.read_text())["answers"]


async def test_each_question_is_answered_with_and_without_the_chunks(tmp_path):
    isin = fenced('indicator("t")\nplot(close, syminfo.isin)')

    async def generate(question, contexts, http_client):
        # The right answer comes only with the chunks
        return isin if contexts == ["chunk"] else "no script"

    answers = await _run(tmp_path / "out.json", generate)
    right = [(r["documents"], r["round"], r["right"]) for r in answers if r["id"] == 16]
    assert sorted(right) == [
        (WITH, 1, True),
        (WITH, 2, True),
        (WITHOUT, 1, False),
        (WITHOUT, 2, False),
    ]
    assert len(answers) == 4 * len(TESTSET)
    assert {r["year"] for r in answers} == {"2024", "2025", "2026"}


async def test_a_question_without_an_answer_stops_the_run_and_keeps_the_others(tmp_path):
    failing = TESTSET[-1]["question"]

    async def generate(question, contexts, http_client):
        return "[ERROR] 502" if question == failing else "no script"

    with pytest.raises(RuntimeError, match="No answer to question 31"):
        await _run(tmp_path / "out.json", generate)
    saved = json.loads((tmp_path / "out.json").read_text())["answers"]
    assert len(saved) == 4 * (len(TESTSET) - 1)


async def test_a_failed_request_is_sent_again(tmp_path):
    asked = []

    async def generate(question, contexts, http_client):
        asked.append(question)
        return "[ERROR] 502" if len(asked) == 1 else "no script"

    answers = await _run(tmp_path / "out.json", generate)
    assert len(answers) == 4 * len(TESTSET)
    assert len(asked) == len(answers) + 1
