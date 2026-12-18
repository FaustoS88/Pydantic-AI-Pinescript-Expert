"""Tests for the package API: the offline check and the documentation search."""

from __future__ import annotations

import inspect
import os
import subprocess
import sys
from dataclasses import fields
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

from pinescript_expert import Document, Finding, check, retrieve
from pinescript_expert.config import DEFAULT_DATABASE_URL
from pinescript_expert.pine_rules import check as rules_check
from pinescript_expert.rag_utils import RetrievedDoc

ROOT = Path(__file__).resolve().parent.parent


def _doc() -> RetrievedDoc:
    return RetrievedDoc(
        url="https://www.tradingview.com/pine-script-docs/request-security",
        title="request.security()",
        content="Requests the result of an expression from another symbol or timeframe.",
        embedding=[0.1, 0.2],
    )


def test_check_uses_the_offline_rules_of_the_expert() -> None:
    assert check is rules_check

    [finding] = check("//@version=6\n\nplot(close)\n")
    assert isinstance(finding, Finding)
    assert (finding.code, finding.line, finding.column) == ("PL001", 3, 1)


def test_public_signatures() -> None:
    assert list(inspect.signature(check).parameters) == ["source"]

    signature = inspect.signature(retrieve)
    assert list(signature.parameters) == ["query", "limit", "pool", "openai_client"]
    assert signature.parameters["limit"].default == 5
    for name in ("limit", "pool", "openai_client"):
        assert signature.parameters[name].kind is inspect.Parameter.KEYWORD_ONLY


def test_document_has_only_the_public_fields() -> None:
    assert [field.name for field in fields(Document)] == ["url", "title", "content"]


async def test_retrieve_uses_the_hybrid_search_of_the_expert() -> None:
    pool = AsyncMock()
    client = AsyncMock()
    search = AsyncMock(return_value=[_doc()])

    with patch("pinescript_expert.api.hybrid_retrieve", search):
        documents = await retrieve("request.security", limit=3, pool=pool, openai_client=client)

    search.assert_awaited_once_with(
        pool=pool, openai_client=client, query="request.security", top_n=3
    )
    assert documents == [
        Document(
            url="https://www.tradingview.com/pine-script-docs/request-security",
            title="request.security()",
            content="Requests the result of an expression from another symbol or timeframe.",
        )
    ]
    pool.close.assert_not_awaited()
    client.close.assert_not_awaited()


async def test_retrieve_opens_and_closes_the_missing_resources() -> None:
    pool = AsyncMock()
    client = AsyncMock()
    create_pool = AsyncMock(return_value=pool)
    search = AsyncMock(return_value=[])

    with (
        patch("pinescript_expert.api.asyncpg.create_pool", create_pool),
        patch("pinescript_expert.api.AsyncOpenAI", return_value=client) as openai_class,
        patch("pinescript_expert.api.hybrid_retrieve", search),
    ):
        assert await retrieve("request.security") == []

    create_pool.assert_awaited_once_with(DEFAULT_DATABASE_URL, min_size=1, max_size=1)
    openai_class.assert_called_once_with()
    search.assert_awaited_once_with(
        pool=pool, openai_client=client, query="request.security", top_n=5
    )
    pool.close.assert_awaited_once()
    client.close.assert_awaited_once()


@pytest.mark.parametrize("given", ["pool", "openai_client"])
async def test_retrieve_opens_only_what_the_caller_does_not_pass(given: str) -> None:
    pool = AsyncMock()
    client = AsyncMock()
    create_pool = AsyncMock(return_value=pool)

    with (
        patch("pinescript_expert.api.asyncpg.create_pool", create_pool),
        patch("pinescript_expert.api.AsyncOpenAI", return_value=client) as openai_class,
        patch("pinescript_expert.api.hybrid_retrieve", AsyncMock(return_value=[])),
    ):
        argument = {"pool": pool} if given == "pool" else {"openai_client": client}
        assert await retrieve("request.security", **argument) == []

    if given == "pool":
        create_pool.assert_not_awaited()
        pool.close.assert_not_awaited()
        openai_class.assert_called_once_with()
        client.close.assert_awaited_once()
    else:
        create_pool.assert_awaited_once_with(DEFAULT_DATABASE_URL, min_size=1, max_size=1)
        pool.close.assert_awaited_once()
        openai_class.assert_not_called()
        client.close.assert_not_awaited()


async def test_retrieve_closes_the_resources_it_opened_when_the_search_fails() -> None:
    pool = AsyncMock()
    client = AsyncMock()

    with (
        patch("pinescript_expert.api.asyncpg.create_pool", AsyncMock(return_value=pool)),
        patch("pinescript_expert.api.AsyncOpenAI", return_value=client),
        patch(
            "pinescript_expert.api.hybrid_retrieve",
            AsyncMock(side_effect=RuntimeError("search failed")),
        ),
        pytest.raises(RuntimeError, match="search failed"),
    ):
        await retrieve("request.security")

    pool.close.assert_awaited_once()
    client.close.assert_awaited_once()


async def test_retrieve_rejects_a_limit_below_one_before_opening_resources() -> None:
    create_pool = AsyncMock()

    with (
        patch("pinescript_expert.api.asyncpg.create_pool", create_pool),
        pytest.raises(ValueError, match="limit must be at least 1"),
    ):
        await retrieve("request.security", limit=0)

    create_pool.assert_not_awaited()


def test_the_package_installs_with_pip_and_imports_from_outside_the_checkout(
    tmp_path: Path,
) -> None:
    install = tmp_path / "site"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--no-deps",
            "--no-build-isolation",
            "--target",
            str(install),
            str(ROOT),
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )

    assert (install / "pinescript_expert" / "pine_signatures.json").is_file()

    env = {key: value for key, value in os.environ.items() if key != "PYTHONPATH"}
    env["PYTHONPATH"] = str(install)
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, pinescript_expert; import pathlib; "
            "print(pathlib.Path(pinescript_expert.__file__).resolve()); "
            "print(pinescript_expert.check('plot(close)')[0].code); "
            "print('pydantic_ai' in sys.modules)",
        ],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )

    package_file, finding_code, agent_loaded = result.stdout.splitlines()
    assert Path(package_file).is_relative_to(install)
    assert finding_code == "PL001"
    assert agent_loaded == "False"
