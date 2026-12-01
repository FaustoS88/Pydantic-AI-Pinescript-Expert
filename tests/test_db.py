"""Tests for db.py — asyncpg and the pool are mocked."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, MagicMock

import asyncpg
import pytest

import db

DATABASE_URL = "postgresql://postgres:s3cret-pw@db.example:5432/postgres"


def _fake_pool(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    """Replace the connection with a fake pool: COUNT(*) gives 3, fetch gives no rows."""
    pool = MagicMock(
        fetchval=AsyncMock(return_value=3), fetch=AsyncMock(return_value=[]), execute=AsyncMock()
    )

    @asynccontextmanager
    async def database_connect(create_db: bool = False):
        yield pool

    monkeypatch.setattr(db, "database_connect", database_connect)
    return pool


class TestPasswordNotLogged:
    async def test_database_connect(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        monkeypatch.setenv("DATABASE_URL", DATABASE_URL)
        monkeypatch.setattr(asyncpg, "create_pool", AsyncMock(return_value=AsyncMock()))

        with caplog.at_level(logging.INFO):
            async with db.database_connect():
                pass
        assert "Connecting to database" in caplog.text
        assert "s3cret-pw" not in caplog.text


class TestConnectionErrors:
    async def test_an_error_inside_the_block_is_not_a_connection_error(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        pool = AsyncMock()
        monkeypatch.setattr(asyncpg, "create_pool", AsyncMock(return_value=pool))

        with pytest.raises(RuntimeError, match="model failed"):
            async with db.database_connect():
                raise RuntimeError("model failed")
        assert "Error connecting to database" not in caplog.text
        pool.close.assert_awaited_once()

    async def test_a_failed_connection_is_logged(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        monkeypatch.setattr(asyncpg, "create_pool", AsyncMock(side_effect=OSError("refused")))

        with pytest.raises(OSError, match="refused"):
            async with db.database_connect():
                pass
        assert "Error connecting to database: refused" in caplog.text


class TestSchemaSteps:
    async def test_success_goes_to_the_log(self, caplog: pytest.LogCaptureFixture) -> None:
        # the crawler's log goes to stderr, so the schema steps use the logger too
        conn = MagicMock(execute=AsyncMock())
        pool = MagicMock()
        pool.acquire.return_value.__aenter__.return_value = conn

        with caplog.at_level(logging.INFO):
            assert await db.create_schema(pool)
            assert await db.run_migration(pool)
        assert "Database schema created successfully" in caplog.text
        assert "Migration completed successfully" in caplog.text


class TestCommandLine:
    async def test_list_passes_the_limit(self, monkeypatch: pytest.MonkeyPatch) -> None:
        pool = _fake_pool(monkeypatch)

        await db.main(["list", "3"])
        assert pool.fetch.await_args.args[1:] == (3,)

    @pytest.mark.parametrize(("answer", "deleted"), [("DELETE", True), ("no", False)])
    async def test_clear_deletes_only_after_typing_delete(
        self, monkeypatch: pytest.MonkeyPatch, answer: str, deleted: bool
    ) -> None:
        pool = _fake_pool(monkeypatch)
        monkeypatch.setattr(db, "validate_schema", AsyncMock(return_value=True))
        monkeypatch.setattr("builtins.input", lambda prompt: answer)

        await db.main(["clear"])
        assert any("DELETE" in c.args[0] for c in pool.execute.await_args_list) is deleted
