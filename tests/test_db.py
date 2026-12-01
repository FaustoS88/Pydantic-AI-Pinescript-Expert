"""Tests for the database connection logs — asyncpg is mocked."""

from __future__ import annotations

import logging
from unittest.mock import AsyncMock

import asyncpg
import pytest

import init_db
from agent import database_connect

DATABASE_URL = "postgresql://postgres:s3cret-pw@db.example:5432/postgres"


class TestPasswordNotLogged:
    async def test_database_connect(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        monkeypatch.setenv("DATABASE_URL", DATABASE_URL)
        monkeypatch.setattr(asyncpg, "create_pool", AsyncMock(return_value=AsyncMock()))

        with caplog.at_level(logging.INFO):
            async with database_connect():
                pass
        assert "Connecting to database" in caplog.text
        assert "s3cret-pw" not in caplog.text

    async def test_init_db(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        monkeypatch.setenv("DATABASE_URL", DATABASE_URL)
        monkeypatch.setattr(asyncpg, "connect", AsyncMock(side_effect=OSError("refused")))

        with caplog.at_level(logging.INFO):
            await init_db.init_database()
        assert "Connecting to database" in caplog.text
        assert "s3cret-pw" not in caplog.text
