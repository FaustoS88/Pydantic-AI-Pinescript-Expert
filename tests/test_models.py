"""Tests for the Dependencies dataclass."""

from __future__ import annotations

from dataclasses import fields

from agent import Dependencies

# ---------------------------------------------------------------------------
# Dependencies — dataclass init
# ---------------------------------------------------------------------------


class TestDependencies:
    def test_only_openai_and_pool(self) -> None:
        """Dependencies holds only the two fields the retrieve tool reads."""
        field_names = {f.name for f in fields(Dependencies)}
        assert field_names == {"openai", "pool"}

    def test_fields_accessible(self) -> None:
        deps = Dependencies(openai="mock_client", pool="mock_pool")  # type: ignore[arg-type]
        assert deps.openai == "mock_client"
        assert deps.pool == "mock_pool"
