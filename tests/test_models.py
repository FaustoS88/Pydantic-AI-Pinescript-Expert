"""Tests for the Dependencies dataclass."""

from __future__ import annotations

from dataclasses import fields

import pytest

from agent import Dependencies

# ---------------------------------------------------------------------------
# Dependencies — dataclass init
# ---------------------------------------------------------------------------


class TestDependencies:
    def test_only_openai_and_pool(self) -> None:
        """v2 trimmed Dependencies to the two fields tools actually read."""
        field_names = {f.name for f in fields(Dependencies)}
        assert field_names == {"openai", "pool"}

    def test_rejects_removed_openrouter_fields(self) -> None:
        """Model routing moved to resolve_model(); these fields no longer exist."""
        with pytest.raises(TypeError):
            Dependencies(
                openai=None,  # type: ignore[arg-type]
                pool=None,  # type: ignore[arg-type]
                openrouter_api_key="sk-or-test",  # type: ignore[call-arg]
                use_openrouter=True,  # type: ignore[call-arg]
            )

    def test_fields_accessible(self) -> None:
        deps = Dependencies(openai="mock_client", pool="mock_pool")  # type: ignore[arg-type]
        assert deps.openai == "mock_client"
        assert deps.pool == "mock_pool"
