"""Tests for config module — presets, defaults, and env overrides."""

from __future__ import annotations

import ast
import os
import shutil
import subprocess
import sys
from pathlib import Path


class TestConfigDefaults:
    def test_default_model(self) -> None:
        from pinescript_expert.config import DEFAULT_MODEL

        assert DEFAULT_MODEL == "openai:gpt-6-luna"

    def test_settings_have_no_temperature(self) -> None:
        from pinescript_expert.config import LLM_SETTINGS

        assert LLM_SETTINGS == {"max_tokens": 4000}

    def test_temperature_from_the_environment(self, tmp_path: Path) -> None:
        shutil.copy(
            Path(__file__).resolve().parent.parent / "pinescript_expert" / "config.py", tmp_path
        )
        result = subprocess.run(
            [sys.executable, "-c", "import config; print(config.LLM_SETTINGS['temperature'])"],
            cwd=tmp_path,
            env=os.environ | {"PINESCRIPT_TEMPERATURE": "0.2"},
            capture_output=True,
            text=True,
        )
        assert result.stdout.strip() == "0.2", result.stderr

    def test_embedding_model(self) -> None:
        from pinescript_expert.config import EMBEDDING_MODEL

        assert EMBEDDING_MODEL == "text-embedding-3-small"

    def test_vector_search_limit(self) -> None:
        from pinescript_expert.config import VECTOR_SEARCH_LIMIT

        assert isinstance(VECTOR_SEARCH_LIMIT, int)
        assert VECTOR_SEARCH_LIMIT > 0

    def test_openrouter_base_url(self) -> None:
        from pinescript_expert.config import OPENROUTER_BASE_URL

        assert "openrouter.ai" in OPENROUTER_BASE_URL

    def test_database_url_has_scheme(self) -> None:
        from pinescript_expert.config import DEFAULT_DATABASE_URL

        assert DEFAULT_DATABASE_URL.startswith("postgresql://")


class TestModelPresets:
    def test_presets(self) -> None:
        from pinescript_expert.config import MODEL_PRESETS

        assert MODEL_PRESETS == {
            "default": "openai/gpt-6-luna",
            "astra": "openai/gpt-6.3-astra",
            "opus": "anthropic/claude-opus-5.5",
            "flash": "google/gemini-3.8-flash",
        }


class TestDotenv:
    def test_config_loads_dotenv_itself(self, tmp_path: Path) -> None:
        # the scripts have no load_dotenv() of their own and rely on config's
        shutil.copy(
            Path(__file__).resolve().parent.parent / "pinescript_expert" / "config.py", tmp_path
        )
        (tmp_path / ".env").write_text("PINESCRIPT_HYBRID_ALPHA=0.9\n")
        env = {k: v for k, v in os.environ.items() if k != "PINESCRIPT_HYBRID_ALPHA"}
        result = subprocess.run(
            [sys.executable, "-c", "import config; print(config.HYBRID_SEARCH_ALPHA)"],
            cwd=tmp_path,
            env=env,
            capture_output=True,
            text=True,
        )
        assert result.stdout.strip() == "0.9", result.stderr

    def test_shell_variables_beat_dotenv(self) -> None:
        # conftest.py switches load_dotenv off, so the calls are checked in the source
        root = Path(__file__).resolve().parent.parent
        overrides = [
            f"{path.relative_to(root)}:{node.lineno}"
            for path in [
                *root.glob("*.py"),
                *root.glob("pinescript_expert/*.py"),
                *root.glob("tests/*.py"),
            ]
            for node in ast.walk(ast.parse(path.read_text()))
            if isinstance(node, ast.Call)
            and getattr(node.func, "id", None) == "load_dotenv"
            and any(k.arg == "override" and getattr(k.value, "value", None) for k in node.keywords)
        ]
        assert overrides == []
