import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import load_env_file, validate_model_name


def test_load_env_file_parses_quotes_and_comments(tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_text('# comment\nFOO="bar baz"\nEMPTY=\nNOEQUALS\n')
    env = {}
    loaded = load_env_file(env_file, env)
    assert env["FOO"] == "bar baz"
    assert loaded["FOO"] == "bar baz"


def test_placeholder_api_key_is_treated_as_unset(tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_text("OPENAI_API_KEY=sk-your-key-here\n")
    env = {}
    load_env_file(env_file, env)
    assert "OPENAI_API_KEY" not in env


def test_real_env_wins_over_file(tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_text("FOO=from-file\n")
    env = {"FOO": "from-env"}
    load_env_file(env_file, env)
    assert env["FOO"] == "from-env"


def test_validate_model_name():
    assert validate_model_name(" gpt-4o-mini ") == "gpt-4o-mini"
    with pytest.raises(ValueError):
        validate_model_name("gpt 4")


def test_load_env_file_tolerates_bom_and_export_prefix(tmp_path):
    env_file = tmp_path / ".env"
    # BOM from a Windows editor + shell-style export lines, as users paste
    # from setup instructions; neither should corrupt the key name.
    env_file.write_bytes(
        b"\xef\xbb\xbfFOO=bar\nexport BAZ=qux\nexport=plain-var\n"
    )
    env = {}
    loaded = load_env_file(env_file, env)
    assert env == {"FOO": "bar", "BAZ": "qux", "export": "plain-var"}
    assert loaded == env
