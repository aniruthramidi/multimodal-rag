"""Environment loading and validation (no extra dependency)."""
from __future__ import annotations

import os
from collections.abc import MutableMapping
from pathlib import Path

_PLACEHOLDERS = {"", "sk-your-key-here", "your-key-here", "changeme"}


def load_env_file(
    path: str | Path = ".env",
    environ: MutableMapping[str, str] | None = None,
) -> dict[str, str]:
    """Load KEY=VALUE lines into ``environ`` without overriding real env vars.

    Quoted values are unquoted; comments and blank lines are ignored.
    A UTF-8 BOM (common when .env is saved by a Windows editor) and a
    shell-style ``export `` prefix are tolerated, so the first key is not
    silently corrupted into e.g. ``"\\ufeffOPENAI_API_KEY"``.
    A placeholder OPENAI_API_KEY copied from .env.example is treated as unset
    so the offline fallbacks engage instead of failing API calls.
    """
    env = os.environ if environ is None else environ
    loaded: dict[str, str] = {}
    env_path = Path(path)
    if not env_path.exists():
        return loaded
    for raw in env_path.read_text(encoding="utf-8-sig").splitlines():
        line = raw.strip()
        if line.startswith(("export ", "export\t")):
            line = line[len("export"):].lstrip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key, value = key.strip(), value.strip().strip("\"'")
        if not key:
            continue
        if key == "OPENAI_API_KEY" and value.lower() in _PLACEHOLDERS:
            continue
        if key not in env:
            env[key] = value
            loaded[key] = value
    if env.get("OPENAI_API_KEY", "").lower() in _PLACEHOLDERS:
        env.pop("OPENAI_API_KEY", None)
    return loaded


def validate_model_name(name: str, flag: str = "--model") -> str:
    value = name.strip()
    if not value or any(ch.isspace() for ch in value):
        raise ValueError(f"{flag} must be a single model name")
    return value
