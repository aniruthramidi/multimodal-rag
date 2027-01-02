"""Environment loading and validation (no extra dependency)."""
from __future__ import annotations

import os
import re
from collections.abc import MutableMapping
from pathlib import Path

_PLACEHOLDERS = {"", "sk-your-key-here", "your-key-here", "changeme"}


def _parse_value(raw: str) -> str:
    """Parse the value side of a KEY=VALUE line.

    A quoted value ends at its closing quote, so a trailing comment is
    dropped while a ``#`` inside the quotes is kept. An unquoted value
    ends at a whitespace-separated ``#`` comment, but a ``#`` glued to
    the value (``value#1``) is part of it. An unterminated quote is
    kept literally instead of being silently stripped.
    """
    value = raw.strip()
    if value[:1] in ("'", '"'):
        quote = value[0]
        chars: list[str] = []
        i = 1
        while i < len(value):
            ch = value[i]
            if quote == '"' and ch == "\\" and i + 1 < len(value) \
                    and value[i + 1] in ('"', "\\"):
                chars.append(value[i + 1])
                i += 2
                continue
            if ch == quote:
                return "".join(chars)
            chars.append(ch)
            i += 1
        return value
    comment = re.search(r"\s+#", value)
    if comment:
        value = value[:comment.start()]
    return value.strip()


def load_env_file(
    path: str | Path = ".env",
    environ: MutableMapping[str, str] | None = None,
) -> dict[str, str]:
    """Load KEY=VALUE lines into ``environ`` without overriding real env vars.

    Quoted values are unquoted; comments (whole-line and trailing
    inline ones) and blank lines are ignored.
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
        key, value = key.strip(), _parse_value(value)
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
