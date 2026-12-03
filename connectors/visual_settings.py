"""Environment and .env loader for optional multimodal vision model settings."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Mapping


def _read_dotenv(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return values
    for line in lines:
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        if key and key not in os.environ:
            values[key] = value.strip().strip("'").strip('"')
    return values


def _pick_setting(values: Mapping[str, str], key: str, default: str = "") -> str:
    env_val = os.environ.get(key, "").strip()
    if env_val:
        return env_val
    file_val = str(values.get(key, "")).strip()
    if file_val:
        return file_val
    return default


def load_visual_settings(*, main_repo_root: str | Path | None = None) -> dict[str, str]:
    """Load optional vision API endpoint, key, model, or custom client from env or `.env`."""
    roots: list[Path] = [Path.cwd()]
    if main_repo_root:
        roots.append(Path(main_repo_root))
    values: dict[str, str] = {}
    for candidate in roots:
        values.update(_read_dotenv(candidate / ".env"))
    return {
        "client": _pick_setting(values, "CURATOR_VISUAL_LLM_CLIENT"),
        "base": _pick_setting(values, "CURATOR_VISUAL_API_BASE"),
        "key": _pick_setting(values, "CURATOR_VISUAL_API_KEY"),
        "model": _pick_setting(values, "CURATOR_VISUAL_MODEL", "claude-sonnet-4-6"),
    }


__all__ = ["load_visual_settings"]
