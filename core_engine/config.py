"""Runtime environment and local storage configuration for Agentic-TPH."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path

try:
    from dotenv import dotenv_values, load_dotenv
except ImportError:  # pragma: no cover
    dotenv_values = None
    load_dotenv = None


def _load_dotenv_fallback(path: Path) -> dict[str, str]:
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return {}
    loaded: dict[str, str] = {}
    for raw_line in lines:
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].lstrip()
        key, separator, value = line.partition("=")
        key = key.strip()
        if not separator or not key or key in os.environ:
            continue
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]
        os.environ[key] = value
        loaded[key] = value
    return loaded


_PROJECT_DOTENV = Path(__file__).resolve().parents[1] / ".env"
_previous_auto_dotenv_values = globals().get("AUTO_DOTENV_ENV_VALUES", {})
_environment_before_project_dotenv = dict(os.environ)
if load_dotenv is not None:
    load_dotenv(_PROJECT_DOTENV)
    raw_project_dotenv = dotenv_values(_PROJECT_DOTENV) if dotenv_values is not None else {}
    _new_auto_dotenv_values = {
        key: os.environ[key]
        for key, value in raw_project_dotenv.items()
        if value is not None and key not in _environment_before_project_dotenv and key in os.environ
    }
else:  # pragma: no cover
    _new_auto_dotenv_values = _load_dotenv_fallback(_PROJECT_DOTENV)

AUTO_DOTENV_ENV_VALUES: dict[str, str] = {
    key: value
    for key, value in _previous_auto_dotenv_values.items()
    if os.environ.get(key) == value
}
AUTO_DOTENV_ENV_VALUES.update(_new_auto_dotenv_values)

PROJECT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_RUNTIME_ROOT = Path("./runs")


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    return int(raw) if raw else default


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(slots=True)
class PipelineSettings:
    results_root: str = str(DEFAULT_RUNTIME_ROOT)
    database_download_root: str = "./data/databases"
    hla_asset_root: str = "./data/hla_reference"
    ocr_service_url: str = "http://127.0.0.1:8123"
    mineru_service_url: str = "http://127.0.0.1:8123"
    mineru_enabled: bool = False
    github_token: str = ""
    mcpas_dump_url: str = "https://friedmanlab.weizmann.ac.il/McPAS-TCR.csv"


@dataclass(slots=True)
class AppSettings:
    pipeline: PipelineSettings


def load_settings() -> AppSettings:
    ocr_url = os.getenv("CURATOR_OCR_SERVICE_URL") or os.getenv(
        "MINERU_SERVICE_URL", "http://127.0.0.1:8123"
    )
    pipeline = PipelineSettings(
        results_root=os.getenv("RESULTS_ROOT", str(DEFAULT_RUNTIME_ROOT)),
        database_download_root=os.getenv("DATABASE_DOWNLOAD_ROOT", "./data/databases"),
        hla_asset_root=os.getenv("CURATOR_HLA_ASSET_ROOT", "./data/hla_reference"),
        ocr_service_url=ocr_url,
        mineru_service_url=ocr_url,
        mineru_enabled=_env_bool("MINERU_ENABLED", False),
        github_token=os.getenv("GITHUB_TOKEN", ""),
        mcpas_dump_url=os.getenv(
            "MCPAS_DUMP_URL", "https://friedmanlab.weizmann.ac.il/McPAS-TCR.csv"
        ),
    )
    return AppSettings(pipeline=pipeline)


__all__ = [
    "AUTO_DOTENV_ENV_VALUES",
    "AppSettings",
    "PROJECT_DIR",
    "PipelineSettings",
    "load_settings",
]
