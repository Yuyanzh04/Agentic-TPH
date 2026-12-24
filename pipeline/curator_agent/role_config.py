"""Curator model role resolution and open-access source workflow configuration."""

from __future__ import annotations

from copy import deepcopy
import json
import os
from pathlib import Path
from typing import Any, Mapping
from urllib.parse import urlsplit

from pipeline.curator_parsing.backend import (
    ModelBackend,
    ModelRole,
    request_throttles_from_environment,
)
from pipeline.curator_parsing.contracts import Budget

DEFAULT_CURATOR_MAIN_MODEL = "deepseek-v4-1-flash-261017"
DEFAULT_CURATOR_VISUAL_MODEL = "claude-sonnet-5-5"

_DEFAULT_DEEPSEEK_OPTIONS = {
    "thinking": {"type": "enabled"},
    "reasoning_effort": "medium",
    "tool_choice": "auto",
    "parallel_tool_calls": False,
}


def _is_official_deepseek_endpoint(api_base: str) -> bool:
    parsed = urlsplit(str(api_base).strip())
    return (
        parsed.scheme.casefold() == "https"
        and parsed.hostname is not None
        and parsed.hostname.casefold() == "api.deepseek.com"
        and parsed.port in (None, 443)
    )


_SOURCE_ONLY_DISALLOWED_ACQUISITION_TOOLS = frozenset(
    {
        "search_literature",
        "download_asset",
        "query_public_databases",
        "discover_external_repositories",
        "inspect_external_repository",
        "parse_external_repository",
    }
)

_CONFIG_ENV_KEYS = {
    "CURATOR_UNCERTAIN_PAIR_POLICY",
    "CURATOR_MAIN_LLM_CLIENT",
    "CURATOR_MAIN_API_BASE",
    "CURATOR_MAIN_API_KEY",
    "CURATOR_MAIN_API_PROTOCOL",
    "CURATOR_MAIN_MODEL",
    "CURATOR_MAIN_TIMEOUT",
    "CURATOR_MAIN_TOOL_MODE",
    "CURATOR_MAIN_STRUCTURED_OUTPUT",
    "CURATOR_MAIN_STRUCTURED_OUTPUT_MODE",
    "CURATOR_MAIN_OPTIONS",
    "CURATOR_MAIN_TEMPERATURE_MODE",
    "CURATOR_MAIN_REQUEST_INTERVAL_SECONDS",
    "CURATOR_MAIN_REQUEST_INTERVAL_STATE",
    "CURATOR_MAIN_IMAGE_INPUT",
    "CURATOR_VISUAL_LLM_CLIENT",
    "CURATOR_VISUAL_API_BASE",
    "CURATOR_VISUAL_API_KEY",
    "CURATOR_VISUAL_API_PROTOCOL",
    "CURATOR_VISUAL_MODEL",
    "CURATOR_VISUAL_TIMEOUT",
    "CURATOR_VISUAL_OPTIONS",
    "CURATOR_VISUAL_TEMPERATURE_MODE",
    "CURATOR_VISUAL_REQUEST_INTERVAL_SECONDS",
    "CURATOR_VISUAL_REQUEST_INTERVAL_STATE",
    "CURATOR_VISUAL_REQUIRED",
    "DEEPSEEK_API_BASE",
    "DEEPSEEK_BASE_URL",
    "DEEPSEEK_API_KEY",
    "ANTHROPIC_API_KEY",
}


def _config_values(env_file: Path | None) -> dict[str, Any]:
    try:
        from dotenv import dotenv_values
    except ImportError:

        def dotenv_values(path: Path | None) -> dict[str, str]:
            out: dict[str, str] = {}
            if path is None or not Path(path).is_file():
                return out
            for raw in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
                line = raw.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                if k.strip():
                    out[k.strip()] = v.strip().strip("\"'")
            return out

    try:
        from core_engine.config import AUTO_DOTENV_ENV_VALUES
    except (ImportError, AttributeError):  # pragma: no cover
        auto_dotenv_values: Mapping[str, str] = {}
    else:
        auto_dotenv_values = AUTO_DOTENV_ENV_VALUES

    values: dict[str, Any] = {
        key: value
        for key, value in auto_dotenv_values.items()
        if key in _CONFIG_ENV_KEYS and value is not None
    }
    if env_file is not None:
        values.update(
            {key: value for key, value in dotenv_values(env_file).items() if value is not None}
        )
    for key in _CONFIG_ENV_KEYS:
        if key not in os.environ:
            continue
        if key not in auto_dotenv_values or os.environ[key] != auto_dotenv_values[key]:
            values[key] = os.environ[key]
    return values


def _config_value(values: Mapping[str, Any], *names: str, default: str = "") -> str:
    for name in names:
        value = values.get(name)
        if value is not None and str(value).strip():
            return str(value).strip().strip("'\"")
    return default


def build_source_workflow(
    *,
    source_only: bool,
    available: set[str] | frozenset[str],
    acquisition_route: str,
) -> str:
    del acquisition_route
    if source_only:
        return (
            "This is a fixed source-only extraction. Read the supplied original materials needed "
            "for the requested fields, reuse saved readings, record supported values, and submit. "
            "Do not search for or download additional materials. Report a specific execution gap "
            "when a necessary supplied source is missing or unreadable."
        )
    if "acquisition_status" in available:
        return (
            "Reuse validated local full-text and supplementary assets first. When full text is not "
            "yet materialized locally, call download_asset to retrieve open-access XML/HTML/PDF "
            "content or invoke the caller-configured DocumentAcquisitionProvider. Keep main-body "
            "and supplementary roles separate; recommendation reads only the main body, whereas "
            "Trainer also inspects relevant supplementary tables and linked public repositories. "
            "If full text requires an unconfigured institutional license, preserve any valid assets "
            "already obtained and record the concrete access gap."
        )
    return (
        "Work with the available original sources and saved observations. Read material needed "
        "for the requested fields, save supported findings, and submit when the task is complete. "
        "Report concrete necessary sources that remain unread or unavailable."
    )


def _temperature_mode(values: Mapping[str, Any], prefix: str, options: Mapping[str, Any]) -> str:
    mode = _config_value(values, prefix + "_TEMPERATURE_MODE", default="zero").strip().lower()
    if mode not in {"zero", "provider_default"}:
        raise ValueError(prefix + "_TEMPERATURE_MODE must be zero or provider_default")
    if mode == "provider_default" and "temperature" in options:
        raise ValueError(
            prefix + "_OPTIONS cannot set temperature when temperature mode is provider_default"
        )
    return mode


def _parse_role_options(raw_options: str, label: str) -> dict[str, Any]:
    if not raw_options:
        return {}
    try:
        options = json.loads(raw_options)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{label} must be a JSON object") from exc
    if not isinstance(options, dict):
        raise ValueError(f"{label} must be a JSON object")
    return options


def resolve_curator_main_role(*, env_file: Path) -> ModelRole:
    """Resolve the primary Curator LLM role from `CURATOR_MAIN_*` or `DEEPSEEK_*`."""
    from connectors.chat_json_client import client_from_environ
    from connectors.llm_client import load_llm_client

    values = _config_values(env_file)
    tool_mode = _config_value(values, "CURATOR_MAIN_TOOL_MODE", default="native")
    structured_output_mode = _config_value(
        values,
        "CURATOR_MAIN_STRUCTURED_OUTPUT",
        "CURATOR_MAIN_STRUCTURED_OUTPUT_MODE",
        default="prompt",
    )
    if tool_mode not in {"native", "explicit_json_actions"}:
        raise ValueError("CURATOR_MAIN_TOOL_MODE must be native or explicit_json_actions")
    if structured_output_mode not in {"json_object", "prompt"}:
        raise ValueError("CURATOR_MAIN_STRUCTURED_OUTPUT must be json_object or prompt")

    raw_options = _config_value(values, "CURATOR_MAIN_OPTIONS")
    options = _parse_role_options(raw_options, "CURATOR_MAIN_OPTIONS")
    image_input = _config_value(values, "CURATOR_MAIN_IMAGE_INPUT", default="false").lower()
    if image_input not in {"true", "false"}:
        raise ValueError("CURATOR_MAIN_IMAGE_INPUT must be true or false")
    timeout = _config_value(values, "CURATOR_MAIN_TIMEOUT", default="300")
    model = _config_value(values, "CURATOR_MAIN_MODEL", default=DEFAULT_CURATOR_MAIN_MODEL)

    custom_client_spec = _config_value(values, "CURATOR_MAIN_LLM_CLIENT")
    if custom_client_spec:
        client = load_llm_client(
            custom_client_spec,
            model=model,
            timeout=int(timeout),
            source="curator_main_function",
        )
    else:
        base = _config_value(
            values,
            "CURATOR_MAIN_API_BASE",
            "DEEPSEEK_API_BASE",
            "DEEPSEEK_BASE_URL",
            default="https://api.deepseek.com/v1",
        )
        if not raw_options and _is_official_deepseek_endpoint(base):
            options = deepcopy(_DEFAULT_DEEPSEEK_OPTIONS)
        key = _config_value(values, "CURATOR_MAIN_API_KEY", "DEEPSEEK_API_KEY")
        selected = {
            "ROLE_API_BASE": base,
            "ROLE_API_KEY": key,
            "ROLE_MODEL": model,
            "ROLE_TIMEOUT": timeout,
            "ROLE_API_PROTOCOL": _config_value(
                values, "CURATOR_MAIN_API_PROTOCOL", default="openai_chat_completions"
            ),
        }
        client = client_from_environ(
            [("curator_main", "ROLE_API_BASE", "ROLE_API_KEY", "ROLE_MODEL", "ROLE_TIMEOUT")],
            environ=selected,
        )
        if client is None or not client.is_configured():
            raise ValueError("missing configured Curator main model credentials")

    temperature_mode = _temperature_mode(values, "CURATOR_MAIN", options)

    role = ModelRole(
        client,
        image_input == "true",
        tool_mode=tool_mode,
        structured_output_mode=structured_output_mode,
        options=options,
        temperature_mode=temperature_mode,
    )
    role.provider = client.source or "curator_main"
    return role


def resolve_curator_visual_role(*, env_file: Path, main_role: ModelRole | None = None) -> ModelRole:
    """Resolve the optional multimodal vision reader when configured, else return `main_role`."""
    from connectors.chat_json_client import client_from_environ
    from connectors.llm_client import load_llm_client

    values = _config_values(env_file)
    prefix = "CURATOR_VISUAL"
    vis_required = _config_value(values, "CURATOR_VISUAL_REQUIRED", default="false").lower() in {
        "1",
        "true",
        "yes",
        "on",
    }
    timeout = _config_value(values, prefix + "_TIMEOUT", default="120")
    model = _config_value(values, prefix + "_MODEL", default=DEFAULT_CURATOR_VISUAL_MODEL)
    options = _parse_role_options(
        _config_value(values, prefix + "_OPTIONS"), "CURATOR_VISUAL_OPTIONS"
    )
    configured_limit = options.get("max_tokens")
    if configured_limit is None:
        options["max_tokens"] = 8192
    elif (
        isinstance(configured_limit, bool)
        or not isinstance(configured_limit, int)
        or configured_limit <= 0
    ):
        raise ValueError("CURATOR_VISUAL_OPTIONS.max_tokens must be a positive integer")
    temperature_mode = _temperature_mode(values, prefix, options)

    custom_vis_spec = _config_value(values, prefix + "_LLM_CLIENT")
    if custom_vis_spec:
        client = load_llm_client(
            custom_vis_spec,
            model=model,
            timeout=int(timeout),
            source="curator_visual_function",
        )
    else:
        key = _config_value(values, prefix + "_API_KEY", "ANTHROPIC_API_KEY")
        if not key:
            if main_role is not None and not vis_required:
                return main_role
            raise ValueError(
                "CURATOR_VISUAL_API_BASE and CURATOR_VISUAL_API_KEY are required when visual reading is mandatory"
            )
        base = _config_value(values, prefix + "_API_BASE")
        default_protocol = "openai_chat_completions"
        if not base and _config_value(values, "ANTHROPIC_API_KEY"):
            base = "https://api.anthropic.com/v1"
            default_protocol = "anthropic_messages"
        if not base:
            if main_role is not None and not vis_required:
                return main_role
            raise ValueError(
                "CURATOR_VISUAL_API_BASE and CURATOR_VISUAL_API_KEY are required for an explicit visual route"
            )
        selected = {
            "ROLE_API_BASE": base,
            "ROLE_API_KEY": key,
            "ROLE_MODEL": model,
            "ROLE_TIMEOUT": timeout,
            "ROLE_API_PROTOCOL": _config_value(
                values, prefix + "_API_PROTOCOL", default=default_protocol
            ),
        }
        client = client_from_environ(
            [("curator_visual", "ROLE_API_BASE", "ROLE_API_KEY", "ROLE_MODEL", "ROLE_TIMEOUT")],
            environ=selected,
        )
        if client is None or not client.is_configured():
            raise ValueError("missing configured Curator visual credentials")

    role = ModelRole(
        client,
        True,
        tool_mode="explicit_json_actions",
        structured_output_mode="prompt",
        options=options,
        temperature_mode=temperature_mode,
    )
    role.provider = client.source or "curator_visual"
    role.output_capacity = {
        "max_tokens": options["max_tokens"],
        "source": "explicit_configuration" if configured_limit is not None else "default",
        "provider_max_tokens": None,
    }
    return role


def resolve_deepseek_role(*, env_file: Path) -> ModelRole:
    """Backward-compatible alias for :func:`resolve_curator_main_role`."""
    return resolve_curator_main_role(env_file=env_file)


def build_curator_backend(
    *,
    env_file: Path,
    budget: Budget,
    journal_root: Path,
    budget_ledger=None,
    task_id: str | None = None,
    prior_active_seconds: float | None = None,
    extend_request_budget: bool = False,
    clear_run_limits: bool = False,
) -> ModelBackend:
    """Construct the Curator `ModelBackend` with primary and optional visual roles."""
    role = resolve_curator_main_role(env_file=env_file)
    visual = resolve_curator_visual_role(env_file=env_file, main_role=role)
    roles_map = {"planner": role}
    if visual is not role or getattr(role, "image_input", False):
        roles_map["visual_reader"] = visual
    request_throttles = request_throttles_from_environment(
        _config_values(env_file), roles=roles_map
    )
    return ModelBackend(
        roles_map,
        budget=budget,
        journal_root=journal_root,
        budget_ledger=budget_ledger,
        task_id=task_id,
        prior_active_seconds=prior_active_seconds,
        extend_request_budget=extend_request_budget,
        clear_run_limits=clear_run_limits,
        request_throttles=request_throttles,
    )


def build_deepseek_backend(
    *,
    env_file: Path,
    budget: Budget,
    journal_root: Path,
    budget_ledger=None,
    task_id: str | None = None,
    prior_active_seconds: float | None = None,
    extend_request_budget: bool = False,
    clear_run_limits: bool = False,
) -> ModelBackend:
    """Backward-compatible alias for :func:`build_curator_backend`."""
    return build_curator_backend(
        env_file=env_file,
        budget=budget,
        journal_root=journal_root,
        budget_ledger=budget_ledger,
        task_id=task_id,
        prior_active_seconds=prior_active_seconds,
        extend_request_budget=extend_request_budget,
        clear_run_limits=clear_run_limits,
    )
