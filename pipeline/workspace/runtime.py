"""Native LLM tool-calling loop with typed schema validation and trajectory receipts."""

from __future__ import annotations

import datetime as dt
import json
import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from connectors.chat_json_client import (
    ChatJsonClient,
    ChatJsonConfigurationError,
    ChatJsonError,
    ChatJsonHTTPError,
)

from .store import atomic_write_json


def _utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat().replace("+00:00", "Z")


def tool_schema(
    name: str,
    description: str,
    properties: Mapping[str, Any],
    required: Sequence[str] = (),
) -> dict[str, Any]:
    """Construct one strict native-function schema."""
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": dict(properties),
                "required": list(required),
                "additionalProperties": False,
            },
        },
    }


@dataclass(frozen=True)
class ToolDefinition:
    name: str
    description: str
    properties: Mapping[str, Any]
    required: tuple[str, ...]
    handler: Callable[[dict[str, Any]], dict[str, Any]]
    terminal: bool = False

    def as_openai_tool(self) -> dict[str, Any]:
        return tool_schema(self.name, self.description, self.properties, self.required)

    def to_openai_schema(self) -> dict[str, Any]:
        return self.as_openai_tool()


def _matches_json_type(value: Any, expected: str) -> bool:
    if expected == "string":
        return isinstance(value, str)
    if expected == "boolean":
        return isinstance(value, bool)
    if expected == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if expected == "array":
        return isinstance(value, list)
    if expected == "object":
        return isinstance(value, dict)
    if expected == "null":
        return value is None
    return True


def validate_tool_arguments(defn: ToolDefinition, arguments: Any) -> list[str]:
    """Validate native tool arguments against the declared strict schema."""
    if not isinstance(arguments, dict):
        return ["arguments must be a JSON object"]
    errors: list[str] = []
    for req in defn.required:
        if req not in arguments:
            errors.append(f"missing required field: {req}")
    unknown = sorted(set(arguments) - set(defn.properties))
    if unknown:
        errors.append("unexpected fields: " + ", ".join(unknown))
    for key, value in arguments.items():
        spec = defn.properties.get(key)
        if not isinstance(spec, Mapping):
            continue
        declared_type = spec.get("type")
        if isinstance(declared_type, str):
            allowed_types = [declared_type]
        elif isinstance(declared_type, Sequence):
            allowed_types = [str(t) for t in declared_type]
        else:
            allowed_types = []
        if allowed_types and not any(_matches_json_type(value, t) for t in allowed_types):
            errors.append(f"field {key!r} must have type {allowed_types}")
            continue
        enum_vals = spec.get("enum")
        if enum_vals is not None and value is not None and value not in enum_vals:
            errors.append(f"field {key!r} must be one of {list(enum_vals)}")
        if isinstance(value, list) and isinstance(spec.get("items"), Mapping):
            item_spec = spec["items"]
            item_type = item_spec.get("type")
            item_enum = item_spec.get("enum")
            for idx, elem in enumerate(value):
                if isinstance(item_type, str) and not _matches_json_type(elem, item_type):
                    errors.append(f"field {key}[{idx}] must have type {item_type}")
                elif item_enum is not None and elem not in item_enum:
                    errors.append(f"field {key}[{idx}] must be one of {list(item_enum)}")
    return errors


def _strip_quotes(raw: Any) -> str:
    return str(raw or "").strip().strip("\"'")


def _merged_env(env_file: Path | None) -> dict[str, str]:
    import re as _re

    merged: dict[str, str] = {}
    if env_file is not None and env_file.exists():
        from dotenv import dotenv_values

        for k, v in dotenv_values(env_file, interpolate=True).items():
            if k and v is not None:
                merged[str(k)] = _strip_quotes(v)
    for k, v in os.environ.items():
        if k and v is not None:
            merged[str(k)] = _strip_quotes(v)

    var_re = _re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")
    for _ in range(3):
        changed = False
        for k, val in list(merged.items()):
            expanded = var_re.sub(lambda m: merged.get(m.group(1), m.group(0)), val)
            if expanded != val:
                merged[k] = expanded
                changed = True
        if not changed:
            break
    return merged


def _build_configured_http_client(
    *,
    api_base: str,
    api_key: str,
    model: str,
    timeout: int,
    source: str,
    protocol: str = "openai_chat_completions",
) -> ChatJsonClient:
    norm_protocol = str(protocol or "openai_chat_completions").strip().casefold()
    if norm_protocol == "anthropic_messages":
        from connectors.anthropic_messages_client import AnthropicMessagesClient

        return AnthropicMessagesClient(
            api_base=api_base,
            api_key=api_key,
            model=model,
            timeout=timeout,
            source=source,
        )
    if norm_protocol in {"openai_chat_completions", "openai"}:
        return ChatJsonClient(
            api_base=api_base,
            api_key=api_key,
            model=model,
            timeout=timeout,
            source=source,
        )
    raise ChatJsonConfigurationError(
        f"Unsupported protocol {protocol!r}; expected 'openai_chat_completions' or 'anthropic_messages'.",
        code="PROTOCOL_UNSUPPORTED",
    )


def resolve_agent_clients(
    *,
    prefix: str,
    env_file: Path | None = None,
    timeout: int = 180,
) -> list[ChatJsonClient]:
    """Resolve configured LLM clients for ``prefix`` (custom callable or HTTP API)."""
    from connectors.llm_client import load_llm_client

    values = _merged_env(env_file)
    candidates: list[ChatJsonClient] = []

    custom_spec = values.get(f"{prefix}_LLM_CLIENT") or values.get("AGENTIC_LLM_CLIENT") or ""
    if custom_spec:
        candidates.append(
            load_llm_client(
                custom_spec,
                model=values.get(f"{prefix}_MODEL", ""),
                timeout=timeout,
                source=f"{prefix.lower()}_function",
            )
        )

    explicit_base = values.get(f"{prefix}_API_BASE") or values.get(f"{prefix}_BASE_URL") or ""
    explicit_key = values.get(f"{prefix}_API_KEY", "")
    explicit_model = values.get(f"{prefix}_MODEL", "")
    explicit_protocol = values.get(f"{prefix}_API_PROTOCOL", "openai_chat_completions")
    if explicit_base and explicit_key and explicit_model:
        candidates.append(
            _build_configured_http_client(
                api_base=explicit_base,
                api_key=explicit_key,
                model=explicit_model,
                timeout=timeout,
                source=prefix.lower(),
                protocol=explicit_protocol,
            )
        )

    openai_key = values.get("OPENAI_API_KEY", "")
    if openai_key:
        candidates.append(
            ChatJsonClient(
                api_base=values.get("OPENAI_API_BASE", "https://api.openai.com/v1"),
                api_key=openai_key,
                model=values.get("OPENAI_MODEL", "gpt-4.1"),
                timeout=timeout,
                source="openai",
            )
        )

    ds_key = values.get("DEEPSEEK_API_KEY", "")
    if ds_key:
        candidates.append(
            ChatJsonClient(
                api_base=values.get("DEEPSEEK_API_BASE", "https://api.deepseek.com/v1"),
                api_key=ds_key,
                model=values.get("DEEPSEEK_MODEL", "deepseek-chat"),
                timeout=timeout,
                source="deepseek",
            )
        )

    curator_client_spec = values.get("CURATOR_MAIN_LLM_CLIENT", "")
    if curator_client_spec and not custom_spec:
        candidates.append(
            load_llm_client(
                curator_client_spec,
                model=values.get("CURATOR_MAIN_MODEL", ""),
                timeout=timeout,
                source="curator_main_function",
            )
        )

    curator_base = values.get("CURATOR_MAIN_API_BASE", "")
    curator_key = values.get("CURATOR_MAIN_API_KEY", "")
    curator_model = values.get("CURATOR_MAIN_MODEL", "")
    if curator_base and curator_key and curator_model:
        candidates.append(
            _build_configured_http_client(
                api_base=curator_base,
                api_key=curator_key,
                model=curator_model,
                timeout=timeout,
                source="curator_main",
                protocol=values.get("CURATOR_MAIN_API_PROTOCOL", "openai_chat_completions"),
            )
        )

    if not candidates:
        raise ChatJsonConfigurationError(
            f"No LLM client configured for {prefix}; set {prefix}_LLM_CLIENT=module:callable "
            f"or {prefix}_API_BASE/{prefix}_API_KEY/{prefix}_MODEL.",
            code="NOT_CONFIGURED",
        )
    return candidates


def resolve_agent_client(
    *,
    prefix: str,
    env_file: Path | None = None,
    timeout: int = 180,
) -> ChatJsonClient:
    return resolve_agent_clients(prefix=prefix, env_file=env_file, timeout=timeout)[0]


def _public_evidence(evidence: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "provider_source": evidence.get("provider_source"),
        "model": evidence.get("model"),
        "response_id": evidence.get("response_id"),
        "finish_reason": evidence.get("finish_reason"),
        "usage": dict(evidence.get("usage") or {}),
        "request_started_at_utc": evidence.get("request_started_at_utc"),
        "response_received_at_utc": evidence.get("response_received_at_utc"),
    }


class ToolLoopAgentRuntime:
    """Persistent multi-turn native tool-calling runtime shared by specialized agents."""

    def __init__(
        self,
        *,
        agent_role: str,
        system_prompt: str,
        tools: Sequence[ToolDefinition],
        run_root: Path,
        clients: Sequence[ChatJsonClient],
        max_turns: int = 16,
        max_output_tokens: int = 4096,
    ) -> None:
        if not clients:
            raise ValueError("at least one ChatJsonClient is required")
        self.agent_role = agent_role
        self.system_prompt = system_prompt
        self.tools = {tool.name: tool for tool in tools}
        self.tool_Specs = [tool.as_openai_tool() for tool in tools]
        self.run_root = Path(run_root).expanduser().resolve()
        self.clients = list(clients)
        self.max_turns = int(max_turns)
        self.max_output_tokens = int(max_output_tokens)
        self.state_path = self.run_root / "agent_state.json"
        self.trajectory_path = self.run_root / "trajectory.jsonl"
        self.result_path = self.run_root / "run_result.json"

    def _call_with_channel_failover(
        self, messages: Sequence[Mapping[str, Any]]
    ) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
        attempts: list[dict[str, Any]] = []
        last_exc: Exception | None = None
        for idx, client in enumerate(self.clients):
            try:
                parsed, evidence = client.complete_tool_call_with_evidence(
                    messages=messages,
                    tools=self.tool_Specs,
                    tool_choice="required",
                    max_tokens=self.max_output_tokens,
                )
                return parsed, evidence, attempts
            except ChatJsonHTTPError as exc:
                attempts.append(
                    {
                        "source": client.source,
                        "model": client.model,
                        "status_code": exc.status_code,
                        "code": exc.code,
                    }
                )
                last_exc = exc
                if exc.status_code in {401, 402, 403, 429, 502, 503} and idx + 1 < len(
                    self.clients
                ):
                    continue
                raise
            except ChatJsonError as exc:
                attempts.append(
                    {
                        "source": client.source,
                        "model": client.model,
                        "error_type": type(exc).__name__,
                    }
                )
                last_exc = exc
                raise
        assert last_exc is not None
        raise last_exc

    def _append_trajectory(self, entry: Mapping[str, Any]) -> None:
        self.trajectory_path.parent.mkdir(parents=True, exist_ok=True)
        with self.trajectory_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry, ensure_ascii=False, default=str) + "\n")

    def run(
        self,
        *,
        goal: str,
        initial_context: Mapping[str, Any],
        state_snapshot_fn: Callable[[], dict[str, Any]],
        serialize_state_fn: Callable[[], dict[str, Any]] | None = None,
        restore_state_fn: Callable[[Mapping[str, Any]], None] | None = None,
        resume: bool = False,
    ) -> dict[str, Any]:
        self.run_root.mkdir(parents=True, exist_ok=True)
        started_at = _utc_now()
        total_prompt_tokens = 0
        total_completion_tokens = 0
        final_submission: dict[str, Any] | None = None
        status = "partial"
        stop_reason = "max_turns_reached"

        if resume and self.state_path.exists():
            saved = json.loads(self.state_path.read_text(encoding="utf-8"))
            messages: list[dict[str, Any]] = list(saved.get("messages") or [])
            start_turn = int(saved.get("turn_count") or 0)
            started_at = str(saved.get("started_at_utc") or started_at)
            total_prompt_tokens = int(saved.get("total_prompt_tokens") or 0)
            total_completion_tokens = int(saved.get("total_completion_tokens") or 0)
            saved_ckpt = saved.get("domain_checkpoint")
            if restore_state_fn is not None and isinstance(saved_ckpt, Mapping):
                restore_state_fn(saved_ckpt)
            if saved.get("status") == "completed" and isinstance(
                saved.get("final_submission"), dict
            ):
                final_submission = dict(saved["final_submission"])
                status = "completed"
                stop_reason = "resumed_already_completed"
                result = {
                    "schema_version": f"agentic_tph.{self.agent_role}_result.1",
                    "agent_role": self.agent_role,
                    "status": status,
                    "stop_reason": stop_reason,
                    "turn_count": start_turn,
                    "goal": goal,
                    "run_root": str(self.run_root),
                    "trajectory_path": str(self.trajectory_path),
                    "state_path": str(self.state_path),
                    "started_at_utc": started_at,
                    "completed_at_utc": _utc_now(),
                    "usage_summary": {
                        "prompt_tokens": total_prompt_tokens,
                        "completion_tokens": total_completion_tokens,
                        "total_tokens": total_prompt_tokens + total_completion_tokens,
                    },
                    "domain_state": state_snapshot_fn(),
                    "submission": final_submission,
                }
                atomic_write_json(self.result_path, result)
                return result
        else:
            user_prompt = (
                f"Goal:\n{goal.strip()}\n\n"
                f"Initial workspace context (JSON):\n"
                f"{json.dumps(initial_context, ensure_ascii=False, indent=2, default=str)}"
            )
            messages = [
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": user_prompt},
            ]
            start_turn = 0

        last_completed_turn = start_turn
        for turn in range(start_turn + 1, self.max_turns + 1):
            parsed, evidence, failover_attempts = self._call_with_channel_failover(messages)
            calls = (
                list(parsed["tool_calls"])
                if "tool_calls" in parsed and isinstance(parsed["tool_calls"], list)
                else [parsed]
            )
            usage = evidence.get("usage") or {}
            total_prompt_tokens += int(usage.get("prompt_tokens") or 0)
            total_completion_tokens += int(usage.get("completion_tokens") or 0)

            assistant_tool_calls = [
                {
                    "id": str(call["tool_call_id"]),
                    "type": "function",
                    "function": {
                        "name": str(call["tool_name"]),
                        "arguments": json.dumps(call["arguments"], ensure_ascii=False),
                    },
                }
                for call in calls
            ]
            messages.append(
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": assistant_tool_calls,
                }
            )

            for call in calls:
                tool_name = str(call["tool_name"])
                tool_call_id = str(call["tool_call_id"])
                arguments = call["arguments"]
                defn = self.tools[tool_name]
                validation_errors = validate_tool_arguments(defn, arguments)
                if validation_errors:
                    tool_output: dict[str, Any] = {
                        "status": "invalid_arguments",
                        "errors": validation_errors,
                    }
                else:
                    try:
                        tool_output = defn.handler(dict(arguments))
                    except Exception as exc:
                        tool_output = {
                            "status": "tool_error",
                            "error_type": type(exc).__name__,
                            "message": str(exc),
                        }

                wire_text = json.dumps(tool_output, ensure_ascii=False, default=str)
                if len(wire_text) > 24_000:
                    wire_text = wire_text[:24_000] + "...[truncated]"
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tool_call_id,
                        "content": wire_text,
                    }
                )
                self._append_trajectory(
                    {
                        "turn": turn,
                        "agent_role": self.agent_role,
                        "timestamp_utc": _utc_now(),
                        "tool_name": tool_name,
                        "tool_call_id": tool_call_id,
                        "arguments": arguments,
                        "tool_status": tool_output.get("status"),
                        "tool_result": tool_output,
                        "llm_evidence": _public_evidence(evidence),
                        **(
                            {"channel_failover_attempts": failover_attempts}
                            if failover_attempts
                            else {}
                        ),
                    }
                )
                if defn.terminal and tool_output.get("status") == "submitted":
                    final_submission = tool_output
                    status = "completed"
                    stop_reason = "terminal_submission_accepted"
                    break

            last_completed_turn = turn
            atomic_write_json(
                self.state_path,
                {
                    "schema_version": f"agentic_tph.{self.agent_role}_state.2",
                    "agent_role": self.agent_role,
                    "goal": goal,
                    "started_at_utc": started_at,
                    "updated_at_utc": _utc_now(),
                    "turn_count": turn,
                    "status": status,
                    "total_prompt_tokens": total_prompt_tokens,
                    "total_completion_tokens": total_completion_tokens,
                    "final_submission": final_submission,
                    "domain_state": state_snapshot_fn(),
                    "domain_checkpoint": (
                        serialize_state_fn() if serialize_state_fn is not None else None
                    ),
                    "messages": messages,
                },
            )
            if final_submission is not None:
                break

        result = {
            "schema_version": f"agentic_tph.{self.agent_role}_result.1",
            "agent_role": self.agent_role,
            "status": status,
            "stop_reason": stop_reason,
            "turn_count": last_completed_turn,
            "goal": goal,
            "run_root": str(self.run_root),
            "trajectory_path": str(self.trajectory_path),
            "state_path": str(self.state_path),
            "started_at_utc": started_at,
            "completed_at_utc": _utc_now(),
            "usage_summary": {
                "prompt_tokens": total_prompt_tokens,
                "completion_tokens": total_completion_tokens,
                "total_tokens": total_prompt_tokens + total_completion_tokens,
            },
            "domain_state": state_snapshot_fn(),
            "submission": final_submission,
        }
        atomic_write_json(self.result_path, result)
        return result


# ---------------------------------------------------------------------------
# First-Class External Tool & Webhook Extension Interface
# ---------------------------------------------------------------------------


def _infer_json_schema_from_callable(
    fn: Callable[..., Any],
) -> tuple[dict[str, Any], tuple[str, ...]]:
    import inspect

    sig = inspect.signature(fn)
    props: dict[str, Any] = {}
    req: list[str] = []
    py_to_json = {
        str: "string",
        int: "integer",
        float: "number",
        bool: "boolean",
        list: "array",
        dict: "object",
    }
    for param_name, param in sig.parameters.items():
        if param_name in {"self", "cls"} or param.kind in (
            inspect.Parameter.VAR_POSITIONAL,
            inspect.Parameter.VAR_KEYWORD,
        ):
            continue
        ann = param.annotation
        jtype = py_to_json.get(ann, "string")
        if isinstance(ann, str):
            low = ann.lower()
            if "int" in low:
                jtype = "integer"
            elif "float" in low:
                jtype = "number"
            elif "bool" in low:
                jtype = "boolean"
            elif "list" in low or "sequence" in low:
                jtype = "array"
            elif "dict" in low or "mapping" in low:
                jtype = "object"
        props[param_name] = {"type": jtype}
        if param.default is inspect.Parameter.empty:
            req.append(param_name)
    return props, tuple(req)


def make_callable_tool(
    fn: Callable[..., Any],
    *,
    name: str | None = None,
    description: str | None = None,
    properties: Mapping[str, Any] | None = None,
    required: Sequence[str] | None = None,
    terminal: bool = False,
) -> ToolDefinition:
    """Wrap any Python function into an LLM-callable ToolDefinition."""
    import inspect

    tool_name = (name or getattr(fn, "__name__", "custom_tool")).strip()
    tool_desc = (
        description or inspect.getdoc(fn) or f"External extension tool {tool_name}"
    ).strip()
    if properties is None:
        inferred_props, inferred_req = _infer_json_schema_from_callable(fn)
        props_dict = inferred_props
        req_tuple = tuple(required) if required is not None else inferred_req
    else:
        props_dict = {str(k): dict(v) for k, v in properties.items()}
        req_tuple = tuple(required or ())

    sig = inspect.signature(fn)
    accepts_single_dict = (
        len(sig.parameters) == 1
        and next(iter(sig.parameters.values())).name in {"args", "arguments", "payload"}
        and properties is not None
    )

    def _handler(args: dict[str, Any]) -> dict[str, Any]:
        out = fn(args) if accepts_single_dict else fn(**args)
        if isinstance(out, Mapping):
            return dict(out)
        return {"status": "ok", "result": out}

    return ToolDefinition(
        name=tool_name,
        description=tool_desc,
        properties=props_dict,
        required=req_tuple,
        handler=_handler,
        terminal=terminal,
    )


def agent_tool(
    *,
    name: str | None = None,
    description: str | None = None,
    properties: Mapping[str, Any] | None = None,
    required: Sequence[str] | None = None,
    terminal: bool = False,
) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Decorator marking a Python function for automatic discovery by `load_external_tools`."""

    def _decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
        defn = make_callable_tool(
            fn,
            name=name,
            description=description,
            properties=properties,
            required=required,
            terminal=terminal,
        )
        setattr(fn, "__agent_tool_definition__", defn)
        return fn

    return _decorator


def make_http_webhook_tool(
    name: str,
    *,
    url: str,
    description: str,
    properties: Mapping[str, Any],
    required: Sequence[str] = (),
    method: str = "POST",
    headers: Mapping[str, str] | None = None,
    timeout_seconds: int = 30,
) -> ToolDefinition:
    """Expose an external REST/HTTP service (LIMS, structure scorer, webhook) as a native LLM tool."""
    import urllib.request

    def _handler(args: dict[str, Any]) -> dict[str, Any]:
        body = json.dumps(args, ensure_ascii=False).encode("utf-8")
        req_headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if headers:
            req_headers.update({str(k): str(v) for k, v in headers.items()})
        req = urllib.request.Request(url, data=body, headers=req_headers, method=method.upper())
        with urllib.request.urlopen(req, timeout=timeout_seconds) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            try:
                parsed = json.loads(raw)
                return (
                    dict(parsed)
                    if isinstance(parsed, Mapping)
                    else {"status": "ok", "data": parsed}
                )
            except json.JSONDecodeError:
                return {"status": "ok", "http_status": resp.status, "text": raw[:4000]}

    return ToolDefinition(
        name=name,
        description=description,
        properties={str(k): dict(v) for k, v in properties.items()},
        required=tuple(required),
        handler=_handler,
    )


class ToolExtensionRegistry:
    """Registry passed to external plugin modules via `register_tools(registry)`."""

    def __init__(self) -> None:
        self.tools: list[ToolDefinition] = []

    def register(self, tool: ToolDefinition) -> ToolDefinition:
        self.tools.append(tool)
        return tool

    def definitions(self) -> tuple[ToolDefinition, ...]:
        return tuple(self.tools)

    def tool(
        self,
        *,
        name: str | None = None,
        description: str | None = None,
        properties: Mapping[str, Any] | None = None,
        required: Sequence[str] | None = None,
        terminal: bool = False,
    ) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        def _decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
            self.register_function(
                fn,
                name=name,
                description=description,
                properties=properties,
                required=required,
                terminal=terminal,
            )
            return fn

        return _decorator

    def register_function(
        self,
        fn: Callable[..., Any],
        *,
        name: str | None = None,
        description: str | None = None,
        properties: Mapping[str, Any] | None = None,
        required: Sequence[str] | None = None,
        terminal: bool = False,
    ) -> ToolDefinition:
        defn = make_callable_tool(
            fn,
            name=name,
            description=description,
            properties=properties,
            required=required,
            terminal=terminal,
        )
        self.tools.append(defn)
        return defn

    def register_webhook(
        self,
        name: str,
        *,
        url: str,
        description: str,
        properties: Mapping[str, Any],
        required: Sequence[str] = (),
        method: str = "POST",
        headers: Mapping[str, str] | None = None,
    ) -> ToolDefinition:
        defn = make_http_webhook_tool(
            name,
            url=url,
            description=description,
            properties=properties,
            required=required,
            method=method,
            headers=headers,
        )
        self.tools.append(defn)
        return defn


def load_external_tools(specs: Sequence[str | Path] | None) -> list[ToolDefinition]:
    """Load external ToolDefinitions from file paths (`./my_plugin.py[:symbol]`) or module names."""
    import importlib
    import importlib.util

    if not specs:
        return []
    loaded: list[ToolDefinition] = []
    for raw_spec in specs:
        spec_str = str(raw_spec).strip()
        if not spec_str:
            continue
        attr_name: str | None = None
        if ":" in spec_str and not Path(spec_str).exists():
            mod_part, attr_name = spec_str.rsplit(":", 1)
        else:
            mod_part = spec_str

        cand_path = Path(mod_part).expanduser()
        if cand_path.is_file():
            mod_spec = importlib.util.spec_from_file_location(
                f"agentic_tph_ext_{cand_path.stem}_{len(loaded)}",
                cand_path.resolve(),
            )
            if mod_spec is None or mod_spec.loader is None:
                raise ImportError(f"Cannot load tool plugin from {cand_path}")
            module = importlib.util.module_from_spec(mod_spec)
            mod_spec.loader.exec_module(module)
        else:
            module = importlib.import_module(mod_part)

        registry = ToolExtensionRegistry()
        if attr_name:
            target = getattr(module, attr_name)
            if isinstance(target, ToolDefinition):
                loaded.append(target)
            elif callable(target):
                res = (
                    target(registry)
                    if len(_infer_json_schema_from_callable(target)[0]) == 1
                    and "registry" in getattr(target, "__code__", ()).co_varnames
                    else target()
                )
                if isinstance(res, Sequence):
                    for item in res:
                        loaded.append(
                            item if isinstance(item, ToolDefinition) else make_callable_tool(item)
                        )
                elif isinstance(res, ToolDefinition):
                    loaded.append(res)
                loaded.extend(registry.tools)
            elif isinstance(target, Sequence):
                for item in target:
                    loaded.append(
                        item if isinstance(item, ToolDefinition) else make_callable_tool(item)
                    )
            continue

        if hasattr(module, "register_tools") and callable(module.register_tools):
            module.register_tools(registry)
            loaded.extend(registry.tools)
        if hasattr(module, "AGENT_TOOLS"):
            for item in getattr(module, "AGENT_TOOLS"):
                loaded.append(
                    item if isinstance(item, ToolDefinition) else make_callable_tool(item)
                )
        for obj in vars(module).values():
            defn = getattr(obj, "__agent_tool_definition__", None)
            if isinstance(defn, ToolDefinition) and defn not in loaded:
                loaded.append(defn)
    return loaded
