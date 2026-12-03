"""Pluggable LLM completion function and client protocol for Agentic-TPH.

Provides a lightweight, transport-agnostic callable interface so callers can
supply any custom Python completion function, SDK client, or local model server.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import importlib
import inspect
import json
from typing import Any, Protocol, runtime_checkable

from .chat_json_client import (
    ChatJsonClient,
    ChatJsonConfigurationError,
    ChatJsonNetworkError,
    ChatJsonResponseError,
)

CompletionCallable = Callable[[Mapping[str, Any]], Mapping[str, Any]]


@runtime_checkable
class LLMClient(Protocol):
    """Minimal structural protocol satisfied by all Agentic-TPH model clients."""

    api_base: str
    model: str
    timeout: int | float
    source: str

    def is_configured(self) -> bool: ...

    def complete_json(
        self,
        *,
        system: str,
        user: str,
        thinking: Mapping[str, Any] | None = None,
        max_tokens: int | None = None,
        reasoning_effort: str | None = None,
    ) -> dict[str, Any]: ...

    def complete_tool_call_with_evidence(
        self,
        *,
        messages: Sequence[Mapping[str, Any]],
        tools: Sequence[Mapping[str, Any]],
        reasoning_effort: str | None = None,
        max_tokens: int | None = None,
        thinking: Mapping[str, Any] | None = None,
        tool_choice: str | Mapping[str, Any] = "auto",
    ) -> tuple[dict[str, Any], dict[str, Any]]: ...


class FunctionLLMClient(ChatJsonClient):
    """Adapter turning any ``(payload) -> response_dict`` function into an ``LLMClient``."""

    def __init__(
        self,
        completion_fn: CompletionCallable,
        *,
        model: str = "custom-model",
        api_base: str = "custom://function",
        timeout: int = 300,
        source: str = "custom_function",
    ) -> None:
        if not callable(completion_fn):
            raise TypeError("completion_fn must be callable")
        super().__init__(
            api_base=api_base,
            api_key="function-interface",
            model=model or "custom-model",
            timeout=timeout,
            source=source,
        )
        self._completion_fn = completion_fn

    def is_configured(self) -> bool:
        return callable(self._completion_fn) and bool(self.model)

    def complete_raw(self, *, payload: Mapping[str, Any]) -> Mapping[str, Any]:
        return self._complete_body(payload)

    def _complete_body(self, payload: Mapping[str, Any]) -> Mapping[str, Any]:
        if self.last_request_started_at_utc is None:
            self.last_request_started_at_utc = self._now_utc()
        request_copy = dict(payload)
        request_bytes = len(str(request_copy).encode("utf-8"))
        self.last_request_bytes = request_bytes
        try:
            response = self._completion_fn(request_copy)
        except ChatJsonResponseError:
            raise
        except Exception as exc:
            raise ChatJsonNetworkError(
                exc,
                evidence={
                    "request_bytes": request_bytes,
                    "request_started_at_utc": self.last_request_started_at_utc,
                    "response_received_at_utc": None,
                },
            ) from exc
        self.last_response_received_at_utc = self._now_utc()
        if not isinstance(response, Mapping):
            raise ChatJsonResponseError(
                "CHAT_JSON_RESPONSE_NOT_JSON",
                code="NOT_JSON",
                evidence={
                    "request_started_at_utc": self.last_request_started_at_utc,
                    "response_received_at_utc": self.last_response_received_at_utc,
                },
            )
        return response


def _flatten_message_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, Mapping) and item.get("type") == "text":
                parts.append(str(item.get("text") or ""))
        return "\n".join(parts)
    return str(content or "")


class ProtocolLLMClientAdapter(ChatJsonClient):
    """Bridges any standalone ``LLMClient`` implementation to full wire-payload callers.

    Allows custom classes implementing only the public ``LLMClient`` protocol
    (without subclassing ``ChatJsonClient`` or exposing private attributes) to run
    seamlessly across Curator (`ModelBackend`), Trainer, and Recommender.
    """

    def __init__(
        self, inner: Any, *, model: str = "", timeout: int = 300, source: str = ""
    ) -> None:
        resolved_model = str(model or getattr(inner, "model", "") or "custom-model")
        resolved_base = str(getattr(inner, "api_base", "") or "custom://protocol")
        resolved_timeout = int(getattr(inner, "timeout", timeout) or timeout)
        resolved_source = str(source or getattr(inner, "source", "") or "custom_protocol")
        super().__init__(
            api_base=resolved_base,
            api_key="protocol-interface",
            model=resolved_model,
            timeout=resolved_timeout,
            source=resolved_source,
        )
        self._inner = inner

    def is_configured(self) -> bool:
        checker = getattr(self._inner, "is_configured", None)
        return bool(checker()) if callable(checker) else True

    def complete_json(
        self,
        *,
        system: str,
        user: str,
        thinking: Mapping[str, Any] | None = None,
        max_tokens: int | None = None,
        reasoning_effort: str | None = None,
    ) -> dict[str, Any]:
        return dict(
            self._inner.complete_json(
                system=system,
                user=user,
                thinking=thinking,
                max_tokens=max_tokens,
                reasoning_effort=reasoning_effort,
            )
        )

    def complete_tool_call_with_evidence(
        self,
        *,
        messages: Sequence[Mapping[str, Any]],
        tools: Sequence[Mapping[str, Any]],
        reasoning_effort: str | None = None,
        max_tokens: int | None = None,
        thinking: Mapping[str, Any] | None = None,
        tool_choice: str | Mapping[str, Any] = "auto",
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        parsed, evidence = self._inner.complete_tool_call_with_evidence(
            messages=messages,
            tools=tools,
            reasoning_effort=reasoning_effort,
            max_tokens=max_tokens,
            thinking=thinking,
            tool_choice=tool_choice,
        )
        self.last_evidence = dict(evidence or {})
        self.last_usage = dict(self.last_evidence.get("usage") or {})
        return dict(parsed), dict(self.last_evidence)

    def _complete_body(self, payload: Mapping[str, Any]) -> Mapping[str, Any]:
        raw_fn = getattr(self._inner, "complete_raw", None)
        if callable(raw_fn):
            return raw_fn(payload=payload)
        tools = payload.get("tools") or []
        messages = list(payload.get("messages") or [])
        if tools:
            parsed, evidence = self._inner.complete_tool_call_with_evidence(
                messages=messages,
                tools=tools,
                reasoning_effort=payload.get("reasoning_effort"),
                max_tokens=payload.get("max_tokens"),
                thinking=payload.get("thinking"),
                tool_choice=payload.get("tool_choice", "auto"),
            )
            calls_in = parsed.get("tool_calls") if "tool_calls" in parsed else [parsed]
            wire_calls = [
                {
                    "id": str(c.get("tool_call_id") or f"call_{idx + 1}"),
                    "type": "function",
                    "function": {
                        "name": c["tool_name"],
                        "arguments": json.dumps(c.get("arguments") or {}, ensure_ascii=False),
                    },
                }
                for idx, c in enumerate(calls_in)
            ]
            return {
                "id": (evidence or {}).get("response_id") or "protocol-tool-1",
                "model": (evidence or {}).get("model") or self.model,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "", "tool_calls": wire_calls},
                        "finish_reason": (evidence or {}).get("finish_reason") or "tool_calls",
                    }
                ],
                "usage": dict((evidence or {}).get("usage") or {}),
            }
        sys_parts = [
            _flatten_message_text(m.get("content")) for m in messages if m.get("role") == "system"
        ]
        usr_parts = [
            _flatten_message_text(m.get("content")) for m in messages if m.get("role") != "system"
        ]
        parsed_json = self._inner.complete_json(
            system="\n\n".join(p for p in sys_parts if p),
            user="\n\n".join(p for p in usr_parts if p),
            thinking=payload.get("thinking"),
            max_tokens=payload.get("max_tokens"),
            reasoning_effort=payload.get("reasoning_effort"),
        )
        ev = getattr(self._inner, "last_evidence", None)
        ev_dict = dict(ev) if isinstance(ev, Mapping) else {}
        return {
            "id": ev_dict.get("response_id") or "protocol-json-1",
            "model": ev_dict.get("model") or self.model,
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": json.dumps(parsed_json, ensure_ascii=False),
                    },
                    "finish_reason": ev_dict.get("finish_reason") or "stop",
                }
            ],
            "usage": dict(ev_dict.get("usage") or {}),
        }


def _wrap_if_protocol_only(target: Any, *, model: str, timeout: int, source: str) -> ChatJsonClient:
    if isinstance(target, ChatJsonClient):
        if model and getattr(target, "model", "") in {"", "custom-model"}:
            target.model = model
        return target
    if hasattr(target, "complete_payload") and hasattr(target, "_complete_json_payload"):
        if model and getattr(target, "model", "") in {"", "custom-model"}:
            target.model = model
        return target  # type: ignore[return-value]
    return ProtocolLLMClientAdapter(target, model=model, timeout=timeout, source=source)


def _accepts_zero_positional_args(fn: Callable[..., Any]) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    positional = [
        p
        for p in sig.parameters.values()
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    if not positional:
        return not any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in sig.parameters.values())
    return all(p.default is not inspect.Parameter.empty for p in positional)


def load_llm_client(
    spec: str,
    *,
    model: str = "",
    timeout: int = 300,
    source: str = "custom_function",
) -> ChatJsonClient:
    """Load a custom LLM client or completion function from ``module:attribute``."""
    cleaned = str(spec or "").strip()
    if ":" not in cleaned:
        raise ChatJsonConfigurationError(
            f"Invalid LLM client spec {cleaned!r}; expected 'package.module:callable_or_class'.",
            code="INVALID_CLIENT_SPEC",
        )
    module_name, attr_name = cleaned.split(":", 1)
    if not module_name or not attr_name:
        raise ChatJsonConfigurationError(
            f"Invalid LLM client spec {cleaned!r}; expected 'package.module:callable_or_class'.",
            code="INVALID_CLIENT_SPEC",
        )
    try:
        module = importlib.import_module(module_name)
        target = getattr(module, attr_name)
    except Exception as exc:
        raise ChatJsonConfigurationError(
            f"Cannot import LLM client {cleaned!r}: {exc}",
            code="INVALID_CLIENT_SPEC",
        ) from exc

    if isinstance(target, type):
        instance = target()
        if isinstance(instance, ChatJsonClient) or isinstance(instance, LLMClient):
            return _wrap_if_protocol_only(instance, model=model, timeout=timeout, source=source)
        if callable(instance):
            return FunctionLLMClient(
                instance, model=model or "custom-model", timeout=timeout, source=source
            )
        raise ChatJsonConfigurationError(
            f"Class {cleaned!r} did not produce a valid LLMClient or callable.",
            code="INVALID_CLIENT_SPEC",
        )

    if isinstance(target, ChatJsonClient) or isinstance(target, LLMClient):
        return _wrap_if_protocol_only(target, model=model, timeout=timeout, source=source)

    if callable(target):
        if _accepts_zero_positional_args(target):
            produced = target()
            if isinstance(produced, ChatJsonClient) or isinstance(produced, LLMClient):
                return _wrap_if_protocol_only(produced, model=model, timeout=timeout, source=source)
            if callable(produced):
                return FunctionLLMClient(
                    produced, model=model or "custom-model", timeout=timeout, source=source
                )
        return FunctionLLMClient(
            target,
            model=model or "custom-model",
            timeout=timeout,
            source=source,
        )

    raise ChatJsonConfigurationError(
        f"Attribute {cleaned!r} is neither an LLMClient nor a completion callable.",
        code="INVALID_CLIENT_SPEC",
    )


__all__ = [
    "CompletionCallable",
    "FunctionLLMClient",
    "LLMClient",
    "ProtocolLLMClientAdapter",
    "load_llm_client",
]
