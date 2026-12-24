"""Standard OpenAI Chat Completions JSON and tool-calling HTTP client."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
import json
import os
import re
from typing import Any

try:
    import certifi
except ImportError:  # pragma: no cover
    certifi = None

try:
    import requests
except ImportError:  # pragma: no cover
    requests = None

_BEARER_RE = re.compile(r"(?i)(bearer\s+)[^\s,;}'\"]+")
_SECRET_KEYS = ("authorization", "api_key", "access_token", "secret")
_PRESERVE_KEYS = frozenset(
    {
        "raw_response_body",
        "parsed_response",
        "raw_response_text",
        "fence_prefix_text",
        "fence_suffix_text",
        "non_json_outer_text",
    }
)
_JSON_FENCE_OPEN = re.compile(r"```[ \t]*json[ \t]*(?:\r?\n|(?=\{)|$)", re.IGNORECASE)


def _clean_error_text(value: Any, *, limit: int) -> str | None:
    text = "".join(" " if ord(c) < 32 or ord(c) == 127 else c for c in str(value or ""))
    return text.strip()[:limit] or None


def _redact_text(
    value: Any, *, secret: str | None = None, limit: int = 16_384, preserve: bool = False
) -> str:
    text = str(value or "") if preserve else (_clean_error_text(value, limit=limit) or "")
    if secret:
        text = text.replace(secret, "[REDACTED]")
    return _BEARER_RE.sub(r"\1[REDACTED]", text)


def _sanitize_value(
    value: Any, *, secret: str | None = None, key: str | None = None, preserve_text: bool = False
) -> Any:
    key_name = (key or "").casefold()
    if any(marker in key_name for marker in _SECRET_KEYS):
        return "[REDACTED]"
    keep = preserve_text or key_name in {"raw_response_body", "parsed_response"}
    if isinstance(value, Mapping):
        return {
            str(k): _sanitize_value(v, secret=secret, key=str(k), preserve_text=keep)
            for k, v in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [_sanitize_value(v, secret=secret, preserve_text=keep) for v in value]
    if isinstance(value, str):
        return _redact_text(value, secret=secret, preserve=keep or key_name in _PRESERVE_KEYS)
    return value


def _error_parts(value: Any) -> tuple[str | None, str | None]:
    if not isinstance(value, Mapping):
        return None, None
    err = value.get("error") if isinstance(value.get("error"), Mapping) else value
    return (
        _clean_error_text(err.get("code") or err.get("type"), limit=200),
        _clean_error_text(err.get("message"), limit=1000),
    )


def _request_id(headers: Any) -> str | None:
    if not isinstance(headers, Mapping):
        return None
    return headers.get("x-request-id") or headers.get("request-id")


def _extract_options(
    *,
    thinking: Mapping[str, Any] | None = None,
    max_tokens: int | None = None,
    reasoning_effort: str | None = None,
    enable_thinking: bool | None = None,
) -> dict[str, Any]:
    opts: dict[str, Any] = {}
    if thinking is not None:
        opts["thinking"] = dict(thinking)
    if max_tokens is not None:
        opts["max_tokens"] = max_tokens
    if reasoning_effort is not None:
        opts["reasoning_effort"] = reasoning_effort
    if enable_thinking is not None:
        opts["enable_thinking"] = enable_thinking
    return opts


class ChatJsonError(RuntimeError):
    """Base error for failures owned by the JSON chat connector."""

    def sanitized_record(self) -> dict[str, Any]:
        return {}


ChatJsonClientError = ChatJsonError


class ChatJsonConfigurationError(ChatJsonError):
    """Invalid connector environment or client configuration."""

    def __init__(self, message: str, *, code: str) -> None:
        self.code = code
        super().__init__(message)


class ChatJsonHTTPError(ChatJsonError):
    """HTTP failure with bounded, credential-free transport evidence."""

    def __init__(
        self,
        status_code: int,
        *,
        code: str | None = None,
        message: str | None = None,
        request_id: str | None = None,
        request_bytes: int | None = None,
        evidence: Mapping[str, Any] | None = None,
        secret: str | None = None,
    ) -> None:
        self.status_code = int(status_code)
        self.code = (
            _clean_error_text(code or f"HTTP_{self.status_code}", limit=200)
            or f"HTTP_{self.status_code}"
        )
        self.provider_message = (
            _redact_text(message or "HTTP error", secret=secret, limit=1000) or "HTTP error"
        )
        self.request_id = _clean_error_text(request_id, limit=300)
        self.request_bytes = int(request_bytes or 0)
        self.evidence = _sanitize_value(dict(evidence or {}), secret=secret)
        super().__init__(f"CHAT_JSON_HTTP_ERROR status={self.status_code}")

    def sanitized_record(self) -> dict[str, Any]:
        return {
            "error_code": self.code,
            "error_message": self.provider_message,
            "http_status": self.status_code,
            "provider_request_id": self.request_id,
            "request_bytes": self.request_bytes,
            **self.evidence,
        }


class ChatJsonNetworkError(ChatJsonError):
    """Single HTTP transport attempt failure; retries belong to the caller."""

    def __init__(
        self,
        error: BaseException | str,
        *,
        evidence: Mapping[str, Any] | None = None,
        secret: str | None = None,
    ) -> None:
        self.error_type = type(error).__name__ if isinstance(error, BaseException) else str(error)
        self.evidence = _sanitize_value(dict(evidence or {}), secret=secret)
        super().__init__(f"CHAT_JSON_NETWORK_ERROR type={self.error_type}")

    def sanitized_record(self) -> dict[str, Any]:
        return {"error_code": "NETWORK_ERROR", **self.evidence}


class ChatJsonResponseError(ChatJsonError):
    """Response was not a valid JSON-object chat completion."""

    def __init__(
        self,
        message: str,
        *,
        code: str,
        evidence: Mapping[str, Any] | None = None,
        secret: str | None = None,
    ) -> None:
        self.code = code
        self.evidence = _sanitize_value(dict(evidence or {}), secret=secret)
        super().__init__(message)

    def sanitized_record(self) -> dict[str, Any]:
        return {
            "error_code": self.code,
            "error_message": _redact_text(str(self), limit=1000),
            **self.evidence,
        }


class ChatJsonUnsupportedToolError(ChatJsonError):
    """Native tool call named a tool outside the current allow-list."""

    def __init__(
        self,
        requested_tool: Any,
        allowed_tools: Sequence[str],
        *,
        evidence: Mapping[str, Any] | None = None,
        secret: str | None = None,
    ) -> None:
        self.code = "UNSUPPORTED_TOOL"
        self.secret = secret
        self.requested_tool = _clean_error_text(requested_tool, limit=120) or "<missing>"
        self.allowed_tools = sorted(
            filter(None, (_clean_error_text(name, limit=120) for name in allowed_tools))
        )
        self.evidence = _sanitize_value(dict(evidence or {}), secret=secret)
        allowed_text = ", ".join(self.allowed_tools) or "(none)"
        super().__init__(
            f"CHAT_JSON_UNSUPPORTED_TOOL: requested {self.requested_tool!r} is not enabled "
            f"for this call. Available tools: {allowed_text}"
        )

    def sanitized_record(self) -> dict[str, Any]:
        return {
            "error_code": self.code,
            "error_message": _redact_text(str(self), secret=self.secret, limit=1000),
            "requested_tool": self.requested_tool,
            "allowed_tools": list(self.allowed_tools),
            **self.evidence,
        }


class _JsonContentError(ValueError):
    def __init__(self, reason: str) -> None:
        self.reason = reason
        super().__init__(reason)


def _parse_json_object_content(raw_response_text: str) -> tuple[Any, dict[str, Any]]:
    stripped = raw_response_text.strip()
    try:
        return json.loads(stripped), {"mode": "strict_json", "non_json_outer_text": ""}
    except (TypeError, json.JSONDecodeError):
        pass

    begin, end = "<|begin_of_box|>", "<|end_of_box|>"
    if stripped.startswith(begin) and stripped.endswith(end):
        inner = stripped[len(begin) : -len(end)].strip()
        try:
            return json.loads(inner), {"mode": "answer_box", "non_json_outer_text": begin + end}
        except (TypeError, json.JSONDecodeError):
            raise _JsonContentError("invalid_answer_box_json") from None

    openings = list(_JSON_FENCE_OPEN.finditer(raw_response_text))
    fence_count = raw_response_text.count("```")
    if len(openings) == 1 and fence_count == 1:
        raise _JsonContentError("incomplete_json_fence")
    if len(openings) != 1 or fence_count != 2:
        raise _JsonContentError("multiple_or_missing_json_fence")

    opening = openings[0]
    closing = raw_response_text.find("```", opening.end())
    if closing < 0:
        raise _JsonContentError("incomplete_json_fence")
    try:
        parsed = json.loads(raw_response_text[opening.end() : closing].strip())
    except (TypeError, json.JSONDecodeError):
        raise _JsonContentError("invalid_fenced_json") from None
    prefix = raw_response_text[: opening.start()]
    suffix = raw_response_text[closing + 3 :]
    return parsed, {
        "mode": "json_fence",
        "fence_prefix_text": prefix,
        "fence_suffix_text": suffix,
        "non_json_outer_text": prefix + suffix,
    }


def _parse_native_tool_arguments(raw_arguments: str) -> tuple[Any, dict[str, Any] | None]:
    if not raw_arguments:
        return {}, None
    try:
        return json.loads(raw_arguments), None
    except json.JSONDecodeError as exc:
        if exc.msg != "Extra data":
            raise
        try:
            parsed, end = json.JSONDecoder().raw_decode(raw_arguments)
        except json.JSONDecodeError:
            raise exc
        if not isinstance(parsed, dict) or exc.pos != end or raw_arguments[end:] != "}":
            raise
        return parsed, {
            "repair": "single_redundant_closing_brace",
            "valid_json_prefix_characters": end,
            "ignored_suffix_characters": 1,
        }


EnvironmentGroup = tuple[str, str, str, str, str]


def _parse_timeout(values: Mapping[str, str], key: str) -> int:
    try:
        return int(values.get(key, "300"))
    except (TypeError, ValueError) as exc:
        raise ChatJsonConfigurationError(
            "CHAT_JSON_TIMEOUT_INVALID", code="TIMEOUT_INVALID"
        ) from exc


def client_from_environ(
    groups: Sequence[EnvironmentGroup],
    environ: Mapping[str, str] | None = None,
) -> "ChatJsonClient":
    """Select the first configured environment group or custom `*_LLM_CLIENT`."""
    values = os.environ if environ is None else environ
    for source, base_key, key_key, model_key, timeout_key in groups:
        prefix = base_key.removesuffix("_API_BASE")
        custom_spec = str(values.get(prefix + "_LLM_CLIENT", "")).strip()
        if custom_spec:
            from .llm_client import load_llm_client

            return load_llm_client(
                custom_spec,
                model=str(values.get(model_key, "")).strip(),
                timeout=_parse_timeout(values, timeout_key),
                source=source,
            )
        base, key, model = (
            str(values.get(name, "")).strip() for name in (base_key, key_key, model_key)
        )
        if not (base and key and model):
            continue
        protocol = (
            str(values.get(prefix + "_API_PROTOCOL", "openai_chat_completions")).strip().casefold()
        )
        if protocol == "anthropic_messages":
            from .anthropic_messages_client import AnthropicMessagesClient

            client_type: type[ChatJsonClient] = AnthropicMessagesClient
        elif protocol in {"openai_chat_completions", "openai"}:
            client_type = ChatJsonClient
        else:
            raise ChatJsonConfigurationError(
                "CHAT_JSON_PROTOCOL_UNSUPPORTED", code="PROTOCOL_UNSUPPORTED"
            )
        return client_type(
            api_base=base,
            api_key=key,
            model=model,
            timeout=_parse_timeout(values, timeout_key),
            source=source,
        )
    raise ChatJsonConfigurationError("CHAT_JSON_NOT_CONFIGURED", code="NOT_CONFIGURED")


class ChatJsonClient:
    """Standard OpenAI Chat Completions (`POST /chat/completions`) client."""

    def __init__(
        self,
        *,
        api_base: str,
        api_key: str,
        model: str,
        timeout: int = 300,
        source: str = "",
    ) -> None:
        self.api_base = api_base.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.timeout = timeout
        self.source = source
        self.last_usage: dict[str, Any] = {}
        self.last_evidence: dict[str, Any] = {}
        self.last_request_bytes = 0
        self.last_request_started_at_utc: str | None = None
        self.last_response_received_at_utc: str | None = None

    def is_configured(self) -> bool:
        return bool(self.api_base and self.api_key and self.model)

    def complete_raw(self, *, payload: Mapping[str, Any]) -> Mapping[str, Any]:
        return self._complete_body(payload)

    def complete_payload(self, payload: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
        parsed = self._complete_json_payload(payload)
        return parsed, dict(self.last_evidence or {})

    def complete_json(
        self,
        *,
        system: str,
        user: str,
        thinking: Mapping[str, Any] | None = None,
        max_tokens: int | None = None,
        reasoning_effort: str | None = None,
    ) -> dict[str, Any]:
        opts = _extract_options(
            thinking=thinking, max_tokens=max_tokens, reasoning_effort=reasoning_effort
        )
        return self._complete_json_payload(
            {
                **opts,
                "model": self.model,
                "temperature": 0,
                "response_format": {"type": "json_object"},
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
            }
        )

    def complete_json_with_evidence(
        self,
        *,
        system: str,
        user: str,
        thinking: Mapping[str, Any] | None = None,
        max_tokens: int | None = None,
        reasoning_effort: str | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        parsed = self.complete_json(
            system=system,
            user=user,
            thinking=thinking,
            max_tokens=max_tokens,
            reasoning_effort=reasoning_effort,
        )
        return parsed, dict(self.last_evidence)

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
        opts = _extract_options(
            thinking=thinking, max_tokens=max_tokens, reasoning_effort=reasoning_effort
        )
        parsed = self._complete_json_payload(
            {
                **opts,
                "model": self.model,
                "messages": [dict(m) for m in messages],
                "tools": [dict(t) for t in tools],
                "tool_choice": dict(tool_choice)
                if isinstance(tool_choice, Mapping)
                else tool_choice,
                "parallel_tool_calls": False,
            }
        )
        return parsed, dict(self.last_evidence)

    def complete_json_with_image(
        self,
        *,
        system: str,
        user: str,
        image_data_url: str,
        thinking: Mapping[str, Any] | None = None,
        max_tokens: int | None = None,
        enable_thinking: bool | None = None,
    ) -> dict[str, Any]:
        if not str(image_data_url).startswith("data:image/"):
            raise ValueError("image_data_url must be an inline image data URL")
        opts = _extract_options(
            thinking=thinking, max_tokens=max_tokens, enable_thinking=enable_thinking
        )
        try:
            return self._complete_json_payload(
                {
                    **opts,
                    "model": self.model,
                    "temperature": 0,
                    "messages": [
                        {"role": "system", "content": system},
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": user},
                                {"type": "image_url", "image_url": {"url": image_data_url}},
                            ],
                        },
                    ],
                }
            )
        finally:
            self.last_evidence.setdefault("request_options", dict(opts))

    def complete_json_with_images(
        self,
        *,
        system: str,
        user: str,
        images: Sequence[Mapping[str, Any]],
        thinking: Mapping[str, Any] | None = None,
        max_tokens: int | None = None,
        enable_thinking: bool | None = None,
    ) -> dict[str, Any]:
        if not images:
            raise ValueError("images must be non-empty")
        content: list[dict[str, Any]] = [{"type": "text", "text": user}]
        for idx, image in enumerate(images):
            data_url = str(image.get("data_url") or "")
            if not data_url.startswith("data:image/"):
                raise ValueError("each image requires an inline image data URL")
            content.extend(
                [
                    {"type": "text", "text": json.dumps({"image_index": idx})},
                    {"type": "image_url", "image_url": {"url": data_url}},
                ]
            )
        opts = _extract_options(
            thinking=thinking, max_tokens=max_tokens, enable_thinking=enable_thinking
        )
        try:
            return self._complete_json_payload(
                {
                    **opts,
                    "model": self.model,
                    "temperature": 0,
                    "messages": [
                        {"role": "system", "content": system},
                        {"role": "user", "content": content},
                    ],
                }
            )
        finally:
            self.last_evidence.setdefault("request_options", dict(opts))
            self.last_evidence.setdefault("image_count", len(images))

    def _complete_json_payload(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        self.last_request_started_at_utc = self._now_utc()
        self.last_response_received_at_utc = None
        self.last_usage = {}
        self.last_evidence = {}
        try:
            body = self._complete_body(payload)
            if self.last_response_received_at_utc is None:
                self.last_response_received_at_utc = self._now_utc()
            tool_names = {tool["function"]["name"] for tool in payload.get("tools") or []}
            parsed, evidence = self._parse_body(body, tool_names=tool_names)
            evidence["request_bytes"] = self.last_request_bytes
            self.last_usage = dict(evidence["usage"])
            self.last_evidence = _sanitize_value(evidence, secret=self.api_key)
            return parsed
        except ChatJsonError as exc:
            if (
                not isinstance(exc, ChatJsonNetworkError)
                and self.last_response_received_at_utc is None
            ):
                self.last_response_received_at_utc = self._now_utc()
            evidence = dict(exc.sanitized_record())
            evidence.setdefault("request_bytes", self.last_request_bytes)
            evidence.setdefault("request_started_at_utc", self.last_request_started_at_utc)
            evidence.setdefault("response_received_at_utc", self.last_response_received_at_utc)
            self.last_usage = dict(evidence.get("usage") or {})
            self.last_evidence = _sanitize_value(evidence, secret=self.api_key)
            raise
        except Exception as exc:
            err = ChatJsonNetworkError(
                exc,
                evidence={
                    "request_bytes": self.last_request_bytes,
                    "request_started_at_utc": self.last_request_started_at_utc,
                    "response_received_at_utc": None,
                },
                secret=self.api_key,
            )
            self.last_evidence = err.sanitized_record()
            raise err from exc

    @staticmethod
    def _now_utc() -> str:
        return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")

    def _completion_headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

    def _complete_body(self, payload: Mapping[str, Any]) -> Mapping[str, Any]:
        if requests is None:
            raise ChatJsonConfigurationError("requests is required", code="HTTP_TRANSPORT_MISSING")
        if self.last_request_started_at_utc is None:
            self.last_request_started_at_utc = self._now_utc()
        encoded = json.dumps(dict(payload), ensure_ascii=False, separators=(",", ":")).encode()
        self.last_request_bytes = len(encoded)
        try:
            response = requests.post(
                f"{self.api_base}/chat/completions",
                data=encoded,
                headers=self._completion_headers(),
                timeout=self.timeout,
                verify=certifi.where() if certifi is not None else True,
                **({"stream": True} if payload.get("stream") else {}),
            )
            self.last_response_received_at_utc = self._now_utc()
            if response.status_code >= 400:
                try:
                    err_body = response.json()
                except Exception:
                    err_body = {}
                err_code, err_msg = _error_parts(err_body)
                raise ChatJsonHTTPError(
                    response.status_code,
                    code=err_code,
                    message=_redact_text(err_msg, secret=self.api_key, limit=1000),
                    request_id=_request_id(getattr(response, "headers", {})),
                    request_bytes=len(encoded),
                    evidence={
                        "request_started_at_utc": self.last_request_started_at_utc,
                        "response_received_at_utc": self.last_response_received_at_utc,
                        "raw_response_body": err_body,
                    },
                    secret=self.api_key,
                )
            try:
                candidate = (
                    self._read_chat_stream(response) if payload.get("stream") else response.json()
                )
                self.last_response_received_at_utc = self._now_utc()
            except Exception as exc:
                raise ChatJsonResponseError(
                    "CHAT_JSON_RESPONSE_NOT_JSON",
                    code="NOT_JSON",
                    evidence={
                        "request_started_at_utc": self.last_request_started_at_utc,
                        "response_received_at_utc": self.last_response_received_at_utc,
                        "response_decode_error": _redact_text(
                            str(exc), secret=self.api_key, limit=1000
                        ),
                    },
                ) from exc
            if not isinstance(candidate, Mapping):
                raise ChatJsonResponseError(
                    "CHAT_JSON_RESPONSE_NOT_JSON",
                    code="NOT_JSON",
                    evidence={
                        "request_started_at_utc": self.last_request_started_at_utc,
                        "response_received_at_utc": self.last_response_received_at_utc,
                    },
                )
            return candidate
        except ChatJsonError:
            raise
        except Exception as exc:
            raise ChatJsonNetworkError(
                exc,
                evidence={
                    "request_bytes": len(encoded),
                    "request_started_at_utc": self.last_request_started_at_utc,
                    "response_received_at_utc": None,
                },
                secret=self.api_key,
            ) from exc

    @staticmethod
    def _read_chat_stream(response: Any) -> dict[str, Any]:
        body: dict[str, Any] = {"choices": [], "usage": {}}
        message: dict[str, Any] = {"role": "assistant", "content": ""}
        calls: dict[int, dict[str, Any]] = {}
        finish: str | None = None
        for line in response.iter_lines():
            if not line or not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                break
            chunk = json.loads(data)
            if chunk.get("error"):
                raise ValueError(
                    "chat stream returned an error: "
                    + json.dumps(chunk["error"], ensure_ascii=False)
                )
            for key in ("id", "model", "created"):
                if key in chunk:
                    body[key] = chunk[key]
            if chunk.get("usage"):
                body["usage"] = chunk["usage"]
            for choice in chunk.get("choices", []):
                if choice.get("index", 0) != 0:
                    continue
                delta = choice.get("delta", {})
                if delta.get("content"):
                    message["content"] += delta["content"]
                for item in delta.get("tool_calls", []):
                    call = calls.setdefault(
                        item["index"],
                        {"id": "", "type": "function", "function": {"name": "", "arguments": ""}},
                    )
                    if item.get("id"):
                        call["id"] = item["id"]
                    fn = item.get("function", {})
                    call["function"]["name"] += fn.get("name") or ""
                    call["function"]["arguments"] += fn.get("arguments") or ""
                finish = choice.get("finish_reason") or finish
        response.close()
        if finish is None:
            raise ValueError("chat stream ended without a finish reason")
        if calls:
            message["tool_calls"] = [calls[i] for i in sorted(calls)]
        body["choices"] = [{"index": 0, "message": message, "finish_reason": finish}]
        return body

    def _parse_body(
        self,
        body: Mapping[str, Any],
        *,
        tool_names: set[str] | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        usage = dict(body["usage"]) if isinstance(body.get("usage"), Mapping) else {}
        base_ev = {
            "usage": usage,
            "response_id": body.get("id"),
            "request_started_at_utc": self.last_request_started_at_utc,
            "response_received_at_utc": self.last_response_received_at_utc,
            "raw_response_body": dict(body),
        }
        repairs: list[dict[str, Any]] = []
        try:
            choices = body["choices"]
            if not isinstance(choices, list) or not choices or not isinstance(choices[0], Mapping):
                raise KeyError("choices")
            message = choices[0]["message"]
            if tool_names:
                calls = message.get("tool_calls") or []
                if not isinstance(calls, list) or not calls:
                    raise ValueError("expected requested tool calls")
                parsed_calls = []
                for call in calls:
                    name = call["function"]["name"]
                    if not isinstance(name, str) or name not in tool_names:
                        raise ChatJsonUnsupportedToolError(
                            name, sorted(tool_names), evidence=base_ev, secret=self.api_key
                        )
                    args, repair = _parse_native_tool_arguments(call["function"]["arguments"])
                    if repair is not None:
                        repairs.append(
                            {
                                "tool_call_index": len(parsed_calls),
                                "tool_name": name,
                                "tool_call_id": call.get("id"),
                                **repair,
                            }
                        )
                    if not call.get("id") or not isinstance(args, dict):
                        raise ValueError("invalid requested tool call")
                    parsed_calls.append(
                        {"tool_name": name, "arguments": args, "tool_call_id": call["id"]}
                    )
                content: Any = json.dumps(
                    parsed_calls[0] if len(parsed_calls) == 1 else {"tool_calls": parsed_calls}
                )
            else:
                content = message["content"]
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            raise ChatJsonResponseError(
                "CHAT_JSON_RESPONSE_NOT_JSON",
                code="NOT_JSON",
                evidence=base_ev,
                secret=self.api_key,
            ) from exc

        if isinstance(content, list):
            content = "".join(
                str(item.get("text") or "") for item in content if isinstance(item, Mapping)
            )
        raw_text = str(content)
        try:
            parsed, text_transport = _parse_json_object_content(raw_text)
        except _JsonContentError as exc:
            raise ChatJsonResponseError(
                "CHAT_JSON_RESPONSE_NOT_JSON",
                code="NOT_JSON",
                evidence={
                    **base_ev,
                    "raw_response_text": raw_text,
                    "json_transport_error": exc.reason,
                },
                secret=self.api_key,
            ) from exc
        if not isinstance(parsed, dict):
            raise ChatJsonResponseError(
                "CHAT_JSON_RESPONSE_NOT_OBJECT",
                code="NOT_OBJECT",
                evidence={
                    **base_ev,
                    "raw_response_text": raw_text,
                    "response_text_transport": text_transport,
                },
                secret=self.api_key,
            )
        created = body.get("created")
        created_utc = (
            datetime.fromtimestamp(created, tz=timezone.utc).isoformat().replace("+00:00", "Z")
            if isinstance(created, (int, float)) and not isinstance(created, bool)
            else None
        )
        evidence: dict[str, Any] = {
            **base_ev,
            "provider_source": self.source,
            "model": body.get("model") or self.model,
            "response_keys": sorted(parsed),
            "response_created_at_utc": created_utc,
            "system_fingerprint": body.get("system_fingerprint"),
            "finish_reason": choices[0].get("finish_reason"),
            "raw_response_text": message.get("content") if tool_names else raw_text,
            "response_text_transport": text_transport,
            "parsed_response": parsed,
        }
        if repairs:
            evidence["tool_argument_repairs"] = repairs
        return parsed, _sanitize_value(evidence, secret=self.api_key)
