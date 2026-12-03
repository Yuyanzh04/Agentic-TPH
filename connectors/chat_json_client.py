"""Standard OpenAI Chat Completions JSON and tool-calling HTTP client."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from http.client import IncompleteRead
import json
import math
import os
import re
import ssl
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

try:
    import certifi
except ImportError:  # pragma: no cover
    certifi = None

try:
    import requests
except ImportError:  # pragma: no cover
    requests = None


class ChatJsonError(RuntimeError):
    """Base error for failures owned by the JSON chat connector."""

    def sanitized_record(self) -> dict[str, Any]:
        return {}


ChatJsonClientError = ChatJsonError


class ChatJsonConfigurationError(ChatJsonError):
    """The connector environment or client configuration is invalid."""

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
    """One physical HTTP transport attempt failed; the caller owns retries."""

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
    """The response was not a valid JSON-object chat completion."""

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
    """A native tool call named a tool outside the current allow-list."""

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


def _clean_error_text(value: Any, *, limit: int) -> str | None:
    text = str(value or "")
    text = "".join(" " if ord(char) < 32 or ord(char) == 127 else char for char in text)
    return text.strip()[:limit] or None


def _redact_text(value: Any, *, secret: str | None = None, limit: int = 16_384) -> str:
    text = _clean_error_text(value, limit=limit) or ""
    if secret:
        text = text.replace(secret, "[REDACTED]")
    return re.sub(r"(?i)(bearer\s+)[^\s,;}'\"]+", r"\1[REDACTED]", text)


def _redact_response_text(value: Any, *, secret: str | None = None) -> str:
    text = str(value or "")
    if secret:
        text = text.replace(secret, "[REDACTED]")
    return re.sub(r"(?i)(bearer\s+)[^\s,;}'\"]+", r"\1[REDACTED]", text)


def _sanitize_value(
    value: Any, *, secret: str | None = None, key: str | None = None, preserve_text: bool = False
) -> Any:
    key_name = (key or "").casefold()
    preserve_text = preserve_text or key_name in {"raw_response_body", "parsed_response"}
    if any(marker in key_name for marker in ("authorization", "api_key", "access_token", "secret")):
        return "[REDACTED]"
    if isinstance(value, Mapping):
        return {
            str(name): _sanitize_value(
                item, secret=secret, key=str(name), preserve_text=preserve_text
            )
            for name, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [_sanitize_value(item, secret=secret, preserve_text=preserve_text) for item in value]
    if isinstance(value, str):
        if preserve_text or key_name in {
            "raw_response_text",
            "fence_prefix_text",
            "fence_suffix_text",
            "non_json_outer_text",
        }:
            return _redact_response_text(value, secret=secret)
        return _redact_text(value, secret=secret)
    return value


def _retry_after_seconds(headers: Any) -> float | None:
    if not isinstance(headers, Mapping):
        return None
    raw = headers.get("Retry-After")
    if raw is None:
        return None
    try:
        delay = float(raw)
    except (TypeError, ValueError):
        try:
            target = parsedate_to_datetime(str(raw))
            if target.tzinfo is None:
                target = target.replace(tzinfo=timezone.utc)
            delay = (target - datetime.now(timezone.utc)).total_seconds()
        except (TypeError, ValueError, OverflowError):
            return None
    if not math.isfinite(delay):
        return None
    return min(60.0, max(0.0, delay))


def _error_parts(value: Any) -> tuple[str | None, str | None]:
    if not isinstance(value, Mapping):
        return None, None
    nested = value.get("error")
    error = nested if isinstance(nested, Mapping) else value
    code = _clean_error_text(error.get("code") or error.get("type"), limit=200)
    message = _clean_error_text(error.get("message"), limit=1000)
    return code, message


class _JsonContentError(ValueError):
    def __init__(self, reason: str) -> None:
        self.reason = reason
        super().__init__(reason)


_JSON_FENCE_OPEN = re.compile(r"```[ \t]*json[ \t]*(?:\r?\n|(?=\{)|$)", re.IGNORECASE)


def _parse_json_object_content(raw_response_text: str) -> tuple[Any, dict[str, Any]]:
    stripped = raw_response_text.strip()
    try:
        return json.loads(stripped), {
            "mode": "strict_json",
            "non_json_outer_text": "",
        }
    except (TypeError, json.JSONDecodeError):
        pass

    begin, end = "<|begin_of_box|>", "<|end_of_box|>"
    if stripped.startswith(begin) and stripped.endswith(end):
        inner = stripped[len(begin) : -len(end)].strip()
        try:
            return json.loads(inner), {
                "mode": "answer_box",
                "non_json_outer_text": stripped[: len(begin)] + stripped[-len(end) :],
            }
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
    fenced_text = raw_response_text[opening.end() : closing].strip()
    try:
        parsed = json.loads(fenced_text)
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


EnvironmentGroup = tuple[str, str, str, str, str]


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

            try:
                timeout = int(values.get(timeout_key, "300"))
            except (TypeError, ValueError) as exc:
                raise ChatJsonConfigurationError(
                    "CHAT_JSON_TIMEOUT_INVALID", code="TIMEOUT_INVALID"
                ) from exc
            return load_llm_client(
                custom_spec,
                model=str(values.get(model_key, "")).strip(),
                timeout=timeout,
                source=source,
            )
        base, key, model = (
            str(values.get(name, "")).strip() for name in (base_key, key_key, model_key)
        )
        if base and key and model:
            try:
                timeout = int(values.get(timeout_key, "300"))
            except (TypeError, ValueError) as exc:
                raise ChatJsonConfigurationError(
                    "CHAT_JSON_TIMEOUT_INVALID", code="TIMEOUT_INVALID"
                ) from exc
            protocol_key = prefix + "_API_PROTOCOL"
            protocol = str(values.get(protocol_key, "openai_chat_completions")).strip().casefold()
            if protocol == "anthropic_messages":
                from .anthropic_messages_client import AnthropicMessagesClient

                client_type = AnthropicMessagesClient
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
                timeout=timeout,
                source=source,
            )
    raise ChatJsonConfigurationError("CHAT_JSON_NOT_CONFIGURED", code="NOT_CONFIGURED")


def _parse_native_tool_arguments(raw_arguments: str) -> tuple[Any, dict[str, Any] | None]:
    """Parse native JSON function arguments."""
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
            "json_decode_error": {
                "message": exc.msg,
                "position": exc.pos,
                "line": exc.lineno,
                "column": exc.colno,
            },
            "valid_json_prefix_characters": end,
            "ignored_suffix_characters": 1,
            "ignored_suffix_codepoint": ord("}"),
        }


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
        """Send one raw chat/messages request without JSON-object post-parsing."""
        return self._complete_body(payload)

    def complete_payload(self, payload: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
        """Execute a chat/tool wire payload and return `(parsed_output, evidence)`."""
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
        options: dict[str, Any] = {}
        if reasoning_effort is not None:
            options["reasoning_effort"] = reasoning_effort
        if thinking is not None:
            options["thinking"] = dict(thinking)
        if max_tokens is not None:
            options["max_tokens"] = max_tokens
        payload = {
            **options,
            "model": self.model,
            "temperature": 0,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }
        return self._complete_json_payload(payload)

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
        options: dict[str, Any] = {}
        if thinking is not None:
            options["thinking"] = dict(thinking)
        if reasoning_effort is not None:
            options["reasoning_effort"] = reasoning_effort
        if max_tokens is not None:
            options["max_tokens"] = max_tokens
        parsed = self._complete_json_payload(
            {
                **options,
                "model": self.model,
                "messages": [dict(message) for message in messages],
                "tools": [dict(tool) for tool in tools],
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
        options: dict[str, Any] = {}
        if enable_thinking is not None:
            options["enable_thinking"] = enable_thinking
        if thinking is not None:
            options["thinking"] = dict(thinking)
        if max_tokens is not None:
            options["max_tokens"] = max_tokens
        payload = {
            **options,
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
        try:
            return self._complete_json_payload(payload)
        finally:
            self.last_evidence.setdefault("request_options", dict(options))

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
        for index, image in enumerate(images):
            data_url = str(image.get("data_url") or "")
            if not data_url.startswith("data:image/"):
                raise ValueError("each image requires an inline image data URL")
            content.extend(
                [
                    {"type": "text", "text": json.dumps({"image_index": index})},
                    {"type": "image_url", "image_url": {"url": data_url}},
                ]
            )
        options: dict[str, Any] = {}
        if thinking is not None:
            options["thinking"] = dict(thinking)
        if enable_thinking is not None:
            options["enable_thinking"] = enable_thinking
        if max_tokens is not None:
            options["max_tokens"] = max_tokens
        try:
            return self._complete_json_payload(
                {
                    **options,
                    "model": self.model,
                    "temperature": 0,
                    "messages": [
                        {"role": "system", "content": system},
                        {"role": "user", "content": content},
                    ],
                }
            )
        finally:
            self.last_evidence.setdefault("request_options", dict(options))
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
            evidence = {
                "request_bytes": self.last_request_bytes,
                "request_started_at_utc": self.last_request_started_at_utc,
                "response_received_at_utc": None,
            }
            network_error = ChatJsonNetworkError(exc, evidence=evidence, secret=self.api_key)
            self.last_evidence = network_error.sanitized_record()
            raise network_error from exc

    def complete_json_with_evidence(
        self,
        *,
        system: str,
        user: str,
        thinking: Mapping[str, Any] | None = None,
        max_tokens: int | None = None,
        reasoning_effort: str | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        options: dict[str, Any] = {}
        if reasoning_effort is not None:
            options["reasoning_effort"] = reasoning_effort
        if thinking is not None:
            options["thinking"] = dict(thinking)
        if max_tokens is not None:
            options["max_tokens"] = max_tokens
        parsed = self.complete_json(system=system, user=user, **options)
        return parsed, dict(self.last_evidence)

    @staticmethod
    def _now_utc() -> str:
        return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")

    def _context(self) -> ssl.SSLContext:
        if certifi is not None:
            return ssl.create_default_context(cafile=certifi.where())
        return ssl.create_default_context()

    def _completion_headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

    def _complete_body(self, payload: Mapping[str, Any]) -> Mapping[str, Any]:
        if self.last_request_started_at_utc is None:
            self.last_request_started_at_utc = self._now_utc()
        encoded_request = json.dumps(
            dict(payload), ensure_ascii=False, separators=(",", ":")
        ).encode("utf-8")
        request_bytes = len(encoded_request)
        self.last_request_bytes = request_bytes
        if requests is not None:
            try:
                response = requests.post(
                    f"{self.api_base}/chat/completions",
                    data=encoded_request,
                    headers=self._completion_headers(),
                    timeout=self.timeout,
                    verify=certifi.where() if certifi is not None else True,
                    **({"stream": True} if payload.get("stream") else {}),
                )
                self.last_response_received_at_utc = self._now_utc()
                if response.status_code >= 400:
                    try:
                        error_value = response.json()
                    except Exception:
                        error_value = {}
                    error_code, error_message = _error_parts(error_value)
                    headers = getattr(response, "headers", {})
                    request_id = (
                        headers.get("x-request-id") or headers.get("request-id")
                        if isinstance(headers, Mapping)
                        else None
                    )
                    raise ChatJsonHTTPError(
                        response.status_code,
                        code=error_code,
                        message=_redact_text(error_message, secret=self.api_key, limit=1000),
                        request_id=request_id,
                        request_bytes=request_bytes,
                        evidence={
                            "request_started_at_utc": self.last_request_started_at_utc,
                            "response_received_at_utc": self.last_response_received_at_utc,
                            "raw_response_body": error_value,
                        },
                        secret=self.api_key,
                    )
                try:
                    candidate = (
                        self._read_chat_stream(response)
                        if payload.get("stream")
                        else response.json()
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
                        "request_bytes": request_bytes,
                        "request_started_at_utc": self.last_request_started_at_utc,
                        "response_received_at_utc": None,
                    },
                    secret=self.api_key,
                ) from exc
        if payload.get("stream"):
            raise ChatJsonConfigurationError(
                "Streaming chat requires requests", code="STREAM_TRANSPORT_MISSING"
            )
        return self._complete_json_urllib(encoded_request)

    @staticmethod
    def _read_chat_stream(response):
        body = {"choices": [], "usage": {}}
        message = {"role": "assistant", "content": ""}
        calls = {}
        finish = None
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
                    function = item.get("function", {})
                    call["function"]["name"] += function.get("name") or ""
                    call["function"]["arguments"] += function.get("arguments") or ""
                finish = choice.get("finish_reason") or finish
        response.close()
        if finish is None:
            raise ValueError("chat stream ended without a finish reason")
        if calls:
            message["tool_calls"] = [calls[i] for i in sorted(calls)]
        body["choices"] = [{"index": 0, "message": message, "finish_reason": finish}]
        return body

    def _complete_json_urllib(self, payload: Mapping[str, Any] | bytes) -> Mapping[str, Any]:
        encoded_request = (
            payload
            if isinstance(payload, bytes)
            else json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        )
        self.last_request_bytes = len(encoded_request)
        if self.last_request_started_at_utc is None:
            self.last_request_started_at_utc = self._now_utc()
        request = Request(
            f"{self.api_base}/chat/completions",
            data=encoded_request,
            headers=self._completion_headers(),
            method="POST",
        )
        try:
            with urlopen(request, timeout=self.timeout, context=self._context()) as response:
                raw = response.read()
            self.last_response_received_at_utc = self._now_utc()
        except HTTPError as exc:
            try:
                raw_error = exc.read(8192)
                error_value = json.loads(raw_error.decode("utf-8", errors="replace"))
            except (ValueError, TypeError):
                error_value = {}
            error_code, error_message = _error_parts(error_value)
            headers = getattr(exc, "headers", {})
            request_id = (
                headers.get("x-request-id") or headers.get("request-id")
                if isinstance(headers, Mapping)
                else None
            )
            self.last_response_received_at_utc = self._now_utc()
            error_evidence = {
                "request_started_at_utc": self.last_request_started_at_utc,
                "response_received_at_utc": self.last_response_received_at_utc,
                "raw_response_body": error_value,
            }
            retry_after = _retry_after_seconds(headers)
            if retry_after is not None:
                error_evidence["retry_after_seconds"] = retry_after
            raise ChatJsonHTTPError(
                exc.code,
                code=error_code,
                message=_redact_text(error_message, secret=self.api_key, limit=1000),
                request_id=request_id,
                request_bytes=len(encoded_request),
                evidence=error_evidence,
                secret=self.api_key,
            ) from exc
        except (IncompleteRead, URLError, TimeoutError, OSError) as exc:
            raise ChatJsonNetworkError(
                exc,
                evidence={
                    "request_bytes": len(encoded_request),
                    "request_started_at_utc": self.last_request_started_at_utc,
                    "response_received_at_utc": None,
                },
                secret=self.api_key,
            ) from exc
        try:
            candidate = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, TypeError, json.JSONDecodeError) as exc:
            raise ChatJsonResponseError(
                "CHAT_JSON_RESPONSE_NOT_JSON",
                code="NOT_JSON",
                evidence={
                    "request_started_at_utc": self.last_request_started_at_utc,
                    "response_received_at_utc": self.last_response_received_at_utc,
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

    def _parse_body(
        self,
        body: Mapping[str, Any],
        *,
        tool_names: set[str] | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        usage = body.get("usage")
        usage = dict(usage) if isinstance(usage, Mapping) else {}
        response_id = body.get("id")
        common_evidence = {
            "usage": usage,
            "response_id": response_id,
            "request_started_at_utc": self.last_request_started_at_utc,
            "response_received_at_utc": self.last_response_received_at_utc,
        }
        tool_argument_repairs: list[dict[str, Any]] = []
        try:
            choices = body["choices"]
            if not isinstance(choices, list) or not choices:
                raise KeyError("choices")
            if not isinstance(choices[0], Mapping):
                raise TypeError("choice must be an object")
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
                            name,
                            sorted(tool_names),
                            evidence={
                                "raw_response_body": dict(body),
                                **common_evidence,
                            },
                            secret=self.api_key,
                        )
                    raw_arguments = call["function"]["arguments"]
                    arguments, repair = _parse_native_tool_arguments(raw_arguments)
                    if repair is not None:
                        tool_argument_repairs.append(
                            {
                                "tool_call_index": len(parsed_calls),
                                "tool_name": name,
                                "tool_call_id": call.get("id"),
                                **repair,
                            }
                        )
                    if not call.get("id") or not isinstance(arguments, dict):
                        raise ValueError("invalid requested tool call")
                    parsed_calls.append(
                        {"tool_name": name, "arguments": arguments, "tool_call_id": call["id"]}
                    )
                content = json.dumps(
                    parsed_calls[0] if len(parsed_calls) == 1 else {"tool_calls": parsed_calls}
                )
            else:
                content = message["content"]
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            raise ChatJsonResponseError(
                "CHAT_JSON_RESPONSE_NOT_JSON",
                code="NOT_JSON",
                evidence={
                    "raw_response_body": dict(body),
                    **common_evidence,
                },
                secret=self.api_key,
            ) from exc
        if isinstance(content, list):
            content = "".join(
                str(item.get("text") or "") for item in content if isinstance(item, Mapping)
            )
        raw_response_text = str(content)
        try:
            parsed, response_text_transport = _parse_json_object_content(raw_response_text)
        except _JsonContentError as exc:
            raise ChatJsonResponseError(
                "CHAT_JSON_RESPONSE_NOT_JSON",
                code="NOT_JSON",
                evidence={
                    "raw_response_text": raw_response_text,
                    "raw_response_body": dict(body),
                    "json_transport_error": exc.reason,
                    **common_evidence,
                },
                secret=self.api_key,
            ) from exc
        if not isinstance(parsed, dict):
            raise ChatJsonResponseError(
                "CHAT_JSON_RESPONSE_NOT_OBJECT",
                code="NOT_OBJECT",
                evidence={
                    "raw_response_text": raw_response_text,
                    "raw_response_body": dict(body),
                    "response_text_transport": response_text_transport,
                    **common_evidence,
                },
                secret=self.api_key,
            )
        response_created_at_utc = None
        created = body.get("created")
        if isinstance(created, (int, float)) and not isinstance(created, bool):
            response_created_at_utc = (
                datetime.fromtimestamp(created, tz=timezone.utc).isoformat().replace("+00:00", "Z")
            )
        evidence = {
            "provider_source": self.source,
            "model": body.get("model") or self.model,
            "usage": usage,
            "response_keys": sorted(parsed),
            "response_id": body.get("id"),
            "response_created_at_utc": response_created_at_utc,
            "request_started_at_utc": self.last_request_started_at_utc,
            "response_received_at_utc": self.last_response_received_at_utc,
            "system_fingerprint": body.get("system_fingerprint"),
            "finish_reason": choices[0].get("finish_reason")
            if isinstance(choices[0], Mapping)
            else None,
            "raw_response_body": dict(body),
            **({"tool_argument_repairs": tool_argument_repairs} if tool_argument_repairs else {}),
            "raw_response_text": message.get("content") if tool_names else raw_response_text,
            "response_text_transport": response_text_transport,
            "parsed_response": parsed,
        }
        return parsed, _sanitize_value(evidence, secret=self.api_key)
