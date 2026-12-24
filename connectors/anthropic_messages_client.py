"""Standard Anthropic Messages API client (`POST /messages`)."""

from __future__ import annotations

from collections.abc import Mapping
import json
from typing import Any

from . import chat_json_client as common
from .chat_json_client import (
    ChatJsonClient,
    ChatJsonConfigurationError,
    ChatJsonHTTPError,
    ChatJsonNetworkError,
    ChatJsonResponseError,
    _request_id,
)


def _convert_blocks(content: Any) -> Any:
    if not isinstance(content, list):
        return content
    out: list[dict[str, Any]] = []
    for block in content:
        if not isinstance(block, Mapping):
            continue
        if block.get("type") == "text":
            out.append({"type": "text", "text": str(block.get("text") or "")})
        elif block.get("type") == "image_url":
            url = str((block.get("image_url") or {}).get("url") or "")
            head, data = url.split(",", 1)
            media = head[5:].split(";", 1)[0]
            if not media.startswith("image/") or ";base64" not in head:
                raise ValueError("image must be a base64 data URL")
            out.append(
                {"type": "image", "source": {"type": "base64", "media_type": media, "data": data}}
            )
    return out


def _to_anthropic_payload(payload: Mapping[str, Any]) -> dict[str, Any]:
    system_parts: list[str] = []
    msgs: list[dict[str, Any]] = []
    for message in payload.get("messages") or []:
        role, content = message.get("role"), message.get("content", "")
        if role == "system":
            system_parts.append(str(content))
            continue
        if role == "tool":
            msgs.append(
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": message.get("tool_call_id"),
                            "content": str(content),
                        }
                    ],
                }
            )
            continue
        blocks = _convert_blocks(content)
        if message.get("tool_calls"):
            blocks = (
                blocks
                if isinstance(blocks, list)
                else ([{"type": "text", "text": blocks}] if blocks else [])
            )
            for call in message["tool_calls"]:
                fn = call.get("function") or {}
                args = fn.get("arguments", "{}")
                blocks.append(
                    {
                        "type": "tool_use",
                        "id": call.get("id"),
                        "name": fn.get("name"),
                        "input": json.loads(args) if isinstance(args, str) else args,
                    }
                )
        msgs.append({"role": "assistant" if role == "assistant" else "user", "content": blocks})

    req: dict[str, Any] = {
        "model": payload["model"],
        "max_tokens": int(payload.get("max_tokens") or 8192),
        "messages": msgs or [{"role": "user", "content": ""}],
    }
    if system_parts:
        req["system"] = "\n\n".join(system_parts)
    if "temperature" in payload:
        req["temperature"] = payload["temperature"]
    if payload.get("stop"):
        req["stop_sequences"] = payload["stop"]
    tools = [
        {
            "name": (fn := tool.get("function") or {})["name"],
            "description": fn.get("description", ""),
            "input_schema": fn.get("parameters") or {"type": "object", "properties": {}},
        }
        for tool in payload.get("tools") or []
    ]
    if tools:
        req["tools"] = tools
    choice = payload.get("tool_choice")
    if isinstance(choice, Mapping):
        fn_name = (choice.get("function") or {}).get("name")
        req["tool_choice"] = {"type": "tool", "name": fn_name} if fn_name else {"type": "auto"}
    elif choice == "required":
        req["tool_choice"] = {"type": "any"}
    elif choice in {"auto", "none"} and tools:
        req["tool_choice"] = {"type": choice}
    return req


class AnthropicMessagesClient(ChatJsonClient):
    """Standard Anthropic Messages API client (`POST /messages` with `x-api-key`)."""

    def _complete_body(self, payload: Mapping[str, Any]) -> Mapping[str, Any]:
        if common.requests is None:
            raise ChatJsonConfigurationError(
                "requests is required for Anthropic Messages", code="HTTP_TRANSPORT_MISSING"
            )
        data = json.dumps(
            _to_anthropic_payload(payload), ensure_ascii=False, separators=(",", ":")
        ).encode()
        self.last_request_bytes = len(data)
        try:
            resp = common.requests.post(
                f"{self.api_base.rstrip('/')}/messages",
                data=data,
                headers={
                    "x-api-key": self.api_key,
                    "anthropic-version": "2023-06-01",
                    "Content-Type": "application/json",
                },
                timeout=self.timeout,
                verify=common.certifi.where() if common.certifi else True,
            )
        except Exception as exc:
            raise ChatJsonNetworkError(
                exc,
                evidence={
                    "request_bytes": len(data),
                    "request_started_at_utc": self.last_request_started_at_utc,
                },
                secret=self.api_key,
            ) from exc
        self.last_response_received_at_utc = self._now_utc()
        try:
            body = resp.json()
        except Exception as exc:
            raise ChatJsonResponseError("CHAT_JSON_RESPONSE_NOT_JSON", code="NOT_JSON") from exc
        if resp.status_code >= 400:
            err = body.get("error", {}) if isinstance(body, Mapping) else {}
            raise ChatJsonHTTPError(
                resp.status_code,
                code=err.get("type") or err.get("code"),
                message=err.get("message"),
                request_id=_request_id(getattr(resp, "headers", {})),
                request_bytes=len(data),
                evidence={"raw_response_body": body},
                secret=self.api_key,
            )
        blocks = body.get("content") if isinstance(body, Mapping) else None
        if not isinstance(blocks, list):
            raise ChatJsonResponseError(
                "CHAT_JSON_RESPONSE_NOT_JSON",
                code="NOT_JSON",
                evidence={"raw_response_body": body},
                secret=self.api_key,
            )
        text_parts = [
            str(b.get("text") or "")
            for b in blocks
            if isinstance(b, Mapping) and b.get("type") == "text"
        ]
        calls = [
            {
                "id": b.get("id") or f"tool-{idx}",
                "type": "function",
                "function": {
                    "name": b.get("name"),
                    "arguments": json.dumps(b.get("input") or {}, ensure_ascii=False),
                },
            }
            for idx, b in enumerate(blocks)
            if isinstance(b, Mapping) and b.get("type") == "tool_use"
        ]
        usage = body.get("usage") or {}
        inp, out = int(usage.get("input_tokens") or 0), int(usage.get("output_tokens") or 0)
        msg: dict[str, Any] = {"role": "assistant", "content": "".join(text_parts)}
        if calls:
            msg["tool_calls"] = calls
        return {
            "id": body.get("id"),
            "model": body.get("model", self.model),
            "choices": [{"index": 0, "message": msg, "finish_reason": body.get("stop_reason")}],
            "usage": {"prompt_tokens": inp, "completion_tokens": out, "total_tokens": inp + out},
        }
