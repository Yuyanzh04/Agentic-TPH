"""Standard Anthropic Messages API client (`POST /messages`)."""

from __future__ import annotations

from collections.abc import Mapping
import json
from urllib.parse import urlsplit, urlunsplit

from . import chat_json_client as common
from .chat_json_client import (
    ChatJsonClient,
    ChatJsonHTTPError,
    ChatJsonNetworkError,
    ChatJsonResponseError,
)


def _url(base: str) -> str:
    parsed = urlsplit(base.rstrip("/"))
    return urlunsplit((parsed.scheme, parsed.netloc, parsed.path.rstrip("/") + "/messages", "", ""))


def _blocks(content):
    if not isinstance(content, list):
        return content
    out = []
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
                {
                    "type": "image",
                    "source": {"type": "base64", "media_type": media, "data": data},
                }
            )
    return out


def _payload(payload):
    system_parts = []
    msgs = []
    for message in payload.get("messages") or []:
        role = message.get("role")
        content = message.get("content", "")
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
        blocks = _blocks(content)
        if message.get("tool_calls"):
            if not isinstance(blocks, list):
                blocks = [{"type": "text", "text": blocks}] if blocks else []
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

    req = {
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
    tools = []
    for tool in payload.get("tools") or []:
        fn = tool.get("function") or {}
        tools.append(
            {
                "name": fn["name"],
                "description": fn.get("description", ""),
                "input_schema": fn.get("parameters") or {"type": "object", "properties": {}},
            }
        )
    if tools:
        req["tools"] = tools
    choice = payload.get("tool_choice")
    if isinstance(choice, Mapping):
        fn = choice.get("function") or {}
        req["tool_choice"] = (
            {"type": "tool", "name": fn["name"]} if fn.get("name") else {"type": "auto"}
        )
    elif choice == "required":
        req["tool_choice"] = {"type": "any"}
    elif choice in {"auto", "none"} and tools:
        req["tool_choice"] = {"type": choice}
    return req


class AnthropicMessagesClient(ChatJsonClient):
    """Standard Anthropic Messages API client (`POST /messages` with `x-api-key`)."""

    def _complete_body(self, payload):
        if common.requests is None:
            raise RuntimeError("requests is required for Anthropic Messages")
        data = json.dumps(_payload(payload), ensure_ascii=False, separators=(",", ":")).encode()
        self.last_request_bytes = len(data)
        try:
            resp = common.requests.post(
                _url(self.api_base),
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
            headers = getattr(resp, "headers", {})
            raise ChatJsonHTTPError(
                resp.status_code,
                code=err.get("type") or err.get("code"),
                message=err.get("message"),
                request_id=headers.get("request-id") or headers.get("x-request-id"),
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
        text_parts = []
        calls = []
        for idx, item in enumerate(blocks):
            if not isinstance(item, Mapping):
                continue
            if item.get("type") == "text":
                text_parts.append(str(item.get("text") or ""))
            elif item.get("type") == "tool_use":
                calls.append(
                    {
                        "id": item.get("id") or f"tool-{idx}",
                        "type": "function",
                        "function": {
                            "name": item.get("name"),
                            "arguments": json.dumps(item.get("input") or {}, ensure_ascii=False),
                        },
                    }
                )
        usage = body.get("usage") or {}
        inp = int(usage.get("input_tokens") or 0)
        out = int(usage.get("output_tokens") or 0)
        msg = {"role": "assistant", "content": "".join(text_parts)}
        if calls:
            msg["tool_calls"] = calls
        return {
            "id": body.get("id"),
            "model": body.get("model", self.model),
            "choices": [
                {
                    "index": 0,
                    "message": msg,
                    "finish_reason": body.get("stop_reason"),
                }
            ],
            "usage": {
                "prompt_tokens": inp,
                "completion_tokens": out,
                "total_tokens": inp + out,
            },
        }
