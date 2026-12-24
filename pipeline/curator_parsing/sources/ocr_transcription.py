"""Provider-neutral OCR transcription from original pixels.

The adapter deliberately keeps OCR output separate from native source text.
It stores the task, raw provider response, source-image lineage, and a
terminal ledger event before returning a model-facing ``ocr_derived`` unit.
The production adapter can build the existing configured visual client, while
callers may inject any object implementing ``transcribe``.  Offline validation
can supply such a provider without changing the production transport.
"""

from __future__ import annotations

import base64
import copy
import csv
import json
import mimetypes
import os
import re
import shutil
import subprocess
import time
from threading import RLock
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Protocol, Sequence
from urllib.parse import urlsplit, urlunsplit


SCHEMA_VERSION = 1
_CACHE_LOCK = RLock()
_VISUAL_TYPES = frozenset({"visual_render", "image_region", "image", "figure"})


class OcrProvider(Protocol):
    """A provider supplied by the host; one call receives one original image."""

    def transcribe(
        self,
        *,
        image_path: Path,
        task: Mapping[str, Any],
        source_unit: Mapping[str, Any],
    ) -> Any: ...


class OcrTranscriptionError(RuntimeError):
    """A provider failure after the request has been journaled."""


class OcrProviderError(OcrTranscriptionError):
    """Provider failure with credential-free transport evidence."""

    def __init__(self, message: str, *, evidence: Mapping[str, Any] | None = None) -> None:
        super().__init__(message)
        self.evidence = dict(evidence or {})


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _jsonable(value: Any) -> Any:
    try:
        json.dumps(value, ensure_ascii=False)
        return value
    except TypeError:
        if isinstance(value, Mapping):
            return {str(key): _jsonable(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [_jsonable(item) for item in value]
        return str(value)


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(_jsonable(value), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _append_jsonl(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with _CACHE_LOCK:
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(_jsonable(dict(value)), ensure_ascii=False) + "\n")


def _visual_path(unit: Mapping[str, Any]) -> Path:
    path = str(unit.get("content_path") or "").strip()
    if not path:
        raise OcrTranscriptionError("visual source unit has no content_path")
    resolved = Path(path).expanduser()
    if not resolved.is_file() or resolved.is_symlink():
        raise OcrTranscriptionError(f"visual source content_path is not a regular file: {path}")
    return resolved.resolve()


def _source_summary(unit: Mapping[str, Any], image_path: Path) -> dict[str, Any]:
    locator = unit.get("locator") if isinstance(unit.get("locator"), Mapping) else {}
    return {
        "source_unit_id": str(unit.get("unit_id") or ""),
        "article_id": unit.get("article_id"),
        "asset_id": unit.get("asset_id") or locator.get("asset_id"),
        "object_id": unit.get("object_id") or locator.get("object_id"),
        "locator": _jsonable(dict(locator)),
        "content_path": str(image_path),
        "source_role": unit.get("source_role"),
        "provenance_role": unit.get("provenance_role"),
        "source_format": unit.get("source_format") or locator.get("source_format"),
    }


def _positive_int(value: Any, default: int | None = None) -> int | None:
    if value is None:
        return default
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        raise OcrTranscriptionError("OCR max_tokens must be a positive integer") from None
    if parsed <= 0:
        raise OcrTranscriptionError("OCR max_tokens must be a positive integer")
    return parsed


def _prompt_label(task: Mapping[str, Any]) -> str:
    return "Table Recognition:" if "table" in str(task.get("kind") or "").casefold() else "OCR:"


def _provider_output_limit(
    task: Mapping[str, Any],
    provider: Any = None,
) -> int | None:
    explicit = _positive_int(task.get("max_tokens"))
    if explicit is not None:
        return explicit
    del provider
    return None


def _request_options(
    task: Mapping[str, Any],
    provider: Any = None,
) -> dict[str, Any]:
    """Return only non-secret options that affect the OCR wire request."""

    options = {
        "prompt_label": _prompt_label(task),
        "temperature": 0,
        "stream": False,
    }
    max_tokens = _provider_output_limit(task, provider)
    if max_tokens is not None:
        options["max_tokens"] = max_tokens
    return options


def _safe_endpoint(value: Any) -> str | None:
    """Keep endpoint identity while dropping query, fragment and credentials."""

    text = str(value or "").strip()
    if not text:
        return None
    parts = urlsplit(text)
    if not parts.scheme or not parts.hostname:
        return text.split("?", 1)[0].split("#", 1)[0]
    try:
        port = f":{parts.port}" if parts.port is not None else ""
    except ValueError:
        port = ""
    netloc = f"{parts.hostname}{port}"
    return urlunsplit((parts.scheme, netloc, parts.path.rstrip("/"), "", ""))


def _provider_identity(provider: Any) -> dict[str, Any]:
    """Return a credential-free identity for cache separation.

    Injected providers are separated by their importable class.  Configured
    providers additionally expose the non-secret client endpoint/model/source;
    API keys and arbitrary object representations are never included.
    """

    provider_type = type(provider)
    identity: dict[str, Any] = {
        "provider_class": f"{provider_type.__module__}.{provider_type.__qualname__}",
    }
    client = getattr(provider, "client", None)
    if client is not None:
        client_type = type(client)
        identity["client_class"] = f"{client_type.__module__}.{client_type.__qualname__}"
    for label, obj in (("provider", provider), ("client", client)):
        if obj is None:
            continue
        for attr in ("model", "source", "version"):
            value = getattr(obj, attr, None)
            if isinstance(value, (str, int, float, bool)) and str(value):
                identity[f"{label}_{attr}"] = value
        endpoint = _safe_endpoint(getattr(obj, "api_base", None) or getattr(obj, "base_url", None))
        if endpoint:
            identity[f"{label}_endpoint"] = endpoint
    declared = getattr(provider, "ocr_cache_identity", None)
    if isinstance(declared, (str, int, float, bool)) and str(declared):
        identity["declared_identity"] = declared
    elif isinstance(declared, Mapping):
        # Only accept a small non-secret whitelist from an injected provider.
        safe = {}
        for key in ("name", "version", "model", "endpoint", "language", "psm", "oem"):
            if key in declared:
                value = declared[key]
                safe[key] = _safe_endpoint(value) if key == "endpoint" else _jsonable(value)
        if safe:
            identity["declared_identity"] = safe
    return _jsonable(identity)


def _cache_key(
    unit: Mapping[str, Any],
    image_path: Path,
    task: Mapping[str, Any],
    provider: Any,
) -> str:
    """Return a source/provider/options key without hashing source material."""

    stat = image_path.stat()

    return json.dumps(
        {
            "source_unit_id": str(unit.get("unit_id") or ""),
            "content_path": str(image_path),
            "content_size": int(stat.st_size),
            "content_mtime_ns": int(stat.st_mtime_ns),
            "locator": _jsonable(unit.get("locator") or {}),
            "task": _jsonable(dict(task)),
            "provider": _provider_identity(provider),
            "request_options": _request_options(task, provider),
        },
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def _load_index(root: Path) -> dict[str, Any]:
    path = root / "cache_index.json"
    if not path.is_file():
        return {"schema_version": SCHEMA_VERSION, "entries": []}
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise OcrTranscriptionError(f"OCR cache index cannot be read: {path}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise OcrTranscriptionError(
            f"OCR cache index is invalid JSON: {path}: line {exc.lineno}, column {exc.colno}"
        ) from exc
    if not isinstance(value, Mapping):
        raise OcrTranscriptionError(f"OCR cache index must be a JSON object: {path}")
    if value.get("schema_version") != SCHEMA_VERSION:
        raise OcrTranscriptionError(
            f"OCR cache index schema mismatch at {path}: "
            f"expected {SCHEMA_VERSION}, got {value.get('schema_version')!r}"
        )
    entries = value.get("entries")
    if not isinstance(entries, list):
        raise OcrTranscriptionError(f"OCR cache index entries must be a list: {path}")
    for index, entry in enumerate(entries):
        if not isinstance(entry, Mapping):
            raise OcrTranscriptionError(f"OCR cache index entry {index} is not an object: {path}")
        for field in ("cache_key", "provider_call_id", "call_dir"):
            if not isinstance(entry.get(field), str) or not str(entry[field]).strip():
                raise OcrTranscriptionError(
                    f"OCR cache index entry {index} has invalid {field!r}: {path}"
                )
    return {"schema_version": SCHEMA_VERSION, "entries": list(entries)}


def _next_call_dir(root: Path, index: Mapping[str, Any]) -> tuple[str, Path]:
    numbers: list[int] = []
    for entry in index.get("entries") or []:
        if isinstance(entry, Mapping):
            match = re.fullmatch(r"ocr-call-(\d+)", str(entry.get("provider_call_id") or ""))
            if match:
                numbers.append(int(match.group(1)))
    calls_root = root / "calls"
    if calls_root.exists() and not calls_root.is_dir():
        raise OcrTranscriptionError(f"OCR cache calls path is not a directory: {calls_root}")
    if calls_root.is_dir():
        try:
            children = list(calls_root.iterdir())
        except OSError as exc:
            raise OcrTranscriptionError(
                f"OCR cache calls directory cannot be read: {calls_root}: {exc}"
            ) from exc
        for child in children:
            match = re.fullmatch(r"ocr-call-(\d+)", child.name)
            if match:
                numbers.append(int(match.group(1)))
    number = max(numbers, default=0) + 1
    while (calls_root / f"ocr-call-{number:04d}").exists():
        number += 1
    call_id = f"ocr-call-{number:04d}"
    return call_id, calls_root / call_id


def _find_cached(root: Path, index: Mapping[str, Any], key: str) -> Mapping[str, Any] | None:
    for entry in index.get("entries") or []:
        if not isinstance(entry, Mapping) or entry.get("cache_key") != key:
            continue
        call_dir = root / str(entry.get("call_dir") or "")
        normalized = call_dir / "normalized_unit.json"
        manifest = call_dir / "manifest.json"
        raw = call_dir / "raw_response.json"
        missing = [str(path) for path in (normalized, manifest, raw) if not path.is_file()]
        if missing:
            raise OcrTranscriptionError(
                f"OCR cache entry {entry.get('provider_call_id')!r} is incomplete; missing {missing}"
            )
        try:
            value = json.loads(normalized.read_text(encoding="utf-8"))
        except OSError as exc:
            raise OcrTranscriptionError(
                f"OCR normalized cache cannot be read: {normalized}: {exc}"
            ) from exc
        except json.JSONDecodeError as exc:
            raise OcrTranscriptionError(
                f"OCR normalized cache is invalid JSON: {normalized}: line {exc.lineno}, column {exc.colno}"
            ) from exc
        if not isinstance(value, Mapping):
            raise OcrTranscriptionError(f"OCR normalized cache must be a JSON object: {normalized}")
        if value.get("schema_version") != SCHEMA_VERSION:
            raise OcrTranscriptionError(
                f"OCR normalized cache schema mismatch at {normalized}: "
                f"expected {SCHEMA_VERSION}, got {value.get('schema_version')!r}"
            )
        if not str(value.get("unit_id") or "").strip():
            raise OcrTranscriptionError(f"OCR normalized cache has no unit_id: {normalized}")
        return {**dict(entry), "call_dir": call_dir, "unit": dict(value)}
    return None


def _response_evidence(response: Any, evidence: Mapping[str, Any] | None) -> dict[str, Any]:
    result = dict(evidence or {})
    if isinstance(response, Mapping):
        if response.get("model") is not None:
            result.setdefault("model", response.get("model"))
        if response.get("id") is not None:
            result.setdefault("response_id", response.get("id"))
        if response.get("usage") is not None:
            result.setdefault("usage", response.get("usage"))
        choices = response.get("choices")
        if isinstance(choices, Sequence) and choices and isinstance(choices[0], Mapping):
            result.setdefault("finish_reason", choices[0].get("finish_reason"))
    result.setdefault("cost_usd", None)
    result.setdefault("cost_status", "unknown")
    result.setdefault("execution_kind", "live_provider")
    # physical_request_count is deliberately not defaulted here.  The caller
    # sets it only after a response confirms a live request, or preserves an
    # explicit 0/None from a pre-API/unknown provider failure.
    return _jsonable(result)


def _request_accounting(
    evidence: Mapping[str, Any] | None,
    *,
    completed: bool,
) -> tuple[str, int | None, str]:
    value = dict(evidence or {})
    kind = str(value.get("execution_kind") or "live_provider")
    if bool(value.get("replayed")) or kind in {
        "saved_response_replay",
        "offline_replay",
        "cache_replay",
        "host_resume_replay",
    }:
        return kind, 0, "replay"
    if "physical_request_count" in value:
        raw_count = value.get("physical_request_count")
        if raw_count is None:
            return kind, None, str(value.get("physical_request_status") or "unknown")
        try:
            return (
                kind,
                max(0, int(raw_count)),
                str(value.get("physical_request_status") or "provider_declared"),
            )
        except (TypeError, ValueError):
            return kind, None, "unknown"
    if completed:
        return kind, 1, "confirmed_response"
    return kind, 0, "pre_api_failure"


def _physical_count(value: Any) -> int | None:
    if value is None:
        return None
    try:
        return max(0, int(value))
    except (TypeError, ValueError):
        return None


def _content_text(response: Any) -> str:
    if isinstance(response, str):
        return response
    if not isinstance(response, Mapping):
        return ""
    for key in ("text", "output_text", "transcription", "ocr"):
        value = response.get(key)
        if isinstance(value, str):
            return value
    choices = response.get("choices")
    if isinstance(choices, Sequence):
        parts: list[str] = []
        for choice in choices:
            if not isinstance(choice, Mapping):
                continue
            message = choice.get("message")
            content = message.get("content") if isinstance(message, Mapping) else choice.get("text")
            if isinstance(content, str):
                parts.append(content)
            elif isinstance(content, Sequence):
                for item in content:
                    if isinstance(item, Mapping) and isinstance(item.get("text"), str):
                        parts.append(item["text"])
        if parts:
            return "\n".join(parts)
    return ""


def _transcription_invalid_reason(response: Any, evidence: Mapping[str, Any]) -> str | None:
    """Check observable text/table syntax failures without changing OCR content."""
    text = _content_text(response)
    if isinstance(response, Mapping) and response.get("unread_regions"):
        return "unread_visual_regions"
    if evidence.get("finish_reason") == "length":
        return "finish_reason_length"
    if not text.strip():
        return "empty_content"
    # Scientific OCR transcribes labels, sequences, or values; a response
    # consisting solely of punctuation supplies no usable text.
    if not any(char.isalnum() for char in text):
        return "nontext_content"
    lines = text.splitlines()

    def cells(line):
        return re.split(r"(?<!\\)\|", line.strip().strip("|"))

    for index, line in enumerate(lines):
        if "|" not in line or not all(
            re.fullmatch(r"\s*:?-{3,}:?\s*", cell) for cell in cells(line)
        ):
            continue
        width = len(cells(line))
        if index == 0 or len(cells(lines[index - 1])) != width:
            return "markdown_table_column_mismatch"
        for row in lines[index + 1 :]:
            if not row.strip() or "|" not in row:
                break
            if len(cells(row)) != width:
                return "markdown_table_column_mismatch"
    return None


def _structured_payload(response: Any) -> Any:
    if not isinstance(response, Mapping):
        return None
    for key in ("rows", "tables", "table", "structured", "content_list"):
        if key in response:
            return _jsonable(response[key])
    return None


def _visual_data_payload(response: Any) -> Any:
    """Keep typed table fields and literal panel fields in the OCR unit."""
    if not isinstance(response, Mapping) or "unread_regions" not in response:
        return None
    payload = {
        key: response.get(key)
        for key in ("tables", "other_measurements", "other_text", "unread_regions")
    }
    if "panels" in response:
        payload["panels"] = response.get("panels")
    if "caption" in response:
        payload["caption"] = response.get("caption")
    return payload


def _invoke(
    provider: Any, image_path: Path, task: Mapping[str, Any], source_unit: Mapping[str, Any]
) -> tuple[Any, Mapping[str, Any]]:
    method = getattr(provider, "transcribe", None)
    if callable(method):
        value = method(image_path=image_path, task=task, source_unit=source_unit)
    elif callable(provider):
        value = provider(image_path=image_path, task=task, source_unit=source_unit)
    else:
        raise TypeError("OCR provider must implement transcribe(...) or be callable")
    if isinstance(value, tuple) and len(value) == 2 and isinstance(value[1], Mapping):
        return value[0], value[1]
    return value, {}


def _new_unit(
    *,
    source_unit: Mapping[str, Any],
    image_path: Path,
    task: Mapping[str, Any],
    response: Any,
    evidence: Mapping[str, Any],
    call_dir: Path,
    provider_call_id: str,
    status: str,
    error: str | None = None,
) -> dict[str, Any]:
    source_id = str(source_unit.get("unit_id") or "")
    locator = source_unit.get("locator") if isinstance(source_unit.get("locator"), Mapping) else {}
    ocr_text = _content_text(response)
    unit_locator = {
        **dict(locator),
        "char_span": [0, len(ocr_text)],
        "source_visual_unit_id": source_id,
        "source_visual_content_path": str(image_path),
        "extraction_path": "ocr_transcription",
        "ocr": True,
        "ocr_provider": evidence.get("engine") or evidence.get("model"),
        "ocr_raw_response_path": str(call_dir / "raw_response.json"),
        "ocr_task_path": str(call_dir / "task.json"),
        "ocr_manifest_path": str(call_dir / "manifest.json"),
    }
    unit: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "unit_id": f"{source_id}::ocr::{provider_call_id}",
        "source_unit_id": source_id,
        "article_id": source_unit.get("article_id"),
        "asset_id": source_unit.get("asset_id") or locator.get("asset_id"),
        "object_id": source_unit.get("object_id") or locator.get("object_id"),
        "unit_type": "ocr_transcription",
        "unit_role": "ocr_derived",
        "kind": "ocr_transcript",
        "text": ocr_text,
        "structured": _structured_payload(response),
        "visual_data": _visual_data_payload(response),
        "locator": unit_locator,
        "source_visual_unit_id": source_id,
        "source_visual_content_path": str(image_path),
        "source_role": "ocr_transcription",
        "provenance_role": "ocr_derived",
        "mechanism": "ocr_provider",
        "extraction_path": "ocr_transcription",
        "verification_status": "unresolved",
        "unresolved_detail": "OCR transcription is auxiliary and requires original-pixel verification",
        "ocr_status": status,
        "ocr_invalid_reason": evidence.get("transcription_invalid_reason"),
        "provider_call_id": provider_call_id,
        "provider_model": evidence.get("model"),
        "provider_execution_kind": evidence.get("execution_kind", "live_provider"),
        "physical_request_count": _physical_count(evidence.get("physical_request_count")),
        "physical_request_status": evidence.get("physical_request_status"),
        "usage": _jsonable(evidence.get("usage")),
        "cost_usd": evidence.get("cost_usd"),
        "cost_status": evidence.get("cost_status", "unknown"),
        "additional_provenance": [
            {
                "source_unit_ids": [source_id],
                "original_image_unit_ids": [source_id],
                "evidence_mode": "ocr_transcript",
                "mechanism": "ocr_transcription",
                "raw_response_path": str(call_dir / "raw_response.json"),
                "verification_status": "unresolved",
            }
        ],
        "ocr_derived": True,
        "ocr_engine": (response.get("engine") if isinstance(response, Mapping) else None)
        or evidence.get("engine"),
        "ocr_engine_version": (
            response.get("engine_version") if isinstance(response, Mapping) else None
        )
        or evidence.get("engine_version"),
        "ocr_tokens": _jsonable(response.get("tokens") or [])
        if isinstance(response, Mapping)
        else [],
        "ocr_token_coordinate_space": (
            response.get("token_coordinate_space") if isinstance(response, Mapping) else None
        )
        or "ocr_input_pixels",
        "ocr_token_bbox_format": (
            response.get("token_bbox_format") if isinstance(response, Mapping) else None
        )
        or "xyxy",
        "ocr_input_locator": _jsonable(dict(locator)),
    }
    if error:
        unit["ocr_error"] = error
    return unit


def transcribe_visual_unit(
    source_unit: Mapping[str, Any],
    *,
    provider: Any,
    cache_root: str | Path,
    task: Mapping[str, Any] | None = None,
    reuse_failed: bool = False,
) -> dict[str, Any]:
    """Transcribe one original image and return an independent OCR unit.

    The function never changes the visual source unit.  A successful OCR
    response is still ``verification_status=unresolved`` and keeps an exact
    ``source_visual_unit_id`` for independent image review.
    """

    unit_type = str(source_unit.get("unit_type") or source_unit.get("kind") or "").casefold()
    extraction = str(source_unit.get("extraction_path") or "").casefold()
    if extraction != "visual_render" and unit_type not in _VISUAL_TYPES:
        raise OcrTranscriptionError("OCR input must be an original-pixel visual unit")
    image_path = _visual_path(source_unit)
    task_value = dict(task or {"kind": "ocr_transcription"})
    # Root binds page context on the source unit before routing. Copy it into
    # the persisted task unless the caller supplied an explicit task value;
    # this keeps the provider prompt and the cache record on the same route.
    if "visual_context" not in task_value and "visual_context" in source_unit:
        task_value["visual_context"] = copy.deepcopy(source_unit["visual_context"])
    task_value.update(
        {"source_unit_id": str(source_unit.get("unit_id") or ""), "source_role": "original_image"}
    )
    root = Path(cache_root).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    index = _load_index(root)
    key = _cache_key(source_unit, image_path, task_value, provider)
    cached = _find_cached(root, index, key)
    if cached is not None:
        call_id = str(cached["provider_call_id"])
        cached_unit = dict(cached["unit"])
        raw = json.loads((cached["call_dir"] / "raw_response.json").read_text())
        prior = json.loads((cached["call_dir"] / "manifest.json").read_text())
        invalid_reason = _transcription_invalid_reason(raw, prior.get("response") or {})
        cached_unit["ocr_status"] = "partial" if invalid_reason else cached_unit["ocr_status"]
        cached_unit["ocr_invalid_reason"] = invalid_reason
        _append_jsonl(
            root / "provider_calls.jsonl",
            {
                "schema_version": SCHEMA_VERSION,
                "provider_call_id": call_id,
                "status": "cache_hit",
                "transcription_status": cached_unit["ocr_status"],
                "transcription_invalid_reason": invalid_reason,
                "execution_kind": "cache_hit",
                "physical_request_count": 0,
                "source_unit_id": str(source_unit.get("unit_id") or ""),
                "cache_dir": str(cached["call_dir"]),
                "cost_usd": cached["unit"].get("cost_usd"),
                "usage": cached["unit"].get("usage"),
                "observed_at": _utc_now(),
            },
        )
        return {**cached_unit, "cache_hit": True}

    with _CACHE_LOCK:
        call_id, call_dir = _next_call_dir(root, _load_index(root))
        call_dir.mkdir(parents=True, exist_ok=False)
    source_summary = _source_summary(source_unit, image_path)
    _write_json(call_dir / "task.json", task_value)
    _write_json(call_dir / "source.json", source_summary)
    started_at = _utc_now()
    _append_jsonl(
        root / "provider_calls.jsonl",
        {
            "schema_version": SCHEMA_VERSION,
            "provider_call_id": call_id,
            "status": "started",
            "retry_of_provider_call_id": task_value.get("retry_of_provider_call_id"),
            "execution_kind": "live_provider",
            "physical_request_count": 0,
            "source_unit_id": source_summary["source_unit_id"],
            "task_path": str(call_dir / "task.json"),
            "source_path": str(image_path),
            "started_at": started_at,
        },
    )
    started = time.monotonic()
    provider_evidence: Mapping[str, Any] = {}
    try:
        response, provider_evidence = _invoke(provider, image_path, task_value, source_unit)
        evidence = _response_evidence(response, provider_evidence)
        execution_kind, physical_request_count, physical_request_status = _request_accounting(
            evidence,
            completed=True,
        )
        evidence["execution_kind"] = execution_kind
        evidence["physical_request_count"] = physical_request_count
        evidence["physical_request_status"] = physical_request_status
        _write_json(call_dir / "raw_response.json", response)
        invalid_reason = _transcription_invalid_reason(response, evidence)
        transcription_status = "partial" if invalid_reason else "completed"
        evidence["transcription_status"] = transcription_status
        evidence["transcription_invalid_reason"] = invalid_reason
        unit = _new_unit(
            source_unit=source_unit,
            image_path=image_path,
            task=task_value,
            response=response,
            evidence=evidence,
            call_dir=call_dir,
            provider_call_id=call_id,
            status=transcription_status,
        )
        manifest = {
            "schema_version": SCHEMA_VERSION,
            "status": transcription_status,
            "provider_call_id": call_id,
            "cache_key": key,
            "source": source_summary,
            "task": task_value,
            "response": evidence,
            "elapsed_seconds": time.monotonic() - started,
        }
        _write_json(call_dir / "normalized_unit.json", unit)
        _write_json(call_dir / "manifest.json", manifest)
        with _CACHE_LOCK:
            index = _load_index(root)
            index.setdefault("entries", []).append(
                {
                    "cache_key": key,
                    "provider_call_id": call_id,
                    "call_dir": str(call_dir.relative_to(root)),
                    "status": transcription_status,
                }
            )
            _write_json(root / "cache_index.json", index)
        _append_jsonl(
            root / "provider_calls.jsonl",
            {
                "schema_version": SCHEMA_VERSION,
                "provider_call_id": call_id,
                "status": "completed",
                "transcription_status": transcription_status,
                "transcription_invalid_reason": invalid_reason,
                "execution_kind": evidence.get("execution_kind", "live_provider"),
                "physical_request_count": _physical_count(evidence.get("physical_request_count")),
                "physical_request_status": evidence.get("physical_request_status"),
                "source_unit_id": source_summary["source_unit_id"],
                "raw_response_path": str(call_dir / "raw_response.json"),
                "response_path": str(call_dir / "normalized_unit.json"),
                "started_at": started_at,
                "finished_at": _utc_now(),
                "provider_wall_seconds": time.monotonic() - started,
                "usage": evidence.get("usage"),
                "cost_usd": evidence.get("cost_usd"),
                "cost_status": evidence.get("cost_status", "unknown"),
            },
        )
        return {**unit, "cache_hit": False}
    except Exception as exc:  # preserve failure evidence and make it explicit
        error = f"{type(exc).__name__}: {exc}"
        failure_evidence = _response_evidence(
            {}, getattr(exc, "evidence", None) or provider_evidence
        )
        execution_kind, physical_request_count, physical_request_status = _request_accounting(
            failure_evidence,
            completed=False,
        )
        failure_evidence["execution_kind"] = execution_kind
        failure_evidence["physical_request_count"] = physical_request_count
        failure_evidence["physical_request_status"] = physical_request_status
        _write_json(
            call_dir / "failure.json",
            {
                "error": error,
                "failed_at": _utc_now(),
                "evidence": failure_evidence,
            },
        )
        unit = _new_unit(
            source_unit=source_unit,
            image_path=image_path,
            task=task_value,
            response={},
            evidence=failure_evidence,
            call_dir=call_dir,
            provider_call_id=call_id,
            status="failed",
            error=error,
        )
        _write_json(call_dir / "normalized_unit.json", unit)
        _write_json(
            call_dir / "manifest.json",
            {
                "schema_version": SCHEMA_VERSION,
                "status": "failed",
                "provider_call_id": call_id,
                "cache_key": key,
                "source": source_summary,
                "task": task_value,
                "error": error,
            },
        )
        _append_jsonl(
            root / "provider_calls.jsonl",
            {
                "schema_version": SCHEMA_VERSION,
                "provider_call_id": call_id,
                "status": "failed",
                "execution_kind": failure_evidence.get("execution_kind", "live_provider"),
                "physical_request_count": _physical_count(
                    failure_evidence.get("physical_request_count")
                ),
                "physical_request_status": failure_evidence.get("physical_request_status"),
                "source_unit_id": source_summary["source_unit_id"],
                "failure_path": str(call_dir / "failure.json"),
                "started_at": started_at,
                "finished_at": _utc_now(),
                "provider_wall_seconds": time.monotonic() - started,
                "usage": failure_evidence.get("usage"),
                "cost_usd": failure_evidence.get("cost_usd"),
                "cost_status": failure_evidence.get("cost_status", "unknown"),
            },
        )
        if reuse_failed:
            return {**unit, "cache_hit": False}
        raise OcrProviderError(
            error,
            evidence={
                **failure_evidence,
                "provider_call_id": call_id,
                "failure_path": str(call_dir / "failure.json"),
            },
        ) from exc


def materialize_ocr_derived_units(
    visual_units: Sequence[Mapping[str, Any]],
    *,
    provider: Any,
    cache_root: str | Path,
    task: Mapping[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Transcribe serially; one minute-window retry follows explicit RPM/TPM limits.

    Provider rate limits are shared across pages: serialize requests and stop
    the current batch after a second rate-limit rejection. Daily quota errors
    and non-rate-limit HTTP failures are not retried.
    """

    def transcribe_one(visual, current_task):
        try:
            unit = transcribe_visual_unit(
                visual, provider=provider, cache_root=cache_root, task=current_task
            )
            if unit.get("ocr_status") == "completed":
                return unit, None
            provenance = unit.get("additional_provenance") or []
            raw_response_path = next(
                (
                    item.get("raw_response_path")
                    for item in provenance
                    if isinstance(item, Mapping) and item.get("raw_response_path")
                ),
                None,
            )
            reason = unit.get("ocr_invalid_reason")
            error = {
                "source_unit_id": visual.get("unit_id"),
                "stage": "ocr_transcription",
                "type": "PartialTranscription",
                "reason": reason,
                "provider_call_id": unit.get("provider_call_id"),
                "raw_response_path": raw_response_path,
                "message": "OCR output is partial: " + str(reason or "partial_output"),
            }
            if reason == "finish_reason_length":
                error["next_action"] = (
                    "The provider stopped at its output limit. Keep the raw response for "
                    "audit, then read the original image as smaller non-overlapping regions "
                    "with render_region; do not treat this partial transcription as complete."
                )
            return unit, error
        except OcrTranscriptionError as exc:
            evidence = getattr(exc, "evidence", {})
            return None, {
                "source_unit_id": visual.get("unit_id"),
                "stage": "ocr_transcription",
                "type": type(exc).__name__,
                "message": str(exc),
                **{
                    key: evidence.get(key)
                    for key in (
                        "failure_path",
                        "raw_response_text",
                        "http_status",
                        "error_code",
                        "error_message",
                        "provider_call_id",
                        "physical_request_count",
                    )
                },
            }

    results = []
    for visual in visual_units:
        if getattr(provider, "_ocr_rate_limit_exhausted", False):
            results.append(
                (
                    None,
                    {
                        "source_unit_id": visual.get("unit_id"),
                        "stage": "ocr_transcription",
                        "type": "RateLimitExhausted",
                        "message": "Provider remained rate limited after one minute-window retry",
                        "physical_request_count": 0,
                    },
                )
            )
            continue
        unit, error = transcribe_one(visual, task)
        minute_limit = (
            error
            and error.get("http_status") == 429
            and str(error.get("error_code")) == "50602"
            and any(kind in str(error.get("error_message") or "") for kind in ("TPM", "RPM"))
        )
        if minute_limit:
            time.sleep(60)
            unit, retry_error = transcribe_one(
                visual,
                {
                    **(task or {}),
                    "retry_of_provider_call_id": error["provider_call_id"],
                    "retry_reason": "minute_rate_limit",
                    "rate_limit_wait_seconds": 60,
                },
            )
            if retry_error:
                if retry_error.get("http_status") == 429:
                    provider._ocr_rate_limit_exhausted = True
                    retry_error["type"] = "RateLimitExhausted"
                error = retry_error
            else:
                error = None
        results.append((unit, error))
    return (
        [unit for unit, _ in results if unit is not None],
        [error for _, error in results if error is not None],
    )


def _raw_response_evidence(client: Any, response: Any) -> dict[str, Any]:
    """Collect bounded response metadata without parsing or rewriting raw text."""

    evidence = dict(getattr(client, "last_evidence", {}) or {})
    if isinstance(response, Mapping):
        evidence.setdefault("model", response.get("model") or getattr(client, "model", None))
        evidence.setdefault("response_id", response.get("id"))
        if isinstance(response.get("usage"), Mapping):
            evidence.setdefault("usage", dict(response["usage"]))
        choices = response.get("choices")
        if isinstance(choices, Sequence) and choices and isinstance(choices[0], Mapping):
            evidence.setdefault("finish_reason", choices[0].get("finish_reason"))
    evidence.setdefault("cost_usd", None)
    evidence.setdefault("cost_status", "unknown")
    evidence["execution_kind"] = "live_provider"
    evidence["physical_request_count"] = 1
    evidence["physical_request_status"] = "confirmed_response"
    return _jsonable(evidence)


def _transport_failure_evidence(client: Any) -> dict[str, Any]:
    """Count a failed call only when the connector received an API response."""

    evidence = dict(getattr(client, "last_evidence", {}) or {})
    response_received = getattr(client, "last_response_received_at_utc", None)
    request_bytes = getattr(client, "last_request_bytes", 0)
    if response_received:
        count: int | None = 1
        status = "confirmed_response_error"
    elif request_bytes:
        # The connector serialized a request, but a timeout/network error gives
        # no evidence that the API received it.  Preserve the unknown state.
        count = None
        status = "unknown_after_transport_error"
    else:
        count = 0
        status = "pre_api_failure"
    evidence.update(
        {
            "execution_kind": "live_provider",
            "physical_request_count": count,
            "physical_request_status": status,
        }
    )
    evidence.setdefault("cost_usd", None)
    evidence.setdefault("cost_status", "unknown")
    return _jsonable(evidence)


class LocalTesseractOcrProvider:
    """Explicit local Tesseract OCR provider with no network fallback.

    The provider returns the verbatim Tesseract text plus the raw TSV and
    word-level boxes.  OCR confidence is engine metadata only; callers must
    keep the resulting unit as ``ocr_derived`` and verify it against pixels.
    """

    source = "local_tesseract"

    def __init__(
        self,
        *,
        executable: str | Path | None = None,
        language: str = "eng",
        psm: int = 6,
        oem: int = 1,
        timeout_seconds: float = 120,
    ) -> None:
        self.executable = str(executable or shutil.which("tesseract") or "tesseract")
        self.language = str(language or "eng")
        try:
            self.psm = int(psm)
            self.oem = int(oem)
        except (TypeError, ValueError) as exc:
            raise OcrTranscriptionError("local Tesseract psm/oem must be integers") from exc
        if self.psm not in {3, 6, 11, 12}:
            raise OcrTranscriptionError("local Tesseract psm must be one of 3, 6, 11, or 12")
        if self.oem not in {1, 3}:
            raise OcrTranscriptionError("local Tesseract oem must be 1 or 3")
        try:
            self.timeout_seconds = float(timeout_seconds)
        except (TypeError, ValueError) as exc:
            raise OcrTranscriptionError("local Tesseract timeout must be numeric") from exc
        if self.timeout_seconds <= 0:
            raise OcrTranscriptionError("local Tesseract timeout must be positive")
        check = self.preflight(executable=self.executable, language=self.language)
        self.preflight_result = dict(check)
        self._version: str | None = (
            str(check["version"]) if check.get("available") and check.get("version") else None
        )
        self.version = self._version
        self.ocr_cache_identity = {
            "name": self.source,
            "version": self._version,
            "language": self.language,
            "psm": self.psm,
            "oem": self.oem,
        }

    @staticmethod
    def preflight(*, executable: str | Path | None = None, language: str = "eng") -> dict[str, Any]:
        """Return credential-free local availability and version information."""

        requested = str(executable or "tesseract")
        resolved = (
            str(Path(requested).expanduser()) if "/" in requested else shutil.which(requested)
        )
        result: dict[str, Any] = {
            "engine": "local_tesseract",
            "executable": resolved,
            "language": str(language or "eng"),
            "available": False,
            "version": None,
            "error": None,
        }
        if not resolved:
            result["error"] = "tesseract executable was not found on PATH"
            return result
        try:
            completed = subprocess.run(
                [resolved, "--version"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=10,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            result["error"] = f"{type(exc).__name__}: {exc}"
            return result
        first_line = (completed.stdout or completed.stderr or "").splitlines()
        result["version"] = first_line[0].strip() if first_line else None
        if completed.returncode != 0:
            result["error"] = f"tesseract --version exited with {completed.returncode}"
            return result
        result["available"] = True
        return result

    def _version_string(self) -> str:
        if self._version is None:
            check = self.preflight(executable=self.executable, language=self.language)
            if not check["available"]:
                raise OcrProviderError(
                    str(check.get("error") or "local Tesseract is unavailable"),
                    evidence={
                        "engine": self.source,
                        "execution_kind": "local_ocr",
                        "physical_request_count": 0,
                        "physical_request_status": "preflight_failed",
                    },
                )
            self._version = str(check.get("version") or "unknown")
            self.version = self._version
        return self._version

    def _run(self, image_path: Path, output_kind: str) -> subprocess.CompletedProcess[str]:
        command = [
            self.executable,
            str(image_path),
            "stdout",
            "--oem",
            str(self.oem),
            "--psm",
            str(self.psm),
            "-l",
            self.language,
        ]
        if output_kind == "tsv":
            command.append("tsv")
        try:
            completed = subprocess.run(
                command,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=self.timeout_seconds,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise OcrProviderError(
                f"local Tesseract {output_kind} invocation failed: {type(exc).__name__}",
                evidence={
                    "engine": self.source,
                    "engine_version": self._version,
                    "execution_kind": "local_ocr",
                    "physical_request_count": 0,
                    "physical_request_status": "local_process_failed",
                },
            ) from exc
        if completed.returncode != 0:
            raise OcrProviderError(
                f"local Tesseract {output_kind} exited with {completed.returncode}",
                evidence={
                    "engine": self.source,
                    "engine_version": self._version,
                    "execution_kind": "local_ocr",
                    "physical_request_count": 0,
                    "physical_request_status": "local_process_failed",
                    "stderr": (completed.stderr or "")[-4000:],
                },
            )
        return completed

    @staticmethod
    def _tokens(tsv: str) -> list[dict[str, Any]]:
        tokens: list[dict[str, Any]] = []
        for row in csv.DictReader(tsv.splitlines(), delimiter="\t"):
            raw_text = row.get("text") or ""
            if not raw_text.strip():
                continue

            def integer(name: str) -> int | None:
                try:
                    return int(row.get(name) or "")
                except (TypeError, ValueError):
                    return None

            try:
                confidence = float(row.get("conf") or "")
            except (TypeError, ValueError):
                confidence = None
            left, top = integer("left"), integer("top")
            width, height = integer("width"), integer("height")
            bbox_xywh = [left, top, width, height]
            bbox_xyxy = (
                [left, top, left + width, top + height]
                if None not in (left, top, width, height)
                else [None, None, None, None]
            )
            token = {
                "text": raw_text,
                "bbox": bbox_xyxy,
                "bbox_format": "xyxy",
                "bbox_raw": bbox_xywh,
                "bbox_raw_format": "xywh",
                "coordinate_space": "ocr_input_pixels",
                "confidence": confidence if confidence is None or confidence >= 0 else None,
                "confidence_raw": row.get("conf"),
                "level": integer("level"),
                "block_num": integer("block_num"),
                "par_num": integer("par_num"),
                "line_num": integer("line_num"),
                "word_num": integer("word_num"),
            }
            tokens.append(token)
        return tokens

    def transcribe(
        self,
        *,
        image_path: Path,
        task: Mapping[str, Any],
        source_unit: Mapping[str, Any],
    ) -> tuple[Mapping[str, Any], Mapping[str, Any]]:
        del task
        version = self._version_string()
        text_result = self._run(image_path, "text")
        tsv_result = self._run(image_path, "tsv")
        raw_text = text_result.stdout
        raw_tsv = tsv_result.stdout
        response = {
            "text": raw_text,
            "tsv": raw_tsv,
            "tokens": self._tokens(raw_tsv),
            "token_coordinate_space": "ocr_input_pixels",
            "token_bbox_format": "xyxy",
            "source_unit_id": str(source_unit.get("unit_id") or ""),
            "source_locator": _jsonable(dict(source_unit.get("locator") or {})),
            "engine": self.source,
            "engine_version": version,
            "language": self.language,
            "psm": self.psm,
            "oem": self.oem,
            "stderr": {
                "text": text_result.stderr or "",
                "tsv": tsv_result.stderr or "",
            },
            "ocr_derived": True,
        }
        evidence = {
            "engine": self.source,
            "engine_version": version,
            "execution_kind": "local_ocr",
            "physical_request_count": 0,
            "physical_request_status": "local_process",
            "cost_usd": None,
            "cost_status": "not_applicable",
        }
        return response, evidence


class ConfiguredVisualOcrProvider:
    """OpenAI-compatible raw OCR provider using explicit OCR configuration.

    ``OCR_MODEL`` is the opt-in gate.  ``OCR_API_BASE``/``OCR_API_KEY`` are
    preferred; when omitted, their literature-visual counterparts may provide
    the credential/base, but the model remains explicitly OCR-specific.
    The call omits ``system`` and ``response_format``. It uses the short
    text-plus-image payload already exercised by the OCR provider and returns
    the provider's original response envelope.
    """

    OCR_ENV = (
        "OCR_API_BASE",
        "OCR_API_KEY",
        "OCR_MODEL",
        "OCR_TIMEOUT",
    )

    def __init__(self, client: Any) -> None:
        self.client = client

    @classmethod
    def from_environment(
        cls, environ: Mapping[str, str] | None = None
    ) -> "ConfiguredVisualOcrProvider | None":
        values = os.environ if environ is None else environ
        raw_timeout = values.get("OCR_TIMEOUT") or "300"
        try:
            timeout = int(raw_timeout)
        except (TypeError, ValueError) as exc:
            raise OcrTranscriptionError("OCR_TIMEOUT is invalid") from exc
        model = str(values.get("OCR_MODEL") or "").strip()
        custom_spec = str(values.get("OCR_LLM_CLIENT") or "").strip()
        if custom_spec:
            try:
                from connectors.llm_client import load_llm_client

                return cls(
                    load_llm_client(
                        custom_spec, model=model or "ocr-model", timeout=timeout, source="ocr"
                    )
                )
            except Exception as exc:
                raise OcrTranscriptionError(
                    f"configured OCR client unavailable: {type(exc).__name__}"
                ) from exc
        if not model:
            return None
        base = (
            str(values.get("OCR_API_BASE") or values.get("OCR_API_URL") or "")
            .strip()
            .strip('"')
            .strip("'")
        )
        key = str(values.get("OCR_API_KEY") or "").strip().strip('"').strip("'")
        if not base or not key:
            return None
        try:
            from connectors.chat_json_client import ChatJsonClient

            client = ChatJsonClient(
                api_base=base,
                api_key=key,
                model=model,
                timeout=timeout,
                source="ocr",
            )
        except Exception as exc:
            raise OcrTranscriptionError(
                f"configured OCR client unavailable: {type(exc).__name__}"
            ) from exc
        return cls(client)

    def transcribe(
        self,
        *,
        image_path: Path,
        task: Mapping[str, Any],
        source_unit: Mapping[str, Any],
    ) -> tuple[Mapping[str, Any], Mapping[str, Any]]:
        mime = mimetypes.guess_type(image_path.name)[0] or "image/png"
        if not mime.startswith("image/"):
            raise OcrTranscriptionError(f"configured OCR requires an image render, got {mime}")
        image_data_url = f"data:{mime};base64," + base64.b64encode(image_path.read_bytes()).decode(
            "ascii"
        )
        instruction = str(task.get("instructions") or "").strip()
        label = _prompt_label(task)
        user_text = label if not instruction else f"{label}\n{instruction}"
        payload: dict[str, Any] = {
            "model": getattr(self.client, "model", None),
            "temperature": 0,
            "stream": False,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": user_text},
                        {"type": "image_url", "image_url": {"url": image_data_url}},
                    ],
                }
            ],
        }
        max_tokens = _provider_output_limit(task, self)
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        # The effective output limit is part of the cache key.
        try:
            # The existing connector owns HTTP/TLS and sends one physical POST.
            # Its raw body method is used so this OCR request is not routed
            # through the scientific JSON completion helper.
            if hasattr(self.client, "last_request_started_at_utc"):
                self.client.last_request_started_at_utc = _utc_now()
            if hasattr(self.client, "last_response_received_at_utc"):
                self.client.last_response_received_at_utc = None
            if hasattr(self.client, "last_request_bytes"):
                self.client.last_request_bytes = 0
            if hasattr(self.client, "last_evidence"):
                self.client.last_evidence = {}
            transport = getattr(self.client, "complete_raw", None)
            if callable(transport):
                response = transport(payload=payload)
            else:
                transport = getattr(self.client, "_complete_body", None)
                if not callable(transport):
                    raise OcrProviderError("configured connector lacks raw completion transport")
                response = transport(payload)
        except OcrProviderError:
            raise
        except Exception as exc:
            evidence = _transport_failure_evidence(self.client)
            sanitized = getattr(exc, "sanitized_record", None)
            if callable(sanitized):
                try:
                    evidence.update(_jsonable(sanitized()))
                except Exception:
                    pass
            raise OcrProviderError(
                f"configured OCR request failed: {type(exc).__name__}",
                evidence=evidence,
            ) from exc
        if not isinstance(response, Mapping):
            raise OcrProviderError(
                "configured OCR response was not an object",
                evidence=_transport_failure_evidence(self.client),
            )
        return response, _raw_response_evidence(self.client, response)


__all__ = [
    "OcrProvider",
    "OcrProviderError",
    "OcrTranscriptionError",
    "ConfiguredVisualOcrProvider",
    "LocalTesseractOcrProvider",
    "materialize_ocr_derived_units",
    "transcribe_visual_unit",
]
