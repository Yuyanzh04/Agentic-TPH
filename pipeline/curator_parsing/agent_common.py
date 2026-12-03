"""Shared constants, serialization helpers, and OS utilities for `ArticleAgent`."""

from __future__ import annotations

from collections.abc import Mapping
import copy
from copy import deepcopy as _deepcopy
import ctypes
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import time
import uuid

from .backend import BudgetExhausted
from .context_compaction import (
    compact_reading_memory,
    reference_repeated_evidence,
)
from .contracts import ContentBlock, ModelRequest
from .execute.article_runtime import run_article_analysis_code
from .literal_tools import (
    _field_value,
    bind_fields,
    field_root,
    handle as handle_literal_tool,
    visual_sensitive_paths,
)
from .prompts import SYSTEM, get_reading_guide, guide_catalog
from .reading_documents import (
    TEXT_FIELDS,
    document_context,
    normalize_material_update,
    write_reading_document,
)
from .reading_memory import refresh_memory, remember_result
from .sources.file_tools import ArticleScopedFileTools
from .sources.table_payload import TablePayloadStore
from .tools import _tool, reading_tools

_PR_GET_DUMPABLE = 3
_PR_SET_DUMPABLE = 4
try:
    _LIBC = ctypes.CDLL(None, use_errno=True)
except OSError:  # pragma: no cover
    _LIBC = None


def _dumpable(value=None) -> int:
    """Query or update process dumpability on Linux; no-op on macOS/BSD."""
    if _LIBC is None or not hasattr(_LIBC, "prctl"):
        return 0
    result = (
        _LIBC.prctl(_PR_GET_DUMPABLE)
        if value is None
        else _LIBC.prctl(_PR_SET_DUMPABLE, int(value))
    )
    if result < 0:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error))
    return int(result)


STRING = {"type": "string"}
IDS = {"type": "array", "items": STRING}

_CONTEXT_PAGE_SIZE = 16
_MEMORY_PAGE_SIZE = 32
_CATALOG_PAGE_SIZE = 8
_ACTIVE_SOURCE_PAGE_SIZE = 4
_ACTIVE_OBSERVED_PAGE_SIZE = 4
_INLINE_SOURCE_TEXT_CHARS = 4_000
_INLINE_SOURCE_TEXT_BUDGET = 8_000
_READ_TEXT_PAGE_CHARS = 16_000
_DIRECT_SOURCE_RETURN_RESERVE_CHARS = 3 * _READ_TEXT_PAGE_CHARS + 4_000
_INLINE_RECORD_CHARS = 8_000
_INLINE_TOOL_ID_PAGE_SIZE = 16
_RECORD_PAGE_SIZE = 16
_INSPECT_STATE_PAGE_SIZE = 8
_EXPLICIT_RECORD_INSPECT_PAGE_SIZE = 2
_HISTORY_INLINE_CHARS = 4_000
_HISTORY_CONTEXT_CHARS = 3_000
_INLINE_STRUCTURED_PAGE_CHARS = 64_000
_READING_DOCUMENT_DEFAULT_CHARS = 16_000
_MEMORY_RESPONSE_CHARS = 4_000
_DIRECT_MEMORY_DIRECTORY_CHARS = 48_000
_SEARCH_LOOKUP_LIMIT = 12
_SEARCH_NEXT_READ_LIMIT = 2
_SEARCH_PAGE_OFFSET_LIMIT = 32
_NO_PROGRESS_WINDOW_ACTIONS = 8
_NO_PROGRESS_RECOVERY_VERSION = "executable-recovery-and-directory-v3"


def public(value):
    if isinstance(value, dict):
        return {
            key: public(item)
            for key, item in value.items()
            if key
            not in {
                "source_path",
                "content_path",
                "crop_path",
                "asset_root_path",
                "document_text_path",
            }
        }
    if isinstance(value, list):
        return [public(item) for item in value]
    return value


def _save(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    temporary.replace(path)


__all__ = [
    "ArticleScopedFileTools",
    "BudgetExhausted",
    "ContentBlock",
    "IDS",
    "Mapping",
    "ModelRequest",
    "Path",
    "STRING",
    "SYSTEM",
    "TEXT_FIELDS",
    "TablePayloadStore",
    "_ACTIVE_OBSERVED_PAGE_SIZE",
    "_ACTIVE_SOURCE_PAGE_SIZE",
    "_CATALOG_PAGE_SIZE",
    "_CONTEXT_PAGE_SIZE",
    "_DIRECT_MEMORY_DIRECTORY_CHARS",
    "_DIRECT_SOURCE_RETURN_RESERVE_CHARS",
    "_EXPLICIT_RECORD_INSPECT_PAGE_SIZE",
    "_HISTORY_CONTEXT_CHARS",
    "_HISTORY_INLINE_CHARS",
    "_INLINE_RECORD_CHARS",
    "_INLINE_SOURCE_TEXT_BUDGET",
    "_INLINE_SOURCE_TEXT_CHARS",
    "_INLINE_STRUCTURED_PAGE_CHARS",
    "_INLINE_TOOL_ID_PAGE_SIZE",
    "_INSPECT_STATE_PAGE_SIZE",
    "_MEMORY_PAGE_SIZE",
    "_MEMORY_RESPONSE_CHARS",
    "_NO_PROGRESS_RECOVERY_VERSION",
    "_NO_PROGRESS_WINDOW_ACTIONS",
    "_READING_DOCUMENT_DEFAULT_CHARS",
    "_READ_TEXT_PAGE_CHARS",
    "_RECORD_PAGE_SIZE",
    "_SEARCH_LOOKUP_LIMIT",
    "_SEARCH_NEXT_READ_LIMIT",
    "_SEARCH_PAGE_OFFSET_LIMIT",
    "_deepcopy",
    "_dumpable",
    "_field_value",
    "_save",
    "_tool",
    "bind_fields",
    "compact_reading_memory",
    "copy",
    "document_context",
    "dt",
    "field_root",
    "get_reading_guide",
    "guide_catalog",
    "handle_literal_tool",
    "hashlib",
    "json",
    "normalize_material_update",
    "os",
    "public",
    "reading_tools",
    "reference_repeated_evidence",
    "refresh_memory",
    "remember_result",
    "run_article_analysis_code",
    "signal",
    "subprocess",
    "time",
    "uuid",
    "visual_sensitive_paths",
    "write_reading_document",
]
