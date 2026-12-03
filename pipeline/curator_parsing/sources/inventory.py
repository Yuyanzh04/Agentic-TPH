"""Inventory downloaded assets and build bounded source previews.

The module owns its complete implementation and communicates with later steps
only through ``asset_inventory.jsonl`` and ``previews/preview_units.jsonl``.
No Curator orchestration or generated extraction code is imported here.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import mimetypes
import os
import re
import tempfile
import zipfile
from collections.abc import Iterable, Mapping
from pathlib import Path, PurePosixPath
from typing import Any

from PIL import Image, ImageOps

from pipeline.curator_parsing.sources.archives import (
    MAX_ARCHIVE_BYTES,
    MAX_ARCHIVE_DEPTH,
    MAX_ARCHIVE_MEMBER_BYTES,
    detect_archive_format,
    extract_member,
    is_supported_archive,
    iter_members,
    read_member_sample,
    safe_member_path,
    unsupported_archive_reason,
    validate_expansion,
)
from pipeline.curator_parsing.sources.fulltext import extract_fulltext_blocks
from pipeline.curator_parsing.sources.source_reader import (
    UnreadableAsset,
    UnsupportedAssetFormat,
    open_source_reader,
)

from .format_policy import ARCHIVE_FORMATS, early_skip_format, skip_reason

SCHEMA_VERSION = 1
PREVIEW_ROWS = 4
PREVIEW_COLUMNS = 24
PREVIEW_TEXT_CHARS = 12_000
MAX_PREVIEW_SOURCE_BYTES = 64 * 1024 * 1024
_CAPTION_RE = re.compile(r"(?im)^\s*(?:supplementary\s+)?(?:table|fig(?:ure)?)\s+[s\w.-]+.*$")
_WS_RE = re.compile(r"\s+")


def _json_value(value: Any) -> Any:
    return value if value is None or isinstance(value, (str, int, float, bool)) else str(value)


def _atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(dict(row), ensure_ascii=False) + "\n")
    os.replace(temporary, path)


def _within(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
    except ValueError:
        return False
    return True


def _reject_symlink_components(path: Path, *, root: Path | None = None) -> None:
    """Reject a declared source that can escape its declared root.

    We deliberately inspect the lexical path before resolving it.  Resolving
    first would turn a symlinked entry into an apparently valid path and would
    make the inventory silently read a foreign asset.
    """

    candidate = Path(os.path.normpath(str(path)))
    if candidate.is_symlink():
        raise ValueError(f"symlink assets are not allowed: {path}")
    if root is None:
        # Parent directories such as macOS /var -> /private/var are platform
        # aliases, not asset-entry symlinks.  Descendant components are
        # checked below when an asset root is known.
        return
    start = root if root is not None else candidate.anchor
    if start is None:
        start = Path(".")
    start = Path(start)
    try:
        relative = candidate.relative_to(start)
    except ValueError:
        relative = Path(candidate.name)
        start = candidate.parent
    current = start
    for part in relative.parts:
        current = current / part
        if current.is_symlink():
            raise ValueError(f"symlink path component is not allowed: {current}")


def _declared_roots(workspace: Path, manifest: Mapping[str, Any]) -> list[tuple[str, Path]]:
    raw_roots = manifest.get("asset_roots")
    if raw_roots is None:
        raw_roots = [workspace]
    if isinstance(raw_roots, (str, Path, Mapping)):
        raw_roots = [raw_roots]
    roots: list[tuple[str, Path]] = []
    for index, raw in enumerate(raw_roots or (), 1):
        if isinstance(raw, Mapping):
            root_id = str(raw.get("root_id") or raw.get("id") or raw.get("name") or f"root-{index}")
            value = raw.get("path") or raw.get("root") or raw.get("location")
        else:
            root_id = f"root-{index}"
            value = raw
        if not value:
            raise ValueError(f"asset root {index} has no path")
        candidate = Path(str(value)).expanduser()
        path = candidate if candidate.is_absolute() else workspace / candidate
        path = Path(os.path.normpath(str(path)))
        if not path.is_dir():
            raise FileNotFoundError(f"declared asset root is not a directory: {path}")
        _reject_symlink_components(path)
        resolved = path.resolve()
        if not any(existing == resolved for _id, existing in roots):
            roots.append((root_id, resolved))
    if not roots:
        raise ValueError("at least one asset root is required")
    return roots


def _resolve_declared_asset(
    workspace: Path,
    roots: list[tuple[str, Path]],
    raw: Mapping[str, Any],
) -> tuple[Path, str, str]:
    """Resolve one manifest entry using only its declared root and entry."""

    root_hint = raw.get("asset_root") or raw.get("root_id") or raw.get("root")
    selected: tuple[str, Path] | None = None
    if root_hint is not None:
        hint = str(root_hint)
        selected = next((item for item in roots if item[0] == hint), None)
        if selected is None:
            selected = next((item for item in roots if str(item[1]) == hint), None)
        if selected is None:
            raise ValueError(f"asset refers to undeclared root: {root_hint!r}")
    relative_value = (
        raw.get("relative_path")
        or raw.get("path")
        or raw.get("local_path")
        or raw.get("asset_path")
    )
    source_value = raw.get("source_path")
    value = relative_value if relative_value not in (None, "") else source_value
    if value in (None, ""):
        raise ValueError("manifest asset has no declared relative_path/source_path")
    lexical = Path(str(value)).expanduser()
    if lexical.is_absolute():
        path = Path(os.path.normpath(str(lexical)))
        if path.is_symlink():
            raise ValueError(f"symlink assets are not allowed: {path}")
        resolved = path.resolve()
        allowed = [selected] if selected is not None else roots
        match = next(
            ((root_id, root) for root_id, root in allowed if _within(resolved, root)), None
        )
        if match is None:
            raise ValueError(f"absolute asset is outside declared asset roots: {value!r}")
        root_id, root = match
        _reject_symlink_components(path, root=root)
        relative = str(resolved.relative_to(root))
    else:
        if any(part in {"", ".", ".."} for part in lexical.parts):
            raise ValueError(f"unsafe relative asset path: {value!r}")
        root_id, root = selected or ("root-1", workspace)
        path = Path(os.path.normpath(str(root / lexical)))
        _reject_symlink_components(path, root=root)
        resolved = path.resolve()
        if not _within(resolved, root):
            raise ValueError(f"relative asset escapes declared root: {value!r}")
        relative = str(resolved.relative_to(root))
    if not resolved.is_file():
        raise FileNotFoundError(f"manifest asset unavailable: {value!r}")
    return resolved, relative, root_id


def _file_identity(path: Path, *, relative_path: str, root_id: str) -> dict[str, Any]:
    """Record complete filesystem identity without making a new hash contract."""

    stat = path.stat()
    return {
        "root_id": root_id,
        "relative_path": relative_path,
        "size_bytes": int(stat.st_size),
        "mtime_ns": int(stat.st_mtime_ns),
        "device": int(stat.st_dev),
        "inode": int(stat.st_ino),
    }


def _stream_sha256(path: Path) -> str:
    """Stream a PDF only when the source inventory contract needs exact identity."""

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return "sha256:" + digest.hexdigest()


def manifest_from_download_results(
    input_root: str | Path,
    *,
    results_path: str | Path | None = None,
    asset_roots: Iterable[str | Path | Mapping[str, Any]] | str | Path | None = None,
) -> dict[str, Any]:
    """Adapt ``download_results.jsonl`` to the source inventory manifest contract.

    The adapter never treats an arbitrary absolute ``output_path`` as trusted.
    Absolute paths are accepted only when they are under an explicitly listed
    asset root; otherwise callers must provide a relative entry.
    """

    workspace = Path(input_root).expanduser().resolve()
    result_file = (
        Path(results_path).expanduser() if results_path else workspace / "download_results.jsonl"
    )
    if not result_file.is_file():
        raise FileNotFoundError(result_file)
    rows = _read_jsonl(result_file)
    root_values = asset_roots
    if root_values is None:
        root_values = [str(workspace)]
    elif isinstance(root_values, (str, Path, Mapping)):
        if isinstance(root_values, Mapping):
            root_entry = dict(root_values)
            for key in ("path", "root", "location"):
                if isinstance(root_entry.get(key), Path):
                    root_entry[key] = str(root_entry[key])
            root_values = [root_entry]
        else:
            root_values = [str(root_values)]
    else:
        normalized_roots = []
        for value in root_values:
            if isinstance(value, Mapping):
                root_entry = dict(value)
                for key in ("path", "root", "location"):
                    if isinstance(root_entry.get(key), Path):
                        root_entry[key] = str(root_entry[key])
                normalized_roots.append(root_entry)
            else:
                normalized_roots.append(str(value))
        root_values = normalized_roots
    manifest_roots = root_values
    assets: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    article_ids: set[str] = set()
    successful_stable_counts: dict[str, int] = {}
    for candidate in rows:
        if not isinstance(candidate, Mapping) or str(candidate.get("status") or "").upper() not in {
            "SUCCESS",
            "SUCCEEDED",
            "DOWNLOADED",
            "OK",
        }:
            continue
        stable = str(candidate.get("article_id") or candidate.get("stable_id") or workspace.name)
        successful_stable_counts[stable] = successful_stable_counts.get(stable, 0) + 1
    for index, row in enumerate(rows, 1):
        if not isinstance(row, Mapping):
            raise ValueError(f"download_results row {index} must be an object")
        status = str(row.get("status") or "").upper()
        if status not in {"SUCCESS", "SUCCEEDED", "DOWNLOADED", "OK"}:
            failures.append(dict(row))
            continue
        output_path = str(
            row.get("output_path") or row.get("path") or row.get("local_path") or ""
        ).strip()
        relative_path = str(row.get("relative_path") or "").strip()
        if not output_path and not relative_path:
            failures.append({**dict(row), "failure_reason": "missing_output_path"})
            continue
        article_id = str(row.get("article_id") or row.get("stable_id") or workspace.name)
        article_ids.add(article_id)
        if len(article_ids) > 1:
            raise ValueError(
                "download_results.jsonl must contain exactly one article; split the corpus before inventory"
            )
        basename = Path(output_path or relative_path).name
        asset_id = str(
            row.get("asset_id")
            or row.get("discovery_id")
            or (
                row.get("stable_id")
                if successful_stable_counts.get(article_id) == 1 and row.get("stable_id")
                else f"{article_id}::{row.get('content_kind') or row.get('queue_kind') or 'asset'}::{basename}"
            )
        )
        asset = {
            "asset_id": asset_id,
            "relative_path": relative_path or None,
            "source_path": output_path if not relative_path else None,
            "asset_root": row.get("asset_root") or row.get("root_id"),
            "label": str(row.get("queue_kind") or row.get("kind") or "download"),
        }
        assets.append(asset)
    if not assets:
        raise ValueError("download_results.jsonl has no successful local assets")
    return {
        "article": {"article_id": next(iter(article_ids), workspace.name)},
        "asset_roots": manifest_roots,
        "assets": assets,
        "undownloadable": failures,
    }


def inventory_download_results(
    *,
    input_root: str | Path,
    output_root: str | Path,
    results_path: str | Path | None = None,
    asset_roots: Iterable[str | Path | Mapping[str, Any]] | str | Path | None = None,
) -> dict[str, Any]:
    """Run source inventory directly from the download ledger."""

    manifest = manifest_from_download_results(
        input_root, results_path=results_path, asset_roots=asset_roots
    )
    return inventory_article(input_workspace=input_root, manifest=manifest, output_root=output_root)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _detect_format(name: str, sample: bytes) -> str:
    """Identify the content family before consulting the suffix.

    Explicit task exclusions are checked first to avoid opening excluded media.
    Other extensions label text delimiters, sequence text and legacy OLE files.
    """

    if excluded := early_skip_format(name):
        return excluded
    lower = name.lower()
    suffix = PurePosixPath(lower).suffix
    if sample.startswith(b"%PDF-"):
        return "pdf"
    if sample.startswith((b"II*\x00", b"MM\x00*")):
        return "tiff"
    if sample.startswith(b"\x89PNG\r\n\x1a\n"):
        return "png"
    if sample.startswith(b"\xff\xd8\xff"):
        return "jpeg"
    if sample.startswith(b"PK\x03\x04"):
        try:
            with zipfile.ZipFile(io.BytesIO(sample)) as archive:
                names = set(archive.namelist())
            if "xl/workbook.xml" in names:
                return "xlsx"
            if "word/document.xml" in names:
                return "docx"
        except (OSError, zipfile.BadZipFile):
            pass
        return "zip"
    if sample.startswith(b"7z\xbc\xaf\x27\x1c"):
        return "7z"
    if sample.startswith(b"Rar!\x1a\x07"):
        return "rar"
    if sample.startswith(b"\x1f\x8b"):
        return "tar.gz"
    if len(sample) >= 265 and sample[257:265] in {b"ustar\x0000", b"ustar  \x00"}:
        return "tar"
    if sample.startswith(b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"):
        return "xls" if suffix == ".xls" else "ole"
    if suffix == ".seq":
        return "seq"
    text = sample.decode("utf-8-sig", errors="replace")
    stripped = text.lstrip()
    if stripped.startswith("<"):
        return "html" if "<html" in stripped[:500].lower() else "xml"
    if suffix in {".csv", ".tsv"}:
        return suffix.lstrip(".")
    try:
        dialect = csv.Sniffer().sniff(text[:8192], delimiters=",\t")
        return "tsv" if dialect.delimiter == "\t" else "csv"
    except csv.Error:
        pass
    return suffix.lstrip(".") or "binary"


def detect_format(path: Path) -> str:
    if excluded := early_skip_format(path.name):
        return excluded
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as archive:
            names = set(archive.namelist())
        if "xl/workbook.xml" in names:
            return "xlsx"
        if "word/document.xml" in names:
            return "docx"
        return "zip"
    archive_format = detect_archive_format(path)
    if archive_format is not None:
        return archive_format
    with path.open("rb") as handle:
        sample = handle.read(65_536)
    return _detect_format(path.name, sample)


def _channels(source_format: str) -> list[str]:
    channels = []
    if source_format in {"xlsx", "xls", "csv", "tsv", "docx", "html", "pdf"}:
        channels.append("table")
    if source_format in {
        "pdf",
        "docx",
        "html",
        "xml",
        "jats",
        "nxml",
        "txt",
        "md",
        "json",
        "jsonl",
        "seq",
    }:
        channels.append("text")
    if source_format in {"tiff", "png", "jpeg", "pdf", "docx"}:
        channels.append("image")
    if source_format in {"zip", "tar", "tar.gz"}:
        channels.append("archive")
    return channels


def _archive_members(
    archive_path: Path,
    *,
    source_path: Path,
    root_container_asset_id: str,
    parent_asset_id: str,
    scratch_root: Path,
    prefix: str | None = None,
    depth: int = 0,
) -> list[dict[str, Any]]:
    if depth >= MAX_ARCHIVE_DEPTH:
        return []
    rows: list[dict[str, Any]] = []
    archive_format = detect_archive_format(archive_path)
    if not is_supported_archive(archive_format):
        raise ValueError(f"unsupported archive format: {archive_format or 'none'}")
    members = [
        item
        for item in iter_members(archive_path, str(archive_format))
        if not item.is_directory and not _archive_member_is_noise(item.name)
    ]
    validate_expansion(archive_path, members)
    for member_index, item in enumerate(members, 1):
        member = safe_member_path(item.name)
        joined = f"{prefix}::{member.as_posix()}" if prefix else member.as_posix()
        asset_id = f"{root_container_asset_id}::{joined}"
        row = {
            "schema_version": SCHEMA_VERSION,
            "asset_id": asset_id,
            "asset_kind": "leaf",
            "container_asset_id": root_container_asset_id,
            "parent_asset_id": parent_asset_id,
            "source_path": str(source_path),
            "member_path": joined,
            "original_filename": member.name,
            "relative_path": None,
            "bytes": item.size,
            "file_identity": {
                "container_asset_id": root_container_asset_id,
                "parent_asset_id": parent_asset_id,
                "member_path": joined,
                "size_bytes": int(item.size),
                "compressed_size_bytes": item.compressed_size,
            },
            "asset_root_path": None,
            "media_type": mimetypes.guess_type(item.name)[0],
            "status": "inventoried",
            "locator": {
                "asset_id": asset_id,
                "source_path": str(source_path),
                "member_path": joined,
            },
        }
        if excluded := early_skip_format(item.name):
            row.update(
                status="skipped",
                source_format=excluded,
                skip_reason=skip_reason(excluded),
                available_channels=[],
            )
            rows.append(row)
            continue
        if item.size > MAX_ARCHIVE_MEMBER_BYTES:
            row.update(
                status="oversize",
                error=f"uncompressed member exceeds {MAX_ARCHIVE_MEMBER_BYTES} bytes",
                skip_reason="oversize_archive_member",
                source_format="binary",
                available_channels=[],
            )
            rows.append(row)
            continue
        if item.is_link or not item.is_regular:
            row.update(
                asset_kind="container" if item.is_link else "leaf",
                status="unsupported",
                error="archive symlink/hardlink/special members are not allowed",
                skip_reason="unsafe_archive_member",
                source_format="binary",
                available_channels=[],
            )
            rows.append(row)
            continue

        try:
            sample = read_member_sample(archive_path, str(archive_format), member, limit=65_536)
        except (zipfile.BadZipFile, OSError, EOFError) as exc:
            # A damaged member must not hide the other readable members.
            row.update(
                status="unreadable",
                source_format=member.suffix.lstrip("."),
                error=f"{type(exc).__name__}: {exc}",
                available_channels=[],
            )
            rows.append(row)
            continue
        source_format = _detect_format(item.name, sample)
        if reason := skip_reason(source_format):
            row.update(
                status="skipped",
                source_format=source_format,
                skip_reason=reason,
                available_channels=[],
            )
            rows.append(row)
            continue
        suffix = PurePosixPath(item.name.lower()).suffix
        if source_format == "zip" and suffix in {".xlsx", ".xlsm"}:
            source_format = "xlsx"
        elif source_format == "zip" and suffix == ".docx":
            source_format = "docx"

        nested_candidate = source_format in {
            "zip",
            "tar",
            "tar.gz",
            "7z",
            "rar",
            "gzip",
            "unsupported_zip",
        }
        nested = scratch_root / f"d{depth}-m{member_index}{''.join(member.suffixes)[-32:]}"
        nested_format = None
        if nested_candidate:
            extract_member(archive_path, str(archive_format), member, nested)
            nested_format = detect_archive_format(nested)
            source_format = nested_format or source_format
        row["source_format"] = source_format
        row["available_channels"] = _channels(source_format)
        if is_supported_archive(nested_format):
            row.update(
                asset_kind="container",
                archive_format=nested_format,
                status="expanded",
            )
            rows.append(row)
            if depth + 1 < MAX_ARCHIVE_DEPTH:
                rows.extend(
                    _archive_members(
                        nested,
                        source_path=source_path,
                        root_container_asset_id=root_container_asset_id,
                        parent_asset_id=asset_id,
                        scratch_root=scratch_root,
                        prefix=joined,
                        depth=depth + 1,
                    )
                )
            else:
                row.update(
                    status="unsupported",
                    skip_reason="archive_depth_limit",
                    error=f"nested archive depth limit is {MAX_ARCHIVE_DEPTH}",
                )
            continue
        unsupported_reason = unsupported_archive_reason(nested_format or source_format)
        if unsupported_reason:
            row.update(
                asset_kind="container",
                status="unsupported",
                skip_reason=unsupported_reason,
                error=f"unsupported archive format: {nested_format or source_format}",
                available_channels=[],
            )
        rows.append(row)
    return rows


def _archive_member_is_noise(filename: str) -> bool:
    member = PurePosixPath(filename)
    parts = set(member.parts)
    name = member.name
    return (
        "__MACOSX" in parts
        or "__pycache__" in parts
        or name == ".DS_Store"
        or name.startswith("._")
        or name.endswith(".pyc")
    )


def _structured_preview(
    path: Path, asset: Mapping[str, Any]
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    ocr_cache_root = (
        Path(str(asset["ocr_cache_root"])).expanduser() if asset.get("ocr_cache_root") else None
    )
    reader = open_source_reader(path, deterministic_only=True, ocr_cache_root=ocr_cache_root)
    if reader.__class__.__name__ == "MarkupTextReader":
        raise UnsupportedAssetFormat("markup-without-table")
    sheets = []
    units = []
    for sheet in reader.sheet_names():
        rows, columns = reader.dimensions(sheet)
        wanted = list(range(1, min(rows, PREVIEW_ROWS) + 1))
        tail_start = max(PREVIEW_ROWS + 1, rows - PREVIEW_ROWS + 1)
        wanted.extend(range(tail_start, rows + 1))
        preview_rows = []
        for row in dict.fromkeys(wanted):
            values = [
                _json_value(reader.read_cell(sheet, row, column))
                for column in range(1, min(columns, PREVIEW_COLUMNS) + 1)
            ]
            locator = {
                "asset_id": asset["asset_id"],
                "source_path": asset["source_path"],
                "member_path": asset.get("member_path"),
                "sheet": sheet,
                "row": row,
            }
            preview_rows.append({"row": row, "values": values, "locator": locator})
            units.append(
                {
                    "unit_id": f"preview::{asset['asset_id']}::{sheet}::row:{row}",
                    "unit_type": "row",
                    "asset_id": asset["asset_id"],
                    "source_path": asset["source_path"],
                    "member_path": asset.get("member_path"),
                    "source_format": asset["source_format"],
                    "locator": locator,
                    "values": values,
                    "cells": [
                        {
                            "column": column,
                            "value": value,
                            "locator": {**locator, "column": column},
                        }
                        for column, value in enumerate(values, 1)
                    ],
                }
            )
        sheets.append(
            {
                "sheet": sheet,
                "rows": rows,
                "columns": columns,
                "merged_regions": [
                    {
                        "min_row": region.min_row,
                        "max_row": region.max_row,
                        "min_col": region.min_col,
                        "max_col": region.max_col,
                        "anchor_value": _json_value(region.anchor_value),
                    }
                    for region in reader.merged_regions(sheet)
                ],
                "preview_rows": preview_rows,
                "truncated_columns": columns > PREVIEW_COLUMNS,
            }
        )
    return {"kind": "structured", "sheets": sheets}, units


def _text_preview(
    path: Path, asset: Mapping[str, Any]
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    # DOCX media can dwarf its text; the native reader bounds document.xml.
    if path.suffix.lower() != ".docx" and path.stat().st_size > MAX_PREVIEW_SOURCE_BYTES:
        raise UnreadableAsset(path, ValueError("text preview source exceeds bounded preview size"))
    ocr_cache_root = (
        Path(str(asset["ocr_cache_root"])).expanduser() if asset.get("ocr_cache_root") else None
    )
    blocks = extract_fulltext_blocks(path, ocr_cache_root=ocr_cache_root)
    units = []
    summaries = []
    remaining = PREVIEW_TEXT_CHARS
    for block in blocks:
        if remaining <= 0:
            break
        text = block.text[:remaining]
        locator = {
            "asset_id": asset["asset_id"],
            "source_path": asset["source_path"],
            "member_path": asset.get("member_path"),
            "block_kind": block.kind,
            "block_index": block.index,
            "page": block.index if block.kind == "page" else None,
            "char_span": [0, len(text)],
        }
        if block.locator:
            locator.update(dict(block.locator))
            # The preview is a bounded slice of the original block.  Keep the
            # local char span and the source span distinct for exact rereads.
            locator["char_span"] = [0, len(text)]
        units.append(
            {
                "unit_id": f"preview::{asset['asset_id']}::{block.kind}:{block.index}",
                "unit_type": "ocr_table" if block.kind == "ocr_table" else "text",
                "asset_id": asset["asset_id"],
                "source_path": asset["source_path"],
                "member_path": asset.get("member_path"),
                "source_format": asset["source_format"],
                "locator": locator,
                "text": text,
            }
        )
        summaries.append(
            {
                "kind": block.kind,
                "index": block.index,
                "chars": len(block.text),
                "sample": text,
                "captions_or_references": _CAPTION_RE.findall(text)[:50],
                "locator": locator,
            }
        )
        remaining -= len(text)
    return {
        "kind": "text",
        "block_count": len(blocks),
        "sampled_blocks": summaries,
        "truncated": sum(len(block.text) for block in blocks) > PREVIEW_TEXT_CHARS,
    }, units


def _pdf_preview(
    path: Path, asset: Mapping[str, Any], preview_dir: Path
) -> tuple[dict[str, Any], list[dict[str, Any]], str]:
    from pipeline.curator_parsing.sources.pdf_render import pdf_page_count, render_pdf_region
    from pipeline.curator_parsing.sources.pdf_structured import (
        extract_pdf_metadata,
        extract_pdf_page_text,
    )

    page_count = pdf_page_count(path)
    pages = list(range(1, min(4, page_count) + 1))
    if page_count > 4:
        pages.extend(range(max(5, page_count - 1), page_count + 1))
    units = []
    samples = []
    metadata = extract_pdf_metadata(path)
    ocr_cache_root = (
        Path(str(asset["ocr_cache_root"])).expanduser() if asset.get("ocr_cache_root") else None
    )
    ocr_cache = None
    if ocr_cache_root is not None:
        from pipeline.curator_parsing.sources.pdf_ocr import load_pdf_ocr_cache

        ocr_cache = load_pdf_ocr_cache(path, ocr_cache_root)
    fingerprint_parts = [str(page_count), str(metadata.get("Title") or metadata.get("title") or "")]
    thumbnails = []
    for page_number in dict.fromkeys(pages):
        text = extract_pdf_page_text(path, page_number)[:PREVIEW_TEXT_CHARS]
        cached_tables = [
            table
            for table in (ocr_cache or {}).get("tables", ())
            if int(table.get("page", -1)) == page_number
        ]
        ocr_status = (
            "native_text"
            if text.strip()
            else (
                "prepared_partial"
                if any(table.get("quality_status") == "partial" for table in cached_tables)
                else "prepared"
                if cached_tables
                else "ocr_required"
            )
        )
        if not text.strip() and cached_tables:
            text = "\n".join(
                "\n".join(
                    " | ".join("" if value is None else str(value) for value in row)
                    for row in table.get("rows") or ()
                )
                for table in cached_tables
            )[:PREVIEW_TEXT_CHARS]
        locator = {
            "asset_id": asset["asset_id"],
            "source_path": asset["source_path"],
            "member_path": asset.get("member_path"),
            "page": page_number,
            "coordinate_space": "pdf_points",
            "char_span": [0, len(text)],
            "ocr_status": ocr_status,
            "ocr_cache_root": str(ocr_cache_root) if ocr_cache_root is not None else None,
        }
        units.append(
            {
                "unit_id": f"preview::{asset['asset_id']}::page:{page_number}",
                "unit_type": "ocr_table" if ocr_status.startswith("prepared") else "text",
                "asset_id": asset["asset_id"],
                "source_path": asset["source_path"],
                "member_path": asset.get("member_path"),
                "source_format": "pdf",
                "locator": locator,
                "text": text,
            }
        )
        samples.append(
            {
                "page": page_number,
                "chars": len(text),
                "sample": text,
                "ocr_status": ocr_status,
                "captions_or_references": _CAPTION_RE.findall(text)[:50],
                "locator": locator,
            }
        )
        fingerprint_parts.append(text)
        if len(thumbnails) < 6:
            image, _ = render_pdf_region(path, page_number, dpi=25.2)
            thumbnails.append(image)
    contact_path = None
    if thumbnails:
        width = max(image.width for image in thumbnails)
        height = sum(image.height for image in thumbnails)
        contact = Image.new("RGB", (width, height), "white")
        y = 0
        for image in thumbnails:
            contact.paste(image, (0, y))
            y += image.height
        contact_path = preview_dir / "contact.png"
        contact.save(contact_path)
    normalized = _WS_RE.sub(" ", "\n".join(fingerprint_parts)).strip().lower()
    # This sampled hint is deliberately advisory.  Exact variant grouping
    # below uses the complete content identity of the PDF stream.
    fingerprint = "sha256:" + hashlib.sha256(normalized.encode("utf-8")).hexdigest()
    return (
        {
            "kind": "pdf",
            "page_count": page_count,
            "sampled_pages": samples,
            "contact_sheet": str(contact_path) if contact_path else None,
        },
        units,
        fingerprint,
    )


def _image_preview(path: Path, preview_dir: Path) -> dict[str, Any]:
    with Image.open(path) as image:
        frame_count = int(getattr(image, "n_frames", 1))
        sizes = []
        for frame in range(frame_count):
            image.seek(frame)
            sizes.append(
                {
                    "frame": frame + 1,
                    "width": image.width,
                    "height": image.height,
                    "bbox": [0, 0, image.width, image.height],
                    "coordinate_space": "source_image_pixels",
                }
            )
        image.seek(0)
        thumbnail = ImageOps.exif_transpose(image.convert("RGB"))
        thumbnail.thumbnail((1200, 1200))
        path_out = preview_dir / "thumbnail.png"
        thumbnail.save(path_out)
    return {
        "kind": "image",
        "frame_count": frame_count,
        "frame_index_base": 1,
        "frame_sizes": sizes,
        "thumbnail": str(path_out),
        "ocr_performed": False,
    }


def inventory_article(
    *,
    input_workspace: str | Path,
    manifest: Mapping[str, Any],
    output_root: str | Path,
    expand_archives: bool = False,
) -> dict[str, Any]:
    """Inventory every article asset and write previews without full OCR."""

    workspace = Path(input_workspace).expanduser().resolve()
    output = Path(output_root).expanduser().resolve()
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=True)
    preview_root = output / "previews"
    preview_root.mkdir()
    article_id = str((manifest.get("article") or {}).get("article_id") or "").strip()
    if not article_id:
        raise ValueError("manifest article.article_id is required")
    roots = _declared_roots(workspace, manifest)

    inventory: list[dict[str, Any]] = []
    preview_units: list[dict[str, Any]] = []
    pdf_groups: dict[str, list[int]] = {}
    seen_asset_keys: set[tuple[str, str | None]] = set()
    for index, raw in enumerate(manifest.get("assets") or (), 1):
        if not isinstance(raw, Mapping):
            raise ValueError(f"manifest asset {index} must be an object")
        path, relative, root_id = _resolve_declared_asset(workspace, roots, raw)
        suffix = (
            "tar.gz" if path.name.lower().endswith(".tar.gz") else path.suffix.lower().lstrip(".")
        )
        deferred_archive = not expand_archives and suffix in ARCHIVE_FORMATS
        source_format = suffix if deferred_archive else detect_format(path)
        asset_id = str(raw.get("asset_id") or f"{article_id}::{relative}")
        key = (asset_id, raw.get("member_path"))
        if key in seen_asset_keys:
            raise ValueError(f"duplicate asset inventory key: {key!r}")
        seen_asset_keys.add(key)
        asset = {
            "schema_version": SCHEMA_VERSION,
            "article_id": article_id,
            "asset_id": asset_id,
            "asset_kind": "leaf",
            "container_asset_id": None,
            "parent_asset_id": None,
            "source_path": str(path),
            "relative_path": relative,
            "asset_root": root_id,
            "asset_root_path": str(next(root for rid, root in roots if rid == root_id)),
            "member_path": None,
            "bytes": path.stat().st_size,
            "file_identity": _file_identity(path, relative_path=relative, root_id=root_id),
            "source_format": source_format,
            "media_type": mimetypes.guess_type(path.name)[0],
            "available_channels": _channels(source_format),
            "status": "inventoried",
            "locator": {
                "article_id": article_id,
                "asset_id": asset_id,
                "source_path": str(path),
                "member_path": None,
            },
        }
        if deferred_archive:
            asset.update(
                asset_kind="container",
                status="deferred",
                archive_format=source_format,
                available_channels=["archive"],
                preview_path=None,
            )
            inventory.append(asset)
            continue
        if reason := skip_reason(source_format):
            asset.update(
                status="skipped", skip_reason=reason, available_channels=[], preview_path=None
            )
            inventory.append(asset)
            continue
        preview_dir = preview_root / f"asset-{index:04d}"
        preview_dir.mkdir()
        try:
            # OOXML workbooks/documents are ZIP packages internally but are
            # scientific source objects, not supplementary archives.  Keep
            # them as one readable leaf so later stages can address sheets,
            # rows, tables, and cells through the native reader.
            archive_format = (
                detect_archive_format(path)
                if source_format in {"zip", "tar", "tar.gz", "7z", "rar", "gzip", "unsupported_zip"}
                else None
            )
            if archive_format is not None:
                asset["asset_kind"] = "container"
                asset["archive_format"] = archive_format
            if is_supported_archive(archive_format) and path.stat().st_size > MAX_ARCHIVE_BYTES:
                asset.update(
                    status="oversize",
                    error=f"archive exceeds {MAX_ARCHIVE_BYTES} bytes",
                    skip_reason="oversize_archive",
                    preview_path=None,
                )
                inventory.append(asset)
                continue
            members: list[dict[str, Any]] = []
            if source_format == "pdf":
                preview, units, sampled_hint = _pdf_preview(path, asset, preview_dir)
                exact_fingerprint = _stream_sha256(path)
                asset["pdf_variant_fingerprint"] = exact_fingerprint
                asset["pdf_variant_hint"] = sampled_hint
                pdf_groups.setdefault(exact_fingerprint, []).append(len(inventory))
            elif source_format in {"tiff", "png", "jpeg"}:
                preview, units = _image_preview(path, preview_dir), []
            elif is_supported_archive(archive_format):
                preview, units = (
                    {"kind": "container", "archive_format": archive_format, "member_count": 0},
                    [],
                )
                with tempfile.TemporaryDirectory(
                    prefix=".curator-archive-", dir=str(output.parent)
                ) as scratch:
                    members = _archive_members(
                        path,
                        source_path=path,
                        root_container_asset_id=asset_id,
                        parent_asset_id=asset_id,
                        scratch_root=Path(scratch),
                    )
                preview["member_count"] = len(members)
                asset["status"] = "expanded"
            elif unsupported_archive_reason(archive_format):
                preview, units, members = (
                    {
                        "kind": "container",
                        "archive_format": archive_format,
                        "member_count": 0,
                    },
                    [],
                    [],
                )
                asset.update(
                    status="unsupported",
                    skip_reason=unsupported_archive_reason(archive_format),
                    error=f"unsupported archive format: {archive_format}",
                    available_channels=[],
                )
            else:
                preview = None
                units = []
                if "table" in asset["available_channels"]:
                    try:
                        preview, units = _structured_preview(path, asset)
                    except (UnsupportedAssetFormat, UnreadableAsset, OSError, ValueError):
                        # Markup without a table remains eligible for native
                        # text preview; do not discard the whole asset.
                        preview, units = None, []
                if "text" in asset["available_channels"]:
                    text_preview, text_units = _text_preview(path, asset)
                    preview = (
                        {"kind": "multi", "table": preview, "text": text_preview}
                        if preview
                        else text_preview
                    )
                    units.extend(text_units)
                members = []
            preview_path = preview_dir / "preview.json"
            _atomic_json(preview_path, preview)
            asset["preview_path"] = str(preview_path)
            preview_units.extend(units)
            inventory.append(asset)
            for member in members:
                member["article_id"] = article_id
                member["asset_root"] = root_id
                member["asset_root_path"] = asset.get("asset_root_path")
                if isinstance(member.get("file_identity"), Mapping):
                    member["file_identity"] = {**dict(member["file_identity"]), "root_id": root_id}
                member["preview_path"] = None
                inventory.append(member)
        except (
            UnsupportedAssetFormat,
            UnreadableAsset,
            OSError,
            ValueError,
            zipfile.BadZipFile,
            EOFError,
        ) as exc:
            if "exceeds bounded" in str(exc) or "oversize" in str(exc).lower():
                asset["status"] = "oversize"
                asset["skip_reason"] = "oversize_source"
            else:
                asset["status"] = (
                    "unsupported" if isinstance(exc, UnsupportedAssetFormat) else "unreadable"
                )
            asset["error"] = f"{type(exc).__name__}: {exc}"
            asset["preview_path"] = None
            inventory.append(asset)

    for fingerprint, positions in pdf_groups.items():
        group = f"pdf-variant::{fingerprint[:16]}"
        for order, position in enumerate(positions):
            inventory[position]["pdf_variant_group"] = group
            inventory[position]["selected_for_expensive_materialization"] = order == 0
            inventory[position]["pdf_variant_reason"] = (
                "first exact-content PDF variant; sampled hint retained separately"
                if order == 0
                else f"exact-content duplicate of {inventory[positions[0]]['asset_id']}"
            )

    _write_jsonl(output / "asset_inventory.jsonl", inventory)
    _write_jsonl(output / "previews" / "preview_units.jsonl", preview_units)
    _write_jsonl(
        output / "undownloadable.jsonl",
        [
            row
            for row in (manifest.get("undownloadable") or manifest.get("download_failures") or [])
            if isinstance(row, Mapping)
        ],
    )
    report = {
        "schema_version": SCHEMA_VERSION,
        "stage": "6a",
        "article_id": article_id,
        "asset_count": len(inventory),
        "preview_unit_count": len(preview_units),
        "pdf_variant_group_count": len(pdf_groups),
        "inventory_file": "asset_inventory.jsonl",
        "preview_units_file": "previews/preview_units.jsonl",
    }
    _atomic_json(output / "inventory_summary.json", report)
    return report


__all__ = [
    "detect_format",
    "inventory_article",
    "inventory_download_results",
    "manifest_from_download_results",
]
