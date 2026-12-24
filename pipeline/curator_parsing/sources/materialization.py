"""Targeted materialization into Article→Asset→Object→Unit.

Selected scopes and readable text marked irrelevant during asset routing are materialized.
Every emitted unit carries
the physical source locator and, when available, a source render/crop path so
later stages can reread the original material. This module is standalone and
does not import the Curator orchestration layer.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tempfile
from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from urllib.parse import quote

from .archives import extract_member_chain
from .runtime_manifest import (
    build_source_manifest,
    write_source_manifest,
)
from .fulltext import extract_fulltext_blocks
from .source_reader import open_source_reader

SCHEMA_VERSION = 1
CONFIG_VERSION = "step06-6c-v5-retain-readable-text"
_PAGE_RE = re.compile(r"(?:^p|^page)(\d+)", re.IGNORECASE)
_CAPTION_RE = re.compile(r"(?im)^\s*((?:supplementary\s+)?(?:table|fig(?:ure)?)\s+[s\w.-]+[^\n]*)")


def _json_value(value: Any) -> Any:
    return value if value is None or isinstance(value, (str, int, float, bool)) else str(value)


def _id(kind: str, *parts: Any) -> str:
    return (
        kind + "::" + "::".join(quote(str(part), safe="-_.~") for part in parts if part is not None)
    )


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


def _safe_filename(value: Any, *, limit: int = 180) -> str:
    token = quote(str(value), safe="-_.~")
    return token[:limit] or "record"


def _stream_sha256(path: Path) -> str:
    """Hash a source stream without loading an asset into memory."""

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _content_identifier(item: Mapping[str, Any], *, scratch_root: Path) -> str:
    """Return the asset content identifier used by the cache key."""

    with _source_file(item, scratch_root=scratch_root) as source:
        return _stream_sha256(source)


@contextmanager
def _source_file(item: Mapping[str, Any], *, scratch_root: Path) -> Iterator[Path]:
    source = Path(str(item["source_path"])).expanduser()
    if source.is_symlink() or not source.is_file():
        raise ValueError(f"materialization source must be a regular non-symlink file: {source}")
    root_value = item.get("asset_root_path")
    if root_value:
        root = Path(str(root_value)).expanduser()
        if root.is_symlink() or not root.is_dir():
            raise ValueError(f"materialization asset root is unavailable: {root}")
        try:
            source.resolve().relative_to(root.resolve())
        except ValueError as exc:
            raise ValueError(
                f"materialization source is outside its declared root: {source}"
            ) from exc
        current = root
        try:
            relative = source.relative_to(root)
        except ValueError:
            relative = Path(source.name)
        for part in relative.parts:
            current = current / part
            if current.is_symlink():
                raise ValueError(f"symlink path component is not allowed: {current}")
    member = item.get("member_path")
    if not member:
        if item.get("asset_kind") == "container":
            raise ValueError("container assets are not materializable; route a leaf member")
        yield source
        return
    scratch_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="member-", dir=str(scratch_root)) as directory:
        yield extract_member_chain(
            source,
            str(member),
            scratch_root=Path(directory),
            label=str(item.get("asset_id") or "asset"),
        )


def _page_for(sheet: str) -> int | None:
    match = _PAGE_RE.match(sheet)
    return int(match.group(1)) if match else None


def _frame_for(sheet: str) -> int | None:
    match = re.match(r"^frame(\d+)$", sheet, re.IGNORECASE)
    return int(match.group(1)) if match else None


def _target_sheets(
    reader: Any, targets: list[Mapping[str, Any]]
) -> list[tuple[str, Mapping[str, Any]]]:
    names = list(reader.sheet_names())
    if not targets:
        raise ValueError("structured materialization requires explicit sheet/page/frame targets")
    selected = []
    for target in targets:
        requested = target.get("sheet")
        page = target.get("page")
        frame = target.get("frame")
        if requested is None and page is None and frame is None:
            raise ValueError(f"materialization target lacks a sheet/page/frame selector: {target}")
        requested_frame = int(frame) if frame is not None else None
        if requested_frame is not None and requested_frame < 1:
            raise ValueError("frame must be one-based")
        requested_page = int(page) if page is not None else None
        if requested_page is not None and requested_page < 1:
            raise ValueError("page must be one-based")
        matches = [
            name
            for name in names
            if (requested is None or name == requested)
            and (requested_page is None or _page_for(name) == requested_page)
            and (requested_frame is None or _frame_for(name) == requested_frame)
        ]
        if not matches and (requested or page is not None or frame is not None):
            raise ValueError(f"materialization target does not identify a source object: {target}")
        for name in matches:
            if not any(existing[0] == name for existing in selected):
                selected.append((name, target))
    return selected


def _object_locator(reader: Any, source: Path, source_format: str, sheet: str) -> dict[str, Any]:
    locator = {
        "source_format": source_format,
        "sheet": sheet,
        "page": _page_for(sheet),
        "frame": None,
    }
    method = getattr(reader, "object_locator", None)
    if callable(method):
        locator.update(method(sheet))
    elif source_format == "pdf" and locator["page"]:
        locator["coordinate_space"] = "pdf_points"
    return locator


def _bounded_anchor_rows(start: int, end: int, *, limit: int = 8) -> list[int]:
    """Return deterministic navigation anchors, never an access-control list."""

    if end < start:
        return []
    count = end - start + 1
    if count <= limit:
        return list(range(start, end + 1))
    positions = {start, min(end, start + 1), end}
    for numerator in range(1, limit - 2):
        positions.add(start + round((count - 1) * numerator / (limit - 1)))
    return sorted(positions)[:limit]


def _bounded_anchor_columns(start: int, end: int) -> list[int]:
    return _bounded_anchor_rows(start, end, limit=12)


def _write_unit_file(root: Path, unit: dict[str, Any]) -> str:
    path = root / "records" / f"{_safe_filename(unit['unit_id'])}.json"
    _atomic_json(path, unit)
    return str(path)


def _persist_source(source: Path, item: Mapping[str, Any], root: Path) -> str:
    """Keep the approved source external; member lineage makes it replayable."""

    del source, root
    return str(Path(str(item["source_path"])).expanduser())


def _persist_path(source: str | Path | None, target_root: Path, *, subdir: str) -> str | None:
    if not source:
        return None
    path = Path(str(source))
    if not path.is_file():
        return None
    target = target_root / subdir / path.name
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        try:
            os.link(path, target)
        except OSError:
            shutil.copy2(path, target)
    return str(target)


def _copy_into_output(source: str | Path | None, target: Path) -> str | None:
    if not source:
        return None
    path = Path(str(source))
    if not path.is_file():
        return None
    if target.parent.name == "source_assets":
        return str(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        try:
            os.link(path, target)
        except OSError:
            shutil.copy2(path, target)
    return str(target)


def _rehome_cached_bundle(bundle: Mapping[str, Any], output: Path) -> dict[str, Any]:
    """Copy cache paths into this run so no unit points at a cache directory."""

    value = {
        "objects": [
            dict(item) for item in bundle.get("objects") or () if isinstance(item, Mapping)
        ],
        "units": [dict(item) for item in bundle.get("units") or () if isinstance(item, Mapping)],
        "links": [dict(item) for item in bundle.get("links") or () if isinstance(item, Mapping)],
    }
    for object_row in value["objects"]:
        locator = object_row.get("locator")
        if not isinstance(locator, Mapping):
            continue
        locator = dict(locator)
        source = _copy_into_output(
            locator.get("materialized_source_path"),
            output / "source_assets" / Path(str(locator.get("materialized_source_path"))).name,
        )
        if source:
            locator["materialized_source_path"] = source
        object_row["locator"] = locator
    for unit in value["units"]:
        unit_id = _safe_filename(unit.get("unit_id") or "unit")
        source = _copy_into_output(
            unit.get("content_path"),
            output / "units" / "content" / f"{unit_id}.json"
            if str(unit.get("content_path", "")).endswith(".json")
            else output / "units" / "content" / unit_id,
        )
        if source:
            unit["content_path"] = source
        for field, subdir in (
            ("original_crop", "crops"),
            ("materialized_source_path", "source_assets"),
        ):
            if field in unit:
                copied = _copy_into_output(
                    unit.get(field),
                    output / subdir / Path(str(unit.get(field))).name,
                )
                if copied:
                    unit[field] = copied
        locator = unit.get("locator")
        if isinstance(locator, Mapping):
            locator = dict(locator)
            copied = _copy_into_output(
                locator.get("materialized_source_path"),
                output / "source_assets" / Path(str(locator.get("materialized_source_path"))).name,
            )
            if copied:
                locator["materialized_source_path"] = copied
            unit["locator"] = locator
    return value


def _materialize_table_route(
    *,
    article_id: str,
    item: Mapping[str, Any],
    routing: Mapping[str, Any],
    artifact_root: Path,
    scratch_root: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    objects: list[dict[str, Any]] = []
    units: list[dict[str, Any]] = []
    links: list[dict[str, Any]] = []
    with _source_file(item, scratch_root=scratch_root) as source:
        materialized_source_path = _persist_source(source, item, artifact_root)
        reader = open_source_reader(source, deterministic_only=False)
        if reader.__class__.__name__ == "MarkupTextReader":
            raise ValueError("markup text assets require a text_claim route, not a table route")
        targets = [
            target
            for target in routing.get("materialization_targets") or ()
            if isinstance(target, Mapping)
        ]
        for sheet, target in _target_sheets(reader, targets):
            if (
                target.get("bbox") is not None
                and str(item.get("source_format") or "").lower() == "pdf"
                and routing.get("route") != "layout_table"
            ):
                raise ValueError(
                    "PDF text/table routes use page and char spans; bbox is reserved for visual routes"
                )
            object_id = _id(
                "object", article_id, item["asset_id"], item.get("member_path"), "table", sheet
            )
            object_locator = {
                "article_id": article_id,
                "asset_id": item["asset_id"],
                "source_path": item["source_path"],
                "relative_path": item.get("relative_path"),
                "member_path": item.get("member_path"),
                "materialized_source_path": materialized_source_path,
                **_object_locator(reader, source, str(item.get("source_format")), sheet),
            }
            if target.get("bbox") is not None:
                bbox = target.get("bbox")
                if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
                    raise ValueError(f"target bbox must contain four coordinates: {bbox!r}")
                object_locator["bbox"] = [float(value) for value in bbox]
            rows, columns = reader.dimensions(sheet)
            if target.get("row_range") is None or target.get("column_range") is None:
                raise ValueError("structured target must declare row_range and column_range")
            row_range = target.get("row_range")
            column_range = target.get("column_range")
            if (
                not isinstance(row_range, (list, tuple))
                or len(row_range) != 2
                or not isinstance(column_range, (list, tuple))
                or len(column_range) != 2
            ):
                raise ValueError("row_range and column_range must be [start, end]")
            start_row, end_row = int(row_range[0]), int(row_range[1])
            start_col, end_col = int(column_range[0]), int(column_range[1])
            if rows < 1 or columns < 1:
                raise ValueError(f"target object has no tabular dimensions: {sheet}")
            if not (1 <= start_row <= end_row <= rows and 1 <= start_col <= end_col <= columns):
                raise ValueError(
                    f"materialization target outside source dimensions: rows={row_range}, "
                    f"columns={column_range}, dimensions={[rows, columns]}"
                )
            objects.append(
                {
                    "schema_version": SCHEMA_VERSION,
                    "article_id": article_id,
                    "asset_id": item["asset_id"],
                    "member_path": item.get("member_path"),
                    "source_format": item.get("source_format"),
                    "object_id": object_id,
                    "object_type": "table",
                    "route": routing["route"],
                    "locator": object_locator,
                    "dimensions": {"rows": rows, "columns": columns},
                    "materialized_scope": {
                        "row_range": [start_row, end_row],
                        "column_range": [start_col, end_col],
                    },
                }
            )
            object_unit = {
                "schema_version": SCHEMA_VERSION,
                "article_id": article_id,
                "asset_id": item["asset_id"],
                "object_id": object_id,
                "unit_id": _id("unit", object_id, "object"),
                "unit_type": "object",
                "locator": {
                    **object_locator,
                    "row_range": [start_row, end_row],
                    "column_range": [start_col, end_col],
                },
                "extraction_path": "structured",
            }
            if object_locator.get("ocr"):
                object_unit["ocr_table_evidence"] = {
                    key: object_locator.get(key)
                    for key in (
                        "page",
                        "table_index",
                        "coordinate_space",
                        "extraction_path",
                        "ocr",
                        "ocr_status",
                        "bbox_normalized1000",
                        "bbox_pdf_points",
                        "page_size_pdf_points",
                        "raw_html",
                    )
                    if object_locator.get(key) is not None
                }
                object_unit["verification_status"] = "unresolved"
                object_unit["unresolved_detail"] = "OCR table requires original-image verification"
            object_unit["content_path"] = _write_unit_file(artifact_root, object_unit)
            units.append(object_unit)
            cell_ids: dict[tuple[int, int], str] = {}
            anchor_columns = _bounded_anchor_columns(start_col, end_col)
            for row in _bounded_anchor_rows(start_row, end_row):
                row_id = _id("unit", object_id, "row", row)
                row_values = []
                row_cells = []
                for column in anchor_columns:
                    value = _json_value(reader.read_cell(sheet, row, column))
                    cell_id = _id("unit", object_id, "cell", row, column)
                    cell_ids[(row, column)] = cell_id
                    locator = {
                        **object_locator,
                        "row": row,
                        "column": column,
                    }
                    evidence_method = getattr(reader, "cell_evidence", None)
                    evidence = (
                        evidence_method(sheet, row, column) if callable(evidence_method) else {}
                    )
                    if evidence:
                        locator.update(
                            {
                                key: evidence.get(key)
                                for key in (
                                    "frame",
                                    "page",
                                    "bbox",
                                    "char_span",
                                    "coordinate_space",
                                    "words",
                                    "source_cell",
                                    "source_cell_index",
                                    "bbox_scope",
                                )
                                if evidence.get(key) is not None
                            }
                        )
                    extraction_path = str(evidence.get("extraction_path") or "structured")
                    if extraction_path not in {
                        "structured",
                        "text_layer",
                        "image_geometry",
                        "visual_render",
                    }:
                        raise ValueError(
                            f"unsupported extraction_path from source reader: {extraction_path!r}"
                        )
                    cell = {
                        "schema_version": SCHEMA_VERSION,
                        "article_id": article_id,
                        "asset_id": item["asset_id"],
                        "object_id": object_id,
                        "unit_id": cell_id,
                        "unit_type": "cell_anchor",
                        "value": value,
                        "locator": locator,
                        "mechanism": "literal",
                        "extraction_path": extraction_path,
                    }
                    if evidence.get("ocr") is not None:
                        cell["ocr"] = evidence["ocr"]
                    if evidence.get("ocr"):
                        cell["verification_status"] = "unresolved"
                        cell["unresolved_detail"] = (
                            "OCR cell has table-level geometry; verify original pixels in an independent image review"
                        )
                    if evidence.get("alt_values"):
                        cell["alt_values"] = evidence["alt_values"]
                    save_crop = getattr(reader, "save_original_crop", None)
                    if callable(save_crop) and evidence.get("bbox"):
                        crop = artifact_root / "crops" / _safe_filename(cell_id)
                        crop = save_crop(sheet, row, column, crop.with_suffix(".png"))
                        cell["original_crop"] = str(crop)
                        cell["crop_kind"] = "prepared_source_render"
                    cell["content_path"] = _write_unit_file(artifact_root, cell)
                    units.append(cell)
                    row_values.append(value)
                    row_cells.append(cell_id)
                row_unit = {
                    "schema_version": SCHEMA_VERSION,
                    "article_id": article_id,
                    "asset_id": item["asset_id"],
                    "object_id": object_id,
                    "unit_id": row_id,
                    "unit_type": "row_anchor",
                    "values": row_values,
                    "cell_unit_ids": row_cells,
                    "locator": {**object_locator, "row": row, "column_range": [start_col, end_col]},
                    "sampled_columns": anchor_columns,
                    "extraction_path": "structured"
                    if not row_cells
                    else units[-1]["extraction_path"],
                }
                row_unit["content_path"] = _write_unit_file(artifact_root, row_unit)
                units.append(row_unit)
            for region in reader.merged_regions(sheet):
                anchor = cell_ids.get((region.min_row, region.min_col))
                if not anchor:
                    continue
                for row in range(region.min_row, region.max_row + 1):
                    for column in range(region.min_col, region.max_col + 1):
                        target_id = cell_ids.get((row, column))
                        if not target_id or target_id == anchor:
                            continue
                        links.append(
                            {
                                "schema_version": SCHEMA_VERSION,
                                "link_id": _id("link", "merged-broadcast", anchor, target_id),
                                "type": "annotates",
                                "mechanism": "broadcast",
                                "from_unit_id": anchor,
                                "to_unit_id": target_id,
                                "evidence": {
                                    "kind": "source_merged_region",
                                    "range": [
                                        region.min_row,
                                        region.max_row,
                                        region.min_col,
                                        region.max_col,
                                    ],
                                    "anchor_value": _json_value(region.anchor_value),
                                },
                                "confidence": "explicit",
                            }
                        )
    return objects, units, links


def _materialize_text_route(
    *,
    article_id: str,
    item: Mapping[str, Any],
    routing: Mapping[str, Any],
    artifact_root: Path,
    scratch_root: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    objects: list[dict[str, Any]] = []
    units: list[dict[str, Any]] = []
    with _source_file(item, scratch_root=scratch_root) as source:
        materialized_source_path = _persist_source(source, item, artifact_root)
        blocks = extract_fulltext_blocks(source)
    targets = [
        target
        for target in routing.get("materialization_targets") or ()
        if isinstance(target, Mapping)
    ]
    if not targets:
        raise ValueError("text materialization requires an explicit page/block/char_span target")
    matched_target_indexes: set[int] = set()
    for block in blocks:
        block_locator = dict(block.locator or {})
        matching = [
            (target_index, target)
            for target_index, target in enumerate(targets)
            if (target.get("page") is None or int(target["page"]) == block.index)
            and (target.get("block_index") is None or int(target["block_index"]) == block.index)
            and (target.get("xpath") is None or target.get("xpath") == block_locator.get("xpath"))
            and (
                target.get("css_selector") is None
                or target.get("css_selector") == block_locator.get("css_selector")
            )
        ]
        if targets and not matching:
            continue
        target_index, target = matching[0] if matching else (-1, {})
        if target_index >= 0:
            matched_target_indexes.add(target_index)
        # char_span addresses the normalized block text.  source_char_span/source_span
        # addresses raw source bytes/characters and cannot be derived by adding
        # normalized offsets: markup tags, entities, and whitespace normalization
        # make that mapping non-linear.
        explicit_source_span = target.get("source_char_span")
        if explicit_source_span is None:
            explicit_source_span = target.get("source_span")
        raw_source_span = None
        if explicit_source_span is not None:
            if (
                not isinstance(explicit_source_span, (list, tuple))
                or len(explicit_source_span) != 2
                or isinstance(explicit_source_span[0], bool)
                or isinstance(explicit_source_span[1], bool)
            ):
                raise ValueError(
                    f"source_char_span/source_span must be [start,end]: {explicit_source_span!r}"
                )
            raw_source_span = [int(explicit_source_span[0]), int(explicit_source_span[1])]
            if not raw_source_span[0] < raw_source_span[1]:
                raise ValueError(
                    f"source_char_span/source_span must be non-empty: {raw_source_span!r}"
                )
        block_source_span = block_locator.get("source_char_span")
        if block_source_span is None:
            block_source_span = block_locator.get("source_span")
        if (
            isinstance(block_source_span, (list, tuple))
            and len(block_source_span) == 2
            and not isinstance(block_source_span[0], bool)
            and not isinstance(block_source_span[1], bool)
        ):
            block_source_span = [int(block_source_span[0]), int(block_source_span[1])]
        else:
            block_source_span = None
        if raw_source_span is not None and block_source_span is not None:
            if not (
                block_source_span[0]
                <= raw_source_span[0]
                < raw_source_span[1]
                <= block_source_span[1]
            ):
                raise ValueError(
                    f"source target outside block source span: {raw_source_span!r}, "
                    f"block={block_source_span!r}"
                )
        span = target.get("char_span") or [0, len(block.text)]
        if (
            not isinstance(span, (list, tuple))
            or len(span) != 2
            or isinstance(span[0], bool)
            or isinstance(span[1], bool)
        ):
            raise ValueError(f"char_span must be [start,end]: {span!r}")
        start, end = int(span[0]), int(span[1])
        if not (0 <= start < end <= len(block.text)):
            raise ValueError(f"text target outside block span: {span!r}, length={len(block.text)}")
        object_id = _id(
            "object", article_id, item["asset_id"], item.get("member_path"), block.kind, block.index
        )
        locator = {
            "article_id": article_id,
            "asset_id": item["asset_id"],
            "source_path": item["source_path"],
            "relative_path": item.get("relative_path"),
            "member_path": item.get("member_path"),
            "source_format": item.get("source_format"),
            "materialized_source_path": materialized_source_path,
            "block_kind": block.kind,
            "block_index": block.index,
            "page": block_locator.get("page")
            if block_locator.get("page") is not None
            else (block.index if block.kind == "page" else None),
            "char_span": [start, end],
        }
        locator.update({key: value for key, value in block_locator.items() if value is not None})
        locator["char_span"] = [start, end]
        if raw_source_span is not None:
            # Keep the caller's raw interval verbatim.  It is authoritative even
            # when the same target also carries a normalized char_span.
            locator["source_char_span"] = list(raw_source_span)
            locator["source_span"] = list(raw_source_span)
            locator["source_span_scope"] = "explicit_target"
        elif block_source_span is not None and start == 0 and end == len(block.text):
            # A full normalized block can safely retain the reader's aggregate
            # raw interval.  It is block-scoped, not a normalized offset map.
            locator["source_char_span"] = list(block_source_span)
            locator["source_span"] = list(block_source_span)
            locator["source_span_scope"] = "block"
        else:
            # A partial normalized subspan has no exact raw mapping. Remove the
            # block interval inherited above instead of fabricating base+offset.
            locator.pop("source_char_span", None)
            locator.pop("source_span", None)
            locator["source_span_scope"] = "unavailable"
            locator["source_span_unavailable_reason"] = (
                "normalized_subspan_without_explicit_raw_span"
            )
        if target.get("bbox") is not None:
            if routing.get("route") == "text_claim":
                raise ValueError("text claims use char spans; bbox is reserved for visual routes")
            bbox = target.get("bbox")
            if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
                raise ValueError(f"target bbox must contain four coordinates: {bbox!r}")
            locator["bbox"] = [float(value) for value in bbox]
            locator["coordinate_space"] = (
                "pdf_points" if item.get("source_format") == "pdf" else "source_image_pixels"
            )
        objects.append(
            {
                "schema_version": SCHEMA_VERSION,
                "article_id": article_id,
                "asset_id": item["asset_id"],
                "member_path": item.get("member_path"),
                "source_format": item.get("source_format"),
                "object_id": object_id,
                "object_type": "text_block",
                "route": routing["route"],
                "locator": locator,
            }
        )
        unit_id = _id("unit", object_id, "text", start, end)
        unit = {
            "schema_version": SCHEMA_VERSION,
            "article_id": article_id,
            "asset_id": item["asset_id"],
            "object_id": object_id,
            "unit_id": unit_id,
            "unit_type": "text",
            "kind": "text_block",
            "text": block.text[start:end],
            "locator": locator,
            "extraction_path": "text_layer",
        }
        unit["content_path"] = _write_unit_file(artifact_root, unit)
        units.append(unit)
        for match in _CAPTION_RE.finditer(block.text[start:end]):
            caption_start, caption_end = start + match.start(1), start + match.end(1)
            caption_id = _id("unit", object_id, "caption", caption_start, caption_end)
            caption_locator = {**locator, "char_span": [caption_start, caption_end]}
            # A caption is always a normalized subspan of the parent block here;
            # do not add its normalized offset to any raw block start. A caller
            # that needs exact caption raw coordinates must supply them explicitly
            # through a separate materialization target.
            caption_locator.pop("source_char_span", None)
            caption_locator.pop("source_span", None)
            caption_locator["source_span_scope"] = "unavailable"
            caption_locator["source_span_unavailable_reason"] = (
                "normalized_caption_without_explicit_raw_span"
            )
            caption = {
                "schema_version": SCHEMA_VERSION,
                "article_id": article_id,
                "asset_id": item["asset_id"],
                "object_id": object_id,
                "unit_id": caption_id,
                "unit_type": "text",
                "kind": "caption_or_reference",
                "text": match.group(1),
                "locator": caption_locator,
                "extraction_path": "text_layer",
            }
            caption["content_path"] = _write_unit_file(artifact_root, caption)
            units.append(caption)
    if matched_target_indexes != set(range(len(targets))):
        missing = sorted(set(range(len(targets))) - matched_target_indexes)
        raise ValueError(f"text materialization target did not identify a source block: {missing}")
    return objects, units


def _materialize_visual_route(
    *,
    article_id: str,
    item: Mapping[str, Any],
    routing: Mapping[str, Any],
    artifact_root: Path,
    scratch_root: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Materialize a figure/image region without inventing a table object."""

    targets = [
        target
        for target in routing.get("materialization_targets") or ()
        if isinstance(target, Mapping)
    ]
    if not targets:
        raise ValueError("visual materialization requires an explicit page/frame/bbox target")
    objects: list[dict[str, Any]] = []
    units: list[dict[str, Any]] = []
    # Rehomed units can be hard links. Each source needs its own crop directory
    # so a later source cannot overwrite pixels already bound to an earlier unit.
    crops_root = artifact_root / "crops"
    crops_root.mkdir(parents=True, exist_ok=True)
    source_crops = Path(tempfile.mkdtemp(prefix="figure-", dir=str(crops_root)))
    with _source_file(item, scratch_root=scratch_root) as source:
        materialized_source_path = _persist_source(source, item, artifact_root)
        source_format = str(item.get("source_format") or source.suffix.lstrip(".")).lower()
        for target_index, target in enumerate(targets, 1):
            if source_format == "pdf":
                from .pdf_render import render_pdf_region

                page_number = int(target.get("page") or 0)
                if page_number < 1:
                    raise ValueError("PDF figure target requires a positive page")
                raw_bbox = target.get("bbox")
                bbox = [float(value) for value in raw_bbox] if raw_bbox is not None else None
                target_path = source_crops / f"figure-{target_index:04d}.png"
                target_path.parent.mkdir(parents=True, exist_ok=True)
                image, rendered_bbox = render_pdf_region(source, page_number, bbox, dpi=150)
                image.save(str(target_path))
                locator = {
                    "article_id": article_id,
                    "asset_id": item["asset_id"],
                    "source_path": item["source_path"],
                    "member_path": item.get("member_path"),
                    "source_format": source_format,
                    "materialized_source_path": materialized_source_path,
                    "page": page_number,
                    "bbox": [float(value) for value in rendered_bbox],
                    "coordinate_space": "pdf_points",
                }
            else:
                from PIL import Image, ImageOps

                if source_format not in {"png", "jpeg", "jpg", "tiff", "tif", "gif", "webp"}:
                    raise ValueError(
                        f"figure route requires an image/PDF source, got {source_format!r}"
                    )
                frame = int(target.get("frame") or 1)
                with Image.open(source) as image:
                    frame_count = int(getattr(image, "n_frames", 1))
                    if frame < 1 or frame > frame_count:
                        raise ValueError(f"image frame target is outside source: {frame}")
                    image.seek(frame - 1)
                    rendered = ImageOps.exif_transpose(image.convert("RGB"))
                    raw_bbox = target.get("bbox") or [0, 0, rendered.width, rendered.height]
                    if not isinstance(raw_bbox, (list, tuple)) or len(raw_bbox) != 4:
                        raise ValueError("image figure bbox must contain four coordinates")
                    bbox = [float(value) for value in raw_bbox]
                    if (
                        bbox[0] < 0
                        or bbox[1] < 0
                        or bbox[2] > rendered.width
                        or bbox[3] > rendered.height
                        or bbox[0] >= bbox[2]
                        or bbox[1] >= bbox[3]
                    ):
                        raise ValueError(f"image figure bbox is outside source: {bbox}")
                    target_path = source_crops / f"figure-{target_index:04d}.png"
                    target_path.parent.mkdir(parents=True, exist_ok=True)
                    rendered.crop(tuple(round(value) for value in bbox)).save(target_path)
                    locator = {
                        "article_id": article_id,
                        "asset_id": item["asset_id"],
                        "source_path": item["source_path"],
                        "member_path": item.get("member_path"),
                        "source_format": source_format,
                        "materialized_source_path": materialized_source_path,
                        "frame": frame,
                        "bbox": bbox,
                        "coordinate_space": "source_image_pixels",
                    }
            object_id = _id(
                "object",
                article_id,
                item["asset_id"],
                item.get("member_path"),
                "figure",
                target_index,
            )
            unit_id = _id("unit", object_id, "image_region")
            objects.append(
                {
                    "schema_version": SCHEMA_VERSION,
                    "article_id": article_id,
                    "asset_id": item["asset_id"],
                    "member_path": item.get("member_path"),
                    "source_format": item.get("source_format"),
                    "object_id": object_id,
                    "object_type": "figure",
                    "route": routing["route"],
                    "locator": locator,
                }
            )
            unit = {
                "schema_version": SCHEMA_VERSION,
                "article_id": article_id,
                "asset_id": item["asset_id"],
                "object_id": object_id,
                "unit_id": unit_id,
                "unit_type": "image_region",
                "kind": "figure",
                "locator": locator,
                "extraction_path": "visual_render",
                "content_path": str(target_path),
            }
            units.append(unit)
    return objects, units


def _explicit_caption_links(
    objects: list[Mapping[str, Any]], units: list[Mapping[str, Any]]
) -> list[dict[str, Any]]:
    """Bind only explicit Table/Figure identifiers; semantic guesses stay hypotheses."""

    identifiers: dict[str, list[str]] = {}
    for obj in objects:
        locator = obj.get("locator") or {}
        sheet = str(locator.get("sheet") or "")
        found = re.findall(r"(?i)\b(?:table|fig(?:ure)?)\s*([s\w.-]+)", sheet)
        for token in found:
            identifiers.setdefault(token.lower(), []).append(str(obj["object_id"]))
    links = []
    for unit in units:
        if unit.get("kind") != "caption_or_reference":
            continue
        found = re.findall(r"(?i)\b(?:table|fig(?:ure)?)\s*([s\w.-]+)", str(unit.get("text") or ""))
        for token in found:
            targets = identifiers.get(token.lower(), [])
            if len(targets) != 1:
                continue
            links.append(
                {
                    "schema_version": SCHEMA_VERSION,
                    "link_id": _id("link", "explicit-caption", unit["unit_id"], targets[0]),
                    "type": "annotates",
                    "mechanism": "broadcast",
                    "from_unit_id": unit["unit_id"],
                    "to_object_id": targets[0],
                    "evidence": {"text": unit.get("text"), "locator": unit.get("locator")},
                    "confidence": "explicit",
                }
            )
    return links


def materialize_routed(
    *,
    article_id: str,
    inventory: list[Mapping[str, Any]],
    routing: list[Mapping[str, Any]],
    output_root: str | Path,
    cache_root: str | Path | None = None,
) -> dict[str, Any]:
    """Materialize selected scopes and retain readable text for relevance review.

    The input is limited to inventory and asset-routing results. Cross-material
    relationship evidence is assessed later and is not an input here.
    """

    output = Path(output_root).expanduser().resolve()
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=True)
    units_root = output / "units"
    units_root.mkdir()
    cache = Path(cache_root).expanduser().resolve() if cache_root else None
    if cache:
        cache.mkdir(parents=True, exist_ok=True)
    by_key = {
        (str(item.get("asset_id")), item.get("member_path")): dict(item) for item in inventory
    }
    if len(by_key) != len(inventory):
        raise ValueError("inventory contains duplicate asset_id/member_path entries")
    objects: list[dict[str, Any]] = []
    units: list[dict[str, Any]] = []
    links: list[dict[str, Any]] = []
    cache_hits = 0
    seen_routes: set[tuple[str, str | None]] = set()
    with tempfile.TemporaryDirectory(
        prefix=".curator-materialize-", dir=str(output.parent)
    ) as scratch:
        scratch_root = Path(scratch)
        for route in routing:
            if route.get("route") in {"container", "unsupported"}:
                continue
            key = (str(route.get("asset_id")), route.get("member_path"))
            if key in seen_routes:
                raise ValueError(f"duplicate materialization route: {key!r}")
            seen_routes.add(key)
            item = by_key.get(key)
            if item is None:
                raise ValueError(f"routing refers to unknown inventory asset: {key}")
            if route.get("route") == "irrelevant":
                # Reconnaissance searches are navigation, not a full-source no-data
                # verdict. Keep every readable text block for later relevance assessment.
                if str(item.get("source_format") or "").lower() not in {
                    "pdf",
                    "docx",
                    "html",
                    "htm",
                    "xhtml",
                    "xml",
                    "txt",
                    "md",
                    "json",
                    "jsonl",
                }:
                    continue
                with _source_file(item, scratch_root=scratch_root) as source:
                    blocks = extract_fulltext_blocks(source)
                targets = [{"block_index": block.index} for block in blocks if block.text.strip()]
                if not targets:
                    continue
                route = {**route, "route": "text_claim", "materialization_targets": targets}
            selection = json.dumps(
                route.get("materialization_targets") or [], sort_keys=True, default=str
            )
            content_id = _content_identifier(item, scratch_root=scratch_root)
            cache_key = _safe_filename(f"{CONFIG_VERSION}:{content_id}:{selection}")
            bundle_path = cache / cache_key / "bundle.json" if cache else None
            if bundle_path and bundle_path.is_file():
                bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
                cache_hits += 1
            else:
                artifact_root = (bundle_path.parent / "units") if bundle_path else units_root
                if route["route"] == "text_claim":
                    found_objects, found_units = _materialize_text_route(
                        article_id=article_id,
                        item=item,
                        routing=route,
                        artifact_root=artifact_root,
                        scratch_root=scratch_root,
                    )
                    found_links = []
                elif route["route"] == "figure_measurement":
                    found_objects, found_units = _materialize_visual_route(
                        article_id=article_id,
                        item=item,
                        routing=route,
                        artifact_root=artifact_root,
                        scratch_root=scratch_root,
                    )
                    found_links = []
                else:
                    found_objects, found_units, found_links = _materialize_table_route(
                        article_id=article_id,
                        item=item,
                        routing=route,
                        artifact_root=artifact_root,
                        scratch_root=scratch_root,
                    )
                    if item.get("source_format") == "pdf":
                        # Table selectors use sheet/row/column, while native
                        # prose uses pages. Reuse the reader's physical page
                        # locations, not the incompatible table target shape.
                        pages = sorted(
                            {
                                obj["locator"]["page"]
                                for obj in found_objects
                                if obj.get("locator", {}).get("page") is not None
                            }
                        )
                        text_route = {
                            **route,
                            "materialization_targets": [{"page": page} for page in pages],
                        }
                        text_objects, text_units = _materialize_text_route(
                            article_id=article_id,
                            item=item,
                            routing=text_route,
                            artifact_root=artifact_root,
                            scratch_root=scratch_root,
                        )
                        found_objects.extend(text_objects)
                        found_units.extend(text_units)
                bundle = {"objects": found_objects, "units": found_units, "links": found_links}
                if bundle_path:
                    _atomic_json(bundle_path, bundle)
            bundle = _rehome_cached_bundle(bundle, output)
            objects.extend(bundle["objects"])
            units.extend(bundle["units"])
            links.extend(bundle["links"])
    links.extend(_explicit_caption_links(objects, units))
    _write_jsonl(output / "objects.jsonl", objects)
    _write_jsonl(output / "units.jsonl", units)
    _write_jsonl(output / "unit_links.jsonl", links)
    _write_jsonl(units_root / "unit_index.jsonl", units)
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "stage": "6c",
        "article_id": article_id,
        "config_version": CONFIG_VERSION,
        "object_count": len(objects),
        "unit_count": len(units),
        "link_count": len(links),
        "cache_hits": cache_hits,
        "objects_file": "objects.jsonl",
        "units_file": "units.jsonl",
        "unit_links_file": "unit_links.jsonl",
        "units_root": "units",
    }
    sandbox_manifest = build_source_manifest(
        article_id=article_id,
        inventory=inventory,
        routing=routing,
    )
    sandbox_root = output / "source_runtime"
    sandbox_root.mkdir(parents=True, exist_ok=True)
    sandbox_manifest["scratch_root"] = str(sandbox_root / "scratch")
    sandbox_manifest["trace_file"] = str(sandbox_root / "analysis_trace.jsonl")
    (sandbox_root / "scratch").mkdir(parents=True, exist_ok=True)
    write_source_manifest(output / "source_manifest.json", sandbox_manifest)
    manifest["source_manifest_file"] = "source_manifest.json"
    manifest["source_assets_copied"] = False
    _atomic_json(output / "materialization_manifest.json", manifest)
    return manifest


__all__ = ["materialize_routed"]
