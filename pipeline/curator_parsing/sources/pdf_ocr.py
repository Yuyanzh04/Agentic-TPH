"""Explicit MinerU OCR preparation and cache contract for PDFs.

OCR is an input-preparation action.  Readers consume only a caller-supplied
cache directory and never call the service implicitly.
"""

from __future__ import annotations

import json
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Mapping, Sequence

from .pdf_render import pdf_page_size

_CACHE_VERSION = 1
_DEFAULT_TIMEOUT = 300


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def _source_record(path: Path) -> dict[str, Any]:
    stat = path.stat()
    return {
        "path": str(path.resolve()),
        "size": int(stat.st_size),
        "mtime_ns": int(stat.st_mtime_ns),
    }


def _requested_pages(path: Path, pages: Sequence[int] | None) -> list[int]:
    if pages is None:
        from .pdf_render import pdf_page_count

        values = list(range(1, int(pdf_page_count(path)) + 1))
    else:
        values = sorted({int(page) for page in pages})
    if not values or any(page < 1 for page in values):
        raise ValueError("OCR pages must contain positive PDF page numbers")
    return values


def _cache_matches(manifest: Mapping[str, Any], path: Path, pages: Sequence[int]) -> bool:
    return (
        manifest.get("cache_version") == _CACHE_VERSION
        and manifest.get("status") == "completed"
        and manifest.get("source") == _source_record(path)
        and manifest.get("requested_pages") == list(pages)
        and (Path(manifest.get("_cache_root", "")) / "raw_response.json").exists()
        and (Path(manifest.get("_cache_root", "")) / "tables.json").exists()
    )


class _MineruHTMLParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.rows: list[list[dict[str, Any]]] = []
        self._row: list[dict[str, Any]] | None = None
        self._cell_parts: list[str] | None = None
        self._cell_attrs: dict[str, str | None] = {}
        self._rowspan = 1
        self._colspan = 1

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag = tag.lower()
        if tag == "tr":
            self._row = []
        elif tag in {"td", "th"} and self._row is not None:
            values = dict(attrs)
            self._cell_parts = []
            self._cell_attrs = values
            try:
                self._rowspan = max(1, int(values.get("rowspan") or 1))
                self._colspan = max(1, int(values.get("colspan") or 1))
            except (TypeError, ValueError):
                self._rowspan = self._colspan = 1

    def handle_data(self, data: str) -> None:
        if self._cell_parts is not None:
            self._cell_parts.append(data)

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if tag in {"td", "th"} and self._cell_parts is not None and self._row is not None:
            raw = "".join(self._cell_parts)
            self._row.append(
                {
                    "raw_text": raw,
                    "text": " ".join(raw.split()),
                    "attrs": dict(self._cell_attrs),
                    "rowspan": int(self._rowspan),
                    "colspan": int(self._colspan),
                }
            )
            self._cell_parts = None
        elif tag == "tr" and self._row is not None:
            self.rows.append(self._row)
            self._row = None
        self._cell_parts = None if tag == "tr" else self._cell_parts

    def finish(self) -> list[list[dict[str, Any]]]:
        return self.rows


def _table_structure(table_html: str) -> dict[str, Any]:
    parser = _MineruHTMLParser()
    parser.feed(str(table_html))
    source_rows = parser.finish()
    occupied: dict[tuple[int, int], int] = {}
    raw_cells: list[dict[str, Any]] = []
    source_row_lengths: list[int] = []
    for row_number, row in enumerate(source_rows, 1):
        source_row_lengths.append(len(row))
        column = 1
        for cell in row:
            while (row_number, column) in occupied:
                column += 1
            cell_index = len(raw_cells)
            record = {
                **cell,
                "source_row": row_number,
                "source_column": column,
                "cell_index": cell_index,
            }
            raw_cells.append(record)
            rowspan = int(cell["rowspan"])
            colspan = int(cell["colspan"])
            for rr in range(row_number, row_number + rowspan):
                for cc in range(column, column + colspan):
                    if (rr, cc) in occupied:
                        record.setdefault("issues", []).append("span_overlap")
                    occupied[(rr, cc)] = cell_index
            column += colspan
    max_row = max((row for row, _column in occupied), default=0)
    max_column = max((column for _row, column in occupied), default=0)
    rows: list[list[Any]] = []
    cell_map: list[list[int | None]] = []
    for row in range(1, max_row + 1):
        rows.append([])
        cell_map.append([])
        for column in range(1, max_column + 1):
            cell_index = occupied.get((row, column))
            cell_map[-1].append(cell_index)
            rows[-1].append(raw_cells[cell_index]["text"] if cell_index is not None else None)
    expanded_widths = [len(row) for row in rows]
    issues: list[str] = []
    if len(set(expanded_widths)) > 1:
        issues.append("expanded_row_widths_differ")
    if len(set(source_row_lengths)) > 1:
        issues.append("source_row_cell_counts_differ")
    if any("issues" in cell for cell in raw_cells):
        issues.append("span_overlap")
    status = "partial" if issues else "complete"
    merged_regions = [
        {
            "row_range": [cell["source_row"], cell["source_row"] + int(cell["rowspan"]) - 1],
            "column_range": [
                cell["source_column"],
                cell["source_column"] + int(cell["colspan"]) - 1,
            ],
            "cell_index": cell["cell_index"],
            "value": cell["text"],
        }
        for cell in raw_cells
        if int(cell["rowspan"]) > 1 or int(cell["colspan"]) > 1
    ]
    return {
        "raw_html": str(table_html),
        "raw_cells": raw_cells,
        "rows": rows,
        "cell_map": cell_map,
        "source_row_lengths": source_row_lengths,
        "expanded_row_widths": expanded_widths,
        "merged_regions": merged_regions,
        "status": status,
        "issues": issues,
    }


def _content_list(result: Mapping[str, Any]) -> list[dict[str, Any]]:
    value = result.get("content_list")
    if isinstance(value, str):
        value = json.loads(value)
    if not isinstance(value, list):
        raise ValueError("MinerU response content_list is not a list")
    return [entry for entry in value if isinstance(entry, dict)]


def _table_records(
    path: Path, response: Mapping[str, Any], start_page: int, requested_pages: Sequence[int]
) -> list[dict[str, Any]]:
    results = response.get("results")
    if not isinstance(results, Mapping):
        raise ValueError("MinerU response has no results mapping")
    entries: list[dict[str, Any]] = []
    for result_name, result in results.items():
        if not isinstance(result, Mapping):
            continue
        for entry_index, entry in enumerate(_content_list(result), 1):
            if entry.get("type") != "table":
                continue
            raw_page_idx = int(entry.get("page_idx", 0))
            page = start_page + raw_page_idx
            if page not in requested_pages:
                continue
            html = str(entry.get("table_body") or "")
            structure = _table_structure(html)
            bbox_raw = entry.get("bbox")
            normalized = (
                list(bbox_raw)
                if isinstance(bbox_raw, (list, tuple)) and len(bbox_raw) == 4
                else None
            )
            page_size = pdf_page_size(path, page)
            bbox_points = None
            coordinate_issue = None
            if normalized is not None:
                try:
                    values = [float(value) for value in normalized]
                    normalized = values
                    if any(value < 0 or value > 1000 for value in values):
                        coordinate_issue = "bbox_outside_normalized1000"
                    else:
                        bbox_points = [
                            values[0] * page_size[0] / 1000.0,
                            values[1] * page_size[1] / 1000.0,
                            values[2] * page_size[0] / 1000.0,
                            values[3] * page_size[1] / 1000.0,
                        ]
                except (TypeError, ValueError):
                    coordinate_issue = "bbox_not_numeric"
            else:
                coordinate_issue = "bbox_missing"
            issues = list(structure["issues"])
            if coordinate_issue:
                issues.append(coordinate_issue)
            entries.append(
                {
                    "page": page,
                    "page_idx_raw": raw_page_idx,
                    "result_file": str(result_name),
                    "entry_index": entry_index,
                    "caption_raw": entry.get("table_caption"),
                    "footnote_raw": entry.get("table_footnote"),
                    "bbox_normalized1000": normalized,
                    "bbox_pdf_points": bbox_points,
                    "page_size_pdf_points": [float(page_size[0]), float(page_size[1])],
                    "quality_status": "partial" if issues else "complete",
                    "issues": issues,
                    **structure,
                }
            )
    return entries


def load_pdf_ocr_cache(path: Path, cache_root: Path) -> dict[str, Any] | None:
    """Load a matching prepared cache without any provider call."""

    root = Path(cache_root)
    manifest_path = root / "manifest.json"
    tables_path = root / "tables.json"
    raw_path = root / "raw_response.json"
    if not manifest_path.exists() or not tables_path.exists() or not raw_path.exists():
        return None
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        tables = json.loads(tables_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(manifest, dict) or not isinstance(tables, list):
        return None
    if manifest.get("cache_version") != _CACHE_VERSION or manifest.get("status") != "completed":
        return None
    if manifest.get("source") != _source_record(Path(path)):
        return None
    return {"cache_root": str(root), "manifest": manifest, "tables": tables}


def prepare_pdf_ocr(
    path: Path,
    cache_root: Path,
    *,
    pages: Sequence[int] | None = None,
    timeout: int | None = None,
) -> dict[str, Any]:
    """Call configured MinerU once, persist raw/structured output, return cache.

    The cache directory is mandatory so a system-wide implicit cache cannot
    hide a missing OCR preparation step.
    """

    source = Path(path)
    root = Path(cache_root)
    requested = _requested_pages(source, pages)
    existing = load_pdf_ocr_cache(source, root)
    if existing is not None and existing["manifest"].get("requested_pages") == requested:
        return {**existing, "cache_hit": True}
    from core_engine.config import load_settings

    settings = load_settings().pipeline
    if not settings.mineru_enabled:
        raise RuntimeError("MINERU_ENABLED is false; explicit OCR preparation is required")
    import requests

    start_page = min(requested)
    end_page = max(requested)
    data = {
        "backend": "pipeline",
        "parse_method": "auto",
        "table_enable": "true",
        "return_content_list": "true",
        "return_md": "false",
        "formula_enable": "false",
        "image_analysis": "false",
        "start_page_id": str(start_page - 1),
        "end_page_id": str(end_page - 1),
    }
    root.mkdir(parents=True, exist_ok=True)
    with source.open("rb") as handle:
        response = requests.post(
            settings.mineru_service_url.rstrip("/") + "/file_parse",
            files={"files": (source.name, handle, "application/pdf")},
            data=data,
            timeout=int(timeout or _DEFAULT_TIMEOUT),
        )
    raw = response.json()
    _write_json(root / "raw_response.json", raw)
    response.raise_for_status()
    if not isinstance(raw, dict) or raw.get("status") != "completed":
        raise RuntimeError(
            f"MinerU did not complete: {raw.get('status') if isinstance(raw, dict) else type(raw).__name__}"
        )
    results = _table_records(source, raw, start_page, requested)
    status = "completed"
    manifest = {
        "cache_version": _CACHE_VERSION,
        "status": status,
        "source": source,
        "requested_pages": requested,
        "request": {key: value for key, value in data.items()},
        "response": {
            "status": raw.get("status"),
            "backend": raw.get("backend"),
            "version": raw.get("version"),
            "task_id": raw.get("task_id"),
            "response_url": raw.get("result_url"),
        },
        "table_count": len(results),
        "quality_status": "partial"
        if any(item["quality_status"] == "partial" for item in results)
        else "complete",
    }
    manifest["source"] = _source_record(source)
    manifest["_cache_root"] = str(root.resolve())
    _write_json(root / "tables.json", results)
    _write_json(root / "manifest.json", manifest)
    return {"cache_root": str(root), "manifest": manifest, "tables": results, "cache_hit": False}


def transcribe_visual_unit(*args: Any, **kwargs: Any) -> dict[str, Any]:
    """Delegate one original-pixel OCR call to the injected provider adapter."""

    from .ocr_transcription import transcribe_visual_unit as _transcribe

    return _transcribe(*args, **kwargs)


def materialize_ocr_derived_units(
    *args: Any, **kwargs: Any
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Materialize OCR auxiliary units without changing the MinerU cache."""

    from .ocr_transcription import materialize_ocr_derived_units as _materialize

    return _materialize(*args, **kwargs)


__all__ = [
    "load_pdf_ocr_cache",
    "prepare_pdf_ocr",
    "transcribe_visual_unit",
    "materialize_ocr_derived_units",
]
