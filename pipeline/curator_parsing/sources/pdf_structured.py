"""Native PDF text and physical-layout helpers.

PDFium owns rendering.  pdfplumber owns born-digital text spans and word
geometry.  The layout reader only uses page geometry and repeated physical
word positions; it never uses biological field values to repair or pair rows.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
import copy
import os
import re
import subprocess
import time
from typing import Any

import pdfplumber

from .pdf_render import pdf_page_count, pdf_page_size


_WORD_X_TOLERANCE = 3
_WORD_Y_TOLERANCE = 3
_ROW_TOLERANCE = 2.25
_COLUMN_TOLERANCE = 4.0


def _page_checked(document: Any, page: int) -> Any:
    page_number = int(page)
    if page_number < 1 or page_number > len(document.pages):
        raise ValueError(f"PDF page is outside source: {page_number}")
    return document.pages[page_number - 1]


def _word(value: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "text": str(value.get("text") or ""),
        "x0": float(value.get("x0", 0.0)),
        "top": float(value.get("top", 0.0)),
        "x1": float(value.get("x1", value.get("x0", 0.0))),
        "bottom": float(value.get("bottom", value.get("top", 0.0))),
    }


def extract_pdf_page_text(
    path: Path, page: int, bbox: list[float] | tuple[float, ...] | None = None
) -> str:
    """Read the shared native page text; crops retain the same pdfplumber rules."""
    if bbox is None:
        return str(_native_page(path, page)["text"])
    if len(bbox) != 4:
        raise ValueError("PDF text bbox must contain four coordinates")
    with pdfplumber.open(str(path)) as document:
        target = _page_checked(document, page).crop(
            tuple(float(value) for value in bbox), strict=False
        )
        return str(
            target.extract_text(x_tolerance=_WORD_X_TOLERANCE, y_tolerance=_WORD_Y_TOLERANCE) or ""
        )


def extract_pdf_reading_text(path: Path, page: int, bbox=None) -> str:
    """Read native PDF content order for the model, preserving word spacing.

    Geometric row/cell readers keep their own text and offsets. Sorting all
    page words by height interleaves columns in article captions.
    """
    import pymupdf

    with pymupdf.open(path) as document:
        if not 1 <= int(page) <= len(document):
            raise ValueError(f"PDF page is outside source: {page}")
        clip = pymupdf.Rect(bbox) if bbox is not None else None
        return document[int(page) - 1].get_text("text", sort=False, clip=clip)


def extract_pdf_metadata(path: Path) -> dict[str, Any]:
    return copy.deepcopy(pdf_native_preflight(path)["metadata"])


def extract_pdf_page_words(path: Path, page: int) -> list[dict[str, Any]]:
    return copy.deepcopy(_native_page(path, page)["words"])


def extract_pdf_page_rows(path: Path, page: int) -> dict[str, Any]:
    return copy.deepcopy(_native_page(path, page)["layout"])


def _native_page(path: Path, page: int) -> dict[str, Any]:
    document = pdf_native_preflight(path)
    number = int(page)
    if not 1 <= number <= document["page_count"]:
        raise ValueError(f"PDF page is outside source: {number}")
    return document["pages"][number - 1]


def _group_rows(words: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: list[dict[str, Any]] = []
    for word in sorted(words, key=lambda item: (item["top"], item["x0"])):
        row = next(
            (
                candidate
                for candidate in reversed(grouped)
                if abs(float(candidate["top"]) - float(word["top"])) <= _ROW_TOLERANCE
            ),
            None,
        )
        if row is None:
            row = {"top": word["top"], "bottom": word["bottom"], "words": []}
            grouped.append(row)
        row["words"].append(word)
        row["top"] = min(float(row["top"]), float(word["top"]))
        row["bottom"] = max(float(row["bottom"]), float(word["bottom"]))
    for row in grouped:
        row["words"].sort(key=lambda item: (item["x0"], item["top"]))
    return grouped


def _cluster_starts(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Cluster repeated x starts, retaining the physical rows they occupy."""

    clusters: list[dict[str, Any]] = []
    for row_index, row in enumerate(rows):
        for word in row["words"]:
            x0 = float(word["x0"])
            cluster = next(
                (
                    candidate
                    for candidate in reversed(clusters)
                    if abs(float(candidate["mean"]) - x0) <= _COLUMN_TOLERANCE
                ),
                None,
            )
            if cluster is None:
                cluster = {"mean": x0, "values": [], "rows": set()}
                clusters.append(cluster)
            cluster["values"].append(x0)
            cluster["rows"].add(row_index)
            cluster["mean"] = sum(cluster["values"]) / len(cluster["values"])
    return sorted(clusters, key=lambda item: float(item["mean"]))


def _layout_columns(rows: list[dict[str, Any]], page_width: float) -> tuple[list[float], list[int]]:
    del page_width
    clusters = _cluster_starts(rows)
    if not clusters:
        return [], []
    minimum_coverage = max(3, min(len(rows), (len(rows) + 4) // 5))
    supported = [cluster for cluster in clusters if len(cluster["rows"]) >= minimum_coverage]
    if len(supported) < 2:
        return [], []

    # Choose the physical line whose word starts cover the most recurring
    # columns.  This is a layout signal; values are never inspected.
    best_row_index = -1
    best_score = (-1, -1, 0)
    for row_index, row in enumerate(rows):
        starts = [float(word["x0"]) for word in row["words"]]
        coverage = sum(
            any(abs(float(cluster["mean"]) - x0) <= _COLUMN_TOLERANCE for cluster in supported)
            for x0 in starts
        )
        score = (coverage, len(row["words"]), -row_index)
        if score > best_score:
            best_score = score
            best_row_index = row_index
    if best_row_index < 0 or best_score[0] < 2:
        return [], []

    selected: list[float] = []
    for word in rows[best_row_index]["words"]:
        x0 = float(word["x0"])
        match = next(
            (
                float(cluster["mean"])
                for cluster in supported
                if abs(float(cluster["mean"]) - x0) <= _COLUMN_TOLERANCE
            ),
            None,
        )
        if match is not None and not any(
            abs(match - previous) <= _COLUMN_TOLERANCE for previous in selected
        ):
            selected.append(match)
    selected.sort()
    if len(selected) < 2:
        return [], []
    return selected, [best_row_index + 1]


def _cell_for_words(words: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "text": " ".join(str(word["text"]) for word in words).strip(),
        "bbox": [
            min(float(word["x0"]) for word in words),
            min(float(word["top"]) for word in words),
            max(float(word["x1"]) for word in words),
            max(float(word["bottom"]) for word in words),
        ],
        "words": [
            {
                "text": str(word["text"]),
                "bbox": [
                    float(word["x0"]),
                    float(word["top"]),
                    float(word["x1"]),
                    float(word["bottom"]),
                ],
            }
            for word in words
        ],
    }


def _ruled_table_rows(
    pdf_page: Any, words: list[dict[str, Any]], tables=None
) -> list[dict[str, Any]]:
    """Read cells bounded by actual PDF rules, keeping text outside the tables.

    A multiline cell is one source value. No biological text or row labels
    participate in detecting cells; unruled pages retain the existing reader.
    """

    def visible_box(box):
        left, top, right, bottom = pdf_page.bbox
        return (
            box is not None
            and len(box) == 4
            and left <= box[0] < box[2] <= right
            and top <= box[1] < box[3] <= bottom
        )

    # PDF vector decorations can extend outside the visible page and be
    # mistaken for ruled cells. They cannot supply an original crop.
    # Reject that candidate intact; the native page reader retains text.
    tables = [
        table
        for table in (pdf_page.find_tables() if tables is None else tables)
        if len(table.rows) >= 2
        and len(table.columns) >= 2
        and visible_box(table.bbox)
        and all(visible_box(row.bbox) for row in table.rows)
        and all(visible_box(cell) for row in table.rows for cell in row.cells if cell is not None)
    ]
    if not tables:
        return []
    result = []
    for table_index, table in enumerate(tables, 1):
        extracted = table.extract(x_tolerance=_WORD_X_TOLERANCE, y_tolerance=_WORD_Y_TOLERANCE)
        for row_index, (geometry, values) in enumerate(zip(table.rows, extracted), 1):
            cells = []
            for bbox, value in zip(geometry.cells, values):
                if bbox is None:
                    cells.append(None)
                    continue
                x0, top, x1, bottom = bbox
                contained = [
                    word
                    for word in words
                    if x0 <= (word["x0"] + word["x1"]) / 2 < x1
                    and top <= (word["top"] + word["bottom"]) / 2 < bottom
                ]
                cell = _cell_for_words(contained) if contained else {"words": []}
                cell.update(text=str(value or ""), bbox=list(bbox))
                cells.append(cell)
            result.append(
                {
                    "bbox": list(geometry.bbox),
                    "cells": cells,
                    "text": "\t".join(str(value or "") for value in values),
                    "table_index": table_index,
                    "table_row": row_index,
                }
            )
    outside = [
        word
        for word in words
        if not any(
            table.bbox[0] <= (word["x0"] + word["x1"]) / 2 < table.bbox[2]
            and table.bbox[1] <= (word["top"] + word["bottom"]) / 2 < table.bbox[3]
            for table in tables
        )
    ]
    for row in _group_rows(outside):
        cell = _cell_for_words(row["words"])
        result.append({"bbox": cell["bbox"], "cells": [cell], "text": cell["text"]})
    result.sort(key=lambda row: (row["bbox"][1], row["bbox"][0]))
    width = max(len(row["cells"]) for row in result)
    for index, row in enumerate(result, 1):
        row["row"] = index
        row["cells"].extend([None] * (width - len(row["cells"])))
    return result


def fragmented_rule_columns(page: Any) -> dict[str, Any] | None:
    """Read column divisions printed as adjacent thin horizontal rectangles.

    Some PDF tables have segmented header/total rules without vertical cell
    borders. Require two matching full-width rules, with the second allowed
    to merge columns. Values, gene names and text order play no role.
    """
    if page.images or page.curves or page.lines:
        return None
    rectangles = list(page.rects)
    if not rectangles or any(
        r["bottom"] - r["top"] > 1.0 or r["top"] < 0 or r["bottom"] > page.height
        for r in rectangles
    ):
        return None
    groups: list[dict[str, Any]] = []
    for rect in sorted(rectangles, key=lambda r: (r["top"], r["x0"])):
        if rect["x1"] - rect["x0"] < 8.0:
            continue  # Tiny corner/junction squares are not columns.
        group = next((g for g in groups if abs(g["y"] - rect["top"]) <= 0.75), None)
        if group is None:
            group = {"y": rect["top"], "segments": []}
            groups.append(group)
        group["segments"].append(rect)
    candidates = []
    for group in groups:
        segments = sorted(group["segments"], key=lambda r: r["x0"])
        if len(segments) < 2 or any(
            abs(b["x0"] - a["x1"]) > 1.0 for a, b in zip(segments, segments[1:])
        ):
            continue
        bounds = [segments[0]["x0"]]
        bounds.extend((a["x1"] + b["x0"]) / 2 for a, b in zip(segments, segments[1:]))
        bounds.append(segments[-1]["x1"])
        candidates.append({"boundaries": bounds, "y": group["y"]})

    def repeated_divisions(candidate):
        bounds = candidate["boundaries"]
        return sum(
            len(other["boundaries"]) == len(bounds)
            and all(abs(a - b) <= 1.0 for a, b in zip(bounds, other["boundaries"]))
            for other in candidates
        )

    # Repeated header/body rules outweigh extra decorative splits in a total
    # row. A sparse continuation can still use one rule plus a merged total.
    for candidate in sorted(
        candidates, key=lambda c: (repeated_divisions(c), len(c["boundaries"])), reverse=True
    ):
        bounds = candidate["boundaries"]
        if len(bounds) < 4:
            continue
        supporting = [
            other["y"]
            for other in candidates
            if other is not candidate
            and abs(other["y"] - candidate["y"]) > 1.0
            and abs(other["boundaries"][0] - bounds[0]) <= 1.0
            and abs(other["boundaries"][-1] - bounds[-1]) <= 1.0
            and all(min(abs(x - y) for y in bounds) <= 1.0 for x in other["boundaries"])
        ]
        if supporting and all(
            r["x0"] >= bounds[0] - 1 and r["x1"] <= bounds[-1] + 1 for r in rectangles
        ):
            return {"column_boundaries": bounds, "rule_y": [candidate["y"], *supporting]}
    return None


def _page_rows(
    pdf_page: Any, page: int, words: list[dict[str, Any]], tables=None
) -> dict[str, Any]:
    """Derive physical cells from the already parsed native page."""
    width, height = float(pdf_page.width), float(pdf_page.height)
    ruled_rows = _ruled_table_rows(pdf_page, words, tables)
    rule_layout = None if ruled_rows else fragmented_rule_columns(pdf_page)
    if ruled_rows:
        return {
            "page": int(page),
            "page_size": [float(width), float(height)],
            "column_count": max(len(row["cells"]) for row in ruled_rows),
            "column_starts": [],
            "column_boundaries": [],
            "header_rows": [],
            "layout_method": "native_ruled_cells",
            "rows": ruled_rows,
        }
    rows = _group_rows(words)
    if rule_layout:
        starts = rule_layout["column_boundaries"][:-1]
        header_rows = []
    else:
        starts, header_rows = _layout_columns(rows, float(width))
    if not starts:
        starts = [0.0]
    result_rows: list[dict[str, Any]] = []
    for row_index, row in enumerate(rows, 1):
        cells_words: list[list[dict[str, Any]]] = [[] for _ in starts]
        if len(starts) == 1 and starts[0] == 0.0:
            cells_words[0] = list(row["words"])
        else:
            for word in row["words"]:
                x0 = float(word["x0"])
                nearest = min(range(len(starts)), key=lambda index: abs(starts[index] - x0))
                if not rule_layout and abs(starts[nearest] - x0) <= _COLUMN_TOLERANCE:
                    column = nearest
                else:
                    column = max(
                        (index for index, start in enumerate(starts) if start <= x0),
                        default=0,
                    )
                cells_words[column].append(word)
        cells = [_cell_for_words(value) if value else None for value in cells_words]
        bbox = (
            [
                min(float(word["x0"]) for word in row["words"]),
                float(row["top"]),
                max(float(word["x1"]) for word in row["words"]),
                float(row["bottom"]),
            ]
            if row["words"]
            else None
        )
        result_rows.append(
            {
                "row": row_index,
                "text": " ".join(str(word["text"]) for word in row["words"]).strip(),
                "bbox": bbox,
                "cells": cells,
            }
        )
    boundaries: list[float] = []
    if rule_layout:
        boundaries = list(rule_layout["column_boundaries"])
    elif len(starts) > 1:
        boundaries = [max(0.0, starts[0] - 4.0)]
        boundaries.extend((left + right) / 2.0 for left, right in zip(starts, starts[1:]))
        boundaries.append(min(float(width), starts[-1] + 48.0))
    return {
        "page": int(page),
        "page_size": [float(width), float(height)],
        "column_count": len(starts),
        "column_starts": [float(value) for value in starts],
        "column_boundaries": boundaries,
        "header_rows": header_rows,
        **(
            {"layout_method": "native_fragmented_column_rules", "column_rule_evidence": rule_layout}
            if rule_layout
            else {}
        ),
        "rows": result_rows,
    }


def _page_visual_evidence(page: Any, tables=None) -> dict[str, Any]:
    """Inspect original image/vector objects without OCR or semantic guesses."""
    images = list(getattr(page, "images", ()) or ())
    rects = list(getattr(page, "rects", ()) or ())
    curves = list(getattr(page, "curves", ()) or ())
    lines = list(getattr(page, "lines", ()) or ())
    vector_count = len(rects) + len(curves) + len(lines)
    # A single frame/border is common on text pages.  Twenty or more
    # vector objects is a generic layout signal for a plot/table/drawing;
    # the exact counts remain in the provenance contract.
    # A ruled native-text table is already read cell by cell. Its
    # vector borders do not require a second OCR/vision extraction.
    # Keep the rendered page for verification; exclude only when every
    # vector is inside such a table and no image or curve is present.
    native_tables = []
    if rects or lines:
        native_tables = [
            table
            for table in (page.find_tables() if tables is None else tables)
            if len(table.rows) >= 2
            and len(table.columns) >= 2
            and any(str(cell or "").strip() for row in table.extract() for cell in row)
        ]
    native_table_only = bool(native_tables and vector_count and not images and not curves)
    if native_table_only:
        native_table_only = all(
            any(
                shape["x0"] >= table.bbox[0] - 1
                and shape["top"] >= table.bbox[1] - 1
                and shape["x1"] <= table.bbox[2] + 1
                and shape["bottom"] <= table.bbox[3] + 1
                for table in native_tables
            )
            for shape in [*rects, *lines]
        )
    fragmented = fragmented_rule_columns(page) if not native_table_only else None
    # Column dividers do not establish multiline cell boundaries.
    # Retain original pixels for these partially ruled tables.
    trigger = bool(images) or vector_count >= 20 or bool(fragmented)
    reasons = []
    if fragmented:
        reasons.append("fragmented_table_requires_visual_rows")
    if images:
        reasons.append("embedded_images")
    if vector_count >= 20:
        reasons.append("complex_vector_surface")
    embedded_bbox = None
    if len(images) == 1 and vector_count == 0:
        from math import isfinite

        candidate = [float(images[0][key]) for key in ("x0", "top", "x1", "bottom")]
        if (
            all(isfinite(value) for value in candidate)
            and 0 <= candidate[0] < candidate[2] <= page.width
            and 0 <= candidate[1] < candidate[3] <= page.height
        ):
            embedded_bbox = candidate
    return {
        "native_table_only": native_table_only,
        "native_ruled_table_count": len(native_tables),
        "native_fragmented_column_rules": fragmented,
        "embedded_image_count": len(images),
        "embedded_image_bbox": embedded_bbox,
        "embedded_image_bbox_coordinate_space": "pdf_points" if embedded_bbox else None,
        "rect_count": len(rects),
        "curve_count": len(curves),
        "line_count": len(lines),
        "vector_object_count": vector_count,
        "trigger": trigger,
        "reason": "+".join(reasons) if reasons else None,
    }


def _poppler_preflight(path: Path) -> dict[str, Any]:
    """Run local file-level checks once; fonts never decide page readability."""
    results = {}
    for tool, args in (
        ("pdfinfo", []),
        ("pdffonts", []),
        ("pdfimages", ["-list"]),
        ("pdfdetach", ["-list"]),
    ):
        started = time.monotonic()
        try:
            result = subprocess.run(
                [tool, *args, str(path)],
                capture_output=True,
                timeout=30,
                env={**os.environ, "LC_ALL": "C"},
            )
        except FileNotFoundError:
            import fitz

            doc = fitz.open(str(path))
            try:
                page_count = len(doc)
                img_count = sum(len(page.get_images(full=True)) for page in doc)
                emb_count = doc.embfile_count() if hasattr(doc, "embfile_count") else 0
            finally:
                doc.close()
            return {
                "pdfinfo": {
                    "stdout": f"Pages:          {page_count}\n",
                    "stderr": "",
                    "wall_seconds": 0.0,
                    "fallback": "pymupdf",
                },
                "pdffonts": {
                    "stdout": "name\n",
                    "stderr": "",
                    "wall_seconds": 0.0,
                    "fallback": "pymupdf",
                },
                "pdfimages": {
                    "stdout": f"images: {img_count}\n",
                    "stderr": "",
                    "wall_seconds": 0.0,
                    "fallback": "pymupdf",
                },
                "pdfdetach": {
                    "stdout": f"{emb_count} embedded files\n",
                    "stderr": "",
                    "wall_seconds": 0.0,
                    "fallback": "pymupdf",
                },
            }
        # Poppler's diagnostic output can include raw font-name bytes from an
        # embedded PDF. Decode ancillary preflight text deterministically and
        # visibly escape invalid UTF-8; never let metadata decoding block the
        # independent PDF text extraction below.
        stdout = _decode_preflight_output(result.stdout)
        stderr = _decode_preflight_output(result.stderr)
        if result.returncode:
            raise ValueError(f"{tool} preflight failed ({result.returncode}): {stderr.strip()}")
        results[tool] = {
            "stdout": stdout,
            "stderr": stderr,
            "wall_seconds": time.monotonic() - started,
        }
    return results


def _decode_preflight_output(value: bytes | str | None) -> str:
    """Decode Poppler metadata while preserving invalid bytes as visible escapes."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    return value.decode("utf-8", errors="backslashreplace")


def _pdfplumber_page_inventory(document: Any) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    metadata = dict(document.metadata or {})
    pages = []
    for number, page in enumerate(document.pages, 1):
        words = [
            _word(value)
            for value in page.extract_words(
                x_tolerance=_WORD_X_TOLERANCE,
                y_tolerance=_WORD_Y_TOLERANCE,
                keep_blank_chars=False,
                use_text_flow=False,
            )
            if str(value.get("text") or "")
        ]
        text = str(
            page.extract_text(x_tolerance=_WORD_X_TOLERANCE, y_tolerance=_WORD_Y_TOLERANCE) or ""
        )
        tables = page.find_tables()
        pages.append(
            {
                "page": number,
                "page_size": [float(page.width), float(page.height)],
                "text": text,
                "words": words,
                "layout": _page_rows(page, number, words, tables),
                "visual_evidence": _page_visual_evidence(page, tables),
            }
        )
    return metadata, pages


def _pymupdf_pdfplumber_bytes(
    path: Path,
) -> tuple[bytes, list[tuple[float, float]], dict[str, Any]]:
    """Serialize a PDF in memory when pdfminer cannot resolve its page tree."""
    import pymupdf

    def page_signature(page: Any) -> tuple[tuple[float, float], str, str]:
        size = (float(page.rect.width), float(page.rect.height))
        text = page.get_text("text", sort=False)
        pixmap = page.get_pixmap(matrix=pymupdf.Matrix(0.5, 0.5), alpha=False)
        raster_digest = sha256(pixmap.samples).hexdigest()
        return size, text, raster_digest

    with pymupdf.open(path) as source:
        source_page_count = len(source)
        if source_page_count <= 0:
            raise ValueError(
                "PyMuPDF found no pages after pdfplumber returned an empty page inventory"
            )
        source_signatures = [page_signature(page) for page in source]
        normalized_bytes = source.tobytes(
            garbage=0,
            deflate=False,
            clean=False,
            incremental=False,
        )

    with pymupdf.open(stream=normalized_bytes, filetype="pdf") as normalized:
        if len(normalized) != source_page_count:
            raise ValueError(
                "PyMuPDF in-memory PDF serialization changed the page count "
                f"from {source_page_count} to {len(normalized)}"
            )
        normalized_signatures = [page_signature(page) for page in normalized]

    if source_signatures != normalized_signatures:
        raise ValueError(
            "PyMuPDF in-memory PDF serialization changed page size, native text, "
            "or 36-dpi rendered pixels"
        )
    page_sizes = [signature[0] for signature in source_signatures]
    verification = {
        "source_page_count": source_page_count,
        "normalized_page_count": len(normalized_signatures),
        "page_sizes_verified": True,
        "pymupdf_native_text_verified": True,
        "pymupdf_36dpi_render_verified": True,
        "source_file_written": False,
        "normalized_pdf_bytes": len(normalized_bytes),
        "serialization_options": {
            "garbage": 0,
            "deflate": False,
            "clean": False,
            "incremental": False,
        },
    }
    return normalized_bytes, page_sizes, verification


@lru_cache(maxsize=8)
def _read_pdf_document(source: str) -> dict[str, Any]:
    """One native parse per immutable input in this parser process.

    Both reconnaissance and detailed reading use these exact strings and cell
    coordinates. A new pipeline process independently reads the original PDF.
    The bounded process cache is not a persistent replacement for source files.
    """
    path = Path(source)
    tools = _poppler_preflight(path)
    attachment_listing = tools["pdfdetach"]["stdout"].splitlines()
    attachment_header = (
        re.fullmatch(r"(\d+) embedded files", attachment_listing[0].strip())
        if attachment_listing
        else None
    )
    if attachment_header is None:
        raise ValueError("pdfdetach did not report the embedded file count")
    attachments = [line.split(":", 1)[1].strip() for line in attachment_listing[1:] if ":" in line]
    started = time.monotonic()
    page_inventory_recovery = None
    with pdfplumber.open(str(path)) as document:
        if document.pages:
            metadata, pages = _pdfplumber_page_inventory(document)
            page_inventory_backend = "pdfplumber"
        else:
            metadata = {}
            pages = []
            page_inventory_backend = None

    if not pages:
        normalized_bytes, pymupdf_page_sizes, verification = _pymupdf_pdfplumber_bytes(path)
        with pdfplumber.open(BytesIO(normalized_bytes)) as normalized_document:
            if len(normalized_document.pages) != verification["source_page_count"]:
                raise ValueError(
                    "pdfplumber did not restore the complete page inventory from "
                    "the verified in-memory PyMuPDF serialization"
                )
            plumber_page_sizes = [
                (float(page.width), float(page.height)) for page in normalized_document.pages
            ]
            if any(
                abs(actual[axis] - expected[axis]) > 0.05
                for actual, expected in zip(plumber_page_sizes, pymupdf_page_sizes)
                for axis in (0, 1)
            ):
                raise ValueError(
                    "pdfplumber page dimensions do not match PyMuPDF after xref normalization"
                )
            metadata, pages = _pdfplumber_page_inventory(normalized_document)
        page_inventory_backend = "pdfplumber_from_pymupdf_memory_serialization"
        row_counts = [len((page.get("layout") or {}).get("rows") or []) for page in pages]
        visual_records = [page.get("visual_evidence") or {} for page in pages]
        page_inventory_recovery = {
            "status": "recovered",
            "trigger": "pdfplumber_returned_zero_pages_but_pymupdf_found_pages",
            "normalization_backend": "PyMuPDF",
            "layout_backend": "pdfplumber_from_in_memory_bytesio",
            "page_layout_row_counts": row_counts,
            "native_table_count": sum(
                int(record.get("native_ruled_table_count") or 0) for record in visual_records
            ),
            "visual_trigger_pages": [
                index
                for index, record in enumerate(visual_records, 1)
                if record.get("trigger") is True
            ],
            **verification,
        }

    return {
        "metadata": metadata,
        "page_count": len(pages),
        "pages": pages,
        "preflight": tools,
        "native_parse_wall_seconds": time.monotonic() - started,
        "text_reader": "pdfplumber",
        "page_inventory_backend": page_inventory_backend,
        "page_inventory_recovery": page_inventory_recovery,
        "font_inventory_is_routing_hint_only": True,
        "embedded_file_count": int(attachment_header.group(1)),
        "embedded_files": attachments,
    }


def pdf_native_preflight(path: Path) -> dict[str, Any]:
    """Return the shared read-only page inventory for this original PDF."""
    return _read_pdf_document(str(Path(path).expanduser().resolve()))


def pdf_visual_evidence(path: Path) -> dict[int, dict[str, Any]]:
    return {
        page["page"]: copy.deepcopy(page["visual_evidence"])
        for page in pdf_native_preflight(path)["pages"]
    }


__all__ = [
    "pdf_native_preflight",
    "pdf_visual_evidence",
    "extract_pdf_metadata",
    "extract_pdf_page_rows",
    "extract_pdf_page_text",
    "extract_pdf_page_words",
    "pdf_page_count",
    "pdf_page_size",
]
