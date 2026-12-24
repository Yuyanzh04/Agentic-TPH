"""Deterministic whole-table structure inventory for block-scoped extraction.

The inventory describes physical structure only.  It never decides whether a row is
header, comment, or data, and it never assigns scientific column meanings.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence


def _cell_type(value: Any) -> str:
    if value is None or value == "":
        return "blank"
    if isinstance(value, bool):
        return "bool"
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return "number"
    if isinstance(value, str):
        return "text"
    if isinstance(value, (list, tuple, dict)):
        return "container"
    return type(value).__name__


def _is_blank(value: Any) -> bool:
    return value is None or value == ""


def _row_key(values: Sequence[Any]) -> str:
    return json.dumps(list(values), ensure_ascii=False, sort_keys=True, default=str)


def _profile(values: Sequence[Any]) -> dict[str, Any]:
    types = [_cell_type(value) for value in values]
    return {
        "width": len(values),
        "types": types,
        "blank": all(_is_blank(value) for value in values),
    }


def inspect_table_structure(
    rows: Sequence[Sequence[Any]],
    *,
    raw_cells: Sequence[Sequence[Any]] | None = None,
    metadata: Mapping[str, Any] | None = None,
    report_path: str | Path | None = None,
    anomaly_page_size: int = 100,
) -> dict[str, Any]:
    """Scan every physical row and return a compact, pageable inventory.

    ``structure_id`` values are sequential IDs for contiguous equal physical
    profiles in this inventory.  They are not hashes and do not establish
    scientific column meaning.  Header/comment interpretation remains a required
    caller confirmation.
    """
    if not isinstance(rows, Sequence) or isinstance(rows, (str, bytes)):
        raise ValueError("rows must be a sequence of physical rows")
    if not rows:
        raise ValueError("rows must not be empty")
    if any(not isinstance(row, Sequence) or isinstance(row, (str, bytes)) for row in rows):
        raise ValueError("each physical row must be a sequence")
    if (
        isinstance(anomaly_page_size, bool)
        or not isinstance(anomaly_page_size, int)
        or anomaly_page_size < 1
    ):
        raise ValueError("anomaly_page_size must be a positive integer")

    profiles = [_profile(row) for row in rows]
    anomalies: list[dict[str, Any]] = []
    seen_rows: dict[str, int] = {}
    for index, (row, profile) in enumerate(zip(rows, profiles), 1):
        if profile["blank"]:
            anomalies.append(
                {
                    "kind": "blank_row",
                    "physical_row": index,
                    "reason": "all physical cells are blank; header/comment/data meaning is unclassified",
                }
            )
        key = _row_key(row)
        if not profile["blank"] and key in seen_rows:
            anomalies.append(
                {
                    "kind": "repeated_row_candidate",
                    "physical_row": index,
                    "first_physical_row": seen_rows[key],
                    "reason": "physical cell values repeat; host does not classify this as a header",
                }
            )
        elif not profile["blank"]:
            seen_rows[key] = index
        if index > 1 and profile != profiles[index - 2]:
            previous = profiles[index - 2]
            kinds = []
            if profile["width"] != previous["width"]:
                kinds.append("width_change")
            if profile["types"] != previous["types"]:
                kinds.append("cell_type_change")
            anomalies.append(
                {
                    "kind": "structure_change",
                    "physical_row": index,
                    "changes": kinds,
                    "previous_profile": previous,
                    "profile": profile,
                    "reason": "adjacent physical row profile changed; block boundary requires explicit scientific confirmation",
                }
            )

    raw_cell_rows = (
        len(raw_cells)
        if isinstance(raw_cells, Sequence) and not isinstance(raw_cells, (str, bytes))
        else None
    )
    if raw_cell_rows is not None and raw_cell_rows != len(rows):
        anomalies.append(
            {
                "kind": "raw_cells_row_count_mismatch",
                "physical_row": None,
                "row_count": len(rows),
                "raw_cell_row_count": raw_cell_rows,
                "reason": "native raw-cell metadata does not cover the same physical row count",
            }
        )
    metadata = dict(metadata or {})
    for key in ("merged_cells", "merged_ranges"):
        if metadata.get(key):
            anomalies.append(
                {
                    "kind": "merged_cell_metadata",
                    "physical_row": None,
                    "metadata_key": key,
                    "ranges": metadata[key],
                    "reason": "merged-cell metadata is present; mapping requires explicit handling",
                }
            )
    # Spreadsheet readers may preserve a displayed ISO string while retaining
    # the original native type.  Keep each affected cell local so a block
    # review can withhold only the ambiguous field (for example, a gene label)
    # while retaining independent numeric measurements.
    for item in metadata.get("native_date_cells") or []:
        if not isinstance(item, Mapping):
            continue
        physical_row = item.get("row", item.get("physical_row"))
        column = item.get("column")
        if isinstance(physical_row, int) and isinstance(column, int):
            anomalies.append(
                {
                    "kind": "native_type_metadata",
                    "physical_row": physical_row,
                    "column": column,
                    "native_type": item.get("native_type", "date"),
                    "reason": "displayed cell text retains a non-text native spreadsheet type; semantic literal requires local review",
                }
            )

    blocks: list[dict[str, Any]] = []
    start = 1
    current = profiles[0]
    for row_number, profile in enumerate([*profiles[1:], None], 2):
        if profile != current:
            end = row_number - 1
            blocks.append(
                {
                    "structure_id": f"structure-{len(blocks) + 1}",
                    "start_row": start,
                    "end_row": end,
                    "row_count": end - start + 1,
                    "width": current["width"],
                    "types": list(current["types"]),
                    "blank_rows": sum(1 for item in profiles[start - 1 : end] if item["blank"]),
                    "scientific_meaning_confirmed": False,
                }
            )
            start, current = row_number, profile

    summary = {
        "row_count": len(rows),
        "max_width": max(item["width"] for item in profiles),
        "min_width": min(item["width"] for item in profiles),
        "block_count": len(blocks),
        "anomaly_count": len(anomalies),
        "raw_cells_present": raw_cell_rows is not None,
        "metadata_keys": sorted(metadata),
        "meaning_policy": "physical inventory only; no header/comment/data classification or scientific column assignment",
    }
    result: dict[str, Any] = {
        "summary": summary,
        "blocks": blocks,
        "anomaly_count": len(anomalies),
        "anomaly_page_size": anomaly_page_size,
        "anomaly_pages": (len(anomalies) + anomaly_page_size - 1) // anomaly_page_size,
        "anomalies": anomalies[:anomaly_page_size],
        "report_path": None,
    }
    if report_path is not None:
        target = Path(report_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("w", encoding="utf-8") as handle:
            handle.write(json.dumps({"kind": "summary", **summary}, ensure_ascii=False) + "\n")
            for block in blocks:
                handle.write(json.dumps({"kind": "block", **block}, ensure_ascii=False) + "\n")
            for index, profile in enumerate(profiles, 1):
                handle.write(
                    json.dumps(
                        {"kind": "row", "physical_row": index, "profile": profile},
                        ensure_ascii=False,
                    )
                    + "\n"
                )
            for anomaly in anomalies:
                handle.write(
                    json.dumps(
                        {
                            "kind": "anomaly",
                            "anomaly_kind": anomaly.get("kind"),
                            **{key: value for key, value in anomaly.items() if key != "kind"},
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
        result["report_path"] = str(target)
    return result


def read_structure_anomalies(
    report_path: str | Path, *, page: int = 1, page_size: int = 100
) -> dict[str, Any]:
    """Read one anomaly page from a JSONL inventory report."""
    if isinstance(page, bool) or not isinstance(page, int) or page < 1:
        raise ValueError("page must be a positive integer")
    if isinstance(page_size, bool) or not isinstance(page_size, int) or page_size < 1:
        raise ValueError("page_size must be a positive integer")
    anomalies = []
    for line in Path(report_path).read_text(encoding="utf-8").split("\n"):
        if not line.strip():
            continue
        item = json.loads(line)
        if item.get("kind") == "anomaly":
            anomalies.append(item)
    start = (page - 1) * page_size
    return {
        "page": page,
        "page_size": page_size,
        "page_count": (len(anomalies) + page_size - 1) // page_size,
        "total": len(anomalies),
        "anomalies": anomalies[start : start + page_size],
    }
