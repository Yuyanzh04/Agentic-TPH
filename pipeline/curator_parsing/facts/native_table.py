"""Copy native spreadsheet cells into observation records.

The host owns copying and provenance. Scientific interpretation, strict
eligibility, and source-text checks run as later deterministic stages. This
module therefore never calls an LLM and never creates a semantic-pass receipt.
"""

from __future__ import annotations

import json
import time
import traceback
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any


def _unit(agent: Any, unit_id: str) -> Mapping[str, Any]:
    """Resolve an observed or catalogued source unit."""
    state = getattr(agent, "state", {})
    unit = state.get("observed", {}).get(unit_id) or getattr(agent, "catalog", {}).get(unit_id)
    if not isinstance(unit, Mapping):
        raise ValueError("unit_id is not an observed or catalog unit")
    table_view = getattr(agent, "_table_view", None)
    if callable(table_view) and unit.get("unit_type") == "native_table":
        return table_view(unit, include_rows=True)
    return unit


def _save(agent: Any) -> None:
    save = getattr(agent, "save", None)
    if callable(save):
        save()


def _failure(message: str, record_ids: Sequence[str] | None = None) -> dict[str, Any]:
    """Return a stable tool failure envelope without hiding the cause."""
    ids = [str(value) for value in (record_ids or ())]
    return {
        "status": "failed",
        "record_ids": ids,
        "count": len(ids),
        "copy_coverage": None,
        "model_calls": 0,
        "error": message,
    }


def _is_blank(value: Any) -> bool:
    """Treat only missing and empty cells as blank; zero remains data."""
    return value is None or value == ""


def _cell_type(value: Any) -> str:
    """Describe the value presented by the native reader without coercion."""
    if value is None or value == "":
        return "blank"
    if isinstance(value, bool):
        return "bool"
    if isinstance(value, (int, float)):
        return "number"
    if isinstance(value, str):
        return "text"
    return type(value).__name__


def _columns_key(columns: Mapping[str, int]) -> str:
    return json.dumps(
        {str(field): int(column) for field, column in columns.items()},
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def _selection_key(unit_id: str, columns: Mapping[str, int], start: int, end: int) -> str:
    return json.dumps(
        {
            "unit_id": unit_id,
            "columns": dict(columns),
            "start_row": start,
            "end_row": end,
        },
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def _validate_parent(parent: Mapping[str, Any]) -> list[list[Any]]:
    role = str(parent.get("unit_type") or parent.get("kind") or parent.get("source_role") or "")
    if (
        role.casefold() != "native_table"
        and str(parent.get("source_role") or "").casefold() != "native_table"
    ):
        raise ValueError("unit must be an observed native_table")
    rows = parent.get("rows")
    if not isinstance(rows, list) or not rows or not all(isinstance(row, list) for row in rows):
        raise ValueError("native_table unit requires a complete two-dimensional rows matrix")
    return rows


def _validate_columns(raw_columns: Any, width: int, *, label: str = "columns") -> dict[str, int]:
    if not isinstance(raw_columns, Mapping) or not raw_columns:
        raise ValueError(f"{label} must map fields to one-based physical columns")
    columns: dict[str, int] = {}
    for field, column in raw_columns.items():
        if (
            not isinstance(field, str)
            or not field.strip()
            or isinstance(column, bool)
            or not isinstance(column, int)
        ):
            raise ValueError(f"{label} require string fields and integer columns")
        if not 1 <= column <= width:
            raise ValueError("selected column is outside the physical table")
        columns[field] = column
    if len(set(columns.values())) != len(columns):
        raise ValueError("selected physical columns must be unique")
    return columns


def _validate_range(start: Any, end: Any, row_count: int) -> tuple[int, int]:
    if any(isinstance(value, bool) or not isinstance(value, int) for value in (start, end)):
        raise ValueError("start_row and end_row must be integers")
    if start < 1 or end < start or end > row_count:
        raise ValueError("selected data row range is outside the complete table")
    return start, end


def _raw_row(
    parent: Mapping[str, Any],
    row_number: int,
    agent: Any = None,
    raw_rows: Sequence[Any] | None = None,
) -> list[Any] | None:
    if raw_rows is None:
        raw_rows = parent.get("raw_cells")
    if isinstance(raw_rows, Sequence) and not isinstance(raw_rows, (str, bytes)):
        if 1 <= row_number <= len(raw_rows) and isinstance(raw_rows[row_number - 1], list):
            return list(raw_rows[row_number - 1])
    table_raw_row = getattr(agent, "_table_raw_row", None)
    if callable(table_raw_row):
        value = table_raw_row(parent, row_number, raw_cells=raw_rows)
        if isinstance(value, list):
            return value
    return None


def _date_metadata(
    parent: Mapping[str, Any], row_number: int, column: int
) -> Mapping[str, Any] | None:
    for item in parent.get("native_date_cells") or ():
        if not isinstance(item, Mapping):
            continue
        item_row = item.get("row", item.get("physical_row"))
        if item_row == row_number and item.get("column") == column:
            return item
    return None


def _cell_metadata(raw_row: list[Any] | None, column: int) -> Mapping[str, Any] | None:
    if raw_row is None or column > len(raw_row) or not isinstance(raw_row[column - 1], Mapping):
        return None
    return raw_row[column - 1]


class _CopyRowsError(RuntimeError):
    """Copy failure carrying rows that were persisted before the failure."""

    def __init__(self, message: str, record_ids: Sequence[str], row_unit_ids: Sequence[str]):
        super().__init__(message)
        self.record_ids = list(dict.fromkeys(str(value) for value in record_ids))
        self.row_unit_ids = [str(value) for value in row_unit_ids]


def _records_for_units(state: Mapping[str, Any], unit_ids: Sequence[str]) -> list[str]:
    """Recover persisted record IDs after a partially successful save."""
    wanted = {str(value) for value in unit_ids}
    found: list[str] = []
    for record_id, record in state.get("records", {}).items():
        refs = ((record or {}).get("source") or {}).get("evidence_ids") or []
        if wanted.intersection(str(value) for value in refs):
            found.append(str(record_id))
    return found


def _provenance(
    parent: Mapping[str, Any],
    row_unit: Mapping[str, Any],
    row_number: int,
    column: int,
    value: Any,
    raw_cell: Mapping[str, Any] | None,
    date_cell: Mapping[str, Any] | None,
    *,
    block_id: str | None = None,
) -> dict[str, Any]:
    """Build cell-level provenance while retaining source values verbatim."""
    locator = {**dict(parent.get("locator") or {}), "row": row_number, "column": column}
    result: dict[str, Any] = {
        "mechanism": "literal",
        "evidence_precision": "cell",
        "source_unit_ids": [str(row_unit["unit_id"])],
        "locator": locator,
        "cell_type": _cell_type(value),
    }
    if raw_cell is not None:
        # Full cell metadata is retained once in native_literal_fields.
        native_type = (
            raw_cell.get("native_type") or raw_cell.get("data_type") or raw_cell.get("type")
        )
        if native_type is not None:
            result["native_type"] = native_type
    if date_cell is not None:
        result["native_date"] = dict(date_cell)
        result["native_type"] = date_cell.get("native_type", "date")
    if block_id is not None:
        result["table_block_id"] = block_id
    return result


def _native_style_spans(cell: Mapping[str, Any], raw_text: str) -> list[dict[str, Any]]:
    """Translate explicit native font effects for deterministic normalization."""
    if cell.get("styled_spans"):
        return list(cell["styled_spans"])
    segments = cell.get("rich_text_segments") or [
        {
            "text": raw_text,
            "char_start": 0,
            "char_end": len(raw_text),
            "font": cell.get("font", {}),
        }
    ]
    spans: list[dict[str, Any]] = []
    for segment in segments:
        font = segment.get("font") or {}
        styles = [
            style
            for key, style in (
                ("b", "bold"),
                ("i", "italic"),
                ("u", "underline"),
                ("strike", "strikethrough"),
            )
            if font.get(key)
        ]
        if font.get("vertAlign") in {"superscript", "subscript"}:
            styles.append(font["vertAlign"])
        for style in styles:
            spans.append(
                {
                    "text": segment["text"],
                    "character_range": [segment["char_start"], segment["char_end"]],
                    "style": style,
                }
            )
    return spans


def _normalization_receipts(record: Mapping[str, Any], rules: Mapping[str, Any]) -> dict[str, Any]:
    """Apply only caller-supplied deterministic rules and retain raw values."""
    if not rules:
        return {}
    from ..normalization import normalize_literal

    receipts: dict[str, Any] = {}
    for field, specification in rules.items():
        if field not in record.get("fields", {}) or record["fields"][field] is None:
            continue
        if not isinstance(specification, Mapping):
            raise ValueError("normalization rules must be objects keyed by mapped field")
        raw = record["fields"][field]
        if not isinstance(raw, str):
            raise ValueError("deterministic table normalization requires string cell values")
        cell = (record.get("native_literal_fields") or {}).get(field) or {}
        spans = (
            specification.get("styled_spans")
            if "styled_spans" in specification
            else _native_style_spans(cell, raw)
        )
        receipt = normalize_literal(
            raw,
            str(specification.get("field_type") or "scientific_literal"),
            styled_spans=spans or [],
            annotations=specification.get("annotations") or [],
            rules=specification.get("rules") or [],
        )
        receipt.update(
            {
                "raw_text": raw,
                "record_id": record["observation_id"],
                "field_path": field,
                "source_evidence_ids": record["source"]["field_evidence_ids"].get(field, []),
                "raw_cell_evidence": cell,
                "normalization_input": dict(specification),
                "raw_values_overwritten": False,
            }
        )
        receipts[field] = receipt
    return receipts


def _store_normalizations(
    agent: Any, record_ids: Sequence[str], rules: Mapping[str, Any]
) -> list[dict[str, str]]:
    if not rules:
        return []
    state = getattr(agent, "state", {})
    normalizations = state.setdefault("normalizations", [])
    outputs: list[dict[str, str]] = []
    for record_id in record_ids:
        record = state.get("records", {}).get(record_id)
        if not isinstance(record, dict):
            continue
        built = _normalization_receipts(record, rules)
        for field, receipt in built.items():
            scope = getattr(getattr(agent, "request", None), "scope", None)
            article_id = str(record.get("article_id") or getattr(scope, "article_id", "article"))
            normalization_id = f"{article_id}::normalization::{len(normalizations) + 1}"
            receipt["normalization_id"] = normalization_id
            normalizations.append(receipt)
            record.setdefault("normalized_fields", {})[field] = receipt
            outputs.append({"field": field, "normalization_id": normalization_id})
    return outputs


def _existing_rows(
    agent: Any, unit_id: str, columns: Mapping[str, int]
) -> dict[int, tuple[Mapping[str, Any], str]]:
    """Reuse prior row units and records for the same source and mapping."""
    state = getattr(agent, "state", {})
    result: dict[int, tuple[Mapping[str, Any], str]] = {}
    key = _columns_key(columns)
    for unit in state.get("observed", {}).values():
        if (
            not isinstance(unit, Mapping)
            or unit.get("parent_unit_id") != unit_id
            or unit.get("unit_type") != "native_table_row"
        ):
            continue
        row_number = (unit.get("locator") or {}).get("row")
        if not isinstance(row_number, int):
            continue
        for record_id, record in state.get("records", {}).items():
            refs = ((record or {}).get("source") or {}).get("evidence_ids") or []
            if str(unit.get("unit_id")) not in {str(value) for value in refs}:
                continue
            provenance = record.get("field_provenance") or {}
            mapped = {
                field: (item.get("locator") or {}).get("column")
                for field, item in provenance.items()
                if isinstance(item, Mapping)
            }
            if _columns_key(mapped) == key:
                result[row_number] = (unit, str(record_id))
    return result


def _copy_rows(
    agent: Any,
    parent: Mapping[str, Any],
    rows: list[list[Any]],
    columns: Mapping[str, int],
    start: int,
    end: int,
    *,
    excluded: Mapping[int, str] | None = None,
    block_id: str | None = None,
    normalization_rules: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Copy a physical range and return row-level conservation information."""
    state = getattr(agent, "state", {})
    excluded = dict(excluded or {})
    reusable = _existing_rows(agent, str(parent["unit_id"]), columns)
    record_ids: list[str] = []
    row_unit_ids: list[str] = []
    row_records: list[str | None] = []
    skipped_rows: list[dict[str, Any]] = []
    filtered_rows: list[dict[str, Any]] = []
    records: list[dict[str, Any]] = []
    new_positions: list[int] = []
    row_units: list[Mapping[str, Any]] = []
    table_raw_cells = None
    table_raw_cells_reader = getattr(agent, "_table_raw_cells", None)
    if callable(table_raw_cells_reader):
        table_raw_cells = table_raw_cells_reader(parent)
    for row_number in range(start, end + 1):
        row = rows[row_number - 1]
        locator = {**dict(parent.get("locator") or {}), "row": row_number}
        raw_cells = _raw_row(parent, row_number, agent, table_raw_cells)
        row_unit, existing_record = reusable.get(row_number, (None, None))
        if row_unit is None:
            row_unit = agent.register(
                parent,
                "native_table_row",
                locator,
                values=list(row),
                column_index_base=1,
                row_reference_kind="source_row",
                raw_cells=raw_cells,
                cell_types=[_cell_type(value) for value in row],
                native_date_cells=[
                    dict(item)
                    for item in parent.get("native_date_cells") or ()
                    if isinstance(item, Mapping)
                    and item.get("row", item.get("physical_row")) == row_number
                ],
            )
        row_units.append(row_unit)
        row_unit_ids.append(str(row_unit["unit_id"]))
        if row_number in excluded:
            row_records.append(None)
            filtered_rows.append(
                {
                    "physical_row": row_number,
                    "reason": excluded[row_number],
                    "row_unit_id": str(row_unit["unit_id"]),
                }
            )
            continue
        values = {
            field: row[column - 1] if column <= len(row) else None
            for field, column in columns.items()
        }
        if all(_is_blank(value) for value in values.values()):
            row_records.append(None)
            skipped_rows.append(
                {
                    "physical_row": row_number,
                    "reason": "all selected cells are blank; no observation emitted",
                    "row_unit_id": str(row_unit["unit_id"]),
                }
            )
            continue
        if (
            existing_record is not None
            and state.get("records", {}).get(existing_record, {}).get("fields") == values
        ):
            row_records.append(existing_record)
            record_ids.append(existing_record)
            continue
        row_records.append(None)
        field_refs = {
            field: [str(row_unit["unit_id"])]
            for field, value in values.items()
            if value is not None
        }
        native_fields: dict[str, Any] = {}
        provenance: dict[str, Any] = {}
        for field, column in columns.items():
            value = values[field]
            if value is None:
                continue
            raw_cell = _cell_metadata(raw_cells, column)
            date_cell = _date_metadata(parent, row_number, column)
            if raw_cell is not None:
                native_fields[field] = dict(raw_cell)
            if date_cell is not None:
                native_fields.setdefault(field, {}).update(dict(date_cell))
            provenance[field] = _provenance(
                parent,
                row_unit,
                row_number,
                column,
                value,
                raw_cell,
                date_cell,
                block_id=block_id,
            )
        record: dict[str, Any] = {
            "fields": values,
            "field_evidence_ids": field_refs,
            "field_provenance": provenance,
        }
        if native_fields:
            record["native_literal_fields"] = native_fields
        if block_id is not None:
            record["table_block_id"] = block_id
        records.append(record)
        new_positions.append(len(row_records) - 1)
    try:
        saved = (
            agent.call("record_facts", {"records": records}, persist=False)
            if records
            else {"record_ids": []}
        )
    except Exception as exc:
        persisted = _records_for_units(state, row_unit_ids)
        persisted.extend(record_id for record_id in row_records if record_id is not None)
        raise _CopyRowsError(str(exc), persisted, row_unit_ids) from exc
    new_ids = [str(value) for value in (saved.get("record_ids") or [])]
    if len(new_ids) != len(new_positions):
        persisted = _records_for_units(state, row_unit_ids)
        persisted.extend(record_id for record_id in row_records if record_id is not None)
        raise _CopyRowsError(
            "record_facts returned a different number of record IDs",
            persisted,
            row_unit_ids,
        )
    for index, record_id in zip(new_positions, new_ids, strict=True):
        row_records[index] = record_id
    # Preserve physical row order in the public record list even when a range
    # combines rows reused from an earlier copy with newly emitted records.
    record_ids = [record_id for record_id in row_records if record_id is not None]
    for record_id, row_unit in zip(row_records, row_units):
        if record_id is None:
            continue
        record = state.get("records", {}).get(record_id)
        if not isinstance(record, dict) or not row_unit.get("raw_cells"):
            continue
        record["native_literal_fields"] = {
            field: row_unit["raw_cells"][column - 1]
            for field, column in columns.items()
            if column <= len(row_unit["raw_cells"])
        }
    try:
        normalization_items = _store_normalizations(agent, record_ids, normalization_rules or {})
    except Exception as exc:
        raise _CopyRowsError(str(exc), record_ids, row_unit_ids) from exc
    coverage = {
        "start_row": start,
        "end_row": end,
        "input_physical_rows": end - start + 1,
        "copied_rows": len(record_ids),
        "filtered_rows": filtered_rows,
        "skipped_rows": skipped_rows,
        "unresolved_rows": [],
        "row_unit_ids": row_unit_ids,
        "record_ids": list(dict.fromkeys(record_ids)),
        "coverage_conservation": {
            "accounted_rows": len(record_ids) + len(filtered_rows) + len(skipped_rows),
            "input_physical_rows": end - start + 1,
            "pass": len(record_ids) + len(filtered_rows) + len(skipped_rows) == end - start + 1,
        },
        "normalizations": normalization_items,
    }
    return {
        "record_ids": list(dict.fromkeys(record_ids)),
        "row_unit_ids": row_unit_ids,
        "row_records": row_records,
        "coverage": coverage,
    }


def _result(
    status: str,
    record_ids: Sequence[str],
    coverage: Mapping[str, Any],
    *,
    reused: bool = False,
    run_id: str | None = None,
    blocks: Sequence[Mapping[str, Any]] | None = None,
    errors: Sequence[Mapping[str, Any]] | None = None,
    report_path: str | None = None,
) -> dict[str, Any]:
    output: dict[str, Any] = {
        "status": status,
        "record_ids": list(dict.fromkeys(str(value) for value in record_ids)),
        "count": len(set(str(value) for value in record_ids)),
        "copy_coverage": dict(coverage),
        "model_calls": 0,
        "verification_status": "pending_deterministic_checks",
        "finished": False,
    }
    if reused:
        output["reused"] = True
    if run_id is not None:
        output["run_id"] = run_id
    if blocks is not None:
        output["blocks"] = [dict(item) for item in blocks]
    if errors is not None:
        output["errors"] = [dict(item) for item in errors]
    if report_path is not None:
        output["report_path"] = report_path
    return output


def collect(agent: Any, args: Mapping[str, Any]) -> dict[str, Any]:
    """Copy selected native cells and return after host-side copying completes.

    ``columns`` and row bounds are one-based and inclusive. ``review_question``
    and reviewer settings are ignored because semantic review is a later
    deterministic operation owned by the pipeline.
    """
    started = time.monotonic()
    try:
        if not isinstance(args, Mapping):
            raise ValueError("args must be an object")
        unit_id = str(args["unit_id"])
        parent = _unit(agent, unit_id)
        rows = _validate_parent(parent)
        columns = _validate_columns(args["columns"], max(len(row) for row in rows))
        start, end = _validate_range(args["start_row"], args["end_row"], len(rows))
        rules = args.get("normalization_rules") or {}
        if not isinstance(rules, Mapping) or set(rules) - set(columns):
            raise ValueError("normalization_rules must refer to selected fields")
    except (KeyError, TypeError, ValueError) as exc:
        return _failure(str(exc))
    state = getattr(agent, "state", {})
    runs = state.setdefault("native_table_runs", {})
    key = _selection_key(unit_id, columns, start, end)
    previous = runs.get(key)
    if isinstance(previous, Mapping) and isinstance(previous.get("result"), Mapping):
        index = list(runs).index(key) + 1
        return {
            **dict(previous["result"]),
            "run_id": previous["result"].get("run_id", f"native-table-run-{index}"),
            "reused": True,
        }
    try:
        copied = _copy_rows(agent, parent, rows, columns, start, end, normalization_rules=rules)
        result = _result(
            "complete",
            copied["record_ids"],
            copied["coverage"],
            run_id=f"native-table-run-{len(runs) + 1}",
        )
        result["copy_seconds"] = round(time.monotonic() - started, 6)
        runs[key] = {
            "unit_id": unit_id,
            "columns": dict(columns),
            "start_row": start,
            "end_row": end,
            "row_unit_ids": copied["row_unit_ids"],
            "record_ids": copied["record_ids"],
            "result": result,
            "status": "copied",
        }
        _save(agent)
        return result
    except Exception as exc:
        _save(agent)
        return _failure(str(exc))


def _block_confirmation(
    block: Mapping[str, Any], fields: Sequence[str], rows: list[list[Any]]
) -> None:
    """Require source-local support for a mapping supplied by the agent."""
    confirmation = block.get("confirmation")
    if not isinstance(confirmation, Mapping):
        raise ValueError(
            "each block requires explicit confirmation of source headers/notes and column meaning"
        )
    basis = str(confirmation.get("basis") or confirmation.get("source_basis") or "").strip()
    meanings = confirmation.get("field_meanings")
    source_refs = confirmation.get("source_refs")
    if (
        not basis
        or not isinstance(meanings, Mapping)
        or not isinstance(source_refs, list)
        or not source_refs
    ):
        raise ValueError(
            "block confirmation requires basis, field_meanings, and source-local source_refs"
        )
    missing = [field for field in fields if not str(meanings.get(field) or "").strip()]
    if missing:
        raise ValueError("block confirmation must explain every mapped field: " + ",".join(missing))
    for ref in source_refs:
        if not isinstance(ref, Mapping):
            raise ValueError("source_refs must contain source-local evidence objects")
        kind = str(ref.get("kind") or "").casefold()
        if kind not in {"header", "note", "caption", "annotation", "metadata"}:
            raise ValueError(
                "source_refs kind must identify a header, note, caption, annotation, or metadata"
            )
        if kind == "header":
            row = ref.get("row")
            if isinstance(row, bool) or not isinstance(row, int) or not 1 <= row <= len(rows):
                raise ValueError("header source_refs require an in-range physical row")
            if not isinstance(ref.get("values"), list) or ref["values"] != list(rows[row - 1]):
                raise ValueError(
                    "header source_refs values must equal the cited physical source row"
                )
        elif not str(
            ref.get("value")
            or ref.get("text")
            or ref.get("locator")
            or ref.get("evidence_unit_id")
            or ""
        ).strip():
            raise ValueError(
                "non-header source_refs require source value, locator, or evidence_unit_id"
            )


def _validate_structure(
    structure: Mapping[str, Any], rows: list[list[Any]]
) -> dict[str, Mapping[str, Any]]:
    summary = structure.get("summary") or {}
    if summary.get("row_count") != len(rows):
        raise ValueError("structure inventory does not cover the complete native table")
    inventory = {
        str(item.get("structure_id")): item
        for item in structure.get("blocks", [])
        if isinstance(item, Mapping) and item.get("structure_id") is not None
    }
    if not inventory:
        raise ValueError("structure inventory has no physical blocks")
    return inventory


def _write_report(
    report_path: str | Path | None,
    coverage: Sequence[Mapping[str, Any]],
    errors: Sequence[Mapping[str, Any]],
) -> str | None:
    if not report_path:
        return None
    target = Path(str(report_path))
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as handle:
        for item in coverage:
            handle.write(json.dumps(dict(item), ensure_ascii=False, default=str) + "\n")
        for item in errors:
            handle.write(
                json.dumps({"kind": "error", **dict(item)}, ensure_ascii=False, default=str) + "\n"
            )
    return str(target)


def _row_numbers_for_records(
    state: Mapping[str, Any],
    record_ids: Sequence[str],
    row_unit_ids: Sequence[str],
    start: int,
    end: int,
) -> set[int]:
    """Map persisted records back to physical rows for partial-save accounting."""
    unit_rows = {str(unit_id): row for row, unit_id in enumerate(row_unit_ids, start)}
    wanted = {str(value) for value in record_ids}
    rows: set[int] = set()
    for record_id in wanted:
        record = state.get("records", {}).get(record_id)
        for evidence_id in ((record or {}).get("source") or {}).get("evidence_ids", []) or []:
            row = unit_rows.get(str(evidence_id))
            if row is not None:
                rows.add(row)
    return rows


def _unresolved_rows(
    start: int, end: int, excluded: Mapping[int, str], copied_rows: set[int]
) -> list[dict[str, Any]]:
    return [
        {
            "physical_row": row,
            "reason": "copy failed before this target row was persisted",
        }
        for row in range(start, end + 1)
        if row not in excluded and row not in copied_rows
    ]


def _failed_coverage(
    block_id: str,
    start: int | None,
    end: int | None,
    excluded: Mapping[int, str],
    record_ids: Sequence[str],
    row_unit_ids: Sequence[str],
    state: Mapping[str, Any],
    error: str,
) -> dict[str, Any]:
    legal_range = isinstance(start, int) and isinstance(end, int) and 1 <= start <= end
    if not legal_range:
        return {
            "block_id": block_id,
            "attempt_status": "failed",
            "final_successful_attempt": False,
            "input_physical_rows": 0,
            "requested_target_rows": 0,
            "successful_rows": 0,
            "copied_rows": 0,
            "filtered_rows": [],
            "skipped_rows": [],
            "unresolved_rows": [],
            "row_unit_ids": list(row_unit_ids),
            "record_ids": list(record_ids),
            "coverage_conservation": {
                "pass": True,
                "accounted_rows": 0,
                "input_physical_rows": 0,
            },
            "error": error,
        }
    input_rows = end - start + 1
    copied_numbers = _row_numbers_for_records(state, record_ids, row_unit_ids, start, end)
    target_numbers = set(range(start, end + 1)) - set(excluded)
    unresolved = _unresolved_rows(start, end, excluded, copied_numbers)
    filtered = [{"physical_row": row, "reason": reason} for row, reason in sorted(excluded.items())]
    return {
        "block_id": block_id,
        "start_row": start,
        "end_row": end,
        "attempt_status": "failed",
        "final_successful_attempt": False,
        "input_physical_rows": input_rows,
        "requested_target_rows": len(target_numbers),
        "successful_rows": len(copied_numbers & target_numbers),
        "copied_rows": len(copied_numbers & target_numbers),
        "filtered_rows": filtered,
        "skipped_rows": [],
        "unresolved_rows": unresolved,
        "unresolved_row_count": len(unresolved),
        "row_unit_ids": list(row_unit_ids),
        "record_ids": list(dict.fromkeys(str(value) for value in record_ids)),
        "coverage_conservation": {
            "pass": len(copied_numbers & target_numbers) + len(unresolved) == len(target_numbers),
            "accounted_rows": len(copied_numbers & target_numbers)
            + len(filtered)
            + len(unresolved),
            "input_physical_rows": input_rows,
        },
        "error": error,
    }


def collect_blocks(agent: Any, args: Mapping[str, Any]) -> dict[str, Any]:
    """Copy all explicitly mapped native-table blocks without model calls."""
    started = time.monotonic()
    try:
        if not isinstance(args, Mapping):
            raise ValueError("args must be an object")
        unit_id = str(args["unit_id"])
        parent = _unit(agent, unit_id)
        rows = _validate_parent(parent)
        structure = args.get("structure")
        blocks = args.get("blocks")
        if not isinstance(structure, Mapping) or not isinstance(blocks, list) or not blocks:
            raise ValueError("collect_blocks requires a structure inventory and nonempty blocks")
        inventory = _validate_structure(structure, rows)
        normalization_rules = args.get("normalization_rules") or {}
        if not isinstance(normalization_rules, Mapping):
            raise ValueError("normalization_rules must be an object")
    except (KeyError, TypeError, ValueError) as exc:
        return _failure(str(exc))
    state = getattr(agent, "state", {})
    runs = state.setdefault("native_table_block_runs", {})
    selection_key = json.dumps(
        {
            "unit_id": unit_id,
            "blocks": [dict(block) for block in blocks if isinstance(block, Mapping)],
            "normalization_rules": normalization_rules,
        },
        ensure_ascii=False,
        sort_keys=True,
        default=str,
        separators=(",", ":"),
    )
    for run_id, prior in runs.items():
        if (
            isinstance(prior, Mapping)
            and prior.get("selection_key") == selection_key
            and isinstance(prior.get("result"), Mapping)
        ):
            return {**dict(prior["result"]), "run_id": run_id, "reused": True}
    all_record_ids: list[str] = []
    coverage: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    seen_rows: set[int] = set()
    valid_specs: list[dict[str, Any]] = []
    for raw_block in blocks:
        block_started = time.monotonic()
        block_id = (
            str(raw_block.get("block_id") or raw_block.get("structure_id") or "")
            if isinstance(raw_block, Mapping)
            else ""
        )
        start: int | None = None
        end: int | None = None
        excluded: dict[int, str] = {}
        try:
            if not isinstance(raw_block, Mapping):
                raise ValueError("block specification must be an object")
            structure_id = str(raw_block["structure_id"])
            info = inventory.get(structure_id)
            if info is None:
                raise ValueError("unknown structure_id: " + structure_id)
            start, end = _validate_range(raw_block["start_row"], raw_block["end_row"], len(rows))
            if (start, end) != (info.get("start_row"), info.get("end_row")):
                raise ValueError("block range must equal the confirmed structure block range")
            if seen_rows.intersection(range(start, end + 1)):
                raise ValueError("confirmed blocks may not overlap")
            seen_rows.update(range(start, end + 1))
            columns = _validate_columns(
                raw_block.get("columns"), int(info["width"]), label="block columns"
            )
            _block_confirmation(raw_block, list(columns), rows)
            if set(normalization_rules) - set(columns):
                raise ValueError("normalization_rules must refer to mapped fields in this block")
            for item in raw_block.get("excluded_rows") or []:
                if (
                    not isinstance(item, Mapping)
                    or isinstance(item.get("row"), bool)
                    or not isinstance(item.get("row"), int)
                    or not str(item.get("reason") or "").strip()
                ):
                    raise ValueError(
                        "excluded_rows require physical row and source-grounded reason"
                    )
                row_number = item["row"]
                if not start <= row_number <= end or row_number in excluded:
                    raise ValueError("excluded row is outside block or duplicated")
                excluded[row_number] = str(item["reason"])
            copied = _copy_rows(
                agent,
                parent,
                rows,
                columns,
                start,
                end,
                excluded=excluded,
                block_id=block_id,
                normalization_rules=normalization_rules,
            )
            block_coverage = dict(copied["coverage"])
            block_coverage.update(
                {
                    "block_id": block_id,
                    "structure_id": structure_id,
                    "requested_target_rows": (end - start + 1) - len(excluded),
                    "successful_rows": len(copied["record_ids"]),
                    "attempt_status": "completed",
                    "final_successful_attempt": True,
                    "wall_seconds": round(time.monotonic() - block_started, 6),
                }
            )
            coverage.append(block_coverage)
            all_record_ids.extend(copied["record_ids"])
            valid_specs.append(dict(raw_block))
        except Exception as exc:
            partial_ids = getattr(exc, "record_ids", [])
            partial_unit_ids = getattr(exc, "row_unit_ids", [])
            failed_start = locals().get("start") if isinstance(locals().get("start"), int) else None
            failed_end = locals().get("end") if isinstance(locals().get("end"), int) else None
            safe_excluded = (
                locals().get("excluded", {}) if isinstance(locals().get("excluded"), dict) else {}
            )
            errors.append(
                {
                    "block_id": block_id,
                    "error": str(exc),
                    "traceback": traceback.format_exc(),
                    "wall_seconds": round(time.monotonic() - block_started, 6),
                }
            )
            coverage.append(
                _failed_coverage(
                    block_id,
                    failed_start,
                    failed_end,
                    safe_excluded,
                    partial_ids,
                    partial_unit_ids,
                    state,
                    str(exc),
                )
            )
            all_record_ids.extend(str(value) for value in partial_ids)
    report_path = _write_report(args.get("report_path"), coverage, errors)
    requested_run_id = args.get("run_id")
    if requested_run_id:
        run_id = str(requested_run_id)
    else:
        article = getattr(
            getattr(getattr(agent, "request", None), "scope", None),
            "article_id",
            "article",
        )
        run_id = f"{article}::native_table_run::{len(runs) + 1}"
    complete = (
        bool(coverage)
        and not errors
        and all(item.get("coverage_conservation", {}).get("pass") for item in coverage)
    )
    total_rows = int((structure.get("summary") or {}).get("row_count") or 0)
    represented_rows = {
        row
        for item in coverage
        if isinstance(item.get("start_row"), int) and isinstance(item.get("end_row"), int)
        for row in range(item["start_row"], item["end_row"] + 1)
    }
    source_scope_complete = (
        bool(total_rows) and represented_rows == set(range(1, total_rows + 1)) and complete
    )
    requested_target_rows = sum(
        int(item.get("requested_target_rows", item.get("input_physical_rows", 0)))
        - len(item.get("filtered_rows") or [])
        if "requested_target_rows" not in item
        else int(item["requested_target_rows"])
        for item in coverage
    )
    unresolved_rows = [row for item in coverage for row in item.get("unresolved_rows") or []]
    # Invalid structure IDs fail before a row range is known. Preserve their
    # original error instead of masking it while summarizing successful ranges.
    known_ranges = [
        item
        for item in coverage
        if isinstance(item.get("start_row"), int) and isinstance(item.get("end_row"), int)
    ]
    aggregate = {
        "start_row": min((item["start_row"] for item in known_ranges), default=None),
        "end_row": max((item["end_row"] for item in known_ranges), default=None),
        "input_physical_rows": sum(item["input_physical_rows"] for item in coverage),
        "requested_target_rows": requested_target_rows,
        "copied_rows": len(set(all_record_ids)),
        "filtered_rows": sum(len(item.get("filtered_rows") or []) for item in coverage),
        "skipped_rows": sum(len(item.get("skipped_rows") or []) for item in coverage),
        "unresolved_rows": unresolved_rows,
        "row_unit_ids": [uid for item in coverage for uid in item.get("row_unit_ids") or []],
        "record_ids": list(dict.fromkeys(all_record_ids)),
        "coverage_conservation": {
            "pass": complete,
            "requested_target_rows": requested_target_rows,
            "copied_rows": len(set(all_record_ids)),
            "unresolved_rows": len(unresolved_rows),
        },
        "source_scope_complete": source_scope_complete,
    }
    result = _result(
        "complete" if complete else "partial",
        all_record_ids,
        aggregate,
        run_id=run_id,
        blocks=coverage,
        errors=errors,
        report_path=report_path,
    )
    result["copy_seconds"] = round(time.monotonic() - started, 6)
    result["source_scope_complete"] = source_scope_complete
    runs[run_id] = {
        "run_id": run_id,
        "unit_id": unit_id,
        "structure": structure,
        "blocks": valid_specs,
        "coverage": coverage,
        "record_ids": list(dict.fromkeys(all_record_ids)),
        "normalization_rules": normalization_rules,
        "selection_key": selection_key,
        "status": "copied",
        "result": result,
    }
    _save(agent)
    return result
