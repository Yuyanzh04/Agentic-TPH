"""Run article-scoped analysis as ordinary Python in an isolated workspace.

The host exposes approved article leaves and small, source-locating helpers.
Analysis code may read with the normal Python ecosystem and may persist files
in the workspace.  Scientific filtering and evidence interpretation belong to
the caller; this module only records the source objects that were accessed.
"""

from __future__ import annotations

import ast
import json
import time
import traceback
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from pipeline.curator_parsing.execute.sandbox import (
    MAX_CODE_BYTES,
    MAX_TIMEOUT_SECONDS,
    SandboxContractError,
)
from pipeline.curator_parsing.sources.archives import extract_member_chain

OUTPUT_DISPLAY_LIMIT = 240_000


def validate_article_analysis_code(code: str) -> str:
    """Validate only the code contract before ordinary Python execution."""

    if not isinstance(code, str) or not code.strip():
        raise SandboxContractError("analysis_code must be a non-empty string")
    if len(code.encode("utf-8")) > MAX_CODE_BYTES:
        raise SandboxContractError("analysis_code exceeds 128KiB")
    try:
        ast.parse(code, mode="exec")
    except SyntaxError as exc:
        raise SandboxContractError("analysis_code is not valid Python") from exc
    return code


def _resolve_assets(manifest: Mapping[str, Any], *, scratch_root: Path) -> list[dict[str, Any]]:
    """Resolve approved handles to regular host paths without copying leaves."""

    assets: list[dict[str, Any]] = []
    identities: set[tuple[str, str | None]] = set()
    for raw in manifest.get("assets") or ():
        if not isinstance(raw, Mapping):
            continue
        asset_id = str(raw.get("asset_id") or "")
        member_path = str(raw.get("member_path") or "") or None
        identity = (asset_id, member_path)
        if not asset_id or identity in identities:
            raise SandboxContractError("article assets require unique object handles")
        identities.add(identity)
        source = Path(str(raw.get("source_path") or "")).expanduser()
        if source.is_symlink() or not source.is_file():
            raise SandboxContractError(
                f"article source must be a regular non-symlink file: {asset_id}"
            )
        root_text = str(raw.get("asset_root_path") or "").strip()
        if root_text:
            root = Path(root_text).expanduser()
            if root.is_symlink() or not root.is_dir():
                raise SandboxContractError("declared article asset root is unavailable")
            try:
                source.resolve().relative_to(root.resolve())
            except ValueError as exc:
                raise SandboxContractError("article source escapes its declared root") from exc
        internal = source
        if member_path:
            internal = extract_member_chain(
                source,
                member_path,
                scratch_root=scratch_root / "source-members",
                label=asset_id,
            )
        assets.append(
            {
                "asset_id": asset_id,
                "member_path": member_path,
                "source_format": str(raw.get("source_format") or "").casefold(),
                "internal_path": str(internal),
            }
        )
    if not assets:
        raise SandboxContractError("article sandbox has no approved leaf assets")
    return assets


def _runner_source(*, code_path: Path, context_path: Path, result_path: Path) -> str:
    """Build the child runner; normal imports and file writes remain available."""

    return (
        r'''import builtins as _builtins
import csv
import json
import os
import traceback
from pathlib import Path

import openpyxl as _openpyxl
import pandas as _pd

_CODE = Path(__CODE_PATH__)
_CONTEXT = Path(__CONTEXT_PATH__)
_RESULT = Path(__RESULT_PATH__)
_context = json.loads(_CONTEXT.read_text(encoding="utf-8"))
_CONTEXT.unlink()
_assets = {}
_pdf_tables = {}
for _table in _context.get("pdf_tables", []):
    if not isinstance(_table, dict):
        continue
    _key = (str(_table.get("asset_id") or ""), _table.get("member_path"), str(_table.get("sheet") or ""))
    if _key[0] and _key[2]:
        _pdf_tables[_key] = _table
for _item in _context.get("assets", []):
    _assets[(str(_item["asset_id"]), _item.get("member_path"))] = _item
_assets_by_path = {str(Path(_item["internal_path"]).resolve()): _item for _item in _assets.values()}
_accessed_files = []
_accessed_tables = {}

def _clone(value):
    return json.loads(json.dumps(value, ensure_ascii=False, default=str))

def _asset(asset_id, member_path=None):
    key = (str(asset_id), member_path)
    if key in _assets:
        return _assets[key]
    matches = [item for (candidate, _member), item in _assets.items() if candidate == str(asset_id)]
    if len(matches) != 1:
        raise KeyError("unknown or ambiguous article object handle: " + str(asset_id))
    return matches[0]

def _mark(item):
    handle = {"asset_id": item["asset_id"], "member_path": item.get("member_path")}
    if handle not in _accessed_files:
        _accessed_files.append(handle)

def _merge_row_range(ranges, start, end):
    """Merge observed physical row intervals without claiming unseen rows."""
    if start is None or end is None or int(start) < 1 or int(end) < int(start):
        return list(ranges)
    values = sorted([*ranges, [int(start), int(end)]])
    merged = []
    for left, right in values:
        if merged and left <= merged[-1][1] + 1:
            merged[-1][1] = max(merged[-1][1], right)
        else:
            merged.append([left, right])
    return merged


def _record_table(item, sheet, physical_rows, physical_columns, locator=None,
                  observed_range=None, complete=False):
    locator = locator if isinstance(locator, dict) else {}
    key = (str(item["asset_id"]), item.get("member_path"), str(sheet), str(locator.get("object_id") or ""))
    row = {"asset_id": item["asset_id"], "member_path": item.get("member_path"),
           "sheet": str(sheet), "physical_rows": int(physical_rows),
           "physical_columns": int(physical_columns), "row_ranges": [],
           "complete": False, "exhausted": False}
    if locator.get("object_id"):
        row["object_id"] = str(locator["object_id"])
    if locator.get("page") is not None:
        row["page"] = locator["page"]
    current = _accessed_tables.get(key)
    if current is None:
        current = row
        _accessed_tables[key] = current
    current["physical_rows"] = max(current["physical_rows"], row["physical_rows"])
    current["physical_columns"] = max(current["physical_columns"], row["physical_columns"])
    if complete:
        current["row_ranges"] = _merge_row_range(current["row_ranges"], 1, physical_rows)
        current["complete"] = True
        current["exhausted"] = True
    elif observed_range is not None:
        current["row_ranges"] = _merge_row_range(current["row_ranges"], observed_range[0], observed_range[1])

def _approved_item(source):
    candidate = getattr(source, "io", source)
    try:
        resolved = str(Path(os.fspath(candidate)).resolve())
    except (TypeError, ValueError) as exc:
        raise ValueError("dataframe readers require article_file(asset_id)") from exc
    return _assets_by_path.get(resolved)

def article_file(asset_id, member_path=None):
    item = _asset(asset_id, member_path)
    _mark(item)
    return item["internal_path"]

def _record_excel_result(item, sheet_name, result):
    workbook = _REAL_LOAD_WORKBOOK(item["internal_path"], read_only=True, data_only=True)
    try:
        if isinstance(result, dict):
            selected = list(result)
        elif isinstance(sheet_name, (list, tuple)):
            selected = [workbook.sheetnames[value] if isinstance(value, int) else str(value) for value in sheet_name]
        elif sheet_name is None:
            selected = list(workbook.sheetnames)
        elif isinstance(sheet_name, int):
            selected = [workbook.sheetnames[sheet_name]]
        else:
            selected = [str(sheet_name)]
        for name in selected:
            worksheet = workbook[name]
            _record_table(item, name, worksheet.max_row, worksheet.max_column)
    finally:
        workbook.close()

def _tracked_excel_file(path_or_buffer, *args, **kwargs):
    item = _approved_item(path_or_buffer)
    if item is None:
        return _REAL_EXCEL_FILE(path_or_buffer, *args, **kwargs)
    _mark(item)
    return _REAL_EXCEL_FILE(path_or_buffer, *args, **kwargs)

def _tracked_read_excel(io, *args, **kwargs):
    item = _approved_item(io)
    if item is None:
        return _REAL_READ_EXCEL(io, *args, **kwargs)
    _mark(item)
    result = _REAL_READ_EXCEL(io, *args, **kwargs)
    _record_excel_result(item, kwargs.get("sheet_name", args[0] if args else 0), result)
    return result

def _tracked_read_csv(filepath_or_buffer, *args, **kwargs):
    item = _approved_item(filepath_or_buffer)
    if item is None:
        return _REAL_READ_CSV(filepath_or_buffer, *args, **kwargs)
    _mark(item)
    result = _REAL_READ_CSV(filepath_or_buffer, *args, **kwargs)
    delimiter = kwargs.get("sep", kwargs.get("delimiter", ","))
    with Path(item["internal_path"]).open("r", encoding=kwargs.get("encoding") or "utf-8-sig", errors="replace", newline="") as handle:
        rows = list(csv.reader(handle, delimiter=delimiter))
    _record_table(item, "__default__", len(rows), max([len(row) for row in rows] + [0]))
    return result

class _TrackedWorkbook:
    def __init__(self, workbook, item):
        self._workbook, self._item = workbook, item
    @property
    def sheetnames(self):
        return list(self._workbook.sheetnames)
    @property
    def active(self):
        worksheet = self._workbook.active
        _record_table(self._item, worksheet.title, worksheet.max_row, worksheet.max_column)
        return worksheet
    @property
    def worksheets(self):
        values = list(self._workbook.worksheets)
        for worksheet in values:
            _record_table(self._item, worksheet.title, worksheet.max_row, worksheet.max_column)
        return values
    def __getitem__(self, key):
        worksheet = self._workbook[key]
        _record_table(self._item, worksheet.title, worksheet.max_row, worksheet.max_column)
        return worksheet
    def __getattr__(self, name):
        return getattr(self._workbook, name)
    def close(self):
        return self._workbook.close()

def _tracked_load_workbook(filename, *args, **kwargs):
    source = getattr(filename, "name", None) if hasattr(filename, "read") else filename
    item = _approved_item(source) if source is not None and not isinstance(source, int) else None
    if item is None:
        return _REAL_LOAD_WORKBOOK(filename, *args, **kwargs)
    _mark(item)
    if kwargs.get("read_only") is False:
        raise ValueError("article workbooks are read-only")
    kwargs["read_only"] = True
    return _TrackedWorkbook(_REAL_LOAD_WORKBOOK(filename, *args, **kwargs), item)

_REAL_READ_EXCEL, _REAL_EXCEL_FILE = _pd.read_excel, _pd.ExcelFile
_REAL_READ_CSV, _REAL_LOAD_WORKBOOK = _pd.read_csv, _openpyxl.load_workbook
_openpyxl.load_workbook = _tracked_load_workbook
_pd.ExcelFile, _pd.read_excel, _pd.read_csv = _tracked_excel_file, _tracked_read_excel, _tracked_read_csv

def list_article_files():
    return [{"asset_id": item["asset_id"], "member_path": item.get("member_path"), "source_format": item.get("source_format")} for item in _assets.values()]

def _locator(item, sheet, row, column=None):
    value = {"asset_id": item["asset_id"], "member_path": item.get("member_path"), "sheet": sheet, "row": int(row)}
    if column is not None:
        value["column"] = int(column)
    return value

def _delimited_rows(item, sheet):
    delimiter = "\t" if item.get("source_format") in {"tsv", "tab"} else ","
    with Path(item["internal_path"]).open("r", encoding="utf-8-sig", errors="replace", newline="") as handle:
        for row_number, values in enumerate(csv.reader(handle, delimiter=delimiter), 1):
            yield {"values": values, "locator": _locator(item, sheet, row_number)}

def _json_rows(item, sheet):
    path = Path(item["internal_path"])
    if item.get("source_format") in {"jsonl", "ndjson"}:
        with path.open("r", encoding="utf-8-sig", errors="replace") as handle:
            for row_number, line in enumerate(handle, 1):
                if line.strip():
                    yield {"values": json.loads(line), "locator": _locator(item, sheet, row_number)}
        return
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    for row_number, row in enumerate(value if isinstance(value, list) else [value], 1):
        yield {"values": row, "locator": _locator(item, sheet, row_number)}

def _text_rows(item, sheet):
    with Path(item["internal_path"]).open("r", encoding="utf-8-sig", errors="replace") as handle:
        for row_number, line in enumerate(handle, 1):
            yield {"values": [line.rstrip("\r\n")], "locator": _locator(item, sheet, row_number)}

def _xlsx_rows(item, sheet):
    workbook = _REAL_LOAD_WORKBOOK(item["internal_path"], read_only=True, data_only=True)
    try:
        worksheet = workbook[workbook.sheetnames[0]] if sheet in {"", "__default__", None} else workbook[str(sheet)]
        for row_number, values in enumerate(worksheet.iter_rows(values_only=True), 1):
            yield {"values": list(values), "locator": _locator(item, worksheet.title, row_number)}
    finally:
        workbook.close()

def _pdf_rows(table):
    for raw in table.get("rows", []):
        if not isinstance(raw, dict) or not isinstance(raw.get("values"), list) or not isinstance(raw.get("locator"), dict):
            raise ValueError("PDF table rows require host values and a physical locator")
        yield {"values": list(raw["values"]), "locator": dict(raw["locator"])}

def iter_table_rows(asset_id, sheet="__default__", member_path=None):
    item = _asset(asset_id, member_path)
    _mark(item)
    key = (str(asset_id), member_path, str(sheet))
    pdf_table = _pdf_tables.get(key)
    format_name = item.get("source_format")
    if pdf_table is not None:
        iterator = _pdf_rows(pdf_table)
    elif format_name in {"csv", "tsv", "tab"}:
        iterator = _delimited_rows(item, sheet)
    elif format_name in {"xlsx", "xlsm"}:
        iterator = _xlsx_rows(item, sheet)
    elif format_name in {"json", "jsonl", "ndjson"}:
        iterator = _json_rows(item, sheet)
    elif format_name in {"txt", "text", "md", "xml", "html", "htm"}:
        iterator = _text_rows(item, sheet)
    else:
        raise ValueError("object is not supported by iter_table_rows; use article_file with a normal reader")
    for row in iterator:
        values = row.get("values")
        width = len(values) if isinstance(values, (list, tuple, dict)) else 1
        _record_table(item, row["locator"]["sheet"], row["locator"]["row"], width, row["locator"], observed_range=[row["locator"]["row"], row["locator"]["row"]])
        yield row
    # A natural generator completion is recorded separately from dimensions;
    # early break intentionally leaves exhausted=False.
    table_key = (str(item["asset_id"]), item.get("member_path"), str(sheet), "")
    if table_key in _accessed_tables:
        _accessed_tables[table_key]["exhausted"] = True

def export_table_rows(asset_id, sheet="__default__", start_row=None,
                       end_row=None, member_path=None):
    """Return selected native rows and locators as one structured artifact."""
    start = 1 if start_row is None else int(start_row)
    if start < 1:
        raise ValueError("start_row must be one-based")
    end = None if end_row is None else int(end_row)
    if end is not None and end < start:
        raise ValueError("end_row must not precede start_row")
    selected, total = [], 0
    for physical in iter_table_rows(asset_id, sheet, member_path):
        total = max(total, int(physical["locator"]["row"]))
        row_number = int(physical["locator"]["row"])
        if row_number >= start and (end is None or row_number <= end):
            selected.append({"values": physical["values"], "locator": physical["locator"]})
    selected_end = total if end is None else min(end, total)
    complete = start == 1 and selected_end == total
    # Reaching the end of the iterator is an explicit exhaustion event. It is
    # separate from the selected range returned to the agent.
    if total:
        width = max((len(row["values"]) for row in selected), default=0)
        _record_table(_asset(asset_id, member_path), str(sheet), total, width, complete=True)
    return {
        "rows": selected,
        "source_provenance": {"sources": [{
            "asset_id": str(asset_id), "member_path": member_path, "sheet": str(sheet),
            "mode": "full" if complete else "selected_range",
            "locators": [{"row_range": [start, selected_end]}],
            "complete": complete, "total_rows": total,
        }]},
        "coverage": {
            "total_rows": total, "selected_rows": len(selected),
            "row_ranges": [[start, selected_end]] if selected_end >= start else [],
            "complete": complete,
        },
    }


def read_table_cell(asset_id, sheet, row, column, member_path=None):
    target_row, target_column = int(row), int(column)
    if target_row < 1 or target_column < 1:
        raise ValueError("row and column are one-based positive integers")
    for physical in iter_table_rows(asset_id, sheet, member_path):
        if physical["locator"]["row"] != target_row:
            continue
        values = physical["values"]
        if isinstance(values, dict):
            keys = list(values)
            value = values.get(keys[target_column - 1]) if target_column <= len(keys) else None
        else:
            value = values[target_column - 1] if target_column <= len(values) else None
        locator = dict(physical["locator"])
        locator["column"] = target_column
        return {"value": value, "locator": locator}
    raise IndexError("requested physical row is outside the object")

def _write_result(payload):
    _RESULT.write_text(json.dumps(payload, ensure_ascii=False, default=str), encoding="utf-8")

def _source_provenance_guidance():
    allowed_modes = ["preview", "full", "selected_range"]
    accessed_assets = []
    for handle in _accessed_files:
        item = _asset(handle["asset_id"], handle.get("member_path"))
        existing_locators = []
        for table in _accessed_tables.values():
            if (str(table.get("asset_id")) != str(handle.get("asset_id"))
                    or table.get("member_path") != handle.get("member_path")):
                continue
            base = {}
            for key in ("sheet", "page", "object_id"):
                if table.get(key) not in (None, ""):
                    base[key] = table[key]
            ranges = table.get("row_ranges") or []
            if ranges:
                for row_range in ranges:
                    locator = dict(base)
                    locator["row_range"] = row_range
                    existing_locators.append(locator)
            elif base:
                existing_locators.append(base)
        accessed_assets.append({
            "asset_id": handle.get("asset_id"),
            "member_path": handle.get("member_path"),
            "source_format": item.get("source_format"),
            "existing_locators": existing_locators,
        })
    return {
        "allowed_modes": allowed_modes,
        "locator_requirement": "locators must be a non-empty list of non-empty objects (dicts), not strings.",
        "complete_rule": "complete must be true exactly when mode is 'full'; use false for 'preview' or 'selected_range'.",
        "accessed_assets": accessed_assets,
        "scope_rule": "Choose mode and locators from the code's actual read scope; file access alone does not imply full coverage.",
    }

def _source_provenance_errors(provenance):
    errors = []
    guidance = _source_provenance_guidance()
    accessed_assets = {str(item.get("asset_id")) for item in _accessed_files}
    if not isinstance(provenance, dict):
        return ["analysis_result.source_provenance must be an object with a non-empty sources list."]
    sources = provenance.get("sources")
    if not isinstance(sources, list) or not sources:
        return ["analysis_result.source_provenance.sources must be a non-empty list."]
    allowed_modes = set(guidance["allowed_modes"])
    for index, source in enumerate(sources):
        prefix = "analysis_result.source_provenance.sources[" + str(index) + "]"
        if not isinstance(source, dict):
            errors.append(prefix + " must be an object.")
            continue
        asset_id = str(source.get("asset_id") or "")
        if asset_id not in accessed_assets:
            errors.append(
                prefix + ".asset_id=" + repr(source.get("asset_id"))
                + " does not match an accessed asset; accessed asset IDs are "
                + repr(sorted(accessed_assets)) + "."
            )
        mode = source.get("mode")
        mode_is_valid = isinstance(mode, str) and mode in allowed_modes
        if not mode_is_valid:
            errors.append(
                prefix + ".mode=" + repr(mode) + " is invalid; allowed modes are "
                + repr(guidance["allowed_modes"]) + "."
            )
        locators = source.get("locators")
        if not isinstance(locators, list) or not locators:
            errors.append(prefix + ".locators must be a non-empty list of non-empty dict objects.")
        else:
            for locator_index, locator in enumerate(locators):
                locator_prefix = prefix + ".locators[" + str(locator_index) + "]"
                if not isinstance(locator, dict):
                    errors.append(
                        locator_prefix + " is " + type(locator).__name__
                        + "; locators must contain dict objects, not strings or scalar values."
                    )
                elif not any(value not in (None, "", [], {}) for value in locator.values()):
                    errors.append(locator_prefix + " is empty; each locator dict needs a source coordinate.")
        complete = source.get("complete")
        if not isinstance(complete, bool):
            errors.append(prefix + ".complete must be a boolean.")
        elif mode_is_valid and complete != (mode == "full"):
            errors.append(
                prefix + ".complete=" + repr(complete) + " conflicts with mode="
                + repr(mode) + "; complete must be true exactly for mode='full'."
            )
        elif not mode_is_valid:
            errors.append(
                prefix + ".complete=" + repr(complete) + " cannot be validated with unsupported mode="
                + repr(mode) + "; after choosing a legal mode, complete must be true exactly for mode='full'."
            )
    return errors

try:
    _namespace = {
        "__builtins__": vars(_builtins),
        "__name__": "__main__",
        "article_file": article_file,
        "list_article_files": list_article_files,
        "iter_table_rows": iter_table_rows,
        "read_table_cell": read_table_cell,
        "export_table_rows": export_table_rows,
    }
    exec(compile(_CODE.read_text(encoding="utf-8"), str(_CODE), "exec"), _namespace, _namespace)
    _analysis_result = _namespace.get("analysis_result")
    base = {"accessed_files": _accessed_files, "accessed_tables": list(_accessed_tables.values())}
    if _analysis_result is None:
        _write_result({"status": "explored", "source_provenance": {"sources": []}, **base})
    elif not isinstance(_analysis_result, dict):
        raise TypeError("analysis_result must be a dict")
    else:
        provenance = _analysis_result.get("source_provenance")
        provenance_errors = _source_provenance_errors(provenance) if provenance is not None else []
        valid_provenance = provenance is not None and not provenance_errors
        _write_result({
            "status": "completed",
            "observation": _clone(_analysis_result),
            "source_provenance": provenance if valid_provenance else {"sources": []},
            "source_provenance_optional": True,
            **base,
        })
except BaseException as exc:
    _write_result({"status": "failed", "error": str(exc) or type(exc).__name__, "error_type": type(exc).__name__,
                   "accessed_files": _accessed_files, "accessed_tables": list(_accessed_tables.values()),
                   "traceback": traceback.format_exc()})
    raise
'''.replace("__CODE_PATH__", json.dumps(str(code_path)))
        .replace("__CONTEXT_PATH__", json.dumps(str(context_path)))
        .replace("__RESULT_PATH__", json.dumps(str(result_path)))
    )


def _read_log(path: str | Path | None) -> str:
    if not path:
        return ""
    try:
        return Path(path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def _display_output(raw: str, *, redactions: Mapping[str, str]) -> tuple[str, dict[str, Any]]:
    scrubbed = raw
    for physical, handle in sorted(redactions.items(), key=lambda item: len(item[0]), reverse=True):
        scrubbed = scrubbed.replace(physical, handle)
    start = max(0, len(scrubbed) - OUTPUT_DISPLAY_LIMIT)
    return scrubbed[start:], {
        "start": start,
        "end": len(scrubbed),
        "total": len(scrubbed),
        "truncated": start > 0,
    }


def run_article_analysis_code(
    code: str,
    *,
    manifest: Mapping[str, Any],
    scratch_root: str | Path,
    timeout_seconds: float = MAX_TIMEOUT_SECONDS,
    workspace_root: str | Path | None = None,
    source_cache_root: str | Path | None = None,
) -> dict[str, Any]:
    """Run ordinary article Python with approved inputs and persistent workspace."""

    started = time.monotonic()
    try:
        validate_article_analysis_code(code)
    except SandboxContractError as exc:
        return {
            "status": "failed",
            "error": str(exc),
            "error_code": "analysis_code_contract",
            "wall_seconds": round(time.monotonic() - started, 6),
        }
    if (
        isinstance(timeout_seconds, bool)
        or not isinstance(timeout_seconds, (int, float))
        or not 0 < float(timeout_seconds) <= MAX_TIMEOUT_SECONDS
    ):
        return {"status": "failed", "error": "invalid_timeout_seconds"}
    timeout = float(timeout_seconds)
    scratch = Path(scratch_root).expanduser().resolve()
    workspace = Path(workspace_root).expanduser().resolve() if workspace_root else scratch
    source_cache = (
        Path(source_cache_root).expanduser().resolve()
        if source_cache_root
        else scratch.parent / (scratch.name + "-sources")
    )
    scratch.mkdir(parents=True, exist_ok=True)
    workspace.mkdir(parents=True, exist_ok=True)
    source_cache.mkdir(parents=True, exist_ok=True)
    execution_root = scratch
    try:
        execution_root.relative_to(workspace)
    except ValueError:
        execution_root = workspace / ".article-runtime"
        execution_root.mkdir(parents=True, exist_ok=True)
    code_path, context_path = (
        execution_root / "analysis_code.py",
        execution_root / "article_context.json",
    )
    result_path, runner_path = execution_root / "result.json", execution_root / "runner.py"
    result_path.unlink(missing_ok=True)
    try:
        resolved_assets = _resolve_assets(manifest, scratch_root=source_cache)
        code_path.write_text(code, encoding="utf-8")
        context_path.write_text(
            json.dumps(
                {
                    "article_id": str(manifest.get("article_id") or ""),
                    "assets": resolved_assets,
                    "pdf_tables": list(manifest.get("pdf_table_specs") or ()),
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        runner_path.write_text(
            _runner_source(code_path=code_path, context_path=context_path, result_path=result_path),
            encoding="utf-8",
        )
        redactions = {
            str(scratch): "<analysis_scratch>",
            **{
                str(item["internal_path"]): f"<article_file:{item['asset_id']}"
                + (f"::{item['member_path']}" if item.get("member_path") else "")
                + ">"
                for item in resolved_assets
            },
        }
        from .environment import run_python

        completed = run_python(
            runner_path,
            workspace=workspace,
            input_files=[Path(item["internal_path"]) for item in resolved_assets],
            timeout_seconds=timeout,
        )
    except Exception as exc:  # noqa: BLE001 - sandbox setup must preserve the exact host error
        return {
            "status": "failed",
            "error": str(exc) or type(exc).__name__,
            "error_type": type(exc).__name__,
            "traceback": traceback.format_exc(),
            "wall_seconds": round(time.monotonic() - started, 6),
        }
    stdout_raw, stderr_raw = (
        _read_log(completed.get("stdout_path")),
        _read_log(completed.get("stderr_path")),
    )
    stdout, stdout_meta = _display_output(stdout_raw, redactions=redactions)
    stderr, stderr_meta = _display_output(stderr_raw, redactions=redactions)
    output_fields = {
        "stdout": stdout,
        "stderr": stderr,
        "stdout_path": completed.get("stdout_path"),
        "stderr_path": completed.get("stderr_path"),
        "analysis_result_path": str(result_path),
        "stdout_chars": len(stdout_raw),
        "stderr_chars": len(stderr_raw),
        "stdout_char_count": len(stdout_raw),
        "stderr_char_count": len(stderr_raw),
        "stdout_display": stdout_meta,
        "stderr_display": stderr_meta,
    }
    output_fields.update(
        {
            "stdout_display_start": stdout_meta["start"],
            "stdout_display_end": stdout_meta["end"],
            "stdout_truncated": stdout_meta["truncated"],
            "stderr_display_start": stderr_meta["start"],
            "stderr_display_end": stderr_meta["end"],
            "stderr_truncated": stderr_meta["truncated"],
        }
    )
    if completed.get("timed_out"):
        return {
            **output_fields,
            **completed,
            "status": "timeout",
            "error": "analysis_code_timeout",
            "wall_seconds": round(time.monotonic() - started, 6),
        }
    result: dict[str, Any] = {}
    if result_path.is_file():
        try:
            value = json.loads(result_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            value = {
                "status": "failed",
                "error": f"sandbox_result_invalid: {exc}",
                "traceback": traceback.format_exc(),
            }
        if isinstance(value, Mapping):
            result.update(value)
    result.setdefault("status", "completed" if completed.get("returncode") == 0 else "failed")
    result.setdefault("error", None if completed.get("returncode") == 0 else "analysis_code_failed")
    result.setdefault("returncode", completed.get("returncode"))
    result.setdefault("timed_out", False)
    result.update(output_fields)
    result["wall_seconds"] = round(time.monotonic() - started, 6)
    if result.get("traceback"):
        result["traceback"], result["traceback_display"] = _display_output(
            str(result["traceback"]), redactions=redactions
        )
    return result


__all__ = ["run_article_analysis_code", "validate_article_analysis_code"]
