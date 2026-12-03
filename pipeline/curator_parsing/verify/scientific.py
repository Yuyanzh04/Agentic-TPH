"""Pure source-scoped scientific checks; no reader, model routing or article pipeline."""

from __future__ import annotations
import json
import math
import re
from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any
from ..field_contract import semantic_description_allowed

AA20 = frozenset("ACDEFGHIKLMNPQRSTVWY")

VERIFY_FIELDS = ("cdr3_alpha", "cdr3_beta", "peptide", "mhc", "assay")

_NON_ALNUM = re.compile(r"[^A-Z0-9]+")

_SOURCE_FIELD_ALIASES = {
    "cdr3_alpha": ("alpha_cdr3", "cdr3_alpha", "tcr_alpha_cdr3", "cdr3_alpha_sequence"),
    "cdr3_beta": ("beta_cdr3", "cdr3_beta", "tcr_beta_cdr3", "cdr3_beta_sequence"),
    "peptide": ("peptide", "peptide_seq", "peptide_sequence"),
    "mhc": ("mhc", "mhc_allele", "mhc_raw_label"),
    "assay": ("assay",),
}

_CHAIN_FIELD_NAMES = ("chain", "tcr_chain", "chain_type")

_CHAIN_TARGETS = {
    "alpha": "cdr3_alpha",
    "a": "cdr3_alpha",
    "tra": "cdr3_alpha",
    "tr_alpha": "cdr3_alpha",
    "tcr_alpha": "cdr3_alpha",
    "beta": "cdr3_beta",
    "b": "cdr3_beta",
    "trb": "cdr3_beta",
    "tr_beta": "cdr3_beta",
    "tcr_beta": "cdr3_beta",
    "gamma": "cdr3_gamma",
    "g": "cdr3_gamma",
    "trg": "cdr3_gamma",
    "tr_gamma": "cdr3_gamma",
    "tcr_gamma": "cdr3_gamma",
    "delta": "cdr3_delta",
    "d": "cdr3_delta",
    "trd": "cdr3_delta",
    "tr_delta": "cdr3_delta",
    "tcr_delta": "cdr3_delta",
}

_JOIN_CARDINALITIES = frozenset(
    {
        "one_to_one",
        "one_to_many",
        "many_to_one",
        "many_to_many",
        "ambiguous",
    }
)

# A paper source can be cited at the paragraph/section, figure/table, or
# attachment/page level. Character spans, cells, and image boxes are useful
# refinements, but they are not required for the default source-region
# contract. Keep this list aligned with record_contract._meaningful_locator;
# the verifier must not turn an accepted source-region citation into an
# artificial exact-coordinate requirement.
_SOURCE_REGION_LOCATOR_KEYS = frozenset(
    {
        "asset_id",
        "member_path",
        "page",
        "frame",
        "sheet",
        "row",
        "column",
        "row_range",
        "column_range",
        "char_span",
        "bbox",
        "section",
        "block",
        "block_index",
        "paragraph",
        "paragraph_index",
        "table",
        "table_id",
        "panel",
        "panel_id",
        "figure",
        "figure_id",
        "attachment",
        "attachment_id",
        "source_path",
        "content_path",
        "object_id",
        "xpath",
    }
)


def _json_value(value: Any) -> Any:
    return json.loads(json.dumps(value, ensure_ascii=False, sort_keys=True, default=str))


def _chain_target(fields: Mapping[str, Any] | None) -> str | None:
    """Resolve only an explicit chain field; V/J names are not chain evidence."""
    if not isinstance(fields, Mapping):
        return None
    for name in _CHAIN_FIELD_NAMES:
        raw = fields.get(name)
        if raw in (None, ""):
            continue
        token = str(raw).strip().casefold().replace("-", "_").replace(" ", "_")
        target = _CHAIN_TARGETS.get(token)
        if target:
            return target
    return None


def _field_aliases(field: str, fields: Mapping[str, Any] | None = None) -> tuple[str, ...]:
    aliases = list(dict.fromkeys((field, *_SOURCE_FIELD_ALIASES.get(field, ()))))
    if field in {"cdr3_alpha", "cdr3_beta", "cdr3_gamma", "cdr3_delta"}:
        if _chain_target(fields) == field:
            aliases.append("cdr3_aa")
    return tuple(dict.fromkeys(aliases))


def _canonical_field_name(field: Any, fields: Mapping[str, Any] | None = None) -> str:
    """Map one documented source-field alias to its verification field.

    Claims retain their original ``fact.field`` spelling.  This narrow map is
    used only when comparing a claim to the canonical record field; it does
    not normalize arbitrary user-provided names or mutate the claim.
    """
    candidate = str(field or "")
    if candidate == "cdr3_aa":
        return _chain_target(fields) or candidate
    for canonical in VERIFY_FIELDS:
        if candidate in _field_aliases(canonical, fields):
            return canonical
    return candidate


def _verification_fields(fields: Mapping[str, Any]) -> tuple[str, ...]:
    """Verify every observed source field; provider routing retains its whitelist."""
    return tuple(
        dict.fromkeys(
            _canonical_field_name(name, fields)
            for name, value in fields.items()
            if name != "chain_scope" and value not in (None, "")
        )
    )


def _source_unresolved(record: Mapping[str, Any]) -> bool:
    source = record.get("source")
    return (
        isinstance(source, Mapping)
        and str(source.get("verification_status") or "").strip().casefold() == "unresolved"
    )


def _field_value(fields: Mapping[str, Any], field: str) -> Any:
    values = [
        fields[name]
        for name in _field_aliases(field, fields)
        if name in fields and fields[name] not in (None, "")
    ]
    if len({str(value) for value in values}) > 1:
        raise ValueError(f"conflicting aliases for field {field}")
    return values[0] if values else None


def _field_provenance(record: Mapping[str, Any], field: str) -> Mapping[str, Any] | None:
    provenances = record.get("field_provenance")
    if not isinstance(provenances, Mapping):
        return None
    fields = record.get("fields") if isinstance(record.get("fields"), Mapping) else {}
    found: list[Mapping[str, Any]] = []
    for name in _field_aliases(field, fields):
        value = provenances.get(name)
        if isinstance(value, Mapping):
            found.append(value)
    if (
        len(found) > 1
        and len({json.dumps(_json_value(value), sort_keys=True) for value in found}) > 1
    ):
        raise ValueError(f"conflicting provenance aliases for field {field}")
    return found[0] if found else None


def _field_evidence_ids(
    source: Mapping[str, Any],
    field: str,
    fields: Mapping[str, Any] | None = None,
) -> list[str]:
    mapping = source.get("field_evidence_ids")
    if not isinstance(mapping, Mapping):
        return []
    values: list[str] = []
    for name in _field_aliases(field, fields):
        candidate = mapping.get(name)
        if isinstance(candidate, list):
            values.extend(str(item).strip() for item in candidate if str(item).strip())
    return list(dict.fromkeys(values))


def _provenance_has_index_axis(provenance: Mapping[str, Any]) -> bool:
    """Reject dataframe/index positions wherever a physical locator is declared."""
    if any(key in provenance for key in ("dataframe_index", "index")):
        return True
    for key in ("cell", "locator", "source_locator", "source_cell"):
        value = provenance.get(key)
        if isinstance(value, Mapping) and any(
            axis in value for axis in ("dataframe_index", "index")
        ):
            return True
    return False


def _is_source_region_precision(provenance: Mapping[str, Any]) -> bool:
    """Whether a field uses the broad source-region contract.

    ``record_facts`` writes ``source_region`` for ordinary literal reads. A
    missing precision is treated the same way so older/manual records do not
    acquire an accidental character-span requirement. Explicit precisions
    such as ``cell`` continue to request their exact locator checks.
    """
    return str(provenance.get("evidence_precision") or "").strip().casefold() in {
        "",
        "source_region",
    }


def _has_source_region_locator(locator: Mapping[str, Any]) -> bool:
    return any(locator.get(key) not in (None, "", [], {}) for key in _SOURCE_REGION_LOCATOR_KEYS)


def _raw(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value)).strip().upper()


def _squeezed(value: Any) -> str:
    return _NON_ALNUM.sub("", str(value).upper())


def _contains(text: Any, value: Any) -> bool:
    if text in (None, "") or value in (None, ""):
        return False
    raw_text, raw_value = _raw(text), _raw(value)
    if raw_value and raw_value in raw_text:
        return True
    compact_text, compact_value = _squeezed(text), _squeezed(value)
    return bool(compact_value and compact_value in compact_text)


def sequence_structure(record: Mapping[str, Any]) -> dict[str, Any]:
    from .field_aliases import mapped_record

    record = mapped_record(record)
    fields = record.get("fields")
    fields = fields if isinstance(fields, Mapping) else {}
    violations: list[dict[str, Any]] = []
    for field in ("cdr3_alpha", "cdr3_beta"):
        value = _field_value(fields, field)
        if value is None:
            continue
        receipt = (record.get("normalized_fields") or {}).get(field, {})
        if (
            receipt.get("normalization_class", "formatting") == "formatting"
            and receipt.get("raw_text") == value
            and not receipt.get("value_issues")
            and isinstance(receipt.get("normalized_value"), str)
        ):
            value = receipt["normalized_value"]
        text = str(value).strip().upper()
        if not text:
            violations.append({"field": field, "code": "cdr3_empty"})
        elif not set(text) <= AA20:
            violations.append({"field": field, "code": "cdr3_invalid_characters"})
    return {"status": "fail" if violations else "pass", "violations": violations}


def row_conservation(
    accounting: Sequence[Mapping[str, Any]], *, labeled_record_count: int, allow_empty: bool = False
) -> dict[str, Any]:
    required = {
        "task_id",
        "attempt_id",
        "attempt_status",
        "final_successful_attempt",
        "object_id",
        "input_physical_rows",
        "filtered_rows",
        "expanded_rows",
        "output_rows",
        "filter_reasons",
    }
    invalid_reasons: dict[str, list[str]] = {}
    seen_tasks: set[tuple[str, str]] = set()
    seen_attempts: set[str] = set()
    final_rows: dict[tuple[str, str], list[Mapping[str, Any]]] = defaultdict(list)
    legacy_fields = {
        "read_rows",
        "expected_output_rows",
        "actual_output_rows",
        "input_rows",
        "expected_rows",
        "actual_rows",
        "partial",
        "status",
    }
    for index, row in enumerate(accounting):
        object_id = str(row.get("object_id") or "unknown")
        attempt_id = str(row.get("attempt_id") or "unknown")
        task_name = str(row.get("task_id") or "unknown")
        task_id = f"{task_name}:{object_id}"
        reasons: list[str] = []
        if required - set(row) or any(row.get(name) is None for name in required):
            reasons.append("physical_row_accounting_fields_missing")
        if any(
            not str(row.get(name) or "").strip() for name in ("task_id", "attempt_id", "object_id")
        ):
            reasons.append("physical_row_accounting_identity_invalid")
        if set(row) & legacy_fields:
            reasons.append("legacy_row_accounting_fields_present")
        if row.get("attempt_status") != "completed":
            reasons.append("attempt_is_not_successful")
        if row.get("final_successful_attempt") is not True:
            reasons.append("final_successful_attempt_missing")
        task_key = (task_name, object_id)
        if task_key in seen_tasks:
            reasons.append("duplicate_task_object_accounting")
        seen_tasks.add(task_key)
        if attempt_id in seen_attempts:
            reasons.append("duplicate_attempt_id")
        seen_attempts.add(attempt_id)
        values: dict[str, int] = {}
        if not reasons:
            for name in ("input_physical_rows", "filtered_rows", "expanded_rows", "output_rows"):
                value = row.get(name)
                if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                    reasons.append("physical_row_accounting_value_invalid")
                    break
                values[name] = value
        if values:
            if values["filtered_rows"] > values["input_physical_rows"]:
                reasons.append("filtered_rows_exceed_input_physical_rows")
            derived_expected = (
                values["input_physical_rows"] - values["filtered_rows"] + values["expanded_rows"]
            )
            if values["output_rows"] != derived_expected:
                reasons.append("output_rows_formula_mismatch")
        filter_reasons = row.get("filter_reasons")
        if not isinstance(filter_reasons, list) or any(
            not isinstance(item, Mapping)
            or not isinstance(item.get("reason"), str)
            or not item.get("reason")
            or isinstance(item.get("count"), bool)
            or not isinstance(item.get("count"), int)
            or item.get("count") < 0
            for item in filter_reasons
            if isinstance(filter_reasons, list)
        ):
            reasons.append("filter_reasons_invalid")
        elif values and sum(item["count"] for item in filter_reasons) != values["filtered_rows"]:
            reasons.append("filter_reason_count_mismatch")
        # Exploratory/failed attempts are intentionally excluded from the
        # authoritative output total.  A task with exactly one declared
        # final-success attempt contributes that attempt's output only; a
        # duplicate final declaration remains ambiguous and is rejected.
        if (
            row.get("attempt_status") == "completed"
            and row.get("final_successful_attempt") is True
            and isinstance(row.get("output_rows"), int)
            and not isinstance(row.get("output_rows"), bool)
            and row.get("output_rows") >= 0
        ):
            final_rows[task_key].append(row)
        if reasons:
            # A task/object can be present in more than one (invalid) row.
            # Keep every diagnostic instead of letting a later exploratory
            # attempt hide the earlier non-successful-attempt reason.
            invalid_reasons.setdefault(task_id, []).extend(reasons)
    invalid_reasons = {
        task_id: sorted(set(reasons)) for task_id, reasons in invalid_reasons.items()
    }
    invalid_tasks = sorted(invalid_reasons)

    def count_or_zero(row: Mapping[str, Any], name: str) -> int:
        value = row.get(name)
        return value if isinstance(value, int) and not isinstance(value, bool) else 0

    ledger_output_rows = sum(
        count_or_zero(rows[0], "output_rows") for rows in final_rows.values() if len(rows) == 1
    )
    expected = ledger_output_rows
    # The physical record file is the observed output.  Summing attempt rows
    # here would silently accumulate exploratory attempts or partial output.
    actual = labeled_record_count
    if accounting and actual != ledger_output_rows:
        invalid_reasons["row_accounting_record_count"] = [
            "output_rows_do_not_match_labeled_records"
        ]
        invalid_tasks = sorted(set(invalid_tasks) | {"row_accounting_record_count"})
    if not accounting and not (allow_empty and labeled_record_count == 0):
        invalid_reasons["row_accounting"] = ["missing_row_accounting"]
        invalid_tasks = ["row_accounting"]
    return {
        "expected": expected,
        "actual": actual,
        "ledger_output_rows": ledger_output_rows,
        "labeled_records": labeled_record_count,
        "status": "pass" if expected == actual and not invalid_tasks else "fail",
        "tasks": len(accounting),
        "final_successful_tasks": sum(1 for rows in final_rows.values() if len(rows) == 1),
        "invalid_tasks": invalid_tasks,
        "invalid_task_reasons": invalid_reasons,
        "reason": (
            "row_accounting_contract_failure"
            if invalid_tasks
            else None
            if expected == actual
            else "row_count_mismatch"
        ),
    }


def _unit_row_key(unit: Mapping[str, Any]) -> str | None:
    locator = unit.get("locator")
    locator = locator if isinstance(locator, Mapping) else {}
    if unit.get("kind") != "row" or locator.get("sheet") is None or locator.get("row") is None:
        return None
    asset = str(unit.get("asset_id") or locator.get("asset_id") or "")
    member = str(locator.get("member_path") or "")
    return f"{asset}|{member}|{locator['sheet']}|row:{locator['row']}"


def _locator_contract_reasons(unit: Mapping[str, Any]) -> list[str]:
    locator = unit.get("locator")
    if not isinstance(locator, Mapping):
        return ["locator_missing"]
    if any(name in locator for name in ("dataframe_index", "index")):
        return ["dataframe_index_not_source_row"]
    if unit.get("kind") == "row":
        row_number = locator.get("row")
        if not isinstance(row_number, int) or isinstance(row_number, bool) or row_number < 1:
            return ["physical_source_row_invalid"]
        if not str(locator.get("sheet") or "").strip():
            return ["source_sheet_missing"]
        if unit.get("row_reference_kind") != "source_row":
            return ["dataframe_index_not_source_row"]
    elif not _has_source_region_locator(locator):
        return ["text_or_image_locator_invalid"]
    return []


def _as_int(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str) and value.strip().isdigit():
        return int(value.strip())
    return None


def _locator_value(locator: Any, *names: str) -> Any:
    if not isinstance(locator, Mapping):
        return None
    for name in names:
        if name in locator and locator[name] not in (None, ""):
            return locator[name]
    return None


def _provenance_locator(provenance: Mapping[str, Any]) -> dict[str, Any]:
    """Return the source locator declared for one field/key.

    parsing emits either a compact ``cell``/``char_span`` shape or a nested
    ``locator``.  Both shapes are part of the file contract; this helper only
    combines them and never invents a row/column from a dataframe position.
    """
    result: dict[str, Any] = {}
    for nested_name in ("locator", "source_locator", "source_cell"):
        nested = provenance.get(nested_name)
        if isinstance(nested, Mapping):
            result.update(nested)
    cell = provenance.get("cell")
    if isinstance(cell, Mapping):
        result.update(cell)
    for name in ("column", "row", "sheet", "page", "frame", "bbox", "content_path", "char_span"):
        if name in provenance:
            result[name] = provenance[name]
    return result


def _char_span(locator: Mapping[str, Any]) -> tuple[int, int] | None:
    value = locator.get("char_span")
    if isinstance(value, Mapping):
        start, end = value.get("start"), value.get("end")
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes)) and len(value) == 2:
        start, end = value[0], value[1]
    else:
        return None
    start_i, end_i = _as_int(start), _as_int(end)
    if start_i is None or end_i is None or start_i < 0 or end_i < start_i:
        return None
    return start_i, end_i


def _bbox_tuple(value: Any) -> tuple[float, float, float, float] | None:
    """Normalize a JSON bbox sequence for exact physical-coordinate comparison."""
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)) or len(value) != 4:
        return None
    numbers: list[float] = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            return None
        number = float(item)
        if not math.isfinite(number):
            return None
        numbers.append(number)
    return tuple(numbers)


def _is_visual_unit(unit: Mapping[str, Any]) -> bool:
    return (
        str(unit.get("extraction_path") or "").casefold() == "visual_render"
        or str(unit.get("unit_type") or "").casefold() in {"visual_render", "image_region"}
        or str(unit.get("kind") or "").casefold() in {"figure", "image", "image_region"}
    )


def _visual_locator_contract_reasons(unit: Mapping[str, Any]) -> list[str]:
    """Validate physical identity for a visual source without requiring text."""
    locator = unit.get("locator")
    if not isinstance(locator, Mapping):
        return ["visual_source_locator_missing"]
    reasons: list[str] = []
    for name in ("article_id", "object_id", "asset_id"):
        if not str(unit.get(name) or locator.get(name) or "").strip():
            reasons.append(f"visual_source_{name}_missing")
    if (
        _as_int(locator.get("page")) is None
        and _as_int(locator.get("frame")) is None
        and not _has_source_region_locator(locator)
    ):
        reasons.append("visual_source_page_or_frame_missing")
    # A full figure/table/attachment page is a valid source region. Validate
    # a bbox when it is supplied, but do not require one merely to identify the
    # original visual source. Fine geometry remains available for routes that
    # need it and is still checked by _locator_alignment_reason.
    if locator.get("bbox") not in (None, "", [], {}):
        bbox = _bbox_tuple(locator.get("bbox"))
        if bbox is None:
            reasons.append("visual_source_bbox_invalid")
        elif bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
            reasons.append("visual_source_bbox_degenerate")
    if not str(unit.get("content_path") or "").strip():
        reasons.append("visual_source_content_path_missing")
    return reasons


def _unit_cell_value(unit: Mapping[str, Any], locator: Mapping[str, Any]) -> tuple[Any, str | None]:
    """Read exactly one source cell or one declared text span.

    ``column`` follows the source unit's explicit ``column_index_base``.
    Parsing row arrays default to zero; native table tools declare one-based
    physical columns. The declared locator must select that exact item.  A row's concatenated
    ``text`` is never used as a substitute for a missing cell locator.
    """
    declared_locator = unit.get("locator")
    if isinstance(declared_locator, Mapping):
        effective_locator = dict(declared_locator)
        effective_locator.update(locator)
    else:
        effective_locator = dict(locator)
    # parsing native PDF cell anchors carry one physical cell in `value`.
    # Locator alignment is checked before this payload reader is called.
    if "value" in unit and (
        unit.get("unit_type") == "cell_anchor"
        or unit.get("unit_role") == "cell_anchor"
        or unit.get("source_role") == "native_pdf_cell"
    ):
        return unit["value"], None
    values = unit.get("values")
    if isinstance(values, Mapping):
        column = _locator_value(effective_locator, "column", "column_name")
        if column in (None, "") or column not in values:
            return None, "literal_cell_locator_missing"
        value = values[column]
        if value is None:
            return None, None
        return value, None
    if isinstance(values, list):
        column = _as_int(_locator_value(effective_locator, "column", "column_index"))
        index_base = unit.get("column_index_base", 0)
        if index_base not in (0, 1):
            return None, "literal_cell_index_base_invalid"
        index = column - index_base if column is not None else None
        if index is None or index < 0 or index >= len(values):
            return None, "literal_cell_locator_missing"
        value = values[index]
        if value is None:
            return None, None
        return value, None
    text = unit.get("text")
    if isinstance(text, str):
        span = _char_span(effective_locator)
        if span is None or span[1] > len(text):
            return None, "text_span_locator_missing"
        return text[span[0] : span[1]], None
    return None, "source_payload_missing"


def _locator_alignment_reason(unit: Mapping[str, Any], locator: Mapping[str, Any]) -> str | None:
    """Check metadata that identifies the same physical source location.

    Value equality alone is insufficient: a duplicate value in another row,
    sheet, or page must not satisfy a field locator.  Missing metadata on the
    unit is tolerated only when the provenance does not declare that axis;
    native table provenance supplies all row and cell axes explicitly.
    """
    unit_locator = unit.get("locator")
    if not isinstance(unit_locator, Mapping):
        return "literal_locator_mismatch" if locator else None
    aliases = (
        ("article_id", "article_id"),
        ("asset_id", "asset_id"),
        ("file", "file"),
        ("member_path", "member_path"),
        ("sheet", "sheet"),
        ("object_id", "object_id"),
        ("page", "page"),
        ("frame", "frame"),
        ("content_path", "content_path"),
    )
    for left, right in aliases:
        declared = locator.get(left)
        actual = unit_locator.get(right, unit.get(right))
        if declared not in (None, ""):
            if actual in (None, ""):
                return "literal_locator_mismatch"
            if left == "file":
                declared_file, actual_file = str(declared), str(actual)
                same_file = (
                    declared_file == actual_file
                    or declared_file.endswith("/" + actual_file)
                    or actual_file.endswith("/" + declared_file)
                )
                if not same_file:
                    return "literal_locator_mismatch"
            elif declared != actual:
                return "literal_locator_mismatch"
    declared_row, actual_row = _as_int(locator.get("row")), _as_int(unit_locator.get("row"))
    if declared_row is not None and actual_row is not None and declared_row != actual_row:
        return "literal_locator_mismatch"
    declared_column = _locator_value(locator, "column", "column_name", "column_index")
    actual_column = _locator_value(unit_locator, "column", "column_name", "column_index")
    if (
        declared_column not in (None, "")
        and actual_column not in (None, "")
        and declared_column != actual_column
    ):
        return "literal_locator_mismatch"
    # A physical row owns its cells; bbox/span coordinates live on the
    # explicitly indexed cell, not on the row container. Row/object checks
    # above remain mandatory before selecting that cell's geometry.
    cells = unit.get("cell_evidence")
    column = _as_int(locator.get("column"))
    cell = cells.get(str(column)) if isinstance(cells, Mapping) and column is not None else None
    if isinstance(cell, Mapping):
        for axis in (
            "article_id",
            "asset_id",
            "member_path",
            "sheet",
            "object_id",
            "page",
            "row",
            "column",
        ):
            if (
                cell.get(axis) is not None
                and locator.get(axis) is not None
                and cell[axis] != locator[axis]
            ):
                return "literal_locator_mismatch"
        unit_locator = {**unit_locator, **cell}
    declared_bbox = locator.get("bbox")
    if declared_bbox not in (None, ""):
        actual_bbox = unit_locator.get("bbox")
        if actual_bbox in (None, ""):
            # PDF field locators may retain the renderer's clip bbox while
            # the source text unit exposes only the page text span.  In that
            # representation, the char span is the physical binding: it
            # must be a valid subspan of the same page text unit.  The exact
            # value is still checked by _unit_cell_value/_exact_unit_match.
            declared_span = _char_span(locator)
            actual_span = _char_span(unit_locator)
            kind = str(unit.get("kind") or "").casefold()
            unit_type = str(unit.get("unit_type") or "").casefold()
            text_unit = isinstance(unit.get("text"), str) and (
                unit_type == "text" or "text" in kind
            )
            if not (
                text_unit
                and declared_span is not None
                and actual_span is not None
                and actual_span[0] <= declared_span[0] <= declared_span[1] <= actual_span[1]
            ):
                return "literal_locator_mismatch"
        else:
            declared_tuple, actual_tuple = _bbox_tuple(declared_bbox), _bbox_tuple(actual_bbox)
            if declared_tuple is None or actual_tuple is None or declared_tuple != actual_tuple:
                return "literal_locator_mismatch"
    declared_span = _char_span(locator)
    if declared_span is not None:
        actual_span = _char_span(unit_locator)
        # A field span may identify a subspan of the source unit, but it must
        # still lie in the unit's declared physical span.  Missing/invalid
        # unit spans are not a license to use an unscoped text substring.
        if actual_span is None or not (
            actual_span[0] <= declared_span[0] <= declared_span[1] <= actual_span[1]
        ):
            return "literal_locator_mismatch"
    return None


def _semantic_description(provenance, value, field):
    return (
        isinstance(provenance, Mapping)
        and provenance.get("value_representation") == "semantic_description"
        and semantic_description_allowed(value, provenance.get("canonical_role") or field)
    )


def _exact_unit_match(
    unit: Mapping[str, Any],
    expected: Any,
    locator: Mapping[str, Any],
    *,
    field: str | None = None,
    semantic_description: bool = False,
) -> tuple[bool, str | None]:
    alignment_reason = _locator_alignment_reason(unit, locator)
    if alignment_reason:
        return False, alignment_reason
    actual, reason = _unit_cell_value(unit, locator)
    if reason:
        return False, reason
    if semantic_description:
        native_kind = str(unit.get("unit_type") or unit.get("kind") or "").lower()
        native_text = native_kind in {
            "text",
            "native_text",
            "text_block",
            "text_span",
            "page_view",
            "pdf_page",
            "pdf_text",
        }
        if (
            native_text
            and str(unit.get("mode") or "").lower() not in {"ocr", "visual"}
            and "values" not in unit
            and "value" not in unit
            and _char_span(locator) is not None
            and isinstance(actual, str)
            and actual.strip()
        ):
            return True, None
    if type(actual) is not type(expected):
        return False, "value_type_mismatch"
    if field in {"cdr3_alpha", "cdr3_beta"} and isinstance(actual, str):
        # exact-CDR3 permits strip/upper only; endpoints remain untouched.
        actual, expected = actual.strip().upper(), expected.strip().upper()
    matched = actual == expected
    native_kind = str(unit.get("unit_type") or unit.get("kind") or "").lower()
    native_text = native_kind in {
        "text",
        "native_text",
        "text_block",
        "text_span",
        "page_view",
        "pdf_page",
        "pdf_text",
    } and str(unit.get("mode") or "").lower() not in {"ocr", "visual"}
    if (
        not matched
        and native_text
        and "values" not in unit
        and "value" not in unit
        and _char_span(locator) is not None
        and isinstance(actual, str)
        and isinstance(expected, str)
    ):
        # A native char_span may identify the quoted evidence phrase. Match
        # the complete field token only inside that already-read span; cells
        # retain whole-cell equality, and shortened CDR3 tokens cannot pass.
        source = " ".join(actual.split())
        value = " ".join(expected.split())
        token_chars = (
            r"\w./:*-" if re.fullmatch(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)", value) else r"\w/:*-"
        )
        right_boundary = rf"(?![{token_chars}])"
        if field == "mhc":
            # English source prose can attach a participle to a complete MHC
            # name ("HLA-B*40:02-expressing"). The literal name remains intact;
            # allele continuations and shortened sequence tokens stay blocked.
            right_boundary = rf"(?:(?![{token_chars}])|(?=-expressing\b))"
        matched = (
            bool(value)
            and re.search(rf"(?<![{token_chars}]){re.escape(value)}{right_boundary}", source)
            is not None
        )
    return matched, None if matched else "value_not_at_exact_locator"


def _unit_column_value(unit: Mapping[str, Any], field: Any, locator: Any = None) -> Any:
    """Extract a join-key value using a declared cell/column only."""
    selected = dict(locator) if isinstance(locator, Mapping) else {}
    if field not in (None, ""):
        columns = unit.get("columns")
        if isinstance(columns, list):
            wanted = str(field).strip().casefold()
            for index, name in enumerate(columns):
                if str(name).strip().casefold() == wanted:
                    selected.setdefault("column", index)
                    break
    value, _ = _unit_cell_value(unit, selected)
    return value


def _record_location(record: Mapping[str, Any]) -> dict[str, Any]:
    source = record.get("source")
    source = source if isinstance(source, Mapping) else {}
    locators = source.get("source_locators")
    locators = locators if isinstance(locators, list) else []
    result: dict[str, Any] = {}
    for locator in locators:
        if isinstance(locator, Mapping):
            for key in (
                "article_id",
                "asset_id",
                "member_path",
                "object_id",
                "sheet",
                "row",
                "column",
                "page",
                "frame",
                "bbox",
                "content_path",
            ):
                if key not in result and locator.get(key) not in (None, ""):
                    result[key] = locator[key]
    source_article_ids = source.get("article_ids")
    if isinstance(source_article_ids, list) and len(source_article_ids) == 1:
        result.setdefault("article_id", source_article_ids[0])
    elif source.get("article_id") not in (None, ""):
        result.setdefault("article_id", source.get("article_id"))
    assembly = record.get("assembly")
    if isinstance(assembly, Mapping):
        for key in ("article_id", "asset_id", "object_id", "sheet", "row", "column"):
            if key not in result and assembly.get(key) not in (None, ""):
                result[key] = assembly[key]
    dataset = record.get("dataset")
    if isinstance(dataset, Mapping):
        source_row = dataset.get("source_row")
        if isinstance(source_row, Mapping):
            for key in (
                "article_id",
                "asset_id",
                "member_path",
                "object_id",
                "sheet",
                "row",
                "column",
                "file",
            ):
                if key not in result and source_row.get(key) not in (None, ""):
                    result[key] = source_row[key]
    article_id = record.get("article_id")
    if article_id not in (None, ""):
        result.setdefault("article_id", article_id)
    assembly = record.get("assembly")
    source_record_key = assembly.get("source_record_key") if isinstance(assembly, Mapping) else None
    if isinstance(source_record_key, str) and source_record_key.strip():
        parts = source_record_key.split("|")
        # canonical key: asset|member_path|sheet|row:N
        if len(parts) >= 4:
            result.setdefault("asset_id", parts[0])
            result.setdefault("member_path", parts[1])
            result.setdefault("sheet", parts[2])
            result.setdefault("object_id", parts[2])
            row_token = parts[3]
            if row_token.startswith("row:"):
                result.setdefault("row", _as_int(row_token[4:]))
    return result


def _scope_items(scope: Any) -> list[Mapping[str, Any]]:
    if isinstance(scope, Mapping):
        return [scope]
    if isinstance(scope, Sequence) and not isinstance(scope, (str, bytes)):
        return [item for item in scope if isinstance(item, Mapping)]
    return []


def _scope_values(scope: Mapping[str, Any], *names: str) -> set[str]:
    values: list[Any] = []
    for name in names:
        value = scope.get(name)
        if isinstance(value, list):
            values.extend(value)
        elif value not in (None, ""):
            values.append(value)
    return {str(value).strip() for value in values if str(value).strip()}


def _provenance_target_locator(provenance: Mapping[str, Any]) -> dict[str, Any]:
    """Return the physical target locator carried by field provenance.

    Broadcast provenance may store the target cell under ``locator``,
    ``target_locator``, or ``target``.  Source evidence remains in ``source_locators`` and is
    intentionally never used as the target locator here.
    """
    for key in ("target_locator", "target_cell"):
        value = provenance.get(key)
        if isinstance(value, Mapping):
            return dict(value)
    target = provenance.get("target")
    if isinstance(target, Mapping):
        nested = target.get("locator")
        if isinstance(nested, Mapping):
            result = dict(nested)
            result.update({key: value for key, value in target.items() if key != "locator"})
            return result
        return dict(target)
    locator = provenance.get("locator")
    return dict(locator) if isinstance(locator, Mapping) else {}


def _provenance_target_unit_ids(provenance: Mapping[str, Any]) -> set[str]:
    """Extract only target table/unit IDs, never source evidence IDs."""
    values: list[Any] = []
    for key in ("target_unit_id", "target_unit_ids"):
        value = provenance.get(key)
        if isinstance(value, list):
            values.extend(value)
        elif value not in (None, ""):
            values.append(value)
    locator = _provenance_target_locator(provenance)
    for key in ("unit_id", "unit_ids"):
        value = locator.get(key)
        if isinstance(value, list):
            values.extend(value)
        elif value not in (None, ""):
            values.append(value)
    return {str(value).strip() for value in values if str(value).strip()}


def _scope_range(scope: Mapping[str, Any], axis: str) -> tuple[int, int] | None:
    value = scope.get(f"{axis}_range")
    if isinstance(value, Mapping):
        start, end = value.get("start"), value.get("end")
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes)) and len(value) == 2:
        start, end = value[0], value[1]
    elif isinstance(scope.get(axis), Mapping):
        start, end = scope[axis].get("start"), scope[axis].get("end")
    else:
        start = scope.get(f"{axis}_start")
        end = scope.get(f"{axis}_end")
    start_i, end_i = _as_int(start), _as_int(end)
    if start_i is None and end_i is None:
        return None
    if start_i is None:
        start_i = end_i
    if end_i is None:
        end_i = start_i
    return (start_i, end_i) if start_i <= end_i else None


def _scope_covers(
    claim: Mapping[str, Any],
    record: Mapping[str, Any],
    unit: Mapping[str, Any],
    article_ids: Sequence[str] = (),
    provenance: Mapping[str, Any] | None = None,
) -> tuple[bool, str | None]:
    scopes = _scope_items(claim.get("scope"))
    if not scopes:
        return False, "broadcast_scope_missing"
    location = _record_location(record)
    unit_locator = unit.get("locator") if isinstance(unit.get("locator"), Mapping) else {}
    provenance_mapping = provenance if isinstance(provenance, Mapping) else {}
    target_locator = _provenance_target_locator(provenance_mapping)
    target_unit_ids = _provenance_target_unit_ids(provenance_mapping)
    context_only_scope_seen = False
    for scope in scopes:
        kind = str(scope.get("kind") or "article").strip().casefold()
        target_scope_ids = _scope_values(scope, "unit_id", "unit_ids")
        # An article-only claim is context evidence.  It has no physical
        # target and therefore cannot satisfy a record-level broadcast
        # provenance, even when the article and source unit happen to match.
        if kind == "article" and not target_scope_ids:
            context_only_scope_seen = True
            continue
        scope_article_ids = _scope_values(scope, "article_id", "article_ids")
        asset_ids = _scope_values(scope, "asset_id", "asset_ids")
        object_ids = _scope_values(scope, "object_id", "object_ids", "table", "sheet")
        unit_article = str(unit.get("article_id") or unit_locator.get("article_id") or "")
        record_article = str(location.get("article_id") or unit_article or "")
        claim_article = str(claim.get("article_id") or "")
        target_article = str(target_locator.get("article_id") or "")
        known_articles = {str(value).strip() for value in article_ids if str(value).strip()}
        if claim_article and kind == "external_dataset" and unit_article != claim_article:
            continue
        if (
            claim_article
            and kind != "external_dataset"
            and unit_article
            and claim_article != unit_article
        ):
            continue
        if claim_article and known_articles and claim_article not in known_articles:
            continue
        if kind == "external_dataset" or "evidence" in claim:
            evidence = claim.get("evidence")
            source_unit_id = str(unit.get("unit_id") or "")
            if not isinstance(evidence, list) or not any(
                isinstance(item, Mapping)
                and str(item.get("source_unit_id") or item.get("unit_id") or "").strip()
                == source_unit_id
                and (
                    not claim_article or str(item.get("article_id") or "").strip() == claim_article
                )
                for item in evidence
            ):
                continue
        # Scope has two independent unit namespaces.  Source-unit constraints
        # identify the article evidence unit being checked below; target-unit
        # constraints identify the table/cell target declared by provenance.
        # Never use one namespace to satisfy the other.
        source_scope_ids = _scope_values(scope, "source_unit_id", "source_unit_ids")
        if source_scope_ids and str(unit.get("unit_id") or "") not in source_scope_ids:
            continue
        if target_scope_ids and target_scope_ids != target_unit_ids:
            continue
        if scope_article_ids:
            if known_articles and not (scope_article_ids & known_articles):
                continue
            candidate_article = target_article or record_article or claim_article
            candidates = {
                value
                for value in (candidate_article, claim_article, record_article, unit_article)
                if value
            }
            if candidates and not candidates.issubset(scope_article_ids):
                continue
            if not candidates and len(scope_article_ids) != 1:
                continue
            if not candidates and known_articles and len(known_articles) != 1:
                continue
        elif known_articles and target_article and target_article not in known_articles:
            continue
        elif known_articles and record_article and record_article not in known_articles:
            continue
        if kind == "external_dataset":
            dataset = record.get("dataset")
            dataset = dataset if isinstance(dataset, Mapping) else {}
            sample_ids = _scope_values(scope, "sample_id", "sample_ids")
            if sample_ids:
                sample = dataset.get("sample_id") or _field_value(
                    record.get("fields") if isinstance(record.get("fields"), Mapping) else {},
                    "sample_id",
                )
                if str(sample or "").strip() not in sample_ids:
                    continue
        asset = str(
            target_locator.get("asset_id") or location.get("asset_id") or unit.get("asset_id") or ""
        )
        if asset_ids and asset not in asset_ids:
            continue
        object_id = str(
            target_locator.get("object_id")
            or target_locator.get("sheet")
            or location.get("object_id")
            or location.get("sheet")
            or unit.get("object_id")
            or unit_locator.get("sheet")
            or ""
        )
        if object_ids and object_id not in object_ids:
            continue
        row = _as_int(target_locator.get("row"))
        if row is None:
            row = _as_int(location.get("row"))
        if row is None:
            row = _as_int(unit_locator.get("row"))
        row_range = _scope_range(scope, "row")
        if row_range is not None and (row is None or not row_range[0] <= row <= row_range[1]):
            continue
        column = _as_int(target_locator.get("column"))
        if column is None:
            column = _as_int(location.get("column"))
        if column is None:
            column = _as_int(_provenance_locator(provenance_mapping).get("column"))
        column_range = _scope_range(scope, "column")
        if column_range is not None and (
            column is None or not column_range[0] <= column <= column_range[1]
        ):
            continue
        # ``kind=table`` without explicit table/range is a deliberately broad
        # article/table claim; all constrained claims above remain strict.
        if kind in {
            "article",
            "asset",
            "table",
            "table_rows",
            "table_block",
            "row",
            "column",
            "object",
            "external_dataset",
        }:
            return True, None
    if context_only_scope_seen:
        return False, "broadcast_scope_without_record_target"
    return False, "broadcast_scope_out_of_range"


def _claim_source_ids(claim: Mapping[str, Any]) -> set[str]:
    values: list[Any] = []
    if claim.get("source_unit_id") not in (None, ""):
        values.append(claim.get("source_unit_id"))
    for key in ("source_unit_ids", "evidence_ids"):
        value = claim.get(key)
        if isinstance(value, list):
            values.extend(value)
    evidence = claim.get("evidence")
    if isinstance(evidence, list):
        for item in evidence:
            if isinstance(item, Mapping):
                for key in ("source_unit_id", "unit_id"):
                    if item.get(key) not in (None, ""):
                        values.append(item[key])
    return {str(value).strip() for value in values if str(value).strip()}


def _relation_ids(relation: Mapping[str, Any]) -> set[str]:
    values: list[Any] = []
    for key in ("source_unit_ids", "target_unit_ids", "joined_from", "source_ids", "target_ids"):
        value = relation.get(key)
        if isinstance(value, list):
            values.extend(value)
    evidence = relation.get("evidence")
    if isinstance(evidence, list):
        for item in evidence:
            if isinstance(item, Mapping):
                for key in ("source_unit_id", "unit_id"):
                    if item.get(key) not in (None, ""):
                        values.append(item[key])
    provenance = relation.get("provenance")
    if isinstance(provenance, Mapping):
        value = provenance.get("source_unit_ids")
        if isinstance(value, list):
            values.extend(value)
    return {str(value).strip() for value in values if str(value).strip()}


def _additional_provenance_items(provenance: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    """Read the established list of additional field supports."""
    value = provenance.get("additional_provenance")
    return [item for item in value if isinstance(item, Mapping)] if isinstance(value, list) else []


def _provenance_declared_unit_ids(
    provenance: Mapping[str, Any], *, value_supports_only: bool = False
) -> list[str]:
    """Return units explicitly attached to one field, including supports.

    ``joined_from`` is deliberately excluded: it proves the full relation,
    while a join key's source/target field must be checked against the unit
    carrying that field (for example a header cell versus a data row).
    """
    values: list[str] = []
    for value in provenance.get("source_unit_ids") or []:
        if str(value).strip():
            values.append(str(value))
    supports = provenance.get("additional_provenance")
    if isinstance(supports, list):
        for support in supports:
            if not isinstance(support, Mapping):
                continue
            # A supplementary header explains a value; it does not carry it.
            # Primary literal header cells remain valid header-valued keys.
            if value_supports_only and support.get("mechanism") == "column_header":
                continue
            for value in support.get("source_unit_ids") or []:
                if str(value).strip():
                    values.append(str(value))
    return list(dict.fromkeys(values))


def _relation_key_fields(record: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Collect explicit per-record bilateral key declarations unchanged."""
    provenances = record.get("field_provenance")
    if not isinstance(provenances, Mapping):
        return []
    candidates: list[Mapping[str, Any]] = []
    for provenance in provenances.values():
        if not isinstance(provenance, Mapping):
            continue
        key = provenance.get("join_key")
        if isinstance(key, list):
            candidates.extend(item for item in key if isinstance(item, Mapping))
        evidence = provenance.get("join_evidence")
        if isinstance(evidence, Mapping):
            key_fields = evidence.get("join_key_fields")
            if isinstance(key_fields, list):
                candidates.extend(item for item in key_fields if isinstance(item, Mapping))
        supports = provenance.get("additional_provenance")
        if isinstance(supports, list):
            for support in supports:
                if not isinstance(support, Mapping):
                    continue
                key = support.get("join_key")
                if isinstance(key, list):
                    candidates.extend(item for item in key if isinstance(item, Mapping))
                evidence = support.get("join_evidence")
                if isinstance(evidence, Mapping):
                    key_fields = evidence.get("join_key_fields")
                    if isinstance(key_fields, list):
                        candidates.extend(item for item in key_fields if isinstance(item, Mapping))
    result: list[dict[str, Any]] = []
    seen: set[str] = set()
    for candidate in candidates:
        if not candidate.get("source_field") or not candidate.get("target_field"):
            continue
        normalized = _json_value(candidate)
        marker = json.dumps(normalized, ensure_ascii=False, sort_keys=True)
        if marker in seen:
            continue
        seen.add(marker)
        result.append(normalized)
    return result


def _relation_key_reasons(
    relation: Mapping[str, Any],
    units: Mapping[str, Mapping[str, Any]],
    *,
    record: Mapping[str, Any] | None = None,
) -> list[str]:
    keys = relation.get("join_keys")
    if not isinstance(keys, list) or not keys:
        return ["join_keys_missing"]
    source_ids = [
        str(value) for value in relation.get("source_unit_ids") or [] if str(value).strip()
    ]
    target_ids = [
        str(value) for value in relation.get("target_unit_ids") or [] if str(value).strip()
    ]
    if not source_ids or not target_ids:
        return ["join_endpoint_units_missing"]
    reasons: list[str] = []
    source_object = relation.get("source_object_id") or relation.get("source_object")
    target_object = relation.get("target_object_id") or relation.get("target_object")
    if isinstance(source_object, Mapping):
        source_object = source_object.get("object_id") or source_object.get("id")
    if isinstance(target_object, Mapping):
        target_object = target_object.get("object_id") or target_object.get("id")
    if not str(source_object or "").strip():
        reasons.append("join_source_object_missing")
    if not str(target_object or "").strip():
        reasons.append("join_target_object_missing")
    cardinality = str(relation.get("cardinality") or "").strip().casefold().replace("-", "_")
    if not cardinality:
        reasons.append("join_cardinality_missing")
    elif cardinality not in _JOIN_CARDINALITIES:
        reasons.append("join_cardinality_invalid")
    source_unit_objects = {
        str(units[unit_id].get("object_id") or "") for unit_id in source_ids if unit_id in units
    }
    target_unit_objects = {
        str(units[unit_id].get("object_id") or "") for unit_id in target_ids if unit_id in units
    }
    if source_object and source_unit_objects and str(source_object) not in source_unit_objects:
        reasons.append("join_source_object_mismatch")
    if target_object and target_unit_objects and str(target_object) not in target_unit_objects:
        reasons.append("join_target_object_mismatch")
    for side, side_ids, side_objects in (
        ("source", source_ids, source_unit_objects),
        ("target", target_ids, target_unit_objects),
    ):
        endpoint_scope = relation.get(f"{side}_scope")
        if not isinstance(endpoint_scope, Mapping):
            continue
        endpoint_scope_unit_ids = _scope_values(
            endpoint_scope, "unit_id", "unit_ids", "source_unit_id", "source_unit_ids"
        )
        scope_objects = _scope_values(endpoint_scope, "object_id", "object_ids", "table", "sheet")
        scope_assets = _scope_values(endpoint_scope, "asset_id", "asset_ids")
        scope_article_ids = _scope_values(endpoint_scope, "article_id", "article_ids")
        for unit_id in side_ids:
            unit = units.get(unit_id)
            if unit is None:
                continue
            locator = unit.get("locator") if isinstance(unit.get("locator"), Mapping) else {}
            if endpoint_scope_unit_ids and unit_id not in endpoint_scope_unit_ids:
                reasons.append(f"join_{side}_scope_unit_mismatch")
            unit_article = str(unit.get("article_id") or locator.get("article_id") or "")
            if scope_article_ids and unit_article not in scope_article_ids:
                reasons.append(f"join_{side}_scope_article_mismatch")
            unit_asset = str(unit.get("asset_id") or locator.get("asset_id") or "")
            if scope_assets and unit_asset not in scope_assets:
                reasons.append(f"join_{side}_scope_asset_mismatch")
            unit_object = str(
                unit.get("object_id") or locator.get("object_id") or locator.get("sheet") or ""
            )
            if scope_objects and unit_object not in scope_objects:
                reasons.append(f"join_{side}_scope_object_mismatch")
            row_range = _scope_range(endpoint_scope, "row")
            if row_range is not None:
                row = _as_int(locator.get("row"))
                if row is None or not row_range[0] <= row <= row_range[1]:
                    reasons.append(f"join_{side}_scope_row_mismatch")
            column_range = _scope_range(endpoint_scope, "column")
            if column_range is not None:
                column = _as_int(_locator_value(locator, "column", "column_index"))
                if column is None or not column_range[0] <= column <= column_range[1]:
                    reasons.append(f"join_{side}_scope_column_mismatch")
    for key in keys:
        if not isinstance(key, Mapping):
            reasons.append("join_key_invalid")
            continue
        source_locator = key.get("source_locator")
        target_locator = key.get("target_locator")
        source_locator = source_locator if isinstance(source_locator, Mapping) else {}
        target_locator = target_locator if isinstance(target_locator, Mapping) else {}
        source_field = key.get("source_field") or key.get("source_column_name")
        target_field = key.get("target_field") or key.get("target_column_name")
        source_value_expected = key.get("source_value", key.get("source_key"))
        target_value_expected = key.get("target_value", key.get("target_key"))
        key_source_ids = source_ids
        key_target_ids = target_ids
        explicit_key_fields = _relation_key_fields(record) if record is not None else []
        has_explicit_key_provenance = any(
            str(item.get("source_field") or "").strip() == str(source_field or "").strip()
            and str(item.get("target_field") or "").strip() == str(target_field or "").strip()
            for item in explicit_key_fields
        )
        if record is not None and has_explicit_key_provenance:
            source_provenance = _field_provenance(record, str(source_field or "")) or {}
            target_provenance = _field_provenance(record, str(target_field or "")) or {}
            declared_source_ids = _provenance_declared_unit_ids(
                source_provenance, value_supports_only=True
            )
            declared_target_ids = _provenance_declared_unit_ids(
                target_provenance, value_supports_only=True
            )
            same_key_field = str(source_field or "").strip() == str(target_field or "").strip()
            if same_key_field:
                # A legal same-name key may carry both endpoint units in one
                # field provenance.  Partition by the relation-declared
                # object before reading the two locators; do not read every
                # unit on both sides.  A third object remains an error.
                allowed_objects = {
                    str(value).strip()
                    for value in (source_object, target_object)
                    if str(value or "").strip()
                }
                for side, declared_ids in (
                    ("source", declared_source_ids),
                    ("target", declared_target_ids),
                ):
                    for unit_id in declared_ids:
                        unit = units.get(unit_id)
                        if unit is None:
                            continue
                        locator = (
                            unit.get("locator") if isinstance(unit.get("locator"), Mapping) else {}
                        )
                        actual_object = str(
                            unit.get("object_id") or locator.get("object_id") or ""
                        ).strip()
                        if not actual_object:
                            reasons.append(f"join_key_{side}_object_missing")
                        elif actual_object not in allowed_objects:
                            reasons.append(f"join_key_{side}_object_mismatch")

                def _key_unit_object(unit_id: str) -> str:
                    unit = units.get(unit_id) or {}
                    locator = (
                        unit.get("locator") if isinstance(unit.get("locator"), Mapping) else {}
                    )
                    return str(unit.get("object_id") or locator.get("object_id") or "").strip()

                source_matches = [
                    unit_id
                    for unit_id in declared_source_ids
                    if _key_unit_object(unit_id) == str(source_object or "").strip()
                ]
                target_matches = [
                    unit_id
                    for unit_id in declared_target_ids
                    if _key_unit_object(unit_id) == str(target_object or "").strip()
                ]

                # Pair relations name row endpoints but explicitly cite key
                # cells on each side. A same-name field on this record may
                # contain only its own side; resolve the other key from those
                # declared cells, never from equal values elsewhere.
                def _relation_key_cells(
                    side: str, expected_object: Any, key_locator: Mapping[str, Any]
                ) -> list[str]:
                    matches = set()
                    for evidence in relation.get("evidence") or []:
                        if not isinstance(evidence, Mapping) or not key_locator:
                            continue
                        unit_id = str(evidence.get(f"{side}_unit_id") or "")
                        if (
                            evidence.get(f"{side}_locator") == key_locator
                            and unit_id in units
                            and _key_unit_object(unit_id) == str(expected_object or "").strip()
                            and _locator_alignment_reason(units[unit_id], key_locator) is None
                        ):
                            matches.add(unit_id)
                    return list(matches) if len(matches) == 1 else []

                if not source_matches:
                    source_matches = _relation_key_cells("source", source_object, source_locator)
                if not target_matches:
                    target_matches = _relation_key_cells("target", target_object, target_locator)
                if source_matches:
                    declared_source_ids = source_matches
                elif declared_source_ids:
                    reasons.append("join_key_source_object_mismatch")
                else:
                    reasons.append("join_key_source_object_missing")
                if target_matches:
                    declared_target_ids = target_matches
                elif declared_target_ids:
                    reasons.append("join_key_target_object_mismatch")
                else:
                    reasons.append("join_key_target_object_missing")
            else:
                for side, declared_ids, expected_object in (
                    ("source", declared_source_ids, source_object),
                    ("target", declared_target_ids, target_object),
                ):
                    expected = str(expected_object or "").strip()
                    if not expected:
                        continue
                    for unit_id in declared_ids:
                        unit = units.get(unit_id)
                        if unit is None:
                            continue
                        locator = (
                            unit.get("locator") if isinstance(unit.get("locator"), Mapping) else {}
                        )
                        actual_object = str(
                            unit.get("object_id") or locator.get("object_id") or ""
                        ).strip()
                        if not actual_object:
                            reasons.append(f"join_key_{side}_object_missing")
                        elif actual_object != expected:
                            reasons.append(f"join_key_{side}_object_mismatch")
            # A key's physical endpoints come from its declared fields.  Do
            # not use the relation's data-row endpoint for a key stored in a
            # column header.
            if declared_source_ids:
                key_source_ids = declared_source_ids
            if declared_target_ids:
                key_target_ids = declared_target_ids
        source_values: list[Any] = []
        target_values: list[Any] = []
        for unit_id in key_source_ids:
            unit = units.get(unit_id)
            if unit is not None:
                value = _unit_column_value(unit, source_field, source_locator)
                if value is not None:
                    source_values.append(value)
                locator_reason = _locator_alignment_reason(unit, source_locator)
                if locator_reason:
                    reasons.append("join_source_locator_mismatch")
        for unit_id in key_target_ids:
            unit = units.get(unit_id)
            if unit is not None:
                value = _unit_column_value(unit, target_field, target_locator)
                if value is not None:
                    target_values.append(value)
                locator_reason = _locator_alignment_reason(unit, target_locator)
                if locator_reason:
                    reasons.append("join_target_locator_mismatch")
        if source_value_expected not in (None, ""):
            if not source_values:
                reasons.append("join_key_locator_missing")
            elif any(
                type(actual) is not type(source_value_expected) or actual != source_value_expected
                for actual in source_values
            ):
                reasons.append("join_declared_source_value_mismatch")
        if target_value_expected not in (None, ""):
            if not target_values:
                reasons.append("join_key_locator_missing")
            elif any(
                type(actual) is not type(target_value_expected) or actual != target_value_expected
                for actual in target_values
            ):
                reasons.append("join_declared_target_value_mismatch")
        if not source_values or not target_values:
            reasons.append("join_key_locator_missing")
            continue
        normalization = str(key.get("normalization") or "exact_trim_casefold")
        if normalization in {"exact_trim_casefold", "trim_casefold"}:

            def norm(value):
                return str(value).strip().casefold()
        elif normalization in {"exact", "none"}:
            # ``exact`` is physical equality.  In particular, leading or
            # trailing whitespace is evidence, not formatting to discard.
            def norm(value):
                return value
        else:
            reasons.append("join_key_normalization_unsupported")
            continue
        matches = [
            (source, target)
            for source in source_values
            for target in target_values
            if norm(source) == norm(target)
        ]
        if cardinality in {"one_to_many", "many_to_many", "ambiguous"} or len(matches) > 1:
            reasons.append("join_ambiguous")
        elif len(matches) != 1:
            reasons.append("join_key_mismatch")
    return sorted(set(reasons))


def evidence_contract(
    record: Mapping[str, Any],
    *,
    units: Mapping[str, Mapping[str, Any]],
    claims: Mapping[str, Mapping[str, Any]],
    relations: Mapping[str, Mapping[str, Any]],
    article_ids: Sequence[str] = (),
) -> dict[str, list[str]]:
    fields = record.get("fields")
    fields = fields if isinstance(fields, Mapping) else {}
    provenances = record.get("field_provenance")
    provenances = provenances if isinstance(provenances, Mapping) else {}
    source = record.get("source")
    source = source if isinstance(source, Mapping) else {}
    listed_ids = {str(value) for value in source.get("evidence_ids") or []}
    field_evidence = source.get("field_evidence_ids")
    field_evidence = field_evidence if isinstance(field_evidence, Mapping) else {}
    source_record_key = str((record.get("assembly") or {}).get("source_record_key") or "")
    known_articles = {str(value).strip() for value in article_ids if str(value).strip()}
    record_location = _record_location(record)
    declared_articles = {
        str(value).strip()
        for value in (
            record_location.get("article_id"),
            record.get("article_id"),
            *(
                source.get("article_ids")
                if isinstance(source.get("article_ids"), list)
                else [source.get("article_id")]
            ),
        )
        if str(value or "").strip()
    }
    article_scope_reasons: list[str] = []
    if len(declared_articles) > 1:
        article_scope_reasons.append("record_article_ids_conflict")
    if known_articles and any(article not in known_articles for article in declared_articles):
        article_scope_reasons.append("record_article_out_of_handoff_scope")
    result: dict[str, list[str]] = {}
    for field in _verification_fields(fields):
        field_value = _field_value(fields, field)
        if field_value in (None, ""):
            continue
        provenance = _field_provenance(record, field)
        reasons: list[str] = []
        reasons.extend(article_scope_reasons)
        if not isinstance(provenance, Mapping):
            result[field] = ["field_provenance_missing"]
            continue
        if _provenance_has_index_axis(provenance):
            reasons.append("dataframe_index_not_source_row")
        mechanism = str(provenance.get("mechanism") or "")
        source_ids = [str(value) for value in provenance.get("source_unit_ids") or []]
        if not source_ids:
            reasons.append("field_source_segment_ids_missing")
        authoritative_field_ids = set(_field_evidence_ids(source, field, fields))
        if not authoritative_field_ids:
            reasons.append("field_source_segment_ids_missing")
        elif set(source_ids) != authoritative_field_ids:
            reasons.append("field_source_segment_ids_mismatch")
        for unit_id in source_ids:
            unit = units.get(unit_id)
            if unit is None:
                reasons.append("foreign_or_unknown_source_segment")
                continue
            if unit_id not in listed_ids:
                reasons.append("field_source_segment_not_listed_for_record")
            listed_in_source_context = unit.get("listed_in_source_context")
            # Membership in the record's explicit source evidence list is the
            # authoritative context binding when listed_in_source_context is omitted;
            # an explicit False (or another malformed value) remains a hard
            # contract failure.
            if listed_in_source_context is False or (listed_in_source_context not in (None, True)):
                reasons.append("source_segment_not_listed_in_source_context")
            reasons.extend(_locator_contract_reasons(unit))
        if mechanism == "literal":
            visual_units = [
                units[unit_id]
                for unit_id in source_ids
                if unit_id in units and _is_visual_unit(units[unit_id])
            ]
            # OCR-derived support remains auxiliary text.  Its original-pixel
            # sibling is a separate review source and must create the model review
            # visual route even when the OCR field is otherwise unresolved.
            additional_visual_ids: list[str] = []
            for support in _additional_provenance_items(provenance):
                additional_visual_ids.extend(
                    str(value)
                    for value in support.get("original_image_unit_ids") or []
                    if str(value).strip()
                )
            if not additional_visual_ids and provenance.get("source_visual_unit_id"):
                additional_visual_ids.append(str(provenance["source_visual_unit_id"]))
            for unit_id in dict.fromkeys(additional_visual_ids):
                unit = units.get(unit_id)
                if unit is None:
                    reasons.append("visual_source_unit_missing")
                elif not _is_visual_unit(unit):
                    reasons.append("visual_source_unit_not_original_image")
                else:
                    visual_units.append(unit)
            if visual_units:
                visual_reasons = [
                    reason
                    for unit in visual_units
                    for reason in _visual_locator_contract_reasons(unit)
                ]
                declared_locator = _provenance_locator(provenance)
                if declared_locator:
                    for unit in visual_units:
                        image_locator = dict(declared_locator)
                        if image_locator.get(
                            "extraction_path"
                        ) == "ocr_transcription" and image_locator.get(
                            "source_visual_unit_id"
                        ) == unit.get("unit_id"):
                            # This span addresses the derived OCR string. The
                            # original image shares physical geometry, not text
                            # offsets; the OCR span is checked separately below.
                            image_locator.pop("char_span", None)
                        reason = _locator_alignment_reason(unit, image_locator)
                        if reason:
                            visual_reasons.append(reason)
                if visual_reasons:
                    reasons.extend(visual_reasons)
                else:
                    # A visual crop has no literal cell/text value. Keep literal match
                    # unverified and let model review independently inspect the crop.
                    reasons.append("visual_source_requires_verification")
            row_keys = {_unit_row_key(units[unit_id]) for unit_id in source_ids if unit_id in units}
            row_keys.discard(None)
            if source_record_key and any(key != source_record_key for key in row_keys):
                reasons.append("cross_row_fields_require_explicit_join")
            for unit_id in source_ids:
                unit = units.get(unit_id)
                if unit is None or _is_visual_unit(unit):
                    continue
                if _is_source_region_precision(provenance):
                    continue
                locator = _provenance_locator(provenance)
                matched, locator_reason = _exact_unit_match(
                    unit,
                    field_value,
                    locator,
                    field=field,
                    semantic_description=_semantic_description(provenance, field_value, field),
                )
                if locator_reason:
                    reasons.append(locator_reason)
                elif not matched:
                    reasons.append("value_not_at_exact_locator")
        elif mechanism == "broadcast":
            claim = claims.get(str(provenance.get("scope_claim_id") or ""))
            if not isinstance(claim, Mapping):
                reasons.append("broadcast_scope_claim_missing")
            else:
                fact = claim.get("fact")
                fact = fact if isinstance(fact, Mapping) else {}
                claim_fact_field = fact.get("field")
                claim_fact_value = fact.get("value")
                if (
                    _canonical_field_name(claim_fact_field) != field
                    or type(claim_fact_value) is not type(field_value)
                    or claim_fact_value != field_value
                ):
                    reasons.append("broadcast_scope_fact_mismatch")
                if not (_claim_source_ids(claim) & set(source_ids)):
                    reasons.append("broadcast_source_unit_mismatch")
                for unit_id in _claim_source_ids(claim) & set(source_ids):
                    unit = units.get(unit_id)
                    if unit is None:
                        continue
                    covered, scope_reason = _scope_covers(
                        claim, record, unit, article_ids, provenance
                    )
                    if not covered and scope_reason:
                        reasons.append(scope_reason)
        elif mechanism == "join":
            relation = relations.get(str(provenance.get("relation_id") or ""))
            if not isinstance(relation, Mapping):
                reasons.append("join_relation_missing")
            else:
                relation_ids = _relation_ids(relation)
                if not relation_ids or not set(source_ids).issubset(relation_ids):
                    reasons.append("join_provenance_units_mismatch")
                endpoint_ids = {
                    str(value)
                    for key in ("source_unit_ids", "target_unit_ids")
                    for value in (relation.get(key) or [])
                }
                for endpoint_key in ("source_unit_ids", "target_unit_ids", "joined_from"):
                    endpoint_values = relation.get(endpoint_key)
                    if isinstance(endpoint_values, list) and len(
                        {str(value) for value in endpoint_values}
                    ) != len(endpoint_values):
                        reasons.append("join_endpoint_ids_duplicate")
                relation_type = (
                    str(relation.get("relation_type") or relation.get("kind") or "")
                    .strip()
                    .casefold()
                )
                if relation_type != "joins_on":
                    reasons.append("join_relation_type_invalid")
                record_joined_from = provenance.get("joined_from")
                if endpoint_ids and (
                    not isinstance(record_joined_from, list)
                    or set(str(value) for value in record_joined_from) != endpoint_ids
                ):
                    reasons.append("join_provenance_units_mismatch")
                joined_from = relation.get("joined_from")
                if (
                    isinstance(joined_from, list)
                    and endpoint_ids
                    and set(str(value) for value in joined_from) != endpoint_ids
                ):
                    reasons.append("join_provenance_units_mismatch")
                relation_provenance = relation.get("provenance")
                if isinstance(relation_provenance, Mapping):
                    declared = set(
                        str(value) for value in relation_provenance.get("source_unit_ids") or []
                    )
                    declared_joined = set(
                        str(value) for value in relation_provenance.get("joined_from") or []
                    )
                    if endpoint_ids and declared != endpoint_ids:
                        reasons.append("join_provenance_units_mismatch")
                    if (
                        not isinstance(relation_provenance.get("joined_from"), list)
                        or not endpoint_ids
                        or declared_joined != endpoint_ids
                    ):
                        reasons.append("join_provenance_units_mismatch")
                else:
                    reasons.append("join_provenance_missing")
                if not isinstance(relation.get("evidence"), list) or not relation.get("evidence"):
                    reasons.append("join_evidence_missing")
                status = str(relation.get("status") or "").casefold()
                provenance_status = str(provenance.get("status") or "").casefold()
                relation_provenance_status = (
                    str(relation_provenance.get("status") or "").casefold()
                    if isinstance(relation_provenance, Mapping)
                    else ""
                )
                relation_uncertainty = relation.get("uncertainty")
                provenance_uncertainty = (
                    relation_provenance.get("uncertainty")
                    if isinstance(relation_provenance, Mapping)
                    else None
                )
                if (
                    status != "supported"
                    or provenance_status in {"ambiguous", "unresolved", "unsupported"}
                    or relation_provenance_status in {"ambiguous", "unresolved", "unsupported"}
                    or relation_uncertainty
                    or provenance_uncertainty
                ):
                    reasons.append("join_ambiguous")
                reasons.extend(_relation_key_reasons(relation, units, record=record))
                locator = _provenance_locator(provenance)
                for unit_id in source_ids:
                    unit = units.get(unit_id)
                    if unit is None:
                        continue
                    if _is_source_region_precision(provenance):
                        continue
                    matched, locator_reason = _exact_unit_match(
                        unit,
                        field_value,
                        locator,
                        field=field,
                        semantic_description=_semantic_description(provenance, field_value, field),
                    )
                    if locator_reason:
                        reasons.append(locator_reason)
                    elif not matched:
                        reasons.append("value_not_at_exact_locator")
        else:
            reasons.append("field_mechanism_invalid")
        if reasons:
            result[field] = sorted(set(reasons))
    return result


def field_existence(
    record: Mapping[str, Any],
    *,
    units: Mapping[str, Mapping[str, Any]],
    claims: Mapping[str, Mapping[str, Any]],
    relations: Mapping[str, Mapping[str, Any]],
    article_ids: Sequence[str] = (),
) -> dict[str, Any]:
    fields = record.get("fields")
    fields = fields if isinstance(fields, Mapping) else {}
    provenances = record.get("field_provenance")
    provenances = provenances if isinstance(provenances, Mapping) else {}
    per_field: dict[str, str] = {}
    details: dict[str, Any] = {}
    source = record.get("source") or {}
    source_unresolved = _source_unresolved(record)
    contract = evidence_contract(
        record, units=units, claims=claims, relations=relations, article_ids=article_ids
    )
    for field in _verification_fields(fields):
        value = _field_value(fields, field)
        if value in (None, ""):
            continue
        provenance = _field_provenance(record, field)
        source_ids = (
            list(provenance.get("source_unit_ids") or []) if isinstance(provenance, Mapping) else []
        )
        if source_unresolved and (
            not source_ids
            or any(unit_id not in units for unit_id in source_ids)
            or not _field_evidence_ids(source, field, fields)
            or not set(source_ids).issubset(set(source.get("evidence_ids") or []))
        ):
            per_field[field] = "unverified"
            details[field] = {
                "reason": "source_unresolved",
                "contract_reason_codes": contract.get(field, []),
            }
            continue
        if "visual_source_requires_verification" in contract.get(field, []):
            per_field[field] = "unverified"
            details[field] = {
                "reason": "visual_source_requires_verification",
                "contract_reason_codes": contract[field],
            }
            continue
        if field in contract:
            per_field[field] = "fail"
            detail: dict[str, Any] = {
                "reason": "evidence_contract_failure",
                "contract_reason_codes": contract[field],
            }
            if isinstance(provenance, Mapping) and provenance.get("mechanism") == "broadcast":
                claim = claims.get(str(provenance.get("scope_claim_id") or "")) or {}
                fact = claim.get("fact") if isinstance(claim, Mapping) else {}
                if isinstance(fact, Mapping) and "field" in fact:
                    # Keep the producer's spelling available for review; the
                    # claim object itself is never rewritten by verification.
                    detail["claim_fact_field"] = fact.get("field")
            details[field] = detail
            continue
        if not isinstance(provenance, Mapping):
            per_field[field] = "fail"
            details[field] = {"reason": "field_provenance_missing"}
            continue
        mechanism = str(provenance.get("mechanism") or "")
        source_ids = [str(value) for value in provenance.get("source_unit_ids") or []]
        if mechanism == "broadcast":
            claim = claims.get(str(provenance.get("scope_claim_id") or "")) or {}
            claim_ids = _claim_source_ids(claim)
            source_ids = [str(value) for value in claim_ids if str(value).strip()]
        elif mechanism == "join":
            relation = relations.get(str(provenance.get("relation_id") or "")) or {}
            relation_ids = _relation_ids(relation)
            # The field may be sourced from one endpoint, while the relation
            # proves the counterpart.  Existence for the field itself must use
            # its declared endpoint, not an unrelated full relation text.
            declared = [str(value) for value in provenance.get("source_unit_ids") or []]
            source_ids = declared or [str(value) for value in relation_ids]
        scoped = [units[unit_id] for unit_id in source_ids if unit_id in units]
        if mechanism == "literal" and _is_source_region_precision(provenance):
            passed = bool(scoped)
        elif mechanism == "literal":
            matches: list[bool] = []
            locator = _provenance_locator(provenance)
            for unit in scoped:
                matched, _ = _exact_unit_match(
                    unit,
                    value,
                    locator,
                    field=field,
                    semantic_description=_semantic_description(provenance, value, field),
                )
                matches.append(matched)
            passed = bool(matches) and all(matches)
        elif mechanism == "broadcast":
            claim = claims.get(str(provenance.get("scope_claim_id") or "")) or {}
            fact = claim.get("fact") if isinstance(claim, Mapping) else {}
            fact = fact if isinstance(fact, Mapping) else {}
            expected = fact.get("value", value)
            passed = False
            for unit in scoped:
                covered, _ = _scope_covers(claim, record, unit, article_ids, provenance)
                if not covered:
                    continue
                text = unit.get("text")
                values = unit.get("values")
                if isinstance(values, list):
                    passed = any(
                        type(cell) is type(expected) and cell == expected for cell in values
                    )
                elif isinstance(values, Mapping):
                    passed = any(
                        type(cell) is type(expected) and cell == expected
                        for cell in values.values()
                    )
                else:
                    passed = _contains(text, expected)
                if passed:
                    break
        elif mechanism == "join" and _is_source_region_precision(provenance):
            passed = bool(scoped)
        else:
            # Join endpoint cells are exact; relation key equality is checked
            # in the contract before this branch is reached.
            locator = _provenance_locator(provenance)
            matches: list[bool] = []
            for unit in scoped:
                matched, _ = _exact_unit_match(
                    unit,
                    value,
                    locator,
                    field=field,
                    semantic_description=_semantic_description(provenance, value, field),
                )
                matches.append(matched)
            passed = bool(matches) and all(matches)
        per_field[field] = "pass" if passed else "fail"
        details[field] = {
            "mechanism": mechanism,
            "source_unit_ids": source_ids,
            "reason": None if passed else "value_absent_from_scoped_units",
            "verification_scope": "source_location_only"
            if _is_source_region_precision(provenance)
            else "literal_source_match",
        }
        if mechanism == "broadcast" and isinstance(fact, Mapping) and "field" in fact:
            # Preserve the original claim field alias in the verdict without
            # changing the source claim or canonical record field.
            details[field]["claim_fact_field"] = fact.get("field")
    statuses = set(per_field.values())
    return {
        "status": "fail"
        if "fail" in statuses
        else "unverified"
        if "unverified" in statuses
        else "pass"
        if statuses
        else "skipped",
        **({"reason": "source_unresolved"} if "unverified" in statuses else {}),
        "per_field": per_field,
        "details": details,
    }


def review_has_unresolved_scope(review, record_id):
    """Only requests explicitly bounded by validated local verdicts avoid a whole-record block.

    A request cannot create a new local interpretation: its field_paths must be
    included in this review's localized issues, which delivery already withholds.
    Unknown paths or unassigned requests remain record-wide gaps.
    """
    if not review.get("evidence_requests"):
        return False
    localized = set()
    for field in review.get("fields", []):
        if field.get("observation_id") != record_id:
            continue
        if field.get("status") == "partial" and field.get("other_values_verified") is True:
            localized.update(
                issue["path"]
                for issue in field.get("issues", [])
                if isinstance(issue, dict)
                and isinstance(issue.get("path"), str)
                and issue.get("scope") in {"value", "assignment"}
            )
        elif field.get("status") in {"fail", "unresolved"} and field.get("scope") in {
            "value",
            "assignment",
        }:
            name = str(field["field"]).replace("~", "~0").replace("/", "~1")
            localized.add(field.get("path") or "/" + name)
    for request in review.get("evidence_requests") or []:
        if not isinstance(request, dict) or "record_ids" not in request:
            return True
        if record_id not in request["record_ids"]:
            continue
        mapping = request.get("field_paths")
        paths = mapping.get(record_id) if isinstance(mapping, dict) else None
        if (
            not isinstance(paths, list)
            or not paths
            or any(not isinstance(path, str) or path not in localized for path in paths)
        ):
            return True
    return False
