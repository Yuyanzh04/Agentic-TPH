"""Deterministic row-locator recovery from already-saved table read receipts.

Only a unique complete CDR3 token in the exact chain column of a cited HTML
table receipt can add physical provenance. A missing table scope is completed
only for an explicitly declared, positive table-row claim with one cited
receipt and one unambiguous physical row.
"""

from __future__ import annotations

import copy
from pathlib import Path
import re
from collections.abc import Mapping
from typing import Any

_CDR3_FIELDS = {"cdr3_alpha", "cdr3_beta", "cdr3_gamma", "cdr3_delta"}
_ROW_XPATH = re.compile(
    r"/tbody\[(?P<tbody>\d+)\]/tr\[(?P<row>\d+)\]/td\[(?P<column>\d+)\](?:/.*)?$"
)
_TABLE_XPATH = re.compile(r"/table\[\d+\]$")
_TABLE_PATH = re.compile(r"(?P<table>/.*?/table\[\d+\])(?:/|$)")
_TABLE_ROWS = re.compile(r"^\s*tbody\s+tr(\d+)\s*-\s*tr(\d+)\s*$", re.I)
_HEADER_XPATH = re.compile(r"/thead\[\d+\]/tr\[\d+\]/(?:th|td)\[(?P<column>\d+)\]$")
_HEADER_CDR3 = {
    "cdr3_alpha": re.compile(r"^cdr3\s*(?:α|alpha|a)(?:$|[^a-z])", re.I),
    "cdr3_beta": re.compile(r"^cdr3\s*(?:β|beta|b)(?:$|[^a-z])", re.I),
    "cdr3_gamma": re.compile(r"^cdr3\s*(?:γ|gamma|g)(?:$|[^a-z])", re.I),
    "cdr3_delta": re.compile(r"^cdr3\s*(?:δ|delta|d)(?:$|[^a-z])", re.I),
}


def _items(value: Any) -> list[dict[str, Any]]:
    if isinstance(value, Mapping):
        result = [dict(value)]
        result.extend(
            dict(item)
            for item in value.get("additional_provenance", [])
            if isinstance(item, Mapping)
        )
        return result
    if isinstance(value, list):
        return [dict(item) for item in value if isinstance(item, Mapping)]
    return []


def _ids(value: Any) -> set[str]:
    if isinstance(value, str):
        return {value}
    if isinstance(value, list):
        return {str(item) for item in value if item}
    return set()


def _table_receipt_identity(unit: Mapping[str, Any]) -> str | None:
    locator = unit.get("locator")
    if not isinstance(locator, Mapping):
        return None
    container = locator.get("reading_container_xpath")
    table_path = (
        str(container) if isinstance(container, str) and _TABLE_XPATH.search(container) else None
    )
    blocks = locator.get("source_blocks")
    if table_path is None and isinstance(blocks, list):
        for block in blocks:
            block_locator = block.get("locator") if isinstance(block, Mapping) else None
            xpath = block_locator.get("xpath") if isinstance(block_locator, Mapping) else None
            match = _TABLE_PATH.search(str(xpath or ""))
            if match:
                table_path = match.group("table")
                break
    if table_path is None:
        return None
    asset_id = str(unit.get("asset_id") or "")
    return asset_id + "#" + table_path if asset_id else "table#" + table_path


def _explicit_non_table_receipt(unit: Mapping[str, Any]) -> bool:
    text = unit.get("text")
    unit_type = unit.get("unit_type")
    locator = unit.get("locator")
    if (
        not isinstance(text, str)
        or not text.strip()
        or not isinstance(unit_type, str)
        or not unit_type.strip()
        or not isinstance(locator, Mapping)
    ):
        return False
    container = locator.get("reading_container_xpath")
    blocks = locator.get("source_blocks")
    if (
        not isinstance(container, str)
        or not container.strip()
        or _TABLE_PATH.search(container)
        or not isinstance(blocks, list)
        or not blocks
    ):
        return False
    for block in blocks:
        block_locator = block.get("locator") if isinstance(block, Mapping) else None
        xpath = block_locator.get("xpath") if isinstance(block_locator, Mapping) else None
        if not isinstance(xpath, str) or not xpath.strip() or _TABLE_PATH.search(xpath):
            return False
    return True


def _support_ids(support: Mapping[str, Any]) -> set[str]:
    ids = _ids(support.get("source_unit_ids"))
    for key in ("source_unit_id", "unit_id"):
        if support.get(key):
            ids.add(str(support[key]))
    return ids


def _sequence_fields(record: Mapping[str, Any]) -> list[tuple[str, str, list[dict[str, Any]]]]:
    from ..verify.field_aliases import canonical_field_name

    fields = record.get("fields")
    provenance = record.get("field_provenance")
    mapping = record.get("field_mapping")
    if not isinstance(fields, Mapping) or not isinstance(provenance, Mapping):
        return []
    mapping = mapping if isinstance(mapping, Mapping) else {}
    result: list[tuple[str, str, list[dict[str, Any]]]] = []
    for raw_name, raw_value in fields.items():
        if not isinstance(raw_value, str) or not raw_value.strip():
            continue
        try:
            canonical = canonical_field_name(raw_name, fields, mapping)
        except (KeyError, TypeError, ValueError):
            continue
        if canonical not in _CDR3_FIELDS:
            continue
        supports = [
            support
            for support in _items(provenance.get(raw_name))
            if str(support.get("mechanism") or "").casefold() == "literal"
        ]
        if supports:
            result.append((str(raw_name), raw_value.strip(), supports))
    return result


def _declared_range(scope: Mapping[str, Any]) -> tuple[int, int] | None:
    raw = scope.get("row_range")
    if (
        isinstance(raw, list)
        and len(raw) == 2
        and all(isinstance(x, int) and not isinstance(x, bool) for x in raw)
        and 1 <= raw[0] <= raw[1]
    ):
        return raw[0], raw[1]
    text = scope.get("table_rows")
    if isinstance(text, str):
        match = _TABLE_ROWS.fullmatch(text)
        if match:
            first, last = map(int, match.groups())
            if first >= 1 and first <= last:
                return first, last
    return None


def _header_columns(unit: Mapping[str, Any], canonical: str, table_xpath: str) -> set[int]:
    text = unit.get("text")
    locator = unit.get("locator")
    blocks = locator.get("source_blocks") if isinstance(locator, Mapping) else None
    if not isinstance(text, str) or not isinstance(blocks, list):
        return set()
    pattern = _HEADER_CDR3[canonical]
    columns: set[int] = set()
    for block in blocks:
        if not isinstance(block, Mapping):
            continue
        block_locator = block.get("locator")
        xpath = str(block_locator.get("xpath") or "") if isinstance(block_locator, Mapping) else ""
        if not xpath.startswith(table_xpath + "/"):
            continue
        match = _HEADER_XPATH.search(xpath)
        span = block.get("char_span")
        if not match or not isinstance(span, list) or len(span) != 2:
            continue
        start, end = span
        if (
            not isinstance(start, int)
            or not isinstance(end, int)
            or not 0 <= start <= end <= len(text)
        ):
            continue
        content = text[start:end].strip()
        first = content.split(maxsplit=1)[0] if content else ""
        if pattern.match(first):
            columns.add(int(match.group("column")))
    return columns


def _scope_state(
    evidence: Mapping[str, Any],
) -> tuple[dict[str, Any], tuple[int, int] | None, set[int] | None, str, bool, list[str]]:
    raw_scope = evidence.get("evidence_scope")
    scope = dict(raw_scope) if isinstance(raw_scope, Mapping) else {}
    row_bounds = _declared_range(scope)
    raw_block_ids = scope.get("block_indices")
    block_ids = (
        {x for x in raw_block_ids if isinstance(x, int) and not isinstance(x, bool)}
        if isinstance(raw_block_ids, list)
        else None
    )
    has_table_selector = bool(row_bounds is not None or "table_rows" in scope)
    kind = str(scope.get("kind") or "").casefold()
    compatible_kind = not kind or kind in {"table", "table_rows"}
    repair_ready = (
        has_table_selector and compatible_kind and block_ids is not None and bool(block_ids)
    )
    if not isinstance(raw_scope, Mapping):
        status = "missing"
        scope_causes = ["table_evidence_scope_missing"]
    elif not has_table_selector:
        status = "not_declared"
        scope_causes = ["table_row_scope_not_declared"]
    elif not compatible_kind:
        status = "other_scope_kind_preserved"
        scope_causes = ["evidence_scope_kind_is_not_table"]
    else:
        scope_causes = []
        if not kind:
            scope_causes.append("table_scope_kind_missing")
        if not scope.get("object_id"):
            scope_causes.append("table_scope_object_id_missing")
        if row_bounds is None:
            scope_causes.append("declared_table_row_range_missing_or_unrecognized")
        if block_ids is None or not block_ids:
            scope_causes.append("declared_table_block_scope_missing_or_empty")
        status = "declared" if not scope_causes else "partial"
    return scope, row_bounds, block_ids, status, repair_ready, scope_causes


def _candidate_rows(
    record: Mapping[str, Any],
    evidence: Mapping[str, Any],
    field_name: str,
    sequence: str,
    support: Mapping[str, Any],
    observed: Mapping[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[str], list[str], bool]:
    evidence_ids = _ids(evidence.get("source_unit_ids"))
    shared_ids = sorted(_support_ids(support) & evidence_ids)
    if not shared_ids:
        return [], [], ["no_shared_table_read_receipt"], [], False

    scope, row_bounds, block_ids, scope_status, scope_repair_ready, scope_causes = _scope_state(
        evidence
    )
    candidates: list[dict[str, Any]] = []
    out_of_scope: list[dict[str, Any]] = []
    subcauses: list[str] = []
    ambiguous_occurrence = False
    for unit_id in shared_ids:
        unit = observed.get(unit_id)
        if not isinstance(unit, Mapping):
            subcauses.append("cited_table_receipt_not_observed")
            continue
        article_id = record.get("article_id")
        if article_id and unit.get("article_id") and str(article_id) != str(unit.get("article_id")):
            subcauses.append("table_article_mismatch")
            continue
        locator = unit.get("locator")
        blocks = locator.get("source_blocks") if isinstance(locator, Mapping) else None
        text = unit.get("text")
        table_xpath = (
            locator.get("reading_container_xpath") if isinstance(locator, Mapping) else None
        )
        if not isinstance(text, str) or not isinstance(blocks, list) or not blocks:
            subcauses.append("table_row_source_blocks_missing")
            continue
        if not isinstance(table_xpath, str) or not _TABLE_XPATH.search(table_xpath):
            subcauses.append("table_xpath_missing_or_not_structural")
            continue
        expected_object = str(unit.get("object_id") or "")
        asset_id = str(unit.get("asset_id") or "")
        if not asset_id:
            subcauses.append("table_asset_id_missing_for_global_row_identity")
            continue
        if scope.get("object_id") not in (None, "", expected_object):
            subcauses.append("table_scope_object_id_conflicts_with_read_receipt")
            continue
        if scope.get("unit_id") not in (None, "", unit_id):
            subcauses.append("table_scope_unit_id_conflicts_with_read_receipt")
            continue
        expected_table_id = asset_id + "#" + table_xpath
        if scope.get("table_id") not in (None, "", expected_table_id):
            subcauses.append("table_scope_table_id_conflicts_with_read_receipt")
            continue
        if scope.get("table_xpath") not in (None, "", table_xpath):
            subcauses.append("table_scope_table_xpath_conflicts_with_read_receipt")
            continue
        header_columns = _header_columns(
            unit, str(record.get("_table_row_canonical_field") or ""), table_xpath
        )
        if not header_columns:
            subcauses.append("header_does_not_identify_the_same_cdr3_chain")
            continue
        if len(header_columns) != 1:
            subcauses.append("cdr3_header_column_is_ambiguous")
            ambiguous_occurrence = True
            continue
        header_column = next(iter(header_columns))
        for block in blocks:
            if not isinstance(block, Mapping):
                continue
            block_index = block.get("block_index")
            span = block.get("char_span")
            block_locator = block.get("locator")
            xpath = block_locator.get("xpath") if isinstance(block_locator, Mapping) else None
            match = _ROW_XPATH.search(str(xpath or ""))
            if not match or not str(xpath).startswith(table_xpath + "/"):
                continue
            column = int(match.group("column"))
            if column != header_column:
                continue
            if not isinstance(span, list) or len(span) != 2:
                continue
            start, end = span
            if (
                not isinstance(start, int)
                or not isinstance(end, int)
                or start < 0
                or end < start
                or end > len(text)
            ):
                continue
            block_text = text[start:end]
            tokens = list(re.finditer(r"\S+", block_text))
            exact_positions = [token for token in tokens if token.group(0) == sequence]
            if not exact_positions:
                continue
            row = int(match.group("row"))
            candidate = {
                "unit_id": unit_id,
                "block_index": block_index,
                "row": row,
                "tbody": int(match.group("tbody")),
                "column": column,
                "row_xpath": str(xpath).split("/td[", 1)[0],
                "source_block_xpath": str(xpath),
                "table_xpath": table_xpath,
                "asset_id": asset_id,
                "table_id": asset_id + "#" + table_xpath,
                "physical_row_key": asset_id
                + "#"
                + table_xpath
                + "::tbody["
                + str(match.group("tbody"))
                + "]::tr["
                + str(row)
                + "]",
                "unit_char_span": [start, end],
                "source_char_span": list(block_locator.get("source_char_span") or []),
                "token_char_span": [
                    start + exact_positions[0].start(),
                    start + exact_positions[0].end(),
                ],
                "token_count_in_row": len(exact_positions),
                "token_is_first_row_value": bool(tokens and exact_positions[0] is tokens[0]),
                "object_id": expected_object,
                "declared_row_range": list(row_bounds) if row_bounds else None,
                "label_scope_status": scope_status,
            }
            resolved_row = scope.get("resolved_row")
            if resolved_row is not None:
                if not isinstance(resolved_row, Mapping):
                    subcauses.append("table_scope_resolved_row_is_invalid")
                    out_of_scope.append(candidate)
                    continue
                resolved_expected = {
                    "row": row,
                    "column": column,
                    "block_index": block_index,
                    "physical_row_id": candidate["physical_row_key"],
                    "source_unit_id": unit_id,
                }
                if any(
                    resolved_row.get(key) not in (None, "", value)
                    for key, value in resolved_expected.items()
                ):
                    subcauses.append("table_scope_resolved_row_conflicts_with_candidate")
                    out_of_scope.append(candidate)
                    continue
            in_scope = (row_bounds is None or row_bounds[0] <= row <= row_bounds[1]) and (
                block_ids is None or block_index in block_ids
            )
            if not in_scope:
                out_of_scope.append(candidate)
                continue
            if len(exact_positions) != 1:
                candidates.append(candidate)
                ambiguous_occurrence = True
                subcauses.append("sequence_token_repeats_within_row")
                continue
            if not candidate["token_is_first_row_value"]:
                out_of_scope.append(candidate)
                subcauses.append("exact_token_is_not_at_row_value_start")
                continue
            candidates.append(candidate)

    return (
        candidates,
        out_of_scope,
        list(dict.fromkeys(subcauses)),
        scope_causes,
        ambiguous_occurrence,
    )


def inspect_table_row_provenance(
    record: Mapping[str, Any], observed: Mapping[str, Any] | None
) -> list[dict[str, Any]]:
    """Require one physical row across every cited positive claim and literal support."""
    if not isinstance(observed, Mapping):
        return []
    evidence_items = record.get("semantic_evidence")
    evidence_items = evidence_items if isinstance(evidence_items, list) else []
    positive_evidence = [
        (index, item)
        for index, item in enumerate(evidence_items)
        if isinstance(item, Mapping)
        and item.get("evidence_kind") in {"table_positive", "source_row_positive"}
        and item.get("association_status") == "positive"
        and item.get("label") == 1
    ]
    if not positive_evidence:
        return []

    field_candidates = _sequence_fields(record)
    results: list[dict[str, Any]] = []
    if not field_candidates:
        evidence_kinds = list(
            dict.fromkeys(str(item.get("evidence_kind")) for _, item in positive_evidence)
        )
        scope_statuses = {_scope_state(item)[3] for _, item in positive_evidence}
        table_scope_statuses = {
            _scope_state(item)[3]
            for _, item in positive_evidence
            if item.get("evidence_kind") == "table_positive"
        }
        results.append(
            {
                "evidence_kind": evidence_kinds[0] if len(evidence_kinds) == 1 else "multiple",
                "evidence_kinds": evidence_kinds,
                "evidence_indices": [index for index, _ in positive_evidence],
                "status": "unresolved",
                "locator_status": "unresolved",
                "label_scope_status": (
                    next(iter(table_scope_statuses))
                    if len(table_scope_statuses) == 1
                    else "mixed"
                    if table_scope_statuses
                    else next(iter(scope_statuses))
                    if len(scope_statuses) == 1
                    else "mixed"
                ),
                "label_scope_statuses": sorted(scope_statuses),
                "scope_repair_ready": False,
                "subcauses": ["literal_cdr3_field_or_provenance_missing"],
                "scope_subcauses": list(
                    dict.fromkeys(
                        cause for _, item in positive_evidence for cause in _scope_state(item)[-1]
                    )
                ),
                "candidates": [],
            }
        )
        return results

    for field_name, sequence, supports in field_candidates:
        from ..verify.field_aliases import canonical_field_name

        fields = record.get("fields") if isinstance(record.get("fields"), Mapping) else {}
        try:
            canonical = canonical_field_name(field_name, fields, record.get("field_mapping"))
        except (KeyError, TypeError, ValueError):
            canonical = field_name
        local = copy.deepcopy(dict(record))
        local["_table_row_canonical_field"] = canonical

        physical_rows: dict[str, dict[str, Any]] = {}
        out_of_scope: list[dict[str, Any]] = []
        subcauses: list[str] = []
        scope_subcauses: list[str] = []
        scope_statuses: set[str] = set()
        unresolved_pairs: list[dict[str, int]] = []
        ambiguous_occurrence = False

        for evidence_index, evidence in positive_evidence:
            _, _, _, scope_status, _, this_scope_causes = _scope_state(evidence)
            scope_statuses.add(scope_status)
            scope_subcauses.extend(this_scope_causes)
            for support_index, support in enumerate(supports):
                candidates, excluded, causes, _, pair_ambiguous = _candidate_rows(
                    local, evidence, field_name, sequence, support, observed
                )
                out_of_scope.extend(excluded)
                subcauses.extend(causes)
                ambiguous_occurrence = ambiguous_occurrence or pair_ambiguous
                if not candidates:
                    if "no_shared_table_read_receipt" in causes:
                        unresolved_pairs.append(
                            {
                                "evidence_index": evidence_index,
                                "support_index": support_index,
                            }
                        )
                    continue
                for candidate in candidates:
                    candidate = copy.deepcopy(candidate)
                    candidate["evidence_index"] = evidence_index
                    candidate["support_index"] = support_index
                    key = candidate["physical_row_key"]
                    group = physical_rows.setdefault(
                        key,
                        {
                            **{
                                name: value
                                for name, value in candidate.items()
                                if name not in {"evidence_index", "support_index"}
                            },
                            "physical_row_id": key,
                            "receipt_candidates": [],
                            "evidence_indices": set(),
                            "support_indices": set(),
                            "_receipt_candidate_keys": set(),
                        },
                    )
                    group["evidence_indices"].add(evidence_index)
                    group["support_indices"].add(support_index)
                    receipt_candidate_key = (
                        candidate["unit_id"],
                        candidate["block_index"],
                        candidate["source_block_xpath"],
                        tuple(candidate["token_char_span"]),
                        evidence_index,
                    )
                    if receipt_candidate_key not in group["_receipt_candidate_keys"]:
                        group["_receipt_candidate_keys"].add(receipt_candidate_key)
                        group["receipt_candidates"].append(candidate)

        if ambiguous_occurrence:
            status = "ambiguous"
            subcauses.append("ambiguous_sequence_or_chain_locator_within_source")
        elif len(physical_rows) > 1:
            status = "ambiguous"
            subcauses.append("multiple_distinct_physical_rows_across_field_supports_or_evidence")
        elif len(physical_rows) == 1:
            status = "ready_to_attach"
        else:
            status = "unresolved"
            if not subcauses:
                subcauses.append("exact_sequence_token_not_found_in_cited_table")

        ordered_rows = []
        for key in sorted(physical_rows):
            group = physical_rows[key]
            group["receipt_candidates"] = sorted(
                group["receipt_candidates"],
                key=lambda item: (item["unit_id"], item["block_index"], item["source_block_xpath"]),
            )
            group["evidence_indices"] = sorted(group["evidence_indices"])
            group["support_indices"] = sorted(group["support_indices"])
            group.pop("_receipt_candidate_keys", None)
            ordered_rows.append(group)

        row_evidence_indices = {
            index for group in ordered_rows for index in group["evidence_indices"]
        }
        scope_repair_ready = any(
            evidence_index in row_evidence_indices
            and evidence.get("evidence_kind") == "table_positive"
            and _scope_state(evidence)[4]
            for evidence_index, evidence in positive_evidence
        )
        table_scope_statuses = {
            _scope_state(evidence)[3]
            for _, evidence in positive_evidence
            if evidence.get("evidence_kind") == "table_positive"
        }
        scope_status = (
            next(iter(table_scope_statuses))
            if len(table_scope_statuses) == 1
            else "mixed"
            if table_scope_statuses
            else next(iter(scope_statuses))
            if len(scope_statuses) == 1
            else "mixed"
            if scope_statuses
            else "unresolved"
        )
        evidence_kinds = list(
            dict.fromkeys(str(item.get("evidence_kind")) for _, item in positive_evidence)
        )
        results.append(
            {
                "field": field_name,
                "canonical_field": canonical,
                "evidence_kind": evidence_kinds[0] if len(evidence_kinds) == 1 else "multiple",
                "evidence_kinds": evidence_kinds,
                "evidence_indices": [index for index, _ in positive_evidence],
                "support_indices": list(range(len(supports))),
                "status": status,
                "locator_status": status,
                "label_scope_status": scope_status,
                "label_scope_statuses": sorted(scope_statuses),
                "scope_repair_ready": scope_repair_ready,
                "subcauses": list(dict.fromkeys(subcauses)),
                "scope_subcauses": list(dict.fromkeys(scope_subcauses)),
                "candidate_count": len(ordered_rows),
                "candidates": ordered_rows[:8],
                "out_of_scope_candidate_count": len(out_of_scope),
                "out_of_scope_candidates": out_of_scope[:8],
                "unresolved_evidence_support_pairs": unresolved_pairs,
            }
        )
    return results


def _can_infer_missing_table_scope(
    evidence: Mapping[str, Any],
    receipt_candidate: Mapping[str, Any],
    candidate: Mapping[str, Any],
    evidence_index: int,
    observed: Mapping[str, Any],
) -> bool:
    """Allow only an explicit row claim backed by one cited receipt and row."""
    if (
        evidence.get("evidence_kind") != "table_positive"
        or evidence.get("association_status") != "positive"
        or type(evidence.get("label")) is not int
        or evidence.get("label") != 1
        or str(evidence.get("label_attribution") or "").strip().casefold() != "table_row"
    ):
        return False

    unit_id = str(receipt_candidate.get("unit_id") or "")
    expected = {
        "object_id": str(receipt_candidate.get("object_id") or ""),
        "unit_id": unit_id,
        "table_id": str(receipt_candidate.get("table_id") or ""),
        "table_xpath": str(receipt_candidate.get("table_xpath") or ""),
    }
    if (
        not unit_id
        or not expected["object_id"]
        or not expected["table_id"]
        or not expected["table_xpath"]
    ):
        return False

    # Allow additional cited context only when its observed receipt proves it
    # is non-table material. Unknown citations or another table receipt make
    # the source scope ambiguous and are not collapsed into this row.
    source_ids = _ids(evidence.get("source_unit_ids"))
    table_source_ids: set[str] = set()
    for source_id in source_ids:
        unit = observed.get(source_id)
        if not isinstance(unit, Mapping):
            return False
        table_identity = _table_receipt_identity(unit)
        if table_identity is not None:
            table_source_ids.add(source_id)
            if source_id != unit_id or table_identity != expected["table_id"]:
                return False
        elif source_id == unit_id or not _explicit_non_table_receipt(unit):
            return False
    if table_source_ids != {unit_id}:
        return False
    cited_candidates = [
        item
        for item in candidate.get("receipt_candidates", [])
        if isinstance(item, Mapping) and item.get("evidence_index") == evidence_index
    ]
    if len(cited_candidates) != 1 or {
        str(item.get("unit_id") or "") for item in cited_candidates
    } != {unit_id}:
        return False
    if any(
        item.get("physical_row_key") != candidate.get("physical_row_id")
        or item.get("row") != receipt_candidate.get("row")
        or item.get("block_index") != receipt_candidate.get("block_index")
        or item.get("token_count_in_row") != 1
        or item.get("token_is_first_row_value") is not True
        for item in cited_candidates
    ):
        return False

    raw_scope = evidence.get("evidence_scope")
    if raw_scope is None:
        scope: Mapping[str, Any] = {}
    elif isinstance(raw_scope, Mapping):
        scope = raw_scope
    else:
        return False
    kind = str(scope.get("kind") or "").strip().casefold()
    if kind and kind not in {"table", "table_rows"}:
        return False
    for key, value in expected.items():
        if scope.get(key) not in (None, "", value):
            return False

    row = receipt_candidate.get("row")
    block_index = receipt_candidate.get("block_index")
    if (
        not isinstance(row, int)
        or isinstance(row, bool)
        or row < 1
        or not isinstance(block_index, int)
        or isinstance(block_index, bool)
    ):
        return False

    declared_ranges: list[tuple[int, int]] = []
    if "row_range" in scope:
        parsed = _declared_range({"row_range": scope.get("row_range")})
        if parsed is None:
            return False
        declared_ranges.append(parsed)
    if "table_rows" in scope:
        parsed = _declared_range({"table_rows": scope.get("table_rows")})
        if parsed is None:
            return False
        declared_ranges.append(parsed)
    if declared_ranges and (
        any(bounds != declared_ranges[0] for bounds in declared_ranges[1:])
        or not declared_ranges[0][0] <= row <= declared_ranges[0][1]
    ):
        return False

    if "block_indices" in scope:
        block_ids = scope.get("block_indices")
        if (
            not isinstance(block_ids, list)
            or not block_ids
            or any(not isinstance(item, int) or isinstance(item, bool) for item in block_ids)
            or block_index not in block_ids
        ):
            return False

    resolved_row = scope.get("resolved_row")
    if resolved_row is not None:
        if not isinstance(resolved_row, Mapping):
            return False
        resolved_expected = {
            "row": row,
            "column": receipt_candidate.get("column"),
            "block_index": block_index,
            "physical_row_id": candidate.get("physical_row_id"),
            "source_unit_id": unit_id,
        }
        if any(
            resolved_row.get(key) not in (None, value) for key, value in resolved_expected.items()
        ):
            return False
    return True


def _fill_inferred_table_scope(
    evidence: dict[str, Any],
    receipt_candidate: Mapping[str, Any],
    candidate: Mapping[str, Any],
) -> None:
    raw_scope = evidence.get("evidence_scope")
    scope = raw_scope if isinstance(raw_scope, dict) else {}
    evidence["evidence_scope"] = scope
    if scope.get("kind") in (None, ""):
        scope["kind"] = "table_rows"
    for key in ("object_id", "unit_id", "table_id", "table_xpath"):
        if scope.get(key) in (None, ""):
            scope[key] = receipt_candidate[key]
    if _declared_range(scope) is None:
        scope["row_range"] = [receipt_candidate["row"], receipt_candidate["row"]]
    if not scope.get("block_indices"):
        scope["block_indices"] = [receipt_candidate["block_index"]]
    resolved = scope.get("resolved_row")
    resolved = dict(resolved) if isinstance(resolved, Mapping) else {}
    for key, value in {
        "row": receipt_candidate["row"],
        "column": receipt_candidate["column"],
        "block_index": receipt_candidate["block_index"],
        "physical_row_id": candidate["physical_row_id"],
        "source_unit_id": receipt_candidate["unit_id"],
    }.items():
        if resolved.get(key) in (None, ""):
            resolved[key] = value
    scope["resolved_row"] = resolved


def _can_complete_table_scope(scope: Mapping[str, Any]) -> bool:
    row_bounds = _declared_range(scope)
    kind = str(scope.get("kind") or "").casefold()
    compatible_kind = not kind or kind in {"table", "table_rows"}
    block_ids = scope.get("block_indices")
    return (
        compatible_kind
        and row_bounds is not None
        and isinstance(block_ids, list)
        and any(isinstance(x, int) and not isinstance(x, bool) for x in block_ids)
    )


def attach_unique_table_row_provenance(
    record: dict[str, Any],
    observed: Mapping[str, Any],
    *,
    article_root: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Append a locator only when all cited supports/claims identify one physical row."""
    results = inspect_table_row_provenance(record, observed)
    for item in results:
        if item.get("status") != "ready_to_attach":
            continue
        candidate = item["candidates"][0]
        physical_row_id = candidate["physical_row_id"]
        source_locators = []
        source_unit_ids = []
        for receipt_candidate in candidate["receipt_candidates"]:
            unit_id = receipt_candidate["unit_id"]
            unit = observed.get(unit_id)
            locator = unit.get("locator") if isinstance(unit, Mapping) else None
            blocks = locator.get("source_blocks") if isinstance(locator, Mapping) else None
            if not isinstance(blocks, list):
                continue
            source_block = next(
                (
                    block
                    for block in blocks
                    if isinstance(block, Mapping)
                    and block.get("block_index") == receipt_candidate["block_index"]
                ),
                None,
            )
            block_locator = (
                source_block.get("locator") if isinstance(source_block, Mapping) else None
            )
            if not isinstance(block_locator, Mapping):
                continue
            row_locator = copy.deepcopy(dict(block_locator))
            row_locator.update(
                {
                    "row": receipt_candidate["row"],
                    "column": receipt_candidate["column"],
                    "physical_row_id": physical_row_id,
                    "physical_row_key": physical_row_id,
                    "table_id": receipt_candidate["table_id"],
                    "table_xpath": receipt_candidate["table_xpath"],
                    "asset_id": receipt_candidate["asset_id"],
                    "physical_row_xpath": receipt_candidate["row_xpath"],
                    "source_block_xpath": receipt_candidate["source_block_xpath"],
                    "matched_token_char_span": receipt_candidate["token_char_span"],
                    "source_block_index": receipt_candidate["block_index"],
                    "source_unit_id": unit_id,
                }
            )
            source_locators.append(row_locator)
            source_unit_ids.append(unit_id)
        source_locators = [
            locator
            for index, locator in enumerate(source_locators)
            if locator not in source_locators[:index]
        ]
        source_unit_ids = list(dict.fromkeys(source_unit_ids))
        if not source_locators or not source_unit_ids:
            continue

        support = {
            "mechanism": "literal",
            "evidence_precision": "source_region",
            "source_unit_ids": source_unit_ids,
            "source_locators": source_locators,
            "resolution": {
                "method": "globally_unique_exact_sequence_token_in_cited_cdr3_table_rows",
                "field": item["field"],
                "physical_row_id": physical_row_id,
                "row": candidate["row"],
                "asset_id": candidate["asset_id"],
                "table_xpath": candidate["table_xpath"],
                "evidence_indices": candidate["evidence_indices"],
                "support_indices": candidate["support_indices"],
            },
        }

        provenance = record.get("field_provenance")
        value = provenance.get(item["field"]) if isinstance(provenance, dict) else None
        supports = _items(value)
        already = any(
            isinstance(existing, Mapping)
            and any(
                isinstance(existing_locator, Mapping)
                and existing_locator.get("physical_row_id") == physical_row_id
                for existing_locator in existing.get("source_locators", [])
            )
            for existing in supports
        )
        if isinstance(value, dict):
            additional = value.setdefault("additional_provenance", [])
            if not already:
                additional.append(support)
        elif isinstance(value, list):
            if not already:
                value.append(support)
        else:
            continue

        # Preserve the existing declared-scope completion path. For a
        # missing/incomplete scope, infer only physical location metadata when
        # the original claim explicitly says table_row and its unique citation
        # resolves to this one exact native-table row.
        for receipt_candidate in candidate["receipt_candidates"]:
            evidence_index = receipt_candidate["evidence_index"]
            evidence = record["semantic_evidence"][evidence_index]
            if evidence.get("evidence_kind") != "table_positive":
                continue
            scope = evidence.get("evidence_scope")
            if isinstance(scope, dict) and _can_complete_table_scope(scope):
                scope.setdefault("kind", "table_rows")
                scope.setdefault(
                    "object_id", receipt_candidate["object_id"] or receipt_candidate["unit_id"]
                )
                scope.setdefault("unit_id", receipt_candidate["unit_id"])
                scope.setdefault("table_id", receipt_candidate["table_id"])
                scope.setdefault("table_xpath", receipt_candidate["table_xpath"])
                scope.setdefault("row_range", receipt_candidate["declared_row_range"])
                scope.setdefault(
                    "resolved_row",
                    {
                        "row": receipt_candidate["row"],
                        "column": receipt_candidate["column"],
                        "block_index": receipt_candidate["block_index"],
                        "physical_row_id": physical_row_id,
                        "source_unit_id": receipt_candidate["unit_id"],
                    },
                )
            elif _can_infer_missing_table_scope(
                evidence, receipt_candidate, candidate, evidence_index, observed
            ):
                _fill_inferred_table_scope(evidence, receipt_candidate, candidate)
    _attach_unique_spreadsheet_row_provenance(record, observed, article_root=article_root)
    return results


def _attach_unique_spreadsheet_row_provenance(
    record: dict[str, Any],
    observed: Mapping[str, Any],
    *,
    article_root: str | Path | None = None,
) -> None:
    """Attach physical row/column locator when a cited spreadsheet table has a unique CDR3 match."""
    provenance = record.get("field_provenance")
    if not isinstance(provenance, dict):
        return
    for field_name, cdr3_token, supports in _sequence_fields(record):
        cited_units: list[str] = []
        for sup in supports:
            for uid in _support_ids(sup):
                if uid not in cited_units:
                    cited_units.append(uid)
        for unit_id in cited_units:
            unit = observed.get(unit_id)
            if not isinstance(unit, Mapping):
                continue
            rows = unit.get("rows")
            if not isinstance(rows, list) and unit.get("table_payload") and article_root:
                from ..sources.table_payload import hydrate_table_unit

                hydrated = hydrate_table_unit(unit, Path(article_root) / "article_session.json")
                rows = hydrated.get("rows")
            locator = unit.get("locator")
            if not isinstance(rows, list) or not rows or not isinstance(locator, Mapping):
                continue
            sheet = str(locator.get("sheet") or "").strip()
            if not sheet or locator.get("xpath") or locator.get("reading_container_xpath"):
                continue
            matches: list[tuple[int, int]] = []
            for row_idx, row_cells in enumerate(rows, 1):
                if not isinstance(row_cells, list):
                    continue
                for col_idx, cell in enumerate(row_cells, 1):
                    if isinstance(cell, str) and cell.strip() == cdr3_token:
                        matches.append((row_idx, col_idx))
            row_indices = {r for r, _ in matches}
            if len(row_indices) != 1:
                continue
            row_idx, col_idx = matches[0]
            asset_id = str(unit.get("asset_id") or locator.get("asset_id") or unit_id)
            physical_row_id = f"{asset_id}#sheet:{sheet}#row:{row_idx}"
            row_locator = {
                **copy.deepcopy(dict(locator)),
                "row": row_idx,
                "column": col_idx,
                "physical_row_id": physical_row_id,
                "source_unit_id": unit_id,
            }
            support_entry = {
                "mechanism": "literal",
                "evidence_precision": "cell",
                "source_unit_ids": [unit_id],
                "source_locators": [row_locator],
                "resolution": {
                    "method": "globally_unique_exact_sequence_token_in_cited_spreadsheet_rows",
                    "field": field_name,
                    "physical_row_id": physical_row_id,
                    "row": row_idx,
                    "column": col_idx,
                    "sheet": sheet,
                },
            }
            val = provenance.get(field_name)
            existing_supports = _items(val)
            already = any(
                any(
                    isinstance(loc, Mapping) and loc.get("physical_row_id") == physical_row_id
                    for loc in (
                        ex.get("source_locators")
                        or ([ex.get("locator")] if isinstance(ex.get("locator"), Mapping) else [])
                    )
                )
                for ex in existing_supports
            )
            if not already:
                if isinstance(val, dict):
                    val.setdefault("additional_provenance", []).append(support_entry)
                elif isinstance(val, list):
                    val.append(support_entry)

            for ev in record.get("semantic_evidence") or []:
                if not isinstance(ev, dict):
                    continue
                if (
                    ev.get("evidence_kind") != "table_positive"
                    or ev.get("association_status") != "positive"
                    or ev.get("label") != 1
                    or str(ev.get("label_attribution") or "").strip().casefold() == "group_only"
                ):
                    continue
                ev_uids = _ids(ev.get("source_unit_ids")) or set(cited_units)
                if unit_id not in ev_uids:
                    continue
                raw_scope = ev.get("evidence_scope")
                if raw_scope is None or isinstance(raw_scope, dict):
                    scope = raw_scope if isinstance(raw_scope, dict) else {}
                    ev["evidence_scope"] = scope
                    scope.setdefault("kind", "table_rows")
                    scope.setdefault("object_id", str(unit.get("object_id") or sheet))
                    scope.setdefault("sheet", sheet)
                    scope.setdefault("unit_id", unit_id)
                    scope.setdefault("row_range", [row_idx, row_idx])
