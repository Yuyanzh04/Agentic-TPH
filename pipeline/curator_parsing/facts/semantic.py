"""Pure scientific labels from explicitly scoped evidence; no delivery stages."""

from __future__ import annotations
from collections.abc import Mapping
from typing import Any

_NATURES = {"experimental", "prediction", "design"}

_ASSOCIATIONS = {
    "positive",
    "strict_negative",
    "measured_unlabeled",
    "no_association",
    "association_unknown",
}

_PARTIAL_ERRORS = {"semantic_evidence_missing", "evidence_nature_missing"}

_KEY_FIELDS = (
    "alpha_cdr3",
    "beta_cdr3",
    "gamma_cdr3",
    "delta_cdr3",
    "cdr3_alpha",
    "cdr3_beta",
    "cdr3_gamma",
    "cdr3_delta",
    "cdr3_alpha_extended_aa",
    "cdr3_alpha_extended",
    "cdr3a_extended",
    "tcr_1_cdr_3",
    "cdr3_alpha_aa",
    "cdr3_a_aa",
    "cdr3a",
    "cdr3_beta_extended_aa",
    "cdr3_beta_extended",
    "cdr3b_extended",
    "tcr_2_cdr_3",
    "cdr3_beta_aa",
    "cdr3_b_aa",
    "cdr3b",
    "tcr_alpha_v_domain_aa",
    "tcr_beta_v_domain_aa",
    "peptide",
    "mhc",
    "mhc_allele",
)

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

_FIELD_ALIASES = {
    "cdr3_alpha": (
        "cdr3_alpha",
        "cdr3_alpha_extended_aa",
        "cdr3_alpha_extended",
        "cdr3a_extended",
        "tcr_1_cdr_3",
        "alpha_cdr3",
        "tcr_alpha_cdr3",
        "cdr3_alpha_sequence",
        "cdr3_alpha_aa",
        "cdr3_a_aa",
        "cdr3a",
    ),
    "cdr3_beta": (
        "cdr3_beta",
        "cdr3_beta_extended_aa",
        "cdr3_beta_extended",
        "cdr3b_extended",
        "tcr_2_cdr_3",
        "beta_cdr3",
        "tcr_beta_cdr3",
        "cdr3_beta_sequence",
        "cdr3_beta_aa",
        "cdr3_b_aa",
        "cdr3b",
    ),
    "cdr3_gamma": ("cdr3_gamma", "gamma_cdr3", "tcr_gamma_cdr3", "cdr3_gamma_sequence"),
    "cdr3_delta": ("cdr3_delta", "delta_cdr3", "tcr_delta_cdr3", "cdr3_delta_sequence"),
    "peptide": ("peptide", "peptide_seq", "peptide_sequence"),
    "mhc": ("mhc", "mhc_allele"),
}


def _norm(value: Any) -> str:
    return str(value or "").strip().casefold().replace("-", "_").replace(" ", "_")


def _chain_target(fields: Mapping[str, Any]) -> str | None:
    """Resolve an explicitly supplied chain label without using V/J heuristics."""
    for name in _CHAIN_FIELD_NAMES:
        raw = fields.get(name)
        if raw in (None, ""):
            continue
        token = _norm(raw)
        if token in _CHAIN_TARGETS:
            return _CHAIN_TARGETS[token]
    return None


def _raw_field_names(fields: Mapping[str, Any], canonical: str) -> tuple[str, ...]:
    names = list(_FIELD_ALIASES.get(canonical, (canonical,)))
    if canonical in {"cdr3_alpha", "cdr3_beta", "cdr3_gamma", "cdr3_delta"}:
        if _chain_target(fields) == canonical:
            names.append("cdr3_aa")
    return tuple(dict.fromkeys(names))


def _field_present(fields: Mapping[str, Any], canonical: str) -> bool:
    return any(fields.get(name) not in (None, "") for name in _raw_field_names(fields, canonical))


def _coerce_supports(value: Any) -> list[dict[str, Any]]:
    if isinstance(value, dict):
        supports = [value]
        supports.extend(
            item for item in (value.get("additional_provenance") or []) if isinstance(item, dict)
        )
        return supports
    if isinstance(value, list):
        return [item for item in value if isinstance(item, dict)]
    return []


def _target_unit_ids(row: dict[str, Any]) -> set[str]:
    values: set[str] = set()
    for key in ("target_unit_ids", "scope_unit_ids", "target_units"):
        raw = row.get(key) or []
        if isinstance(raw, str):
            values.add(raw)
        else:
            values.update(str(item) for item in raw if item)
    for key in ("unit_id", "scope_unit_id", "target_unit_id", "table_unit_id"):
        if row.get(key):
            values.add(str(row[key]))
    source_row = row.get("source_row") or {}
    for key in ("unit_id", "scope_unit_id", "target_unit_id", "table_unit_id"):
        if source_row.get(key):
            values.add(str(source_row[key]))
    return values


def _unit_value(unit: dict[str, Any], key: str) -> Any:
    if unit.get(key) is not None:
        return unit.get(key)
    locator = unit.get("locator") or {}
    return locator.get(key) if isinstance(locator, dict) else None


def _scope_matches(
    evidence: dict[str, Any],
    row: dict[str, Any],
    units_by_id: dict[str, dict[str, Any]] | None = None,
) -> bool:
    if evidence.get("article_id") not in (None, row.get("article_id")):
        return False
    if evidence.get("record_id") not in (None, row.get("record_id")):
        return False
    if evidence.get("object_id") not in (None, row.get("object_id")):
        return False
    if evidence.get("asset_id") not in (None, row.get("asset_id")):
        return False
    scope = evidence.get("scope") or {}
    if evidence.get("unit_id") and str(evidence["unit_id"]) not in _target_unit_ids(row):
        return False
    if scope.get("object_id") not in (None, row.get("object_id")):
        return False
    if scope.get("asset_id") not in (None, row.get("asset_id")):
        return False
    scope_unit_id = scope.get("unit_id")
    if scope_unit_id and str(scope_unit_id) not in _target_unit_ids(row):
        return False
    if units_by_id is not None and scope_unit_id:
        unit = units_by_id.get(str(scope_unit_id))
        if unit is None:
            return False
        for key in ("article_id", "object_id", "asset_id"):
            unit_value = _unit_value(unit, key)
            if unit_value is not None and str(unit_value) != str(row.get(key) or ""):
                return False
    source_row = row.get("source_row") or {}
    if scope.get("kind") == "table_rows":
        bounds = scope.get("row_range") or []
        return (
            len(bounds) == 2
            and isinstance(source_row.get("row"), int)
            and bounds[0] <= source_row["row"] <= bounds[1]
        )
    if scope.get("row") is not None and scope.get("row") != source_row.get("row"):
        return False
    if "column_range" in scope:
        bounds = scope.get("column_range") or []
        column = source_row.get("column", row.get("source_column"))
        if len(bounds) != 2 or not isinstance(column, int) or not bounds[0] <= column <= bounds[1]:
            return False
    return True


def _source_refs(evidence: dict[str, Any]) -> tuple[list[str], list[dict[str, Any]]]:
    raw_unit_ids = evidence.get("source_unit_ids") or []
    unit_ids = [raw_unit_ids] if isinstance(raw_unit_ids, str) else list(raw_unit_ids)
    if evidence.get("source_unit_id") and evidence["source_unit_id"] not in unit_ids:
        unit_ids.append(evidence["source_unit_id"])
    raw_locators = evidence.get("source_locators") or []
    locators = [raw_locators] if isinstance(raw_locators, dict) else list(raw_locators)
    locator = evidence.get("source_locator") or evidence.get("locator")
    if isinstance(locator, dict) and locator not in locators:
        locators.append(locator)
    nested = evidence.get("evidence")
    if isinstance(nested, list):
        for item in nested:
            if not isinstance(item, dict):
                continue
            unit_id = item.get("source_unit_id") or item.get("unit_id")
            if unit_id:
                unit_ids.append(str(unit_id))
            nested_locator = item.get("source_locator") or item.get("locator")
            if isinstance(nested_locator, dict) and nested_locator not in locators:
                locators.append(nested_locator)
    return list(dict.fromkeys(str(item) for item in unit_ids if item)), [
        item for item in locators if isinstance(item, dict)
    ]


def _valid_refs(
    unit_ids: list[str],
    locators: list[dict[str, Any]],
    evidence_scope: Any,
    units_by_id: dict[str, dict[str, Any]],
) -> bool:
    if not unit_ids or not all(item in units_by_id for item in unit_ids):
        return False
    return bool(locators or evidence_scope)


def _evidence_record(
    *,
    source: str,
    values: dict[str, Any],
    row: dict[str, Any],
    source_unit_ids: list[str] | None = None,
    source_locators: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    unit_ids = source_unit_ids or []
    locators = source_locators or []
    return {
        "source": source,
        "record_id": row.get("record_id"),
        "article_id": row.get("article_id"),
        "evidence_nature": values.get("evidence_nature"),
        "association_status": values.get("association_status"),
        "label": values.get("label"),
        "evidence_kind": values.get("evidence_kind"),
        "label_attribution": values.get("label_attribution"),
        "label_basis": values.get("label_basis"),
        "source_unit_ids": unit_ids,
        "source_locators": locators,
        "evidence_scope": values.get("evidence_scope") or values.get("scope"),
    }


def _explicit_evidence(
    row: dict[str, Any],
    claims: list[dict[str, Any]],
    context: list[dict[str, Any]],
    units: list[dict[str, Any]],
    *,
    units_by_id: dict[str, dict[str, Any]] | None = None,
    context_sources: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    if units_by_id is None:
        units_by_id = {str(item.get("unit_id")): item for item in units if item.get("unit_id")}
    result: list[dict[str, Any]] = []
    for key in ("semantic_evidence",):
        values = row.get(key)
        values = (
            values if isinstance(values, list) else [values] if isinstance(values, dict) else []
        )
        for value in values:
            # Ancillary measured columns do not classify a predicted pairing.
            # The reader assigns this role; the host must not guess it.
            if value.get("evidence_role", "observation") == "context":
                continue
            unit_ids, locators = _source_refs(value)
            if not unit_ids:
                src_ev_ids = ((row.get("source") or {}).get("evidence_ids")) or []
                unit_ids = [str(uid) for uid in src_ev_ids if uid]
            if not locators and unit_ids:
                locators = [
                    dict(units_by_id[uid]["locator"])
                    for uid in unit_ids
                    if uid in units_by_id and isinstance(units_by_id[uid].get("locator"), dict)
                ]
            evidence = _evidence_record(
                source="record",
                values=value,
                row=row,
                source_unit_ids=unit_ids,
                source_locators=locators,
            )
            if _valid_refs(unit_ids, locators, evidence.get("evidence_scope"), units_by_id):
                result.append(evidence)
    direct_values: dict[str, Any] = {}
    for key in ("evidence_nature", "association_status", "label", "evidence_kind", "label_basis"):
        if key in row and row[key] is not None:
            direct_values[key] = row[key]
        elif key in (row.get("fields") or {}) and row["fields"][key] is not None:
            direct_values[key] = row["fields"][key]
    if "evidence_nature" not in direct_values and (
        "association_status" in direct_values or "label" in direct_values
    ):
        raw_kind = _norm(
            row.get("record_kind")
            or row.get("observation_kind")
            or (row.get("fields") or {}).get("record_kind")
            or (row.get("fields") or {}).get("observation_kind")
        )
        if raw_kind in {"experimental_observation", "experimental_structure", "experimental"}:
            direct_values["evidence_nature"] = "experimental"
        elif raw_kind in {"prediction", "computational_prediction"}:
            direct_values["evidence_nature"] = "prediction"
        elif raw_kind in {"design", "computational_design"}:
            direct_values["evidence_nature"] = "design"
    if (
        _norm(direct_values.get("evidence_nature")) == "experimental"
        and not direct_values.get("evidence_kind")
        and (
            _norm(direct_values.get("association_status")) == "positive"
            or direct_values.get("label") in (1, "1", True)
        )
    ):
        direct_values["evidence_kind"] = "record_positive"
    if direct_values:
        refs = []
        for field in (
            "evidence_nature",
            "association_status",
            "label",
            "record_kind",
            "observation_kind",
        ):
            refs.extend(_coerce_supports((row.get("field_provenance") or {}).get(field)))
        unit_ids = sorted(
            {
                str(item)
                for support in refs
                for item in (
                    support.get("source_unit_ids")
                    or ([support.get("source_unit_id")] if support.get("source_unit_id") else [])
                )
            }
        )
        locators = [
            item
            for support in refs
            for item in (
                support.get("source_locators")
                or ([support.get("locator")] if support.get("locator") else [])
            )
            if isinstance(item, dict)
        ]
        evidence = _evidence_record(
            source="record",
            values=direct_values,
            row=row,
            source_unit_ids=unit_ids,
            source_locators=locators,
        )
        if _valid_refs(unit_ids, locators, evidence.get("evidence_scope"), units_by_id):
            result.append(evidence)
    for claim in claims:
        fact = claim.get("fact") or {}
        if _norm(fact.get("field")) not in {"evidence_nature", "association_status", "label"}:
            continue
        if not _scope_matches(claim, row, units_by_id):
            continue
        field = _norm(fact.get("field"))
        values = {field: fact.get("value"), "evidence_scope": claim.get("scope")}
        unit_ids, locators = _source_refs(claim)
        evidence = _evidence_record(
            source="scope_claim",
            values=values,
            row=row,
            source_unit_ids=unit_ids,
            source_locators=locators,
        )
        if _valid_refs(unit_ids, locators, evidence.get("evidence_scope"), units_by_id):
            result.append(evidence)
    if context_sources is None:
        context_sources = [
            item
            for item in context + units
            if isinstance(item.get("semantic_evidence"), (list, dict))
        ]
    for item in context_sources:
        if not _scope_matches(item, row, units_by_id):
            continue
        values = item.get("semantic_evidence")
        values = (
            values if isinstance(values, list) else [values] if isinstance(values, dict) else []
        )
        for value in values:
            # Ancillary measured columns do not classify a predicted pairing.
            # The reader assigns this role; the host must not guess it.
            if value.get("evidence_role", "observation") == "context":
                continue
            unit_ids, locators = _source_refs(value)
            if not unit_ids and item.get("unit_id"):
                unit_ids = [str(item["unit_id"])]
            if not locators and isinstance(item.get("locator"), dict):
                locators = [item["locator"]]
            evidence = _evidence_record(
                source="context",
                values=value,
                row=row,
                source_unit_ids=unit_ids,
                source_locators=locators,
            )
            if _valid_refs(unit_ids, locators, evidence.get("evidence_scope"), units_by_id):
                result.append(evidence)
    return result


def _nature(values: list[dict[str, Any]]) -> tuple[str | None, str | None]:
    explicit = {
        _norm(item.get("evidence_nature"))
        for item in values
        if item.get("evidence_nature") not in (None, "")
    }
    if not explicit:
        return None, None
    if not explicit.issubset(_NATURES):
        return None, "invalid_nature"
    if len(explicit) > 1:
        return None, "conflicting_nature"
    return next(iter(explicit)), None


def _association(
    values: list[dict[str, Any]], evidence_nature: str | None
) -> tuple[str, int | None, Any, str | None]:
    statuses = {
        _norm(item.get("association_status"))
        for item in values
        if item.get("association_status") not in (None, "")
    }
    if not statuses.issubset(_ASSOCIATIONS):
        return "no_association", None, None, "invalid_association_status"
    if len(statuses) > 1:
        return "no_association", None, None, "conflicting_association_status"
    status = next(iter(statuses), None)
    labels = [
        item.get("label") for item in values if "label" in item and item.get("label") is not None
    ]
    raw_label = labels[-1] if labels else None
    numeric: int | None = None
    label_kind: int | None = None
    if raw_label is not None:
        if raw_label in (1, True) or _norm(raw_label) in {"1", "positive", "pos", "yes", "true"}:
            label_kind = 1
        elif raw_label in (0, False) or _norm(raw_label) in {"0", "negative", "neg", "no", "false"}:
            label_kind = 0
        else:
            return "no_association", None, raw_label, "invalid_label"
    if evidence_nature in {"prediction", "design"}:
        if status in {"positive", "strict_negative"}:
            return "no_association", None, raw_label, "association_not_allowed_for_nonexperimental"
        # Prediction/design labels remain raw evidence and never become an
        # experimental association.  An explicit measured-unlabeled status
        # is retained because it carries its own scoped semantic definition.
        return status or "no_association", None, raw_label, None
    if status is None:
        if evidence_nature == "experimental" and label_kind == 1:
            status = "positive"
        else:
            # A zero label is not, by itself, a strict-negative definition.
            status = "no_association"
    if status == "positive" and label_kind == 0:
        return "no_association", None, raw_label, "label_zero_conflicts_with_positive"
    if status == "strict_negative" and label_kind == 1:
        return "no_association", None, raw_label, "label_one_conflicts_with_strict_negative"
    if status == "positive":
        numeric = 1 if label_kind == 1 else None
    elif status == "strict_negative":
        numeric = 0
    return status, numeric, raw_label, None


def _scope_entries(row: dict[str, Any], values: list[dict[str, Any]]) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for item in values:
        result.append(
            {
                "source": item.get("source"),
                "record_id": row.get("record_id"),
                "evidence_nature": item.get("evidence_nature"),
                "association_status": item.get("association_status"),
                "label": item.get("label"),
                "evidence_kind": item.get("evidence_kind"),
                "label_basis": item.get("label_basis"),
                "source_unit_ids": list(item.get("source_unit_ids") or []),
                "source_locators": list(item.get("source_locators") or []),
                "evidence_scope": item.get("evidence_scope"),
            }
        )
    for field, value in (row.get("field_provenance") or {}).items():
        for support in _coerce_supports(value):
            unit_ids, locators = _source_refs(support)
            result.append(
                {
                    "source": "field_provenance",
                    "record_id": row.get("record_id"),
                    "field": field,
                    "mechanism": support.get("mechanism"),
                    "source_unit_ids": unit_ids,
                    "source_locators": locators,
                    "scope_claim_id": support.get("scope_claim_id"),
                }
            )
    return result


def _has_physical_row(locator: dict[str, Any]) -> bool:
    """Return whether a locator names a source row, not just a page/table."""
    if any(locator.get(key) not in (None, "") for key in ("physical_row_id", "row")):
        return True
    for key in ("cell", "source_cell"):
        cell = locator.get(key)
        if isinstance(cell, dict) and cell.get("row") not in (None, ""):
            return True
    return False


def _has_row_key_provenance(row: dict[str, Any]) -> bool:
    """Require a literal key-field provenance with an explicit physical row."""
    fields = row.get("fields") or {}
    provenance = row.get("field_provenance") or {}
    for field in _KEY_FIELDS:
        names = _raw_field_names(fields, field)
        if not any(
            fields.get(name) not in (None, "") or row.get(name) not in (None, "") for name in names
        ):
            continue
        for name in names:
            for support in _coerce_supports(provenance.get(name)):
                if _norm(support.get("mechanism")) != "literal":
                    continue
                unit_ids, locators = _source_refs(support)
                if unit_ids and any(_has_physical_row(locator) for locator in locators):
                    return True
    return False


def _row_literal_spreadsheet_sheets(row: dict[str, Any]) -> set[str]:
    """Return spreadsheet sheet names backed by literal physical-row provenance."""
    fields = row.get("fields") or {}
    provenance = row.get("field_provenance") or {}
    sheets: set[str] = set()
    for field in _KEY_FIELDS:
        names = _raw_field_names(fields, field)
        if not any(
            fields.get(name) not in (None, "") or row.get(name) not in (None, "") for name in names
        ):
            continue
        for name in names:
            for support in _coerce_supports(provenance.get(name)):
                if _norm(support.get("mechanism")) != "literal":
                    continue
                unit_ids, locators = _source_refs(support)
                if not unit_ids:
                    continue
                for locator in locators:
                    sheet = str(locator.get("sheet") or "").strip()
                    if (
                        sheet
                        and _has_physical_row(locator)
                        and not locator.get("xpath")
                        and not locator.get("reading_container_xpath")
                    ):
                        sheets.add(sheet)
    return sheets


def _has_explicit_table_scope(row: dict[str, Any], evidence: dict[str, Any]) -> bool:
    scope = evidence.get("evidence_scope")
    if isinstance(scope, dict) and _norm(scope.get("kind")) in {"table", "table_rows"}:
        object_id = scope.get("object_id")
        row_object_id = row.get("object_id")
        if bool(object_id) and (
            row_object_id in (None, "") or str(object_id) == str(row_object_id)
        ):
            return True

    row_sheets = _row_literal_spreadsheet_sheets(row)
    if not row_sheets:
        return False
    declared_attr = _norm(evidence.get("label_attribution"))
    if declared_attr == "group_only":
        return False
    has_scope_dict = isinstance(scope, dict) and _norm(scope.get("kind")) in {
        "",
        "table",
        "table_rows",
        "sheet",
        "sheet_rows",
    }
    if not has_scope_dict and declared_attr not in {
        "table_row",
        "source_row",
        "per_record",
        "record",
    }:
        return False

    evidence_sheets: set[str] = set()
    if isinstance(scope, dict):
        for key in ("sheet", "object_id"):
            val = str(scope.get(key) or "").strip()
            if val:
                evidence_sheets.add(val)
    for locator in evidence.get("source_locators") or []:
        if isinstance(locator, dict):
            val = str(locator.get("sheet") or "").strip()
            if val:
                evidence_sheets.add(val)
    return bool(evidence_sheets) and evidence_sheets.issubset(row_sheets)


def _label_attribution(
    row: dict[str, Any],
    evidence: list[dict[str, Any]],
    association: str,
    numeric_label: int | None,
) -> str:
    """Map explicit positive evidence to its strongest supported row scope."""
    if not evidence:
        return "association_unknown" if association == "association_unknown" else "no_association"
    if association != "positive" or numeric_label != 1:
        return "group_only"
    kinds = {_norm(item.get("evidence_kind")) for item in evidence}
    if "record_positive" in kinds:
        return "per_record"
    if "source_row_positive" in kinds:
        return "source_row"
    if (
        "table_positive" in kinds
        and any(_has_explicit_table_scope(row, item) for item in evidence)
        and _has_row_key_provenance(row)
    ):
        return "table_row"
    return "group_only"


def _observation_contract(
    row: dict[str, Any],
    *,
    evidence_nature: str | None,
    association: str,
    numeric_label: int | None,
    status: str,
) -> dict[str, str]:
    """Describe the observation kind without promoting unknown rows to positives."""
    fields = row.get("fields") or {}

    def present(*names: str) -> bool:
        return any(
            _field_present(fields, name)
            or any(
                row.get(raw_name) not in (None, "") for raw_name in _raw_field_names(fields, name)
            )
            for name in names
        )

    tcr = present(
        "alpha_cdr3",
        "beta_cdr3",
        "gamma_cdr3",
        "delta_cdr3",
        "cdr3_alpha",
        "cdr3_beta",
        "cdr3_gamma",
        "cdr3_delta",
    )
    peptide = present("peptide")
    mhc = present("mhc", "mhc_allele")
    if tcr and peptide and mhc:
        observation_kind = "tcr_pmhc_observation"
    elif tcr and peptide:
        observation_kind = "tcr_peptide_observation"
    elif peptide and mhc:
        observation_kind = "pmhc_only_observation"
    elif tcr:
        observation_kind = "tcr_only_observation"
    else:
        observation_kind = "needs_review"
    return {
        "record_kind": (
            "experimental_observation"
            if evidence_nature == "experimental" and observation_kind == "tcr_pmhc_observation"
            else "auxiliary_observation"
        ),
        "observation_kind": observation_kind,
    }


def _decision(row: dict[str, Any], group_id: str, evidence: list[dict[str, Any]]) -> dict[str, Any]:
    from ..verify.field_aliases import mapped_record

    row = mapped_record(row)
    evidence_nature, nature_error = _nature(evidence)
    association, numeric_label, raw_label, association_error = _association(
        evidence, evidence_nature
    )
    errors = [item for item in (nature_error, association_error) if item]
    if not evidence:
        errors.append("semantic_evidence_missing")
        association = "association_unknown"
        numeric_label = None
        raw_label = None
    elif evidence_nature is None:
        errors.append("evidence_nature_missing")
    if errors:
        status = "partial" if set(errors).issubset(_PARTIAL_ERRORS) else "rejected"
        # Missing evidence is incomplete; a malformed or contradictory claim
        # remains rejected.  Neither case establishes absence of association.
        association = "association_unknown"
        numeric_label = None
    else:
        status = "labeled"
    attribution = _label_attribution(row, evidence, association, numeric_label)
    result = {
        "schema_version": 1,
        "group_id": group_id,
        "evidence_nature": evidence_nature,
        "association_status": association,
        "label": numeric_label,
        "label_attribution": attribution,
        "evidence_scope": _scope_entries(row, evidence),
        "missing_dimensions": [
            dimension
            for dimension, fields in (
                ("peptide", ("peptide",)),
                ("mhc_allele", ("mhc", "mhc_allele")),
                (
                    "tcr_chain",
                    (
                        "alpha_cdr3",
                        "beta_cdr3",
                        "gamma_cdr3",
                        "delta_cdr3",
                        "cdr3_alpha",
                        "cdr3_beta",
                        "cdr3_gamma",
                        "cdr3_delta",
                    ),
                ),
            )
            if not any(
                _field_present(row.get("fields") or {}, field)
                or any(
                    row.get(raw_name) not in (None, "")
                    for raw_name in _raw_field_names(row.get("fields") or {}, field)
                )
                for field in fields
            )
        ],
        "status": status,
    }
    result.update(
        _observation_contract(
            row,
            evidence_nature=evidence_nature,
            association=association,
            numeric_label=numeric_label,
            status=status,
        )
    )
    evidence_kinds = list(
        dict.fromkeys(
            item.get("evidence_kind")
            for item in evidence
            if item.get("evidence_kind") not in (None, "")
        )
    )
    if evidence_kinds:
        if len(evidence_kinds) == 1:
            result["evidence_kind"] = evidence_kinds[0]
        else:
            # Several source-backed positive claims can support the same row
            # at different scopes. Expose the strongest scope already derived
            # above as the effective kind, while retaining every individual
            # claim in evidence_scope for audit. Unknown kinds, weak scopes,
            # and non-positive/conflicting decisions stay unresolved.
            kind_for_attribution = {
                "per_record": "record_positive",
                "source_row": "source_row_positive",
                "table_row": "table_positive",
            }
            candidate = kind_for_attribution.get(attribution)
            known_positive_kinds = set(kind_for_attribution.values())
            normalized_kinds = {_norm(item) for item in evidence_kinds}
            if (
                status == "labeled"
                and evidence_nature == "experimental"
                and association == "positive"
                and numeric_label == 1
                and candidate in normalized_kinds
                and normalized_kinds.issubset(known_positive_kinds)
            ):
                result["evidence_kind"] = candidate
            else:
                result["evidence_kind"] = evidence_kinds
    values = list(
        dict.fromkeys(
            item.get("label_basis")
            for item in evidence
            if item.get("label_basis") not in (None, "")
        )
    )
    if values:
        result["label_basis"] = values[0] if len(values) == 1 else values
    if raw_label is not None:
        result["raw_label"] = raw_label
    if errors:
        result["rejection_reasons"] = errors
    return result
