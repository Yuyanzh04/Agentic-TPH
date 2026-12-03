"""Agent-authored field and evidence declarations; host validates structure only."""

from __future__ import annotations

import copy
from collections.abc import Mapping

from .tool_feedback import ToolInputError
from .verify.field_aliases import canonical_field_name, mapped_record


def _read_receipts(ids, observed):
    """Resolve original source IDs to existing direct read receipts only.

    This translates provenance identifiers, never scientific claims or coverage.
    Unknown or unread IDs remain invalid under the existing validator.
    """
    if not isinstance(ids, list):
        return ids
    result = []
    for uid in ids:
        matches = (
            [uid]
            if uid in observed
            else [
                key
                for key, unit in observed.items()
                if unit.get("parent_unit_id") == uid and unit.get("unit_type") != "analysis_output"
            ]
        )
        result.extend(matches or [uid])
    return list(dict.fromkeys(result))


def _adapt_missing_raw_field_keys(record, mapping):
    # Bind a missing source header only to its explicitly named existing field.
    # This is structural repair only: no source values are copied or changed.
    fields = record.get("fields", {})
    if not isinstance(fields, Mapping):
        return mapping

    candidates = {}
    for raw, item in mapping.items():
        if raw in fields or not isinstance(item, Mapping):
            continue
        target = item.get("canonical")
        if isinstance(target, str) and target in fields:
            candidates.setdefault(target, []).append(raw)

    adapted = copy.deepcopy(dict(mapping))
    for target, raw_names in candidates.items():
        if len(raw_names) != 1:
            raw = raw_names[0]
            raise ToolInputError(
                "field_mapping." + str(raw),
                mapping[raw],
                "More than one absent source label explicitly targets the existing field "
                + repr(target)
                + ". Keep one source label or map each label to a distinct existing field.",
                record_id=record.get("observation_id"),
                example={
                    "available_raw_fields": list(fields),
                    "candidate_target": target,
                    "conflicting_mapping_keys": raw_names,
                },
            )

        raw = raw_names[0]
        normalized_target = canonical_field_name(target, fields)
        competing_mappings = []
        for other_raw, other in mapping.items():
            if other_raw == raw or not isinstance(other, Mapping):
                continue
            other_target = other.get("canonical")
            if (
                isinstance(other_target, str)
                and canonical_field_name(other_target, fields) == normalized_target
            ):
                competing_mappings.append(other_raw)
        if competing_mappings:
            raise ToolInputError(
                "field_mapping." + str(raw),
                mapping[raw],
                "The declared target "
                + repr(target)
                + " is already targeted by another field mapping; the source label cannot be bound uniquely.",
                record_id=record.get("observation_id"),
                example={
                    "available_raw_fields": list(fields),
                    "candidate_target": target,
                    "other_mapping_keys": competing_mappings,
                },
            )

        conflicting_fields = [
            existing
            for existing, value in fields.items()
            if existing != target
            and canonical_field_name(existing, fields) == normalized_target
            and value != fields[target]
        ]
        if conflicting_fields:
            raise ToolInputError(
                "field_mapping." + str(raw),
                mapping[raw],
                "The declared target "
                + repr(target)
                + " conflicts with other existing fields that resolve to the same canonical field: "
                + ", ".join(map(str, conflicting_fields))
                + ".",
                record_id=record.get("observation_id"),
                example={
                    "available_raw_fields": list(fields),
                    "candidate_target": target,
                    "conflicting_fields": conflicting_fields,
                },
            )

        declaration = copy.deepcopy(dict(mapping[raw]))
        declaration["original_raw_label"] = raw
        declaration["mapping_adaptation"] = {
            "kind": "explicit_canonical_bound_to_existing_field",
            "original_raw_label": raw,
            "bound_field": target,
        }
        adapted.pop(raw, None)
        adapted[target] = declaration

    # Do not infer an exact target from aliases or field values.
    for raw, item in mapping.items():
        if raw in fields or not isinstance(item, Mapping):
            continue
        target = item.get("canonical")
        if not isinstance(target, str) or target not in fields:
            raise ToolInputError(
                "field_mapping." + str(raw),
                item,
                "The source label is absent from fields and no exact existing field matches its declared canonical target. "
                "Use a raw field key present in fields, or provide source-backed data under the intended field key.",
                record_id=record.get("observation_id"),
                example={"available_raw_fields": list(fields), "declared_canonical": target},
            )
    return adapted


def attach_contract(record, supplied, prior, observed, *, article_root=None):
    """Preserve declarations across revisions without inferring scientific labels.

    Source-backed rows can be delivered before scientific classification.
    Shared table/group evidence can be attached later in one batch.
    """
    # Adding context must not erase the original observation classification.
    # Replacement is explicit so an agent can correct a prior interpretation.
    if "field_mapping" in supplied or "field_mapping" in prior:
        mapping = supplied.get("field_mapping", {})
        if not isinstance(mapping, Mapping):
            raise ToolInputError(
                "field_mapping",
                mapping,
                "Supply an object mapping existing raw field names to canonical/reason/evidence_ids declarations.",
                record_id=record.get("observation_id"),
            )
        record["field_mapping"] = copy.deepcopy({**prior.get("field_mapping", {}), **mapping})
        for item in record["field_mapping"].values():
            if isinstance(item, dict) and "evidence_ids" in item:
                item["evidence_ids"] = _read_receipts(item["evidence_ids"], observed)
    mode = supplied.get("semantic_evidence_mode", "append")
    if mode not in {"append", "replace"}:
        raise ToolInputError(
            "semantic_evidence_mode",
            mode,
            "Use append or replace.",
            record_id=record.get("observation_id"),
        )
    if "semantic_evidence" in supplied:
        incoming = supplied["semantic_evidence"]
        if not isinstance(incoming, list) or not incoming:
            raise ToolInputError(
                "semantic_evidence",
                incoming,
                "Supply a nonempty array of source-based declarations, or omit this field until available.",
                record_id=record.get("observation_id"),
            )
        evidence = copy.deepcopy(prior.get("semantic_evidence", [])) if mode == "append" else []
        for item in incoming:
            if not isinstance(item, Mapping):
                raise ToolInputError(
                    "semantic_evidence[]",
                    item,
                    "Each declaration must be an object containing source references and your reason.",
                    record_id=record.get("observation_id"),
                )
            item = copy.deepcopy(dict(item))
            # Missing scientific classifications remain explicitly unknown.
            # Locators come from actual read receipts, not model recollection.
            item.setdefault("evidence_nature", None)
            item.setdefault("association_status", "association_unknown")
            item.setdefault("label", None)
            refs = _read_receipts(
                item.get("source_unit_ids", record.get("source", {}).get("evidence_ids", [])),
                observed,
            )
            item["source_unit_ids"] = refs
            if "source_locators" not in item and isinstance(refs, list):
                item["source_locators"] = [
                    copy.deepcopy(observed[uid]["locator"])
                    for uid in refs
                    if uid in observed and observed[uid].get("locator")
                ]
            if item not in evidence:
                evidence.append(item)
        record["semantic_evidence"] = evidence
    elif "semantic_evidence" in prior:
        record["semantic_evidence"] = copy.deepcopy(prior["semantic_evidence"])
    # Existing citations can be mechanically localized from saved row blocks.
    # This never replaces evidence declarations or changes raw fields/labels.
    from .facts.table_row_provenance import attach_unique_table_row_provenance

    attach_unique_table_row_provenance(record, observed, article_root=article_root)
    return validate_contract(record, observed=observed, require_semantic=False)


def validate_contract(record, *, observed, require_semantic=False):
    """Validate an agent-authored contract without deciding scientific truth.

    Missing declarations do not block collection or delivery. Downstream
    strict selection still requires scientific support. Supplied declarations
    retain source references and a reason; unknown nature and label stay null.
    """
    mapping = record.get("field_mapping", {})
    if not isinstance(mapping, Mapping):
        raise ToolInputError(
            "field_mapping",
            mapping,
            "Supply an object mapping existing raw field names to canonical/reason/evidence_ids declarations.",
            record_id=record.get("observation_id"),
        )
    mapping = _adapt_missing_raw_field_keys(record, mapping)
    record["field_mapping"] = mapping
    for raw, item in mapping.items():
        if raw not in record["fields"] or not isinstance(item, Mapping):
            raise ToolInputError(
                "field_mapping." + str(raw),
                item,
                "Map an existing raw field to an object containing canonical, reason and evidence_ids.",
                record_id=record.get("observation_id"),
                example={"available_raw_fields": list(record["fields"])},
            )
        target = item.get("canonical")
        if not isinstance(target, str) or not target.strip():
            raise ToolInputError(
                "field_mapping." + str(raw) + ".canonical",
                target,
                "Supply a nonempty target field name.",
                record_id=record.get("observation_id"),
            )
        # Default aliases are unambiguous format conventions, not scientific inference.
        item["canonical"] = canonical_field_name(target)
        if not str(item.get("reason") or "").strip():
            raise ToolInputError(
                "field_mapping." + str(raw) + ".reason",
                item.get("reason"),
                "Explain the source-based meaning of this field mapping.",
                record_id=record.get("observation_id"),
            )
        _observed_refs(
            item.get("evidence_ids"),
            observed,
            record.get("observation_id"),
            "field_mapping." + str(raw) + ".evidence_ids",
        )
    mapped_record(record)
    evidence_present = "semantic_evidence" in record
    evidence = record.get("semantic_evidence", [])
    if not isinstance(evidence, list):
        raise ToolInputError(
            "semantic_evidence",
            evidence,
            "Supply an array of source-based declarations.",
            record_id=record.get("observation_id"),
        )
    if require_semantic and not evidence:
        raise ValueError(
            "semantic_evidence requires at least one agent declaration with source IDs, locators and reason"
        )
    if evidence_present and not evidence and not require_semantic:
        raise ToolInputError(
            "semantic_evidence",
            evidence,
            "Omit unknown declarations or supply a nonempty array with a source-based reason.",
            record_id=record.get("observation_id"),
        )
    for item in evidence:
        if not isinstance(item, dict):
            raise ToolInputError(
                "semantic_evidence[]",
                item,
                "Each declaration must be an object containing source references and your reason.",
                record_id=record.get("observation_id"),
            )
        if item.get("evidence_role", "observation") not in {"observation", "context"}:
            raise ToolInputError(
                "semantic_evidence.evidence_role",
                item.get("evidence_role"),
                "Use observation or context.",
                record_id=record.get("observation_id"),
            )
        scope = item.get("evidence_scope") or {}
        if isinstance(scope, Mapping) and "record_ids" in scope:
            scoped_ids = scope["record_ids"]
            if not isinstance(scoped_ids, list) or record.get("observation_id") not in scoped_ids:
                raise ValueError(
                    "semantic evidence record_ids scope excludes "
                    + str(record.get("observation_id"))
                    + "; select only the declared records for this evidence"
                )
        required = {
            "evidence_nature",
            "association_status",
            "label",
            "source_unit_ids",
            "source_locators",
            "reason",
        }
        if required - item.keys():
            raise ToolInputError(
                "semantic_evidence",
                item,
                "Missing fields: " + ", ".join(sorted(required - item.keys())),
                record_id=record.get("observation_id"),
                example={
                    "required_fields": sorted(required),
                    "inherited_when_omitted": ["source_unit_ids", "source_locators"],
                },
            )
        if item["evidence_nature"] not in {
            "experimental",
            "prediction",
            "design",
            None,
        }:
            raise ToolInputError(
                "semantic_evidence.evidence_nature",
                item["evidence_nature"],
                "Use experimental, prediction, design, or null with a source-based reason.",
                record_id=record.get("observation_id"),
            )
        if item["association_status"] not in {
            "positive",
            "strict_negative",
            "measured_unlabeled",
            "no_association",
            "association_unknown",
        }:
            raise ToolInputError(
                "semantic_evidence.association_status",
                item["association_status"],
                "Use positive, strict_negative, measured_unlabeled, no_association, or association_unknown.",
                record_id=record.get("observation_id"),
            )
        if item["label"] not in (None, 0, 1):
            raise ToolInputError(
                "semantic_evidence.label",
                item["label"],
                "Use null, 0 or 1 based only on source evidence.",
                record_id=record.get("observation_id"),
            )
        _observed_refs(
            item["source_unit_ids"],
            observed,
            record.get("observation_id"),
            "semantic_evidence.source_unit_ids",
        )
        if not item["source_locators"] or not all(
            isinstance(x, dict) and _meaningful_locator(x) for x in item["source_locators"]
        ):
            raise ToolInputError(
                "semantic_evidence.source_locators",
                item["source_locators"],
                "Use source location objects (page, block_index, sheet/row/column, or bbox). Omit source_locators to inherit existing read receipts.",
                record_id=record.get("observation_id"),
                example={"source_locators": [{"block_index": 1}]},
            )
        if not str(item["reason"] or "").strip():
            raise ToolInputError(
                "semantic_evidence.reason",
                item.get("reason"),
                "Provide your source-based interpretation; explain why classification is unknown when applicable.",
                record_id=record.get("observation_id"),
            )
    return record


def _meaningful_locator(locator):
    """Require a location-bearing object without checking literal contents."""
    if not isinstance(locator, Mapping):
        return False
    meaningful_keys = {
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
        "table",
        "panel",
        "figure",
        "source_path",
        "locator",
        "block_index",
    }
    return any(key in locator and locator[key] not in (None, "", [], {}) for key in meaningful_keys)


def _observed_refs(ids, observed, record_id=None, field="source_unit_ids"):
    if not isinstance(ids, list) or not ids or any(uid not in observed for uid in ids):
        raise ToolInputError(
            field,
            ids,
            "Supply a nonempty array of saved observation IDs; reuse existing read receipts or inspect_state to retrieve them.",
            record_id=record_id,
        )
    unavailable = [
        uid
        for uid in ids
        if observed[uid].get("unit_type") == "analysis_output"
        and observed[uid].get("extraction_ready") is False
    ]
    if unavailable:
        raise ValueError(
            "Declaration cites a script result that is not source-ready: "
            + ", ".join(unavailable)
            + "; provide analysis_result.source_provenance or use native evidence"
        )
