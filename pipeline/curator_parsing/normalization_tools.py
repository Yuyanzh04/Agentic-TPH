"""Persist deterministic formatting and source-backed identity receipts."""

from __future__ import annotations

import copy
import json

from .literal_tools import _field_value, field_root


def retained_normalizations(prior, fields, *, field_evidence_ids=None):
    """Keep receipts only while their raw value and saved context remain exact."""
    result = {}
    for path, receipt in prior.get("normalized_fields", {}).items():
        try:
            current = _field_value(fields, path)
        except (KeyError, IndexError, ValueError, TypeError):
            continue
        if current != receipt.get("raw_text"):
            continue
        current_ids = (field_evidence_ids or {}).get(field_root(path))
        saved_ids = receipt.get("raw_field_evidence_ids")
        if saved_ids is not None and current_ids is not None and saved_ids != current_ids:
            continue
        context = receipt.get("record_context")
        if context is not None and context != fields:
            continue
        result[path] = copy.deepcopy(receipt)
    return result


def _scopes_overlap(left, right):
    left_scope = left.get("applies_to") or {}
    right_scope = right.get("applies_to") or {}
    for key in ("record_ids", "field_paths"):
        left_values = set(left_scope.get(key) or [])
        right_values = set(right_scope.get(key) or [])
        if left_values and right_values and left_values.isdisjoint(right_values):
            return False
    left_match = left_scope.get("record_match") or {}
    right_match = right_scope.get("record_match") or {}
    return not any(
        key in right_match and right_match[key] != value for key, value in left_match.items()
    )


def _definition_views(definitions):
    views = []
    for definition in definitions:
        conflicts = [
            other["definition_id"]
            for other in definitions
            if other["definition_id"] != definition["definition_id"]
            and other["kind"] == definition["kind"]
            and other["field_type"] == definition["field_type"]
            and other["source_value"] == definition["source_value"]
            and other["standardized_sequence"] != definition["standardized_sequence"]
            and _scopes_overlap(definition, other)
        ]
        views.append(
            {
                **copy.deepcopy(definition),
                "status": "ambiguous" if conflicts else "usable",
                "conflicts_with": conflicts,
            }
        )
    return views


def _definition_signature(definition):
    return json.dumps(
        {key: value for key, value in definition.items() if key != "definition_id"},
        ensure_ascii=False,
        sort_keys=True,
        default=str,
    )


def _invalidate_reviews(agent, record_id, path, reason):
    """Supersede saved reviews whose scientific claim changed."""
    for review in agent.state["reviews"]:
        affected = any(
            verdict["observation_id"] == record_id and verdict["field"] == field_root(path)
            for verdict in review["fields"]
        )
        if review.get("superseded") or not affected:
            continue
        invalid = set(review.get("superseded_record_ids", [])) | {record_id}
        review["superseded_record_ids"] = sorted(invalid)
        review["superseded"] = set(review["record_ids"]) <= invalid
        review["superseded_reason"] = reason


def _refresh_identity_receipts(agent):
    """Re-evaluate saved identity receipts after the definition table changes."""
    from .normalization import source_identity_receipt

    by_normalization_id = {
        item.get("normalization_id"): item
        for item in agent.state["normalizations"]
        if item.get("normalization_id")
    }
    for record_id, record in agent.state["records"].items():
        for path, receipt in list(record.get("normalized_fields", {}).items()):
            if receipt.get("normalization_class") != "source_supported_identity":
                continue
            refreshed = source_identity_receipt(
                receipt["raw_text"],
                receipt["field_type"],
                record_id=record_id,
                field_path=path,
                fields=record["fields"],
                definitions=agent.state["normalization_definitions"],
                definition_id=receipt["requested_definition_id"],
            )
            refreshed.update(
                normalization_id=receipt["normalization_id"],
                normalization_input=copy.deepcopy(receipt["normalization_input"]),
                raw_field_evidence_ids=copy.deepcopy(receipt["raw_field_evidence_ids"]),
                interpretation_evidence_ids=copy.deepcopy(refreshed["source_evidence_ids"]),
                record_context=copy.deepcopy(record["fields"]),
                scientific_applicability_requires_review=True,
                record_id=record_id,
                field_path=path,
            )
            if refreshed == receipt:
                continue
            record["normalized_fields"][path] = copy.deepcopy(refreshed)
            saved = by_normalization_id.get(receipt["normalization_id"])
            if saved is not None:
                saved.clear()
                saved.update(copy.deepcopy(refreshed))
            _invalidate_reviews(
                agent,
                record_id,
                path,
                "The article normalization table changed the reviewed scientific claim",
            )


def _register_definitions(agent, definitions):
    from .normalization import validate_source_definition

    existing = agent.state["normalization_definitions"]
    existing_count = len(existing)
    prepared = [
        validate_source_definition(
            definition,
            article_id=agent.request.scope.article_id,
            observed=agent.state["observed"],
            records=agent.state["records"],
            mhc_reference_resolutions={
                item["reference_resolution_id"]: item
                for item in agent.state["mhc_reference_resolutions"]
            },
        )
        for definition in definitions
    ]
    signatures = {_definition_signature(definition): definition for definition in existing}
    registered = []
    for definition in prepared:
        previous = signatures.get(_definition_signature(definition))
        if previous is not None:
            registered.append(previous)
            continue
        definition["definition_id"] = (
            agent.request.scope.article_id + "::normalization-definition::" + str(len(existing) + 1)
        )
        existing.append(definition)
        signatures[_definition_signature(definition)] = definition
        registered.append(definition)
    _refresh_identity_receipts(agent)
    if len(existing) > existing_count:
        agent._mark_semantic_progress()
    agent.save()
    views = {item["definition_id"]: item for item in _definition_views(existing)}
    return {
        "definitions": [views[item["definition_id"]] for item in registered],
        "article_id": agent.request.scope.article_id,
        "raw_values_overwritten": False,
        "model_calls": 0,
    }


def _resolve_mhc_reference(agent, allele):
    from .mhc_reference import resolve_versioned_mhc_chain

    resolved = resolve_versioned_mhc_chain(allele)
    if resolved["status"] != "resolved":
        return {**resolved, "model_calls": 0}
    existing = next(
        (
            item
            for item in agent.state["mhc_reference_resolutions"]
            if item["requested_allele"] == resolved["requested_allele"]
            and item["version"] == resolved["version"]
            and item["standardized_sequence"] == resolved["standardized_sequence"]
        ),
        None,
    )
    if existing is None:
        resolution_id = (
            agent.request.scope.article_id
            + "::mhc-reference::"
            + str(len(agent.state["mhc_reference_resolutions"]) + 1)
        )
        source = {
            "kind": "versioned_chain_reference",
            "sequence_kind": resolved["sequence_kind"],
            "reference_name": resolved["reference_name"],
            "accession": resolved["accession"],
            "version": resolved["version"],
            "chain": resolved["chain"],
            "reference_resolution_id": resolution_id,
            "allele": resolved["resolved_allele"],
            "resolution_method": resolved["resolution_method"],
            "reference_file": resolved["reference_file"],
            "reference_records": resolved["reference_records"],
            **{
                key: copy.deepcopy(resolved[key])
                for key in (
                    "reference_release",
                    "release_pinned",
                    "retrieved_at",
                    "source_url",
                    "source_project",
                    "species",
                    "mhc_class",
                    "locus",
                    "naming_system",
                    "reference_manifest",
                    "reference_record_details",
                )
                if key in resolved
            },
        }
        existing = {
            **resolved,
            "reference_resolution_id": resolution_id,
            "mhc_sequence_source": source,
        }
        agent.state["mhc_reference_resolutions"].append(copy.deepcopy(existing))
        agent._mark_semantic_progress()
        agent.save()
    return {**copy.deepcopy(existing), "model_calls": 0}


def _formatting_receipt(agent, item, record, path, raw, source):
    from .normalization import normalize_literal

    request = {
        "raw_text": raw,
        "field_type": item["field_type"],
        "styled_spans": copy.deepcopy(item.get("styled_spans", source.get("styled_spans", []))),
        "annotations": copy.deepcopy(item.get("annotations", [])),
        "rules": list(item.get("rules", [])),
    }
    receipt = normalize_literal(**request)
    allowed_evidence = record["source"]["field_evidence_ids"][field_root(path)] if record else []
    source_ids = list(item.get("source_evidence_ids", allowed_evidence))
    if record and set(source_ids) - set(allowed_evidence):
        raise ValueError("formatting context must belong to this field's declared source evidence")
    scientific_annotation = any(
        isinstance(annotation, dict)
        and annotation.get("confirmed") is True
        and annotation.get("type") in {"layout_whitespace", "style_meaning"}
        for annotation in request["annotations"]
    ) and bool(receipt["changes"] or receipt["position_annotations"])
    receipt.update(
        normalization_input=request,
        source_region=copy.deepcopy(source.get("source_region")),
        source_evidence_ids=source_ids,
        raw_field_evidence_ids=copy.deepcopy(allowed_evidence),
        scientific_applicability_requires_review=scientific_annotation,
        normalization_class="formatting",
    )
    return receipt


def _identity_receipt(agent, item, record, path, raw):
    from .normalization import source_identity_receipt

    if not record or not path:
        raise ValueError("source identity normalization needs record_id and field_path")
    if item.get("rules") or item.get("annotations") or item.get("styled_spans"):
        raise ValueError("source identity normalization cannot be mixed with formatting rules")
    receipt = source_identity_receipt(
        raw,
        item["field_type"],
        record_id=record["observation_id"],
        field_path=path,
        fields=record["fields"],
        definitions=agent.state["normalization_definitions"],
        definition_id=item["definition_id"],
    )
    receipt.update(
        normalization_input={
            "field_type": item["field_type"],
            "definition_id": item["definition_id"],
        },
        raw_field_evidence_ids=copy.deepcopy(
            record["source"]["field_evidence_ids"][field_root(path)]
        ),
        interpretation_evidence_ids=copy.deepcopy(receipt["source_evidence_ids"]),
        record_context=copy.deepcopy(record["fields"]),
        scientific_applicability_requires_review=True,
    )
    return receipt


def _save_receipts(agent, receipts):
    saved_results = agent.state["normalizations"]
    progress = False
    semantic_fields = (
        "normalization_class",
        "record_id",
        "field_path",
        "raw_text",
        "normalized_value",
        "changes",
        "source_evidence_ids",
        "normalization_input",
        "source_identity_evidence",
        "scientific_applicability_requires_review",
    )

    def signature(receipt):
        return json.dumps(
            {key: receipt.get(key) for key in semantic_fields},
            sort_keys=True,
            separators=(",", ":"),
            default=str,
        )

    saved_signatures = {signature(previous) for previous in saved_results}
    for receipt in receipts:
        receipt_signature = signature(receipt)
        if receipt_signature not in saved_signatures:
            saved_signatures.add(receipt_signature)
            progress = True
        receipt["normalization_id"] = (
            agent.request.scope.article_id
            + "::normalization::"
            + str(len(agent.state["normalizations"]) + 1)
        )
        agent.state["normalizations"].append(copy.deepcopy(receipt))
        if not receipt["record_id"]:
            continue
        record = agent.state["records"][receipt["record_id"]]
        path = receipt["field_path"]
        previous = record.get("normalized_fields", {}).get(path, {})
        record.setdefault("normalized_fields", {})[path] = copy.deepcopy(receipt)
        if previous.get("normalization_input") == receipt["normalization_input"]:
            continue
        _invalidate_reviews(
            agent,
            receipt["record_id"],
            path,
            "A new normalization receipt changed the reviewed scientific claim",
        )
    if progress:
        agent._mark_semantic_progress()


def handle(agent, name, args):
    from .normalization import compare_literals, list_rules, source_identity_types

    if name == "normalization_rules":
        formatting_rules = list_rules()
        return {
            "rules": formatting_rules,
            "formatting_rules": formatting_rules,
            "source_identity_types": source_identity_types(),
            "source_definitions": _definition_views(agent.state["normalization_definitions"]),
            "article_id": agent.request.scope.article_id,
            "documentation": "docs/curator/normalization.md",
        }
    if name == "register_normalization_definitions":
        return _register_definitions(agent, args["definitions"])
    if name == "resolve_mhc_reference":
        return _resolve_mhc_reference(agent, args["allele"])
    if name == "compare_values":
        return {
            "comparisons": [
                compare_literals(item["left"], item["right"], rules=item.get("rules", []))
                for item in args["items"]
            ],
            "scientific_assignment_checked": False,
            "source_identity_definitions_used": False,
        }

    prepared = []
    for item in args["items"]:
        record_id = item.get("record_id")
        path = item.get("field_path")
        record = None
        source = {}
        if record_id:
            record = agent.state["records"][record_id]
            if not path:
                raise ValueError("record normalization needs field_path")
            raw = _field_value(record["fields"], path)
            source = record.get("literal_fields", {}).get(
                path, record.get("native_literal_fields", {}).get(path, {})
            )
            if "raw_text" in item and item["raw_text"] != raw:
                raise ValueError("normalization input differs from immutable saved raw value")
        else:
            raw = item["raw_text"]
        if item.get("definition_id"):
            receipt = _identity_receipt(agent, item, record, path, raw)
        else:
            receipt = _formatting_receipt(agent, item, record, path, raw, source)
        receipt.update(record_id=record_id, field_path=path)
        if set(receipt["source_evidence_ids"]) - agent.state["observed"].keys():
            raise ValueError("normalization context must cite observed source evidence")
        prepared.append(receipt)

    _save_receipts(agent, prepared)
    agent.save()
    return {
        "results": prepared,
        "raw_values_overwritten": False,
        "model_calls": 0,
        "saved_field_count": sum(bool(row["record_id"]) for row in prepared),
        "standalone_count": sum(not row["record_id"] for row in prepared),
    }
