"""Deterministic filtering and application of whole-record source support."""

from __future__ import annotations

import copy
import json
from collections.abc import Mapping
from typing import Any

from .verify.scientific import sequence_structure


def strict_requirements() -> dict[str, Any]:
    """Return the compact scientific contract needed before strict delivery.

    The old response embedded the complete gate source code. That was expensive
    context with no actionable information for the reading agent. Keep this
    response to the contract the agent can act on; the executable gate remains
    the authority at delivery.
    """
    from .tools import RECORD_CONTRACT_PROPERTIES
    from .verify.field_aliases import _SOURCE_FIELD_ALIASES

    return {
        "record_contract": {
            "canonical_fields": {
                name: {"default_source_names": list(aliases)}
                for name, aliases in _SOURCE_FIELD_ALIASES.items()
            },
            "customization": (
                "If a source uses another header, preserve that raw key and use "
                "set_record_contract.field_mapping to declare raw->canonical with "
                "source evidence and a reason. The host never guesses a mapping or "
                "changes raw values."
            ),
            "schema": RECORD_CONTRACT_PROPERTIES,
        },
        "positive_evidence_kinds": {
            "record_positive": "The cited source evidence labels this record/observation positive.",
            "source_row_positive": "An approved public database row explicitly states the positive relationship.",
            "table_positive": "A cited table or positive split is explicitly declared positive; evidence_scope must cover the row/record.",
        },
        "label_attribution": {
            "record_positive": ["per_record", "record"],
            "source_row_positive": ["per_record", "source_row"],
            "table_positive": ["per_record", "table_row"],
            "rule": "Do not use group_only for a Trainer positive; it is not record-level attribution.",
        },
        "semantic_evidence": {
            "required_for_a_claim": [
                "evidence_nature",
                "association_status",
                "label",
                "source_unit_ids",
                "source_locators",
                "reason",
            ],
            "allowed_nature": ["experimental", "prediction", "design", None],
            "allowed_association": [
                "positive",
                "strict_negative",
                "measured_unlabeled",
                "no_association",
                "association_unknown",
            ],
        },
        "purpose": "Strict selection creates a separate view; retain all original extracted records.",
        "label_policy": "Follow the authoritative label contract included in the system prompt; this response specifies record schema and evidence attribution only.",
        "requirements": [
            "Keep full exact-CDR3; only outer whitespace and case may be normalized.",
            "Record TCR, peptide, MHC, physical provenance and explicit pairing evidence separately.",
            "Experimental positivity requires located record/table/source-row evidence; never infer labels.",
            "Keep alpha, beta, paired, engineered, strict_negative and incomplete observations distinct.",
            "Nonhuman haplotypes are collectable but not strict allele/chain-pair resolution.",
            "Engineered non-CDR3 mutations need full variable-domain evidence for strict engineered admission.",
            "Whole-record source support and strict admission are separate checks; prose metadata need not appear verbatim.",
        ],
    }


_REASON_GUIDANCE = {
    "required_field_missing": "A canonical CDR3 or peptide field is missing; inspect the saved raw fields and declare a source mapping when the source names it differently.",
    "peptide_missing": "The canonical peptide field is missing; map a source epitope/peptide field only when the source identifies it as the peptide.",
    "peptide_not_sequence": "The peptide field is source text rather than an explicit amino-acid sequence; retain it for auxiliary/recommendation use and do not infer a sequence.",
    "mhc_raw_missing": "The canonical MHC field is missing; map the source allele/chain field only when the source identifies its MHC meaning.",
    "mhc_not_strict": "The MHC value is present but is not resolved to an allele or MHC-II chain pair required by the strict profile.",
    "required_provenance_missing": "A present key field is not tied to a physical source locator; preserve the value and attach the actual read receipt/provenance.",
    "positive_without_evidence_kind": "The record is positive but its source scope is not declared as record_positive, source_row_positive, or table_positive.",
    "label_attribution_missing": "The positive label is not attributed at record/source-row/table-row scope; group_only cannot enter the Trainer strict view.",
    "evidence_nature_unknown": "Declare whether the cited relationship is experimental, prediction, or design; unknown evidence cannot become a positive.",
    "association_unknown": "The source evidence does not declare a relationship status; keep it unknown unless the source explicitly supports positive/negative/measured_unlabeled.",
    "label_not_positive": "The association is positive but label is not 1; do not repair this from context or convention.",
    "prediction_or_design_candidate": "Prediction/design evidence is retained but cannot enter the experimental positive view.",
    "not_an_experimental_observation": "The extracted scope is not a complete experimental TCR-pMHC observation; keep it as an auxiliary record.",
    "association_semantic_conflict": "The source declarations conflict; preserve both and resolve the concrete scope before strict admission.",
    "measured_unlabeled": "Follow the authoritative label contract in the system prompt before changing this source measurement’s association status; preserve its value and evidence scope.",
    "chain_incomplete": "Only one chain is available; retain the alpha/beta observation but it is not a paired Trainer record.",
}


def _nonempty(value: Any) -> bool:
    return value is not None and (not isinstance(value, str) or bool(value.strip()))


def _semanticized(record: Mapping[str, Any], observed: Mapping[str, Any] | None) -> dict[str, Any]:
    """Build the same semantic view used by delivery when observed units exist."""
    checking = copy.deepcopy(dict(record))
    checking["delivery_policy"] = "direct_v1"
    if observed is None:
        return checking
    from .facts.semantic import _decision, _explicit_evidence

    units = list(observed.values())
    units_by_id = {
        str(item.get("unit_id")): item
        for item in units
        if isinstance(item, Mapping) and item.get("unit_id")
    }
    evidence = _explicit_evidence(
        checking,
        [],
        [],
        units,
        units_by_id=units_by_id,
        context_sources=[
            item for item in units if isinstance(item.get("semantic_evidence"), (list, dict))
        ],
    )
    checking["semantic_decision"] = _decision(
        checking, str(checking.get("observation_id") or "record"), evidence
    )
    checking["association"] = {
        key: checking["semantic_decision"][key]
        for key in ("evidence_nature", "association_status", "label")
    }
    return checking


def prefilter_feedback(
    record: Mapping[str, Any], *, observed: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    """Return actionable admission gaps without changing the saved record.

    This is deliberately a preview of the deterministic prefilter, not a model
    verdict and not a source re-read. "unmapped_raw_fields" is only a prompt
    for the agent to declare a mapping; the host never applies it.
    """
    checking = _semanticized(record, observed)
    decision = prefilter_record(checking)
    normalized = decision["normalized"]
    fields = record.get("fields") if isinstance(record.get("fields"), Mapping) else {}
    declared = (
        record.get("field_mapping") if isinstance(record.get("field_mapping"), Mapping) else {}
    )
    known = set(declared)
    from .verify.field_aliases import _SOURCE_FIELD_ALIASES

    known.update(_SOURCE_FIELD_ALIASES)
    for aliases in _SOURCE_FIELD_ALIASES.values():
        known.update(aliases)
    canonical_fields = {
        canonical: {
            "present": _nonempty(normalized.get(path)),
            "declared_raw_fields": [
                raw
                for raw, declaration in declared.items()
                if isinstance(declaration, Mapping) and declaration.get("canonical") == canonical
            ],
        }
        for canonical, path in (
            ("cdr3_alpha", "alpha.cdr3"),
            ("cdr3_beta", "beta.cdr3"),
            ("peptide", "antigen.epitope"),
            ("mhc", "mhc.allele"),
        )
    }
    raw_names = [key for key, value in fields.items() if _nonempty(value)]
    unmapped = [key for key in raw_names if key not in known]
    reasons = list(dict.fromkeys(decision["reasons"]))
    from .facts.table_row_provenance import inspect_table_row_provenance

    table_row_resolution = inspect_table_row_provenance(record, observed)
    gaps = [
        {
            "code": code,
            "meaning": _REASON_GUIDANCE.get(
                code,
                "The deterministic prefilter reported this admission gap; inspect the saved record and source scope.",
            ),
        }
        for code in reasons
    ]
    # Alpha is optional for a valid beta-only Trainer record. An unmapped
    # annotation should only trigger a mapping review when a Trainer-required
    # core field is actually absent.
    trainer_core_missing = any(
        not canonical_fields[name]["present"] for name in ("cdr3_beta", "peptide", "mhc")
    )
    if trainer_core_missing and unmapped:
        gaps.append(
            {
                "code": "source_field_mapping_review",
                "meaning": "Some noncanonical source fields remain unmapped. If they are the listed canonical fields, call set_record_contract with their actual raw names, evidence_ids and source-based reasons; do not invent a mapping.",
            }
        )
    row_repair_ready = any(item.get("status") == "ready_to_attach" for item in table_row_resolution)
    scope_repair_ready = any(
        item.get("status") == "ready_to_attach" and item.get("scope_repair_ready")
        for item in table_row_resolution
    )
    if scope_repair_ready and "label_attribution_missing" in reasons:
        next_action = (
            "The saved receipt has a unique exact CDR3 row match and the existing "
            "table declaration already names its row/block scope. Calling "
            "set_record_contract with only the affected record_ids can append the "
            "mechanical locator and complete missing table identity metadata; it "
            "does not reread the article or replace the scientific claim. Review "
            "the returned preview to confirm whether this resolves label attribution."
        )
    elif row_repair_ready and "label_attribution_missing" in reasons:
        next_action = (
            "A unique physical row locator can be recovered from the cited table, "
            "but the positive evidence lacks an explicit table row/block scope. "
            "Saving the locator alone will not change label attribution; provide "
            "source-grounded scope only if the existing evidence supports it."
        )
    else:
        next_action = (
            "No concrete source-backed repair is listed. Continue the requested extraction or "
            "submit supported findings using their existing source evidence; no extra review, "
            "locator declaration, or source reread is needed for this preview."
            if not gaps and decision["disposition"] == "strict"
            else (
                "Repair only the named source-backed gap. For missing provenance, use "
                "record_facts with the existing observation_id and the actual field "
                "read receipts; repeating an accepted field_mapping cannot repair it. "
                "For undeclared meanings, use set_record_contract with an available "
                "raw field name. Missing source values may remain auxiliary; follow "
                "the authoritative label contract for source-reported labels and do "
                "not invent values or thresholds."
            )
        )
    return {
        "observation_id": record.get("observation_id"),
        "disposition": decision["disposition"],
        "profile": decision["profile"],
        "reasons": reasons,
        "gaps": gaps,
        "canonical_fields": canonical_fields,
        "unmapped_raw_fields": unmapped,
        "available_raw_fields": raw_names[:12],
        "available_raw_field_count": len(raw_names),
        "accepted_field_mappings": {
            raw: item.get("canonical")
            for raw, item in declared.items()
            if isinstance(item, Mapping)
        },
        "required_provenance_missing_fields": list(
            normalized.get("required_provenance_missing_fields") or []
        ),
        "source_evidence_located": bool(normalized.get("positive_evidence_located")),
        "table_row_resolution": table_row_resolution,
        "verification_needed": decision["verification_needed"],
        "consumers": copy.deepcopy(decision["consumers"]),
        "next_action": next_action,
    }


def prefilter_feedback_batch(
    records: list[Mapping[str, Any]], *, observed: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    """Group identical feedback so a large extraction gets one concise response."""
    grouped: dict[str, dict[str, Any]] = {}
    for record in records:
        item = prefilter_feedback(record, observed=observed)
        key = json.dumps(
            {name: value for name, value in item.items() if name != "observation_id"},
            sort_keys=True,
            ensure_ascii=False,
            default=str,
        )
        group = grouped.setdefault(
            key,
            {name: value for name, value in item.items() if name != "observation_id"},
        )
        group.setdefault("record_ids", []).append(item["observation_id"])
    return {
        "record_count": len(records),
        "groups": list(grouped.values()),
        "instruction": "This is a deterministic prefilter preview. It does not rewrite raw records or assign labels. Correct only source-supported gaps with set_record_contract, then inspect the returned preview.",
    }


def prefilter_record(record: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize and route once, before any source reread or model verification."""
    from pipeline.curator_science.gate import route
    from pipeline.curator_science.run import normalize_record

    structure = sequence_structure(record)
    checking = copy.deepcopy(record)
    checking["delivery_policy"] = "direct_v1"
    checking["quality_control"] = {"structure": structure}
    normalized = normalize_record(checking)
    disposition, profile, reasons, consumers = route(
        normalized, minimum_confidence=0.0, phase="prefilter"
    )
    # Only records retained for a consumer need source-support checking.
    needed = disposition != "rejection" or any(
        value.get("eligible") for value in consumers.values()
    )
    return {
        "contract_version": "curator-prefilter-v2",
        "observation_id": record["observation_id"],
        "normalized": normalized,
        "structure": structure,
        "disposition": disposition,
        "profile": profile,
        "reasons": reasons,
        "consumers": consumers,
        "verification_needed": needed,
    }


def verify_prefiltered(record, support=None):
    """Apply whole-record support to a saved prefilter decision; never rewrite data."""
    decision = record["prefilter"]
    if decision.get("contract_version") != "curator-prefilter-v2":
        raise ValueError("source verification requires the current collection prefilter contract")
    normalized = copy.deepcopy(decision["normalized"])
    disposition, profile = decision["disposition"], decision["profile"]
    reasons, consumers = list(decision["reasons"]), copy.deepcopy(decision["consumers"])
    if not decision["verification_needed"]:
        support = {
            "observation_id": record["observation_id"],
            "status": "not_requested",
            "reason": "excluded_by_prefilter",
            "check_scope": "whole_record_source_support",
        }
    elif support is None:
        raise ValueError("Retained record requires an original-source support decision")
    normalized["record_support"] = support
    support_is_sufficient = support is not None and (
        support.get("status") == "supported"
        or (
            support.get("status")
            in {
                "source_linked_extraction",
                "direct_extraction_unlinked",
            }
            and record.get("delivery_policy") == "direct_v1"
        )
    )
    if decision["verification_needed"] and not support_is_sufficient:
        association_status = str(normalized.get("association_status") or "").lower()
        if association_status in {
            "negative",
            "strict_negative",
            "experimental_negative",
        }:
            # An unresolved source check cannot establish an experimental
            # negative. Keep the observation and receipt for review, while
            # removing the derived negative label/profile from this view.
            normalized["association_status"] = "association_unknown"
            normalized["label"] = None
        if disposition == "strict":
            disposition, profile = "auxiliary", "source_support_review"
        elif profile == "strict_negative":
            profile = "source_support_review"
        reasons.append("record_source_support_unconfirmed")
        normalized["uncertainty_flag"] = True
        normalized.setdefault("uncertainty_reasons", []).append(
            str(support.get("reason") or "record_source_support_unconfirmed")
        )
        consumers = {
            name: {"eligible": False, "reasons": ["record_source_support_unconfirmed"]}
            for name in consumers
        }
    normalized["source_verification"] = support
    return (
        normalized,
        disposition,
        profile,
        list(dict.fromkeys(reasons)),
        consumers,
        support,
    )
