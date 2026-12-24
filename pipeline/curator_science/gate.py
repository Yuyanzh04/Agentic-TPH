"""Scientific admission and consumer-specific routing."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from .normalization import is_amino_acid_sequence

REJECTION_REASONS = frozenset(
    {
        "label_not_positive",
        "peptide_missing",
        "peptide_modified",
        "peptide_not_sequence",
        "mhc_not_strict",
        "non_alphabeta_receptor",
        "chain_incomplete",
        "mhc_pseudosequence_unresolved",
        "duplicate_pair",
        "vj_or_variable_domain_missing",
        "chain_scope_mismatch",
        "mhc_class_unknown",
        "prediction_or_design_candidate",
        "not_an_experimental_observation",
        "positive_without_evidence_kind",
        "measured_unlabeled",
        "experimental_negative",
        "association_inconclusive",
        "association_not_tested",
        "association_unknown",
        "needs_review",
        "evidence_nature_unknown",
        "required_field_missing",
        "required_provenance_missing",
        "mhc_raw_missing",
        "label_attribution_missing",
        "association_label_inconsistent",
        "association_semantic_conflict",
        "record_source_support_unconfirmed",
    }
)

PREDICTION_DESIGN_KINDS = frozenset(
    {"prediction", "design", "design_candidate", "prediction_or_design_candidate"}
)
EVIDENCE_NATURES = frozenset({"experimental", *PREDICTION_DESIGN_KINDS})
RECORD_KINDS = frozenset(
    {
        "experimental_observation",
        "auxiliary_observation",
        "pmhc_only_observation",
        "tcr_only_observation",
        *PREDICTION_DESIGN_KINDS,
    }
)


def profile_group(record: Mapping[str, Any]) -> str | None:
    mhc_class = str(record.get("mhc.class") or "").upper()
    species = str(record.get("mhc.species") or "").lower()
    if mhc_class not in {"I", "II"}:
        return None
    return f"{'human' if species == 'human' else 'nonhuman'}_mhc_{mhc_class.lower()}"


def _evidence_positive(record: Mapping[str, Any]) -> bool:
    kind = str(record.get("evidence_kind") or "")
    allowed = kind in {"record_positive", "table_positive", "source_row_positive"}
    if record.get("delivery_policy") == "direct_v1":
        return allowed
    return allowed and bool(record.get("positive_evidence_located"))


def _strict_evidence_positive(record: Mapping[str, Any]) -> bool:
    if record.get("delivery_policy") == "direct_v1":
        return _evidence_positive(record)
    located = record.get("strict_positive_evidence_located")
    if located is None:
        located = record.get("positive_evidence_located")
    return _evidence_positive(record) and bool(located)


def route(
    record: Mapping[str, Any], *, minimum_confidence: float, phase: str = "final"
) -> tuple[str, str, list[str], dict[str, Any]]:
    """Return disposition, profile, reasons, and separate consumer decisions."""
    if phase not in {"prefilter", "final"}:
        raise ValueError("unknown admission phase")
    association = str(record.get("association_status") or "association_unknown").lower()
    label = record.get("label")
    alpha = str(record.get("alpha.cdr3") or "")
    beta = str(record.get("beta.cdr3") or "")
    peptide = str(record.get("antigen.epitope") or "")
    # Recheck the actual canonical value at the strict gate. The normalized
    # boolean is audit metadata, not an admission override.
    peptide_is_sequence = is_amino_acid_sequence(peptide)
    mhc = str(record.get("mhc.allele") or "")
    record_kind = str(record.get("record_kind") or "").strip().lower()
    evidence_nature = str(record.get("evidence_nature") or "").strip().lower()
    engineered = str(record.get("tcr_origin") or "").lower().startswith("engineered")
    confidence = float(record.get("verification_confidence") or 0.0)
    group = profile_group(record)
    recommendation_eligible = bool(
        peptide
        and mhc
        and not record.get("verification_failed")
        and evidence_nature == "experimental"
    )
    consumers = {
        "trainer": {"eligible": False, "reasons": []},
        "recommendation": {
            "eligible": recommendation_eligible,
            "reasons": [] if recommendation_eligible else ["pmhc_interest_incomplete"],
        },
    }
    contract_failures = list(record.get("contract_failures") or [])
    if "association_semantic_conflict" in contract_failures:
        consumers["recommendation"] = {
            "eligible": False,
            "reasons": ["association_semantic_conflict"],
        }
        return "rejection", "", ["association_semantic_conflict"], consumers
    if evidence_nature not in EVIDENCE_NATURES:
        return (
            "auxiliary",
            "unclassified_observation",
            ["evidence_nature_unknown"],
            consumers,
        )
    if evidence_nature in PREDICTION_DESIGN_KINDS or record_kind in PREDICTION_DESIGN_KINDS:
        return "rejection", "", ["prediction_or_design_candidate"], consumers
    # An explicit experimental identity can still lack a pairing assertion.
    # Report that gap rather than calling its source non-experimental.
    if evidence_nature == "experimental" and association == "association_unknown":
        return "auxiliary", "unclassified_observation", ["association_unknown"], consumers
    if record_kind not in RECORD_KINDS:
        return (
            "auxiliary",
            "unclassified_observation",
            ["not_an_experimental_observation"],
            consumers,
        )
    if association == "measured_unlabeled":
        if label is not None:
            consumers["recommendation"] = {
                "eligible": False,
                "reasons": ["association_label_inconsistent"],
            }
            return "rejection", "", ["association_label_inconsistent"], consumers
        reasons = [
            "measured_unlabeled",
            *(str(item) for item in record.get("contract_failures") or []),
        ]
        return (
            "auxiliary",
            "measured_unlabeled",
            list(dict.fromkeys(reasons)),
            consumers,
        )
    if association in {"negative", "strict_negative", "experimental_negative"}:
        if label not in {0, "0"}:
            consumers["recommendation"] = {
                "eligible": False,
                "reasons": ["association_label_inconsistent"],
            }
            return "rejection", "", ["association_label_inconsistent"], consumers
        consumers["trainer"]["baseline_negative"] = False
        reasons = [
            "experimental_negative",
            *(str(item) for item in record.get("contract_failures") or []),
        ]
        return "auxiliary", "strict_negative", list(dict.fromkeys(reasons)), consumers
    if association in {"inconclusive", "association_inconclusive"}:
        return "rejection", "", ["association_inconclusive"], consumers
    if association in {"not_tested", "association_not_tested"}:
        return "rejection", "", ["association_not_tested"], consumers
    if association != "positive":
        return "rejection", "", ["association_unknown"], consumers
    if label not in {1, "1"}:
        return "rejection", "", ["label_not_positive"], consumers
    # Missing peptide/MHC limits the consumer profile, not the experimental
    # nature declared by the agent. Keep these observations for source grounding
    # without promoting their incomplete pairing or group-level label to Trainer.
    if (
        record_kind in {"auxiliary_observation", "tcr_only_observation"}
        and (alpha or beta)
        and (not peptide or not mhc)
    ):
        raw_mhc_present = bool(str(record.get("mhc.raw") or "").strip())
        reasons = [
            str(item)
            for item in contract_failures
            if not (raw_mhc_present and str(item) == "mhc_raw_missing")
        ]
        if not peptide:
            reasons.append("peptide_missing")
        if not mhc:
            reasons.append("mhc_not_strict" if raw_mhc_present else "mhc_raw_missing")
        if str(record.get("label_attribution") or "").lower() not in {
            "per_record",
            "record",
            "source_row",
            "table_row",
        }:
            reasons.append("label_attribution_missing")
        return (
            "auxiliary",
            "incomplete_experimental_observation",
            list(dict.fromkeys(reasons)),
            consumers,
        )
    if str(record.get("label_attribution") or "").lower() not in {
        "per_record",
        "record",
        "source_row",
        "table_row",
    }:
        return (
            "auxiliary",
            "unclassified_observation",
            ["label_attribution_missing"],
            consumers,
        )
    if record_kind in {"pmhc_only_observation", "tcr_only_observation"}:
        return "rejection", "", ["not_an_experimental_observation"], consumers
    if str(record.get("evidence_kind") or "") not in {
        "record_positive",
        "table_positive",
        "source_row_positive",
    }:
        return (
            "auxiliary",
            "unclassified_observation",
            ["positive_without_evidence_kind"],
            consumers,
        )
    if peptide and not peptide_is_sequence:
        # Keep source labels available to the recommendation line, but never
        # treat free text (including a sequence in parentheses) as a Trainer
        # peptide. The source value remains in normalized_fields/raw_fields.
        return (
            "auxiliary",
            "incomplete_experimental_observation",
            list(dict.fromkeys(["peptide_not_sequence", *contract_failures])),
            consumers,
        )
    allowed_missing_failures = set()
    if not peptide:
        allowed_missing_failures.add("required_field_missing")
    if not mhc:
        allowed_missing_failures.add("mhc_raw_missing")
    blocking_failures = [
        str(item) for item in contract_failures if str(item) not in allowed_missing_failures
    ]
    if blocking_failures:
        return "rejection", "", [blocking_failures[0]], consumers
    if not (alpha or beta):
        return "rejection", "", ["required_field_missing"], consumers
    if not _evidence_positive(record):
        return "rejection", "", ["required_provenance_missing"], consumers
    missing_reasons = []
    if not peptide:
        missing_reasons.append("peptide_missing")
    if not mhc:
        missing_reasons.append("mhc_not_strict")
    if missing_reasons:
        missing_reasons.extend(str(item) for item in contract_failures)
        profile = "paired" if alpha and beta else ("alpha_only" if alpha else "beta_only")
        return "auxiliary", profile, list(dict.fromkeys(missing_reasons)), consumers
    if contract_failures:
        return "rejection", "", [str(contract_failures[0])], consumers
    if not _strict_evidence_positive(record):
        return "rejection", "", ["required_provenance_missing"], consumers
    if engineered:
        reasons = []
        if not (
            record.get("alpha.v")
            and record.get("alpha.j")
            and record.get("beta.v")
            and record.get("beta.j")
        ):
            reasons.append("vj_or_variable_domain_missing")
        return "auxiliary", "engineered_positive", reasons, consumers
    if record.get("mhc_resolution") not in {"allele", "chain_pair"}:
        return (
            "auxiliary",
            "paired" if alpha and beta else ("alpha_only" if alpha else "beta_only"),
            ["mhc_not_strict"],
            consumers,
        )
    if group is None:
        return (
            "auxiliary",
            "paired" if alpha and beta else ("alpha_only" if alpha else "beta_only"),
            ["mhc_class_unknown"],
            consumers,
        )
    if not beta:
        return "auxiliary", "alpha_only", ["chain_incomplete"], consumers
    if record.get("has_gamma_delta"):
        return "rejection", "", ["non_alphabeta_receptor"], consumers
    if (
        (record.get("delivery_policy") != "direct_v1" and confidence < minimum_confidence)
        or record.get("verification_failed")
        or record.get("verification_requires_review")
        or record.get("review_flags")
    ):
        return (
            "auxiliary",
            "paired" if alpha else "beta_only",
            ["needs_review"],
            consumers,
        )
    profile = "paired" if alpha else "beta_only"
    consumers["trainer"] = {"eligible": True, "reasons": [], "profile_group": group}
    return "strict", profile, [], consumers
