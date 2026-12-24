"""Canonical TCR-pMHC binding record field extraction and target identity helpers."""

from __future__ import annotations

from collections.abc import Mapping
import re
from typing import Any

FULL_ALPHA_FIELDS = (
    "tcr_alpha_v_domain_aa",
    "alpha_variable_domain_sequence",
    "alpha.vseq.reconstructed",
    "vseq_alpha",
    "alpha_variable_domain",
    "full_alpha",
    "alpha.full",
    "tcr_alpha_full",
    "alpha.aa",
    "va_seq",
)

FULL_BETA_FIELDS = (
    "tcr_beta_v_domain_aa",
    "beta_variable_domain_sequence",
    "beta.vseq.reconstructed",
    "vseq_beta",
    "beta_variable_domain",
    "full_beta",
    "beta.full",
    "tcr_beta_full",
    "beta.aa",
    "vb_seq",
)


def _record_layers(rec: Mapping[str, Any]) -> tuple[Mapping[str, Any], ...]:
    layers: list[Mapping[str, Any]] = []
    for key in ("effective_fields", "values"):
        sub = rec.get(key)
        if isinstance(sub, Mapping):
            layers.append(sub)
    layers.append(rec)
    return tuple(layers)


def _first_nonempty(layers: tuple[Mapping[str, Any], ...], keys: tuple[str, ...]) -> str:
    for key in keys:
        for layer in layers:
            raw = layer.get(key)
            if raw is not None:
                text = str(raw).strip()
                if text:
                    return text
    return ""


def extract_full_v_chains(rec: Mapping[str, Any]) -> tuple[str, str]:
    """Extract canonical uppercase full-length variable-domain alpha/beta sequences across all supported aliases."""
    layers = _record_layers(rec)
    vseq_a = _first_nonempty(layers, FULL_ALPHA_FIELDS).upper()
    vseq_b = _first_nonempty(layers, FULL_BETA_FIELDS).upper()
    return vseq_a, vseq_b


def extract_pair_fields(rec: Mapping[str, Any]) -> tuple[str, str, str, str]:
    """Extract ``(peptide, mhc_allele, cdr3a, cdr3b)`` across all supported field containers and aliases."""
    layers = _record_layers(rec)
    pep = _first_nonempty(layers, ("antigen.epitope", "peptide_sequence", "peptide", "pep")).upper()
    mhc = _first_nonempty(
        layers, ("mhc.allele", "mhc.raw", "mhc_allele", "hla.allele", "hla_allele")
    )
    cdr3a = _first_nonempty(layers, ("alpha.cdr3", "cdr3a", "cdr3_alpha", "tcr_alpha_cdr3")).upper()
    cdr3b = _first_nonempty(
        layers, ("beta.cdr3", "cdr3b", "cdr3_beta", "tcr_beta_cdr3", "beta")
    ).upper()
    return pep, mhc, cdr3a, cdr3b


def canonical_target_key(peptide: str, mhc_allele: str) -> str:
    """Build canonical ``PEPTIDE__MHC`` target identifier."""
    pep = re.sub(r"[^A-Z0-9]", "", str(peptide or "").strip().upper())
    mhc = re.sub(r"\s+", "_", str(mhc_allele or "").strip())
    return f"{pep}__{mhc}"


_EXCLUDED_RECORD_KINDS = frozenset({"prediction", "design_candidate", "computational_prediction"})
_NEGATIVE_ONLY_STATUSES = frozenset(
    {
        "negative",
        "strict_negative",
        "non_binding",
        "non-binding",
        "no_binding",
        "nonbinding",
        "inactive",
        "false",
        "0",
    }
)
_EXCLUDED_OUTCOME_STATUSES = _NEGATIVE_ONLY_STATUSES | frozenset(
    {
        "measured_unlabeled",
        "inconclusive",
        "not_tested",
        "association_unknown",
        "uncertain",
        "unconfirmed",
        "unthresholded",
        "ambiguous",
        "pending",
    }
)


def _is_explicit_positive_label(raw_lbl: Any) -> bool:
    if isinstance(raw_lbl, bool):
        return raw_lbl is True
    if isinstance(raw_lbl, (int, float)):
        return not isinstance(raw_lbl, float) and raw_lbl == 1 or raw_lbl == 1.0
    if isinstance(raw_lbl, str):
        return raw_lbl in {"1", "1.0"}
    return False


def is_prediction_record(row: Mapping[str, Any]) -> bool:
    """Return True if any record layer marks ``record_kind`` as computational/prediction."""
    return any(
        str(layer.get("record_kind") or "").strip().lower() in _EXCLUDED_RECORD_KINDS
        for layer in _record_layers(row)
    )


def is_eviction_record(row: Mapping[str, Any]) -> bool:
    """Return True only for explicit experimental negatives (never computational predictions)."""
    if is_prediction_record(row):
        return False
    layers = _record_layers(row)
    for layer in layers:
        if layer.get("binding") is False or layer.get("is_positive") is False:
            return True
        for key in ("association_status", "binding_status", "outcome", "assay.result"):
            val = str(layer.get(key) or "").strip().lower()
            if val in _NEGATIVE_ONLY_STATUSES:
                return True
        if "label" in layer:
            raw_lbl = layer["label"]
            if raw_lbl is False:
                return True
            if raw_lbl is not None and str(raw_lbl).strip() in {"0", "0.0"}:
                return True
    return False


def is_training_excluded_record(row: Mapping[str, Any]) -> bool:
    """Return True unless a record is eligible as an experimental positive.

    Rejects predictions, design candidates, all contract non-positive/unconfirmed statuses,
    and any explicitly supplied ``label`` value outside the positive allowlist ``{1, '1', '1.0', True}``.
    Historical positive-only schemas that omit ``label`` remain allowed when status is clean.
    """
    layers = _record_layers(row)
    for layer in layers:
        rk = str(layer.get("record_kind") or "").strip().lower()
        if rk in _EXCLUDED_RECORD_KINDS:
            return True
        if layer.get("binding") is False or layer.get("is_positive") is False:
            return True
        for key in ("association_status", "binding_status", "outcome", "assay.result"):
            val = str(layer.get(key) or "").strip().lower()
            if val in _EXCLUDED_OUTCOME_STATUSES:
                return True
        if "label" in layer and not _is_explicit_positive_label(layer["label"]):
            return True
    return False


def resolve_target_id(row: Mapping[str, Any]) -> str:
    """Resolve a target identifier using the single canonical precedence order."""
    layers = _record_layers(row)
    tid = _first_nonempty(
        layers, ("canonical_target_id", "target_key", "target_id", "runner_target_id", "pmhc_id")
    )
    if tid:
        return tid
    pep, mhc, _, _ = extract_pair_fields(row)
    if pep and mhc:
        return canonical_target_key(pep, mhc)
    return ""
