"""Non-destructive field normalization for collected Curator observations."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Any, Mapping


from core_engine.adapters.mhc_identity import NORMALIZATION_VERSION, normalize_mhc_identity

_AA20 = frozenset("ACDEFGHIKLMNPQRSTVWY")


def clean_text(value: Any, *, upper: bool = False) -> str | None:
    if value is None:
        return None
    text = unicodedata.normalize("NFKC", str(value)).strip()
    if not text:
        return None
    return text.upper() if upper else text


def normalize_cdr3(value: Any) -> str | None:
    """exact-CDR3 permits only surrounding whitespace removal and uppercase."""
    if value is None:
        return None
    text = str(value).strip()
    return text.upper() if text else None


def normalize_peptide(value: Any) -> str | None:
    return clean_text(value, upper=True)


def is_amino_acid_sequence(value: Any) -> bool:
    """Return whether a normalized peptide is an explicit standard-AA string.

    A source label such as ``MAGE-A3 epitope (EVDPIGHLY)`` is retained as
    source text, but the parenthesized sequence is not inferred here.
    """
    text = clean_text(value, upper=True)
    return bool(text) and set(text) <= _AA20


def normalize_gene(value: Any) -> str | None:
    text = clean_text(value, upper=True)
    if text is None:
        return None
    return re.sub(r"\s+", "", text).replace("_", "-")


@dataclass(frozen=True, slots=True)
class MhcNormalization:
    raw: str | None
    value: str | None
    mhc_class: str | None
    species: str | None
    resolution: str
    chain_alpha: str | None
    chain_beta: str | None
    uncertain: bool
    reason: str | None
    status: str
    candidates: tuple[str, ...]
    identity_key: str | None
    normalization_version: str


def normalize_mhc(
    raw_value: Any, *, class_hint: Any = None, species_hint: Any = None
) -> MhcNormalization:
    identity = normalize_mhc_identity(raw_value, class_hint=class_hint, species_hint=species_hint)
    resolution = {
        "SINGLE_ALLELE": "allele",
        "PAIR_EXPLICIT": "chain_pair",
        "DR_BETA_ONLY": "allele",
        "PARTIAL": "low_resolution",
    }.get(identity.status, "unresolved")
    if not identity.raw_label or not identity.raw_label.strip():
        resolution = "missing"
    eligible = identity.is_pseudosequence_eligible
    return MhcNormalization(
        raw=identity.raw_label,
        value=identity.canonical_full,
        mhc_class=identity.mhc_class,
        species=identity.species,
        resolution=resolution,
        chain_alpha=identity.chain_alpha,
        chain_beta=identity.chain_beta,
        uncertain=not eligible,
        reason=None if eligible else identity.status,
        status=identity.status,
        candidates=identity.candidates,
        identity_key=identity.two_field_identity,
        normalization_version=NORMALIZATION_VERSION,
    )


def normalized_field(
    raw: Any, value: Any, normalizer: str, provenance: Mapping[str, Any] | None
) -> dict[str, Any]:
    result = {"raw": raw, "value": value, "normalizer": normalizer}
    if provenance:
        result["provenance"] = dict(provenance)
    return result
