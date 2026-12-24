"""Canonical source-field aliases shared by verification and admission."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

VERIFY_FIELDS = ("cdr3_alpha", "cdr3_beta", "peptide", "mhc", "assay")
_SOURCE_FIELD_ALIASES = {
    "cdr3_alpha": ("alpha_cdr3", "cdr3_alpha", "tcr_alpha_cdr3", "cdr3_alpha_sequence"),
    "cdr3_beta": ("beta_cdr3", "cdr3_beta", "cdr3b", "tcr_beta_cdr3", "cdr3_beta_sequence"),
    "peptide": ("peptide", "peptide_seq", "peptide_sequence"),
    "mhc": ("mhc", "mhc_allele", "mhc_raw_label"),
    "assay": ("assay",),
}
_CHAIN_FIELD_NAMES = ("chain", "tcr_chain", "chain_type")
_CHAIN_TARGETS = {
    "alpha": "cdr3_alpha",
    "a": "cdr3_alpha",
    "tra": "cdr3_alpha",
    "tcra": "cdr3_alpha",
    "tr_alpha": "cdr3_alpha",
    "tcr_alpha": "cdr3_alpha",
    "α": "cdr3_alpha",
    "trα": "cdr3_alpha",
    "tr_α": "cdr3_alpha",
    "tcrα": "cdr3_alpha",
    "tcr_α": "cdr3_alpha",
    "beta": "cdr3_beta",
    "b": "cdr3_beta",
    "trb": "cdr3_beta",
    "tcrb": "cdr3_beta",
    "tr_beta": "cdr3_beta",
    "tcr_beta": "cdr3_beta",
    "β": "cdr3_beta",
    "trβ": "cdr3_beta",
    "tr_β": "cdr3_beta",
    "tcrβ": "cdr3_beta",
    "tcr_β": "cdr3_beta",
    "gamma": "cdr3_gamma",
    "g": "cdr3_gamma",
    "trg": "cdr3_gamma",
    "tcrg": "cdr3_gamma",
    "tr_gamma": "cdr3_gamma",
    "tcr_gamma": "cdr3_gamma",
    "delta": "cdr3_delta",
    "d": "cdr3_delta",
    "trd": "cdr3_delta",
    "tcrd": "cdr3_delta",
    "tr_delta": "cdr3_delta",
    "tcr_delta": "cdr3_delta",
}
_AA20 = frozenset("ACDEFGHIKLMNPQRSTVWY")
_IUPAC_NUCLEOTIDE = frozenset("ACGTUNRYSWKMBDHV")
_SEQUENCE_TYPE_FIELDS = {
    "cdr3_type",
    "cdr3_sequence_type",
    "cdr3_sequence_kind",
    "cdr3_seq_type",
    "cdr3_molecule_type",
    "sequence_type",
    "sequence_kind",
    "sequence_alphabet",
    "sequence_molecule_type",
    "tcr_sequence_type",
    "tcr_cdr3_type",
}
_NUCLEOTIDE_TYPE_LABELS = {
    "nt",
    "nucleotide",
    "nucleotides",
    "dna",
    "rna",
    "nucleic_acid",
    "nt_sequence",
    "nucleotide_sequence",
    "dna_sequence",
    "rna_sequence",
    "nucleic_acid_sequence",
    "nucleotide_level",
}
_AMINO_ACID_TYPE_LABELS = {
    "aa",
    "amino_acid",
    "amino_acids",
    "aa_sequence",
    "amino_acid_sequence",
    "protein",
    "protein_sequence",
    "amino_acid_level",
}


def _token(value: Any) -> str:
    return str(value).strip().casefold().replace("-", "_").replace(" ", "_")


def _chain_target_for_value(raw: Any) -> str | None:
    return _CHAIN_TARGETS.get(_token(raw))


def chain_target(fields: Mapping[str, Any] | None) -> str | None:
    """Return a chain only when all supplied chain labels agree and are known."""
    if not isinstance(fields, Mapping):
        return None
    targets: set[str] = set()
    for name in _CHAIN_FIELD_NAMES:
        raw = fields.get(name)
        if raw is None or (isinstance(raw, str) and not raw.strip()):
            continue
        target = _chain_target_for_value(raw)
        if target is None:
            return None
        targets.add(target)
    return next(iter(targets)) if len(targets) == 1 else None


def _generic_cdr3_type(fields: Mapping[str, Any] | None) -> str | None:
    """Resolve only explicit, record-level declarations about generic CDR3 type."""
    if not isinstance(fields, Mapping):
        return None
    hints: set[str] = set()
    for name in _SEQUENCE_TYPE_FIELDS:
        raw = fields.get(name)
        if raw in (None, ""):
            continue
        label = _token(raw)
        if label in _NUCLEOTIDE_TYPE_LABELS:
            hints.add("nucleotide")
        elif label in _AMINO_ACID_TYPE_LABELS:
            hints.add("amino_acid")
    return next(iter(hints)) if len(hints) == 1 else "conflict" if hints else None


def _generic_cdr3_is_amino_acid(fields: Mapping[str, Any] | None) -> bool:
    """Require explicit AA evidence or unambiguous standard-AA characters.

    A matching positive integer cdr3_length_aa can resolve a sequence composed
    only of IUPAC nucleotide symbols, provided every character is a standard
    amino acid. Explicit nucleotide or conflicting type declarations still win.
    An explicit cdr3_aa field is handled separately.
    """
    if not isinstance(fields, Mapping) or fields.get("cdr3") in (None, ""):
        return False
    sequence_type = _generic_cdr3_type(fields)
    if sequence_type == "nucleotide" or sequence_type == "conflict":
        return False
    if sequence_type == "amino_acid":
        return True
    sequence = "".join(str(fields["cdr3"]).split()).upper()
    if not sequence or not sequence.isalpha():
        return False
    letters = frozenset(sequence)
    if letters <= _IUPAC_NUCLEOTIDE:
        length_aa = fields.get("cdr3_length_aa")
        if (
            type(length_aa) is int
            and length_aa > 0
            and length_aa == len(sequence)
            and letters <= _AA20
        ):
            return True
        return False
    return letters <= _AA20


def field_aliases(field: str, fields: Mapping[str, Any] | None = None) -> tuple[str, ...]:
    aliases = list(dict.fromkeys((field, *_SOURCE_FIELD_ALIASES.get(field, ()))))
    if field in {"cdr3_alpha", "cdr3_beta"} and chain_target(fields) == field:
        if _generic_cdr3_is_amino_acid(fields):
            aliases.append("cdr3")
        aliases.append("cdr3_aa")
    elif field in {"cdr3_gamma", "cdr3_delta"} and chain_target(fields) == field:
        aliases.append("cdr3_aa")
    return tuple(dict.fromkeys(aliases))


def canonical_field_name(
    field: Any,
    fields: Mapping[str, Any] | None = None,
    mapping: Mapping[str, Any] | None = None,
) -> str:
    candidate = str(field or "")
    if mapping and candidate in mapping:
        return mapping[candidate]["canonical"]
    if candidate == "cdr3_aa":
        return chain_target(fields) or candidate
    for canonical in VERIFY_FIELDS:
        if candidate in field_aliases(canonical, fields):
            return canonical
    return candidate


def _copy_alias_bindings(
    result: dict[str, Any], raw: str, target: str, *, explicit: bool = False
) -> None:
    import copy

    provenance = result.setdefault("field_provenance", {})
    source = result.setdefault("source", {})
    field_refs = source.setdefault("field_evidence_ids", {})
    for name in (
        "field_provenance",
        "field_evidence_ids",
        "normalized_fields",
        "source_normalizations",
        "literal_refs",
        "literal_fields",
        "native_literal_fields",
    ):
        metadata = field_refs if name == "field_evidence_ids" else result.get(name)
        if name == "field_provenance":
            metadata = provenance
        if isinstance(metadata, dict) and raw in metadata and (explicit or target not in metadata):
            metadata[target] = copy.deepcopy(metadata[raw])
    sensitive = result.get("symbol_sensitive_fields")
    if isinstance(sensitive, list):
        for item in list(sensitive):
            if item == raw:
                mapped = target
            elif item == f"/{raw}":
                mapped = f"/{target}"
            else:
                continue
            if mapped not in sensitive:
                sensitive.append(mapped)


def mapped_record(record: Mapping[str, Any]) -> dict[str, Any]:
    """Build a consumer view while preserving original source field names."""
    import copy

    result = copy.deepcopy(record)
    fields = result.get("fields", {})
    if not isinstance(fields, dict):
        return result
    field_mapping = result.get("field_mapping")
    if not isinstance(field_mapping, Mapping):
        field_mapping = {}

    # Explicit declarations take precedence over deterministic chain aliases.
    for raw, declaration in field_mapping.items():
        target = declaration["canonical"]
        if raw not in fields:
            raise ValueError(f"Mapping source field is absent: {raw}")
        for existing, value in fields.items():
            if canonical_field_name(existing, fields) == target and value != fields[raw]:
                raise ValueError(f"Conflicting field mapping: {raw} -> {target} versus {existing}")
        fields[target] = copy.deepcopy(fields[raw])
        _copy_alias_bindings(result, raw, target, explicit=True)

    # A declared mapping for either spelling wins. Do not auto-map a second,
    # potentially different representation from the same observation.
    explicit_cdr3_alias = {"cdr3", "cdr3_aa"}.intersection(field_mapping)
    if not explicit_cdr3_alias:
        target = chain_target(fields)
        if target in {"cdr3_alpha", "cdr3_beta"}:
            generic_is_aa = _generic_cdr3_is_amino_acid(fields)
            generic = fields.get("cdr3")
            explicit_aa = fields.get("cdr3_aa")
            if generic_is_aa and explicit_aa not in (None, "") and generic != explicit_aa:
                raise ValueError("Conflicting amino-acid values in cdr3 and cdr3_aa")
            for raw in ("cdr3_aa", "cdr3"):
                if raw not in fields or fields[raw] in (None, ""):
                    continue
                if raw == "cdr3" and not generic_is_aa:
                    continue
                if target in fields and fields[target] != fields[raw]:
                    raise ValueError(f"Conflicting field alias: {raw} -> {target}")
                fields.setdefault(target, copy.deepcopy(fields[raw]))
                _copy_alias_bindings(result, raw, target)
    return result
