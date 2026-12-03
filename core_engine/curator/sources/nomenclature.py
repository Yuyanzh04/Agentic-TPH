"""MHC allele nomenclature and host-species resolution utilities."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from typing import Any

from core_engine.adapters.mhc_taxonomy import classify_mhc_allele


HUMAN_TAXON_ID = 9606
MOUSE_TAXON_ID = 10090

_SPECIES_TAXON = {
    "homosapiens": HUMAN_TAXON_ID,
    "homo sapiens": HUMAN_TAXON_ID,
    "human": HUMAN_TAXON_ID,
    "musmusculus": MOUSE_TAXON_ID,
    "mus musculus": MOUSE_TAXON_ID,
    "mouse": MOUSE_TAXON_ID,
    "eptesicus fuscus": 29078,
    "eptesicus_fuscus": 29078,
    "29078": 29078,
}

# These markers are deliberately exact. A bare TRAV/TRBV prefix is shared by
# human and mouse nomenclature and is not sufficient species evidence.
_HUMAN_V_GENE_MARKERS = frozenset(
    {
        "TRAV1-1",
        "TRAV1-2",
        "TRAV8-4",
        "TRAV10",
        "TRAV12-1",
        "TRAV12-2",
        "TRAV12-3",
        "TRAV26-1",
        "TRAV26-2",
        "TRAV27",
        "TRBV5-1",
        "TRBV6-5",
        "TRBV7-9",
        "TRBV19",
        "TRBV20-1",
        "TRBV27",
    }
)


@dataclass(frozen=True, slots=True)
class CuratorMHCResolution:
    mhc_class: str
    presentation_family: str
    mhc_species_taxon_id: int | None
    chain_1_allele: str | None
    chain_1_role: str | None
    chain_2_allele: str | None
    chain_2_role: str | None
    complex_name: str | None
    resolution_status: str
    complete_mhc_identity: bool
    warnings: tuple[str, ...] = ()


MHCResolution = CuratorMHCResolution


@dataclass(frozen=True, slots=True)
class SpeciesContext:
    tcr_species_taxon_id: int | None
    mhc_species_taxon_id: int | None
    host_species_taxon_id: int | None
    experimental_system: str
    construct_context: str
    evidence: tuple[str, ...] = ()

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def species_taxon_id(value: object) -> int | None:
    text = str(value or "").strip().lower()
    return _SPECIES_TAXON.get(text)


def _strip_gene_allele(value: object) -> str:
    text = str(value or "").strip().upper()
    return text.split("*", 1)[0]


def _contains_human_v_gene(*values: object) -> bool:
    genes: set[str] = set()
    for value in values:
        for part in re.split(r"[,;/]", _strip_gene_allele(value)):
            if part:
                genes.add(part)
    return bool(genes & _HUMAN_V_GENE_MARKERS)


def _canonical_hla(value: str) -> str:
    upper = value.strip().upper().replace(" ", "")
    if upper.startswith("HLA-"):
        return upper
    if re.match(r"^(?:[ABC]\*|D(?:RA|RB|QA|QB|PA|PB)\d?\*)", upper):
        return f"HLA-{upper}"
    return upper


def _canonical_h2(value: str) -> str:
    # "H-2-" and "H2-" are the same locus prefix written two ways; collapsing
    # the hyphenated form first (instead of a bare substring replace) avoids
    # leaving a stray double dash ("H-2-IAb" -> "H2--IAb") that would then
    # fail every downstream "starts with H2-I" class-II check.
    text = value.strip().replace("H-2-", "H2-").replace("H-2", "H2-").replace("H2_", "H2-")
    if text.startswith("I-"):
        text = f"H2-{text}"
    return text


def canonical_mhc_allele(value: object) -> str | None:
    text = str(value or "").strip()
    if not text:
        return None
    upper = text.upper()
    if upper == "B2M":
        return "B2M"
    if upper.startswith("HLA-") or re.match(r"^(?:[ABC]\*|D(?:RA|RB|QA|QB|PA|PB)\d?\*)", upper):
        return _canonical_hla(text)
    if upper.startswith(("H2-", "H-2", "I-A", "I-E")):
        return _canonical_h2(text)
    return text


def _mhc_taxon(*alleles: str | None) -> int | None:
    values = [value.upper() for value in alleles if value]
    if any(value.startswith("HLA-") for value in values):
        return HUMAN_TAXON_ID
    if any(value.startswith(("H2-", "I-A", "I-E")) for value in values):
        return MOUSE_TAXON_ID
    # Everything else goes through the shared allele grammar so a Mamu, SLA,
    # BoLA, or RT1 restriction resolves to its own species instead of None.
    for value in values:
        taxon = classify_mhc_allele(value).species_taxon_id
        if taxon is not None:
            return taxon
    return None


def _looks_class_ii(value: str | None) -> bool:
    if not value:
        return False
    upper = value.upper()
    return bool(
        re.match(r"^HLA-D(?:RA|RB|QA|QB|PA|PB)", upper)
        or upper.startswith(("H2-I", "I-A", "I-E"))
        or re.match(r"^H2-(?:A|E)[AB]", upper)
    )


def _is_hla_ii_alpha(value: str | None) -> bool:
    return bool(value and re.match(r"^HLA-D(?:RA|QA|PA)\d?\*", value.upper()))


def _is_hla_ii_beta(value: str | None) -> bool:
    return bool(value and re.match(r"^HLA-D(?:RB|QB|PB)\d?\*", value.upper()))


def _is_mouse_ii_alpha(value: str | None) -> bool:
    return bool(value and re.match(r"^H2-(?:A|E)A", value.upper()))


def _is_mouse_ii_beta(value: str | None) -> bool:
    return bool(value and re.match(r"^H2-(?:A|E)B", value.upper()))


def resolve_mhc_complex(
    mhc_a: object,
    mhc_b: object,
    mhc_class: object,
    *,
    species_hint: object = None,
    mhc_species_taxon_id: int | None = None,
) -> CuratorMHCResolution:
    chain_a = canonical_mhc_allele(mhc_a)
    chain_b = canonical_mhc_allele(mhc_b)
    declared = str(mhc_class or "").strip().upper().replace(" ", "")
    normalized_class = (
        "II"
        if declared in {"II", "MHCII", "CLASSII"}
        else "I"
        if declared in {"I", "MHCI", "CLASSI"}
        else ""
    )
    inferred_class = (
        "II" if _looks_class_ii(chain_a) or _looks_class_ii(chain_b) else "I" if chain_a else ""
    )
    warnings: list[str] = []
    ef_alpha = bool(chain_a and re.fullmatch(r"EF-DRA", chain_a, re.IGNORECASE))
    ef_beta = bool(chain_b and re.fullmatch(r"EF-DRB1", chain_b, re.IGNORECASE))
    ef_reverse = bool(
        chain_a
        and chain_b
        and re.fullmatch(r"EF-DRB1", chain_a, re.IGNORECASE)
        and re.fullmatch(r"EF-DRA", chain_b, re.IGNORECASE)
    )
    if (ef_alpha and ef_beta) or ef_reverse:
        hinted_taxon = species_taxon_id(species_hint)
        taxon_conflict = bool(
            mhc_species_taxon_id is not None
            and hinted_taxon is not None
            and mhc_species_taxon_id != hinted_taxon
        )
        source_species_taxon = None if taxon_conflict else (mhc_species_taxon_id or hinted_taxon)
        alpha, beta = (chain_a, chain_b) if ef_alpha and ef_beta else (chain_b, chain_a)
        if taxon_conflict:
            warnings.append("MHC_SPECIES_EVIDENCE_CONFLICT")
        if normalized_class == "I":
            warnings.append("DECLARED_MHC_CLASS_CONFLICT")
        if source_species_taxon not in {None, 29078}:
            warnings.append("MHC_SPECIES_EVIDENCE_CONFLICT")
        if source_species_taxon == 29078 and normalized_class == "II":
            return CuratorMHCResolution(
                "II",
                "CLASSICAL_MHC_II",
                29078,
                alpha,
                "ALPHA",
                beta,
                "BETA",
                f"{alpha}/{beta}",
                "EXACT_CHAIN_PAIR",
                True,
                tuple(warnings),
            )
        return CuratorMHCResolution(
            "II",
            "CLASSICAL_MHC_II",
            29078 if source_species_taxon == 29078 else None,
            alpha,
            "ALPHA",
            beta,
            "BETA",
            f"{alpha}/{beta}",
            "PARTIAL_MHC_COMPLEX",
            False,
            tuple(warnings),
        )
    # The source's own class label can be stale or copy-pasted across rows
    # (VDJdb has mouse I-A/I-E entries carrying an inherited "MHCI" tag from
    # a neighbouring class-I row). The allele string itself is what actually
    # went into the assay, so when the two disagree the class inferred from
    # the normalized allele wins; the declared label is kept only as a
    # warning breadcrumb, never as the resolved class.
    if normalized_class and inferred_class and normalized_class != inferred_class:
        warnings.append("DECLARED_MHC_CLASS_CONFLICT")

    resolved_class = inferred_class or normalized_class
    family = "CLASSICAL_MHC_II" if resolved_class == "II" else "CLASSICAL_MHC_I"
    taxon_id = _mhc_taxon(chain_a, chain_b)

    if resolved_class == "I":
        complete = bool(chain_a and chain_b == "B2M")
        status = "EXACT_CHAIN_PAIR" if complete else "PARTIAL_MHC_COMPLEX"
        return CuratorMHCResolution(
            "I",
            family,
            taxon_id,
            chain_a,
            "HEAVY" if chain_a else None,
            chain_b,
            "LIGHT_B2M" if chain_b == "B2M" else "SECONDARY" if chain_b else None,
            chain_a,
            status,
            complete,
            tuple(warnings),
        )

    exact_human_pair = _is_hla_ii_alpha(chain_a) and _is_hla_ii_beta(chain_b)
    exact_mouse_pair = _is_mouse_ii_alpha(chain_a) and _is_mouse_ii_beta(chain_b)
    exact_pair = exact_human_pair or exact_mouse_pair
    if exact_pair:
        return CuratorMHCResolution(
            "II",
            family,
            taxon_id,
            chain_a,
            "ALPHA",
            chain_b,
            "BETA",
            f"{chain_a}/{chain_b}",
            "EXACT_CHAIN_PAIR",
            True,
            tuple(warnings),
        )

    # VDJdb commonly repeats a mouse I-A/I-E complex alias in both mhc.a and
    # mhc.b. Preserve it as one alias and never pretend it is two observed chains.
    alias = chain_a or chain_b
    if alias and (alias == chain_b or alias.upper().startswith(("H2-I", "I-A", "I-E"))):
        return CuratorMHCResolution(
            "II",
            family,
            taxon_id,
            alias,
            "COMPLEX_ALIAS",
            None,
            None,
            alias,
            "LOCUS_OR_HAPLOTYPE_ONLY",
            False,
            tuple(warnings),
        )

    return CuratorMHCResolution(
        "II",
        family,
        taxon_id,
        chain_a,
        "ALPHA" if _is_hla_ii_alpha(chain_a) or _is_mouse_ii_alpha(chain_a) else "UNRESOLVED",
        chain_b,
        "BETA" if _is_hla_ii_beta(chain_b) or _is_mouse_ii_beta(chain_b) else "UNRESOLVED",
        "/".join(value for value in (chain_a, chain_b) if value) or None,
        "PARTIAL_MHC_COMPLEX",
        False,
        tuple(warnings),
    )


def resolve_species_context(
    *,
    raw_tcr_species: object,
    mhc_resolution: CuratorMHCResolution,
    host_species: object = None,
    alpha_v: object = None,
    beta_v: object = None,
    construct_context: object = None,
) -> SpeciesContext:
    raw_tcr_taxon = species_taxon_id(raw_tcr_species)
    host_taxon = species_taxon_id(host_species)
    evidence: list[str] = []

    if host_taxon is None:
        host_taxon = raw_tcr_taxon
        if host_taxon is not None:
            evidence.append("HOST_FROM_SOURCE_SPECIES")

    tcr_taxon = raw_tcr_taxon
    if host_taxon == MOUSE_TAXON_ID and _contains_human_v_gene(alpha_v, beta_v):
        tcr_taxon = HUMAN_TAXON_ID
        evidence.append("HUMAN_TCR_V_GENE_IN_MOUSE_HOST")

    mhc_taxon = mhc_resolution.mhc_species_taxon_id
    if host_taxon == MOUSE_TAXON_ID and mhc_taxon == HUMAN_TAXON_ID:
        if tcr_taxon == HUMAN_TAXON_ID:
            experimental_system = "HUMAN_TCR_HUMAN_MHC_TRANSGENIC_MOUSE"
        else:
            experimental_system = "HUMAN_MHC_TRANSGENIC_MOUSE"
        evidence.append("HUMAN_MHC_IN_MOUSE_HOST")
    elif host_taxon == MOUSE_TAXON_ID and tcr_taxon == HUMAN_TAXON_ID:
        experimental_system = "HUMAN_TCR_TRANSGENIC_MOUSE"
    elif tcr_taxon and mhc_taxon and tcr_taxon != mhc_taxon:
        experimental_system = "CROSS_SPECIES"
    else:
        experimental_system = "NATIVE_OR_UNSPECIFIED"

    context_payload: dict[str, Any] = {
        "raw_tcr_species": str(raw_tcr_species or ""),
        "raw_host_species": str(host_species or ""),
    }
    if construct_context not in {None, ""}:
        context_payload["source_construct_context"] = construct_context

    return SpeciesContext(
        tcr_species_taxon_id=tcr_taxon,
        mhc_species_taxon_id=mhc_taxon,
        host_species_taxon_id=host_taxon,
        experimental_system=experimental_system,
        construct_context=json.dumps(context_payload, sort_keys=True, ensure_ascii=True),
        evidence=tuple(evidence),
    )
