"""MHC class / species labelling shared by every Curator channel.

This module is the single authority that answers two questions for one row:

* ``mhc_class``   -- ``"I"`` / ``"II"`` / ``"unknown"``
* ``species``     -- ``"human"`` / ``"mouse"`` / ``"rhesus"`` / ``"swine"`` /
  ``"bovine"`` / ``"rat"`` / ``"other"`` / ``"unknown"``

Evidence priority is deliberate and fixed:

1. the allele string itself (``HLA-A*02:01`` -> human/I, ``HLA-DRB1*04:01`` ->
   human/II, ``H-2Kb`` -> mouse/I, ``I-Ab`` -> mouse/II, ``Mamu-A*01`` ->
   rhesus/I),
2. explicit MHC-class / species wording in the row or article context,
3. nothing.

When neither the allele nor the context resolves an axis the value stays
``"unknown"``.  Nothing in this module ever defaults to human or to class I:
an unresolved row must be visible as unresolved so it can be staged instead of
silently contaminating the canonical human HLA-I channel.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping


MHC_CLASS_I = "I"
MHC_CLASS_II = "II"
MHC_CLASS_UNKNOWN = "unknown"

SPECIES_HUMAN = "human"
SPECIES_MOUSE = "mouse"
SPECIES_UNKNOWN = "unknown"
SPECIES_OTHER = "other"

HUMAN_TAXON_ID = 9606
MOUSE_TAXON_ID = 10090

# Channel names.  ``human_class_i`` is the only canonical destination; every
# other channel is a staging channel that never merges into ``data_records``.
CHANNEL_HUMAN_CLASS_I = "human_class_i"
CHANNEL_HUMAN_CLASS_II = "human_class_ii"
CHANNEL_MOUSE_MHC = "mouse_mhc"
CHANNEL_NONHUMAN_MHC = "nonhuman_mhc"
CHANNEL_UNCLASSIFIED_MHC = "unclassified_mhc"

STAGED_CHANNELS = (
    CHANNEL_HUMAN_CLASS_II,
    CHANNEL_MOUSE_MHC,
    CHANNEL_NONHUMAN_MHC,
    CHANNEL_UNCLASSIFIED_MHC,
)

# Ledger channel name per routing channel.
LEDGER_CHANNEL_BY_ROUTE = {
    CHANNEL_HUMAN_CLASS_II: "human_class_ii_records",
    CHANNEL_MOUSE_MHC: "mouse_mhc_records",
    CHANNEL_NONHUMAN_MHC: "nonhuman_mhc_records",
    CHANNEL_UNCLASSIFIED_MHC: "unclassified_mhc_records",
}

# ``species`` label -> NCBI taxon id.  ``other`` and ``unknown`` have none.
SPECIES_TAXON_ID = {
    SPECIES_HUMAN: HUMAN_TAXON_ID,
    SPECIES_MOUSE: MOUSE_TAXON_ID,
    "rhesus": 9544,
    "cynomolgus": 9541,
    "chimpanzee": 9598,
    "gorilla": 9595,
    "orangutan": 9600,
    "marmoset": 9483,
    "owl_monkey": 9504,
    "sooty_mangabey": 9531,
    "pigtail_macaque": 9545,
    "swine": 9823,
    "bovine": 9913,
    "rat": 10116,
    "sheep": 9940,
    "goat": 9925,
    "horse": 9796,
    "dog": 9615,
    "cat": 9685,
    "chicken": 9031,
    "rabbit": 9986,
    "ferret": 9669,
    "zebrafish": 7955,
    "eptesicus_fuscus": 29078,
}

# ---------------------------------------------------------------------------
# Allele grammar, per naming system.
#
# Each entry is (compiled pattern, species label, mhc class).  Patterns are
# matched against the compacted upper-cased allele text.  ``None`` for the
# class means "this prefix identifies the species but not the class", which is
# then decided by the locus tables below.
# ---------------------------------------------------------------------------

_HUMAN_CLASS_I_LOCI = ("A", "B", "C", "E", "F", "G")
_HUMAN_CLASS_II_LOCI = (
    "DRA",
    "DRB",
    "DQA",
    "DQB",
    "DPA",
    "DPB",
    "DMA",
    "DMB",
    "DOA",
    "DOB",
    "DR",
    "DQ",
    "DP",
)

_HUMAN_CLASS_I = re.compile(r"^HLA-(?P<locus>[ABCEFG])(?:[*]|\d|$)")
_HUMAN_CLASS_II = re.compile(r"^HLA-(?P<locus>D[RQPMO][AB]?\d?)")
# Bare human forms that carry an unambiguous ``*`` allele field.
_BARE_HUMAN_CLASS_I = re.compile(r"^(?P<locus>[ABCEFG])[*]\d{2,3}(?::\d{2,3})*$")
_BARE_HUMAN_CLASS_II = re.compile(r"^(?P<locus>D[RQP][AB]\d?)[*]\d{2,3}(?::\d{2,3})*$")
# Serological class II shorthand printed without a molecular field ("DR4",
# "DQ2", "DR15").  Class I serotypes ("A2", "B27") are deliberately absent:
# a bare letter+digit token is too ambiguous to assert human class I from.
_BARE_HUMAN_CLASS_II_SEROTYPE = re.compile(r"^(?P<locus>D[RQP])(?P<serotype>\d{1,2})$")
_COMPACT_HLA_CLASS_I = re.compile(r"^(?:HLA-)?(?P<locus>[ABCEFG])(?:[*])?(?P<digits>\d{4})$")
_EXPLICIT_HLA_CLASS_I_CONTEXT = re.compile(
    r"(?<![A-Z0-9])HLA[ -]*(?P<locus>[ABCEFG])(?=$|[\s,;:/()*])", re.I
)

_MOUSE_CLASS_I = re.compile(r"^H-?2-?(?P<locus>[KDL])(?:1)?[-^*]?(?P<hap>[A-Z0-9]*)$")
# Non-classical mouse class I loci (Qa-1/Qa-2, TL, M3, CD1d-like are separate).
_MOUSE_NONCLASSICAL_I = re.compile(r"^H-?2-?(?P<locus>Q\d*|T\d*|M\d*)(?:[-^*][A-Z0-9]*)?$")
_MOUSE_CLASS_II_IA = re.compile(r"^(?:H-?2-?)?I-?(?P<locus>[AE])[-^*]?(?P<hap>[A-Z0-9]*)$")
_MOUSE_CLASS_II_CHAIN = re.compile(r"^H-?2-?(?P<locus>(?:A|E)(?:A|B1?))(?:[*][0-9:]+)?$")
_MOUSE_QA1 = re.compile(r"^QA-?[12]")

# Non-human naming systems.  Prefix -> species label.
_SPECIES_PREFIXES: tuple[tuple[str, str], ...] = (
    ("MAMU", "rhesus"),
    ("MAFA", "cynomolgus"),
    ("MANE", "pigtail_macaque"),
    ("MAMU-A", "rhesus"),
    ("PATR", "chimpanzee"),
    ("GOGO", "gorilla"),
    ("POPY", "orangutan"),
    ("CAJA", "marmoset"),
    ("SAOE", "marmoset"),
    ("AOTR", "owl_monkey"),
    ("AONA", "owl_monkey"),
    ("CEAT", "sooty_mangabey"),
    ("SLA", "swine"),
    ("BOLA", "bovine"),
    ("RT1", "rat"),
    ("OVAR", "sheep"),
    ("CHSA", "goat"),
    ("EQCA", "horse"),
    ("ELA", "horse"),
    ("DLA", "dog"),
    ("FLA", "cat"),
    ("ORCU", "rabbit"),
    ("RLA", "rabbit"),
    ("MUPU", "ferret"),
    ("BF", "chicken"),
    ("BL", "chicken"),
    ("GAGA", "chicken"),
    ("MHDA", "zebrafish"),
)

# Class II loci as written per naming system.  Anything else on a recognised
# non-human prefix is treated as class I only when the locus matches the class I
# table; otherwise the class stays unknown.
_NONHUMAN_CLASS_II_LOCI = (
    "DR",
    "DQ",
    "DP",
    "DM",
    "DO",
    "DRA",
    "DRB",
    "DQA",
    "DQB",
    "DPA",
    "DPB",
    "B",
    "BL",
    "II",
)
_NONHUMAN_CLASS_I_LOCI_BY_SPECIES = {
    "swine": ("1", "2", "3", "6", "7", "8", "MHC1", "I"),
    "bovine": ("N", "A", "1", "2", "3", "6", "I"),
    "rat": ("A", "A1", "A2", "CE", "C", "I"),
    "chicken": ("BF", "F", "I"),
    "dog": ("88", "12", "64", "I"),
    "horse": ("A", "1", "2", "3", "I"),
    "sheep": ("N", "I"),
    "cat": ("E", "I"),
}
# Primate systems follow the HLA locus grammar (A/B/C/E/F/G, DR/DQ/DP).
_PRIMATE_SPECIES = frozenset(
    {
        "rhesus",
        "cynomolgus",
        "pigtail_macaque",
        "chimpanzee",
        "gorilla",
        "orangutan",
        "marmoset",
        "owl_monkey",
        "sooty_mangabey",
    }
)

# ---------------------------------------------------------------------------
# Free-text hints (priority 2).  Only used when the allele resolved nothing.
# ---------------------------------------------------------------------------

_CLASS_II_TEXT = re.compile(
    r"(?i)\b(?:MHC|HLA)[\s-]*class[\s-]*(?:II|2)\b|\bclass[\s-]*(?:II|2)[\s-]*restrict|"
    r"\bMHC[\s-]?II\b|\bHLA[\s-]?II\b|\bHLA-D[RQP]\b|\bI-A[bdkqs]\b|\bI-E[bdkqs]\b"
)
_CLASS_I_TEXT = re.compile(
    r"(?i)\b(?:MHC|HLA)[\s-]*class[\s-]*(?:I|1)\b(?!I)|\bclass[\s-]*(?:I|1)[\s-]*restrict|"
    r"\bMHC[\s-]?I\b(?!I)|\bHLA[\s-]?I\b(?!I)|\bHLA-[ABCEFG]\b|\bpHLA\b"
)
_SPECIES_TEXT: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(r"(?i)\b(?:mouse|mice|murine|mus\s+musculus|C57BL|BALB/?c|OT-?[1I]|OT-?II)\b"),
        SPECIES_MOUSE,
    ),
    (re.compile(r"(?i)\b(?:rhesus|macaca\s+mulatta|Mamu)\b"), "rhesus"),
    (re.compile(r"(?i)\b(?:cynomolgus|macaca\s+fascicularis|Mafa)\b"), "cynomolgus"),
    (re.compile(r"(?i)\b(?:chimpanzee|pan\s+troglodytes|Patr)\b"), "chimpanzee"),
    (re.compile(r"(?i)\b(?:swine|porcine|pig|sus\s+scrofa|SLA)\b"), "swine"),
    (re.compile(r"(?i)\b(?:bovine|cattle|cow|bos\s+taurus|BoLA)\b"), "bovine"),
    (re.compile(r"(?i)\b(?:rat|rattus\s+norvegicus|RT1)\b"), "rat"),
    (re.compile(r"(?i)\b(?:ovine|sheep|ovis\s+aries)\b"), "sheep"),
    (re.compile(r"(?i)\b(?:equine|horse|equus\s+caballus)\b"), "horse"),
    (re.compile(r"(?i)\b(?:canine|dog|canis\s+lupus)\b"), "dog"),
    (re.compile(r"(?i)\b(?:feline|cat|felis\s+catus)\b"), "cat"),
    (re.compile(r"(?i)\b(?:chicken|avian|gallus\s+gallus)\b"), "chicken"),
    (re.compile(r"(?i)\beptesicus\s+fuscus\b"), "eptesicus_fuscus"),
    (re.compile(r"(?i)\b(?:human|homo\s+sapiens|patient[- ]derived|HLA)\b"), SPECIES_HUMAN),
)

# Peptide-length windows per class.  Class II peptides are trimmed by the open
# groove and routinely reach 13-25 aa, so the class I window must never be
# applied to a class II row.
PEPTIDE_LENGTH_BOUNDS = {
    MHC_CLASS_I: (7, 15),
    MHC_CLASS_II: (9, 30),
    MHC_CLASS_UNKNOWN: (7, 30),
}


@dataclass(frozen=True, slots=True)
class MHCLabel:
    """Immutable class/species verdict plus the evidence that produced it."""

    mhc_class: str = MHC_CLASS_UNKNOWN
    species: str = SPECIES_UNKNOWN
    species_taxon_id: int | None = None
    locus: str | None = None
    naming_system: str | None = None
    basis: str = "NONE"

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)

    @property
    def is_human_class_i(self) -> bool:
        return self.species == SPECIES_HUMAN and self.mhc_class == MHC_CLASS_I

    @property
    def is_resolved(self) -> bool:
        return self.mhc_class != MHC_CLASS_UNKNOWN and self.species != SPECIES_UNKNOWN


UNRESOLVED = MHCLabel()


def _compact(value: object) -> str:
    text = str(value or "").strip().upper()
    text = (
        text.replace("∗", "*")
        .replace("＊", "*")
        .replace("﹡", "*")
        .replace("：", ":")
        .replace("–", "-")
        .replace("—", "-")
    )
    return re.sub(r"\s+", "", text).rstrip(".,;)")


def explicit_hla_class_i_loci(hints: Iterable[object]) -> dict[str, str]:
    """Return HLA-I loci explicitly written in source text and their first spelling."""
    evidence: dict[str, str] = {}
    for hint in hints:
        for match in _EXPLICIT_HLA_CLASS_I_CONTEXT.finditer(str(hint or "")):
            evidence.setdefault(match.group("locus").upper(), match.group(0))
    return evidence


def canonicalize_contextual_hla_class_i(
    value: object,
    *,
    context_hints: Iterable[object],
) -> str | None:
    """Canonicalize a four-digit HLA-I shorthand only with matching HLA context."""
    match = _COMPACT_HLA_CLASS_I.fullmatch(_compact(value))
    if match is None:
        return None
    locus = match.group("locus")
    if locus not in explicit_hla_class_i_loci(context_hints):
        return None
    digits = match.group("digits")
    return f"HLA-{locus}*{digits[:2]}:{digits[2:]}"


def _species_label(species: str) -> tuple[str, int | None]:
    return species, SPECIES_TAXON_ID.get(species)


def _nonhuman_class(species: str, remainder: str) -> tuple[str, str | None]:
    """Return (mhc_class, locus) for a recognised non-human naming system."""
    locus_text = remainder.lstrip("-")
    # The locus is whatever precedes the allele-field separator.  ``SLA-1*0401``
    # and ``DLA-88*508:01`` carry numeric loci, so a digit must not be stripped.
    upper = locus_text.split("*", 1)[0].split(":", 1)[0].strip("-").upper()
    if not upper:
        upper = locus_text.upper()
    if species in _PRIMATE_SPECIES:
        if upper.startswith(("DR", "DQ", "DP", "DM", "DO")):
            return MHC_CLASS_II, upper
        if upper[:1] in _HUMAN_CLASS_I_LOCI and (len(upper) == 1 or upper[1:].isdigit()):
            return MHC_CLASS_I, upper
        # ``Mamu-AG``/``Mamu-I`` are non-classical class I loci.
        if upper in {"AG", "I", "A1", "A2", "A3", "A4", "A5", "A6", "A7", "B1", "B2"}:
            return MHC_CLASS_I, upper
        return MHC_CLASS_UNKNOWN, upper or None
    if upper.startswith(("DR", "DQ", "DP", "DM", "DO")):
        return MHC_CLASS_II, upper
    if species == "chicken":
        return (MHC_CLASS_II, upper) if upper.startswith("BL") else (MHC_CLASS_I, upper or "BF")
    if species == "rat":
        # RT1-A/RT1-C/RT1-E are class I; RT1-B/RT1-D are class II.
        if upper.startswith(("B", "D", "H")):
            return MHC_CLASS_II, upper
        if upper.startswith(("A", "C", "E", "N")):
            return MHC_CLASS_I, upper
        return MHC_CLASS_UNKNOWN, upper or None
    class_i_loci = _NONHUMAN_CLASS_I_LOCI_BY_SPECIES.get(species, ())
    if upper in class_i_loci:
        return MHC_CLASS_I, upper
    if upper.isdigit() and species in {"swine", "bovine", "dog", "horse"}:
        return MHC_CLASS_I, upper
    return MHC_CLASS_UNKNOWN, upper or None


def classify_mhc_allele(value: object) -> MHCLabel:
    """Classify one MHC allele / restriction string. Never guesses human/I."""

    text = _compact(value)
    if not text:
        return UNRESOLVED
    # Generic placeholders carry class wording but no species.
    if re.fullmatch(r"(?:MHC|HLA)(?:-?CLASS)?-?(?:I|1)$", text):
        return MHCLabel(mhc_class=MHC_CLASS_I, basis="TEXT_PLACEHOLDER")
    if re.fullmatch(r"(?:MHC|HLA)(?:-?CLASS)?-?(?:II|2)$", text):
        return MHCLabel(mhc_class=MHC_CLASS_II, basis="TEXT_PLACEHOLDER")

    normalized = text if text.startswith("HLA-") else text

    match = _HUMAN_CLASS_I.match(normalized)
    if match:
        species, taxon = _species_label(SPECIES_HUMAN)
        return MHCLabel(MHC_CLASS_I, species, taxon, match.group("locus"), "HLA", "ALLELE")
    match = _HUMAN_CLASS_II.match(normalized)
    if match:
        species, taxon = _species_label(SPECIES_HUMAN)
        return MHCLabel(MHC_CLASS_II, species, taxon, match.group("locus"), "HLA", "ALLELE")
    match = _BARE_HUMAN_CLASS_II.match(normalized)
    if match:
        species, taxon = _species_label(SPECIES_HUMAN)
        return MHCLabel(MHC_CLASS_II, species, taxon, match.group("locus"), "HLA", "ALLELE")
    match = _BARE_HUMAN_CLASS_I.match(normalized)
    if match:
        species, taxon = _species_label(SPECIES_HUMAN)
        return MHCLabel(MHC_CLASS_I, species, taxon, match.group("locus"), "HLA", "ALLELE")
    match = _BARE_HUMAN_CLASS_II_SEROTYPE.match(normalized)
    if match:
        species, taxon = _species_label(SPECIES_HUMAN)
        return MHCLabel(
            MHC_CLASS_II,
            species,
            taxon,
            f"{match.group('locus')}{match.group('serotype')}",
            "HLA",
            "ALLELE",
        )

    match = _MOUSE_CLASS_II_CHAIN.match(normalized)
    if match:
        species, taxon = _species_label(SPECIES_MOUSE)
        return MHCLabel(MHC_CLASS_II, species, taxon, match.group("locus"), "H2", "ALLELE")
    match = _MOUSE_CLASS_II_IA.match(normalized)
    if match:
        species, taxon = _species_label(SPECIES_MOUSE)
        locus = f"I-{match.group('locus')}{match.group('hap').lower()}"
        return MHCLabel(MHC_CLASS_II, species, taxon, locus, "H2", "ALLELE")
    match = _MOUSE_CLASS_I.match(normalized)
    if match:
        species, taxon = _species_label(SPECIES_MOUSE)
        locus = f"H2-{match.group('locus')}{match.group('hap').lower()}"
        return MHCLabel(MHC_CLASS_I, species, taxon, locus, "H2", "ALLELE")
    match = _MOUSE_NONCLASSICAL_I.match(normalized)
    if match:
        species, taxon = _species_label(SPECIES_MOUSE)
        return MHCLabel(MHC_CLASS_I, species, taxon, match.group("locus"), "H2", "ALLELE")
    if _MOUSE_QA1.match(normalized):
        species, taxon = _species_label(SPECIES_MOUSE)
        return MHCLabel(MHC_CLASS_I, species, taxon, "Qa", "H2", "ALLELE")

    for prefix, species in _SPECIES_PREFIXES:
        if not normalized.startswith(prefix):
            continue
        remainder = normalized[len(prefix) :]
        if remainder and remainder[0] not in "-*0123456789":
            continue
        mhc_class, locus = _nonhuman_class(species, remainder)
        label, taxon = _species_label(species)
        return MHCLabel(mhc_class, label, taxon, locus, prefix, "ALLELE")

    return UNRESOLVED


def classify_text_hints(hints: Iterable[object]) -> MHCLabel:
    """Second-priority verdict from article/row wording. Partial is allowed."""
    text = "\n".join(str(item) for item in hints if str(item or "").strip())
    if not text:
        return UNRESOLVED
    mhc_class = MHC_CLASS_UNKNOWN
    if _CLASS_II_TEXT.search(text):
        mhc_class = MHC_CLASS_II
    elif _CLASS_I_TEXT.search(text):
        mhc_class = MHC_CLASS_I
    species = SPECIES_UNKNOWN
    for pattern, candidate in _SPECIES_TEXT:
        if pattern.search(text):
            species = candidate
            break
    if mhc_class == MHC_CLASS_UNKNOWN and species == SPECIES_UNKNOWN:
        return UNRESOLVED
    return MHCLabel(
        mhc_class=mhc_class,
        species=species,
        species_taxon_id=SPECIES_TAXON_ID.get(species),
        basis="TEXT_HINT",
    )


_ALLELE_FIELDS = (
    "hla.allele",
    "hla_allele",
    "mhc_allele",
    "mhc.allele",
    "mhc_a",
    "mhc.a",
    "allele",
    "restriction",
    "mhc_restriction",
)
_HINT_FIELDS = (
    "mhc_class",
    "mhc.class",
    "species",
    "organism",
    "host_species",
    "curation_reason",
    "evidence_location",
    "binding_assay",
    "experimental_validation",
    "source_excerpt",
    "source_location",
)


def classify_record(
    record: Mapping[str, Any],
    *,
    text_hints: Iterable[object] = (),
) -> MHCLabel:
    """Label one extracted row, allele first, then row/article wording."""
    payload = dict(record)
    raw_payload = payload.get("raw_payload")
    if isinstance(raw_payload, Mapping):
        payload = {**dict(raw_payload), **payload}

    for field in _ALLELE_FIELDS:
        label = classify_mhc_allele(payload.get(field))
        if label.basis == "ALLELE":
            return label

    # An allele that only says "MHC class II" still fixes the class axis.
    placeholder = UNRESOLVED
    for field in _ALLELE_FIELDS:
        candidate = classify_mhc_allele(payload.get(field))
        if candidate.basis == "TEXT_PLACEHOLDER":
            placeholder = candidate
            break

    hint_values = [payload.get(field) for field in _HINT_FIELDS]
    hint_values.extend(text_hints)
    hinted = classify_text_hints(hint_values)

    mhc_class = (
        placeholder.mhc_class if placeholder.mhc_class != MHC_CLASS_UNKNOWN else hinted.mhc_class
    )
    species = hinted.species
    if mhc_class == MHC_CLASS_UNKNOWN and species == SPECIES_UNKNOWN:
        return UNRESOLVED
    basis = "TEXT_PLACEHOLDER" if placeholder.mhc_class != MHC_CLASS_UNKNOWN else "TEXT_HINT"
    return MHCLabel(
        mhc_class=mhc_class,
        species=species,
        species_taxon_id=SPECIES_TAXON_ID.get(species),
        basis=basis,
    )


def channel_for_label(label: MHCLabel) -> str:
    """Route one labelled row to exactly one channel. Never merges classes."""
    if label.species == SPECIES_HUMAN and label.mhc_class == MHC_CLASS_I:
        return CHANNEL_HUMAN_CLASS_I
    if label.species == SPECIES_HUMAN and label.mhc_class == MHC_CLASS_II:
        return CHANNEL_HUMAN_CLASS_II
    if label.species == SPECIES_MOUSE:
        return CHANNEL_MOUSE_MHC
    if label.species not in {SPECIES_UNKNOWN, SPECIES_HUMAN}:
        return CHANNEL_NONHUMAN_MHC
    return CHANNEL_UNCLASSIFIED_MHC


def channel_for_record(record: Mapping[str, Any], *, text_hints: Iterable[object] = ()) -> str:
    return channel_for_label(classify_record(record, text_hints=text_hints))


def peptide_length_bounds(mhc_class: str | None) -> tuple[int, int]:
    return PEPTIDE_LENGTH_BOUNDS.get(
        str(mhc_class or MHC_CLASS_UNKNOWN), PEPTIDE_LENGTH_BOUNDS[MHC_CLASS_UNKNOWN]
    )


LABEL_FIELDS = (
    "mhc_class",
    "mhc_species",
    "mhc_species_taxon_id",
    "mhc_locus",
    "mhc_label_basis",
    "mhc_channel",
)


def label_payload(label: MHCLabel) -> dict[str, Any]:
    """Flat, persistable label block. Written verbatim into every staged row."""
    return {
        "mhc_class": label.mhc_class,
        "mhc_species": label.species,
        "mhc_species_taxon_id": label.species_taxon_id,
        "mhc_locus": label.locus,
        "mhc_label_basis": label.basis,
        "mhc_naming_system": label.naming_system,
        "mhc_channel": channel_for_label(label),
    }


def annotate_record(
    record: Mapping[str, Any],
    *,
    text_hints: Iterable[object] = (),
) -> dict[str, Any]:
    """Return a copy of ``record`` carrying its class/species label block."""
    label = classify_record(record, text_hints=text_hints)
    return {**dict(record), **label_payload(label)}


_NONHUMAN_BUCKET_RE = re.compile(
    r"(?<![a-z])(?:non[-_\s]?human|mouse|murine|musculus|macaque|macaca|mamu|rhesus|swine|porcine|bovine|rat|h-2|h2)(?![a-z])"
)
_HUMAN_BUCKET_RE = re.compile(r"(?<![a-z])(?:human|homo\s+sapiens|h\.\s*sapiens|hla)(?![a-z])")
_UNKNOWN_BUCKET_TOKENS = frozenset(
    {"unknown", "unspecified", "not reported", "n/a", "na", "not available", "none"}
)

_DOMAIN_PATH_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(r"(?:^|[^a-z])(?:non[-_]?human|mouse|other)[-_](?:mhc[-_])?ii(?:$|[^a-z])"),
        "nonhuman_II",
    ),
    (
        re.compile(
            r"(?:^|[^a-z])human[-_](?:hla|mhc)[-_]ii(?:$|[^a-z])|(?:^|[^a-z])human[-_]ii(?:$|[^a-z])"
        ),
        "human_II",
    ),
    (
        re.compile(r"(?:^|[^a-z])(?:non[-_]?human|mouse|other)[-_](?:mhc[-_])?i(?:$|[^a-z])"),
        "nonhuman_I",
    ),
    (
        re.compile(
            r"(?:^|[^a-z])human[-_](?:hla|mhc)[-_]i(?:$|[^a-z])|(?:^|[^a-z])human[-_]i(?:$|[^a-z])"
        ),
        "human_I",
    ),
)


def normalize_species_bucket(val: Any) -> str:
    """Normalize a species value into ``'human'``, ``'nonhuman'``, or ``'unknown'``."""
    tokens: list[str] = []
    if val is None:
        return "unknown"
    if isinstance(val, Mapping):
        for v in val.values():
            s = str(v or "").strip().lower()
            if s:
                tokens.append(s)
    elif isinstance(val, (list, tuple, set, frozenset)):
        for v in val:
            s = str(v or "").strip().lower()
            if s:
                tokens.append(s)
    else:
        raw_text = str(val).strip().lower()
        if not raw_text or raw_text in _UNKNOWN_BUCKET_TOKENS:
            return "unknown"
        for part in re.split(r"[,;|/]+", raw_text):
            s = part.strip()
            if s:
                tokens.append(s)
    if not tokens or set(tokens) <= _UNKNOWN_BUCKET_TOKENS:
        return "unknown"
    if any(_NONHUMAN_BUCKET_RE.search(t) for t in tokens):
        return "nonhuman"
    if any(_HUMAN_BUCKET_RE.search(t) for t in tokens):
        return "human"
    return "nonhuman"


def infer_domain_from_path(path: Path | str) -> str:
    """Infer MHC domain (``human_I``, ``human_II``, ``nonhuman_I``, ``nonhuman_II``) from path tokens."""
    p = Path(path)
    candidates = [part.lower() for part in p.parts]
    candidates.extend(seg for seg in re.split(r"[/\\.\-]+", str(p).lower()) if seg)
    for pattern, domain in _DOMAIN_PATH_PATTERNS:
        if any(pattern.search(seg) for seg in candidates):
            return domain
    return ""


def normalize_mhc_class(raw: Any) -> str:
    """Normalize an MHC class label into ``'I'``, ``'II'``, or ``'unknown'``."""
    text = str(raw or "").strip().lower()
    if not text or text in _UNKNOWN_BUCKET_TOKENS:
        return "unknown"
    compact = re.sub(r"[^a-z0-9]", "", text.replace("mhc", "").replace("class", ""))
    if compact in {"ii", "2", "2a", "2b", "iia", "iib"}:
        return "II"
    if compact in {"i", "1", "1a", "1b", "ia", "ib"}:
        return "I"
    return "unknown"


def resolve_mhc_domain(
    allele: str = "",
    mhc_class: Any = "",
    mhc_species: Any = "",
) -> str:
    """Resolve canonical MHC domain (``human_I``, ``human_II``, ``nonhuman_I``, ``nonhuman_II``, or ``unknown``)."""
    cls = normalize_mhc_class(mhc_class)
    sp_raw = str(mhc_species or "").strip()
    sp = normalize_species_bucket(sp_raw) if sp_raw else "unknown"
    if (cls == "unknown" or sp == "unknown") and allele:
        tax = classify_mhc_allele(allele)
        if cls == "unknown" and tax.mhc_class in {"I", "II"}:
            cls = str(tax.mhc_class)
        if sp == "unknown" and tax.species and tax.species != "unknown":
            sp = normalize_species_bucket(tax.species)
    if cls not in {"I", "II"}:
        return "unknown"
    if sp == "unknown" and str(allele or "").strip().upper().startswith("HLA-"):
        sp = "human"
    if sp == "unknown":
        return "unknown"
    return f"{'human' if sp == 'human' else 'nonhuman'}_{cls}"


def split_by_channel(
    records: Iterable[Mapping[str, Any]],
) -> dict[str, list[dict[str, Any]]]:
    """Split already-annotated rows into their channels, one row per channel."""
    buckets: dict[str, list[dict[str, Any]]] = {
        CHANNEL_HUMAN_CLASS_I: [],
        CHANNEL_HUMAN_CLASS_II: [],
        CHANNEL_MOUSE_MHC: [],
        CHANNEL_NONHUMAN_MHC: [],
        CHANNEL_UNCLASSIFIED_MHC: [],
    }
    for record in records:
        payload = dict(record)
        channel = str(payload.get("mhc_channel") or "").strip()
        if channel not in buckets:
            channel = channel_for_record(payload)
            payload = {**payload, **label_payload(classify_record(payload))}
        buckets[channel].append(payload)
    return buckets
