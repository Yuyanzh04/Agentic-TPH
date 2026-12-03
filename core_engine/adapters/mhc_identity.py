"""Lossless MHC identity parsing shared by release and training consumers."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Any

from core_engine.adapters.mhc_taxonomy import SPECIES_TAXON_ID, classify_mhc_allele

NORMALIZATION_VERSION = "mhc-identity-v2-20261015"
SINGLE_ALLELE = "SINGLE_ALLELE"
PAIR_EXPLICIT = "PAIR_EXPLICIT"
DR_BETA_ONLY = "DR_BETA_ONLY"
PARTIAL = "PARTIAL"
MULTI_CANDIDATE = "MULTI_CANDIDATE"
MIXED_CLASS_OR_SPECIES = "MIXED_CLASS_OR_SPECIES"
UNRESOLVED = "UNRESOLVED"

_HLA_TOKEN = re.compile(
    r"(?<![A-Z0-9])(?:HLA-)?"
    r"(?P<gene>DRA1|DRA|DRB(?:[1-9])?|DQA(?:[12])?|DQB(?:[12])?|"
    r"DPA(?:[12])?|DPB(?:[12])?|DMA|DMB|DOA|DOB|[ABCEFG])"
    r"\*?(?P<fields>(?:\d{4}|\d{1,3}(?::\d{1,3}){0,3}))(?!\d)"
    r"(?P<tail>(?:\s*[A-Z]\d+[A-Z])*(?:[NLSCAQ])?(?:\s+[A-Z]\d+[A-Z])*)",
    re.IGNORECASE,
)
_HLA_ONE_FIELD = re.compile(
    r"(?<![A-Z0-9])(?:HLA-)?"
    r"(?P<gene>DRA1|DRA|DRB(?:[1-9])?|DQA(?:[12])?|DQB(?:[12])?|"
    r"DPA(?:[12])?|DPB(?:[12])?|DMA|DMB|DOA|DOB|[ABCEFG])"
    r"\*?(?P<field>\d{1,3})(?P<expression>[NLSCAQ]?)",
    re.IGNORECASE,
)
_HLA_COMPACT_CLASS_I = re.compile(
    r"^(?:HLA-)?(?P<gene>[ABCEFG])\*?(?P<first>\d{2})(?P<second>\d{2})"
    r"(?P<tail>(?:\s*[A-Z]\d+[A-Z])*(?:[NLSCAQ])?(?:\s+[A-Z]\d+[A-Z])*)$",
    re.IGNORECASE,
)
_MUTATION = re.compile(r"[A-Z]\d+[A-Z]", re.IGNORECASE)
_MOUSE_I = re.compile(r"^H-?2-?([KDL])\^?([A-Z0-9]+)$", re.IGNORECASE)
_MOUSE_II = re.compile(r"^(?:H-?2-?)?I-?([AE])\^?([A-Z0-9]+)$", re.IGNORECASE)
_MOUSE_CHAIN_II = re.compile(r"^(?:H-?2-?)?([AE])([ab]1?)(?:\*([0-9:]+))?$", re.IGNORECASE)
_EPTESICUS_CLASS_II_PAIR = re.compile(
    r"^\s*EF-DRA\s*/\s*EF-DRB1\s*$|^\s*EF-DRB1\s*/\s*EF-DRA\s*$",
    re.IGNORECASE,
)
_ALPHA = {
    "DRA": "DR",
    "DRA1": "DR",
    "DQA1": "DQ",
    "DQA2": "DQ",
    "DPA1": "DP",
    "DPA2": "DP",
    "DMA": "DM",
    "DOA": "DO",
}
_BETA = {
    "DQB1": "DQ",
    "DQB2": "DQ",
    "DPB1": "DP",
    "DPB2": "DP",
    "DMB": "DM",
    "DOB": "DO",
}


def _species_hint_key(value: Any) -> str:
    text = unicodedata.normalize("NFKC", str(value or "")).strip().casefold()
    return re.sub(r"[\s_-]+", " ", text).strip()


_SPECIES_ALIASES = {_species_hint_key(species): species for species in SPECIES_TAXON_ID}
_SPECIES_ALIASES.update({str(taxon_id): species for species, taxon_id in SPECIES_TAXON_ID.items()})
_SPECIES_ALIASES.update(
    {
        _species_hint_key(alias): species
        for alias, species in {
            "homo sapiens": "human",
            "homosapiens": "human",
            "mice": "mouse",
            "murine": "mouse",
            "mus musculus": "mouse",
            "musmusculus": "mouse",
            "rhesus macaque": "rhesus",
            "macaca mulatta": "rhesus",
            "mamu": "rhesus",
            "cynomolgus macaque": "cynomolgus",
            "macaca fascicularis": "cynomolgus",
            "mafa": "cynomolgus",
            "pigtail macaque": "pigtail_macaque",
            "macaca nemestrina": "pigtail_macaque",
            "mane": "pigtail_macaque",
            "pan troglodytes": "chimpanzee",
            "patr": "chimpanzee",
            "gorilla gorilla": "gorilla",
            "gogo": "gorilla",
            "pongo pygmaeus": "orangutan",
            "popy": "orangutan",
            "callithrix jacchus": "marmoset",
            "caja": "marmoset",
            "saoe": "marmoset",
            "aotus nancymaae": "owl_monkey",
            "owl monkey": "owl_monkey",
            "aotr": "owl_monkey",
            "aona": "owl_monkey",
            "cercocebus atys": "sooty_mangabey",
            "ceat": "sooty_mangabey",
            "pig": "swine",
            "porcine": "swine",
            "sus scrofa": "swine",
            "sla": "swine",
            "cattle": "bovine",
            "cow": "bovine",
            "bos taurus": "bovine",
            "bola": "bovine",
            "rattus norvegicus": "rat",
            "rt1": "rat",
            "eptesicus fuscus": "eptesicus_fuscus",
            "eptesicusfuscus": "eptesicus_fuscus",
            "ovis aries": "sheep",
            "ovine": "sheep",
            "ovar": "sheep",
            "capra hircus": "goat",
            "chsa": "goat",
            "equus caballus": "horse",
            "equine": "horse",
            "eqca": "horse",
            "ela": "horse",
            "canis lupus": "dog",
            "canis lupus familiaris": "dog",
            "canine": "dog",
            "dla": "dog",
            "felis catus": "cat",
            "feline": "cat",
            "fla": "cat",
            "gallus gallus": "chicken",
            "avian": "chicken",
            "bf": "chicken",
            "bl": "chicken",
            "gaga": "chicken",
            "oryctolagus cuniculus": "rabbit",
            "rla": "rabbit",
            "orcu": "rabbit",
            "mustela putorius furo": "ferret",
            "mupu": "ferret",
            "danio rerio": "zebrafish",
            "mhda": "zebrafish",
        }.items()
    }
)
_GENERIC_SPECIES_HINTS = frozenset(
    {
        "",
        "unknown",
        "unresolved",
        "unspecified",
        "not specified",
        "not reported",
        "other",
        "none",
        "null",
        "na",
        "n a",
        "n/a",
        "not applicable",
        "nonhuman",
        "non human",
        "nonhuman primate",
        "non human primate",
        "nhp",
        "primate",
        "primates",
        "macaque",
        "monkey",
        "apes",
        "ape",
        "animal",
    }
)


@dataclass(frozen=True, slots=True)
class MHCIdentityResolution:
    raw_label: str | None
    canonical_full: str | None
    two_field_identity: str | None
    status: str
    candidates: tuple[str, ...]
    species: str | None
    mhc_class: str | None
    chain_alpha: str | None
    chain_beta: str | None

    @property
    def is_ambiguous(self) -> bool:
        return self.status in {MULTI_CANDIDATE, MIXED_CLASS_OR_SPECIES}

    @property
    def is_complete(self) -> bool:
        return self.status in {SINGLE_ALLELE, PAIR_EXPLICIT}

    @property
    def is_pseudosequence_eligible(self) -> bool:
        # DR pseudo-sequence tables key by beta because DRA is invariant.
        return self.status in {SINGLE_ALLELE, PAIR_EXPLICIT, DR_BETA_ONLY}

    @property
    def potential_group_identity(self) -> str:
        """Resolution-collapsed split key that keeps expression and mutations."""
        if self.canonical_full:
            return _collapse_for_grouping(self.canonical_full)
        if self.candidates:
            return "CANDIDATES:" + "|".join(sorted(self.candidates))
        return (self.raw_label or "").strip().upper()


@dataclass(frozen=True, slots=True)
class _Token:
    canonical: str
    two_field: str | None
    gene: str | None
    species: str | None
    mhc_class: str | None
    fields: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class _Group:
    canonical: str | None
    two_field: str | None
    status: str
    candidates: tuple[str, ...]
    species: str | None
    mhc_class: str | None
    alpha: str | None
    beta: str | None
    chain_role: str | None = None
    chain_family: str | None = None
    fields: tuple[str, ...] = ()


def _text(value: Any) -> str:
    return unicodedata.normalize("NFKC", str(value)).strip() if value is not None else ""


def _hint_class(value: Any) -> str | None:
    text = re.sub(r"[\s_-]+", "", _text(value).upper()).replace("MHC", "").replace("CLASS", "")
    return "I" if text in {"I", "1"} else "II" if text in {"II", "2"} else None


def _hint_species(value: Any) -> str | None:
    key = _species_hint_key(value)
    if not key or key in _GENERIC_SPECIES_HINTS:
        return None
    return _SPECIES_ALIASES.get(key)


def _chain_role_family(gene: str | None) -> tuple[str | None, str | None]:
    locus = (gene or "").upper()
    for prefix, family in _ALPHA.items():
        if locus == prefix or (prefix.endswith("A") and locus.startswith(prefix)):
            return "alpha", family
    for prefix, family in _BETA.items():
        if locus == prefix or (prefix.endswith("B") and locus.startswith(prefix)):
            return "beta", family
    if locus.startswith("DRB"):
        return "beta", "DR"
    if locus.startswith("DQB"):
        return "beta", "DQ"
    if locus.startswith("DPB"):
        return "beta", "DP"
    return None, None


def _axes(value: str) -> tuple[str | None, str | None]:
    label = classify_mhc_allele(value)
    return (
        label.species if label.species != "unknown" else None,
        label.mhc_class if label.mhc_class in {"I", "II"} else None,
    )


def _human_token(match: re.Match[str]) -> _Token:
    source_gene = match.group("gene").upper()
    gene = "DRA" if source_gene == "DRA1" else source_gene
    fields = tuple(
        field.zfill(2) if len(field) == 1 else field for field in match.group("fields").split(":")
    )
    tail = match.group("tail").upper()
    mutations = "".join(_MUTATION.findall(tail))
    expression = _MUTATION.sub("", tail).strip()
    if expression not in {"", "N", "L", "S", "C", "A", "Q"}:
        expression = ""
    core = f"HLA-{gene}*{':'.join(fields)}{expression}"
    canonical = core + (f" {mutations}" if mutations else "")
    two_field = (
        f"HLA-{gene}*{':'.join(fields[:2])}{expression}" + (f" {mutations}" if mutations else "")
        if len(fields) >= 2
        else None
    )
    cls = "I" if gene in {"A", "B", "C", "E", "F", "G"} else "II"
    # Keep the observed DRA1 alias in the parser metadata so its explicit
    # appearance cannot be upgraded to a complete DR molecule. The public
    # canonical label still normalizes the locus to HLA-DRA.
    return _Token(canonical, two_field, source_gene, "human", cls, fields)


def _mouse_token(value: str) -> _Token | None:
    text = value.strip().replace(" ", "")
    match = _MOUSE_I.fullmatch(text)
    if match:
        locus, hap = match.groups()
        canonical = f"H-2-{locus.upper()}{hap.lower()}"
        label = classify_mhc_allele(canonical)
        return _Token(canonical, canonical, label.locus, "mouse", "I")
    match = _MOUSE_II.fullmatch(text)
    if match:
        locus, hap = match.groups()
        canonical = f"H-2-I{locus.upper()}{hap[0].lower()}{hap[1:].lower()}"
        label = classify_mhc_allele(canonical)
        return _Token(canonical, canonical, label.locus, "mouse", "II")
    return None


def _mouse_chain_token(value: str) -> _Token | None:
    match = _MOUSE_CHAIN_II.fullmatch(value.strip().replace(" ", ""))
    if not match:
        return None
    family, chain, allele = match.groups()
    family = family.upper()
    chain = chain[0].lower() + chain[1:]
    fields = (
        tuple(field.zfill(2) if len(field) == 1 else field for field in allele.split(":"))
        if allele
        else ()
    )
    canonical = f"H2-{family}{chain}" + (f"*{':'.join(fields)}" if fields else "")
    two_field = f"H2-{family}{chain}*{':'.join(fields[:2])}" if len(fields) >= 2 else None
    role = "ALPHA" if chain.startswith("a") else "BETA"
    gene = f"H2_{family}_{role}"
    return _Token(canonical, two_field, gene, "mouse", "II", fields)


def _other_token(value: str) -> _Token | None:
    text = value.strip()
    label = classify_mhc_allele(text)
    species = label.species if label.species != "unknown" else None
    cls = label.mhc_class if label.mhc_class in {"I", "II"} else None
    if species is None and cls is None:
        return None
    # Non-human naming systems lack HLA's field grammar; preserve their label.
    canonical = text
    if text[:4].upper() in {"MAMU", "MAFA", "MANE", "PATR", "GOGO"}:
        canonical = text[:4].upper() + text[4:]
    fields: tuple[str, ...] = ()
    two_field = canonical
    match = re.fullmatch(
        r"(?P<prefix>[^*\s]+)\*"
        r"(?P<fields>\d{1,4}(?::\d{1,3}){0,3})"
        r"(?P<expression>[NLSCAQ]?)"
        r"(?:\s*(?P<mutations>[A-Z]\d+[A-Z](?:\s+[A-Z]\d+[A-Z])*))?",
        canonical,
        re.IGNORECASE,
    )
    if "*" in canonical and match is None:
        return None
    if match:
        fields = tuple(
            field.zfill(2) if len(field) == 1 else field
            for field in match.group("fields").split(":")
        )
        expression = match.group("expression").upper()
        mutations = " ".join(_MUTATION.findall(match.group("mutations") or ""))
        prefix = match.group("prefix")
        suffix = f" {mutations}" if mutations else ""
        canonical = prefix + "*" + ":".join(fields) + expression + suffix
        two_field = (
            prefix + "*" + ":".join(fields[:2]) + expression + suffix
            if len(fields) >= 2
            else canonical
        )
    gene = label.locus
    role, _family = _chain_role_family(gene) if cls == "II" else (None, None)
    if role and len(fields) < 2:
        two_field = None
    return _Token(canonical, two_field, gene, species, cls, fields)


def _parse_group(value: str) -> _Group:
    text = re.sub(r"(?i)\bHLA/", "", value.strip())
    text = re.sub(r"(?i)\bMOUSE/", "", text)

    compact = _HLA_COMPACT_CLASS_I.fullmatch(text)
    if compact:
        text = (
            f"HLA-{compact.group('gene').upper()}*{compact.group('first')}:{compact.group('second')}"
            f"{compact.group('tail')}"
        )

    mouse_chain_parts = [_mouse_chain_token(part) for part in text.split("/") if part.strip()]
    if mouse_chain_parts and all(mouse_chain_parts):
        tokens: list[_Token] = [token for token in mouse_chain_parts if token is not None]
    else:
        # Recognized non-human prefixes such as MAMU-A1 contain an A1 token
        # resembling a human class-I locus. Resolve their naming system first.
        atomic = (_mouse_token(text) or _other_token(text)) if "/" not in text else None
        if atomic is not None and atomic.species != "human":
            chain = atomic.canonical
            role, family = (
                _chain_role_family(atomic.gene) if atomic.mhc_class == "II" else (None, None)
            )
            if atomic.mhc_class == "I":
                # Non-human class-I labels identify the alpha-chain sequence
                # used by downstream pseudo-sequence consumers.
                status, alpha, beta = SINGLE_ALLELE, chain, None
            elif atomic.mhc_class == "II" and (
                atomic.gene
                and atomic.gene.startswith("H2_")
                or atomic.species == "mouse"
                and atomic.canonical.startswith("H-2-I")
            ):
                # H-2-IAg7/H-2-IEk are molecule names, not chain alleles.
                status, alpha, beta = SINGLE_ALLELE, None, None
            elif atomic.mhc_class == "II":
                status = PARTIAL
                alpha = chain if role == "alpha" else None
                beta = chain if role == "beta" else None
            else:
                status, alpha, beta = UNRESOLVED, None, None
            return _Group(
                chain,
                atomic.two_field,
                status,
                (chain,),
                atomic.species,
                atomic.mhc_class,
                alpha,
                beta,
                role,
                family,
                atomic.fields,
            )

        # A human allele combined with an explicit mouse/non-human allele is
        # mixed evidence; parse sides independently and never reinterpret it as
        # an alpha/beta pair.
        if "/" in text:
            parts = [_parse_group(part) for part in text.split("/") if part.strip()]
            has_nonhuman = any(group.species not in {None, "human"} for group in parts)
            if has_nonhuman:
                part_species = {group.species for group in parts if group.species}
                part_classes = {group.mhc_class for group in parts if group.mhc_class}
                candidates = tuple(dict.fromkeys(c for group in parts for c in group.candidates))
                if len(part_species) > 1 or len(part_classes) > 1:
                    return _Group(
                        None, None, MIXED_CLASS_OR_SPECIES, candidates, None, None, None, None
                    )
                if any(group.status == UNRESOLVED for group in parts):
                    return _Group(
                        None,
                        None,
                        UNRESOLVED,
                        candidates,
                        next(iter(part_species), None),
                        next(iter(part_classes), None),
                        None,
                        None,
                    )
                if (
                    len(parts) == 2
                    and len(part_species) == 1
                    and len(part_classes) == 1
                    and next(iter(part_classes)) == "II"
                ):
                    alphas = [group for group in parts if group.chain_role == "alpha"]
                    betas = [group for group in parts if group.chain_role == "beta"]
                    if len(alphas) == 1 and len(betas) == 1:
                        alpha, beta = alphas[0], betas[0]
                        if alpha.chain_family and alpha.chain_family == beta.chain_family:
                            canonical = f"{alpha.canonical}/{beta.canonical}"
                            complete = len(alpha.fields) >= 2 and len(beta.fields) >= 2
                            key = (
                                f"{alpha.two_field}/{beta.two_field}"
                                if complete and alpha.two_field and beta.two_field
                                else None
                            )
                            return _Group(
                                canonical,
                                key,
                                PAIR_EXPLICIT if complete else PARTIAL,
                                (canonical,),
                                next(iter(part_species)),
                                "II",
                                alpha.canonical,
                                beta.canonical,
                            )
                        if alpha.chain_family or beta.chain_family:
                            return _Group(
                                None,
                                None,
                                MIXED_CLASS_OR_SPECIES,
                                candidates,
                                next(iter(part_species)),
                                "II",
                                None,
                                None,
                            )
                return _Group(
                    None,
                    None,
                    MULTI_CANDIDATE,
                    candidates,
                    next(iter(part_species), None),
                    next(iter(part_classes), None),
                    None,
                    None,
                )

        matches = list(_HLA_TOKEN.finditer(text))
        unsupported_compact_class_ii = [
            match
            for match in matches
            if ":" not in match.group("fields")
            and len(match.group("fields")) == 4
            and match.group("gene").upper() not in {"A", "B", "C", "E", "F", "G"}
        ]
        if unsupported_compact_class_ii:
            candidates = tuple(
                dict.fromkeys(
                    f"HLA-{match.group('gene').upper()}*{match.group('fields')}"
                    for match in unsupported_compact_class_ii
                )
            )
            return _Group(None, None, UNRESOLVED, candidates, "human", "II", None, None)
        tokens = []
    if tokens:
        pass
    elif matches:
        residue = list(text)
        for match in matches:
            tokens.append(_human_token(match))
            for i in range(match.start(), match.end()):
                residue[i] = " "
        if re.sub(r"[\s,/;|()+-]", "", "".join(residue)):
            return _Group(
                None,
                None,
                UNRESOLVED,
                tuple(t.canonical for t in tokens),
                "human",
                None,
                None,
                None,
            )
    else:
        one = _HLA_ONE_FIELD.fullmatch(text)
        if one:
            gene, field = one.group("gene").upper(), one.group("field").zfill(2)
            expr = one.group("expression").upper()
            cls = "I" if gene in {"A", "B", "C", "E", "F", "G"} else "II"
            tokens = [_Token(f"HLA-{gene}*{field}{expr}", None, gene, "human", cls, (field,))]
        else:
            token = _mouse_token(text) or _other_token(text)
            if token is None:
                return _Group(None, None, UNRESOLVED, (), None, None, None, None)
            tokens = [token]

    # Repeated exact chain labels are redundant; do not count them twice.
    unique: list[_Token] = []
    seen: set[str] = set()
    for token in tokens:
        if token.canonical not in seen:
            unique.append(token)
            seen.add(token.canonical)
    tokens = unique

    axes = {(t.species, t.mhc_class) for t in tokens if t.species or t.mhc_class}
    if len(axes) > 1:
        return _Group(
            None,
            None,
            MIXED_CLASS_OR_SPECIES,
            tuple(t.canonical for t in tokens),
            None,
            None,
            None,
            None,
        )
    species = next((t.species for t in tokens if t.species), None)
    cls = next((t.mhc_class for t in tokens if t.mhc_class), None)

    if len(tokens) == 1:
        token = tokens[0]
        gene = token.gene or ""
        if token.species == "human" and token.mhc_class == "I":
            status = SINGLE_ALLELE if len(token.fields) >= 2 else PARTIAL
        elif token.species == "human" and token.mhc_class == "II":
            if gene.startswith("DRB"):
                status = DR_BETA_ONLY if len(token.fields) >= 2 else PARTIAL
            elif gene in _ALPHA or gene in _BETA:
                status = PARTIAL
            else:
                status = SINGLE_ALLELE if len(token.fields) >= 2 else PARTIAL
        elif gene.startswith("H2_"):
            status = PARTIAL
        elif token.species is not None and token.mhc_class is not None:
            status = SINGLE_ALLELE
        else:
            status = UNRESOLVED
        alpha = (
            token.canonical
            if token.mhc_class == "I" or gene in _ALPHA or gene.endswith("_ALPHA")
            else None
        )
        beta = (
            token.canonical
            if token.mhc_class == "II"
            and (gene in _BETA or gene.startswith("DRB") or gene.endswith("_BETA"))
            else None
        )
        return _Group(
            token.canonical, token.two_field, status, (token.canonical,), species, cls, alpha, beta
        )

    if all(t.species == "human" and t.mhc_class == "II" for t in tokens):
        alphas = [t for t in tokens if t.gene in _ALPHA]
        betas = [t for t in tokens if t.gene in _BETA or (t.gene or "").startswith("DRB")]
        if len(tokens) == 2 and len(alphas) == 1 and len(betas) == 1:
            alpha, beta = alphas[0], betas[0]
            alpha_family = _ALPHA[alpha.gene]
            beta_family = "DR" if beta.gene.startswith("DRB") else _BETA[beta.gene]
            if alpha_family == beta_family:
                canonical = f"{alpha.canonical}/{beta.canonical}"
                key = (
                    f"{alpha.two_field}/{beta.two_field}"
                    if alpha.two_field and beta.two_field
                    else None
                )
                status = (
                    PAIR_EXPLICIT if len(alpha.fields) >= 2 and len(beta.fields) >= 2 else PARTIAL
                )
                return _Group(
                    canonical,
                    key,
                    status,
                    (canonical,),
                    "human",
                    "II",
                    alpha.canonical,
                    beta.canonical,
                )
            return _Group(
                None,
                None,
                MIXED_CLASS_OR_SPECIES,
                tuple(t.canonical for t in tokens),
                "human",
                "II",
                None,
                None,
            )
        if len(alphas) > 1 or len(betas) > 1:
            return _Group(
                None,
                None,
                MULTI_CANDIDATE,
                tuple(t.canonical for t in tokens),
                "human",
                "II",
                None,
                None,
            )
        return _Group(
            None, None, PARTIAL, tuple(t.canonical for t in tokens), "human", "II", None, None
        )

    if all(
        t.species == "mouse" and t.mhc_class == "II" and (t.gene or "").startswith("H2_")
        for t in tokens
    ):
        alphas = [t for t in tokens if t.gene.endswith("_ALPHA")]
        betas = [t for t in tokens if t.gene.endswith("_BETA")]
        if len(tokens) == 2 and len(alphas) == 1 and len(betas) == 1:
            alpha, beta = alphas[0], betas[0]
            if alpha.gene.split("_")[1] == beta.gene.split("_")[1]:
                canonical = f"{alpha.canonical}/{beta.canonical}"
                complete = len(alpha.fields) >= 2 and len(beta.fields) >= 2
                key = (
                    f"{alpha.two_field}/{beta.two_field}"
                    if complete and alpha.two_field and beta.two_field
                    else None
                )
                return _Group(
                    canonical,
                    key,
                    PAIR_EXPLICIT if complete else PARTIAL,
                    (canonical,),
                    "mouse",
                    "II",
                    alpha.canonical,
                    beta.canonical,
                )
            return _Group(
                None,
                None,
                MIXED_CLASS_OR_SPECIES,
                tuple(t.canonical for t in tokens),
                "mouse",
                "II",
                None,
                None,
            )
        if len(alphas) > 1 or len(betas) > 1:
            return _Group(
                None,
                None,
                MULTI_CANDIDATE,
                tuple(t.canonical for t in tokens),
                "mouse",
                "II",
                None,
                None,
            )
        return _Group(
            None, None, PARTIAL, tuple(t.canonical for t in tokens), "mouse", "II", None, None
        )

    if len(tokens) > 1:
        return _Group(
            None,
            None,
            MULTI_CANDIDATE,
            tuple(t.canonical for t in tokens),
            species,
            cls,
            None,
            None,
        )
    return _Group(None, None, UNRESOLVED, (), species, cls, None, None)


def _collapse_for_grouping(value: str) -> str:
    """Collapse excess HLA fields while preserving expression and mutation labels."""
    matches = list(_HLA_TOKEN.finditer(value))
    if not matches:
        return value
    result = value
    for match in reversed(matches):
        fields = match.group("fields").split(":")
        if len(fields) <= 2:
            continue
        tail = match.group("tail")
        replacement = (
            ("HLA-" if value[match.start() : match.end()].upper().startswith("HLA-") else "")
            + match.group("gene").upper()
            + "*"
            + ":".join(fields[:2])
            + tail
        )
        result = result[: match.start()] + replacement + result[match.end() :]
    return result


def normalize_mhc_identity(
    raw: Any, *, species_hint: Any = None, class_hint: Any = None
) -> MHCIdentityResolution:
    """Normalize one MHC label without guessing absent chains or choosing candidates.

    Full HLA field depth, expression suffixes, and point mutations remain in
    canonical_full. two_field_identity is a separate statistical key. A slash
    is a pair separator only for an explicit same-family class-II pair;
    commas always separate candidate groups.
    """
    raw_label = str(raw) if raw is not None else None
    hint_species, hint_class = _hint_species(species_hint), _hint_class(class_hint)
    if raw_label is None or not _text(raw):
        return MHCIdentityResolution(
            None,
            None,
            None,
            UNRESOLVED,
            (),
            hint_species,
            hint_class,
            None,
            None,
        )
    normalized = _text(raw).replace("∗", "*").replace("＊", "*").replace("：", ":")
    normalized = normalized.replace("–", "-").replace("—", "-")
    if _EPTESICUS_CLASS_II_PAIR.fullmatch(normalized):
        pair = "EF-DRA/EF-DRB1"
        if hint_species not in {None, "eptesicus_fuscus"} or hint_class not in {None, "II"}:
            return MHCIdentityResolution(
                raw_label, None, None, MIXED_CLASS_OR_SPECIES, (), None, None, None, None
            )
        if hint_species == "eptesicus_fuscus" and hint_class == "II":
            return MHCIdentityResolution(
                raw_label,
                pair,
                None,
                PAIR_EXPLICIT,
                (pair,),
                hint_species,
                hint_class,
                "EF-DRA",
                "EF-DRB1",
            )
        # EF-prefixed chains are not HLA alleles. Without both source species
        # and class evidence, retain no human candidate and do not infer bat.
        return MHCIdentityResolution(
            raw_label, None, None, UNRESOLVED, (), hint_species, hint_class, None, None
        )
    groups = [part.strip() for part in re.split(r"[,;]", normalized) if part.strip()]
    parsed = [_parse_group(part) for part in groups]
    candidates = tuple(dict.fromkeys(c for group in parsed for c in group.candidates))
    species_values = {g.species for g in parsed if g.species}
    class_values = {g.mhc_class for g in parsed if g.mhc_class}

    if hint_species and species_values and hint_species not in species_values:
        return MHCIdentityResolution(
            raw_label, None, None, MIXED_CLASS_OR_SPECIES, candidates, None, None, None, None
        )
    if hint_class and class_values and hint_class not in class_values:
        return MHCIdentityResolution(
            raw_label, None, None, MIXED_CLASS_OR_SPECIES, candidates, None, None, None, None
        )
    if (
        len(species_values) > 1
        or len(class_values) > 1
        or any(g.status == MIXED_CLASS_OR_SPECIES for g in parsed)
    ):
        return MHCIdentityResolution(
            raw_label, None, None, MIXED_CLASS_OR_SPECIES, candidates, None, None, None, None
        )

    if any(g.status == UNRESOLVED for g in parsed):
        return MHCIdentityResolution(
            raw_label,
            None,
            None,
            UNRESOLVED,
            candidates,
            next(iter(species_values)) if len(species_values) == 1 else hint_species,
            next(iter(class_values)) if len(class_values) == 1 else hint_class,
            None,
            None,
        )

    resolved_groups = [g for g in parsed if g.status != UNRESOLVED]
    if len(resolved_groups) > 1:
        identities = {g.canonical for g in resolved_groups}
        if len(identities) != 1 or any(g.canonical is None for g in resolved_groups):
            return MHCIdentityResolution(
                raw_label,
                None,
                None,
                MULTI_CANDIDATE,
                candidates,
                next(iter(species_values)) if len(species_values) == 1 else hint_species,
                next(iter(class_values)) if len(class_values) == 1 else hint_class,
                None,
                None,
            )
        parsed = [resolved_groups[0]]
    if not parsed:
        return MHCIdentityResolution(
            raw_label, None, None, UNRESOLVED, (), hint_species, hint_class, None, None
        )
    group = parsed[0]
    if group.status == UNRESOLVED:
        return MHCIdentityResolution(
            raw_label,
            None,
            None,
            UNRESOLVED,
            group.candidates,
            hint_species,
            hint_class,
            None,
            None,
        )
    if group.status == MIXED_CLASS_OR_SPECIES:
        return MHCIdentityResolution(
            raw_label, None, None, MIXED_CLASS_OR_SPECIES, group.candidates, None, None, None, None
        )
    return MHCIdentityResolution(
        raw_label,
        group.canonical,
        group.two_field,
        group.status,
        group.candidates,
        group.species or hint_species,
        group.mhc_class or hint_class,
        group.alpha,
        group.beta,
    )
