"""Canonical biological identity shared by Agentic-TPH modules.

External adapters may translate legacy field names at their boundary. Internal
Curator, Trainer, Prediction, Recommendation, and Structural Modeling code use
these enums and immutable identities directly.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import Enum
from typing import Any, Mapping


class MHCClass(str, Enum):
    I = "I"  # noqa: E741 — MHC class I is the public scientific name.
    CLASS_I = "I"
    II = "II"
    CLASS_II = "II"
    UNKNOWN = "UNKNOWN"


class SpeciesGroup(str, Enum):
    HUMAN = "human"
    MOUSE = "mouse"
    NON_HUMAN = "non_human"


class ChainMode(str, Enum):
    SINGLE_CHAIN = "SINGLE_CHAIN"
    PAIRED_CHAIN = "PAIRED_CHAIN"
    PARTIAL = "PARTIAL"
    UNKNOWN = "UNKNOWN"


class TCRChainRole(str, Enum):
    ALPHA = "ALPHA"
    BETA = "BETA"
    GAMMA = "GAMMA"
    DELTA = "DELTA"
    UNKNOWN = "UNKNOWN"


class MHCChainRole(str, Enum):
    ALPHA = "ALPHA"
    BETA = "BETA"
    BETA2M = "BETA2M"
    SINGLE = "SINGLE"
    UNKNOWN = "UNKNOWN"


def _text(value: object) -> str | None:
    text = str(value).strip() if value is not None else ""
    return text or None


def _sequence(value: object) -> str | None:
    text = _text(value)
    return "".join(text.upper().split()) if text else None


@dataclass(frozen=True, slots=True)
class SpeciesIdentity:
    name: str
    taxon_id: int | None = None

    def __post_init__(self) -> None:
        name = self.name.strip().casefold().replace(" ", "_")
        if not name:
            raise ValueError("species name must not be empty")
        if self.taxon_id is not None and self.taxon_id <= 0:
            raise ValueError("taxon_id must be positive")
        object.__setattr__(self, "name", name)

    @property
    def group(self) -> SpeciesGroup | None:
        if self.name == SpeciesGroup.HUMAN.value:
            return SpeciesGroup.HUMAN
        if self.name == SpeciesGroup.MOUSE.value:
            return SpeciesGroup.MOUSE
        if self.name == "unknown":
            return None
        return SpeciesGroup.NON_HUMAN


@dataclass(frozen=True, slots=True)
class MHCChainIdentity:
    role: MHCChainRole
    allele: str | None = None
    sequence: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "allele", _text(self.allele))
        object.__setattr__(self, "sequence", _sequence(self.sequence))
        if self.allele is None and self.sequence is None:
            raise ValueError("MHC chain requires an allele or sequence")


@dataclass(frozen=True, slots=True)
class TCRChainIdentity:
    role: TCRChainRole
    cdr3: str | None = None
    v_gene: str | None = None
    j_gene: str | None = None
    sequence: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "cdr3", _sequence(self.cdr3))
        object.__setattr__(self, "v_gene", _text(self.v_gene))
        object.__setattr__(self, "j_gene", _text(self.j_gene))
        object.__setattr__(self, "sequence", _sequence(self.sequence))


@dataclass(frozen=True, slots=True)
class PeptideIdentity:
    sequence: str | None
    name: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "sequence", _sequence(self.sequence))
        object.__setattr__(self, "name", _text(self.name))
        if self.sequence is None and self.name is None:
            raise ValueError("peptide requires a sequence or reported name")


@dataclass(frozen=True, slots=True)
class PMHCIdentity:
    species: SpeciesIdentity
    mhc_class: MHCClass
    mhc_chains: tuple[MHCChainIdentity, ...]
    peptide: PeptideIdentity
    raw_mhc_label: str | None = None
    resolution_status: str = "UNRESOLVED"

    def __post_init__(self) -> None:
        object.__setattr__(self, "mhc_class", MHCClass(self.mhc_class))
        object.__setattr__(self, "mhc_chains", tuple(self.mhc_chains))
        object.__setattr__(self, "raw_mhc_label", _text(self.raw_mhc_label))
        object.__setattr__(self, "resolution_status", self.resolution_status.strip().upper())
        roles = [chain.role for chain in self.mhc_chains]
        if len(roles) != len(set(roles)):
            raise ValueError("MHC chain roles must be unique")

    @property
    def chain_mode(self) -> ChainMode:
        biological = [chain for chain in self.mhc_chains if chain.role is not MHCChainRole.BETA2M]
        if len(biological) >= 2:
            return ChainMode.PAIRED_CHAIN
        if len(biological) == 1:
            return ChainMode.SINGLE_CHAIN
        return ChainMode.UNKNOWN

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["mhc_class"] = self.mhc_class.value
        payload["species"]["group"] = (
            self.species.group.value if self.species.group is not None else None
        )
        payload["mhc_chains"] = [
            {**asdict(chain), "role": chain.role.value} for chain in self.mhc_chains
        ]
        payload["chain_mode"] = self.chain_mode.value
        return payload

    @classmethod
    def from_fields(cls, payload: Mapping[str, Any]) -> "PMHCIdentity":
        species = SpeciesIdentity(
            name=str(payload.get("mhc_species") or payload.get("species") or "unknown"),
            taxon_id=(
                int(payload["mhc_species_taxon_id"])
                if payload.get("mhc_species_taxon_id") not in (None, "")
                else None
            ),
        )
        chains: list[MHCChainIdentity] = []
        for role, keys in (
            (MHCChainRole.ALPHA, ("mhc_chain_alpha", "mhc_chain_1_allele")),
            (MHCChainRole.BETA, ("mhc_chain_beta", "mhc_chain_2_allele")),
            (MHCChainRole.BETA2M, ("mhc_beta2m",)),
            (MHCChainRole.SINGLE, ("mhc_single_chain", "mhc_allele")),
        ):
            allele = next(
                (_text(payload.get(key)) for key in keys if _text(payload.get(key))), None
            )
            if allele:
                chains.append(MHCChainIdentity(role=role, allele=allele))
        peptide = PeptideIdentity(
            sequence=payload.get("peptide") or payload.get("peptide_sequence"),
            name=payload.get("peptide_name") or payload.get("peptide_label"),
        )
        return cls(
            species=species,
            mhc_class=MHCClass(str(payload.get("mhc_class") or "UNKNOWN").upper()),
            mhc_chains=tuple(chains),
            peptide=peptide,
            raw_mhc_label=payload.get("mhc_raw_label") or payload.get("mhc_allele"),
            resolution_status=str(payload.get("mhc_resolution_status") or "UNRESOLVED"),
        )


@dataclass(frozen=True, slots=True)
class TCRPMHCIdentity:
    pmhc: PMHCIdentity
    tcr_chains: tuple[TCRChainIdentity, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "tcr_chains", tuple(self.tcr_chains))
        roles = [chain.role for chain in self.tcr_chains]
        if len(roles) != len(set(roles)):
            raise ValueError("TCR chain roles must be unique")


def species_identity(name: str, taxon_id: int | None = None) -> SpeciesIdentity:
    return SpeciesIdentity(name=name, taxon_id=taxon_id)
