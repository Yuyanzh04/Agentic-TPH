"""Biological input capabilities and legacy Hi-TpH compatibility."""

from __future__ import annotations

from dataclasses import dataclass, fields
from enum import Enum
from typing import Mapping

from core_engine.domain.pan_mhc import MHCClass, SpeciesGroup


class LegacyLevel(str, Enum):
    I = "I"  # noqa: E741 — MHC class I is the public scientific name.
    II = "II"
    III = "III"
    IV = "IV"


@dataclass(frozen=True)
class InputCapabilities:
    """Presence of independent biological inputs; no hierarchy is implied."""

    peptide: bool = False
    mhc_alpha: bool = False
    mhc_beta: bool = False
    cdr3a: bool = False
    cdr3b: bool = False
    va: bool = False
    vb: bool = False
    ja: bool = False
    jb: bool = False
    reconstructed_alpha: bool = False
    reconstructed_beta: bool = False

    def names(self) -> frozenset[str]:
        return frozenset(field.name for field in fields(self) if getattr(self, field.name))

    def includes(self, required: "InputCapabilities") -> bool:
        return required.names() <= self.names()


LEGACY_LEVEL_REQUIREMENTS: Mapping[LegacyLevel, InputCapabilities] = {
    LegacyLevel.I: InputCapabilities(peptide=True, cdr3b=True),
    LegacyLevel.II: InputCapabilities(peptide=True, mhc_alpha=True, cdr3b=True),
    LegacyLevel.III: InputCapabilities(peptide=True, mhc_alpha=True, cdr3a=True, cdr3b=True),
    LegacyLevel.IV: InputCapabilities(
        peptide=True,
        mhc_alpha=True,
        cdr3a=True,
        cdr3b=True,
        va=True,
        vb=True,
        ja=True,
        jb=True,
        reconstructed_alpha=True,
        reconstructed_beta=True,
    ),
}


def requirements_for_legacy_level(level: LegacyLevel | str) -> InputCapabilities:
    try:
        normalized = level if isinstance(level, LegacyLevel) else LegacyLevel(level)
    except ValueError as exc:
        raise ValueError(f"Unknown legacy Hi-TpH level: {level!r}") from exc
    return LEGACY_LEVEL_REQUIREMENTS[normalized]


def infer_legacy_level(
    capabilities: InputCapabilities,
    *,
    species_group: SpeciesGroup,
    mhc_class: MHCClass,
    legacy_compatible: bool = False,
) -> LegacyLevel | None:
    """Infer a level only when a caller explicitly requests legacy projection.

    Cross-species MHC class I/II records remain represented by orthogonal capabilities and therefore
    receive no implicit Level I-IV label.
    """

    if not legacy_compatible:
        return None
    if species_group is not SpeciesGroup.HUMAN or mhc_class is not MHCClass.CLASS_I:
        return None
    for level in reversed(tuple(LegacyLevel)):
        if capabilities.includes(LEGACY_LEVEL_REQUIREMENTS[level]):
            return level
    return None
