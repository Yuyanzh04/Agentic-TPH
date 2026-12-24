"""Curator source utilities across human and non-human MHC classes I and II."""

from .nomenclature import (
    CuratorMHCResolution,
    SpeciesContext,
    resolve_mhc_complex,
    resolve_species_context,
)

MHCResolution = CuratorMHCResolution

__all__ = [
    "CuratorMHCResolution",
    "MHCResolution",
    "SpeciesContext",
    "resolve_mhc_complex",
    "resolve_species_context",
]
