"""Formal Trainer model catalog and biological routing checks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

from .capabilities import (
    InputCapabilities,
    LegacyLevel,
    MHCClass,
    SpeciesGroup,
    requirements_for_legacy_level,
)


class UnsupportedModelRoute(ValueError):
    """Raised when a model cannot serve the requested biological scope."""


@dataclass(frozen=True)
class BiologicalScope:
    species_groups: frozenset[SpeciesGroup]
    mhc_classes: frozenset[MHCClass]
    mhc_system: str


@dataclass(frozen=True)
class ModelSpec:
    name: str
    backend: str
    supported_legacy_levels: frozenset[LegacyLevel]
    supported_capabilities: InputCapabilities
    biological_scope: BiologicalScope


@dataclass(frozen=True)
class ModelRoute:
    model: ModelSpec
    capabilities: InputCapabilities
    species_group: SpeciesGroup
    mhc_class: MHCClass
    legacy_level: LegacyLevel | None = None


_ALL_CAPABILITIES = InputCapabilities(
    peptide=True,
    mhc_alpha=True,
    mhc_beta=True,
    cdr3a=True,
    cdr3b=True,
    va=True,
    vb=True,
    ja=True,
    jb=True,
    reconstructed_alpha=True,
    reconstructed_beta=True,
)
_LEGACY_LEVELS = frozenset(LegacyLevel)
# The nine Hi-TpH backbones are general protein language models: the tokenizer
# is the standard amino-acid vocabulary and nothing in the backbone is HLA
# specific.  Any MHC that resolves to the shared 34-residue pseudo-sequence
# slot (class I heavy chain, or class II 15 alpha + 19 beta) is readable, so
# the declared scope spans human and non-human MHC classes I and II.  The legacy Level I-IV
# labels stay human/HLA-I only; that restriction is enforced in route_model.
_HITPH_SCOPE = BiologicalScope(
    species_groups=frozenset({SpeciesGroup.HUMAN, SpeciesGroup.MOUSE, SpeciesGroup.NON_HUMAN}),
    mhc_classes=frozenset({MHCClass.CLASS_I, MHCClass.CLASS_II}),
    mhc_system="MHC",
)


def _spec(name: str, backend: str) -> ModelSpec:
    return ModelSpec(
        name=name,
        backend=backend,
        supported_legacy_levels=_LEGACY_LEVELS,
        supported_capabilities=_ALL_CAPABILITIES,
        biological_scope=_HITPH_SCOPE,
    )


MODEL_CATALOG: Mapping[str, ModelSpec] = {
    name: _spec(name, backend)
    for name, backend in (
        ("esm2-8M", "esm2"),
        ("esm2-35M", "esm2"),
        ("esm2-150M", "esm2"),
        ("esm2-650M", "esm2"),
        ("tape", "tape"),
        ("protbert", "protbert"),
        ("AMPLIFY-120M-base", "amplify"),
        ("AMPLIFY-120M", "amplify"),
        ("AMPLIFY-350M", "amplify"),
    )
}


EXTERNAL_MODEL_CATALOG: Mapping[str, ModelSpec] = {
    "pmtnet-omni": ModelSpec(
        name="pmtnet-omni",
        backend="pmtnet_omni_external",
        supported_legacy_levels=frozenset(),
        supported_capabilities=InputCapabilities(
            peptide=True,
            mhc_alpha=True,
            mhc_beta=True,
            cdr3a=True,
            cdr3b=True,
            va=True,
            vb=True,
        ),
        biological_scope=BiologicalScope(
            species_groups=frozenset({SpeciesGroup.HUMAN, SpeciesGroup.MOUSE}),
            mhc_classes=frozenset({MHCClass.CLASS_I, MHCClass.CLASS_II}),
            mhc_system="MHC",
        ),
    ),
    "tulip-tcr": ModelSpec(
        name="tulip-tcr",
        backend="tulip_local",
        supported_legacy_levels=frozenset(),
        supported_capabilities=InputCapabilities(
            peptide=True,
            mhc_alpha=True,
            cdr3a=True,
            cdr3b=True,
        ),
        biological_scope=BiologicalScope(
            species_groups=frozenset({SpeciesGroup.HUMAN}),
            mhc_classes=frozenset({MHCClass.CLASS_I}),
            mhc_system="HLA",
        ),
    ),
}


_EXTERNAL_REQUIRED_CAPABILITIES: Mapping[str, InputCapabilities] = {
    "pmtnet-omni": InputCapabilities(
        peptide=True,
        mhc_alpha=True,
        cdr3a=True,
        cdr3b=True,
        va=True,
        vb=True,
    ),
    "tulip-tcr": InputCapabilities(
        peptide=True,
        mhc_alpha=True,
        cdr3a=True,
        cdr3b=True,
    ),
}


def get_model_spec(name: str) -> ModelSpec:
    try:
        return MODEL_CATALOG[name]
    except KeyError as exc:
        available = ", ".join(MODEL_CATALOG)
        raise KeyError(f"Unknown Trainer model {name!r}; available: {available}") from exc


def get_external_model_spec(name: str) -> ModelSpec:
    try:
        return EXTERNAL_MODEL_CATALOG[name]
    except KeyError as exc:
        available = ", ".join(EXTERNAL_MODEL_CATALOG)
        raise KeyError(f"Unknown external Trainer model {name!r}; available: {available}") from exc


def route_external_model(
    name: str,
    *,
    capabilities: InputCapabilities,
    species_group: SpeciesGroup,
    mhc_class: MHCClass,
) -> ModelRoute:
    spec = get_external_model_spec(name)
    scope = spec.biological_scope
    if species_group not in scope.species_groups:
        scope_description = (
            "human and mouse"
            if scope.species_groups == frozenset({SpeciesGroup.HUMAN, SpeciesGroup.MOUSE})
            else "human only"
        )
        raise UnsupportedModelRoute(
            f"{name} does not support species_group={species_group.value}; "
            f"the released interface supports {scope_description}"
        )
    if mhc_class not in scope.mhc_classes:
        raise UnsupportedModelRoute(f"{name} does not support mhc_class={mhc_class.value}")
    required = _EXTERNAL_REQUIRED_CAPABILITIES[name]
    if not capabilities.includes(required):
        missing = sorted(required.names() - capabilities.names())
        raise UnsupportedModelRoute(
            f"{name} cannot route {mhc_class.value}; missing capabilities: {', '.join(missing)}"
        )
    # Richer records are accepted: fields not consumed by this backend (for
    # example J genes) remain available to other Trainer targets.
    return ModelRoute(spec, capabilities, species_group, mhc_class, None)


def route_model(
    name: str,
    *,
    capabilities: InputCapabilities,
    species_group: SpeciesGroup,
    mhc_class: MHCClass,
    legacy_level: LegacyLevel | None = None,
) -> ModelRoute:
    spec = get_model_spec(name)
    scope = spec.biological_scope
    scope_description = "human and non-human MHC classes I and II"
    if species_group not in scope.species_groups:
        raise UnsupportedModelRoute(
            f"{name} does not support species_group={species_group.value}; "
            f"current scope is {scope_description}"
        )
    if mhc_class not in scope.mhc_classes:
        raise UnsupportedModelRoute(
            f"{name} does not support mhc_class={mhc_class.value}; "
            f"current scope is {scope_description}"
        )
    if legacy_level is not None:
        # Level I-IV is a human HLA-I projection of the capability set; a
        # Cross-domain MHC route carries capabilities only and never a Level label.
        if species_group is not SpeciesGroup.HUMAN or mhc_class is not MHCClass.CLASS_I:
            raise UnsupportedModelRoute(
                f"legacy Level {legacy_level.value} is defined for human class I only; "
                f"route species_group={species_group.value}, "
                f"mhc_class={mhc_class.value} by capabilities instead"
            )
        if legacy_level not in spec.supported_legacy_levels:
            raise UnsupportedModelRoute(
                f"{name} does not support legacy Level {legacy_level.value}"
            )
        required = requirements_for_legacy_level(legacy_level)
        if not capabilities.includes(required):
            missing = sorted(required.names() - capabilities.names())
            raise UnsupportedModelRoute(
                f"{name} cannot route legacy Level {legacy_level.value}; "
                f"missing capabilities: {', '.join(missing)}"
            )
    unsupported = capabilities.names() - spec.supported_capabilities.names()
    if unsupported:
        raise UnsupportedModelRoute(
            f"{name} does not support capabilities: {', '.join(sorted(unsupported))}"
        )
    return ModelRoute(spec, capabilities, species_group, mhc_class, legacy_level)
