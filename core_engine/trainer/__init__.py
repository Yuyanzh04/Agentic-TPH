"""Trainer model catalog, sequence capability routing, and retraining policy."""

from .capabilities import (
    LEGACY_LEVEL_REQUIREMENTS,
    InputCapabilities,
    LegacyLevel,
    MHCClass,
    SpeciesGroup,
    infer_legacy_level,
    requirements_for_legacy_level,
)
from .catalog import (
    MODEL_CATALOG,
    BiologicalScope,
    ModelRoute,
    ModelSpec,
    UnsupportedModelRoute,
    get_model_spec,
    route_model,
)
from .policy import RetrainContext, RetrainPolicy
from .state import RetrainDecision, RetrainMode

__all__ = [
    "BiologicalScope",
    "InputCapabilities",
    "LEGACY_LEVEL_REQUIREMENTS",
    "LegacyLevel",
    "MHCClass",
    "MODEL_CATALOG",
    "ModelRoute",
    "ModelSpec",
    "RetrainContext",
    "RetrainDecision",
    "RetrainMode",
    "RetrainPolicy",
    "SpeciesGroup",
    "UnsupportedModelRoute",
    "get_model_spec",
    "infer_legacy_level",
    "requirements_for_legacy_level",
    "route_model",
]
