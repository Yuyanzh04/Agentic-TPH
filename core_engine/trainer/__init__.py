"""Trainer model catalog, sequence capability routing, and retraining policy."""

from .backends import BACKEND_REGISTRY, ModelBackend, build_hitph_model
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
    EXTERNAL_MODEL_CATALOG,
    MODEL_CATALOG,
    BiologicalScope,
    ModelRoute,
    ModelSpec,
    UnsupportedModelRoute,
    get_external_model_spec,
    get_model_spec,
    route_external_model,
    route_model,
)
from .policy import RetrainContext, RetrainPolicy
from .state import RetrainDecision, RetrainMode, TrainerGraphState

__all__ = [
    "BACKEND_REGISTRY",
    "BiologicalScope",
    "EXTERNAL_MODEL_CATALOG",
    "InputCapabilities",
    "LEGACY_LEVEL_REQUIREMENTS",
    "LegacyLevel",
    "MHCClass",
    "MODEL_CATALOG",
    "ModelBackend",
    "ModelRoute",
    "ModelSpec",
    "RetrainContext",
    "RetrainDecision",
    "RetrainMode",
    "RetrainPolicy",
    "SpeciesGroup",
    "TrainerGraphState",
    "UnsupportedModelRoute",
    "build_hitph_model",
    "get_external_model_spec",
    "get_model_spec",
    "infer_legacy_level",
    "requirements_for_legacy_level",
    "route_external_model",
    "route_model",
]
