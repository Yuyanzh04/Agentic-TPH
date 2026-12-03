from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Protocol

from core_engine.trainer.catalog import ModelSpec, get_model_spec


class ModelBackend(Protocol):
    family: str

    def build(self, spec: ModelSpec, plm_models: Any, *, finetune: bool) -> tuple[Any, Any]: ...


@dataclass(frozen=True, slots=True)
class TapeBackend:
    family: str = "tape"

    def build(self, spec: ModelSpec, plm_models: Any, *, finetune: bool) -> tuple[Any, Any]:
        tokenizer = plm_models.load_tokenizer(spec.name)
        model = plm_models.TAPE(
            head_type="3MLP",
            plm_output="cls",
            finetune_plm=finetune,
        )
        return model, tokenizer


@dataclass(frozen=True, slots=True)
class ProtBertBackend:
    family: str = "protbert"

    def build(self, spec: ModelSpec, plm_models: Any, *, finetune: bool) -> tuple[Any, Any]:
        tokenizer = plm_models.load_tokenizer(spec.name)
        model = plm_models.ProtBert(
            head_type="3MLP",
            plm_output="cls",
            finetune_plm=finetune,
        )
        return model, tokenizer


@dataclass(frozen=True, slots=True)
class ESM2Backend:
    family: str = "esm2"

    def build(self, spec: ModelSpec, plm_models: Any, *, finetune: bool) -> tuple[Any, Any]:
        tokenizer = plm_models.load_tokenizer(spec.name)
        model = plm_models.ESM2(
            head_type="3MLP",
            plm_output="cls",
            finetune_plm=finetune,
            esm_size=spec.name.split("-", 1)[1],
        )
        return model, tokenizer


@dataclass(frozen=True, slots=True)
class AmplifyBackend:
    family: str = "amplify"

    def build(self, spec: ModelSpec, plm_models: Any, *, finetune: bool) -> tuple[Any, Any]:
        tokenizer = plm_models.load_tokenizer(spec.name)
        model = plm_models.AMPLIFY(
            head_type="3MLP",
            plm_output="cls",
            finetune_plm=finetune,
            amplify_type=spec.name,
        )
        return model, tokenizer


BACKEND_REGISTRY: Mapping[str, ModelBackend] = {
    backend.family: backend
    for backend in (TapeBackend(), ProtBertBackend(), ESM2Backend(), AmplifyBackend())
}


def build_hitph_model(model_id: str, plm_models: Any, *, finetune: bool) -> tuple[Any, Any]:
    spec = get_model_spec(model_id)
    try:
        backend = BACKEND_REGISTRY[spec.backend]
    except KeyError as exc:
        raise ValueError(f"No Trainer backend is registered for family {spec.backend!r}") from exc
    return backend.build(spec, plm_models, finetune=finetune)
