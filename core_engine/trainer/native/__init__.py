"""Native PyTorch training, evaluation, and representation extraction for Agentic-TPH.

Key design properties:
* Structured `Metrics` return objects and JSON epoch/evaluation reports;
* Self-describing checkpoints storing model family, input-width contracts,
  training configuration, and resumable optimizer/RNG state (`last.pt`);
* Explicit configuration for numerical precision (`fp32`, `tf32`, `bf16`),
  distributed data-parallel reduction, gradient accumulation, and checkpoint retention;
* Deterministic seeded negative sampling screened against the corpus-wide
  positive-pair blacklist (`NegativeSampler`).
"""

from .config import (
    LEVEL_COMPONENTS,
    EvalConfig,
    NativeConfig,
    Precision,
    RankValidationConfig,
    TrainConfig,
)
from .encoding import InputContract, contract_for, encode_batch, pad_record
from .datasets import (
    DistributedEvalSampler,
    NegativeSampler,
    PairedDataset,
    RandomNegativeDataset,
    build_dataloaders,
    load_blacklist,
)
from .distributed import DistributedContext
from .metrics import Metrics, evaluate_predictions
from .models import HITPH_HIDDEN_SIZES, build_model, load_tokenizer
from .ranking import RankQuery, RankValidationData, load_rank_validation, score_rank_validation
from .loop import EpochResult, TrainingResult, evaluate, train

__all__ = [
    "EpochResult",
    "EvalConfig",
    "DistributedContext",
    "DistributedEvalSampler",
    "HITPH_HIDDEN_SIZES",
    "InputContract",
    "LEVEL_COMPONENTS",
    "Metrics",
    "NativeConfig",
    "NegativeSampler",
    "PairedDataset",
    "Precision",
    "RankQuery",
    "RankValidationConfig",
    "RankValidationData",
    "RandomNegativeDataset",
    "TrainConfig",
    "TrainingResult",
    "build_dataloaders",
    "build_model",
    "contract_for",
    "encode_batch",
    "evaluate",
    "evaluate_predictions",
    "load_blacklist",
    "load_tokenizer",
    "load_rank_validation",
    "pad_record",
    "score_rank_validation",
    "train",
]
