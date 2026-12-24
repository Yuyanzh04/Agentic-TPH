"""Typed configuration replacing the published ``parameters.py`` argparse."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Mapping


from .encoding import INPUT_CONTRACT_VERSION, LEGACY_INPUT_CONTRACT_VERSION
from ..input_settings import PEPTIDE_CLASS_I, MHC_PSEUDO_LENGTH, tcr_input_length


class Precision(str, Enum):
    FP32 = "fp32"
    TF32 = "tf32"
    BF16 = "bf16"


# The column sets the published loader accepts, keyed by level.  Level IV reuses
# the level III dataset class upstream, so it reuses the same columns here.
LEVEL_COMPONENTS: Mapping[str, tuple[str, ...]] = {
    "1": ("pep", "beta"),
    "2": ("pep", "hla", "beta"),
    "3": ("pep", "hla", "ab"),
    "4": ("pep", "hla", "ab"),
}


@dataclass(frozen=True, slots=True)
class NativeConfig:
    """Everything both training and evaluation need."""

    model_id: str
    level: str
    data_dir: Path
    asset_root: Path
    fold: int = 0
    batch_size: int = 32
    eval_batch_size: int | None = None
    pep_max_len: int = PEPTIDE_CLASS_I
    tcr_max_len: int | None = None
    hla_max_len: int = MHC_PSEUDO_LENGTH
    input_contract_version: str = INPUT_CONTRACT_VERSION
    plm_input: str = "cat"
    plm_output: str = "cls"
    head_type: str = "3MLP"
    threshold: float = 0.5
    seed: int = 42
    # Optional independent RNG seed for negative sampling (defaults to ``seed``).
    negative_seed: int | None = None
    rand_neg: bool = True
    # Negatives drawn per positive.  1 reproduces the published 1:1 pairing;
    # higher values keep the positives fixed and widen the negative side only.
    negatives_per_positive: int = 1
    finetune: bool = True
    num_workers: int = 0
    precision: Precision = Precision.FP32
    device: str = "cuda"
    # ``nproc_per_node`` is the local torchrun world size.  The default keeps
    # direct Python invocation and existing single-card runs unchanged.
    distributed: bool = False
    nproc_per_node: int = 1
    distributed_backend: str | None = None
    # Delay DDP gradient reduction across accumulation microbatches.  This is
    # opt-in because changing reduction order can change floating-point results.
    defer_ddp_sync: bool = False
    components: tuple[str, ...] | None = None

    def __post_init__(self) -> None:
        if self.tcr_max_len is None:
            object.__setattr__(self, "tcr_max_len", tcr_input_length(self.level))
        if self.level not in LEVEL_COMPONENTS:
            raise ValueError(f"unsupported level: {self.level!r}")
        if self.input_contract_version not in {
            INPUT_CONTRACT_VERSION,
            LEGACY_INPUT_CONTRACT_VERSION,
        }:
            raise ValueError(f"unsupported input contract: {self.input_contract_version}")
        if self.hla_max_len < 1:
            raise ValueError("hla_max_len must be positive")
        if self.plm_input not in {"cat", "sep"}:
            raise ValueError(f"unsupported plm_input: {self.plm_input!r}")
        if self.plm_output not in {"cls", "mean"}:
            raise ValueError(f"unsupported plm_output: {self.plm_output!r}")
        if self.batch_size < 1:
            raise ValueError("batch_size must be positive")
        if self.eval_batch_size is not None:
            if self.eval_batch_size < self.batch_size:
                raise ValueError("eval_batch_size must be at least batch_size")
            if self.eval_batch_size % self.batch_size:
                raise ValueError(
                    "eval_batch_size must be a multiple of batch_size so validation "
                    "preserves the original per-batch weighted-loss contract"
                )
        if self.negatives_per_positive < 1:
            raise ValueError("negatives_per_positive must be positive")
        if self.nproc_per_node < 1:
            raise ValueError("nproc_per_node must be positive")
        if self.distributed_backend not in {None, "nccl", "gloo"}:
            raise ValueError(f"unsupported distributed_backend: {self.distributed_backend!r}")

    @property
    def component_columns(self) -> tuple[str, ...]:
        return self.components or LEVEL_COMPONENTS[self.level]

    @property
    def sampling_seed(self) -> int:
        """Effective RNG seed used for negative sampling."""

        return self.seed if self.negative_seed is None else self.negative_seed

    @property
    def effective_eval_batch_size(self) -> int:
        """Physical validation/evaluation batch, defaulting to the training batch."""

        return self.batch_size if self.eval_batch_size is None else self.eval_batch_size

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["sampling_seed"] = self.sampling_seed
        payload["effective_eval_batch_size"] = self.effective_eval_batch_size
        payload["data_dir"] = str(self.data_dir)
        payload["asset_root"] = str(self.asset_root)
        payload["precision"] = self.precision.value
        payload["components"] = list(self.component_columns)
        return payload


@dataclass(frozen=True, slots=True)
class TrainConfig:
    """Training-only knobs."""

    base: NativeConfig
    output_dir: Path
    epochs: int = 100
    learning_rate: float = 8e-5
    early_stop: int = 4
    validation_times: int | None = None
    fixed_validation: bool = False
    gradient_accumulation_steps: int = 1
    warm_start_checkpoint: Path | None = None
    keep_checkpoints: int = 1
    negative_blacklist: Path | None = None
    # Reweight the loss so both classes carry equal total weight.  Separates
    # "more negatives" from "a negative-dominated gradient": without it the
    # two effects arrive together and neither can be attributed.
    class_weighted: bool = False
    # Optional fixed-query retrieval validation.  The ordinary validation
    # loader and its AUROC selection remain the default when this is None.
    rank_validation: "RankValidationConfig | None" = None
    # ``warm_start_checkpoint`` intentionally keeps its historical semantics
    # (load weights, start a new run).  ``resume_checkpoint`` restores the
    # optimizer/RNG and continues from the saved epoch.
    resume_checkpoint: Path | None = None
    # Write a resumable checkpoint after every completed epoch for ordinary
    # validation-AUROC runs. Rank-validation runs already always do this.
    save_last_checkpoint: bool = False
    # Optional early-stop warm-up guard: when min_early_stop_auroc is set,
    # early stopping waits until best_score reaches it or epoch reaches min_early_stop_epoch.
    min_early_stop_auroc: float | None = None
    min_early_stop_epoch: int = 1
    # Optional collapse-abort guard: when collapse_abort_epoch is set,
    # stop if epoch >= collapse_abort_epoch, best_score < collapse_abort_auroc,
    # and train_loss > collapse_abort_loss.
    collapse_abort_epoch: int | None = None
    collapse_abort_auroc: float = 0.54
    collapse_abort_loss: float = 0.34

    def __post_init__(self) -> None:
        if self.epochs < 1:
            raise ValueError("epochs must be positive")
        if self.early_stop < 1:
            raise ValueError("early_stop must be positive")
        if self.gradient_accumulation_steps < 1:
            raise ValueError("gradient_accumulation_steps must be positive")
        if self.keep_checkpoints < 1:
            raise ValueError("keep_checkpoints must be positive")
        if self.min_early_stop_epoch < 1:
            raise ValueError("min_early_stop_epoch must be positive")
        if self.collapse_abort_epoch is not None and self.collapse_abort_epoch < 1:
            raise ValueError("collapse_abort_epoch must be positive")
        if self.resume_checkpoint is not None and self.warm_start_checkpoint is not None:
            raise ValueError("resume_checkpoint and warm_start_checkpoint are mutually exclusive")
        pass
        if self.rank_validation is not None:
            if self.base.hla_max_len != MHC_PSEUDO_LENGTH:
                raise ValueError(
                    "rank validation requires the 34-aa HLA pseudo-sequence input contract"
                )
            if self.rank_validation.expected_queries is None:
                raise ValueError("rank validation expected_queries must be supplied explicitly")
            if self.rank_validation.expected_candidates is None:
                raise ValueError("rank validation expected_candidates must be supplied explicitly")

    @property
    def rounds(self) -> int:
        """Validation repeats per epoch.

        Random negatives are redrawn on every pass, so one pass is a sample of
        one; the published loop averages five.  Without random negatives the
        validation frame is fixed and repeating it is pure cost.
        """

        if self.fixed_validation:
            return 1
        if self.validation_times is not None:
            return self.validation_times
        return 5 if self.base.rand_neg else 1

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "base": self.base.to_dict(),
            "output_dir": str(self.output_dir),
            "epochs": self.epochs,
            "learning_rate": self.learning_rate,
            "early_stop": self.early_stop,
            "validation_times": self.rounds,
            "fixed_validation": self.fixed_validation,
            "gradient_accumulation_steps": self.gradient_accumulation_steps,
            "warm_start_checkpoint": str(self.warm_start_checkpoint)
            if self.warm_start_checkpoint
            else None,
            "keep_checkpoints": self.keep_checkpoints,
            "negative_blacklist": str(self.negative_blacklist) if self.negative_blacklist else None,
            "class_weighted": self.class_weighted,
            "rank_validation": self.rank_validation.to_dict()
            if self.rank_validation is not None
            else None,
            "resume_checkpoint": str(self.resume_checkpoint)
            if self.resume_checkpoint is not None
            else None,
            "save_last_checkpoint": self.save_last_checkpoint,
            "min_early_stop_auroc": self.min_early_stop_auroc,
            "min_early_stop_epoch": self.min_early_stop_epoch,
            "collapse_abort_epoch": self.collapse_abort_epoch,
            "collapse_abort_auroc": self.collapse_abort_auroc,
            "collapse_abort_loss": self.collapse_abort_loss,
        }
        return payload


@dataclass(frozen=True, slots=True)
class RankValidationConfig:
    """Fixed candidate-retrieval validation used for rank-based selection."""

    queries_path: Path
    candidates_path: Path
    batch_size: int = 256
    every_epochs: int = 2
    min_epochs: int = 12
    patience: int = 4
    max_epochs: int = 100
    # Counts are deliberately not hidden defaults.  The caller must bind the
    # exact fixed query/candidate snapshot used by a training campaign.
    expected_queries: int | None = None
    expected_candidates: int | None = None

    def __post_init__(self) -> None:
        if self.batch_size < 1:
            raise ValueError("rank validation batch_size must be positive")
        if self.every_epochs < 1:
            raise ValueError("rank validation every_epochs must be positive")
        if self.min_epochs < 1:
            raise ValueError("rank validation min_epochs must be positive")
        if self.patience < 1:
            raise ValueError("rank validation patience must be positive")
        if self.max_epochs < self.min_epochs:
            raise ValueError("rank validation max_epochs must be >= min_epochs")
        for name in ("expected_queries", "expected_candidates"):
            value = getattr(self, name)
            if value is not None and value < 1:
                raise ValueError(f"rank validation {name} must be positive when supplied")

    def to_dict(self) -> dict[str, Any]:
        return {
            "queries_path": str(self.queries_path),
            "candidates_path": str(self.candidates_path),
            "batch_size": self.batch_size,
            "every_epochs": self.every_epochs,
            "min_epochs": self.min_epochs,
            "patience": self.patience,
            "max_epochs": self.max_epochs,
            "expected_queries": self.expected_queries,
            "expected_candidates": self.expected_candidates,
        }


@dataclass(frozen=True, slots=True)
class EvalConfig:
    """Evaluation-only knobs."""

    base: NativeConfig
    checkpoint: Path
    splits: tuple[str, ...] = ("test",)
    rounds: int | None = None
    # Evaluation reads the labels in the file by default.  Redrawing is only
    # correct for a split that carries positives alone, and then only with the
    # corpus blacklist, so both are opt-in and travel together.
    redraw_negatives: bool = False
    negative_blacklist: Path | None = None
    test_csv: Path | None = None

    @property
    def repeats(self) -> int:
        if self.rounds is not None:
            return self.rounds
        return 5 if self.redraw_negatives else 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "base": self.base.to_dict(),
            "checkpoint": str(self.checkpoint),
            "splits": list(self.splits),
            "rounds": self.repeats,
            "redraw_negatives": self.redraw_negatives,
            "negative_blacklist": str(self.negative_blacklist) if self.negative_blacklist else None,
            "test_csv": str(self.test_csv) if self.test_csv else None,
        }
