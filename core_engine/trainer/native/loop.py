"""The training and evaluation loops, returning results instead of printing them.

Structurally this is the published ``train.py`` plus ``train_main.py``:  same
optimizer, same loss, same model-selection criterion, same early stop.  What is
different is what leaves the function.  Upstream, the only way to learn a run's
AUROC was to parse a formatted line out of stdout; here every epoch's metrics
are objects, and the checkpoint carries the metadata that used to be encoded in
its file name.
"""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass, fields, replace
import json
import math
import os
from pathlib import Path
import random
import time
from typing import Any, Mapping, Sequence
import warnings

import numpy as np
import torch
import torch.distributed as dist
from torch import nn
from torch.utils.data import DataLoader

from .config import EvalConfig, NativeConfig, Precision, RankValidationConfig, TrainConfig
from .datasets import RandomNegativeDataset, build_dataloaders
from .distributed import (
    DistributedContext,
    barrier,
    broadcast_stop,
    finalize,
    gather_predictions,
    initialize,
    wrap_model,
)
from .encoding import contract_for, encode_batch
from .metrics import Metrics, best_threshold, evaluate_predictions, mean_metrics
from .models import build_model, load_tokenizer
from .ranking import RankValidationData, load_rank_validation, score_rank_validation

CHECKPOINT_SUFFIX = ".pt"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def apply_precision(precision: Precision) -> None:
    """Enable the faster matmul paths the published code left switched off."""

    allow = precision in {Precision.TF32, Precision.BF16}
    torch.backends.cuda.matmul.allow_tf32 = allow
    torch.backends.cudnn.allow_tf32 = allow


@dataclass(frozen=True, slots=True)
class EpochResult:
    epoch: int
    train_loss: float
    train_metrics: Metrics
    valid_loss: float
    valid_rounds: list[Metrics]
    valid_summary: Mapping[str, float]
    seconds: float
    checkpoint: str | None = None
    rank_validation: Mapping[str, Any] | None = None
    train_steps: int = 0
    train_rows: int = 0

    @property
    def selection_score(self) -> float:
        return float(self.valid_summary["selection_score_avg"])

    def to_dict(self) -> dict[str, Any]:
        return {
            "epoch": self.epoch,
            "train_loss": self.train_loss,
            "train_metrics": self.train_metrics.to_dict(),
            "valid_loss": self.valid_loss,
            "valid_rounds": [item.to_dict() for item in self.valid_rounds],
            "valid_summary": dict(self.valid_summary),
            "seconds": self.seconds,
            "checkpoint": self.checkpoint,
            "rank_validation": dict(self.rank_validation)
            if self.rank_validation is not None
            else None,
            "train_steps": self.train_steps,
            "train_rows": self.train_rows,
        }


@dataclass(frozen=True, slots=True)
class TrainingResult:
    config: Mapping[str, Any]
    epochs: list[EpochResult]
    best_epoch: int
    best_score: float
    best_checkpoint: str | None
    stopped_early: bool
    seconds: float
    selected_threshold: float = 0.5
    selected_threshold_mcc: float = float("nan")
    checkpoint_selection_metric: str = "validation_auroc"
    trainable_parameters: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "config": dict(self.config),
            "epochs": [item.to_dict() for item in self.epochs],
            "best_epoch": self.best_epoch,
            "best_score": self.best_score,
            "best_checkpoint": self.best_checkpoint,
            "stopped_early": self.stopped_early,
            "seconds": self.seconds,
            "selected_threshold": self.selected_threshold,
            "selected_threshold_mcc": self.selected_threshold_mcc,
            "selected_threshold_source": "validation split, cut maximising MCC",
            "best_validation_auroc": self.best_score
            if self.checkpoint_selection_metric == "validation_auroc"
            else None,
            "checkpoint_selection_metric": self.checkpoint_selection_metric,
            "trainable_parameters": self.trainable_parameters,
        }


def _autocast(config: NativeConfig):
    if config.precision is Precision.BF16 and config.device.startswith("cuda"):
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return torch.autocast("cuda", enabled=False)


def _forward(
    model: nn.Module,
    tokenizer: Any,
    batch: Sequence[Any],
    *,
    config: NativeConfig,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """One batch to logits and labels, for both sampling regimes."""

    if config.rand_neg:
        positive, negatives, pmhc = batch
        count = len(positive)
        # negatives collates to one list per draw index, each in batch order,
        # so repeating the pMHC side per draw keeps every negative against its
        # own positive's pMHC.
        drawn = [str(item) for chunk in negatives for item in chunk]
        tokens = encode_batch(
            tokenizer,
            list(positive) + drawn,
            list(pmhc) * (1 + len(negatives)),
            model_id=config.model_id,
            plm_input=config.plm_input,
            device=device,
        )
        labels = torch.LongTensor([1] * count + [0] * len(drawn)).to(device)
    else:
        tcr, pmhc, raw_labels = batch
        tokens = encode_batch(
            tokenizer,
            list(tcr),
            list(pmhc),
            model_id=config.model_id,
            plm_input=config.plm_input,
            device=device,
        )
        labels = torch.LongTensor([int(value) for value in raw_labels]).to(device)
    return model(tokens), labels


def _set_loader_epoch(loader: DataLoader, epoch: int) -> None:
    """Keep both sampler order and random-negative draws on the same epoch."""

    sampler = loader.sampler
    if hasattr(sampler, "set_epoch"):
        sampler.set_epoch(epoch)
    dataset = loader.dataset
    if isinstance(dataset, RandomNegativeDataset):
        dataset.set_epoch(epoch)


def _class_weights(negatives_per_positive: int) -> torch.Tensor:
    """Weights whose total mass is equal for positive and negative classes."""

    if negatives_per_positive < 1:
        raise ValueError("negatives_per_positive must be positive")
    return torch.tensor([1.0 / negatives_per_positive, 1.0])


def _logical_eval_batches(
    logits: torch.Tensor,
    labels: torch.Tensor,
    *,
    config: NativeConfig,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Restore the batches produced by the historical validation batch size.

    Random-negative collation lays out one whole physical batch as positives,
    then one block per negative draw.  Splitting those tensors contiguously
    would therefore mix different historical batches.  Rebuilding each logical
    batch preserves both the old label/probability order and the per-batch
    denominator used by weighted cross entropy.
    """

    logical_size = config.batch_size
    # The default physical batch already has the historical layout.  Avoid
    # rebuilding identity indices and copying tensors on this common path.
    blocks = 1 + config.negatives_per_positive if config.rand_neg else 1
    if labels.numel() <= logical_size * blocks and labels.numel() % blocks == 0:
        return [(logits, labels)]
    if not config.rand_neg:
        return [
            (logits[start : start + logical_size], labels[start : start + logical_size])
            for start in range(0, int(labels.numel()), logical_size)
        ]

    blocks = 1 + config.negatives_per_positive
    if labels.numel() % blocks:
        raise RuntimeError(
            "random-negative evaluation batch does not contain complete positive/negative blocks"
        )
    positive_count = int(labels.numel()) // blocks
    result: list[tuple[torch.Tensor, torch.Tensor]] = []
    for start in range(0, positive_count, logical_size):
        end = min(start + logical_size, positive_count)
        indices = [
            torch.arange(
                block * positive_count + start,
                block * positive_count + end,
                device=labels.device,
            )
            for block in range(blocks)
        ]
        order = torch.cat(indices)
        result.append((logits.index_select(0, order), labels.index_select(0, order)))
    return result


def _run_epoch(
    model: nn.Module,
    tokenizer: Any,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer | None,
    *,
    config: NativeConfig,
    device: torch.device,
    accumulation: int = 1,
    distributed: DistributedContext | None = None,
    class_weights: torch.Tensor | None = None,
) -> tuple[float, Metrics]:
    training = optimizer is not None
    model.train() if training else model.eval()
    criterion = nn.CrossEntropyLoss(
        weight=None if class_weights is None else class_weights.to(device)
    )
    loss_sum = torch.zeros((), dtype=torch.float64, device=device)
    sample_count = 0
    true_chunks: list[torch.Tensor] = []
    prob_chunks: list[torch.Tensor] = []
    if training:
        optimizer.zero_grad()
    context = torch.enable_grad() if training else torch.inference_mode()
    loader_steps = len(loader)
    with context:
        for step, batch in enumerate(loader):
            update = (step + 1) % accumulation == 0 or step + 1 == loader_steps
            sync_context = (
                model.no_sync()
                if (training and config.defer_ddp_sync and not update and hasattr(model, "no_sync"))
                else nullcontext()
            )
            # DDP requires no_sync to cover the forward as well as backward.
            # Its post-forward path disables the next buffer broadcast, so
            # restore that flag before every training forward. This preserves
            # the historical per-microbatch buffer trajectory without enabling
            # gradient synchronization inside no_sync.
            with sync_context:
                if (
                    training
                    and config.defer_ddp_sync
                    and isinstance(model, nn.parallel.DistributedDataParallel)
                    and model.broadcast_buffers
                ):
                    model.require_forward_param_sync = True
                with _autocast(config):
                    logits, labels = _forward(model, tokenizer, batch, config=config, device=device)
                    loss = criterion(logits, labels) if training else None
                if training:
                    assert loss is not None
                    # Keep the historical loss scaling, including an incomplete
                    # final accumulation window.
                    (loss / accumulation).backward()
            if training and update:
                optimizer.step()
                optimizer.zero_grad()
            probabilities = nn.Softmax(dim=1)(logits.detach().float())[:, 1] if training else None
            logical_batches = (
                [(logits, labels)]
                if training
                else _logical_eval_batches(logits, labels, config=config)
            )
            ordered_true: list[torch.Tensor] = []
            ordered_prob: list[torch.Tensor] = []
            for logical_logits, logical_labels in logical_batches:
                batch_count = int(logical_labels.numel())
                if training:
                    assert loss is not None
                    logical_loss = loss
                else:
                    # CrossEntropyLoss is an autocast-safe op: CUDA BF16 logits
                    # produce the same FP32 loss scalar as the historical small
                    # validation batches did inside their autocast region.
                    with _autocast(config):
                        logical_loss = criterion(logical_logits, logical_labels)
                loss_sum.add_(logical_loss.detach().to(torch.float64) * batch_count)
                ordered_true.append(logical_labels.detach())
                if training:
                    assert probabilities is not None
                    ordered_prob.append(probabilities.detach())
                else:
                    ordered_prob.append(nn.Softmax(dim=1)(logical_logits.detach().float())[:, 1])
                sample_count += batch_count
            true_chunks.append(
                ordered_true[0] if len(ordered_true) == 1 else torch.cat(ordered_true)
            )
            prob_chunks.append(
                ordered_prob[0] if len(ordered_prob) == 1 else torch.cat(ordered_prob)
            )
    true_all = torch.cat(true_chunks).cpu().tolist() if true_chunks else []
    prob_all = torch.cat(prob_chunks).cpu().tolist() if prob_chunks else []
    loss_value = float(loss_sum.item())
    if not sample_count and distributed is None:
        raise RuntimeError("the loader produced no batches")
    if distributed is not None:
        true_all, prob_all, loss_value, sample_count = gather_predictions(
            distributed, true_all, prob_all, loss_value, sample_count
        )
    if not sample_count:
        raise RuntimeError("the loader produced no samples")
    return float(loss_value / sample_count), evaluate_predictions(
        true_all, prob_all, threshold=config.threshold
    )


def _predict(
    model: nn.Module,
    tokenizer: Any,
    loader: DataLoader,
    *,
    config: NativeConfig,
    device: torch.device,
    distributed: DistributedContext | None = None,
) -> tuple[list[int], list[float]]:
    """Labels and class-1 probabilities for one pass, without thresholding.

    Selecting a cut needs the probabilities themselves; _run_epoch computes
    them and then throws them away behind a Metrics object.
    """

    model.eval()
    true_chunks: list[torch.Tensor] = []
    prob_chunks: list[torch.Tensor] = []
    with torch.inference_mode():
        for batch in loader:
            with _autocast(config):
                logits, labels = _forward(model, tokenizer, batch, config=config, device=device)
            logical_batches = _logical_eval_batches(logits, labels, config=config)
            true_chunks.append(torch.cat([item[1].detach() for item in logical_batches]))
            prob_chunks.append(
                torch.cat(
                    [nn.Softmax(dim=1)(item[0].detach().float())[:, 1] for item in logical_batches]
                )
            )
    true_all = torch.cat(true_chunks).cpu().tolist() if true_chunks else []
    prob_all = torch.cat(prob_chunks).cpu().tolist() if prob_chunks else []
    if distributed is not None:
        true_all, prob_all, _, _ = gather_predictions(
            distributed, true_all, prob_all, 0.0, len(true_all)
        )
    return true_all, prob_all


THRESHOLD_SUFFIX = ".selected_threshold.json"


def threshold_sidecar(checkpoint: Path) -> Path:
    """Where a checkpoint's frozen decision threshold lives.

    A sidecar rather than a field inside the checkpoint: the checkpoint is
    written during the epoch loop, while the threshold can only be chosen after
    the loop knows which epoch won.
    """

    return Path(str(checkpoint) + THRESHOLD_SUFFIX)


def _validate(
    model: nn.Module,
    tokenizer: Any,
    loader: DataLoader,
    *,
    config: NativeConfig,
    device: torch.device,
    rounds: int,
    epoch: int,
    distributed: DistributedContext | None = None,
    class_weights: torch.Tensor | None = None,
) -> tuple[float, list[Metrics]]:
    """Repeat validation, redrawing negatives each pass when they are random."""

    losses: list[float] = []
    results: list[Metrics] = []
    for index in range(rounds):
        dataset = loader.dataset
        if isinstance(dataset, RandomNegativeDataset):
            dataset.set_epoch(epoch * 1000 + index)
        sampler = loader.sampler
        if hasattr(sampler, "set_epoch"):
            sampler.set_epoch(epoch * 1000 + index)
        loss, metrics = _run_epoch(
            model,
            tokenizer,
            loader,
            None,
            config=config,
            device=device,
            distributed=distributed,
            class_weights=class_weights,
        )
        losses.append(loss)
        results.append(metrics)
    return float(sum(losses) / len(losses)), results


def _checkpoint_payload(
    model: nn.Module,
    config: TrainConfig,
    *,
    epoch: int,
    score: float,
    optimizer: torch.optim.Optimizer | None = None,
    checkpoint_kind: str = "best",
    training_state: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """State dict plus the metadata upstream encoded in the file name.

    ``test_main.py`` recovered the model family and the finetune flag by string
    matching on the checkpoint file name, and ``train_main.py`` recovered
    ``start_epoch`` from an ``_ep7_`` fragment.  Both facts belong in the file.
    """

    module = model.module if hasattr(model, "module") else model
    payload: dict[str, Any] = {
        "format_version": 2,
        "input_contract_version": config.base.input_contract_version,
        "state_dict": module.state_dict(),
        "model_id": config.base.model_id,
        "level": config.base.level,
        "head_type": config.base.head_type,
        "plm_output": config.base.plm_output,
        "plm_input": config.base.plm_input,
        "finetune": config.base.finetune,
        "pep_max_len": config.base.pep_max_len,
        "tcr_max_len": config.base.tcr_max_len,
        "hla_max_len": config.base.hla_max_len,
        "epoch": epoch,
        "selection_score": score,
        "seed": config.base.seed,
        "checkpoint_kind": checkpoint_kind,
    }
    if optimizer is not None:
        payload.update(
            {
                "optimizer_state_dict": optimizer.state_dict(),
                "python_rng_state": random.getstate(),
                "numpy_rng_state": np.random.get_state(),
                "torch_rng_state": torch.get_rng_state(),
                "cuda_rng_state_all": torch.cuda.get_rng_state_all()
                if torch.cuda.is_available()
                else None,
            }
        )
    if training_state is not None:
        payload["training_state"] = dict(training_state)
    return payload


def load_checkpoint(path: Path, *, map_location: Any = "cpu") -> dict[str, Any]:
    payload = torch.load(Path(path), map_location=map_location, weights_only=False)
    if not isinstance(payload, dict) or "state_dict" not in payload:
        # A bare state dict: an artifact written by the published code.
        return {"format_version": 0, "state_dict": payload}
    return payload


def _restore_rng(payload: Mapping[str, Any]) -> None:
    """Restore the state written by a resumable ``last.pt`` checkpoint."""

    if payload.get("python_rng_state") is not None:
        random.setstate(payload["python_rng_state"])
    if payload.get("numpy_rng_state") is not None:
        np.random.set_state(payload["numpy_rng_state"])
    if payload.get("torch_rng_state") is not None:
        torch_state = payload["torch_rng_state"]
        if torch_state.dtype != torch.uint8:
            raise TypeError("torch_rng_state must be a uint8 tensor")
        # Checkpoints are loaded with map_location=device, which can move the
        # CPU RNG byte state onto the training GPU. PyTorch requires it on CPU.
        torch.set_rng_state(torch_state.detach().cpu().contiguous())
    cuda_state = payload.get("cuda_rng_state_all")
    if cuda_state is not None and torch.cuda.is_available():
        cpu_cuda_states = []
        for state in cuda_state:
            if state.dtype != torch.uint8:
                raise TypeError("cuda_rng_state_all entries must be uint8 tensors")
            cpu_cuda_states.append(state.detach().cpu().contiguous())
        torch.cuda.set_rng_state_all(cpu_cuda_states)


def _prune(directory: Path, keep: int) -> None:
    # A rank-mode run keeps a resumable ``last.pt`` beside the selected epoch
    # checkpoints.  It must never be considered a stale best checkpoint.
    files = sorted(
        (path for path in directory.glob(f"*{CHECKPOINT_SUFFIX}") if path.name != "last.pt"),
        key=lambda p: p.stat().st_mtime,
    )
    for stale in files[: max(0, len(files) - keep)]:
        stale.unlink(missing_ok=True)


def _atomic_torch_save(payload: Mapping[str, Any], target: Path) -> None:
    """Write a checkpoint through a same-directory temporary file.

    A pre-emption can otherwise leave ``last.pt`` truncated while the next
    invocation is trying to resume it.  The temporary name is deliberately in
    the target directory so ``os.replace`` remains atomic on the filesystem
    used for training.
    """

    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{target.name}.tmp-{os.getpid()}-{time.time_ns()}")
    try:
        torch.save(payload, temporary)
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)


def _normalise_contract_path(value: Any, *, base_dir: Path) -> str:
    path = Path(str(value)).expanduser()
    if not path.is_absolute():
        path = base_dir / path
    return str(path.resolve())


def _normalise_rank_config(payload: Mapping[str, Any], *, base_dir: Path) -> dict[str, Any]:
    result = dict(payload)
    for key in ("queries_path", "candidates_path"):
        if key not in result:
            raise ValueError(f"rank contract is missing selection field {key!r}")
        result[key] = _normalise_contract_path(result[key], base_dir=base_dir)
    return result


def _validate_rank_resume_contract(
    saved: Mapping[str, Any],
    data: RankValidationData,
    rank_config: RankValidationConfig,
    *,
    output_dir: Path,
) -> None:
    """Reject a resume that changes the retrieval frame or selection policy."""

    required = {
        "query_path",
        "candidate_path",
        "n_queries",
        "n_candidates",
        "query_columns",
        "candidate_column",
        "target_must_be_in_candidate_list",
        "hla_representation",
        "rank_validation",
        "score",
        "checkpoint_selection",
    }
    missing = sorted(required - set(saved))
    if missing:
        raise ValueError("rank resume contract is incomplete; missing " + ", ".join(missing))
    expected = data.contract()
    for key in (
        "n_queries",
        "n_candidates",
        "query_columns",
        "candidate_column",
        "target_must_be_in_candidate_list",
        "hla_representation",
    ):
        if saved[key] != expected[key]:
            raise ValueError(
                f"rank resume contract mismatch for {key}: "
                f"saved={saved[key]!r}, current={expected[key]!r}"
            )
    for key in ("query_path", "candidate_path"):
        saved_path = _normalise_contract_path(saved[key], base_dir=output_dir)
        current_path = _normalise_contract_path(expected[key], base_dir=output_dir)
        if saved_path != current_path:
            raise ValueError(
                f"rank resume contract mismatch for {key}: "
                f"saved={saved_path!r}, current={current_path!r}"
            )
    current_selection = _normalise_rank_config(rank_config.to_dict(), base_dir=output_dir)
    saved_selection = saved["rank_validation"]
    if not isinstance(saved_selection, Mapping):
        raise ValueError("rank resume contract rank_validation must be an object")
    if _normalise_rank_config(saved_selection, base_dir=output_dir) != current_selection:
        raise ValueError(
            "rank resume contract mismatch for query/candidate selection configuration"
        )
    if saved["score"] != "softmax(logits)[:,1]":
        raise ValueError(f"unsupported saved rank score contract: {saved['score']!r}")
    if saved["checkpoint_selection"] != "Recall@100 primary, MRR secondary":
        raise ValueError("saved rank checkpoint-selection contract is not Recall@100/MRR")


_METRIC_NAMES = tuple(item.name for item in fields(Metrics))


def _metrics_from_dict(payload: Mapping[str, Any]) -> Metrics:
    missing = [name for name in _METRIC_NAMES if name not in payload]
    if missing:
        raise ValueError(f"epoch history metric record is missing {missing}")
    return Metrics(**{name: payload[name] for name in _METRIC_NAMES})


def _epoch_from_dict(payload: Mapping[str, Any]) -> EpochResult:
    try:
        return EpochResult(
            epoch=int(payload["epoch"]),
            train_loss=float(payload["train_loss"]),
            train_metrics=_metrics_from_dict(payload["train_metrics"]),
            valid_loss=float(payload["valid_loss"]),
            valid_rounds=[_metrics_from_dict(item) for item in payload["valid_rounds"]],
            valid_summary=dict(payload["valid_summary"]),
            seconds=float(payload["seconds"]),
            checkpoint=payload.get("checkpoint"),
            rank_validation=payload.get("rank_validation"),
            train_steps=int(payload.get("train_steps", 0)),
            train_rows=int(payload.get("train_rows", 0)),
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("invalid epoch history record; cannot resume safely") from exc


def _history_key(item: EpochResult) -> str:
    return json.dumps(item.to_dict(), sort_keys=True, ensure_ascii=False, allow_nan=True)


def _load_epoch_history(
    path: Path,
    *,
    through_epoch: int,
    checkpoint_history: Sequence[Mapping[str, Any]] | None = None,
) -> list[EpochResult]:
    history: list[EpochResult] = []
    seen: set[int] = set()
    tail_truncated = False
    if path.is_file():
        lines = path.read_text(encoding="utf-8").splitlines()
    elif checkpoint_history is not None:
        lines = []
    else:
        raise ValueError(
            f"rank resume requires existing epoch history at {path}; "
            "refusing to discard prior epoch metrics"
        )
    nonempty_line_numbers = [
        line_number for line_number, line in enumerate(lines, 1) if line.strip()
    ]
    last_nonempty_line = nonempty_line_numbers[-1] if nonempty_line_numbers else None
    for line_number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            item = _epoch_from_dict(json.loads(line))
        except json.JSONDecodeError as exc:
            # A checkpoint can be committed after the model epoch but before
            # the append to epochs.jsonl.  Only the final line may therefore
            # be incomplete, and only a full checkpoint epoch_history may
            # repair it.  A malformed middle line remains a hard failure.
            looks_truncated = (
                line_number == last_nonempty_line
                and checkpoint_history is not None
                and (
                    "Unterminated" in exc.msg
                    or (
                        exc.pos >= max(0, len(line) - 2)
                        and (
                            "delimiter" in exc.msg.lower()
                            or line.rstrip().endswith((",", ":", "[", "{"))
                        )
                    )
                )
            )
            if looks_truncated:
                tail_truncated = True
                break
            raise ValueError(f"invalid epoch history at {path}:{line_number}") from exc
        except ValueError as exc:
            raise ValueError(f"invalid epoch history at {path}:{line_number}") from exc
        if item.epoch > through_epoch:
            continue
        if item.epoch in seen:
            history = [h for h in history if h.epoch != item.epoch]
        seen.add(item.epoch)
        history.append(item)
    history.sort(key=lambda item: item.epoch)
    if history and set(item.epoch for item in history) != set(range(1, history[-1].epoch + 1)):
        raise ValueError(f"epoch history at {path} is missing an earlier epoch")
    if history and history[-1].epoch > through_epoch:
        raise ValueError(
            f"epoch history contains epoch {history[-1].epoch} beyond resume epoch {through_epoch}"
        )
    if checkpoint_history is not None:
        saved_history = [_epoch_from_dict(item) for item in checkpoint_history]
        if not saved_history or saved_history[-1].epoch != through_epoch:
            raise ValueError("resume checkpoint epoch_history does not end at its checkpoint epoch")
        if [item.epoch for item in saved_history] != list(range(1, through_epoch + 1)):
            raise ValueError("resume checkpoint epoch_history is not contiguous")
        if len(history) > len(saved_history):
            raise ValueError("epoch history contains records beyond the resume checkpoint")
        for existing, saved in zip(history, saved_history):
            if _history_key(existing) != _history_key(saved):
                raise ValueError(
                    f"epoch history prefix disagrees with resume checkpoint at epoch {existing.epoch}"
                )
        history = saved_history
        if tail_truncated:
            warnings.warn(
                f"truncated final epoch-history line detected at {path}; "
                "rebuilding epochs.jsonl from last.pt epoch_history",
                RuntimeWarning,
                stacklevel=2,
            )
            temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}-{time.time_ns()}")
            try:
                temporary.write_text(
                    "".join(
                        json.dumps(item.to_dict(), ensure_ascii=False) + "\n" for item in history
                    ),
                    encoding="utf-8",
                )
                os.replace(temporary, path)
            finally:
                temporary.unlink(missing_ok=True)
    if through_epoch and (not history or history[-1].epoch != through_epoch):
        raise ValueError(
            f"epoch history ends at {history[-1].epoch if history else 'none'}, "
            f"but resume checkpoint is epoch {through_epoch}"
        )
    return history


_RANK_FIELDS = (
    "recall_at_1",
    "recall_at_10",
    "recall_at_100",
    "recall_at_1000",
    "mrr",
    "median_rank",
    "mean_rank",
    "rank_q25",
    "rank_q75",
)


def _rank_validate(
    model: nn.Module,
    tokenizer: Any,
    data: RankValidationData,
    rank_config: RankValidationConfig,
    *,
    base: NativeConfig,
    device: torch.device,
    context: DistributedContext,
    contract: Any,
    epoch: int,
) -> dict[str, Any]:
    """Run rank validation once, evaluating the candidate grid on rank 0 only."""

    result: dict[str, Any] | None = None
    if not context.enabled or context.is_main:
        # DDP's reducer wrapper is for training only.  Retrieval validation is
        # rank-0-only, so score the underlying module and avoid a second
        # all-reduce path inside the candidate loop.
        scoring_model = model.module if hasattr(model, "module") else model
        result = score_rank_validation(
            scoring_model,
            tokenizer,
            data,
            model_id=base.model_id,
            plm_input=base.plm_input,
            contract=contract,
            config=base,
            device=device,
            batch_size=rank_config.batch_size,
            epoch=epoch,
        )
    if not context.enabled:
        assert result is not None
        return result

    # Only scalar aggregate values are needed by non-main workers to make the
    # same checkpoint/early-stop decision.  The main worker persists all
    # per-query ranks in rank_validation.jsonl.
    target_device = device if context.backend == "nccl" else torch.device("cpu")
    values = torch.tensor(
        [float(result[field]) if result is not None else 0.0 for field in _RANK_FIELDS],
        dtype=torch.float64,
        device=target_device,
    )
    dist.broadcast(values, src=0)
    if result is None:
        result = {
            "epoch": epoch,
            "n_queries": data.n_queries,
            "n_candidates": data.n_candidates,
            "queries": [],
        }
        result.update(
            {field: float(values[index].item()) for index, field in enumerate(_RANK_FIELDS)}
        )
        result["score_semantics"] = (
            "softmax class-1 probability; ranking only, not calibrated binding probability"
        )
        result["tie_break"] = "descending score, then peptide lexicographic order"
    return result


def train(config: TrainConfig) -> TrainingResult:
    """Train one model, returning every epoch's metrics and the best checkpoint."""

    base = config.base
    context: DistributedContext | None = None
    try:
        context = initialize(base)
        set_seed(base.seed)
        apply_precision(base.precision)
        device = context.device
        output_dir = Path(config.output_dir)
        if context.is_main:
            output_dir.mkdir(parents=True, exist_ok=True)
        barrier(context)

        tokenizer = load_tokenizer(base.model_id, base.asset_root)
        model = build_model(
            base.model_id,
            base.asset_root,
            head_type=base.head_type,
            plm_output=base.plm_output,
            finetune=base.finetune,
        ).to(device)

        start_epoch = 0
        resume_payload: dict[str, Any] | None = None
        if config.resume_checkpoint is not None:
            resume_payload = load_checkpoint(config.resume_checkpoint, map_location=device)
            if resume_payload.get("checkpoint_kind") == "best":
                hist_path = output_dir / "epochs.jsonl"
                hist_items = []
                if hist_path.is_file():
                    raw_lns = [
                        ln
                        for ln in hist_path.read_text(encoding="utf-8").splitlines()
                        if ln.strip()
                    ]
                    for idx_ln, ln in enumerate(raw_lns):
                        try:
                            hist_items.append(json.loads(ln))
                        except json.JSONDecodeError:
                            if idx_ln == len(raw_lns) - 1:
                                break
                            raise
                hist_items = [
                    v
                    for _, v in sorted(
                        {
                            int(x["epoch"]): x for x in hist_items if int(x.get("epoch", 0)) >= 1
                        }.items()
                    )
                ]
                orig_best_epoch = int(resume_payload.get("epoch", -1))
                last_hist_epoch = (
                    int(hist_items[-1]["epoch"]) if hist_items else max(0, orig_best_epoch)
                )
                resume_payload = dict(resume_payload)
                resume_payload["checkpoint_kind"] = "last"
                resume_payload["epoch"] = last_hist_epoch
                resume_payload["training_state"] = {
                    "best_score": float(resume_payload.get("selection_score", -math.inf)),
                    "best_epoch": orig_best_epoch,
                    "best_checkpoint": str(config.resume_checkpoint),
                    "selection_metric": "rank_recall_at_100"
                    if config.rank_validation is not None
                    else "validation_auroc",
                    "epoch_history": hist_items if hist_items else None,
                }
            if resume_payload.get("checkpoint_kind") != "last":
                raise ValueError("resume_checkpoint must be a last.pt or best checkpoint")
            if not isinstance(resume_payload.get("training_state"), Mapping):
                raise ValueError("resume checkpoint does not contain training_state")
            saved_selection_metric = resume_payload["training_state"].get("selection_metric")
            expected_selection_metric = (
                "rank_recall_at_100" if config.rank_validation is not None else "validation_auroc"
            )
            legacy_rank_checkpoint = (
                config.rank_validation is not None and saved_selection_metric is None
            )
            if saved_selection_metric != expected_selection_metric and not legacy_rank_checkpoint:
                raise ValueError(
                    "resume checkpoint selection metric mismatch: "
                    f"expected {expected_selection_metric}, found {saved_selection_metric!r}"
                )
            model.load_state_dict(resume_payload["state_dict"])
            start_epoch = int(resume_payload.get("epoch", 0))
        elif config.warm_start_checkpoint is not None:
            payload = load_checkpoint(config.warm_start_checkpoint, map_location=device)
            model.load_state_dict(payload["state_dict"])
            # An increment is a new epoch budget, not a continuation of the old
            # one; the upstream filename-based start epoch is intentionally not
            # reproduced here.

        model = wrap_model(model, context)
        validation_base = replace(base, rand_neg=False) if config.fixed_validation else base
        loaders = build_dataloaders(
            base,
            splits=("train",),
            blacklist_path=config.negative_blacklist,
            distributed=context.enabled,
        )
        loaders.update(
            build_dataloaders(
                validation_base,
                splits=("valid",),
                blacklist_path=config.negative_blacklist,
                distributed=context.enabled,
            )
        )
        rank_data: RankValidationData | None = None
        rank_config = config.rank_validation
        rank_contract = None
        if rank_config is not None:
            rank_data = load_rank_validation(
                rank_config.queries_path,
                rank_config.candidates_path,
                expected_queries=rank_config.expected_queries,
                expected_candidates=rank_config.expected_candidates,
            )
            rank_contract = contract_for(
                base.level,
                pep_max_len=base.pep_max_len,
                tcr_max_len=base.tcr_max_len,
                hla_max_len=base.hla_max_len,
                contract_version=base.input_contract_version,
            )
            rank_contract_payload = {
                **rank_data.contract(),
                "rank_validation": rank_config.to_dict(),
                "score": "softmax(logits)[:,1]",
                "checkpoint_selection": "Recall@100 primary, MRR secondary",
            }
            rank_contract_path = output_dir / "rank_validation_contract.json"
            if resume_payload is not None:
                if not rank_contract_path.is_file():
                    raise ValueError(f"rank resume requires saved contract at {rank_contract_path}")
                try:
                    saved_rank_contract = json.loads(rank_contract_path.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError) as exc:
                    raise ValueError(
                        f"cannot read rank resume contract {rank_contract_path}"
                    ) from exc
                _validate_rank_resume_contract(
                    saved_rank_contract,
                    rank_data,
                    rank_config,
                    output_dir=output_dir,
                )
            elif context.is_main:
                rank_contract_path.write_text(
                    json.dumps(
                        rank_contract_payload,
                        indent=2,
                        ensure_ascii=False,
                    )
                    + "\n",
                    encoding="utf-8",
                )
        optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
        trainable_parameters = sum(
            parameter.numel() for parameter in model.parameters() if parameter.requires_grad
        )
        if resume_payload is not None:
            optimizer_state = resume_payload.get("optimizer_state_dict")
            if optimizer_state is not None:
                optimizer.load_state_dict(optimizer_state)
                _restore_rng(resume_payload)
            barrier(context)
            if (
                context.is_main
                and not config.save_last_checkpoint
                and config.resume_checkpoint is not None
                and Path(config.resume_checkpoint).name == "last.pt"
                and Path(os.path.abspath(config.resume_checkpoint)).parent
                == Path(os.path.abspath(output_dir))
            ):
                Path(config.resume_checkpoint).unlink(missing_ok=True)
        # Equal total weight per class: with k negatives per positive the negative
        # side carries k times the rows, so it is scaled by 1/k.
        class_weights = (
            _class_weights(base.negatives_per_positive) if config.class_weighted else None
        )

        rank_mode = rank_config is not None
        selection_metric = "rank_recall_at_100" if rank_mode else "validation_auroc"
        epochs: list[EpochResult] = (
            _load_epoch_history(
                output_dir / "epochs.jsonl",
                through_epoch=start_epoch,
                checkpoint_history=(resume_payload or {})
                .get("training_state", {})
                .get("epoch_history")
                if resume_payload is not None
                else None,
            )
            if resume_payload is not None
            else []
        )
        if resume_payload is not None:
            history_path = output_dir / "epochs.jsonl"
            persisted_count = (
                sum(
                    1
                    for line in history_path.read_text(encoding="utf-8").splitlines()
                    if line.strip()
                )
                if history_path.is_file()
                else 0
            )
            if context.is_main and persisted_count < len(epochs):
                with history_path.open("a", encoding="utf-8") as handle:
                    for item in epochs[persisted_count:]:
                        handle.write(json.dumps(item.to_dict(), ensure_ascii=False) + "\n")
        best_score, best_epoch, best_checkpoint = -math.inf, -1, None
        best_rank_mrr = -math.inf
        rank_bad_rounds = 0
        if resume_payload is not None:
            state = resume_payload.get("training_state", {})
            saved_selection_metric = state.get("selection_metric")
            legacy_rank_checkpoint = rank_mode and saved_selection_metric is None
            if saved_selection_metric != selection_metric and not legacy_rank_checkpoint:
                raise ValueError(
                    "resume checkpoint selection metric mismatch: "
                    f"expected {selection_metric}, found {saved_selection_metric!r}"
                )
            best_score = float(state.get("best_score", best_score))
            best_epoch = int(state.get("best_epoch", best_epoch))
            best_checkpoint = state.get("best_checkpoint", best_checkpoint)
            best_rank_mrr = float(state.get("best_rank_mrr", best_rank_mrr))
            rank_bad_rounds = int(state.get("rank_bad_rounds", rank_bad_rounds))
        warmup_floor_cleared_start = (
            config.min_early_stop_auroc is None
            or best_score >= config.min_early_stop_auroc
            or start_epoch >= config.min_early_stop_epoch
        )
        stopped_early = bool(
            not rank_mode
            and best_epoch >= 1
            and start_epoch - best_epoch >= config.early_stop
            and warmup_floor_cleared_start
        )
        started = time.time()

        total_epochs = (
            0
            if stopped_early
            else (rank_config.max_epochs if rank_config is not None else config.epochs)
        )
        for epoch in range(start_epoch + 1, total_epochs + 1):
            _set_loader_epoch(loaders["train"], epoch)
            epoch_start = time.time()
            train_loss, train_metrics = _run_epoch(
                model,
                tokenizer,
                loaders["train"],
                optimizer,
                config=base,
                device=device,
                accumulation=config.gradient_accumulation_steps,
                distributed=context,
                class_weights=class_weights,
            )
            valid_loss, valid_rounds = _validate(
                model,
                tokenizer,
                loaders["valid"],
                config=validation_base,
                device=device,
                rounds=config.rounds,
                epoch=epoch,
                distributed=context,
                class_weights=class_weights,
            )
            summary = mean_metrics(valid_rounds)
            rank_summary: dict[str, Any] | None = None
            checkpoint_path: str | None = None
            rank_evaluated = bool(rank_config is not None and epoch % rank_config.every_epochs == 0)
            rank_improved = False
            if rank_evaluated:
                assert rank_data is not None and rank_contract is not None
                rank_summary = _rank_validate(
                    model,
                    tokenizer,
                    rank_data,
                    rank_config,
                    base=base,
                    device=device,
                    context=context,
                    contract=rank_contract,
                    epoch=epoch,
                )
                score = float(rank_summary["recall_at_100"])
                rank_mrr = float(rank_summary["mrr"])
                rank_improved = score > best_score or (
                    score == best_score and rank_mrr > best_rank_mrr
                )
                if rank_improved:
                    best_score = score
                    best_rank_mrr = rank_mrr
                    best_epoch = epoch
                    rank_bad_rounds = 0
                else:
                    rank_bad_rounds += 1
                if context.is_main:
                    with (output_dir / "rank_validation.jsonl").open(
                        "a", encoding="utf-8"
                    ) as handle:
                        handle.write(json.dumps(rank_summary, ensure_ascii=False) + "\n")
            elif not rank_mode:
                rank_improved = summary["selection_score_avg"] > best_score
                if rank_improved:
                    best_score = summary["selection_score_avg"]
                    best_epoch = epoch
            if rank_improved:
                target = (
                    output_dir / f"{base.model_id}_fold{base.fold}_epoch{epoch}{CHECKPOINT_SUFFIX}"
                )
                if context.is_main:
                    _atomic_torch_save(
                        _checkpoint_payload(
                            model,
                            config,
                            epoch=epoch,
                            score=best_score,
                            checkpoint_kind="best",
                        ),
                        target,
                    )
                    _prune(output_dir, config.keep_checkpoints)
                checkpoint_path = str(target)
                best_checkpoint = checkpoint_path
            # Rank 0 must finish its checkpoint write before any rank starts the
            # next epoch or exits on the shared stop decision.
            barrier(context)
            epochs.append(
                EpochResult(
                    epoch=epoch,
                    train_loss=train_loss,
                    train_metrics=train_metrics,
                    valid_loss=valid_loss,
                    valid_rounds=valid_rounds,
                    valid_summary=summary,
                    seconds=time.time() - epoch_start,
                    checkpoint=checkpoint_path,
                    rank_validation=rank_summary,
                    train_steps=len(loaders["train"]),
                    train_rows=(
                        len(loaders["train"].dataset) * (1 + base.negatives_per_positive)
                        if base.rand_neg
                        else len(loaders["train"].dataset)
                    ),
                )
            )
            if (rank_mode or config.save_last_checkpoint) and context.is_main:
                _atomic_torch_save(
                    _checkpoint_payload(
                        model,
                        config,
                        epoch=epoch,
                        score=best_score,
                        optimizer=optimizer,
                        checkpoint_kind="last",
                        training_state={
                            "best_score": best_score,
                            "best_epoch": best_epoch,
                            "best_checkpoint": best_checkpoint,
                            "best_rank_mrr": best_rank_mrr,
                            "rank_bad_rounds": rank_bad_rounds,
                            "selection_metric": selection_metric,
                            # Keep a complete, committed epoch history inside
                            # last.pt.  If pre-emption happens before the
                            # append to epochs.jsonl, resume can reconcile the
                            # file from this suffix instead of discarding the
                            # completed epoch.
                            "epoch_history": [item.to_dict() for item in epochs],
                        },
                    ),
                    output_dir / "last.pt",
                )
            # ``last.pt`` is the recovery point for a pre-emption.  Ensure its
            # write has completed before another distributed worker advances.
            barrier(context)
            if context.is_main:
                progress = epochs[-1].to_dict()
                with (output_dir / "epochs.jsonl").open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(progress, ensure_ascii=False) + "\n")
                progress_line = {
                    "epoch": epoch,
                    "train_loss": train_loss,
                    "valid_auroc": summary["selection_score_avg"],
                    "best_epoch": best_epoch,
                    "selection_metric": selection_metric,
                }
                if rank_summary is not None:
                    progress_line["rank_recall_at_100"] = rank_summary["recall_at_100"]
                    progress_line["rank_mrr"] = rank_summary["mrr"]
                print(json.dumps(progress_line, ensure_ascii=False), flush=True)
            if not math.isfinite(train_loss) or not math.isfinite(valid_loss):
                raise FloatingPointError("non-finite training or validation loss")
            if rank_mode:
                should_stop = bool(
                    rank_evaluated
                    and epoch >= rank_config.min_epochs
                    and rank_bad_rounds >= rank_config.patience
                )
            else:
                warmup_floor_cleared = (
                    config.min_early_stop_auroc is None
                    or best_score >= config.min_early_stop_auroc
                    or epoch >= config.min_early_stop_epoch
                )
                collapse_abort = (
                    config.collapse_abort_epoch is not None
                    and epoch >= config.collapse_abort_epoch
                    and best_score < config.collapse_abort_auroc
                    and train_loss > config.collapse_abort_loss
                )
                should_stop = (
                    epoch - best_epoch >= config.early_stop and warmup_floor_cleared
                ) or collapse_abort
            if broadcast_stop(context, should_stop):
                stopped_early = True
                break

        # Select decision threshold on validation split and freeze before test evaluation.
        cut, cut_mcc = 0.5, float("nan")
        if best_checkpoint:
            best_payload = load_checkpoint(Path(best_checkpoint), map_location=device)
            model.load_state_dict(best_payload["state_dict"]) if not hasattr(
                model, "module"
            ) else model.module.load_state_dict(best_payload["state_dict"])
            _set_loader_epoch(loaders["valid"], total_epochs + 1)
            valid_true, valid_prob = _predict(
                model,
                tokenizer,
                loaders["valid"],
                config=validation_base,
                device=device,
                distributed=context,
            )
            cut, cut_mcc = best_threshold(valid_true, valid_prob)
            if context.is_main:
                best_ckpt_path = Path(best_checkpoint).expanduser().resolve()
                sidecar_path = (
                    threshold_sidecar(best_ckpt_path)
                    if best_ckpt_path.parent == output_dir.resolve()
                    else output_dir / f"{best_ckpt_path.name}.selected_threshold.json"
                )
                sidecar_path.write_text(
                    json.dumps(
                        {
                            "threshold": cut,
                            "validation_mcc": cut_mcc,
                            "chosen_on": "valid",
                            "rule": "argmax MCC",
                        },
                        indent=2,
                    )
                    + "\n",
                    encoding="utf-8",
                )
            barrier(context)

        result = TrainingResult(
            config=config.to_dict(),
            epochs=epochs,
            best_epoch=best_epoch,
            best_score=best_score,
            best_checkpoint=best_checkpoint,
            stopped_early=stopped_early,
            seconds=time.time() - started,
            selected_threshold=cut,
            selected_threshold_mcc=cut_mcc,
            checkpoint_selection_metric=selection_metric,
            trainable_parameters=trainable_parameters,
        )
        if context.is_main:
            (output_dir / "training_result.json").write_text(
                json.dumps(result.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8"
            )
        return result
    finally:
        if context is not None:
            finalize(context)


def evaluate(config: EvalConfig) -> dict[str, Any]:
    """Score one checkpoint on the requested splits, returning the numbers."""

    base = config.base
    context: DistributedContext | None = None
    try:
        context = initialize(base)
        set_seed(base.seed)
        apply_precision(base.precision)
        device = context.device
        payload = load_checkpoint(config.checkpoint, map_location=device)
        model_id = payload.get("model_id", base.model_id)
        if model_id != base.model_id:
            raise ValueError(
                f"checkpoint was trained as {model_id!r} but the request asks for {base.model_id!r}"
            )
        checkpoint_level = str(payload.get("level", base.level))
        if checkpoint_level != base.level:
            raise ValueError(
                f"checkpoint level {checkpoint_level!r} does not match requested {base.level!r}"
            )
        # A saved model must see the same representation used during training.
        # Bare historical state_dict files have no metadata and use explicit request settings.
        input_fields = (
            "pep_max_len",
            "tcr_max_len",
            "hla_max_len",
            "plm_input",
            "plm_output",
            "head_type",
            "finetune",
        )
        # Checkpoints without this marker used a combined Level II pMHC field.
        # Restore that layout as well as its saved widths; never use new defaults.
        base = replace(
            base,
            input_contract_version=payload.get("input_contract_version", "legacy"),
            **{name: payload[name] for name in input_fields if name in payload},
        )
        tokenizer = load_tokenizer(base.model_id, base.asset_root)
        model = build_model(
            base.model_id,
            base.asset_root,
            head_type=payload.get("head_type", base.head_type),
            plm_output=payload.get("plm_output", base.plm_output),
            finetune=payload.get("finetune", base.finetune),
        ).to(device)
        model.load_state_dict(payload["state_dict"])
        model = wrap_model(model, context)

        # Evaluation files carry fixed labels.  Redrawing is opt-in and travels
        # with the corpus blacklist so known binders cannot become negatives.
        scoring = replace(base, rand_neg=config.redraw_negatives)
        loaders = build_dataloaders(
            scoring,
            splits=config.splits,
            blacklist_path=config.negative_blacklist,
            distributed=context.enabled,
            test_csv=config.test_csv,
        )
        sidecar = threshold_sidecar(Path(config.checkpoint))
        if sidecar.is_file():
            frozen = json.loads(sidecar.read_text(encoding="utf-8"))
            frozen_threshold = float(frozen["threshold"])
            frozen_source = "validation split, cut maximising MCC"
        else:
            frozen_threshold, frozen_source = 0.5, "no sidecar found; fell back to 0.5"
            tr_cand = Path(config.checkpoint).parent / "training_result.json"
            if tr_cand.is_file():
                try:
                    tr_meta = json.loads(tr_cand.read_text(encoding="utf-8"))
                    tr_best_raw = tr_meta.get("best_checkpoint")
                    tr_best_matches = bool(tr_best_raw) and (
                        Path(str(tr_best_raw)).expanduser().resolve()
                        == Path(config.checkpoint).expanduser().resolve()
                    )
                    if tr_best_matches and tr_meta.get("selected_threshold") is not None:
                        frozen_threshold = float(tr_meta["selected_threshold"])
                        frozen_source = "validation split (training_result.json)"
                except (OSError, json.JSONDecodeError, TypeError, ValueError):
                    pass
        results: dict[str, Any] = {
            "checkpoint": str(config.checkpoint),
            "input_settings": {
                name: getattr(base, name) for name in (*input_fields, "input_contract_version")
            },
            "selected_threshold": frozen_threshold,
            "selected_threshold_source": frozen_source,
            "splits": {},
        }
        for split, loader in loaders.items():
            loss, rounds = _validate(
                model,
                tokenizer,
                loader,
                config=scoring,
                device=device,
                rounds=config.repeats,
                epoch=0,
                distributed=context,
            )
            results["splits"][split] = {
                "loss": loss,
                "rounds": [item.to_dict() for item in rounds],
                "summary": mean_metrics(rounds),
            }
            # Report thresholded metrics at both the frozen validation cutoff and 0.5.
            true_all, prob_all = _predict(
                model,
                tokenizer,
                loader,
                config=scoring,
                device=device,
                distributed=context,
            )
            results["splits"][split]["at_selected_threshold"] = {
                "threshold": frozen_threshold,
                "source": frozen_source,
                **evaluate_predictions(true_all, prob_all, threshold=frozen_threshold).to_dict(),
            }
            results["splits"][split]["at_half"] = {
                "threshold": 0.5,
                **evaluate_predictions(true_all, prob_all, threshold=0.5).to_dict(),
            }
        return results
    finally:
        if context is not None:
            finalize(context)
