"""Argument definitions and resolved configuration builders for native Trainer."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from core_engine.trainer.cli_config import parse_config_args
from core_engine.trainer.native import (
    NativeConfig,
    Precision,
    RankValidationConfig,
    TrainConfig,
)

DEFAULT_TOLERANCE = 0.02

TrainerHandler = Callable[[argparse.Namespace], dict[str, Any]]


def get_tcr_width(args: argparse.Namespace) -> int:
    """Resolve an explicit TCR width or the level-specific project default."""

    from core_engine.trainer.input_settings import tcr_input_length

    return tcr_input_length(args.level) if args.tcr_max_len is None else args.tcr_max_len


def build_base_config(args: argparse.Namespace, **overrides: Any) -> NativeConfig:
    """Build the native model/data configuration from parsed CLI values."""

    nproc_per_node = int(getattr(args, "nproc_per_node", 1))
    resolved_data_dir = args.data_dir
    if resolved_data_dir is None and getattr(args, "test_csv", None) is not None:
        resolved_data_dir = Path(args.test_csv).expanduser().resolve().parent
    values: dict[str, Any] = dict(
        model_id=args.model_id,
        level=args.level,
        data_dir=resolved_data_dir,
        asset_root=args.asset_root,
        fold=args.fold,
        batch_size=args.batch_size,
        eval_batch_size=getattr(args, "eval_batch_size", None),
        pep_max_len=args.pep_max_len,
        hla_max_len=args.hla_max_len,
        input_contract_version=getattr(args, "input_contract_version", "v2"),
        tcr_max_len=get_tcr_width(args),
        seed=args.seed,
        rand_neg=not args.no_rand_neg,
        finetune=not args.no_finetune,
        precision=Precision(args.precision),
        device=args.device,
        num_workers=args.num_workers,
        negatives_per_positive=int(getattr(args, "negatives_per_positive", 1)),
        negative_seed=getattr(args, "negative_seed", None),
        distributed=bool(getattr(args, "distributed", False) or nproc_per_node > 1),
        nproc_per_node=nproc_per_node,
        distributed_backend=getattr(args, "distributed_backend", None),
        defer_ddp_sync=bool(getattr(args, "defer_ddp_sync", False)),
    )
    values.update(overrides)
    return NativeConfig(**values)


def build_train_config(args: argparse.Namespace, output_dir: Path) -> TrainConfig:
    """Build the native training configuration, including optional rank validation."""

    rank_validation = None
    if args.rank_validation_queries is not None or args.rank_validation_candidates is not None:
        if args.rank_validation_queries is None or args.rank_validation_candidates is None:
            raise ValueError(
                "--rank-validation-queries and --rank-validation-candidates must be supplied together"
            )
        rank_validation = RankValidationConfig(
            queries_path=args.rank_validation_queries,
            candidates_path=args.rank_validation_candidates,
            batch_size=args.rank_validation_batch_size,
            every_epochs=args.rank_validation_every_epochs,
            min_epochs=args.rank_validation_min_epochs,
            patience=args.rank_validation_patience,
            max_epochs=args.rank_validation_max_epochs,
            expected_queries=args.rank_expected_queries,
            expected_candidates=args.rank_expected_candidates,
        )
    return TrainConfig(
        base=build_base_config(args),
        output_dir=output_dir,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        early_stop=args.early_stop,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        warm_start_checkpoint=args.warm_start,
        negative_blacklist=args.negative_blacklist,
        class_weighted=bool(getattr(args, "class_weighted", False)),
        fixed_validation=bool(getattr(args, "fixed_validation", False)),
        rank_validation=rank_validation,
        resume_checkpoint=args.resume_checkpoint,
        save_last_checkpoint=bool(getattr(args, "save_last_checkpoint", False)),
        min_early_stop_auroc=getattr(args, "min_early_stop_auroc", None),
        min_early_stop_epoch=int(getattr(args, "min_early_stop_epoch", 1)),
        collapse_abort_epoch=getattr(args, "collapse_abort_epoch", None),
        collapse_abort_auroc=float(getattr(args, "collapse_abort_auroc", 0.54)),
        collapse_abort_loss=float(getattr(args, "collapse_abort_loss", 0.34)),
    )


def build_parser(
    description: str,
    *,
    handlers: Mapping[str, TrainerHandler],
) -> argparse.ArgumentParser:
    """Build the native train/eval/compare CLI without importing its handlers."""

    parser = argparse.ArgumentParser(description=description)
    sub = parser.add_subparsers(dest="command", required=True)

    def shared(target: argparse.ArgumentParser, *, data_dir_required: bool = True) -> None:
        target.add_argument("--data-dir", type=Path, required=data_dir_required)
        target.add_argument("--asset-root", type=Path, required=True)
        target.add_argument("--model-id", default="esm2-150M")
        target.add_argument("--level", default="3", choices=["1", "2", "3", "4"])
        target.add_argument("--fold", type=int, default=0)
        target.add_argument("--batch-size", type=int, default=32)
        target.add_argument(
            "--eval-batch-size",
            type=int,
            default=None,
            help="validation/evaluation batch; defaults to --batch-size and must be its multiple",
        )
        target.add_argument("--pep-max-len", type=int, default=13)
        target.add_argument("--hla-max-len", type=int, default=34)
        target.add_argument(
            "--tcr-max-len", type=int, default=None, help="per-chain width: I–III 28, IV 127"
        )
        target.add_argument(
            "--input-contract-version",
            choices=("v2", "legacy"),
            default="v2",
            help="v2 separates Level II peptide/MHC fields; legacy is for historical parity",
        )
        target.add_argument("--seed", type=int, default=42)
        target.add_argument("--precision", default="fp32", choices=[p.value for p in Precision])
        target.add_argument("--device", default="cuda")
        target.add_argument(
            "--distributed",
            action="store_true",
            help="expect a torchrun process group; --nproc-per-node must match WORLD_SIZE",
        )
        target.add_argument("--nproc-per-node", type=int, default=1)
        target.add_argument("--distributed-backend", choices=("nccl", "gloo"), default=None)
        target.add_argument(
            "--num-workers",
            type=int,
            default=0,
            help="number of PyTorch DataLoader workers",
        )
        target.add_argument(
            "--negative-seed",
            type=int,
            default=None,
            help="Random seed for negative sampling (defaults to --seed)",
        )
        target.add_argument(
            "--negatives-per-positive",
            type=int,
            default=1,
            help="negatives drawn per positive; 1 is the published 1:1 pairing",
        )
        target.add_argument("--no-rand-neg", action="store_true")
        target.add_argument("--no-finetune", action="store_true")

    def training(target: argparse.ArgumentParser) -> None:
        target.add_argument("--epochs", type=int, default=100)
        target.add_argument("--learning-rate", type=float, default=8e-5)
        target.add_argument("--early-stop", type=int, default=4)
        target.add_argument("--gradient-accumulation-steps", type=int, default=1)
        target.add_argument(
            "--defer-ddp-sync",
            action="store_true",
            help="defer DDP gradient all-reduce until each accumulation update; experimental",
        )
        target.add_argument("--warm-start", type=Path)
        target.add_argument("--negative-blacklist", type=Path)
        target.add_argument(
            "--fixed-validation",
            action="store_true",
            help="consume fixed validation labels while training with random negatives",
        )
        target.add_argument(
            "--class-weighted",
            action="store_true",
            help="weight the loss so both classes carry equal total weight",
        )
        target.add_argument(
            "--rank-validation-queries",
            type=Path,
            help="fixed retrieval query CSV/JSON (enables rank-based selection)",
        )
        target.add_argument(
            "--rank-validation-candidates",
            type=Path,
            help="fixed candidate peptide list/CSV/NPY (enables rank-based selection)",
        )
        target.add_argument("--rank-validation-batch-size", type=int, default=256)
        target.add_argument("--rank-validation-every-epochs", type=int, default=2)
        target.add_argument("--rank-validation-min-epochs", type=int, default=12)
        target.add_argument("--rank-validation-patience", type=int, default=4)
        target.add_argument("--rank-validation-max-epochs", type=int, default=100)
        target.add_argument(
            "--rank-expected-queries",
            type=int,
            default=None,
            help="required explicit count for the fixed rank-query snapshot",
        )
        target.add_argument(
            "--rank-expected-candidates",
            type=int,
            default=None,
            help="required explicit count for the fixed candidate snapshot",
        )
        target.add_argument(
            "--resume-checkpoint",
            type=Path,
            help="resume training from last.pt, restoring optimizer, RNG, and epoch history",
        )
        target.add_argument(
            "--save-last-checkpoint",
            action="store_true",
            help="atomically save checkpoints/last.pt after every epoch for resuming",
        )
        target.add_argument(
            "--min-early-stop-auroc",
            type=float,
            default=None,
            help="optional warm-up guard: defer early stopping until best val AUROC reaches this floor or --min-early-stop-epoch",
        )
        target.add_argument(
            "--min-early-stop-epoch",
            type=int,
            default=1,
            help="epoch at which --min-early-stop-auroc guard lifts (default: 1)",
        )
        target.add_argument(
            "--collapse-abort-epoch",
            type=int,
            default=None,
            help="optional collapse-abort epoch; disabled when omitted",
        )
        target.add_argument(
            "--collapse-abort-auroc",
            type=float,
            default=0.54,
            help="validation AUROC threshold for optional collapse abort",
        )
        target.add_argument(
            "--collapse-abort-loss",
            type=float,
            default=0.34,
            help="training loss threshold for optional collapse abort",
        )

    train_parser = sub.add_parser("train")
    shared(train_parser)
    training(train_parser)
    train_parser.add_argument("--output-dir", type=Path, required=True)
    train_parser.set_defaults(handler=handlers["train"])

    eval_parser = sub.add_parser("eval")
    shared(eval_parser, data_dir_required=False)
    eval_parser.add_argument(
        "--test-csv",
        type=Path,
        default=None,
        help="standalone static-label test CSV to evaluate directly without a full workspace",
    )
    eval_parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="optional destination JSON path for the evaluation report",
    )
    eval_parser.add_argument("--checkpoint", type=Path, required=True)
    eval_parser.add_argument("--splits", nargs="*", default=["test"])
    eval_parser.add_argument("--rounds", type=int)
    eval_parser.add_argument(
        "--redraw-negatives",
        action="store_true",
        help="draw fresh random negatives instead of using the labels in the file; "
        "requires --negative-blacklist",
    )
    eval_parser.add_argument("--negative-blacklist", type=Path)
    eval_parser.set_defaults(handler=handlers["eval"])

    if "materialize-workspace" in handlers:
        mat_parser = sub.add_parser("materialize-workspace")
        mat_parser.add_argument(
            "--pairs",
            type=Path,
            required=True,
            help="Input curated binding pairs file (CSV, JSON, or JSONL)",
        )
        mat_parser.add_argument(
            "--output-dir",
            type=Path,
            required=True,
            help="Destination leak-free Trainer workspace directory",
        )
        mat_parser.add_argument(
            "--level",
            choices=("1", "2", "3", "4"),
            default="3",
            help="Sequence completeness level",
        )
        mat_parser.add_argument(
            "--domains",
            nargs="*",
            default=None,
            help="Optional MHC domain filter: human_I, human_II, nonhuman_I, nonhuman_II (aliases human_hla_i, human_hla_ii, nonhuman_mhc_i, nonhuman_mhc_ii are also accepted)",
        )
        mat_parser.add_argument(
            "--val-fraction",
            type=float,
            default=0.15,
            help="Receptor-cluster validation split fraction (default: 0.15; use 0.10 with --test-fraction 0.0 when evaluating exclusively on external benchmarks)",
        )
        mat_parser.add_argument(
            "--test-fraction",
            type=float,
            default=0.15,
            help="Receptor-cluster internal test split fraction (default: 0.15; set 0.0 for a 90:10 train/validation split)",
        )
        mat_parser.add_argument("--seed", type=int, default=42)
        mat_parser.set_defaults(handler=handlers["materialize-workspace"])

    if "embed-pmhc" in handlers:
        embed_parser = sub.add_parser("embed-pmhc")
        embed_parser.add_argument(
            "--targets", type=Path, required=True, help="JSON/JSONL/CSV candidate pMHC file"
        )
        embed_parser.add_argument("--asset-root", type=Path, required=True)
        embed_parser.add_argument("--checkpoint", type=Path, default=None)
        embed_parser.add_argument("--model-id", default="esm2-150M")
        embed_parser.add_argument("--layer", type=int, default=30)
        embed_parser.add_argument("--device", default="cpu")
        embed_parser.add_argument("--batch-size", type=int, default=64)
        embed_parser.add_argument("--output-npz", type=Path, required=True)
        embed_parser.set_defaults(handler=handlers["embed-pmhc"])

    if "rank-tcrs" in handlers:
        rank_parser = sub.add_parser("rank-tcrs")
        rank_parser.add_argument(
            "--targets", type=Path, required=True, help="JSON/JSONL/CSV candidate pMHC file"
        )
        rank_parser.add_argument(
            "--tcr-pool",
            type=Path,
            nargs="+",
            required=True,
            help="One or more JSON/JSONL/CSV paired TCR files or release directories",
        )
        rank_parser.add_argument("--asset-root", type=Path, required=True)
        rank_parser.add_argument("--checkpoint", type=Path, required=True)
        rank_parser.add_argument("--top-k", type=int, default=3)
        rank_parser.add_argument("--device", default="cpu")
        rank_parser.add_argument("--batch-size", type=int, default=128)
        rank_parser.add_argument("--output-jsonl", type=Path, required=True)
        rank_parser.set_defaults(handler=handlers["rank-tcrs"])

    return parser


def read_arguments(
    description: str,
    *,
    handlers: Mapping[str, TrainerHandler],
    argv: Sequence[str] | None = None,
) -> argparse.Namespace:
    """Read CLI/JSON arguments and resolve the level-specific TCR width."""

    parser = build_parser(description, handlers=handlers)
    args = parse_config_args(parser, argv)
    if args.command == "eval" and args.data_dir is None and getattr(args, "test_csv", None) is None:
        parser.error("eval requires either --data-dir or --test-csv")
    if hasattr(args, "level") and hasattr(args, "tcr_max_len"):
        args.tcr_max_len = get_tcr_width(args)
    return args
