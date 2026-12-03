#!/usr/bin/env python3
"""Agentic-TPH predictor training, evaluation, pMHC embedding, and TCR ranking CLI.

Examples:
    python scripts/run_trainer_native.py train \
        --data-dir ./data/workspace --asset-root ./data/trainer_assets \
        --model-id esm2-150M --level 3 --output-dir ./runs/trainer_model

    python scripts/run_trainer_native.py eval \
        --test-csv ./data/eval_pairs.csv --asset-root ./data/trainer_assets \
        --checkpoint ./runs/trainer_model/esm2-150M_fold0_best.pt \
        --output-json ./runs/eval_report.json
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core_engine.trainer.cli_config import write_resolved_config
from core_engine.trainer.native import EvalConfig, loop as native_loop
from core_engine.trainer.parameters import (
    DEFAULT_TOLERANCE as DEFAULT_TOLERANCE,
    build_base_config as _base,
    build_parser as _build_parser,
    build_train_config as _train_config,
    read_arguments as _read_arguments,
)


def command_materialize_workspace(args: argparse.Namespace) -> dict[str, Any]:
    import csv
    import gzip
    from core_engine.trainer.data.balanced_pairing import materialize_training_workspace

    p = Path(args.pairs).expanduser().resolve()
    if p.suffix.lower() == ".jsonl":
        pairs = [
            json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()
        ]
    elif p.suffix.lower() == ".json":
        loaded = json.loads(p.read_text(encoding="utf-8"))
        pairs = list(loaded.get("records") if isinstance(loaded, dict) else loaded)
    else:
        opener = (
            (lambda fp: gzip.open(fp, "rt", encoding="utf-8", newline=""))
            if p.name.lower().endswith(".gz")
            else (lambda fp: fp.open("r", encoding="utf-8", newline=""))
        )
        with opener(p) as handle:
            pairs = [dict(r) for r in csv.DictReader(handle)]
    return materialize_training_workspace(
        pairs,
        Path(args.output_dir).expanduser().resolve(),
        level=str(args.level),
        domains=args.domains,
        val_fraction=float(args.val_fraction),
        test_fraction=float(args.test_fraction),
        seed=int(args.seed),
    )


def command_train(args: argparse.Namespace) -> dict[str, Any]:
    return native_loop.train(_train_config(args, args.output_dir)).to_dict()


def _resolve_checkpoint(path: Path) -> Path:
    """Resolve either an explicit checkpoint `.pt` file or a run directory."""
    path = Path(path)
    if path.is_file():
        return path
    result_path = path / "training_result.json"
    if result_path.is_file():
        try:
            result = json.loads(result_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"cannot read training result {result_path}") from exc
        best = result.get("best_checkpoint")
        if best:
            best_path = Path(str(best)).expanduser()
            candidates_from_record = (
                (path / best_path, best_path) if not best_path.is_absolute() else (best_path,)
            )
            for candidate in candidates_from_record:
                candidate = candidate.resolve()
                if candidate.name != "last.pt" and candidate.is_file():
                    return candidate
    candidates = sorted(
        (item for item in path.glob("*.pt") if item.name != "last.pt"),
        key=lambda item: item.stat().st_mtime,
    )
    if not candidates:
        raise FileNotFoundError(f"no checkpoint found under {path}")
    return candidates[-1]


def command_eval(args: argparse.Namespace) -> dict[str, Any]:
    report = native_loop.evaluate(
        EvalConfig(
            base=_base(args),
            checkpoint=_resolve_checkpoint(args.checkpoint),
            splits=tuple(args.splits),
            rounds=args.rounds,
            redraw_negatives=args.redraw_negatives,
            negative_blacklist=args.negative_blacklist,
            test_csv=getattr(args, "test_csv", None),
        )
    )
    input_fields = (
        "pep_max_len",
        "tcr_max_len",
        "hla_max_len",
        "plm_input",
        "plm_output",
        "head_type",
        "finetune",
    )
    requested_base = _base(args)
    report["requested_input_settings"] = {
        name: getattr(requested_base, name) for name in input_fields
    }
    report["actual_input_settings"] = dict(report["input_settings"])
    return report


def command_embed_pmhc(args: argparse.Namespace) -> dict[str, Any]:
    from core_engine.trainer.native.representations import extract_pmhc_embeddings

    ckpt = _resolve_checkpoint(args.checkpoint) if args.checkpoint is not None else None
    return extract_pmhc_embeddings(
        args.targets,
        asset_root=args.asset_root,
        output_npz=args.output_npz,
        checkpoint=ckpt,
        model_id=args.model_id,
        layer=args.layer,
        device=args.device,
        batch_size=args.batch_size,
    )


def command_rank_tcrs(args: argparse.Namespace) -> dict[str, Any]:
    from core_engine.trainer.native.representations import rank_domain_tcr_clonotypes

    return rank_domain_tcr_clonotypes(
        args.targets,
        args.tcr_pool,
        asset_root=args.asset_root,
        checkpoint=_resolve_checkpoint(args.checkpoint),
        output_jsonl=args.output_jsonl,
        top_k=args.top_k,
        device=args.device,
        batch_size=args.batch_size,
    )


def command_summarize_seeds(args: argparse.Namespace) -> dict[str, Any]:
    import numpy as np

    paths = [Path(p).expanduser().resolve() for p in args.eval_jsons]
    per_split_metrics: dict[str, dict[str, list[float]]] = {}
    checkpoints: list[str] = []
    for p in paths:
        doc = json.loads(p.read_text(encoding="utf-8"))
        if doc.get("checkpoint"):
            checkpoints.append(str(doc["checkpoint"]))
        splits_obj = doc.get("splits") or {}
        for split_name, metrics in splits_obj.items():
            if not isinstance(metrics, dict):
                continue
            bucket = per_split_metrics.setdefault(str(split_name), {})
            for m_key, m_val in metrics.items():
                if isinstance(m_val, (int, float)) and not isinstance(m_val, bool):
                    val_f = float(m_val)
                    if not np.isnan(val_f):
                        bucket.setdefault(str(m_key), []).append(val_f)

    aggregated: dict[str, dict[str, dict[str, float | int]]] = {}
    for split_name, metric_lists in sorted(per_split_metrics.items()):
        aggregated[split_name] = {}
        for m_key, vals in sorted(metric_lists.items()):
            arr = np.asarray(vals, dtype=np.float64)
            ddof = 1 if arr.size >= 2 else 0
            aggregated[split_name][m_key] = {
                "n_seeds": int(arr.size),
                "mean": round(float(np.mean(arr)), 6),
                "std": round(float(np.std(arr, ddof=ddof)), 6),
            }
    return {
        "status": "ok",
        "seed_count": len(paths),
        "eval_files": [str(p) for p in paths],
        "checkpoints": checkpoints,
        "splits": aggregated,
    }


def _command_handlers() -> dict[str, Any]:
    return {
        "materialize-workspace": command_materialize_workspace,
        "train": command_train,
        "eval": command_eval,
        "embed-pmhc": command_embed_pmhc,
        "rank-tcrs": command_rank_tcrs,
        "summarize-seeds": command_summarize_seeds,
    }


def build_parser() -> argparse.ArgumentParser:
    return _build_parser(description=__doc__ or "", handlers=_command_handlers())


def read_arguments(argv: list[str] | None = None) -> argparse.Namespace:
    return _read_arguments(__doc__ or "", handlers=_command_handlers(), argv=argv)


def main() -> int:
    args = read_arguments()
    is_main_process = int(os.environ.get("RANK", "0")) == 0
    output_json = (
        getattr(args, "output_json", None) if args.command in {"eval", "summarize-seeds"} else None
    )
    if args.command == "eval":
        if output_json is not None:
            out_file = Path(output_json)
            out_file.parent.mkdir(parents=True, exist_ok=True)
            resolved_path = out_file.parent / "evaluation_requested_config.json"
        else:
            checkpoint = Path(args.checkpoint)
            resolved_path = (
                checkpoint if checkpoint.is_dir() else checkpoint.parent
            ) / "evaluation_requested_config.json"
    elif args.command == "materialize-workspace":
        out_dir = Path(args.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        resolved_path = out_dir / "materialize_requested_config.json"
    elif args.command == "summarize-seeds":
        resolved_path = None
    elif args.command in {"embed-pmhc", "rank-tcrs"}:
        target_out = Path(args.output_npz if args.command == "embed-pmhc" else args.output_jsonl)
        target_out.parent.mkdir(parents=True, exist_ok=True)
        resolved_path = target_out.parent / f"{args.command}_requested_config.json"
    else:
        resolved_path = Path(args.output_dir) / "resolved_config.json"
    if is_main_process and resolved_path is not None:
        try:
            write_resolved_config(args, resolved_path)
        except OSError:
            if args.command != "eval":
                raise
    report = args.handler(args)
    if is_main_process:
        rendered = json.dumps(report, indent=2, ensure_ascii=False)
        if output_json is not None:
            Path(output_json).write_text(rendered + "\n", encoding="utf-8")
        print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
