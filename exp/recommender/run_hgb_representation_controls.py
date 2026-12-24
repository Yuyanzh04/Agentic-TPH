#!/usr/bin/env python3
"""Paired pMHC representation controls for Agentic-TPH Recommender (HGB).

Refits the validation-selected three-seed HGB configuration (`max_leaf_nodes=31`,
`learning_rate=0.1`, `l2_regularization=0.1`) across:
- `finetuned_layer_30` (primary)
- `finetuned_layer_10`
- `pretrained_layer_30`
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import json
from pathlib import Path
import sys
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from exp.recommender.run_research_direction import (
    DEFAULT_SEEDS,
    SELECTED_HGB_CONFIG,
    available_layer_key_in_npz,
    build_hgb_training_data,
    equal_weight_ndcg10,
    fit_hgb,
    load_prepared,
    macro_summary,
    primary_queries,
    score_hgb_queries,
    with_embedding,
    write_jsonl,
)

DEFAULT_TARGET_EMBEDDINGS = ("finetuned_layer_30", "finetuned_layer_10", "pretrained_layer_30")


def run_representation_controls(
    data_root: Path,
    embedding_npz: Path,
    output_dir: Path,
    *,
    pretrained_embedding_npz: Path | None = None,
    task: str = "benchmark",
    eval_split: str = "validation",
    target_keys: Sequence[str] = DEFAULT_TARGET_EMBEDDINGS,
    seeds: Sequence[int] = DEFAULT_SEEDS,
) -> list[dict[str, Any]]:
    base = load_prepared(data_root, task, embedding_npz, "finetuned_layer_30", phase="all")
    train_q = primary_queries(
        [q for q in base.queries if q.get("split") == "train"], renormalize_source_weights=True
    )
    eval_q = primary_queries(
        [
            q
            for q in base.queries
            if q.get("split") == eval_split
            or (eval_split == "validation" and q.get("split") == "val")
        ]
    )
    all_rows: list[dict[str, Any]] = []
    all_summaries: list[dict[str, Any]] = []
    for target in target_keys:
        layer = 10 if "layer_10" in target else 30
        finetuned = not target.startswith("pretrained_")
        source_npz = (
            pretrained_embedding_npz
            if (not finetuned and pretrained_embedding_npz is not None)
            else embedding_npz
        )
        resolved_key = available_layer_key_in_npz(source_npz, layer, finetuned=finetuned)
        if source_npz != embedding_npz:
            target_data = load_prepared(data_root, task, source_npz, resolved_key, phase="all")
        else:
            target_data = with_embedding(base, resolved_key)
        models = {}
        for seed in seeds:
            X, y, w = build_hgb_training_data(target_data, train_q, seed)
            models[seed] = fit_hgb(
                X, y, w, SELECTED_HGB_CONFIG, seed, output_dir / target / f"hgb_seed{seed}.joblib"
            )
        rows = score_hgb_queries(target_data, eval_q, models, method=f"hgb_{target}")
        all_rows.extend(rows)
        all_summaries.extend(macro_summary(rows))

    write_jsonl(output_dir / f"representation_controls_{eval_split}_metrics.jsonl", all_rows)
    write_jsonl(output_dir / f"representation_controls_{eval_split}_summary.jsonl", all_summaries)
    return all_summaries


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Refit three-seed HGB across pMHC embedding layers."
    )
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--task", choices=("benchmark", "temporal"), default="benchmark")
    parser.add_argument("--embedding-npz", type=Path, required=True)
    parser.add_argument(
        "--pretrained-embedding-npz",
        type=Path,
        default=None,
        help="Optional separate NPZ containing pretrained embeddings (with pretrained_layer_* or encoder_source='pretrained').",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--eval-split", choices=("validation", "test"), default="validation")
    parser.add_argument(
        "--target-embedding-key",
        action="append",
        dest="target_keys",
        choices=DEFAULT_TARGET_EMBEDDINGS,
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    args = parser.parse_args(argv)
    summaries = run_representation_controls(
        args.data_root,
        args.embedding_npz,
        args.output_dir,
        pretrained_embedding_npz=args.pretrained_embedding_npz,
        task=args.task,
        eval_split=args.eval_split,
        target_keys=tuple(args.target_keys or DEFAULT_TARGET_EMBEDDINGS),
        seeds=tuple(args.seeds),
    )
    report = {
        m: equal_weight_ndcg10(summaries, m) for m in sorted({str(s["method"]) for s in summaries})
    }
    print(json.dumps({"status": "ok", "equal_weight_ndcg10": report}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
