#!/usr/bin/env python3
"""Feature-group attribution ablations for Agentic-TPH Recommender (HGB).

Evaluates the paper's feature-group removals using the validation-selected
three-seed HGB hyperparameters (`max_leaf_nodes=31`, `learning_rate=0.1`,
`l2_regularization=0.1`):
- `no_embedding` (drops the 5 pMHC similarity features -> 33 retained)
- `no_personalization` (drops all 20 history-conditioned features -> 18 retained)
- `no_source_annotations` (drops the 8 antigen/category metadata flags -> 30 retained)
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
    FEATURE_NAMES,
    SELECTED_HGB_CONFIG,
    build_hgb_training_data,
    equal_weight_ndcg10,
    fit_hgb,
    load_prepared,
    macro_summary,
    primary_queries,
    score_hgb_queries,
    write_jsonl,
)

EMBEDDING_FEATURES = frozenset(
    {
        "embedding_max_cosine",
        "embedding_mean_cosine",
        "embedding_min_cosine",
        "embedding_top3_mean_cosine",
        "embedding_max_mean_cosine",
    }
)
PERSONALIZATION_FEATURES = frozenset(
    {
        *EMBEDDING_FEATURES,
        "public_itemcf_sum",
        "public_itemcf_max",
        "log_history_item_count",
        "log_history_paper_version_count",
        "mhc_class_match",
        "mhc_species_match",
        "mhc_allele_match",
        "antigen_match",
        "category_match",
        "history_annotation_coverage",
        "history_annotation_missing",
        "has_history",
        "collab_history_cooccurrence_sum",
        "collab_history_cooccurrence_max",
        "collab_known_coauthor_item_affinity",
    }
)
SOURCE_ANNOTATION_FEATURES = frozenset(
    {
        "antigen_match",
        "antigen_candidate_known",
        "category_match",
        "category_candidate_known",
        "history_annotation_coverage",
        "history_annotation_missing",
        "candidate_annotation_coverage",
        "candidate_annotation_missing",
    }
)

CONTROL_SPECS: dict[str, frozenset[str]] = {
    "no_embedding": EMBEDDING_FEATURES,
    "no_personalization": PERSONALIZATION_FEATURES,
    "no_source_annotations": SOURCE_ANNOTATION_FEATURES,
}


def retained_column_indices(control: str) -> list[int]:
    if control not in CONTROL_SPECS:
        raise ValueError(f"unknown attribution control {control!r}")
    excluded = CONTROL_SPECS[control]
    return [i for i, name in enumerate(FEATURE_NAMES) if name not in excluded]


def run_attribution_controls(
    data_root: Path,
    embedding_npz: Path,
    output_dir: Path,
    *,
    task: str = "benchmark",
    embedding_key: str = "finetuned_layer_30",
    eval_split: str = "validation",
    controls: Sequence[str] = tuple(CONTROL_SPECS),
    seeds: Sequence[int] = DEFAULT_SEEDS,
) -> list[dict[str, Any]]:
    data = load_prepared(data_root, task, embedding_npz, embedding_key, phase="all")
    train_q = primary_queries(
        [q for q in data.queries if q.get("split") == "train"], renormalize_source_weights=True
    )
    eval_q = primary_queries(
        [
            q
            for q in data.queries
            if q.get("split") == eval_split
            or (eval_split == "validation" and q.get("split") == "val")
        ]
    )
    all_rows: list[dict[str, Any]] = []
    all_summaries: list[dict[str, Any]] = []
    for control in controls:
        cols = retained_column_indices(control)
        models = {}
        for seed in seeds:
            X, y, w = build_hgb_training_data(data, train_q, seed)
            models[seed] = fit_hgb(
                X[:, cols],
                y,
                w,
                SELECTED_HGB_CONFIG,
                seed,
                output_dir / control / f"hgb_seed{seed}.joblib",
            )
        rows = score_hgb_queries(data, eval_q, models, method=f"hgb_{control}", column_indices=cols)
        all_rows.extend(rows)
        all_summaries.extend(macro_summary(rows))

    write_jsonl(output_dir / f"attribution_controls_{eval_split}_metrics.jsonl", all_rows)
    write_jsonl(output_dir / f"attribution_controls_{eval_split}_summary.jsonl", all_summaries)
    return all_summaries


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run feature-group ablation controls for three-seed HGB."
    )
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--task", choices=("benchmark", "temporal"), default="benchmark")
    parser.add_argument("--embedding-npz", type=Path, required=True)
    parser.add_argument("--embedding-key", default="finetuned_layer_30")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--eval-split", choices=("validation", "test"), default="validation")
    parser.add_argument("--control", action="append", dest="controls", choices=tuple(CONTROL_SPECS))
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    args = parser.parse_args(argv)
    summaries = run_attribution_controls(
        args.data_root,
        args.embedding_npz,
        args.output_dir,
        task=args.task,
        embedding_key=args.embedding_key,
        eval_split=args.eval_split,
        controls=tuple(args.controls or CONTROL_SPECS),
        seeds=tuple(args.seeds),
    )
    report = {
        m: equal_weight_ndcg10(summaries, m) for m in sorted({str(s["method"]) for s in summaries})
    }
    print(json.dumps({"status": "ok", "equal_weight_ndcg10": report}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
