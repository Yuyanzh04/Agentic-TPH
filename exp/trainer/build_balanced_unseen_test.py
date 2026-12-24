#!/usr/bin/env python3
"""Build fixed, degree-balanced negatives for a frozen Level IV unseen test.

The frozen positive rows are never sampled, rewritten, or replaced.  Within
each HLA group, negatives are a bipartite b-matching between the source
paired-TCR units and peptides.  The matching preserves both degrees, screens
source CDR3 endpoint groups and actual model inputs against campaign positives,
and reports a whole group as infeasible when no complete matching exists.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from typing import Iterable, Mapping

import networkx as nx
import numpy as np
import pandas as pd

from exp.trainer.data.pair_identity import cdr3_group


BASE_COLUMNS = ["pep", "hla", "hla.allele", "ab", "label", "beta", "cdr3_ab"]
REQUIRED_COLUMNS = {"pep", "hla", "hla.allele", "ab", "label"}
SOURCE_COLUMNS = ("cdr3_ab", "split_cdr3_ab", "ab_cdr3")


def _norm(value: object) -> str:
    return str(value if value is not None else "").strip().upper()


def _source_column(frame: pd.DataFrame, *, level: str) -> str:
    for column in SOURCE_COLUMNS:
        if column in frame.columns:
            return column
    if level == "III":
        return "ab"
    raise ValueError(
        "Level IV requires an explicit source CDR3 pair column: " + ", ".join(SOURCE_COLUMNS)
    )


def _prepare_frame(frame: pd.DataFrame, *, level: str, name: str) -> pd.DataFrame:
    missing = sorted(REQUIRED_COLUMNS - set(frame.columns))
    if missing:
        raise ValueError(f"{name} is missing required columns: {missing}")
    result = frame.copy()
    source = _source_column(result, level=level)
    result["pep"] = result["pep"].map(_norm)
    result["hla"] = result["hla"].map(_norm)
    result["hla.allele"] = result["hla.allele"].map(_norm)
    result["ab"] = result["ab"].map(_norm)
    result["label"] = pd.to_numeric(result["label"], errors="raise").astype(int)
    result["cdr3_ab"] = result[source].map(_norm)
    if result[["pep", "hla", "hla.allele", "ab", "cdr3_ab"]].eq("").any().any():
        raise ValueError(f"{name} contains missing required identity values")
    if "beta" not in result.columns:
        result["beta"] = result["ab"].str.rsplit("/", n=1).str[-1]
    else:
        result["beta"] = result["beta"].map(_norm)
    return result


def _find_target(campaign: Path, target: str, level: str) -> Path:
    campaign = campaign.expanduser().resolve()
    if campaign.is_file():
        return campaign
    level_dirs = ("level3", "levelIII") if level == "III" else ("level4", "levelIV")
    if campaign.name in level_dirs:
        direct = campaign / f"benchmark_{target}.csv"
        if direct.is_file():
            return direct
    candidates = [
        campaign / "workspaces" / "targets" / level_dir / f"benchmark_{target}.csv"
        for level_dir in level_dirs
    ] + [
        campaign / "inputs" / "frozen-targets" / level_dir / f"benchmark_{target}.csv"
        for level_dir in level_dirs
    ]
    candidates = [path for path in candidates if path.is_file()]
    if len(candidates) == 1:
        return candidates[0]
    if len(candidates) > 1:
        raise ValueError(
            f"multiple exact frozen targets found below campaign {campaign}: {candidates}"
        )
    candidates = sorted(
        path
        for level_dir in level_dirs
        for path in (campaign / "workspaces" / "targets" / level_dir).glob(
            f"benchmark_{target}.csv"
        )
        if path.is_file()
    )
    if len(candidates) == 1:
        return candidates[0]
    if not candidates:
        raise FileNotFoundError(
            f"frozen target benchmark_{target}.csv not found below campaign {campaign}"
        )
    raise ValueError(f"multiple frozen targets found below campaign {campaign}: {candidates}")


def _csv_paths(value: Path) -> list[Path]:
    value = value.expanduser().resolve()
    if value.is_file():
        return [value]
    if not value.is_dir():
        raise FileNotFoundError(f"corpus path does not exist: {value}")
    return sorted(value.rglob("*.csv"))


def _read_known_positive_frames(
    paths: Iterable[Path], *, level: str
) -> tuple[list[pd.DataFrame], list[str]]:
    frames: list[pd.DataFrame] = []
    used: list[str] = []
    for path in paths:
        try:
            raw = pd.read_csv(path, dtype=str, keep_default_na=False)
        except (OSError, UnicodeDecodeError, pd.errors.ParserError) as exc:
            raise ValueError(f"could not read corpus CSV {path}: {exc}") from exc
        if not REQUIRED_COLUMNS.issubset(raw.columns):
            missing = sorted(REQUIRED_COLUMNS - set(raw.columns))
            raise ValueError(f"corpus CSV {path} is missing required columns: {missing}")
        frame = _prepare_frame(raw, level=level, name=str(path))
        positive = frame[frame["label"] == 1].copy()
        if len(positive):
            frames.append(positive)
            used.append(str(path))
    return frames, used


def _identity(row: Mapping[str, object]) -> tuple[str, str, str, str]:
    source = _norm(row["cdr3_ab"])
    return _norm(row["pep"]), _norm(row["hla.allele"]), cdr3_group(source), _norm(row["ab"])


def _make_known_maps(
    frames: Iterable[pd.DataFrame],
) -> tuple[set[tuple[str, str]], set[tuple[str, str]]]:
    source_keys: set[tuple[str, str]] = set()
    model_keys: set[tuple[str, str]] = set()
    for frame in frames:
        for row in frame.to_dict("records"):
            pep, allele, group, ab = _identity(row)
            # Campaign blacklist is peptide/TCR scoped. A known positive on
            # one allele must not become an artificial negative on another.
            source_keys.add((pep, group))
            model_keys.add((pep, ab))
    return source_keys, model_keys


def _seeded_order(values: Iterable[object], rng: np.random.RandomState) -> list[object]:
    ordered = sorted(values, key=str)
    if len(ordered) < 2:
        return ordered
    return [ordered[int(i)] for i in rng.permutation(len(ordered))]


def _match_group(
    positives: pd.DataFrame,
    *,
    known_source: set[tuple[str, str]],
    known_model: set[tuple[str, str]],
    seed: int,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Return one complete group matching or an explicit infeasibility report."""

    allele = _norm(positives.iloc[0]["hla.allele"])
    hla_values = set(positives["hla"].map(_norm))
    duplicate_model_pairs = int(positives.duplicated(["pep", "ab"], keep=False).sum())
    duplicate_source_pairs = int(
        positives.assign(_group=positives["cdr3_ab"].map(cdr3_group))
        .duplicated(["pep", "_group"], keep=False)
        .sum()
    )
    positive_rows = len(positives)
    report: dict[str, object] = {
        "hla_allele": allele,
        "hla_input_sequences": sorted(hla_values),
        "positive_rows": positive_rows,
        "positive_peptides": int(positives["pep"].nunique()),
        "positive_source_tcr_units": int(
            positives.assign(_unit=list(zip(positives["cdr3_ab"], positives["ab"])))[
                "_unit"
            ].nunique()
        ),
        "duplicate_positive_model_pairs": duplicate_model_pairs,
        "duplicate_positive_source_group_pairs": duplicate_source_pairs,
        "status": "infeasible",
        "failure_reason": "",
        "maximum_matching_rows": 0,
    }
    if len(hla_values) != 1:
        report["failure_reason"] = "hla_input_sequence_conflict"
        return positives.iloc[0:0].copy(), report
    if duplicate_source_pairs:
        report["failure_reason"] = "duplicate_positive_evaluation_identity"
        return positives.iloc[0:0].copy(), report

    # A source unit retains exact source CDR3 and actual model input.  Endpoint
    # groups are used only for blacklist membership, never as output text.
    units: dict[tuple[str, str], dict[str, object]] = {}
    for row in positives.to_dict("records"):
        unit = (_norm(row["cdr3_ab"]), _norm(row["ab"]))
        units.setdefault(unit, row)
    unit_degree = Counter(
        (_norm(row["cdr3_ab"]), _norm(row["ab"])) for row in positives.to_dict("records")
    )
    peptide_degree = Counter(positives["pep"].map(_norm))
    rng = np.random.RandomState(seed)
    unit_order = _seeded_order(units, rng)
    peptide_order = _seeded_order(peptide_degree, rng)
    candidates: dict[tuple[str, str], list[str]] = {}
    edge_count = 0
    for unit in unit_order:
        source, model_ab = unit
        group = cdr3_group(source)
        allowed = []
        for peptide in peptide_order:
            if (peptide, group) in known_source:
                continue
            if (peptide, model_ab) in known_model:
                continue
            allowed.append(peptide)
        candidates[unit] = allowed
        edge_count += len(allowed)

    assignments: dict[tuple[tuple[str, str], str], int] = {}
    # Four-layer flow. The group/peptide node is the evaluation identity and
    # capacity-one prevents duplicate source endpoint groups while allowing
    # distinct source groups to share the same model input ``ab``.
    source_node, sink = "__source__", "__sink__"
    graph = nx.DiGraph()
    graph.add_node(source_node)
    graph.add_node(sink)
    unit_nodes = {}
    group_peptide_nodes = {}
    pep_nodes = {}
    for index, unit in enumerate(unit_order):
        node = ("tcr", index, unit)
        unit_nodes[unit] = node
        graph.add_edge(source_node, node, capacity=int(unit_degree[unit]))
    for index, peptide in enumerate(peptide_order):
        node = ("pep", index, peptide)
        pep_nodes[peptide] = node
        graph.add_edge(node, sink, capacity=int(peptide_degree[peptide]))
    group_peptides = sorted(
        {(cdr3_group(unit[0]), peptide) for unit in unit_order for peptide in candidates[unit]},
        key=str,
    )
    for index, group_peptide in enumerate(group_peptides):
        node = ("source_group_peptide", index, group_peptide)
        group_peptide_nodes[group_peptide] = node
        graph.add_edge(node, pep_nodes[group_peptide[1]], capacity=1)
    for unit in unit_order:
        for peptide in candidates[unit]:
            group_peptide = (cdr3_group(unit[0]), peptide)
            graph.add_edge(unit_nodes[unit], group_peptide_nodes[group_peptide], capacity=1)
    flow_value, flow = nx.maximum_flow(graph, source_node, sink, capacity="capacity")
    for unit in unit_order:
        for peptide in candidates[unit]:
            group_peptide = (cdr3_group(unit[0]), peptide)
            amount = int(flow[unit_nodes[unit]].get(group_peptide_nodes[group_peptide], 0))
            if amount:
                assignments[(unit, peptide)] = amount
    report["candidate_edges"] = edge_count
    report["maximum_matching_rows"] = int(flow_value)
    if int(flow_value) != positive_rows:
        report["failure_reason"] = "no_complete_degree_matching"
        assigned_units = Counter()
        assigned_peptides = Counter()
        for (unit, peptide), amount in assignments.items():
            assigned_units[unit] += int(amount)
            assigned_peptides[peptide] += int(amount)
        report["unmatched_tcr_units"] = int(
            sum(int(unit_degree[u]) - assigned_units[u] for u in unit_order)
        )
        report["unmatched_peptide_rows"] = int(
            sum(int(peptide_degree[p]) - assigned_peptides[p] for p in peptide_order)
        )
        return positives.iloc[0:0].copy(), report

    positive_by_peptide = {
        peptide: positives[positives["pep"] == peptide].iloc[0].to_dict()
        for peptide in peptide_order
    }
    rows: list[dict[str, object]] = []
    for unit in unit_order:
        source, model_ab = unit
        row = units[unit]
        for peptide in peptide_order:
            amount = int(assignments.get((unit, peptide), 0))
            for _ in range(amount):
                p_row = positive_by_peptide[peptide]
                negative = dict(p_row)
                negative.update(
                    {
                        "pep": peptide,
                        "hla": _norm(p_row["hla"]),
                        "hla.allele": allele,
                        "ab": model_ab,
                        "beta": _norm(row["beta"]),
                        "cdr3_ab": source,
                        "label": 0,
                    }
                )
                rows.append(negative)
    negatives = pd.DataFrame(rows)
    report["status"] = "feasible"
    report["failure_reason"] = ""
    return negatives, report


def _check_balance(positives: pd.DataFrame, negatives: pd.DataFrame) -> dict[str, object]:
    def counts(frame: pd.DataFrame, key: list[str]) -> dict[str, int]:
        if frame.empty:
            return {}
        return {
            "|".join(map(str, k if isinstance(k, tuple) else (k,))): int(v)
            for k, v in frame.groupby(key, sort=True).size().items()
        }

    pos_pep = positives.groupby("pep").size().to_dict()
    neg_pep = negatives.groupby("pep").size().to_dict()
    pos_units = (
        positives.assign(_unit=list(zip(positives["cdr3_ab"], positives["ab"])))
        .groupby("_unit")
        .size()
        .to_dict()
    )
    neg_units = (
        negatives.assign(_unit=list(zip(negatives["cdr3_ab"], negatives["ab"])))
        .groupby("_unit")
        .size()
        .to_dict()
    )
    pos_model = positives.groupby("ab").size().to_dict()
    neg_model = negatives.groupby("ab").size().to_dict()
    return {
        "peptide_counts_equal": pos_pep == neg_pep,
        "source_plus_model_counts_equal": pos_units == neg_units,
        "model_input_counts_equal": pos_model == neg_model,
        "positive_peptide_counts": counts(positives, ["pep"]),
        "negative_peptide_counts": counts(negatives, ["pep"]),
        "positive_source_plus_model_counts": counts(
            positives.assign(_unit=list(zip(positives["cdr3_ab"], positives["ab"]))), ["_unit"]
        ),
        "negative_source_plus_model_counts": counts(
            negatives.assign(_unit=list(zip(negatives["cdr3_ab"], negatives["ab"]))), ["_unit"]
        ),
    }


def build_balanced_test(
    *,
    campaign: Path,
    corpus: Iterable[Path],
    output_root: Path,
    target: str,
    level: str,
    seed: int = 42,
    expected_positive_count: int | None = None,
    cluster_labels_path: Path | None = None,
) -> dict[str, object]:
    target_path = _find_target(campaign, target, level)
    original = _prepare_frame(
        pd.read_csv(target_path, dtype=str, keep_default_na=False),
        level=level,
        name=str(target_path),
    )
    positives = original[original["label"] == 1].copy().reset_index(drop=True)
    # This stable identifier is the join key for original, feasible-subset,
    # balanced and later prediction tables.  Frozen files may already provide
    # one; otherwise the source row index is sufficient for this run.
    if "row_id" not in original.columns:
        original["row_id"] = (
            original["frozen_row_id"].astype(str)
            if "frozen_row_id" in original.columns
            else pd.Series(np.arange(len(original)), index=original.index).astype(str)
        )
    positives = original[original["label"] == 1].copy().reset_index(drop=True)
    if expected_positive_count is None and level == "IV" and target == "unseen26_clustered":
        # The frozen campaign contract calls for exactly 1,913 clustered-IV
        # positives.  Keep this guard explicit so a wrong target cannot silently
        # produce a smaller or different exam.
        expected_positive_count = 1913
    if expected_positive_count is not None and len(positives) != expected_positive_count:
        raise ValueError(
            f"frozen positive count for {target} is {len(positives)}, expected {expected_positive_count}"
        )
    known_frames, known_paths = _read_known_positive_frames(corpus, level=level)
    # Always include the frozen positives in the blacklist, even if --corpus is
    # a training-only directory.  The caller's corpus remains the source of all
    # other campaign positives.
    known_frames = [*known_frames, positives]
    known_source, known_model = _make_known_maps(known_frames)

    group_reports: list[dict[str, object]] = []
    negative_frames: list[pd.DataFrame] = []
    feasible_alleles: list[str] = []
    for allele, group in positives.groupby("hla.allele", sort=True):
        negatives, report = _match_group(
            group.reset_index(drop=True),
            known_source=known_source,
            known_model=known_model,
            seed=seed,
        )
        group_reports.append(report)
        if report["status"] == "feasible":
            feasible_alleles.append(str(allele))
            negative_frames.append(negatives)

    feasible_positive = positives[positives["hla.allele"].isin(feasible_alleles)].copy()
    negatives = (
        pd.concat(negative_frames, ignore_index=True)
        if negative_frames
        else positives.iloc[0:0].copy()
    )
    balanced = pd.concat([feasible_positive, negatives], ignore_index=True)
    # The positive row IDs remain their source IDs.  Negatives get deterministic
    # IDs so a prediction table can be joined back without relying on row order.
    if len(negatives):
        negative_ids = [
            f"negative:{_norm(row['hla.allele'])}:{index}"
            for index, row in enumerate(negatives.to_dict("records"))
        ]
        balanced.loc[len(feasible_positive) :, "row_id"] = negative_ids
    out = output_root.expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    original.to_csv(out / "original_full.csv", index=False)
    original[original["hla.allele"].isin(feasible_alleles)].to_csv(
        out / "feasible_hla_old_subset.csv", index=False
    )
    balanced.to_csv(out / "balanced.csv", index=False)
    pd.DataFrame(group_reports).to_csv(out / "group_feasibility.csv", index=False)

    balance = _check_balance(feasible_positive, negatives)

    def eval_keys(frame):
        return {
            (pep, allele, cdr3_group(cdr3))
            for pep, allele, cdr3 in zip(frame["pep"], frame["hla.allele"], frame["cdr3_ab"])
        }

    positive_keys = eval_keys(feasible_positive)
    negative_keys = eval_keys(negatives)
    source_negative_keys = {
        (_norm(row["pep"]), cdr3_group(_norm(row["cdr3_ab"])))
        for row in negatives.to_dict("records")
    }
    known_negative_collisions = len(source_negative_keys & known_source)
    duplicate_negative_keys = len(negative_keys) - len(negatives)
    train_valid_paths = [
        Path(path) for path in known_paths if re.search(r"(?:train|valid)", Path(path).name, re.I)
    ]
    train_valid_frames, _ = _read_known_positive_frames(train_valid_paths, level=level)
    train_valid_source, _ = _make_known_maps(train_valid_frames)
    target_peptides = set(positives["pep"])
    peptide_overlap = sum(
        int(frame["pep"].isin(target_peptides).sum()) for frame in train_valid_frames
    )
    source_overlap = len(
        {
            (_norm(row["pep"]), _norm(row["hla.allele"]), cdr3_group(_norm(row["cdr3_ab"])))
            for frame in train_valid_frames
            for row in frame.to_dict("records")
        }
        & {
            (_norm(row["pep"]), _norm(row["hla.allele"]), cdr3_group(_norm(row["cdr3_ab"])))
            for row in positives.to_dict("records")
        }
    )
    familiarity_rows = []
    known_units = {
        (_norm(row["cdr3_ab"]), _norm(row["ab"]))
        for frame in train_valid_frames
        for row in frame.to_dict("records")
    }
    for row in pd.concat([feasible_positive, negatives], ignore_index=True).to_dict("records"):
        unit = (_norm(row["cdr3_ab"]), _norm(row["ab"]))
        familiarity_rows.append(
            {
                "hla.allele": _norm(row["hla.allele"]),
                "pep": _norm(row["pep"]),
                "label": int(row["label"]),
                "cdr3_ab": unit[0],
                "ab": unit[1],
                "seen_in_train_valid": int(unit in known_units),
            }
        )
    familiarity = pd.DataFrame(familiarity_rows)
    # If the caller gives three corpus roots (for example hitph, tph25 and
    # tph26), expose one familiarity/peptide-coverage column per root.  The
    # generic names keep the interface independent of local directory layout.
    for corpus_index, corpus_path in enumerate(corpus, start=1):
        corpus_frames, _ = _read_known_positive_frames(_csv_paths(Path(corpus_path)), level=level)
        corpus_units = {
            (_norm(row["cdr3_ab"]), _norm(row["ab"]))
            for frame in corpus_frames
            for row in frame.to_dict("records")
        }
        corpus_peptides = {
            _norm(row["pep"]) for frame in corpus_frames for row in frame.to_dict("records")
        }
        unit_column = f"seen_tcr_corpus_{corpus_index}"
        peptide_column = f"peptide_in_corpus_{corpus_index}"
        familiarity[unit_column] = [
            int((_norm(row["cdr3_ab"]), _norm(row["ab"])) in corpus_units)
            for row in familiarity.to_dict("records")
        ]
        familiarity[peptide_column] = familiarity["pep"].map(
            lambda peptide: int(_norm(peptide) in corpus_peptides)
        )
    familiarity.to_csv(out / "familiarity_baseline.csv", index=False)
    if cluster_labels_path is not None:
        cluster_path = Path(cluster_labels_path).expanduser().resolve()
        labels = json.loads(cluster_path.read_text(encoding="utf-8"))
        if not isinstance(labels, dict):
            raise ValueError(f"cluster labels must be a JSON object: {cluster_path}")
        (out / "cluster_labels_used.json").write_text(
            json.dumps(
                {str(key): value for key, value in labels.items()}, ensure_ascii=False, indent=2
            )
            + "\n",
            encoding="utf-8",
        )
        cluster_ids = positives["pep"].map(lambda peptide: labels.get(str(peptide)))
        if cluster_ids.isna().any():
            missing = sorted(set(positives.loc[cluster_ids.isna(), "pep"]))
            raise ValueError(f"cluster labels do not cover frozen target peptides: {missing[:10]}")
        # A compact mapping is useful to downstream bootstrap code and does
        # not alter source rows or decide the holdout itself.
        pd.DataFrame(
            {"pep": sorted(labels), "cluster_id": [labels[key] for key in sorted(labels)]}
        ).to_csv(out / "cluster_peptide_map.csv", index=False)
    checks = {
        "target": target,
        "level": level,
        "seed": seed,
        "target_path": str(target_path),
        "cluster_labels_path": str(cluster_labels_path) if cluster_labels_path else None,
        "corpus_paths_with_positive_rows": known_paths,
        "positive_rows_frozen": int(len(positives)),
        "feasible_hla_groups": len(feasible_alleles),
        "failed_hla_groups": len(group_reports) - len(feasible_alleles),
        "feasible_positive_rows": int(len(feasible_positive)),
        "balanced_negative_rows": int(len(negatives)),
        "feasible_hla_alleles": feasible_alleles,
        "balance": balance,
        "leakage": {
            "negative_known_positive_endpoint_group_collisions": known_negative_collisions,
            "negative_duplicate_evaluation_keys": duplicate_negative_keys,
            "negative_positive_source_group_key_collisions": len(positive_keys & negative_keys),
            "train_valid_unseen_peptide_rows": peptide_overlap,
            "train_valid_source_endpoint_group_overlap": source_overlap,
        },
        "familiarity_baseline": {
            "expected_auroc": 0.5,
            "status": "theoretical_only",
            "definition": "balanced TCR degrees give identical corpus familiarity to positive and negative rows; this script does not claim a three-corpus measured AUROC",
        },
    }
    failures = []
    for key in (
        "peptide_counts_equal",
        "source_plus_model_counts_equal",
        "model_input_counts_equal",
    ):
        if not balance[key]:
            failures.append(f"balance.{key}")
    for key, value in checks["leakage"].items():
        if value:
            failures.append(f"leakage.{key}")
    if len(negatives) != len(feasible_positive):
        failures.append("positive_negative_row_count")
    checks["validation_failures"] = failures
    (out / "checks.json").write_text(
        json.dumps(checks, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    if failures:
        raise RuntimeError(f"balanced unseen validation failed: {', '.join(failures)}")
    return checks


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--campaign",
        "--campaign-root",
        dest="campaign",
        type=Path,
        required=True,
        help="campaign root or explicit frozen benchmark CSV",
    )
    parser.add_argument(
        "--corpus",
        "--corpus-root",
        dest="corpus",
        type=Path,
        action="append",
        required=True,
        help="training/campaign corpus CSV or directory; repeatable",
    )
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument(
        "--target", choices=("unseen26_clustered", "unseen26_hitph"), help="build one target"
    )
    parser.add_argument(
        "--targets",
        nargs="+",
        choices=("unseen26_clustered", "unseen26_hitph"),
        help="build one or both targets in the supplied order; clustered first is recommended",
    )
    parser.add_argument("--level", choices=("III", "IV"), default="IV")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--expected-positive-count", type=int)
    parser.add_argument(
        "--cluster-labels", type=Path, help="optional full-reference peptide->cluster JSON"
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    targets = args.targets or ([args.target] if args.target else ["unseen26_clustered"])
    if args.targets and args.target:
        raise SystemExit("use --target or --targets, not both")
    paths = [path for value in args.corpus for path in _csv_paths(value)]
    results = {}
    for target in targets:
        target_output = args.output_root / target if len(targets) > 1 else args.output_root
        results[target] = build_balanced_test(
            campaign=args.campaign,
            corpus=paths,
            output_root=target_output,
            target=target,
            level=args.level,
            seed=args.seed,
            expected_positive_count=args.expected_positive_count,
            cluster_labels_path=args.cluster_labels,
        )
    print(
        json.dumps(
            results if len(targets) > 1 else results[targets[0]],
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
