#!/usr/bin/env python3
"""Metrics, cluster-bootstrap CIs, and stratified evaluation for Recommender benchmarks."""

from __future__ import annotations

import argparse
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
import csv
import json
import math
from pathlib import Path
from typing import Any

import numpy as np


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                obj = json.loads(line)
                if isinstance(obj, dict):
                    rows.append(obj)
    return rows


def write_jsonl(path: str | Path, rows: Iterable[Mapping[str, Any]]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(dict(row), ensure_ascii=False, sort_keys=True) + "\n")


def write_csv(
    path: str | Path, rows: Sequence[Mapping[str, Any]], fieldnames: Sequence[str]
) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fieldnames))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k) for k in fieldnames})


class UnionFind:
    """Disjoint-set structure for grouping coauthor-linked queries in cluster bootstrap."""

    def __init__(self, items: Iterable[str] = ()) -> None:
        self.parent: dict[str, str] = {}
        for item in items:
            self.parent[str(item)] = str(item)

    def find(self, x: str) -> str:
        x = str(x)
        if x not in self.parent:
            self.parent[x] = x
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def dependency_components(queries: Sequence[Mapping[str, Any]]) -> dict[str, str]:
    """Assign each query to a connected coauthor-group cluster ID."""
    uf = UnionFind()
    group_owner: dict[str, str] = {}
    for q in queries:
        qid = str(q["query_id"])
        uf.find(qid)
        groups = list(map(str, q.get("source_group_ids") or ()))
        if q.get("source_group_id"):
            groups.append(str(q["source_group_id"]))
        if q.get("person_id"):
            groups.append(f"person:{q['person_id']}")
        for g in groups:
            if g in group_owner:
                uf.union(qid, group_owner[g])
            else:
                group_owner[g] = qid
    return {str(q["query_id"]): uf.find(str(q["query_id"])) for q in queries}


def metrics_at_k(ranked: Sequence[int], positives: set[int], k: int) -> dict[str, float]:
    dcg = sum(
        1.0 / math.log2(rank + 1) for rank, idx in enumerate(ranked[:k], 1) if int(idx) in positives
    )
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, min(len(positives), k) + 1))
    hits = sum(1 for idx in ranked[:k] if int(idx) in positives)
    return {
        f"NDCG@{k}": dcg / idcg if idcg else 0.0,
        f"Recall@{k}": hits / len(positives) if positives else 0.0,
    }


def history_length_bin(count: int) -> str:
    if count <= 1:
        return "1"
    if count <= 5:
        return "2-5"
    if count <= 10:
        return "6-10"
    return ">10"


def macro_summary(
    rows: Sequence[Mapping[str, Any]], *, group_keys: Sequence[str] = ("task", "split", "method")
) -> list[dict[str, Any]]:
    buckets: dict[tuple[str, ...], dict[str, list[Mapping[str, Any]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for row in rows:
        bucket_key = tuple(str(row.get(k, "all")) for k in group_keys)
        buckets[bucket_key][str(row["query_id"])].append(row)
    out: list[dict[str, Any]] = []
    for key, by_query in sorted(buckets.items()):
        rec: dict[str, Any] = {k: v for k, v in zip(group_keys, key)}
        rec["query_count"] = len(by_query)
        for m in ("NDCG@10", "NDCG@50", "NDCG@100", "Recall@10", "Recall@50", "Recall@100"):
            per_q = []
            for q_rows in by_query.values():
                present = [float(v[m]) for v in q_rows if m in v and v[m] is not None]
                if present:
                    per_q.append(sum(present) / len(present))
            if per_q:
                rec[m] = sum(per_q) / len(per_q)
        out.append(rec)
    return out


def _filter_single_method(
    rows: Sequence[Mapping[str, Any]], method_name: str | None, label: str
) -> list[Mapping[str, Any]]:
    if method_name is not None:
        filtered = [r for r in rows if str(r.get("method", "")) == method_name]
        if not filtered:
            raise ValueError(f"{label} contains no rows with method={method_name!r}")
        return filtered
    methods = sorted({str(r["method"]) for r in rows if r.get("method") not in (None, "")})
    if len(methods) > 1:
        raise ValueError(
            f"{label} contains multiple methods {methods}; specify {label.replace('rows_', 'method_')} or split input"
        )
    return list(rows)


def paired_cluster_bootstrap(
    rows_a: Sequence[Mapping[str, Any]],
    rows_b: Sequence[Mapping[str, Any]],
    *,
    metric: str = "NDCG@10",
    method_a: str | None = None,
    method_b: str | None = None,
    clusters_by_query: Mapping[str, str] | None = None,
    n_resamples: int = 1000,
    seed: int = 20261104,
) -> dict[str, Any]:
    """Two-sided 95% cluster-bootstrap CI of equal-weight task-macro mean(A - B).

    Averages multiple random seeds per ``(task, query_id)`` before computing
    paired differences, ensuring seed order independence and equal task weighting.
    Rejects multi-method inputs unless ``method_a`` / ``method_b`` are supplied.
    """
    filtered_a = _filter_single_method(rows_a, method_a, "rows_a")
    filtered_b = _filter_single_method(rows_b, method_b, "rows_b")

    vals_a: dict[tuple[str, str], list[float]] = defaultdict(list)
    vals_b: dict[tuple[str, str], list[float]] = defaultdict(list)
    for r in filtered_a:
        vals_a[(str(r.get("task", "")), str(r["query_id"]))].append(float(r[metric]))
    for r in filtered_b:
        vals_b[(str(r.get("task", "")), str(r["query_id"]))].append(float(r[metric]))

    shared = sorted(set(vals_a) & set(vals_b))
    if not shared:
        raise ValueError("no overlapping (task, query_id) pairs for paired bootstrap")

    tasks = sorted({t for t, _ in shared})
    inferred_clusters: dict[str, str] = {}
    if clusters_by_query is None:
        has_group_info = any(
            r.get("source_group_id") or r.get("source_group_ids") or r.get("person_id")
            for r in (*filtered_a, *filtered_b)
        )
        if has_group_info:
            inferred_clusters = dependency_components([*filtered_a, *filtered_b])
    cluster_of = (
        (lambda qid: str(clusters_by_query.get(qid, inferred_clusters.get(qid, qid))))
        if clusters_by_query is not None
        else (lambda qid: inferred_clusters.get(qid, qid))
    )
    cluster_ids = sorted({cluster_of(qid) for _, qid in shared})
    c_index = {cid: i for i, cid in enumerate(cluster_ids)}
    t_index = {t: i for i, t in enumerate(tasks)}
    n_c, n_t = len(cluster_ids), len(tasks)

    # Accumulate per-(cluster, task) sums and counts for fast vectorized resampling
    sums = np.zeros((n_c, n_t), dtype=np.float64)
    counts = np.zeros((n_c, n_t), dtype=np.float64)
    for task, qid in shared:
        diff = (sum(vals_a[(task, qid)]) / len(vals_a[(task, qid)])) - (
            sum(vals_b[(task, qid)]) / len(vals_b[(task, qid)])
        )
        ci, ti = c_index[cluster_of(qid)], t_index[task]
        sums[ci, ti] += diff
        counts[ci, ti] += 1.0

    def _task_macro(s_mat: np.ndarray, c_mat: np.ndarray) -> float:
        valid = c_mat > 0
        if not np.any(valid):
            return 0.0
        return float(np.mean(s_mat[valid] / c_mat[valid]))

    point = _task_macro(sums.sum(axis=0), counts.sum(axis=0))
    rng = np.random.default_rng(seed)
    draws = np.empty(n_resamples, dtype=np.float64)
    for i in range(n_resamples):
        idx = rng.integers(0, n_c, size=n_c)
        draws[i] = _task_macro(sums[idx].sum(axis=0), counts[idx].sum(axis=0))

    return {
        "metric": metric,
        "point_diff": point,
        "ci_low": float(np.percentile(draws, 2.5)),
        "ci_high": float(np.percentile(draws, 97.5)),
        "n_tasks": n_t,
        "n_queries": len(shared),
        "n_clusters": n_c,
        "n_resamples": n_resamples,
        "seed": seed,
    }


def _cmd_summarize(args: argparse.Namespace) -> int:
    rows = read_jsonl(args.metrics_jsonl)
    if args.stratify == "history":
        rows = [
            {**r, "history_bin": history_length_bin(int(r.get("history_count", 0)))} for r in rows
        ]
        summary = macro_summary(rows, group_keys=("task", "split", "method", "history_bin"))
    else:
        summary = macro_summary(rows)
    if args.output:
        write_jsonl(args.output, summary)
    print(
        json.dumps(
            {"rows": len(rows), "summary_entries": len(summary), "preview": summary[:6]}, indent=2
        )
    )
    return 0


def _cmd_bootstrap(args: argparse.Namespace) -> int:
    rows_a = read_jsonl(args.method_a)
    rows_b = read_jsonl(args.method_b)
    clusters = dependency_components(read_jsonl(args.queries)) if args.queries else None
    result = paired_cluster_bootstrap(
        rows_a,
        rows_b,
        metric=args.metric,
        method_a=args.method_a_name,
        method_b=args.method_b_name,
        clusters_by_query=clusters,
        n_resamples=args.resamples,
        seed=args.seed,
    )
    print(json.dumps(result, indent=2))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate Recommender metrics and cluster-bootstrap CIs."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sp_sum = sub.add_parser("summarize")
    sp_sum.add_argument("--metrics-jsonl", type=Path, required=True)
    sp_sum.add_argument("--stratify", choices=("none", "history"), default="none")
    sp_sum.add_argument("--output", type=Path)

    sp_boot = sub.add_parser("bootstrap")
    sp_boot.add_argument("--method-a", type=Path, required=True)
    sp_boot.add_argument("--method-b", type=Path, required=True)
    sp_boot.add_argument(
        "--method-a-name", default=None, help="Filter method_a JSONL to this method name."
    )
    sp_boot.add_argument(
        "--method-b-name", default=None, help="Filter method_b JSONL to this method name."
    )
    sp_boot.add_argument("--queries", type=Path)
    sp_boot.add_argument("--metric", default="NDCG@10")
    sp_boot.add_argument("--resamples", type=int, default=1000)
    sp_boot.add_argument("--seed", type=int, default=20261104)

    args = parser.parse_args(argv)
    return _cmd_summarize(args) if args.command == "summarize" else _cmd_bootstrap(args)


if __name__ == "__main__":
    raise SystemExit(main())
