#!/usr/bin/env python3
"""Multi-task holdout benchmark runner for Agentic-TPH Recommender.

Implements the paper's exact leakage-free visibility masking, 38-feature schema,
six deterministic heuristic baselines, three-seed HistGradientBoosting ranker,
and PyTorch neural baseline hooks (`direct_set`, `flow`) across `Last-one`,
`Last-three`, and `Last-paper` tasks.
"""

from __future__ import annotations

import argparse
from collections import OrderedDict, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
import itertools
import json
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core_engine.adapters.mhc_taxonomy import normalize_mhc_class
from core_engine.recommender.features import (
    FEATURE_NAMES,
    HGB_SEEDS as DEFAULT_SEEDS,
    SELECTED_HGB_CONFIG as _BASE_SELECTED_HGB_CONFIG,
    STATIC_BIO_NAMES,
    build_hgb_classifier,
    compute_embedding_similarity_features,
    score_hgb_ensemble,
)
from exp.recommender.research_direction_rank import rank_indices_lexsort

BASELINE_METHODS = (
    "popularity",
    "max_knn",
    "max_mean_knn",
    "mean_knn",
    "embedding_itemcf",
    "public_itemcf",
)
BENCHMARK_UNITS = ("last1", "last3", "last_paper")
SELECTED_HGB_CONFIG: dict[str, Any] = {
    "algorithm": "hgb",
    **_BASE_SELECTED_HGB_CONFIG,
}
HGB_GRID = {
    "max_leaf_nodes": (15, 31),
    "learning_rate": (0.03, 0.1),
    "l2_regularization": (0.1, 1.0, 10.0),
}
NEURAL_GRID = {
    "learning_rate": (1e-4, 3e-4, 1e-3),
    "model_dim": (128, 256),
    "weight_decay": (1e-5, 1e-3),
}
PROTOCOL = {
    "seed_screen": 17,
    "final_seeds": list(DEFAULT_SEEDS),
    "max_epochs": 100,
    "min_epochs": 10,
    "patience": 10,
    "selection_metric": "validation query-macro NDCG@10",
    "hgb_selected": dict(SELECTED_HGB_CONFIG),
    "hgb_grid": HGB_GRID,
    "main_grid": NEURAL_GRID,
}


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            obj = json.loads(line)
            if not isinstance(obj, dict):
                raise ValueError(f"{path}:{line_no}: expected JSON object")
            rows.append(obj)
    return rows


def write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(dict(row), ensure_ascii=False, sort_keys=True) + "\n")


def month_number(value: Any) -> int:
    if value is None:
        raise ValueError("month is required")
    year, month = (int(part) for part in str(value)[:7].split("-"))
    if not 1 <= month <= 12:
        raise ValueError(f"invalid month: {value!r}")
    return year * 12 + month


def _month_gap(earlier: Any, later: Any) -> int:
    left = int(earlier) if isinstance(earlier, (int, np.integer)) else month_number(earlier)
    return max(0, month_number(later) - left)


def _benchmark_unit(raw_task: str, row: Mapping[str, Any]) -> str | None:
    for val in (row.get("benchmark_unit"), raw_task):
        text = str(val or "").strip().lower().removeprefix("benchmark_")
        if text in BENCHMARK_UNITS:
            return text
        if text in {"last_one", "last-one"}:
            return "last1"
        if text in {"last_three", "last-three"}:
            return "last3"
    return None


@dataclass
class PreparedData:
    task: str
    items: list[dict[str, Any]]
    queries: list[dict[str, Any]]
    background_events: list[dict[str, Any]]
    snapshots: dict[str, dict[str, Any]]
    vectors: np.ndarray
    item_ids: list[str]
    embedding_key: str
    embedding_npz: Path | None = None
    background_event_by_id: dict[int, dict[str, Any]] = field(default_factory=dict)
    static_bio_cache: np.ndarray | None = None
    embedding_neighbor_cache: dict[tuple[str, int, int], tuple[np.ndarray, np.ndarray]] = field(
        default_factory=dict
    )
    snapshot_stats_cache: OrderedDict[Any, Any] = field(default_factory=OrderedDict)
    query_collab_cache: dict[tuple[Any, ...], np.ndarray] = field(default_factory=dict)


@dataclass
class SnapshotStats:
    popularity: np.ndarray
    recent_popularity: np.ndarray
    author_count: np.ndarray
    version_count: np.ndarray
    cooccurrence: list[dict[int, float]]
    authors_by_group: dict[str, set[str]]
    author_item_counts: dict[str, dict[int, int]]


def with_embedding(data: PreparedData, embedding_key: str) -> PreparedData:
    """Return a copy of `data` bound to another embedding key with isolated caches."""
    vectors = embedding_matrix_for_key(data, embedding_key)
    return replace(
        data,
        vectors=vectors,
        embedding_key=embedding_key,
        static_bio_cache=None,
        embedding_neighbor_cache={},
        snapshot_stats_cache=OrderedDict(),
        query_collab_cache={},
    )


def embedding_matrix_for_key(data: PreparedData, embedding_key: str) -> np.ndarray:
    if data.embedding_npz is None:
        raise ValueError("PreparedData has no embedding_npz path")
    with np.load(data.embedding_npz, allow_pickle=False) as bundle:
        if embedding_key == "interaction_only":
            return np.empty((len(data.items), 0), dtype=np.float32)
        if embedding_key not in bundle:
            raise KeyError(f"embedding key {embedding_key!r} not in {data.embedding_npz}")
        vectors = np.asarray(bundle[embedding_key], dtype=np.float32)
    if vectors.ndim != 2 or vectors.shape[0] != len(data.items):
        raise ValueError(f"embedding shape {vectors.shape} mismatches {len(data.items)} items")
    if not np.isfinite(vectors).all():
        raise ValueError(f"embedding key {embedding_key!r} contains non-finite values")
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return np.divide(vectors, np.maximum(norms, 1e-12), dtype=np.float32)


def _npz_encoder_source(bundle: Any) -> str | None:
    if "encoder_source" not in bundle:
        return None
    raw = bundle["encoder_source"]
    try:
        val = raw.item() if hasattr(raw, "item") else raw
    except ValueError:
        val = raw.tolist()[0] if len(raw) else ""
    text = str(val or "").strip().lower()
    return text or None


def available_layer_key(data: PreparedData, layer: int, *, finetuned: bool = True) -> str:
    if data.embedding_npz is None:
        raise ValueError("PreparedData has no embedding_npz path")
    return available_layer_key_in_npz(data.embedding_npz, layer, finetuned=finetuned)


def available_layer_key_in_npz(embedding_npz: Path, layer: int, *, finetuned: bool = True) -> str:
    prefix = "finetuned" if finetuned else "pretrained"
    prefixed_key = f"{prefix}_layer_{layer}"
    generic_key = f"layer_{layer}"
    with np.load(embedding_npz, allow_pickle=False) as bundle:
        if prefixed_key in bundle:
            return prefixed_key
        enc_source = _npz_encoder_source(bundle)
        allow_generic = (finetuned and enc_source in {None, "finetuned"}) or (
            not finetuned and enc_source == "pretrained"
        )
        if allow_generic and generic_key in bundle:
            return generic_key
    raise KeyError(f"no {prefix} layer-{layer} key found in {embedding_npz}")


def load_prepared(
    data_root: Path,
    task: str,
    embedding_npz: Path,
    embedding_key: str = "finetuned_layer_30",
    *,
    phase: str = "validation",
    benchmark_set: str | None = None,
) -> PreparedData:
    task_dir = data_root / task
    items = sorted(read_jsonl(task_dir / "items.jsonl"), key=lambda r: int(r["index"]))
    if [int(r["index"]) for r in items] != list(range(len(items))):
        raise ValueError("items.index must be contiguous 0..N-1")
    query_path = task_dir / "queries.jsonl"
    if task == "benchmark" and benchmark_set:
        if benchmark_set not in BENCHMARK_UNITS:
            raise ValueError(f"unknown benchmark_set {benchmark_set!r}")
        for cand in (
            task_dir / benchmark_set / "queries.jsonl",
            task_dir / f"queries_{benchmark_set}.jsonl",
        ):
            if cand.exists():
                query_path = cand
                break
    queries = read_jsonl(query_path)
    if task == "benchmark":
        for row in queries:
            unit = benchmark_set or _benchmark_unit(str(row.get("task", "benchmark")), row)
            if not unit:
                raise ValueError(f"benchmark query {row.get('query_id')} lacks a recognized unit")
            row["benchmark_unit"] = unit
            row["task"] = f"benchmark_{unit}"
    allowed_splits = (
        {"train", "validation", "val"}
        if phase == "validation"
        else {"test"}
        if phase == "test"
        else {"train", "validation", "val", "test"}
    )
    queries = [q for q in queries if q.get("split") in allowed_splits]
    background_events = read_jsonl(task_dir / "background_events.jsonl")
    snapshots = {
        str(r["background_snapshot_id"]): r
        for r in read_jsonl(task_dir / "background_snapshots.jsonl")
    }
    item_ids = [str(r.get("canonical_target_id") or r.get("runner_target_id")) for r in items]
    row_ids = [str(r.get("runner_target_id") or r.get("canonical_target_id")) for r in items]
    if len(set(item_ids)) != len(item_ids):
        raise ValueError("target IDs must be unique")

    with np.load(embedding_npz, allow_pickle=False) as bundle:
        if "target_id" not in bundle:
            raise ValueError("embedding NPZ must include target_id")
        vector_ids = [str(x) for x in bundle["target_id"].tolist()]
        if vector_ids != row_ids:
            raise ValueError("embedding target_id order does not match items.index")
        if embedding_key == "interaction_only":
            vectors = np.empty((len(items), 0), dtype=np.float32)
        else:
            key = embedding_key
            if key not in bundle:
                enc_source = _npz_encoder_source(bundle)
                if key.startswith("finetuned_") and enc_source == "pretrained":
                    raise KeyError(
                        f"embedding key {embedding_key!r} not in pretrained NPZ {embedding_npz}"
                    )
                if key.startswith("pretrained_") and enc_source == "finetuned":
                    raise KeyError(
                        f"embedding key {embedding_key!r} not in finetuned NPZ {embedding_npz}"
                    )
                alt = (
                    key.removeprefix("finetuned_")
                    if key.startswith("finetuned_")
                    else f"finetuned_{key}"
                )
                if alt not in bundle:
                    raise KeyError(f"embedding key {embedding_key!r} not in {embedding_npz}")
                key = alt
                embedding_key = alt
            vectors = np.asarray(bundle[key], dtype=np.float32)
            norms = np.linalg.norm(vectors, axis=1, keepdims=True)
            vectors = np.divide(vectors, np.maximum(norms, 1e-12), dtype=np.float32)

    data = PreparedData(
        task=task,
        items=items,
        queries=queries,
        background_events=background_events,
        snapshots=snapshots,
        vectors=vectors,
        item_ids=item_ids,
        embedding_key=embedding_key,
        embedding_npz=embedding_npz,
    )
    validate_bundle(data)
    return data


def validate_bundle(data: PreparedData) -> None:
    if not data.items or not data.queries:
        raise ValueError("prepared bundle has empty items or queries")
    n_items = len(data.items)
    for q in data.queries:
        sid = str(q.get("background_snapshot_id") or "")
        if sid not in data.snapshots:
            raise ValueError(f"query {q.get('query_id')} references missing snapshot {sid!r}")
        for idx in (*q.get("history_item_indices", []), *q.get("positive_indices", [])):
            if not 0 <= int(idx) < n_items:
                raise ValueError(f"query {q.get('query_id')} has out-of-range item index {idx}")


def _event_map(data: PreparedData) -> dict[int, dict[str, Any]]:
    if not data.background_event_by_id:
        data.background_event_by_id = {
            int(ev.get("event_index", idx)): ev for idx, ev in enumerate(data.background_events)
        }
    return data.background_event_by_id


def _event_person_ids(event: Mapping[str, Any], task: str, cutoff_month: str) -> set[str]:
    out = set(map(str, event.get("person_ids") or ()))
    if event.get("person_id"):
        out.add(str(event["person_id"]))
    memberships = event.get("person_memberships") or event.get("source_person_memberships") or ()
    if memberships and task in {"temporal", "deployment"}:
        cutoff_no = month_number(cutoff_month)
        out = {
            str(m["person_id"])
            for m in memberships
            if isinstance(m, Mapping)
            and m.get("person_id")
            and (
                m.get("first_seen_month") is None or month_number(m["first_seen_month"]) < cutoff_no
            )
        }
    return out


def build_snapshot_stats(
    data: PreparedData,
    snapshot_id: str,
    hidden_source_groups: Sequence[str] = (),
    *,
    hidden_paper_version_group_ids: Sequence[str] = (),
    hidden_positive_indices: Sequence[int] = (),
) -> SnapshotStats:
    """Build visible corpus statistics, masking withheld studies across coauthor groups."""
    snapshot = data.snapshots[snapshot_id]
    ev_by_id = _event_map(data)
    grouped_items: dict[str, set[int]] = defaultdict(set)
    grouped_authors: dict[tuple[str, int], set[str]] = defaultdict(set)
    grouped_month: dict[tuple[str, int], int | None] = {}
    hidden = set(map(str, hidden_source_groups)) if data.task == "benchmark" else set()
    hidden_pvgs = (
        set(map(str, hidden_paper_version_group_ids)) if data.task == "benchmark" else set()
    )
    hidden_pos = set(map(int, hidden_positive_indices)) if data.task == "benchmark" else set()
    raw_cutoff = snapshot.get("cutoff_month")
    cutoff_str = str(raw_cutoff) if raw_cutoff not in (None, "") else "0000-01"

    for ev_idx in snapshot.get("visible_event_indices", []):
        ev = ev_by_id[int(ev_idx)]
        pvg = str(ev.get("paper_version_group_id") or ev.get("paper_id") or "")
        ev_groups = set(map(str, ev.get("source_group_ids") or ()))
        if ev.get("source_group_id"):
            ev_groups.add(str(ev["source_group_id"]))
        target = int(ev["item_index"])
        closure_hit = bool(
            (pvg and pvg in hidden_pvgs) or (hidden and hidden.intersection(ev_groups))
        )
        if data.task == "benchmark" and closure_hit and target in hidden_pos:
            continue
        grouped_items[pvg].add(target)
        grouped_authors[(pvg, target)].update(_event_person_ids(ev, data.task, cutoff_str))
        raw_m = ev.get("month")
        m_no = month_number(raw_m) if raw_m not in (None, "") else None
        pair = (pvg, target)
        if pair not in grouped_month or (
            m_no is not None and (grouped_month[pair] is None or m_no < grouped_month[pair])
        ):
            grouped_month[pair] = m_no

    n_items = len(data.items)
    pop = np.zeros(n_items, dtype=np.float32)
    recent = np.zeros(n_items, dtype=np.float32)
    authors = np.zeros(n_items, dtype=np.float32)
    versions = np.zeros(n_items, dtype=np.float32)
    coocc: list[dict[int, float]] = [defaultdict(float) for _ in range(n_items)]
    observed_months = [m for m in grouped_month.values() if m is not None]
    cutoff_no = (
        month_number(raw_cutoff)
        if raw_cutoff not in (None, "")
        else (max(observed_months) + 1 if observed_months else None)
    )
    anchor = (
        str(raw_cutoff)
        if raw_cutoff not in (None, "")
        else (f"{(cutoff_no - 1) // 12:04d}-{(cutoff_no - 1) % 12 + 1:02d}" if cutoff_no else None)
    )

    authors_by_group: dict[str, set[str]] = defaultdict(set)
    author_item_counts: dict[str, dict[int, int]] = defaultdict(lambda: defaultdict(int))
    for (pvg, target), people in grouped_authors.items():
        authors_by_group[pvg].update(people)
        for p in people:
            author_item_counts[p][target] += 1

    for pvg, targets in grouped_items.items():
        tlist = sorted(targets)
        for t in tlist:
            pop[t] += 1.0
            versions[t] += 1.0
            m = grouped_month[(pvg, t)]
            if m is not None and anchor is not None:
                recent[t] += math.exp(-_month_gap(m, anchor) / 24.0)
            authors[t] += len(grouped_authors[(pvg, t)])
        for left, right in itertools.combinations(tlist, 2):
            coocc[left][right] += 1.0
            coocc[right][left] += 1.0

    return SnapshotStats(
        popularity=pop,
        recent_popularity=recent,
        author_count=authors,
        version_count=versions,
        cooccurrence=[dict(d) for d in coocc],
        authors_by_group=dict(authors_by_group),
        author_item_counts={p: dict(v) for p, v in author_item_counts.items()},
    )


def _stats_key(data: PreparedData, query: Mapping[str, Any]) -> tuple[Any, ...]:
    sid = str(query["background_snapshot_id"])
    if data.task != "benchmark":
        return (sid, (), (), ())
    return (
        sid,
        tuple(sorted(set(map(str, query.get("hidden_source_groups", ()))))),
        tuple(sorted(set(map(str, query.get("hidden_paper_version_group_ids", ()))))),
        tuple(sorted({int(i) for i in query.get("positive_indices", ())})),
    )


def grouped_query_snapshot_stats(
    data: PreparedData,
    queries: Sequence[Mapping[str, Any]],
    cache: OrderedDict[Any, SnapshotStats] | None = None,
    *,
    max_entries: int = 8,
):
    store = data.snapshot_stats_cache if cache is None else cache
    groups: dict[tuple[Any, ...], list[tuple[int, Mapping[str, Any]]]] = defaultdict(list)
    for idx, q in enumerate(queries):
        groups[_stats_key(data, q)].append((idx, q))
    for key, members in groups.items():
        stats = store.get(key)
        if stats is None:
            sid, h_groups, h_pvgs, h_pos = key
            stats = build_snapshot_stats(
                data,
                sid,
                h_groups,
                hidden_paper_version_group_ids=h_pvgs,
                hidden_positive_indices=h_pos,
            )
            store[key] = stats
            while len(store) > max_entries:
                store.popitem(last=False)
        else:
            store.move_to_end(key)
        yield members, stats


def candidate_indices(
    data: PreparedData, query: Mapping[str, Any], protocol: str = "fixed"
) -> np.ndarray:
    history = {int(i) for i in query.get("history_item_indices", ())}
    if protocol == "fixed" or data.task == "benchmark":
        return np.asarray([i for i in range(len(data.items)) if i not in history], dtype=np.int32)
    cutoff = month_number(data.snapshots[str(query["background_snapshot_id"])]["cutoff_month"])
    return np.asarray(
        [
            i
            for i, item in enumerate(data.items)
            if i not in history
            and item.get("first_seen_month") is not None
            and month_number(item["first_seen_month"]) < cutoff
        ],
        dtype=np.int32,
    )


def _value_set(value: Any) -> set[str]:
    if value is None or value == "":
        return set()
    vals = value if isinstance(value, (list, tuple, set)) else [value]
    return {
        " ".join(str(x).strip().casefold().split())
        for x in vals
        if x is not None and str(x).strip()
    }


def _class_bucket(value: Any) -> str:
    text = " ".join(_value_set(value))
    if not text:
        return "unknown"
    norm = normalize_mhc_class(text)
    if norm in {"I", "II"}:
        return norm.lower()
    if "class ii" in text or "class 2" in text:
        return "ii"
    if "class i" in text or "class 1" in text:
        return "i"
    return "unknown"


def _species_bucket(value: Any) -> str:
    from core_engine.adapters.mhc_taxonomy import normalize_species_bucket

    return normalize_species_bucket(value)


def static_bio_feature_matrix(data: PreparedData) -> np.ndarray:
    if data.static_bio_cache is None:
        out = np.zeros((len(data.items), len(STATIC_BIO_NAMES)), dtype=np.float32)
        for i, item in enumerate(data.items):
            out[i, ("i", "ii", "unknown").index(_class_bucket(item.get("mhc_class")))] = 1.0
            out[
                i,
                3
                + ("human", "nonhuman", "unknown").index(_species_bucket(item.get("mhc_species"))),
            ] = 1.0
        data.static_bio_cache = out
    return data.static_bio_cache


def _query_cutoff_month(data: PreparedData, query: Mapping[str, Any]) -> str:
    snap = data.snapshots[str(query["background_snapshot_id"])]
    return str(query.get("cutoff_month") or snap.get("cutoff_month") or "9999-12")


def _build_query_bio_features(
    data: PreparedData, query: Mapping[str, Any], candidate_ix: np.ndarray
) -> np.ndarray:
    from exp.recommender.research_direction import _query_bio_array

    full = _query_bio_array(query, data.items, month_number(_query_cutoff_month(data, query)))
    return np.asarray(full[candidate_ix], dtype=np.float32)


def collaboration_feature_matrix(
    data: PreparedData,
    query: Mapping[str, Any],
    stats: SnapshotStats,
    candidate_ix: np.ndarray | None = None,
) -> np.ndarray:
    candidates = (
        np.arange(len(data.items), dtype=np.int32)
        if candidate_ix is None
        else np.asarray(candidate_ix, dtype=np.int32)
    )
    pos = {int(idx): offset for offset, idx in enumerate(candidates)}
    scale = math.log1p(max(float(stats.popularity.max(initial=0)), 1.0))
    popularity = (np.log1p(stats.popularity[candidates]) / scale).astype(np.float32)
    history = sorted({int(i) for i in query.get("history_item_indices", ())})
    coocc = np.zeros((len(candidates), 2), dtype=np.float32)
    for src in history:
        for tgt, val in stats.cooccurrence[src].items():
            off = pos.get(int(tgt))
            if off is not None:
                coocc[off, 0] += float(val) / max(1, len(history))
                coocc[off, 1] = max(coocc[off, 1], float(val))
    coocc = np.log1p(coocc) / scale
    coauthors: set[str] = set()
    for paper in query.get("history_papers", ()) or ():
        group = str(paper.get("paper_version_group_id") or paper.get("paper_id") or "")
        coauthors.update(stats.authors_by_group.get(group, ()))
    coauthors.discard(str(query.get("person_id") or ""))
    affinity = np.zeros(len(candidates), dtype=np.float32)
    for author in coauthors:
        for tgt, cnt in stats.author_item_counts.get(author, {}).items():
            off = pos.get(int(tgt))
            if off is not None:
                affinity[off] += math.log1p(cnt)
    if coauthors:
        affinity /= len(coauthors)
    aff_scale = math.log1p(max(float(affinity.max(initial=0)), 1.0))
    return np.column_stack((popularity, coocc, np.log1p(affinity) / aff_scale)).astype(np.float32)


def feature_matrix(
    data: PreparedData, query: Mapping[str, Any], stats: SnapshotStats, candidate_ix: np.ndarray
) -> np.ndarray:
    """Compute the exact 38-feature query-candidate matrix for Agentic-TPH Recommender."""
    hist = sorted({int(i) for i in query.get("history_item_indices", ())})
    n = len(candidate_ix)
    cand_vecs = data.vectors[candidate_ix]
    hist_vecs = (
        data.vectors[np.asarray(hist, np.int32)]
        if hist and data.vectors.shape[1] > 0
        else np.zeros((0, data.vectors.shape[1]), dtype=np.float32)
    )
    mx, mean, mn, top3, max_mean = compute_embedding_similarity_features(cand_vecs, hist_vecs)
    cf_sum = np.zeros(n, dtype=np.float32)
    cf_max = np.zeros(n, dtype=np.float32)
    for j, cand in enumerate(candidate_ix):
        vals = [stats.cooccurrence[int(cand)].get(s, 0.0) for s in hist]
        cf_sum[j], cf_max[j] = sum(vals), max(vals, default=0.0)
    sources = {
        str(p.get("paper_version_group_id") or p.get("paper_id"))
        for p in query.get("history_papers", ())
    }
    base = np.column_stack(
        (
            np.log1p(stats.popularity[candidate_ix]),
            stats.recent_popularity[candidate_ix],
            np.log1p(stats.author_count[candidate_ix]),
            np.log1p(stats.version_count[candidate_ix]),
            mx,
            mean,
            mn,
            top3,
            max_mean,
            cf_sum,
            cf_max,
            np.full(n, math.log1p(len(hist)), np.float32),
            np.full(n, math.log1p(len(sources)), np.float32),
        )
    ).astype(np.float32)
    query_bio = _build_query_bio_features(data, query, candidate_ix)
    static_bio = static_bio_feature_matrix(data)[candidate_ix]
    has_hist = np.full((n, 1), float(bool(hist)), dtype=np.float32)
    collab = collaboration_feature_matrix(data, query, stats, candidate_ix)
    out = np.column_stack((base, query_bio, static_bio, has_hist, collab)).astype(np.float32)
    if out.shape[1] != len(FEATURE_NAMES):
        raise AssertionError(f"feature schema mismatch: {out.shape[1]} != {len(FEATURE_NAMES)}")
    return out


def _embedding_itemcf_scores(
    data: PreparedData, history: Sequence[int], candidates: np.ndarray, top_k: int = 100
) -> np.ndarray:
    scores = np.zeros(len(candidates), dtype=np.float32)
    if not history or data.vectors.shape[1] == 0:
        return scores
    pos_map = {int(idx): pos for pos, idx in enumerate(candidates)}
    for src in history:
        key = (data.embedding_key, int(src), int(top_k))
        cached = data.embedding_neighbor_cache.get(key)
        if cached is None:
            sims = data.vectors @ data.vectors[int(src)]
            sims[int(src)] = -np.inf
            valid = np.flatnonzero(sims > 0)
            ordered = sorted(
                (int(i) for i in valid), key=lambda i: (-float(sims[i]), data.item_ids[i])
            )[:top_k]
            idxs = np.asarray(ordered, dtype=np.int32)
            wts = sims[idxs].astype(np.float32, copy=True) if len(idxs) else np.zeros(0, np.float32)
            cached = (idxs, wts)
            data.embedding_neighbor_cache[key] = cached
        idxs, wts = cached
        total = float(wts.sum())
        if total > 0:
            for tgt, wt in zip(idxs, wts):
                pos = pos_map.get(int(tgt))
                if pos is not None:
                    scores[pos] += np.float32(float(wt) / total)
    return scores


def baseline_scores(
    data: PreparedData,
    query: Mapping[str, Any],
    stats: SnapshotStats,
    candidate_ix: np.ndarray,
    features: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Compute all six parameter-free baselines (`Popularity`, `Item-CF`, KNNs, `Embedding Item-CF`)."""
    history = sorted({int(i) for i in query.get("history_item_indices", ())})
    prior = np.log1p(stats.popularity[candidate_ix]).astype(np.float32)
    if not history:
        return {name: prior.copy() for name in BASELINE_METHODS}
    feats = feature_matrix(data, query, stats, candidate_ix) if features is None else features
    return {
        "popularity": prior,
        "max_knn": feats[:, 4].copy(),
        "mean_knn": feats[:, 5].copy(),
        "max_mean_knn": feats[:, 8].copy(),
        "public_itemcf": (0.7 * feats[:, 10] + 0.3 * feats[:, 9]).astype(np.float32),
        "embedding_itemcf": _embedding_itemcf_scores(data, history, candidate_ix),
    }


def rank_indices(
    scores: np.ndarray, candidate_ix: np.ndarray, item_ids: Sequence[str]
) -> np.ndarray:
    if scores.shape != candidate_ix.shape or not np.isfinite(scores).all():
        raise ValueError("scores must match candidates and be finite")
    return rank_indices_lexsort(scores, candidate_ix, item_ids)


def ranking_metrics(
    ranked_ix: Sequence[int], positives: set[int], ks: Sequence[int] = (10, 50, 100)
) -> dict[str, float]:
    max_k = max(ks, default=0)
    rel_ranks = [r for r, idx in enumerate(ranked_ix[:max_k], 1) if int(idx) in positives]
    out: dict[str, float] = {}
    for k in ks:
        dcg = sum(1.0 / math.log2(r + 1) for r in rel_ranks if r <= k)
        idcg = sum(1.0 / math.log2(r + 1) for r in range(1, min(len(positives), k) + 1))
        hits = sum(r <= k for r in rel_ranks)
        out[f"NDCG@{k}"] = dcg / idcg if idcg else 0.0
        out[f"Recall@{k}"] = hits / len(positives) if positives else 0.0
    return out


def primary_queries(
    records: Sequence[Mapping[str, Any]], *, renormalize_source_weights: bool = False
) -> list[dict[str, Any]]:
    selected = [dict(q) for q in records if q.get("history_item_indices")]
    if renormalize_source_weights and selected:
        groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for q in selected:
            gid = str(
                q.get("target_paper_version_group_id")
                or q.get("paper_version_group_id")
                or q.get("target_paper_id")
                or q["query_id"]
            )
            groups[gid].append(q)
        for rows in groups.values():
            total = sum(float(r.get("source_weight", 1.0)) for r in rows)
            if total > 0:
                for r in rows:
                    r["source_weight"] = float(r.get("source_weight", 1.0)) / total
    return selected


def query_metrics(
    data: PreparedData, query: Mapping[str, Any], ranked_ix: Sequence[int]
) -> dict[str, Any]:
    positives = {int(i) for i in query.get("positive_indices", ())}
    metrics = ranking_metrics(ranked_ix, positives)
    row: dict[str, Any] = {
        "query_id": query["query_id"],
        "task": query["task"],
        "split": query["split"],
        "history_count": int(
            query.get("history_count", len(query.get("history_item_indices", ())))
        ),
        "positive_count": len(positives),
        "source_weight": float(query.get("source_weight", 1.0)),
        **metrics,
    }
    if query.get("source_group_id"):
        row["source_group_id"] = str(query["source_group_id"])
    if query.get("source_group_ids"):
        row["source_group_ids"] = [str(g) for g in query["source_group_ids"]]
    if query.get("person_id"):
        row["person_id"] = str(query["person_id"])
    return row


def macro_summary(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str, str], dict[str, list[Mapping[str, Any]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for r in rows:
        groups[(str(r["task"]), str(r["split"]), str(r["method"]))][str(r["query_id"])].append(r)
    out: list[dict[str, Any]] = []
    for (task, split, method), by_q in sorted(groups.items()):
        rec: dict[str, Any] = {
            "task": task,
            "split": split,
            "method": method,
            "query_count": len(by_q),
        }
        for m in ("NDCG@10", "NDCG@50", "NDCG@100", "Recall@10", "Recall@50", "Recall@100"):
            per_q = [sum(float(v[m]) for v in q_rows) / len(q_rows) for q_rows in by_q.values()]
            rec[m] = sum(per_q) / max(len(per_q), 1)
        out.append(rec)
    return out


def equal_weight_ndcg10(summaries: Sequence[Mapping[str, Any]], method: str) -> float:
    vals = [float(s["NDCG@10"]) for s in summaries if s.get("method") == method]
    return sum(vals) / len(vals) if vals else 0.0


def sample_training_indices(
    data: PreparedData,
    query: Mapping[str, Any],
    rng: np.random.Generator,
    negatives_per_positive: int = 20,
    max_negatives: int = 100,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    candidates = candidate_indices(data, query, "fixed")
    pos_set = {int(i) for i in query.get("positive_indices", ())}
    pos = np.asarray(sorted(pos_set), dtype=np.int32)
    if pos.size == 0:
        return np.zeros(0, np.int32), np.zeros(0, np.int32), np.zeros(0, np.float32)
    neg_pool = np.asarray([i for i in candidates if int(i) not in pos_set], dtype=np.int32)
    n_neg = min(max_negatives, max(negatives_per_positive, negatives_per_positive * len(pos)))
    chosen = rng.choice(neg_pool, min(n_neg, len(neg_pool)), replace=False)
    sampled = np.concatenate((pos, chosen))
    labels = np.concatenate((np.ones(len(pos), np.int32), np.zeros(len(chosen), np.int32)))
    weights = np.full(
        len(sampled), float(query.get("source_weight", 1.0)) / len(sampled), dtype=np.float32
    )
    return sampled, labels, weights


def build_hgb_training_data(
    data: PreparedData, train_queries: Sequence[Mapping[str, Any]], seed: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    sampled_rows = []
    for q in train_queries:
        idx, labels, weights = sample_training_indices(data, q, rng)
        if len(labels):
            sampled_rows.append((q, idx, labels, weights))
    if not sampled_rows:
        raise ValueError("no personalized training rows available for HGB")
    feats: list[np.ndarray | None] = [None] * len(sampled_rows)
    cache: OrderedDict[Any, SnapshotStats] = OrderedDict()
    for members, stats in grouped_query_snapshot_stats(data, [r[0] for r in sampled_rows], cache):
        for i, q in members:
            feats[i] = feature_matrix(data, q, stats, sampled_rows[i][1])
    return (
        np.concatenate([f for f in feats if f is not None]),
        np.concatenate([r[2] for r in sampled_rows]),
        np.concatenate([r[3] for r in sampled_rows]),
    )


def fit_hgb(
    X: np.ndarray,
    y: np.ndarray,
    weights: np.ndarray,
    config: Mapping[str, Any],
    seed: int,
    output: Path | None = None,
) -> Any:
    model = build_hgb_classifier(config, seed)
    model.fit(X, y, sample_weight=weights)
    if output is not None:
        import joblib

        output.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, output)
    return model


def score_hgb_queries(
    data: PreparedData,
    queries: Sequence[Mapping[str, Any]],
    models_by_seed: Mapping[int, Any],
    *,
    method: str = "hgb",
    column_indices: Sequence[int] | None = None,
    score_mode: str = "per_seed",
) -> list[dict[str, Any]]:
    if score_mode not in {"per_seed", "ensemble"}:
        raise ValueError(
            f"unsupported score_mode {score_mode!r}; expected 'per_seed' or 'ensemble'"
        )
    rows: list[dict[str, Any]] = []
    cache: OrderedDict[Any, SnapshotStats] = OrderedDict()
    for members, stats in grouped_query_snapshot_stats(data, queries, cache):
        for _, q in members:
            cands = candidate_indices(data, q, "fixed")
            feats = feature_matrix(data, q, stats, cands)
            if column_indices is not None:
                feats = feats[:, list(column_indices)]
            if score_mode == "ensemble":
                scores = np.asarray(
                    score_hgb_ensemble(list(models_by_seed.values()), feats),
                    dtype=np.float32,
                )
                ranked = rank_indices(scores, cands, data.item_ids)
                rows.append(
                    {**query_metrics(data, q, ranked), "method": method, "seed": "ensemble"}
                )
            else:
                for seed, model in models_by_seed.items():
                    scores = model.predict_proba(feats)[:, 1].astype(np.float32)
                    ranked = rank_indices(scores, cands, data.item_ids)
                    rows.append({**query_metrics(data, q, ranked), "method": method, "seed": seed})
    return rows


def attach_collab_features(
    data: PreparedData,
    queries: Sequence[Mapping[str, Any]],
    cache: OrderedDict[Any, SnapshotStats] | None = None,
) -> list[dict[str, Any]]:
    stats_cache = OrderedDict() if cache is None else cache
    out = [dict(q) for q in queries]
    for members, stats in grouped_query_snapshot_stats(data, out, stats_cache):
        for idx, q in members:
            out[idx]["collab_features"] = collaboration_feature_matrix(data, q, stats)
    return out


def score_neural_queries(
    data: PreparedData,
    model: Any,
    queries: Sequence[Mapping[str, Any]],
    *,
    model_kind: str,
    flow_steps: int = 16,
    trajectories: int = 16,
    seed: int = 17,
    device: str = "cpu",
    cache: OrderedDict[Any, SnapshotStats] | None = None,
) -> list[dict[str, Any]]:
    from exp.recommender.research_direction import score_direction_model

    queries_c = attach_collab_features(data, queries, cache=cache)
    scores_mat, _meta = score_direction_model(
        model,
        queries_c,
        data.items,
        model_kind=model_kind,
        steps=flow_steps if model_kind == "flow" else 1,
        trajectories=trajectories if model_kind == "flow" else 1,
        seed=seed,
        device=device,
    )
    rows: list[dict[str, Any]] = []
    for i, q in enumerate(queries_c):
        cands = candidate_indices(data, q, "fixed")
        ranked = rank_indices(scores_mat[i][cands], cands, data.item_ids)
        rows.append({**query_metrics(data, q, ranked), "method": model_kind, "seed": seed})
    return rows


def fit_direction_trial(
    data: PreparedData,
    train_queries: Sequence[Mapping[str, Any]],
    valid_queries: Sequence[Mapping[str, Any]],
    *,
    model_kind: str,
    seed: int,
    learning_rate: float,
    hidden_dim: int,
    weight_decay: float,
    epochs: int = 100,
    patience: int = 10,
    batch_size: int = 32,
    device: str = "cpu",
    output_dir: Path,
    flow_steps: int = 16,
    val_trajectories: int = 4,
) -> tuple[Any, list[dict[str, Any]]]:
    """Train a PyTorch neural baseline (`direct` or `flow`) using `research_direction.py`."""
    from exp.recommender.research_direction import fit_direction_model

    cache: OrderedDict[Any, SnapshotStats] = OrderedDict()
    train_c = attach_collab_features(data, train_queries, cache=cache)
    valid_c = attach_collab_features(data, valid_queries, cache=cache)

    def _val_metric(model: Any) -> float:
        rows = score_neural_queries(
            data,
            model,
            valid_c,
            model_kind=model_kind,
            flow_steps=flow_steps,
            trajectories=val_trajectories,
            seed=seed,
            device=device,
            cache=cache,
        )
        return equal_weight_ndcg10(macro_summary(rows), model_kind)

    ckpt = output_dir / f"{model_kind}_seed{seed}.pt"
    output_dir.mkdir(parents=True, exist_ok=True)
    return fit_direction_model(
        train_c,
        valid_c,
        data.vectors,
        data.items,
        model_kind=model_kind,
        seed=seed,
        bio_features=static_bio_feature_matrix(data),
        collab_dim=4,
        hidden_dim=hidden_dim,
        max_slots=32,
        epochs=epochs,
        min_epochs=min(10, epochs),
        patience=patience,
        batch_size=batch_size,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        device=device,
        checkpoint_path=ckpt,
        validation_callback=_val_metric,
        validation_direction="max",
    )


def _cmd_validate(args: argparse.Namespace) -> int:
    data = load_prepared(
        args.data_root, args.task, args.embedding_npz, args.embedding_key, phase="all"
    )
    print(
        json.dumps(
            {
                "status": "ok",
                "items": len(data.items),
                "queries": len(data.queries),
                "features": len(FEATURE_NAMES),
            }
        )
    )
    return 0


def _cmd_baselines(args: argparse.Namespace) -> int:
    data = load_prepared(
        args.data_root, args.task, args.embedding_npz, args.embedding_key, phase=args.split
    )
    queries = primary_queries(
        [
            q
            for q in data.queries
            if q.get("split") == args.split
            or (args.split == "validation" and q.get("split") == "val")
        ]
    )
    rows: list[dict[str, Any]] = []
    cache: OrderedDict[Any, SnapshotStats] = OrderedDict()
    for members, stats in grouped_query_snapshot_stats(data, queries, cache):
        for _, q in members:
            cands = candidate_indices(data, q, "fixed")
            scores_map = baseline_scores(data, q, stats, cands)
            for method, scores in scores_map.items():
                ranked = rank_indices(scores, cands, data.item_ids)
                rows.append({**query_metrics(data, q, ranked), "method": method})
    summaries = macro_summary(rows)
    write_jsonl(args.output_dir / f"baselines_{args.split}_metrics.jsonl", rows)
    write_jsonl(args.output_dir / f"baselines_{args.split}_summary.jsonl", summaries)
    print(
        json.dumps(
            {
                "status": "ok",
                "methods": list(BASELINE_METHODS),
                "queries": len(queries),
                "summaries": len(summaries),
            }
        )
    )
    return 0


def _cmd_train_hgb(args: argparse.Namespace) -> int:
    data = load_prepared(
        args.data_root, args.task, args.embedding_npz, args.embedding_key, phase="all"
    )
    train_q = primary_queries(
        [q for q in data.queries if q.get("split") == "train"], renormalize_source_weights=True
    )
    eval_split = args.eval_split
    eval_q = primary_queries(
        [
            q
            for q in data.queries
            if q.get("split") == eval_split
            or (eval_split == "validation" and q.get("split") == "val")
        ]
    )
    cfg = dict(SELECTED_HGB_CONFIG)
    if args.max_leaf_nodes is not None:
        cfg["max_leaf_nodes"] = args.max_leaf_nodes
    if args.learning_rate is not None:
        cfg["learning_rate"] = args.learning_rate
    if args.l2_regularization is not None:
        cfg["l2_regularization"] = args.l2_regularization
    models = {}
    for seed in args.seeds:
        X, y, w = build_hgb_training_data(data, train_q, seed)
        models[seed] = fit_hgb(X, y, w, cfg, seed, args.output_dir / f"hgb_seed{seed}.joblib")
    rows = score_hgb_queries(data, eval_q, models, method="hgb", score_mode=args.score_mode)
    summaries = macro_summary(rows)
    write_jsonl(args.output_dir / f"hgb_{eval_split}_metrics.jsonl", rows)
    write_jsonl(args.output_dir / f"hgb_{eval_split}_summary.jsonl", summaries)
    print(
        json.dumps(
            {
                "status": "ok",
                "config": cfg,
                "seeds": list(args.seeds),
                "score_mode": args.score_mode,
                "equal_weight_ndcg10": equal_weight_ndcg10(summaries, "hgb"),
            }
        )
    )
    return 0


def _cmd_grid_hgb(args: argparse.Namespace) -> int:
    data = load_prepared(
        args.data_root, args.task, args.embedding_npz, args.embedding_key, phase="all"
    )
    train_q = primary_queries(
        [q for q in data.queries if q.get("split") == "train"], renormalize_source_weights=True
    )
    valid_q = primary_queries([q for q in data.queries if q.get("split") in {"validation", "val"}])
    if not valid_q:
        raise ValueError("no personalized validation queries available for HGB grid search")
    X_tr, y_tr, w_tr = build_hgb_training_data(data, train_q, args.screen_seed)
    results: list[dict[str, Any]] = []
    best_cfg: dict[str, Any] | None = None
    best_score = -1.0
    for leaves, lr, l2 in itertools.product(
        HGB_GRID["max_leaf_nodes"],
        HGB_GRID["learning_rate"],
        HGB_GRID["l2_regularization"],
    ):
        cfg = {
            **SELECTED_HGB_CONFIG,
            "max_leaf_nodes": leaves,
            "learning_rate": lr,
            "l2_regularization": l2,
        }
        model = fit_hgb(X_tr, y_tr, w_tr, cfg, args.screen_seed)
        rows = score_hgb_queries(data, valid_q, {args.screen_seed: model}, method="hgb")
        score = equal_weight_ndcg10(macro_summary(rows), "hgb")
        results.append({**cfg, "screen_seed": args.screen_seed, "validation_ndcg10": score})
        if score > best_score:
            best_score = score
            best_cfg = cfg
    write_jsonl(args.output_dir / "hgb_grid_validation.jsonl", results)
    if args.train_final and best_cfg is not None:
        models = {}
        for seed in args.seeds:
            X, y, w = build_hgb_training_data(data, train_q, seed)
            models[seed] = fit_hgb(
                X, y, w, best_cfg, seed, args.output_dir / f"hgb_seed{seed}.joblib"
            )
        eval_rows = score_hgb_queries(data, valid_q, models, method="hgb")
        write_jsonl(args.output_dir / "hgb_grid_best_validation_metrics.jsonl", eval_rows)
        write_jsonl(
            args.output_dir / "hgb_grid_best_validation_summary.jsonl", macro_summary(eval_rows)
        )
    print(
        json.dumps(
            {
                "status": "ok",
                "configs_evaluated": len(results),
                "best_config": best_cfg,
                "best_validation_ndcg10": best_score,
            },
            indent=2,
        )
    )
    return 0


def _cmd_train_neural(args: argparse.Namespace) -> int:
    phase = "all" if args.eval_split == "test" else "validation"
    data = load_prepared(
        args.data_root, args.task, args.embedding_npz, args.embedding_key, phase=phase
    )
    train_q = primary_queries(
        [q for q in data.queries if q.get("split") == "train"], renormalize_source_weights=True
    )
    valid_q = primary_queries([q for q in data.queries if q.get("split") in {"validation", "val"}])
    if not valid_q:
        raise ValueError("no personalized validation queries available for neural model training")
    model, _hist = fit_direction_trial(
        data,
        train_q,
        valid_q,
        model_kind=args.model_kind,
        seed=args.seed,
        learning_rate=args.learning_rate,
        hidden_dim=args.hidden_dim,
        weight_decay=args.weight_decay,
        epochs=args.epochs,
        patience=args.patience,
        batch_size=args.batch_size,
        device=args.device,
        output_dir=args.output_dir,
        flow_steps=args.flow_steps,
        val_trajectories=args.val_trajectories,
    )
    payload: dict[str, Any] = {"status": "ok", "model_kind": args.model_kind, "seed": args.seed}
    if args.eval_split != "none":
        eval_q = primary_queries(
            [
                q
                for q in data.queries
                if q.get("split") == args.eval_split
                or (args.eval_split == "validation" and q.get("split") == "val")
            ]
        )
        if not eval_q:
            raise ValueError(
                f"no personalized {args.eval_split} queries available for neural evaluation"
            )
        eval_rows = score_neural_queries(
            data,
            model,
            eval_q,
            model_kind=args.model_kind,
            flow_steps=args.flow_steps,
            trajectories=args.eval_trajectories,
            seed=args.seed,
            device=args.device,
        )
        summaries = macro_summary(eval_rows)
        write_jsonl(
            args.output_dir / f"{args.model_kind}_{args.eval_split}_metrics.jsonl", eval_rows
        )
        write_jsonl(
            args.output_dir / f"{args.model_kind}_{args.eval_split}_summary.jsonl", summaries
        )
        payload["eval_split"] = args.eval_split
        payload["eval_trajectories"] = args.eval_trajectories if args.model_kind == "flow" else 1
        payload["equal_weight_ndcg10"] = equal_weight_ndcg10(summaries, args.model_kind)
    print(json.dumps(payload))
    return 0


def _cmd_eval_neural(args: argparse.Namespace) -> int:
    import torch
    from exp.recommender.research_direction import ResearchDirectionRecommender

    data = load_prepared(
        args.data_root, args.task, args.embedding_npz, args.embedding_key, phase="all"
    )
    eval_q = primary_queries(
        [
            q
            for q in data.queries
            if q.get("split") == args.eval_split
            or (args.eval_split == "validation" and q.get("split") == "val")
        ]
    )
    if not eval_q:
        raise ValueError(
            f"no personalized {args.eval_split} queries available for neural evaluation"
        )

    ckpt = torch.load(args.checkpoint, map_location=args.device, weights_only=False)
    model_kind = args.model_kind or str(ckpt.get("model_kind") or "")
    if model_kind not in {"direct", "flow"}:
        raise ValueError(f"checkpoint missing valid model_kind ({model_kind!r}); pass --model-kind")
    model = ResearchDirectionRecommender(
        data.vectors,
        bio_features=static_bio_feature_matrix(data),
        query_bio_dim=int(ckpt.get("query_bio_dim", 0)),
        collab_dim=int(ckpt.get("collab_dim", 4)),
        hidden_dim=int(ckpt.get("hidden_dim", 256)),
        interest_count=int(ckpt.get("interest_count", 4)),
        max_slots=int(ckpt.get("max_slots", 32)),
        ablations=tuple(ckpt.get("ablations") or ()),
    ).to(args.device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    rows = score_neural_queries(
        data,
        model,
        eval_q,
        model_kind=model_kind,
        flow_steps=args.flow_steps,
        trajectories=args.trajectories,
        seed=args.seed,
        device=args.device,
    )
    summaries = macro_summary(rows)
    write_jsonl(args.output_dir / f"{model_kind}_{args.eval_split}_metrics.jsonl", rows)
    write_jsonl(args.output_dir / f"{model_kind}_{args.eval_split}_summary.jsonl", summaries)
    print(
        json.dumps(
            {
                "status": "ok",
                "model_kind": model_kind,
                "eval_split": args.eval_split,
                "trajectories": args.trajectories if model_kind == "flow" else 1,
                "flow_steps": args.flow_steps if model_kind == "flow" else 1,
                "seed": args.seed,
                "equal_weight_ndcg10": equal_weight_ndcg10(summaries, model_kind),
            }
        )
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Agentic-TPH Recommender multi-task benchmark runner."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    for name in ("validate", "baselines", "grid-hgb", "train-hgb", "train-neural", "eval-neural"):
        sp = sub.add_parser(name)
        sp.add_argument("--data-root", type=Path, required=True)
        sp.add_argument("--task", choices=("benchmark", "temporal"), default="benchmark")
        sp.add_argument("--embedding-npz", type=Path, required=True)
        sp.add_argument("--embedding-key", default="finetuned_layer_30")
        if name != "validate":
            sp.add_argument("--output-dir", type=Path, required=True)
        if name == "baselines":
            sp.add_argument("--split", choices=("validation", "test"), default="validation")
        elif name == "grid-hgb":
            sp.add_argument("--screen-seed", type=int, default=17)
            sp.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
            sp.add_argument("--train-final", action="store_true")
        elif name == "train-hgb":
            sp.add_argument("--eval-split", choices=("validation", "test"), default="validation")
            sp.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
            sp.add_argument("--score-mode", choices=("per_seed", "ensemble"), default="per_seed")
            sp.add_argument("--max-leaf-nodes", type=int)
            sp.add_argument("--learning-rate", type=float)
            sp.add_argument("--l2-regularization", type=float)
        elif name == "train-neural":
            sp.add_argument("--model-kind", choices=("direct", "flow"), required=True)
            sp.add_argument("--seed", type=int, default=17)
            sp.add_argument("--learning-rate", type=float, default=3e-4)
            sp.add_argument("--hidden-dim", type=int, default=256)
            sp.add_argument("--weight-decay", type=float, default=1e-5)
            sp.add_argument("--epochs", type=int, default=100)
            sp.add_argument("--patience", type=int, default=10)
            sp.add_argument("--batch-size", type=int, default=32)
            sp.add_argument("--flow-steps", type=int, default=16)
            sp.add_argument("--val-trajectories", type=int, default=4)
            sp.add_argument(
                "--eval-split", choices=("none", "validation", "test"), default="validation"
            )
            sp.add_argument("--eval-trajectories", type=int, default=16)
            sp.add_argument("--device", default="cuda")
        elif name == "eval-neural":
            sp.add_argument("--checkpoint", type=Path, required=True)
            sp.add_argument("--model-kind", choices=("direct", "flow"), default=None)
            sp.add_argument("--eval-split", choices=("validation", "test"), default="test")
            sp.add_argument("--flow-steps", type=int, default=16)
            sp.add_argument("--trajectories", type=int, default=16)
            sp.add_argument("--seed", type=int, default=17)
            sp.add_argument("--device", default="cuda")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    dispatch = {
        "validate": _cmd_validate,
        "baselines": _cmd_baselines,
        "grid-hgb": _cmd_grid_hgb,
        "train-hgb": _cmd_train_hgb,
        "train-neural": _cmd_train_neural,
        "eval-neural": _cmd_eval_neural,
    }
    return dispatch[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
