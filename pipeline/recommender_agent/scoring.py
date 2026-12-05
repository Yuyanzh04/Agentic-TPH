"""Self-contained cross-species MHC candidate scoring, continual holdout validation, and citation verification.

Implements the 38-feature cross-species MHC researcher-target tabular schema and regularized
three-seed HistGradientBoosting ranker (`max_leaf_nodes=31`, `learning_rate=0.1`,
`max_iter=100`, `l2_regularization=0.1`, `seeds=(17, 42, 73)`) alongside
`Popularity`, `Item-CF`, and `Max-KNN` reference scorers.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
import hashlib
import math
import re
from typing import Any

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier


HGB_SEEDS = (17, 42, 73)
FEATURE_NAMES = (
    "log_public_paper_count",
    "recent_public_paper_count",
    "log_public_author_count",
    "log_public_version_count",
    "embedding_max_cosine",
    "embedding_mean_cosine",
    "embedding_min_cosine",
    "embedding_top3_mean_cosine",
    "embedding_legacy_knn",
    "public_itemcf_sum",
    "public_itemcf_max",
    "log_history_item_count",
    "log_history_paper_version_count",
    "mhc_class_match",
    "mhc_class_candidate_known",
    "mhc_species_match",
    "mhc_species_candidate_known",
    "mhc_allele_match",
    "mhc_allele_candidate_known",
    "antigen_match",
    "antigen_candidate_known",
    "category_match",
    "category_candidate_known",
    "history_annotation_coverage",
    "history_annotation_missing",
    "candidate_annotation_coverage",
    "candidate_annotation_missing",
    "mhc_class_i",
    "mhc_class_ii",
    "mhc_class_unknown",
    "mhc_species_human",
    "mhc_species_nonhuman",
    "mhc_species_unknown",
    "has_history",
    "collab_public_popularity",
    "collab_history_cooccurrence_sum",
    "collab_history_cooccurrence_max",
    "collab_known_coauthor_item_affinity",
)


@dataclass(frozen=True)
class ResearcherRecord:
    researcher_id: str
    display_name: str
    history_target_ids: tuple[str, ...]
    paper_ids: tuple[str, ...]
    chronological_papers: tuple[tuple[str, tuple[str, ...]], ...] = ()


def deterministic_sequence_embedding(sequence: str, dim: int = 64) -> np.ndarray:
    """Deterministic k-mer projection used only for standalone demo runs without neural vectors."""
    vec = np.zeros(dim, dtype=np.float32)
    seq = str(sequence or "").strip().upper()
    if not seq:
        vec[0] = 1.0
        return vec
    for k in (1, 2, 3):
        for idx in range(max(0, len(seq) - k + 1)):
            kmer = seq[idx : idx + k].encode("utf-8")
            digest = hashlib.blake2b(kmer, digest_size=8).digest()
            slot = int.from_bytes(digest[:4], "little") % dim
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[slot] += sign
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm > 1e-12 else vec


def normalize_embedding_map(
    raw_vectors: Mapping[str, Sequence[float] | np.ndarray],
) -> dict[str, np.ndarray]:
    normalized: dict[str, np.ndarray] = {}
    expected_dim: int | None = None
    for key, raw in raw_vectors.items():
        arr = np.asarray(raw, dtype=np.float32)
        if arr.ndim != 1 or arr.size == 0 or not np.isfinite(arr).all():
            raise ValueError(f"invalid embedding vector for {key!r}")
        if expected_dim is None:
            expected_dim = int(arr.size)
        elif int(arr.size) != expected_dim:
            raise ValueError(
                f"inconsistent embedding dimension for {key!r}: {arr.size} != {expected_dim}"
            )
        norm = float(np.linalg.norm(arr))
        normalized[str(key)] = arr / norm if norm > 1e-12 else arr.copy()
    return normalized


def connected_author_components(researchers: Sequence[ResearcherRecord]) -> dict[str, int]:
    """Assign researchers sharing any publication into the same connected component."""
    paper_to_authors: dict[str, list[str]] = defaultdict(list)
    author_map = {r.researcher_id: r for r in researchers}
    for r in researchers:
        for pid in r.paper_ids:
            paper_to_authors[pid].append(r.researcher_id)

    comp_by_author: dict[str, int] = {}
    comp_id = 0
    for r in researchers:
        if r.researcher_id in comp_by_author:
            continue
        queue = [r.researcher_id]
        comp_by_author[r.researcher_id] = comp_id
        while queue:
            cur = queue.pop()
            for pid in author_map[cur].paper_ids:
                for coauthor in paper_to_authors[pid]:
                    if coauthor not in comp_by_author:
                        comp_by_author[coauthor] = comp_id
                        queue.append(coauthor)
        comp_id += 1
    return comp_by_author


def _parse_pub_year(obj: Mapping[str, Any]) -> int | None:
    if obj.get("published_year") is not None:
        try:
            yr = int(obj["published_year"])
            if 1900 <= yr <= 2100:
                return yr
        except (TypeError, ValueError):
            pass
    for key in ("published_at", "publication_date", "month", "date", "year"):
        val = obj.get(key)
        if val not in (None, ""):
            m = re.match(r"^(\d{4})", str(val).strip())
            if m:
                yr = int(m.group(1))
                if 1900 <= yr <= 2100:
                    return yr
    return None


def build_corpus_statistics(
    targets: Mapping[str, Mapping[str, Any]],
    histories: Sequence[Sequence[str]],
    *,
    researchers: Sequence[ResearcherRecord] = (),
    papers: Mapping[str, Mapping[str, Any]] | None = None,
    visible_targets_by_researcher: Mapping[str, Sequence[str]] | None = None,
) -> dict[str, Any]:
    target_author_counts: Counter[str] = Counter()
    cooccur: dict[str, Counter[str]] = defaultdict(Counter)
    for hist in histories:
        unique_t = sorted({str(t) for t in hist if str(t) in targets})
        for t in unique_t:
            target_author_counts[t] += 1
        if len(unique_t) > 1:
            for i, left in enumerate(unique_t):
                for right in unique_t[i + 1 :]:
                    cooccur[left][right] += 1
                    cooccur[right][left] += 1

    paper_version_counts: dict[str, int] = {}
    paper_years: dict[str, int] = {}
    if papers:
        for pid, pmeta in papers.items():
            if not isinstance(pmeta, Mapping):
                continue
            spid = str(pid)
            aids = pmeta.get("article_ids") if isinstance(pmeta.get("article_ids"), list) else []
            ver = max(1, int(pmeta.get("version_count") or len(aids) or 1))
            paper_version_counts[spid] = ver
            yr = _parse_pub_year(pmeta)
            if yr is not None:
                paper_years[spid] = yr

    for tmeta in targets.values():
        t_yr = _parse_pub_year(tmeta)
        if t_yr is not None:
            for pid in tmeta.get("paper_ids") or []:
                paper_years.setdefault(str(pid), t_yr)

    max_corpus_year = max(paper_years.values()) if paper_years else None

    coauthor_target_counts: dict[str, Counter[str]] = {}
    coauthor_totals: dict[str, int] = {}
    if researchers:
        paper_to_rids: dict[str, list[str]] = defaultdict(list)
        vis_by_rid: dict[str, set[str]] = {}
        for r in researchers:
            for pid in r.paper_ids:
                paper_to_rids[str(pid)].append(r.researcher_id)
            raw_vis = (
                visible_targets_by_researcher[r.researcher_id]
                if (
                    visible_targets_by_researcher is not None
                    and r.researcher_id in visible_targets_by_researcher
                )
                else r.history_target_ids
            )
            vis_by_rid[r.researcher_id] = {str(t) for t in raw_vis if str(t) in targets}

        for r in researchers:
            coauthors = {
                other
                for pid in r.paper_ids
                for other in paper_to_rids.get(str(pid), ())
                if other != r.researcher_id
            }
            coauthor_totals[r.researcher_id] = len(coauthors)
            c_counts: Counter[str] = Counter()
            for co_rid in coauthors:
                for tid in vis_by_rid.get(co_rid, set()):
                    c_counts[tid] += 1
            coauthor_target_counts[r.researcher_id] = c_counts

    max_pop = max(target_author_counts.values(), default=1)
    return {
        "target_author_counts": target_author_counts,
        "cooccur": cooccur,
        "max_popularity": max(1, max_pop),
        "paper_version_counts": paper_version_counts,
        "paper_years": paper_years,
        "max_corpus_year": max_corpus_year,
        "coauthor_target_counts": coauthor_target_counts,
        "coauthor_totals": coauthor_totals,
    }


def _norm_tokens(val: Any) -> set[str]:
    if val is None or val == "":
        return set()
    seq = val if isinstance(val, (list, tuple, set)) else [val]
    return {
        " ".join(str(x).strip().casefold().split()) for x in seq if x is not None and str(x).strip()
    }


def _class_bucket(val: Any) -> str:
    vals = _norm_tokens(val)
    if not vals:
        return "unknown"
    text = " ".join(vals)
    compact = text.replace("mhc", "").replace("class", "").strip()
    if "class ii" in text or "class 2" in text or compact in {"ii", "2", "2a", "2b"}:
        return "ii"
    if "class i" in text or "class 1" in text or compact in {"i", "1", "1a", "1b"}:
        return "i"
    return "unknown"


def _species_bucket(val: Any) -> str:
    vals = _norm_tokens(val)
    if not vals or vals <= {"unknown", "unspecified", "not reported", "n/a"}:
        return "unknown"
    human_markers = ("human", "homo sapiens", "h. sapiens", "hla")
    return "human" if any(any(m in x for m in human_markers) for x in vals) else "nonhuman"


def _field_vals(meta: Mapping[str, Any], field: str) -> set[str]:
    if field == "mhc_allele":
        return _norm_tokens(meta.get("norm_mhc_allele")) or _norm_tokens(meta.get("mhc_allele"))
    if field == "antigen":
        return _norm_tokens(meta.get("antigen") or meta.get("virus"))
    return _norm_tokens(meta.get(field))


def build_feature_matrix(
    *,
    visible_history: Sequence[str],
    candidate_ids: Sequence[str],
    targets: Mapping[str, Mapping[str, Any]],
    embeddings: Mapping[str, np.ndarray],
    stats: Mapping[str, Any],
    researcher_id: str | None = None,
) -> np.ndarray:
    """Compute the 38 researcher-candidate features aligned with Methods."""
    n = len(candidate_ids)
    if n == 0:
        return np.zeros((0, len(FEATURE_NAMES)), dtype=np.float32)

    hist = list(
        dict.fromkeys(
            str(tid) for tid in visible_history if str(tid) in targets and str(tid) in embeddings
        )
    )
    has_hist = len(hist) > 0

    cand_vecs = np.stack([embeddings[cid] for cid in candidate_ids], axis=0)
    if has_hist:
        hist_vecs = np.stack([embeddings[t] for t in hist], axis=0)
        sim_matrix = cand_vecs @ hist_vecs.T
        emb_max = sim_matrix.max(axis=1)
        emb_mean = sim_matrix.mean(axis=1)
        emb_min = sim_matrix.min(axis=1)
        emb_top3 = np.sort(sim_matrix, axis=1)[:, -min(3, len(hist)) :].mean(axis=1)
        emb_legacy = 0.7 * emb_max + 0.3 * emb_mean
    else:
        emb_max = np.zeros(n, dtype=np.float32)
        emb_mean = np.zeros(n, dtype=np.float32)
        emb_min = np.zeros(n, dtype=np.float32)
        emb_top3 = np.zeros(n, dtype=np.float32)
        emb_legacy = np.zeros(n, dtype=np.float32)

    bio_fields = ("mhc_class", "mhc_species", "mhc_allele", "antigen", "category")
    hist_bio: dict[str, set[str]] = {f: set() for f in bio_fields}
    hist_papers: set[str] = set()
    for t in hist:
        tmeta = targets[t]
        for f in bio_fields:
            hist_bio[f].update(_field_vals(tmeta, f))
        for pid in tmeta.get("paper_ids") or []:
            if pid:
                hist_papers.add(str(pid))
    hist_cov = (
        sum(bool(hist_bio[f]) for f in bio_fields) / float(len(bio_fields)) if has_hist else 0.0
    )

    pop_counts: Counter[str] = stats["target_author_counts"]
    cooccur: Mapping[str, Counter[str]] = stats["cooccur"]
    max_pop = float(max(1, int(stats["max_popularity"])))
    scale = math.log1p(max_pop)
    paper_ver_map: Mapping[str, int] = stats.get("paper_version_counts") or {}
    paper_years: Mapping[str, int] = stats.get("paper_years") or {}
    max_corpus_year: int | None = stats.get("max_corpus_year")
    coauthor_counts_for_rid: Mapping[str, int] = (
        ((stats.get("coauthor_target_counts") or {}).get(researcher_id) or {})
        if researcher_id
        else {}
    )
    coauthor_total_for_rid = (
        int(((stats.get("coauthor_totals") or {}).get(researcher_id) or 0)) if researcher_id else 0
    )

    rows = np.zeros((n, len(FEATURE_NAMES)), dtype=np.float32)
    rows[:, 4] = emb_max
    rows[:, 5] = emb_mean
    rows[:, 6] = emb_min
    rows[:, 7] = emb_top3
    rows[:, 8] = emb_legacy
    if has_hist:
        hist_ver_sum = (
            sum(max(1, int(paper_ver_map.get(pid, 1))) for pid in hist_papers)
            if hist_papers
            else len(hist)
        )
        rows[:, 11] = math.log1p(len(hist))
        rows[:, 12] = math.log1p(max(1, hist_ver_sum))
        rows[:, 23] = hist_cov
        rows[:, 24] = float(hist_cov == 0.0)
        rows[:, 33] = 1.0
    else:
        rows[:, 11] = 0.0
        rows[:, 12] = 0.0
        rows[:, 23] = 0.0
        rows[:, 24] = 1.0
        rows[:, 33] = 0.0

    for idx, cid in enumerate(candidate_ids):
        meta = targets[cid]
        pids = [str(p) for p in (meta.get("paper_ids") or []) if p]
        raw_paper_cnt = float(meta.get("paper_count") or len(pids))
        pop_val = float(pop_counts.get(cid, 0))
        pub_paper_cnt = raw_paper_cnt if raw_paper_cnt > 0.0 else pop_val
        author_cnt = float(
            meta["author_count"] if meta.get("author_count") is not None else pop_val
        )
        ver_default = (
            float(sum(max(1, int(paper_ver_map.get(p, 1))) for p in pids))
            if pids
            else pub_paper_cnt
        )
        version_cnt = float(
            meta["version_count"] if meta.get("version_count") is not None else ver_default
        )

        if meta.get("recency_score") is not None:
            recency = float(meta["recency_score"])
        elif meta.get("recent_paper_count") is not None:
            recency = math.log1p(max(0.0, float(meta["recent_paper_count"])))
        elif max_corpus_year is not None and pids:
            recent_p = sum(
                1
                for p in pids
                if paper_years.get(p) is not None and paper_years[p] >= max_corpus_year - 1
            )
            recency = math.log1p(float(recent_p))
        else:
            recency = 0.0

        cf_vals = [float(cooccur.get(cid, {}).get(ht, 0)) for ht in hist] if has_hist else []
        cf_sum = float(sum(cf_vals))
        cf_max = float(max(cf_vals, default=0.0))

        rows[idx, 0] = math.log1p(max(0.0, pub_paper_cnt))
        rows[idx, 1] = recency
        rows[idx, 2] = math.log1p(max(0.0, author_cnt))
        rows[idx, 3] = math.log1p(max(0.0, version_cnt))
        rows[idx, 9] = cf_sum
        rows[idx, 10] = cf_max

        known_cnt = 0
        for fi, f in enumerate(bio_fields):
            c_vals = _field_vals(meta, f)
            known = bool(c_vals)
            if known:
                known_cnt += 1
            rows[idx, 13 + 2 * fi] = (
                1.0 if (has_hist and known and bool(c_vals & hist_bio[f])) else 0.0
            )
            rows[idx, 14 + 2 * fi] = 1.0 if known else 0.0

        cand_cov = known_cnt / float(len(bio_fields))
        rows[idx, 25] = cand_cov
        rows[idx, 26] = float(cand_cov == 0.0)

        cb = _class_bucket(meta.get("mhc_class"))
        rows[idx, 27 + ("i", "ii", "unknown").index(cb)] = 1.0
        sb = _species_bucket(meta.get("mhc_species"))
        rows[idx, 30 + ("human", "nonhuman", "unknown").index(sb)] = 1.0

        dyn_co_hits = float(coauthor_counts_for_rid.get(cid, 0))
        if dyn_co_hits > 0.0:
            co_aff = math.log1p(dyn_co_hits) / math.log1p(max(1, coauthor_total_for_rid))
        elif meta.get("coauthor_affinity") is not None:
            co_aff = float(meta["coauthor_affinity"])
        else:
            co_aff = 0.0

        rows[idx, 34] = math.log1p(max(0.0, pop_val)) / scale
        rows[idx, 35] = math.log1p(cf_sum / max(1, len(hist))) / scale if has_hist else 0.0
        rows[idx, 36] = math.log1p(cf_max) / scale if has_hist else 0.0
        rows[idx, 37] = co_aff

    return rows


def sample_query_training_candidates(
    candidates: Sequence[str],
    positives: set[str],
    rng: np.random.Generator,
    *,
    negatives_per_positive: int = 20,
    max_negatives: int = 100,
) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Sample 20 unobserved candidate pMHCs per positive (min 20, capped at 100 negatives per query)."""
    pos_cands = [c for c in candidates if c in positives]
    neg_cands = [c for c in candidates if c not in positives]
    if not pos_cands or not neg_cands:
        return [], np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.float32)
    requested = min(
        int(max_negatives),
        max(int(negatives_per_positive), int(negatives_per_positive) * len(pos_cands)),
    )
    take = min(requested, len(neg_cands))
    chosen_idx = np.sort(rng.choice(len(neg_cands), size=take, replace=False))
    chosen_negs = [neg_cands[int(i)] for i in chosen_idx]
    sampled = [*pos_cands, *chosen_negs]
    labels = np.array([1] * len(pos_cands) + [0] * len(chosen_negs), dtype=np.int32)
    weights = np.full(len(sampled), 1.0 / float(len(sampled)), dtype=np.float32)
    return sampled, labels, weights


def fit_three_seed_hgb(
    X_train: np.ndarray,
    y_train: np.ndarray,
    *,
    sample_weight: np.ndarray | None = None,
    seeds: Sequence[int] = HGB_SEEDS,
) -> list[HistGradientBoostingClassifier]:
    """Fit the three-seed regularized HGB ensemble (`max_leaf_nodes=31, lr=0.1, l2=0.1`)."""
    models: list[HistGradientBoostingClassifier] = []
    for seed in seeds:
        clf = HistGradientBoostingClassifier(
            max_leaf_nodes=31,
            learning_rate=0.1,
            max_iter=100,
            l2_regularization=0.1,
            early_stopping=False,
            random_state=int(seed),
        )
        clf.fit(X_train, y_train, sample_weight=sample_weight)
        models.append(clf)
    return models


def score_with_hgb_ensemble(
    models: Sequence[HistGradientBoostingClassifier],
    X: np.ndarray,
) -> np.ndarray:
    preds = [np.asarray(m.predict_proba(X)[:, 1], dtype=np.float64) for m in models]
    return np.mean(preds, axis=0)


def ranking_metrics_at_k(
    ordered_candidates: Sequence[str],
    positives: set[str],
    ks: Sequence[int] = (10, 50, 100),
) -> dict[str, float]:
    out: dict[str, float] = {}
    if not positives:
        return {f"{m}@{k}": 0.0 for k in ks for m in ("ndcg", "recall")}
    for k in ks:
        top = ordered_candidates[:k]
        hits = sum(1 for item in top if item in positives)
        dcg = sum(
            1.0 / math.log2(rank_idx + 2.0)
            for rank_idx, item in enumerate(top)
            if item in positives
        )
        ideal_len = min(len(positives), k)
        idcg = sum(1.0 / math.log2(i + 2.0) for i in range(ideal_len))
        out[f"ndcg@{k}"] = round(dcg / idcg if idcg > 0 else 0.0, 4)
        out[f"recall@{k}"] = round(hits / float(len(positives)), 4)
    return out


def run_temporal_holdout_validation(
    *,
    researchers: Sequence[ResearcherRecord],
    targets: Mapping[str, Mapping[str, Any]],
    embeddings: Mapping[str, np.ndarray],
    papers: Mapping[str, Mapping[str, Any]] | None = None,
    ks: Sequence[int] = (10, 50, 100),
) -> tuple[list[HistGradientBoostingClassifier], dict[str, Any]]:
    """Online continual holdout check for RecommenderAgent over a live SharedRepository."""
    comp_map = connected_author_components(researchers)
    eligible = [r for r in researchers if len(dict.fromkeys(r.history_target_ids)) >= 2]
    if len(eligible) < 2:
        raise ValueError(
            "at least 2 researchers with >=2 targets are required for temporal holdout validation"
        )

    all_comps = sorted({comp_map[r.researcher_id] for r in eligible})
    if len(all_comps) < 2:
        raise ValueError(
            "coauthor-disjoint temporal holdout validation requires at least 2 independent "
            "coauthor connected components (found 1 shared component)"
        )
    val_comps = {c for idx, c in enumerate(all_comps) if idx % 3 == 0}
    if not val_comps:
        val_comps = {all_comps[-1]}
    train_authors = [r for r in eligible if comp_map[r.researcher_id] not in val_comps]
    val_authors = [r for r in eligible if comp_map[r.researcher_id] in val_comps]

    visible_map = {r.researcher_id: r.history_target_ids[:-1] for r in eligible}
    stats = build_corpus_statistics(
        targets,
        [r.history_target_ids[:-1] for r in train_authors],
        researchers=researchers,
        papers=papers,
        visible_targets_by_researcher=visible_map,
    )
    universe = sorted(t for t in targets if t in embeddings)

    X_blocks: list[np.ndarray] = []
    y_blocks: list[np.ndarray] = []
    w_blocks: list[np.ndarray] = []
    neg_rng = np.random.default_rng(HGB_SEEDS[0])
    for r in train_authors:
        uniq = list(dict.fromkeys(t for t in r.history_target_ids if t in embeddings))
        if len(uniq) < 2:
            continue
        vis = uniq[:-1]
        pos = {uniq[-1]}
        cands = [t for t in universe if t not in set(vis)]
        sampled_cands, y_q, w_q = sample_query_training_candidates(
            cands, pos, neg_rng, negatives_per_positive=20, max_negatives=100
        )
        if len(sampled_cands) > 0 and 0 < y_q.sum() < len(y_q):
            X_q = build_feature_matrix(
                visible_history=vis,
                candidate_ids=sampled_cands,
                targets=targets,
                embeddings=embeddings,
                stats=stats,
                researcher_id=r.researcher_id,
            )
            X_blocks.append(X_q)
            y_blocks.append(y_q)
            w_blocks.append(w_q)

        # Also include initial zero-history (`has_history=0.0`) entry query so cold-start feature variance is learned
        cs_pos = {uniq[0]}
        cs_cands, y_cs, w_cs = sample_query_training_candidates(
            universe, cs_pos, neg_rng, negatives_per_positive=20, max_negatives=100
        )
        if len(cs_cands) > 0 and 0 < y_cs.sum() < len(y_cs):
            X_cs = build_feature_matrix(
                visible_history=(),
                candidate_ids=cs_cands,
                targets=targets,
                embeddings=embeddings,
                stats=stats,
                researcher_id=r.researcher_id,
            )
            X_blocks.append(X_cs)
            y_blocks.append(y_cs)
            w_blocks.append(w_cs * 0.5)

    if not X_blocks:
        raise ValueError("insufficient positive/negative training examples for HGB fitting")

    X_train = np.concatenate(X_blocks, axis=0)
    y_train = np.concatenate(y_blocks, axis=0)
    w_train = np.concatenate(w_blocks, axis=0)
    models = fit_three_seed_hgb(X_train, y_train, sample_weight=w_train)

    methods_scores: dict[str, dict[str, list[dict[str, float]]]] = {
        m: defaultdict(list) for m in ("popularity", "item_cf", "max_knn", "hgb")
    }
    for r in val_authors:
        uniq = list(dict.fromkeys(t for t in r.history_target_ids if t in embeddings))
        if len(uniq) < 2:
            continue
        tasks: list[tuple[str, list[str], set[str]]] = [("last_one", uniq[:-1], {uniq[-1]})]
        if len(uniq) >= 4:
            tasks.append(("last_three", uniq[:-3], set(uniq[-3:])))
        if len(r.chronological_papers) >= 2:
            last_paper_targets = {t for t in r.chronological_papers[-1][1] if t in embeddings}
            prior_targets = [
                t
                for _, p_targets in r.chronological_papers[:-1]
                for t in p_targets
                if t in embeddings and t not in last_paper_targets
            ]
            if prior_targets and last_paper_targets:
                tasks.append(("last_paper", list(dict.fromkeys(prior_targets)), last_paper_targets))

        for task_name, vis, pos in tasks:
            cands = [t for t in universe if t not in set(vis)]
            if not cands:
                continue
            X_val = build_feature_matrix(
                visible_history=vis,
                candidate_ids=cands,
                targets=targets,
                embeddings=embeddings,
                stats=stats,
                researcher_id=r.researcher_id,
            )
            score_map = {
                "popularity": X_val[:, 0],
                "item_cf": 0.7 * X_val[:, 10] + 0.3 * X_val[:, 9],
                "max_knn": X_val[:, 4],
                "hgb": score_with_hgb_ensemble(models, X_val),
            }
            for m_name, s_arr in score_map.items():
                order = [cands[i] for i in np.argsort(-s_arr, kind="mergesort")]
                methods_scores[m_name][task_name].append(ranking_metrics_at_k(order, pos, ks=ks))

    summary_by_method: dict[str, Any] = {}
    for m_name, task_dict in methods_scores.items():
        per_task: dict[str, Any] = {}
        for task_name, metric_rows in task_dict.items():
            if not metric_rows:
                continue
            keys = sorted(metric_rows[0].keys())
            per_task[task_name] = {
                "n_queries": len(metric_rows),
                **{
                    k: round(sum(row[k] for row in metric_rows) / len(metric_rows), 4) for k in keys
                },
            }
        if per_task:
            metric_keys = [k for k in next(iter(per_task.values())) if k != "n_queries"]
            equal_avg = {
                k: round(sum(per_task[t][k] for t in per_task) / len(per_task), 4)
                for k in metric_keys
            }
            summary_by_method[m_name] = {
                "equal_task_average": equal_avg,
                "tasks": per_task,
            }

    report = {
        "status": "ok",
        "evaluation_mode": "online_continual_holdout",
        "feature_count": len(FEATURE_NAMES),
        "hgb_hyperparameters": {
            "max_leaf_nodes": 31,
            "learning_rate": 0.1,
            "max_iter": 100,
            "l2_regularization": 0.1,
        },
        "connected_component_count": len(all_comps),
        "train_researcher_count": len(train_authors),
        "validation_researcher_count": len(val_authors),
        "candidate_pool_size": len(universe),
        "hgb_seeds": list(HGB_SEEDS),
        "methods": summary_by_method,
    }
    return models, report


def verify_evidence_briefs(
    *,
    briefs: Sequence[Mapping[str, Any]],
    researcher_histories: Mapping[str, set[str]],
    known_paper_ids: set[str],
    known_target_ids: set[str],
) -> dict[str, Any]:
    """Deterministic anti-hallucination and provenance audit for researcher briefs."""
    fabricated_citations: list[dict[str, Any]] = []
    history_leakage: list[dict[str, Any]] = []
    unknown_targets: list[dict[str, Any]] = []
    unmarked_predictions: list[dict[str, Any]] = []
    total_citations = 0

    for brief in briefs:
        rid = str(brief.get("researcher_id") or "")
        vis_hist = researcher_histories.get(rid, set())
        for item in brief.get("recommended_candidates") or []:
            tid = str(item.get("target_id") or "")
            if tid not in known_target_ids:
                unknown_targets.append({"researcher_id": rid, "target_id": tid})
            if tid in vis_hist:
                history_leakage.append({"researcher_id": rid, "target_id": tid})
            for pid in item.get("evidence_paper_ids") or []:
                total_citations += 1
                if str(pid) not in known_paper_ids:
                    fabricated_citations.append(
                        {"researcher_id": rid, "target_id": tid, "paper_id": str(pid)}
                    )
            for tcr in item.get("predicted_tcr_partners") or []:
                if tcr.get("evidence_status") != "model_predicted_not_wet_lab_measured":
                    unmarked_predictions.append({"researcher_id": rid, "target_id": tid})

    passed = not (
        fabricated_citations or history_leakage or unknown_targets or unmarked_predictions
    )
    return {
        "status": "PASS" if passed else "FAIL",
        "passed": passed,
        "brief_count": len(briefs),
        "total_citations_checked": total_citations,
        "fabricated_citation_count": len(fabricated_citations),
        "history_leakage_count": len(history_leakage),
        "unknown_target_count": len(unknown_targets),
        "unmarked_prediction_count": len(unmarked_predictions),
        "fabricated_citations": fabricated_citations[:20],
        "history_leakage": history_leakage[:20],
    }


# ---------------------------------------------------------------------------
# Species & MHC-Class Gating + Semantic Profile Alignment + 3-Tier Cold-Start/Hybrid Routing
# ---------------------------------------------------------------------------


def _norm_species_label(raw: Any) -> str:
    s = str(raw or "").strip().lower()
    if not s or s in {"unknown", "unspecified", "n/a", "none"}:
        return "unknown"
    if s in {"human", "homo sapiens", "h. sapiens", "hla"} or "sapiens" in s:
        return "human"
    if s in {"mouse", "murine", "mus musculus", "h-2", "h2"} or "musculus" in s or "murine" in s:
        return "mouse"
    if "macaque" in s or "macaca" in s or "mamu" in s or "rhesus" in s:
        return "macaque"
    return s


def _norm_class_label(raw: Any) -> str:
    s = str(raw or "").strip().upper().replace("MHC", "").replace("CLASS", "").strip()
    if s in {"I", "1", "IA", "IB"}:
        return "I"
    if s in {"II", "2", "IIA", "IIB"}:
        return "II"
    return "UNKNOWN"


def _infer_species_from_text_tokens(tokens: Iterable[str]) -> set[str]:
    found: set[str] = set()
    for raw in tokens:
        low = str(raw or "").lower()
        if any(k in low for k in ("hla-", "hla ", "human", "patient", "clinical")):
            found.add("human")
        if any(k in low for k in ("h-2", "murine", "mouse", "c57bl", "balb/c", "syngeneic")):
            found.add("mouse")
        if any(k in low for k in ("mamu", "macaque", "rhesus", "siv")):
            found.add("macaque")
    return found


def _infer_classes_from_text_tokens(tokens: Iterable[str]) -> set[str]:
    found: set[str] = set()
    for raw in tokens:
        up = str(raw or "").upper()
        if any(
            k in up
            for k in (
                "DRB",
                "DQA",
                "DQB",
                "DPA",
                "DPB",
                "H-2-IA",
                "H-2-IE",
                "CLASS II",
                "MHC-II",
                "MHC II",
                "CD4",
            )
        ):
            found.add("II")
        if any(
            k in up
            for k in (
                "HLA-A",
                "HLA-B",
                "HLA-C",
                "HLA-E",
                "H-2-K",
                "H-2-D",
                "H-2-L",
                "MAMU-A",
                "MAMU-B",
                "CLASS I ",
                "MHC-I",
                "CD8",
            )
        ):
            if not any(k in up for k in ("CLASS II", "MHC-II", "MHC II")):
                found.add("I")
    return found


def infer_researcher_biological_scope(
    *,
    visible_history_ids: Sequence[str],
    targets: Mapping[str, Mapping[str, Any]],
    profile: Mapping[str, Any] | None = None,
    feedback_events: Sequence[Mapping[str, Any]] = (),
) -> dict[str, Any]:
    """Infer researcher host-species and MHC-class scope from history, profile, and feedback."""
    prof = dict(profile or {})
    species_counts: Counter[str] = Counter()
    class_counts: Counter[str] = Counter()
    for tid in visible_history_ids:
        tmeta = targets.get(tid)
        if not tmeta:
            continue
        sp = _norm_species_label(tmeta.get("mhc_species"))
        cl = _norm_class_label(tmeta.get("mhc_class"))
        if sp != "unknown":
            species_counts[sp] += 1
        if cl != "UNKNOWN":
            class_counts[cl] += 1

    allowed_species = set(species_counts.keys())
    allowed_classes = set(class_counts.keys())

    allow_cross_species = any(bool(ev.get("allow_cross_species")) for ev in feedback_events)
    allow_cross_class = any(bool(ev.get("allow_cross_mhc_class")) for ev in feedback_events)

    fb_species = {
        _norm_species_label(sp)
        for ev in feedback_events
        for sp in (ev.get("preferred_species") or [])
        if _norm_species_label(sp) != "unknown"
    }
    fb_classes = {
        _norm_class_label(cl)
        for ev in feedback_events
        for cl in (ev.get("preferred_mhc_classes") or [])
        if _norm_class_label(cl) != "UNKNOWN"
    }
    fb_alleles = [
        str(m)
        for ev in feedback_events
        for m in (ev.get("preferred_mhc_alleles") or [])
        if str(m).strip()
    ]
    allowed_species |= fb_species | _infer_species_from_text_tokens(fb_alleles)
    allowed_classes |= fb_classes | _infer_classes_from_text_tokens(fb_alleles)

    # For cold-start or sparse histories without resolved species/class, also consult profile preferences
    prof_tokens = [
        *(prof.get("mhc_preferences") or []),
        *(prof.get("candidate_phla_ranking_hints") or []),
        *(prof.get("candidate_pmhc_ranking_hints") or []),
        *(prof.get("research_focus") or []),
        *(prof.get("species_scope") or []),
        *(prof.get("mhc_class_scope") or []),
    ]
    if not allowed_species:
        allowed_species |= _infer_species_from_text_tokens(prof_tokens)
        for sp_raw in prof.get("species_scope") or []:
            sp_n = _norm_species_label(sp_raw)
            if sp_n != "unknown":
                allowed_species.add(sp_n)
    if not allowed_classes:
        allowed_classes |= _infer_classes_from_text_tokens(prof_tokens)
        for cl_raw in prof.get("mhc_class_scope") or []:
            cl_n = _norm_class_label(cl_raw)
            if cl_n != "UNKNOWN":
                allowed_classes.add(cl_n)

    return {
        "allowed_species": sorted(allowed_species),
        "allowed_mhc_classes": sorted(allowed_classes),
        "history_species_counts": dict(species_counts),
        "history_mhc_class_counts": dict(class_counts),
        "allow_cross_species": allow_cross_species,
        "allow_cross_mhc_class": allow_cross_class,
    }


def filter_candidates_by_biological_scope(
    candidate_ids: Sequence[str],
    targets: Mapping[str, Mapping[str, Any]],
    scope: Mapping[str, Any],
    *,
    strict_species: bool = True,
    strict_mhc_class: bool = True,
) -> tuple[list[str], dict[str, Any]]:
    """Filter candidate pMHCs by researcher host-species and MHC-class compatibility."""
    allowed_sp = set(scope.get("allowed_species") or [])
    allowed_cl = set(scope.get("allowed_mhc_classes") or [])
    enforce_sp = strict_species and bool(allowed_sp) and not bool(scope.get("allow_cross_species"))
    enforce_cl = (
        strict_mhc_class and bool(allowed_cl) and not bool(scope.get("allow_cross_mhc_class"))
    )

    kept: list[str] = []
    species_filtered = 0
    class_filtered = 0
    for cid in candidate_ids:
        tmeta = targets.get(cid) or {}
        sp = _norm_species_label(tmeta.get("mhc_species"))
        cl = _norm_class_label(tmeta.get("mhc_class"))
        if enforce_sp and sp != "unknown" and sp not in allowed_sp:
            species_filtered += 1
            continue
        if enforce_cl and cl != "UNKNOWN" and cl not in allowed_cl:
            class_filtered += 1
            continue
        kept.append(cid)

    # Graceful fallback only if strict class gating emptied a tiny synthetic catalog, never violating species if species match exists
    fallback_applied = None
    if not kept and enforce_sp:
        sp_only = [
            cid
            for cid in candidate_ids
            if _norm_species_label((targets.get(cid) or {}).get("mhc_species")) in allowed_sp
        ]
        if sp_only:
            kept = sp_only
            fallback_applied = "relaxed_mhc_class_kept_strict_species"
    if not kept:
        kept = list(candidate_ids)
        fallback_applied = "catalog_had_zero_domain_matches_fallback_all"

    return kept, {
        "input_candidate_count": len(candidate_ids),
        "compatible_candidate_count": len(kept),
        "species_filtered_count": species_filtered,
        "mhc_class_filtered_count": class_filtered,
        "fallback_applied": fallback_applied,
    }


def _tokenize_semantic_phrases(items: Any) -> list[str]:
    if not items:
        return []
    seq = items if isinstance(items, (list, tuple, set)) else [items]
    tokens: list[str] = []
    for raw in seq:
        text = str(raw or "").strip().lower()
        if text:
            tokens.append(text)
            for word in text.replace("/", " ").replace(",", " ").replace(";", " ").split():
                if len(word) >= 3:
                    tokens.append(word)
    return list(dict.fromkeys(tokens))


def compute_semantic_profile_alignment(
    candidate_ids: Sequence[str],
    targets: Mapping[str, Mapping[str, Any]],
    profile: Mapping[str, Any] | None,
    *,
    preferred_mhc_alleles: set[str] | None = None,
) -> np.ndarray:
    """Score candidate pMHCs in [0, 1] against the 8-field researcher semantic profile & avoid hints."""
    n = len(candidate_ids)
    if n == 0:
        return np.zeros(0, dtype=np.float32)
    prof = dict(profile or {})
    mhc_prefs = [
        str(x).strip().upper() for x in (prof.get("mhc_preferences") or []) if str(x).strip()
    ]
    if preferred_mhc_alleles:
        mhc_prefs.extend(sorted(preferred_mhc_alleles))
    phla_hints = _tokenize_semantic_phrases(prof.get("candidate_phla_ranking_hints"))
    antigen_prefs = _tokenize_semantic_phrases(
        [
            *(prof.get("antigen_preferences") or []),
            *(prof.get("research_focus") or []),
            *(prof.get("candidate_pmhc_ranking_hints") or []),
        ]
    )
    avoid_terms = _tokenize_semantic_phrases(prof.get("avoid_or_downweight"))

    scores = np.full(n, 0.25, dtype=np.float32)
    for i, cid in enumerate(candidate_ids):
        tmeta = targets.get(cid) or {}
        allele = str(tmeta.get("mhc_allele") or "").strip().upper()
        norm_allele = str(tmeta.get("norm_mhc_allele") or "").strip().upper()
        antigen = str(tmeta.get("antigen") or "").strip().lower()
        category = str(tmeta.get("category") or "").strip().lower()
        species = _norm_species_label(tmeta.get("mhc_species"))
        mhc_cls = _norm_class_label(tmeta.get("mhc_class")).lower()
        blob = f"{allele.lower()} {antigen} {category} {species} class_{mhc_cls}"

        val = 0.25
        if mhc_prefs:
            if any(
                p == allele
                or (norm_allele and p.replace("*", "").replace(":", "").endswith(norm_allele))
                for p in mhc_prefs
            ):
                val += 0.35
            elif any(allele.startswith(p.split("*")[0]) for p in mhc_prefs if "*" in p or "-" in p):
                val += 0.20
        if phla_hints and any(tok in blob for tok in phla_hints):
            val += 0.15
        if antigen_prefs:
            hits = sum(1 for tok in antigen_prefs if tok and tok in blob)
            if hits > 0:
                val += min(0.30, 0.12 * hits)
        if avoid_terms and any(tok in blob for tok in avoid_terms):
            val -= 0.45
        scores[i] = float(min(1.0, max(0.0, val)))
    return scores


def _min_max_norm(arr: np.ndarray) -> np.ndarray:
    if len(arr) == 0:
        return arr.astype(np.float32)
    lo = float(arr.min())
    hi = float(arr.max())
    if hi - lo < 1e-8:
        return np.full(len(arr), 0.5, dtype=np.float32)
    return ((arr - lo) / (hi - lo)).astype(np.float32)


def rank_adaptive_hybrid(
    *,
    visible_history: Sequence[str],
    candidate_ids: Sequence[str],
    targets: Mapping[str, Mapping[str, Any]],
    embeddings: Mapping[str, np.ndarray],
    stats: Any,
    fitted_models: Sequence[Any],
    profile: Mapping[str, Any] | None = None,
    feedback_events: Sequence[Mapping[str, Any]] = (),
    researcher_id: str | None = None,
    top_k: int = 10,
    strict_species: bool = True,
    strict_mhc_class: bool = True,
    explore_novel_slots: int = 1,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Species/MHC-gated 3-tier adaptive hybrid ranking (Rich History / Sparse History / Cold Start)."""
    scope = infer_researcher_biological_scope(
        visible_history_ids=visible_history,
        targets=targets,
        profile=profile,
        feedback_events=feedback_events,
    )
    scoped_cands, gate_report = filter_candidates_by_biological_scope(
        candidate_ids,
        targets,
        scope,
        strict_species=strict_species,
        strict_mhc_class=strict_mhc_class,
    )
    if not scoped_cands:
        return [], {"routing_tier": "empty", "scope": scope, "gate": gate_report}

    # Count researcher's visible targets that belong to the active biological scope
    scoped_hist = [
        tid
        for tid in dict.fromkeys(visible_history)
        if tid in embeddings
        and (
            not scope["allowed_species"]
            or _norm_species_label((targets.get(tid) or {}).get("mhc_species"))
            in set(scope["allowed_species"])
        )
    ]
    prof_conf = str((profile or {}).get("confidence") or "").strip().lower()
    if len(scoped_hist) == 0:
        tier = "cold_start"
    elif len(scoped_hist) < 3:
        tier = "sparse_history"
    else:
        tier = "rich_history"

    pref_mhc = {
        str(m).strip().upper()
        for ev in feedback_events
        for m in (ev.get("preferred_mhc_alleles") or [])
        if str(m).strip()
    }
    sem_scores = compute_semantic_profile_alignment(
        scoped_cands, targets, profile, preferred_mhc_alleles=pref_mhc
    )

    X = build_feature_matrix(
        visible_history=scoped_hist,
        candidate_ids=scoped_cands,
        targets=targets,
        embeddings=embeddings,
        stats=stats,
        researcher_id=researcher_id,
    )
    pop_prior = _min_max_norm(X[:, 0])
    if len(scoped_hist) > 0:
        knn_raw = (0.7 * X[:, 4] + 0.3 * X[:, 5]).astype(np.float32)
        knn_norm = _min_max_norm(knn_raw)
        co_sum = X[:, 9].astype(np.float32)
    else:
        knn_norm = np.zeros(len(scoped_cands), dtype=np.float32)
        co_sum = np.array(
            [float((stats.get("target_author_counts") or {}).get(cid, 0)) for cid in scoped_cands],
            dtype=np.float32,
        )

    if fitted_models:
        hgb_raw = score_with_hgb_ensemble(fitted_models, X)
        hgb_norm = _min_max_norm(hgb_raw)
    else:
        hgb_raw = np.zeros(len(scoped_cands), dtype=np.float32)
        hgb_norm = np.zeros(len(scoped_cands), dtype=np.float32)

    if tier == "cold_start":
        # Cold-start (`has_history=0.0`): semantic alignment + layer-30 medoid centrality + coauthor/HGB/literature signal
        cand_mat = np.stack([embeddings[c] for c in scoped_cands]).astype(np.float32)
        centroid = cand_mat.mean(axis=0)
        c_norm = float(np.linalg.norm(centroid))
        if c_norm > 1e-8:
            centroid = centroid / c_norm
        medoid_sim = _min_max_norm(cand_mat @ centroid)
        coauthor_col = X[:, 37].astype(np.float32)
        coauthor_bonus = _min_max_norm(coauthor_col) if float(coauthor_col.max()) > 0.0 else 0.0
        if fitted_models:
            hybrid = (
                0.50 * sem_scores
                + 0.20 * medoid_sim
                + 0.15 * hgb_norm
                + 0.10 * pop_prior
                + 0.05 * coauthor_bonus
            ).astype(np.float32)
        else:
            hybrid = (
                0.55 * sem_scores + 0.25 * medoid_sim + 0.15 * pop_prior + 0.05 * coauthor_bonus
            ).astype(np.float32)
        knn_display = medoid_sim
    elif tier == "sparse_history":
        # Sparse history (1-2 targets): lean on layer-30 biological similarity + semantic profile
        if fitted_models:
            hybrid = (
                0.45 * knn_norm + 0.30 * sem_scores + 0.20 * hgb_norm + 0.05 * pop_prior
            ).astype(np.float32)
        else:
            hybrid = (0.55 * knn_norm + 0.35 * sem_scores + 0.10 * pop_prior).astype(np.float32)
        knn_display = knn_norm
    else:
        # Rich history (>=3 targets): 38-feature 3-seed HGB backbone + semantic profile + layer-30 KNN
        sem_w = 0.15 if prof_conf == "low" else 0.25
        if fitted_models:
            hybrid = ((0.90 - sem_w) * hgb_norm + sem_w * sem_scores + 0.10 * knn_norm).astype(
                np.float32
            )
        else:
            hybrid = ((0.90 - sem_w) * knn_norm + sem_w * sem_scores + 0.10 * pop_prior).astype(
                np.float32
            )
        knn_display = knn_norm

    order = list(np.argsort(-hybrid, kind="mergesort"))
    chosen_indices: list[int] = order[: max(1, int(top_k))]

    # Cold-start item exploration: ensure newly curated zero-cooccurrence pMHCs with strong embedding+semantic match can surface
    if (
        explore_novel_slots > 0
        and len(scoped_cands) > len(chosen_indices)
        and len(chosen_indices) >= 3
    ):
        novel_pool = [
            idx
            for idx in order
            if idx not in chosen_indices
            and float(co_sum[idx]) == 0.0
            and float(0.5 * knn_display[idx] + 0.5 * sem_scores[idx]) >= 0.55
        ]
        for slot_offset, nov_idx in enumerate(novel_pool[: int(explore_novel_slots)], start=1):
            replace_pos = len(chosen_indices) - slot_offset
            if replace_pos >= 1:
                chosen_indices[replace_pos] = nov_idx

    chosen_indices.sort(key=lambda idx: -float(hybrid[idx]))
    ranked_rows: list[dict[str, Any]] = []
    for rank_pos, idx in enumerate(chosen_indices, start=1):
        cid = scoped_cands[int(idx)]
        ranked_rows.append(
            {
                "rank": rank_pos,
                "target_id": cid,
                "interest_score": round(float(hybrid[int(idx)]), 6),
                "hgb_score": round(float(hgb_raw[int(idx)]), 6),
                "semantic_score": round(float(sem_scores[int(idx)]), 6),
                "embedding_similarity_score": round(float(knn_display[int(idx)]), 6),
                "routing_tier": tier,
                "cold_start_novel_target": bool(float(co_sum[int(idx)]) == 0.0),
            }
        )

    meta = {
        "routing_tier": tier,
        "scoped_history_count": len(scoped_hist),
        "biological_scope": scope,
        "scope_gate": gate_report,
    }
    return ranked_rows, meta
