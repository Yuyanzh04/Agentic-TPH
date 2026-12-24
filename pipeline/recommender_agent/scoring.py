"""Cross-species MHC candidate scoring, online HGB ranker fitting, and citation verification.

Implements the 38-feature cross-species MHC researcher-target tabular schema and regularized
three-seed HistGradientBoosting ranker (`max_leaf_nodes=31`, `learning_rate=0.1`,
`max_iter=100`, `l2_regularization=0.1`, `seeds=(17, 42, 73)`).

Offline benchmark evaluation scripts (`Last-one`, `Last-three`, `Last-paper` vs baselines)
are kept separately under `exp/recommender/`.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
import math
import re
from typing import Any

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from core_engine.adapters.mhc_taxonomy import normalize_mhc_class
from core_engine.recommender.features import (
    FEATURE_NAMES,
    HGB_SEEDS,
    SELECTED_HGB_CONFIG,
    build_hgb_classifier,
    compute_embedding_similarity_features,
    score_hgb_ensemble,
)


@dataclass(frozen=True)
class ResearcherRecord:
    researcher_id: str
    display_name: str
    history_target_ids: tuple[str, ...]
    paper_ids: tuple[str, ...]
    chronological_papers: tuple[tuple[str, tuple[str, ...]], ...] = ()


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


def _parse_pub_month(obj: Mapping[str, Any]) -> int | None:
    """Parse publication month as `year * 12 + month` (`1 <= month <= 12`).

    Returns `year * 12 + 1` when only a 4-digit year is supplied, or `None` when
    the record is undated.
    """
    for key in ("published_at", "publication_date", "month", "date"):
        val = obj.get(key)
        if val in (None, ""):
            continue
        text = str(val).strip()
        m_ym = re.match(r"^(\d{4})-(\d{1,2})", text)
        if m_ym:
            yr, mo = int(m_ym.group(1)), int(m_ym.group(2))
            if 1900 <= yr <= 2100 and 1 <= mo <= 12:
                return yr * 12 + mo
        m_y = re.match(r"^(\d{4})", text)
        if m_y:
            yr = int(m_y.group(1))
            if 1900 <= yr <= 2100:
                return yr * 12 + 1
    for key in ("published_year", "year"):
        val = obj.get(key)
        if val in (None, ""):
            continue
        try:
            yr = int(val)
            if 1900 <= yr <= 2100:
                return yr * 12 + 1
        except (TypeError, ValueError):
            pass
    return None


def build_corpus_statistics(
    targets: Mapping[str, Mapping[str, Any]],
    histories: Sequence[Sequence[str]],
    *,
    researchers: Sequence[ResearcherRecord] = (),
    papers: Mapping[str, Mapping[str, Any]] | None = None,
    visible_targets_by_researcher: Mapping[str, Sequence[str]] | None = None,
    masked_targets_by_researcher: Mapping[str, set[str]] | None = None,
    global_masked_targets_for_papers: set[str] | None = None,
    strict_masked: bool = False,
) -> dict[str, Any]:
    """Compute study-level corpus statistics aligned with the 38-feature schema.

    When `strict_masked=True`, withheld targets specified via
    `masked_targets_by_researcher` (and unattributed target-metadata papers for
    `global_masked_targets_for_papers`) are excluded from study counts, recency
    decay, version counts, co-occurrence, and coauthor affinity. Callers using
    `strict_masked=True` prevent `build_feature_matrix` from falling back to
    unmasked static metadata fields on target records.
    """
    masked_by_rid = masked_targets_by_researcher or {}
    global_masked = {str(t) for t in (global_masked_targets_for_papers or set())}

    paper_version_counts: dict[str, int] = {}
    paper_months: dict[str, int] = {}
    if papers:
        for pid, pmeta in papers.items():
            if not isinstance(pmeta, Mapping):
                continue
            spid = str(pid)
            aids = pmeta.get("article_ids") if isinstance(pmeta.get("article_ids"), list) else []
            ver = max(1, int(pmeta.get("version_count") or len(aids) or 1))
            paper_version_counts[spid] = ver
            mo = _parse_pub_month(pmeta)
            if mo is not None:
                paper_months[spid] = mo

    # Collect distinct visible `(paper_id, target_id)` study links and researcher links.
    target_visible_papers: dict[str, set[str]] = defaultdict(set)
    paper_visible_targets: dict[str, set[str]] = defaultdict(set)
    target_visible_authors: dict[str, set[str]] = defaultdict(set)
    author_target_studies: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
    author_target_unattributed: dict[str, set[str]] = defaultdict(set)
    researcher_visible_papers: dict[str, set[str]] = {}
    visible_paper_authors: dict[str, set[str]] = defaultdict(set)
    masked_paper_target_pairs: set[tuple[str, str]] = set()
    synthetic_cooccur_groups: list[set[str]] = []

    if researchers:
        for r in researchers:
            rid = r.researcher_id
            masked_r = {str(t) for t in (masked_by_rid.get(rid) or ())}
            raw_vis = (
                visible_targets_by_researcher[rid]
                if (
                    visible_targets_by_researcher is not None
                    and rid in visible_targets_by_researcher
                )
                else r.history_target_ids
            )
            vis_list = list(
                dict.fromkeys(
                    str(t) for t in raw_vis if str(t) in targets and str(t) not in masked_r
                )
            )
            vis_set = set(vis_list)
            r_pids = [str(p) for p in r.paper_ids if p]
            r_pid_set = set(r_pids)
            vis_papers_r: set[str] = set()

            for tid in vis_set:
                target_visible_authors[tid].add(rid)

            if r.chronological_papers:
                for pid, p_targets in r.chronological_papers:
                    spid = str(pid)
                    if not spid:
                        continue
                    has_visible_in_paper = False
                    for raw_t in p_targets:
                        tid = str(raw_t)
                        if tid not in targets:
                            continue
                        if tid in masked_r or tid not in vis_set:
                            masked_paper_target_pairs.add((spid, tid))
                            continue
                        has_visible_in_paper = True
                        target_visible_papers[tid].add(spid)
                        paper_visible_targets[spid].add(tid)
                        author_target_studies[rid][tid].add(spid)
                        vis_papers_r.add(spid)
                    if has_visible_in_paper:
                        visible_paper_authors[spid].add(rid)
                if masked_r:
                    for pid in r_pids:
                        for tid in masked_r:
                            masked_paper_target_pairs.add((pid, tid))
            else:
                if masked_r:
                    for pid in r_pids:
                        for tid in masked_r:
                            masked_paper_target_pairs.add((pid, tid))
                for pid in r_pids:
                    visible_paper_authors[pid].add(rid)
                linked_any_paper = False
                for tid in vis_list:
                    t_pids = {str(p) for p in (targets[tid].get("paper_ids") or ()) if p}
                    matched = r_pid_set & t_pids
                    if matched:
                        linked_any_paper = True
                        for spid in matched:
                            if (spid, tid) in masked_paper_target_pairs:
                                continue
                            target_visible_papers[tid].add(spid)
                            paper_visible_targets[spid].add(tid)
                            author_target_studies[rid][tid].add(spid)
                            vis_papers_r.add(spid)
                    elif len(r_pids) == 1:
                        linked_any_paper = True
                        spid = r_pids[0]
                        if (spid, tid) not in masked_paper_target_pairs:
                            target_visible_papers[tid].add(spid)
                            paper_visible_targets[spid].add(tid)
                            author_target_studies[rid][tid].add(spid)
                            vis_papers_r.add(spid)
                    else:
                        author_target_unattributed[rid].add(tid)
                if not linked_any_paper and len(vis_list) > 1:
                    synthetic_cooccur_groups.append(set(vis_list))
            researcher_visible_papers[rid] = vis_papers_r

        # Populate target metadata links that were not already masked for this query.
        # In strict_masked mode, skip unattributed metadata links for globally withheld
        # targets so a masked target never leaks through static `target["paper_ids"]`.
        for tid, tmeta in targets.items():
            stid = str(tid)
            t_mo = _parse_pub_month(tmeta)
            if t_mo is not None:
                for raw_p in tmeta.get("paper_ids") or ():
                    spid = str(raw_p)
                    if spid:
                        paper_months.setdefault(spid, t_mo)
            if strict_masked and stid in global_masked:
                continue
            for raw_p in tmeta.get("paper_ids") or ():
                spid = str(raw_p)
                if not spid or (spid, stid) in masked_paper_target_pairs:
                    continue
                target_visible_papers[stid].add(spid)
                paper_visible_targets[spid].add(stid)
    else:
        for tid, tmeta in targets.items():
            stid = str(tid)
            t_mo = _parse_pub_month(tmeta)
            if t_mo is not None:
                for raw_p in tmeta.get("paper_ids") or ():
                    spid = str(raw_p)
                    if spid:
                        paper_months.setdefault(spid, t_mo)
            if strict_masked and stid in global_masked:
                continue
            for raw_p in tmeta.get("paper_ids") or ():
                spid = str(raw_p)
                if spid:
                    target_visible_papers[stid].add(spid)
                    paper_visible_targets[spid].add(stid)

    # Track distinct history-based author counts (used both for Feature #3 and as
    # fallback when no paper_id links exist for a target).
    history_author_counts: Counter[str] = Counter()
    for hist in histories:
        unique_t = sorted({str(t) for t in hist if str(t) in targets})
        for t in unique_t:
            history_author_counts[t] += 1
        if not researchers and len(unique_t) > 1:
            synthetic_cooccur_groups.append(set(unique_t))

    target_author_counts: Counter[str] = Counter()
    if researchers:
        for tid, rset in target_visible_authors.items():
            target_author_counts[tid] = len(rset)
    else:
        target_author_counts.update(history_author_counts)

    # Study-level popularity P_c and co-occurrence W_{c,h} over distinct visible studies.
    target_paper_counts: Counter[str] = Counter()
    target_version_counts: Counter[str] = Counter()
    for tid in targets:
        stid = str(tid)
        v_papers = target_visible_papers.get(stid)
        if v_papers:
            target_paper_counts[stid] = len(v_papers)
            target_version_counts[stid] = sum(
                max(1, int(paper_version_counts.get(pid, 1))) for pid in v_papers
            )
        elif not strict_masked:
            fallback_cnt = int(target_author_counts.get(stid, 0))
            if fallback_cnt > 0:
                target_paper_counts[stid] = fallback_cnt
                target_version_counts[stid] = fallback_cnt
        else:
            # In strict_masked mode, only fall back to visible history author count
            # for targets that have no paper_ids anywhere in metadata.
            if not (targets[stid].get("paper_ids") or ()) and target_author_counts.get(stid, 0) > 0:
                target_paper_counts[stid] = int(target_author_counts[stid])
                target_version_counts[stid] = int(target_author_counts[stid])

    cooccur: dict[str, Counter[str]] = defaultdict(Counter)
    for tset in paper_visible_targets.values():
        if len(tset) > 1:
            ordered = sorted(tset)
            for i, left in enumerate(ordered):
                for right in ordered[i + 1 :]:
                    cooccur[left][right] += 1
                    cooccur[right][left] += 1
    for tset in synthetic_cooccur_groups:
        if len(tset) > 1:
            ordered = sorted(tset)
            for i, left in enumerate(ordered):
                for right in ordered[i + 1 :]:
                    cooccur[left][right] += 1
                    cooccur[right][left] += 1

    # Compute the corpus reference month across visible studies and exponential 24-month decay.
    visible_months = [paper_months[pid] for pid in paper_visible_targets if pid in paper_months]
    max_corpus_month = (
        max(visible_months)
        if visible_months
        else (max(paper_months.values()) if (not strict_masked and paper_months) else None)
    )
    target_recent_popularity: dict[str, float] = {}
    if max_corpus_month is not None:
        for tid, v_papers in target_visible_papers.items():
            rec = 0.0
            for pid in v_papers:
                mo = paper_months.get(pid)
                if mo is not None:
                    delta_m = max(0, max_corpus_month - mo)
                    rec += math.exp(-delta_m / 24.0)
            target_recent_popularity[tid] = rec

    # Per-researcher coauthor graph and study-multiplicity counts N_{u,c}.
    coauthor_target_study_counts: dict[str, dict[str, dict[str, int]]] = {}
    coauthor_totals: dict[str, int] = {}
    if researchers:
        for r in researchers:
            rid = r.researcher_id
            r_papers = [str(p) for p in r.paper_ids if p]
            coauthors = {
                other
                for pid in r_papers
                for other in visible_paper_authors.get(pid, ())
                if other != rid
            }
            coauthor_totals[rid] = len(coauthors)
            per_coauthor_counts: dict[str, dict[str, int]] = {}
            for co_rid in coauthors:
                t_counts: dict[str, int] = {}
                for tid, study_set in author_target_studies.get(co_rid, {}).items():
                    if study_set:
                        t_counts[tid] = len(study_set)
                for tid in author_target_unattributed.get(co_rid, ()):
                    t_counts.setdefault(tid, 1)
                if t_counts:
                    per_coauthor_counts[co_rid] = t_counts
            coauthor_target_study_counts[rid] = per_coauthor_counts

    max_pop = max(target_author_counts.values(), default=1)
    max_paper_pop = max(target_paper_counts.values(), default=1)
    return {
        "target_author_counts": target_author_counts,
        "target_paper_counts": target_paper_counts,
        "target_version_counts": target_version_counts,
        "target_recent_popularity": target_recent_popularity,
        "cooccur": cooccur,
        "max_popularity": max(1, max_pop),
        "max_paper_popularity": max(1, max_paper_pop),
        "paper_version_counts": paper_version_counts,
        "paper_months": paper_months,
        "max_corpus_month": max_corpus_month,
        "coauthor_target_study_counts": coauthor_target_study_counts,
        "coauthor_totals": coauthor_totals,
        "researcher_visible_papers": researcher_visible_papers,
        "strict_masked": bool(strict_masked),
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
    norm = normalize_mhc_class(text)
    if norm in {"I", "II"}:
        return norm.lower()
    if "class ii" in text or "class 2" in text:
        return "ii"
    if "class i" in text or "class 1" in text:
        return "i"
    return "unknown"


def _species_bucket(val: Any) -> str:
    from core_engine.adapters.mhc_taxonomy import normalize_species_bucket

    return normalize_species_bucket(val)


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
    """Compute the 38 researcher-candidate features aligned with the tabular schema."""
    n = len(candidate_ids)
    if n == 0:
        return np.zeros((0, len(FEATURE_NAMES)), dtype=np.float32)

    strict_masked = bool(stats.get("strict_masked", False))
    hist = list(
        dict.fromkeys(
            str(tid) for tid in visible_history if str(tid) in targets and str(tid) in embeddings
        )
    )
    has_hist = len(hist) > 0

    cand_vecs = np.stack([embeddings[cid] for cid in candidate_ids], axis=0)
    hist_vecs = (
        np.stack([embeddings[t] for t in hist], axis=0)
        if has_hist
        else np.zeros((0, cand_vecs.shape[1]), dtype=np.float32)
    )
    emb_max, emb_mean, emb_min, emb_top3, emb_legacy = compute_embedding_similarity_features(
        cand_vecs, hist_vecs
    )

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

    author_counts: Counter[str] = stats["target_author_counts"]
    paper_counts: Mapping[str, int] = stats.get("target_paper_counts") or {}
    version_counts: Mapping[str, int] = stats.get("target_version_counts") or {}
    recent_pop_map: Mapping[str, float] = stats.get("target_recent_popularity") or {}
    cooccur: Mapping[str, Counter[str]] = stats["cooccur"]
    scale = math.log1p(
        float(max(1, int(stats.get("max_paper_popularity") or stats["max_popularity"])))
    )
    coauthor_studies_for_rid: Mapping[str, Mapping[str, int]] = (
        ((stats.get("coauthor_target_study_counts") or {}).get(researcher_id) or {})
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
        rows[:, 11] = math.log1p(len(hist))
        # Aligned with exp/recommender/run_research_direction.py: count query-visible history paper groups.
        r_vis_papers_map = stats.get("researcher_visible_papers") or {}
        if researcher_id and researcher_id in r_vis_papers_map:
            rows[:, 12] = math.log1p(len(r_vis_papers_map[researcher_id]))
        else:
            rows[:, 12] = math.log1p(len(hist_papers))
        rows[:, 23] = hist_cov
        rows[:, 24] = float(hist_cov == 0.0)
        rows[:, 33] = 1.0
    else:
        rows[:, 11] = 0.0
        rows[:, 12] = 0.0
        rows[:, 23] = 0.0
        rows[:, 24] = 1.0
        rows[:, 33] = 0.0

    raw_coauthor_affinity = np.zeros(n, dtype=np.float64)
    has_static_affinity_fallback = np.zeros(n, dtype=np.bool_)

    for idx, cid in enumerate(candidate_ids):
        meta = targets[cid]
        stat_paper_cnt = float(paper_counts.get(cid, 0))
        stat_author_cnt = float(author_counts.get(cid, 0))
        stat_version_cnt = float(version_counts.get(cid, 0))

        if strict_masked:
            # Never fall back to unmasked static target metadata under closure masking.
            pub_paper_cnt = stat_paper_cnt
            author_cnt = stat_author_cnt
            version_cnt = stat_version_cnt
            recency = float(recent_pop_map.get(cid, 0.0))
        else:
            pub_paper_cnt = (
                stat_paper_cnt
                if stat_paper_cnt > 0.0
                else float(
                    meta.get("paper_count") or len(meta.get("paper_ids") or ()) or stat_author_cnt
                )
            )
            author_cnt = (
                float(meta["author_count"])
                if meta.get("author_count") is not None
                else stat_author_cnt
            )
            version_cnt = (
                float(meta["version_count"])
                if meta.get("version_count") is not None
                else (stat_version_cnt if stat_version_cnt > 0.0 else pub_paper_cnt)
            )
            if meta.get("recency_score") is not None:
                recency = float(meta["recency_score"])
            else:
                recency = float(recent_pop_map.get(cid, 0.0))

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

        if coauthor_total_for_rid > 0:
            aff_sum = 0.0
            for t_map in coauthor_studies_for_rid.values():
                n_uc = int(t_map.get(cid, 0))
                if n_uc > 0:
                    aff_sum += math.log1p(float(n_uc))
            raw_coauthor_affinity[idx] = aff_sum / float(coauthor_total_for_rid)
        elif not strict_masked and meta.get("coauthor_affinity") is not None:
            has_static_affinity_fallback[idx] = True

        rows[idx, 34] = math.log1p(max(0.0, pub_paper_cnt)) / scale
        rows[idx, 35] = math.log1p(cf_sum / max(1, len(hist))) / scale if has_hist else 0.0
        rows[idx, 36] = math.log1p(cf_max) / scale if has_hist else 0.0

    # Normalize Feature #38 (`collab_known_coauthor_item_affinity`) as
    # `log1p(a_c) / log1p(max(1.0, max_c' a_c'))`.
    affinity_scale = math.log1p(max(float(raw_coauthor_affinity.max(initial=0.0)), 1.0))
    for idx, cid in enumerate(candidate_ids):
        if has_static_affinity_fallback[idx]:
            rows[idx, 37] = float(targets[cid]["coauthor_affinity"])
        else:
            rows[idx, 37] = math.log1p(raw_coauthor_affinity[idx]) / affinity_scale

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
        clf = build_hgb_classifier(SELECTED_HGB_CONFIG, int(seed))
        clf.fit(X_train, y_train, sample_weight=sample_weight)
        models.append(clf)
    return models


def score_with_hgb_ensemble(
    models: Sequence[HistGradientBoostingClassifier],
    X: np.ndarray,
) -> np.ndarray:
    return score_hgb_ensemble(models, X)


def fit_online_hgb_ranker(
    *,
    researchers: Sequence[ResearcherRecord],
    targets: Mapping[str, Mapping[str, Any]],
    embeddings: Mapping[str, np.ndarray],
    papers: Mapping[str, Mapping[str, Any]] | None = None,
    seeds: Sequence[int] = HGB_SEEDS,
) -> list[HistGradientBoostingClassifier]:
    """Fit the three-seed 38-feature HGB ranker across the three paper tasks.

    Constructs query-masked training rows across `Last-one`, `Last-three`, and
    `Last-paper` tasks with coauthor-component closure masking and inverse-study-count
    query weighting (`w_q / (|P| + N_neg)`, `N_neg = min(100, max(20, 20 * |P|))`).
    """
    universe = sorted(t for t in targets if t in embeddings)
    if len(universe) < 2 or not researchers:
        return []

    comp_map = connected_author_components(researchers)
    neg_rng = np.random.default_rng(int(seeds[0]) if seeds else HGB_SEEDS[0])

    def _masked_stats_for_query(
        queried: ResearcherRecord,
        visible_hist: Sequence[str],
        withheld: set[str],
    ) -> dict[str, Any]:
        q_comp = comp_map.get(queried.researcher_id)
        q_papers = {str(p) for p in queried.paper_ids if p}
        masked_by_rid: dict[str, set[str]] = {}
        visible_by_rid: dict[str, Sequence[str]] = {}
        histories_for_stats: list[Sequence[str]] = []
        for other in researchers:
            o_rid = other.researcher_id
            o_papers = {str(p) for p in other.paper_ids if p}
            in_closure = (
                o_rid == queried.researcher_id
                or (q_comp is not None and comp_map.get(o_rid) == q_comp)
                or bool(q_papers & o_papers)
            )
            if o_rid == queried.researcher_id:
                masked_by_rid[o_rid] = set(withheld)
                visible_by_rid[o_rid] = [t for t in visible_hist if t not in withheld]
            elif in_closure:
                masked_by_rid[o_rid] = set(withheld)
                visible_by_rid[o_rid] = [t for t in other.history_target_ids if t not in withheld]
            else:
                visible_by_rid[o_rid] = list(other.history_target_ids)
                histories_for_stats.append(visible_by_rid[o_rid])
        return build_corpus_statistics(
            targets,
            histories_for_stats,
            researchers=researchers,
            papers=papers,
            visible_targets_by_researcher=visible_by_rid,
            masked_targets_by_researcher=masked_by_rid,
            global_masked_targets_for_papers=set(withheld),
            strict_masked=True,
        )

    pending_queries: list[tuple[ResearcherRecord, list[str], set[str], str]] = []
    study_query_counts: Counter[str] = Counter()

    for r in researchers:
        uniq = list(dict.fromkeys(t for t in r.history_target_ids if t in embeddings))
        if len(uniq) >= 2:
            last_one_pos = {uniq[-1]}
            last_one_vis = uniq[:-1]
            study_key = (
                str(r.chronological_papers[-1][0])
                if r.chronological_papers
                else f"r:{r.researcher_id}:last1"
            )
            pending_queries.append((r, last_one_vis, last_one_pos, study_key))
            study_query_counts[study_key] += 1

        if len(uniq) >= 4:
            last_three_pos = set(uniq[-3:])
            last_three_vis = [t for t in uniq[:-3] if t not in last_three_pos]
            if last_three_vis:
                study_key = (
                    str(r.chronological_papers[-1][0])
                    if r.chronological_papers
                    else f"r:{r.researcher_id}:last3"
                )
                pending_queries.append((r, last_three_vis, last_three_pos, study_key))
                study_query_counts[study_key] += 1

        if len(r.chronological_papers) >= 2:
            valid_papers = [
                (str(pid), [str(t) for t in ptids if str(t) in embeddings])
                for pid, ptids in r.chronological_papers
            ]
            valid_papers = [(pid, ptids) for pid, ptids in valid_papers if ptids]
            if len(valid_papers) >= 2:
                last_pid, last_ptids = valid_papers[-1]
                lp_pos = set(last_ptids)
                lp_vis = list(
                    dict.fromkeys(
                        t for _pid, ptids in valid_papers[:-1] for t in ptids if t not in lp_pos
                    )
                )
                if lp_vis and lp_pos:
                    pending_queries.append((r, lp_vis, lp_pos, last_pid))
                    study_query_counts[last_pid] += 1

    X_blocks: list[np.ndarray] = []
    y_blocks: list[np.ndarray] = []
    w_blocks: list[np.ndarray] = []

    for r, vis, pos, study_key in pending_queries:
        cands = [t for t in universe if t not in set(vis)]
        sampled_cands, y_q, w_q = sample_query_training_candidates(
            cands, pos, neg_rng, negatives_per_positive=20, max_negatives=100
        )
        if len(sampled_cands) > 0 and 0 < int(y_q.sum()) < len(y_q):
            stats_q = _masked_stats_for_query(r, vis, pos)
            X_q = build_feature_matrix(
                visible_history=vis,
                candidate_ids=sampled_cands,
                targets=targets,
                embeddings=embeddings,
                stats=stats_q,
                researcher_id=r.researcher_id,
            )
            study_weight = 1.0 / float(max(1, study_query_counts[study_key]))
            X_blocks.append(X_q)
            y_blocks.append(y_q)
            w_blocks.append(w_q * study_weight)

    if not X_blocks:
        return []
    X_train = np.concatenate(X_blocks, axis=0)
    y_train = np.concatenate(y_blocks, axis=0)
    w_train = np.concatenate(w_blocks, axis=0)
    if not (0 < int(y_train.sum()) < len(y_train)):
        return []
    return fit_three_seed_hgb(X_train, y_train, sample_weight=w_train, seeds=seeds)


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
# Species & MHC-Class Gating + Semantic Profile Alignment + Adaptive Routing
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
    norm = normalize_mhc_class(raw)
    return norm if norm in {"I", "II"} else "UNKNOWN"


def _infer_species_from_text_tokens(tokens: Iterable[str]) -> set[str]:
    found: set[str] = set()
    nonhuman_re = re.compile(r"\bnon[-_\s]?human\b")
    human_re = re.compile(r"(?<![a-z])(?:hla[-\s]|human|patient|clinical)(?![a-z])")
    mouse_re = re.compile(r"(?<![a-z])(?:h-2|murine|mouse|c57bl|balb/c|syngeneic)(?![a-z])")
    macaque_re = re.compile(r"(?<![a-z])(?:mamu|macaque|rhesus|siv)(?![a-z])")
    for raw in tokens:
        low = str(raw or "").lower()
        is_explicit_nonhuman = bool(nonhuman_re.search(low))
        if not is_explicit_nonhuman and human_re.search(low):
            found.add("human")
        if mouse_re.search(low):
            found.add("mouse")
        if macaque_re.search(low):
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

    # For cold-start or sparse histories without resolved species/class, consult profile preferences.
    prof_tokens = [
        *(prof.get("mhc_preferences") or []),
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

    # Relax MHC class only if strict gating empties a tiny synthetic catalog, preserving species when possible.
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


def _min_max_norm(arr: np.ndarray) -> np.ndarray:
    if len(arr) == 0:
        return arr.astype(np.float32)
    lo = float(arr.min())
    hi = float(arr.max())
    if hi - lo < 1e-8:
        return np.full(len(arr), 0.5, dtype=np.float32)
    return ((arr - lo) / (hi - lo)).astype(np.float32)


def rank_candidates(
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
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Rank domain-compatible candidate pMHCs using the three-seed 38-feature HGB ensemble.

    Enforces host-species and MHC-class compatibility gating, scores candidates strictly
    by the mean predicted probability of the three-seed 38-feature HGB ensemble when
    history and fitted models are present, and falls back to the corpus study-popularity
    prior (`log_public_paper_count`) for cold-start queries (`H = ∅`) or when no models
    are fitted.
    """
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
        return [], {
            "routing_tier": "empty",
            "scoring_mode": "hgb",
            "scope": scope,
            "gate": gate_report,
        }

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
    tier = "cold_start" if len(scoped_hist) == 0 else "hgb_ranked"

    X = build_feature_matrix(
        visible_history=scoped_hist,
        candidate_ids=scoped_cands,
        targets=targets,
        embeddings=embeddings,
        stats=stats,
        researcher_id=researcher_id,
    )
    if len(scoped_hist) > 0:
        knn_norm = _min_max_norm(X[:, 8].astype(np.float32))
        co_sum = X[:, 9].astype(np.float32)
    else:
        knn_norm = np.zeros(len(scoped_cands), dtype=np.float32)
        co_sum = np.array(
            [
                float(
                    (
                        stats.get("target_paper_counts") or stats.get("target_author_counts") or {}
                    ).get(cid, 0)
                )
                for cid in scoped_cands
            ],
            dtype=np.float32,
        )

    if fitted_models and len(scoped_hist) > 0:
        hgb_raw = np.asarray(score_with_hgb_ensemble(fitted_models, X), dtype=np.float32)
        scores = hgb_raw
    else:
        hgb_raw = (
            np.asarray(score_with_hgb_ensemble(fitted_models, X), dtype=np.float32)
            if fitted_models
            else np.zeros(len(scoped_cands), dtype=np.float32)
        )
        scores = np.asarray(X[:, 0], dtype=np.float32)
        tier = "popularity_prior" if len(scoped_hist) > 0 else "cold_start"

    order = list(np.argsort(-scores, kind="mergesort"))
    chosen_indices = order[: max(1, int(top_k))]
    ranked_rows: list[dict[str, Any]] = []
    for rank_pos, idx in enumerate(chosen_indices, start=1):
        cid = scoped_cands[int(idx)]
        ranked_rows.append(
            {
                "rank": rank_pos,
                "target_id": cid,
                "interest_score": round(float(scores[int(idx)]), 6),
                "hgb_score": round(float(hgb_raw[int(idx)]), 6),
                "embedding_similarity_score": round(float(knn_norm[int(idx)]), 6),
                "routing_tier": tier,
                "cold_start_novel_target": bool(float(co_sum[int(idx)]) == 0.0),
            }
        )

    meta = {
        "routing_tier": tier,
        "scoring_mode": "hgb",
        "scoped_history_count": len(scoped_hist),
        "biological_scope": scope,
        "scope_gate": gate_report,
    }
    return ranked_rows, meta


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
    explore_novel_slots: int = 0,
    scoring_mode: str = "hgb",
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Backward-compatible alias delegating to `rank_candidates` (three-seed 38-feature HGB)."""
    del explore_novel_slots
    norm_mode = str(scoring_mode or "hgb").strip().lower()
    if norm_mode not in {"hgb", "hgb_only"}:
        raise ValueError(f"unsupported scoring_mode {scoring_mode!r}; expected 'hgb' or 'hgb_only'")
    return rank_candidates(
        visible_history=visible_history,
        candidate_ids=candidate_ids,
        targets=targets,
        embeddings=embeddings,
        stats=stats,
        fitted_models=fitted_models,
        profile=profile,
        feedback_events=feedback_events,
        researcher_id=researcher_id,
        top_k=top_k,
        strict_species=strict_species,
        strict_mhc_class=strict_mhc_class,
    )
