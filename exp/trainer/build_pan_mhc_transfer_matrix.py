#!/usr/bin/env python3
"""Build 11 Pan-MHC Level III workspaces (33 3-seed cells) with distance-stratified (`d=1`, `d=2`, `d>=3`)
and 100%-solvable within-MHC 1:1 degree-balanced benchmarks across all 4 MHC domains (`human_I`, `human_II`, `nonhuman_I`, `nonhuman_II`).

Protocol:
- Reference corpus: official TPH26 release across all 4 Pan-MHC domains (`human_I` 136,822 rows, `human_II` 11,531 rows,
  `nonhuman_I` 9,254 rows, `nonhuman_II` 4,487 rows).
- For every domain `D` in `("human_I", "human_II", "nonhuman_I", "nonhuman_II")`, builds 4 disjoint evaluation regimes (`seed = 42`):
  1. `unseen_d3`: Exact minimum Levenshtein edit distance `min_d(p, train_D) >= 3` (Strict unseen peptide regime).
  2. `unseen_d2`: Exact minimum Levenshtein edit distance `min_d(p, train_D) == 2` (`d = 0` and any `d <= 1` neighbors excluded from train).
  3. `unseen_d1`: Exact minimum Levenshtein edit distance `min_d(p, train_D) == 1` (`d = 0` excluded from train; retains >= 1 `d = 1` neighbor in train).
  4. `test`: Pair-holdout test set drawn from the remaining training peptides (frequency-capped per allele/peptide/TCR so 1:1 degree-balanced matching is also 100% feasible).
- Within each (domain, regime), enforces per-allele per-peptide and per-TCR positive row capping via `solve_allele_group_smart`
  and runs `build_balanced_unseen_test.py` (`_match_group`) so that **100% of held-out positive rows in every regime and every domain
  have an exact within-MHC 1:1 degree-balanced (`b`-matching) negative counterpart** (`feasible_positive_rows == positive_rows_frozen`).
- Also builds the standard 1:1 random-TCR benchmark (`standard_benchmark.csv`) on the exact same frozen positive rows, so every model
  is evaluated on both Standard Negatives and Within-MHC 1:1 Degree-Balanced Negatives on the identical positives.
- All 11 domain combinations (`human_I`, `human_II`, `nonhuman_I`, `nonhuman_II`, 6 pairs, `all_four`) simultaneously subtract
  ALL 4 domains' held-out peptides (`unseen_d1 | unseen_d2_forbidden | unseen_d3`) and `test` pair groups so that all 11 models
  compare apples-to-apples on the exact same 16 (4 domains x 4 regimes) frozen test sets.
"""

from __future__ import annotations

import os

from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd

CODE = Path(".")
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))

from exp.trainer.data import increment_workspaces as iw
from exp.trainer.data import pan_mhc_workspaces as pw
from exp.trainer.data.fixed_splits import deduplicate_evaluation
from exp.trainer.data.pair_identity import (
    SPLIT_PROTOCOL,
    expand_blacklist_by_group,
    potential_pair_keys,
)
from core_engine.trainer.input_settings import WorkspaceInputs
from exp.trainer.build_balanced_unseen_test import (
    _check_balance,
    _make_known_maps,
    _match_group,
    _prepare_frame,
)

RELEASE_ROOT = Path("./data/datasets/tph26/release")
OUT_ROOT = Path(os.environ.get("AGENTIC_TPH_OUT_ROOT", "./runs/trainer/pan_mhc_transfer"))

SEEDS = (1559874338, 590526454, 1675157519)
SPLIT_SEED = 42
DOMAINS = pw.DOMAINS
REGIMES = ("unseen_d1", "unseen_d2", "unseen_d3", "test")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def solve_allele_group_smart(
    gdf: pd.DataFrame,
    known_source: set[tuple[str, str]],
    known_model: set[tuple[str, str]],
    rng: np.random.RandomState,
    max_rows_per_pep: int = 15,
    max_rows_per_tcr: int = 2,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame | None, dict[str, Any]]:
    idx = list(gdf.index)
    rng.shuffle(idx)
    sub = gdf.loc[idx].copy().reset_index(drop=True)
    sub, _ = deduplicate_evaluation(sub)
    sub = sub.groupby("pep", group_keys=False).head(max_rows_per_pep).reset_index(drop=True)
    sub = sub.groupby("ab", group_keys=False).head(max_rows_per_tcr).reset_index(drop=True)
    last_rep: dict[str, Any] = {"status": "infeasible"}
    for _ in range(400):
        n = len(sub)
        if n < 2 or sub["pep"].nunique() < 2 or sub["ab"].nunique() < 2:
            return sub.iloc[0:0], None, last_rep
        p_cap = max(1, (n - 1) // 2)
        t_cap = max(1, min((n - 1) // 2, sub["pep"].nunique() // 2))
        if sub["pep"].value_counts().max() > p_cap:
            sub = sub.groupby("pep", group_keys=False).head(p_cap).reset_index(drop=True)
            continue
        if sub["ab"].value_counts().max() > t_cap:
            sub = sub.groupby("ab", group_keys=False).head(t_cap).reset_index(drop=True)
            continue
        negs, rep = _match_group(sub, known_source=known_source, known_model=known_model, seed=seed)
        last_rep = rep
        if rep["status"] == "feasible":
            return sub, negs, rep
        peps_in_sub = set(sub["pep"])
        bad_tcrs = []
        for ab_val in sub["ab"].unique():
            bound_count = sum(1 for p in peps_in_sub if (p, ab_val) in known_model)
            avail = len(peps_in_sub) - bound_count
            req = int((sub["ab"] == ab_val).sum())
            if avail < req:
                bad_tcrs.append(ab_val)
        if bad_tcrs:
            sub = sub[~sub["ab"].isin(bad_tcrs)].reset_index(drop=True)
            continue
        p_top = sub["pep"].value_counts().index[0]
        drop_i = sub[sub["pep"] == p_top].index[-1]
        sub = sub.drop(index=drop_i).reset_index(drop=True)
    return sub.iloc[0:0], None, last_rep


def build_domain_shells_and_benchmarks(
    domain: str,
    raw_frame: pd.DataFrame,
    all_binders: dict[str, set[str]],
    all_frames_prepared: list[pd.DataFrame],
    seed: int = SPLIT_SEED,
) -> tuple[
    dict[str, pd.DataFrame],
    set[str],
    dict[str, pd.DataFrame],
    dict[str, pd.DataFrame],
    dict[str, Any],
]:
    df = _prepare_frame(raw_frame, level="III", name=domain)
    ks, km = _make_known_maps(all_frames_prepared)
    peps = sorted(set(df["pep"].astype(str)))
    counts = df["pep"].value_counts().to_dict()

    nbr1: dict[str, set[str]] = {p: set() for p in peps}
    nbr2: dict[str, set[str]] = {p: set() for p in peps}
    for i, p in enumerate(peps):
        for q in peps[i + 1 :]:
            if abs(len(p) - len(q)) > 2:
                continue
            dist = iw._edit_distance(p, q, 3)
            if dist == 1:
                nbr1[p].add(q)
                nbr1[q].add(p)
            elif dist == 2:
                nbr2[p].add(q)
                nbr2[q].add(p)

    # 1. Select candidate pool for d >= 3 (no d <= 2 neighbor in domain)
    d3_all = [p for p in peps if not nbr1[p] and not nbr2[p]]
    rng = np.random.RandomState(seed)
    if domain == "human_I":
        c_d3 = [p for p in d3_all if counts[p] <= 300]
        rng.shuffle(c_d3)
        d3_cand = set(c_d3[:220])
    elif domain == "human_II":
        c_d3 = [p for p in d3_all if counts[p] <= 300]
        rng.shuffle(c_d3)
        d3_cand = set(c_d3[:120])
    else:
        c_d3 = [p for p in d3_all if counts[p] <= 400]
        rng.shuffle(c_d3)
        d3_cand = set(c_d3[:28])

    # 2. Select candidate pool for d = 2
    d2_cand: set[str] = set()
    d2_forb: set[str] = set()
    max_n1_for_d2 = 0 if domain == "human_I" else 3
    d2_pool = [
        p
        for p in peps
        if p not in d3_cand
        and len(nbr2[p] - d3_cand) > 0
        and counts[p] <= 300
        and len(nbr1[p]) <= max_n1_for_d2
    ]
    rng2 = np.random.RandomState(seed + 100)
    rng2.shuffle(d2_pool)
    d2_pool.sort(key=lambda p: len(nbr1[p]))
    target_d2_peps = 120 if domain == "human_I" else (55 if domain == "human_II" else 24)
    for p in d2_pool:
        if len(d2_cand) >= target_d2_peps:
            break
        if p in d2_forb:
            continue
        if (nbr1[p] & d2_cand) or (nbr1[p] & d3_cand):
            continue
        cand_forb = d2_forb | {p} | nbr1[p]
        if len(nbr2[p] - cand_forb - d3_cand) == 0:
            continue
        bad = False
        for q in d2_cand:
            if len(nbr2[q] - cand_forb - d3_cand) == 0:
                bad = True
                break
        if bad:
            continue
        d2_cand.add(p)
        d2_forb = cand_forb

    # 3. Select candidate pool for d = 1
    d1_cand: set[str] = set()
    d1_pool = [
        p
        for p in peps
        if p not in d3_cand
        and p not in d2_forb
        and counts[p] <= 300
        and len(nbr1[p] - d3_cand - d2_forb) > 0
    ]
    rng1 = np.random.RandomState(seed + 200)
    rng1.shuffle(d1_pool)
    target_d1_peps = 160 if domain == "human_I" else (60 if domain == "human_II" else 35)
    for p in d1_pool:
        if len(d1_cand) >= target_d1_peps:
            break
        cand_sel = d1_cand | {p}
        if len(nbr1[p] - d3_cand - d2_forb - cand_sel) == 0:
            continue
        bad = False
        for q in nbr1[p] & d1_cand:
            if len(nbr1[q] - d3_cand - d2_forb - cand_sel) == 0:
                bad = True
                break
        if bad:
            continue
        d1_cand.add(p)

    # Solve exact 1:1 degree-balanced groups for unseen_d1, unseen_d2, unseen_d3
    # and enforce exact distance after knowing the actual solved peptides!
    prelim_held = d1_cand | d2_forb | d3_cand
    rem_peps_prelim = set(peps) - prelim_held

    # Filter d2_cand to peptides whose min_d to rem_peps_prelim is EXACTLY 2
    d2_exact_cands = {
        p for p in d2_cand if min(iw._edit_distance(p, q, 4) for q in rem_peps_prelim) == 2
    }
    d1_exact_cands = {
        p for p in d1_cand if min(iw._edit_distance(p, q, 4) for q in rem_peps_prelim) == 1
    }
    d3_exact_cands = {
        p for p in d3_cand if min(iw._edit_distance(p, q, 4) for q in rem_peps_prelim) >= 3
    }

    # Now build the pair-holdout `test` candidate pool from ~8% of the remaining rows,
    # ensuring every remaining peptide retains >= 1 row whose potential_pair_key is disjoint from `test`!
    rem_df_prelim = df[~df["pep"].isin(prelim_held)].copy().reset_index(drop=True)
    rem_df_prelim["_pkey"] = list(potential_pair_keys(rem_df_prelim))
    # For each peptide in rem_df_prelim, reserve one pair_key that cannot be picked into test_cand_df
    reserved_pkeys: set[tuple[str, str]] = set()
    for p_val, g_p in rem_df_prelim.groupby("pep", sort=True):
        reserved_pkeys.add(g_p["_pkey"].iloc[0])
    safe_rem_df = (
        rem_df_prelim[~rem_df_prelim["_pkey"].isin(reserved_pkeys)]
        .drop(columns=["_pkey"])
        .reset_index(drop=True)
    )
    rng_test = np.random.RandomState(seed + 300)
    perm = rng_test.permutation(len(safe_rem_df))
    test_cand_df = safe_rem_df.iloc[perm[: max(150, int(len(rem_df_prelim) * 0.08))]].reset_index(
        drop=True
    )

    regime_cand_dfs = {
        "unseen_d1": df[df["pep"].isin(d1_exact_cands)].reset_index(drop=True),
        "unseen_d2": df[df["pep"].isin(d2_exact_cands)].reset_index(drop=True),
        "unseen_d3": df[df["pep"].isin(d3_exact_cands)].reset_index(drop=True),
        "test": test_cand_df,
    }

    pool = sorted(set(df["ab"].astype(str)))
    beta_by_ab = dict(zip(df["ab"].astype(str), df["beta"].astype(str)))
    cdr3_by_ab = iw.source_cdr3_representatives(df)

    eval_sets_pos: dict[str, pd.DataFrame] = {}
    std_benchmarks: dict[str, pd.DataFrame] = {}
    bal_benchmarks: dict[str, pd.DataFrame] = {}
    domain_report: dict[str, Any] = {"domain": domain, "regimes": {}}

    for r_idx, (rname, cdf) in enumerate(regime_cand_dfs.items()):
        pos_parts, neg_parts = [], []
        for al, gdf in cdf.groupby("hla.allele", sort=True):
            sp, sn, _ = solve_allele_group_smart(
                gdf,
                ks,
                km,
                np.random.RandomState(seed + 17 * (r_idx + 1)),
                max_rows_per_pep=15,
                max_rows_per_tcr=2,
                seed=seed + 17 * (r_idx + 1),
            )
            if len(sp) >= 2 and sn is not None:
                pos_parts.append(sp)
                neg_parts.append(sn)
        assert pos_parts, f"No solvable groups for {domain} {rname}"
        pos_solved = pd.concat(pos_parts, ignore_index=True)
        neg_bal = pd.concat(neg_parts, ignore_index=True)
        assert len(pos_solved) == len(neg_bal), f"Length mismatch in {domain} {rname}"

        bal_check = _check_balance(pos_solved, neg_bal)
        assert bal_check["peptide_counts_equal"] and bal_check["model_input_counts_equal"], (
            f"Balance check failed: {domain} {rname}"
        )

        cols = [*iw.LEVEL_COLUMNS, "cdr3_ab"]
        bal_bm = pd.concat([pos_solved[cols], neg_bal[cols]], ignore_index=True)

        # Build Standard 1:1 Random-TCR benchmark on the exact same `pos_solved` positive rows!
        eval_known = iw.with_own_positives(all_binders, pos_solved)
        eval_known = expand_blacklist_by_group(eval_known, [*all_frames_prepared, pos_solved], df)
        neg_std = iw.materialize_negatives(
            pos_solved,
            pool=pool,
            blacklist=eval_known,
            seed=seed + 500 + r_idx,
            beta_by_ab=beta_by_ab,
            cdr3_by_ab=cdr3_by_ab,
        )
        std_bm = pd.concat([pos_solved[cols], neg_std[cols]], ignore_index=True)
        std_bm, _ = deduplicate_evaluation(std_bm)

        eval_sets_pos[rname] = pos_solved
        cell_key = f"{domain}_{rname}"
        std_benchmarks[cell_key] = std_bm
        bal_benchmarks[cell_key] = bal_bm

        domain_report["regimes"][rname] = {
            "positives": len(pos_solved),
            "balanced_total_rows": len(bal_bm),
            "standard_total_rows": len(std_bm),
            "unique_peptides": int(pos_solved["pep"].nunique()),
            "unique_alleles": int(pos_solved["hla.allele"].nunique()),
            "balance_verified": True,
        }

    # Final held-out peptides for this domain:
    # - solved unseen_d1 peptides
    # - solved unseen_d2 peptides + ALL their d=1 neighbors in df (`nbr1[p]`)
    # - solved unseen_d3 peptides
    d1_solved_peps = set(eval_sets_pos["unseen_d1"]["pep"])
    d2_solved_peps = set(eval_sets_pos["unseen_d2"]["pep"])
    d3_solved_peps = set(eval_sets_pos["unseen_d3"]["pep"])
    d2_collateral = {q for p in d2_solved_peps for q in nbr1.get(p, set())}
    held_out_domain_peps = d1_solved_peps | d2_solved_peps | d2_collateral | d3_solved_peps

    # Verify exact distance invariants against remaining domain training peptides!
    test_pair_keys = set(potential_pair_keys(eval_sets_pos["test"]))
    rem_domain_df = df[~df["pep"].isin(held_out_domain_peps)]
    rem_domain_df = rem_domain_df[
        [k not in test_pair_keys for k in potential_pair_keys(rem_domain_df)]
    ]
    rem_train_peps = set(rem_domain_df["pep"])

    for p in d1_solved_peps:
        md = min(iw._edit_distance(p, q, 4) for q in rem_train_peps)
        assert md == 1, f"{domain} unseen_d1 peptide {p} has min_d={md} != 1"
    for p in d2_solved_peps:
        md = min(iw._edit_distance(p, q, 4) for q in rem_train_peps)
        assert md == 2, f"{domain} unseen_d2 peptide {p} has min_d={md} != 2"
    for p in d3_solved_peps:
        md = min(iw._edit_distance(p, q, 4) for q in rem_train_peps)
        assert md >= 3, f"{domain} unseen_d3 peptide {p} has min_d={md} < 3"

    domain_report["input_rows"] = len(df)
    domain_report["remaining_train_valid_rows"] = len(rem_domain_df)
    domain_report["held_out_unseen_peptides_plus_d2_collateral"] = len(held_out_domain_peps)
    domain_report["exact_distance_invariants_verified"] = True

    return eval_sets_pos, held_out_domain_peps, std_benchmarks, bal_benchmarks, domain_report


def peptides_within_d1_of(corpus_peps: set[str], target_peps: set[str]) -> set[str]:
    t_by_len: dict[int, list[str]] = defaultdict(list)
    for tp in target_peps:
        t_by_len[len(tp)].append(tp)
    hit: set[str] = set()
    for cp in corpus_peps:
        if cp in target_peps:
            hit.add(cp)
            continue
        cands = [tp for dl in (-1, 0, 1) for tp in t_by_len.get(len(cp) + dl, [])]
        for tp in cands:
            if iw._edit_distance(cp, tp, 1) <= 1:
                hit.add(cp)
                break
    return hit


def main() -> int:
    inputs = WorkspaceInputs()
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    ws_root = OUT_ROOT / "workspaces"
    bdir = OUT_ROOT / "benchmarks"
    ws_root.mkdir(parents=True, exist_ok=True)
    bdir.mkdir(parents=True, exist_ok=True)

    # 1. Load all 4 Pan-MHC domains from official TPH26 release
    domain_frames: dict[str, pd.DataFrame] = {}
    domain_load_reports: dict[str, Any] = {}
    for d in DOMAINS:
        domain_frames[d], domain_load_reports[d] = pw.load_domain(
            d,
            dataset_root=RELEASE_ROOT,
            table={},
            inputs=inputs,
            release_root=RELEASE_ROOT,
        )

    all_binders: dict[str, set[str]] = {}
    all_frames_prepared: list[pd.DataFrame] = []
    for d, frame in domain_frames.items():
        all_frames_prepared.append(_prepare_frame(frame, level="III", name=d))
        for pep, grp in frame.groupby("pep")["ab"]:
            all_binders.setdefault(str(pep), set()).update(map(str, grp))

    # 2. Build 4 regimes (unseen_d1, unseen_d2, unseen_d3, test) x 2 negative types (standard, balanced) for each domain
    eval_sets: dict[str, dict[str, pd.DataFrame]] = {}
    held_out_by_domain: dict[str, set[str]] = {}
    all_std_benchmarks: dict[str, pd.DataFrame] = {}
    all_bal_benchmarks: dict[str, pd.DataFrame] = {}
    shell_reports: dict[str, Any] = {}

    for d_idx, d in enumerate(DOMAINS):
        esets, hpeps, s_bms, b_bms, s_rep = build_domain_shells_and_benchmarks(
            d,
            domain_frames[d],
            all_binders,
            all_frames_prepared,
            seed=SPLIT_SEED + d_idx * 1000,
        )
        eval_sets[d] = esets
        held_out_by_domain[d] = hpeps
        all_std_benchmarks.update(s_bms)
        all_bal_benchmarks.update(b_bms)
        shell_reports[d] = s_rep

    # Also ensure cross-domain subtraction:
    # Any peptide in ANY domain matches `unseen_d1`, `unseen_d2` (or within d<=1 of `unseen_d2`), or `unseen_d3` of ANY domain is subtracted!
    all_d2_peps = {p for d in DOMAINS for p in eval_sets[d]["unseen_d2"]["pep"]}
    all_corpus_peps = {p for d in DOMAINS for p in domain_frames[d]["pep"]}
    global_d2_forbidden = peptides_within_d1_of(all_corpus_peps, all_d2_peps)
    global_held_out_peptides = {
        p for hset in held_out_by_domain.values() for p in hset
    } | global_d2_forbidden
    global_held_out_pairs = {
        key for d in DOMAINS for key in potential_pair_keys(eval_sets[d]["test"])
    }

    # Save all 16 standard and 16 balanced benchmarks to `OUT_ROOT / "benchmarks"`
    benchmark_hashes: dict[str, dict[str, str]] = {}
    for cell_key in sorted(all_std_benchmarks.keys()):
        sp = bdir / f"standard_{cell_key}.csv"
        bp = bdir / f"balanced_{cell_key}.csv"
        all_std_benchmarks[cell_key].to_csv(sp, index=False)
        all_bal_benchmarks[cell_key].to_csv(bp, index=False)
        benchmark_hashes[cell_key] = {
            "standard_sha256": sha256(sp),
            "balanced_sha256": sha256(bp),
            "standard_rows": len(all_std_benchmarks[cell_key]),
            "balanced_rows": len(all_bal_benchmarks[cell_key]),
        }

    # Collect global positive union across all 4 domains (retaining cdr3_ab for group projection)
    full_bl_df = pd.concat(
        [domain_frames[d][[*iw.LEVEL_COLUMNS, "cdr3_ab"]] for d in DOMAINS],
        ignore_index=True,
    ).drop_duplicates()

    # 3. Build all 11 combination workspaces
    workspace_summaries = []
    for comb in pw.training_combinations(DOMAINS):
        cname = pw.combination_name(comb, DOMAINS)
        ws_id = cname.replace("+", "__")
        out_dir = ws_root / ws_id
        level3 = out_dir / "level3"
        level3.mkdir(parents=True, exist_ok=True)

        parts = []
        for d in comb:
            frame = domain_frames[d]
            frame = frame[~frame["pep"].isin(global_held_out_peptides)]
            keep = [k not in global_held_out_pairs for k in potential_pair_keys(frame)]
            parts.append(frame[keep])
        corpus = pd.concat(parts, ignore_index=True)
        train, valid = iw.split_train_valid(corpus, SPLIT_SEED, grouping="pair_stratified")

        combined_pool = sorted(set(train["ab"]))
        width = max((len(v) for v in combined_pool), default=1)
        np.save(
            level3 / "tcr2candidates_pools.npy",
            np.asarray(combined_pool, dtype=f"<U{width}"),
            allow_pickle=False,
        )

        columns = [*iw.LEVEL_COLUMNS, "cdr3_ab"]
        train[columns].to_csv(level3 / "train_data_fold0.csv", index=False)
        valid[columns].to_csv(level3 / "valid_data_fold0.csv", index=False)
        train[columns].to_csv(level3 / "filtered_train_data_fold0.csv", index=False)
        valid[columns].to_csv(level3 / "filtered_valid_data_fold0.csv", index=False)

        known_bl = {str(p): set(map(str, g)) for p, g in full_bl_df.groupby("pep")["ab"]}
        expanded_bl = expand_blacklist_by_group(known_bl, [full_bl_df], train)
        (
            pd.DataFrame(
                [(p, ab) for p, vals in expanded_bl.items() for ab in sorted(vals)],
                columns=["pep", "ab"],
            )
            .sort_values(["pep", "ab"], kind="mergesort")
            .drop_duplicates()
            .to_csv(out_dir / "negative_blacklist_corpus.csv", index=False)
        )

        pooled_test = pd.concat([eval_sets[d]["test"] for d in comb], ignore_index=True)
        pooled_test[columns].to_csv(level3 / "test_data_fold0.csv", index=False)
        pooled_test[columns].to_csv(level3 / "unseen_data.csv", index=False)

        # Verify zero overlap between train, valid, and all held-out sets
        g_tr = set(potential_pair_keys(train))
        g_va = set(potential_pair_keys(valid))
        assert not (g_tr & g_va), f"Train/valid overlap in {ws_id}"
        assert not (set(train["pep"]) & global_held_out_peptides), f"Unseen peptide leak in {ws_id}"
        assert not (set(valid["pep"]) & global_held_out_peptides), (
            f"Unseen peptide leak in valid {ws_id}"
        )

        pep_max = pw.combination_peptide_max(comb, inputs)
        report = {
            "workspace_id": ws_id,
            "run_name": cname,
            "train_domains": list(comb),
            "train_rows": len(train),
            "valid_rows": len(valid),
            "test_rows": len(pooled_test),
            "rows_by_domain": {d: int((train["domain"] == d).sum()) for d in comb},
            "candidate_tcr_count": len(combined_pool),
            "held_out_peptides": len(global_held_out_peptides),
            "peptide_max": pep_max,
            "input_settings": inputs.to_dict(),
            "split_protocol": SPLIT_PROTOCOL,
            "input_contract": (
                f"peptide {pep_max} + MHC 34 + "
                f"CDR3a {inputs.cdr3_max_len} + CDR3b {inputs.cdr3_max_len} = "
                f"{pep_max + 34 + 2 * inputs.cdr3_max_len}"
            ),
        }
        (out_dir / "workspace_report.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        workspace_summaries.append(report)

    data_version = {
        "campaign": "pan-distance-balanced-20261124",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "seeds": list(SEEDS),
        "world_size": 4,
        "split_seed": SPLIT_SEED,
        "split_grouping": "pair_stratified",
        "domains": list(DOMAINS),
        "regimes": list(REGIMES),
        "domain_load_reports": domain_load_reports,
        "domain_shell_reports": shell_reports,
        "benchmark_hashes": benchmark_hashes,
        "workspaces": workspace_summaries,
    }
    (OUT_ROOT / "data_version.json").write_text(
        json.dumps(data_version, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "status": "built",
                "workspaces": len(workspace_summaries),
                "domain_shell_reports": shell_reports,
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
