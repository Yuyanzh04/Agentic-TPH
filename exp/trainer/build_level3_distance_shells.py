#!/usr/bin/env python3
"""Build 8 Level III workspaces (24 3-seed cells) for exact edit-distance shell evaluation (d=1 & d=2).

Protocol:
- Reference corpus for shell construction: official TPH26 release Human HLA-I Level III (136,822 deduplicated rows).
- Two disjoint unseen-peptide benchmarks (split_seed = 42):
  1. `unseen26_d1`: Exact minimum Levenshtein edit distance `min_d(p, TPH26_train) == 1`.
     - Exact test peptides (`d = 0`) are subtracted from all training corpora (`hitph`, `tph25`, `tph26`, `tph26_natural`).
     - Every held-out test peptide retains >= 1 neighbor at `d = 1` in `TPH26` training (and >= 1 natural `d = 1` neighbor if available).
  2. `unseen26_d2`: Exact minimum Levenshtein edit distance `min_d(p, TPH26_train) == 2`.
     - BOTH exact test peptides (`d = 0`) AND all peptides within `d <= 1` of any test peptide in `unseen26_d2` are subtracted from ALL training corpora (`hitph`, `tph25`, `tph26`, `tph26_natural`), guaranteeing `min_d(p, own_train_valid) >= 2` across all 4 models with zero `d <= 1` leakage, and exact `min_d(p, TPH26_train) == 2` for 100% of test peptides.
- Frequency-stratified sampling across bins `(1, 4), (5, 19), (20, 99), (100, 299)` (`target_rows = 1600` positives per shell) so no single mega-epitope (>300 rows) monopolizes an HLA group or blocks bipartite degree-balanced negative matching.
- Builds:
  (a) Standard 1:1 random-swap fixed benchmark (`benchmark_unseen26_d1.csv`, `benchmark_unseen26_d2.csv`), screened against ALL campaign corpora (`residual_false_negatives == 0`);
  (b) Same-HLA 1:1 degree-balanced (`b`-matching) test sets via `build_balanced_unseen_test.py` on both the full benchmark (`balanced_eval/full_<target>/`) and the pure-natural benchmark (`balanced_eval/pure_natural_<target>/`, 0% phage-display and 0% P-TEAM/BATCAVE synthetic rows).
"""

from __future__ import annotations

import os

import csv
import gzip
import hashlib
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

csv.field_size_limit(100_000_000)
CODE = Path(".")
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))

from exp.trainer.data import increment as source_data
from exp.trainer.data import increment_workspaces as iw
from exp.trainer.data.pair_identity import expand_blacklist_by_group, potential_pair_keys
from core_engine.trainer.input_settings import WorkspaceInputs
from exp.trainer.build_balanced_unseen_test import build_balanced_test
from exp.trainer.build_source_and_scale_ablations import is_engineered_row

HITPH_ROOT = Path("./data/Hi-TpH")
RELEASE_ROOT = Path("./data/datasets/tph26/release")
RELEASE_L3 = RELEASE_ROOT / "TPH_HiTPHplus_human_hla_i/TPH-HiTPHplus-level-III.csv.gz"
TPH25_L3_CAMPAIGN = Path(os.environ.get("AGENTIC_TPH_TPH25_ROOT", "./runs/trainer/tph25_temporal"))
OUT_ROOT = Path(os.environ.get("AGENTIC_TPH_OUT_ROOT", "./runs/trainer/level3_distance_shells"))

SEEDS = (1559874338, 590526454, 1675157519)
SPLIT_SEED = 42
SHELL_BINS = ((1, 4), (5, 19), (20, 99), (100, 299))
TARGET_POS_ROWS = 1600
CORPORA_ORDER = ("hitph", "tph25", "tph26", "tph26_natural")
TARGETS_ORDER = ("unseen26_d1", "unseen26_d2")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_corpora_and_provenance(
    inputs: WorkspaceInputs,
) -> tuple[dict[str, pd.DataFrame], dict[str, Any], dict[str, set[str]]]:
    corpora: dict[str, pd.DataFrame] = {}
    provenance: dict[str, Any] = {}

    # 1. Verify corrected TPH25 <= 2025-06-30 manifest
    t25_manifest_path = TPH25_L3_CAMPAIGN / "inputs" / "tph25_cutoff_manifest.json"
    t25_manifest = json.loads(t25_manifest_path.read_text(encoding="utf-8"))
    assert t25_manifest.get("verification_status") == "verified"
    assert t25_manifest.get("cutoff_date_inclusive") == "2025-06-30"

    # 2. Hi-TPH L3
    raw_hi = iw.load_hitph_corpus(HITPH_ROOT, "III")
    f_hi, _, _ = iw.apply_capability_filter(raw_hi, inputs.capabilities("III"))
    corpora["hitph"], _ = iw.deduplicate(f_hi)
    provenance["hitph"] = {"source": str(HITPH_ROOT), "rows": len(corpora["hitph"])}

    # 3. Corrected TPH25 L3
    t25_dir = TPH25_L3_CAMPAIGN / "inputs" / "TPH_HiTPHplus_human_hla_i"
    t25_gz = t25_dir / "TPH-HiTPHplus-level-III.csv.gz"
    raw_25 = source_data.load_release_corpus(
        release_root=t25_dir.parent, profile=t25_dir.name, level="III", inputs=inputs
    )
    f_25, _, _ = iw.apply_capability_filter(raw_25, inputs.capabilities("III"))
    corpora["tph25"], _ = iw.deduplicate(f_25)
    assert len(corpora["tph25"]) == 73181, f"Unexpected tph25 L3 rows: {len(corpora['tph25'])}"
    provenance["tph25"] = {
        "source": str(t25_gz),
        "sha256": sha256(t25_gz),
        "cutoff_manifest_sha256": sha256(t25_manifest_path),
        "rows": len(corpora["tph25"]),
    }

    # 4. Official TPH26 release L3 + TPH26 pure natural L3 + provenance sets
    raw_26 = source_data.load_release_corpus(
        release_root=RELEASE_ROOT, profile="TPH_HiTPHplus_human_hla_i", level="III", inputs=inputs
    )
    f_26, _, _ = iw.apply_capability_filter(raw_26, inputs.capabilities("III"))
    corpora["tph26"], _ = iw.deduplicate(f_26)
    assert len(corpora["tph26"]) == 136822, f"Unexpected tph26 L3 rows: {len(corpora['tph26'])}"

    keep_cols = [
        "pep",
        "hla",
        "hla.allele",
        "ab",
        "label",
        "beta",
        "hla.allele.raw",
        "mhc_identity_key",
        "mhc_status",
        "mhc_species",
        "mhc_class",
        "mhc_normalization_version",
    ]
    nat_rows = []
    phage_tcrs, mut_tcrs, nat_tcrs, mut_peps, nat_peps = set(), set(), set(), set(), set()
    with gzip.open(RELEASE_L3, "rt", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            if row.get("mhc_status") != "SINGLE_ALLELE" or str(row.get("label")) != "1":
                continue
            ip, im = is_engineered_row(row)
            ab = row["ab"].strip().upper()
            pep = row["pep"].strip().upper()
            if ip:
                phage_tcrs.add(ab)
                continue
            if im:
                mut_tcrs.add(ab)
                mut_peps.add(pep)
                continue
            nat_tcrs.add(ab)
            nat_peps.add(pep)
            slim = {k: row.get(k, "") for k in keep_cols}
            slim["cdr3_ab"] = slim["ab"]
            nat_rows.append(slim)

    df_nat_in = pd.DataFrame(nat_rows)
    f_nat, _, _ = iw.apply_capability_filter(df_nat_in, inputs.capabilities("III"))
    corpora["tph26_natural"], _ = iw.deduplicate(f_nat)
    provenance["tph26"] = {"source": str(RELEASE_L3), "rows": len(corpora["tph26"])}
    provenance["tph26_natural"] = {
        "source": str(RELEASE_L3),
        "filter": "exclude phage-display and synthetic mut-scan",
        "rows": len(corpora["tph26_natural"]),
    }

    prov_sets = {
        "phage_tcrs_only": phage_tcrs - nat_tcrs,
        "mut_tcrs_only": mut_tcrs - nat_tcrs,
        "nat_tcrs": nat_tcrs,
        "mut_peps_only": mut_peps - nat_peps,
        "nat_peps": nat_peps,
    }
    return corpora, provenance, prov_sets


def build_peptide_distance_graph(
    peptides: list[str],
) -> tuple[dict[str, set[str]], dict[str, set[str]]]:
    by_len: dict[int, list[str]] = defaultdict(list)
    for p in peptides:
        by_len[len(p)].append(p)
    nbr1: dict[str, set[str]] = defaultdict(set)
    nbr2: dict[str, set[str]] = defaultdict(set)
    for length, grp in by_len.items():
        cands = [q for dl in (0, 1, 2) for q in by_len.get(length + dl, [])]
        for a in grp:
            for b in cands:
                if len(b) == len(a) and b <= a:
                    continue
                d = iw._edit_distance(a, b, 2)
                if d == 1:
                    nbr1[a].add(b)
                    nbr1[b].add(a)
                elif d == 2:
                    nbr2[a].add(b)
                    nbr2[b].add(a)
    return nbr1, nbr2


def select_disjoint_shells(
    df_26: pd.DataFrame,
    nat_peps: set[str],
    seed: int = SPLIT_SEED,
    target_rows: int = TARGET_POS_ROWS,
) -> tuple[set[str], set[str], set[str], dict[str, Any]]:
    """Select disjoint `unseen26_d1` and `unseen26_d2` peptide sets from `df_26`.

    Selects `unseen26_d2` first (more constrained), then `unseen26_d1` from outside `unseen26_d2`
    so the two test peptide sets are strictly disjoint (`d1 & d2 == empty`).
    """
    counts = df_26.groupby("pep").size().to_dict()
    all_peps = sorted(counts.keys())
    nbr1, nbr2 = build_peptide_distance_graph(all_peps)
    per_bin = target_rows // len(SHELL_BINS)

    # --- 1. Select unseen26_d2 (exact min_d == 2 after removing d<=1 neighborhood) ---
    rng2 = np.random.RandomState(seed + 202)
    d2_selected: set[str] = set()
    d2_forbidden: set[str] = set()
    d2_bins_report = []
    for lo, hi in SHELL_BINS:
        cands = sorted(p for p in all_peps if lo <= counts[p] <= hi and len(nbr2[p]) > 0)
        rng2.shuffle(cands)
        taken, rows = 0, 0
        for p in cands:
            if rows >= per_bin:
                break
            if p in d2_forbidden:
                continue
            collat_new = nbr1[p] - d2_forbidden
            collat_rows = sum(counts[x] for x in collat_new)
            if collat_rows > max(80, int(1.5 * counts[p])):
                continue
            cand_forb = d2_forbidden | {p} | nbr1[p]
            if len(nbr2[p] - cand_forb) == 0:
                continue
            if (
                p in nat_peps
                and (nbr2[p] & nat_peps)
                and len((nbr2[p] & nat_peps) - cand_forb) == 0
            ):
                continue
            bad = False
            for q in d2_selected:
                if len(nbr2[q] - cand_forb) == 0:
                    bad = True
                    break
                if (
                    q in nat_peps
                    and (nbr2[q] & nat_peps)
                    and len((nbr2[q] & nat_peps) - cand_forb) == 0
                ):
                    bad = True
                    break
            if bad:
                continue
            d2_selected.add(p)
            d2_forbidden = cand_forb
            taken += 1
            rows += counts[p]
        d2_bins_report.append(
            {"bin": f"{lo}-{hi}", "peptides": taken, "rows": rows, "eligible": len(cands)}
        )

    # --- 2. Select unseen26_d1 (exact min_d == 1 after removing d=0, disjoint from d2_selected) ---
    rng1 = np.random.RandomState(seed + 101)
    d1_selected: set[str] = set()
    d1_bins_report = []
    for lo, hi in SHELL_BINS:
        cands = sorted(
            p
            for p in all_peps
            if lo <= counts[p] <= hi and len(nbr1[p]) > 0 and p not in d2_selected
        )
        rng1.shuffle(cands)
        taken, rows = 0, 0
        for p in cands:
            if rows >= per_bin:
                break
            cand_sel = d1_selected | {p}
            if len(nbr1[p] - cand_sel) == 0:
                continue
            if p in nat_peps and (nbr1[p] & nat_peps) and len((nbr1[p] & nat_peps) - cand_sel) == 0:
                continue
            bad = False
            for q in nbr1[p] & d1_selected:
                if len(nbr1[q] - cand_sel) == 0:
                    bad = True
                    break
                if (
                    q in nat_peps
                    and (nbr1[q] & nat_peps)
                    and len((nbr1[q] & nat_peps) - cand_sel) == 0
                ):
                    bad = True
                    break
            if bad:
                continue
            d1_selected.add(p)
            taken += 1
            rows += counts[p]
        d1_bins_report.append(
            {"bin": f"{lo}-{hi}", "peptides": taken, "rows": rows, "eligible": len(cands)}
        )

    assert not (d1_selected & d2_selected), "d1 and d2 test peptide sets must be disjoint"

    # Hard verification of exact distance shells against remaining TPH26 peptides
    rem_d1 = set(all_peps) - d1_selected
    rem_d2 = set(all_peps) - d2_forbidden
    for p in d1_selected:
        md = min(iw._edit_distance(p, q, 3) for q in rem_d1)
        assert md == 1, f"unseen26_d1 peptide {p} has min_d={md} != 1"
    for p in d2_selected:
        md = min(iw._edit_distance(p, q, 4) for q in rem_d2)
        assert md == 2, f"unseen26_d2 peptide {p} has min_d={md} != 2"

    shell_report = {
        "seed": seed,
        "bins": [f"{lo}-{hi}" for lo, hi in SHELL_BINS],
        "target_rows_per_shell": target_rows,
        "disjoint_check_overlap": len(d1_selected & d2_selected),
        "unseen26_d1": {
            "test_peptides": len(d1_selected),
            "test_positive_rows": int(sum(counts[p] for p in d1_selected)),
            "exact_min_d_verified": 1,
            "bins": d1_bins_report,
        },
        "unseen26_d2": {
            "test_peptides": len(d2_selected),
            "test_positive_rows": int(sum(counts[p] for p in d2_selected)),
            "collateral_d1_peptides_excluded_from_train": len(d2_forbidden - d2_selected),
            "collateral_d1_rows_excluded_from_tph26": int(
                sum(counts[p] for p in (d2_forbidden - d2_selected))
            ),
            "exact_min_d_verified": 2,
            "bins": d2_bins_report,
        },
    }
    return d1_selected, d2_selected, d2_forbidden, shell_report


def peptides_within_d1_of(corpus_peps: set[str], target_peps: set[str]) -> set[str]:
    """Return every peptide in `corpus_peps` with edit distance <= 1 to any peptide in `target_peps`."""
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
    tdir = ws_root / "targets" / "levelIII"
    tdir.mkdir(parents=True, exist_ok=True)

    corpora, provenance, prov_sets = load_corpora_and_provenance(inputs)
    df_26 = corpora["tph26"]
    df_nat = corpora["tph26_natural"]

    d1_peps, d2_peps, d2_forb_26, shell_report = select_disjoint_shells(
        df_26, prov_sets["nat_peps"]
    )

    targets_pos = {
        "unseen26_d1": df_26[df_26["pep"].isin(d1_peps)].reset_index(drop=True),
        "unseen26_d2": df_26[df_26["pep"].isin(d2_peps)].reset_index(drop=True),
    }

    # Build unified known-binder blacklist across ALL 4 corpora
    binders: dict[str, set[str]] = {}
    for cname in CORPORA_ORDER:
        frame = corpora[cname]
        binders = iw.expand_blacklist_by_group(binders, [frame], df_26)
        for pep, grp in frame[frame["label"].astype(int) == 1].groupby("pep")["ab"]:
            binders.setdefault(str(pep), set()).update(map(str, grp))

    pool_full = sorted(set(df_26["ab"].astype(str)))
    beta_by_ab_full = dict(zip(df_26["ab"].astype(str), df_26["beta"].astype(str)))

    benchmarks: dict[str, pd.DataFrame] = {}
    bench_reports: dict[str, dict] = {}
    for idx, tname in enumerate(TARGETS_ORDER):
        tframe = targets_pos[tname]
        tframe.to_csv(tdir / f"{tname}.csv", index=False)
        bm, brep = iw.build_fixed_benchmark(
            tframe,
            target_name=tname,
            pool=pool_full,
            known_binders=binders,
            seed=SPLIT_SEED + idx,
            target_has_native_labels=False,
            beta_by_ab=beta_by_ab_full,
            pool_frame=df_26,
            negatives_per_positive=1,
        )
        assert brep["evaluation_checks"]["residual_false_negatives"] == 0, brep
        bm.to_csv(tdir / f"benchmark_{tname}.csv", index=False)
        benchmarks[tname] = bm
        bench_reports[tname] = brep

        # Also save a pure-natural positive subset benchmark (with pure-natural negative TCRs) for clean natural evaluation
        nat_tframe = tframe[
            (~tframe["pep"].str.upper().isin(prov_sets["mut_peps_only"]))
            & (
                ~tframe["ab"]
                .str.upper()
                .isin(prov_sets["phage_tcrs_only"] | prov_sets["mut_tcrs_only"])
            )
        ].reset_index(drop=True)
        nat_tframe.to_csv(tdir / f"pure_natural_{tname}.csv", index=False)
        pool_nat = sorted(set(df_nat["ab"].astype(str)))
        beta_nat = dict(zip(df_nat["ab"].astype(str), df_nat["beta"].astype(str)))
        bm_nat, brep_nat = iw.build_fixed_benchmark(
            nat_tframe,
            target_name=f"pure_natural_{tname}",
            pool=pool_nat,
            known_binders=binders,
            seed=SPLIT_SEED + 10 + idx,
            target_has_native_labels=False,
            beta_by_ab=beta_nat,
            pool_frame=df_nat,
            negatives_per_positive=1,
        )
        assert brep_nat["evaluation_checks"]["residual_false_negatives"] == 0, brep_nat
        bm_nat.to_csv(tdir / f"benchmark_pure_natural_{tname}.csv", index=False)

    # Save provenance metadata JSON for automatic post-train stratified & balanced evaluation
    prov_json_path = OUT_ROOT / "provenance_sets.json"
    prov_json_path.write_text(
        json.dumps(
            {
                k: sorted(v)
                for k, v in prov_sets.items()
                if k in ("phage_tcrs_only", "mut_tcrs_only", "mut_peps_only")
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    (tdir / "targets_report.json").write_text(
        json.dumps(shell_report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (tdir / "benchmarks_report.json").write_text(
        json.dumps(bench_reports, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    # Build balanced test sets (both full and pure-natural) using build_balanced_unseen_test.py!
    corpus_csv_dir = OUT_ROOT / "inputs_for_balanced_screening"
    corpus_csv_dir.mkdir(parents=True, exist_ok=True)
    corpus_paths = []
    for cname in CORPORA_ORDER:
        cp = corpus_csv_dir / f"{cname}_levelIII.csv"
        corpora[cname].to_csv(cp, index=False)
        corpus_paths.append(cp)

    bal_root = OUT_ROOT / "balanced_eval"
    bal_summaries = {}
    for tname in TARGETS_ORDER:
        for prefix, bfile in [
            ("full", tdir / f"benchmark_{tname}.csv"),
            ("pure_natural", tdir / f"benchmark_pure_natural_{tname}.csv"),
        ]:
            b_out = bal_root / f"{prefix}_{tname}"
            bsum = build_balanced_test(
                campaign=bfile,
                corpus=corpus_paths,
                output_root=b_out,
                target="unseen26_clustered",  # label tag only when campaign is a direct file path
                level="III",
                seed=SPLIT_SEED,
            )
            bal_summaries[f"{prefix}_{tname}"] = {
                "positive_rows_total": bsum.get("positive_rows_total"),
                "feasible_positive_rows": bsum.get("feasible_positive_rows"),
                "feasible_groups": bsum.get("feasible_groups"),
                "total_groups": bsum.get("total_groups"),
            }

    # Build all 8 workspaces
    workspace_summaries = []
    for cname in CORPORA_ORDER:
        cframe = corpora[cname]
        cpeps = set(cframe["pep"].astype(str))
        for tname in TARGETS_ORDER:
            out_dir = ws_root / f"{cname}-levelIII-{tname}"
            if tname == "unseen26_d1":
                # Subtract exact d=0 test peptides
                sub_target = targets_pos[tname]
            else:
                # Subtract ALL peptides in corpus within edit distance <= 1 of any test peptide in d2_peps!
                excl_peps = peptides_within_d1_of(cpeps, d2_peps)
                # Construct synthetic subtraction target frame covering all excluded peptides in this corpus + d2 positives
                sub_target = (
                    pd.concat(
                        [targets_pos[tname], cframe[cframe["pep"].isin(excl_peps)]],
                        ignore_index=True,
                    )
                    .drop_duplicates(subset=["pep"])
                    .reset_index(drop=True)
                )

            bench = benchmarks[tname]
            brep = bench_reports[tname]
            target_hash = sha256(tdir / f"{tname}.csv")
            test_hash = sha256(tdir / f"benchmark_{tname}.csv")

            report = iw.build_workspace(
                corpus=cframe,
                target=sub_target,
                target_name=tname,
                subtraction="peptide",
                level="III",
                out_dir=out_dir,
                seed=SEEDS[0],
                benchmark=bench,
                benchmark_report=brep,
                grouping="pair_stratified",
                split_seed=SPLIT_SEED,
                inputs=inputs,
            )
            lvl_sub = out_dir / "level3"
            tr_df = pd.read_csv(lvl_sub / "train_data_fold0.csv", dtype=str, keep_default_na=False)

            # Screen all known positives and CDR3-group variants across all corpora and targets
            full_bl_path = out_dir / "negative_blacklist_corpus.csv"
            bl_cols = [
                c for c in [*iw.LEVEL_COLUMNS, "cdr3_ab"] if c in corpora[CORPORA_ORDER[0]].columns
            ]
            all_pos_union = pd.concat(
                [corpora[k][bl_cols] for k in CORPORA_ORDER], ignore_index=True
            ).drop_duplicates()
            known_bl = {str(p): set(map(str, g)) for p, g in all_pos_union.groupby("pep")["ab"]}
            expanded_bl = expand_blacklist_by_group(
                known_bl, [all_pos_union, *targets_pos.values()], tr_df
            )
            (
                pd.DataFrame(
                    [(p, ab) for p, vals in expanded_bl.items() for ab in sorted(vals)],
                    columns=["pep", "ab"],
                )
                .sort_values(["pep", "ab"], kind="mergesort")
                .drop_duplicates()
                .to_csv(full_bl_path, index=False)
            )
            va_df = pd.read_csv(lvl_sub / "valid_data_fold0.csv", dtype=str, keep_default_na=False)
            te_df = pd.read_csv(lvl_sub / "test_data_fold0.csv", dtype=str, keep_default_na=False)

            # Verify pair-group disjointness
            g_tr = set(potential_pair_keys(tr_df))
            g_va = set(potential_pair_keys(va_df))
            g_te = set(potential_pair_keys(te_df))
            assert not (g_tr & g_va) and not (g_tr & g_te) and not (g_va & g_te), (
                f"Pair leak in {out_dir.name}"
            )

            # Verify strict edit-distance invariants on train AND train|valid!
            tr_peps = set(tr_df["pep"])
            tv_peps = tr_peps | set(va_df["pep"])
            te_pos_peps = sorted(set(te_df[te_df["label"].astype(int) == 1]["pep"]))
            min_d_to_train = {
                p: min(iw._edit_distance(p, q, 5) for q in tr_peps) for p in te_pos_peps
            }
            min_d_to_tv = {p: min(iw._edit_distance(p, q, 5) for q in tv_peps) for p in te_pos_peps}

            if tname == "unseen26_d1":
                assert min(min_d_to_tv.values()) >= 1, f"d=0 leak in {out_dir.name}"
                if cname == "tph26":
                    assert set(min_d_to_train.values()) == {1}, (
                        f"tph26 d1 not exact 1: {Counter(min_d_to_train.values())}"
                    )
            else:
                assert min(min_d_to_tv.values()) >= 2, (
                    f"d<=1 leak in {out_dir.name}: {Counter(min_d_to_tv.values())}"
                )
                if cname == "tph26":
                    assert set(min_d_to_train.values()) == {2}, (
                        f"tph26 d2 not exact 2: {Counter(min_d_to_train.values())}"
                    )

            # Save exact own-corpus distance map for evaluation stratification
            (out_dir / "own_train_min_d.json").write_text(
                json.dumps(min_d_to_train, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )
            dist_hist = dict(sorted(Counter(min_d_to_train.values()).items()))

            report.update(
                {
                    "workspace": str(out_dir),
                    "corpus": cname,
                    "target": tname,
                    "target_input_sha256": target_hash,
                    "fixed_test_sha256": test_hash,
                    "training_seeds": list(SEEDS),
                    "test_peptides_min_d_to_own_train_hist": dist_hist,
                }
            )
            (out_dir / "workspace_report.json").write_text(
                json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
            )
            (out_dir / "ready.json").write_text(
                json.dumps(
                    {
                        "status": "ready",
                        "run_id": out_dir.name,
                        "workspace": str(out_dir),
                        "target": tname,
                        "level": "III",
                        "corpus": cname,
                        "train_rows": len(tr_df),
                        "valid_rows": len(va_df),
                        "test_rows": len(te_df),
                        "min_d_to_own_train_hist": dist_hist,
                    },
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
            workspace_summaries.append(
                {
                    "workspace_id": out_dir.name,
                    "corpus": cname,
                    "level": "III",
                    "target": tname,
                    "corpus_rows": len(cframe),
                    "rows_removed_from_corpus": report["rows_removed_from_corpus"],
                    "train_rows": len(tr_df),
                    "valid_rows": len(va_df),
                    "test_rows": len(te_df),
                    "min_d_to_own_train_hist": dist_hist,
                    "test_sha256": test_hash,
                }
            )

    data_version = {
        "campaign": "distance-shells-20261120",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "seeds": list(SEEDS),
        "world_size": 4,
        "split_seed": SPLIT_SEED,
        "split_grouping": "pair_stratified",
        "corpora_provenance": provenance,
        "shell_selection": shell_report,
        "balanced_benchmarks": bal_summaries,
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
                "balanced": bal_summaries,
                "summaries": workspace_summaries,
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
