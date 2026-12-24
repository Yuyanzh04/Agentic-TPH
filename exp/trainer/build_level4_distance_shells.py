#!/usr/bin/env python3
"""Build 6 Level IV workspaces (18 3-seed cells) for exact edit-distance shell evaluation (d=1 & d=2)
across Hi-TPH, TPH25 (cutoff <= 2025-06-30), and TPH26 release.

Aligned with distance-shells-20261120 (Level III):
- Takes the exact same disjoint unseen26_d1 and unseen26_d2 test peptide sets from distance-shells-20261120,
  retaining all peptides that have exact min_d == 1 (173 peptides) or exact min_d == 2 (175 peptides) to
  TPH26 Level IV training peptides after subtraction.
- Builds standard 1:1 random-swap fixed benchmarks and within-MHC 1:1 degree-balanced (b-matching) test sets
  via build_balanced_unseen_test.py (level='IV').
"""

from __future__ import annotations

import argparse
import os

import csv
import hashlib
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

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
from exp.trainer.build_level3_distance_shells import peptides_within_d1_of

HITPH_ROOT = Path(os.environ.get("AGENTIC_TPH_HITPH_ROOT", "./data/Hi-TpH"))
L4_INPUTS_ROOT = Path(
    os.environ.get("AGENTIC_TPH_L4_INPUTS", "./runs/trainer/level4_temporal/inputs")
)
DS20_ROOT = Path(
    os.environ.get("AGENTIC_TPH_L3_SHELLS_ROOT", "./runs/trainer/level3_distance_shells")
)
OUT_ROOT = Path(os.environ.get("AGENTIC_TPH_OUT_ROOT", "./runs/trainer/level4_distance_shells"))

SEEDS = (1559874338, 590526454, 1675157519)
SPLIT_SEED = 42
CORPORA_ORDER = ("hitph", "tph25", "tph26")
TARGETS_ORDER = ("unseen26_d1", "unseen26_d2")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_corpora(inputs: WorkspaceInputs) -> tuple[dict[str, pd.DataFrame], dict[str, Any]]:
    corpora: dict[str, pd.DataFrame] = {}
    provenance: dict[str, Any] = {}
    cap4 = inputs.capabilities("IV")

    # 1. Hi-TPH L4
    raw_hi = iw.load_hitph_corpus(HITPH_ROOT, "IV")
    f_hi, _, _ = iw.apply_capability_filter(raw_hi, cap4)
    corpora["hitph"], _ = iw.deduplicate(f_hi)
    provenance["hitph"] = {"source": str(HITPH_ROOT), "rows": len(corpora["hitph"])}

    # 2. Corrected TPH25 L4 (<= 2025-06-30)
    t25_gz = L4_INPUTS_ROOT / "tph25/TPH_HiTPHplus_human_hla_i/TPH-HiTPHplus-level-IV.csv.gz"
    raw_25 = source_data.load_release_corpus(
        release_root=t25_gz.parent.parent, profile=t25_gz.parent.name, level="IV", inputs=inputs
    )
    f_25, _, _ = iw.apply_capability_filter(raw_25, cap4)
    corpora["tph25"], _ = iw.deduplicate(f_25)
    provenance["tph25"] = {
        "source": str(t25_gz),
        "sha256": sha256(t25_gz),
        "rows": len(corpora["tph25"]),
    }

    # 3. Official TPH26 L4
    t26_gz = L4_INPUTS_ROOT / "tph26/TPH_HiTPHplus_human_hla_i/TPH-HiTPHplus-level-IV.csv.gz"
    raw_26 = source_data.load_release_corpus(
        release_root=t26_gz.parent.parent, profile=t26_gz.parent.name, level="IV", inputs=inputs
    )
    f_26, _, _ = iw.apply_capability_filter(raw_26, cap4)
    corpora["tph26"], _ = iw.deduplicate(f_26)
    provenance["tph26"] = {
        "source": str(t26_gz),
        "sha256": sha256(t26_gz),
        "rows": len(corpora["tph26"]),
    }

    return corpora, provenance


def main(argv: list[str] | None = None) -> int:
    global HITPH_ROOT, L4_INPUTS_ROOT, DS20_ROOT, OUT_ROOT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=OUT_ROOT, help="Output root directory.")
    parser.add_argument(
        "--inputs-root", type=Path, default=L4_INPUTS_ROOT, help="Level IV temporal inputs root."
    )
    parser.add_argument(
        "--hitph-root", type=Path, default=HITPH_ROOT, help="Hi-TpH reference data root."
    )
    parser.add_argument(
        "--l3-shells-root", type=Path, default=DS20_ROOT, help="Level III distance shells root."
    )
    args = parser.parse_args(argv)
    OUT_ROOT = args.root
    L4_INPUTS_ROOT = args.inputs_root
    HITPH_ROOT = args.hitph_root
    DS20_ROOT = args.l3_shells_root

    inputs = WorkspaceInputs()
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    ws_root = OUT_ROOT / "workspaces"
    tdir = ws_root / "targets" / "levelIV"
    tdir.mkdir(parents=True, exist_ok=True)

    corpora, provenance = load_corpora(inputs)
    df_26 = corpora["tph26"]
    l4_peps = set(df_26["pep"].astype(str))

    l3_d1_all = set(
        pd.read_csv(DS20_ROOT / "workspaces/targets/levelIII/unseen26_d1.csv")["pep"].astype(str)
    )
    l3_d2_all = set(
        pd.read_csv(DS20_ROOT / "workspaces/targets/levelIII/unseen26_d2.csv")["pep"].astype(str)
    )

    # Filter to peptides in L4 that have exact min_d == 1 (for d1) and exact min_d == 2 (for d2) in L4 TPH26
    cand_d1 = l3_d1_all & l4_peps
    rem_d1 = l4_peps - cand_d1
    d1_peps = {p for p in cand_d1 if min(iw._edit_distance(p, q, 3) for q in rem_d1) == 1}
    # Re-verify after filtering
    rem_d1_final = l4_peps - d1_peps
    assert all(min(iw._edit_distance(p, q, 3) for q in rem_d1_final) == 1 for p in d1_peps)

    cand_d2 = l3_d2_all & l4_peps
    rem_d2_init = l4_peps - peptides_within_d1_of(l4_peps, cand_d2)
    d2_peps = {p for p in cand_d2 if min(iw._edit_distance(p, q, 4) for q in rem_d2_init) == 2}
    rem_d2_final = l4_peps - peptides_within_d1_of(l4_peps, d2_peps)
    assert all(min(iw._edit_distance(p, q, 4) for q in rem_d2_final) == 2 for p in d2_peps)
    assert not (d1_peps & d2_peps)

    targets_pos = {
        "unseen26_d1": df_26[df_26["pep"].isin(d1_peps)].reset_index(drop=True),
        "unseen26_d2": df_26[df_26["pep"].isin(d2_peps)].reset_index(drop=True),
    }

    # Build unified known-binder blacklist across ALL 3 L4 corpora
    binders: dict[str, set[str]] = {}
    for cname in CORPORA_ORDER:
        frame = corpora[cname]
        binders = iw.expand_blacklist_by_group(binders, [frame], df_26)
        for pep, grp in frame[frame["label"].astype(int) == 1].groupby("pep")["ab"]:
            binders.setdefault(str(pep), set()).update(map(str, grp))

    pool_full = sorted(set(df_26["ab"].astype(str)))
    beta_by_ab_full = dict(zip(df_26["ab"].astype(str), df_26["beta"].astype(str)))

    benchmarks: dict[str, pd.DataFrame] = {}
    bench_reports: dict[str, dict[str, Any]] = {}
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

    shell_report = {
        "seed": SPLIT_SEED,
        "disjoint_check_overlap": len(d1_peps & d2_peps),
        "unseen26_d1": {
            "test_peptides": len(d1_peps),
            "test_positive_rows": len(targets_pos["unseen26_d1"]),
            "exact_min_d_verified": 1,
        },
        "unseen26_d2": {
            "test_peptides": len(d2_peps),
            "test_positive_rows": len(targets_pos["unseen26_d2"]),
            "exact_min_d_verified": 2,
        },
    }
    (tdir / "targets_report.json").write_text(
        json.dumps(shell_report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (tdir / "benchmarks_report.json").write_text(
        json.dumps(bench_reports, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    # Build within-MHC 1:1 degree-balanced test sets using build_balanced_unseen_test.py (level='IV')
    corpus_csv_dir = OUT_ROOT / "inputs_for_balanced_screening"
    corpus_csv_dir.mkdir(parents=True, exist_ok=True)
    corpus_paths = []
    for cname in CORPORA_ORDER:
        cp = corpus_csv_dir / f"{cname}_levelIV.csv"
        corpora[cname].to_csv(cp, index=False)
        corpus_paths.append(cp)

    bal_root = OUT_ROOT / "balanced_eval"
    bal_summaries = {}
    for tname in TARGETS_ORDER:
        bfile = tdir / f"benchmark_{tname}.csv"
        b_out = bal_root / f"full_{tname}"
        bsum = build_balanced_test(
            campaign=bfile,
            corpus=corpus_paths,
            output_root=b_out,
            target=tname,
            expected_positive_count=int((benchmarks[tname]["label"].astype(int) == 1).sum()),
            level="IV",
            seed=SPLIT_SEED,
        )
        bal_summaries[f"full_{tname}"] = {
            "positive_rows_frozen": bsum.get("positive_rows_frozen"),
            "feasible_positive_rows": bsum.get("feasible_positive_rows"),
            "balanced_negative_rows": bsum.get("balanced_negative_rows"),
            "feasible_hla_groups": bsum.get("feasible_hla_groups"),
            "failed_hla_groups": bsum.get("failed_hla_groups"),
        }

    # Build all 6 Level IV workspaces
    bl_cols = [
        c
        for c in ["pep", "hla", "hla.allele", "ab", "label", "beta", "cdr3_ab"]
        if c in df_26.columns
    ]
    all_pos_union = pd.concat(
        [corpora[k][bl_cols] for k in CORPORA_ORDER], ignore_index=True
    ).drop_duplicates()

    workspace_summaries = []
    for cname in CORPORA_ORDER:
        cframe = corpora[cname]
        cpeps = set(cframe["pep"].astype(str))
        for tname in TARGETS_ORDER:
            out_dir = ws_root / f"{cname}-levelIV-{tname}"
            if tname == "unseen26_d1":
                sub_target = targets_pos[tname]
            else:
                excl_peps = peptides_within_d1_of(cpeps, d2_peps)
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
                level="IV",
                out_dir=out_dir,
                seed=SEEDS[0],
                benchmark=bench,
                benchmark_report=brep,
                grouping="pair_stratified",
                split_seed=SPLIT_SEED,
                inputs=inputs,
            )
            lvl_sub = out_dir / "level4"
            tr_df = pd.read_csv(lvl_sub / "train_data_fold0.csv", dtype=str, keep_default_na=False)

            full_bl_path = out_dir / "negative_blacklist_corpus.csv"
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

            g_tr = set(potential_pair_keys(tr_df))
            g_va = set(potential_pair_keys(va_df))
            g_te = set(potential_pair_keys(te_df))
            assert not (g_tr & g_va) and not (g_tr & g_te) and not (g_va & g_te), (
                f"Pair leak in {out_dir.name}"
            )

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
                        "level": "IV",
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
                    "level": "IV",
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
        "campaign": "level4-distance-shells-20261125",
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
