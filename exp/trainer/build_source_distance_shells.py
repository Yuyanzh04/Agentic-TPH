#!/usr/bin/env python3
"""Build 12 Level III workspaces (36 3-seed cells) for Source-Stream exact edit-distance shell evaluation (d=1 & d=2).

Protocol:
- 6 Source-Stream Corpora:
  1. Native-scale 3 sources:
     - `fixed_database` (106,005 rows)
     - `literature` (15,742 rows)
     - `external` (70,577 rows)
  2. Equal-sample 15k 3 sources (`seed=42`, matched 15,742-pair subsampling):
     - `database_15k` (15,742 rows)
     - `external_15k` (15,742 rows)
     - `tph26_15k` (15,742 rows)
- Uses the EXACT frozen `unseen26_d1` and `unseen26_d2` benchmarks and within-MHC 1:1 degree-balanced test sets
  from `AGENTIC_TPH_L3_SHELLS_ROOT` so all 6 source streams compare
  directly against `TPH26 (All sources)`, `TPH25`, and `Hi-TPH` on the identical test rows.
- Same subtraction protocol as `distance-shells-20261120`:
  - `unseen26_d1`: exact `d = 0` test peptides subtracted from each source corpus.
  - `unseen26_d2`: both exact `d = 0` test peptides AND all peptides within `d <= 1` of any `unseen26_d2` test peptide
    subtracted from each source corpus, guaranteeing `min_d(p, own_train_valid) >= 2` with zero `d <= 1` leakage.
"""

from __future__ import annotations

import os

from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import sys
from typing import Any

import pandas as pd

CODE = Path(".")
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))

from exp.trainer.data import increment_workspaces as iw
from exp.trainer.data.pair_identity import expand_blacklist_by_group, potential_pair_keys
from core_engine.trainer.input_settings import WorkspaceInputs

DS20_ROOT = Path(
    os.environ.get("AGENTIC_TPH_L3_SHELLS_ROOT", "./runs/trainer/level3_distance_shells")
)
OUT_ROOT = Path(os.environ.get("AGENTIC_TPH_OUT_ROOT", "./runs/trainer/source_distance_shells"))
CORPORA_DIR = OUT_ROOT / "corpora"

SEEDS = (1559874338, 590526454, 1675157519)
SPLIT_SEED = 42
CORPORA_ORDER = (
    "fixed_database",
    "literature",
    "external",
    "database_15k",
    "external_15k",
    "tph26_15k",
)
EXPECTED_ROWS = {
    "fixed_database": 106005,
    "literature": 15742,
    "external": 70577,
    "database_15k": 15742,
    "external_15k": 15742,
    "tph26_15k": 15742,
}
TARGETS_ORDER = ("unseen26_d1", "unseen26_d2")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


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
    tdir = ws_root / "targets" / "levelIII"
    tdir.mkdir(parents=True, exist_ok=True)

    # 1. Copy frozen targets, benchmarks, provenance_sets.json, and balanced_eval from distance-shells-20261120
    ds20_tdir = DS20_ROOT / "workspaces" / "targets" / "levelIII"
    for fn in (
        "unseen26_d1.csv",
        "unseen26_d2.csv",
        "benchmark_unseen26_d1.csv",
        "benchmark_unseen26_d2.csv",
        "pure_natural_unseen26_d1.csv",
        "pure_natural_unseen26_d2.csv",
        "benchmark_pure_natural_unseen26_d1.csv",
        "benchmark_pure_natural_unseen26_d2.csv",
        "targets_report.json",
        "benchmarks_report.json",
    ):
        src = ds20_tdir / fn
        if src.is_file():
            shutil.copy2(src, tdir / fn)

    shutil.copy2(DS20_ROOT / "provenance_sets.json", OUT_ROOT / "provenance_sets.json")
    bal_dst = OUT_ROOT / "balanced_eval"
    if bal_dst.exists():
        shutil.rmtree(bal_dst)
    shutil.copytree(DS20_ROOT / "balanced_eval", bal_dst)

    # Also copy full negative_blacklist_corpus.csv from distance-shells-20261120 (which covers all known positives in TPH26/TPH25/Hi-TPH)
    full_bl_src = (
        DS20_ROOT / "workspaces" / "tph26-levelIII-unseen26_d1" / "negative_blacklist_corpus.csv"
    )
    assert full_bl_src.is_file(), f"Missing {full_bl_src}"

    # 2. Load the 6 verified source corpora
    corpora: dict[str, pd.DataFrame] = {}
    provenance: dict[str, Any] = {}
    for cname in CORPORA_ORDER:
        cpath = CORPORA_DIR / f"{cname}_level3.csv"
        df = pd.read_csv(cpath, dtype=str, keep_default_na=False)
        assert len(df) == EXPECTED_ROWS[cname], f"{cname}: {len(df)} != {EXPECTED_ROWS[cname]}"
        corpora[cname] = df
        provenance[cname] = {
            "source": str(cpath),
            "rows": len(df),
            "sha256": sha256(cpath),
        }

    targets_pos = {
        tname: pd.read_csv(tdir / f"{tname}.csv", dtype=str, keep_default_na=False)
        for tname in TARGETS_ORDER
    }
    benchmarks = {
        tname: pd.read_csv(tdir / f"benchmark_{tname}.csv", dtype=str, keep_default_na=False)
        for tname in TARGETS_ORDER
    }
    bench_reports = json.loads((tdir / "benchmarks_report.json").read_text(encoding="utf-8"))
    d2_peps = set(targets_pos["unseen26_d2"]["pep"].astype(str))

    # 3. Build all 12 workspaces (6 source corpora x 2 shells)
    workspace_summaries = []
    for cname in CORPORA_ORDER:
        cframe = corpora[cname]
        cpeps = set(cframe["pep"].astype(str))
        for tname in TARGETS_ORDER:
            out_dir = ws_root / f"{cname}-levelIII-{tname}"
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

            base_bl_df = pd.read_csv(full_bl_src, dtype=str, keep_default_na=False)[["pep", "ab"]]
            all_src_pos = pd.concat(
                [*corpora.values(), *targets_pos.values()], ignore_index=True
            ).drop_duplicates()
            known_bl = {str(p): set(map(str, g)) for p, g in base_bl_df.groupby("pep")["ab"]}
            for p, g in all_src_pos.groupby("pep")["ab"]:
                known_bl.setdefault(str(p), set()).update(map(str, g))
            expanded_bl = expand_blacklist_by_group(
                known_bl,
                [base_bl_df.assign(cdr3_ab=base_bl_df["ab"]), all_src_pos],
                tr_df,
            )
            (
                pd.DataFrame(
                    [(p, ab) for p, vals in expanded_bl.items() for ab in sorted(vals)],
                    columns=["pep", "ab"],
                )
                .sort_values(["pep", "ab"], kind="mergesort")
                .drop_duplicates()
                .to_csv(out_dir / "negative_blacklist_corpus.csv", index=False)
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
            else:
                assert min(min_d_to_tv.values()) >= 2, (
                    f"d<=1 leak in {out_dir.name}: {Counter(min_d_to_tv.values())}"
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

    ds20_dv = json.loads((DS20_ROOT / "data_version.json").read_text(encoding="utf-8"))
    data_version = {
        "campaign": "source-distance-shells-20261124",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "seeds": list(SEEDS),
        "world_size": 4,
        "split_seed": SPLIT_SEED,
        "split_grouping": "pair_stratified",
        "reference_distance_shells_campaign": "distance-shells-20261120",
        "corpora_provenance": provenance,
        "shell_selection": ds20_dv.get("shell_selection"),
        "balanced_benchmarks": ds20_dv.get("balanced_benchmarks"),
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
                "summaries": workspace_summaries,
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
