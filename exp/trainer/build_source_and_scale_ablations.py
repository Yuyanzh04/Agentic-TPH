#!/usr/bin/env python3
"""Build 27 workspaces (81 three-seed cells) for TPH26 data-source and equal-sample ablations."""

from __future__ import annotations

import os

import csv
import gzip
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd

csv.field_size_limit(100_000_000)
CODE = Path(".")
sys.path.insert(0, str(CODE))

from exp.trainer.data import increment as source_data
from exp.trainer.data import increment_workspaces as iw
from core_engine.trainer.input_settings import WorkspaceInputs

RELEASE_L3 = Path(
    "./data/datasets/tph26/release/TPH_HiTPHplus_human_hla_i/TPH-HiTPHplus-level-III.csv.gz"
)
L4_INPUT_TPH26 = Path(
    os.environ.get(
        "AGENTIC_TPH_L4_CSV",
        "./runs/trainer/level4_temporal/inputs/tph26/TPH_HiTPHplus_human_hla_i/TPH-HiTPHplus-level-IV.csv.gz",
    )
)
SOURCE_CAMPAIGN = Path(os.environ.get("AGENTIC_TPH_SOURCE_CAMPAIGN", "./runs/trainer/full_retrain"))
SOURCES_DIR = SOURCE_CAMPAIGN / "inputs" / "sources-current"
OUT_ROOT = Path(os.environ.get("AGENTIC_TPH_OUT_ROOT", "./runs/trainer/source_and_scale_ablations"))

SEEDS = (1559874338, 590526454, 1675157519)
TARGETS = ("immrep23", "unseen26_hitph", "unseen26_clustered")


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1048576), b""):
            h.update(b)
    return h.hexdigest()


def is_engineered_row(row: dict) -> tuple[bool, bool]:
    rma_raw = row.get("row_method_annotations")
    bm = ""
    if rma_raw and rma_raw != "[]":
        try:
            rma = json.loads(rma_raw)
            if rma and isinstance(rma, list):
                bm = (rma[0].get("best_method") or "").lower()
        except Exception:
            pass
    refs = (
        str(row.get("original_study_reference_keys", ""))
        + " "
        + str(row.get("reference_keys", ""))
        + " "
        + str(row.get("source_labels", ""))
        + " "
        + str(row.get("source_kind", ""))
    ).lower()
    is_phage = ("phage" in bm) or ("40498839" in refs) or ("ads5589" in refs)
    is_mut_scan = (
        ("39151427" in refs)
        or ("40713946" in refs)
        or ("batman" in refs)
        or ("p-team" in refs)
        or ("10.1016/j.xgen.2024.100634" in refs)
    )
    return is_phage, is_mut_scan


def project_exact_level4_to_cdr3(
    df_l4_raw: pd.DataFrame,
    inputs: WorkspaceInputs,
) -> tuple[pd.DataFrame, dict]:
    """Filter and deduplicate at Level IV first, then project those exact rows to CDR3ab."""
    filt_l4, _audit_l4, _counts_l4 = iw.apply_capability_filter(
        df_l4_raw, inputs.capabilities("IV")
    )
    df_l4_dedup, d_rep_l4 = iw.deduplicate(filt_l4)
    l3_max = int(inputs.cdr3_max_len)
    projected_rows = []
    dropped_cdr3_missing = 0
    dropped_cdr3_width = 0
    for rec in df_l4_dedup.to_dict(orient="records"):
        cdr3_ab = str(rec.get("cdr3_ab") or "").strip()
        if "/" not in cdr3_ab:
            dropped_cdr3_missing += 1
            continue
        c3a, c3b = cdr3_ab.split("/", 1)
        c3a = c3a.strip()
        c3b = c3b.strip()
        if not c3a or not c3b:
            dropped_cdr3_missing += 1
            continue
        if len(c3a) > l3_max or len(c3b) > l3_max:
            dropped_cdr3_width += 1
            continue
        out_rec = dict(rec)
        out_rec["l4_full_ab"] = out_rec.get("ab", "")
        out_rec["ab"] = f"{c3a}/{c3b}"
        out_rec["cdr3_ab"] = f"{c3a}/{c3b}"
        out_rec["beta"] = c3b
        projected_rows.append(out_rec)
    df_proj = pd.DataFrame(projected_rows)
    return df_proj, {
        "input_rows": len(df_l4_raw),
        "retained_l4_rows": len(filt_l4),
        "l4_dedup_rows": len(df_l4_dedup),
        "projected_rows": len(df_proj),
        "dropped_cdr3_missing_rows": dropped_cdr3_missing,
        "dropped_cdr3_width_rows": dropped_cdr3_width,
        "dedup": d_rep_l4,
    }


def extract_ablation_corpora() -> dict[str, tuple[str, pd.DataFrame, dict]]:
    inputs = WorkspaceInputs()
    in_dir = OUT_ROOT / "inputs"
    in_dir.mkdir(parents=True, exist_ok=True)

    # 1. Stream-scan RELEASE_L3 to classify each row into natural, functional, multimer
    l3_keep_cols = [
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
    nat_l3_rows = []
    func_l3_rows = []
    mult_l3_rows = []
    stats_l3 = {"total": 0, "phage": 0, "mut_scan": 0, "natural": 0, "functional": 0, "multimer": 0}

    with gzip.open(RELEASE_L3, "rt", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            stats_l3["total"] += 1
            if row.get("mhc_status") != "SINGLE_ALLELE" or str(row.get("label")) != "1":
                continue
            is_phage, is_mut = is_engineered_row(row)
            if is_phage:
                stats_l3["phage"] += 1
                continue
            if is_mut:
                stats_l3["mut_scan"] += 1
                continue
            stats_l3["natural"] += 1
            slim = {k: row.get(k, "") for k in l3_keep_cols}
            slim["cdr3_ab"] = slim["ab"]
            nat_l3_rows.append(slim)

            rma_raw = row.get("row_method_annotations")
            cat = None
            if rma_raw and rma_raw != "[]":
                try:
                    rma = json.loads(rma_raw)
                    if rma and isinstance(rma, list):
                        cat = rma[0].get("best_method_category")
                except Exception:
                    pass
            ev_c = str(row.get("evidence_class", "")).lower()
            sfk = str(row.get("strict_functional_keep", "")).lower()
            if (
                cat == "functional_assay_method_not_outcome"
                or ev_c == "functional_positive"
                or sfk == "true"
            ):
                stats_l3["functional"] += 1
                func_l3_rows.append(slim)
            elif cat == "binding_or_staining_method" or ev_c == "binding_only":
                stats_l3["multimer"] += 1
                mult_l3_rows.append(slim)

    def normalize_l3_df(df_in: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
        filtered, audit, counts = iw.apply_capability_filter(df_in, inputs.capabilities("III"))
        frame, d_rep = iw.deduplicate(filtered)
        return frame, {
            "input_rows": len(df_in),
            "retained_rows": len(filtered),
            "dedup_rows": len(frame),
            "dedup": d_rep,
        }

    df_nat_l3, meta_nat_l3 = normalize_l3_df(pd.DataFrame(nat_l3_rows))
    df_func_l3, meta_func_l3 = normalize_l3_df(pd.DataFrame(func_l3_rows))
    df_mult_full_l3, meta_mult_full_l3 = normalize_l3_df(pd.DataFrame(mult_l3_rows))

    # Subsample multimer to exact size of functional (seed=42)
    rng = np.random.default_rng(42)
    n_func = len(df_func_l3)
    idx_mult = np.sort(rng.choice(len(df_mult_full_l3), size=n_func, replace=False))
    df_mult_matched_l3 = df_mult_full_l3.iloc[idx_mult].reset_index(drop=True)
    meta_mult_matched_l3 = {
        "sampled_from": len(df_mult_full_l3),
        "sampled_rows": len(df_mult_matched_l3),
        "sample_seed": 42,
    }

    # 2. Stream-scan L4_INPUT_TPH26 for tph26_natural (Level IV) and tph26_l4matched (Level III)
    l4_keep_cols = [
        "pep",
        "hla",
        "hla.allele",
        "ab",
        "cdr3_ab",
        "label",
        "beta",
        "hla.allele.raw",
        "mhc_identity_key",
        "mhc_status",
        "mhc_species",
        "mhc_class",
        "mhc_normalization_version",
    ]
    all_l4_rows = []
    nat_l4_rows = []
    stats_l4 = {"total": 0, "phage": 0, "mut_scan": 0, "natural": 0}
    with gzip.open(L4_INPUT_TPH26, "rt", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            stats_l4["total"] += 1
            if row.get("mhc_status") != "SINGLE_ALLELE" or str(row.get("label")) != "1":
                continue
            ident = json.loads(row.get("source_identity") or "[]")
            cdr3_ab = (
                f"{ident[2]}/{ident[3]}"
                if len(ident) >= 4 and ident[2] and ident[3]
                else str(row.get("cdr3_ab") or "").strip()
            )
            slim4 = {k: row.get(k, "") for k in l4_keep_cols if k in row}
            slim4["cdr3_ab"] = cdr3_ab
            all_l4_rows.append(slim4)

            is_phage, is_mut = is_engineered_row(row)
            if is_phage:
                stats_l4["phage"] += 1
                continue
            if is_mut:
                stats_l4["mut_scan"] += 1
                continue
            stats_l4["natural"] += 1
            nat_l4_rows.append(slim4)

    df_nat_l4_raw = pd.DataFrame(nat_l4_rows)
    filt4, audit4, counts4 = iw.apply_capability_filter(df_nat_l4_raw, inputs.capabilities("IV"))
    df_nat_l4, d_rep4 = iw.deduplicate(filt4)
    meta_nat_l4 = {
        "input_rows": len(df_nat_l4_raw),
        "retained_rows": len(filt4),
        "dedup_rows": len(df_nat_l4),
        "stats_l4": stats_l4,
    }

    df_l4matched_l3, meta_l4matched_l3 = project_exact_level4_to_cdr3(
        pd.DataFrame(all_l4_rows), inputs
    )

    # 3. Equal-sample-size (n = 15,756, matching Literature) source streams
    df_lit = pd.read_csv(
        SOURCES_DIR / "source_literature_level3.csv", dtype=str, keep_default_na=False
    )
    df_lit_clean, _ = normalize_l3_df(df_lit)
    n_lit = len(df_lit_clean)

    df_db_raw = pd.read_csv(
        SOURCES_DIR / "source_fixed_database_level3.csv", dtype=str, keep_default_na=False
    )
    df_db_clean, _ = normalize_l3_df(df_db_raw)
    idx_db = np.sort(np.random.default_rng(42).choice(len(df_db_clean), size=n_lit, replace=False))
    df_db_15k = df_db_clean.iloc[idx_db].reset_index(drop=True)

    df_ext_raw = pd.read_csv(
        SOURCES_DIR / "source_external_level3.csv", dtype=str, keep_default_na=False
    )
    df_ext_clean, _ = normalize_l3_df(df_ext_raw)
    idx_ext = np.sort(
        np.random.default_rng(42).choice(len(df_ext_clean), size=n_lit, replace=False)
    )
    df_ext_15k = df_ext_clean.iloc[idx_ext].reset_index(drop=True)

    df_t26_raw = pd.read_csv(
        SOURCES_DIR / "tph26-current-positive-levelIII.csv", dtype=str, keep_default_na=False
    )
    df_t26_clean, _ = normalize_l3_df(df_t26_raw)
    idx_t26 = np.sort(
        np.random.default_rng(42).choice(len(df_t26_clean), size=n_lit, replace=False)
    )
    df_t26_15k = df_t26_clean.iloc[idx_t26].reset_index(drop=True)

    corpora = {
        "tph26_natural_l3": ("III", df_nat_l3, {**meta_nat_l3, "stats_l3": stats_l3}),
        "tph26_natural_l4": ("IV", df_nat_l4, meta_nat_l4),
        "assay_functional": ("III", df_func_l3, meta_func_l3),
        "assay_multimer_matched": ("III", df_mult_matched_l3, meta_mult_matched_l3),
        "assay_multimer_full": ("III", df_mult_full_l3, meta_mult_full_l3),
        "tph26_l4matched": ("III", df_l4matched_l3, meta_l4matched_l3),
        "database_15k": (
            "III",
            df_db_15k,
            {"sampled_from": len(df_db_clean), "sampled_rows": len(df_db_15k), "sample_seed": 42},
        ),
        "external_15k": (
            "III",
            df_ext_15k,
            {"sampled_from": len(df_ext_clean), "sampled_rows": len(df_ext_15k), "sample_seed": 42},
        ),
        "tph26_15k": (
            "III",
            df_t26_15k,
            {"sampled_from": len(df_t26_clean), "sampled_rows": len(df_t26_15k), "sample_seed": 42},
        ),
    }
    return corpora


def build_all_workspaces():
    inputs = WorkspaceInputs()
    ws_root = OUT_ROOT / "workspaces"
    ws_root.mkdir(parents=True, exist_ok=True)

    # Copy target directories for levelIII and levelIV
    for lv in ("levelIII", "levelIV"):
        src_t = SOURCE_CAMPAIGN / "workspaces" / "targets" / lv
        dst_t = ws_root / "targets" / lv
        dst_t.mkdir(parents=True, exist_ok=True)
        for item in src_t.glob("*"):
            if item.is_file() and not (dst_t / item.name).exists():
                (dst_t / item.name).write_bytes(item.read_bytes())

    corpora = extract_ablation_corpora()
    workspace_summaries = []
    meta_summary = {}

    for cname, (level, frame, cmeta) in corpora.items():
        # Naming: tph26_natural_l3 -> corpus="tph26_natural", level="III"
        corpus_label = (
            "tph26_natural" if cname in ("tph26_natural_l3", "tph26_natural_l4") else cname
        )
        meta_summary[f"{corpus_label}-level{level}"] = cmeta
        targets_dir = SOURCE_CAMPAIGN / "workspaces" / "targets" / f"level{level}"
        bench_summary = json.loads((targets_dir / "benchmarks_report.json").read_text())["targets"]

        for target_name in TARGETS:
            target_path = targets_dir / f"{target_name}.csv"
            benchmark_path = targets_dir / f"benchmark_{target_name}.csv"
            target = pd.read_csv(target_path, dtype=str, keep_default_na=False)
            benchmark = source_data.load_benchmark(targets_dir, target_name)
            target_hash = sha(target_path)
            test_hash = sha(benchmark_path)
            out_dir = ws_root / f"{corpus_label}-level{level}-{target_name}"
            report = iw.build_workspace(
                corpus=frame,
                target=target,
                target_name=target_name,
                subtraction="peptide"
                if target_name in {"unseen26_hitph", "unseen26_clustered"}
                else "exact_pair",
                level=level,
                out_dir=out_dir,
                seed=SEEDS[0],
                benchmark=benchmark,
                benchmark_report=bench_summary[target_name],
                grouping="pair_stratified",
                split_seed=42,
                inputs=inputs,
            )
            report.update(
                {
                    "workspace": str(out_dir),
                    "corpus": corpus_label,
                    "level": level,
                    "target_input_sha256": target_hash,
                    "fixed_test_sha256": test_hash,
                    "training_seeds": list(SEEDS),
                    "corpus_meta": cmeta,
                }
            )
            (out_dir / "workspace_report.json").write_text(
                json.dumps(report, indent=2, ensure_ascii=False) + "\n"
            )
            workspace_summaries.append(
                {
                    "workspace_id": out_dir.name,
                    "corpus": corpus_label,
                    "level": level,
                    "target": target_name,
                    "corpus_rows": report["corpus_rows"],
                    "train_rows": report["train_rows"],
                    "valid_rows": report["valid_rows"],
                    "candidate_tcr_count": report["candidate_tcr_count"],
                    "negative_blacklist_pairs": report["negative_blacklist_pairs"],
                    "test_sha256": test_hash,
                }
            )
            print(
                f"Built {out_dir.name}: train={report['train_rows']}, valid={report['valid_rows']}",
                flush=True,
            )

    data_version = {
        "campaign": "source-and-scale-ablations",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "targets": list(TARGETS),
        "seeds": list(SEEDS),
        "world_size": 4,
        "scaffold_cap": 150,
        "split_seed": 42,
        "split_grouping": "pair_stratified",
        "corpora_meta": meta_summary,
        "workspaces": workspace_summaries,
    }
    (OUT_ROOT / "data_version.json").write_text(
        json.dumps(data_version, indent=2, ensure_ascii=False) + "\n"
    )
    print("ALL 27 WORKSPACES BUILT SUCCESSFULLY.")


if __name__ == "__main__":
    build_all_workspaces()
