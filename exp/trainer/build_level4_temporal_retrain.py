#!/usr/bin/env python3
"""Build Level IV inputs and 8 chronological workspaces for TPH25 and TPH26."""

from __future__ import annotations

import os

import copy
import csv
import gzip
import hashlib
import io
import json
import sys
import zipfile
from collections import Counter, defaultdict
from datetime import date, datetime, timezone
from pathlib import Path

csv.field_size_limit(100_000_000)
CODE = Path(".")
sys.path.insert(0, str(CODE))

from core_engine.adapters.mhc_identity import normalize_mhc_identity
from exp.trainer.data import increment as source_data
from exp.trainer.data import increment_workspaces as iw
from exp.trainer.data.increment import _normalized_source_pair
from core_engine.trainer.input_settings import WorkspaceInputs
from exp.trainer.tcr_reconstruction import TcrReconstructor

PREV_T25_ROOT = Path(os.environ.get("AGENTIC_TPH_TPH25_ROOT", "./runs/trainer/tph25_temporal"))
RELEASE_DIR = Path("./data/datasets/tph26/release")
COHORT_PATH = Path("./data/dataset/final/agentic_tph_cutoff_250630_records.jsonl.gz")
REF_PATH = Path(
    os.environ.get("AGENTIC_TPH_NUMBERED_REF", "./data/references/numbered_reference.json")
)
HITPH_L4_DIR = Path("./data/Hi-TpH/benchmarks_dataset/level4")
SOURCE_CAMPAIGN = Path(os.environ.get("AGENTIC_TPH_SOURCE_CAMPAIGN", "./runs/trainer/full_retrain"))
OUT_ROOT = Path(os.environ.get("AGENTIC_TPH_OUT_ROOT", "./runs/trainer/level4_temporal"))

SEEDS = (1559874338, 590526454, 1675157519)
TARGETS = ("immrep23", "immrep25", "unseen26_hitph", "unseen26_clustered")
CORPORA = ("tph25", "tph26")


def s(x) -> str:
    return str(x or "").strip()


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1048576), b""):
            h.update(b)
    return h.hexdigest()


def m2(x) -> str:
    x = s(x)
    if not x:
        return ""
    result = normalize_mhc_identity(x, species_hint="human", class_hint="I")
    return (
        result.two_field_identity
        or result.canonical_full
        or (result.raw_label or x).strip().upper()
    )


def key(p, m, a, b):
    z = (s(p).upper(), m2(m), s(a).upper(), s(b).upper())
    return z if all(z) else None


def genes(x, dot=True):
    z = tuple(
        s(x.get(k)).upper()
        for k in (
            ("v.alpha", "j.alpha", "v.beta", "j.beta")
            if dot
            else ("alpha_v", "alpha_j", "beta_v", "beta_j")
        )
    )
    return z if all(z) else None


def jc(x, d):
    try:
        return json.loads(x) if x else d
    except Exception:
        return d


def load_phage_templates(
    phage_path: Path,
) -> dict[tuple[str, str, str, str], dict[tuple[str, str], dict]]:
    templates = defaultdict(dict)
    with phage_path.open(encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            w = json.loads(line)
            if w.get("witness_eligible_for_temporal_join") is not True:
                continue
            try:
                dt = date.fromisoformat(s(w.get("available_date"))[:10])
            except ValueError:
                continue
            if dt > date(2025, 6, 30):
                continue
            k = key(w.get("peptide"), w.get("mhc"), w.get("cdr3_alpha"), w.get("cdr3_beta"))
            fa = s(w.get("alpha_full_aa")).upper()
            fb = s(w.get("beta_full_aa")).upper()
            if not k or not fa or not fb:
                continue
            if k[2] not in fa or k[3] not in fb:
                raise ValueError(f"phage full-AA/CDR3 mismatch at line {line_no}")
            pair = (fa, fb)
            if pair not in templates[k]:
                templates[k][pair] = {
                    "alpha": fa,
                    "beta": fb,
                    "witness": copy.deepcopy(w),
                    "line": line_no,
                }
    return templates


def identity_key(row):
    ident = jc(row.get("source_identity"), [])
    if not isinstance(ident, list) or len(ident) < 6:
        return None
    k = key(*ident[:4])
    if not k:
        return None
    return (*k, s(ident[4]).upper(), s(ident[5]).upper(), s(row.get("label")))


def build_inputs():
    ev = PREV_T25_ROOT / "inputs/source-evidence"
    zp = ev / "vdjdb-2025-02-21.zip"
    phage_path = ev / "phage-witness.jsonl"
    templates = load_phage_templates(phage_path)

    E = defaultdict(list)
    # 1. Load HiTPH published Level IV benchmark (2024 baseline)
    hitph_full_lookup = {}
    hitph_count = 0
    for p in sorted(HITPH_L4_DIR.glob("*.csv")):
        with p.open(encoding="utf-8-sig", newline="") as f:
            for ln, r in enumerate(csv.DictReader(f), 2):
                if s(r.get("label", "1")) != "1":
                    continue
                pep = s(r.get("pep")).upper()
                hla = s(r.get("hla.allele"))
                ab = s(r.get("ab")).upper()
                cdr3_ab = s(r.get("ab_cdr3")).upper()
                if not pep or not ab or "/" not in ab:
                    continue
                fa, fb = ab.split("/", 1)
                hitph_full_lookup[(pep, m2(hla), fa, fb)] = {
                    "source": "HiTPH-2024-published-benchmark",
                    "date": "2024-12-31",
                    "source_file": str(p),
                    "source_line": ln,
                    "full_aa": (fa, fb),
                }
                if "/" in cdr3_ab:
                    ca, cb = cdr3_ab.split("/", 1)
                    k = key(pep, hla, ca, cb)
                    if k:
                        E[k].append(
                            {
                                "source": "HiTPH-2024-published-benchmark",
                                "date": "2024-12-31",
                                "source_file": str(p),
                                "source_line": ln,
                                "vj": None,
                                "full_aa": (fa, fb),
                            }
                        )
                        hitph_count += 1

    # 2. Load VDJdb 2025-02-21 freeze
    with zipfile.ZipFile(zp) as z:
        mem = next(x for x in z.namelist() if x.endswith("/vdjdb_full.txt"))
        with z.open(mem) as b:
            rd = csv.DictReader(
                io.TextIOWrapper(b, encoding="utf-8-sig", newline=""), delimiter="\t"
            )
            for ln, x in enumerate(rd, 2):
                if (
                    s(x.get("species")).lower() != "homosapiens"
                    or s(x.get("mhc.class")).upper() != "MHCI"
                ):
                    continue
                if not s(x.get("cdr3.alpha")) or not s(x.get("cdr3.beta")):
                    continue
                k = key(
                    x.get("antigen.epitope"),
                    x.get("mhc.a"),
                    x.get("cdr3.alpha"),
                    x.get("cdr3.beta"),
                )
                g = genes(x)
                if k:
                    E[k].append(
                        {
                            "source": "VDJdb-official-freeze",
                            "date": "2025-02-21",
                            "vj": g,
                            "member": mem,
                            "line": ln,
                        }
                    )

    # 3. Load pre-cutoff records from agentic_tph_cutoff_250630_records.jsonl.gz
    PRE_CUTOFF_KINDS = {
        "iedb_cutoff_snapshot",
        "vdjdb_cutoff_snapshot",
        "mcpas_tcr_cutoff_snapshot",
        "10x genomics_cutoff_snapshot",
        "curator_literature_cutoff",
        "bigsheet_A",
        "mcpas",
    }
    with gzip.open(COHORT_PATH, "rt", encoding="utf-8") as f:
        for line in f:
            x = json.loads(line)
            sk = s(x.get("_source_kind"))
            if sk not in PRE_CUTOFF_KINDS:
                continue
            ds = s(x.get("repository_release") or x.get("publication_date") or "2025-06-30")[:10]
            try:
                d = date.fromisoformat(ds)
            except Exception:
                d = date(2025, 6, 30)
            if d > date(2025, 6, 30):
                continue
            k = key(
                x.get("peptide") or x.get("antigen.epitope"),
                x.get("hla_allele")
                or x.get("mhc_allele")
                or x.get("hla.allele")
                or x.get("hla.allele.raw"),
                x.get("alpha_cdr3") or x.get("alpha.cdr3"),
                x.get("beta_cdr3") or x.get("beta.cdr3"),
            )
            g = genes(x, False) or genes(x, True)
            fa = s(x.get("alpha_chain_seq") or x.get("alpha.vseq.reconstructed")).upper()
            fb = s(x.get("beta_chain_seq") or x.get("beta.vseq.reconstructed")).upper()
            if fa in ("NONE", "NULL", "NAN"):
                fa = ""
            if fb in ("NONE", "NULL", "NAN"):
                fb = ""
            if k:
                E[k].append(
                    {
                        "source": f"cutoff-cohort:{sk}",
                        "date": d.isoformat(),
                        "vj": g,
                        "full_aa": (fa, fb) if (fa or fb) else None,
                    }
                )

    # 4. Load source-evidence witness files
    for wp in sorted(ev.glob("*-witness.jsonl")):
        if wp.name == "drost2024-witness.jsonl":
            continue
        with wp.open(encoding="utf-8") as wf:
            for ln, line in enumerate(wf, 1):
                x = json.loads(line)
                rf = x.get("raw_fields") or {}
                e = x.get(
                    "witness_eligible_for_temporal_join",
                    rf.get("witness_eligible_for_temporal_join"),
                )
                if e is not None and str(e).lower() not in ("true", "1", "yes"):
                    continue
                ds = s(
                    x.get("available_date")
                    or x.get("source_data_publication_date")
                    or x.get("publication_date")
                    or x.get("source_publication_date")
                )
                try:
                    dd = date.fromisoformat(ds[:10])
                except Exception:
                    continue
                if dd > date(2025, 6, 30):
                    continue
                pv = x.get("peptide") or x.get("pep") or x.get("source_epitope")
                mv = x.get("mhc") or x.get("mhc_allele") or x.get("source_mhc_restriction")
                ac = x.get("cdr3_alpha") or x.get("alpha_cdr3")
                bc = x.get("cdr3_beta") or x.get("beta_cdr3")
                kk = key(pv, mv, ac, bc)
                if not kk:
                    continue

                def gene(*names):
                    g = next((s(x.get(q)) for q in names if s(x.get(q))), "")
                    return g.split()[0].upper() if g else ""

                gg = (
                    gene("alpha_v", "trav"),
                    gene("alpha_j", "traj"),
                    gene("beta_v", "trbv"),
                    gene("beta_j", "trbj"),
                )
                gg = gg if all(gg) else None
                fa = s(x.get("alpha_full_aa") or x.get("full_alpha_aa")).upper()
                fb = s(x.get("beta_full_aa") or x.get("full_beta_aa")).upper()
                if fa in ("NONE", "NULL", "NAN"):
                    fa = ""
                if fb in ("NONE", "NULL", "NAN"):
                    fb = ""
                E[kk].append(
                    {
                        "source": s(x.get("source_name") or x.get("source_study") or wp.stem),
                        "date": dd.isoformat(),
                        "source_file": str(wp),
                        "source_line": ln,
                        "vj": gg,
                        "full_aa": (fa, fb) if (fa or fb) else None,
                    }
                )

    eng = TcrReconstructor.from_reference(REF_PATH, max_length=127)
    cache = {}

    def recon(chain, g, cdr):
        ck = (chain, *g, cdr)
        if ck not in cache:
            v, j = (g[0], g[1]) if chain == "alpha" else (g[2], g[3])
            cache[ck] = eng.reconstruct_consensus(v, j, cdr, "human")
        return cache[ck]

    src_iv = RELEASE_DIR / "TPH_HiTPHplus_human_hla_i" / "TPH-HiTPHplus-level-IV.csv.gz"
    t25_non_phage_rows = []
    t26_non_phage_rows = []
    phage_matched_keys = set()
    t25_seen = set()
    t26_seen = set()
    stats = Counter()

    with gzip.open(src_iv, "rt", encoding="utf-8-sig", newline="") as f:
        rd = csv.DictReader(f)
        fields = rd.fieldnames
        for n, x in enumerate(rd, 1):
            if s(x.get("mhc_status")).upper() != "SINGLE_ALLELE" or s(x.get("label")) != "1":
                continue
            ident = jc(x.get("source_identity"), [])
            if not isinstance(ident, list) or len(ident) < 6:
                continue
            na, nb = _normalized_source_pair("IV", s(x.get("ab")), s(ident[2]), s(ident[3]))
            ident = [ident[0], ident[1], na, nb, *ident[4:]]
            k = key(*ident[:4])
            if not k:
                continue
            target = (s(ident[4]).upper(), s(ident[5]).upper())
            ik = identity_key(x)
            if ik is None:
                continue

            # If this key belongs to the published phage template screen, both tph25 and tph26
            # expand it uniformly from phage-witness.jsonl below.
            if k in templates:
                phage_matched_keys.add(k)
                continue

            # Always include non-phage row in tph26 (deduped by identity_key)
            if ik not in t26_seen:
                t26_seen.add(ik)
                t26_non_phage_rows.append(dict(x))

            # Check pre-cutoff support for tph25
            matched_source = None
            if (k[0], k[1], target[0], target[1]) in hitph_full_lookup:
                matched_source = "HiTPH-2024-published-benchmark"
            else:
                ws = E.get(k, [])
                for w in ws:
                    fa, fb = w.get("full_aa") or ("", "")
                    if (fa and target[0] not in fa) or (fb and target[1] not in fb):
                        continue
                    if fa and fb:
                        matched_source = w.get("source")
                        break
                    if not w.get("vj"):
                        continue
                    a = None if fa else recon("alpha", w["vj"], k[2])
                    b = None if fb else recon("beta", w["vj"], k[3])
                    aa = target[0] if fa else s(getattr(a, "sequence", None)).upper()
                    bb = target[1] if fb else s(getattr(b, "sequence", None)).upper()
                    if aa == target[0] and bb == target[1]:
                        matched_source = w.get("source")
                        break
            if matched_source:
                stats[f"t25_source:{matched_source}"] += 1
                if ik not in t25_seen:
                    t25_seen.add(ik)
                    t25_non_phage_rows.append(dict(x))
            else:
                stats["t25_excluded_postcutoff_or_unverified"] += 1

    # Now expand the 36,795 phage template rows identically into both tph25 and tph26
    phage_expanded_rows = []
    added_phage_keys = set()
    with gzip.open(src_iv, "rt", encoding="utf-8-sig", newline="") as f:
        rd = csv.DictReader(f)
        for n, row in enumerate(rd, 1):
            if s(row.get("mhc_status")).upper() != "SINGLE_ALLELE" or s(row.get("label")) != "1":
                continue
            ident = jc(row.get("source_identity"), [])
            k = key(*ident[:4])
            if k not in templates or k in added_phage_keys:
                continue
            added_phage_keys.add(k)
            for pair, t in templates[k].items():
                new_ident = list(ident)
                new_ident[4] = t["alpha"]
                new_ident[5] = t["beta"]
                new_row = dict(row)
                new_row["ab"] = t["alpha"] + "/" + t["beta"]
                new_row["beta"] = t["beta"]
                new_row["source_identity"] = json.dumps(
                    new_ident, ensure_ascii=False, separators=(",", ":")
                )
                phage_expanded_rows.append(new_row)

    out_files = {}
    for corpus_name, base_rows, seen_set in (
        ("tph25", t25_non_phage_rows, t25_seen),
        ("tph26", t26_non_phage_rows, t26_seen),
    ):
        prof_dir = OUT_ROOT / "inputs" / corpus_name / "TPH_HiTPHplus_human_hla_i"
        prof_dir.mkdir(parents=True, exist_ok=True)
        out_csv = prof_dir / "TPH-HiTPHplus-level-IV.csv.gz"
        total_written = 0
        phage_written = 0
        with gzip.open(out_csv, "wt", encoding="utf-8", newline="", compresslevel=1) as gz:
            wr = csv.DictWriter(gz, fieldnames=fields)
            wr.writeheader()
            for r in base_rows:
                wr.writerow(r)
                total_written += 1
            for r in phage_expanded_rows:
                ik = identity_key(r)
                if ik in seen_set:
                    continue
                seen_set.add(ik)
                wr.writerow(r)
                total_written += 1
                phage_written += 1
        out_files[corpus_name] = {
            "path": str(out_csv),
            "sha256": sha(out_csv),
            "bytes": out_csv.stat().st_size,
            "rows": total_written,
            "non_phage_rows": len(base_rows),
            "phage_template_rows": phage_written,
        }
    return out_files, dict(stats)


def prepare_workspaces(out_files: dict, build_stats: dict):
    inputs = WorkspaceInputs()
    targets_dir = SOURCE_CAMPAIGN / "workspaces" / "targets" / "levelIV"
    bench_summary = json.loads((targets_dir / "benchmarks_report.json").read_text())["targets"]

    ws_root = OUT_ROOT / "workspaces"
    ws_root.mkdir(parents=True, exist_ok=True)
    # Also copy targets/levelIV so local validation finds them directly
    local_targets_dir = ws_root / "targets" / "levelIV"
    local_targets_dir.mkdir(parents=True, exist_ok=True)
    for item in targets_dir.glob("*"):
        if item.is_file():
            target_copy = local_targets_dir / item.name
            if not target_copy.exists():
                target_copy.write_bytes(item.read_bytes())

    corpus_frames = {}
    capability_reports = {}
    dedup_reports = {}
    for corpus_name in CORPORA:
        prof_dir = Path(out_files[corpus_name]["path"]).parent
        raw = source_data.load_release_corpus(
            release_root=prof_dir.parent,
            profile=prof_dir.name,
            level="IV",
            inputs=inputs,
        )
        filtered, audit, counts = iw.apply_capability_filter(raw, inputs.capabilities("IV"))
        frame, d_rep = iw.deduplicate(filtered)
        corpus_frames[corpus_name] = frame
        capability_reports[corpus_name] = {
            "input_rows": len(raw),
            "retained_rows": len(filtered),
            "excluded_rows": len(audit),
            "reasons": counts,
        }
        dedup_reports[corpus_name] = d_rep

    workspace_summaries = []
    for corpus_name in CORPORA:
        for target_name in TARGETS:
            target_path = targets_dir / f"{target_name}.csv"
            benchmark_path = targets_dir / f"benchmark_{target_name}.csv"
            import pandas as pd

            target = pd.read_csv(target_path, dtype=str, keep_default_na=False)
            benchmark = source_data.load_benchmark(targets_dir, target_name)
            target_hash = sha(target_path)
            test_hash = sha(benchmark_path)
            out_dir = ws_root / f"{corpus_name}-levelIV-{target_name}"
            report = iw.build_workspace(
                corpus=corpus_frames[corpus_name],
                target=target,
                target_name=target_name,
                subtraction="peptide"
                if target_name in {"unseen26_hitph", "unseen26_clustered"}
                else "exact_pair",
                level="IV",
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
                    "corpus": corpus_name,
                    "cohort_input_file": out_files[corpus_name],
                    "target_input_sha256": target_hash,
                    "fixed_test_sha256": test_hash,
                    "training_seeds": list(SEEDS),
                }
            )
            (out_dir / "workspace_report.json").write_text(
                json.dumps(report, indent=2, ensure_ascii=False) + "\n"
            )
            workspace_summaries.append(
                {
                    "workspace_id": out_dir.name,
                    "corpus": corpus_name,
                    "level": "IV",
                    "target": target_name,
                    "corpus_rows": report["corpus_rows"],
                    "train_rows": report["train_rows"],
                    "valid_rows": report["valid_rows"],
                    "candidate_tcr_count": report["candidate_tcr_count"],
                    "negative_blacklist_pairs": report["negative_blacklist_pairs"],
                    "test_sha256": test_hash,
                }
            )

    data_version = {
        "campaign": "level4-retrain-tph25-tph26-20261110",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "corpora": list(CORPORA),
        "levels": ["IV"],
        "targets": list(TARGETS),
        "seeds": list(SEEDS),
        "world_size": 4,
        "scaffold_cap": 150,
        "blacklist_matching": "cdr3_group_expanded_train_valid_target",
        "input_files": out_files,
        "build_stats": build_stats,
        "capability_filter": capability_reports,
        "deduplication": dedup_reports,
        "source_campaign": str(SOURCE_CAMPAIGN),
        "target_campaign": str(SOURCE_CAMPAIGN),
        "split_seed": 42,
        "split_grouping": "pair_stratified",
        "workspaces": workspace_summaries,
    }
    (OUT_ROOT / "data_version.json").write_text(
        json.dumps(data_version, indent=2, ensure_ascii=False) + "\n"
    )
    print(json.dumps(data_version, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    files, st = build_inputs()
    prepare_workspaces(files, st)
