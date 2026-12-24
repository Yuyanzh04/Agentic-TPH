#!/usr/bin/env python3
"""Construct chronological June 2025 (TPH25) human HLA class I snapshot splits from TPH26."""

import csv
import gzip
import hashlib
import io
import json
import zipfile
import sys
import os
from pathlib import Path
from collections import defaultdict, Counter
from datetime import date

csv.field_size_limit(100_000_000)
CODE = Path(".")
sys.path.insert(0, str(CODE))
from core_engine.adapters.mhc_identity import normalize_mhc_identity

R = Path(os.environ.get("AGENTIC_TPH_TPH25_ROOT", "./runs/trainer/tph25_temporal"))
D = Path("./data/datasets/tph26/release")
C = Path("./data/dataset/final/agentic_tph_cutoff_250630_records.jsonl.gz")
REF = Path(os.environ.get("AGENTIC_TPH_NUMBERED_REF", "./data/references/numbered_reference.json"))
VS = "3e649e8ac4711fa251874b5a697076b65e4f51b02d1b2074bc6ec2b513876b96"
RS = "2d8472e846e96922dc81cac2cad39347165f9a45981c6456be23ec633c9c865b"


def sha(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1048576), b""):
            h.update(b)
    return h.hexdigest()


def s(x):
    return str(x or "").strip()


def m2(x):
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


def main():
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--run-root", type=Path, default=R)
    ap.add_argument("--apply-phage-template-corrections", action="store_true")
    args = ap.parse_args()
    run = args.run_root
    if args.apply_phage_template_corrections:
        return apply_phage_template_corrections(run)
    ev = run / "inputs/source-evidence"
    zp = ev / "vdjdb-2025-02-21.zip"
    meta = json.loads((ev / "vdjdb-2025-02-21-release.json").read_text())
    asset = next(x for x in meta["assets"] if x["name"] == zp.name)
    if sha(zp) != VS or sha(D / "release.json") != RS:
        raise ValueError("input release hash mismatch")
    if not all(
        str(x or "").startswith("2025-02-21")
        for x in (meta["published_at"], asset["created_at"], asset["updated_at"])
    ):
        raise ValueError("VDJdb date mismatch")
    E = defaultdict(list)
    st = Counter()
    with zipfile.ZipFile(zp) as z:
        if z.testzip():
            raise ValueError("zip failed test")
        mem = next(x for x in z.namelist() if x.endswith("/vdjdb_full.txt"))
        with z.open(mem) as b:
            rd = csv.DictReader(
                io.TextIOWrapper(b, encoding="utf-8-sig", newline=""), delimiter="\t"
            )
            for ln, x in enumerate(rd, 2):
                st["vdjdb_rows"] += 1
                if (
                    s(x.get("species")).lower() != "homosapiens"
                    or s(x.get("mhc.class")).upper() != "MHCI"
                    or not s(x.get("cdr3.alpha"))
                    or not s(x.get("cdr3.beta"))
                ):
                    continue
                st["vdjdb_human_mhci_paired"] += 1
                k = key(
                    x.get("antigen.epitope"),
                    x.get("mhc.a"),
                    x.get("cdr3.alpha"),
                    x.get("cdr3.beta"),
                )
                g = genes(x)
                if g:
                    st["vdjdb_paired_full_vj"] += 1
                if k:
                    E[k].append(
                        {
                            "source": "VDJdb-official-freeze",
                            "date": "2025-02-21",
                            "vj": g,
                            "member": mem,
                            "line": ln,
                            "reference_id": s(x.get("reference.id")),
                            "raw": {
                                q: x.get(q, "")
                                for q in (
                                    "antigen.epitope",
                                    "mhc.a",
                                    "species",
                                    "mhc.class",
                                    "cdr3.alpha",
                                    "v.alpha",
                                    "j.alpha",
                                    "cdr3.beta",
                                    "v.beta",
                                    "j.beta",
                                    "reference.id",
                                )
                            },
                        }
                    )
    refsha = sha(REF)
    sys.path.insert(0, ".")
    from exp.trainer.tcr_reconstruction import TcrReconstructor
    from exp.trainer.data.increment import _normalized_source_pair

    eng = TcrReconstructor.from_reference(REF, max_length=127)
    cache = {}

    def recon(chain, g, cdr):
        ck = (chain, *g, cdr)
        if ck not in cache:
            v, j = (g[0], g[1]) if chain == "alpha" else (g[2], g[3])
            cache[ck] = eng.reconstruct_consensus(v, j, cdr, "human")
        return cache[ck]

    iedb = Counter()
    cohortn = 0
    with gzip.open(C, "rt", encoding="utf-8") as f:
        for line in f:
            cohortn += 1
            x = json.loads(line)
            if s(x.get("_source_kind")) != "iedb_cutoff_snapshot":
                continue
            iedb["snapshot_rows"] += 1
            try:
                d = date.fromisoformat(s(x.get("repository_release"))[:10])
            except Exception:
                iedb["date_unresolved"] += 1
                continue
            if d > date(2025, 6, 30):
                iedb["postcutoff"] += 1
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
            g = genes(x, False)
            if k:
                E[k].append(
                    {
                        "source": "IEDB-native-cutoff-snapshot",
                        "date": d.isoformat(),
                        "vj": g,
                        "source_location": s(x.get("source_location")),
                        "record_hash": s(x.get("record_hash")),
                        "raw": {
                            q: x.get(q)
                            for q in (
                                "peptide",
                                "hla_allele",
                                "mhc_allele",
                                "hla.allele",
                                "alpha_cdr3",
                                "beta_cdr3",
                                "alpha_v",
                                "alpha_j",
                                "beta_v",
                                "beta_j",
                                "repository_release",
                                "source_location",
                            )
                        },
                    }
                )
                iedb["early_pair_key_records"] += 1
                if g:
                    iedb["early_full_vj_records"] += 1
    for ws in E.values():
        ws.sort(
            key=lambda w: (
                0
                if w.get("source_file")
                else (1 if w.get("source") == "IEDB-native-cutoff-snapshot" else 2)
            )
        )
    source_witness_files = []
    for wp in sorted((run / "inputs/source-evidence").glob("*-witness.jsonl")):
        if wp.name == "drost2024-witness.jsonl":
            continue
        records = eligible = 0
        file_sha = sha(wp)
        with wp.open(encoding="utf-8") as wf:
            for ln, line in enumerate(wf, 1):
                records += 1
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
                w = {
                    "source": s(x.get("source_name") or x.get("source_study") or wp.stem),
                    "date": dd.isoformat(),
                    "source_file": str(wp),
                    "source_file_sha256": file_sha,
                    "source_line": ln,
                    "source_id": s(
                        x.get("witness_id") or x.get("source_id") or x.get("source_tcr_id")
                    ),
                    "source_locator": str(
                        x.get("source_locator")
                        or x.get("source_tcr_sequence_cells")
                        or x.get("source_measurement_cell")
                    ),
                    "vj": gg,
                    "full_aa": (fa, fb) if fa or fb else None,
                    "raw_key_fields": {
                        "peptide": pv,
                        "mhc": mv,
                        "cdr3_alpha": ac,
                        "cdr3_beta": bc,
                        "publication_ref": x.get("publication_ref")
                        or x.get("source_article_doi")
                        or x.get("source_data_doi"),
                    },
                }
                E[kk].append(w)
                eligible += 1
        source_witness_files.append(
            {
                "path": str(wp),
                "sha256": file_sha,
                "records": records,
                "eligible_pre_cutoff_key_rows": eligible,
            }
        )
    outdir = run / "inputs/TPH_HiTPHplus_human_hla_i"
    outdir.mkdir(parents=True, exist_ok=True)
    sumry = {}
    files = {}
    ledger = []
    for lev in ("III", "IV"):
        src = D / "TPH_HiTPHplus_human_hla_i" / f"TPH-HiTPHplus-level-{lev}.csv.gz"
        rows = []
        cnt = Counter()
        with gzip.open(src, "rt", encoding="utf-8-sig", newline="") as f:
            rd = csv.DictReader(f)
            fields = rd.fieldnames
            for n, x in enumerate(rd, 1):
                cnt["raw_csv_rows"] += 1
                if s(x.get("mhc_status")).upper() != "SINGLE_ALLELE":
                    cnt["non_single_allele"] += 1
                    continue
                ident = jc(x.get("source_identity"), [])
                if not isinstance(ident, list) or len(ident) < (6 if lev == "IV" else 4):
                    cnt["incomplete_identity"] += 1
                    continue
                raw_ident = list(ident)
                na, nb = _normalized_source_pair(lev, s(x.get("ab")), s(ident[2]), s(ident[3]))
                ident = [ident[0], ident[1], na, nb, *ident[4:]]
                normalization = (
                    "exp.trainer.data.increment._normalized_source_pair"
                    if ident != raw_ident
                    else None
                )
                if normalization:
                    cnt["official_source_pair_compatibility_applied"] += 1
                k = key(*ident[:4])
                if not k:
                    cnt["bad_key"] += 1
                    continue
                model_ab = (
                    (s(ident[2]) + "/" + s(ident[3]))
                    if lev == "III"
                    else (s(ident[4]) + "/" + s(ident[5]))
                )
                model_mhc = (
                    x.get("hla.allele.raw") or x.get("hla.allele") or x.get("mhc_identity_key")
                )
                if (
                    s(x.get("pep")).upper() != s(ident[0]).upper()
                    or m2(model_mhc) != m2(ident[1])
                    or s(x.get("ab")).upper() != model_ab.upper()
                    or (
                        lev == "IV"
                        and (
                            s(ident[2]).upper() not in s(ident[4]).upper()
                            or s(ident[3]).upper() not in s(ident[5]).upper()
                        )
                    )
                ):
                    cnt["release_identity_column_mismatch"] += 1
                    continue
                rows.append((n, k, ident, s(x.get("label")), raw_ident, normalization))
                cnt["single_allele_rows"] += 1
                if s(x.get("label")) == "1":
                    cnt["label_1_rows"] += 1
        keep = set()
        why = Counter()
        chosen = {}
        for n, k, ident, label, raw_ident, normalization in rows:
            ws = E.get(k, [])
            if not ws:
                why["no_exact_early_pair"] += 1
                continue
            if lev == "III":
                keep.add(n)
                chosen[n] = (ws[0], None, None, "exact_pre_cutoff_pair")
                why["included_exact_pair"] += 1
                continue
            target = (s(ident[4]).upper(), s(ident[5]).upper())
            match = None
            unavailable = False
            sequence_mismatch = False
            for w in ws:
                fa, fb = w.get("full_aa") or ("", "")
                # Treat each supplied full AA as direct evidence. If a supplied chain conflicts,
                # this same source row's V/J cannot be used to reconstruct around that conflict.
                if (fa and target[0] not in fa) or (fb and target[1] not in fb):
                    sequence_mismatch = True
                    continue
                if fa and fb:
                    match = (w, None, None, "early_full_aa_exact")
                    break
                if not w.get("vj"):
                    unavailable = True
                    continue
                a = None if fa else recon("alpha", w["vj"], k[2])
                b = None if fb else recon("beta", w["vj"], k[3])
                aa = target[0] if fa else s(getattr(a, "sequence", None)).upper()
                bb = target[1] if fb else s(getattr(b, "sequence", None)).upper()
                if (not fa and not aa) or (not fb and not bb):
                    unavailable = True
                    continue
                if aa == target[0] and bb == target[1]:
                    mode = (
                        "early_full_aa_plus_vj_reconstruction_exact"
                        if fa or fb
                        else "early_vj_cdr3_reconstruction_exact"
                    )
                    match = (w, a, b, mode)
                    break
                sequence_mismatch = True
            if match:
                keep.add(n)
                chosen[n] = match
                why["included_exact_full_sequence"] += 1
            elif unavailable:
                why["early_pair_reconstruction_unavailable"] += 1
            elif sequence_mismatch:
                why["early_pair_sequence_mismatch"] += 1
            else:
                why["early_pair_reconstruction_unavailable"] += 1
        out = outdir / f"TPH-HiTPHplus-level-{lev}.csv.gz"
        tmp = out.with_name(out.name + ".tmp")
        nwrite = 0
        with (
            gzip.open(src, "rt", encoding="utf-8-sig", newline="") as f,
            gzip.open(tmp, "wt", encoding="utf-8", newline="", compresslevel=1) as g,
        ):
            rd = csv.DictReader(f)
            wr = csv.DictWriter(g, fieldnames=fields)
            wr.writeheader()
            for n, x in enumerate(rd, 1):
                if n in keep:
                    wr.writerow(x)
                    nwrite += 1
        if nwrite != len(keep):
            raise ValueError("output row count mismatch")
        selected = Counter(chosen[i][0].get("source", "unknown") for i in keep)
        files[out.name] = {"sha256": sha(tmp), "rows": nwrite}
        sumry[lev] = {
            "current_release_rows": dict(cnt),
            "included_rows": nwrite,
            "excluded_unknown_or_postcutoff": len(rows) - nwrite,
            "excluded_reasons": dict(why),
            "selected_witness_sources": dict(selected),
        }
        for n, k, ident, label, raw_ident, normalization in rows:
            if n not in keep:
                continue
            w, a, b, mode = chosen[n]
            entry = {
                "level": lev,
                "current_csv_row": n + 1,
                "source_identity": raw_ident,
                "source_identity_normalized_for_join": ident,
                "source_identity_normalization_rule": normalization,
                "corrected_current_label": label,
                "early_witness": w,
                "current_release_manifest_sha256": RS,
            }
            if lev == "IV":
                entry["sequence_witness_mode"] = mode
                if mode == "early_full_aa_exact":
                    entry["sequence_witness"] = {
                        "kind": "current_variable_aa_exact_substring_of_early_source_full_aa",
                        "source_file": w.get("source_file"),
                        "source_file_sha256": w.get("source_file_sha256"),
                        "source_line": w.get("source_line"),
                        "source_locator": w.get("source_locator"),
                        "alpha_exact": True,
                        "beta_exact": True,
                    }
                else:
                    entry["reconstruction"] = {
                        "path": str(REF),
                        "reference_sha256": refsha,
                        "alpha_method": getattr(a, "method", None)
                        if a is not None
                        else "verified_from_early_full_aa",
                        "beta_method": getattr(b, "method", None)
                        if b is not None
                        else "verified_from_early_full_aa",
                        "alpha_exact": True,
                        "beta_exact": True,
                    }
            ledger.append(entry)
    for lev in ("III", "IV"):
        final_csv = outdir / f"TPH-HiTPHplus-level-{lev}.csv.gz"
        tmp_csv = final_csv.with_name(final_csv.name + ".tmp")
        os.replace(tmp_csv, final_csv)
    lp = run / "inputs/tph25_cutoff_witness_ledger.jsonl"
    lp.parent.mkdir(parents=True, exist_ok=True)
    lp_tmp = lp.with_name(lp.name + ".tmp")
    with lp_tmp.open("w", encoding="utf-8") as f:
        for x in ledger:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    os.replace(lp_tmp, lp)
    manifest = {
        "verification_status": "verified",
        "cutoff_date_inclusive": "2025-06-30",
        "verification_scope": "all_included_rows_have_pre_cutoff_identity_witness",
        "method": "Core cutoff subset: preserve current corrected labels; require exact pre-cutoff peptide/MHC/paired-CDR3 support, and for IV require same-row source full-AA agreement or exact formal VJ/CDR3 reconstruction. Final manifest is written only after --apply-phage-template-corrections expands the published phage templates.",
        "current_release_manifest_sha256": RS,
        "snapshot": {
            "tag": meta["tag_name"],
            "published_at": meta["published_at"],
            "asset_created_at": asset["created_at"],
            "asset_updated_at": asset["updated_at"],
            "asset_sha256": VS,
            "member": mem,
            "stats": dict(st),
        },
        "early_native_iedb": {
            "source": "historical cutoff cohort _source_kind=iedb_cutoff_snapshot",
            "cutoff_rule": "repository_release<=2025-06-30",
            "stats": dict(iedb),
        },
        "source_witness_files": source_witness_files,
        "reconstruction_reference": {
            "path": str(REF),
            "sha256": refsha,
            "note": "Not bound by release manifest; retained IV rows pass exact AA equality.",
        },
        "files": files,
        "per_level": {
            x: {
                "included_rows": sumry[x]["included_rows"],
                "excluded_unknown_or_postcutoff": sumry[x]["excluded_unknown_or_postcutoff"],
                "excluded_reasons": sumry[x]["excluded_reasons"],
                "input_filter_counts": sumry[x]["current_release_rows"],
                "selected_witness_sources": sumry[x]["selected_witness_sources"],
            }
            for x in ("III", "IV")
        },
        "witness_ledger": {"path": str(lp), "sha256": sha(lp), "records": len(ledger)},
        "historical_cohort_records_scanned": cohortn,
    }
    mp = run / "inputs/tph25_cutoff_manifest.json"
    mp_tmp = mp.with_name(mp.name + ".tmp")
    mp_tmp.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    os.replace(mp_tmp, mp)
    print(
        json.dumps(
            {
                "manifest": str(mp),
                "ledger": str(lp),
                "ledger_records": len(ledger),
                "vdjdb": dict(st),
                "iedb": dict(iedb),
                "levels": sumry,
                "files": files,
                "reference_sha256": refsha,
            },
            indent=2,
            ensure_ascii=False,
        )
    )


def apply_phage_template_corrections(run):
    import copy

    run = Path(run)
    inp = run / "inputs"
    manifest_path = inp / "tph25_cutoff_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if (
        manifest.get("verification_status") != "verified"
        or manifest.get("cutoff_date_inclusive") != "2025-06-30"
    ):
        raise ValueError("base manifest is not the expected verified cutoff subset")
    profile = inp / "TPH_HiTPHplus_human_hla_i"
    iv_path = profile / "TPH-HiTPHplus-level-IV.csv.gz"
    source_iv = D / "TPH_HiTPHplus_human_hla_i" / "TPH-HiTPHplus-level-IV.csv.gz"
    phage_path = inp / "source-evidence" / "phage-witness.jsonl"
    phage_sha = sha(phage_path)
    registered = next(
        (
            x
            for x in manifest.get("source_witness_files", [])
            if Path(x["path"]).name == phage_path.name
        ),
        None,
    )
    if not registered or registered.get("sha256") != phage_sha:
        raise ValueError("phage witness changed since base inclusion scan")
    templates = defaultdict(dict)
    phage_records = 0
    with phage_path.open(encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            w = json.loads(line)
            phage_records += 1
            eligible = w.get("witness_eligible_for_temporal_join")
            if eligible is not True:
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
            entry = templates[k].get(pair)
            if entry is None:
                witness = copy.deepcopy(w)
                templates[k][pair] = {
                    "alpha": fa,
                    "beta": fb,
                    "witness": witness,
                    "line": line_no,
                    "duplicate_witness_records": 0,
                }
            else:
                entry["duplicate_witness_records"] += 1
    if phage_records != int(registered.get("records", -1)):
        raise ValueError("phage witness record count changed")
    source_rows_by_key = defaultdict(list)
    valid_current_rows = 0
    with gzip.open(source_iv, "rt", encoding="utf-8-sig", newline="") as f:
        rd = csv.DictReader(f)
        for n, row in enumerate(rd, 1):
            if s(row.get("mhc_status")).upper() != "SINGLE_ALLELE" or s(row.get("label")) != "1":
                continue
            ident = jc(row.get("source_identity"), [])
            if not isinstance(ident, list) or len(ident) < 6:
                raise ValueError(f"incomplete current IV identity at row {n + 1}")
            if (
                s(row.get("pep")).upper() != s(ident[0]).upper()
                or m2(row.get("hla.allele.raw") or row.get("hla.allele")) != m2(ident[1])
                or s(row.get("ab")).upper() != (s(ident[4]) + "/" + s(ident[5])).upper()
            ):
                raise ValueError(f"current IV identity mismatch at row {n + 1}")
            valid_current_rows += 1
            k = key(*ident[:4])
            if k in templates:
                source_rows_by_key[k].append(
                    {"line": n + 1, "old_pair": (s(ident[4]).upper(), s(ident[5]).upper())}
                )
    base_ledger_path = inp / "tph25_cutoff_witness_ledger.jsonl"
    base_ledgers = {}
    base_included_rows = set()
    with base_ledger_path.open(encoding="utf-8") as f:
        for line in f:
            x = json.loads(line)
            if x.get("level") == "IV":
                base_ledgers[int(x["current_csv_row"])] = x
                base_included_rows.add(int(x["current_csv_row"]))
    if len(base_ledgers) != int(manifest["per_level"]["IV"]["included_rows"]):
        raise ValueError("base IV ledger/output row count mismatch")
    source_row_ids = {r["line"] for rows in source_rows_by_key.values() for r in rows}
    represented = set(base_included_rows) | source_row_ids
    conflicts = []
    for k, rows in source_rows_by_key.items():
        pairs = set(templates[k])
        for r in rows:
            if r["old_pair"] not in pairs:
                conflicts.append(r["line"])
    current_conflict_ids = set(conflicts)
    repaired_conflicts = current_conflict_ids - base_included_rows
    independent_conflicts = current_conflict_ids & base_included_rows
    added_support_rows = source_row_ids - base_included_rows
    core_reasons = dict(manifest["per_level"]["IV"]["excluded_reasons"])
    core_mismatch = int(core_reasons.get("early_pair_sequence_mismatch", 0))
    if len(added_support_rows) > core_mismatch:
        raise ValueError(
            "phage source rows exceed core mismatch exclusion count; review row mapping"
        )
    out_rows = []
    out_ledgers = []
    identity_index = {}
    represented_by_output = {}
    duplicate_base_rows = 0
    phage_added = 0
    corrected_output = 0
    phage_template_identity_count = sum(
        len(v) for k, v in templates.items() if k in source_rows_by_key
    )

    def identity_key(row):
        ident = jc(row.get("source_identity"), [])
        if not isinstance(ident, list) or len(ident) < 6:
            return None
        k = key(*ident[:4])
        if not k:
            return None
        return (*k, s(ident[4]).upper(), s(ident[5]).upper(), s(row.get("label")))

    # Map base rows to provenance in the same source-row ordering by matching the identity tuple.
    ledger_by_identity = defaultdict(list)
    for line_no, entry in base_ledgers.items():
        ledger_by_identity[tuple(entry.get("source_identity") or [])].append((line_no, entry))
    # Re-read base output and emit only rows with a qualifying non-phage witness; base rows selected by phage are regenerated below.
    base_kept = []
    with gzip.open(iv_path, "rt", encoding="utf-8", newline="") as f:
        rd = csv.DictReader(f)
        used_ledger_lines = set()
        for row in rd:
            ident = jc(row.get("source_identity"), [])
            lk = tuple(ident or [])
            candidates = ledger_by_identity.get(lk, [])
            entry = None
            line_no = None
            for candidate_line, candidate_entry in candidates:
                if candidate_line not in used_ledger_lines:
                    line_no = candidate_line
                    entry = candidate_entry
                    used_ledger_lines.add(candidate_line)
                    break
            if entry is None:
                raise ValueError("cannot map base IV output row to witness ledger")
            srcfile = str((entry.get("early_witness") or {}).get("source_file") or "")
            if Path(srcfile).name == "phage-witness.jsonl":
                continue
            ik = identity_key(row)
            if ik is None:
                raise ValueError("invalid base IV dedup identity")
            if ik in identity_index:
                duplicate_base_rows += 1
                old = out_ledgers[identity_index[ik]]
                old.setdefault("additional_supported_original_csv_rows", []).append(line_no)
                old.setdefault("additional_early_witnesses", []).append(entry.get("early_witness"))
                represented_by_output.setdefault(ik, []).append(line_no)
                continue
            idx = len(out_rows)
            identity_index[ik] = idx
            out_rows.append((row, entry))
            out_ledgers.append(entry)
            represented_by_output[ik] = [line_no]
            base_kept.append(line_no)
    templates_added_by_key = set()
    source_row_represented_by_phage = set()
    sample_examples = []

    def source_witness_payload(t):
        w = t["witness"]
        return {
            "path": str(phage_path),
            "sha256": phage_sha,
            "line": t["line"],
            "witness_id": w.get("witness_id"),
            "available_date": w.get("available_date"),
            "source_name": w.get("source_name"),
            "source_locator": w.get("source_locator"),
            "publication_ref": w.get("publication_ref"),
            "cdr3_alpha": w.get("cdr3_alpha"),
            "cdr3_beta": w.get("cdr3_beta"),
            "raw_fields": w.get("raw_fields"),
            "alpha_full_aa": w.get("alpha_full_aa"),
            "beta_full_aa": w.get("beta_full_aa"),
            "duplicate_witness_records_for_same_template": t.get("duplicate_witness_records", 0),
        }

    with (
        gzip.open(source_iv, "rt", encoding="utf-8-sig", newline="") as f,
        gzip.open(
            iv_path.with_name(iv_path.name + ".corrected.tmp"),
            "wt",
            encoding="utf-8",
            newline="",
            compresslevel=1,
        ) as out_csv,
    ):
        rd = csv.DictReader(f)
        writer = csv.DictWriter(out_csv, fieldnames=rd.fieldnames)
        writer.writeheader()
        # Replay independent core rows first, retaining their original corrected-release values.
        for row, entry in out_rows:
            writer.writerow(row)
        for n, row in enumerate(rd, 1):
            if s(row.get("mhc_status")).upper() != "SINGLE_ALLELE" or s(row.get("label")) != "1":
                continue
            ident = jc(row.get("source_identity"), [])
            k = key(*ident[:4])
            if k not in templates:
                continue
            source_rows_recs = source_rows_by_key[k]
            source_row_represented_by_phage.update(r["line"] for r in source_rows_recs)
            if k in templates_added_by_key:
                continue
            templates_added_by_key.add(k)
            old_sequences = {r["old_pair"] for r in source_rows_recs}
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
                ik = identity_key(new_row)
                witness = source_witness_payload(t)
                if ik in identity_index:
                    existing = out_ledgers[identity_index[ik]]
                    existing.setdefault("additional_early_witnesses", []).append(witness)
                    existing.setdefault("represented_original_csv_rows", []).extend(
                        r["line"] for r in source_rows_recs
                    )
                    continue
                changed = pair not in old_sequences
                entry = {
                    "level": "IV",
                    "current_csv_row": source_rows_recs[0]["line"],
                    "original_csv_row": source_rows_recs[0]["line"],
                    "represented_original_csv_rows": [r["line"] for r in source_rows_recs],
                    "source_identity_original": ident,
                    "source_identity": new_ident,
                    "source_identity_normalized_for_join": new_ident,
                    "corrected_current_label": s(row.get("label")),
                    "old_fullAA": {"alpha": ident[4], "beta": ident[5]},
                    "new_fullAA": {"alpha": t["alpha"], "beta": t["beta"]},
                    "source_witness": witness,
                    "correction": "restore_published_phage_template_CDR2",
                    "sequence_changed_vs_all_original_rows_for_key": changed,
                    "current_release_manifest_sha256": RS,
                }
                identity_index[ik] = len(out_rows)
                out_rows.append((new_row, entry))
                out_ledgers.append(entry)
                represented_by_output[ik] = list(r["line"] for r in source_rows_recs)
                writer.writerow(new_row)
                phage_added += 1
                if changed:
                    corrected_output += 1
                if len(sample_examples) < 2 and changed:
                    raw = witness.get("raw_fields") or {}
                    acdr = s(raw.get("alpha_cdr2_table1"))
                    bcdr = s(raw.get("beta_cdr2_table1"))
                    ai = t["alpha"].find(acdr) if acdr else -1
                    bi = t["beta"].find(bcdr) if bcdr else -1
                    sample_examples.append(
                        {
                            "peptide": k[0],
                            "mhc_two_field": k[1],
                            "cdr3_alpha": k[2],
                            "cdr3_beta": k[3],
                            "source_witness_id": witness.get("witness_id"),
                            "source_locator": witness.get("source_locator"),
                            "alpha_source_cdr2": acdr,
                            "alpha_current_aligned_segment": s(ident[4])[ai : ai + len(acdr)]
                            if ai >= 0 and len(s(ident[4])) == len(t["alpha"])
                            else None,
                            "beta_source_cdr2": bcdr,
                            "beta_current_aligned_segment": s(ident[5])[bi : bi + len(bcdr)]
                            if bi >= 0 and len(s(ident[5])) == len(t["beta"])
                            else None,
                        }
                    )
    # Verify final profile rows, sequence identities, and paired CDR3 fields before exposing the final manifest.
    check_rows = 0
    with gzip.open(
        iv_path.with_name(iv_path.name + ".corrected.tmp"), "rt", encoding="utf-8", newline=""
    ) as f:
        for row in csv.DictReader(f):
            ident = jc(row.get("source_identity"), [])
            if (
                len(ident) < 6
                or s(row.get("ab")).upper() != (s(ident[4]) + "/" + s(ident[5])).upper()
                or s(row.get("beta")).upper() != s(ident[5]).upper()
                or s(ident[2]).upper() not in s(ident[4]).upper()
                or s(ident[3]).upper() not in s(ident[5]).upper()
            ):
                raise ValueError("corrected IV row failed source_identity/ab/beta/CDR3 validation")
            check_rows += 1
    if check_rows != len(out_rows):
        raise ValueError("corrected IV row count mismatch")
    ledger_tmp = base_ledger_path.with_name(base_ledger_path.name + ".corrected.tmp")
    with ledger_tmp.open("w", encoding="utf-8") as out:
        with base_ledger_path.open(encoding="utf-8") as src:
            for line in src:
                x = json.loads(line)
                if x.get("level") == "III":
                    out.write(json.dumps(x, ensure_ascii=False) + "\n")
        for x in out_ledgers:
            out.write(json.dumps(x, ensure_ascii=False) + "\n")
    phage_source_rows = len(source_row_ids)
    repaired = int(len(repaired_conflicts))
    independent = int(len(independent_conflicts))
    source_conflicts = int(len(current_conflict_ids))
    final_excluded = valid_current_rows - len(represented)
    if final_excluded < 0:
        raise ValueError("represented input row count exceeds single-allele source rows")
    final_reasons = {
        "no_exact_early_pair": int(core_reasons.get("no_exact_early_pair", 0)),
        "early_pair_reconstruction_unavailable": int(
            core_reasons.get("early_pair_reconstruction_unavailable", 0)
        ),
        "source_full_aa_disagrees": 0,
        "early_pair_sequence_mismatch": max(0, core_mismatch - repaired),
    }
    if sum(final_reasons.values()) != final_excluded:
        raise ValueError(
            f"final excluded-row reasons do not reconcile: reasons={sum(final_reasons.values())}, excluded={final_excluded}, repaired={repaired}, core_mismatch={core_mismatch}"
        )
    final_sources = Counter()
    for led in out_ledgers:
        if led.get("correction") == "restore_published_phage_template_CDR2":
            src = (led.get("source_witness") or {}).get("source_name")
        else:
            src = (led.get("early_witness") or {}).get("source")
        final_sources[s(src) or "unknown"] += 1
    iv_manifest = manifest["per_level"]["IV"]
    core_sources = iv_manifest.pop("selected_witness_sources", {})
    iv_manifest["core_selected_witness_sources"] = core_sources
    iv_manifest["final_witness_source_counts"] = dict(final_sources)
    iv_manifest["included_rows"] = len(out_rows)
    iv_manifest["excluded_unknown_or_postcutoff"] = final_excluded
    iv_manifest["excluded_reasons"] = final_reasons
    iv_manifest["source_rows_represented"] = len(represented)
    iv_manifest["corrected_output_rows"] = corrected_output
    iv_manifest["expanded_unique_templates"] = phage_template_identity_count
    manifest["per_level"]["IV"] = iv_manifest
    manifest["method"] = (
        "Preserve current corrected labels. Level III rows require exact pre-cutoff peptide/MHC/paired-CDR3 support. Level IV rows require an early same-row full-AA match or exact formal VJ/CDR3 reconstruction; for the published phage screen, exact positive peptide/MHC/paired-CDR3 keys are expanded into distinct Table 1/Data S2 full variable-domain templates, replacing ab, beta, and source_identity[4:6] while retaining current peptide, MHC, label, and CDR3. No fuzzy key matching is used."
    )
    manifest["phage_template_correction"] = {
        "source_file": str(phage_path),
        "source_file_sha256": phage_sha,
        "source_records": phage_records,
        "cutoff_date_inclusive": "2025-06-30",
        "matching_rule": "exact peptide + normalized two-field MHC identity + paired CDR3; only existing current-release label=1 IV rows; source Table1/S2 full variable-domain AA; no fuzzy sequence joins",
        "source_rows_matched": phage_source_rows,
        "source_full_aa_disagrees_original_rows": source_conflicts,
        "source_full_aa_disagrees_repaired_rows": repaired,
        "source_full_aa_disagrees_independently_supported_rows": independent,
        "source_full_aa_disagrees_still_excluded_rows": 0,
        "source_rows_represented": len(represented),
        "corrected_output_rows": corrected_output,
        "expanded_unique_templates": phage_template_identity_count,
        "phage_template_rows_added": phage_added,
        "phage_template_variants_already_present_as_independently_supported_rows": phage_template_identity_count
        - phage_added,
        "duplicate_base_full_identities_removed": duplicate_base_rows,
        "source_row_number_convention": "CSV physical line numbers including header; source data rows start at 2",
        "examples": sample_examples,
    }
    manifest["files"]["TPH-HiTPHplus-level-IV.csv.gz"] = {
        "sha256": sha(iv_path.with_name(iv_path.name + ".corrected.tmp")),
        "rows": len(out_rows),
    }
    manifest["witness_ledger"] = {
        "path": str(base_ledger_path),
        "sha256": sha(ledger_tmp),
        "records": (int(manifest["per_level"]["III"]["included_rows"]) + len(out_ledgers)),
    }
    new_mp = manifest_path.with_name(manifest_path.name + ".corrected.tmp")
    new_mp.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    # Preserve the verified core-only manifest under a distinct name; the canonical name will describe the corrected final CSVs.
    core_mp = manifest_path.with_name("tph25_cutoff_manifest.core-subset.json")
    if manifest_path.exists():
        os.replace(manifest_path, core_mp)
    os.replace(iv_path.with_name(iv_path.name + ".corrected.tmp"), iv_path)
    os.replace(ledger_tmp, base_ledger_path)
    os.replace(new_mp, manifest_path)
    print(
        json.dumps(
            {
                "final_rows_IV": len(out_rows),
                "source_rows_represented": len(represented),
                "excluded_original_rows": final_excluded,
                "corrected_output_rows": corrected_output,
                "expanded_unique_templates": phage_template_identity_count,
                "phage_rows_added": phage_added,
                "full_aa_conflicts_original": source_conflicts,
                "full_aa_conflicts_repaired": repaired,
                "independently_supported_conflicting_originals_retained": independent,
                "manifest": str(manifest_path),
                "ledger_records": manifest["witness_ledger"]["records"],
                "sha256": manifest["files"]["TPH-HiTPHplus-level-IV.csv.gz"]["sha256"],
                "examples": sample_examples,
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
