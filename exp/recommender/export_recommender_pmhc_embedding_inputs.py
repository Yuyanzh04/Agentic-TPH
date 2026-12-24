#!/usr/bin/env python3
"""Export sequence-resolved candidate pMHC tables with 34-residue MHC pseudosequences for Recommender embedding inference."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core_engine.adapters.mhc_taxonomy import classify_mhc_allele
from core_engine.trainer.mhc_pseudosequence import (
    PSEUDOSEQUENCE_LENGTH,
    resolve_allele_pseudosequence,
)


VALID_AA = set("ACDEFGHIKLMNPQRSTVWYX")


def normalize_hla(value: str) -> str:
    text = str(value or "").strip().upper()
    return (
        text.replace("HLA-", "")
        .replace("HLA_", "")
        .replace("*", "")
        .replace(":", "")
        .replace(" ", "")
    )


def is_non_human_mhc_label(value: str) -> bool:
    text = str(value or "").strip().upper()
    compact = re.sub(r"[^A-Z0-9]", "", text)
    return compact.startswith("H2")


def extract_hla_candidates(value: str) -> list[str]:
    text = str(value or "").strip().upper()
    matches = re.findall(r"(?:HLA[-_])?([A-Z][A-Z0-9]*\*[0-9]{2}(?::[0-9]{2}){0,3})", text)
    candidates: list[str] = []
    seen: set[str] = set()
    for match in matches:
        candidate = f"HLA-{match}"
        norm = normalize_hla(candidate)
        if norm and norm not in seen:
            seen.add(norm)
            candidates.append(candidate)
    if candidates:
        return candidates
    return [text] if text else []


def clean_sequence(value: str) -> tuple[str, int, int, int]:
    raw = re.sub(r"\s+", "", str(value or "").upper())
    cleaned: list[str] = []
    replaced = 0
    dropped = 0
    kept = 0
    for ch in raw:
        if ch in VALID_AA:
            cleaned.append(ch)
            kept += 1
        elif ch.isalpha():
            cleaned.append("X")
            replaced += 1
        else:
            dropped += 1
    return "".join(cleaned), replaced, dropped, kept


def safe_id(value: str) -> str:
    digest = hashlib.sha1(value.encode("utf-8")).hexdigest()[:12]
    text = re.sub(r"[^A-Za-z0-9_.-]+", "_", value.strip())[:80].strip("_")
    return f"{text}_{digest}" if text else digest


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"{path} has no CSV header")
        return list(reader)


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fieldnames})


def load_hla_entries(paths: list[Path]) -> list[dict[str, str]]:
    entries: list[dict[str, str]] = []
    seen_exact: set[tuple[str, str]] = set()
    for source_rank, path in enumerate(paths):
        if not path.exists():
            continue
        with path.open(encoding="utf-8") as handle:
            raw = json.load(handle)
        if not isinstance(raw, dict):
            raise ValueError(f"{path} must be a JSON object")
        for allele, payload in raw.items():
            if not isinstance(payload, dict):
                continue
            full_seq = str(payload.get("full sequence") or "").strip()
            clip_seq = str(payload.get("clip sequence") or "").strip()
            if not full_seq and not clip_seq:
                continue
            norm = normalize_hla(str(allele))
            key = (norm, str(path))
            if not norm or key in seen_exact:
                continue
            seen_exact.add(key)
            entries.append(
                {
                    "allele": str(allele),
                    "norm_hla": norm,
                    "full_sequence": full_seq,
                    "clip_sequence": clip_seq,
                    "source_path": str(path),
                    "source_rank": str(source_rank),
                    "source_allele": str(payload.get("source allele") or allele),
                }
            )
    if not entries:
        raise ValueError("No HLA sequences loaded")
    return entries


def choose_hla_sequence(norm_hla: str, entries: list[dict[str, str]]) -> dict[str, str]:
    exact = [entry for entry in entries if entry["norm_hla"] == norm_hla]
    if exact:
        exact.sort(key=lambda row: (int(row["source_rank"]), len(row["norm_hla"]), row["allele"]))
        return {**exact[0], "match_status": "exact"}

    prefix = [entry for entry in entries if entry["norm_hla"].startswith(norm_hla) and norm_hla]
    if prefix:
        prefix.sort(key=lambda row: (int(row["source_rank"]), len(row["norm_hla"]), row["allele"]))
        return {**prefix[0], "match_status": "prefix_fallback"}

    return {
        "allele": "",
        "norm_hla": norm_hla,
        "full_sequence": "",
        "clip_sequence": "",
        "source_path": "",
        "source_rank": "",
        "source_allele": "",
        "match_status": "missing",
    }


def resolve_hla_sequence(raw_hla: str, entries: list[dict[str, str]]) -> dict[str, str]:
    candidates = extract_hla_candidates(raw_hla)
    resolved: list[tuple[int, int, dict[str, str]]] = []
    for order, candidate in enumerate(candidates):
        candidate_norm = normalize_hla(candidate)
        match = choose_hla_sequence(candidate_norm, entries)
        status = match["match_status"]
        if status == "missing":
            continue
        status_rank = 0 if status == "exact" else 1
        resolved.append(
            (
                status_rank,
                order,
                {**match, "parsed_hla": candidate, "parsed_hla_norm": candidate_norm},
            )
        )
    if resolved:
        resolved.sort(
            key=lambda item: (item[0], item[1], len(item[2]["norm_hla"]), item[2]["allele"])
        )
        match = resolved[0][2]
        if len(candidates) > 1:
            match["match_status"] = f"multi_allele_{match['match_status']}"
        elif normalize_hla(raw_hla) != match.get("parsed_hla_norm", ""):
            match["match_status"] = f"parsed_label_{match['match_status']}"
        return match

    raw_norm = normalize_hla(raw_hla)
    return {
        "allele": "",
        "norm_hla": raw_norm,
        "full_sequence": "",
        "clip_sequence": "",
        "source_path": "",
        "source_rank": "",
        "source_allele": "",
        "match_status": "missing",
        "parsed_hla": candidates[0] if candidates else "",
        "parsed_hla_norm": normalize_hla(candidates[0]) if candidates else "",
    }


def wrap_fasta(sequence: str, width: int = 80) -> str:
    return "\n".join(sequence[index : index + width] for index in range(0, len(sequence), width))


def build_rows(
    items: list[dict[str, str]],
    hla_entries: list[dict[str, str]],
    *,
    delimiter: str = "G",
    include_non_human_mhc: bool = True,
    sequence_mode: str = "direct_concat",
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    seen_pmhc: set[str] = set()
    catalog_order = 0
    for index, item in enumerate(items, start=2):
        pmhc = str(item.get("pmhc") or item.get("pmhc_id") or item.get("target_id") or "").strip()
        if not pmhc:
            raise ValueError(f"pmhc_items row {index} missing pmhc")
        raw_hla = str(item.get("HLA") or item.get("mhc_allele") or "")
        tax = classify_mhc_allele(raw_hla) if raw_hla else None
        is_nonhuman = is_non_human_mhc_label(raw_hla) or (
            tax is not None and tax.species not in {"", "unknown", "human"}
        )
        if not include_non_human_mhc and is_nonhuman:
            continue
        if pmhc in seen_pmhc:
            raise ValueError(f"pmhc_items row {index} duplicate pmhc={pmhc}")
        seen_pmhc.add(pmhc)

        peptide, pep_replaced, pep_dropped, pep_kept = clean_sequence(
            item.get("peptide") or item.get("peptide_sequence") or ""
        )
        if not peptide:
            raise ValueError(f"pmhc_items row {index} pmhc={pmhc} has no usable peptide")
        norm_hla = normalize_hla(raw_hla)
        match = (
            resolve_hla_sequence(raw_hla, hla_entries)
            if hla_entries
            else {
                "allele": raw_hla,
                "norm_hla": norm_hla,
                "full_sequence": "",
                "clip_sequence": "",
                "source_path": "",
                "source_rank": "",
                "source_allele": "",
                "match_status": "missing",
                "parsed_hla": raw_hla,
                "parsed_hla_norm": norm_hla,
            }
        )
        hla_seq, hla_replaced, hla_dropped, hla_kept = clean_sequence(match["full_sequence"])
        hla_clip_seq, hla_clip_replaced, hla_clip_dropped, hla_clip_kept = clean_sequence(
            match.get("clip_sequence", "")
        )

        # Prefer authoritative 34-aa pan-MHC pseudosequence table; fall back to clip sequence if exact 34 aa.
        pseudo_res = resolve_allele_pseudosequence(raw_hla) if raw_hla else None
        if pseudo_res is not None and len(pseudo_res.sequence) == PSEUDOSEQUENCE_LENGTH:
            pseudo_sequence = pseudo_res.sequence.upper()
            pseudo_ref_key = pseudo_res.key
            pseudo_ref_method = pseudo_res.method
            pseudo_ref_sources = "builtin_pan_mhc_pseudosequences"
        elif len(hla_clip_seq) == PSEUDOSEQUENCE_LENGTH:
            pseudo_sequence = hla_clip_seq.upper()
            pseudo_ref_key = match.get("allele") or raw_hla
            pseudo_ref_method = match.get("match_status") or "hla_clip"
            pseudo_ref_sources = match.get("source_path") or ""
        else:
            pseudo_sequence = ""
            pseudo_ref_key = ""
            pseudo_ref_method = "unresolved"
            pseudo_ref_sources = ""

        has_valid_pseudo = len(pseudo_sequence) == PSEUDOSEQUENCE_LENGTH
        concat_seq = peptide + pseudo_sequence if has_valid_pseudo else peptide
        covered = has_valid_pseudo and len(concat_seq) <= 64
        coverage_status = "covered" if covered else "uncovered"

        if sequence_mode == "direct_concat":
            sequence = concat_seq
            output_sequence_mode = (
                "direct_concat_peptide_pseudo34"
                if has_valid_pseudo
                else "peptide_only_missing_pseudo34"
            )
        elif sequence_mode == "hitph_level3_peptide10_hla34":
            if hla_clip_seq:
                sequence = peptide[:10].ljust(10, "X") + hla_clip_seq[:34].ljust(34, "X")
                output_sequence_mode = "hitph_level3_peptide10_hla34"
            else:
                sequence = peptide[:10].ljust(10, "X")
                output_sequence_mode = "peptide10_only_missing_hla_clip_sequence"
        elif sequence_mode == "peptide_plus_hla_full_sequence":
            if hla_seq:
                sequence = peptide + delimiter + hla_seq
                output_sequence_mode = "peptide_plus_hla_full_sequence"
            else:
                sequence = peptide
                output_sequence_mode = "peptide_only_missing_hla_sequence"
        else:
            raise ValueError(f"unsupported sequence_mode={sequence_mode}")

        mhc_species = str(
            item.get("mhc_species") or (tax.species if tax and tax.species else "unknown")
        ).strip()
        mhc_class = str(
            item.get("mhc_class") or (tax.mhc_class if tax and tax.mhc_class else "unknown")
        ).strip()
        ood_flags = str(
            item.get("ood_flags")
            or (
                "" if covered else ("missing_pseudo34" if not has_valid_pseudo else "seq_len_gt_64")
            )
        )
        target_id = str(item.get("target_id") or pmhc).strip()

        if hla_seq:
            full_sequence_mode = "peptide_plus_hla_full_sequence"
        else:
            full_sequence_mode = "peptide_only_missing_hla_sequence"
        if hla_clip_seq:
            level3_sequence_mode = "hitph_level3_peptide10_hla34"
        else:
            level3_sequence_mode = "peptide10_only_missing_hla_clip_sequence"
        if hla_seq:
            full_model_sequence = peptide + delimiter + hla_seq
        else:
            full_model_sequence = peptide
        if hla_clip_seq:
            level3_sequence = peptide[:10].ljust(10, "X") + hla_clip_seq[:34].ljust(34, "X")
        else:
            level3_sequence = peptide[:10].ljust(10, "X")

        rows.append(
            {
                "coverage_status": coverage_status,
                "target_id": target_id,
                "catalog_order": catalog_order,
                "peptide_sequence": peptide,
                "pseudo_sequence": pseudo_sequence,
                "pmhc_id": pmhc,
                "mhc_allele": raw_hla,
                "mhc_species": mhc_species,
                "mhc_class": mhc_class,
                "ood_flags": ood_flags,
                "pseudo_reference_key": pseudo_ref_key,
                "pseudo_reference_method": pseudo_ref_method,
                "pseudo_reference_sources": pseudo_ref_sources,
                "pMHC_id": pmhc,
                "pmhc": pmhc,
                "safe_id": safe_id(pmhc),
                "HLA": raw_hla,
                "norm_HLA": norm_hla,
                "peptide": item.get("peptide") or item.get("peptide_sequence") or "",
                "clean_peptide": peptide,
                "category": item.get("category", ""),
                "virus_subtype": item.get("virus_subtype", ""),
                "protein": item.get("protein", ""),
                "disease": item.get("disease", ""),
                "lifecycle_type": item.get("lifecycle_type", ""),
                "author_group_count": item.get("author_group_count", ""),
                "paper_count": item.get("paper_count", ""),
                "first_seen_month": item.get("first_seen_month", ""),
                "max_evidence_level": item.get("max_evidence_level", ""),
                "sequence": sequence,
                "sequence_mode": output_sequence_mode,
                "sequence_length": len(sequence),
                "hitph_level3_sequence": level3_sequence,
                "hitph_level3_sequence_mode": level3_sequence_mode,
                "hitph_level3_sequence_length": len(level3_sequence),
                "peptide_plus_full_hla_sequence": full_model_sequence,
                "peptide_plus_full_hla_sequence_mode": full_sequence_mode,
                "peptide_plus_full_hla_sequence_length": len(full_model_sequence),
                "peptide_length": len(peptide),
                "hla_sequence_length": len(hla_seq),
                "hla_clip_sequence_length": len(hla_clip_seq),
                "hla_sequence_match_status": match["match_status"],
                "resolved_hla_allele": match["allele"],
                "resolved_hla_norm": match["norm_hla"],
                "parsed_hla": match.get("parsed_hla", ""),
                "parsed_hla_norm": match.get("parsed_hla_norm", ""),
                "resolved_hla_source_allele": match["source_allele"],
                "resolved_hla_source_path": match["source_path"],
                "peptide_replaced_chars": pep_replaced,
                "peptide_dropped_chars": pep_dropped,
                "peptide_kept_chars": pep_kept,
                "hla_replaced_chars": hla_replaced,
                "hla_dropped_chars": hla_dropped,
                "hla_kept_chars": hla_kept,
                "hla_clip_replaced_chars": hla_clip_replaced,
                "hla_clip_dropped_chars": hla_clip_dropped,
                "hla_clip_kept_chars": hla_clip_kept,
            }
        )
        catalog_order += 1
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def write_fasta(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            header = (
                f">{row['safe_id']} pMHC_id={row['pMHC_id']} HLA={row['HLA']} "
                f"match={row['hla_sequence_match_status']} mode={row['sequence_mode']}"
            )
            handle.write(header + "\n")
            handle.write(wrap_fasta(str(row["sequence"])) + "\n")


def write_readme(path: Path, summary: dict[str, Any]) -> None:
    lines = [
        "# pMHC embedding inference inputs",
        "",
        f"Generated at: {summary['generated_at']}",
        f"Input pMHC items: {summary['item_count']}",
        f"Sequence delimiter: {summary['sequence_delimiter']}",
        "",
        "## Files",
        "",
        "- `pmhc_embedding_metadata.csv`: full metadata and sequence audit.",
        "- `pmhc_embedding_sequences.jsonl`: one JSON object per pMHC with `pMHC_id` and `sequence`.",
        "- `pmhc_embedding_sequences.fasta`: same sequences in FASTA format for quick inspection.",
        "- `embedding_input_manifest.json`: machine-readable summary.",
        "",
        "## HLA sequence matching",
        "",
    ]
    for status, count in summary["hla_sequence_match_status_counts"].items():
        lines.append(f"- {status}: {count}")
    lines.extend(
        [
            "",
            "Prefix fallback means the item carried a broad HLA label and was resolved to the shortest matching allele sequence. Treat these as lower-precision inputs in audits.",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export pMHC sequence inputs for recommender embedding inference."
    )
    parser.add_argument(
        "--items",
        type=Path,
        default=Path("reports/recommender_new_main_20260703/data/pmhc_items.csv"),
        help="Input pmhc_items.csv from run_recommender_new_main.py.",
    )
    parser.add_argument(
        "--hla-json",
        type=Path,
        nargs="+",
        default=[
            Path("Hi-TpH/data/Hi-TpH-hla_allele2seq.json"),
            Path("Hi-TpH/data/hla_allele2seq.json"),
        ],
        help="HLA allele-to-sequence JSON files, in preference order.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("reports/recommender_new_main_20260703/embedding_inputs"),
        help="Output directory.",
    )
    parser.add_argument("--delimiter", default="G", help="Peptide/HLA sequence delimiter residue.")
    parser.add_argument(
        "--sequence-mode",
        choices=["direct_concat", "hitph_level3_peptide10_hla34", "peptide_plus_hla_full_sequence"],
        default="direct_concat",
        help="Sequence emitted in the primary `sequence` field (default: direct_concat matching infer_recommender_embeddings.py).",
    )
    parser.add_argument(
        "--include-non-human-mhc",
        action="store_true",
        default=True,
        help="Include non-human MHC labels (default: enabled for pan-MHC coverage).",
    )
    parser.add_argument(
        "--human-only",
        action="store_true",
        default=False,
        help="Restrict exported rows to human HLA alleles only.",
    )
    args = parser.parse_args()

    items = read_csv_rows(args.items)
    hla_entries = (
        load_hla_entries(args.hla_json)
        if all(p.is_file() for p in args.hla_json)
        else load_hla_entries([p for p in args.hla_json if p.is_file()])
    )
    include_nonhuman = not args.human_only
    rows = build_rows(
        items,
        hla_entries,
        delimiter=args.delimiter,
        include_non_human_mhc=include_nonhuman,
        sequence_mode=args.sequence_mode,
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    metadata_path = args.out_dir / "pmhc_embedding_metadata.csv"
    jsonl_path = args.out_dir / "pmhc_embedding_sequences.jsonl"
    fasta_path = args.out_dir / "pmhc_embedding_sequences.fasta"
    manifest_path = args.out_dir / "embedding_input_manifest.json"
    readme_path = args.out_dir / "README.md"

    fieldnames = [
        "coverage_status",
        "target_id",
        "catalog_order",
        "peptide_sequence",
        "pseudo_sequence",
        "pmhc_id",
        "mhc_allele",
        "mhc_species",
        "mhc_class",
        "ood_flags",
        "pseudo_reference_key",
        "pseudo_reference_method",
        "pseudo_reference_sources",
        "pMHC_id",
        "pmhc",
        "safe_id",
        "HLA",
        "norm_HLA",
        "peptide",
        "clean_peptide",
        "category",
        "virus_subtype",
        "protein",
        "disease",
        "lifecycle_type",
        "author_group_count",
        "paper_count",
        "first_seen_month",
        "max_evidence_level",
        "sequence",
        "sequence_mode",
        "sequence_length",
        "hitph_level3_sequence",
        "hitph_level3_sequence_mode",
        "hitph_level3_sequence_length",
        "peptide_plus_full_hla_sequence",
        "peptide_plus_full_hla_sequence_mode",
        "peptide_plus_full_hla_sequence_length",
        "peptide_length",
        "hla_sequence_length",
        "hla_clip_sequence_length",
        "hla_sequence_match_status",
        "resolved_hla_allele",
        "resolved_hla_norm",
        "parsed_hla",
        "parsed_hla_norm",
        "resolved_hla_source_allele",
        "resolved_hla_source_path",
        "peptide_replaced_chars",
        "peptide_dropped_chars",
        "peptide_kept_chars",
        "hla_replaced_chars",
        "hla_dropped_chars",
        "hla_kept_chars",
        "hla_clip_replaced_chars",
        "hla_clip_dropped_chars",
        "hla_clip_kept_chars",
    ]
    write_csv(metadata_path, rows, fieldnames)
    write_jsonl(jsonl_path, rows)
    write_fasta(fasta_path, rows)

    match_counts = Counter(str(row["hla_sequence_match_status"]) for row in rows)
    mode_counts = Counter(str(row["sequence_mode"]) for row in rows)
    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "items_path": str(args.items),
        "out_dir": str(args.out_dir),
        "item_count": len(rows),
        "input_item_count": len(items),
        "include_non_human_mhc": include_nonhuman,
        "sequence_delimiter": args.delimiter,
        "primary_sequence_mode": args.sequence_mode,
        "hla_json_paths": [str(path) for path in args.hla_json],
        "hla_sequence_match_status_counts": dict(sorted(match_counts.items())),
        "sequence_mode_counts": dict(sorted(mode_counts.items())),
        "files": {
            "metadata_csv": str(metadata_path),
            "jsonl": str(jsonl_path),
            "fasta": str(fasta_path),
            "readme": str(readme_path),
        },
    }
    manifest_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    write_readme(readme_path, summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
