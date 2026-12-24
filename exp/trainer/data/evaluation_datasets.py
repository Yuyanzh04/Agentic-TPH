"""External Level III evaluation datasets and Hi-TpH unseen holdout rules."""

from __future__ import annotations

import math
import random
from pathlib import Path
from typing import Any, Mapping

import pandas as pd


LEVEL3_COLUMNS = ["pep", "hla", "hla.allele", "ab", "label", "beta"]
IMMREP25_REQUIRED_COLUMNS = {
    "tcra_cdr3",
    "tcrb_cdr3",
    "peptide",
    "hla",
    "label",
}
IMMREP25_DOI = "10.6084/m9.figshare.30491582.v1"
IMMREP25_DOWNLOAD_URL = "https://ndownloader.figshare.com/files/59188478"
IMMREP25_SOURCE_MD5 = "460bd1750d81b457f4d6416567f1beaa"
IMMREP25_CDR3_MAX_LENGTH = 20


def normalize_sequence(value: Any) -> str | None:
    text = str(value or "").strip().upper()
    return text or None


def normalize_hla_allele(value: Any) -> str | None:
    text = str(value or "").strip().upper()
    if not text:
        return None
    return text if text.startswith("HLA-") else f"HLA-{text}"


def hla_short_map_from_level3(frame: pd.DataFrame) -> dict[str, str]:
    """Return one unambiguous 34-aa HLA pseudosequence per allele."""

    required = {"hla.allele", "hla"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"Level III frame is missing HLA mapping columns: {', '.join(missing)}")
    result: dict[str, str] = {}
    for allele_value, sequence_value in frame[["hla.allele", "hla"]].itertuples(
        index=False, name=None
    ):
        allele = normalize_hla_allele(allele_value)
        sequence = normalize_sequence(sequence_value)
        if not allele or not sequence:
            continue
        previous = result.get(allele)
        if previous is not None and previous != sequence:
            raise ValueError(f"Level III source has multiple HLA pseudosequences for {allele}")
        result[allele] = sequence
    return result


def load_immrep25_level3(
    path: Path,
    *,
    hla_short_by_allele: Mapping[str, str],
    peptide_max_length: int = 10,
    hla_max_length: int = 34,
    cdr3_max_length: int = IMMREP25_CDR3_MAX_LENGTH,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Convert the official labeled IMMREP25 TSV into Hi-TpH Level III columns.

    IMMREP25 labels are retained as published. In particular, label 0 is an
    experimental multiplex-MIRA negative and is never replaced by random
    mismatching during this fixed benchmark evaluation.
    """

    source = Path(path).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(f"IMMREP25 source TSV does not exist: {source}")
    raw = pd.read_csv(source, sep="\t", dtype=str, keep_default_na=False)
    missing = sorted(IMMREP25_REQUIRED_COLUMNS - set(raw.columns))
    if missing:
        raise ValueError(f"IMMREP25 TSV is missing required columns: {', '.join(missing)}")

    records: list[dict[str, Any]] = []
    exclusions: list[dict[str, Any]] = []
    reason_counts = {
        "peptide_max_len": 0,
        "hla_mapping_missing": 0,
        "hla_max_len": 0,
        "alpha_cdr3_max_len": 0,
        "beta_cdr3_max_len": 0,
    }
    input_label_counts = {"0": 0, "1": 0}
    normalized_hla = {
        normalize_hla_allele(key): normalize_sequence(value)
        for key, value in hla_short_by_allele.items()
        if normalize_hla_allele(key) and normalize_sequence(value)
    }

    for source_row_number, row in enumerate(raw.to_dict(orient="records"), start=2):
        peptide = normalize_sequence(row.get("peptide"))
        alpha = normalize_sequence(row.get("tcra_cdr3"))
        beta = normalize_sequence(row.get("tcrb_cdr3"))
        allele = normalize_hla_allele(row.get("hla"))
        label_text = str(row.get("label", "")).strip()
        if label_text not in {"0", "1"}:
            raise ValueError(
                f"IMMREP25 row {source_row_number} has non-binary label {label_text!r}"
            )
        input_label_counts[label_text] += 1
        if not peptide or not alpha or not beta or not allele:
            raise ValueError(f"IMMREP25 row {source_row_number} has a missing required value")
        hla = normalized_hla.get(allele)
        reasons: list[str] = []
        if len(peptide) > peptide_max_length:
            reasons.append("peptide_max_len")
        if hla is None:
            reasons.append("hla_mapping_missing")
        elif len(hla) > hla_max_length:
            reasons.append("hla_max_len")
        if len(alpha) > cdr3_max_length:
            reasons.append("alpha_cdr3_max_len")
        if len(beta) > cdr3_max_length:
            reasons.append("beta_cdr3_max_len")
        if reasons:
            for reason in reasons:
                reason_counts[reason] += 1
            exclusions.append(
                {
                    "source_row_number": source_row_number,
                    "reason_codes": ";".join(reasons),
                    "label": int(label_text),
                    "peptide_length": len(peptide),
                    "hla_length": len(hla or ""),
                    "alpha_cdr3_length": len(alpha),
                    "beta_cdr3_length": len(beta),
                }
            )
            continue
        records.append(
            {
                "pep": peptide,
                "hla": hla,
                "hla.allele": allele,
                "ab": f"{alpha}/{beta}",
                "label": int(label_text),
                "beta": beta,
            }
        )

    compatible = pd.DataFrame(records, columns=LEVEL3_COLUMNS)
    before_dedup = len(compatible)
    compatible = compatible.drop_duplicates(subset=LEVEL3_COLUMNS, ignore_index=True)
    duplicate_rows = before_dedup - len(compatible)
    audit = pd.DataFrame(exclusions)
    compatible_label_counts = {
        str(int(label)): int(count)
        for label, count in compatible["label"].value_counts().sort_index().items()
    }
    report = {
        "dataset": "IMMREP25",
        "source_path": str(source),
        "source_doi": IMMREP25_DOI,
        "source_download_url": IMMREP25_DOWNLOAD_URL,
        "source_md5_published": IMMREP25_SOURCE_MD5,
        "input_rows": int(len(raw)),
        "compatible_rows": int(len(compatible)),
        "excluded_rows": int(len(exclusions)),
        "duplicate_rows": int(duplicate_rows),
        "input_label_counts": input_label_counts,
        "compatible_label_counts": compatible_label_counts,
        "unique_peptides": int(compatible["pep"].nunique()),
        "unique_paired_tcrs": int(compatible["ab"].nunique()),
        "hla_alleles": sorted(compatible["hla.allele"].unique().tolist()),
        "reason_counts": reason_counts,
        "negative_semantics": "experimental_mira_nonactivation",
        "sampling_strategy": "static_negative",
        "capability_scope": "human/HLA-I/paired-alpha-beta/level-3",
        "closure_holds": len(raw) == len(compatible) + len(exclusions) + duplicate_rows,
    }
    if not report["closure_holds"]:
        raise AssertionError("IMMREP25 closure failed")
    return compatible, audit, report


def select_hitph_unseen_peptides(
    frame: pd.DataFrame,
    *,
    seed: int,
    peptide_count: int = 100,
    long_tail_fraction: float = 0.8,
) -> set[str]:
    """Apply Agentic-TPH's historical Hi-TpH-compatible unseen rule.

    The published Hi-TpH repository contains the unseen loader and released
    files but no generator. The reproducible project rule holds out 100
    peptides sampled from the lowest-frequency 80% peptide tail.
    """

    if peptide_count < 0:
        raise ValueError("unseen peptide count must be non-negative")
    if not 0 < long_tail_fraction <= 1:
        raise ValueError("long_tail_fraction must be in (0, 1]")
    if peptide_count == 0:
        return set()
    counts = (
        frame.groupby("pep", sort=False)
        .size()
        .reset_index(name="count")
        .sort_values(["count", "pep"], ascending=[True, True], kind="mergesort")
        .reset_index(drop=True)
    )
    tail_size = max(peptide_count, math.ceil(len(counts) * long_tail_fraction))
    pool = counts.head(tail_size)["pep"].tolist()
    if len(pool) < peptide_count:
        raise ValueError(f"Only {len(pool)} long-tail peptides are available; need {peptide_count}")
    return set(random.Random(seed).sample(pool, peptide_count))


def exact_benchmark_overlap(
    benchmark: pd.DataFrame,
    reference_frames: Mapping[str, pd.DataFrame],
) -> dict[str, dict[str, int]]:
    """Count exact peptide, paired-TCR, pMHC and full-pair overlap by split."""

    key_columns = {
        "exact_peptide": ["pep"],
        "exact_paired_tcr": ["ab"],
        "exact_pmhc": ["pep", "hla.allele"],
        "exact_pair": ["pep", "hla.allele", "ab"],
    }

    def keys(frame: pd.DataFrame, columns: list[str]) -> set[tuple[str, ...]]:
        return {
            tuple(str(value).strip().upper() for value in row)
            for row in frame[columns].fillna("").itertuples(index=False, name=None)
        }

    benchmark_keys = {name: keys(benchmark, columns) for name, columns in key_columns.items()}
    result: dict[str, dict[str, int]] = {}
    for split_name, frame in reference_frames.items():
        result[split_name] = {
            name: len(benchmark_keys[name] & keys(frame, columns))
            for name, columns in key_columns.items()
        }
    return result
