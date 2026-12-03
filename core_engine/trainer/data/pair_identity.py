"""Source CDR3 groups; model sequences and source records remain unchanged."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Iterator, Mapping
from pathlib import Path
import json

import pandas as pd

from core_engine.adapters.mhc_identity import normalize_mhc_identity

SPLIT_PROTOCOL = "potential-endpoint-pair-mhc-identity-v2"


def cdr3_group(value: str) -> str:
    """Group possible terminal C/F/W variants to closure, separately per chain."""
    return "/".join(
        chain.strip().upper().lstrip("C").rstrip("FW") for chain in str(value).split("/")
    )


def source_cdr3_values(frame: pd.DataFrame) -> pd.Series:
    """Read explicit source identity; legacy Level III frames already store it in ab."""
    column = next((c for c in ("split_cdr3_ab", "cdr3_ab", "ab_cdr3") if c in frame), "ab")
    values = frame[column].fillna("").astype(str).str.strip().str.upper()
    if values.eq("").any():
        raise ValueError(f"source CDR3 identity column {column!r} contains missing values")
    return values


def potential_pair_keys(frame: pd.DataFrame) -> Iterator[tuple[str, str, str]]:
    """Return peptide/MHC/source-CDR3 groups without rewriting model input."""
    for pep, allele, cdr3 in zip(frame["pep"], frame["hla.allele"], source_cdr3_values(frame)):
        mhc_group = normalize_mhc_identity(allele).potential_group_identity
        yield str(pep).strip().upper(), mhc_group, cdr3_group(cdr3)


def expand_blacklist_by_group(
    blacklist: Mapping[str, Iterable[str]],
    frames: Iterable[pd.DataFrame],
    pool_frame: pd.DataFrame,
) -> dict[str, set[str]]:
    """Project observed groups onto actual candidate sequences, without using labels.

    The sampler is peptide-only, so exclusion conservatively spans MHC alleles.
    A model sequence with several source identities is excluded for any of them.
    """
    pool_by_group = defaultdict(set)
    for model_ab, group in zip(pool_frame["ab"], source_cdr3_values(pool_frame).map(cdr3_group)):
        pool_by_group[group].add(str(model_ab))
    expanded = {str(pep): set(map(str, values)) for pep, values in blacklist.items()}
    for frame in frames:
        pairs = set(zip(frame["pep"].astype(str), source_cdr3_values(frame).map(cdr3_group)))
        for pep, group in pairs:
            expanded.setdefault(pep, set()).update(pool_by_group.get(group, ()))
    return expanded


def require_current_workspace(report_path: Path) -> dict:
    """Validate that `workspace_report.json` matches the active `SPLIT_PROTOCOL`."""
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if report.get("split_protocol") != SPLIT_PROTOCOL:
        raise ValueError(
            f"{report_path} uses an older split protocol ({report.get('split_protocol')!r}); "
            f"expected {SPLIT_PROTOCOL!r}."
        )
    return report
