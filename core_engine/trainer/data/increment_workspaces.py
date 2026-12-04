"""Build the workspaces for the human HLA-I data-increment experiment.

The experiment holds evaluation sets fixed and varies only the training
corpus and sequence completeness level (III / IV), subtracting held-out
evaluation groups before constructing each train/validation split.

Negative-sampling contract.  All negatives on this line are
random mismatch; what these three rules fix is *which* TCRs may be drawn:

* candidate pool: the deduplicated ab column of train;
* train and valid: screened against train/valid positives and all held-out
  source-CDR3 groups projected onto the actual training pool, written as
  negative_blacklist_corpus.csv. Held-out labels are never consulted;
* a materialised evaluation set: screened against the train + valid positives
  that are in the pool, plus that evaluation set's own positives.  Without the
  second half, one row's drawn negative can be another row's documented binder
  of the same peptide, so the pair appears as label=1 and label=0 in one file.

A target that ships its own experimental labels (IMMREP23/25) is never given
drawn negatives at all.

The peptide holdout can also be built by clustering peptides on edit distance,
so a point mutant of a training epitope cannot count as an unseen epitope.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from .pair_identity import (
    SPLIT_PROTOCOL,
    expand_blacklist_by_group,
    potential_pair_keys,
    source_cdr3_values,
)

from ..input_settings import (
    PEPTIDE_CLASS_I,
    PEPTIDE_CLASS_II,
    MHC_PSEUDO_LENGTH,
    CDR3_CHAIN_LENGTH,
    VARIABLE_DOMAIN_LENGTH,
)

LEVEL_COLUMNS = ["pep", "hla", "hla.allele", "ab", "label", "beta"]
KEY_COLUMNS = ("pep", "hla.allele", "ab")
STANDARD_AA = set("ACDEFGHIKLMNPQRSTVWY")
BLACKLIST_FILENAME = "negative_blacklist_corpus.csv"


def corpus_blacklist_path(data_path: Path) -> Path:
    """Locate the workspace blacklist from a Hi-TpH --data_path.

    Callers pass the level directory; the file sits one level up next to the
    workspace report.
    """

    data_path = Path(data_path)
    for candidate in (
        data_path / BLACKLIST_FILENAME,
        data_path.parent / BLACKLIST_FILENAME,
    ):
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        f"{BLACKLIST_FILENAME} not found next to {data_path}; rerun the workspace prepare step"
    )


# Default peptide length bounds keyed by MHC class: MHC class I uses a closed
# binding groove (8-13 aa), whereas MHC class II uses an open groove (up to 30 aa).
CLASS_PEPTIDE_LIMITS: dict[str, tuple[int, int]] = {
    "I": (8, PEPTIDE_CLASS_I),
    # No lower bound is imposed on class II: the groove is open, and the corpus
    # records short constructs whose presented core this project has not
    # verified.  Dropping them silently would be a judgment the data does not
    # support; they stay in and are visible in the audit.
    "II": (0, PEPTIDE_CLASS_II),
}


@dataclass(frozen=True)
class CapabilityCaps:
    """Model input sequence-length bounds for workspace materialization.

    Default MHC class I peptide window is 8-13 aa (overridable via ``peptide_max``),
    with level-specific CDR3 or variable-domain token widths.
    """

    peptide_max: int = PEPTIDE_CLASS_I
    hla_length: int = MHC_PSEUDO_LENGTH
    chain_max: int = CDR3_CHAIN_LENGTH  # level III carries CDR3s; level IV carries variable domains
    peptide_min: int = 8

    @classmethod
    def for_level(
        cls, level: str, *, mhc_class: str = "I", peptide_max: int | None = None
    ) -> "CapabilityCaps":
        """Caps for one level and MHC class.

        ``peptide_max`` still overrides the class default, so a caller that
        deliberately widens or narrows the peptide window keeps saying so
        explicitly.
        """

        try:
            low, high = CLASS_PEPTIDE_LIMITS[str(mhc_class)]
        except KeyError as exc:
            raise ValueError(f"unsupported MHC class: {mhc_class!r}") from exc
        # Levels I-III encode full CDR3 loops (width 28); Level IV encodes variable domains (width 127).
        if level in {"I", "II", "III"}:
            chain_max = CDR3_CHAIN_LENGTH
        elif level == "IV":
            chain_max = VARIABLE_DOMAIN_LENGTH
        else:
            raise ValueError(f"unsupported level: {level}")
        return cls(
            peptide_max=high if peptide_max is None else peptide_max,
            chain_max=chain_max,
            peptide_min=low,
        )


def _norm(series: pd.Series) -> pd.Series:
    return series.astype(str).str.strip().str.upper()


def _training_peptide(raw: pd.DataFrame, column: str = "antigen.epitope") -> pd.Series:
    """The peptide to train on: the minimal epitope when one was resolved.

    A screening long peptide is what the assay used, not what the MHC
    presented.  Where the collection side resolved the presented epitope from
    the source publication, that is the sequence the model should see, because
    it is also the length it will see at inference.  The long peptide stays in
    the snapshot's own column, so this substitution is a training decision that
    can be inspected, not a rewrite of the record.
    """

    peptide = _norm(raw[column])
    if "minimal_epitope" not in raw.columns:
        return peptide
    minimal = _norm(raw["minimal_epitope"])
    return minimal.where(minimal != "", peptide)


def _keys_iter(frame: pd.DataFrame):
    """Formal pair identity using full exact-CDR3 after strip + uppercase."""

    return zip(
        _norm(frame["pep"]),
        _norm(frame["hla.allele"]),
        _norm(frame["ab"]),
    )


def load_hitph_corpus(hitph_root: Path, level: str) -> pd.DataFrame:
    """Pool the five published Hi-TpH files of one level into positive rows."""

    level_dir = hitph_root / "benchmarks_dataset" / f"level{'3' if level == 'III' else '4'}"
    frames = []
    for name in (
        "train_data_fold0",
        "valid_data_fold0",
        "test_data_fold0",
        "unseen_data",
        "external_data",
    ):
        path = level_dir / f"{name}.csv"
        if not path.is_file():
            continue
        raw = pd.read_csv(path, dtype=str, keep_default_na=False)
        if "label" in raw.columns:
            raw = raw[raw["label"].astype(str) == "1"]
        chain = raw["ab"]
        if level == "IV" and "ab_cdr3" not in raw.columns:
            raise ValueError("Level IV Hi-TpH source is missing explicit ab_cdr3")
        source_cdr3 = _norm(raw["ab_cdr3"]) if level == "IV" else _norm(chain)
        frames.append(
            pd.DataFrame(
                {
                    "pep": _norm(raw["pep"]),
                    "hla": _norm(raw["hla"]),
                    "hla.allele": _norm(raw["hla.allele"]),
                    "ab": _norm(chain),
                    "cdr3_ab": source_cdr3,
                    "label": 1,
                    "beta": _norm(chain).str.split("/").str[-1],
                }
            )
        )
    if not frames:
        raise FileNotFoundError(f"no Hi-TpH level {level} files under {level_dir}")
    return pd.concat(frames, ignore_index=True)


def load_tph_corpus(dataset_dir: Path, level: str) -> pd.DataFrame:
    """Read one TPH_HiTPHplus human HLA-I export into the Hi-TpH column contract."""

    path = dataset_dir / f"TPH-HiTPHplus-level-{level}.csv"
    raw = pd.read_csv(path, dtype=str, keep_default_na=False)
    if level == "III":
        alpha, beta = _norm(raw["alpha.cdr3"]), _norm(raw["beta.cdr3"])
        source_cdr3 = alpha + "/" + beta
    else:
        alpha, beta = (
            _norm(raw["alpha.vseq.reconstructed"]),
            _norm(raw["beta.vseq.reconstructed"]),
        )
        if {"alpha.cdr3", "beta.cdr3"}.issubset(raw.columns):
            source_cdr3 = _norm(raw["alpha.cdr3"]) + "/" + _norm(raw["beta.cdr3"])
        else:
            raise ValueError("Level IV source is missing explicit alpha.cdr3/beta.cdr3")
    return pd.DataFrame(
        {
            "pep": _training_peptide(raw),
            "hla": _norm(raw["hla.short.seq"]),
            "hla.allele": _norm(raw["hla.allele"]),
            "ab": alpha + "/" + beta,
            "cdr3_ab": source_cdr3,
            "label": 1,
            "beta": beta,
        }
    )


def apply_capability_filter(
    frame: pd.DataFrame, caps: CapabilityCaps
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, int]]:
    """Drop rows the backend cannot represent and report why, per reason."""

    chains = frame["ab"].str.split("/", n=1)
    alpha, beta = chains.str[0], chains.str[-1]
    reasons = {
        "peptide_too_long": frame["pep"].str.len() > caps.peptide_max,
        "peptide_too_short": frame["pep"].str.len() < caps.peptide_min,
        "peptide_not_amino_acid": ~frame["pep"].map(lambda s: bool(s) and set(s) <= STANDARD_AA),
        "hla_length_mismatch": frame["hla"].str.len() != caps.hla_length,
        "alpha_too_long": alpha.str.len() > caps.chain_max,
        "beta_too_long": beta.str.len() > caps.chain_max,
        **(
            {
                "alpha_not_variable_domain": (alpha.str.len() > 0) & (alpha.str.len() < 70),
                "beta_not_variable_domain": (beta.str.len() > 0) & (beta.str.len() < 70),
            }
            if caps.chain_max == VARIABLE_DOMAIN_LENGTH
            else {}
        ),
        "chain_missing": (alpha.str.len() == 0)
        | (beta.str.len() == 0)
        | (frame["ab"].str.count("/") != 1),
    }
    excluded = np.zeros(len(frame), dtype=bool)
    counts: dict[str, int] = {}
    for name, mask in reasons.items():
        counts[name] = int(mask.sum())
        excluded |= mask.to_numpy()
    audit = frame.loc[excluded].copy()
    for name, mask in reasons.items():
        audit[name] = mask.loc[excluded].to_numpy()
    return frame.loc[~excluded].reset_index(drop=True), audit, counts


def write_capability_audit(audit: pd.DataFrame, path: Path) -> dict[str, Any]:
    """Write rows excluded by the capability filter alongside per-reason summary counts."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    audit.to_csv(path, index=False)
    return {"path": str(path), "rows": int(len(audit))}


def deduplicate(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Collapse to one row per exact (peptide, allele, TCR) key."""

    before = len(frame)
    identity_column = next(
        (c for c in ("split_cdr3_ab", "cdr3_ab", "ab_cdr3") if c in frame.columns), None
    )
    key_columns = (
        ["pep", "hla.allele", "ab", identity_column] if identity_column else list(KEY_COLUMNS)
    )
    result = frame.drop_duplicates(subset=key_columns, keep="first").reset_index(drop=True)
    return result, {
        "input_rows": before,
        "duplicate_rows_removed": before - len(result),
        "output_rows": len(result),
        "exact_key": key_columns,
        "cdr3_normalization": "strip_and_upper_only; no_CWF_endpoint_remapping",
    }


def _edit_distance(a: str, b: str, cutoff: int) -> int:
    """Levenshtein distance, abandoned early once it cannot fall below cutoff."""

    if abs(len(a) - len(b)) > cutoff:
        return cutoff + 1
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        current = [i]
        for j, cb in enumerate(b, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (ca != cb)))
        if min(current) > cutoff:
            return cutoff + 1
        previous = current
    return previous[-1]


def cluster_peptides(peptides: Sequence[str], threshold: int) -> dict[str, int]:
    """Single-linkage clustering so a mutant family never straddles a split.

    Length bucketing keeps the pairwise sweep tractable: two peptides differing
    by more than ``threshold`` in length cannot be within ``threshold`` edits.
    """

    ordered = sorted(set(peptides))
    parent = {p: p for p in ordered}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    by_length: dict[int, list[str]] = {}
    for p in ordered:
        by_length.setdefault(len(p), []).append(p)
    for length, group in by_length.items():
        candidates = [
            q for delta in range(0, threshold + 1) for q in by_length.get(length + delta, [])
        ]
        for i, a in enumerate(group):
            for b in candidates:
                if len(b) == len(a) and b <= a:
                    continue
                if _edit_distance(a, b, threshold) <= threshold:
                    ra, rb = find(a), find(b)
                    if ra != rb:
                        parent[ra] = rb
    roots = {}
    labels = {}
    for p in ordered:
        root = find(p)
        labels[p] = roots.setdefault(root, len(roots))
    return labels


def select_unseen_hitph(
    frame: pd.DataFrame,
    *,
    seed: int,
    peptide_count: int = 100,
    long_tail_fraction: float = 0.8,
) -> set[str]:
    """The historical rule: sample peptides out of the low-frequency tail."""

    counts = (
        frame.groupby("pep", sort=False)
        .size()
        .reset_index(name="count")
        .sort_values(["count", "pep"], ascending=[True, True], kind="mergesort")
        .reset_index(drop=True)
    )
    tail_size = max(peptide_count, int(np.ceil(len(counts) * long_tail_fraction)))
    pool = counts.head(tail_size)["pep"].tolist()
    rng = np.random.RandomState(seed)
    return set(rng.choice(pool, size=peptide_count, replace=False).tolist())


FREQUENCY_BINS = ((1, 4), (5, 19), (20, 99), (100, 999))


def select_unseen_clustered(
    frame: pd.DataFrame,
    *,
    seed: int,
    threshold: int = 2,
    target_rows: int = 2000,
    bins: Sequence[tuple[int, int]] = FREQUENCY_BINS,
) -> tuple[set[str], dict[str, Any]]:
    """Hold out whole mutant families, stratified over peptide frequency.

    Holding out a peptide whose one-mutant siblings stay in training measures
    substitution robustness, not epitope generalisation, so the unit held out
    here is the cluster rather than the peptide.
    """

    counts = frame.groupby("pep").size()
    labels = cluster_peptides(counts.index.tolist(), threshold)
    cluster_rows: dict[int, int] = {}
    cluster_members: dict[int, list[str]] = {}
    for pep, cluster in labels.items():
        cluster_rows[cluster] = cluster_rows.get(cluster, 0) + int(counts[pep])
        cluster_members.setdefault(cluster, []).append(pep)

    rng = np.random.RandomState(seed)
    selected: set[int] = set()
    per_bin_rows = max(1, target_rows // len(bins))
    report_bins = []
    for low, high in bins:
        eligible = sorted(
            c for c, rows in cluster_rows.items() if low <= rows <= high and c not in selected
        )
        rng.shuffle(eligible)
        taken, rows = [], 0
        for cluster in eligible:
            if rows >= per_bin_rows:
                break
            taken.append(cluster)
            rows += cluster_rows[cluster]
        selected.update(taken)
        report_bins.append(
            {
                "bin": f"{low}-{high}",
                "clusters": len(taken),
                "rows": rows,
                "eligible_clusters": len(eligible),
            }
        )

    peptides = {pep for cluster in selected for pep in cluster_members[cluster]}
    report = {
        "rule": "clustered_peptide_holdout",
        "edit_distance_threshold": threshold,
        "target_rows": target_rows,
        "clusters_held_out": len(selected),
        "peptides_held_out": len(peptides),
        "rows_held_out": int(counts[list(peptides)].sum()),
        "bins": report_bins,
    }
    return peptides, report


def subtract_target(
    corpus: pd.DataFrame, target: pd.DataFrame, mode: str
) -> tuple[pd.DataFrame, int]:
    """Remove the evaluation rows from a training corpus.

    ``peptide`` mode is required for a peptide holdout: dropping only the exact
    pairs would leave other TCRs of the held-out epitope in training.
    """

    if mode == "exact_pair":
        target_index = pd.MultiIndex.from_tuples(
            sorted(set(potential_pair_keys(target))), names=list(KEY_COLUMNS)
        )
        overlap = pd.MultiIndex.from_tuples(
            list(potential_pair_keys(corpus)), names=list(KEY_COLUMNS)
        ).isin(target_index)
    elif mode == "peptide":
        overlap = corpus["pep"].isin(set(target["pep"])).to_numpy()
    else:
        raise ValueError(f"unsupported subtraction mode: {mode}")
    return corpus.loc[~overlap].reset_index(drop=True), int(np.sum(overlap))


SPLIT_GROUPINGS = ("random", "peptide", "pair", "pair_stratified")


def split_group_keys(frame: pd.DataFrame, grouping: str) -> list:
    """The unit that must not straddle the train/valid boundary.

    peptide holds a whole epitope on one side. pair holds repeated rows of the
    same pMHC and one source-CDR3 endpoint group on one side.
    """

    if grouping == "peptide":
        return frame["pep"].astype(str).tolist()
    if grouping in {"pair", "pair_stratified"}:
        return list(potential_pair_keys(frame))
    raise ValueError(f"unsupported grouping: {grouping!r}")


def split_train_valid(
    frame: pd.DataFrame,
    seed: int,
    valid_fraction: float = 0.1,
    *,
    grouping: str = "random",
    tolerance: float = 0.01,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Partition rows into train and valid.

    The historical ``random`` name is retained as a CLI alias for grouped pair
    splitting. Pair-stratified validation covers repeated peptides; whole-peptide
    and unstratified pair modes solve the bounded subset problem exactly.
    """

    if not 0 < valid_fraction < 1:
        raise ValueError("valid_fraction must be between zero and one")
    if not 0 <= tolerance < min(valid_fraction, 1 - valid_fraction):
        raise ValueError("tolerance must be non-negative and smaller than both partitions")

    rng = np.random.RandomState(seed)
    if grouping == "random":
        grouping = "pair"
    keys = split_group_keys(frame, grouping)
    members: dict = {}
    for position, key in enumerate(keys):
        members.setdefault(key, []).append(position)
    order = list(members)
    rng.shuffle(order)
    if grouping == "pair_stratified":
        # Stratify by peptide, but assign whole potential-duplicate pair groups.
        # Singletons (including several observations of one endpoint group)
        # stay in train. Every peptide with two independent groups is covered
        # on both sides; this takes precedence over an exact global row ratio.
        # For full-length variable-domain inputs (Level IV, chain > 28 aa), any
        # single V/J scaffold exceeding 150 pair groups is capped at 150 * valid_fraction
        # groups in validation so a massive single-template library stays in train
        # rather than dominating validation early stopping. Level III is untouched.
        scaffolds: list[tuple[str, str, str, str] | None] = []
        for ab_val in frame["ab"].astype(str):
            if "/" in ab_val:
                fa, fb = ab_val.split("/", 1)
                if len(fa) > 28 and len(fb) > 28:
                    scaffolds.append((fa[:85], fa[-10:], fb[:85], fb[-10:]))
                    continue
            scaffolds.append(None)
        scaffold_group_counts: dict[tuple[str, str, str, str], int] = {}
        for key, positions in members.items():
            scaf = scaffolds[positions[0]]
            if scaf is not None:
                scaffold_group_counts[scaf] = scaffold_group_counts.get(scaf, 0) + 1
        max_valid_per_scaffold = max(1, round(150 * valid_fraction))
        valid_taken_per_scaffold: dict[tuple[str, str, str, str], int] = {}

        by_peptide: dict[str, list] = {}
        for key in order:
            by_peptide.setdefault(str(key[0]), []).append(key)
        chosen: list[int] = []
        for groups in by_peptide.values():
            if len(groups) < 2:
                continue
            count = min(len(groups) - 1, max(1, round(len(groups) * valid_fraction)))
            taken_for_pep = 0
            for key in groups:
                if taken_for_pep >= count:
                    break
                positions = members[key]
                scaf = scaffolds[positions[0]]
                if scaf is not None and scaffold_group_counts.get(scaf, 0) > 150:
                    if valid_taken_per_scaffold.get(scaf, 0) >= max_valid_per_scaffold:
                        continue
                    valid_taken_per_scaffold[scaf] = valid_taken_per_scaffold.get(scaf, 0) + 1
                chosen.extend(positions)
                taken_for_pep += 1
        mask = np.zeros(len(frame), dtype=bool)
        mask[chosen] = True
        train = frame.loc[~mask].reset_index(drop=True)
        valid = frame.loc[mask].reset_index(drop=True)
        if valid.empty:
            raise RuntimeError("no peptide has two independent pair groups for validation")
        return train, valid
    low = math.ceil(len(frame) * (valid_fraction - tolerance))
    high = math.floor(len(frame) * (valid_fraction + tolerance))
    reachable = 1
    limit_mask = (1 << (high + 1)) - 1
    predecessor: dict[int, tuple[int, object]] = {}
    for key in order:
        size = len(members[key])
        new = ((reachable << size) & limit_mask) & ~reachable
        pending = new
        while pending:
            bit = pending & -pending
            total = bit.bit_length() - 1
            predecessor[total] = (total - size, key)
            pending ^= bit
        reachable |= new
    feasible = [total for total in range(low, high + 1) if reachable & (1 << total)]
    if not feasible:
        raise RuntimeError(
            f"no grouped split falls inside [{low}, {high}] rows for "
            f"valid_fraction={valid_fraction} tolerance={tolerance}"
        )
    target = len(frame) * valid_fraction
    taken = min(feasible, key=lambda total: (abs(total - target), total))
    chosen: list[int] = []
    while taken:
        previous, key = predecessor[taken]
        chosen.extend(members[key])
        taken = previous
    mask = np.zeros(len(frame), dtype=bool)
    mask[chosen] = True
    valid = frame.loc[mask].reset_index(drop=True)
    train = frame.loc[~mask].reset_index(drop=True)
    if train.empty or valid.empty:
        raise RuntimeError("train/valid split produced an empty partition")
    return train, valid


def materialize_negatives(
    positives: pd.DataFrame,
    *,
    pool: Sequence[str],
    blacklist: dict[str, set[str]],
    seed: int,
    beta_by_ab: dict[str, str] | None = None,
    cdr3_by_ab: Mapping[str, str] | None = None,
    negatives_per_positive: int = 1,
) -> pd.DataFrame:
    """Draw negatives_per_positive fixed random-mismatch negatives per positive.

    The draws for one positive are distinct from each other: the same mismatched
    TCR twice against one peptide is a duplicated row, not a second negative.

    Fixing them means every epoch, checkpoint and corpus is scored against
    identical labels; redrawing per evaluation adds noise that is not the model.

    ``beta_by_ab`` resolves the beta column for a drawn TCR.  Without it only the
    positives in this frame can be resolved and the rest fall back to splitting
    the pair string, which is wrong at Level IV where beta is a trimmed variable
    domain rather than the second half of ``ab``.

    ``cdr3_by_ab`` carries the source CDR3 representative for a drawn model
    sequence.  Level IV model sequences are reconstructed variable domains, so
    their source CDR3 must come from an actual reference row; when several
    source rows share one model sequence, the first source row is retained as a
    deterministic representative and is not treated as a unique identity.
    """

    rng = np.random.RandomState(seed)
    source = list(pool)
    if not source:
        raise ValueError("negative sampling source is empty")
    beta_by_ab = dict(beta_by_ab or {})
    beta_by_ab.update(zip(positives["ab"], positives["beta"]))
    cdr3_by_ab = None if cdr3_by_ab is None else dict(cdr3_by_ab)
    if negatives_per_positive < 1:
        raise ValueError("negatives_per_positive must be positive")

    @lru_cache(maxsize=128)
    def admissible_for(pep):
        # A peptide's candidates stay fixed; caching preserves order and RNG draws.
        excluded = blacklist.get(pep, set())
        return list(dict.fromkeys(candidate for candidate in source if candidate not in excluded))

    rows = []
    for pep, hla, allele in zip(positives["pep"], positives["hla"], positives["hla.allele"]):
        admissible = admissible_for(pep)
        if len(admissible) < negatives_per_positive:
            raise RuntimeError(
                f"only {len(admissible)} of {negatives_per_positive} admissible negatives "
                f"for peptide {pep}; the candidate pool is too small"
            )
        indices = rng.choice(len(admissible), size=negatives_per_positive, replace=False)
        drawn = [admissible[int(index)] for index in np.atleast_1d(indices)]
        for candidate in drawn:
            if cdr3_by_ab is not None and candidate not in cdr3_by_ab:
                raise ValueError(
                    f"no source CDR3 representative for sampled model ab {candidate!r}"
                )
            rows.append(
                {
                    "pep": pep,
                    "hla": hla,
                    "hla.allele": allele,
                    "ab": candidate,
                    "cdr3_ab": (cdr3_by_ab[candidate] if cdr3_by_ab is not None else candidate),
                    "label": 0,
                    "beta": beta_by_ab.get(candidate, candidate.split("/")[-1]),
                }
            )
    return pd.DataFrame(rows, columns=[*LEVEL_COLUMNS, "cdr3_ab"])


def source_cdr3_representatives(frame: pd.DataFrame) -> dict[str, str]:
    """Map each model ``ab`` to a source CDR3 representative from real rows.

    The mapping is deliberately row based.  It never reconstructs a CDR3 from
    a Level IV variable domain.  A model sequence can have multiple source
    CDR3s; keeping the first source row gives the evaluation file a concrete
    provenance value while the accompanying policy makes clear it is only a
    representative.
    """

    if "ab" not in frame.columns:
        raise ValueError("source frame is missing ab")
    source = pd.DataFrame({"ab": _norm(frame["ab"]), "cdr3_ab": source_cdr3_values(frame)})
    return source.drop_duplicates(subset=["ab"], keep="first").set_index("ab")["cdr3_ab"].to_dict()


def _evaluation_columns(frame: pd.DataFrame) -> list[str]:
    """Return model inputs and source identity carried by the benchmark."""

    columns = [*LEVEL_COLUMNS, "cdr3_ab"]
    if "source_id" in frame.columns:
        columns.append("source_id")
    return columns


def with_own_positives(known: dict[str, set[str]], frame: pd.DataFrame) -> dict[str, set[str]]:
    """Add an evaluation set's own positives to the known-binder map.

    Without this, a negative drawn for one row can be the documented binder of
    another row of the same peptide inside the same evaluation file, so the pair
    appears as label=1 and label=0 at once.  The corpus blacklist handed to
    training additionally excludes held-out identities without using their labels.
    """

    merged = {pep: set(values) for pep, values in known.items()}
    # Native-label evaluation sets carry experimental label=0 rows in the same
    # frame; only the positives are binders.
    positives = frame[frame["label"].astype(int) == 1] if "label" in frame.columns else frame
    for pep, group in positives.groupby("pep")["ab"]:
        merged.setdefault(pep, set()).update(group)
    return merged


def evaluation_set_checks(
    benchmark: pd.DataFrame, known_binders: dict[str, set[str]]
) -> dict[str, Any]:
    """Report the two ways a materialised evaluation file goes wrong.

    ``residual_false_negatives`` counts negatives that are documented binders of
    that peptide, which must be zero.  ``tcr_count_label_correlation`` is the
    IMMREP23 leak, where a TCR's frequency in the file predicts its label; it is
    reported rather than corrected because a model that scores one pair at a
    time cannot read file-level counts, so only a method that consumes the whole
    file could exploit it.
    """

    negatives = benchmark[benchmark["label"] == 0]
    residual = sum(
        1
        for pep, ab in zip(negatives["pep"], negatives["ab"])
        if ab in known_binders.get(pep, set())
    )
    counts = benchmark["ab"].value_counts()
    frequency = benchmark["ab"].map(counts).astype(float)
    labels = benchmark["label"].astype(float)
    correlation = float(np.corrcoef(frequency, labels)[0, 1]) if frequency.nunique() > 1 else 0.0
    return {
        "positive_rows": int((benchmark["label"] == 1).sum()),
        "negative_rows": int(len(negatives)),
        "unique_negative_pairs": int(len(negatives[["pep", "hla.allele", "ab"]].drop_duplicates())),
        "residual_false_negatives": residual,
        "residual_false_negative_rate": residual / max(len(negatives), 1),
        "tcr_count_label_correlation": correlation,
    }


def build_fixed_benchmark(
    target: pd.DataFrame,
    *,
    target_name: str,
    pool: Sequence[str],
    known_binders: dict[str, set[str]],
    seed: int,
    target_has_native_labels: bool,
    beta_by_ab: dict[str, str] | None = None,
    pool_frame: pd.DataFrame | None = None,
    negatives_per_positive: int = 1,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Construct a shared evaluation benchmark for `(level, target)` from a reference pool.

    Draws mismatched TCRs from the caller-supplied reference receptor pool and
    screens against `known_binders` so different training corpora are evaluated
    on identical positive and negative pairs.
    """

    from .fixed_splits import deduplicate_evaluation

    target = target.copy()
    if "cdr3_ab" not in target.columns:
        target["cdr3_ab"] = _norm(target["ab"])
    if target_has_native_labels:
        benchmark = target[_evaluation_columns(target)].copy()
        checks = {
            "source_rows": int(len(benchmark)),
            "positive_rows": int((benchmark["label"].astype(int) == 1).sum()),
            "negative_rows": int((benchmark["label"].astype(int) == 0).sum()),
            "unique_peptides": int(benchmark["pep"].nunique()),
            "unique_mhc_alleles": int(benchmark["hla.allele"].nunique()),
            "unique_potential_pairs": int(len(set(potential_pair_keys(benchmark)))),
        }
        report = {
            "target": target_name,
            "source_rows": int(len(target)),
            "source_ids": int(target["source_id"].nunique()) if "source_id" in target else None,
            "rows": int(len(benchmark)),
            "evaluation_negatives": "native_labels",
            "negatives_per_positive": 0,
            "evaluation_checks": checks,
        }
        return benchmark, report

    target, dedup_report = deduplicate_evaluation(target)
    eval_known = with_own_positives(known_binders, target)
    if pool_frame is not None:
        positive_target = (
            target[target["label"].astype(int) == 1] if "label" in target.columns else target
        )
        eval_known = expand_blacklist_by_group(eval_known, [positive_target], pool_frame)
    cdr3_by_ab = (
        source_cdr3_representatives(pool_frame)
        if pool_frame is not None
        else source_cdr3_representatives(target)
    )
    negatives = materialize_negatives(
        target,
        pool=pool,
        blacklist=eval_known,
        seed=seed,
        beta_by_ab=beta_by_ab,
        cdr3_by_ab=cdr3_by_ab,
        negatives_per_positive=negatives_per_positive,
    )
    benchmark = pd.concat([target[_evaluation_columns(target)], negatives], ignore_index=True)
    benchmark, benchmark_dedup_report = deduplicate_evaluation(benchmark)
    report = {
        "target": target_name,
        "positive_group_deduplication": dedup_report,
        "evaluation_group_deduplication": benchmark_dedup_report,
        "negative_source_cdr3_policy": (
            "first source row per model ab as representative; never inferred from Level IV domain"
        ),
        "rows": int(len(benchmark)),
        "evaluation_negatives": "materialized_random_mismatch",
        "negatives_per_positive": negatives_per_positive,
        "candidate_pool_scope": "deduplicated ab column of the reference corpus",
        "candidate_tcr_count": len(pool),
        "evaluation_blacklist_scope": (
            "documented binders of every corpus in the campaign, plus this evaluation set's own positives"
        ),
        "evaluation_checks": evaluation_set_checks(benchmark, eval_known),
    }
    return benchmark, report


def build_workspace(
    *,
    corpus: pd.DataFrame,
    target: pd.DataFrame,
    target_name: str,
    subtraction: str,
    level: str,
    out_dir: Path,
    seed: int,
    benchmark: pd.DataFrame,
    benchmark_report: dict[str, Any],
    grouping: str = "random",
    split_seed: int | None = None,
    inputs=None,
) -> dict[str, Any]:
    """Write one train/valid workspace against a benchmark built elsewhere.

    split_seed separates the train/valid partition from everything else the
    run seeds.  A repeat experiment wants the partition to move while the
    evaluation frame stays put; sharing one seed across both makes the two
    sources of variance impossible to tell apart.
    """

    from ..input_settings import WorkspaceInputs

    inputs = inputs or WorkspaceInputs()
    level_dir = out_dir / f"level{'3' if level == 'III' else '4'}"
    level_dir.mkdir(parents=True, exist_ok=True)
    remaining, removed = subtract_target(corpus, target, subtraction)
    partition_seed = seed if split_seed is None else split_seed
    grouping = "pair" if grouping == "random" else grouping
    train, valid = split_train_valid(remaining, partition_seed, grouping=grouping)

    target_keys = set(potential_pair_keys(target))
    leaked = sum(len(set(potential_pair_keys(frame)) & target_keys) for frame in (train, valid))
    if leaked:
        raise RuntimeError(f"{target_name}: {leaked} evaluation pairs survived subtraction")

    pool = sorted(set(train["ab"]))
    width = max((len(v) for v in pool), default=1)
    np.save(
        level_dir / "tcr2candidates_pools.npy",
        np.asarray(pool, dtype=f"<U{width}"),
        allow_pickle=False,
    )

    train.to_csv(level_dir / "train_data_fold0.csv", index=False)
    valid.to_csv(level_dir / "valid_data_fold0.csv", index=False)
    train.to_csv(level_dir / "filtered_train_data_fold0.csv", index=False)
    valid.to_csv(level_dir / "filtered_valid_data_fold0.csv", index=False)

    # Algorithm 1's D+: this workspace's own positives, which the published loader
    # never sees when it builds negatives for a frame other than the one it holds.
    # Held-out identities are excluded regardless of label; outcomes are not used.
    exact_blacklist = pd.concat([train[["pep", "ab"]], valid[["pep", "ab"]]]).drop_duplicates()
    known = {str(pep): set(map(str, group)) for pep, group in exact_blacklist.groupby("pep")["ab"]}
    expanded = expand_blacklist_by_group(known, [train, valid, target], train)
    corpus_blacklist = (
        pd.DataFrame(
            [(pep, ab) for pep, values in expanded.items() for ab in sorted(values)],
            columns=["pep", "ab"],
        )
        .sort_values(["pep", "ab"], kind="mergesort")
        .drop_duplicates()
        .reset_index(drop=True)
    )
    corpus_blacklist.to_csv(out_dir / BLACKLIST_FILENAME, index=False)

    benchmark.to_csv(level_dir / "test_data_fold0.csv", index=False)
    benchmark.to_csv(level_dir / "unseen_data.csv", index=False)

    unseen_distance = None
    if subtraction == "peptide":
        distances = minimum_edit_distance_to(target["pep"], train["pep"])
        histogram: dict[str, int] = {}
        for pep, distance in distances.items():
            bucket = f"distance_{distance}" if distance <= 5 else "distance_gt5"
            histogram[bucket] = histogram.get(bucket, 0) + int((target["pep"] == pep).sum())
        unseen_distance = dict(sorted(histogram.items()))

    report = {
        "target": target_name,
        "level": level,
        "workspace": str(out_dir),
        "subtraction": subtraction,
        "rows_removed_from_corpus": removed,
        "corpus_rows": len(corpus),
        "train_rows": len(train),
        "valid_rows": len(valid),
        "input_settings": inputs.to_dict(),
        "split_protocol": SPLIT_PROTOCOL,
        "split_grouping": grouping,
        "split_seed": partition_seed,
        "valid_fraction_actual": round(len(valid) / (len(train) + len(valid)), 6),
        "valid_rows_pair_also_in_train": int(len(set(_keys_iter(valid)) & set(_keys_iter(train)))),
        "candidate_tcr_count": len(pool),
        "negative_blacklist_pairs": int(len(corpus_blacklist)),
        "candidate_pool_scope": "deduplicated ab column of train",
        "negative_blacklist_scope": "train+valid+all heldout source-CDR3 groups expanded to training-pool model sequences",
        "benchmark": benchmark_report,
        "unseen_min_edit_distance_rows": unseen_distance,
    }
    (out_dir / "workspace_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return report


def minimum_edit_distance_to(
    peptides: Iterable[str], reference: Iterable[str], cutoff: int = 6
) -> dict[str, int]:
    """Distance from each held-out peptide to the closest training peptide."""

    reference = sorted(set(reference))
    by_length: dict[int, list[str]] = {}
    for p in reference:
        by_length.setdefault(len(p), []).append(p)
    result = {}
    for pep in sorted(set(peptides)):
        best = cutoff + 1
        for delta in range(0, best + 1):
            for sign in (1, -1):
                for other in by_length.get(len(pep) + sign * delta, []):
                    best = min(best, _edit_distance(pep, other, best))
                    if best == 0:
                        break
            if delta > best:
                break
        result[pep] = best
    return result
