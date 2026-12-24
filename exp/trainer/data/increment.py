"""Data preparation entry point for longitudinal human HLA-I increment experiments.

Loads corpora, converts IMMREP benchmarks, builds fixed evaluation splits, and
exports training workspaces. Training execution and scheduling are handled by CLI runners.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import gzip
import json
import os
from pathlib import Path
from functools import lru_cache
from typing import Any, Sequence

import pandas as pd

from core_engine.adapters.mhc_identity import (
    NORMALIZATION_VERSION,
    normalize_mhc_identity,
)
from core_engine.trainer.input_settings import (
    WorkspaceInputs,
    validate_workspace_configuration,
    release_manifest_identity,
)
from . import increment_workspaces as iw

PROJECT_ROOT = Path(__file__).resolve().parents[3]

CORPORA = ("hitph", "tph25", "tph26", "literature", "external", "fixed_database")
# Level III human HLA-I corpora split by where Curator got the row, with no
# Hi-TpH base underneath, so the three differ in size and composition rather
# than by the 0.1% that separates the base-union variants.
SOURCE_CORPORA = ("literature", "external", "fixed_database")
# Allow overriding the corpus root via environment variable across hosts.
SOURCE_ROOT = Path(os.environ.get("AGENTIC_TPH_SOURCE_ROOT", "./data/source_corpora"))
LEVELS = ("III", "IV")
TARGETS = ("test26", "unseen26_clustered", "unseen26_hitph", "immrep23", "immrep25")
NATIVE_LABEL_TARGETS = {"immrep23", "immrep25"}
PEPTIDE_SUBTRACTION_TARGETS = {"unseen26_clustered", "unseen26_hitph"}

# Legacy cutoff exports remain available for TPH25 and explicit historical runs.
# Both dataset and release roots are explicitly overridable via environment variables.
DATASET_ROOT = Path(
    os.environ.get(
        "AGENTIC_TPH_DATASET_ROOT",
        "./data/dataset/final",
    )
)
DEFAULT_RELEASE_ROOT = Path(
    os.environ.get(
        "AGENTIC_TPH_RELEASE_ROOT",
        "./data/datasets/tph26/release",
    )
)
IMMREP25_SOURCE = Path(
    os.environ.get(
        "AGENTIC_TPH_IMMREP25_SOURCE",
        "./data/trainer-inputs/immrep25-v1/immrep2025_for_release.tsv",
    )
)
# The IMMREP23 release itself: 20 peptides, 598 positives, 2,886 experimental
# negatives.  Hi-TpH ships a preprocessed copy that keeps 18 peptides and 512
# positives and strips the CDR3 endpoints, which is why its pairs never matched
# the corpus and survived subtraction.
IMMREP23_SOURCE = Path(
    os.environ.get(
        "AGENTIC_TPH_IMMREP23_SOURCE",
        "./data/immrep23-official/solutions.csv",
    )
)
IMMREP23_SOURCE_MD5 = "d6f5755bcb1690476e5059b79f58b10c"


@dataclass(frozen=True)
class DatasetPaths:
    """Source locations resolved at the entry point, never reassigned as globals."""

    dataset_root: Path = DATASET_ROOT
    source_root: Path = SOURCE_ROOT
    immrep23_source: Path = IMMREP23_SOURCE
    immrep25_source: Path = IMMREP25_SOURCE
    # TPH26 always defaults to the maintained release, even when a TPH25
    # dataset_root was supplied. Historical loaders must be selected explicitly.
    release_root: Path | None = DEFAULT_RELEASE_ROOT
    release_profile: str | None = "TPH_HiTPHplus_human_hla_i"

    @classmethod
    def from_args(cls, args):
        values = {}
        for name, field in cls.__dataclass_fields__.items():
            value = getattr(args, name, field.default)
            if name == "dataset_root" and value is None:
                value = DATASET_ROOT
            elif name == "release_root" and value is None:
                # dataset_root selects the TPH25 control only. It must never
                # silently switch TPH26 back to an obsolete cutoff export.
                value = DEFAULT_RELEASE_ROOT
            if name == "release_profile":
                values[name] = None if value is None else str(value)
            else:
                values[name] = None if value is None else Path(value)
        return cls(**values)

    def to_dict(self):
        result = {
            name: (None if getattr(self, name) is None else str(getattr(self, name)))
            for name in self.__dataclass_fields__
        }
        result["release_manifest"] = release_manifest_identity(self.release_root)
        return result


@lru_cache(maxsize=8)
def _release_provenance(
    path: str,
) -> dict[tuple[str, str, int], tuple[str, str, str, str, str, str]]:
    """Index row-local source identities from the merged release sidecar.

    ``csv_row`` is one-based including the header, so it maps directly to a
    pandas row index plus two.  Level IV's model variable domains are retained
    from the CSV, while its CDR3 pair comes only from this sidecar.
    """

    result = {}
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            record = json.loads(line)
            identity = tuple(
                str(value).strip().upper() for value in record.get("source_identity", ())
            )
            if len(identity) < 4 or record.get("level") not in {"III", "IV"}:
                continue
            key = (str(record["profile"]), str(record["level"]), int(record["csv_row"]))
            if key in result and result[key] != identity:
                raise ValueError(f"conflicting provenance for {key}")
            if len(identity) >= 6:
                result[key] = identity[:6]
            else:
                result[key] = (*identity[:4], "", "")
    return result


def _release_expected_axes(profile: str, requested_class: str) -> tuple[str | None, str | None]:
    name = str(profile).strip().casefold()
    species = (
        "human"
        if name.startswith("tph_human_hla_") or name == "tph_hitphplus_human_hla_i"
        else "mouse"
        if name.startswith("tph_mouse_mhc_")
        else None
    )
    profile_class = "II" if name.endswith("_ii") else "I" if name.endswith("_i") else None
    requested = str(requested_class or "").strip().upper().replace("CLASS", "").replace("MHC", "")
    requested = "I" if requested in {"I", "1"} else "II" if requested in {"II", "2"} else None
    if profile_class and requested and profile_class != requested:
        raise ValueError(
            f"release profile {profile!r} encodes class {profile_class}, but caller requested {requested}"
        )
    return species, profile_class or requested


def _normalized_source_pair(level, pair, alpha_cdr3, beta_cdr3):
    """Return the (alpha, beta) source CDR3 pair recorded for one release row.

    The 2026-10-25 TPH26 release writes 80 native back-filled TL9 rows per human
    HLA-I profile with the full ``alpha/beta`` pair in the alpha slot instead of
    the alpha alone. Accept that spelling only when it is exactly the CSV ``ab``
    pair and the beta slot equals its beta half, so no row with a genuinely
    different identity is admitted.
    """

    if (
        level == "III"
        and isinstance(alpha_cdr3, str)
        and "/" in alpha_cdr3
        and alpha_cdr3 == pair
        and alpha_cdr3.rsplit("/", 1)[1] == beta_cdr3
    ):
        return alpha_cdr3.rsplit("/", 1)[0], beta_cdr3
    return alpha_cdr3, beta_cdr3


def load_release_corpus(
    *,
    release_root: Path,
    profile: str,
    level: str,
    inputs: WorkspaceInputs,
    mhc_class: str = "I",
) -> pd.DataFrame:
    """Read one merged-release profile while preserving source CDR3 identity."""

    if level not in {"III", "IV"}:
        raise ValueError(f"release trainer input supports III/IV, got {level}")
    folder = release_root / profile
    # Prefer the human-readable release when both formats are present; use the
    # gzip mirror when storage keeps only the compressed CSV.
    candidates = sorted(folder.glob(f"*level-{level}.csv"))
    if not candidates:
        candidates = sorted(folder.glob(f"*level-{level}.csv.gz"))
    if len(candidates) != 1:
        raise FileNotFoundError(
            f"expected one Level {level} CSV or CSV.GZ under {folder}, found {candidates}"
        )
    required = {"pep", "hla", "hla.allele", "ab", "label", "beta"}
    optional = {"hla.allele.raw", "mhc_status", "source_identity"}
    read_columns = required | optional
    raw = pd.read_csv(
        candidates[0],
        dtype=str,
        keep_default_na=False,
        compression="infer",
        usecols=lambda column: column in read_columns,
    )
    missing = required - set(raw.columns)
    if missing:
        raise ValueError(f"{candidates[0]} missing release columns {sorted(missing)}")
    expected_species, expected_class = _release_expected_axes(profile, mhc_class)
    pep = raw["pep"].astype(str).str.strip().str.upper()
    hla = raw["hla"].astype(str).str.strip().str.upper()
    allele_raw = raw["hla.allele"].astype(str)
    if "hla.allele.raw" in raw.columns:
        preserved_raw = raw["hla.allele.raw"].astype(str)
        allele_raw = preserved_raw.where(preserved_raw.str.strip().ne(""), allele_raw)
    parsed_mhc = [
        normalize_mhc_identity(value, species_hint=expected_species, class_hint=expected_class)
        for value in allele_raw
    ]
    allele = pd.Series(
        [
            result.canonical_full or str(raw_value)
            for result, raw_value in zip(parsed_mhc, allele_raw)
        ],
        index=raw.index,
        dtype=str,
    )
    stored_status = raw.get("mhc_status")
    if stored_status is not None:
        mismatches = [
            index
            for index, (stored, result) in enumerate(zip(stored_status, parsed_mhc))
            if str(stored).strip() and str(stored).strip() != result.status
        ]
        if mismatches:
            raise ValueError(
                f"release MHC status disagrees with shared normalizer in {len(mismatches)} rows"
            )
    model_ab = raw["ab"].astype(str).str.strip().str.upper()
    beta = raw["beta"].astype(str).str.strip().str.upper()
    expected_beta = model_ab.str.rsplit("/", n=1).str[-1]
    if not expected_beta.equals(beta):
        raise ValueError(
            f"release beta column disagrees with ab in {int((expected_beta != beta).sum())} rows"
        )
    labels = pd.to_numeric(raw["label"], errors="raise").astype(int)
    embedded_identities = None
    if "source_identity" in raw.columns:
        expected_identity_length = 4 if level == "III" else 6
        embedded_identities = []
        for index, encoded in enumerate(raw["source_identity"], start=2):
            try:
                identity_values = json.loads(encoded)
            except (TypeError, json.JSONDecodeError) as exc:
                raise ValueError(
                    f"invalid source_identity JSON for {profile} Level {level} CSV row {index}"
                ) from exc
            if (
                not isinstance(identity_values, list)
                or len(identity_values) != expected_identity_length
            ):
                raise ValueError(
                    f"source_identity for {profile} Level {level} CSV row {index} "
                    f"must be a {expected_identity_length}-item JSON array"
                )
            embedded_identities.append(
                tuple(
                    "" if value is None else str(value).strip().upper() for value in identity_values
                )
            )
        sidecar = None
    else:
        # Compatibility for historical releases that predate CSV-embedded source
        # identity. The current TPH26 release does not require this row-number join.
        sidecar = _release_provenance(str(release_root / "row_provenance.jsonl.gz"))
    source_pairs = []
    for index, (peptide, mhc, pair) in enumerate(zip(pep, allele, model_ab)):
        csv_row = index + 2
        identity = (
            embedded_identities[index]
            if embedded_identities is not None
            else sidecar.get((profile, level, csv_row))
        )
        if identity is None:
            raise ValueError(
                f"missing row provenance for {profile} Level {level} CSV row {csv_row}"
            )
        if identity[0] != peptide:
            raise ValueError(
                f"provenance peptide mismatch at {profile} Level {level} row {csv_row}"
            )
        raw_identity_mhc = identity[1]
        if raw_identity_mhc and raw_identity_mhc != str(allele_raw.iloc[index]).strip().upper():
            raise ValueError(
                f"provenance MHC label mismatch at {profile} Level {level} row {csv_row}"
            )
        sidecar_mhc = (
            normalize_mhc_identity(
                identity[1], species_hint=expected_species, class_hint=expected_class
            )
            if identity[1]
            else None
        )
        sidecar_canonical = (
            sidecar_mhc.canonical_full or sidecar_mhc.raw_label if sidecar_mhc else ""
        )
        if (
            sidecar_canonical
            and sidecar_canonical.strip().casefold() != str(mhc).strip().casefold()
        ):
            raise ValueError(f"provenance MHC mismatch at {profile} Level {level} row {csv_row}")
        alpha_cdr3, beta_cdr3 = _normalized_source_pair(level, pair, identity[2], identity[3])
        if not alpha_cdr3 or not beta_cdr3:
            raise ValueError(
                f"provenance lacks paired CDR3 at {profile} Level {level} row {index + 2}"
            )
        if level == "III" and pair != f"{alpha_cdr3}/{beta_cdr3}":
            raise ValueError(f"release CDR3 mismatch at {profile} Level III row {csv_row}")
        if level == "IV":
            if len(identity) < 6 or not identity[4] or not identity[5]:
                raise ValueError(f"provenance lacks Level IV domains at {profile} row {csv_row}")
            if pair != f"{identity[4]}/{identity[5]}":
                raise ValueError(
                    f"release variable-domain mismatch at {profile} Level IV row {csv_row}"
                )
        source_pairs.append(f"{alpha_cdr3}/{beta_cdr3}")
    frame = pd.DataFrame(
        {
            "pep": pep,
            "hla": hla,
            "hla.allele": allele,
            "ab": model_ab,
            "label": labels,
            "beta": beta,
            "cdr3_ab": source_pairs,
            "hla.allele.raw": allele_raw.astype(str),
            "mhc_identity_key": [result.two_field_identity or "" for result in parsed_mhc],
            "mhc_status": [result.status for result in parsed_mhc],
            "mhc_species": [result.species or "" for result in parsed_mhc],
            "mhc_class": [result.mhc_class or "" for result in parsed_mhc],
            "mhc_normalization_version": NORMALIZATION_VERSION,
        }
    )
    mhc_report = {
        "normalization_version": NORMALIZATION_VERSION,
        "input_rows": len(frame),
        "expected_species": expected_species or "unconstrained",
        "expected_class": expected_class or "unconstrained",
        "by_status": {},
        "excluded_rows": 0,
    }
    if frame.empty:
        # Keep an empty profile inspectable so pan-MHC can report a missing
        # domain explicitly; capability filtering on pandas' object-typed
        # empty masks raises before the caller can produce that report.
        frame.attrs["mhc_identity_report"] = mhc_report
        return frame
    status_counts = frame["mhc_status"].value_counts().to_dict()
    mhc_report["by_status"] = {str(key): int(value) for key, value in status_counts.items()}
    accepted_statuses = {"SINGLE_ALLELE", "PAIR_EXPLICIT", "DR_BETA_ONLY"}
    class_matches = [
        expected_class is None or result.mhc_class == expected_class for result in parsed_mhc
    ]
    species_matches = [
        expected_species is None or result.species == expected_species for result in parsed_mhc
    ]
    keep = [
        result.status in accepted_statuses and class_ok and species_ok
        for result, class_ok, species_ok in zip(parsed_mhc, class_matches, species_matches)
    ]
    mhc_report["excluded_rows"] = int(len(frame) - sum(keep))
    mhc_report["excluded_by_status"] = {}
    mhc_report["excluded_by_species"] = {}
    for result, class_ok, species_ok, raw_value in zip(
        parsed_mhc, class_matches, species_matches, allele_raw
    ):
        if result.status not in accepted_statuses or not class_ok or not species_ok:
            if result.status not in accepted_statuses:
                key = result.status
            elif not class_ok:
                key = f"CLASS_MISMATCH_{result.mhc_class or 'UNKNOWN'}"
            else:
                key = f"SPECIES_MISMATCH_{expected_species or 'UNKNOWN'}"
            mhc_report["excluded_by_status"][key] = mhc_report["excluded_by_status"].get(key, 0) + 1
            if not species_ok:
                unhinted = normalize_mhc_identity(raw_value)
                species_key = unhinted.species or "UNKNOWN"
                mhc_report["excluded_by_species"][species_key] = (
                    mhc_report["excluded_by_species"].get(species_key, 0) + 1
                )
    frame = frame.loc[keep].reset_index(drop=True)
    if frame.empty:
        frame.attrs["mhc_identity_report"] = mhc_report
        return frame
    if not (frame["label"] == 1).all():
        raise ValueError("merged release contains non-positive rows in trainer corpus")
    frame, audit, reasons = iw.apply_capability_filter(frame, inputs.capabilities(level, mhc_class))
    if len(audit):
        detail = {name: count for name, count in reasons.items() if count}
        raise ValueError(
            f"release profile {profile} Level {level} contains rows outside "
            f"the trainer capability contract: {detail}"
        )
    frame, _ = iw.deduplicate(frame)
    mhc_report["admitted_rows"] = len(frame)
    frame.attrs["mhc_identity_report"] = mhc_report
    return frame


def corpus_frame(
    corpus: str,
    level: str,
    hitph_root: Path,
    audit_dir: Path | None = None,
    *,
    paths: DatasetPaths | None = None,
    inputs: WorkspaceInputs | None = None,
) -> pd.DataFrame:
    """Read a positive corpus, apply backend length limits, and deduplicate by full input sequence."""
    paths = paths or DatasetPaths()
    inputs = inputs or WorkspaceInputs()
    if paths.release_root is not None and paths.release_profile is not None and corpus == "tph26":
        if paths.release_profile != "TPH_HiTPHplus_human_hla_i":
            raise ValueError(
                "human HLA-I increment requires release profile TPH_HiTPHplus_human_hla_i"
            )
        frame = load_release_corpus(
            release_root=paths.release_root,
            profile=paths.release_profile,
            level=level,
            inputs=inputs,
        )
    elif corpus == "hitph":
        frame = iw.load_hitph_corpus(hitph_root, level)
    elif corpus in SOURCE_CORPORA:
        if level != "III":
            raise ValueError(f"{corpus} is a level III split only")
        frame = pd.read_csv(
            paths.source_root / f"source_{corpus}_level3.csv",
            dtype=str,
            keep_default_na=False,
        )
        frame["label"] = frame["label"].astype(int)
    else:
        cutoff = {"tph25": "TPH_250630", "tph26": "TPH_260630"}[corpus]
        frame = iw.load_tph_corpus(paths.dataset_root / cutoff / "TPH_HiTPHplus_human_hla_i", level)
    # This corpus is human HLA-I, so the class I peptide window applies.
    frame, audit, _ = iw.apply_capability_filter(frame, inputs.capabilities(level))
    if audit_dir is not None:
        # The excluded rows used to be discarded here, leaving only counts that
        # the collection side could not trace back to source records.
        iw.write_capability_audit(
            audit, Path(audit_dir) / f"capability_excluded_{corpus}_level{level}.csv"
        )
    frame, _ = iw.deduplicate(frame)
    return frame


def _reference_for_hla(
    *,
    hitph_root: Path,
    paths: DatasetPaths,
    inputs: WorkspaceInputs,
) -> pd.DataFrame:
    """Use the active release as the allele-to-pseudo reference when present."""

    if paths.release_root is not None and paths.release_profile is not None:
        return load_release_corpus(
            release_root=paths.release_root,
            profile=paths.release_profile,
            level="III",
            inputs=inputs,
        )
    return iw.load_tph_corpus(paths.dataset_root / "TPH_260630/TPH_HiTPHplus_human_hla_i", "III")


def campaign_binders(
    level: str,
    hitph_root: Path,
    pool_frame: pd.DataFrame | None = None,
    *,
    paths: DatasetPaths | None = None,
    inputs: WorkspaceInputs | None = None,
    corpora: Sequence[str] | None = None,
) -> dict[str, set[str]]:
    """Every (peptide, TCR) this campaign documents as a binder, across corpora.

    The screen a fixed benchmark draws against cannot be one corpus's, or a pair
    that is a documented positive in a corpus the benchmark is not built from
    gets handed to that corpus's model as a negative.  Level IV has no source
    splits, so only the three time-cut corpora contribute there.
    """

    binders: dict[str, set[str]] = {}
    for corpus in tuple(corpora or CORPORA):
        if level != "III" and corpus in SOURCE_CORPORA:
            continue
        frame = corpus_frame(corpus, level, hitph_root, paths=paths, inputs=inputs)
        if pool_frame is not None:
            binders = iw.expand_blacklist_by_group(binders, [frame], pool_frame)
        for pep, group in frame[frame["label"].astype(int) == 1].groupby("pep")["ab"]:
            binders.setdefault(str(pep), set()).update(map(str, group))
    return binders


def build_targets(
    level: str,
    *,
    hitph_root: Path,
    seed: int,
    out_dir: Path,
    eval_negatives_per_positive: int = 1,
    target_names: tuple[str, ...] = TARGETS,
    paths: DatasetPaths | None = None,
    inputs: WorkspaceInputs | None = None,
    corpora: Sequence[str] | None = None,
) -> dict[str, pd.DataFrame]:
    """Build selected evaluation sets using the shared TPH26 holdout protocol."""

    unknown = set(target_names) - set(TARGETS)
    if unknown or not target_names:
        raise ValueError(f"invalid evaluation targets: {target_names}")

    reference = corpus_frame("tph26", level, hitph_root, paths=paths, inputs=inputs)
    rng = iw.np.random.RandomState(seed)

    targets = {}
    clustered_report = None
    hitph_peptides, overlap = set(), set()
    if set(target_names) - NATIVE_LABEL_TARGETS:
        clustered_peptides, clustered_report = iw.select_unseen_clustered(reference, seed=seed)
        hitph_peptides = iw.select_unseen_hitph(reference, seed=seed)
        overlap = clustered_peptides & hitph_peptides
        if overlap:
            # the two unseen rules must stay disjoint or a peptide would be held out
            # of one model and reported by the other
            hitph_peptides = hitph_peptides - overlap

        held_out = clustered_peptides | hitph_peptides
        remainder = reference[~reference["pep"].isin(held_out)].reset_index(drop=True)
        order = rng.permutation(len(remainder))
        test_rows = remainder.iloc[order[: int(len(remainder) * 0.1)]].reset_index(drop=True)

        targets = {
            "test26": test_rows,
            "unseen26_clustered": reference[reference["pep"].isin(clustered_peptides)].reset_index(
                drop=True
            ),
            "unseen26_hitph": reference[reference["pep"].isin(hitph_peptides)].reset_index(
                drop=True
            ),
        }
    for name in target_names:
        if name in NATIVE_LABEL_TARGETS:
            targets[name] = load_immrep(
                level, name, hitph_root=hitph_root, paths=paths, inputs=inputs
            )
    targets = {name: targets[name] for name in target_names}
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, frame in targets.items():
        frame.to_csv(out_dir / f"{name}.csv", index=False)
    build_benchmarks(
        targets,
        level=level,
        hitph_root=hitph_root,
        reference=reference,
        seed=seed,
        out_dir=out_dir,
        negatives_per_positive=eval_negatives_per_positive,
        paths=paths,
        inputs=inputs,
        corpora=corpora,
    )
    (out_dir / "targets_report.json").write_text(
        json.dumps(
            {
                "level": level,
                "seed": seed,
                "reference_corpus_rows": len(reference),
                "clustered_rule": clustered_report,
                "hitph_rule_peptides": len(hitph_peptides),
                "disjoint_overlap_removed": len(overlap),
                "rows": {name: len(frame) for name, frame in targets.items()},
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    return targets


def benchmark_path(out_dir: Path, name: str) -> Path:
    return Path(out_dir) / f"benchmark_{name}.csv"


def build_benchmarks(
    targets: dict[str, pd.DataFrame],
    *,
    level: str,
    hitph_root: Path,
    reference: pd.DataFrame,
    seed: int,
    out_dir: Path,
    negatives_per_positive: int = 1,
    paths: DatasetPaths | None = None,
    inputs: WorkspaceInputs | None = None,
    corpora: Sequence[str] | None = None,
) -> dict[str, dict[str, Any]]:
    """Materialise each target's evaluation file once, for every corpus to share."""

    pool = sorted(set(reference["ab"].astype(str)))
    beta_by_ab = dict(zip(reference["ab"].astype(str), reference["beta"].astype(str)))
    needs_negatives = bool(set(targets) - NATIVE_LABEL_TARGETS)
    binders = (
        campaign_binders(level, hitph_root, reference, paths=paths, inputs=inputs, corpora=corpora)
        if needs_negatives
        else {}
    )
    reports: dict[str, dict[str, Any]] = {}
    for name, frame in targets.items():
        benchmark, report = iw.build_fixed_benchmark(
            frame,
            target_name=name,
            pool=pool,
            known_binders=binders,
            seed=seed,
            target_has_native_labels=name in NATIVE_LABEL_TARGETS,
            beta_by_ab=beta_by_ab,
            pool_frame=reference,
            negatives_per_positive=negatives_per_positive,
        )
        benchmark.to_csv(benchmark_path(out_dir, name), index=False)
        reports[name] = report
    (out_dir / "benchmarks_report.json").write_text(
        json.dumps(
            {
                "level": level,
                "seed": seed,
                "reference_corpus": "tph26",
                "reference_pool_tcrs": len(pool),
                "blacklist_corpora": [
                    c
                    for c in tuple(corpora or CORPORA)
                    if needs_negatives and (level == "III" or c not in SOURCE_CORPORA)
                ],
                "blacklist_peptides": len(binders),
                "targets": reports,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    return reports


def load_benchmark(out_dir: Path, name: str) -> pd.DataFrame:
    frame = pd.read_csv(benchmark_path(out_dir, name), dtype=str, keep_default_na=False)
    frame["label"] = frame["label"].astype(int)
    return frame


def reconstruct_vseq(data: str, vgene_start: int = -30, jgene_end: int = -5) -> str:
    """Hi-TpH's own variable-domain reconstruction, copied verbatim.

    Input is "vgene_seq-cdr3-jgene_seq".  The CDR3's first residues are located
    in the V gene's tail and its last residue in the J gene's head, and the three
    pieces are spliced there.  Reproduced rather than imported because the repro
    tree ships the data but not data_preprocess/utils.py, and Hi-TpH is read-only.
    """

    vgene_seq, cdr3, jgene_seq = data.split("-")[:3]
    vgene_seq1, vgene_seq2 = vgene_seq[:vgene_start], vgene_seq[vgene_start:]
    jgene_seq1, jgene_seq2 = jgene_seq[:jgene_end], jgene_seq[jgene_end:]

    cdr3_start = cdr3[:2]
    vgene_seq_end = vgene_seq2.rfind(cdr3_start)
    if vgene_seq_end == -1:
        cdr3_start = cdr3[:1]
        vgene_seq_end = vgene_seq2.rfind(cdr3_start)

    cdr3_end = cdr3[-1:]
    jgene_seq_start = jgene_seq1.rfind(cdr3_end) + len(cdr3_end)

    if (vgene_seq_end != -1) and (jgene_seq_start != (-1 + len(cdr3_end))):
        return (
            vgene_seq1
            + vgene_seq2[:vgene_seq_end]
            + cdr3
            + jgene_seq1[jgene_seq_start:]
            + jgene_seq2
        )
    return "(UNK)"


def load_immrep(
    level: str,
    name: str,
    *,
    hitph_root: Path,
    paths: DatasetPaths | None = None,
    inputs: WorkspaceInputs | None = None,
) -> pd.DataFrame:
    """Load an IMMREP benchmark in the Hi-TpH column contract for this level."""

    paths = paths or DatasetPaths()
    inputs = inputs or WorkspaceInputs()
    if name == "immrep23":
        from exp.trainer.data.evaluation_datasets import (
            hla_short_map_from_level3,
        )

        raw = pd.read_csv(paths.immrep23_source, dtype=str, keep_default_na=False)
        # The extended columns carry the leading C and trailing F/W, which is the
        # form the corpus stores; the bare columns are what Hi-TpH kept and are
        # what stopped subtraction from matching.
        alpha = raw["CDR3a_extended"].str.strip().str.upper()
        beta_chain = raw["CDR3b_extended"].str.strip().str.upper()
        allele = "HLA-" + raw["HLA"].str.strip().str.upper()
        reference = _reference_for_hla(hitph_root=hitph_root, paths=paths, inputs=inputs)
        short_by_allele = hla_short_map_from_level3(reference)
        hla = allele.map(short_by_allele).fillna("")
        frame = pd.DataFrame(
            {
                "pep": raw["Peptide"].str.strip().str.upper(),
                "hla": hla,
                "hla.allele": allele,
                "ab": alpha + "/" + beta_chain,
                "label": pd.to_numeric(raw["Label"]).astype(int),
                "beta": beta_chain,
                "cdr3_ab": alpha + "/" + beta_chain,
                "source_id": raw["ID"].astype(str).str.strip(),
            }
        )
        missing = int((frame["hla"] == "").sum())
        if missing:
            raise RuntimeError(
                f"{missing} IMMREP23 rows have no 34-aa pseudo-sequence for their allele"
            )
        if level == "IV":
            # Level IV trains on variable domains, so the CDR3 pair is replaced by
            # the domain Hi-TpH's own notebook reconstructs from the V and J genes.
            gene_seq = json.loads(
                (hitph_root / "data" / "tcr_gene2seq.json").read_text(encoding="utf-8")
            )

            def gene(column: str) -> pd.Series:
                return raw[column].map(lambda g: gene_seq[g]["amino acid sequence"])

            alpha_domain = [
                reconstruct_vseq(f"{v}-{c}-{j}") for v, c, j in zip(gene("Va"), alpha, gene("Ja"))
            ]
            beta_domain = [
                reconstruct_vseq(f"{v}-{c}-{j}")
                for v, c, j in zip(gene("Vb"), beta_chain, gene("Jb"))
            ]
            frame["ab"] = pd.Series(alpha_domain) + "/" + pd.Series(beta_domain)
            frame["beta"] = pd.Series(beta_domain)
            unresolved = int(frame["ab"].str.contains("(UNK)", regex=False).sum())
            if unresolved:
                raise RuntimeError(
                    f"{unresolved} IMMREP23 rows could not have a variable domain rebuilt"
                )
    else:
        from exp.trainer.data.evaluation_datasets import (
            hla_short_map_from_level3,
            load_immrep25_level3,
        )

        reference = _reference_for_hla(hitph_root=hitph_root, paths=paths, inputs=inputs)
        raw, exclusions, _ = load_immrep25_level3(
            paths.immrep25_source,
            hla_short_by_allele=hla_short_map_from_level3(reference.rename(columns={"pep": "pep"})),
            peptide_max_length=inputs.pep_max_len,
            hla_max_length=34,
            cdr3_max_length=inputs.cdr3_max_len,
        )
        if len(exclusions):
            raise ValueError(
                f"IMMREP25: {len(exclusions)} fixed benchmark rows cannot fit the configured input settings"
            )
        frame = raw[iw.LEVEL_COLUMNS].copy()
        frame["cdr3_ab"] = frame["ab"]
        if level == "IV":
            # the release ships trimmed variable domains alongside the CDR3s, so
            # Level IV reads those columns instead of the CDR3 pair
            # hla_trimmed in the release is 175 aa, not the 34-aa pseudo-sequence the
            # backend expects, so the HLA fields come from the vetted Level III frame
            source = pd.read_csv(paths.immrep25_source, sep="\t", dtype=str, keep_default_na=False)
            cdr3_key = (
                source["tcra_cdr3"].str.strip().str.upper()
                + "/"
                + source["tcrb_cdr3"].str.strip().str.upper()
            )
            hla_by_key = {
                (pep, ab): (hla, allele)
                for pep, ab, hla, allele in zip(
                    frame["pep"], frame["ab"], frame["hla"], frame["hla.allele"]
                )
            }
            resolved = [
                hla_by_key.get((pep, key), ("", ""))
                for pep, key in zip(source["peptide"].str.strip().str.upper(), cdr3_key)
            ]
            alpha = source["tcra_trimmed"].str.strip().str.upper()
            beta = source["tcrb_trimmed"].str.strip().str.upper()
            frame = pd.DataFrame(
                {
                    "pep": source["peptide"].str.strip().str.upper(),
                    "hla": [hla for hla, _ in resolved],
                    "hla.allele": [allele for _, allele in resolved],
                    "ab": alpha + "/" + beta,
                    "label": pd.to_numeric(source["label"]).astype(int),
                    "beta": beta,
                    "cdr3_ab": cdr3_key,
                }
            )
            frame = frame[frame["hla"].str.len() > 0].reset_index(drop=True)
    chains = frame["ab"].str.split("/")
    oversized = frame["pep"].str.len().gt(inputs.pep_max_len) | chains.map(
        lambda parts: any(len(chain) > inputs.chain_width(level) for chain in parts)
    )
    if oversized.any():
        raise ValueError(
            f"{name} Level {level}: {int(oversized.sum())} fixed benchmark rows exceed configured input widths"
        )
    return frame.reset_index(drop=True)


def prepare(args: argparse.Namespace) -> dict[str, Any]:
    """Prepare fixed evaluation splits and corpus workspaces without loading models or launching training."""
    from .pair_identity import SPLIT_PROTOCOL, require_current_workspace

    paths = DatasetPaths.from_args(args)
    inputs = WorkspaceInputs.from_args(args)
    dataset_paths = {**paths.to_dict(), "hitph_root": str(args.hitph_root)}
    validate_workspace_configuration(args.workspace_root, inputs, dataset_paths)
    # Check before rebuilding targets, so old training and evaluation files cannot mix.
    for existing in args.workspace_root.glob("*/workspace_report.json"):
        require_current_workspace(existing)
    report: dict[str, Any] = {
        "levels": {},
        "corpora": list(getattr(args, "corpora", None) or CORPORA),
        "split_protocol": SPLIT_PROTOCOL,
        "input_settings": inputs.to_dict(),
        "dataset_paths": dataset_paths,
    }
    selected_corpora = tuple(getattr(args, "corpora", None) or CORPORA)
    for level in args.levels or LEVELS:
        target_dir = args.workspace_root / f"targets/level{level}"
        # Use a fixed split seed separate from the training seed so repeated runs
        # are evaluated on identical unseen-epitope and test26 holdout sets.
        targets = build_targets(
            level,
            hitph_root=args.hitph_root,
            seed=args.seed if getattr(args, "target_seed", None) is None else args.target_seed,
            out_dir=target_dir,
            eval_negatives_per_positive=getattr(args, "eval_negatives_per_positive", 1),
            target_names=tuple(getattr(args, "targets", None) or TARGETS),
            paths=paths,
            inputs=inputs,
            corpora=selected_corpora,
        )
        benchmark_reports = json.loads(
            (target_dir / "benchmarks_report.json").read_text(encoding="utf-8")
        )["targets"]
        report["levels"][level] = {name: len(frame) for name, frame in targets.items()}
        # --corpora used to filter only execute(), so a selective prepare still
        # built every corpus's workspaces.
        for corpus in args.corpora or CORPORA:
            # Source-ablation corpora only have Level III splits; skip Level IV explicitly.
            if level != "III" and corpus in SOURCE_CORPORA:
                continue
            frame = corpus_frame(corpus, level, args.hitph_root, paths=paths, inputs=inputs)
            for target_name, target in targets.items():
                run_id = f"{corpus}-level{level}-{target_name}"
                out_dir = args.workspace_root / run_id
                if (out_dir / "workspace_report.json").is_file():
                    continue
                iw.build_workspace(
                    corpus=frame,
                    target=target,
                    target_name=target_name,
                    subtraction="peptide"
                    if target_name in PEPTIDE_SUBTRACTION_TARGETS
                    else "exact_pair",
                    level=level,
                    out_dir=out_dir,
                    seed=args.seed,
                    benchmark=load_benchmark(target_dir, target_name),
                    benchmark_report=benchmark_reports[target_name],
                    grouping=getattr(args, "split_grouping", "random"),
                    split_seed=getattr(args, "split_seed", None),
                    inputs=inputs,
                )
                print(f"prepared {run_id}", flush=True)
    (args.workspace_root / "prepare_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return report
