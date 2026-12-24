"""Build the four pan-MHC domains and the eleven training combinations.

Each combination uses peptide 13 (class I only) or 30 (includes class II),
MHC 34, and CDR3 alpha/beta 28 each: 103 or 120 residues.  Class I fills the MHC slot with the heavy-chain
pseudo-sequence, class II with 15 alpha and 19 beta residues, so a single model
reads all four domains without a per-class input format.

Each of the eleven models trains on the union of its own domains but always has
all four domains' held-out peptides removed, so one frozen evaluation set serves
every model and the columns of the 11x4 matrix stay comparable.
"""

from __future__ import annotations

import json
from itertools import combinations
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from exp.trainer.data import increment_workspaces as iw
from exp.trainer.data.pair_identity import (
    SPLIT_PROTOCOL,
    expand_blacklist_by_group,
    potential_pair_keys,
)
from core_engine.trainer import mhc_pseudosequence as mp
from core_engine.trainer.input_settings import WorkspaceInputs

DOMAINS = ("human_I", "human_II", "nonhuman_I", "nonhuman_II")


def domain_mhc_class(domain: str) -> str:
    """MHC class of a domain, read off its name rather than kept in a table."""

    return "II" if domain.endswith("_II") else "I"


def combination_peptide_max(domains: tuple[str, ...], inputs: WorkspaceInputs | None = None) -> int:
    """Peptide field width for one training combination.

    A combination is trained as one model, so its peptide field has to fit the
    longest epitope any of its domains carries: class II needs 30, class I only
    13.  Taking the widest domain rather than a fixed 30 keeps a class I only
    model on the same input contract as the human HLA-I line, which is what
    makes the two comparable; using 30 everywhere quietly gave the pan-MHC
    human_I model a different contract from the increment experiment's.
    """

    classes = {domain_mhc_class(domain) for domain in domains}
    return (inputs or WorkspaceInputs()).peptide_width("II" if "II" in classes else "I")


DOMAIN_SLICES = {
    "human_I": ("TPH_HiTPHplus_human_hla_i", "hla.allele"),
    "human_II": ("TPH_human_hla_ii", "hla.allele"),
    "nonhuman_I": ("TPH_mouse_mhc_i", "mhc.allele"),
    "nonhuman_II": ("TPH_mouse_mhc_ii", "mhc.allele"),
}
PEPTIDE_MAX = 30
CHAIN_MAX = iw.CapabilityCaps.for_level("III").chain_max


def training_combinations(domains: Sequence[str] | None = None) -> list[tuple[str, ...]]:
    """Four single domains, six pairs, and the joint model."""

    selected = tuple(domains or DOMAINS)
    if not selected:
        raise ValueError("pan-MHC requires at least one non-empty domain")
    return [(d,) for d in selected] + list(combinations(selected, 2)) + [selected]


def combination_name(domains: tuple[str, ...], universe: Sequence[str] | None = None) -> str:
    selected = tuple(universe or DOMAINS)
    if len(domains) == len(selected):
        return "all_four" if len(selected) == 4 else "all_active"
    return "+".join(domains)


def load_domain(
    domain: str,
    *,
    dataset_root: Path,
    table: dict[str, str],
    audit_dir: Path | None = None,
    inputs: WorkspaceInputs | None = None,
    release_root: Path | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load one domain and put its 34-residue MHC pseudo-sequence in the hla slot."""

    slice_name, allele_column = DOMAIN_SLICES[domain]
    if release_root is not None:
        # Release CSVs already contain vetted MHC sequences.  Keep those values
        # and the row-local source CDR3 identity; do not resolve them again from
        # the legacy pseudo-sequence tables.
        from . import increment as inc

        if domain == "human_I":
            profiles = ("TPH_HiTPHplus_human_hla_i",)
        elif domain == "human_II":
            profiles = ("TPH_human_hla_ii",)
        elif domain == "nonhuman_I":
            profiles = ("TPH_mouse_mhc_i", "TPH_other_mhc_i")
        else:
            profiles = ("TPH_mouse_mhc_ii", "TPH_other_mhc_ii")
        parts = [
            inc.load_release_corpus(
                release_root=release_root,
                profile=profile,
                level="III",
                inputs=inputs or WorkspaceInputs(),
                mhc_class=domain_mhc_class(domain),
            )
            for profile in profiles
        ]
        kept = pd.concat(parts, ignore_index=True)
        kept, _ = iw.deduplicate(kept)
        kept["domain"] = domain
        report = {
            "domain": domain,
            "mhc_class": domain_mhc_class(domain),
            "source": [str(release_root / profile) for profile in profiles],
            "source_profiles": list(profiles),
            "input_rows": len(kept),
            "mhc_unresolved_rows": 0,
            "capability_excluded": {},
            "output_rows": len(kept),
            "capability_audit_rows": 0,
            "unique_alleles": int(kept["hla.allele"].nunique()),
            "pseudosequence_methods": {"release_vetted": len(kept)},
        }
        return kept, report
    path = next((dataset_root / slice_name).glob("*level-III.csv"))
    raw = pd.read_csv(path, dtype=str, keep_default_na=False)
    alpha = raw["alpha.cdr3"].str.strip().str.upper()
    beta = raw["beta.cdr3"].str.strip().str.upper()

    resolutions = {a: mp.resolve(a, table) for a in raw[allele_column].unique()}
    pseudo = raw[allele_column].map(lambda a: resolutions[a].sequence if resolutions[a] else "")
    method = raw[allele_column].map(
        lambda a: resolutions[a].method if resolutions[a] else "unresolved"
    )

    frame = pd.DataFrame(
        {
            "pep": iw._training_peptide(raw),
            "hla": pseudo,
            "hla.allele": raw[allele_column].str.strip().str.upper(),
            "ab": alpha + "/" + beta,
            "cdr3_ab": alpha + "/" + beta,
            "label": 1,
            "beta": beta,
            "domain": domain,
        }
    )
    unresolved = int((method == "unresolved").sum())
    frame = frame[method != "unresolved"].reset_index(drop=True)

    # The four domains used to share one 30-residue peptide cap, which is right
    # for class II and wrong for class I: it let the class I screening peptides
    # (the KRAS 24-mers and friends) into human_I training while the human
    # HLA-I line, capped at 13, dropped them.  The cap now follows the domain.
    caps = (inputs or WorkspaceInputs()).capabilities("III", domain_mhc_class(domain))
    kept, audit, reasons = iw.apply_capability_filter(frame.drop(columns=["domain"]), caps)
    kept["domain"] = domain
    kept, dedup = iw.deduplicate(kept)
    report = {
        "domain": domain,
        "mhc_class": domain_mhc_class(domain),
        "peptide_max": caps.peptide_max,
        "peptide_min": caps.peptide_min,
        "source": str(path),
        "input_rows": len(raw),
        "mhc_unresolved_rows": unresolved,
        "capability_excluded": {k: v for k, v in reasons.items() if v},
        "output_rows": len(kept),
        "capability_audit_rows": int(len(audit)),
        "unique_alleles": int(raw[allele_column].nunique()),
        "pseudosequence_methods": {m: int(c) for m, c in method.value_counts().items()},
    }
    if audit_dir is not None:
        report["capability_audit"] = iw.write_capability_audit(
            audit, Path(audit_dir) / f"capability_excluded_{domain}.csv"
        )
    return kept, report


def build_evaluation_sets(
    domain_frames: dict[str, pd.DataFrame], *, seed: int
) -> tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame], dict[str, Any]]:
    """Two frozen evaluation sets per domain, built once for all eleven models.

    ``unseen`` follows Hi-TpH's rule of 100 peptides drawn from the low-frequency
    tail; it answers the new-epitope question but lands at only a few hundred
    rows per domain.  ``test`` is a pair holdout over the remaining peptides,
    which is large enough that a 0.03 difference between models is readable
    rather than sampling noise.
    """

    unseen, clustered, test, report = {}, {}, {}, {}
    rng = np.random.RandomState(seed)
    for domain, frame in domain_frames.items():
        peptides = iw.select_unseen_hitph(
            frame, seed=seed, peptide_count=100, long_tail_fraction=0.8
        )
        unseen[domain] = frame[frame["pep"].isin(peptides)].reset_index(drop=True)
        remainder = frame[~frame["pep"].isin(peptides)].reset_index(drop=True)
        order = rng.permutation(len(remainder))
        test[domain] = remainder.iloc[order[: max(100, int(len(remainder) * 0.1))]].reset_index(
            drop=True
        )
        # the clustered rule needs the whole frame, so it is computed before the pair holdout below
        cluster_peps, cluster_detail = iw.select_unseen_clustered(
            frame, seed=seed, threshold=2, target_rows=max(200, int(len(frame) * 0.02))
        )
        cluster_peps -= peptides
        clustered[domain] = frame[frame["pep"].isin(cluster_peps)].reset_index(drop=True)
        distances = iw.minimum_edit_distance_to(unseen[domain]["pep"], remainder["pep"])
        histogram: dict[str, int] = {}
        for pep, distance in distances.items():
            bucket = f"distance_{distance}" if distance <= 5 else "distance_gt5"
            histogram[bucket] = histogram.get(bucket, 0) + int((unseen[domain]["pep"] == pep).sum())
        report[domain] = {
            "unseen_rule": "hitph_100_peptides_from_low_frequency_80pct_tail",
            "unseen_peptides": len(peptides),
            "unseen_rows": len(unseen[domain]),
            "unseen_min_edit_distance_rows": dict(sorted(histogram.items())),
            "test_rule": "pair_holdout_10pct_of_remaining_peptides",
            "test_rows": len(test[domain]),
            "clustered_rule": cluster_detail,
            "clustered_rows": len(clustered[domain]),
        }
    return {"unseen_hitph": unseen, "unseen_clustered": clustered, "test": test}, report


def build_domain_benchmarks(
    domain_frames: dict[str, pd.DataFrame],
    evaluation_sets: dict[str, dict[str, pd.DataFrame]],
    *,
    seed: int,
) -> tuple[dict[str, pd.DataFrame], dict[str, Any]]:
    """One benchmark per (domain, regime), shared by all eleven combinations.

    Built inside build_combination_workspace, the negatives came from that
    combination's own train split, and from ``combined_pool`` whenever the
    combination held no rows of the domain being evaluated.  So ``human_I``
    scored the nonhuman_I cells against human TCRs while ``nonhuman_I`` scored
    the same cells against nonhuman ones -- the matrix compared eleven models on
    twelve cells that were not twelve fixed cells.

    The pool is the whole domain frame, which keeps the biological constraint
    the per-combination pools were there for (a negative stays inside the
    species and MHC class of its positive) without tying it to a training split.
    """

    binders: dict[str, set[str]] = {}
    for frame in domain_frames.values():
        for pep, group in frame.groupby("pep")["ab"]:
            binders.setdefault(str(pep), set()).update(map(str, group))

    benchmarks: dict[str, pd.DataFrame] = {}
    checks: dict[str, Any] = {}
    for domain, sets in evaluation_sets.items():
        pool = sorted(set(domain_frames[domain]["ab"].astype(str)))
        beta_by_ab = dict(
            zip(
                domain_frames[domain]["ab"].astype(str),
                domain_frames[domain]["beta"].astype(str),
            )
        )
        cdr3_by_ab = iw.source_cdr3_representatives(domain_frames[domain])
        for regime, positives in sets.items():
            from .fixed_splits import deduplicate_evaluation

            positives = positives.copy()
            if "cdr3_ab" not in positives.columns:
                positives["cdr3_ab"] = positives["ab"].astype(str).str.strip().str.upper()
            positives, _ = deduplicate_evaluation(positives)
            eval_known = iw.with_own_positives(binders, positives)
            positive_only = (
                positives[positives["label"].astype(int) == 1]
                if "label" in positives.columns
                else positives
            )
            eval_known = expand_blacklist_by_group(
                eval_known,
                [*domain_frames.values(), positive_only],
                domain_frames[domain],
            )
            negatives = iw.materialize_negatives(
                positives,
                pool=pool,
                blacklist=eval_known,
                seed=seed,
                beta_by_ab=beta_by_ab,
                cdr3_by_ab=cdr3_by_ab,
            )
            benchmark = pd.concat(
                [positives[[*iw.LEVEL_COLUMNS, "cdr3_ab"]], negatives], ignore_index=True
            )
            benchmark, benchmark_dedup = deduplicate_evaluation(benchmark)
            cell = f"{domain}_{regime}"
            benchmarks[cell] = benchmark
            checks[cell] = {
                "rows": int(len(benchmark)),
                "candidate_pool_scope": f"deduplicated ab column of the whole {domain} frame",
                "candidate_tcr_count": len(pool),
                "evaluation_group_deduplication": benchmark_dedup,
                "negative_source_cdr3_policy": (
                    "first source row per model ab as representative; never inferred from Level IV domain"
                ),
                "evaluation_blacklist_scope": "documented binders of all four domains, plus this cell's own positives",
                **iw.evaluation_set_checks(benchmark, eval_known),
            }
    return benchmarks, checks


def write_benchmark_dir(benchmark: pd.DataFrame, pool: Sequence[str], stage: Path) -> None:
    """Lay one cell out the way Hi-TpH's loader expects a --data_path."""

    stage.mkdir(parents=True, exist_ok=True)
    for name in (
        "train_data_fold0.csv",
        "valid_data_fold0.csv",
        "test_data_fold0.csv",
        "unseen_data.csv",
    ):
        columns = [*iw.LEVEL_COLUMNS]
        if "cdr3_ab" in benchmark.columns:
            columns.append("cdr3_ab")
        benchmark[columns].to_csv(stage / name, index=False)
    width = max((len(v) for v in pool), default=1)
    np.save(
        stage / "tcr2candidates_pools.npy",
        np.asarray(list(pool), dtype=f"<U{width}"),
        allow_pickle=False,
    )


def build_combination_workspace(
    domains: tuple[str, ...],
    *,
    domain_frames: dict[str, pd.DataFrame],
    evaluation_sets: dict[str, dict[str, pd.DataFrame]],
    benchmarks: dict[str, pd.DataFrame],
    benchmark_checks: dict[str, Any],
    out_dir: Path,
    seed: int,
    inputs: WorkspaceInputs | None = None,
) -> dict[str, Any]:
    """One training workspace, staged against the shared per-domain benchmarks."""

    inputs = inputs or WorkspaceInputs()
    level3 = out_dir / "level3"
    level3.mkdir(parents=True, exist_ok=True)
    # every model loses all four domains' evaluation rows, so the columns compare
    held_out_peptides = {
        pep
        for sets in evaluation_sets.values()
        for regime in ("unseen_hitph", "unseen_clustered")
        for pep in sets[regime]["pep"]
    }
    held_out_pairs = {
        key for sets in evaluation_sets.values() for key in potential_pair_keys(sets["test"])
    }

    parts = []
    for domain in domains:
        frame = domain_frames[domain]
        frame = frame[~frame["pep"].isin(held_out_peptides)]
        keep = [k not in held_out_pairs for k in potential_pair_keys(frame)]
        parts.append(frame[keep])
    corpus = pd.concat(parts, ignore_index=True)
    train, valid = iw.split_train_valid(corpus, seed, grouping="pair_stratified")

    combined_pool = sorted(set(train["ab"]))
    width = max((len(v) for v in combined_pool), default=1)
    np.save(
        level3 / "tcr2candidates_pools.npy",
        np.asarray(combined_pool, dtype=f"<U{width}"),
        allow_pickle=False,
    )

    columns = [*iw.LEVEL_COLUMNS, "cdr3_ab"]
    train[columns].to_csv(level3 / "train_data_fold0.csv", index=False)
    valid[columns].to_csv(level3 / "valid_data_fold0.csv", index=False)
    train[columns].to_csv(level3 / "filtered_train_data_fold0.csv", index=False)
    valid[columns].to_csv(level3 / "filtered_valid_data_fold0.csv", index=False)
    exact_blacklist = pd.concat([train[["pep", "ab"]], valid[["pep", "ab"]]]).drop_duplicates()
    known = {str(pep): set(map(str, group)) for pep, group in exact_blacklist.groupby("pep")["ab"]}
    heldout_frames = [frame for sets in evaluation_sets.values() for frame in sets.values()]
    expanded = expand_blacklist_by_group(known, [train, valid, *heldout_frames], train)
    pd.DataFrame(
        [(pep, ab) for pep, values in expanded.items() for ab in sorted(values)],
        columns=["pep", "ab"],
    ).to_csv(out_dir / iw.BLACKLIST_FILENAME, index=False)

    # Hi-TpH's loader always opens a test file from the training directory; the
    # real per-domain evaluation happens in the staged eval_* directories, so this
    # copy only keeps the loader satisfied and never drives model selection.
    pooled = pd.concat([sets["test"] for sets in evaluation_sets.values()], ignore_index=True)
    pooled[columns].to_csv(level3 / "test_data_fold0.csv", index=False)
    pooled[columns].to_csv(level3 / "unseen_data.csv", index=False)

    for cell, benchmark in benchmarks.items():
        write_benchmark_dir(benchmark, combined_pool, out_dir / f"eval_{cell}" / "level3")

    report = {
        "run_name": combination_name(domains),
        "train_domains": list(domains),
        "train_rows": len(train),
        "valid_rows": len(valid),
        "rows_by_domain": {d: int((train["domain"] == d).sum()) for d in domains},
        "candidate_tcr_count": len(combined_pool),
        "held_out_peptides": len(held_out_peptides),
        "evaluation_checks": benchmark_checks,
        "peptide_max": combination_peptide_max(domains, inputs),
        "input_settings": inputs.to_dict(),
        "split_protocol": SPLIT_PROTOCOL,
        "input_contract": (
            f"peptide {combination_peptide_max(domains, inputs)} + MHC 34 + "
            f"CDR3a {inputs.cdr3_max_len} + CDR3b {inputs.cdr3_max_len} = "
            f"{combination_peptide_max(domains, inputs) + 34 + 2 * inputs.cdr3_max_len}"
        ),
    }
    (out_dir / "workspace_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return report
