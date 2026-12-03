"""Contract tests for fixed evaluation benchmarks and negative-pair sampling.

* Training and validation splits sample negatives against a blacklist of
  documented positive pairs from the training candidate receptor pool.
* Materialized evaluation benchmarks are constructed once per (level, target)
  from the reference receptor pool and screened against documented binders so
  every training set is evaluated on identical positive and negative pairs.
"""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import pandas as pd

from core_engine.trainer.data import increment_workspaces as iw
from core_engine.trainer.native.datasets import NegativeSampler, load_blacklist


LETTERS = "ACDEFGHIKLMNPQRSTVWY"
HLA = "A" * 34


def _tag(index: int) -> str:
    return LETTERS[index % 20] + LETTERS[(index // 20) % 20]


def corpus(count: int, *, start: int = 0, peptides: int = 6) -> pd.DataFrame:
    rows = []
    for index in range(start, start + count):
        alpha = f"CA{_tag(index)}FF"
        beta = f"CASS{_tag(index)}QYF"
        rows.append(
            {
                "pep": f"KLGGA{_tag(index % peptides)}AK",
                "hla": HLA,
                "hla.allele": "HLA-A*11:01",
                "ab": f"{alpha}/{beta}",
                "label": 1,
                "beta": beta,
            }
        )
    return pd.DataFrame(rows, columns=iw.LEVEL_COLUMNS)


def build(
    tmp_path: Path,
    *,
    native_labels: bool = False,
    corpus_rows: int = 240,
    negatives_per_positive: int = 1,
) -> tuple[dict, Path, pd.DataFrame]:
    """One workspace over ``corpus_rows``, scored on the shared benchmark.

    ``reference`` is deliberately wider than the corpus so the benchmark's pool
    contains TCRs this workspace never trains on -- that is the whole point of
    building it outside the corpus.
    """

    reference = corpus(400)
    whole = corpus(corpus_rows)
    target = reference.iloc[:24].reset_index(drop=True)
    binders = {str(pep): set(map(str, group)) for pep, group in reference.groupby("pep")["ab"]}
    benchmark, benchmark_report = iw.build_fixed_benchmark(
        target,
        target_name="target",
        pool=sorted(set(reference["ab"].astype(str))),
        pool_frame=reference,
        known_binders=binders,
        seed=42,
        target_has_native_labels=native_labels,
        beta_by_ab=dict(zip(reference["ab"].astype(str), reference["beta"].astype(str))),
        negatives_per_positive=negatives_per_positive,
    )
    out_dir = tmp_path / "ws"
    report = iw.build_workspace(
        corpus=whole,
        target=target,
        target_name="target",
        subtraction="exact_pair",
        level="III",
        out_dir=out_dir,
        seed=42,
        benchmark=benchmark,
        benchmark_report=benchmark_report,
    )
    return report, out_dir, target


def _frames(out_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    level = out_dir / "level3"
    return (
        pd.read_csv(level / "train_data_fold0.csv"),
        pd.read_csv(level / "valid_data_fold0.csv"),
        pd.read_csv(level / "test_data_fold0.csv"),
    )


def test_pool_is_the_deduplicated_train_ab_column(tmp_path: Path) -> None:
    report, out_dir, _ = build(tmp_path)
    train, _, _ = _frames(out_dir)
    pool = np.load(out_dir / "level3" / "tcr2candidates_pools.npy", allow_pickle=False).tolist()
    assert set(map(str, pool)) == set(train["ab"].astype(str))
    assert len(pool) == train["ab"].nunique()
    assert report["candidate_tcr_count"] == len(pool)


def test_training_blacklist_is_train_plus_valid_positives(tmp_path: Path) -> None:
    report, out_dir, _ = build(tmp_path)
    train, valid, _ = _frames(out_dir)
    written = pd.read_csv(out_dir / iw.BLACKLIST_FILENAME)
    expected = pd.concat([train[["pep", "ab"]], valid[["pep", "ab"]]]).drop_duplicates()
    assert set(map(tuple, written.astype(str).values)) == set(
        map(tuple, expected.astype(str).values)
    )
    assert report["negative_blacklist_pairs"] == len(expected)
    # Held-out identities are excluded without consulting their outcome labels.
    assert (
        report["negative_blacklist_scope"]
        == "train+valid+all heldout source-CDR3 groups expanded to training-pool model sequences"
    )


def test_evaluation_negatives_avoid_every_documented_binder(tmp_path: Path) -> None:
    _, out_dir, _ = build(tmp_path)
    _, _, test = _frames(out_dir)
    known: dict[str, set[str]] = {
        str(peptide): set(map(str, group)) for peptide, group in corpus(400).groupby("pep")["ab"]
    }
    negatives = test[test["label"] == 0]
    assert len(negatives) > 0
    assert not any(
        ab in known.get(pep, set())
        for pep, ab in zip(negatives["pep"].astype(str), negatives["ab"].astype(str))
    )


def test_the_benchmark_does_not_depend_on_the_corpus_under_test(tmp_path: Path) -> None:
    """Shared evaluation benchmarks remain identical across different training corpus sizes."""

    _, small, _ = build(tmp_path / "small", corpus_rows=120)
    _, large, _ = build(tmp_path / "large", corpus_rows=240)
    left = pd.read_csv(small / "level3" / "test_data_fold0.csv")
    right = pd.read_csv(large / "level3" / "test_data_fold0.csv")
    assert left.equals(right)
    small_pool = np.load(small / "level3" / "tcr2candidates_pools.npy", allow_pickle=False)
    large_pool = np.load(large / "level3" / "tcr2candidates_pools.npy", allow_pickle=False)
    # the training pools still differ; only the evaluation file is shared
    assert len(small_pool) < len(large_pool)


def test_evaluation_negatives_come_from_the_reference_pool(tmp_path: Path) -> None:
    _, out_dir, _ = build(tmp_path, corpus_rows=120)
    _, _, test = _frames(out_dir)
    train_pool = set(
        map(
            str,
            np.load(out_dir / "level3" / "tcr2candidates_pools.npy", allow_pickle=False).tolist(),
        )
    )
    negatives = set(test[test["label"] == 0]["ab"].astype(str))
    assert negatives <= set(corpus(400)["ab"].astype(str))
    # and it is not merely the train pool renamed
    assert not negatives <= train_pool


def test_evaluation_negatives_match_the_positives_one_for_one(tmp_path: Path) -> None:
    report, out_dir, target = build(tmp_path)
    _, _, test = _frames(out_dir)
    assert int((test["label"] == 1).sum()) == len(target)
    assert int((test["label"] == 0).sum()) == len(target)
    assert report["benchmark"]["evaluation_negatives"] == "materialized_random_mismatch"
    assert report["benchmark"]["evaluation_checks"]["residual_false_negatives"] == 0


def test_one_to_three_benchmark_records_rows_and_unique_pairs(tmp_path: Path) -> None:
    report, out_dir, target = build(tmp_path, negatives_per_positive=3)
    _, _, test = _frames(out_dir)
    negatives = test[test["label"] == 0]
    benchmark = report["benchmark"]
    dedup = benchmark["evaluation_group_deduplication"]
    assert dedup["input_rows"] == len(target) * 4
    assert len(negatives) + dedup["duplicate_rows_removed"] == len(target) * 3
    assert dedup["output_rows"] == len(test)
    assert len(set(iw.potential_pair_keys(test))) == len(test)
    assert benchmark["negatives_per_positive"] == 3
    assert benchmark["evaluation_checks"]["negative_rows"] == len(negatives)
    assert benchmark["evaluation_checks"]["unique_negative_pairs"] == len(
        negatives[["pep", "hla.allele", "ab"]].drop_duplicates()
    )


def test_a_native_label_target_is_never_given_drawn_negatives(tmp_path: Path) -> None:
    report, out_dir, target = build(tmp_path, native_labels=True)
    _, _, test = _frames(out_dir)
    assert report["benchmark"]["evaluation_negatives"] == "native_labels"
    assert len(test) == len(target)
    assert set(test["label"]) == {1}


def test_native_labels_preserve_same_pair_source_rows_and_labels() -> None:
    target = corpus(2).copy()
    target.loc[1, ["pep", "hla", "hla.allele", "ab", "beta"]] = target.loc[
        0, ["pep", "hla", "hla.allele", "ab", "beta"]
    ]
    target["cdr3_ab"] = [target.loc[0, "ab"], target.loc[0, "ab"]]
    target["label"] = [1, 0]
    target["source_id"] = ["472", "1270"]

    benchmark, report = iw.build_fixed_benchmark(
        target,
        target_name="immrep23",
        pool=[],
        known_binders={},
        seed=42,
        target_has_native_labels=True,
    )

    assert len(benchmark) == 2
    assert benchmark["source_id"].tolist() == ["472", "1270"]
    assert benchmark["label"].astype(int).tolist() == [1, 0]
    assert report["source_rows"] == 2
    assert report["evaluation_checks"]["unique_potential_pairs"] == 1
    assert "residual_false_negatives" not in report["evaluation_checks"]


def test_the_written_blacklist_is_what_the_sampler_screens_against(tmp_path: Path) -> None:
    _, out_dir, _ = build(tmp_path)
    train, _, _ = _frames(out_dir)
    blacklist = load_blacklist(out_dir / iw.BLACKLIST_FILENAME)
    pool = [
        str(value)
        for value in np.load(
            out_dir / "level3" / "tcr2candidates_pools.npy", allow_pickle=False
        ).tolist()
    ]
    sampler = NegativeSampler(pool=pool, blacklist=blacklist)
    rng = random.Random(0)
    for peptide in train["pep"].astype(str).unique():
        for _ in range(20):
            assert sampler.draw_many(peptide, rng, 1)[0] not in blacklist[peptide]


def test_level_iv_and_level_iii_share_unified_cdr3_group_blacklist_expansion(
    tmp_path: Path,
) -> None:
    """Level IV must apply the same C/F/W-insensitive cdr3_group blacklist expansion as Level III."""
    va1 = "M" + ("A" * 95) + "CAVRDSNYQLIW" + ("G" * 10)
    vb1 = "M" + ("V" * 95) + "CASSIRSSYEQYF" + ("G" * 10)
    va2 = "M" + ("S" * 95) + "AVRDSNYQLI" + ("T" * 10)
    vb2 = "M" + ("L" * 95) + "ASSIRSSYEQY" + ("T" * 10)
    va3 = "M" + ("D" * 95) + "CAVRDSNYQLIW" + ("K" * 10)
    vb3 = "M" + ("E" * 95) + "CASSIRSSYEQYF" + ("K" * 10)

    rows = [
        {
            "pep": "GILGFVFTL",
            "hla": HLA,
            "hla.allele": "HLA-A*02:01",
            "ab": f"{va1}/{vb1}",
            "cdr3_ab": "CAVRDSNYQLIW/CASSIRSSYEQYF",
            "label": 1,
            "beta": vb1,
        },
        {
            "pep": "NLVPMVATV",
            "hla": HLA,
            "hla.allele": "HLA-A*02:01",
            "ab": f"{va2}/{vb2}",
            "cdr3_ab": "AVRDSNYQLI/ASSIRSSYEQY",
            "label": 1,
            "beta": vb2,
        },
    ]
    for idx in range(24):
        tag = _tag(idx)
        va_i = "M" + ("Q" * 94) + f"CA{tag}SNYQLIW" + ("G" * 10)
        vb_i = "M" + ("N" * 94) + f"CASS{tag}SYEQYF" + ("G" * 10)
        rows.append(
            {
                "pep": f"KLGGA{_tag(idx % 6)}AK",
                "hla": HLA,
                "hla.allele": "HLA-A*11:01",
                "ab": f"{va_i}/{vb_i}",
                "cdr3_ab": f"CA{tag}SNYQLIW/CASS{tag}SYEQYF",
                "label": 1,
                "beta": vb_i,
            }
        )
    whole = pd.DataFrame(rows)
    target = pd.DataFrame(
        [
            {
                "pep": "ELAGIGILTV",
                "hla": HLA,
                "hla.allele": "HLA-A*02:01",
                "ab": f"{va3}/{vb3}",
                "cdr3_ab": "CAVRDSNYQLIW/CASSIRSSYEQYF",
                "label": 1,
                "beta": vb3,
            }
        ]
    )
    benchmark, benchmark_report = iw.build_fixed_benchmark(
        target,
        target_name="heldout_target",
        pool=sorted(set(whole["ab"].astype(str))),
        pool_frame=whole,
        known_binders={str(p): set(map(str, g)) for p, g in whole.groupby("pep")["ab"]},
        seed=42,
        target_has_native_labels=False,
        beta_by_ab=dict(zip(whole["ab"].astype(str), whole["beta"].astype(str))),
    )
    ws_dir = tmp_path / "ws_level4"
    iw.build_workspace(
        corpus=whole,
        target=target,
        target_name="heldout_target",
        subtraction="peptide",
        level="IV",
        out_dir=ws_dir,
        seed=42,
        benchmark=benchmark,
        benchmark_report=benchmark_report,
        grouping="pair_stratified",
        split_seed=42,
    )
    train_df = pd.read_csv(ws_dir / "level4" / "train_data_fold0.csv")
    train_pool = set(train_df["ab"].astype(str))
    homolog_candidates = {f"{va1}/{vb1}", f"{va2}/{vb2}"} & train_pool
    assert homolog_candidates, "Expected at least one homologous candidate in the training pool"

    blacklist = load_blacklist(ws_dir / iw.BLACKLIST_FILENAME)
    assert homolog_candidates <= blacklist["ELAGIGILTV"]
    assert homolog_candidates <= blacklist["GILGFVFTL"]
    assert homolog_candidates <= blacklist["NLVPMVATV"]

    sampler = NegativeSampler(pool=sorted(train_pool), blacklist=blacklist)
    assert sampler.scaffold_cap == 150
    rng = random.Random(7)
    for _ in range(30):
        drawn = sampler.draw_many("ELAGIGILTV", rng, 1)[0]
        assert drawn not in homolog_candidates


def test_materialize_training_workspace_level4_preserves_domains_and_groups_by_cdr3(
    tmp_path: Path,
) -> None:
    from core_engine.trainer.data.balanced_pairing import materialize_training_workspace

    va_base = "M" + ("A" * 92)
    vb_base = "M" + ("V" * 92)
    records = [
        {
            "peptide": "GILGFVFTL",
            "mhc_allele": "HLA-A*02:01",
            "alpha.cdr3": "CAVRDSNYQLIW",
            "beta.cdr3": "CASSIRSSYEQYF",
            "alpha.vseq.reconstructed": va_base + "CAVRDSNYQLIWFGAGTKLSVKP",
            "beta.vseq.reconstructed": vb_base + "CASSIRSSYEQYFGPGTRLTVT",
            "label": 1,
        },
        {
            "peptide": "GILGFVFTL",
            "mhc_allele": "HLA-A*02:01",
            "alpha.cdr3": "AVRDSNYQLI",
            "beta.cdr3": "ASSIRSSYEQY",
            "alpha.vseq.reconstructed": "M" + ("S" * 92) + "CAVRDSNYQLIWFGAGTKLSVKP",
            "beta.vseq.reconstructed": "M" + ("T" * 92) + "CASSIRSSYEQYFGPGTRLTVT",
            "label": 1,
        },
        {
            "peptide": "NLVPMVATV",
            "mhc_allele": "HLA-A*02:01",
            "alpha.cdr3": "CAVRGGSNYKLTF",
            "beta.cdr3": "CASSLAPGATNEKLFF",
            "alpha.vseq.reconstructed": va_base + "CAVRGGSNYKLTFFGAGTKLSVKP",
            "beta.vseq.reconstructed": vb_base + "CASSLAPGATNEKLFFGPGTRLTVT",
            "label": 1,
        },
        {
            "peptide": "ELAGIGILTV",
            "mhc_allele": "HLA-A*02:01",
            "alpha.cdr3": "CAVSGGGADGLTF",
            "beta.cdr3": "CASSQVSDTEAFF",
            "alpha.vseq.reconstructed": va_base + "CAVSGGGADGLTFFGAGTKLSVKP",
            "beta.vseq.reconstructed": vb_base + "CASSQVSDTEAFFFGPGTKLTVT",
            "label": 1,
        },
        {
            "peptide": "GLCTLVAML",
            "mhc_allele": "HLA-A*02:01",
            "alpha.cdr3": "CAEDNNARLMF",
            "beta.cdr3": "CSARDGTGNGYTF",
            "alpha.vseq.reconstructed": va_base + "CAEDNNARLMFFGAGTKLSVKP",
            "beta.vseq.reconstructed": vb_base + "CSARDGTGNGYTFFGPGTRLTVT",
            "label": 1,
        },
    ]
    ws_out = tmp_path / "mat_lvl4"
    receipt = materialize_training_workspace(records, ws_out, level="4", seed=42)
    assert receipt["resolved_positive_count"] == 5
    splits_containing_gil = []
    for sname in ("train_data_fold0.csv", "valid_data_fold0.csv", "test_data_fold0.csv"):
        df = pd.read_csv(ws_out / sname)
        pos_df = df[df["label"] == 1]
        if (pos_df["pep"] == "GILGFVFTL").any():
            splits_containing_gil.append((sname, int((pos_df["pep"] == "GILGFVFTL").sum())))
        for ab_seq in df["ab"].astype(str):
            a_seq, b_seq = ab_seq.split("/", 1)
            assert len(a_seq) > 90 and len(b_seq) > 90
    assert len(splits_containing_gil) == 1 and splits_containing_gil[0][1] == 2
    assert (ws_out / "negative_blacklist_corpus.csv").is_file()
