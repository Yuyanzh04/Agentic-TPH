"""Contract tests for native NegativeSampler, blacklists, and balanced workspace materialization."""

from __future__ import annotations

from pathlib import Path
import random

import numpy as np
import pandas as pd

from core_engine.trainer.data.balanced_pairing import cfw_stem, materialize_training_workspace
from core_engine.trainer.native.datasets import NegativeSampler, load_blacklist


def _sample_records() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    peptides = ("GILGFVFTL", "NLVPMVATV", "ELAGIGILTV", "GLCTLVAML", "YVLDHLIVV", "CLGGLLTMV")
    for idx in range(24):
        pep = peptides[idx % len(peptides)]
        aa = "ACDEFGHIKLMNPQRSTVWY"[idx % 20]
        bb = "ACDEFGHIKLMNPQRSTVWY"[(idx * 3 + 1) % 20]
        rows.append(
            {
                "peptide": pep,
                "mhc_allele": "HLA-A*02:01" if idx < 18 else "H-2-Kb",
                "alpha.cdr3": f"CAVR{aa}SNYQLIW",
                "beta.cdr3": f"CASS{bb}RSSYEQYF",
                "label": 1,
            }
        )
    return rows


def test_workspace_pool_and_blacklist_screen_all_documented_positives(tmp_path: Path) -> None:
    ws_out = tmp_path / "ws_l3"
    receipt = materialize_training_workspace(
        _sample_records(),
        ws_out,
        level="3",
        val_fraction=0.2,
        test_fraction=0.2,
        seed=42,
    )
    assert receipt["status"] == "ok"

    train_df = pd.read_csv(ws_out / "train_data_fold0.csv")
    val_df = pd.read_csv(ws_out / "valid_data_fold0.csv")
    test_df = pd.read_csv(ws_out / "test_data_fold0.csv")

    pool = np.load(ws_out / "tcr2candidates_pools.npy", allow_pickle=False).tolist()
    train_pos = train_df[train_df["label"] == 1]
    assert set(map(str, pool)) == set(train_pos["ab"].astype(str))

    blacklist = load_blacklist(ws_out / "negative_blacklist_corpus.csv")
    all_pos = pd.concat(
        [
            train_df[train_df["label"] == 1][["pep", "ab"]],
            val_df[val_df["label"] == 1][["pep", "ab"]],
            test_df[test_df["label"] == 1][["pep", "ab"]],
        ],
        ignore_index=True,
    )
    for pep, ab in zip(all_pos["pep"].astype(str), all_pos["ab"].astype(str)):
        if ab in set(map(str, pool)):
            assert ab in blacklist.get(pep, set())

    sampler = NegativeSampler(pool=sorted(map(str, pool)), blacklist=blacklist)
    rng = random.Random(17)
    for pep in sorted(set(train_pos["pep"].astype(str))):
        drawn = sampler.draw_many(pep, rng, 3)
        assert len(drawn) == len(set(drawn))
        for cand in drawn:
            assert cand not in blacklist.get(pep, set())


def test_within_mhc_eval_splits_are_one_to_one_and_leak_free(tmp_path: Path) -> None:
    ws_out = tmp_path / "ws_eval"
    materialize_training_workspace(
        _sample_records(),
        ws_out,
        level="3",
        val_fraction=0.25,
        test_fraction=0.25,
        seed=7,
    )
    train_df = pd.read_csv(ws_out / "train_data_fold0.csv")
    val_df = pd.read_csv(ws_out / "valid_data_fold0.csv")
    test_df = pd.read_csv(ws_out / "test_data_fold0.csv")

    for eval_df in (val_df, test_df):
        n_pos = int((eval_df["label"] == 1).sum())
        n_neg = int((eval_df["label"] == 0).sum())
        assert n_pos == n_neg and n_pos > 0

    def _cfw_groups(df: pd.DataFrame) -> set[tuple[str, str, str, str]]:
        pos = df[df["label"] == 1]
        out: set[tuple[str, str, str, str]] = set()
        for pep, hla, ab in zip(pos["pep"], pos["hla"], pos["ab"]):
            a_seq, b_seq = str(ab).split("/", 1)
            out.add((str(pep), str(hla), cfw_stem(a_seq), cfw_stem(b_seq)))
        return out

    assert not (_cfw_groups(train_df) & _cfw_groups(val_df))
    assert not (_cfw_groups(train_df) & _cfw_groups(test_df))
    assert not (_cfw_groups(val_df) & _cfw_groups(test_df))


def test_materialize_training_workspace_level4_preserves_domains_and_groups_by_cdr3(
    tmp_path: Path,
) -> None:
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
