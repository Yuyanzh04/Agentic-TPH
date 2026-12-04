"""Recommender & workspace regression tests for embedding gates, negative sampling, and ORCID disambiguation."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from pipeline.recommender_agent.delivery_tools import handle_synthesize_reports
from pipeline.recommender_agent.ranking_tools import (
    handle_score_candidates,
    handle_validate_holdout,
)
from pipeline.recommender_agent.scoring import sample_query_training_candidates
from pipeline.recommender_agent.state import RecommenderWorkspaceState, handle_inspect
from pipeline.workspace.store import SharedRepository


def test_recommender_blocks_missing_pretrained_wrong_layer_and_wrong_dim_embeddings(
    tmp_path: Path,
) -> None:
    pseudo = "YFAMYGEKVAHTHVDTLYVRYHYYTWAVLAYTWY"
    targets = [
        {
            "canonical_target_id": f"T{i}",
            "target_id": f"T{i}",
            "peptide_sequence": f"GILGFVFT{i}",
            "mhc_allele": "HLA-A*02:01",
            "norm_mhc_allele": "A0201",
            "mhc_class": "I",
            "mhc_species": "human",
            "pseudo_sequence": pseudo,
            "paper_ids": [f"doi:10.1038/t{i}"],
        }
        for i in range(4)
    ]
    t_path = tmp_path / "targets.json"
    t_path.write_text(json.dumps(targets), encoding="utf-8")
    a_path = tmp_path / "authors.json"
    a_path.write_text(
        json.dumps(
            [
                {
                    "researcher_id": "R0",
                    "display_name": "Dr. Test",
                    "history_target_ids": ["T0", "T1"],
                    "paper_ids": ["doi:10.1038/t0"],
                }
            ]
        ),
        encoding="utf-8",
    )

    # Default allow_kmer_fallback=False -> inspect loads bibliographic metadata, but scoring/validation fail closed
    ws_missing = RecommenderWorkspaceState(
        run_root=tmp_path / "run_missing",
        profile_client=None,  # type: ignore[arg-type]
        author_histories_path=a_path,
        candidate_targets_path=t_path,
    )
    insp = handle_inspect(ws_missing, {})
    assert insp["status"] == "ok"
    assert insp["embedding_source"] == "missing_neural_representations"
    assert handle_validate_holdout(ws_missing, {})["status"] == "missing_representations"
    assert (
        handle_score_candidates(ws_missing, {"researcher_ids": ["R0"]})["status"]
        == "missing_representations"
    )
    assert (
        handle_synthesize_reports(ws_missing, {"researcher_ids": ["R0"]})["status"]
        == "missing_representations"
    )

    tids = np.asarray([t["canonical_target_id"] for t in targets], dtype=np.str_)
    mat640 = np.ones((4, 640), dtype=np.float32)

    # Pretrained archive rejected
    pre_npz = tmp_path / "pretrained.npz"
    np.savez_compressed(
        pre_npz,
        target_id=tids,
        pretrained_layer_30=mat640,
        vectors=mat640,
        encoder_source=np.asarray("pretrained", dtype=np.str_),
        effective_layer=np.asarray(30, dtype=np.int32),
        embedding_dim=np.asarray(640, dtype=np.int32),
    )
    ws_pre = RecommenderWorkspaceState(
        run_root=tmp_path / "run_pre",
        profile_client=None,  # type: ignore[arg-type]
        author_histories_path=a_path,
        candidate_targets_path=t_path,
        embeddings_path=pre_npz,
    )
    assert handle_inspect(ws_pre, {})["status"] == "invalid_representations"

    # Layer-10 archive rejected
    l10_npz = tmp_path / "layer10.npz"
    np.savez_compressed(
        l10_npz,
        target_id=tids,
        finetuned_layer_10=mat640,
        vectors=mat640,
        encoder_source=np.asarray("finetuned", dtype=np.str_),
        effective_layer=np.asarray(10, dtype=np.int32),
        embedding_dim=np.asarray(640, dtype=np.int32),
    )
    ws_l10 = RecommenderWorkspaceState(
        run_root=tmp_path / "run_l10",
        profile_client=None,  # type: ignore[arg-type]
        author_histories_path=a_path,
        candidate_targets_path=t_path,
        embeddings_path=l10_npz,
    )
    assert handle_inspect(ws_l10, {})["status"] == "invalid_representations"

    # Wrong-dimension (64-d) archive rejected
    d64_npz = tmp_path / "dim64.npz"
    mat64 = np.ones((4, 64), dtype=np.float32)
    np.savez_compressed(
        d64_npz,
        target_id=tids,
        finetuned_layer_30=mat64,
        vectors=mat64,
        encoder_source=np.asarray("finetuned", dtype=np.str_),
        effective_layer=np.asarray(30, dtype=np.int32),
        embedding_dim=np.asarray(64, dtype=np.int32),
    )
    ws_d64 = RecommenderWorkspaceState(
        run_root=tmp_path / "run_d64",
        profile_client=None,  # type: ignore[arg-type]
        author_histories_path=a_path,
        candidate_targets_path=t_path,
        embeddings_path=d64_npz,
    )
    assert handle_inspect(ws_d64, {})["status"] == "invalid_representations"


def test_recommender_query_negative_sampling_20_per_positive_capped_at_100() -> None:
    candidates = [f"T{i:03d}" for i in range(2, 300)]
    rng = np.random.default_rng(42)

    c1, y1, w1 = sample_query_training_candidates(candidates, {"T002"}, rng)
    assert len(c1) == 1 + 20
    assert int(y1.sum()) == 1 and np.isclose(w1.sum(), 1.0)

    c3, y3, _w3 = sample_query_training_candidates(candidates, {"T002", "T003", "T004"}, rng)
    assert len(c3) == 3 + 60
    assert int(y3.sum()) == 3

    pos8 = {f"T{i:03d}" for i in range(2, 10)}
    c8, y8, _w8 = sample_query_training_candidates(candidates, pos8, rng)
    assert len(c8) == 8 + 100
    assert int(y8.sum()) == 8


def test_author_disambiguation_blocks_orcid_conflicts_and_cross_paper_homonym_merges(
    tmp_path: Path,
) -> None:
    repo = SharedRepository(tmp_path / "shared_disambig")
    cur_dir = tmp_path / "cur_disambig"
    (cur_dir / "delivery" / "recommendation").mkdir(parents=True)

    observations = [
        # Same name + SAME affiliation + DIFFERENT ORCIDs -> MUST remain 2 separate researchers
        {
            "observation_id": "obs-orcid-1",
            "values": {"antigen.epitope": "GILGFVFTL", "mhc.allele": "HLA-A*02:01"},
            "source": {
                "article_ids": ["doi:10.1038/p1"],
                "authors": [
                    {
                        "name": "Wei Zhang",
                        "affiliation": "State Key Lab",
                        "orcid": "0000-0001-1111-1111",
                    }
                ],
            },
        },
        {
            "observation_id": "obs-orcid-2",
            "values": {"antigen.epitope": "NLVPMVATV", "mhc.allele": "HLA-A*02:01"},
            "source": {
                "article_ids": ["doi:10.1038/p2"],
                "authors": [
                    {
                        "name": "Wei Zhang",
                        "affiliation": "State Key Lab",
                        "orcid": "0000-0002-2222-2222",
                    }
                ],
            },
        },
        # Same name + NO ORCID + DIFFERENT affiliations on different papers -> MUST remain 2 separate researchers
        {
            "observation_id": "obs-homonym-1",
            "values": {"antigen.epitope": "SIINFEKL", "mhc.allele": "H-2-Kb"},
            "source": {
                "article_ids": ["doi:10.1038/p3"],
                "authors": [{"name": "John Smith", "affiliation": "Harvard Medical School"}],
            },
        },
        {
            "observation_id": "obs-homonym-2",
            "values": {"antigen.epitope": "ASNENMETM", "mhc.allele": "H-2-Db"},
            "source": {
                "article_ids": ["doi:10.1038/p4"],
                "authors": [{"name": "John Smith", "affiliation": "University of Oxford"}],
            },
        },
    ]
    (cur_dir / "delivery" / "recommendation" / "interest_records.jsonl").write_text(
        "".join(json.dumps(x) + "\n" for x in observations),
        encoding="utf-8",
    )
    repo.ingest_curator_delivery(curator_run_root=cur_dir, producer="curator")
    authors = json.loads((repo.store_dir / "author_histories.json").read_text(encoding="utf-8"))
    wei_records = [a for a in authors if a["display_name"] == "Wei Zhang"]
    john_records = [a for a in authors if a["display_name"] == "John Smith"]
    assert len(wei_records) == 2
    assert {len(a["history_target_ids"]) for a in wei_records} == {1}
    assert len(john_records) == 2
    assert {len(a["history_target_ids"]) for a in john_records} == {1}
