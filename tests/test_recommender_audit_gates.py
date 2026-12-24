"""Recommender & workspace regression tests for embedding gates, negative sampling, and ORCID disambiguation."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from pipeline.recommender_agent.delivery_tools import handle_synthesize_reports
from pipeline.recommender_agent.ranking_tools import handle_score_candidates
from pipeline.recommender_agent.scoring import sample_query_training_candidates
from pipeline.recommender_agent.state import RecommenderWorkspaceState, handle_inspect
from pipeline.recommender_agent.tools import build_recommender_tools
from pipeline.workspace.store import SharedWorkspace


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

    # Without verified neural embeddings, inspect loads bibliographic metadata, but scoring fails closed
    ws_missing = RecommenderWorkspaceState(
        run_root=tmp_path / "run_missing",
        profile_client=None,  # type: ignore[arg-type]
        author_histories_path=a_path,
        candidate_targets_path=t_path,
    )
    insp = handle_inspect(ws_missing, {})
    assert insp["status"] == "ok"
    assert insp["embedding_source"] == "missing_neural_representations"
    removed_tool = "validate_" + "temporal_holdout"
    assert removed_tool not in {t.name for t in build_recommender_tools(ws_missing)}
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
    repo = SharedWorkspace(tmp_path / "shared_disambig")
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


def test_delivery_provider_interface_staging_and_pdf_attachment(
    tmp_path: Path, monkeypatch
) -> None:
    from pipeline.recommender_agent.mailer import (
        FileStagingDeliveryProvider,
        MailTransportConfig,
        ReportDeliveryProvider,
        SmtpDeliveryProvider,
        load_delivery_provider,
    )
    from pipeline.recommender_agent.scoring import FEATURE_NAMES

    assert FEATURE_NAMES[8] == "embedding_max_mean_cosine"

    repo = SharedWorkspace(tmp_path / "shared_delivery")
    pdf_path = tmp_path / "report.pdf"
    pdf_path.write_bytes(b"%PDF-1.4\n%fake\n")
    md_path = tmp_path / "report.md"
    md_path.write_text("# Report\n", encoding="utf-8")
    draft_path = tmp_path / "email_draft.json"
    draft = {
        "researcher_id": "R_TEST",
        "recipient_name": "Dr. Example",
        "recipient_email": "researcher@example.org",
        "subject": "Test report",
        "body_text": "Attached report.",
        "report_pdf_path": str(pdf_path),
        "report_markdown_path": str(md_path),
    }
    draft_path.write_text(json.dumps(draft), encoding="utf-8")

    default_provider = load_delivery_provider(shared_repo=repo)
    assert isinstance(default_provider, ReportDeliveryProvider)
    assert isinstance(default_provider, FileStagingDeliveryProvider)
    staged = default_provider.deliver(
        draft=draft,
        email_draft_path=draft_path,
        target_ids=["T1"],
        mode="send",
    )
    assert staged["status"] == "staged_send_gate_disabled"
    assert staged["report_pdf_path"] == str(pdf_path)

    sent_messages: list = []

    class _FakeSMTP:
        def __init__(self, host, port, timeout=30):
            self.host, self.port, self.timeout = host, port, timeout

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def starttls(self):
            pass

        def send_message(self, msg):
            sent_messages.append(msg)

    import pipeline.recommender_agent.mailer as mailer_mod

    monkeypatch.setattr(mailer_mod.smtplib, "SMTP", _FakeSMTP)
    smtp_provider = SmtpDeliveryProvider(
        MailTransportConfig(host="smtp.example.org", sender_address="sender@example.org"),
        allow_send=True,
        shared_repo=repo,
    )
    receipt = smtp_provider.deliver(
        draft=draft,
        email_draft_path=draft_path,
        target_ids=["T1"],
        mode="send",
    )
    assert receipt["status"] == "sent"
    assert len(sent_messages) == 1
    attachments = [
        (p.get_filename(), p.get_content_type()) for p in sent_messages[0].iter_attachments()
    ]
    assert ("R_TEST_recommendation_report.pdf", "application/pdf") in attachments
    assert ("R_TEST_recommendation_report.md", "text/markdown") in attachments


def test_paired_cluster_bootstrap_seed_invariance_and_task_macro():
    from exp.recommender.direction_evaluation import paired_cluster_bootstrap

    rows_a = [
        {"task": "t1", "query_id": "q1", "seed": 1, "source_group_id": "g1", "recall_at_10": 0.4},
        {"task": "t1", "query_id": "q1", "seed": 2, "source_group_id": "g1", "recall_at_10": 0.8},
        {"task": "t2", "query_id": "q2", "seed": 1, "source_group_id": "g2", "recall_at_10": 1.0},
        {"task": "t2", "query_id": "q3", "seed": 1, "source_group_id": "g3", "recall_at_10": 1.0},
    ]
    rows_b = [
        {"task": "t1", "query_id": "q1", "seed": 1, "source_group_id": "g1", "recall_at_10": 0.0},
        {"task": "t1", "query_id": "q1", "seed": 2, "source_group_id": "g1", "recall_at_10": 0.0},
        {"task": "t2", "query_id": "q2", "seed": 1, "source_group_id": "g2", "recall_at_10": 1.0},
        {"task": "t2", "query_id": "q3", "seed": 1, "source_group_id": "g3", "recall_at_10": 1.0},
    ]
    # t1 diff = (0.4 + 0.8)/2 - 0.0 = 0.6; t2 diff = 0.0; equal-weight task macro = 0.3
    res1 = paired_cluster_bootstrap(rows_a, rows_b, metric="recall_at_10", n_resamples=200, seed=7)
    res2 = paired_cluster_bootstrap(
        list(reversed(rows_a)),
        list(reversed(rows_b)),
        metric="recall_at_10",
        n_resamples=200,
        seed=7,
    )
    assert res1["n_tasks"] == 2
    assert res1["n_queries"] == 3
    assert res1["n_clusters"] == 3
    assert abs(res1["point_diff"] - 0.3) < 1e-9
    assert abs(res2["point_diff"] - 0.3) < 1e-9


def test_species_bucket_distinguishes_human_and_nonhuman():
    from exp.recommender.run_research_direction import _species_bucket as exp_bucket
    from pipeline.recommender_agent.scoring import _species_bucket as pipe_bucket

    for fn in (pipe_bucket, exp_bucket):
        assert fn("nonhuman") == "nonhuman"
        assert fn("non-human") == "nonhuman"
        assert fn("non_human") == "nonhuman"
        assert fn("human") == "human"
        assert fn("Homo sapiens") == "human"
        assert fn("mouse") == "nonhuman"


def test_shared_workspace_preserves_level4_full_v_variants_and_ignores_normalized_rejects(
    tmp_path: Path,
):
    from pipeline.workspace.store import SharedWorkspace

    cur_dir = tmp_path / "curator_run"
    (cur_dir / "delivery" / "trainer").mkdir(parents=True)
    (cur_dir / "delivery" / "recommendation").mkdir(parents=True)
    (cur_dir / "normalization").mkdir(parents=True)

    p1 = {
        "peptide": "GILGFVFTL",
        "mhc_allele": "HLA-A*02:01",
        "cdr3a": "CAVRDSNYQLIW",
        "cdr3b": "CASSIRSSYEQYF",
        "alpha.full": "AQEVTQIPAALSVPEGENLVLNCSFTDSAIYNLQWFRQDPGKGLTSLLLIQSSQREQTSGRLNASLDKSSGRSTLYIAASQPGDSATYLCAVRDSNYQLIWGAGTKLIIKP",
        "beta.full": "NAGVTQTPKFQVLKTGQSMTLQCAQDMNHEYMSWYRQDPGMGLRLIHYSVGAGITDQGEVPNGYNVSRSTTEDFPLRLLSAAPSQTSVYFCASSIRSSYEQYFGPGTRLTVT",
        "label": 1,
        "source": {"doi": "doi:10.1000/a", "authors": [{"name": "Alice Smith"}]},
    }
    p2 = {
        **p1,
        "alpha.full": "AQEVTQIPAALSVPEGENLVLNCSFTDSAIYNLQWFRQDPGKGLTSLLLIQSSQREQTSGRLNASLDKSSGRSTLYIAASQPGDSATYLCAVRDSNYQLIWGAGTKLIIKQ",
        "source": {"doi": "doi:10.1000/b", "authors": [{"name": "Bob Jones"}]},
    }
    p1_dup = {
        **p1,
        "source": {"doi": "doi:10.1000/c", "authors": [{"name": "Carol Lee"}]},
    }
    (cur_dir / "delivery" / "trainer" / "eligible_records.jsonl").write_text(
        "\n".join(json.dumps(x) for x in (p1, p2, p1_dup)) + "\n", encoding="utf-8"
    )
    rejected = {
        "peptide": "REJECTEDPEP",
        "mhc_allele": "HLA-A*02:01",
        "cdr3a": "CAA",
        "cdr3b": "CBB",
        "label": 1,
        "source": {"doi": "doi:10.1000/rej", "authors": [{"name": "Ghost Author"}]},
    }
    (cur_dir / "normalization" / "normalized_records.jsonl").write_text(
        json.dumps(rejected) + "\n", encoding="utf-8"
    )
    ws = SharedWorkspace(tmp_path / "ws")
    ws.ingest_curator_delivery(curator_run_root=cur_dir, producer="curator")
    pairs = ws.read_pairs_store()
    assert len(pairs) == 2
    p1_saved = next(r for r in pairs if r["alpha.full"].endswith("KP"))
    assert "doi:10.1000/a" in p1_saved["source"]["article_ids"]
    assert "doi:10.1000/c" in p1_saved["source"]["article_ids"]
    targets = json.loads((ws.store_dir / "candidate_targets.json").read_text(encoding="utf-8"))
    assert all(t["peptide_sequence"] != "REJECTEDPEP" for t in targets)


def test_demo_eval_csv_disjoint_from_curated_demo_jsonl():
    import csv

    repo_root = Path(__file__).resolve().parents[1]
    demo_jsonl = repo_root / "examples" / "curated_pairs_demo.jsonl"
    eval_csv = repo_root / "examples" / "eval_pairs_demo.csv"
    if not demo_jsonl.is_file() or not eval_csv.is_file():
        import pytest

        pytest.skip("demo fixtures only present in exported repo")
    train_keys = set()
    for line in demo_jsonl.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            train_keys.add(
                (
                    r["peptide"].upper(),
                    r["mhc_allele"].upper(),
                    r["cdr3a"].upper(),
                    r["cdr3b"].upper(),
                )
            )
    with eval_csv.open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if row["label"] == "1":
                cdr3a, cdr3b = row["ab"].split("/")
                key = (row["pep"].upper(), row["hla.allele"].upper(), cdr3a.upper(), cdr3b.upper())
                assert key not in train_keys, (
                    f"Demo eval positive overlaps demo curated jsonl: {key}"
                )


def test_embedding_export_and_npz_layer_contract(tmp_path: Path):
    import numpy as np
    from exp.recommender.export_recommender_pmhc_embedding_inputs import build_rows
    from exp.recommender.run_research_direction import available_layer_key_in_npz

    items = [
        {"pmhc": "GILGFVFTL__HLA-A*02:01", "peptide": "GILGFVFTL", "HLA": "HLA-A*02:01"},
        {"pmhc": "SIINFEKL__H-2-Kb", "peptide": "SIINFEKL", "HLA": "H-2-Kb"},
    ]
    rows = build_rows(items, [])
    required = {
        "coverage_status",
        "target_id",
        "catalog_order",
        "peptide_sequence",
        "pseudo_sequence",
        "sequence",
        "sequence_length",
        "pmhc_id",
        "mhc_allele",
        "mhc_species",
        "mhc_class",
        "peptide_length",
        "ood_flags",
        "pseudo_reference_key",
        "pseudo_reference_method",
        "pseudo_reference_sources",
    }
    assert len(rows) == 2
    for row in rows:
        assert required <= set(row.keys())
        assert row["coverage_status"] == "covered"
        assert len(row["pseudo_sequence"]) == 34
        assert row["sequence"] == row["peptide_sequence"] + row["pseudo_sequence"]

    pre_npz = tmp_path / "pretrained.npz"
    ft_npz = tmp_path / "finetuned.npz"
    mat = np.ones((2, 4), dtype=np.float32)
    np.savez_compressed(
        pre_npz,
        target_id=np.asarray(["a", "b"]),
        encoder_source=np.asarray("pretrained"),
        layer_10=mat,
        layer_30=mat,
        pretrained_layer_30=mat,
    )
    np.savez_compressed(
        ft_npz,
        target_id=np.asarray(["a", "b"]),
        encoder_source=np.asarray("finetuned"),
        layer_10=mat,
        layer_30=mat,
        finetuned_layer_10=mat,
        finetuned_layer_30=mat,
    )
    assert available_layer_key_in_npz(ft_npz, 30, finetuned=True) == "finetuned_layer_30"
    assert available_layer_key_in_npz(pre_npz, 30, finetuned=False) == "pretrained_layer_30"
    with pytest.raises(KeyError):
        available_layer_key_in_npz(pre_npz, 30, finetuned=True)
    with pytest.raises(KeyError):
        available_layer_key_in_npz(ft_npz, 30, finetuned=False)


def test_bootstrap_coauthor_clustering_and_method_guard():
    from exp.recommender.direction_evaluation import (
        macro_summary as eval_macro_summary,
        paired_cluster_bootstrap,
    )
    from exp.recommender.run_research_direction import PreparedData, query_metrics

    dummy = PreparedData(
        task="benchmark",
        items=[],
        queries=[],
        background_events=[],
        snapshots={},
        vectors=None,  # type: ignore[arg-type]
        item_ids=[],
        embedding_key="finetuned_layer_30",
    )
    q = {
        "query_id": "q1",
        "task": "t1",
        "split": "val",
        "source_group_id": "g1",
        "person_id": "p1",
        "positive_indices": [0],
        "history_item_indices": [1],
    }
    qm = query_metrics(dummy, q, [0, 1])
    assert qm["source_group_id"] == "g1"
    assert qm["person_id"] == "p1"

    rows_a = [
        {
            "task": "t1",
            "split": "val",
            "query_id": "q1",
            "method": "m_a",
            "source_group_id": "g1",
            "NDCG@10": 1.0,
        },
        {
            "task": "t1",
            "split": "val",
            "query_id": "q1",
            "method": "m_a",
            "source_group_id": "g1",
            "NDCG@10": 0.5,
        },
        {
            "task": "t1",
            "split": "val",
            "query_id": "q2",
            "method": "m_a",
            "source_group_id": "g1",
            "NDCG@10": 1.0,
        },
    ]
    rows_b = [
        {
            "task": "t1",
            "split": "val",
            "query_id": "q1",
            "method": "m_b",
            "source_group_id": "g1",
            "NDCG@10": 0.0,
        },
        {
            "task": "t1",
            "split": "val",
            "query_id": "q2",
            "method": "m_b",
            "source_group_id": "g1",
            "NDCG@10": 0.0,
        },
        {
            "task": "t1",
            "split": "val",
            "query_id": "q2",
            "method": "m_c",
            "source_group_id": "g1",
            "NDCG@10": 1.0,
        },
    ]
    summary = eval_macro_summary(rows_a)
    assert summary[0]["query_count"] == 2
    assert abs(summary[0]["NDCG@10"] - 0.875) < 1e-9

    with pytest.raises(ValueError, match="multiple methods"):
        paired_cluster_bootstrap(rows_a, rows_b, metric="NDCG@10", n_resamples=50, seed=1)

    res = paired_cluster_bootstrap(
        rows_a, rows_b, metric="NDCG@10", method_a="m_a", method_b="m_b", n_resamples=50, seed=1
    )
    assert res["n_clusters"] == 1
    assert res["n_queries"] == 2


def test_shared_workspace_to_trainer_level4_full_v_aliases(tmp_path: Path):
    from core_engine.trainer.data.balanced_pairing import materialize_training_workspace
    from pipeline.workspace.store import SharedWorkspace

    va_base = "AQEVTQIPAALSVPEGENLVLNCSFTDSAIYNLQWFRQDPGKGLTSLLLIQSSQREQTSGRLNASLDKSSGRSTLYIAASQPGDSATYLCAVRDSNYQLIWGAGTKLIIK"
    vb_base = "NAGVTQTPKFQVLKTGQSMTLQCAQDMNHEYMSWYRQDPGMGLRLIHYSVGAGITDQGEVPNGYNVSRSTTEDFPLRLLSAAPSQTSVYFCASSIRSSYEQYFGPGTRLT"
    cur_dir = tmp_path / "curator_run"
    (cur_dir / "delivery" / "trainer").mkdir(parents=True)
    records = [
        {
            "peptide": "GILGFVFTL",
            "mhc_allele": "HLA-A*02:01",
            "cdr3a": "CAVRDSNYQLIW",
            "cdr3b": "CASSIRSSYEQYF",
            "alpha.full": va_base + "P",
            "beta.full": vb_base + "T",
            "label": 1,
            "source": {"doi": "doi:10.1000/l4a"},
        },
        {
            "peptide": "GILGFVFTL",
            "mhc_allele": "HLA-A*02:01",
            "cdr3a": "CAVRDSNYQLIW",
            "cdr3b": "CASSIRSSYEQYF",
            "full_alpha": va_base + "Q",
            "full_beta": vb_base + "T",
            "label": 1,
            "source": {"doi": "doi:10.1000/l4b"},
        },
        {
            "peptide": "NLVPMVATV",
            "mhc_allele": "HLA-A*02:01",
            "cdr3a": "CAVRGGSNYKLTF",
            "cdr3b": "CASSLAPGATNEKLFF",
            "full_alpha": va_base + "R",
            "full_beta": vb_base + "V",
            "label": 1,
            "source": {"doi": "doi:10.1000/l4c"},
        },
    ]
    (cur_dir / "delivery" / "trainer" / "eligible_records.jsonl").write_text(
        "\n".join(json.dumps(x) for x in records) + "\n", encoding="utf-8"
    )
    ws = SharedWorkspace(tmp_path / "ws")
    ws.ingest_curator_delivery(curator_run_root=cur_dir, producer="curator")
    pairs = ws.read_pairs_store()
    assert len(pairs) == 3

    mat = materialize_training_workspace(
        pairs,
        output_dir=tmp_path / "trainer_ws",
        level="4",
        seed=42,
        val_fraction=0.34,
        test_fraction=0.0,
    )
    assert mat["resolved_positive_count"] == 3


def test_canonical_domain_and_species_matching():
    from core_engine.adapters.mhc_taxonomy import infer_domain_from_path, normalize_species_bucket

    assert infer_domain_from_path("data/nonhuman_mhc_ii/level3.csv") == "nonhuman_II"
    assert infer_domain_from_path("data/nonhuman_mhc_i/level3.csv") == "nonhuman_I"
    assert infer_domain_from_path("data/human_mhc_ii/level3.csv") == "human_II"
    assert infer_domain_from_path("data/human_mhc_i/level3.csv") == "human_I"
    assert infer_domain_from_path("data/human_hla_ii/level3.csv") == "human_II"
    assert infer_domain_from_path("data/human_hla_i/level3.csv") == "human_I"
    assert normalize_species_bucket("nonhuman") == "nonhuman"
    assert normalize_species_bucket("non-human") == "nonhuman"
    assert normalize_species_bucket("human") == "human"
    assert normalize_species_bucket("mouse") == "nonhuman"


def test_curator_label_contract_packaged_fallback(monkeypatch: pytest.MonkeyPatch):
    import pipeline.curator_parsing.prompts as prompts_mod

    assert prompts_mod._PACKAGED_DATA_CONTRACT_PATH.is_file()
    monkeypatch.setattr(prompts_mod, "_DATA_CONTRACT_PATH", Path("/nonexistent/data_contract.md"))
    section = prompts_mod.get_label_contract()
    assert "Outcome Types and Labels" in section or "结果类型与标签" in section


def test_grid_hgb_rejects_empty_validation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import exp.recommender.run_research_direction as rrd

    dummy = rrd.PreparedData(
        task="benchmark",
        items=[{"index": 0, "target_id": "t0", "mhc_class": "I", "mhc_species": "human"}],
        queries=[
            {
                "query_id": "q0",
                "split": "train",
                "history_item_indices": [0],
                "positive_indices": [0],
            }
        ],
        background_events=[],
        snapshots={},
        vectors=None,  # type: ignore[arg-type]
        item_ids=["t0"],
        embedding_key="finetuned_layer_30",
    )
    monkeypatch.setattr(rrd, "load_prepared", lambda *a, **kw: dummy)
    args = rrd.build_parser().parse_args(
        [
            "grid-hgb",
            "--data-root",
            str(tmp_path),
            "--embedding-npz",
            str(tmp_path / "emb.npz"),
            "--output-dir",
            str(tmp_path / "out"),
        ]
    )
    with pytest.raises(ValueError, match="no personalized validation queries"):
        rrd._cmd_grid_hgb(args)


def test_project_exact_level4_to_cdr3_preserves_distinct_v_variants():
    import pandas as pd
    from core_engine.trainer.input_settings import WorkspaceInputs
    from exp.trainer.build_source_and_scale_ablations import project_exact_level4_to_cdr3

    pseudo = "YFAMYGEKVAHTHVDTLYVRYHYYTWAVLAYTWY"
    va_base = "AQEVTQIPAALSVPEGENLVLNCSFTDSAIYNLQWFRQDPGKGLTSLLLIQSSQREQTSGRLNASLDKSSGRSTLYIAASQPGDSATYLCAVRDSNYQLIWGAGTKLIIK"
    vb_base = "NAGVTQTPKFQVLKTGQSMTLQCAQDMNHEYMSWYRQDPGMGLRLIHYSVGAGITDQGEVPNGYNVSRSTTEDFPLRLLSAAPSQTSVYFCASSIRSSYEQYFGPGTRLT"
    df_raw = pd.DataFrame(
        [
            {
                "pep": "GILGFVFTL",
                "hla": pseudo,
                "hla.allele": "HLA-A*02:01",
                "ab": f"{va_base}P/{vb_base}T",
                "cdr3_ab": "CAVRDSNYQLIW/CASSIRSSYEQYF",
                "label": "1",
                "beta": f"{vb_base}T",
            },
            {
                "pep": "GILGFVFTL",
                "hla": pseudo,
                "hla.allele": "HLA-A*02:01",
                "ab": f"{va_base}Q/{vb_base}T",
                "cdr3_ab": "CAVRDSNYQLIW/CASSIRSSYEQYF",
                "label": "1",
                "beta": f"{vb_base}T",
            },
            {
                "pep": "NLVPMVATV",
                "hla": pseudo,
                "hla.allele": "HLA-A*02:01",
                "ab": f"{va_base}AAAAAAAAAAAAAAAAAAAAAAAA/{vb_base}T",
                "cdr3_ab": "CAVRGGSNYKLTF/CASSLAPGATNEKLFF",
                "label": "1",
                "beta": f"{vb_base}T",
            },
        ]
    )
    df_proj, meta = project_exact_level4_to_cdr3(df_raw, WorkspaceInputs())
    assert meta["retained_l4_rows"] == 2
    assert meta["l4_dedup_rows"] == 2
    assert meta["projected_rows"] == 2
    assert len(df_proj) == 2
    assert set(df_proj["ab"]) == {"CAVRDSNYQLIW/CASSIRSSYEQYF"}


def test_run_research_direction_neural_cli_parsers(tmp_path: Path):
    import exp.recommender.run_research_direction as rrd

    parser = rrd.build_parser()
    train_args = parser.parse_args(
        [
            "train-neural",
            "--data-root",
            str(tmp_path),
            "--embedding-npz",
            str(tmp_path / "emb.npz"),
            "--output-dir",
            str(tmp_path / "out"),
            "--model-kind",
            "flow",
            "--val-trajectories",
            "4",
            "--eval-split",
            "test",
            "--eval-trajectories",
            "16",
        ]
    )
    assert train_args.eval_split == "test"
    assert train_args.eval_trajectories == 16
    assert train_args.val_trajectories == 4

    eval_args = parser.parse_args(
        [
            "eval-neural",
            "--data-root",
            str(tmp_path),
            "--embedding-npz",
            str(tmp_path / "emb.npz"),
            "--output-dir",
            str(tmp_path / "out"),
            "--checkpoint",
            str(tmp_path / "flow_seed17.pt"),
            "--eval-split",
            "test",
            "--flow-steps",
            "16",
            "--trajectories",
            "16",
        ]
    )
    assert eval_args.command == "eval-neural"
    assert eval_args.eval_split == "test"
    assert eval_args.flow_steps == 16
    assert eval_args.trajectories == 16


def test_distance_shell_runner_interrupted_resume_and_external_isolation(
    tmp_path: Path, monkeypatch
):
    import exp.trainer.distance_shell_runner as dsr
    import exp.trainer.run_level3_distance_shells as l3
    import exp.trainer.run_level4_distance_shells as l4

    assert l3.CONFIG.level == "3" and l3.CONFIG.include_pure_natural is True
    assert l4.CONFIG.level == "4" and l4.CONFIG.supports_retry is True

    root = tmp_path / "l4_camp"
    root.mkdir(parents=True, exist_ok=True)
    (root / "data_version.json").write_text(
        json.dumps({"schema_version": 1, "verified": True, "campaign": l4.CONFIG.campaign_id}),
        encoding="utf-8",
    )
    paths = dsr.RuntimePaths(
        root=root,
        code_root=Path(__file__).resolve().parents[1],
        python_bin=Path("/usr/bin/python3"),
        asset_root=tmp_path / "assets",
        workspaces_root=root / "workspaces",
        runs_root=root / "runs",
        site_packages=None,
    )
    dsr.init_campaign(l4.CONFIG, paths)
    cell = dsr.load_manifest(paths)["cells"][0]
    run_dir = paths.runs_root / cell["id"]
    ckpt_dir = run_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    # Simulate an interrupted run: epoch1.pt + last.pt exist, NO training_result.json
    (ckpt_dir / "esm2-150M_fold0_epoch1.pt").write_bytes(b"ep1")
    (ckpt_dir / "last.pt").write_bytes(b"last")

    # External read-only resume checkpoint directory MUST stay completely untouched
    ext_dir = tmp_path / "external_ro"
    ext_dir.mkdir()
    ext_ckpt = ext_dir / "seed_last.pt"
    ext_ckpt.write_bytes(b"ext")

    calls: list[tuple[list[str], Path]] = []

    def _fake_subprocess_call(cmd, cwd=None, env=None):
        calls.append((list(cmd), Path(cwd)))
        out_idx = cmd.index("--output-dir") + 1
        out_dir = Path(cmd[out_idx])
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "best.pt").write_bytes(b"best_new")
        (out_dir / "training_result.json").write_text(
            json.dumps({"best_checkpoint": str(out_dir / "best.pt"), "best_validation_auroc": 0.4}),
            encoding="utf-8",
        )
        return 0

    def _fake_eval(_cfg, _paths, _cell, best_pt, rdir):
        assert Path(best_pt).parent == ckpt_dir
        return {
            "benchmarks": {
                "standard_full": {"all": {"auroc": 0.7}},
                "balanced_full_degbal": {"all": {"auroc": 0.65}},
            }
        }

    monkeypatch.setattr(dsr.subprocess, "call", _fake_subprocess_call)
    monkeypatch.setattr(dsr, "run_extended_evaluation", _fake_eval)

    rc = dsr.run_worker(
        l4.CONFIG,
        paths,
        cell["id"],
        "w0",
        ext_ckpt,
        retry_auroc_threshold=0.5,
        max_retries=1,
        delete_checkpoints=True,
    )
    assert rc == 0
    # Interrupted run MUST invoke training (both initial + 1 retry below 0.5 AUROC) and evaluate final retry
    assert len(calls) == 2
    assert calls[0][0][calls[0][0].index("--resume-checkpoint") + 1] == str(ext_ckpt.resolve())
    assert Path(calls[0][0][calls[0][0].index("--output-dir") + 1]) == ckpt_dir
    # External directory untouched even with delete_checkpoints=True and retry triggered
    assert ext_ckpt.is_file() and ext_ckpt.read_bytes() == b"ext"
    assert (run_dir / "evaluation.json").is_file()
    assert json.loads((run_dir / "evaluation.json").read_text(encoding="utf-8"))["auroc"] == 0.65

    # sanitize_epochs_jsonl keeps LAST record per epoch
    ep_dir = tmp_path / "ep_test"
    ep_dir.mkdir()
    (ep_dir / "epochs.jsonl").write_text(
        json.dumps({"epoch": 1, "val": 0.1}) + "\n" + json.dumps({"epoch": 1, "val": 0.9}) + "\n",
        encoding="utf-8",
    )
    dsr.sanitize_epochs_jsonl(ep_dir)
    kept = json.loads((ep_dir / "epochs.jsonl").read_text(encoding="utf-8").strip())
    assert kept["val"] == 0.9


def test_model_asset_manifest_minimal_docs_format_passes(tmp_path: Path):
    from types import SimpleNamespace
    from core_engine.trainer.runtime import TrainerPreflightError, validate_model_asset

    model_dir = tmp_path / "esm2-150M"
    model_dir.mkdir()
    for fname in (
        "config.json",
        "pytorch_model.bin",
        "special_tokens_map.json",
        "tokenizer_config.json",
        "vocab.txt",
    ):
        (model_dir / fname).write_bytes(b"ok")
    manifest = {
        "schema_version": 1,
        "models": {
            "esm2-150M": {
                "relative_root": "esm2-150M",
                "files": [
                    {"path": "config.json"},
                    {"path": "pytorch_model.bin"},
                    {"path": "special_tokens_map.json"},
                    {"path": "tokenizer_config.json"},
                    {"path": "vocab.txt"},
                ],
            }
        },
    }
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    cfg = SimpleNamespace(asset_root=tmp_path, manifest_path=manifest_path)
    validated = validate_model_asset(cfg, "esm2-150M")
    assert Path(validated["root"]) == model_dir.resolve()

    # Explicit mismatched size and explicit size=0 fail; empty files list fails
    manifest["models"]["esm2-150M"]["files"][0]["size"] = 999
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(TrainerPreflightError):
        validate_model_asset(cfg, "esm2-150M")

    (model_dir / "empty.bin").write_bytes(b"")
    manifest["models"]["esm2-150M"]["files"] = [{"path": "empty.bin", "size": 0}]
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(TrainerPreflightError):
        validate_model_asset(cfg, "esm2-150M")

    manifest["models"]["esm2-150M"]["files"] = []
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(TrainerPreflightError):
        validate_model_asset(cfg, "esm2-150M")


def test_training_admission_rejects_predictions_and_explicit_null_labels(tmp_path: Path):
    from core_engine.domain.binding_record import is_training_excluded_record
    from core_engine.trainer.data.balanced_pairing import materialize_training_workspace

    pseudo = "YFAMYGEKVAHTHVDTLYVRYHYYTWAVLAYTWY"
    pred_rec = {
        "peptide": "GILGFVFTL",
        "mhc_allele": "HLA-A*02:01",
        "pseudo_sequence": pseudo,
        "cdr3a": "CAVRDSNYQLIW",
        "cdr3b": "CASSIRSSYEQYF",
        "record_kind": "prediction",
        "label": None,
    }
    null_rec = {
        "peptide": "NLVPMVATV",
        "mhc_allele": "HLA-A*02:01",
        "pseudo_sequence": pseudo,
        "cdr3a": "CAVRGGSNYKLTF",
        "cdr3b": "CASSLAPGATNEKLFF",
        "label": None,
    }
    pos_records = [
        {
            "peptide": f"GLCTLVAM{chr(65 + i)}",
            "mhc_allele": "HLA-A*02:01",
            "pseudo_sequence": pseudo,
            "cdr3a": f"CAEDNNNDMR{chr(65 + i)}",
            "cdr3b": f"CSARDGTGNGY{chr(65 + i)}",
            "label": 1,
        }
        for i in range(4)
    ]
    assert is_training_excluded_record(pred_rec) is True
    assert is_training_excluded_record(null_rec) is True
    assert is_training_excluded_record(pos_records[0]) is False
    for bad_status in (
        "strict_negative",
        "measured_unlabeled",
        "inconclusive",
        "not_tested",
        "association_unknown",
    ):
        assert (
            is_training_excluded_record(
                {**pos_records[0], "label": 1, "association_status": bad_status}
            )
            is True
        )
    for bad_label in (-1, "negative", 0, "0", False, "", " 1 "):
        assert is_training_excluded_record({**pos_records[0], "label": bad_label}) is True

    # A prediction record sharing the same pair key (top-level or nested, even with retracted=True)
    # MUST NOT evict an existing experimental positive
    same_key_pred = {
        **pos_records[0],
        "record_kind": "prediction",
        "retracted": True,
        "label": None,
    }
    nested_pred_val = {
        **pos_records[1],
        "retracted": True,
        "values": {"record_kind": "prediction", "label": None},
    }
    nested_pred_eff = {
        **pos_records[2],
        "retracted": True,
        "effective_fields": {"record_kind": "prediction", "label": None},
    }
    seed_path = tmp_path / "seed.jsonl"
    seed_path.write_text(
        "".join(
            json.dumps(r) + "\n"
            for r in [
                pred_rec,
                null_rec,
                *pos_records,
                same_key_pred,
                nested_pred_val,
                nested_pred_eff,
            ]
        ),
        encoding="utf-8",
    )
    repo = SharedWorkspace(tmp_path / "ws_admit")
    repo.ingest_curator_delivery(seed_pairs_path=seed_path, producer="curator")
    stored = [
        json.loads(line)
        for line in (repo.store_dir / "curated_binding_pairs.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    assert len(stored) == 4
    mat = materialize_training_workspace(
        [
            pred_rec,
            null_rec,
            {**pos_records[0], "label": -1},
            {**pos_records[0], "label": "negative"},
            *pos_records,
        ],
        tmp_path / "mat_admit",
        level="3",
        val_fraction=0.25,
        test_fraction=0.0,
        seed=42,
    )
    assert mat["resolved_positive_count"] == 4


def test_trainer_submit_gate_per_job_type_and_checkpoint_receipt(tmp_path: Path):
    from pipeline.trainer_agent.execution_tools import handle_publish_repository, handle_submit
    from pipeline.trainer_agent.state import TrainerWorkspaceState

    repo = SharedWorkspace(tmp_path / "repo_gate")
    ckpt_a = tmp_path / "ckpt_a.pt"
    ckpt_b = tmp_path / "ckpt_b.pt"
    ckpt_a.write_bytes(b"a")
    ckpt_b.write_bytes(b"b")

    ws = TrainerWorkspaceState(run_root=tmp_path / "tr_gate", shared_repo=repo)
    ws.latest_checkpoint_path = ckpt_a
    ws.dispatches = [
        {
            "dispatch_mode": "execute",
            "status": "executed_nonzero",
            "metadata": {"job_type": "native_train"},
            "command_preview": "train1",
            "dispatch_manifest_path": "m1.json",
        },
        {
            "dispatch_mode": "execute",
            "status": "executed_ok",
            "metadata": {"job_type": "native_train"},
            "command_preview": "train2",
            "dispatch_manifest_path": "m2.json",
        },
        {
            "dispatch_mode": "execute",
            "status": "executed_nonzero",
            "metadata": {"job_type": "native_eval"},
            "command_preview": "eval1",
            "dispatch_manifest_path": "m3.json",
        },
    ]
    assert handle_publish_repository(ws, {"checkpoint_uris": [str(ckpt_a)]})["status"] == "ok"
    # train fail -> train ok -> eval fail MUST be blocked
    res = handle_submit(ws, {"summary": "bad"})
    assert res["status"] == "gate_pending"
    assert "native_eval" in res["reason"]

    # Adding a subsequent subsequent eval clears the eval failure
    ws.dispatches.append(
        {
            "dispatch_mode": "execute",
            "status": "executed_ok",
            "metadata": {"job_type": "native_eval"},
            "command_preview": "eval2",
            "dispatch_manifest_path": "m4.json",
        }
    )
    assert handle_submit(ws, {"summary": "ok"})["status"] == "submitted"

    # Switching latest_checkpoint_path to ckpt_b without republishing MUST be blocked
    ws.latest_checkpoint_path = ckpt_b
    res2 = handle_submit(ws, {"summary": "stale_receipt"})
    assert res2["status"] == "gate_pending"

    # Execution timeout MUST record a failed dispatch and block handle_submit
    import pipeline.trainer_agent.execution_tools as ex_tools

    ws_to = TrainerWorkspaceState(run_root=tmp_path / "tr_to", shared_repo=repo, allow_execute=True)
    ws_to.latest_checkpoint_path = ckpt_a
    assert handle_publish_repository(ws_to, {"checkpoint_uris": [str(ckpt_a)]})["status"] == "ok"
    orig_exec = ex_tools.execute_validated_argv
    try:

        def _boom(*_a, **_kw):
            raise TimeoutError("eval timed out")

        ex_tools.execute_validated_argv = _boom
        with pytest.raises(TimeoutError):
            ex_tools.handle_dispatch_job(
                ws_to,
                {
                    "job_type": "native_eval",
                    "dispatch_mode": "execute",
                    "checkpoint": str(ckpt_a),
                    "test_csv": str(ckpt_a),
                    "asset_root": str(tmp_path),
                },
            )
    finally:
        ex_tools.execute_validated_argv = orig_exec
    assert ws_to.dispatches[-1]["status"] == "executed_error"
    assert handle_submit(ws_to, {"summary": "after_timeout"})["status"] == "gate_pending"


def test_shared_workspace_role_isolation_and_upfront_check(tmp_path: Path):
    repo = SharedWorkspace(tmp_path / "shared_roles")
    cur_dir = tmp_path / "cur_roles"
    (cur_dir / "delivery" / "recommendation").mkdir(parents=True)
    (cur_dir / "delivery" / "recommendation" / "interest_records.jsonl").write_text(
        json.dumps(
            {
                "observation_id": "obs-r1",
                "values": {"antigen.epitope": "GILGFVFTL", "mhc.allele": "HLA-A*02:01"},
                "source": {
                    "article_ids": ["doi:10.1000/role1"],
                    "authors": [{"name": "A. Author"}],
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )

    repo.ingest_researcher_profiles(curator_run_root=cur_dir, producer="recommender")
    assert repo.read_slot("researcher_pmhc_profiles")["status"] == "ready"
    assert repo.read_slot("curated_binding_pairs")["status"] == "empty"

    pairs_path = tmp_path / "pairs.jsonl"
    pairs_path.write_text(
        json.dumps(
            {
                "peptide": "GILGFVFTL",
                "mhc_allele": "HLA-A*02:01",
                "cdr3a": "CAVRDSNYQLIW",
                "cdr3b": "CASSIRSSYEQYF",
                "label": 1,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    repo2 = SharedWorkspace(tmp_path / "shared_roles_deny")
    with pytest.raises(PermissionError):
        repo2.ingest_curator_delivery(seed_pairs_path=pairs_path, producer="recommender")
    assert not (repo2.store_dir / "curated_binding_pairs.jsonl").exists()


def test_domain_helpers_taxonomy_binding_record_and_target_id():
    from core_engine.adapters.mhc_taxonomy import normalize_mhc_class, resolve_mhc_domain
    from core_engine.domain.binding_record import (
        extract_full_v_chains,
        extract_pair_fields,
        resolve_target_id,
    )

    assert normalize_mhc_class("MHC Class II") == "II"
    assert normalize_mhc_class("class 1") == "I"
    assert normalize_mhc_class("unknown") == "unknown"
    assert resolve_mhc_domain("HLA-A*02:01", "I", "N/A") == "human_I"
    assert resolve_mhc_domain("HLA-DRB1*04:01", "", "") == "human_II"
    assert resolve_mhc_domain("H-2-Kb", "", "") == "nonhuman_I"
    assert resolve_mhc_domain("", "I", "") == "unknown"
    assert resolve_mhc_domain("", "", "") == "unknown"

    rec = {
        "effective_fields": {
            "antigen.epitope": "gilgfvftl",
            "mhc.allele": "HLA-A*02:01",
            "alpha.cdr3": "cavrdsnyqliw",
            "beta.cdr3": "cassirssyeqyf",
            "alpha.vseq.reconstructed": "mkkll",
            "tcr_beta_v_domain_aa": "nqqvv",
        }
    }
    assert extract_pair_fields(rec) == ("GILGFVFTL", "HLA-A*02:01", "CAVRDSNYQLIW", "CASSIRSSYEQYF")
    assert extract_full_v_chains(rec) == ("MKKLL", "NQQVV")
    assert resolve_target_id(rec) == "GILGFVFTL__HLA-A*02:01"


def test_checkpoint_and_embedding_archive_strict_contracts_including_layer0(tmp_path: Path):
    from core_engine.recommender.embedding_archive import (
        load_embedding_archive,
        save_embedding_archive,
    )
    from core_engine.trainer.native.checkpoints import (
        infer_checkpoint_contract,
        normalize_state_dict,
        resolve_checkpoint,
    )

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    last_pt = run_dir / "last.pt"
    best_pt = run_dir / "best.pt"
    last_pt.write_bytes(b"last")
    best_pt.write_bytes(b"best")
    assert resolve_checkpoint(run_dir, purpose="best") == best_pt.resolve()
    assert resolve_checkpoint(run_dir, purpose="resume") == last_pt.resolve()
    assert normalize_state_dict({"state_dict": {"module.w": 1}}) == {"w": 1}
    assert infer_checkpoint_contract({}) == "legacy"

    mat = np.ones((2, 4), dtype=np.float32)
    l0_npz = save_embedding_archive(
        tmp_path / "emb_l0.npz",
        target_ids=["T1", "T2"],
        matrix=mat,
        encoder_source="finetuned",
        model_id="esm2-150M",
        requested_layer=0,
        effective_layer=0,
    )
    vecs0, meta0 = load_embedding_archive(
        l0_npz, expected_encoder_source="finetuned", expected_layer=0, expected_dim=4
    )
    assert set(vecs0) == {"T1", "T2"} and meta0["layer"] == 0
    with pytest.raises(ValueError, match="layer mismatch"):
        load_embedding_archive(
            l0_npz, expected_encoder_source="finetuned", expected_layer=30, expected_dim=4
        )

    l0_json = tmp_path / "emb_l0.json"
    l0_json.write_text(
        json.dumps(
            {
                "metadata": {
                    "encoder_source": "finetuned",
                    "effective_layer": 0,
                    "model_id": "esm2-150M",
                },
                "vectors": {"T1": [1.0, 0.0, 0.0, 0.0], "T2": [0.0, 1.0, 0.0, 0.0]},
            }
        ),
        encoding="utf-8",
    )
    _, jmeta0 = load_embedding_archive(
        l0_json, expected_encoder_source="finetuned", expected_layer=0, expected_dim=4
    )
    assert jmeta0["layer"] == 0
    with pytest.raises(ValueError, match="layer mismatch"):
        load_embedding_archive(
            l0_json, expected_encoder_source="finetuned", expected_layer=30, expected_dim=4
        )

    dup_npz = tmp_path / "dup.npz"
    np.savez_compressed(
        dup_npz,
        target_id=np.asarray(["T1", "T1"], dtype=np.str_),
        finetuned_layer_30=mat,
        encoder_source=np.asarray("finetuned", dtype=np.str_),
        effective_layer=np.asarray(30, dtype=np.int32),
    )
    with pytest.raises(ValueError, match="duplicate target_ids"):
        load_embedding_archive(
            dup_npz, expected_encoder_source="finetuned", expected_layer=30, expected_dim=4
        )

    # Multi-layer NPZ requesting any, layer=0 with vectors MUST reject when layer 0 is absent
    ml_npz = tmp_path / "multilayer_no0.npz"
    np.savez_compressed(
        ml_npz,
        target_id=np.asarray(["T1", "T2"], dtype=np.str_),
        finetuned_layer_1=mat,
        finetuned_layer_30=mat,
        vectors=mat,
        encoder_source=np.asarray("finetuned", dtype=np.str_),
    )
    with pytest.raises(ValueError, match="no matching"):
        load_embedding_archive(
            ml_npz, expected_encoder_source="any", expected_layer=0, expected_dim=4
        )

    # Generic layer_0 archive with encoder_source="finetuned" MUST still succeed under ("any", 0)
    gen0_npz = tmp_path / "generic_l0.npz"
    np.savez_compressed(
        gen0_npz,
        target_id=np.asarray(["T1", "T2"], dtype=np.str_),
        layer_0=mat,
        encoder_source=np.asarray("finetuned", dtype=np.str_),
    )
    g0_vecs, g0_meta = load_embedding_archive(
        gen0_npz, expected_encoder_source="any", expected_layer=0, expected_dim=4
    )
    assert set(g0_vecs) == {"T1", "T2"} and g0_meta["layer"] == 0


def test_trainer_verify_partitions_and_three_cluster_zero_test(tmp_path: Path):
    from core_engine.trainer.data.balanced_pairing import materialize_training_workspace
    from pipeline.trainer_agent.state import TrainerWorkspaceState
    from pipeline.trainer_agent.workspace_tools import handle_verify_partition

    pseudo = "YFAMYGEKVAHTHVDTLYVRYHYYTWAVLAYTWY"
    ws_vt = tmp_path / "ws_vt"
    ws_vt.mkdir()
    (ws_vt / "train_data_fold0.csv").write_text(
        f"pep,hla,ab,label\nPEPA,{pseudo},CAVAAAAW/CASSAAAAF,1\n",
        encoding="utf-8",
    )
    (ws_vt / "valid_data_fold0.csv").write_text(
        f"pep,hla,ab,label\nPEPB,{pseudo},CAVBBBBW/CASSBBBBF,1\n",
        encoding="utf-8",
    )
    (ws_vt / "test_data_fold0.csv").write_text(
        f"pep,hla,ab,label\nPEPB,{pseudo},CAVBBBBW/CASSBBBBF,1\n",
        encoding="utf-8",
    )
    state = TrainerWorkspaceState(run_root=tmp_path / "tr_run", default_asset_root=tmp_path)
    report = handle_verify_partition(state, {"workspace_dir": str(ws_vt), "max_rows_per_file": 1})
    assert report["audit_status"] == "failed"
    assert report["leakage_free_cfw_groups"] is False

    # Empty train with disjoint val/test MUST NOT pass as leakage_free_cfw_groups=True
    ws_empty_tr = tmp_path / "ws_empty_tr"
    ws_empty_tr.mkdir()
    (ws_empty_tr / "train_data_fold0.csv").write_text("pep,hla,ab,label\n", encoding="utf-8")
    (ws_empty_tr / "valid_data_fold0.csv").write_text(
        f"pep,hla,ab,label\nPEPA,{pseudo},CAVAAAAW/CASSAAAAF,1\n", encoding="utf-8"
    )
    (ws_empty_tr / "test_data_fold0.csv").write_text(
        f"pep,hla,ab,label\nPEPB,{pseudo},CAVBBBBW/CASSBBBBF,1\n", encoding="utf-8"
    )
    empty_tr_rep = handle_verify_partition(state, {"workspace_dir": str(ws_empty_tr)})
    assert empty_tr_rep["audit_status"] == "incomplete"
    assert empty_tr_rep["leakage_free_cfw_groups"] is False

    # 3 clusters with test_fraction=0.0 MUST produce 0 test rows in BOTH receipt and test_data_fold0.csv
    pairs3 = [
        {
            "peptide": f"GILGFVFT{i}",
            "mhc_allele": "HLA-A*02:01",
            "pseudo_sequence": pseudo,
            "cdr3a": f"CAVRDSNYQLI{chr(65 + i)}",
            "cdr3b": f"CASSIRSSYEQY{chr(65 + i)}",
            "label": 1,
        }
        for i in range(3)
    ]
    mat_dir = tmp_path / "mat_3c"
    mat_res = materialize_training_workspace(
        pairs3, mat_dir, level="3", val_fraction=0.33, test_fraction=0.0, seed=42
    )
    assert mat_res["test_rows"] == 0
    test_csv = mat_dir / "test_data_fold0.csv"
    assert test_csv.is_file()
    data_lines = [ln for ln in test_csv.read_text(encoding="utf-8").splitlines()[1:] if ln.strip()]
    assert data_lines == []


def test_trainer_dispatch_zero_seed_and_negative_blacklist(tmp_path: Path):
    from pipeline.trainer_agent.dispatch import build_trainer_job_argv

    ws_dir = tmp_path / "ws"
    ws_dir.mkdir()
    bl = ws_dir / "negative_blacklist_corpus.csv"
    bl.write_text("pep,hla\n", encoding="utf-8")
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    ckpt = tmp_path / "best.pt"
    ckpt.write_bytes(b"pt")

    argv, _meta = build_trainer_job_argv(
        job_type="native_eval",
        params={
            "data_dir": str(ws_dir),
            "asset_root": str(tmp_path),
            "checkpoint": str(ckpt),
            "output_json": str(out_dir / "eval.json"),
            "seed": 0,
            "redraw_negatives": True,
        },
    )
    assert "--redraw-negatives" in argv
    assert "--negative-blacklist" in argv
    assert argv[argv.index("--negative-blacklist") + 1] == str(bl.resolve())
    assert "--seed" in argv
    assert argv[argv.index("--seed") + 1] == "0"


def test_recommender_shared_features_and_ensemble_ranking():
    import core_engine.recommender.features as rf
    import exp.recommender.run_research_direction as rrd
    import pipeline.recommender_agent.scoring as sc

    assert rrd.FEATURE_NAMES is rf.FEATURE_NAMES
    assert sc.FEATURE_NAMES is rf.FEATURE_NAMES
    assert len(rf.FEATURE_NAMES) == 38

    class _ItemModel:
        def __init__(self, probs: list[float]) -> None:
            self.probs = probs

        def predict_proba(self, X: np.ndarray) -> np.ndarray:
            p = np.asarray(self.probs[: X.shape[0]], dtype=np.float64)
            return np.column_stack((1.0 - p, p))

    # Candidate order: [I1, I2, I3]
    # seed 17 picks I1 (0.9 vs 0.6 vs 0.1), seed 42 picks I3 (0.0 vs 0.6 vs 0.9)
    # Ensemble mean: [0.45, 0.60, 0.50] -> ONLY ensemble ranks positive I2 at #1!
    m1 = _ItemModel([0.9, 0.6, 0.1])
    m2 = _ItemModel([0.0, 0.6, 0.9])
    items = [
        {"item_id": f"I{i}", "mhc_class": "I", "mhc_species": "human", "paper_ids": ["p1"]}
        for i in range(4)
    ]
    data = rrd.PreparedData(
        task="benchmark",
        embedding_key="finetuned_layer_30",
        items=items,
        item_ids=[x["item_id"] for x in items],
        vectors=np.eye(4, dtype=np.float32),
        background_events=[],
        snapshots={"s0": {"cutoff_month": "2025-01", "events": []}},
        queries=[],
    )
    q = {
        "query_id": "q1",
        "task": "last1",
        "split": "validation",
        "background_snapshot_id": "s0",
        "history_item_indices": [0],
        "positive_indices": [2],
        "history_papers": [{"paper_id": "p1"}],
        "source_weight": 1.0,
    }
    ens_rows = rrd.score_hgb_queries(
        data, [q], {17: m1, 42: m2}, method="hgb", score_mode="ensemble"
    )
    per_seed_rows = rrd.score_hgb_queries(
        data, [q], {17: m1, 42: m2}, method="hgb", score_mode="per_seed"
    )
    assert len(ens_rows) == 1 and ens_rows[0]["seed"] == "ensemble"
    assert ens_rows[0]["NDCG@10"] == pytest.approx(1.0)
    assert all(r["NDCG@10"] < 1.0 for r in per_seed_rows)


def test_trainer_campaign_persists_train_before_eval_and_resumes_eval(tmp_path: Path, monkeypatch):
    import exp.trainer.run_trainer_campaign as rtc

    campaign = sorted(rtc.CAMPAIGN_SPECS)[0]
    root = tmp_path / "campaign"
    assert rtc.main(["--campaign", campaign, "--root", str(root), "plan"]) == 0
    manifest_path = root / f"{campaign}_manifest.json"
    first_id = json.loads(manifest_path.read_text(encoding="utf-8"))["cells"][0]["id"]

    invoked: list[str] = []

    def _fake_run_fail_eval(cmd):
        subcmd = cmd[2]
        invoked.append(subcmd)
        return type("Res", (), {"returncode": 0 if subcmd == "train" else 2})()

    monkeypatch.setattr(rtc.subprocess, "run", _fake_run_fail_eval)
    rc1 = rtc.main(
        [
            "--campaign",
            campaign,
            "--root",
            str(root),
            "--cell-id",
            first_id,
            "--eval-after-train",
            "run",
        ]
    )
    assert rc1 == 2
    assert invoked == ["train", "eval"]
    cell_after_fail = {
        c["id"]: c for c in json.loads(manifest_path.read_text(encoding="utf-8"))["cells"]
    }[first_id]
    assert cell_after_fail["train_status"] == "completed"
    assert cell_after_fail["eval_status"] == "failed"
    assert cell_after_fail["status"] == "train_completed_eval_failed"

    # Re-running MUST skip train and retry ONLY eval
    invoked.clear()
    monkeypatch.setattr(
        rtc.subprocess,
        "run",
        lambda cmd: (invoked.append(cmd[2]), type("Res", (), {"returncode": 0})())[1],
    )
    rc2 = rtc.main(
        [
            "--campaign",
            campaign,
            "--root",
            str(root),
            "--cell-id",
            first_id,
            "--eval-after-train",
            "run",
        ]
    )
    assert rc2 == 0
    assert invoked == ["eval"]


def test_recommender_mailer_enforces_send_gate_and_explicit_staging(tmp_path: Path):
    from pipeline.recommender_agent.mailer import (
        FileStagingDeliveryProvider,
        RecommenderMailer,
        load_delivery_provider,
    )

    assert isinstance(
        load_delivery_provider("staging", allow_send=True), FileStagingDeliveryProvider
    )

    called_modes: list[str] = []

    class _CustomProvider:
        def deliver(self, *, draft, email_draft_path, target_ids, mode, recipient_override=None):
            called_modes.append(mode)
            return {"status": "sent"}

    draft_path = tmp_path / "draft.json"
    draft_path.write_text(
        json.dumps({"researcher_id": "R1", "recipient_email": "r1@example.org", "subject": "hi"}),
        encoding="utf-8",
    )
    mailer = RecommenderMailer(allow_send=False, provider=_CustomProvider())
    res = mailer.dispatch_brief(email_draft_path=draft_path, target_ids=["T1"], mode="send")
    assert res["status"] == "staged_send_gate_disabled"
    assert called_modes == []

    # Existing "sent" outbox entry MUST NOT be overwritten when allow_send=False
    from pipeline.recommender_agent.mailer import build_idempotency_key

    repo_m = SharedWorkspace(tmp_path / "repo_mail_idem")
    idem = build_idempotency_key("R1", ["T1"])
    repo_m.upsert_delivery_outbox(
        idem, {"researcher_id": "R1", "recipient": "r1@example.org", "status": "sent"}
    )
    mailer_idem = RecommenderMailer(
        allow_send=False, shared_repo=repo_m, provider=_CustomProvider()
    )
    res_idem = mailer_idem.dispatch_brief(
        email_draft_path=draft_path, target_ids=["T1"], mode="send"
    )
    assert res_idem["status"] == "already_sent_skipped"
    assert repo_m.read_delivery_outbox()[idem]["status"] == "sent"
    assert called_modes == []


def test_curator_in_process_restores_environ_after_mutation(monkeypatch, tmp_path: Path):
    import os
    import pipeline.curator_agent.cli as ccli

    env_file = tmp_path / "test.env"
    env_file.write_text("", encoding="utf-8")
    monkeypatch.setenv("CURATOR_READING_BATCH_MODE", "direct")
    observed_inside: list[str | None] = []

    def _capture_env(*_a, **_kw):
        observed_inside.append(os.environ.get("CURATOR_READING_BATCH_MODE"))
        raise RuntimeError("sentinel stop after env mutation")

    monkeypatch.setattr(ccli, "resolve_cli_archive_roots", _capture_env)
    with pytest.raises(RuntimeError, match="sentinel stop after env mutation"):
        ccli.run_curator_in_process(
            [
                "--env-file",
                str(env_file),
                "--task",
                "trainer",
                "--reading-batch-mode",
                "diagnostic",
                "--goal",
                "test env restore",
                "--out",
                str(tmp_path / "out"),
                "--max-articles",
                "1",
            ]
        )
    assert observed_inside == ["diagnostic"]
    assert os.environ.get("CURATOR_READING_BATCH_MODE") == "direct"


def test_example_paper_pmc12225687_parses_cleanly():
    from pipeline.curator_agent.cli import _load_existing_inputs
    from pipeline.curator_parsing.sources.fulltext import extract_fulltext_blocks
    from pipeline.curator_parsing.sources.reading_units import markup_reading_units

    repo_root = Path(__file__).resolve().parents[1]
    articles_path = repo_root / "examples" / "articles.jsonl"
    if not articles_path.is_file():
        articles_path = repo_root / "deploy" / "opensource" / "examples" / "articles.jsonl"
    rows = _load_existing_inputs(articles_path)
    assert len(rows) == 1
    assert rows[0]["article"]["pmcid"] == "PMC12225687"
    assert rows[0]["article"]["doi"] == "10.1126/sciadv.ads5589"
    assert "David Gfeller" in rows[0]["article"]["authors"]

    xml_path = repo_root / "examples" / "PMC12225687.xml"
    assert xml_path.is_file()
    blocks = markup_reading_units(extract_fulltext_blocks(xml_path))
    assert len(blocks) > 20
    full_text = "\n".join(str(getattr(b, "text", "")) for b in blocks)
    for token in ("SLLMWITQC", "HLA-A*02:01", "CAVRPTSGGSYIPTF", "CASSYVGNTGELFF"):
        assert token in full_text, f"missing expected token {token!r} in PMC12225687.xml"


def test_cli_optional_env_file_and_missing_explicit_error(tmp_path: Path, monkeypatch):
    from pipeline.recommender_agent import cli as rcli
    from pipeline.trainer_agent import cli as tcli
    from pipeline.workspace import cli as wcli
    from pipeline.workspace.workflow import AgenticWorkflow, WorkflowConfig

    missing_env = tmp_path / "does_not_exist.env"
    for cli_mod, extra_args in (
        (wcli, ["--run-root", str(tmp_path / "w")]),
        (tcli, ["--run-root", str(tmp_path / "t"), "--goal", "inspect"]),
        (rcli, ["--run-root", str(tmp_path / "r"), "--goal", "inspect"]),
    ):
        with pytest.raises(SystemExit) as exc:
            cli_mod.main([*extra_args, "--env-file", str(missing_env)])
        assert exc.value.code != 0

    monkeypatch.chdir(tmp_path)
    wf = AgenticWorkflow(
        WorkflowConfig(
            run_root=tmp_path / "wf",
            skip_curator=True,
            skip_trainer=True,
            skip_recommender=True,
            env_file=Path(".env"),
        )
    )
    assert wf.run()["status"] == "completed"

    import pipeline.curator_agent.cli as ccli

    captured_argv: list[str] = []

    def _fake_curator(argv: list[str]) -> int:
        captured_argv.extend(argv)
        return 0

    monkeypatch.setattr(ccli, "run_curator_in_process", _fake_curator)
    wf_curator = AgenticWorkflow(
        WorkflowConfig(
            run_root=tmp_path / "wf_cur",
            curator_goal="Extract pairs",
            env_file=Path(".env"),
        )
    )
    stage, _ = wf_curator._run_curator_stage()
    assert stage["status"] == "completed"
    assert "--env-file" not in captured_argv


def test_trainer_native_cli_defaults_match_manuscript():
    from scripts.run_trainer_native import read_arguments

    parsed = read_arguments(
        ["train", "--data-dir", "./ws", "--asset-root", "./assets", "--output-dir", "./out"]
    )
    assert parsed.epochs == 100
    assert parsed.learning_rate == pytest.approx(8e-5)
    assert parsed.early_stop == 4
    assert parsed.batch_size == 32
