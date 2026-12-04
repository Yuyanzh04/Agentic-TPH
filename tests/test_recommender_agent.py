"""Regression tests for autonomous RecommenderAgent scoring, holdout validation, and brief verification."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from pipeline.recommender_agent import RecommenderAgent, RecommenderAgentConfig
from pipeline.recommender_agent.scoring import (
    ResearcherRecord,
    deterministic_sequence_embedding,
    normalize_embedding_map,
    run_temporal_holdout_validation,
)

pytestmark = [pytest.mark.recommendation]


class ScriptedRecommenderClient:
    def __init__(self, calls: list[tuple[str, dict[str, Any]]]) -> None:
        self.calls = list(calls)
        self.idx = 0
        self.source = "unit_recommender"
        self.model = "scripted-recommender"

    def complete_tool_call_with_evidence(
        self, **_kwargs: Any
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        name, args = self.calls[self.idx]
        self.idx += 1
        return (
            {"tool_name": name, "arguments": args, "tool_call_id": f"rc_{self.idx:03d}"},
            {
                "provider_source": self.source,
                "model": self.model,
                "response_id": f"r_{self.idx:03d}",
                "finish_reason": "tool_calls",
                "usage": {"prompt_tokens": 80, "completion_tokens": 30},
            },
        )

    def complete_json(self, **_kwargs: Any) -> dict[str, Any]:
        return {
            "text_summary": "Studies murine MHC-II and human HLA-II antigen presentation.",
            "research_focus": ["CD4+ T-cell epitopes"],
            "mhc_preferences": ["HLA-DRB1*01:01", "H-2-IAb"],
            "antigen_preferences": ["autoantigens"],
            "confidence": "medium",
        }


def test_temporal_holdout_prevents_coauthor_component_leakage() -> None:
    targets = {}
    raw_vecs: dict[str, np.ndarray] = {}
    for i in range(10):
        tid = f"T{i:02d}"
        seq = f"PEPTIDE{i:02d}KLMN"
        targets[tid] = {
            "canonical_target_id": tid,
            "peptide_sequence": seq,
            "mhc_allele": "HLA-DRB1*01:01" if i < 5 else "H-2-IAb",
            "norm_mhc_allele": "DRB10101" if i < 5 else "H2IAB",
            "mhc_class": "II",
            "mhc_species": "human" if i < 5 else "mouse",
            "paper_ids": [f"doi:10.1038/p{i}"],
        }
        raw_vecs[tid] = deterministic_sequence_embedding(seq, dim=32)
    embeddings = normalize_embedding_map(raw_vecs)

    # Coauthors A and B share paper doi:10.1038/shared -> must land in same connected component
    researchers = [
        ResearcherRecord("A", "Author A", ("T00", "T01", "T02", "T03"), ("doi:10.1038/shared",)),
        ResearcherRecord("B", "Author B", ("T01", "T02", "T03", "T04"), ("doi:10.1038/shared",)),
        ResearcherRecord("C", "Author C", ("T05", "T06", "T07", "T08"), ("doi:10.1038/indep1",)),
        ResearcherRecord("D", "Author D", ("T06", "T07", "T08", "T09"), ("doi:10.1038/indep2",)),
    ]
    models, report = run_temporal_holdout_validation(
        researchers=researchers,
        targets=targets,
        embeddings=embeddings,
    )
    assert len(models) == 3
    assert report["connected_component_count"] == 3
    assert "hgb" in report["methods"]


def _write_finetuned_layer30_npz(path: Path, target_ids: list[str], seed: int = 13) -> Path:
    rng = np.random.default_rng(seed)
    mat = rng.normal(size=(len(target_ids), 640)).astype(np.float32)
    np.savez_compressed(
        path,
        target_id=np.asarray(target_ids, dtype=np.str_),
        finetuned_layer_30=mat,
        vectors=mat,
        encoder_source=np.asarray("finetuned", dtype=np.str_),
        model_id=np.asarray("esm2-150M", dtype=np.str_),
        requested_layer=np.asarray(30, dtype=np.int32),
        effective_layer=np.asarray(30, dtype=np.int32),
        embedding_dim=np.asarray(640, dtype=np.int32),
    )
    return path


def test_standalone_recommender_agent_rejects_premature_submit(tmp_path: Path) -> None:
    pseudo = "QEFFIASGAAVDAIMWLFLECYDLQRATYHVGFT"
    targets = [
        {
            "canonical_target_id": f"T{i}",
            "target_id": f"T{i}",
            "peptide_sequence": f"AAAPEPTIDE{i}V",
            "mhc_allele": "HLA-DRB1*01:01",
            "norm_mhc_allele": "DRB10101",
            "mhc_class": "II",
            "mhc_species": "human",
            "pseudo_sequence": pseudo,
            "paper_ids": [f"doi:10.1038/paper{i}"],
        }
        for i in range(6)
    ]
    t_path = tmp_path / "targets.json"
    t_path.write_text(json.dumps(targets), encoding="utf-8")

    authors = [
        {
            "researcher_id": f"R{i}",
            "display_name": f"Investigator {i}",
            "history_target_ids": [f"T{i}", f"T{i + 1}", f"T{i + 2}"],
            "paper_ids": [f"doi:10.1038/paper{i}"],
        }
        for i in range(3)
    ]
    a_path = tmp_path / "authors.json"
    a_path.write_text(json.dumps(authors), encoding="utf-8")

    client = ScriptedRecommenderClient(
        [
            # Premature submit before inspection -> gate_pending
            ("submit_recommender_delivery", {"summary": "Too early"}),
            ("inspect_histories_and_representations", {}),
            ("synthesize_researcher_profiles", {"researcher_ids": ["R0"]}),
            ("score_history_and_representations", {"researcher_ids": ["R0"], "top_k": 2}),
            # Submit before evidence verification -> gate_pending
            ("submit_recommender_delivery", {"summary": "Still missing report audit"}),
            ("synthesize_evidence_linked_reports", {"researcher_ids": ["R0"]}),
            ("submit_recommender_delivery", {"summary": "Verified briefs ready."}),
        ]
    )
    emb_path = _write_finetuned_layer30_npz(
        tmp_path / "pmhc_layer30.npz", [t["canonical_target_id"] for t in targets]
    )
    agent = RecommenderAgent(
        RecommenderAgentConfig(
            run_root=tmp_path / "rec_run",
            author_histories_path=a_path,
            candidate_targets_path=t_path,
            embeddings_path=emb_path,
        ),
        clients=[client],
    )
    res = agent.run("Recommend verified MHC class I and II targets for R0.")
    assert res["status"] == "completed"
    traj = [
        json.loads(line)
        for line in (tmp_path / "rec_run" / "trajectory.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    assert traj[0]["tool_status"] == "gate_pending"
    assert traj[4]["tool_status"] == "gate_pending"
    assert traj[-1]["tool_status"] == "submitted"


def test_continual_shared_repo_reasoning_reports_and_idempotent_mail(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from pipeline.workspace.store import SharedRepository

    sent_messages: list[Any] = []

    class DummySMTP:
        def __init__(self, host: str, port: int, timeout: int = 30) -> None:
            self.host = host
            self.port = port

        def __enter__(self) -> "DummySMTP":
            return self

        def __exit__(self, *exc: object) -> None:
            return None

        def starttls(self) -> None:
            return None

        def login(self, user: str, pwd: str) -> None:
            return None

        def send_message(self, msg: Any) -> None:
            sent_messages.append(msg)

    monkeypatch.setattr("smtplib.SMTP", DummySMTP)
    monkeypatch.setenv("RECOMMENDER_MAIL_HOST", "mail.example.org")
    monkeypatch.setenv("RECOMMENDER_MAIL_FROM", "noreply@example.org")

    shared_root = tmp_path / "shared_repo"
    repo = SharedRepository(shared_root)

    # Round 1: Curator writes delivery/recommendation/interest_records.jsonl
    cur_r1 = tmp_path / "curator_round1"
    (cur_r1 / "delivery" / "recommendation").mkdir(parents=True)
    r1_obs = [
        {
            "observation_id": f"obs-{i}",
            "values": {
                "antigen.epitope": f"PEPTIDE{i}A",
                "mhc.allele": "HLA-A*02:01" if i < 4 else "H-2-Db",
                "mhc.class": "I",
                "mhc.species": "human" if i < 4 else "mouse",
            },
            "source": {
                "article_ids": [f"doi:10.1038/r1.{i}"],
                "title": f"Study {i}",
                "authors": [
                    {
                        "researcher_id": "R_ALICE" if i < 2 else ("R_BOB" if i < 4 else "R_CHEN"),
                        "name": "Alice Lab" if i < 2 else ("Bob Lab" if i < 4 else "Chen Lab"),
                        "email": "alice@example.org" if i < 2 else "bob@example.org",
                    }
                ],
            },
        }
        for i in range(6)
    ]
    (cur_r1 / "delivery" / "recommendation" / "interest_records.jsonl").write_text(
        "".join(json.dumps(x) + "\n" for x in r1_obs),
        encoding="utf-8",
    )
    repo.ingest_curator_delivery(curator_run_root=cur_r1, producer="curator")
    ingested_targets = json.loads(
        (repo.store_dir / "candidate_targets.json").read_text(encoding="utf-8")
    )
    shared_emb_npz = _write_finetuned_layer30_npz(
        tmp_path / "shared_pmhc_layer30.npz",
        [str(t["canonical_target_id"]) for t in ingested_targets],
    )
    repo.publish_slot(
        slot="pmhc_embeddings_and_tcr_scores",
        producer="trainer",
        payload={
            "representation_layer": "finetuned/layer_30",
            "embeddings_path": str(shared_emb_npz),
            "embeddings_or_scores_path": str(shared_emb_npz),
        },
        summary={"representation_layer": "finetuned/layer_30", "has_embeddings": True},
    )

    # Round 1 RecommenderAgent inspects, reasons over R_ALICE, profiles, scores, builds reports & sends mail
    c1 = ScriptedRecommenderClient(
        [
            ("inspect_histories_and_representations", {}),
            ("inspect_researcher_and_evidence", {"researcher_id": "R_ALICE", "nearest_k": 3}),
            (
                "synthesize_researcher_profiles",
                {"researcher_ids": ["R_ALICE", "R_BOB"], "incremental_only": True},
            ),
            ("score_history_and_representations", {"researcher_ids": ["R_ALICE"], "top_k": 2}),
            ("synthesize_evidence_linked_reports", {"researcher_ids": ["R_ALICE"]}),
            (
                "dispatch_recommendation_emails",
                {"researcher_ids": ["R_ALICE"], "mode": "send"},
            ),
            ("submit_recommender_delivery", {"summary": "Round 1 reports sent."}),
        ]
    )
    agent_r1 = RecommenderAgent(
        RecommenderAgentConfig(
            run_root=tmp_path / "rec_r1",
            shared_repo_root=shared_root,
            allow_email_send=True,
        ),
        clients=[c1],
    )
    res1 = agent_r1.run("Inspect Alice trajectory, generate reports, and send email.")
    assert res1["status"] == "completed"
    assert len(sent_messages) == 1
    assert (tmp_path / "rec_r1" / "reports" / "R_ALICE" / "report.md").is_file()
    assert (tmp_path / "rec_r1" / "reports" / "R_ALICE" / "report.html").is_file()

    # Round 2: Duplicate dispatch without target changes is skipped via SharedRepository outbox,
    # then recording feedback updates targets and reuses R_BOB cached profile!
    c2 = ScriptedRecommenderClient(
        [
            ("inspect_histories_and_representations", {}),
            (
                "synthesize_researcher_profiles",
                {"researcher_ids": ["R_BOB"], "incremental_only": True},
            ),
            ("score_history_and_representations", {"researcher_ids": ["R_ALICE"], "top_k": 2}),
            ("synthesize_evidence_linked_reports", {"researcher_ids": ["R_ALICE"]}),
            (
                "dispatch_recommendation_emails",
                {"researcher_ids": ["R_ALICE"], "mode": "send"},
            ),
            (
                "record_researcher_feedback",
                {
                    "researcher_id": "R_ALICE",
                    "preferred_mhc_alleles": ["H-2-Db"],
                    "notes": "Expanding into murine H-2-Db validation.",
                },
            ),
            (
                "submit_recommender_delivery",
                {"summary": "Round 2 idempotent check & feedback recorded."},
            ),
        ]
    )
    agent_r2 = RecommenderAgent(
        RecommenderAgentConfig(
            run_root=tmp_path / "rec_r2",
            shared_repo_root=shared_root,
            allow_email_send=True,
        ),
        clients=[c2],
    )
    res2 = agent_r2.run("Run continual Round 2 check and record feedback.")
    assert res2["status"] == "completed"
    # Idempotency prevented duplicate send for identical target set!
    assert len(sent_messages) == 1
    receipts = json.loads(
        (tmp_path / "rec_r2" / "delivery" / "dispatch_receipts.json").read_text(encoding="utf-8")
    )["receipts"]
    assert receipts[0]["status"] == "already_sent_skipped"
    assert len(repo.read_feedback_events()) == 1


def test_single_component_and_missing_explicit_embeddings_fail_closed(tmp_path: Path) -> None:
    targets = {
        f"T{i}": {
            "canonical_target_id": f"T{i}",
            "peptide_sequence": f"PEPTIDE{i}AAA",
            "mhc_allele": "HLA-A*02:01",
            "norm_mhc_allele": "A0201",
            "mhc_class": "I",
            "mhc_species": "human",
            "paper_ids": ["doi:10.1000/shared"],
        }
        for i in range(4)
    }
    embeddings = normalize_embedding_map(
        {
            k: deterministic_sequence_embedding(v["peptide_sequence"], dim=32)
            for k, v in targets.items()
        }
    )
    # Two coauthors sharing the same paper form only 1 connected component -> must fail closed!
    coauthors = [
        ResearcherRecord("R1", "Synthetic 1", ("T0", "T1"), ("doi:10.1000/shared",)),
        ResearcherRecord("R2", "Synthetic 2", ("T2", "T3"), ("doi:10.1000/shared",)),
    ]
    with pytest.raises(ValueError, match="at least 2 independent coauthor connected components"):
        run_temporal_holdout_validation(
            researchers=coauthors,
            targets=targets,
            embeddings=embeddings,
        )

    # Explicit non-existent embeddings_path must fail closed rather than silently falling back to k-mer
    with pytest.raises(FileNotFoundError, match="explicit embeddings_path does not exist"):
        RecommenderAgent(
            RecommenderAgentConfig(
                run_root=tmp_path / "bad_emb",
                embeddings_path=tmp_path / "typo_layer30.npz",
            ),
            clients=[ScriptedRecommenderClient([])],
        )


def test_curator_handoff_mhc_classification_and_chronological_order(tmp_path: Path) -> None:
    from pipeline.workspace.store import SharedRepository

    repo = SharedRepository(tmp_path / "shared_repo")
    cur_run = tmp_path / "curator_run"
    trainer_dir = cur_run / "delivery" / "trainer"
    rec_dir = cur_run / "delivery" / "recommendation"
    trainer_dir.mkdir(parents=True)
    rec_dir.mkdir(parents=True)

    eligible_pair = {
        "observation_id": "obs_synth_001",
        "association_status": "positive",
        "label": 1,
        "antigen.epitope": "PKYVKQNTLKLAT",
        "mhc.allele": "HLA-DRB1*01:01",
        "alpha.cdr3": "CAVRDSNYQLIW",
        "beta.cdr3": "CASSIRSSYEQYF",
        "reference_id": "doi:10.1000/paper2022",
        "source": {
            "doi": "10.1000/paper2022",
            "published_at": "2022-06-15",
            "authors": [{"name": "Synthetic Investigator", "researcher_id": "R_SYNTH_1"}],
        },
    }
    backfill_interest = [
        {
            "observation_id": "obs_synth_002",
            "antigen.epitope": "GILGFVFTL",
            "mhc.allele": "HLA-A*02:01",
            "reference_id": "doi:10.1000/paper2018",
            "source": {
                "doi": "10.1000/paper2018",
                "published_at": "2018-02-10",
                "authors": [{"name": "Synthetic Investigator", "researcher_id": "R_SYNTH_1"}],
            },
        },
        {
            "observation_id": "obs_synth_003",
            "antigen.epitope": "SIINFEKL",
            "mhc.allele": "UNSPECIFIED_CUSTOM_LOCUS",
            "reference_id": "doi:10.1000/paper2020",
            "source": {
                "doi": "10.1000/paper2020",
                "published_at": "2020-09",
                "authors": [{"name": "Synthetic Investigator", "researcher_id": "R_SYNTH_1"}],
            },
        },
    ]
    (trainer_dir / "eligible_records.jsonl").write_text(
        json.dumps(eligible_pair) + "\n", encoding="utf-8"
    )
    (rec_dir / "interest_records.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in backfill_interest), encoding="utf-8"
    )

    first = repo.ingest_curator_delivery(curator_run_root=cur_run)
    assert first["curated_binding_pairs"]["summary"]["added_pair_count"] == 1
    second = repo.ingest_curator_delivery(curator_run_root=cur_run)
    assert second["curated_binding_pairs"]["summary"]["added_pair_count"] == 0

    targets_saved = {
        r["canonical_target_id"]: r
        for r in json.loads((repo.store_dir / "candidate_targets.json").read_text(encoding="utf-8"))
    }
    drb1 = targets_saved["PKYVKQNTLKLAT__HLA-DRB1*01:01"]
    assert drb1["mhc_class"] == "II"
    assert drb1["mhc_species"] == "human"
    unk = targets_saved["SIINFEKL__UNSPECIFIED_CUSTOM_LOCUS"]
    assert unk["mhc_class"] == "unknown"
    assert unk["mhc_species"] == "unknown"

    authors_saved = {
        r["researcher_id"]: r
        for r in json.loads((repo.store_dir / "author_histories.json").read_text(encoding="utf-8"))
    }
    cp_ids = [cp["paper_id"] for cp in authors_saved["R_SYNTH_1"]["chronological_papers"]]
    assert cp_ids == ["doi:10.1000/paper2018", "doi:10.1000/paper2020", "doi:10.1000/paper2022"]


def test_recommender_scoring_38_feature_hgb_contract() -> None:
    from pipeline.recommender_agent.scoring import FEATURE_NAMES, HGB_SEEDS, fit_three_seed_hgb

    assert len(FEATURE_NAMES) == 38
    assert HGB_SEEDS == (17, 42, 73)
    X = np.random.default_rng(0).normal(size=(40, 38)).astype(np.float32)
    y = np.array([1, 0] * 20, dtype=np.int32)
    models = fit_three_seed_hgb(X, y)
    assert len(models) == 3
    assert models[0].max_leaf_nodes == 31
    assert models[0].learning_rate == pytest.approx(0.1)
    assert models[0].l2_regularization == pytest.approx(0.1)


def test_visual_settings_loading_and_trainer_eval_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from connectors.visual_settings import load_visual_settings
    from scripts.run_trainer_native import read_arguments

    for k in (
        "CURATOR_VISUAL_API_KEY",
        "CURATOR_VISUAL_API_BASE",
        "CURATOR_VISUAL_LLM_CLIENT",
    ):
        monkeypatch.delenv(k, raising=False)

    neighbor = tmp_path / "agentic-tph-other"
    neighbor.mkdir()
    (neighbor / ".env").write_text("CURATOR_VISUAL_API_KEY=SHOULD_NOT_BE_READ\n", encoding="utf-8")

    project_dir = tmp_path / "workspace_root"
    project_dir.mkdir()
    (project_dir / ".env").write_text(
        "CURATOR_VISUAL_API_BASE=https://api.example.org/v1\n"
        "CURATOR_VISUAL_API_KEY=clean_template_key\n",
        encoding="utf-8",
    )
    monkeypatch.chdir(project_dir)
    cfg = load_visual_settings(main_repo_root=project_dir)
    assert cfg["key"] == "clean_template_key"
    assert cfg["base"] == "https://api.example.org/v1"

    parsed = read_arguments(
        [
            "eval",
            "--test-csv",
            str(tmp_path / "eval_pairs.csv"),
            "--asset-root",
            str(tmp_path / "assets"),
            "--checkpoint",
            str(tmp_path / "model.pt"),
            "--output-json",
            str(tmp_path / "eval_out.json"),
        ]
    )
    assert parsed.test_csv == tmp_path / "eval_pairs.csv"
    assert parsed.output_json == tmp_path / "eval_out.json"


def test_author_disambiguation_and_pseudosequence_enrichment(tmp_path: Path) -> None:
    from pipeline.workspace import SharedRepository

    repo = SharedRepository(tmp_path / "shared")
    cur = tmp_path / "cur_round"
    (cur / "delivery" / "trainer").mkdir(parents=True)
    (cur / "delivery" / "recommendation").mkdir(parents=True)

    rows = [
        {
            "observation_id": "obs_a1",
            "values": {
                "antigen.epitope": "GILGFVFTL",
                "mhc.allele": "HLA-A*02:01",
                "alpha.cdr3": "CAVRDSNYQLIW",
                "beta.cdr3": "CASSIRSSYEQYF",
            },
            "source": {
                "doi": "doi:10.1000/a1",
                "published_at": "2021-01",
                "authors": [
                    {"name": "Jane Doe", "orcid": "0000-0001-2345-6789", "email": "jane@lab.org"}
                ],
            },
        },
        {
            "observation_id": "obs_a2",
            "values": {
                "antigen.epitope": "NLVPMVATV",
                "mhc.allele": "HLA-A*02:01",
                "alpha.cdr3": "CAVRGGSNYKLTF",
                "beta.cdr3": "CASSLAPGATNEKLFF",
            },
            "source": {
                "doi": "doi:10.1000/a2",
                "published_at": "2022-06",
                "authors": [{"name": "J. Doe", "email": "JANE@lab.org"}],
            },
        },
    ]
    (cur / "delivery" / "trainer" / "eligible_records.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows)
    )
    (cur / "delivery" / "recommendation" / "interest_records.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows)
    )
    repo.ingest_curator_delivery(curator_run_root=cur)

    authors = json.loads((repo.store_dir / "author_histories.json").read_text())
    assert len(authors) == 1
    assert authors[0]["researcher_id"] == "orcid:0000-0001-2345-6789"
    assert len(authors[0]["history_target_ids"]) == 2
    assert authors[0]["species_counts"]["human"] == 2

    targets = json.loads((repo.store_dir / "candidate_targets.json").read_text())
    assert all(len(t["pseudo_sequence"]) == 34 for t in targets)

    assert len(repo.read_pairs_store()) == 2


def test_species_mhc_gated_three_tier_adaptive_hybrid_and_pdf_export(tmp_path: Path) -> None:
    from pipeline.recommender_agent.reporting import render_pdf_report
    from pipeline.recommender_agent.scoring import build_corpus_statistics, rank_adaptive_hybrid

    targets = {
        "GILGFVFTL__HLA-A*02:01": {
            "target_id": "GILGFVFTL__HLA-A*02:01",
            "peptide_sequence": "GILGFVFTL",
            "mhc_allele": "HLA-A*02:01",
            "mhc_class": "I",
            "mhc_species": "human",
            "antigen": "M1",
            "category": "viral",
            "paper_ids": ["doi:10.1000/1"],
        },
        "NLVPMVATV__HLA-A*02:01": {
            "target_id": "NLVPMVATV__HLA-A*02:01",
            "peptide_sequence": "NLVPMVATV",
            "mhc_allele": "HLA-A*02:01",
            "mhc_class": "I",
            "mhc_species": "human",
            "antigen": "pp65",
            "category": "viral",
            "paper_ids": ["doi:10.1000/2"],
        },
        "ELAGIGILTV__HLA-A*02:01": {
            "target_id": "ELAGIGILTV__HLA-A*02:01",
            "peptide_sequence": "ELAGIGILTV",
            "mhc_allele": "HLA-A*02:01",
            "mhc_class": "I",
            "mhc_species": "human",
            "antigen": "MART1",
            "category": "melanoma_tumor",
            "paper_ids": ["doi:10.1000/3"],
        },
        "SLLMWITQC__HLA-A*02:01": {
            "target_id": "SLLMWITQC__HLA-A*02:01",
            "peptide_sequence": "SLLMWITQC",
            "mhc_allele": "HLA-A*02:01",
            "mhc_class": "I",
            "mhc_species": "human",
            "antigen": "NYESO1",
            "category": "melanoma_tumor",
            "paper_ids": ["doi:10.1000/4"],
        },
        "NOVELPEPT__HLA-A*02:01": {
            "target_id": "NOVELPEPT__HLA-A*02:01",
            "peptide_sequence": "NOVELPEPT",
            "mhc_allele": "HLA-A*02:01",
            "mhc_class": "I",
            "mhc_species": "human",
            "antigen": "NeoX",
            "category": "melanoma_tumor",
            "paper_ids": ["doi:10.1000/5"],
        },
        "PKYVKQNTLKLAT__HLA-DRB1*01:01": {
            "target_id": "PKYVKQNTLKLAT__HLA-DRB1*01:01",
            "peptide_sequence": "PKYVKQNTLKLAT",
            "mhc_allele": "HLA-DRB1*01:01",
            "mhc_class": "II",
            "mhc_species": "human",
            "antigen": "HA",
            "category": "viral",
            "paper_ids": ["doi:10.1000/6"],
        },
        "GELIGILNAAKVPAD__HLA-DRB1*01:01": {
            "target_id": "GELIGILNAAKVPAD__HLA-DRB1*01:01",
            "peptide_sequence": "GELIGILNAAKVPAD",
            "mhc_allele": "HLA-DRB1*01:01",
            "mhc_class": "II",
            "mhc_species": "human",
            "antigen": "TPI",
            "category": "autoimmune",
            "paper_ids": ["doi:10.1000/7"],
        },
        "ISQAVHAAHAEINEAGR__H-2-IAb": {
            "target_id": "ISQAVHAAHAEINEAGR__H-2-IAb",
            "peptide_sequence": "ISQAVHAAHAEINEAGR",
            "mhc_allele": "H-2-IAb",
            "mhc_class": "II",
            "mhc_species": "mouse",
            "antigen": "OVA",
            "category": "murine_tumor",
            "paper_ids": ["doi:10.1000/8"],
        },
        "EAWGALANWAVDSA__H-2-IAb": {
            "target_id": "EAWGALANWAVDSA__H-2-IAb",
            "peptide_sequence": "EAWGALANWAVDSA",
            "mhc_allele": "H-2-IAb",
            "mhc_class": "II",
            "mhc_species": "mouse",
            "antigen": "MC38",
            "category": "murine_tumor",
            "paper_ids": ["doi:10.1000/9"],
        },
    }
    emb = normalize_embedding_map(
        {
            tid: deterministic_sequence_embedding(meta["peptide_sequence"])
            for tid, meta in targets.items()
        }
    )
    r_rich = ResearcherRecord(
        "R_RICH",
        "Rich Human HLA-I",
        ("GILGFVFTL__HLA-A*02:01", "NLVPMVATV__HLA-A*02:01", "ELAGIGILTV__HLA-A*02:01"),
        ("doi:10.1000/1", "doi:10.1000/2", "doi:10.1000/3"),
    )
    r_other = ResearcherRecord(
        "R_OTHER",
        "Other Human HLA-I",
        ("GILGFVFTL__HLA-A*02:01", "SLLMWITQC__HLA-A*02:01"),
        ("doi:10.1000/1", "doi:10.1000/4"),
    )
    r_sparse = ResearcherRecord(
        "R_SPARSE", "Sparse Human HLA-II", ("PKYVKQNTLKLAT__HLA-DRB1*01:01",), ("doi:10.1000/6",)
    )
    stats = build_corpus_statistics(
        targets,
        [r_rich.history_target_ids, r_other.history_target_ids, r_sparse.history_target_ids],
    )
    all_cands = list(targets.keys())

    rich_rows, rich_meta = rank_adaptive_hybrid(
        visible_history=r_rich.history_target_ids,
        candidate_ids=[c for c in all_cands if c not in set(r_rich.history_target_ids)],
        targets=targets,
        embeddings=emb,
        stats=stats,
        fitted_models=[],
        profile={
            "antigen_preferences": ["melanoma_tumor"],
            "mhc_preferences": ["HLA-A*02:01"],
            "confidence": "high",
        },
        top_k=2,
    )
    assert rich_meta["routing_tier"] == "rich_history"
    assert all(
        targets[r["target_id"]]["mhc_species"] == "human"
        and targets[r["target_id"]]["mhc_class"] == "I"
        for r in rich_rows
    )
    assert any(r["cold_start_novel_target"] for r in rich_rows)

    sparse_rows, sparse_meta = rank_adaptive_hybrid(
        visible_history=r_sparse.history_target_ids,
        candidate_ids=[c for c in all_cands if c not in set(r_sparse.history_target_ids)],
        targets=targets,
        embeddings=emb,
        stats=stats,
        fitted_models=[],
        top_k=1,
    )
    assert sparse_meta["routing_tier"] == "sparse_history"
    assert sparse_rows[0]["target_id"] == "GELIGILNAAKVPAD__HLA-DRB1*01:01"

    cold_rows, cold_meta = rank_adaptive_hybrid(
        visible_history=(),
        candidate_ids=all_cands,
        targets=targets,
        embeddings=emb,
        stats=stats,
        fitted_models=[],
        profile={
            "species_scope": ["mouse"],
            "mhc_class_scope": ["II"],
            "antigen_preferences": ["murine_tumor"],
            "mhc_preferences": ["H-2-IAb"],
        },
        feedback_events=[{"preferred_species": ["mouse"], "preferred_mhc_classes": ["II"]}],
        top_k=2,
    )
    assert cold_meta["routing_tier"] == "cold_start"
    assert all(
        targets[r["target_id"]]["mhc_species"] == "mouse"
        and targets[r["target_id"]]["mhc_class"] == "II"
        for r in cold_rows
    )

    pdf_path = render_pdf_report(
        ["# Target & TCR Brief", "Candidate: EAWGALANWAVDSA (H-2-IAb)"], tmp_path / "report.pdf"
    )
    pdf_bytes = pdf_path.read_bytes()
    assert pdf_bytes.startswith(b"%PDF-1.4") and b"EAWGALANWAVDSA" in pdf_bytes


def test_interactive_target_investigator_query_and_external_tool_extension(tmp_path: Path) -> None:
    from pipeline.workspace import SharedRepository, ToolExtensionRegistry, load_external_tools

    repo = SharedRepository(tmp_path / "shared_qa")
    cur = tmp_path / "cur_qa"
    (cur / "delivery" / "trainer").mkdir(parents=True)
    (cur / "delivery" / "recommendation").mkdir(parents=True)
    row = {
        "observation_id": "q1",
        "values": {
            "antigen.epitope": "SIINFEKL",
            "mhc.allele": "H-2-Kb",
            "alpha.cdr3": "CAASDNYQLIW",
            "beta.cdr3": "CASSRANYEQYF",
        },
        "source": {
            "doi": "doi:10.1000/ova2023",
            "authors": [{"name": "Murine Lab", "orcid": "0000-0009-0000-1111"}],
        },
    }
    (cur / "delivery" / "trainer" / "eligible_records.jsonl").write_text(json.dumps(row) + "\n")
    (cur / "delivery" / "recommendation" / "interest_records.jsonl").write_text(
        json.dumps(row) + "\n"
    )
    repo.ingest_curator_delivery(curator_run_root=cur)

    npz_file = tmp_path / "layer30.npz"
    np.savez_compressed(
        npz_file,
        target_id=np.asarray(["SIINFEKL__H-2-Kb"], dtype=np.str_),
        finetuned_layer_30=np.ones((1, 640), dtype=np.float32),
        layer_30=np.ones((1, 640), dtype=np.float32),
        effective_layer=np.asarray(30, dtype=np.int32),
    )

    plugin_py = tmp_path / "ext_plugin.py"
    plugin_py.write_text(
        "from pipeline.workspace import agent_tool\n\n"
        "@agent_tool(description='Compute peptide net charge at neutral pH.')\n"
        "def compute_peptide_charge(peptide: str) -> dict:\n"
        "    pos = sum(c in 'KR' for c in peptide.upper())\n"
        "    neg = sum(c in 'DE' for c in peptide.upper())\n"
        "    return {'peptide': peptide.upper(), 'net_charge': pos - neg}\n",
        encoding="utf-8",
    )
    loaded_tools = load_external_tools([str(plugin_py)])
    assert len(loaded_tools) == 1 and loaded_tools[0].name == "compute_peptide_charge"

    reg = ToolExtensionRegistry()

    @reg.tool(description="Echo laboratory assay tag.")
    def assay_echo(tag: str) -> dict:
        return {"echo": tag}

    client = ScriptedRecommenderClient(
        [
            ("query_target_investigators", {"peptide": "SIINFEKL"}),
            ("compute_peptide_charge", {"peptide": "SIINFEKL"}),
            ("assay_echo", {"tag": "tetramer_panel"}),
            (
                "answer_scientific_query",
                {
                    "answer_markdown": "SIINFEKL (H-2-Kb) was studied by Murine Lab (`doi:10.1000/ova2023`).",
                    "cited_target_ids": ["SIINFEKL__H-2-Kb"],
                    "cited_researcher_ids": ["orcid:0000-0009-0000-1111"],
                    "cited_paper_ids": ["doi:10.1000/ova2023"],
                },
            ),
        ]
    )
    agent = RecommenderAgent(
        RecommenderAgentConfig(
            run_root=tmp_path / "rec_interactive",
            shared_repo_root=repo.root,
            embeddings_path=npz_file,
            tool_plugins=(str(plugin_py),),
        ),
        clients=[client],
        extra_tools=reg.definitions(),
    )
    res = agent.run("Which investigators studied SIINFEKL?")
    assert res["status"] == "completed"
    assert res["submission"]["mode"] == "interactive_scientific_query"
    assert "SIINFEKL" in res["submission"]["answer_markdown"]


def test_de_novo_pmhc_prediction_edit_distance_and_curator_plugin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import torch
    from core_engine.trainer.native import representations as rep_mod
    from pipeline.curator_agent.agent import CuratorAgent
    from pipeline.curator_agent.cli import build_parser as build_curator_parser
    from pipeline.workspace import SharedRepository

    class _DummyTokenizer:
        pad_token_id = 1
        cls_token_id = 0
        eos_token_id = 2

        def __call__(self, seqs, **_kwargs):
            bsz = len(seqs)
            ids = torch.tensor([[0, 5, 6, 2] for _ in range(bsz)], dtype=torch.long)
            return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}

    class _DummyEncoder(torch.nn.Module):
        def forward(self, input_ids=None, **_kwargs):
            bsz, seqlen = input_ids.shape
            hidden = torch.ones((bsz, seqlen, 640), dtype=torch.float32) * 0.5
            return type("Out", (), {"last_hidden_state": hidden, "hidden_states": (hidden,)})()

    class _DummyClassifier(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.encoder = _DummyEncoder()

        def forward(self, input_ids):
            bsz = input_ids.shape[0]
            logits = torch.zeros((bsz, 2), dtype=torch.float32)
            logits[:, 1] = 1.25
            return logits

    monkeypatch.setattr(rep_mod, "load_tokenizer", lambda *_a, **_kw: _DummyTokenizer())
    monkeypatch.setattr(rep_mod, "build_model", lambda *_a, **_kw: _DummyClassifier())
    monkeypatch.setattr(
        rep_mod,
        "load_checkpoint",
        lambda *_a, **_kw: {
            "model_id": "esm2-150M",
            "level": "3",
            "pep_max_len": 30,
            "tcr_max_len": 28,
            "hla_max_len": 34,
            "state_dict": {},
        },
    )
    monkeypatch.setattr(
        rep_mod,
        "encode_batch",
        lambda _tok, tcr_s, _pmhc_s, **_kw: torch.ones((len(tcr_s), 8), dtype=torch.long),
    )

    repo = SharedRepository(tmp_path / "shared_dn")
    cur = tmp_path / "cur_dn"
    (cur / "delivery" / "trainer").mkdir(parents=True)
    (cur / "delivery" / "recommendation").mkdir(parents=True)
    rows = [
        {
            "observation_id": "d1",
            "values": {
                "antigen.epitope": "SIINFEKL",
                "mhc.allele": "H-2-Kb",
                "alpha.cdr3": "CAASDNYQLIW",
                "beta.cdr3": "CASSRANYEQYF",
            },
            "source": {
                "doi": "doi:10.1000/ova1",
                "authors": [{"name": "David Sato", "orcid": "0000-0005-7777-8888"}],
            },
        },
        {
            "observation_id": "d2",
            "values": {
                "antigen.epitope": "ASNENMETM",
                "mhc.allele": "H-2-Db",
                "alpha.cdr3": "CAVSGFASALTF",
                "beta.cdr3": "CASSGGSNERLFF",
            },
            "source": {
                "doi": "doi:10.1000/np2",
                "authors": [{"name": "David Sato", "orcid": "0000-0005-7777-8888"}],
            },
        },
    ]
    (cur / "delivery" / "trainer" / "eligible_records.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows)
    )
    (cur / "delivery" / "recommendation" / "interest_records.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows)
    )
    repo.ingest_curator_delivery(curator_run_root=cur)

    fake_ckpt = tmp_path / "pan_best.pt"
    fake_ckpt.write_bytes(b"PT")
    repo.publish_slot(
        slot="predictor_checkpoints",
        producer="trainer",
        payload={"model_id": "esm2-150M", "checkpoint_uris": [str(fake_ckpt)]},
        summary={"checkpoint_count": 1},
    )

    client = ScriptedRecommenderClient(
        [
            (
                "predict_de_novo_pmhc_and_neighbors",
                {"peptide": "SIITFEKL", "mhc_allele": "H-2-Kb", "device": "cpu"},
            ),
            (
                "answer_scientific_query",
                {
                    "answer_markdown": "De novo peptide SIITFEKL (d=1 from SIINFEKL, studied by David Sato in doi:10.1000/ova1) scored.",
                    "cited_target_ids": ["SIITFEKL__H-2-Kb", "SIINFEKL__H-2-Kb"],
                    "cited_researcher_ids": ["orcid:0000-0005-7777-8888"],
                    "cited_paper_ids": ["doi:10.1000/ova1"],
                },
            ),
        ]
    )
    agent = RecommenderAgent(
        RecommenderAgentConfig(
            run_root=tmp_path / "rec_denovo",
            shared_repo_root=repo.root,
            asset_root=tmp_path,
        ),
        clients=[client],
    )
    res = agent.run("Predict TCRs and neighbor labs for unpublished neoantigen SIITFEKL on H-2-Kb.")
    assert res["status"] == "completed"
    traj = [
        json.loads(line)
        for line in (tmp_path / "rec_denovo" / "trajectory.jsonl").read_text().splitlines()
    ]
    dn_out = traj[0]["tool_result"]
    assert dn_out["in_curated_catalog"] is False
    assert dn_out["min_edit_distance_same_domain"] == 1
    assert dn_out["distance_stratum"] == "single_substitution_neighbor (d=1)"
    assert dn_out["distance_reference_scope"] == "workspace_target_catalog"
    assert len(dn_out["predicted_tcr_clonotypes"]) >= 1
    assert dn_out["nearest_edit_distance_targets"][0]["target_id"] == "SIINFEKL__H-2-Kb"

    # Verify CuratorAgent CLI & runtime --tool-plugin integration
    plugin_py = tmp_path / "curator_plugin.py"
    plugin_py.write_text(
        "from pipeline.workspace import agent_tool\n\n"
        "@agent_tool(description='Normalize lab clone prefix.')\n"
        "def normalize_clone_tag(tag: str) -> dict:\n"
        "    return {'normalized_tag': tag.strip().upper()}\n",
        encoding="utf-8",
    )
    c_parsed = build_curator_parser().parse_args(
        [
            "--task",
            "trainer",
            "--goal",
            "Test plugin",
            "--out",
            str(tmp_path / "c_out"),
            "--env-file",
            str(tmp_path / ".env"),
            "--tool-plugin",
            str(plugin_py),
        ]
    )
    assert c_parsed.tool_plugin == [str(plugin_py)]

    class _StubCuratorBackend:
        model = "stub"
        roles: dict[str, Any] = {}

    c_agent = CuratorAgent(
        backend=_StubCuratorBackend(),
        task="trainer",
        goal="Test external tool plugin",
        root=tmp_path / "c_run",
        allow_execution=False,
        tool_plugins=(str(plugin_py),),
    )
    try:
        tool_names = {d["function"]["name"] for d in c_agent.definitions}
        assert "normalize_clone_tag" in tool_names
        ext_res = c_agent.call("normalize_clone_tag", {"tag": "  cl_42 "})
        assert ext_res["normalized_tag"] == "CL_42"
    finally:
        c_agent.close()


def test_agent_native_research_context_figures_and_multipage_visual_pdf(tmp_path: Path) -> None:
    import pymupdf

    pseudo_a02 = "YFAMYGEKVAHTHVDTLYVRYHYYTWAVLAYTWY"
    pseudo_h2kb = "YMEKYGEKVAHTHVDTLYVRYHYYTWAVLAYTWY"
    targets = [
        {
            "canonical_target_id": "GILGFVFTL__HLA-A*02:01",
            "target_id": "GILGFVFTL__HLA-A*02:01",
            "peptide_sequence": "GILGFVFTL",
            "mhc_allele": "HLA-A*02:01",
            "norm_mhc_allele": "A0201",
            "mhc_class": "I",
            "mhc_species": "human",
            "pseudo_sequence": pseudo_a02,
            "paper_ids": ["doi:10.1000/lds.m1.2024"],
        },
        {
            "canonical_target_id": "SIINFEKL__H-2-Kb",
            "target_id": "SIINFEKL__H-2-Kb",
            "peptide_sequence": "SIINFEKL",
            "mhc_allele": "H-2-Kb",
            "norm_mhc_allele": "H2KB",
            "mhc_class": "I",
            "mhc_species": "mouse",
            "pseudo_sequence": pseudo_h2kb,
            "paper_ids": ["doi:10.1000/lds.ova.2024"],
        },
        {
            "canonical_target_id": "NLVPMVATV__HLA-A*02:01",
            "target_id": "NLVPMVATV__HLA-A*02:01",
            "peptide_sequence": "NLVPMVATV",
            "mhc_allele": "HLA-A*02:01",
            "norm_mhc_allele": "A0201",
            "mhc_class": "I",
            "mhc_species": "human",
            "pseudo_sequence": pseudo_a02,
            "paper_ids": ["doi:10.1000/bench.cmv.2025"],
        },
        {
            "canonical_target_id": "GLCTLVAML__HLA-A*02:01",
            "target_id": "GLCTLVAML__HLA-A*02:01",
            "peptide_sequence": "GLCTLVAML",
            "mhc_allele": "HLA-A*02:01",
            "norm_mhc_allele": "A0201",
            "mhc_class": "I",
            "mhc_species": "human",
            "pseudo_sequence": pseudo_a02,
            "paper_ids": ["doi:10.1000/bench.ebv.2025"],
        },
        {
            "canonical_target_id": "SIITFEKL__H-2-Kb",
            "target_id": "SIITFEKL__H-2-Kb",
            "peptide_sequence": "SIITFEKL",
            "mhc_allele": "H-2-Kb",
            "norm_mhc_allele": "H2KB",
            "mhc_class": "I",
            "mhc_species": "mouse",
            "pseudo_sequence": pseudo_h2kb,
            "paper_ids": ["doi:10.1000/bench.apl.2025"],
        },
    ]
    papers = [
        {
            "paper_id": "doi:10.1000/lds.m1.2024",
            "doi": "10.1000/lds.m1.2024",
            "title": "Benchmarking Influenza A M1 Epitope Recognition by Paired Alpha-Beta TCRs",
        },
        {
            "paper_id": "doi:10.1000/lds.ova.2024",
            "doi": "10.1000/lds.ova.2024",
            "title": "Quantitative Profiling of Murine H-2-Kb Ovalbumin T-Cell Repertoires",
        },
        {
            "paper_id": "doi:10.1000/bench.cmv.2025",
            "doi": "10.1000/bench.cmv.2025",
            "title": "High-Throughput Tetramer Screening of Human CMV pp65 Specific T Cells",
        },
        {
            "paper_id": "doi:10.1000/bench.ebv.2025",
            "doi": "10.1000/bench.ebv.2025",
            "title": "Structural Conservation of EBV BMLF1 Restricted Human CD8 Clonotypes",
        },
        {
            "paper_id": "doi:10.1000/bench.apl.2025",
            "doi": "10.1000/bench.apl.2025",
            "title": "Altered Peptide Ligand Affinity Thresholds in Murine CD8 T-Cell Activation",
        },
    ]
    authors = [
        {
            "researcher_id": "R_LIN",
            "display_name": "Marcus Lin",
            "history_target_ids": ["GILGFVFTL__HLA-A*02:01", "SIINFEKL__H-2-Kb"],
            "paper_ids": ["doi:10.1000/lds.m1.2024", "doi:10.1000/lds.ova.2024"],
        }
    ]
    tcr_rows = [
        {
            "target_id": "NLVPMVATV__HLA-A*02:01",
            "top_rows": [
                {
                    "rank": 1,
                    "cdr3_alpha": "CARNTGNQFYF",
                    "cdr3_beta": "CASSPISGTGSYGYTF",
                    "trav": "TRAV24",
                    "traj": "TRAJ49",
                    "trbv": "TRBV6-5",
                    "trbj": "TRBJ1-2",
                    "binding_score": 0.9942,
                }
            ],
        },
        {
            "target_id": "GLCTLVAML__HLA-A*02:01",
            "top_rows": [
                {
                    "rank": 1,
                    "cdr3_alpha": "CAASSSYKLIF",
                    "cdr3_beta": "CSARDGTGNGYTF",
                    "binding_score": 0.9815,
                }
            ],
        },
        {
            "target_id": "SIITFEKL__H-2-Kb",
            "top_rows": [
                {
                    "rank": 1,
                    "cdr3_alpha": "CALEGNYAQGLTF",
                    "cdr3_beta": "CASRSAGEQYF",
                    "binding_score": 0.9782,
                }
            ],
        },
    ]

    t_path = tmp_path / "targets.json"
    p_path = tmp_path / "papers.json"
    a_path = tmp_path / "authors.json"
    r_path = tmp_path / "tcr_rankings.jsonl"
    t_path.write_text(json.dumps(targets), encoding="utf-8")
    p_path.write_text(json.dumps(papers), encoding="utf-8")
    a_path.write_text(json.dumps(authors), encoding="utf-8")
    r_path.write_text("".join(json.dumps(x) + "\n" for x in tcr_rows), encoding="utf-8")

    client = ScriptedRecommenderClient(
        [
            ("inspect_histories_and_representations", {}),
            ("synthesize_researcher_profiles", {"researcher_ids": ["R_LIN"]}),
            ("score_history_and_representations", {"researcher_ids": ["R_LIN"], "top_k": 3}),
            (
                "render_research_context_figures",
                {
                    "researcher_ids": ["R_LIN"],
                    "render_mode": "vector",
                    "max_targets_per_panel": 2,
                },
            ),
            ("synthesize_evidence_linked_reports", {"researcher_ids": ["R_LIN"]}),
            ("submit_recommender_delivery", {"summary": "Visual reports verified and delivered."}),
        ]
    )
    emb_vis_path = _write_finetuned_layer30_npz(
        tmp_path / "vis_pmhc_layer30.npz", [str(t["canonical_target_id"]) for t in targets]
    )
    agent = RecommenderAgent(
        RecommenderAgentConfig(
            run_root=tmp_path / "vis_run",
            author_histories_path=a_path,
            candidate_targets_path=t_path,
            paper_metadata_path=p_path,
            embeddings_path=emb_vis_path,
            tcr_rankings_path=r_path,
        ),
        clients=[client],
    )
    res = agent.run(
        "Generate visual research-association network panels (at most 2 targets per panel) and a multi-page PDF report for Marcus Lin."
    )
    assert res["status"] == "completed"

    report_dir = tmp_path / "vis_run" / "reports" / "R_LIN"
    fig_dir = report_dir / "figures"
    audit = json.loads((fig_dir / "visual_audit.json").read_text(encoding="utf-8"))
    assert audit["status"] == "PASS"
    assert audit["panel_count"] == 2
    assert (fig_dir / "research_network_panel_01.png").is_file()
    assert (fig_dir / "research_network_panel_02.png").is_file()
    assert (fig_dir / "esm2_binding_architecture.svg").is_file()

    html_content = (report_dir / "report.html").read_text(encoding="utf-8")
    assert "<svg" in html_content
    assert "Publication link" in html_content
    assert "pMHC similarity" in html_content

    pdf_path = report_dir / "report.pdf"
    with pymupdf.open(pdf_path) as doc:
        assert len(doc) >= 6
        full_text = "\n".join(page.get_text("text") for page in doc)
        assert "Dear Dr. Lin," in full_text
        assert "Research Context Linking Your Publications to Candidate Targets" in full_text
        assert "Model Architecture and Ranking Method" in full_text
        assert "NLVPMVATV" in full_text
        assert "CARNTGNQFYF" in full_text
        assert "0.994200" in full_text
        assert "TRAV24 / TRAJ49" in full_text
        links = [lnk.get("uri") for page in doc for lnk in page.get_links() if lnk.get("uri")]
        assert any("https://doi.org/10.1000/" in str(u) for u in links)


def _sample_completion_fn(payload: dict) -> dict:
    tools = payload.get("tools") or []
    if tools:
        tool_name = tools[0]["function"]["name"]
        return {
            "id": "fn-call-1",
            "model": payload.get("model") or "fn-model",
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "call_01",
                                "type": "function",
                                "function": {
                                    "name": tool_name,
                                    "arguments": json.dumps({"summary": "ok"}),
                                },
                            }
                        ],
                    },
                    "finish_reason": "tool_calls",
                }
            ],
            "usage": {"prompt_tokens": 12, "completion_tokens": 8, "total_tokens": 20},
        }
    return {
        "id": "fn-json-1",
        "model": payload.get("model") or "fn-model",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": json.dumps({"status": "ready"})},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
    }


def test_pluggable_llm_function_interface_and_anthropic_headers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from connectors import FunctionLLMClient, LLMClient, load_llm_client
    from connectors.anthropic_messages_client import AnthropicMessagesClient
    import connectors.chat_json_client as common
    from pipeline.curator_agent.role_config import resolve_curator_main_role
    from pipeline.workspace.runtime import resolve_agent_clients

    fn_client = FunctionLLMClient(_sample_completion_fn, model="custom-fn-v1")
    assert isinstance(fn_client, LLMClient)
    assert fn_client.is_configured()
    parsed = fn_client.complete_json(system="Return JSON", user="Ping")
    assert parsed == {"status": "ready"}
    tool_out, evidence = fn_client.complete_tool_call_with_evidence(
        messages=[{"role": "user", "content": "Finish"}],
        tools=[
            {
                "type": "function",
                "function": {
                    "name": "finish_run",
                    "description": "Finish",
                    "parameters": {"type": "object", "properties": {}},
                },
            }
        ],
    )
    assert tool_out["tool_name"] == "finish_run"
    assert tool_out["arguments"] == {"summary": "ok"}
    assert evidence["usage"]["total_tokens"] == 20

    loaded = load_llm_client(f"{__name__}:_sample_completion_fn", model="loaded-fn")
    assert isinstance(loaded, FunctionLLMClient)
    assert loaded.complete_json(system="s", user="u") == {"status": "ready"}

    env_file = tmp_path / ".env"
    env_file.write_text(
        f"RECOMMENDER_AGENT_LLM_CLIENT={__name__}:_sample_completion_fn\n"
        "RECOMMENDER_AGENT_MODEL=recommender-fn\n"
        f"CURATOR_MAIN_LLM_CLIENT={__name__}:_sample_completion_fn\n"
        "CURATOR_MAIN_MODEL=curator-fn\n",
        encoding="utf-8",
    )
    resolved = resolve_agent_clients(prefix="RECOMMENDER_AGENT", env_file=env_file)
    assert resolved[0].model == "recommender-fn"
    assert resolved[0].complete_json(system="s", user="u") == {"status": "ready"}

    curator_role = resolve_curator_main_role(env_file=env_file)
    assert curator_role.client.model == "curator-fn"

    captured: dict = {}

    class _FakeResp:
        status_code = 200
        headers = {"request-id": "req_1"}

        def json(self) -> dict:
            return {
                "id": "msg_1",
                "model": "claude-sonnet-4-6",
                "stop_reason": "end_turn",
                "content": [{"type": "text", "text": json.dumps({"ok": True})}],
                "usage": {"input_tokens": 9, "output_tokens": 4},
            }

    def _fake_post(url: str, *, data: bytes, headers: dict, **kwargs):
        captured["url"] = url
        captured["headers"] = dict(headers)
        captured["kwargs"] = dict(kwargs)
        return _FakeResp()

    monkeypatch.setattr(common.requests, "post", _fake_post)
    anth = AnthropicMessagesClient(
        api_base="https://api.anthropic.com/v1",
        api_key="sk-ant-test-key",
        model="claude-sonnet-4-6",
    )
    assert anth.complete_json(system="sys", user="hello") == {"ok": True}
    assert captured["url"] == "https://api.anthropic.com/v1/messages"
    assert captured["headers"]["x-api-key"] == "sk-ant-test-key"
    assert "Authorization" not in captured["headers"]


def test_trainer_cli_materialize_workspace_subcommand(tmp_path: Path) -> None:
    from scripts.run_trainer_native import read_arguments

    pairs_file = tmp_path / "demo_pairs.jsonl"
    rows = [
        {
            "peptide": f"GILGFVFT{aa}",
            "mhc_allele": "HLA-A*02:01",
            "cdr3a": f"CAVRDSNYQLI{aa}",
            "cdr3b": f"CASSIRSSYEQY{aa}",
            "label": 1,
        }
        for aa in ("L", "V", "I", "M", "A", "F", "Y", "W", "S", "T")
    ]
    pairs_file.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    out_ws = tmp_path / "materialized_ws"
    parsed = read_arguments(
        [
            "materialize-workspace",
            "--pairs",
            str(pairs_file),
            "--level",
            "3",
            "--output-dir",
            str(out_ws),
        ]
    )
    receipt = parsed.handler(parsed)
    assert receipt["status"] == "ok"
    assert (out_ws / "train_data_fold0.csv").is_file()
    assert (out_ws / "valid_data_fold0.csv").is_file()
    assert (out_ws / "test_data_fold0.csv").is_file()
    assert (out_ws / "tcr2candidates_pools.npy").is_file()


class _MinimalStandaloneProtocolClient:
    """User-written custom client implementing ONLY the public LLMClient protocol."""

    api_base = "https://custom.example.org/v1"
    model = "minimal-protocol-v1"
    timeout = 60
    source = "user_custom_sdk"

    def is_configured(self) -> bool:
        return True

    def complete_json(
        self,
        *,
        system: str,
        user: str,
        thinking=None,
        max_tokens=None,
        reasoning_effort=None,
    ) -> dict:
        del system, thinking, max_tokens, reasoning_effort
        return {"action": "done", "echo": user[:20]}

    def complete_tool_call_with_evidence(
        self,
        *,
        messages,
        tools,
        reasoning_effort=None,
        max_tokens=None,
        thinking=None,
        tool_choice="auto",
    ) -> tuple[dict, dict]:
        del messages, reasoning_effort, max_tokens, thinking, tool_choice
        tname = tools[0]["function"]["name"]
        return (
            {"tool_name": tname, "arguments": {"note": "from_protocol"}, "tool_call_id": "tc_1"},
            {
                "usage": {"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10},
                "finish_reason": "tool_calls",
            },
        )


def test_minimal_protocol_client_works_in_curator_model_backend(tmp_path: Path) -> None:
    from connectors import LLMClient, load_llm_client
    from pipeline.curator_parsing.backend import ModelBackend, ModelRole
    from pipeline.curator_parsing.contracts import Budget, ContentBlock, ModelRequest

    raw_client = _MinimalStandaloneProtocolClient()
    assert isinstance(raw_client, LLMClient)
    assert not hasattr(raw_client, "_complete_json_payload")
    assert not hasattr(raw_client, "last_evidence")

    loaded = load_llm_client(f"{__name__}:_MinimalStandaloneProtocolClient")
    role_direct = ModelRole(
        raw_client, False, tool_mode="native", structured_output_mode="json_object"
    )
    role_loaded = ModelRole(
        loaded, False, tool_mode="explicit_json_actions", structured_output_mode="json_object"
    )
    backend = ModelBackend(
        {"planner": role_direct, "reader": role_loaded},
        budget=Budget(max_requests=10, max_turns=10, wall_seconds=60, max_output_tokens=1024),
        journal_root=tmp_path / "calls",
    )

    tool_schema = {
        "type": "function",
        "function": {
            "name": "ping_tool",
            "description": "Ping",
            "parameters": {"type": "object", "properties": {"note": {"type": "string"}}},
        },
    }
    res_tool = backend.generate(
        ModelRequest(
            "planner",
            "Use tool",
            (ContentBlock("text", text="Run ping"),),
            backend.budget,
            tools=(tool_schema,),
        )
    )
    assert res_tool.actions[0]["tool_name"] == "ping_tool"
    assert res_tool.usage["total_tokens"] == 10

    res_json = backend.generate(
        ModelRequest(
            "reader",
            "Return JSON",
            (ContentBlock("text", text="Hello protocol"),),
            backend.budget,
        )
    )
    assert res_json.content["echo"] == "Hello protocol"


def test_rank_tcr_strict_domain_isolation_and_directory_pool(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import torch
    from core_engine.trainer.native import representations as rep_mod

    class _DummyTok:
        def encode(self, text: str) -> list[int]:
            return [0] + [1] * min(16, len(text)) + [2]

    class _DummyModel(torch.nn.Module):
        def forward(self, input_ids):
            b = input_ids.shape[0]
            return torch.tensor([[0.1, 0.9]] * b, dtype=torch.float32)

    monkeypatch.setattr(
        rep_mod,
        "_load_loaded_classifier",
        lambda ckpt, asset_root, dev: (
            _DummyModel(),
            _DummyTok(),
            {
                "model_id": "esm2-8M",
                "level": "3",
                "pep_max_len": 30,
                "tcr_max_len": 28,
                "hla_max_len": 34,
                "plm_input": "cat",
                "input_contract_version": "v2",
            },
        ),
    )
    fake_ckpt = tmp_path / "fake.pt"
    fake_ckpt.write_bytes(b"pt")
    asset_dir = tmp_path / "assets"
    asset_dir.mkdir()

    # 1) Single-domain human HLA-I pool must NOT leak TCRs to murine H-2-Kb or human HLA-II
    targets = [
        {
            "target_id": "NLVPMVATV__HLA-A*02:01",
            "peptide_sequence": "NLVPMVATV",
            "mhc_allele": "HLA-A*02:01",
        },
        {"target_id": "SIINFEKL__H-2-Kb", "peptide_sequence": "SIINFEKL", "mhc_allele": "H-2-Kb"},
        {
            "target_id": "PKYVKQNTLKLAT__HLA-DRB1*01:01",
            "peptide_sequence": "PKYVKQNTLKLAT",
            "mhc_allele": "HLA-DRB1*01:01",
        },
    ]
    human_i_only_pool = [
        {
            "peptide": "GILGFVFTL",
            "mhc_allele": "HLA-A*02:01",
            "cdr3a": "CAVRDSNYQLIW",
            "cdr3b": "CASSIRSSYEQYF",
            "label": 1,
        },
    ]
    out_single = tmp_path / "single_pool_rank.jsonl"
    summary_single = rep_mod.rank_domain_tcr_clonotypes(
        targets,
        human_i_only_pool,
        asset_root=asset_dir,
        checkpoint=fake_ckpt,
        output_jsonl=out_single,
        top_k=2,
    )
    assert summary_single["ranked_target_count"] == 1
    assert summary_single["unmatched_domain_target_count"] == 2
    rows_single = [json.loads(line) for line in out_single.read_text(encoding="utf-8").splitlines()]
    by_tid = {r["target_id"]: r for r in rows_single}
    assert len(by_tid["NLVPMVATV__HLA-A*02:01"]["top_rows"]) == 1
    assert by_tid["SIINFEKL__H-2-Kb"]["top_rows"] == []
    assert by_tid["SIINFEKL__H-2-Kb"]["pool_status"] == "no_matching_domain_clonotypes"
    assert by_tid["PKYVKQNTLKLAT__HLA-DRB1*01:01"]["top_rows"] == []

    # 2) Multi-domain release directory pool matches each target within its own MHC domain
    rel_dir = tmp_path / "tph26_release"
    (rel_dir / "TPH_HiTPHplus_human_hla_i").mkdir(parents=True)
    (rel_dir / "TPH_mouse_mhc_i").mkdir(parents=True)
    (rel_dir / "TPH_human_hla_ii").mkdir(parents=True)
    (rel_dir / "TPH_HiTPHplus_human_hla_i" / "level3.csv").write_text(
        "pep,hla,ab,label\nGILGFVFTL,YFAMYGEKVAHTHVDTLYVRYHYYTWAVLAYTWY,CAVRDSNYQLIW/CASSIRSSYEQYF,1\n",
        encoding="utf-8",
    )
    (rel_dir / "TPH_mouse_mhc_i" / "level3.csv").write_text(
        "pep,hla,ab,label\nSSYRRPVGI,YVEYYREKAGNSFVDTLYIVSQYYTWAELAYTWY,CAASDNYQLIW/CASSRANYEQYF,1\n",
        encoding="utf-8",
    )
    (rel_dir / "TPH_human_hla_ii" / "level3.csv").write_text(
        "pep,hla,ab,label\nGELIGILNAAKVPAD,QEFFIASGAAVDAIMWLFLECYDLQRATYHVGFT,CAVSESPFGNEKLTF/CASSSTGLPYGYTF,1\n",
        encoding="utf-8",
    )
    out_multi = tmp_path / "multi_pool_rank.jsonl"
    summary_multi = rep_mod.rank_domain_tcr_clonotypes(
        targets,
        rel_dir,
        asset_root=asset_dir,
        checkpoint=fake_ckpt,
        output_jsonl=out_multi,
        top_k=2,
    )
    assert summary_multi["ranked_target_count"] == 3
    assert summary_multi["unmatched_domain_target_count"] == 0


def test_workspace_seed_pairs_and_summarize_seeds_cli(tmp_path: Path) -> None:
    from core_engine.trainer.data.balanced_pairing import materialize_training_workspace
    from pipeline.workspace import SharedRepository
    from scripts.run_trainer_native import read_arguments

    seed_file = tmp_path / "seed_pairs.jsonl"
    seed_rows = [
        {
            "peptide": f"GILGFVFT{aa}",
            "mhc_allele": "HLA-A*02:01",
            "cdr3a": f"CAVRDSNYQLI{aa}",
            "cdr3b": f"CASSIRSSYEQY{aa}",
            "label": 1,
            "source": {
                "doi": "doi:10.1000/seed.1",
                "published_at": "2024-05",
                "authors": [{"name": "Alex Rivera", "orcid": "0000-0002-1111-2222"}],
            },
        }
        for aa in ("L", "V", "I", "M", "A", "F")
    ]
    seed_file.write_text("".join(json.dumps(r) + "\n" for r in seed_rows), encoding="utf-8")

    repo = SharedRepository(tmp_path / "shared_ws")
    repo.ingest_curator_delivery(seed_pairs_path=seed_file)
    stored_pairs = repo.read_pairs_store()
    assert len(stored_pairs) == 6
    ws_receipt = materialize_training_workspace(stored_pairs, tmp_path / "trainer_ws", level="3")
    assert ws_receipt["status"] == "ok"
    assert ws_receipt["train_positive_rows"] >= 4

    e1 = tmp_path / "s1.json"
    e2 = tmp_path / "s2.json"
    e3 = tmp_path / "s3.json"
    for p, auc in ((e1, 0.80), (e2, 0.82), (e3, 0.84)):
        p.write_text(
            json.dumps(
                {
                    "checkpoint": str(p),
                    "splits": {"test": {"roc_auc_avg": auc, "pr_auc_avg": auc - 0.1}},
                }
            ),
            encoding="utf-8",
        )
    out_sum = tmp_path / "summary.json"
    parsed = read_arguments(
        [
            "summarize-seeds",
            "--eval-jsons",
            str(e1),
            str(e2),
            str(e3),
            "--output-json",
            str(out_sum),
        ]
    )
    summary = parsed.handler(parsed)
    assert summary["seed_count"] == 3
    assert summary["splits"]["test"]["roc_auc_avg"]["mean"] == pytest.approx(0.82)
    assert summary["splits"]["test"]["roc_auc_avg"]["std"] == pytest.approx(0.02)
