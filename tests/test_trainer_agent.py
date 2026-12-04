"""Regression tests for TrainerAgent, RecommenderAgent, SharedWorkspace, and AgenticWorkflow."""

from __future__ import annotations

import numpy as np

import ast
import json
from pathlib import Path
from typing import Any

import pytest

from pipeline.workspace import (
    SHARED_SLOTS,
    AgenticWorkflow,
    SharedRepository,
    WorkflowConfig,
)
from pipeline.recommender_agent.scoring import verify_evidence_briefs
from pipeline.trainer_agent.dispatch import build_trainer_job_argv


pytestmark = [pytest.mark.trainer, pytest.mark.recommendation]

REPO_ROOT = Path(__file__).resolve().parents[1]


class ScriptedChatClient:
    """Deterministic scripted ChatJsonClient double for fast unit tests."""

    def __init__(self, scripted_calls: list[tuple[str, dict[str, Any]]]) -> None:
        self.scripted_calls = list(scripted_calls)
        self.cursor = 0
        self.source = "unit_scripted"
        self.model = "scripted-tool-planner"

    def complete_tool_call_with_evidence(
        self, **_kwargs: Any
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        if self.cursor >= len(self.scripted_calls):
            raise AssertionError("scripted tool calls exhausted before terminal submission")
        tool_name, arguments = self.scripted_calls[self.cursor]
        self.cursor += 1
        call = {
            "tool_name": tool_name,
            "arguments": arguments,
            "tool_call_id": f"call_{self.cursor:03d}",
        }
        evidence = {
            "provider_source": self.source,
            "model": self.model,
            "response_id": f"resp_{self.cursor:03d}",
            "finish_reason": "tool_calls",
            "usage": {"prompt_tokens": 120, "completion_tokens": 40},
        }
        return call, evidence

    def complete_json(self, **_kwargs: Any) -> dict[str, Any]:
        return {
            "text_summary": "Investigates viral and tumor MHC class I and class II T-cell epitopes.",
            "research_focus": ["T-cell antigen discovery", "cross-species MHC epitope screening"],
            "mhc_preferences": ["HLA-A*02:01", "HLA-DRB1*01:01", "H-2-IAb"],
            "antigen_preferences": ["viral epitopes", "neoantigens"],
            "confidence": "high",
        }


@pytest.mark.trainer
@pytest.mark.recommendation
def test_agents_remain_strictly_decoupled_from_experiment_suites() -> None:
    """Agent packages must never import from experiments/ or scripts/."""
    for pkg in ("trainer_agent", "recommender_agent", "workspace"):
        pkg_dir = REPO_ROOT / "pipeline" / pkg
        for py_file in sorted(pkg_dir.rglob("*.py")):
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        top = alias.name.split(".")[0]
                        assert top not in {"experiments", "scripts"}, (
                            f"{py_file} imports {alias.name}"
                        )
                elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                    top = node.module.split(".")[0]
                    assert top not in {"experiments", "scripts"}, (
                        f"{py_file} imports from {node.module}"
                    )


@pytest.mark.trainer
def test_trainer_job_argv_enforces_native_contracts(tmp_path: Path) -> None:
    argv_ii, meta_ii = build_trainer_job_argv(
        job_type="native_train",
        params={
            "compositions": ["human_II+nonhuman_II"],
            "level": "III",
            "model_id": "esm2-150M",
            "data_dir": str(tmp_path / "ws"),
            "asset_root": str(tmp_path / "assets"),
            "output_root": str(tmp_path / "out"),
        },
        dispatch_mode="validate_and_plan",
    )
    assert "scripts/run_trainer_native.py" in argv_ii[1]
    assert argv_ii[2] == "train"
    assert meta_ii["hla_max_len"] == 34
    assert meta_ii["effective_peptide_window"] == 30

    _, meta_i = build_trainer_job_argv(
        job_type="native_train",
        params={"compositions": ["human_I+nonhuman_I"], "level": "3"},
        dispatch_mode="validate_and_plan",
    )
    assert meta_i["effective_peptide_window"] == 13

    argv_ev, meta_ev = build_trainer_job_argv(
        job_type="native_eval",
        params={
            "checkpoint": str(tmp_path / "best.pt"),
            "test_csv": str(tmp_path / "eval.csv"),
            "asset_root": str(tmp_path / "assets"),
            "domains": ["human_I"],
        },
    )
    assert argv_ev[2] == "eval"
    assert "--test-csv" in argv_ev
    assert meta_ev["hla_max_len"] == 34

    forbidden_paper_refs = (
        "run_trainer_increment",
        "run_trainer_campaign",
        "run_trainer_external",
        "run_trainer_esm2",
        "reproduce_fig5",
        "benchmark_eval",
    )
    for pkg in ("trainer_agent", "recommender_agent", "workspace"):
        for py_file in sorted((REPO_ROOT / "pipeline" / pkg).rglob("*.py")):
            body = py_file.read_text(encoding="utf-8")
            for token in forbidden_paper_refs:
                assert token not in body, f"{py_file} still references {token}"


@pytest.mark.trainer
def test_shared_repository_enforces_slot_ownership(tmp_path: Path) -> None:
    repo = SharedRepository(tmp_path / "repo")
    snap = repo.snapshot_summary()
    assert tuple(snap["slots"].keys()) == SHARED_SLOTS

    with pytest.raises(PermissionError):
        repo.publish_slot(
            slot="predictor_checkpoints",
            producer="recommender",
            payload={},
            summary={},
        )


@pytest.mark.recommendation
def test_evidence_brief_verifier_catches_hallucinations_and_leakage() -> None:
    bad_briefs = [
        {
            "researcher_id": "R1",
            "recommended_candidates": [
                {
                    "target_id": "T_KNOWN",
                    "evidence_paper_ids": ["doi:10.1000/fake"],
                    "predicted_tcr_partners": [
                        {"cdr3_beta": "CASSIRSSYEQYF", "evidence_status": "wet_lab"}
                    ],
                }
            ],
        }
    ]
    report = verify_evidence_briefs(
        briefs=bad_briefs,
        researcher_histories={"R1": {"T_KNOWN"}},
        known_paper_ids={"doi:10.1038/real"},
        known_target_ids={"T_KNOWN", "T_NOVEL"},
    )
    assert report["status"] == "FAIL"
    assert report["fabricated_citation_count"] == 1
    assert report["history_leakage_count"] == 1
    assert report["unmarked_prediction_count"] == 1


@pytest.mark.trainer
@pytest.mark.recommendation
def test_end_to_end_three_agent_workflow_and_gate_checks(tmp_path: Path) -> None:
    release_dir = tmp_path / "release"
    release_dir.mkdir()
    (release_dir / "counts.json").write_text(
        json.dumps(
            {
                "counts": {
                    "TPH_human_hla_i": {"I": 300, "II": 300, "III": 150, "IV": 90},
                    "TPH_human_hla_ii": {"I": 40, "II": 40, "III": 25, "IV": 12},
                    "TPH_mouse_mhc_i": {"I": 30, "II": 30, "III": 20, "IV": 10},
                    "TPH_mouse_mhc_ii": {"I": 20, "II": 20, "III": 15, "IV": 4},
                }
            }
        ),
        encoding="utf-8",
    )

    exp_dir = tmp_path / "exp_runs" / "cell_1"
    exp_dir.mkdir(parents=True)
    (exp_dir / "ckpt.pt").write_bytes(b"PT_CHECKPOINT_STUB")
    (exp_dir / "evaluation.json").write_text(
        json.dumps(
            {
                "cell": "pan-levelIII-human_II__nonhuman_II-seed1559874338",
                "seed": 1559874338,
                "combination": "human_II+nonhuman_II",
                "model_id": "esm2-150M",
                "checkpoint": str(exp_dir / "ckpt.pt"),
                "metrics": {
                    "nonhuman_II": {
                        "unseen_clustered": {
                            "splits": {"test": {"rounds": [{"roc_auc": 0.8464, "mcc": 0.35}]}}
                        }
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    # Create candidate pMHC catalog and longitudinal researcher histories
    pseudo_34 = "YFAMYGEKVAHTHVDTLYVRYHYYTWAVLAYTWY"
    targets = []
    for i in range(12):
        dom_cls = "I" if i % 2 == 0 else "II"
        species = "human" if i < 8 else "mouse"
        allele = (
            "HLA-A*02:01"
            if dom_cls == "I" and species == "human"
            else ("HLA-DRB1*01:01" if dom_cls == "II" and species == "human" else "H-2-IAb")
        )
        tid = f"pmhc|{species}|{dom_cls}|{allele}|PEPTIDE{i:02d}AAA"
        targets.append(
            {
                "canonical_target_id": tid,
                "target_id": tid,
                "peptide_sequence": f"PEPTIDE{i:02d}AAA",
                "mhc_allele": allele,
                "norm_mhc_allele": allele,
                "mhc_class": dom_cls,
                "mhc_species": species,
                "pseudo_sequence": pseudo_34,
                "paper_ids": [f"doi:10.1038/s41586-026-000{i:02d}-x"],
            }
        )
    targets_path = tmp_path / "targets.jsonl"
    targets_path.write_text("\n".join(json.dumps(t) for t in targets) + "\n", encoding="utf-8")

    rng_emb = np.random.default_rng(7)
    emb_mat = rng_emb.normal(size=(len(targets), 640)).astype(np.float32)
    embeddings_path = tmp_path / "pmhc_layer30.npz"
    np.savez_compressed(
        embeddings_path,
        target_id=np.asarray([t["canonical_target_id"] for t in targets], dtype=np.str_),
        finetuned_layer_30=emb_mat,
        vectors=emb_mat,
        encoder_source=np.asarray("finetuned", dtype=np.str_),
        model_id=np.asarray("esm2-150M", dtype=np.str_),
        requested_layer=np.asarray(30, dtype=np.int32),
        effective_layer=np.asarray(30, dtype=np.int32),
        embedding_dim=np.asarray(640, dtype=np.int32),
    )

    authors = [
        {
            "researcher_id": f"author_{idx}",
            "display_name": f"Researcher {idx}",
            "history_target_ids": [
                targets[idx]["canonical_target_id"],
                targets[idx + 1]["canonical_target_id"],
                targets[idx + 2]["canonical_target_id"],
                targets[idx + 3]["canonical_target_id"],
            ],
            "paper_ids": [
                f"doi:10.1038/s41586-026-000{idx:02d}-x",
                f"doi:10.1038/s41586-026-000{idx + 1:02d}-x",
            ],
            "chronological_papers": [
                {
                    "paper_id": f"doi:10.1038/s41586-026-000{idx:02d}-x",
                    "target_ids": [
                        targets[idx]["canonical_target_id"],
                        targets[idx + 1]["canonical_target_id"],
                    ],
                },
                {
                    "paper_id": f"doi:10.1038/s41586-026-000{idx + 1:02d}-x",
                    "target_ids": [
                        targets[idx + 2]["canonical_target_id"],
                        targets[idx + 3]["canonical_target_id"],
                    ],
                },
            ],
        }
        for idx in range(6)
    ]
    authors_path = tmp_path / "authors.jsonl"
    authors_path.write_text("\n".join(json.dumps(a) for a in authors) + "\n", encoding="utf-8")

    tcr_rankings_path = tmp_path / "tcr_rankings.jsonl"
    tcr_rankings_path.write_text(
        "\n".join(
            json.dumps(
                {
                    "canonical_target_id": t["canonical_target_id"],
                    "target_id": t["target_id"],
                    "model_version": "esm2-150M-v1",
                    "top_rows": [
                        {
                            "rank": 1,
                            "cdr3a": "CAVRDSNYQLIW",
                            "cdr3b": "CASSIRSSYEQYF",
                            "score": 0.91,
                        }
                    ],
                }
            )
            for t in targets
        )
        + "\n",
        encoding="utf-8",
    )

    # Scripted sequence tests gate rejection first (submit before sync), then full completion!
    trainer_calls = [
        ("inspect_sequential_releases", {"prior_champion_records": 50, "usable_checkpoint": True}),
        ("benchmark_unseen_and_transfer", {}),
        (
            "dispatch_trainer_job",
            {
                "job_type": "capabilities",
                "dispatch_mode": "execute",
            },
        ),
        # Premature submit before syncing shared_repo -> should return gate_pending!
        ("submit_trainer_delivery", {"summary": "Premature attempt"}),
        (
            "publish_trainer_repository_state",
            {"selection_rationale": "Class-matched MHC-II transfer selected for nonhuman_II."},
        ),
        (
            "submit_trainer_delivery",
            {
                "summary": "Release inspected, cross-domain transfer verified, and checkpoints published.",
                "recommended_regimes": ["human_II+nonhuman_II for scarce MHC class II"],
            },
        ),
    ]
    recommender_calls = [
        ("inspect_histories_and_representations", {}),
        ("synthesize_researcher_profiles", {"researcher_ids": ["author_0", "author_1"]}),
        ("validate_temporal_holdout", {}),
        (
            "score_history_and_representations",
            {"researcher_ids": ["author_0", "author_1"], "top_k": 3},
        ),
        ("synthesize_evidence_linked_reports", {"researcher_ids": ["author_0", "author_1"]}),
        (
            "submit_recommender_delivery",
            {"summary": "Verified target and TCR reports generated."},
        ),
    ]

    shared_client = ScriptedChatClient(trainer_calls + recommender_calls)
    coordinator = AgenticWorkflow(
        WorkflowConfig(
            run_root=tmp_path / "loop_out",
            release_root=release_dir,
            experiment_root=exp_dir.parent,
            author_histories_path=authors_path,
            candidate_targets_path=targets_path,
            embeddings_path=embeddings_path,
            tcr_rankings_path=tcr_rankings_path,
            allow_trainer_execute=True,
        ),
        clients=[shared_client],
    )
    loop_res = coordinator.run()
    assert loop_res["status"] == "completed"
    for slot in SHARED_SLOTS:
        assert loop_res["shared_workspace"]["slots"][slot]["status"] == "ready"

    # Confirm the premature submit was recorded as gate_pending in Trainer trajectory
    traj_lines = [
        json.loads(line)
        for line in (tmp_path / "loop_out" / "trainer_run" / "trajectory.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    assert traj_lines[2]["tool_status"] == "executed_ok"
    assert traj_lines[3]["tool_status"] == "gate_pending"
    assert traj_lines[-1]["tool_status"] == "submitted"

    rec_delivery = json.loads(
        (
            tmp_path / "loop_out" / "recommender_run" / "delivery" / "recommender_delivery.json"
        ).read_text(encoding="utf-8")
    )
    assert rec_delivery["verification"]["status"] == "PASS"
    assert rec_delivery["verification"]["fabricated_citation_count"] == 0
    assert len(rec_delivery["recommendation_outputs"]["model_prioritized_tcr_pmhc_candidates"]) == 6


def test_within_mhc_degree_balanced_negatives_and_workspace_materialization(tmp_path: Path) -> None:
    import numpy as np
    from core_engine.trainer.data.balanced_pairing import (
        build_within_mhc_balanced_negatives,
        materialize_training_workspace,
    )

    positives = [
        {
            "peptide": "GILGFVFTL",
            "mhc_allele": "HLA-A*02:01",
            "cdr3a": "CAVRDSNYQLIW",
            "cdr3b": "CASSIRSSYEQYF",
            "label": 1,
        },
        {
            "peptide": "NLVPMVATV",
            "mhc_allele": "HLA-A*02:01",
            "cdr3a": "CAVRGGSNYKLTF",
            "cdr3b": "CASSLAPGATNEKLFF",
            "label": 1,
        },
        {
            "peptide": "ELAGIGILTV",
            "mhc_allele": "HLA-A*02:01",
            "cdr3a": "CAVSGGGADGLTF",
            "cdr3b": "CASSQVSDTEAFF",
            "label": 1,
        },
        {
            "peptide": "GLCTLVAML",
            "mhc_allele": "HLA-A*02:01",
            "cdr3a": "CAEDNNARLMF",
            "cdr3b": "CSARDGTGNGYTF",
            "label": 1,
        },
        {
            "peptide": "SIINFEKL",
            "mhc_allele": "H-2-Kb",
            "cdr3a": "CAASDNYQLIW",
            "beta": "CASSRANYEQYF",
            "cdr3b": "CASSRANYEQYF",
            "label": 1,
        },
        {
            "peptide": "SSIEFARL",
            "mhc_allele": "H-2-Kb",
            "cdr3a": "CAVSGFASALTF",
            "beta": "CASSGGSNERLFF",
            "cdr3b": "CASSGGSNERLFF",
            "label": 1,
        },
    ]
    balanced_rows, bal_summary = build_within_mhc_balanced_negatives(positives, seed=17)
    assert bal_summary["matched_positive_count"] == 6
    assert bal_summary["matched_negative_count"] == 6
    negs = [r for r in balanced_rows if r["label"] == 0]
    pos_keys = {(r["peptide"], f"{r['cdr3a']}/{r['cdr3b']}") for r in positives}
    for n in negs:
        assert (n["pep"], n["ab"]) not in pos_keys

    ws_out = tmp_path / "materialized_ws"
    summary = materialize_training_workspace(positives, ws_out, level="3", seed=42)
    assert summary["resolved_positive_count"] == 6
    assert (ws_out / "train_data_fold0.csv").is_file()
    assert (ws_out / "valid_data_fold0.csv").is_file()
    assert (ws_out / "test_data_fold0.csv").is_file()
    pool = np.load(ws_out / "tcr2candidates_pools.npy", allow_pickle=False)
    assert pool.dtype.kind == "U" and pool.ndim == 1 and len(pool) >= 2


def test_trainer_native_representations_and_agent_bridge(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import numpy as np
    import torch
    from core_engine.trainer.native import representations as rep_mod
    from pipeline.trainer_agent.agent import TrainerAgent, TrainerAgentConfig

    class _DummyTokenizer:
        pad_token_id = 1
        cls_token_id = 0
        eos_token_id = 2

        def __call__(self, seqs, **_kwargs):
            bsz = len(seqs)
            ids = torch.tensor([[0, 5, 6, 2] for _ in range(bsz)], dtype=torch.long)
            mask = torch.ones_like(ids)
            return {"input_ids": ids, "attention_mask": mask}

        def encode(self, seq: str, **_kwargs) -> list[int]:
            return [0] + [4] * len(seq) + [2]

    class _DummyEncoder(torch.nn.Module):
        def forward(self, input_ids=None, attention_mask=None, **_kwargs):
            bsz, seqlen = input_ids.shape
            hidden = torch.ones((bsz, seqlen, 640), dtype=torch.float32) * 0.25
            return type("Out", (), {"last_hidden_state": hidden, "hidden_states": (hidden,)})()

    class _DummyClassifier(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.encoder = _DummyEncoder()

        def forward(self, input_ids):
            bsz = input_ids.shape[0]
            logits = torch.zeros((bsz, 2), dtype=torch.float32)
            logits[:, 1] = torch.linspace(-0.5, 1.5, steps=bsz)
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

    targets = [
        {
            "target_id": "GILGFVFTL__HLA-A*02:01",
            "peptide_sequence": "GILGFVFTL",
            "mhc_allele": "HLA-A*02:01",
        },
        {"target_id": "SIINFEKL__H-2-Kb", "peptide_sequence": "SIINFEKL", "mhc_allele": "H-2-Kb"},
    ]
    pairs = [
        {
            "peptide": "GILGFVFTL",
            "mhc_allele": "HLA-A*02:01",
            "cdr3a": "CAVRDSNYQLIW",
            "cdr3b": "CASSIRSSYEQYF",
            "label": 1,
        },
        {
            "peptide": "NLVPMVATV",
            "mhc_allele": "HLA-A*02:01",
            "cdr3a": "CAVRGGSNYKLTF",
            "cdr3b": "CASSLAPGATNEKLFF",
            "label": 1,
        },
        {
            "peptide": "ELAGIGILTV",
            "mhc_allele": "HLA-A*02:01",
            "cdr3a": "CAVSGGGADGLTF",
            "cdr3b": "CASSQVSDTEAFF",
            "label": 1,
        },
        {
            "peptide": "ASNENMETM",
            "mhc_allele": "H-2-Db",
            "cdr3a": "CAVSGFASALTF",
            "cdr3b": "CASSGGSNERLFF",
            "label": 1,
        },
    ]

    fake_ckpt = tmp_path / "best.pt"
    fake_ckpt.write_bytes(b"PT")

    npz_out = tmp_path / "layer30.npz"
    emb_meta = rep_mod.extract_pmhc_embeddings(
        targets, asset_root=tmp_path, output_npz=npz_out, checkpoint=fake_ckpt, device="cpu"
    )
    assert emb_meta["embedded_target_count"] == 2 and emb_meta["embedding_dim"] == 640
    loaded = np.load(npz_out, allow_pickle=False)
    assert loaded["finetuned_layer_30"].shape == (2, 640)

    rank_out = tmp_path / "tcr_rankings.jsonl"
    rank_meta = rep_mod.rank_domain_tcr_clonotypes(
        targets,
        pairs,
        asset_root=tmp_path,
        checkpoint=fake_ckpt,
        output_jsonl=rank_out,
        top_k=3,
        device="cpu",
    )
    assert rank_meta["ranked_target_count"] == 2
    rows = {
        json.loads(line)["target_id"]: json.loads(line)
        for line in rank_out.read_text().splitlines()
    }
    gil_tcrs = {(p["cdr3a"], p["cdr3b"]) for p in rows["GILGFVFTL__HLA-A*02:01"]["top_rows"]}
    assert ("CAVRDSNYQLIW", "CASSIRSSYEQYF") not in gil_tcrs
    assert len(gil_tcrs) == 2

    shared = SharedRepository(tmp_path / "shared_repo")
    cur = tmp_path / "cur"
    (cur / "delivery" / "trainer").mkdir(parents=True)
    (cur / "delivery" / "recommendation").mkdir(parents=True)
    cur_rows = [
        {
            "observation_id": f"o{i}",
            "values": {
                "antigen.epitope": r["peptide"],
                "mhc.allele": r["mhc_allele"],
                "alpha.cdr3": r["cdr3a"],
                "beta.cdr3": r["cdr3b"],
            },
            "source": {"doi": f"doi:10.1000/p{i}", "authors": [{"name": "Test Lab"}]},
        }
        for i, r in enumerate(pairs)
    ]
    (cur / "delivery" / "trainer" / "eligible_records.jsonl").write_text(
        "".join(json.dumps(x) + "\n" for x in cur_rows)
    )
    (cur / "delivery" / "recommendation" / "interest_records.jsonl").write_text(
        "".join(json.dumps(x) + "\n" for x in cur_rows)
    )
    shared.ingest_curator_delivery(curator_run_root=cur)

    client = ScriptedChatClient(
        [
            ("inspect_sequential_releases", {}),
            ("materialize_training_workspace", {"level": "3"}),
            ("verify_partition_and_leakage", {}),
            ("extract_and_rank_for_recommender", {"checkpoint": str(fake_ckpt), "device": "cpu"}),
            ("publish_trainer_repository_state", {"checkpoint_uris": [str(fake_ckpt)]}),
            ("submit_trainer_delivery", {"summary": "Closed-loop representations published."}),
        ]
    )
    agent = TrainerAgent(
        TrainerAgentConfig(
            run_root=tmp_path / "t_agent",
            asset_root=tmp_path,
            shared_repo_root=shared.root,
            allow_execute=True,
        ),
        clients=[client],
    )
    res = agent.run("Publish representations for Recommender.")
    assert res["status"] == "completed"
    slot_data = shared.read_slot("learned_pmhc_embeddings_and_scores")["payload"]["data"]
    assert Path(slot_data["embeddings_path"]).is_file()
    assert Path(slot_data["tcr_rankings_path"]).is_file()


def test_open_ended_custom_slice_dispatch_flags_and_interactive_answer(tmp_path: Path) -> None:
    from pipeline.trainer_agent.agent import TrainerAgent, TrainerAgentConfig
    from pipeline.trainer_agent.dispatch import build_trainer_job_argv

    argv, _ = build_trainer_job_argv(
        job_type="native_train",
        params={
            "model_id": "esm2-150M",
            "level": "3",
            "precision": "fp32",
            "finetune": False,
            "class_weighted": True,
            "fixed_validation": True,
            "pep_max_len": 15,
            "epochs": 2,
            "batch_size": 4,
            "learning_rate": 5e-4,
            "device": "cpu",
        },
        dispatch_mode="validate_and_plan",
    )
    assert "--no-finetune" in argv
    assert "--class-weighted" in argv
    assert "--fixed-validation" in argv
    assert "15" in argv

    shared = SharedRepository(tmp_path / "shared_open")
    cur = tmp_path / "cur_open"
    (cur / "delivery" / "trainer").mkdir(parents=True)
    (cur / "delivery" / "recommendation").mkdir(parents=True)
    rows = [
        {
            "observation_id": "m1",
            "values": {
                "antigen.epitope": "SIINFEKL",
                "mhc.allele": "H-2-Kb",
                "alpha.cdr3": "CAASDNYQLIW",
                "beta.cdr3": "CASSRANYEQYF",
            },
            "source": {"doi": "doi:10.1000/m1", "authors": [{"name": "Mouse Lab"}]},
        },
        {
            "observation_id": "m2",
            "values": {
                "antigen.epitope": "ASNENMETM",
                "mhc.allele": "H-2-Db",
                "alpha.cdr3": "CAVSGFASALTF",
                "beta.cdr3": "CASSGGSNERLFF",
            },
            "source": {"doi": "doi:10.1000/m2", "authors": [{"name": "Mouse Lab"}]},
        },
        {
            "observation_id": "h1",
            "values": {
                "antigen.epitope": "GILGFVFTL",
                "mhc.allele": "HLA-A*02:01",
                "alpha.cdr3": "CAVRDSNYQLIW",
                "beta.cdr3": "CASSIRSSYEQYF",
            },
            "source": {"doi": "doi:10.1000/h1", "authors": [{"name": "Human Lab"}]},
        },
    ]
    (cur / "delivery" / "trainer" / "eligible_records.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows)
    )
    (cur / "delivery" / "recommendation" / "interest_records.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows)
    )
    shared.ingest_curator_delivery(curator_run_root=cur)

    client = ScriptedChatClient(
        [
            ("materialize_training_workspace", {"species": ["mouse"], "level": "3"}),
            (
                "dispatch_trainer_job",
                {
                    "job_type": "native_train",
                    "dispatch_mode": "validate_and_plan",
                    "finetune": False,
                    "epochs": 2,
                    "device": "cpu",
                },
            ),
            ("compare_trainer_runs", {}),
            (
                "answer_trainer_query",
                {
                    "answer_markdown": "Custom murine MHC-I workspace (2 pairs) materialized and planned without overwriting SharedRepository."
                },
            ),
        ]
    )
    agent = TrainerAgent(
        TrainerAgentConfig(
            run_root=tmp_path / "trainer_open",
            shared_repo_root=shared.root,
            allow_execute=False,
        ),
        clients=[client],
    )
    res = agent.run("Slice mouse-only pairs and plan a frozen-backbone 2-epoch run.")
    assert res["status"] == "completed"
    assert res["submission"]["mode"] == "interactive_custom_trainer_session"
    assert shared.read_slot("predictor_checkpoints")["status"] == "empty"


def test_workflow_triggers_live_curator_then_trainer_and_recommender(
    tmp_path: Path, monkeypatch
) -> None:
    import pipeline.curator_agent.cli as cur_cli

    captured_argv: list[str] = []

    def fake_curator_main(argv=None) -> int:
        nonlocal captured_argv
        captured_argv = list(argv or [])
        out_idx = captured_argv.index("--out") + 1
        ws_idx = captured_argv.index("--shared-workspace") + 1
        cur_out = Path(captured_argv[out_idx])
        (cur_out / "delivery" / "trainer").mkdir(parents=True, exist_ok=True)
        (cur_out / "normalization").mkdir(parents=True, exist_ok=True)
        row = json.dumps(
            {
                "observation_id": "obs-w1",
                "record_kind": "experimental_observation",
                "antigen.epitope": "SIINFEKL",
                "mhc.allele": "H-2-Kb",
                "mhc.species": "mouse",
                "mhc.class": "I",
                "alpha.cdr3": "CAASDNYQLIW",
                "beta.cdr3": "CASSRANYEQYF",
                "label": 1,
                "source": {"doi": "doi:10.1038/test.1", "authors": ["Evelyn Carter"]},
            }
        ) + chr(10)
        (cur_out / "delivery" / "trainer" / "eligible_records.jsonl").write_text(
            row, encoding="utf-8"
        )
        (cur_out / "normalization" / "normalized_records.jsonl").write_text(row, encoding="utf-8")
        SharedRepository(Path(captured_argv[ws_idx])).ingest_curator_delivery(
            curator_run_root=cur_out
        )
        return 0

    monkeypatch.setattr(cur_cli, "main", fake_curator_main)
    paper_pdf = tmp_path / "paper.pdf"
    paper_pdf.write_bytes(b"%PDF-1.4")

    scripted = ScriptedChatClient(
        [
            ("inspect_sequential_releases", {}),
            ("answer_trainer_query", {"answer_markdown": "Inspected 1 curated pair."}),
            ("query_target_investigators", {"peptide": "SIINFEKL"}),
            ("answer_scientific_query", {"answer_markdown": "Studied by Evelyn Carter."}),
        ]
    )
    wf = AgenticWorkflow(
        WorkflowConfig(
            run_root=tmp_path / "wf_run",
            input_files=(paper_pdf,),
            doi="10.1038/test.1",
            curator_goal="Extract pairs.",
        ),
        clients=[scripted],
    )
    res = wf.run()
    assert res["status"] == "completed"
    assert res["curator_result"]["status"] == "completed"
    assert "--input-files" in captured_argv
    assert res["trainer_result"]["status"] == "completed"
    assert res["recommender_result"]["status"] == "completed"
