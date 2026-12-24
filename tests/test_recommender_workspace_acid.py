"""Concurrency, snapshot isolation, checkpoint recovery, and feature computation tests for SharedWorkspace and Recommender."""

from __future__ import annotations

import json
import math
import multiprocessing
from pathlib import Path
import time
from typing import Any

import numpy as np
import pytest

from core_engine.trainer.policy import RetrainPolicy
from pipeline.recommender_agent import RecommenderAgent, RecommenderAgentConfig
from pipeline.recommender_agent.ranking_tools import handle_score_candidates
from pipeline.recommender_agent.scoring import (
    FEATURE_NAMES,
    ResearcherRecord,
    build_corpus_statistics,
    build_feature_matrix,
    fit_online_hgb_ranker,
    normalize_embedding_map,
    score_with_hgb_ensemble,
)
from pipeline.recommender_agent.state import (
    RecommenderWorkspaceState,
    handle_inspect,
    refresh_if_shared_repo_updated,
)
from pipeline.trainer_agent import TrainerAgent, TrainerAgentConfig
from pipeline.trainer_agent.execution_tools import (
    _collect_verified_checkpoints,
    _resolve_run_checkpoint,
    handle_publish_repository,
)
from pipeline.trainer_agent.state import TrainerWorkspaceState
from pipeline.trainer_agent.workspace_tools import handle_inspect_releases
from pipeline.workspace import AgenticWorkflow, SharedWorkspace, WorkflowConfig


def deterministic_sequence_embedding(sequence: str, dim: int = 64) -> np.ndarray:
    import hashlib

    vec = np.zeros(dim, dtype=np.float32)
    seq = str(sequence or "").strip().upper()
    if not seq:
        vec[0] = 1.0
        return vec
    for k in (1, 2, 3):
        for idx in range(max(0, len(seq) - k + 1)):
            digest = hashlib.blake2b(seq[idx : idx + k].encode("utf-8"), digest_size=8).digest()
            vec[int.from_bytes(digest[:4], "little") % dim] += 1.0 if (digest[4] & 1) == 0 else -1.0
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm > 1e-12 else vec


pytestmark = [pytest.mark.recommendation, pytest.mark.trainer]


class ScriptedClient:
    """Deterministic tool-calling client that optionally raises after `interrupt_after` calls."""

    def __init__(
        self,
        calls: list[tuple[str, dict[str, Any]]],
        *,
        interrupt_after: int | None = None,
    ) -> None:
        self.calls = list(calls)
        self.interrupt_after = interrupt_after
        self.cursor = 0
        self.source = "scripted_test"
        self.model = "scripted-planner"

    def complete_tool_call_with_evidence(
        self, **_kwargs: Any
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        if self.interrupt_after is not None and self.cursor >= self.interrupt_after:
            raise RuntimeError("Transient transport interruption during tool planning")
        if self.cursor >= len(self.calls):
            raise AssertionError("Scripted tool sequence exhausted before terminal submission")
        tool_name, arguments = self.calls[self.cursor]
        self.cursor += 1
        return (
            {
                "tool_name": tool_name,
                "arguments": arguments,
                "tool_call_id": f"tc_{self.cursor:03d}",
            },
            {
                "provider_source": self.source,
                "model": self.model,
                "response_id": f"resp_{self.cursor:03d}",
                "finish_reason": "tool_calls",
                "usage": {"prompt_tokens": 90, "completion_tokens": 35},
            },
        )

    def complete_json(self, **_kwargs: Any) -> dict[str, Any]:
        return {
            "text_summary": "Investigates cross-species MHC class I and class II T-cell epitopes.",
            "research_focus": ["CD8+ and CD4+ T-cell antigen presentation"],
            "mhc_preferences": ["HLA-A*02:01", "HLA-DRB1*01:01", "H-2-IAb"],
            "antigen_preferences": ["viral epitopes"],
            "confidence": "high",
        }


def _write_layer30_npz(path: Path, target_ids: list[str], *, seed: int = 19) -> Path:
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


def _concurrent_publish_worker(
    ws_root_str: str,
    ready_dir_str: str,
    producer: str,
    slot: str,
    iterations: int,
) -> None:
    ws = SharedWorkspace(Path(ws_root_str))
    ready_dir = Path(ready_dir_str)
    (ready_dir / producer).write_text("ready\n", encoding="utf-8")
    deadline = time.monotonic() + 15.0
    while len(list(ready_dir.iterdir())) < 3:
        if time.monotonic() > deadline:
            raise TimeoutError("Timed out waiting for concurrent worker barrier")
        time.sleep(0.005)

    for step in range(1, iterations + 1):
        artifact_file = ready_dir / f"{producer}_step_{step:02d}.json"
        artifact_file.write_text(
            json.dumps({"producer": producer, "step": step}),
            encoding="utf-8",
        )
        ws.publish_slot(
            slot=slot,
            producer=producer,
            payload={"step": step, "meta_path": str(artifact_file)},
            summary={"producer": producer, "step": step},
        )


def test_multiprocess_concurrent_slot_publications_preserve_all_revisions(
    tmp_path: Path,
) -> None:
    ws_root = tmp_path / "concurrent_ws"
    ready_dir = tmp_path / "ready_sync"
    ready_dir.mkdir(parents=True)
    ws = SharedWorkspace(ws_root)

    specs = (
        ("curator", "curated_binding_pairs", 10),
        ("trainer", "predictor_checkpoints", 10),
        ("recommender", "recommendation_reports", 10),
    )
    ctx = multiprocessing.get_context("spawn")
    procs = [
        ctx.Process(
            target=_concurrent_publish_worker,
            args=(str(ws_root), str(ready_dir), producer, slot, count),
        )
        for producer, slot, count in specs
    ]
    for p in procs:
        p.start()
    for p in procs:
        p.join(timeout=45.0)
        assert p.exitcode == 0, f"Worker {p} exited with {p.exitcode}"

    manifest = ws.read_manifest()
    assert len(manifest["history"]) == 30
    for producer, slot, count in specs:
        slot_state = ws.read_slot(slot)
        assert slot_state["revision"] == count
        assert slot_state["producer"] == producer
        observed_steps = []
        for rev in range(1, count + 1):
            rev_entry = ws.read_slot(slot, revision=rev)
            assert rev_entry["revision"] == rev
            observed_steps.append(rev_entry["payload"]["data"]["step"])
        assert observed_steps == list(range(1, count + 1))


def test_immutable_revision_snapshots_and_negative_pair_eviction(tmp_path: Path) -> None:
    ws = SharedWorkspace(tmp_path / "versioned_ws")

    # Revision 1: ingest an experimentally positive binding pair
    cur_r1 = tmp_path / "cur_r1"
    (cur_r1 / "delivery" / "trainer").mkdir(parents=True)
    pos_r1 = {
        "observation_id": "obs-r1-pos",
        "association_status": "positive",
        "label": 1,
        "antigen.epitope": "GILGFVFTL",
        "mhc.allele": "HLA-A*02:01",
        "alpha.cdr3": "CAVDNNNDMRF",
        "beta.cdr3": "CASSIRSSYEQYF",
        "reference_id": "doi:10.1038/s41587-025-0101-1",
        "source": {
            "doi": "10.1038/s41587-025-0101-1",
            "published_at": "2025-03-10",
            "authors": [{"name": "Elena Vance", "researcher_id": "R_VANCE"}],
        },
    }
    (cur_r1 / "delivery" / "trainer" / "eligible_records.jsonl").write_text(
        json.dumps(pos_r1) + "\n",
        encoding="utf-8",
    )
    ws.ingest_curator_delivery(curator_run_root=cur_r1, producer="curator")

    rev1_pairs = ws.read_pairs_store(revision=1)
    assert len(rev1_pairs) == 1
    assert rev1_pairs[0]["antigen.epitope"] == "GILGFVFTL"

    # Revision 2: flip the first biological pair to negative (with a new observation_id to verify
    # 5-tuple matching) and introduce a new positive MHC-II binding pair
    cur_r2 = tmp_path / "cur_r2"
    (cur_r2 / "delivery" / "trainer").mkdir(parents=True)
    flipped_neg = {
        "observation_id": "obs-r2-reassessed",
        "association_status": "negative",
        "label": 0,
        "antigen.epitope": "GILGFVFTL",
        "mhc.allele": "HLA-A*02:01",
        "alpha.cdr3": "CAVDNNNDMRF",
        "beta.cdr3": "CASSIRSSYEQYF",
        "reference_id": "doi:10.1038/s41587-025-0101-1",
        "source": {"doi": "10.1038/s41587-025-0101-1"},
    }
    pos_r2 = {
        "observation_id": "obs-r2-new-pos",
        "association_status": "positive",
        "label": 1,
        "antigen.epitope": "PKYVKQNTLKLAT",
        "mhc.allele": "HLA-DRB1*01:01",
        "alpha.cdr3": "CAGAGSQGNLIF",
        "beta.cdr3": "CASSLRGQGNYGYTF",
        "reference_id": "doi:10.1038/s41587-026-0202-2",
        "source": {
            "doi": "10.1038/s41587-026-0202-2",
            "published_at": "2026-01-20",
            "authors": [{"name": "Marcus Lin", "researcher_id": "R_LIN"}],
        },
    }
    (cur_r2 / "delivery" / "trainer" / "eligible_records.jsonl").write_text(
        json.dumps(flipped_neg) + "\n" + json.dumps(pos_r2) + "\n",
        encoding="utf-8",
    )
    ws.ingest_curator_delivery(curator_run_root=cur_r2, producer="curator")

    latest_pairs = ws.read_pairs_store()
    assert [r["antigen.epitope"] for r in latest_pairs] == ["PKYVKQNTLKLAT"]

    evicted_log = ws.store_dir / "retracted_or_nonpositive_pairs.jsonl"
    assert evicted_log.is_file()
    evicted_rows = [
        json.loads(ln) for ln in evicted_log.read_text(encoding="utf-8").splitlines() if ln.strip()
    ]
    assert len(evicted_rows) >= 1

    # Revision 1 snapshot remains immutable even after working store eviction
    rev1_after = ws.read_pairs_store(revision=1)
    assert [r["antigen.epitope"] for r in rev1_after] == ["GILGFVFTL"]
    rev2_after = ws.read_pairs_store(revision=2)
    assert [r["antigen.epitope"] for r in rev2_after] == ["PKYVKQNTLKLAT"]

    with pytest.raises(KeyError):
        ws.read_slot("curated_binding_pairs", revision=999)
    with pytest.raises(KeyError):
        ws.read_pairs_store(revision=999)
    with pytest.raises(ValueError):
        ws.read_slot("curated_binding_pairs", revision=0)


def test_cross_agent_revision_refresh_and_checkpoint_reuse_binding(tmp_path: Path) -> None:
    repo = SharedWorkspace(tmp_path / "handoff_ws")

    # Round 1 corpus with 4 independent researcher components so holdout validation fits HGB
    cur_r1 = tmp_path / "cur_handoff_r1"
    (cur_r1 / "delivery" / "recommendation").mkdir(parents=True)
    obs_r1 = []
    for idx in range(8):
        obs_r1.append(
            {
                "observation_id": f"obs-h1-{idx}",
                "values": {
                    "antigen.epitope": f"PEPTIDE{idx:02d}A",
                    "mhc.allele": "HLA-A*02:01" if idx % 2 == 0 else "H-2-Db",
                    "mhc.class": "I",
                    "mhc.species": "human" if idx % 2 == 0 else "mouse",
                },
                "source": {
                    "article_ids": [f"doi:10.1038/h1.{idx // 2}"],
                    "published_at": f"202{idx // 2 + 1}-05-10",
                    "authors": [
                        {
                            "researcher_id": f"R_COMP_{idx // 2}",
                            "name": f"Investigator {idx // 2}",
                        }
                    ],
                },
            }
        )
    # Give each researcher a third target so chronological split has >=2 history + >=1 holdout
    for r_i in range(4):
        obs_r1.append(
            {
                "observation_id": f"obs-h1-extra-{r_i}",
                "values": {
                    "antigen.epitope": f"PEPTIDE{(r_i * 2 + 2) % 8:02d}A",
                    "mhc.allele": "HLA-A*02:01",
                    "mhc.class": "I",
                    "mhc.species": "human",
                },
                "source": {
                    "article_ids": [f"doi:10.1038/h1.late.{r_i}"],
                    "published_at": "2026-02-01",
                    "authors": [
                        {
                            "researcher_id": f"R_COMP_{r_i}",
                            "name": f"Investigator {r_i}",
                        }
                    ],
                },
            }
        )
    (cur_r1 / "delivery" / "recommendation" / "interest_records.jsonl").write_text(
        "".join(json.dumps(x) + "\n" for x in obs_r1),
        encoding="utf-8",
    )
    repo.ingest_curator_delivery(curator_run_root=cur_r1, producer="curator")

    t_list_r1 = json.loads((repo.store_dir / "candidate_targets.json").read_text(encoding="utf-8"))
    npz_r1 = _write_layer30_npz(
        tmp_path / "emb_rev1.npz",
        [str(t["canonical_target_id"]) for t in t_list_r1],
        seed=11,
    )
    repo.publish_slot(
        slot="pmhc_embeddings_and_tcr_scores",
        producer="trainer",
        payload={
            "representation_layer": "finetuned/layer_30",
            "embeddings_path": str(npz_r1),
            "embeddings_or_scores_path": str(npz_r1),
        },
        summary={"representation_layer": "finetuned/layer_30", "has_embeddings": True},
    )

    rec_ws = RecommenderWorkspaceState(
        run_root=tmp_path / "rec_live",
        profile_client=ScriptedClient([]),  # type: ignore[arg-type]
        shared_repo=repo,
    )
    insp1 = handle_inspect(rec_ws, {})
    assert insp1["status"] == "ok"
    assert rec_ws.bound_slot_revisions["pmhc_embeddings_and_tcr_scores"] == 1

    score1 = handle_score_candidates(rec_ws, {"researcher_ids": ["R_COMP_0"], "top_k": 3})
    assert score1["status"] == "ok"
    assert len(rec_ws.fitted_models) == 3

    # Upstream Curator + Trainer publish revision 2 with a new target and updated embeddings
    cur_r2 = tmp_path / "cur_handoff_r2"
    (cur_r2 / "delivery" / "recommendation").mkdir(parents=True)
    (cur_r2 / "delivery" / "recommendation" / "interest_records.jsonl").write_text(
        json.dumps(
            {
                "observation_id": "obs-h2-novel",
                "values": {
                    "antigen.epitope": "SIINFEKL",
                    "mhc.allele": "H-2-Kb",
                    "mhc.class": "I",
                    "mhc.species": "mouse",
                },
                "source": {
                    "article_ids": ["doi:10.1038/h2.new"],
                    "published_at": "2026-04-01",
                    "authors": [{"researcher_id": "R_COMP_3", "name": "Investigator 3"}],
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )
    repo.ingest_curator_delivery(curator_run_root=cur_r2, producer="curator")
    t_list_r2 = json.loads((repo.store_dir / "candidate_targets.json").read_text(encoding="utf-8"))
    npz_r2 = _write_layer30_npz(
        tmp_path / "emb_rev2.npz",
        [str(t["canonical_target_id"]) for t in t_list_r2],
        seed=29,
    )
    repo.publish_slot(
        slot="pmhc_embeddings_and_tcr_scores",
        producer="trainer",
        payload={
            "representation_layer": "finetuned/layer_30",
            "embeddings_path": str(npz_r2),
            "embeddings_or_scores_path": str(npz_r2),
        },
        summary={"representation_layer": "finetuned/layer_30", "has_embeddings": True},
    )

    # Same RecommenderWorkspaceState instance detects rev_0001 -> rev_0002, reloads vectors, and invalidates stale models
    refreshed = refresh_if_shared_repo_updated(rec_ws)
    assert refreshed is True
    assert rec_ws.bound_slot_revisions["pmhc_embeddings_and_tcr_scores"] == 2
    assert "SIINFEKL__H-2-Kb" in rec_ws.embeddings
    assert rec_ws.fitted_models == []

    scored = handle_score_candidates(rec_ws, {"researcher_ids": ["R_COMP_0"], "top_k": 3})
    assert scored["status"] == "ok"
    assert len(rec_ws.fitted_models) == 3

    # Trainer inspect_releases automatically binds existing verified checkpoint from SharedWorkspace for REUSE
    prior_pt = tmp_path / "champion_fold0_best.pt"
    prior_pt.write_bytes(b"PT_WEIGHTS")
    repo.publish_slot(
        slot="predictor_checkpoints",
        producer="trainer",
        payload={
            "model_id": "esm2-150M",
            "checkpoint_uris": [str(prior_pt)],
            "trained_pair_count": 250,
        },
        summary={"checkpoint_count": 1, "trained_pair_count": 250},
    )
    cur_pairs = tmp_path / "cur_pairs_small"
    (cur_pairs / "delivery" / "trainer").mkdir(parents=True)
    (cur_pairs / "delivery" / "trainer" / "eligible_records.jsonl").write_text(
        json.dumps(
            {
                "observation_id": "obs-tr-1",
                "association_status": "positive",
                "label": 1,
                "antigen.epitope": "GILGFVFTL",
                "mhc.allele": "HLA-A*02:01",
                "alpha.cdr3": "CAVDNNNDMRF",
                "beta.cdr3": "CASSIRSSYEQYF",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    repo.ingest_curator_delivery(curator_run_root=cur_pairs, producer="curator")

    tr_ws = TrainerWorkspaceState(run_root=tmp_path / "tr_reuse", shared_repo=repo)
    insp_tr = handle_inspect_releases(tr_ws, RetrainPolicy(), {})
    assert insp_tr["status"] == "ok"
    assert tr_ws.latest_checkpoint_path == prior_pt.resolve()
    assert str(insp_tr["retrain_policy_decision"]["mode"]).lower() == "reuse"

    # Null-value checkpoint guards in execution_tools
    fallback_dir = tmp_path / "train_null_best"
    fallback_dir.mkdir(parents=True)
    last_pt = fallback_dir / "last.pt"
    last_pt.write_bytes(b"LAST_PT")
    resolved_null = _resolve_run_checkpoint(
        fallback_dir,
        {"best_checkpoint": None, "epochs": [{"epoch": 1, "checkpoint": None}]},
    )
    assert resolved_null == last_pt.resolve()

    valid_uris, missing_uris = _collect_verified_checkpoints(tr_ws, [None, ""])
    assert valid_uris == [str(prior_pt.resolve())]
    assert missing_uris == []
    pub_tr = handle_publish_repository(tr_ws, {})
    assert pub_tr["status"] == "ok"


def test_trainer_recommender_and_workflow_checkpoint_resume(tmp_path: Path) -> None:
    ws_root = tmp_path / "resume_shared_ws"
    repo = SharedWorkspace(ws_root)

    # Seed binding pairs and multi-component researcher histories
    cur_seed = tmp_path / "cur_resume_seed"
    (cur_seed / "delivery" / "trainer").mkdir(parents=True)
    (cur_seed / "delivery" / "recommendation").mkdir(parents=True)
    pair_rows = [
        {
            "observation_id": f"pair-{idx}",
            "association_status": "positive",
            "label": 1,
            "antigen.epitope": pep,
            "mhc.allele": allele,
            "alpha.cdr3": c3a,
            "beta.cdr3": c3b,
            "reference_id": f"doi:10.1038/res.{idx}",
        }
        for idx, (pep, allele, c3a, c3b) in enumerate(
            [
                ("GILGFVFTL", "HLA-A*02:01", "CAVDNNNDMRF", "CASSIRSSYEQYF"),
                ("NLVPMVATV", "HLA-A*02:01", "CAVRGGSNYKLTF", "CASSLAPGATNEKLFF"),
                ("ELAGIGILTV", "HLA-A*02:01", "CAVSGGGADGLTF", "CASSQVSDTEAFF"),
                ("SIINFEKL", "H-2-Kb", "CAASANSGTYQRF", "CASSRANYEQYF"),
                ("PKYVKQNTLKLAT", "HLA-DRB1*01:01", "CAGAGSQGNLIF", "CASSLRGQGNYGYTF"),
                ("ISQAVHAAHAEINEAGR", "H-2-IAb", "CAASRDSGQKLVF", "CASGDFWGDTLYF"),
            ]
        )
    ]
    (cur_seed / "delivery" / "trainer" / "eligible_records.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in pair_rows),
        encoding="utf-8",
    )
    rec_rows = []
    for r_i in range(4):
        for offset in range(3):
            t_idx = (r_i + offset) % len(pair_rows)
            pr = pair_rows[t_idx]
            rec_rows.append(
                {
                    "observation_id": f"int-{r_i}-{offset}",
                    "values": {
                        "antigen.epitope": pr["antigen.epitope"],
                        "mhc.allele": pr["mhc.allele"],
                    },
                    "source": {
                        "article_ids": [f"doi:10.1038/comp{r_i}.p{offset}"],
                        "published_at": f"202{offset + 2}-04-10",
                        "authors": [{"researcher_id": f"R_RES_{r_i}", "name": f"Researcher {r_i}"}],
                    },
                }
            )
    (cur_seed / "delivery" / "recommendation" / "interest_records.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rec_rows),
        encoding="utf-8",
    )
    repo.ingest_curator_delivery(curator_run_root=cur_seed, producer="curator")

    ckpt_file = tmp_path / "pretrained_or_best.pt"
    ckpt_file.write_bytes(b"PT_CHECKPOINT")
    t_objs = json.loads((repo.store_dir / "candidate_targets.json").read_text(encoding="utf-8"))
    emb_npz = _write_layer30_npz(
        tmp_path / "resume_layer30.npz",
        [str(t["canonical_target_id"]) for t in t_objs],
    )

    # 1. Standalone TrainerAgent interrupt + resume
    tr_run_dir = tmp_path / "tr_agent_resume"
    tr_part1 = ScriptedClient(
        [
            ("inspect_sequential_releases", {}),
            ("materialize_training_workspace", {"level": "3"}),
        ],
        interrupt_after=2,
    )
    tr_agent_1 = TrainerAgent(
        TrainerAgentConfig(
            run_root=tr_run_dir,
            checkpoint_path=ckpt_file,
            embeddings_root=emb_npz,
            shared_repo_root=ws_root,
        ),
        clients=[tr_part1],  # type: ignore[list-item]
    )
    with pytest.raises(Exception):
        tr_agent_1.run("Materialize workspace and publish checkpoints.")
    assert (tr_run_dir / "agent_state.json").is_file()

    tr_part2 = ScriptedClient(
        [
            ("verify_partition_and_leakage", {}),
            (
                "publish_trainer_repository_state",
                {"selection_rationale": "Resumed Trainer session."},
            ),
            ("submit_trainer_delivery", {"summary": "Completed after checkpoint resume."}),
        ]
    )
    tr_agent_2 = TrainerAgent(
        TrainerAgentConfig(
            run_root=tr_run_dir,
            checkpoint_path=ckpt_file,
            embeddings_root=emb_npz,
            shared_repo_root=ws_root,
        ),
        clients=[tr_part2],  # type: ignore[list-item]
    )
    tr_res = tr_agent_2.run("Materialize workspace and publish checkpoints.", resume=True)
    assert tr_res["status"] == "completed"
    assert tr_res["turn_count"] == 5
    assert tr_res["domain_state"]["materialized_workspace_count"] == 1
    assert tr_res["domain_state"]["partition_check_count"] == 1

    # 2. Standalone RecommenderAgent interrupt (after fitting HGB models & scoring) + resume
    rec_run_dir = tmp_path / "rec_agent_resume"
    rec_part1 = ScriptedClient(
        [
            ("inspect_histories_and_representations", {}),
            ("synthesize_researcher_profiles", {"researcher_ids": ["R_RES_0"]}),
            ("score_history_and_representations", {"researcher_ids": ["R_RES_0"], "top_k": 2}),
        ],
        interrupt_after=4,
    )
    rec_agent_1 = RecommenderAgent(
        RecommenderAgentConfig(run_root=rec_run_dir, shared_repo_root=ws_root),
        clients=[rec_part1],  # type: ignore[list-item]
    )
    with pytest.raises(Exception):
        rec_agent_1.run("Validate holdout, score candidates, and render reports.")
    assert (rec_run_dir / "fitted_hgb_models.pkl").is_file()

    rec_part2 = ScriptedClient(
        [
            ("synthesize_evidence_linked_reports", {"researcher_ids": ["R_RES_0"]}),
            ("submit_recommender_delivery", {"summary": "Reports rendered from restored state."}),
        ]
    )
    rec_agent_2 = RecommenderAgent(
        RecommenderAgentConfig(run_root=rec_run_dir, shared_repo_root=ws_root),
        clients=[rec_part2],  # type: ignore[list-item]
    )
    rec_res = rec_agent_2.run(
        "Validate holdout, score candidates, and render reports.", resume=True
    )
    assert rec_res["status"] == "completed"
    assert rec_res["turn_count"] == 5
    assert rec_res["domain_state"]["fitted_model_count"] == 3
    assert (rec_run_dir / "reports" / "R_RES_0" / "report.pdf").is_file()

    # 3. AgenticWorkflow stage-level + turn-level resume without re-running completed Trainer
    wf_dir = tmp_path / "wf_resume_out"
    wf_client_1 = ScriptedClient(
        [
            # Trainer completes
            ("inspect_sequential_releases", {}),
            ("publish_trainer_repository_state", {"selection_rationale": "Workflow stage 2."}),
            ("submit_trainer_delivery", {"summary": "Trainer stage done."}),
            # Recommender runs 2 turns then interrupts
            ("inspect_histories_and_representations", {}),
            ("synthesize_researcher_profiles", {"researcher_ids": ["R_RES_1"]}),
        ],
        interrupt_after=5,
    )
    wf_1 = AgenticWorkflow(
        WorkflowConfig(
            run_root=wf_dir,
            curator_run_root=cur_seed,
            checkpoint_path=ckpt_file,
            embeddings_path=emb_npz,
        ),
        clients=[wf_client_1],  # type: ignore[list-item]
    )
    with pytest.raises(Exception):
        wf_1.run()
    wf_state = json.loads((wf_dir / "workflow_state.json").read_text(encoding="utf-8"))
    assert wf_state["ingest_completed"] is True
    assert wf_state["trainer_completed"] is True

    # Resume workflow: client ONLY supplies the remaining Recommender tool calls; if Trainer ran again,
    # tool names would not exist in Trainer's registry and would fail!
    wf_client_2 = ScriptedClient(
        [
            ("score_history_and_representations", {"researcher_ids": ["R_RES_1"], "top_k": 2}),
            ("synthesize_evidence_linked_reports", {"researcher_ids": ["R_RES_1"]}),
            ("submit_recommender_delivery", {"summary": "Workflow resumed to completion."}),
        ]
    )
    wf_2 = AgenticWorkflow(
        WorkflowConfig(
            run_root=wf_dir,
            curator_run_root=cur_seed,
            checkpoint_path=ckpt_file,
            embeddings_path=emb_npz,
            resume=True,
        ),
        clients=[wf_client_2],  # type: ignore[list-item]
    )
    wf_res = wf_2.run()
    assert wf_res["status"] == "completed"
    assert (wf_dir / "recommender_run" / "reports" / "R_RES_1" / "report.pdf").is_file()


def test_recommender_feature_schema_coauthor_recency_versions_and_cold_start() -> None:
    targets = {
        "T_HIST": {
            "canonical_target_id": "T_HIST",
            "peptide_sequence": "GILGFVFTL",
            "mhc_allele": "HLA-A*02:01",
            "norm_mhc_allele": "A0201",
            "mhc_class": "I",
            "mhc_species": "human",
            "antigen": "Influenza M1",
            "category": "viral",
            "paper_ids": ["doi:10.1038/shared_collab"],
        },
        "T_OLD": {
            "canonical_target_id": "T_OLD",
            "peptide_sequence": "NLVPMVATV",
            "mhc_allele": "HLA-A*02:01",
            "norm_mhc_allele": "A0201",
            "mhc_class": "I",
            "mhc_species": "human",
            "antigen": "CMV pp65",
            "category": "viral",
            "paper_ids": ["doi:10.1038/archive2018"],
        },
        "T_COAUTHOR_RECENT": {
            "canonical_target_id": "T_COAUTHOR_RECENT",
            "peptide_sequence": "ELAGIGILTV",
            "mhc_allele": "HLA-A*02:01",
            "norm_mhc_allele": "A0201",
            "mhc_class": "I",
            "mhc_species": "human",
            "antigen": "Melan-A",
            "category": "tumor",
            "paper_ids": ["doi:10.1038/recent2026"],
        },
        "T_OTHER": {
            "canonical_target_id": "T_OTHER",
            "peptide_sequence": "SIINFEKL",
            "mhc_allele": "H-2-Kb",
            "norm_mhc_allele": "H2KB",
            "mhc_class": "I",
            "mhc_species": "mouse",
            "antigen": "OVA",
            "category": "model",
            "paper_ids": ["doi:10.1038/mouse2025"],
        },
    }
    papers = {
        "doi:10.1038/shared_collab": {
            "paper_id": "doi:10.1038/shared_collab",
            "published_at": "2024-06-01",
            "article_ids": ["doi:10.1101/2024.01.01.001", "doi:10.1038/shared_collab"],
            "version_count": 2,
        },
        "doi:10.1038/archive2018": {
            "paper_id": "doi:10.1038/archive2018",
            "published_at": "2018-03-15",
            "version_count": 1,
        },
        "doi:10.1038/recent2026": {
            "paper_id": "doi:10.1038/recent2026",
            "published_at": "2026-02-10",
            "article_ids": [
                "doi:10.1101/2025.08.01.100",
                "doi:10.1101/2025.11.01.100",
                "doi:10.1038/recent2026",
            ],
            "version_count": 3,
        },
        "doi:10.1038/mouse2025": {
            "paper_id": "doi:10.1038/mouse2025",
            "published_at": "2025-09-20",
            "version_count": 1,
        },
    }
    embeddings = normalize_embedding_map(
        {
            tid: deterministic_sequence_embedding(meta["peptide_sequence"], dim=64)
            for tid, meta in targets.items()
        }
    )
    researchers = [
        ResearcherRecord(
            "R_QUERY",
            "Query Researcher",
            ("T_HIST",),
            ("doi:10.1038/shared_collab",),
        ),
        ResearcherRecord(
            "R_COAUTHOR",
            "Collaborating Researcher",
            ("T_HIST", "T_COAUTHOR_RECENT"),
            ("doi:10.1038/shared_collab", "doi:10.1038/recent2026"),
        ),
        ResearcherRecord(
            "R_INDEP_1",
            "Independent Researcher 1",
            ("T_OLD", "T_OTHER"),
            ("doi:10.1038/archive2018",),
        ),
        ResearcherRecord(
            "R_INDEP_2",
            "Independent Researcher 2",
            ("T_OTHER", "T_HIST"),
            ("doi:10.1038/mouse2025",),
        ),
    ]
    stats = build_corpus_statistics(
        targets,
        [r.history_target_ids for r in researchers],
        researchers=researchers,
        papers=papers,
    )

    cands = ["T_OLD", "T_COAUTHOR_RECENT"]
    X_warm = build_feature_matrix(
        visible_history=("T_HIST",),
        candidate_ids=cands,
        targets=targets,
        embeddings=embeddings,
        stats=stats,
        researcher_id="R_QUERY",
    )
    X_cold = build_feature_matrix(
        visible_history=(),
        candidate_ids=cands,
        targets=targets,
        embeddings=embeddings,
        stats=stats,
        researcher_id="R_QUERY",
    )
    assert X_warm.shape == (2, 38)
    assert X_cold.shape == (2, 38)

    col_pop = FEATURE_NAMES.index("log_public_paper_count")
    col_rec = FEATURE_NAMES.index("recent_public_paper_count")
    col_ver = FEATURE_NAMES.index("log_public_version_count")
    col_hver = FEATURE_NAMES.index("log_history_paper_version_count")
    col_has = FEATURE_NAMES.index("has_history")
    col_co = FEATURE_NAMES.index("collab_known_coauthor_item_affinity")

    # Verify study-level counts vs distinct researcher counts on T_HIST (2 studies, 3 researchers)
    X_hist = build_feature_matrix(
        visible_history=(),
        candidate_ids=["T_HIST"],
        targets=targets,
        embeddings=embeddings,
        stats=stats,
        researcher_id="R_QUERY",
    )
    col_auth = FEATURE_NAMES.index("log_public_author_count")
    assert X_hist[0, col_pop] == pytest.approx(math.log1p(2.0))
    assert X_hist[0, col_auth] == pytest.approx(math.log1p(3.0))

    # 2018-03 vs 2026-02 reference month -> 95-month exponential decay exp(-95 / 24)
    assert X_warm[0, col_pop] > 0.0
    assert X_warm[0, col_rec] == pytest.approx(math.exp(-95.0 / 24.0), rel=1e-4)
    assert X_warm[0, col_rec] != X_warm[0, col_pop]
    # 2026-02 target has recency exp(0) == 1.0 and version_count == 3
    assert X_warm[1, col_rec] == pytest.approx(1.0)
    assert X_warm[1, col_ver] == pytest.approx(math.log1p(3.0))
    # Undated target contributes 0.0 to recent_public_paper_count
    undated_targets = {
        **targets,
        "T_UNDATED": {
            "canonical_target_id": "T_UNDATED",
            "peptide_sequence": "KLMNPQRST",
            "mhc_allele": "HLA-A*02:01",
            "norm_mhc_allele": "A0201",
            "mhc_class": "I",
            "mhc_species": "human",
            "paper_ids": ["doi:10.1038/undated"],
        },
    }
    undated_embs = {
        **embeddings,
        "T_UNDATED": deterministic_sequence_embedding("KLMNPQRST", dim=64),
    }
    undated_embs = normalize_embedding_map(undated_embs)
    undated_stats = build_corpus_statistics(
        undated_targets,
        [r.history_target_ids for r in researchers],
        researchers=researchers,
        papers=papers,
    )
    X_undated = build_feature_matrix(
        visible_history=("T_HIST",),
        candidate_ids=["T_UNDATED"],
        targets=undated_targets,
        embeddings=undated_embs,
        stats=undated_stats,
        researcher_id="R_QUERY",
    )
    assert X_undated[0, col_rec] == 0.0

    # Distinct history paper version groups (1 paper group for T_HIST) reflected in col 12,
    # aligned with exp/recommender/run_research_direction.py.
    assert X_warm[0, col_hver] == pytest.approx(math.log1p(1.0))
    # Coauthor affinity follows log1p(a_c) / log1p(max(1.0, max_c' a_c'))
    expected_a = math.log1p(1.0)
    expected_co_aff = math.log1p(expected_a) / math.log1p(max(1.0, expected_a))
    assert X_warm[1, col_co] == pytest.approx(expected_co_aff, rel=1e-5)
    assert X_warm[0, col_co] == 0.0
    # Warm vs cold-start history indicator and online HGB ensemble scoring on cold-start features
    assert np.all(X_warm[:, col_has] == 1.0)
    assert np.all(X_cold[:, col_has] == 0.0)
    assert np.all(X_cold[:, col_hver] == 0.0)
    assert X_cold[1, col_co] == pytest.approx(expected_co_aff, rel=1e-5)

    models = fit_online_hgb_ranker(
        researchers=researchers,
        targets=targets,
        embeddings=embeddings,
        papers=papers,
    )
    assert len(models) == 3
    cold_scores = score_with_hgb_ensemble(models, X_cold)
    assert cold_scores.shape == (2,) and np.isfinite(cold_scores).all()
