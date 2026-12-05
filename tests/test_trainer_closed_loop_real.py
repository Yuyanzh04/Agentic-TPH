"""End-to-end closed-loop integration test across Curator, Trainer (PyTorch ESM2), SharedWorkspace, and Recommender (HGB)."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
from transformers import EsmConfig, EsmModel, EsmTokenizer

from pipeline.curator_agent.agent import CuratorAgent
from pipeline.curator_agent.downstream import consumer_views, finalize_science
from pipeline.curator_parsing.contracts import Budget, ModelResult
from pipeline.workspace import SHARED_SLOTS, AgenticWorkflow, WorkflowConfig


pytestmark = [pytest.mark.trainer, pytest.mark.recommendation]

ESM2_VOCAB_TOKENS = (
    "<cls>",
    "<pad>",
    "<eos>",
    "<unk>",
    "L",
    "A",
    "G",
    "V",
    "S",
    "E",
    "R",
    "T",
    "I",
    "D",
    "P",
    "K",
    "Q",
    "N",
    "F",
    "Y",
    "M",
    "H",
    "W",
    "C",
    "X",
    "B",
    "U",
    "Z",
    "O",
    ".",
    "-",
    "<null_1>",
    "<mask>",
)


class ClosedLoopWorkflowClient:
    """Deterministic tool-sequence planner driving TrainerAgent and RecommenderAgent."""

    def __init__(self, calls: list[tuple[str, dict[str, Any]]]) -> None:
        self.calls = list(calls)
        self.cursor = 0
        self.source = "integration_planner"
        self.model = "closed-loop-planner"

    def complete_tool_call_with_evidence(
        self, **_kwargs: Any
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        if self.cursor >= len(self.calls):
            raise AssertionError("Planned tool calls exhausted before terminal submission")
        tool_name, arguments = self.calls[self.cursor]
        self.cursor += 1
        return (
            {
                "tool_name": tool_name,
                "arguments": arguments,
                "tool_call_id": f"cl_{self.cursor:03d}",
            },
            {
                "provider_source": self.source,
                "model": self.model,
                "response_id": f"cl_resp_{self.cursor:03d}",
                "finish_reason": "tool_calls",
                "usage": {"prompt_tokens": 110, "completion_tokens": 45},
            },
        )

    def complete_json(self, **_kwargs: Any) -> dict[str, Any]:
        return {
            "text_summary": "Studies CD8+ and CD4+ T-cell antigen recognition across human HLA and murine H-2 alleles.",
            "research_focus": ["Cross-species TCR-pMHC specificity", "Epitope discovery"],
            "mhc_preferences": ["HLA-A*02:01", "HLA-DRB1*01:01", "H-2-Kb", "H-2-IAb"],
            "antigen_preferences": ["viral antigens", "model epitopes"],
            "confidence": "high",
        }


def _build_local_esm2_150m_asset_root(asset_root: Path) -> tuple[Path, dict[str, torch.Tensor]]:
    """Materialize a local 30-layer, 640-dim EsmModel asset directory with exact byte-size manifest."""
    model_dir = asset_root / "esm2-150M"
    model_dir.mkdir(parents=True, exist_ok=True)

    vocab_path = model_dir / "vocab.txt"
    vocab_path.write_text("\n".join(ESM2_VOCAB_TOKENS) + "\n", encoding="utf-8")
    tokenizer = EsmTokenizer(vocab_file=str(vocab_path))
    tokenizer.save_pretrained(str(model_dir))

    torch.manual_seed(13)
    config = EsmConfig(
        vocab_size=len(ESM2_VOCAB_TOKENS),
        hidden_size=640,
        num_hidden_layers=30,
        num_attention_heads=4,
        intermediate_size=16,
        pad_token_id=1,
        mask_token_id=32,
        token_dropout=False,
    )
    backbone = EsmModel(config)
    initial_snapshot = {
        name: param.detach().clone()
        for name, param in backbone.named_parameters()
        if name.endswith("embeddings.word_embeddings.weight")
        or name.endswith("encoder.layer.29.output.dense.weight")
    }
    backbone.save_pretrained(str(model_dir), safe_serialization=False)

    manifest_files = [
        {"path": p.name, "size": p.stat().st_size}
        for p in sorted(model_dir.iterdir())
        if p.is_file()
    ]
    manifest = {
        "schema_version": 1,
        "models": {
            "esm2-150M": {
                "relative_root": "esm2-150M",
                "files": manifest_files,
            }
        },
    }
    (asset_root / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return asset_root, initial_snapshot


def _run_curator_extraction_stage(base_dir: Path) -> Path:
    """Run Curator tabular extraction, normalization, source verification, and consumer projection."""
    raw_repo = base_dir / "curated_tables"
    raw_repo.mkdir(parents=True, exist_ok=True)
    csv_path = raw_repo / "pan_mhc_tcr_screen.csv"

    # 20 distinct paired alpha/beta TCR-pMHC observations spanning all 4 MHC domains
    # across 4 independent research groups (5 chronological studies per group).
    catalog_specs = [
        # Group 0 (human_I & human_II)
        (
            "GILGFVFTL",
            "HLA-A*02:01",
            "CAVDNNNDMRF",
            "CASSIRSSYEQYF",
            "human",
            "R_LAB_0",
            "2022-03-10",
            "10.1038/s41590-022-0100-1",
        ),
        (
            "NLVPMVATV",
            "HLA-A*02:01",
            "CAVRGGSNYKLTF",
            "CASSLAPGATNEKLFF",
            "human",
            "R_LAB_0",
            "2023-01-15",
            "10.1038/s41590-023-0101-1",
        ),
        (
            "ELAGIGILTV",
            "HLA-A*02:01",
            "CAVSGGGADGLTF",
            "CASSQVSDTEAFF",
            "human",
            "R_LAB_0",
            "2024-02-20",
            "10.1038/s41590-024-0102-1",
        ),
        (
            "PKYVKQNTLKLAT",
            "HLA-DRB1*01:01",
            "CAGAGSQGNLIF",
            "CASSLRGQGNYGYTF",
            "human",
            "R_LAB_0",
            "2025-05-12",
            "10.1038/s41590-025-0103-1",
        ),
        (
            "GELIGILNAAKVPAD",
            "HLA-DRB1*01:01",
            "CAVRDSNYQLIW",
            "CASSVAGLAGETQYF",
            "human",
            "R_LAB_0",
            "2026-01-18",
            "10.1038/s41590-026-0104-1",
        ),
        # Group 1 (human_I & nonhuman_I)
        (
            "GLCTLVAML",
            "HLA-A*02:01",
            "CAEDNNARLMF",
            "CSARDGTGNGYTF",
            "human",
            "R_LAB_1",
            "2022-06-01",
            "10.1038/s41590-022-0200-2",
        ),
        (
            "TPRVTGGGAM",
            "HLA-B*07:02",
            "CAVKTDKLIF",
            "CASSLGQAYEQYF",
            "human",
            "R_LAB_1",
            "2023-04-11",
            "10.1038/s41590-023-0201-2",
        ),
        (
            "RPHERNGFTVL",
            "HLA-B*07:02",
            "CAASGGSYIPTF",
            "CASSRLAGGTDTQYF",
            "human",
            "R_LAB_1",
            "2024-07-09",
            "10.1038/s41590-024-0202-2",
        ),
        (
            "SIINFEKL",
            "H-2-Kb",
            "CAASANSGTYQRF",
            "CASSRANYEQYF",
            "mouse",
            "R_LAB_1",
            "2025-03-22",
            "10.1038/s41590-025-0203-2",
        ),
        (
            "ASNENMETM",
            "H-2-Db",
            "CAVSGFASALTF",
            "CASSGTGDSNTEVFF",
            "mouse",
            "R_LAB_1",
            "2026-02-05",
            "10.1038/s41590-026-0204-2",
        ),
        # Group 2 (human_II & nonhuman_II)
        (
            "PVSKMRMATPLLMQA",
            "HLA-DRB1*01:01",
            "CAFMKTSYDKVIF",
            "CASSQDRLTGGYTF",
            "human",
            "R_LAB_2",
            "2022-08-14",
            "10.1038/s41590-022-0300-3",
        ),
        (
            "AAYSDQATPLLLSPR",
            "HLA-DRB1*04:01",
            "CAVNTDKLIF",
            "CASSPGQGAYEQYF",
            "human",
            "R_LAB_2",
            "2023-09-19",
            "10.1038/s41590-023-0301-3",
        ),
        (
            "SAVRLRSSVPGVRLL",
            "HLA-DRB1*04:01",
            "CAGQLSGGSNYKLTF",
            "CASSLAGNTEAFF",
            "human",
            "R_LAB_2",
            "2024-10-03",
            "10.1038/s41590-024-0302-3",
        ),
        (
            "ISQAVHAAHAEINEAGR",
            "H-2-IAb",
            "CAASRDSGQKLVF",
            "CASGDFWGDTLYF",
            "mouse",
            "R_LAB_2",
            "2025-06-28",
            "10.1038/s41590-025-0303-3",
        ),
        (
            "FEAQKAKANKAVD",
            "H-2-IAb",
            "CAASDTNTGKLTF",
            "CASSQDWGGYEQYF",
            "mouse",
            "R_LAB_2",
            "2026-02-19",
            "10.1038/s41590-026-0304-3",
        ),
        # Group 3 (nonhuman_I & nonhuman_II & human_I)
        (
            "SSYRRPVGI",
            "H-2-Kb",
            "CAASAGGYQNFYF",
            "CASSDWGGAETLYF",
            "mouse",
            "R_LAB_3",
            "2022-11-05",
            "10.1038/s41590-022-0400-4",
        ),
        (
            "SSLENFRAYV",
            "H-2-Db",
            "CAVSNYNVLYF",
            "CASSRDRGTEVFF",
            "mouse",
            "R_LAB_3",
            "2023-12-12",
            "10.1038/s41590-023-0401-4",
        ),
        (
            "KAVYNFATM",
            "H-2-Db",
            "CAASNTNKVVF",
            "CASGDAGGGERLFF",
            "mouse",
            "R_LAB_3",
            "2024-08-25",
            "10.1038/s41590-024-0402-4",
        ),
        (
            "HAAHAEINEA",
            "H-2-IAb",
            "CAVSMDSNYQLIW",
            "CASSLGGQDTQYF",
            "mouse",
            "R_LAB_3",
            "2025-09-14",
            "10.1038/s41590-025-0403-4",
        ),
        (
            "LLWNGPMAV",
            "HLA-A*02:01",
            "CAVRDGDKIIF",
            "CASSYSATGELFF",
            "human",
            "R_LAB_3",
            "2026-03-01",
            "10.1038/s41590-026-0404-4",
        ),
    ]

    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "cdr3_alpha",
                "cdr3_beta",
                "peptide",
                "mhc",
                "v_alpha",
                "j_alpha",
                "v_beta",
                "j_beta",
                "assay",
                "binder",
            ]
        )
        for pep, mhc, c3a, c3b, sp, _rid, _dt, _doi in catalog_specs:
            va = "TRAV12-2" if sp == "human" else "TRAV14-1"
            ja = "TRAJ43" if sp == "human" else "TRAJ13"
            vb = "TRBV19" if sp == "human" else "TRBV13-1"
            jb = "TRBJ2-7"
            writer.writerow([c3a, c3b, pep, mhc, va, ja, vb, jb, "pMHC tetramer", "positive"])

    row_meta_by_pep = {
        pep: (sp, rid, pub_dt, doi, idx)
        for idx, (pep, _mhc, _c3a, _c3b, sp, rid, pub_dt, doi) in enumerate(catalog_specs, start=2)
    }

    class CuratorTableBackend:
        roles = {"planner": SimpleNamespace(image_input=False, tool_mode="native")}

        def __init__(self) -> None:
            self.turn = 0
            self.agent: CuratorAgent | None = None

        def generate(self, _request: Any) -> ModelResult:
            assert self.agent is not None
            self.turn += 1
            if self.turn == 1:
                actions = [
                    {
                        "tool_name": "inspect_external_repository",
                        "arguments": {
                            "repo_id": "pan-mhc-screen",
                            "local_path": str(raw_repo),
                            "parent_doi": "10.1038/s41590-026-0100-0",
                        },
                        "tool_call_id": "cur_1",
                    }
                ]
            elif self.turn == 2:
                actions = [
                    {
                        "tool_name": "parse_external_repository",
                        "arguments": {"repo_id": "pan-mhc-screen", "mode": "extract"},
                        "tool_call_id": "cur_2",
                    }
                ]
            else:
                for rec in self.agent.state["records"].values():
                    pep_seq = str(rec["fields"]["peptide"]).strip().upper()
                    sp, rid, pub_dt, doi, row_num = row_meta_by_pep[pep_seq]
                    uids = rec.get("source", {}).get("evidence_ids") or [
                        "unit::external_repository::pan-mhc-screen"
                    ]
                    loc = {
                        "source_path": str(csv_path),
                        "sheet": "pan_mhc_tcr_screen.csv",
                        "row": row_num,
                    }
                    prov = {
                        "mechanism": "literal",
                        "source_unit_ids": uids,
                        "locator": loc,
                        "source_locators": [loc],
                    }
                    rec["fields"].update(
                        {
                            "observation_kind": "experimental_observation",
                            "chain_scope": "paired_ab",
                            "tcr_species": sp,
                            "tcr_origin": "natural",
                        }
                    )
                    rec["field_provenance"] = {
                        k: prov for k in ("cdr3_alpha", "cdr3_beta", "peptide", "mhc")
                    }
                    rec["semantic_evidence"] = [
                        {
                            "evidence_nature": "experimental",
                            "association_status": "positive",
                            "label": 1,
                            "evidence_kind": "source_row_positive",
                            "label_attribution": "per_record",
                            "reason": "Verified pMHC multimer sorting binder.",
                        }
                    ]
                    rec["source"].update(
                        {
                            "article_ids": [f"doi:{doi}"],
                            "doi": doi,
                            "title": f"Antigen-specific T-cell study ({pep_seq})",
                            "published_at": pub_dt,
                            "authors": [
                                {
                                    "researcher_id": rid,
                                    "name": f"Principal Investigator {rid[-1]}",
                                }
                            ],
                        }
                    )
                actions = [
                    {
                        "tool_name": "submit",
                        "arguments": {
                            "completion_status": "complete",
                            "findings": [
                                {
                                    "record_ids": list(self.agent.state["records"].keys()),
                                    "evidence_ids": list(self.agent.state["observed"].keys()),
                                }
                            ],
                            "unresolved": [],
                        },
                        "tool_call_id": "cur_3",
                    }
                ]
            return ModelResult(
                "",
                actions=actions,
                usage={},
                response_ref=f"cur_resp_{self.turn}",
                evidence={},
            )

    curator_root = base_dir / "curator_run"
    backend = CuratorTableBackend()
    curator_agent = CuratorAgent(
        root=curator_root,
        backend=backend,
        task="trainer",
        goal="Extract paired pan-MHC TCR-pMHC binding records and publication provenance.",
        budget=Budget(max_requests=8, max_turns=8, wall_seconds=60),
        allow_execution=False,
    )
    backend.agent = curator_agent
    cur_res = curator_agent.run()
    assert cur_res["status"] in {"complete", "partial"}

    fin = finalize_science(curator_agent, task="trainer")
    assert fin["delivery"]["consumers"]["trainer"]["record_count"] == 20

    rec_view = consumer_views(
        curator_root / "delivery",
        curator_root / "normalization" / "normalized_records.jsonl",
        task="recommendation",
        conflicts_path=curator_root / "normalization" / "cross_conflicts.jsonl",
    )
    assert rec_view["recommendation"]["record_count"] == 20
    return curator_root


def test_real_closed_loop_curator_pytorch_trainer_and_hgb_recommender(tmp_path: Path) -> None:
    asset_root, initial_backbone_weights = _build_local_esm2_150m_asset_root(tmp_path / "assets")
    curator_root = _run_curator_extraction_stage(tmp_path)

    trainer_calls: list[tuple[str, dict[str, Any]]] = [
        ("inspect_sequential_releases", {"explicit_train": True}),
        (
            "materialize_training_workspace",
            {
                "level": "3",
                "val_fraction": 0.2,
                "test_fraction": 0.2,
                "seed": 42,
            },
        ),
        ("verify_partition_and_leakage", {}),
        (
            "dispatch_trainer_job",
            {
                "job_type": "native_train",
                "dispatch_mode": "execute",
                "model_id": "esm2-150M",
                "level": "3",
                "precision": "fp32",
                "device": "cpu",
                "batch_size": 4,
                "eval_batch_size": 8,
                "learning_rate": 5e-4,
                "epochs": 1,
                "early_stop": 4,
                "seed": 42,
                "save_last_checkpoint": True,
            },
        ),
        (
            "dispatch_trainer_job",
            {
                "job_type": "native_eval",
                "dispatch_mode": "execute",
                "model_id": "esm2-150M",
                "level": "3",
                "precision": "fp32",
                "device": "cpu",
                "eval_batch_size": 8,
            },
        ),
        (
            "extract_and_rank_for_recommender",
            {
                "model_id": "esm2-150M",
                "layer": 30,
                "top_k": 3,
                "device": "cpu",
            },
        ),
        (
            "publish_trainer_repository_state",
            {
                "model_id": "esm2-150M",
                "selection_rationale": "Fine-tuned 30-layer ESM2 pan-MHC checkpoint and layer-30 representations.",
            },
        ),
        (
            "submit_trainer_delivery",
            {
                "summary": "Trained pan-MHC ESM2 predictor, evaluated held-out split, and exported layer-30 embeddings and TCR rankings.",
                "recommended_regimes": ["Joint pan-MHC Level III fine-tuning"],
            },
        ),
    ]

    recommender_calls: list[tuple[str, dict[str, Any]]] = [
        ("inspect_histories_and_representations", {}),
        ("synthesize_researcher_profiles", {"researcher_ids": ["R_LAB_0", "R_LAB_1"]}),
        ("validate_temporal_holdout", {}),
        (
            "score_history_and_representations",
            {"researcher_ids": ["R_LAB_0", "R_LAB_1"], "top_k": 3},
        ),
        (
            "synthesize_evidence_linked_reports",
            {"researcher_ids": ["R_LAB_0", "R_LAB_1"], "use_llm_narrative": False},
        ),
        (
            "submit_recommender_delivery",
            {
                "summary": "Generated chronological holdout metrics, HGB candidate rankings, and source-linked reports.",
            },
        ),
    ]

    planner = ClosedLoopWorkflowClient([*trainer_calls, *recommender_calls])
    workflow_root = tmp_path / "closed_loop_workflow"
    workflow = AgenticWorkflow(
        WorkflowConfig(
            run_root=workflow_root,
            curator_run_root=curator_root,
            asset_root=asset_root,
            allow_trainer_execute=True,
            allow_recommender_kmer_fallback=False,
        ),
        clients=[planner],  # type: ignore[list-item]
    )
    summary = workflow.run()
    assert summary["status"] == "completed", json.dumps(summary, indent=2)

    # 1. Verify all 6 SharedWorkspace slots are populated and versioned
    ws = workflow.workspace
    snap = ws.snapshot_summary()
    for slot in SHARED_SLOTS:
        assert snap["slots"][slot]["status"] == "ready", f"Slot {slot} is not ready"
        assert snap["slots"][slot]["revision"] >= 1

    # 2. Verify real PyTorch checkpoint weights exist on disk and updated during backpropagation
    ckpt_slot = ws.read_slot("predictor_checkpoints")
    ckpt_uris = ckpt_slot["payload"]["data"]["checkpoint_uris"]
    assert len(ckpt_uris) >= 1
    ckpt_path = Path(ckpt_uris[0])
    assert ckpt_path.is_file()
    ckpt_payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    assert "state_dict" in ckpt_payload
    state_dict = ckpt_payload["state_dict"]
    weight_updated = False
    for k, init_tensor in initial_backbone_weights.items():
        cand_key = f"encoder.{k}"
        if cand_key in state_dict and not torch.allclose(state_dict[cand_key], init_tensor):
            weight_updated = True
            break
    assert weight_updated, "Expected fine-tuning gradient updates to modify ESM2 encoder parameters"

    # 3. Verify fine-tuned layer-30 640-dim pMHC representations and domain TCR rankings
    emb_slot = ws.read_slot("pmhc_embeddings_and_tcr_scores")
    emb_data = emb_slot["payload"]["data"]
    npz_path = Path(str(emb_data["embeddings_path"]))
    tcr_path = Path(str(emb_data["tcr_rankings_path"]))
    assert npz_path.is_file()
    assert tcr_path.is_file()

    with np.load(npz_path, allow_pickle=False) as archive:
        assert str(archive["encoder_source"].item()) == "finetuned"
        assert int(archive["effective_layer"].item()) == 30
        assert int(archive["embedding_dim"].item()) == 640
        mat = archive["finetuned_layer_30"]
        assert mat.shape == (20, 640)
        assert np.isfinite(mat).all()
        assert float(np.linalg.norm(mat)) > 0.0

    tcr_rows = [
        json.loads(line)
        for line in tcr_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(tcr_rows) == 20
    assert all(len(r.get("top_rows") or []) >= 1 for r in tcr_rows)

    # 4. Verify 3-seed HGB chronological holdout validation and PDF/HTML/Markdown reports
    holdout_path = workflow_root / "recommender_run" / "validation" / "temporal_holdout.json"
    assert holdout_path.is_file()
    holdout = json.loads(holdout_path.read_text(encoding="utf-8"))
    assert holdout["connected_component_count"] == 4
    assert "hgb" in holdout["methods"]

    for rid in ("R_LAB_0", "R_LAB_1"):
        rep_dir = workflow_root / "recommender_run" / "reports" / rid
        md_file = rep_dir / "report.md"
        html_file = rep_dir / "report.html"
        pdf_file = rep_dir / "report.pdf"
        assert md_file.is_file() and md_file.stat().st_size > 100
        assert html_file.is_file() and html_file.stat().st_size > 200
        assert pdf_file.is_file() and pdf_file.read_bytes().startswith(b"%PDF-")
