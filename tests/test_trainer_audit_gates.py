"""Trainer regression tests for representation provenance, Level IV V-domain gate, and completion gate."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch

from core_engine.trainer.data.balanced_pairing import materialize_training_workspace
from core_engine.trainer.input_settings import CapabilityCaps, apply_capability_filter
from core_engine.trainer.native import representations as rep_mod
from pipeline.trainer_agent.execution_tools import handle_publish_repository, handle_submit
from pipeline.trainer_agent.state import TrainerWorkspaceState
from pipeline.workspace.store import SharedWorkspace


def test_representation_export_provenance_no_false_finetuned_layer30_alias(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class _StubTokenizer:
        def __call__(self, seqs: list[str], **_kwargs: Any) -> dict[str, torch.Tensor]:
            ids = torch.tensor([[0, 5, 6, 2] for _ in seqs], dtype=torch.long)
            return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}

    class _MultiLayerEncoder(torch.nn.Module):
        def forward(self, input_ids=None, **_kwargs: Any) -> Any:
            bsz, seqlen = input_ids.shape
            states = tuple(
                torch.full((bsz, seqlen, 640), float(layer_idx + 1) * 0.01, dtype=torch.float32)
                for layer_idx in range(31)
            )
            return type("Out", (), {"last_hidden_state": states[-1], "hidden_states": states})()

    class _StubClassifier(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.encoder = _MultiLayerEncoder()

    monkeypatch.setattr(rep_mod, "load_tokenizer", lambda *_a, **_kw: _StubTokenizer())
    monkeypatch.setattr(rep_mod, "build_model", lambda *_a, **_kw: _StubClassifier())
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

    targets = [
        {
            "target_id": "GILGFVFTL__HLA-A*02:01",
            "peptide_sequence": "GILGFVFTL",
            "mhc_allele": "HLA-A*02:01",
        }
    ]

    # 1. Pretrained export (checkpoint=None) must NOT emit finetuned_layer_30 or layer_30
    pre_npz = tmp_path / "pretrained.npz"
    rep_mod.extract_pmhc_embeddings(
        targets,
        asset_root=tmp_path,
        output_npz=pre_npz,
        checkpoint=None,
        layer=30,
        device="cpu",
    )
    with np.load(pre_npz, allow_pickle=False) as d_pre:
        assert str(d_pre["encoder_source"].item()) == "pretrained"
        assert "pretrained_layer_30" in d_pre.files
        assert "finetuned_layer_30" not in d_pre.files
        assert "layer_30" not in d_pre.files

    # 2. Finetuned layer-10 export must NOT emit finetuned_layer_30 or layer_30
    ckpt = tmp_path / "ckpt.pt"
    ckpt.write_bytes(b"PT")
    l10_npz = tmp_path / "finetuned_l10.npz"
    rep_mod.extract_pmhc_embeddings(
        targets,
        asset_root=tmp_path,
        output_npz=l10_npz,
        checkpoint=ckpt,
        layer=10,
        device="cpu",
    )
    with np.load(l10_npz, allow_pickle=False) as d_l10:
        assert str(d_l10["encoder_source"].item()) == "finetuned"
        assert int(d_l10["effective_layer"].item()) == 10
        assert "finetuned_layer_10" in d_l10.files
        assert "finetuned_layer_30" not in d_l10.files
        assert "layer_30" not in d_l10.files

    # 3. Out-of-bounds layer raises ValueError
    with pytest.raises(ValueError, match="out of bounds"):
        rep_mod.extract_pmhc_embeddings(
            targets,
            asset_root=tmp_path,
            output_npz=tmp_path / "oob.npz",
            checkpoint=ckpt,
            layer=99,
            device="cpu",
        )


def test_level4_rejects_cdr3_only_and_short_ab_inputs_without_padding_upgrade(
    tmp_path: Path,
) -> None:
    va_base = "M" + ("A" * 92)
    vb_base = "M" + ("V" * 92)
    records = [
        # CDR3-only record -> must NOT be upgraded/padded into Level IV
        {
            "peptide": "GILGFVFTL",
            "mhc_allele": "HLA-A*02:01",
            "alpha.cdr3": "CAVRDSNYQLIW",
            "beta.cdr3": "CASSIRSSYEQYF",
            "label": 1,
        },
        # Short slash-joined CDR3s placed in `ab` -> must ALSO be rejected in Level IV
        {
            "peptide": "NLVPMVATV",
            "mhc_allele": "HLA-A*02:01",
            "ab": "CAVRGGSNYKLTF/CASSLAPGATNEKLFF",
            "label": 1,
        },
        # Valid full-length variable-domain records (70-127 aa per chain)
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
        {
            "peptide": "KLGGALQAK",
            "mhc_allele": "HLA-A*03:01",
            "alpha.cdr3": "CAGADSNYQLIW",
            "beta.cdr3": "CASSQETQYF",
            "alpha.vseq.reconstructed": va_base + "CAGADSNYQLIWFGAGTKLSVKP",
            "beta.vseq.reconstructed": vb_base + "CASSQETQYFGPGTRLTVT",
            "label": 1,
        },
    ]
    ws_out = tmp_path / "lvl4_strict"
    receipt = materialize_training_workspace(records, ws_out, level="4", seed=42)
    assert receipt["skipped_missing_variable_domain_count"] == 2
    assert receipt["resolved_positive_count"] == 3

    caps4 = CapabilityCaps.for_level("IV")
    kept, _audit, rejected = apply_capability_filter(
        pd.DataFrame(
            [
                {
                    "pep": "GILGFVFTL",
                    "hla": "YFAMYGEKVAHTHVDTLYVRYHYYTWAVLAYTWY",
                    "ab": "CAVRDSNYQLIW/CASSIRSSYEQYF",
                    "label": 1,
                },
                {
                    "pep": "ELAGIGILTV",
                    "hla": "YFAMYGEKVAHTHVDTLYVRYHYYTWAVLAYTWY",
                    "ab": f"{va_base}CAVSGGGADGLTFFGAGTKLSVKP/{vb_base}CASSQVSDTEAFFFGPGTKLTVT",
                    "label": 1,
                },
            ]
        ),
        caps4,
    )
    assert len(kept) == 1
    assert rejected.get("alpha_not_variable_domain") == 1


def test_trainer_publish_and_submit_require_verified_checkpoints_and_successful_execution(
    tmp_path: Path,
) -> None:
    shared = SharedWorkspace(tmp_path / "shared_tr")
    ws = TrainerWorkspaceState(run_root=tmp_path / "tr_run", shared_repo=shared)
    ws.inspected_releases.append(
        {"release_root": str(tmp_path), "retrain_policy_decision": {"mode": "TRAIN"}}
    )
    # Pointing default_checkpoint_path to a non-existent checkpoint file must NOT satisfy verification
    ws.default_checkpoint_path = tmp_path / "missing_ckpt.pt"

    pub_res = handle_publish_repository(ws, {})
    assert pub_res["status"] == "missing_checkpoints"
    assert shared.read_slot("predictor_checkpoints")["status"] == "empty"

    sub_res = handle_submit(ws, {"summary": "Inspection only without checkpoint"})
    assert sub_res["status"] == "gate_pending"

    # Even if an older checkpoint exists on disk, a failed execute dispatch blocks submit
    real_ckpt = tmp_path / "real_ckpt.pt"
    real_ckpt.write_bytes(b"PT")
    ws.default_checkpoint_path = real_ckpt
    ws.dispatches.append(
        {
            "dispatch_mode": "execute",
            "status": "executed_nonzero",
            "metadata": {"job_type": "train"},
            "command_preview": "python scripts/run_trainer_native.py train ...",
            "dispatch_manifest_path": str(tmp_path / "manifest.json"),
        }
    )
    sub_failed = handle_submit(ws, {"summary": "Attempt after failed training"})
    assert sub_failed["status"] == "gate_pending"
    assert "executed_ok" in sub_failed["reason"]


def test_materialize_workspace_normalizes_domain_aliases_and_rejects_unknown(
    tmp_path: Path,
) -> None:
    records = [
        {
            "peptide": "GILGFVFTL",
            "mhc_allele": "HLA-A*02:01",
            "alpha.cdr3": "CAVRDSNYQLIW",
            "beta.cdr3": "CASSIRSSYEQYF",
            "label": 1,
        },
        {
            "peptide": "NLVPMVATV",
            "mhc_allele": "HLA-A*02:01",
            "alpha.cdr3": "CAVRGGSNYKLTF",
            "beta.cdr3": "CASSLAPGATNEKLFF",
            "label": 1,
        },
        {
            "peptide": "SIINFEKL",
            "mhc_allele": "H-2-Kb",
            "alpha.cdr3": "CAASDNYQLIW",
            "beta.cdr3": "CASSRANYEQYF",
            "label": 1,
        },
    ]
    receipt = materialize_training_workspace(
        records, tmp_path / "alias_ws", level="3", domains=["human_hla_i"], seed=42
    )
    assert receipt["resolved_positive_count"] == 2
    with pytest.raises(ValueError, match="unsupported MHC domain"):
        materialize_training_workspace(
            records, tmp_path / "bad_ws", level="3", domains=["invalid_domain"], seed=42
        )
