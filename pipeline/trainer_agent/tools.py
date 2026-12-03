"""Typed host tools for the autonomous Trainer agent."""

from __future__ import annotations

from core_engine.trainer.policy import RetrainPolicy
from pipeline.workspace.runtime import ToolDefinition

from .dispatch import (
    CANONICAL_PAN_COMPOSITIONS,
    CANONICAL_PAN_DOMAINS,
    SEQUENCE_LEVELS,
)
from .execution_tools import (
    handle_compare_runs,
    handle_dispatch_job,
    handle_extract_and_rank,
    handle_publish_repository,
    handle_submit,
)
from .state import TrainerWorkspaceState, _open_csv
from .workspace_tools import (
    handle_answer_trainer_query,
    handle_benchmark_audit,
    handle_inspect_releases,
    handle_materialize_workspace,
    handle_verify_partition,
)


def build_trainer_tools(ws: TrainerWorkspaceState) -> list[ToolDefinition]:
    policy = RetrainPolicy()
    return [
        ToolDefinition(
            name="inspect_sequential_releases",
            description="Inspect curated cross-species MHC pairs in SharedRepository or release_root, compute domain counts and delta vs prior checkpoint, and run the REUSE vs FULL retrain policy.",
            properties={
                "release_root": {"type": "string"},
                "prior_champion_records": {"type": "integer"},
                "usable_checkpoint": {"type": "boolean"},
                "explicit_train": {"type": "boolean"},
            },
            required=(),
            handler=lambda args: handle_inspect_releases(ws, policy, args),
        ),
        ToolDefinition(
            name="materialize_training_workspace",
            description="Slice and materialize any custom or full cross-species MHC dataset from SharedRepository or pairs_path (CSV/JSON/JSONL) into a leak-free Native Trainer workspace with 34-aa MHC pseudosequences and balanced evaluation splits.",
            properties={
                "pairs_path": {"type": "string"},
                "output_dir": {"type": "string"},
                "level": {"type": "string", "enum": list(SEQUENCE_LEVELS)},
                "domains": {
                    "type": "array",
                    "items": {"type": "string", "enum": list(CANONICAL_PAN_DOMAINS)},
                },
                "species": {"type": "array", "items": {"type": "string"}},
                "mhc_classes": {"type": "array", "items": {"type": "string", "enum": ["I", "II"]}},
                "mhc_alleles": {"type": "array", "items": {"type": "string"}},
                "peptides": {"type": "array", "items": {"type": "string"}},
                "antigen_keywords": {"type": "array", "items": {"type": "string"}},
                "min_peptide_len": {"type": "integer"},
                "max_peptide_len": {"type": "integer"},
                "max_records": {"type": "integer"},
                "val_fraction": {"type": "number"},
                "test_fraction": {"type": "number"},
                "seed": {"type": "integer"},
            },
            required=(),
            handler=lambda args: handle_materialize_workspace(ws, args),
        ),
        ToolDefinition(
            name="verify_partition_and_leakage",
            description="Verify 34-position MHC pseudosequences, CFW-endpoint TCR grouping, and zero train-vs-eval leakage across workspace CSV splits.",
            properties={
                "workspace_dir": {"type": "string"},
                "max_rows_per_file": {"type": "integer"},
            },
            required=(),
            handler=lambda args: handle_verify_partition(ws, args),
        ),
        ToolDefinition(
            name="dispatch_trainer_job",
            description="Plan or execute a validated native cross-species MHC Trainer job (capabilities, native_train, native_eval, embed_pmhc, or rank_tcrs).",
            properties={
                "job_type": {
                    "type": "string",
                    "enum": [
                        "capabilities",
                        "native_train",
                        "native_eval",
                        "embed_pmhc",
                        "rank_tcrs",
                    ],
                },
                "dispatch_mode": {"type": "string", "enum": ["validate_and_plan", "execute"]},
                "model_id": {"type": "string"},
                "level": {"type": "string", "enum": list(SEQUENCE_LEVELS)},
                "precision": {"type": "string", "enum": ["fp32", "tf32", "bf16"]},
                "domains": {
                    "type": "array",
                    "items": {"type": "string", "enum": list(CANONICAL_PAN_DOMAINS)},
                },
                "compositions": {
                    "type": "array",
                    "items": {"type": "string", "enum": list(CANONICAL_PAN_COMPOSITIONS)},
                },
                "data_dir": {"type": "string"},
                "test_csv": {"type": "string"},
                "targets_path": {"type": "string"},
                "tcr_pool_path": {"type": "string"},
                "asset_root": {"type": "string"},
                "checkpoint": {"type": "string"},
                "output_root": {"type": "string"},
                "output_json": {"type": "string"},
                "output_npz": {"type": "string"},
                "output_jsonl": {"type": "string"},
                "layer": {"type": "integer"},
                "top_k": {"type": "integer"},
                "device": {"type": "string"},
                "seed": {"type": "integer"},
                "run_label": {"type": "string"},
                "pep_max_len": {"type": "integer"},
                "tcr_max_len": {"type": "integer"},
                "finetune": {"type": "boolean"},
                "rand_neg": {"type": "boolean"},
                "negatives_per_positive": {"type": "integer"},
                "fixed_validation": {"type": "boolean"},
                "class_weighted": {"type": "boolean"},
                "gradient_accumulation_steps": {"type": "integer"},
                "warm_start": {"type": "string"},
                "resume_checkpoint": {"type": "string"},
                "splits": {"type": "array", "items": {"type": "string"}},
                "rounds": {"type": "integer"},
                "redraw_negatives": {"type": "boolean"},
                "num_workers": {"type": "integer"},
                "batch_size": {"type": "integer"},
                "eval_batch_size": {"type": "integer"},
                "learning_rate": {"type": "number"},
                "epochs": {"type": "integer"},
                "early_stop": {"type": "integer"},
                "timeout_seconds": {"type": "integer"},
            },
            required=("job_type",),
            handler=lambda args: handle_dispatch_job(ws, args),
        ),
        ToolDefinition(
            name="extract_and_rank_for_recommender",
            description="Extract frozen layer-30 CLS pMHC representations and rank top-3 domain-matched, distinct-core-CDR3alpha/beta natural TCR clonotypes (excluding known positives) for Recommender.",
            properties={
                "asset_root": {"type": "string"},
                "checkpoint": {"type": "string"},
                "targets_path": {"type": "string"},
                "tcr_pool_path": {"type": "string"},
                "output_npz": {"type": "string"},
                "output_tcr_jsonl": {"type": "string"},
                "model_id": {"type": "string"},
                "layer": {"type": "integer"},
                "top_k": {"type": "integer"},
                "device": {"type": "string"},
            },
            required=(),
            handler=lambda args: handle_extract_and_rank(ws, args),
        ),
        ToolDefinition(
            name="benchmark_unseen_and_transfer",
            description="Aggregate multi-seed AUROC and MCC (mean +/- s.d.) across evaluation splits and MHC domains.",
            properties={
                "experiment_root": {"type": "string"},
                "target_domain": {
                    "type": "string",
                    "enum": ["human_I", "human_II", "nonhuman_I", "nonhuman_II"],
                },
            },
            required=(),
            handler=lambda args: handle_benchmark_audit(ws, args),
        ),
        ToolDefinition(
            name="publish_trainer_repository_state",
            description="Publish updated cross-species MHC model checkpoints, layer-30 pMHC embeddings, and ranked TCR clonotypes to SharedRepository.",
            properties={
                "model_id": {"type": "string"},
                "checkpoint_uris": {"type": "array", "items": {"type": "string"}},
                "trained_pair_count": {"type": "integer"},
                "embeddings_path": {"type": "string"},
                "tcr_rankings_path": {"type": "string"},
                "embeddings_or_scores_path": {"type": "string"},
                "representation_layer": {"type": "string"},
                "selection_rationale": {"type": "string"},
            },
            required=(),
            handler=lambda args: handle_publish_repository(ws, args),
        ),
        ToolDefinition(
            name="compare_trainer_runs",
            description="Compare checkpoints, epochs, validation scores, and evaluation metrics across all Trainer jobs dispatched in this session.",
            properties={},
            required=(),
            handler=lambda args: handle_compare_runs(ws, args),
        ),
        ToolDefinition(
            name="answer_trainer_query",
            description="Conclude an interactive or custom natural-language training/evaluation session and return a grounded Markdown report without overwriting SharedRepository.",
            properties={
                "answer_markdown": {"type": "string"},
                "checkpoint_paths": {"type": "array", "items": {"type": "string"}},
            },
            required=("answer_markdown",),
            handler=lambda args: handle_answer_trainer_query(ws, args),
            terminal=True,
        ),
        ToolDefinition(
            name="submit_trainer_delivery",
            description="Write structured Trainer delivery receipt after publishing updated state to SharedRepository and finish a continual closed-loop run.",
            properties={
                "summary": {"type": "string"},
                "recommended_regimes": {"type": "array", "items": {"type": "string"}},
            },
            required=("summary",),
            handler=lambda args: handle_submit(ws, args),
            terminal=True,
        ),
    ]


__all__ = ["TrainerWorkspaceState", "_open_csv", "build_trainer_tools"]
