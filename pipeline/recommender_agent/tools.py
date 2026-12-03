"""Typed host tools for the autonomous, continually updating RecommenderAgent."""

from __future__ import annotations

from pipeline.workspace.runtime import ToolDefinition

from .delivery_tools import (
    handle_dispatch_emails,
    handle_render_visual_figures,
    handle_submit,
    handle_synthesize_reports,
)
from .query_tools import (
    handle_answer_query,
    handle_inspect_researcher_evidence,
    handle_onboard_cold_start,
    handle_predict_de_novo,
    handle_query_target_investigators,
    handle_record_feedback,
    handle_search_researchers,
)
from .ranking_tools import (
    handle_review_and_rerank,
    handle_score_candidates,
    handle_synthesize_profiles,
    handle_validate_holdout,
)
from .state import (
    RecommenderWorkspaceState,
    _levenshtein_distance,
    _read_records,
    _safe_dir_slug,
    handle_inspect,
)


def build_recommender_tools(ws: RecommenderWorkspaceState) -> list[ToolDefinition]:
    return [
        ToolDefinition(
            name="inspect_histories_and_representations",
            description="Load or incrementally ingest Curator outputs, author-pMHC histories, candidate targets, Trainer pMHC representations, TCR rankings, and compute continual deltas.",
            properties={
                "author_histories_path": {"type": "string"},
                "candidate_targets_path": {"type": "string"},
                "paper_metadata_path": {"type": "string"},
                "embeddings_path": {"type": "string"},
                "tcr_rankings_path": {"type": "string"},
                "curator_run_root": {"type": "string"},
            },
            required=(),
            handler=lambda args: handle_inspect(ws, args),
        ),
        ToolDefinition(
            name="inspect_researcher_and_evidence",
            description="Read fine-grained researcher trajectories (chronological papers, published pMHCs, prior profile, feedback, representation-nearest unseen targets) and/or specific candidate target evidence.",
            properties={
                "researcher_id": {"type": "string"},
                "target_ids": {"type": "array", "items": {"type": "string"}},
                "nearest_k": {"type": "integer"},
            },
            required=(),
            handler=lambda args: handle_inspect_researcher_evidence(ws, args),
        ),
        ToolDefinition(
            name="query_target_investigators",
            description="Bidirectional graph lookup: query which investigators studied a given peptide sequence, target_id, MHC allele, antigen/disease keyword, host species, or MHC class, returning chronological DOIs, titles, and nearest layer-30 pMHC neighbors.",
            properties={
                "peptide": {"type": "string"},
                "target_id": {"type": "string"},
                "mhc_allele": {"type": "string"},
                "antigen_or_keyword": {"type": "string"},
                "species": {"type": "string"},
                "mhc_class": {"type": "string", "enum": ["I", "II"]},
                "max_targets": {"type": "integer"},
            },
            required=(),
            handler=lambda args: handle_query_target_investigators(ws, args),
        ),
        ToolDefinition(
            name="search_researchers_by_scope",
            description="Search investigators in SharedRepository by host species (human, mouse, macaque), MHC class (I, II), MHC allele, topic keyword, or history-density routing_tier (cold_start, sparse_history, rich_history).",
            properties={
                "species": {"type": "string"},
                "mhc_class": {"type": "string", "enum": ["I", "II"]},
                "mhc_allele": {"type": "string"},
                "keyword": {"type": "string"},
                "routing_tier": {
                    "type": "string",
                    "enum": ["cold_start", "sparse_history", "rich_history"],
                },
                "max_results": {"type": "integer"},
            },
            required=(),
            handler=lambda args: handle_search_researchers(ws, args),
        ),
        ToolDefinition(
            name="onboard_cold_start_researcher",
            description="Register a cold-start investigator (0 prior pMHC records) with explicit host species_scope, mhc_class_scope, mhc_preferences, antigen_preferences, research_focus, and avoid_or_downweight terms.",
            properties={
                "researcher_id": {"type": "string"},
                "display_name": {"type": "string"},
                "email": {"type": "string"},
                "research_summary": {"type": "string"},
                "species_scope": {"type": "array", "items": {"type": "string"}},
                "mhc_class_scope": {"type": "array", "items": {"type": "string"}},
                "mhc_preferences": {"type": "array", "items": {"type": "string"}},
                "antigen_preferences": {"type": "array", "items": {"type": "string"}},
                "research_focus": {"type": "array", "items": {"type": "string"}},
                "avoid_or_downweight": {"type": "array", "items": {"type": "string"}},
            },
            required=("researcher_id",),
            handler=lambda args: handle_onboard_cold_start(ws, args),
        ),
        ToolDefinition(
            name="record_researcher_feedback",
            description="Persist researcher preferences (preferred/excluded targets, species, MHC classes/alleles, and notes) to the shared workspace.",
            properties={
                "researcher_id": {"type": "string"},
                "preferred_target_ids": {"type": "array", "items": {"type": "string"}},
                "excluded_target_ids": {"type": "array", "items": {"type": "string"}},
                "preferred_mhc_alleles": {"type": "array", "items": {"type": "string"}},
                "preferred_species": {"type": "array", "items": {"type": "string"}},
                "preferred_mhc_classes": {"type": "array", "items": {"type": "string"}},
                "allow_cross_species": {"type": "boolean"},
                "allow_cross_mhc_class": {"type": "boolean"},
                "notes": {"type": "string"},
            },
            required=("researcher_id",),
            handler=lambda args: handle_record_feedback(ws, args),
        ),
        ToolDefinition(
            name="synthesize_researcher_profiles",
            description="Create or incrementally update longitudinal researcher antigen profiles from visible pMHC records and feedback.",
            properties={
                "researcher_ids": {"type": "array", "items": {"type": "string"}},
                "max_researchers": {"type": "integer"},
                "incremental_only": {"type": "boolean"},
            },
            required=(),
            handler=lambda args: handle_synthesize_profiles(ws, args),
        ),
        ToolDefinition(
            name="validate_temporal_holdout",
            description="Run coauthor-leakage-free connected-component temporal holdout validation (Last-one, Last-three, Last-paper) comparing three-seed HGB against Popularity, Item-CF, and Max-KNN.",
            properties={},
            required=(),
            handler=lambda args: handle_validate_holdout(ws, args),
        ),
        ToolDefinition(
            name="score_history_and_representations",
            description="Rank unseen pMHC candidates per researcher via species- and MHC-class-gated history-aware adaptive hybrid routing (rich_history HGB+semantic+exploration, sparse_history KNN+semantic, cold_start semantic+medoid+evidence) and attach predicted TCR partners.",
            properties={
                "researcher_ids": {"type": "array", "items": {"type": "string"}},
                "top_k": {"type": "integer"},
                "strict_species": {"type": "boolean"},
                "strict_mhc_class": {"type": "boolean"},
                "explore_novel_slots": {"type": "integer"},
            },
            required=(),
            handler=lambda args: handle_score_candidates(ws, args),
        ),
        ToolDefinition(
            name="review_and_rerank_candidates",
            description="Agentic biological review & reranking: reorder, filter, or attach custom mechanistic/literature rationales to a researcher's unseen candidate shortlist before generating reports.",
            properties={
                "researcher_id": {"type": "string"},
                "ordered_target_ids": {"type": "array", "items": {"type": "string"}},
                "excluded_target_ids": {"type": "array", "items": {"type": "string"}},
                "target_rationales": {"type": "object"},
            },
            required=("researcher_id",),
            handler=lambda args: handle_review_and_rerank(ws, args),
        ),
        ToolDefinition(
            name="render_research_context_figures",
            description="Generate and audit personalized research-association network panels (linking recipient publications -> historical pMHCs <-> recommended pMHCs <- supporting literature under MHC allele braces), ESM-2 binding architecture schematics, and per-target paired TCR score distribution figures (SVG, PNG, and vector PDF).",
            properties={
                "researcher_ids": {"type": "array", "items": {"type": "string"}},
                "render_mode": {"type": "string", "enum": ["vector", "image_gen", "auto"]},
                "max_targets_per_panel": {"type": "integer"},
                "include_model_architecture": {"type": "boolean"},
                "include_score_distributions": {"type": "boolean"},
            },
            required=(),
            handler=lambda args: handle_render_visual_figures(ws, args),
        ),
        ToolDefinition(
            name="synthesize_evidence_linked_reports",
            description="Generate multi-page visual PDF reports (embedding personalized research-association network panels, ESM-2 model architecture schematic, and per-target TCR score profiles), standalone SVG-embedded HTML reports, Markdown reports, and email drafts with source-provenance verification.",
            properties={
                "researcher_ids": {"type": "array", "items": {"type": "string"}},
                "use_llm_narrative": {"type": "boolean"},
                "render_mode": {"type": "string", "enum": ["vector", "image_gen", "auto"]},
                "max_targets_per_panel": {"type": "integer"},
            },
            required=(),
            handler=lambda args: handle_synthesize_reports(ws, args),
        ),
        ToolDefinition(
            name="dispatch_recommendation_emails",
            description="Preview, stage, or send verified personalized research reports and emails via environment-configured transport with outbox idempotency.",
            properties={
                "researcher_ids": {"type": "array", "items": {"type": "string"}},
                "mode": {"type": "string", "enum": ["preview", "stage", "send"]},
                "recipient_overrides": {"type": "object"},
            },
            required=(),
            handler=lambda args: handle_dispatch_emails(ws, args),
        ),
        ToolDefinition(
            name="submit_recommender_delivery",
            description="Publish updated researcher profiles, verified reports, outbox receipts, and wet-lab candidates to SharedRepository and finalize the run.",
            properties={
                "summary": {"type": "string"},
            },
            required=("summary",),
            handler=lambda args: handle_submit(ws, args),
            terminal=True,
        ),
        ToolDefinition(
            name="predict_de_novo_pmhc_and_neighbors",
            description="Predict top domain-matched paired CDR3alpha/beta TCR clonotypes for any de novo / unpublished (peptide, mhc_allele), compute minimum Levenshtein edit distance (d_min) to curated epitopes, and retrieve investigators/DOIs who studied the closest neighbor targets.",
            properties={
                "peptide": {"type": "string"},
                "mhc_allele": {"type": "string"},
                "pseudo_sequence": {"type": "string"},
                "top_k_tcrs": {"type": "integer"},
                "max_neighbors": {"type": "integer"},
                "asset_root": {"type": "string"},
                "checkpoint": {"type": "string"},
                "tcr_pool_path": {"type": "string"},
                "device": {"type": "string"},
            },
            required=("peptide", "mhc_allele"),
            handler=lambda args: handle_predict_de_novo(ws, args),
        ),
        ToolDefinition(
            name="answer_scientific_query",
            description="Terminal completion tool for interactive natural-language lookup or scientific analysis queries (verifies cited target/researcher/paper IDs against SharedRepository without running batch report/email delivery).",
            properties={
                "answer_markdown": {"type": "string"},
                "cited_target_ids": {"type": "array", "items": {"type": "string"}},
                "cited_researcher_ids": {"type": "array", "items": {"type": "string"}},
                "cited_paper_ids": {"type": "array", "items": {"type": "string"}},
            },
            required=("answer_markdown",),
            handler=lambda args: handle_answer_query(ws, args),
            terminal=True,
        ),
    ]


__all__ = [
    "RecommenderWorkspaceState",
    "_levenshtein_distance",
    "_read_records",
    "_safe_dir_slug",
    "build_recommender_tools",
]
