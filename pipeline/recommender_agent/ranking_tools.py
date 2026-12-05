"""Profile synthesis, temporal holdout validation, and adaptive hybrid ranking handlers."""

from __future__ import annotations

import json
from typing import Any

import numpy as np

from pipeline.workspace.store import atomic_write_json

from .prompts import PROFILE_SYSTEM_PROMPT
from .state import RecommenderWorkspaceState, refresh_if_shared_repo_updated
from .scoring import (
    HGB_SEEDS,
    build_corpus_statistics,
    build_feature_matrix,
    connected_author_components,
    fit_three_seed_hgb,
    rank_adaptive_hybrid,
    run_temporal_holdout_validation,
    sample_query_training_candidates,
)


def _check_representations_ready(ws: RecommenderWorkspaceState) -> dict[str, Any] | None:
    if not ws.embeddings or ws.embedding_source in {
        "unloaded",
        "missing_neural_representations",
        "invalid_representations",
    }:
        return {
            "status": "missing_representations",
            "reason": (
                "Verified 640-dimensional fine-tuned layer-30 ESM2 pMHC representations are required "
                "before running holdout validation or candidate ranking."
            ),
        }
    if ws.embedding_source == "sequence_kmer_projection" and not ws.allow_kmer_fallback:
        return {
            "status": "missing_representations",
            "reason": "Synthetic k-mer fallback representations cannot be used for formal candidate scoring.",
        }
    return None


def handle_synthesize_profiles(
    ws: RecommenderWorkspaceState, args: dict[str, Any]
) -> dict[str, Any]:
    refresh_if_shared_repo_updated(ws)
    if not ws.inspected:
        return {
            "status": "precondition_failed",
            "reason": "Call inspect_histories_and_representations first.",
        }
    incremental_only = bool(args.get("incremental_only", False))
    default_pool = (
        ws.stale_researcher_ids
        if (incremental_only and ws.stale_researcher_ids)
        else sorted(ws.researchers)[:5]
    )
    requested = list(args.get("researcher_ids") or default_pool)
    max_count = min(len(requested), int(args.get("max_researchers") or 10))
    synthesized: dict[str, Any] = {}
    reused_ids: list[str] = []

    for rid in requested[:max_count]:
        rec = ws.researchers.get(rid)
        if rec is None:
            continue
        dedup_tids = list(dict.fromkeys(t for t in rec.history_target_ids if t in ws.targets))
        prev = ws.prior_profiles.get(rid)
        if (
            incremental_only
            and prev is not None
            and list(prev.get("visible_history_target_ids") or []) == dedup_tids
            and rid not in ws.feedback_by_researcher
        ):
            ws.profiles[rid] = prev
            synthesized[rid] = prev
            reused_ids.append(rid)
            continue

        visible_records = [
            {
                "target_id": tid,
                "peptide_sequence": ws.targets[tid].get("peptide_sequence"),
                "mhc_allele": ws.targets[tid].get("mhc_allele"),
                "mhc_class": ws.targets[tid].get("mhc_class"),
                "mhc_species": ws.targets[tid].get("mhc_species"),
                "category": ws.targets[tid].get("category"),
            }
            for tid in dedup_tids
        ]
        feedback_list = ws.feedback_by_researcher.get(rid, [])
        prompt_payload: dict[str, Any] = {"visible_pmhc_records": visible_records}
        if prev is not None:
            prompt_payload["previous_profile"] = prev.get("profile")
        if feedback_list:
            prompt_payload["researcher_feedback"] = feedback_list

        user_prompt = (
            "Create or incrementally update a longitudinal researcher profile strictly from these visible pMHC records:\n"
            + json.dumps(prompt_payload, ensure_ascii=False, indent=2)
        )
        profile_json = ws.profile_client.complete_json(
            system=PROFILE_SYSTEM_PROMPT,
            user=user_prompt,
            max_tokens=1024,
        )
        profile_entry = {
            "researcher_id": rid,
            "display_name": rec.display_name,
            "visible_target_count": len(visible_records),
            "visible_history_target_ids": dedup_tids,
            "revision": int((prev or {}).get("revision") or 0) + 1,
            "profile": profile_json,
        }
        ws.profiles[rid] = profile_entry
        synthesized[rid] = profile_entry

    return {
        "status": "ok",
        "synthesized_count": len(synthesized),
        "reused_cached_profile_ids": reused_ids,
        "profiles": synthesized,
    }


def handle_validate_holdout(ws: RecommenderWorkspaceState, _args: dict[str, Any]) -> dict[str, Any]:
    refresh_if_shared_repo_updated(ws)
    if not ws.inspected:
        return {
            "status": "precondition_failed",
            "reason": "Call inspect_histories_and_representations first.",
        }
    rep_err = _check_representations_ready(ws)
    if rep_err is not None:
        return rep_err
    try:
        models, report = run_temporal_holdout_validation(
            researchers=list(ws.researchers.values()),
            targets=ws.targets,
            embeddings=ws.embeddings,
            papers=ws.known_papers,
        )
    except ValueError as exc:
        return {"status": "insufficient_components", "reason": str(exc)}
    ws.fitted_models = models
    ws.holdout_report = report
    atomic_write_json(ws.run_root / "validation" / "temporal_holdout.json", report)
    return report


def handle_score_candidates(ws: RecommenderWorkspaceState, args: dict[str, Any]) -> dict[str, Any]:
    refresh_if_shared_repo_updated(ws)
    if not ws.inspected:
        return {
            "status": "precondition_failed",
            "reason": "Call inspect_histories_and_representations first.",
        }
    rep_err = _check_representations_ready(ws)
    if rep_err is not None:
        return rep_err
    all_researchers = list(ws.researchers.values())
    if not ws.fitted_models:
        eligible = [r for r in all_researchers if len(set(r.history_target_ids)) >= 2]
        comp_map = connected_author_components(all_researchers)
        eligible_comps = {comp_map[r.researcher_id] for r in eligible}
        if len(eligible) >= 2 and len(eligible_comps) >= 2:
            models, report = run_temporal_holdout_validation(
                researchers=all_researchers,
                targets=ws.targets,
                embeddings=ws.embeddings,
                papers=ws.known_papers,
            )
            ws.fitted_models = models
            ws.holdout_report = report
        else:
            stats_fit = build_corpus_statistics(
                ws.targets,
                [r.history_target_ids for r in all_researchers],
                researchers=all_researchers,
                papers=ws.known_papers,
            )
            universe_fit = sorted(t for t in ws.targets if t in ws.embeddings)
            X_all: list[np.ndarray] = []
            y_all: list[np.ndarray] = []
            w_all: list[np.ndarray] = []
            neg_rng = np.random.default_rng(HGB_SEEDS[0])
            for r in all_researchers:
                uniq = list(dict.fromkeys(t for t in r.history_target_ids if t in ws.embeddings))
                if not uniq or len(universe_fit) <= len(uniq):
                    continue
                pos_set = set(uniq)
                sampled_cands, y_q, w_q = sample_query_training_candidates(
                    universe_fit, pos_set, neg_rng, negatives_per_positive=20, max_negatives=100
                )
                if len(sampled_cands) > 0 and 0 < y_q.sum() < len(y_q):
                    X_q = build_feature_matrix(
                        visible_history=uniq,
                        candidate_ids=sampled_cands,
                        targets=ws.targets,
                        embeddings=ws.embeddings,
                        stats=stats_fit,
                        researcher_id=r.researcher_id,
                    )
                    X_all.append(X_q)
                    y_all.append(y_q)
                    w_all.append(w_q)

                cs_cands, y_cs, w_cs = sample_query_training_candidates(
                    universe_fit, {uniq[0]}, neg_rng, negatives_per_positive=20, max_negatives=100
                )
                if len(cs_cands) > 0 and 0 < y_cs.sum() < len(y_cs):
                    X_cs = build_feature_matrix(
                        visible_history=(),
                        candidate_ids=cs_cands,
                        targets=ws.targets,
                        embeddings=ws.embeddings,
                        stats=stats_fit,
                        researcher_id=r.researcher_id,
                    )
                    X_all.append(X_cs)
                    y_all.append(y_cs)
                    w_all.append(w_cs * 0.5)
            if X_all:
                ws.fitted_models = fit_three_seed_hgb(
                    np.concatenate(X_all, axis=0),
                    np.concatenate(y_all, axis=0),
                    sample_weight=np.concatenate(w_all, axis=0),
                )

    top_k = max(1, min(25, int(args.get("top_k") or 5)))
    strict_species = bool(args.get("strict_species", True))
    strict_mhc_class = bool(args.get("strict_mhc_class", True))
    explore_slots = int(args.get("explore_novel_slots", 1))
    requested_ids = list(
        args.get("researcher_ids")
        or (ws.stale_researcher_ids if ws.stale_researcher_ids else sorted(ws.researchers)[:5])
    )
    stats = build_corpus_statistics(
        ws.targets,
        [r.history_target_ids for r in all_researchers],
        researchers=all_researchers,
        papers=ws.known_papers,
    )
    universe = sorted(t for t in ws.targets if t in ws.embeddings)

    scored_summary: dict[str, Any] = {}
    routing_summary: dict[str, Any] = {}
    for rid in requested_ids:
        rec = ws.researchers.get(rid)
        if rec is None:
            continue
        feedback_events = ws.feedback_by_researcher.get(rid, [])
        excluded_fb = {
            str(t) for ev in feedback_events for t in (ev.get("excluded_target_ids") or [])
        }
        preferred_fb_targets = [
            str(t)
            for ev in feedback_events
            for t in (ev.get("preferred_target_ids") or [])
            if str(t) in ws.embeddings
        ]
        vis_set = set(rec.history_target_ids) | excluded_fb
        cands = [t for t in universe if t not in vis_set]
        if not cands:
            continue

        augmented_history = tuple(dict.fromkeys([*rec.history_target_ids, *preferred_fb_targets]))
        prof_obj = (ws.profiles.get(rid) or {}).get("profile")
        ranked_rows, r_meta = rank_adaptive_hybrid(
            visible_history=augmented_history,
            candidate_ids=cands,
            targets=ws.targets,
            embeddings=ws.embeddings,
            stats=stats,
            fitted_models=ws.fitted_models,
            profile=prof_obj,
            feedback_events=feedback_events,
            researcher_id=rid,
            top_k=top_k,
            strict_species=strict_species,
            strict_mhc_class=strict_mhc_class,
            explore_novel_slots=explore_slots,
        )

        prev_delivered = set(ws.prior_brief_targets.get(rid, []))
        top_items: list[dict[str, Any]] = []
        for r_item in ranked_rows:
            cid = str(r_item["target_id"])
            tmeta = ws.targets[cid]
            alt_id = str(tmeta.get("target_id") or cid)
            partners = (
                ws.tcr_partners_by_target.get(cid) or ws.tcr_partners_by_target.get(alt_id) or []
            )
            top_items.append(
                {
                    "rank": r_item["rank"],
                    "target_id": cid,
                    "peptide_sequence": tmeta.get("peptide_sequence"),
                    "mhc_allele": tmeta.get("mhc_allele"),
                    "mhc_class": tmeta.get("mhc_class"),
                    "mhc_species": tmeta.get("mhc_species"),
                    "antigen": tmeta.get("antigen"),
                    "category": tmeta.get("category"),
                    "interest_score": r_item["interest_score"],
                    "hgb_score": r_item["hgb_score"],
                    "semantic_score": r_item["semantic_score"],
                    "embedding_similarity_score": r_item["embedding_similarity_score"],
                    "routing_tier": r_item["routing_tier"],
                    "cold_start_novel_target": r_item["cold_start_novel_target"],
                    "score_semantics": (
                        f"Adaptive {r_item['routing_tier']} hybrid ranking score "
                        "(species/MHC-gated HGB + longitudinal semantic profile + layer-30 KNN); not a binding probability"
                    ),
                    "novel_since_previous_brief": cid not in prev_delivered,
                    "evidence_paper_ids": list(tmeta.get("paper_ids") or []),
                    "predicted_tcr_partners": partners,
                    **(
                        {"score_histogram_50bins": tmeta["score_histogram_50bins"]}
                        if tmeta.get("score_histogram_50bins") is not None
                        else {}
                    ),
                    **(
                        {"score_p50": tmeta["score_p50"]}
                        if tmeta.get("score_p50") is not None
                        else {}
                    ),
                    **(
                        {"score_p95": tmeta["score_p95"]}
                        if tmeta.get("score_p95") is not None
                        else {}
                    ),
                }
            )
        ws.rankings_by_researcher[rid] = top_items
        ws.routing_meta_by_researcher[rid] = r_meta
        scored_summary[rid] = top_items
        routing_summary[rid] = r_meta

    return {
        "status": "ok",
        "scorer": "adaptive_species_gated_hybrid_hgb38_semantic_knn",
        "ranked_researcher_count": len(scored_summary),
        "top_k": top_k,
        "routing_metadata": routing_summary,
        "rankings": scored_summary,
    }


def handle_review_and_rerank(ws: RecommenderWorkspaceState, args: dict[str, Any]) -> dict[str, Any]:
    rid = str(args["researcher_id"]).strip()
    rec = ws.researchers.get(rid)
    if rec is None:
        return {"status": "error", "reason": f"Unknown researcher_id: {rid}"}
    current = list(ws.rankings_by_researcher.get(rid) or [])
    by_tid = {str(item["target_id"]): dict(item) for item in current}

    vis_hist = set(rec.history_target_ids)
    excluded_ids = {str(x) for x in (args.get("excluded_target_ids") or [])}
    selected_ids = [
        str(x) for x in (args.get("ordered_target_ids") or []) if str(x) not in excluded_ids
    ]
    rationales_in = args.get("target_rationales") or {}
    if isinstance(rationales_in, dict):
        ws.agent_rationales_by_researcher.setdefault(rid, {}).update(
            {str(k): str(v) for k, v in rationales_in.items() if str(v).strip()}
        )

    final_items: list[dict[str, Any]] = []
    seen: set[str] = set()
    for tid in selected_ids:
        if tid in vis_hist or tid not in ws.targets or tid in seen:
            continue
        seen.add(tid)
        if tid in by_tid:
            final_items.append(by_tid[tid])
        else:
            tmeta = ws.targets[tid]
            partners = ws.tcr_partners_by_target.get(tid) or []
            final_items.append(
                {
                    "rank": len(final_items) + 1,
                    "target_id": tid,
                    "peptide_sequence": tmeta.get("peptide_sequence"),
                    "mhc_allele": tmeta.get("mhc_allele"),
                    "mhc_class": tmeta.get("mhc_class"),
                    "mhc_species": tmeta.get("mhc_species"),
                    "antigen": tmeta.get("antigen"),
                    "category": tmeta.get("category"),
                    "interest_score": 0.75,
                    "routing_tier": "agent_curated",
                    "score_semantics": "Verified novel pMHC target recommendation",
                    "novel_since_previous_brief": tid
                    not in set(ws.prior_brief_targets.get(rid, [])),
                    "evidence_paper_ids": list(tmeta.get("paper_ids") or []),
                    "predicted_tcr_partners": partners,
                }
            )
    for item in current:
        tid = str(item["target_id"])
        if tid not in seen and tid not in excluded_ids and tid not in vis_hist:
            seen.add(tid)
            final_items.append(item)

    for idx_r, item in enumerate(final_items, start=1):
        item["rank"] = idx_r
        custom_rat = (ws.agent_rationales_by_researcher.get(rid) or {}).get(str(item["target_id"]))
        if custom_rat:
            item["agent_rationale"] = custom_rat

    ws.rankings_by_researcher[rid] = final_items
    ws.visual_suites_by_researcher.pop(rid, None)
    return {
        "status": "ok",
        "researcher_id": rid,
        "final_candidate_count": len(final_items),
        "rankings": final_items,
    }
