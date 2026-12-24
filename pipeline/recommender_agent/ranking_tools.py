"""Profile synthesis, three-seed 38-feature HGB ranker fitting, and candidate ranking handlers."""

from __future__ import annotations

import json
from typing import Any

from .prompts import PROFILE_SYSTEM_PROMPT
from .state import RecommenderWorkspaceState, refresh_if_shared_repo_updated
from .scoring import (
    build_corpus_statistics,
    fit_online_hgb_ranker,
    rank_candidates,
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
                "before running candidate ranking."
            ),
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
        ws.fitted_models = fit_online_hgb_ranker(
            researchers=all_researchers,
            targets=ws.targets,
            embeddings=ws.embeddings,
            papers=ws.known_papers,
        )

    top_k = max(1, min(25, int(args.get("top_k") or 10)))
    strict_species = bool(args.get("strict_species", True))
    strict_mhc_class = bool(args.get("strict_mhc_class", True))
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
        ranked_rows, r_meta = rank_candidates(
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
                    "embedding_similarity_score": r_item["embedding_similarity_score"],
                    "routing_tier": r_item["routing_tier"],
                    "cold_start_novel_target": r_item["cold_start_novel_target"],
                    "score_semantics": (
                        "Three-seed 38-feature HGB candidate target score (not a TCR-pMHC binding probability)"
                        if r_item["routing_tier"] == "hgb_ranked"
                        else "Corpus study-popularity prior fallback (empty history or unfitted model; not a binding probability)"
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
        "scorer": "hgb38_three_seed",
        "scoring_mode": "hgb",
        "ranked_researcher_count": len(scored_summary),
        "top_k": top_k,
        "routing_metadata": routing_summary,
        "rankings": scored_summary,
    }
