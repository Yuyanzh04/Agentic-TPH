"""Visual network rendering, report bundle synthesis, email dispatch, and delivery handlers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from pipeline.workspace.store import atomic_write_json

from .mailer import MailTransportConfig, RecommenderMailer
from .reporting import render_researcher_bundle, synthesize_narrative
from .scoring import verify_evidence_briefs
from .state import RecommenderWorkspaceState, _safe_dir_slug
from .visuals import render_researcher_visual_suite


def handle_render_visual_figures(
    ws: RecommenderWorkspaceState, args: dict[str, Any]
) -> dict[str, Any]:
    if not ws.rankings_by_researcher:
        return {
            "status": "precondition_failed",
            "reason": "Call score_history_and_representations before rendering research-context figures.",
        }
    requested = list(args.get("researcher_ids") or sorted(ws.rankings_by_researcher))
    render_mode = str(args.get("render_mode") or "vector").strip().lower()
    max_per_panel = max(1, int(args.get("max_targets_per_panel") or 5))
    include_arch = bool(args.get("include_model_architecture", True))
    include_dist = bool(args.get("include_score_distributions", True))

    summaries: dict[str, Any] = {}
    for rid in requested:
        if rid not in ws.rankings_by_researcher:
            continue
        rec = ws.researchers[rid]
        candidates = ws.rankings_by_researcher[rid]
        suite = render_researcher_visual_suite(
            researcher=rec,
            candidates=candidates,
            targets=ws.targets,
            known_papers=ws.known_papers,
            embeddings=ws.embeddings,
            figures_dir=ws.run_root / "reports" / _safe_dir_slug(rid) / "figures",
            render_mode=render_mode,
            max_targets_per_panel=max_per_panel,
            include_model_architecture=include_arch,
            include_score_distributions=include_dist,
        )
        ws.visual_suites_by_researcher[rid] = suite
        summaries[rid] = {
            "status": suite["status"],
            "figures_dir": suite["figures_dir"],
            "panel_count": len(suite["panels"]),
            "panel_png_paths": [p["png_path"] for p in suite["panels"]],
            "panel_svg_paths": [p["svg_path"] for p in suite["panels"]],
            "audit_summary": suite["audit_summary"],
        }
    return {
        "status": "ok"
        if all(v["status"] == "PASS" for v in summaries.values())
        else "audit_failed",
        "rendered_researcher_count": len(summaries),
        "visual_suites": summaries,
    }


def handle_synthesize_reports(
    ws: RecommenderWorkspaceState, args: dict[str, Any]
) -> dict[str, Any]:
    if not ws.embeddings or (
        ws.embedding_source == "sequence_kmer_projection" and not ws.allow_kmer_fallback
    ):
        return {
            "status": "missing_representations",
            "reason": "Verified neural pMHC representations are required before building recommendation reports.",
        }
    if not ws.rankings_by_researcher:
        return {
            "status": "precondition_failed",
            "reason": "Call score_history_and_representations before building evidence-linked reports.",
        }
    requested = list(args.get("researcher_ids") or sorted(ws.rankings_by_researcher))
    use_llm_narrative = bool(args.get("use_llm_narrative", True))
    render_mode = str(args.get("render_mode") or "vector").strip().lower()
    max_per_panel = max(1, int(args.get("max_targets_per_panel") or 5))
    built_briefs: list[dict[str, Any]] = []
    ws.rendered_bundles.clear()

    for rid in requested:
        if rid not in ws.rankings_by_researcher:
            continue
        rec = ws.researchers[rid]
        prof = ws.profiles.get(rid, {}).get("profile") or {
            "text_summary": "Profile derived directly from visible publication-linked pMHC history.",
            "confidence": "medium",
        }
        candidates = ws.rankings_by_researcher[rid]
        update_reason = (
            "feedback_and_corpus_update"
            if rid in ws.feedback_by_researcher
            else ("incremental_corpus_update" if rid in ws.prior_profiles else "initial_synthesis")
        )
        brief = {
            "researcher_id": rid,
            "display_name": rec.display_name,
            "recipient_email": ws.researcher_emails.get(rid),
            "continual_update_reason": update_reason,
            "visible_history_target_ids": list(rec.history_target_ids),
            "visible_history_paper_ids": list(rec.paper_ids),
            "longitudinal_profile": prof,
            "recommended_candidates": candidates,
            "delivery_state": "staged",
        }
        visible_hist_objs = [
            {
                "target_id": tid,
                "peptide_sequence": ws.targets[tid].get("peptide_sequence"),
                "mhc_allele": ws.targets[tid].get("mhc_allele"),
            }
            for tid in dict.fromkeys(rec.history_target_ids)
            if tid in ws.targets
        ]
        narrative = synthesize_narrative(
            ws.profile_client,
            display_name=rec.display_name,
            profile=prof,
            visible_history=visible_hist_objs,
            candidates=candidates,
            use_llm=use_llm_narrative,
        )
        custom_rats = ws.agent_rationales_by_researcher.get(rid) or {}
        if custom_rats and isinstance(narrative.get("candidate_rationales"), dict):
            narrative["candidate_rationales"].update(custom_rats)

        out_dir = ws.run_root / "reports" / _safe_dir_slug(rid)
        cached_suite = ws.visual_suites_by_researcher.get(rid)
        if cached_suite is None and candidates:
            cached_suite = render_researcher_visual_suite(
                researcher=rec,
                candidates=candidates,
                targets=ws.targets,
                known_papers=ws.known_papers,
                embeddings=ws.embeddings,
                figures_dir=out_dir / "figures",
                render_mode=render_mode,
                max_targets_per_panel=max_per_panel,
            )
            ws.visual_suites_by_researcher[rid] = cached_suite

        bundle = render_researcher_bundle(
            brief=brief,
            narrative=narrative,
            known_papers=ws.known_papers,
            output_dir=out_dir,
            visual_suite=cached_suite,
            researcher_record=rec,
            targets=ws.targets,
            embeddings=ws.embeddings,
            render_mode=render_mode,
            max_targets_per_panel=max_per_panel,
            candidate_pool_size=len(ws.targets) if ws.targets else None,
        )
        brief["report_artifacts"] = bundle
        ws.rendered_bundles[rid] = bundle
        built_briefs.append(brief)

    ws.briefs = built_briefs
    audit = verify_evidence_briefs(
        briefs=built_briefs,
        researcher_histories={
            r_id: set(r.history_target_ids) for r_id, r in ws.researchers.items()
        },
        known_paper_ids=set(ws.known_papers),
        known_target_ids=set(ws.targets),
    )
    ws.verification_report = audit
    atomic_write_json(
        ws.run_root / "reports" / "evidence_briefs.json",
        {"briefs": built_briefs, "verification": audit},
    )
    return {
        "status": "ok" if audit["status"] == "PASS" else "verification_failed",
        "brief_count": len(built_briefs),
        "rendered_reports": ws.rendered_bundles,
        "verification": audit,
    }


def handle_dispatch_emails(ws: RecommenderWorkspaceState, args: dict[str, Any]) -> dict[str, Any]:
    """Preview, stage, or send verified personalized reports & emails with idempotency."""
    if ws.verification_report is None or ws.verification_report.get("status") != "PASS":
        return {
            "status": "precondition_failed",
            "reason": "Synthesize and verify evidence-linked reports before dispatching.",
        }
    mode = str(args.get("mode") or "stage").strip().lower()
    requested_ids = set(args.get("researcher_ids") or [b["researcher_id"] for b in ws.briefs])
    recipient_overrides = (
        dict(args["recipient_overrides"])
        if isinstance(args.get("recipient_overrides"), dict)
        else {}
    )
    mailer = RecommenderMailer(
        MailTransportConfig.from_env(ws.env_file),
        allow_send=ws.allow_email_send,
        shared_repo=ws.shared_repo,
    )
    receipts: list[dict[str, Any]] = []
    for brief in ws.briefs:
        rid = str(brief["researcher_id"])
        if rid not in requested_ids:
            continue
        bundle = ws.rendered_bundles.get(rid) or brief.get("report_artifacts") or {}
        draft_path = bundle.get("email_draft_path")
        if not draft_path:
            continue
        tids = [str(c["target_id"]) for c in (brief.get("recommended_candidates") or [])]
        receipt = mailer.dispatch_brief(
            email_draft_path=Path(str(draft_path)),
            target_ids=tids,
            mode=mode,
            recipient_override=recipient_overrides.get(rid),
        )
        brief["delivery_state"] = receipt["status"]
        receipts.append(receipt)
    ws.dispatch_receipts = receipts
    atomic_write_json(ws.run_root / "delivery" / "dispatch_receipts.json", {"receipts": receipts})
    return {
        "status": "ok",
        "mode": mode,
        "allow_email_send": ws.allow_email_send,
        "dispatched_count": len(receipts),
        "receipts": receipts,
    }


def handle_submit(ws: RecommenderWorkspaceState, args: dict[str, Any]) -> dict[str, Any]:
    if not ws.inspected:
        return {
            "status": "gate_pending",
            "reason": "Call inspect_histories_and_representations before submitting.",
            "next_actions": ["inspect_histories_and_representations"],
        }
    if not ws.rankings_by_researcher:
        return {
            "status": "gate_pending",
            "reason": "Call score_history_and_representations before submitting.",
            "next_actions": ["score_history_and_representations"],
        }
    if ws.verification_report is None or ws.verification_report.get("status") != "PASS":
        return {
            "status": "gate_pending",
            "reason": "Evidence-linked briefs must be generated and pass source-provenance verification before submission.",
            "next_actions": ["synthesize_evidence_linked_reports"],
        }

    curated_evidence_items: list[dict[str, Any]] = []
    prioritized_tcr_pmhc_items: list[dict[str, Any]] = []
    for brief in ws.briefs:
        rid = brief["researcher_id"]
        for cand in brief["recommended_candidates"]:
            curated_evidence_items.append(
                {
                    "researcher_id": rid,
                    "target_id": cand["target_id"],
                    "peptide_sequence": cand["peptide_sequence"],
                    "mhc_allele": cand["mhc_allele"],
                    "evidence_paper_ids": cand["evidence_paper_ids"],
                }
            )
            prioritized_tcr_pmhc_items.append(
                {
                    "researcher_id": rid,
                    "target_id": cand["target_id"],
                    "interest_score": cand["interest_score"],
                    "predicted_tcr_partners": cand["predicted_tcr_partners"],
                }
            )

    merged_profiles = {**ws.prior_profiles, **ws.profiles}
    if ws.shared_repo is not None:
        ws.shared_repo.publish_slot(
            slot="researcher_summaries",
            producer="recommender",
            payload={"profiles": merged_profiles},
            summary={"profile_count": len(merged_profiles)},
        )
        ws.shared_repo.publish_slot(
            slot="recommendation_reports",
            producer="recommender",
            payload={
                "briefs": ws.briefs,
                "rendered_reports": ws.rendered_bundles,
                "dispatch_receipts": ws.dispatch_receipts,
                "verification": ws.verification_report,
                "temporal_holdout": ws.holdout_report,
                "wet_lab_priority_candidates": prioritized_tcr_pmhc_items,
            },
            summary={
                "brief_count": len(ws.briefs),
                "dispatched_count": len(ws.dispatch_receipts),
                "verification_status": ws.verification_report["status"],
            },
        )

    delivery_state = (
        "dispatched" if any(r.get("status") == "sent" for r in ws.dispatch_receipts) else "staged"
    )
    delivery_path = ws.run_root / "delivery" / "recommender_delivery.json"
    delivery_payload = {
        "schema_version": "agentic_tph.recommender_delivery.2",
        "summary": str(args["summary"]),
        "delivery_state": delivery_state,
        "dispatch_receipts": ws.dispatch_receipts,
        "verification": ws.verification_report,
        "temporal_holdout": ws.holdout_report,
        "recommendation_outputs": {
            "curated_literature_evidence": curated_evidence_items,
            "model_prioritized_tcr_pmhc_candidates": prioritized_tcr_pmhc_items,
        },
    }
    atomic_write_json(delivery_path, delivery_payload)
    return {
        "status": "submitted",
        "delivery_state": delivery_state,
        "delivery_path": str(delivery_path),
        "brief_count": len(ws.briefs),
        "dispatched_count": len(ws.dispatch_receipts),
        "verification_status": ws.verification_report["status"],
    }
