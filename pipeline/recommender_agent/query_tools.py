"""Interactive researcher lookup, target search, and unseen-peptide query handlers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from pipeline.workspace.store import atomic_write_json

from .scoring import (
    ResearcherRecord,
    infer_researcher_biological_scope,
)
from .state import (
    RecommenderWorkspaceState,
    _levenshtein_distance,
    _safe_dir_slug,
    handle_inspect,
    refresh_if_shared_repo_updated,
)


def handle_inspect_researcher_evidence(
    ws: RecommenderWorkspaceState, args: dict[str, Any]
) -> dict[str, Any]:
    """Fine-grained reading & reasoning tool over researcher trajectories and target evidence."""
    refresh_if_shared_repo_updated(ws)
    if not ws.inspected:
        return {
            "status": "precondition_failed",
            "reason": "Call inspect_histories_and_representations first.",
        }
    rid = str(args.get("researcher_id") or "").strip()
    target_ids = [str(t) for t in (args.get("target_ids") or []) if str(t) in ws.targets]
    neighbor_k = max(1, min(15, int(args.get("nearest_k") or 5)))

    payload: dict[str, Any] = {"status": "ok"}
    if rid:
        rec = ws.researchers.get(rid)
        if rec is None:
            return {"status": "not_found", "researcher_id": rid}
        hist_targets = [
            {
                "target_id": tid,
                "peptide_sequence": ws.targets[tid].get("peptide_sequence"),
                "mhc_allele": ws.targets[tid].get("mhc_allele"),
                "mhc_class": ws.targets[tid].get("mhc_class"),
                "mhc_species": ws.targets[tid].get("mhc_species"),
                "paper_ids": ws.targets[tid].get("paper_ids"),
            }
            for tid in dict.fromkeys(rec.history_target_ids)
            if tid in ws.targets
        ]
        papers_info = [
            ws.known_papers.get(pid, {"paper_id": pid}) for pid in dict.fromkeys(rec.paper_ids)
        ]
        # Compute top cosine neighbors in Trainer pMHC embedding space
        hist_vecs = [ws.embeddings[t] for t in rec.history_target_ids if t in ws.embeddings]
        cosine_neighbors: list[dict[str, Any]] = []
        if hist_vecs:
            centroid = np.mean(np.stack(hist_vecs, axis=0), axis=0)
            norm = float(np.linalg.norm(centroid))
            if norm > 0:
                centroid = centroid / norm
            vis = set(rec.history_target_ids)
            sims = [
                (float(np.dot(centroid, vec)), tid)
                for tid, vec in ws.embeddings.items()
                if tid not in vis and tid in ws.targets
            ]
            sims.sort(key=lambda x: (-x[0], x[1]))
            for sim_val, ntid in sims[:neighbor_k]:
                tmeta = ws.targets[ntid]
                cosine_neighbors.append(
                    {
                        "target_id": ntid,
                        "peptide_sequence": tmeta.get("peptide_sequence"),
                        "mhc_allele": tmeta.get("mhc_allele"),
                        "mhc_class": tmeta.get("mhc_class"),
                        "mhc_species": tmeta.get("mhc_species"),
                        "representation_cosine": round(sim_val, 4),
                        "evidence_paper_ids": tmeta.get("paper_ids"),
                    }
                )
        payload["researcher"] = {
            "researcher_id": rid,
            "display_name": rec.display_name,
            "has_recipient_email": rid in ws.researcher_emails,
            "visible_targets": hist_targets,
            "papers": papers_info,
            "prior_profile": ws.profiles.get(rid),
            "prior_recommended_targets": ws.prior_brief_targets.get(rid, []),
            "feedback_events": ws.feedback_by_researcher.get(rid, []),
            "representation_nearest_unseen_targets": cosine_neighbors,
        }

    if target_ids:
        payload["targets"] = [
            {
                **ws.targets[tid],
                "papers": [
                    ws.known_papers.get(pid, {"paper_id": pid})
                    for pid in (ws.targets[tid].get("paper_ids") or [])
                ],
                "predicted_tcr_partners": ws.tcr_partners_by_target.get(tid, []),
            }
            for tid in target_ids
        ]
    return payload


def handle_record_feedback(ws: RecommenderWorkspaceState, args: dict[str, Any]) -> dict[str, Any]:
    rid = str(args["researcher_id"]).strip()
    event = {
        "researcher_id": rid,
        "preferred_target_ids": [str(x) for x in (args.get("preferred_target_ids") or [])],
        "excluded_target_ids": [str(x) for x in (args.get("excluded_target_ids") or [])],
        "preferred_mhc_alleles": [str(x) for x in (args.get("preferred_mhc_alleles") or [])],
        "preferred_species": [str(x) for x in (args.get("preferred_species") or [])],
        "preferred_mhc_classes": [str(x) for x in (args.get("preferred_mhc_classes") or [])],
        "allow_cross_species": bool(args.get("allow_cross_species", False)),
        "allow_cross_mhc_class": bool(args.get("allow_cross_mhc_class", False)),
        "notes": str(args.get("notes") or "").strip(),
    }
    ws.feedback_by_researcher.setdefault(rid, []).append(event)
    if rid not in ws.stale_researcher_ids:
        ws.stale_researcher_ids.append(rid)
    saved = ws.shared_repo.append_feedback_event(event) if ws.shared_repo is not None else event

    return {
        "status": "ok",
        "recorded_feedback": saved,
    }


def handle_query_target_investigators(
    ws: RecommenderWorkspaceState, args: dict[str, Any]
) -> dict[str, Any]:
    if not ws.inspected:
        handle_inspect(ws, {})
    q_pep = str(args.get("peptide") or "").strip().upper()
    q_tid = str(args.get("target_id") or "").strip()
    q_mhc = str(args.get("mhc_allele") or "").strip().upper()
    q_antigen = str(args.get("antigen_or_keyword") or "").strip().lower()
    q_species = str(args.get("species") or "").strip().lower()
    q_class = str(args.get("mhc_class") or "").strip().upper()
    max_results = max(1, min(50, int(args.get("max_targets") or 15)))

    matched_tids: list[str] = []
    for tid, tmeta in sorted(ws.targets.items()):
        pep = str(tmeta.get("peptide_sequence") or "").upper()
        mhc = str(tmeta.get("mhc_allele") or "").upper()
        sp = str(tmeta.get("mhc_species") or "").lower()
        cl = str(tmeta.get("mhc_class") or "").upper()
        blob = f"{tid.lower()} {pep.lower()} {mhc.lower()} {str(tmeta.get('antigen') or '').lower()} {str(tmeta.get('category') or '').lower()}"
        if q_tid and q_tid.lower() not in tid.lower():
            continue
        if q_pep and q_pep not in pep:
            continue
        if q_mhc and q_mhc not in mhc:
            continue
        if q_species and q_species not in sp:
            continue
        if q_class and q_class != cl:
            continue
        if q_antigen and q_antigen not in blob:
            continue
        matched_tids.append(tid)

    # Build reverse index: target_id -> researchers who studied it
    target_to_authors: dict[str, list[dict[str, Any]]] = {}
    for rid, rec in ws.researchers.items():
        hset = set(rec.history_target_ids)
        for tid in matched_tids:
            if tid in hset:
                rel_papers = [
                    {
                        "paper_id": pid,
                        "title": (ws.known_papers.get(pid) or {}).get("title") or "",
                        "published_at": (ws.known_papers.get(pid) or {}).get("published_at") or "",
                    }
                    for pid, ptids in rec.chronological_papers
                    if tid in ptids
                ]
                if not rel_papers:
                    shared_pids = set(rec.paper_ids) & set(
                        (ws.targets.get(tid) or {}).get("paper_ids") or []
                    )
                    rel_papers = [
                        {
                            "paper_id": pid,
                            "title": (ws.known_papers.get(pid) or {}).get("title") or "",
                            "published_at": (ws.known_papers.get(pid) or {}).get("published_at")
                            or "",
                        }
                        for pid in sorted(shared_pids)
                    ]
                target_to_authors.setdefault(tid, []).append(
                    {
                        "researcher_id": rid,
                        "display_name": rec.display_name,
                        "total_curated_targets": len(rec.history_target_ids),
                        "supporting_papers": rel_papers,
                    }
                )

    results: list[dict[str, Any]] = []
    for tid in matched_tids[:max_results]:
        tmeta = ws.targets[tid]
        neighbors: list[dict[str, Any]] = []
        if tid in ws.embeddings and len(ws.embeddings) > 1:
            v0 = ws.embeddings[tid]
            sims = [
                (other_id, float(np.dot(v0, other_vec)))
                for other_id, other_vec in ws.embeddings.items()
                if other_id != tid
            ]
            sims.sort(key=lambda pair: -pair[1])
            neighbors = [
                {
                    "target_id": oid,
                    "peptide_sequence": (ws.targets.get(oid) or {}).get("peptide_sequence"),
                    "mhc_allele": (ws.targets.get(oid) or {}).get("mhc_allele"),
                    "cosine_similarity": round(sc, 4),
                }
                for oid, sc in sims[:3]
            ]
        inv_list = sorted(
            target_to_authors.get(tid, []),
            key=lambda x: (
                -len(x["supporting_papers"]),
                -x["total_curated_targets"],
                x["researcher_id"],
            ),
        )
        results.append(
            {
                "target_id": tid,
                "peptide_sequence": tmeta.get("peptide_sequence"),
                "mhc_allele": tmeta.get("mhc_allele"),
                "mhc_class": tmeta.get("mhc_class"),
                "mhc_species": tmeta.get("mhc_species"),
                "antigen": tmeta.get("antigen"),
                "category": tmeta.get("category"),
                "evidence_paper_ids": list(tmeta.get("paper_ids") or []),
                "investigator_count": len(inv_list),
                "investigators": inv_list,
                "nearest_representation_targets": neighbors,
            }
        )

    return {
        "status": "ok",
        "matched_target_count": len(matched_tids),
        "returned_target_count": len(results),
        "targets": results,
    }


def handle_search_researchers(
    ws: RecommenderWorkspaceState, args: dict[str, Any]
) -> dict[str, Any]:
    if not ws.inspected:
        handle_inspect(ws, {})
    q_species = str(args.get("species") or "").strip().lower()
    q_class = str(args.get("mhc_class") or "").strip().upper()
    q_allele = str(args.get("mhc_allele") or "").strip().upper()
    q_kw = str(args.get("keyword") or "").strip().lower()
    q_tier = str(args.get("routing_tier") or "").strip().lower()
    limit = max(1, min(50, int(args.get("max_results") or 20)))

    matches: list[dict[str, Any]] = []
    for rid, rec in sorted(ws.researchers.items()):
        prof = (ws.profiles.get(rid) or {}).get("profile") or {}
        scope = infer_researcher_biological_scope(
            visible_history_ids=rec.history_target_ids,
            targets=ws.targets,
            profile=prof,
            feedback_events=ws.feedback_by_researcher.get(rid, []),
        )
        n_hist = len(set(rec.history_target_ids))
        tier = "cold_start" if n_hist == 0 else ("sparse_history" if n_hist < 3 else "rich_history")
        if q_tier and tier != q_tier:
            continue
        if q_species and q_species not in set(scope["allowed_species"]):
            continue
        if q_class and q_class not in set(scope["allowed_mhc_classes"]):
            continue
        if q_allele:
            hist_alleles = {
                str((ws.targets.get(t) or {}).get("mhc_allele") or "").upper()
                for t in rec.history_target_ids
            }
            if not any(q_allele in a for a in hist_alleles):
                continue
        if q_kw:
            hist_blob = " ".join(
                f"{t} {(ws.targets.get(t) or {}).get('antigen', '')} {(ws.targets.get(t) or {}).get('category', '')}"
                for t in rec.history_target_ids
            ).lower()
            prof_blob = json.dumps(prof, ensure_ascii=False).lower()
            if (
                q_kw not in rec.display_name.lower()
                and q_kw not in hist_blob
                and q_kw not in prof_blob
            ):
                continue
        matches.append(
            {
                "researcher_id": rid,
                "display_name": rec.display_name,
                "routing_tier": tier,
                "history_target_count": n_hist,
                "paper_count": len(rec.paper_ids),
                "allowed_species": scope["allowed_species"],
                "allowed_mhc_classes": scope["allowed_mhc_classes"],
                "sample_targets": list(rec.history_target_ids[:5]),
                "profile_summary": prof.get("text_summary"),
            }
        )
        if len(matches) >= limit:
            break

    return {
        "status": "ok",
        "matched_researcher_count": len(matches),
        "researchers": matches,
    }


def handle_onboard_cold_start(
    ws: RecommenderWorkspaceState, args: dict[str, Any]
) -> dict[str, Any]:
    if not ws.inspected:
        handle_inspect(ws, {})
    rid = str(args["researcher_id"]).strip()
    name = str(args.get("display_name") or rid).strip()
    species_list = [
        str(s).strip().lower() for s in (args.get("species_scope") or []) if str(s).strip()
    ]
    class_list = [
        str(c).strip().upper() for c in (args.get("mhc_class_scope") or []) if str(c).strip()
    ]
    mhc_prefs = [str(m).strip() for m in (args.get("mhc_preferences") or []) if str(m).strip()]
    antigen_prefs = [
        str(a).strip() for a in (args.get("antigen_preferences") or []) if str(a).strip()
    ]
    focus = [str(f).strip() for f in (args.get("research_focus") or []) if str(f).strip()]
    avoid = [str(x).strip() for x in (args.get("avoid_or_downweight") or []) if str(x).strip()]
    email = str(args.get("email") or "").strip()
    if email:
        ws.researcher_emails[rid] = email

    if rid not in ws.researchers:
        ws.researchers[rid] = ResearcherRecord(
            researcher_id=rid,
            display_name=name,
            history_target_ids=(),
            paper_ids=(),
            chronological_papers=(),
        )
    profile_obj = {
        "text_summary": str(
            args.get("research_summary")
            or f"Cold-start investigator focusing on {', '.join(focus or antigen_prefs or ['pMHC immunology'])}."
        ),
        "research_focus": focus,
        "mhc_preferences": mhc_prefs,
        "antigen_preferences": antigen_prefs,
        "candidate_pmhc_ranking_hints": [*antigen_prefs, *focus],
        "candidate_phla_ranking_hints": mhc_prefs,
        "avoid_or_downweight": avoid,
        "species_scope": species_list,
        "mhc_class_scope": class_list,
        "confidence": "low",
    }
    ws.profiles[rid] = {
        "researcher_id": rid,
        "display_name": name,
        "visible_target_count": 0,
        "visible_history_target_ids": [],
        "revision": 1,
        "profile": profile_obj,
    }
    if species_list or class_list or mhc_prefs:
        ws.feedback_by_researcher.setdefault(rid, []).append(
            {
                "researcher_id": rid,
                "preferred_species": species_list,
                "preferred_mhc_classes": class_list,
                "preferred_mhc_alleles": mhc_prefs,
                "notes": "Cold-start onboarding scope",
            }
        )
    if rid not in ws.stale_researcher_ids:
        ws.stale_researcher_ids.append(rid)
    return {
        "status": "ok",
        "researcher_id": rid,
        "routing_tier": "cold_start",
        "profile": profile_obj,
    }


def handle_predict_de_novo(ws: RecommenderWorkspaceState, args: dict[str, Any]) -> dict[str, Any]:
    from core_engine.adapters.mhc_taxonomy import classify_mhc_allele
    from core_engine.trainer.data.balanced_pairing import infer_mhc_domain
    from core_engine.trainer.mhc_pseudosequence import (
        PSEUDOSEQUENCE_LENGTH,
        default_table,
        resolve_allele_pseudosequence,
    )
    from core_engine.trainer.native.representations import (
        extract_pmhc_embeddings,
        rank_domain_tcr_clonotypes,
    )

    if not ws.inspected and (ws.shared_repo is not None or ws.candidate_targets_path is not None):
        handle_inspect(ws, {})
    else:
        refresh_if_shared_repo_updated(ws)

    pep = str(args.get("peptide") or "").strip().upper()
    allele = str(args.get("mhc_allele") or "").strip()
    if not pep or not allele:
        return {"status": "error", "reason": "Both peptide and mhc_allele are required."}

    pseudo = str(args.get("pseudo_sequence") or "").strip().upper()
    if len(pseudo) != PSEUDOSEQUENCE_LENGTH:
        res = resolve_allele_pseudosequence(allele, default_table())
        if res is not None:
            pseudo = res.sequence
    tax = classify_mhc_allele(allele)
    sp_val = str(tax.species or "unknown").lower()
    cls_val = str(tax.mhc_class or "unknown").upper()
    dom = infer_mhc_domain(allele, cls_val, sp_val)
    tid = f"{pep}__{allele}"
    ws.de_novo_target_ids.add(tid)

    max_nb = max(1, min(20, int(args.get("max_neighbors") or 5)))
    top_k_tcrs = max(1, min(10, int(args.get("top_k_tcrs") or 3)))

    # Build reverse map target_id -> investigators
    t_to_invs: dict[str, list[dict[str, Any]]] = {}
    for rid, rec in ws.researchers.items():
        for htid in set(rec.history_target_ids):
            t_to_invs.setdefault(htid, []).append(
                {
                    "researcher_id": rid,
                    "display_name": rec.display_name,
                    "paper_ids": list(rec.paper_ids[:5]),
                }
            )

    # Compute exact Levenshtein edit distance against the loaded workspace pMHC catalog
    dist_rows: list[tuple[int, int, str]] = []
    min_d_global: int | None = None
    min_d_domain: int | None = None
    same_domain_ref_count = 0
    global_ref_count = 0
    for other_tid, tmeta in ws.targets.items():
        other_pep = str(tmeta.get("peptide_sequence") or "").strip().upper()
        if not other_pep:
            continue
        global_ref_count += 1
        d = _levenshtein_distance(pep, other_pep)
        other_dom = infer_mhc_domain(
            str(tmeta.get("mhc_allele") or ""),
            str(tmeta.get("mhc_class") or ""),
            str(tmeta.get("mhc_species") or ""),
        )
        same_dom_rank = 0 if other_dom == dom else 1
        if min_d_global is None or d < min_d_global:
            min_d_global = d
        if other_dom == dom:
            same_domain_ref_count += 1
            if min_d_domain is None or d < min_d_domain:
                min_d_domain = d
        dist_rows.append((same_dom_rank, d, other_tid))

    dist_rows.sort(key=lambda x: (x[1], x[0], x[2]))
    eff_min_d = min_d_domain if min_d_domain is not None else min_d_global
    if eff_min_d is None:
        regime = "no_reference_epitopes_loaded (d=NA)"
    elif eff_min_d == 0:
        regime = "exact_catalog_match (d=0)"
    elif eff_min_d == 1:
        regime = "single_substitution_neighbor (d=1)"
    elif eff_min_d == 2:
        regime = "double_substitution_neighbor (d=2)"
    else:
        regime = f"distant_epitope (d={eff_min_d}>=3)"

    edit_neighbors: list[dict[str, Any]] = []
    for _sdom, d_val, ntid in dist_rows[:max_nb]:
        nm = ws.targets[ntid]
        edit_neighbors.append(
            {
                "target_id": ntid,
                "peptide_sequence": nm.get("peptide_sequence"),
                "mhc_allele": nm.get("mhc_allele"),
                "mhc_species": nm.get("mhc_species"),
                "mhc_class": nm.get("mhc_class"),
                "edit_distance": d_val,
                "evidence_paper_ids": list(nm.get("paper_ids") or []),
                "investigators": t_to_invs.get(ntid, [])[:5],
            }
        )

    # Resolve checkpoint + asset_root + TCR repertoire pool for live neural prediction
    asset_root = (
        Path(str(args["asset_root"])).expanduser().resolve()
        if args.get("asset_root")
        else ws.asset_root
    )
    ckpt = (
        Path(str(args["checkpoint"])).expanduser().resolve()
        if args.get("checkpoint")
        else ws.checkpoint_path
    )
    if ckpt is None and ws.shared_repo is not None:
        ckpt_slot = ws.shared_repo.read_slot("predictor_checkpoints")
        ckpt_uris = ((ckpt_slot.get("payload") or {}).get("data") or {}).get(
            "checkpoint_uris"
        ) or []
        for uri in ckpt_uris:
            cand_ckpt = Path(str(uri)).expanduser().resolve()
            if cand_ckpt.is_file():
                ckpt = cand_ckpt
                break

    tcr_pool_p = (
        Path(str(args["tcr_pool_path"])).expanduser().resolve()
        if args.get("tcr_pool_path")
        else (
            (ws.shared_repo.store_dir / "curated_binding_pairs.jsonl")
            if ws.shared_repo is not None
            and (ws.shared_repo.store_dir / "curated_binding_pairs.jsonl").is_file()
            else None
        )
    )

    predicted_tcrs: list[dict[str, Any]] = []
    embedding_neighbors: list[dict[str, Any]] = []
    predictor_mode = "sequence_edit_distance_only"
    device = str(args.get("device") or "cpu")

    if (
        len(pseudo) == PSEUDOSEQUENCE_LENGTH
        and asset_root is not None
        and asset_root.exists()
        and ckpt is not None
        and ckpt.is_file()
    ):
        de_novo_dir = ws.run_root / "de_novo" / _safe_dir_slug(tid)
        de_novo_dir.mkdir(parents=True, exist_ok=True)
        target_input = [
            {
                "target_id": tid,
                "peptide_sequence": pep,
                "mhc_allele": allele,
                "pseudo_sequence": pseudo,
            }
        ]

        # 1) Extract live layer-30 CLS representation and find cosine neighbors
        npz_out = de_novo_dir / "query_layer30.npz"
        extract_pmhc_embeddings(
            target_input,
            asset_root=asset_root,
            output_npz=npz_out,
            checkpoint=ckpt,
            device=device,
        )
        q_npz = np.load(npz_out, allow_pickle=False)
        q_arr = (
            q_npz["finetuned_layer_30"]
            if "finetuned_layer_30" in q_npz.files
            else q_npz["layer_30"]
        )
        q_vec = q_arr[0].astype(np.float32)
        q_norm = float(np.linalg.norm(q_vec))
        if q_norm > 0:
            q_vec = q_vec / q_norm
        sims: list[tuple[float, str]] = []
        for otid, ovec in ws.embeddings.items():
            if ovec.shape == q_vec.shape and otid in ws.targets:
                sims.append((float(np.dot(q_vec, ovec)), otid))
        sims.sort(key=lambda x: (-x[0], x[1]))
        for sc, otid in sims[:max_nb]:
            om = ws.targets[otid]
            embedding_neighbors.append(
                {
                    "target_id": otid,
                    "peptide_sequence": om.get("peptide_sequence"),
                    "mhc_allele": om.get("mhc_allele"),
                    "cosine_similarity": round(sc, 4),
                    "evidence_paper_ids": list(om.get("paper_ids") or []),
                    "investigators": t_to_invs.get(otid, [])[:5],
                }
            )

        # 2) Rank natural paired TCR clonotypes in matching MHC domain
        if tcr_pool_p is not None and tcr_pool_p.is_file():
            rank_out = de_novo_dir / "predicted_tcrs.jsonl"
            rank_domain_tcr_clonotypes(
                target_input,
                tcr_pool_p,
                asset_root=asset_root,
                checkpoint=ckpt,
                output_jsonl=rank_out,
                top_k=top_k_tcrs,
                device=device,
            )
            if rank_out.is_file() and rank_out.read_text(encoding="utf-8").strip():
                first_row = json.loads(rank_out.read_text(encoding="utf-8").splitlines()[0])
                predicted_tcrs = list(first_row.get("top_rows") or [])
            predictor_mode = f"live_neural_predictor ({ckpt.name})"
        else:
            predictor_mode = f"live_layer30_embedding_only ({ckpt.name}; no tcr_pool_path)"

    return {
        "status": "ok",
        "target_id": tid,
        "in_curated_catalog": tid in ws.targets,
        "peptide_sequence": pep,
        "mhc_allele": allele,
        "mhc_species": sp_val,
        "mhc_class": cls_val,
        "mhc_domain": dom,
        "pseudo_sequence_resolved": len(pseudo) == PSEUDOSEQUENCE_LENGTH,
        "pseudo_sequence": pseudo if len(pseudo) == PSEUDOSEQUENCE_LENGTH else None,
        "min_edit_distance_same_domain": min_d_domain,
        "min_edit_distance_global": min_d_global,
        "distance_stratum": regime,
        "generalization_regime": regime,
        "distance_reference_scope": "workspace_target_catalog",
        "reference_target_count_same_domain": same_domain_ref_count,
        "reference_target_count_global": global_ref_count,
        "predictor_mode": predictor_mode,
        "predicted_tcr_clonotypes": predicted_tcrs,
        "nearest_edit_distance_targets": edit_neighbors,
        "nearest_layer30_embedding_targets": embedding_neighbors,
    }


def handle_answer_query(ws: RecommenderWorkspaceState, args: dict[str, Any]) -> dict[str, Any]:
    if not ws.inspected:
        return {
            "status": "gate_pending",
            "reason": "Call inspect_histories_and_representations (and relevant query tools) before answering.",
        }
    cited_targets = [str(x) for x in (args.get("cited_target_ids") or [])]
    cited_researchers = [str(x) for x in (args.get("cited_researcher_ids") or [])]
    cited_papers = [str(x) for x in (args.get("cited_paper_ids") or [])]

    unknown_t = [t for t in cited_targets if t not in ws.targets and t not in ws.de_novo_target_ids]
    unknown_r = [r for r in cited_researchers if r not in ws.researchers]
    unknown_p = [p for p in cited_papers if ws.known_papers and p not in ws.known_papers]
    if unknown_t or unknown_r or unknown_p:
        return {
            "status": "gate_pending",
            "reason": "Cited IDs failed provenance check against SharedRepository; remove fabricated IDs.",
            "unknown_target_ids": unknown_t,
            "unknown_researcher_ids": unknown_r,
            "unknown_paper_ids": unknown_p,
        }

    answer_md = str(args["answer_markdown"]).strip()
    out_dir = ws.run_root / "delivery"
    out_dir.mkdir(parents=True, exist_ok=True)
    md_path = out_dir / "query_answer.md"
    md_path.write_text(answer_md + "\n", encoding="utf-8")
    payload = {
        "schema_version": "agentic_tph.recommender_query_response.1",
        "mode": "interactive_scientific_query",
        "answer_markdown": answer_md,
        "cited_target_ids": cited_targets,
        "cited_researcher_ids": cited_researchers,
        "cited_paper_ids": cited_papers,
        "provenance_verified": True,
        "answer_markdown_path": str(md_path),
    }
    json_path = out_dir / "query_response.json"
    atomic_write_json(json_path, payload)
    return {
        "status": "submitted",
        "mode": "interactive_scientific_query",
        "answer_markdown": answer_md,
        "delivery_path": str(json_path),
        "answer_markdown_path": str(md_path),
        "cited_target_count": len(cited_targets),
        "cited_researcher_count": len(cited_researchers),
    }
