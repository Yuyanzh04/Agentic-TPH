"""Training dispatch, run comparison, embedding/TCR ranking export, and workspace publication."""

from __future__ import annotations

from collections.abc import Mapping
import json
from pathlib import Path
from typing import Any

from core_engine.trainer.native.checkpoints import resolve_checkpoint
from core_engine.trainer.native.representations import (
    extract_pmhc_embeddings,
    rank_domain_tcr_clonotypes,
)
from pipeline.workspace.store import atomic_write_json

from .dispatch import (
    build_trainer_job_argv,
    execute_validated_argv,
    write_dispatch_manifest,
)
from .state import TrainerWorkspaceState


def _clean_optional_path_str(raw: Any) -> str:
    if raw is None:
        return ""
    s = str(raw).strip()
    if s.lower() in {"", "none", "null"}:
        return ""
    return s


def _resolve_checkpoint_in_dir(directory: Path) -> Path | None:
    return resolve_checkpoint(directory, purpose="best")


def _resolve_run_checkpoint(
    output_root: Path, parsed_result: Mapping[str, Any] | None
) -> Path | None:
    return resolve_checkpoint(
        output_root, purpose="best", parsed_result=parsed_result
    ) or resolve_checkpoint(output_root, purpose="resume", parsed_result=parsed_result)


def handle_dispatch_job(ws: TrainerWorkspaceState, args: dict[str, Any]) -> dict[str, Any]:
    job_type = str(args["job_type"])
    dispatch_mode = str(args.get("dispatch_mode") or "validate_and_plan")
    params = dict(args)
    if not params.get("asset_root") and ws.default_asset_root is not None:
        params["asset_root"] = str(ws.default_asset_root)
    if (
        job_type in {"native_train", "native_eval"}
        and not params.get("data_dir")
        and not params.get("test_csv")
    ):
        if ws.materialized_workspaces:
            last_ws = ws.materialized_workspaces[-1]
            params["data_dir"] = str(
                last_ws.get("workspace_dir") or last_ws.get("output_dir") or ""
            )
            if not params.get("pep_max_len") and last_ws.get("recommended_pep_max_len"):
                params["pep_max_len"] = int(last_ws["recommended_pep_max_len"])
    if job_type == "native_train" and not params.get("output_root"):
        params["output_root"] = str(ws.run_root / "runs" / f"train_{len(ws.dispatches) + 1:03d}")
    if (
        job_type == "native_eval"
        and not _clean_optional_path_str(params.get("checkpoint"))
        and (ws.latest_checkpoint_path or ws.default_checkpoint_path) is not None
    ):
        params["checkpoint"] = str(ws.latest_checkpoint_path or ws.default_checkpoint_path)
    if job_type == "native_eval" and not params.get("output_json"):
        params["output_json"] = str(
            ws.run_root / "runs" / f"eval_{len(ws.dispatches) + 1:03d}.json"
        )

    argv, meta = build_trainer_job_argv(
        job_type=job_type,
        params=params,
        dispatch_mode=dispatch_mode,
    )
    execution_receipt: dict[str, Any] | None = None
    parsed_result: dict[str, Any] | None = None
    effective_status = "validated_plan_ready"

    if dispatch_mode == "execute":
        if ws.allow_execute:
            exec_error: Exception | None = None
            try:
                execution_receipt = execute_validated_argv(
                    argv,
                    timeout_seconds=int(args.get("timeout_seconds") or 600),
                )
            except Exception as exc:
                exec_error = exc
                execution_receipt = {
                    "returncode": -1,
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                }
                effective_status = "executed_error"
            else:
                effective_status = (
                    "executed_ok" if execution_receipt["returncode"] == 0 else "executed_nonzero"
                )
                if execution_receipt["returncode"] == 0:
                    if job_type == "native_train" and params.get("output_root"):
                        out_dir = Path(str(params["output_root"])).expanduser().resolve()
                        tr_json = out_dir / "training_result.json"
                        if tr_json.is_file():
                            parsed_result = json.loads(tr_json.read_text(encoding="utf-8"))
                        resolved_ckpt = _resolve_run_checkpoint(out_dir, parsed_result)
                        if resolved_ckpt is not None:
                            ws.latest_checkpoint_path = resolved_ckpt
                            ws.repository_synced = False
                    elif job_type == "native_eval" and params.get("output_json"):
                        ev_json = Path(str(params["output_json"])).expanduser().resolve()
                        if ev_json.is_file():
                            parsed_result = json.loads(ev_json.read_text(encoding="utf-8"))
        else:
            exec_error = None
            effective_status = "execution_gated_plan_saved"
    else:
        exec_error = None

    record = {
        "status": effective_status,
        "run_label": str(args.get("run_label") or f"{job_type}_{len(ws.dispatches) + 1}"),
        "dispatch_mode": dispatch_mode,
        "allow_execute": ws.allow_execute,
        "argv": argv,
        "command_preview": " ".join(argv),
        "metadata": meta,
        **({"execution": execution_receipt} if execution_receipt is not None else {}),
        **({"result_summary": parsed_result} if parsed_result is not None else {}),
    }
    manifest_path = write_dispatch_manifest(ws.run_root, len(ws.dispatches) + 1, record)
    record["dispatch_manifest_path"] = str(manifest_path)
    ws.dispatches.append(record)
    if exec_error is not None:
        raise exec_error
    return record


def handle_compare_runs(ws: TrainerWorkspaceState, _args: dict[str, Any]) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for idx, d in enumerate(ws.dispatches, start=1):
        res = d.get("result_summary") or {}
        meta = d.get("metadata") or {}
        rows.append(
            {
                "dispatch_index": idx,
                "run_label": d.get("run_label"),
                "job_type": meta.get("job_type"),
                "status": d.get("status"),
                "model_id": meta.get("model_id"),
                "level": meta.get("level"),
                "best_checkpoint": res.get("best_checkpoint"),
                "best_epoch": res.get("best_epoch"),
                "best_score": res.get("best_score"),
                "metrics": res.get("metrics") or res.get("splits"),
            }
        )
    return {"status": "ok", "run_count": len(rows), "runs": rows}


def handle_extract_and_rank(ws: TrainerWorkspaceState, args: dict[str, Any]) -> dict[str, Any]:
    asset_root = (
        Path(str(args["asset_root"])).expanduser().resolve()
        if args.get("asset_root")
        else ws.default_asset_root
    )
    if asset_root is None or not asset_root.exists():
        return {
            "status": "error",
            "message": "Supply a valid asset_root containing backbone manifest.json.",
        }

    ckpt_str = _clean_optional_path_str(args.get("checkpoint"))
    if ckpt_str:
        raw_ckpt = Path(ckpt_str).expanduser().resolve()
        if raw_ckpt.is_dir():
            ckpt = _resolve_checkpoint_in_dir(raw_ckpt)
            if ckpt is None:
                return {
                    "status": "error",
                    "message": f"No resolvable checkpoint found in explicit directory: {raw_ckpt}",
                }
        elif raw_ckpt.is_file():
            ckpt = raw_ckpt
        else:
            return {
                "status": "error",
                "message": f"Explicit checkpoint path does not exist: {raw_ckpt}",
            }
    else:
        ckpt = ws.latest_checkpoint_path or ws.default_checkpoint_path
        if ckpt is not None and ckpt.is_dir():
            resolved_dir_ckpt = _resolve_checkpoint_in_dir(ckpt)
            if resolved_dir_ckpt is None:
                return {
                    "status": "error",
                    "message": f"No resolvable best checkpoint found in default directory: {ckpt}",
                }
            ckpt = resolved_dir_ckpt

    targets_p: Path | None = (
        Path(str(args["targets_path"])).expanduser().resolve() if args.get("targets_path") else None
    )
    pairs_p: Path | None = (
        Path(str(args["tcr_pool_path"])).expanduser().resolve()
        if args.get("tcr_pool_path")
        else None
    )
    if ws.shared_repo is not None:
        if targets_p is None and (ws.shared_repo.store_dir / "candidate_targets.json").is_file():
            targets_p = ws.shared_repo.store_dir / "candidate_targets.json"
        if pairs_p is None and (ws.shared_repo.store_dir / "curated_binding_pairs.jsonl").is_file():
            pairs_p = ws.shared_repo.store_dir / "curated_binding_pairs.jsonl"

    if targets_p is None or not targets_p.is_file():
        return {
            "status": "error",
            "message": "No candidate_targets file found in targets_path or SharedWorkspace.",
        }

    out_npz = (
        Path(str(args["output_npz"])).expanduser().resolve()
        if args.get("output_npz")
        else (ws.run_root / "artifacts" / "pmhc_layer30_embeddings.npz")
    )
    emb_layer = int(args["layer"]) if args.get("layer") is not None else 30
    emb_report = extract_pmhc_embeddings(
        targets_p,
        asset_root=asset_root,
        output_npz=out_npz,
        checkpoint=ckpt,
        model_id=str(args.get("model_id") or "esm2-150M"),
        layer=emb_layer,
        device=str(args.get("device") or "cpu"),
    )
    ws.generated_embeddings_path = out_npz
    ws.last_embedding_metadata = {
        "encoder_source": str(emb_report.get("encoder_source") or "unknown"),
        "effective_layer": emb_report.get("effective_layer", emb_layer),
    }
    ws.repository_synced = False
    if ckpt is not None:
        ws.latest_checkpoint_path = ckpt

    rank_report: dict[str, Any] | None = None
    if ckpt is not None and pairs_p is not None and pairs_p.is_file():
        out_jsonl = (
            Path(str(args["output_tcr_jsonl"])).expanduser().resolve()
            if args.get("output_tcr_jsonl")
            else (ws.run_root / "artifacts" / "tcr_rankings.jsonl")
        )
        rank_report = rank_domain_tcr_clonotypes(
            targets_p,
            pairs_p,
            asset_root=asset_root,
            checkpoint=ckpt,
            output_jsonl=out_jsonl,
            top_k=int(args.get("top_k") or 3),
            device=str(args.get("device") or "cpu"),
        )
        ws.generated_tcr_rankings_path = out_jsonl
        ws.repository_synced = False

    return {
        "status": "ok",
        "embedding_extraction": emb_report,
        "tcr_clonotype_ranking": rank_report,
    }


def _collect_verified_checkpoints(
    ws: TrainerWorkspaceState, explicit_uris: list[Any] | None = None
) -> tuple[list[str], list[str]]:
    if explicit_uris is not None:
        cleaned = [s for s in (_clean_optional_path_str(u) for u in explicit_uris) if s]
        if cleaned:
            valid = [
                str(Path(u).expanduser().resolve())
                for u in cleaned
                if Path(u).expanduser().is_file()
            ]
            missing = [u for u in cleaned if not Path(u).expanduser().is_file()]
            return list(dict.fromkeys(valid)), missing

    found: list[str] = []
    for ckpt_cand in (ws.latest_checkpoint_path, ws.default_checkpoint_path):
        if ckpt_cand is not None:
            resolved = ckpt_cand.expanduser().resolve()
            if resolved.is_file():
                found.append(str(resolved))
            elif resolved.is_dir():
                non_last = sorted(p for p in resolved.glob("*.pt") if p.name != "last.pt")
                if non_last:
                    for pt_file in non_last:
                        found.append(str(pt_file.resolve()))
                elif (resolved / "last.pt").is_file():
                    found.append(str((resolved / "last.pt").resolve()))
    if not found and ws.shared_repo is not None:
        chose_reuse = any(
            (r.get("retrain_policy_decision") or {}).get("mode") in {"REUSE", "reuse"}
            for r in ws.inspected_releases
        )
        if chose_reuse:
            prior_slot = ws.shared_repo.read_slot("predictor_checkpoints")
            prior_uris = ((prior_slot.get("payload") or {}).get("data") or {}).get(
                "checkpoint_uris"
            ) or []
            for cand in prior_uris:
                cand_str = _clean_optional_path_str(cand)
                if cand_str and Path(cand_str).expanduser().is_file():
                    found.append(str(Path(cand_str).expanduser().resolve()))
    return list(dict.fromkeys(found)), []


def handle_publish_repository(ws: TrainerWorkspaceState, args: dict[str, Any]) -> dict[str, Any]:
    if ws.shared_repo is None:
        return {
            "status": "skipped",
            "message": "No SharedWorkspace attached to this TrainerAgent run.",
        }
    explicit_ckpts = list(args.get("checkpoint_uris") or args.get("checkpoint_paths") or [])
    checkpoint_uris, missing_ckpts = _collect_verified_checkpoints(ws, explicit_ckpts or None)
    if missing_ckpts:
        return {
            "status": "missing_checkpoints",
            "reason": f"Supplied checkpoint URI(s) do not exist on disk: {missing_ckpts}",
        }
    if not checkpoint_uris:
        return {
            "status": "missing_checkpoints",
            "reason": (
                "Cannot publish predictor_checkpoints without at least one verified checkpoint "
                "file on disk. Execute training first, or conclude inspection/planning tasks via "
                "answer_trainer_query."
            ),
        }

    explicit_emb = _clean_optional_path_str(
        args.get("embeddings_or_scores_path") or args.get("embeddings_path")
    )
    if explicit_emb and not Path(explicit_emb).expanduser().is_file():
        return {
            "status": "missing_artifacts",
            "reason": f"Supplied embeddings_path does not exist on disk: {explicit_emb}",
        }
    explicit_tcr = _clean_optional_path_str(args.get("tcr_rankings_path"))
    if explicit_tcr and not Path(explicit_tcr).expanduser().is_file():
        return {
            "status": "missing_artifacts",
            "reason": f"Supplied tcr_rankings_path does not exist on disk: {explicit_tcr}",
        }

    emb_path = _clean_optional_path_str(
        explicit_emb or ws.generated_embeddings_path or ws.default_embeddings_root
    )
    tcr_path = _clean_optional_path_str(
        explicit_tcr or ws.generated_tcr_rankings_path or ws.default_tcr_rankings_path
    )
    has_emb = bool(emb_path and Path(emb_path).expanduser().is_file())
    has_tcr = bool(tcr_path and Path(tcr_path).expanduser().is_file())
    run_summaries = [
        {
            "run_label": d.get("run_label"),
            "job_type": (d.get("metadata") or {}).get("job_type"),
            "metrics": (d.get("result_summary") or {}).get("metrics")
            or (d.get("result_summary") or {}).get("splits"),
        }
        for d in ws.dispatches
        if d.get("result_summary")
    ]

    ckpt_entry = ws.shared_repo.publish_slot(
        slot="predictor_checkpoints",
        producer="trainer",
        payload={
            "model_id": str(args.get("model_id") or "esm2-150M"),
            "checkpoint_uris": checkpoint_uris,
            "trained_pair_count": int(args.get("trained_pair_count") or ws.latest_pair_count),
            "run_summaries": run_summaries,
            "selection_rationale": str(args.get("selection_rationale") or ""),
        },
        summary={
            "model_id": str(args.get("model_id") or "esm2-150M"),
            "checkpoint_count": len(checkpoint_uris),
            "trained_pair_count": int(args.get("trained_pair_count") or ws.latest_pair_count),
            "evaluated_run_count": len(run_summaries),
        },
    )
    emb_entry: dict[str, Any] | None = None
    if has_emb or has_tcr:
        resolved_emb = str(Path(emb_path).expanduser().resolve()) if has_emb else None
        resolved_tcr = str(Path(tcr_path).expanduser().resolve()) if has_tcr else None
        if args.get("representation_layer"):
            rep_layer = str(args["representation_layer"])
        elif (
            ws.generated_embeddings_path is not None
            and resolved_emb is not None
            and Path(resolved_emb).resolve() == ws.generated_embeddings_path.resolve()
            and ws.last_embedding_metadata
            and ws.last_embedding_metadata.get("effective_layer") is not None
        ):
            emb_meta = ws.last_embedding_metadata
            rep_layer = (
                f"{emb_meta.get('encoder_source', 'unknown')}/layer_{emb_meta['effective_layer']}"
            )
        else:
            rep_layer = "unknown/layer_unknown"
        emb_entry = ws.shared_repo.publish_slot(
            slot="pmhc_embeddings_and_tcr_scores",
            producer="trainer",
            payload={
                "representation_layer": rep_layer,
                "embeddings_path": resolved_emb,
                "tcr_rankings_path": resolved_tcr,
                "embeddings_or_scores_path": resolved_emb or resolved_tcr,
                "score_semantics": "Uncalibrated binding-model scores and frozen pMHC representations",
            },
            summary={
                "representation_layer": rep_layer,
                "has_embeddings": has_emb,
                "has_tcr_rankings": has_tcr,
            },
        )
    ws.published_artifact_receipt = {
        "checkpoints": list(checkpoint_uris),
        "embeddings_path": str(Path(emb_path).expanduser().resolve()) if has_emb else None,
        "tcr_rankings_path": str(Path(tcr_path).expanduser().resolve()) if has_tcr else None,
    }
    ws.repository_synced = True
    return {
        "status": "ok",
        "predictor_checkpoints": ckpt_entry,
        "pmhc_embeddings_and_tcr_scores": emb_entry,
    }


def handle_submit(ws: TrainerWorkspaceState, args: dict[str, Any]) -> dict[str, Any]:
    executed_dispatches = [d for d in ws.dispatches if d.get("dispatch_mode") == "execute"]
    by_job_type: dict[str, list[dict[str, Any]]] = {}
    for d in executed_dispatches:
        jt = str((d.get("metadata") or {}).get("job_type") or "unknown")
        by_job_type.setdefault(jt, []).append(d)
    unresolved_failures: list[str] = []
    for jt, seq in by_job_type.items():
        last_fail_idx = max(
            (i for i, d in enumerate(seq) if d.get("status") != "executed_ok"),
            default=-1,
        )
        if last_fail_idx < 0:
            continue
        recovered = any(d.get("status") == "executed_ok" for d in seq[last_fail_idx + 1 :])
        if jt == "native_train":
            recovered = recovered and bool(
                ws.latest_checkpoint_path and ws.latest_checkpoint_path.is_file()
            )
        if not recovered:
            unresolved_failures.append(jt)
    if unresolved_failures:
        return {
            "status": "gate_pending",
            "reason": (
                f"Executed Trainer job type(s) have unresolved failures: {sorted(unresolved_failures)}. "
                "Resolve the execution failure before submitting training delivery, or report "
                "diagnostic findings via answer_trainer_query."
            ),
            "next_actions": ["dispatch_trainer_job", "answer_trainer_query"],
        }

    verified_ckpts, _ = _collect_verified_checkpoints(ws)
    if not verified_ckpts:
        return {
            "status": "gate_pending",
            "reason": (
                "submit_trainer_delivery requires at least one verified model checkpoint (.pt) on disk. "
                "For release inspection, workspace planning (`validate_and_plan`), or Q&A tasks without "
                "trained checkpoints, finish via answer_trainer_query instead."
            ),
            "next_actions": ["dispatch_trainer_job", "answer_trainer_query"],
        }

    receipt = ws.published_artifact_receipt
    published_ckpts = set((receipt or {}).get("checkpoints") or ())
    latest_ckpt_ok = ws.latest_checkpoint_path is None or (
        str(ws.latest_checkpoint_path.resolve()) in published_ckpts
    )
    artifacts_match_receipt = (
        receipt is not None
        and set(verified_ckpts).issubset(published_ckpts)
        and latest_ckpt_ok
        and (
            ws.generated_embeddings_path is None
            or str(ws.generated_embeddings_path.resolve()) == receipt.get("embeddings_path")
        )
        and (
            ws.generated_tcr_rankings_path is None
            or str(ws.generated_tcr_rankings_path.resolve()) == receipt.get("tcr_rankings_path")
        )
    )
    if ws.shared_repo is not None and (not ws.repository_synced or not artifacts_match_receipt):
        return {
            "status": "gate_pending",
            "reason": "A shared repository is attached; call publish_trainer_repository_state before submitting.",
            "next_actions": ["publish_trainer_repository_state"],
        }

    delivery_path = ws.run_root / "delivery" / "trainer_delivery.json"
    payload = {
        "schema_version": "agentic_tph.trainer_delivery.1",
        "mode": "closed_loop_trainer_delivery",
        "summary": str(args["summary"]),
        "recommended_regimes": list(args.get("recommended_regimes") or []),
        "verified_checkpoint_uris": verified_ckpts,
        "inspected_release_count": len(ws.inspected_releases),
        "materialized_workspace_count": len(ws.materialized_workspaces),
        "dispatch_count": len(ws.dispatches),
        "dispatches": [
            {
                "job_type": d["metadata"]["job_type"],
                "status": d["status"],
                "command_preview": d["command_preview"],
                "manifest_path": d["dispatch_manifest_path"],
            }
            for d in ws.dispatches
        ],
        "generated_embeddings_path": str(ws.generated_embeddings_path)
        if ws.generated_embeddings_path
        else None,
        "generated_tcr_rankings_path": str(ws.generated_tcr_rankings_path)
        if ws.generated_tcr_rankings_path
        else None,
        "repository_synced": ws.repository_synced,
    }
    atomic_write_json(delivery_path, payload)
    return {
        "status": "submitted",
        "mode": "closed_loop_trainer_delivery",
        "delivery_path": str(delivery_path),
        "verified_checkpoint_count": len(verified_ckpts),
        "summary": payload["summary"],
    }
