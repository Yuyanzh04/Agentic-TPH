"""Dataset inspection, workspace materialization, split verification, and query response tools."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from core_engine.domain.binding_record import extract_full_v_chains, extract_pair_fields
from core_engine.trainer.catalog import MODEL_CATALOG
from core_engine.trainer.data.balanced_pairing import (
    cfw_stem,
    extract_source_cdr3_pair,
    infer_mhc_domain,
    materialize_training_workspace,
)
from core_engine.trainer.policy import RetrainContext, RetrainPolicy
from pipeline.workspace.store import atomic_write_json

from .state import TrainerWorkspaceState, _open_csv


def _accumulate_pair_row_domains(
    row: dict[str, Any],
    domain_level3: dict[str, int],
    domain_level4: dict[str, int],
) -> None:
    vals = row.get("values") if isinstance(row.get("values"), dict) else row
    lbl = vals.get("label") if "label" in vals else row.get("label")
    if lbl not in (None, 1, "1", True):
        return
    _, allele, c3a, c3b = extract_pair_fields(row)
    dom = infer_mhc_domain(
        allele,
        str(vals.get("mhc.class") or row.get("mhc_class") or ""),
        str(vals.get("mhc.species") or row.get("mhc_species") or ""),
    )
    if dom not in domain_level3:
        return
    ab = str(vals.get("ab") or row.get("ab") or "").strip()
    if (c3a and c3b) or ("/" in ab and all(part.strip() for part in ab.split("/", 1))):
        domain_level3[dom] += 1
    va, vb = extract_full_v_chains(row)
    if (len(va) >= 70 and len(vb) >= 70) or (
        "/" in ab and all(len(part.strip()) >= 70 for part in ab.split("/", 1))
    ):
        domain_level4[dom] += 1


def _scan_release_path(
    rel_path: Path,
    domain_level3: dict[str, int],
    domain_level4: dict[str, int],
) -> dict[str, Any]:
    counts_path = rel_path / "counts.json" if rel_path.is_dir() else None
    if counts_path is not None and counts_path.is_file():
        raw = json.loads(counts_path.read_text(encoding="utf-8"))
        dom_block = raw.get("domain_counts") or raw.get("counts") or raw
        if isinstance(dom_block, dict) and any(k in domain_level3 for k in dom_block):
            for dom in domain_level3:
                entry = dom_block.get(dom)
                if isinstance(entry, dict):
                    domain_level3[dom] += int(
                        entry.get("III") or entry.get("3") or entry.get("level3") or 0
                    )
                    domain_level4[dom] += int(
                        entry.get("IV") or entry.get("4") or entry.get("level4") or 0
                    )
                elif isinstance(entry, (int, float)):
                    domain_level3[dom] += int(entry)
            return dict(dom_block)

    files: list[Path] = []
    if rel_path.is_file():
        files = [rel_path]
    elif rel_path.is_dir():
        files = sorted(
            p
            for p in rel_path.rglob("*")
            if p.is_file()
            and p.suffix.lower() in {".csv", ".jsonl", ".json"}
            and p.name not in {"counts.json", "release.json", "references.json", "manifest.json"}
        )

    scanned_files: dict[str, int] = {}
    for fpath in files[:32]:
        rows: list[dict[str, Any]] = []
        try:
            if fpath.suffix.lower() == ".jsonl":
                rows = [
                    json.loads(line)
                    for line in fpath.read_text(encoding="utf-8").splitlines()
                    if line.strip()
                ]
            elif fpath.suffix.lower() == ".json":
                loaded = json.loads(fpath.read_text(encoding="utf-8"))
                if isinstance(loaded, list):
                    rows = [r for r in loaded if isinstance(r, dict)]
                elif isinstance(loaded, dict) and isinstance(loaded.get("records"), list):
                    rows = [r for r in loaded["records"] if isinstance(r, dict)]
            else:
                with _open_csv(fpath) as handle:
                    rows = [dict(r) for r in csv.DictReader(handle)]
        except (OSError, ValueError, csv.Error):
            continue
        if rows:
            scanned_files[fpath.name] = len(rows)
            for row in rows:
                _accumulate_pair_row_domains(row, domain_level3, domain_level4)
    return scanned_files


def handle_inspect_releases(
    ws: TrainerWorkspaceState, policy: RetrainPolicy, args: dict[str, Any]
) -> dict[str, Any]:
    raw_path = args.get("release_root") or args.get("dataset_path")
    rel_path: Path | None = None
    repo_pairs: list[dict[str, Any]] = []
    prior_ckpt_pairs = 0
    prior_has_ckpt = False

    if raw_path:
        rel_path = Path(str(raw_path)).expanduser().resolve()
    elif ws.shared_repo is not None:
        slot = ws.shared_repo.read_slot("curated_binding_pairs")
        slot_data = (slot.get("payload") or {}).get("data") or {}
        if slot_data.get("release_root"):
            rel_path = Path(str(slot_data["release_root"])).expanduser().resolve()
        repo_pairs = ws.shared_repo.read_pairs_store()
        ckpt_slot = ws.shared_repo.read_slot("predictor_checkpoints")
        ckpt_data = (ckpt_slot.get("payload") or {}).get("data") or {}
        if ckpt_slot.get("status") == "ready":
            prior_ckpt_pairs = int(ckpt_data.get("trained_pair_count") or 0)
            valid_prior_ckpts = [
                Path(str(u)).expanduser().resolve()
                for u in (ckpt_data.get("checkpoint_uris") or [])
                if str(u).strip() and Path(str(u)).expanduser().is_file()
            ]
            if valid_prior_ckpts:
                prior_has_ckpt = True
                if ws.latest_checkpoint_path is None:
                    ws.latest_checkpoint_path = valid_prior_ckpts[-1]
    if (
        not prior_has_ckpt
        and ws.default_checkpoint_path is not None
        and ws.default_checkpoint_path.is_file()
    ):
        prior_has_ckpt = True
    if rel_path is None and ws.default_release_root is not None:
        rel_path = ws.default_release_root

    if (rel_path is None or not rel_path.exists()) and not repo_pairs:
        return {
            "status": "not_found",
            "message": "No existing release_root or curated pairs found in SharedWorkspace.",
            "supported_models": sorted(MODEL_CATALOG),
        }

    source_summary: dict[str, Any] = {}
    domain_level3 = {"human_I": 0, "human_II": 0, "nonhuman_I": 0, "nonhuman_II": 0}
    domain_level4 = {"human_I": 0, "human_II": 0, "nonhuman_I": 0, "nonhuman_II": 0}

    if rel_path is not None and rel_path.exists():
        source_summary = _scan_release_path(rel_path, domain_level3, domain_level4)

    if repo_pairs:
        for r in repo_pairs:
            _accumulate_pair_row_domains(r, domain_level3, domain_level4)

    total_l3 = sum(domain_level3.values())
    ws.latest_pair_count = total_l3
    prior_total = int(
        args.get("prior_champion_records") if "prior_champion_records" in args else prior_ckpt_pairs
    )
    usable_ckpt = bool(
        args.get("usable_checkpoint") if "usable_checkpoint" in args else prior_has_ckpt
    )
    delta = max(0, total_l3 - prior_total) if total_l3 else 0
    decision = policy.decide(
        RetrainContext(
            eligible_total=max(total_l3, prior_total),
            eligible_new=delta if total_l3 >= prior_total else total_l3,
            usable_checkpoint=usable_ckpt,
            explicit_train=bool(args.get("explicit_train", False)),
        )
    )

    record = {
        "status": "ok",
        "release_root": str(rel_path) if rel_path else None,
        "shared_repository_pair_count": len(repo_pairs),
        "source_summary": source_summary,
        "level_III_by_mhc_domain": domain_level3,
        "level_III_total": total_l3,
        "level_IV_by_mhc_domain": domain_level4,
        "level_IV_total": sum(domain_level4.values()),
        "prior_champion_records": prior_total,
        "new_records_since_prior": delta,
        "bound_checkpoint_path": (
            str(ws.latest_checkpoint_path or ws.default_checkpoint_path)
            if (ws.latest_checkpoint_path or ws.default_checkpoint_path)
            else None
        ),
        "retrain_policy_decision": decision.to_dict(),
        "supported_backbones": sorted(MODEL_CATALOG),
        "sequence_width_contract": {
            "hla_pseudosequence": 34,
            "peptide_class_I_only": 13,
            "peptide_with_class_II": 30,
            "cdr3_max_len": 28,
            "variable_domain_max_len": 127,
        },
    }
    ws.inspected_releases.append(record)
    return record


def handle_materialize_workspace(ws: TrainerWorkspaceState, args: dict[str, Any]) -> dict[str, Any]:
    pairs: list[dict[str, Any]] = []
    if args.get("pairs_path"):
        p = Path(str(args["pairs_path"])).expanduser().resolve()
        if not p.is_file():
            return {"status": "error", "message": f"pairs_path does not exist: {p}"}
        if p.suffix.lower() == ".jsonl":
            pairs = [
                json.loads(line)
                for line in p.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
        elif p.suffix.lower() == ".json":
            loaded = json.loads(p.read_text(encoding="utf-8"))
            pairs = list(loaded.get("records") if isinstance(loaded, dict) else loaded)
        else:
            with _open_csv(p) as handle:
                pairs = [dict(r) for r in csv.DictReader(handle)]
    elif ws.shared_repo is not None:
        pairs = ws.shared_repo.read_pairs_store()
    if not pairs:
        return {
            "status": "error",
            "message": "No pair records found in pairs_path or SharedWorkspace.",
        }

    ws_idx = len(ws.materialized_workspaces) + 1
    out_dir = (
        Path(str(args["output_dir"])).expanduser().resolve()
        if args.get("output_dir")
        else (ws.run_root / f"workspace_{ws_idx:02d}")
    )
    try:
        receipt = materialize_training_workspace(
            pairs,
            out_dir,
            level=str(args.get("level") or "3"),
            domains=args.get("domains"),
            species=args.get("species"),
            mhc_classes=args.get("mhc_classes"),
            mhc_alleles=args.get("mhc_alleles"),
            peptides=args.get("peptides"),
            antigen_keywords=args.get("antigen_keywords"),
            min_peptide_len=args.get("min_peptide_len"),
            max_peptide_len=args.get("max_peptide_len"),
            max_records=args.get("max_records"),
            val_fraction=float(args["val_fraction"])
            if args.get("val_fraction") is not None
            else 0.15,
            test_fraction=float(args["test_fraction"])
            if args.get("test_fraction") is not None
            else 0.15,
            seed=int(args["seed"]) if args.get("seed") is not None else 42,
        )
    except ValueError as exc:
        return {"status": "error", "message": str(exc)}
    ws.materialized_workspaces.append(receipt)
    return receipt


def handle_verify_partition(ws: TrainerWorkspaceState, args: dict[str, Any]) -> dict[str, Any]:
    raw_ws = args.get("workspace_dir") or (
        (
            ws.materialized_workspaces[-1].get("workspace_dir")
            or ws.materialized_workspaces[-1].get("output_dir")
        )
        if ws.materialized_workspaces
        else ""
    )
    if not raw_ws:
        return {"status": "missing_inputs", "missing": "workspace_dir"}
    ws_dir = Path(str(raw_ws)).expanduser().resolve()
    if not ws_dir.exists():
        return {"status": "error", "message": f"workspace_dir does not exist: {ws_dir}"}

    def _split_csvs(directory: Path) -> list[Path]:
        if not directory.is_dir():
            return []
        return sorted(
            p
            for p in directory.iterdir()
            if p.is_file() and (".csv" in p.name.lower()) and ("blacklist" not in p.name.lower())
        )

    csv_files = _split_csvs(ws_dir)
    if not csv_files:
        for sub in ("level3", "level4"):
            csv_files = _split_csvs(ws_dir / sub)
            if csv_files:
                break
    if not csv_files:
        return {"status": "error", "message": f"No CSV split files found under {ws_dir}"}

    max_rows = int(args.get("max_rows_per_file") or 50000)
    split_groups: dict[str, set[tuple[str, str, str, str]]] = {}
    split_peptides: dict[str, set[str]] = {}
    bad_hla_widths = 0
    row_counts: dict[str, int] = {}
    truncated_files: list[str] = []

    for fpath in csv_files:
        groups: set[tuple[str, str, str, str]] = set()
        peps: set[str] = set()
        count = 0
        with _open_csv(fpath) as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                if count >= max_rows:
                    truncated_files.append(fpath.name)
                    break
                count += 1
                pep = str(row.get("pep") or row.get("peptide") or "").strip().upper()
                hla = (
                    str(
                        row.get("hla")
                        or row.get("hla_short_seq")
                        or row.get("pseudo_sequence")
                        or ""
                    )
                    .strip()
                    .upper()
                )
                raw_a, raw_b = extract_source_cdr3_pair(row)
                c3a = cfw_stem(raw_a)
                c3b = cfw_stem(raw_b)
                if hla and len(hla) != 34:
                    bad_hla_widths += 1
                if pep:
                    peps.add(pep)
                groups.add((pep, hla, c3a, c3b))
        row_counts[fpath.name] = count
        split_groups[fpath.name] = groups
        split_peptides[fpath.name] = peps

    train_keys = [k for k in split_groups if "train" in k.lower()]
    eval_keys = [
        k
        for k in split_groups
        if any(tag in k.lower() for tag in ("test", "val", "eval", "unseen"))
    ]
    overlaps: list[dict[str, Any]] = []
    nonempty_train = [k for k in train_keys if row_counts.get(k, 0) > 0]
    nonempty_eval = [k for k in eval_keys if row_counts.get(k, 0) > 0]
    for tk in nonempty_train:
        for ek in nonempty_eval:
            pair_overlap = len(split_groups[tk] & split_groups[ek])
            pep_overlap = len(split_peptides[tk] & split_peptides[ek])
            overlaps.append(
                {
                    "train_file": tk,
                    "eval_file": ek,
                    "cfw_group_overlap": pair_overlap,
                    "peptide_overlap": pep_overlap,
                }
            )
    val_keys = [k for k in nonempty_eval if "val" in k.lower()]
    test_keys = [k for k in nonempty_eval if "test" in k.lower()]
    for vk in val_keys:
        for tk in test_keys:
            if vk == tk:
                continue
            overlaps.append(
                {
                    "train_file": vk,
                    "eval_file": tk,
                    "cfw_group_overlap": len(split_groups[vk] & split_groups[tk]),
                    "peptide_overlap": len(split_peptides[vk] & split_peptides[tk]),
                }
            )

    has_leakage = any(item["cfw_group_overlap"] > 0 for item in overlaps)
    if has_leakage:
        audit_status = "failed"
    elif not overlaps or not nonempty_train or truncated_files:
        audit_status = "incomplete"
    else:
        audit_status = "passed"
    receipt = {
        "status": "incomplete" if (not overlaps and not has_leakage) else "ok",
        "audit_status": audit_status,
        "truncated_files": truncated_files,
        "workspace_dir": str(ws_dir),
        "inspected_files": row_counts,
        "non_34_pseudosequence_rows": bad_hla_widths,
        "partition_overlaps": overlaps,
        "leakage_free_cfw_groups": bool(overlaps)
        and bool(nonempty_train)
        and not truncated_files
        and not has_leakage,
    }
    ws.partition_checks.append(receipt)
    return receipt


def handle_answer_trainer_query(ws: TrainerWorkspaceState, args: dict[str, Any]) -> dict[str, Any]:
    has_evidence = bool(
        ws.inspected_releases
        or ws.materialized_workspaces
        or ws.partition_checks
        or ws.dispatches
        or ws.generated_embeddings_path
        or ws.latest_checkpoint_path
        or ws.default_checkpoint_path
    )
    if not has_evidence:
        return {
            "status": "gate_pending",
            "reason": "Inspect data, materialize a workspace, or run a training/evaluation job before answering.",
        }
    answer_md = str(args.get("answer_markdown") or "").strip()
    out_dir = ws.run_root / "delivery"
    out_dir.mkdir(parents=True, exist_ok=True)
    md_path = out_dir / "trainer_query_answer.md"
    md_path.write_text(answer_md + chr(10), encoding="utf-8")
    ckpt = ws.latest_checkpoint_path or ws.default_checkpoint_path
    payload = {
        "schema_version": "agentic_tph.trainer_query_response.1",
        "mode": "interactive_custom_trainer_session",
        "answer_markdown": answer_md,
        "checkpoint_paths": list(args.get("checkpoint_paths") or ([str(ckpt)] if ckpt else [])),
        "dispatch_count": len(ws.dispatches),
        "workspace_count": len(ws.materialized_workspaces),
        "answer_markdown_path": str(md_path),
    }
    json_path = out_dir / "trainer_query_response.json"
    atomic_write_json(json_path, payload)
    return {
        "status": "submitted",
        "mode": "interactive_custom_trainer_session",
        "answer_markdown": answer_md,
        "delivery_path": str(json_path),
        "answer_markdown_path": str(md_path),
        "checkpoint_paths": payload["checkpoint_paths"],
    }
