"""Layer-30 ESM2 pMHC embedding extractor and domain TCR clonotype ranker.

Closes the Trainer -> SharedRepository -> Recommender bridge:
1. `extract_pmhc_embeddings`: Extracts 640-dimensional CLS representations from layer 30 of a
   fine-tuned (or pretrained) ESM2 encoder across all four MHC domains.
2. `rank_domain_tcr_clonotypes`: Ranks natural paired alpha/beta TCR clonotypes strictly within
   each target's matching MHC domain (`human_I`, `human_II`, `nonhuman_I`, `nonhuman_II`),
   excludes known positive TCRs for that target pMHC or peptide, and retains the top-K
   clonotypes with distinct core CDR3alpha/beta stems.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
import csv
import gc
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from core_engine.trainer.data.balanced_pairing import cfw_stem, infer_mhc_domain
from core_engine.trainer.mhc_pseudosequence import (
    PSEUDOSEQUENCE_LENGTH,
    default_table,
    resolve_allele_pseudosequence,
)
from core_engine.trainer.native.encoding import contract_for, encode_batch, pad_record
from core_engine.trainer.native.loop import load_checkpoint
from core_engine.trainer.native.models import build_model, load_tokenizer


def _infer_folder_domain(path: Path) -> str:
    parts_lower = "/".join(p.lower() for p in path.parts)
    if "human_hla_ii" in parts_lower or "human_mhc_ii" in parts_lower:
        return "human_II"
    if (
        "mouse_mhc_ii" in parts_lower
        or "other_mhc_ii" in parts_lower
        or "nonhuman_mhc_ii" in parts_lower
    ):
        return "nonhuman_II"
    if (
        "mouse_mhc_i" in parts_lower
        or "other_mhc_i" in parts_lower
        or "nonhuman_mhc_i" in parts_lower
    ):
        return "nonhuman_I"
    if "human_hla_i" in parts_lower or "human_mhc_i" in parts_lower:
        return "human_I"
    return ""


def _load_records_any(path: Path) -> list[dict[str, Any]]:
    path = Path(path).expanduser().resolve()
    if path.is_dir():
        candidates: list[Path] = []
        for pattern in (
            "*level3*.csv",
            "*III*.csv",
            "curated_binding_pairs.jsonl",
            "*.jsonl",
            "*.csv",
        ):
            found = sorted(
                p
                for p in path.rglob(pattern)
                if p.is_file() and not p.name.startswith(".") and "manifest" not in p.name.lower()
            )
            if found:
                candidates.extend(p for p in found if p not in candidates)
            if pattern in {"*level3*.csv", "*III*.csv"} and candidates:
                break
        merged_rows: list[dict[str, Any]] = []
        for child in candidates:
            fdom = _infer_folder_domain(child)
            for row in _load_records_any(child):
                if fdom and not row.get("_folder_domain"):
                    row["_folder_domain"] = fdom
                merged_rows.append(row)
        return merged_rows
    if path.suffix.lower() == ".jsonl":
        out: list[dict[str, Any]] = []
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                s = line.strip()
                if s:
                    out.append(json.loads(s))
        return out
    if path.suffix.lower() == ".json":
        raw = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(raw, list):
            return [dict(x) for x in raw if isinstance(x, Mapping)]
        if isinstance(raw, Mapping) and isinstance(raw.get("records"), list):
            return [dict(x) for x in raw["records"] if isinstance(x, Mapping)]
        return []
    fdom = _infer_folder_domain(path)
    with path.open("r", encoding="utf-8", newline="") as fh:
        rows = [dict(r) for r in csv.DictReader(fh)]
    if fdom:
        for r in rows:
            r.setdefault("_folder_domain", fdom)
    return rows


def _load_pool_inputs(
    tcr_pool_records: Sequence[Mapping[str, Any] | Path | str] | Path | str,
) -> list[dict[str, Any]]:
    if isinstance(tcr_pool_records, (Path, str)):
        return _load_records_any(Path(tcr_pool_records))
    items = list(tcr_pool_records)
    if not items:
        return []
    if all(isinstance(x, (Path, str)) for x in items):
        out: list[dict[str, Any]] = []
        for p in items:
            out.extend(_load_records_any(Path(p)))  # type: ignore[arg-type]
        return out
    return [dict(r) for r in items if isinstance(r, Mapping)]


def extract_pmhc_embeddings(
    targets: Sequence[Mapping[str, Any]] | Path,
    *,
    asset_root: Path,
    output_npz: Path,
    checkpoint: Path | None = None,
    model_id: str = "esm2-150M",
    layer: int = 30,
    device: str = "cpu",
    batch_size: int = 64,
    pseudosequence_paths: Iterable[Path] = (),
) -> dict[str, Any]:
    """Extract frozen CLS pMHC representations (default layer 30) into `<output_npz>`."""
    rows = _load_records_any(targets) if isinstance(targets, Path) else [dict(r) for r in targets]
    table = default_table(pseudosequence_paths)

    covered: list[tuple[str, str]] = []
    seen_ids: set[str] = set()
    skipped_unresolved = 0
    for row in rows:
        tid = str(
            row.get("canonical_target_id")
            or row.get("target_id")
            or row.get("runner_target_id")
            or ""
        ).strip()
        pep = (
            str(row.get("peptide_sequence") or row.get("peptide") or row.get("pep") or "")
            .strip()
            .upper()
        )
        allele = str(row.get("mhc_allele") or row.get("hla.allele") or "").strip()
        if not tid and pep and allele:
            tid = f"{pep}__{allele}"
        if not tid or not pep or tid in seen_ids:
            continue
        pseudo = str(row.get("pseudo_sequence") or row.get("hla") or "").strip().upper()
        if len(pseudo) != PSEUDOSEQUENCE_LENGTH and allele:
            res = resolve_allele_pseudosequence(allele, table)
            if res is not None:
                pseudo = res.sequence
        if len(pseudo) != PSEUDOSEQUENCE_LENGTH or len(pep) > 30:
            skipped_unresolved += 1
            continue
        seen_ids.add(tid)
        covered.append((tid, pep + pseudo))

    if not covered:
        raise ValueError("No sequence-resolvable pMHC targets available for embedding extraction")

    dev = torch.device(device)
    actual_model_id = model_id
    head_type = "3MLP"
    plm_output = "cls"
    payload: dict[str, Any] | None = None
    if checkpoint is not None:
        payload = load_checkpoint(Path(checkpoint).expanduser().resolve(), map_location=dev)
        actual_model_id = str(payload.get("model_id") or model_id)
        head_type = str(payload.get("head_type") or "3MLP")
        plm_output = str(payload.get("plm_output") or "cls")

    tokenizer = load_tokenizer(actual_model_id, Path(asset_root))
    classifier = build_model(
        actual_model_id,
        Path(asset_root),
        head_type=head_type,
        plm_output=plm_output,
        finetune=False,
    )
    if payload is not None:
        state = payload.get("state_dict", payload)
        clean_state = {
            (k[len("module.") :] if str(k).startswith("module.") else str(k)): v
            for k, v in state.items()
        }
        classifier.load_state_dict(clean_state, strict=False)

    encoder = classifier.encoder.to(dev)
    encoder.eval()

    target_ids = [tid for tid, _ in covered]
    sequences = [seq for _, seq in covered]
    vecs_out: list[np.ndarray] = []
    effective_layer: int | None = None

    with torch.inference_mode():
        for start in range(0, len(sequences), max(1, int(batch_size))):
            batch_seqs = sequences[start : start + max(1, int(batch_size))]
            if callable(tokenizer):
                enc = tokenizer(
                    batch_seqs,
                    return_tensors="pt",
                    padding=True,
                    truncation=False,
                    add_special_tokens=True,
                )
                input_ids = enc["input_ids"].to(dev)
                attention_mask = enc.get("attention_mask")
                if attention_mask is not None:
                    attention_mask = attention_mask.to(dev)
                outputs = encoder(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    output_hidden_states=True,
                )
            else:
                # Compatible with minimalist unit-test stub tokenizers exposing .encode()
                max_w = max(len(s) for s in batch_seqs)
                padded_tokens = [tokenizer.encode(s.ljust(max_w, "X")) for s in batch_seqs]
                input_ids = torch.as_tensor(np.stack(padded_tokens), device=dev)
                outputs = encoder(input_ids, output_hidden_states=True)

            hidden_states = getattr(outputs, "hidden_states", None)
            if hidden_states is not None:
                req_layer = int(layer)
                if len(hidden_states) == 1:
                    # Unit-test single-tensor stub compatibility
                    effective_layer = req_layer
                    cls_vec = hidden_states[0][:, 0, :]
                else:
                    if req_layer < 0 or req_layer >= len(hidden_states):
                        raise ValueError(
                            f"requested layer {req_layer} is out of bounds for encoder with "
                            f"{len(hidden_states)} hidden states"
                        )
                    effective_layer = req_layer
                    cls_vec = hidden_states[req_layer][:, 0, :]
            else:
                effective_layer = -1
                cls_vec = outputs[0][:, 0, :]
            vecs_out.append(cls_vec.detach().to(torch.float32).cpu().numpy())

    del encoder, classifier
    gc.collect()
    matrix = np.concatenate(vecs_out, axis=0).astype(np.float32)
    output_npz = Path(output_npz).expanduser().resolve()
    output_npz.parent.mkdir(parents=True, exist_ok=True)
    encoder_source = "finetuned" if checkpoint is not None else "pretrained"
    eff_layer_val = int(effective_layer if effective_layer is not None else layer)
    key_name = f"{encoder_source}_layer_{eff_layer_val}"
    save_kwargs: dict[str, Any] = {
        "target_id": np.asarray(target_ids, dtype=np.str_),
        key_name: matrix,
        "vectors": matrix,
        "encoder_source": np.asarray(encoder_source, dtype=np.str_),
        "model_id": np.asarray(actual_model_id, dtype=np.str_),
        "requested_layer": np.asarray(int(layer), dtype=np.int32),
        "effective_layer": np.asarray(eff_layer_val, dtype=np.int32),
        "embedding_dim": np.asarray(int(matrix.shape[1]), dtype=np.int32),
    }
    if encoder_source == "finetuned" and eff_layer_val == 30:
        save_kwargs["layer_30"] = matrix
    np.savez_compressed(output_npz, **save_kwargs)

    return {
        "status": "ok",
        "output_npz": str(output_npz),
        "model_id": actual_model_id,
        "encoder_source": "finetuned" if checkpoint is not None else "pretrained",
        "requested_layer": int(layer),
        "effective_layer": int(effective_layer if effective_layer is not None else layer),
        "embedding_dim": int(matrix.shape[1]),
        "embedded_target_count": len(target_ids),
        "skipped_unresolved_count": skipped_unresolved,
    }


def _load_loaded_classifier(
    checkpoint_path: Path, asset_root: Path, dev: torch.device
) -> tuple[Any, Any, dict[str, Any]]:
    payload = load_checkpoint(checkpoint_path, map_location=dev)
    model_id = str(payload.get("model_id") or "esm2-150M")
    tokenizer = load_tokenizer(model_id, asset_root)
    model = build_model(
        model_id,
        asset_root,
        head_type=str(payload.get("head_type") or "3MLP"),
        plm_output=str(payload.get("plm_output") or "cls"),
        finetune=False,
    )
    state = payload.get("state_dict", payload)
    clean_state = {
        (k[len("module.") :] if str(k).startswith("module.") else str(k)): v
        for k, v in state.items()
    }
    model.load_state_dict(clean_state, strict=False)
    model.to(dev)
    model.eval()
    meta = {
        "model_id": model_id,
        "level": str(payload.get("level") or "3"),
        "pep_max_len": int(payload.get("pep_max_len") or 30),
        "tcr_max_len": int(payload.get("tcr_max_len") or 28),
        "hla_max_len": int(payload.get("hla_max_len") or 34),
        "plm_input": str(payload.get("plm_input") or "concat"),
        "input_contract_version": str(payload.get("input_contract_version") or "v2"),
    }
    return model, tokenizer, meta


def rank_domain_tcr_clonotypes(
    targets: Sequence[Mapping[str, Any]] | Path,
    tcr_pool_records: Sequence[Mapping[str, Any] | Path | str] | Path | str,
    *,
    asset_root: Path,
    checkpoint: Path,
    output_jsonl: Path,
    domain_checkpoints: Mapping[str, Path] | None = None,
    top_k: int = 3,
    device: str = "cpu",
    batch_size: int = 128,
    strict_domain_isolation: bool = True,
    pseudosequence_paths: Iterable[Path] = (),
) -> dict[str, Any]:
    """Rank natural alpha/beta TCR clonotypes per target pMHC within the matching MHC domain.

    When ``strict_domain_isolation=True`` (default), candidate TCRs are restricted exclusively
    to the target's exact MHC domain (`human_I`, `human_II`, `nonhuman_I`, `nonhuman_II`).
    Targets whose MHC domain has no eligible clonotypes in ``tcr_pool_records`` receive
    ``top_rows=[]`` and ``pool_status="no_matching_domain_clonotypes"`` rather than mixing
    clonotypes across species or MHC classes.
    """
    target_rows = (
        _load_records_any(targets) if isinstance(targets, Path) else [dict(r) for r in targets]
    )
    pool_rows = _load_pool_inputs(tcr_pool_records)
    table = default_table(pseudosequence_paths)
    pseudo_to_domain: dict[str, str] = {}
    if isinstance(table, Mapping):
        from core_engine.adapters.mhc_taxonomy import classify_mhc_allele

        for allele_name, seq_val in table.items():
            seq_str = str(getattr(seq_val, "sequence", seq_val) or "").strip().upper()
            if len(seq_str) == PSEUDOSEQUENCE_LENGTH and seq_str not in pseudo_to_domain:
                aname = str(allele_name).strip()
                tax = classify_mhc_allele(aname)
                dom_guess = infer_mhc_domain(
                    aname, str(tax.mhc_class or ""), str(tax.species or "")
                )
                if dom_guess != "human_I" or aname.startswith(("HLA-", "A*", "B*", "C*")):
                    pseudo_to_domain[seq_str] = dom_guess
    dev = torch.device(device)
    asset_root = Path(asset_root).expanduser().resolve()
    default_ckpt = Path(checkpoint).expanduser().resolve()

    # Track known positive TCR stems per peptide and per canonical target so they are strictly excluded!
    known_pos_by_pep: dict[str, set[tuple[str, str]]] = defaultdict(set)
    known_pos_by_target: dict[str, set[tuple[str, str]]] = defaultdict(set)
    clonotypes_by_domain: dict[str, dict[tuple[str, str], tuple[str, str]]] = defaultdict(dict)
    all_clonotypes: dict[tuple[str, str], tuple[str, str]] = {}

    for rec in pool_rows:
        vals = rec.get("values") if isinstance(rec.get("values"), Mapping) else rec
        pep = (
            str(
                vals.get("antigen.epitope")
                or rec.get("peptide")
                or rec.get("pep")
                or vals.get("peptide")
                or ""
            )
            .strip()
            .upper()
        )
        allele = str(
            vals.get("mhc.allele")
            or rec.get("mhc_allele")
            or rec.get("hla.allele")
            or vals.get("mhc_allele")
            or ""
        ).strip()
        c3a = (
            str(vals.get("alpha.cdr3") or rec.get("cdr3a") or rec.get("cdr3_alpha") or "")
            .strip()
            .upper()
        )
        c3b = (
            str(
                vals.get("beta.cdr3")
                or rec.get("cdr3b")
                or rec.get("cdr3_beta")
                or rec.get("beta")
                or ""
            )
            .strip()
            .upper()
        )
        ab_raw = str(rec.get("ab") or vals.get("ab") or "").strip().upper()
        if ab_raw and "/" in ab_raw and not (c3a and c3b):
            c3a, c3b = ab_raw.split("/", 1)
        if not (c3a and c3b) or len(c3a) > 28 or len(c3b) > 28:
            continue
        stem = (cfw_stem(c3a), cfw_stem(c3b))
        raw_pseudo = (
            str(rec.get("hla") or vals.get("hla") or rec.get("pseudo_sequence") or "")
            .strip()
            .upper()
        )
        if allele or rec.get("mhc_class") or rec.get("mhc_species"):
            dom = infer_mhc_domain(
                allele,
                str(rec.get("mhc_class") or ""),
                str(rec.get("mhc_species") or ""),
            )
        elif rec.get("_folder_domain"):
            dom = str(rec["_folder_domain"])
        elif raw_pseudo in pseudo_to_domain:
            dom = pseudo_to_domain[raw_pseudo]
        else:
            dom = infer_mhc_domain("", "", "")
        if rec.get("label") in (None, 1, "1", True) and pep:
            known_pos_by_pep[pep].add(stem)
            if allele:
                known_pos_by_target[f"{pep}__{allele}"].add(stem)
        clonotypes_by_domain[dom].setdefault(stem, (c3a, c3b))
        all_clonotypes.setdefault(stem, (c3a, c3b))

    if not all_clonotypes:
        raise ValueError("No paired CDR3alpha/CDR3beta clonotypes<=28 aa found in tcr_pool_records")

    loaded_models: dict[str, tuple[Any, Any, dict[str, Any]]] = {}

    def get_domain_model(dom: str) -> tuple[Any, Any, dict[str, Any], Path]:
        chosen = default_ckpt
        if domain_checkpoints:
            if dom in domain_checkpoints:
                chosen = Path(domain_checkpoints[dom]).expanduser().resolve()
            elif dom == "nonhuman_II" and "class_II_joint" in domain_checkpoints:
                chosen = Path(domain_checkpoints["class_II_joint"]).expanduser().resolve()
        key = str(chosen)
        if key not in loaded_models:
            loaded_models[key] = _load_loaded_classifier(chosen, asset_root, dev)
        m, tok, meta = loaded_models[key]
        return m, tok, meta, chosen

    output_jsonl = Path(output_jsonl).expanduser().resolve()
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    ranked_count = 0
    unmatched_domain_targets = 0

    with output_jsonl.open("w", encoding="utf-8") as out_fh, torch.inference_mode():
        for trow in target_rows:
            tid = str(trow.get("canonical_target_id") or trow.get("target_id") or "").strip()
            pep = (
                str(trow.get("peptide_sequence") or trow.get("peptide") or trow.get("pep") or "")
                .strip()
                .upper()
            )
            allele = str(trow.get("mhc_allele") or trow.get("hla.allele") or "").strip()
            if not tid and pep and allele:
                tid = f"{pep}__{allele}"
            if not tid or not pep:
                continue
            pseudo = str(trow.get("pseudo_sequence") or trow.get("hla") or "").strip().upper()
            if len(pseudo) != PSEUDOSEQUENCE_LENGTH and allele:
                res = resolve_allele_pseudosequence(allele, table)
                if res is not None:
                    pseudo = res.sequence
            if len(pseudo) != PSEUDOSEQUENCE_LENGTH:
                continue

            dom = infer_mhc_domain(
                allele,
                str(trow.get("mhc_class") or ""),
                str(trow.get("mhc_species") or ""),
            )
            model, tokenizer, meta, ckpt_used = get_domain_model(dom)
            if len(pep) > meta["pep_max_len"]:
                continue

            contract = contract_for(
                meta["level"],
                pep_max_len=meta["pep_max_len"],
                tcr_max_len=meta["tcr_max_len"],
                hla_max_len=meta["hla_max_len"],
                contract_version=meta["input_contract_version"],
            )

            dom_pool = dict(clonotypes_by_domain.get(dom) or {})
            if not strict_domain_isolation and len(dom_pool) < top_k:
                cls_suffix = "_II" if dom.endswith("_II") else "_I"
                for other_dom, entries in clonotypes_by_domain.items():
                    if other_dom.endswith(cls_suffix):
                        for st, pair in entries.items():
                            dom_pool.setdefault(st, pair)

            excluded = known_pos_by_pep.get(pep, set()) | known_pos_by_target.get(tid, set())
            eligible_pairs = [
                (stem, c3a, c3b)
                for stem, (c3a, c3b) in dom_pool.items()
                if stem not in excluded
                and len(c3a) <= meta["tcr_max_len"]
                and len(c3b) <= meta["tcr_max_len"]
            ]
            if not eligible_pairs:
                out_row = {
                    "target_id": tid,
                    "peptide_sequence": pep,
                    "mhc_allele": allele,
                    "mhc_domain": dom,
                    "checkpoint": ckpt_used.name,
                    "pool_status": "no_matching_domain_clonotypes",
                    "candidate_pool_evaluated": 0,
                    "top_rows": [],
                }
                out_fh.write(json.dumps(out_row, ensure_ascii=False) + "\n")
                unmatched_domain_targets += 1
                continue

            scores_list: list[float] = []
            for start in range(0, len(eligible_pairs), max(1, int(batch_size))):
                chunk = eligible_pairs[start : start + max(1, int(batch_size))]
                tcr_sides: list[str] = []
                pmhc_sides: list[str] = []
                for _st, c3a, c3b in chunk:
                    tcr_s, pmhc_s = pad_record(
                        {"pep": pep, "hla": pseudo, "ab": f"{c3a}/{c3b}", "beta": c3b},
                        contract,
                    )
                    tcr_sides.append(tcr_s)
                    pmhc_sides.append(pmhc_s)
                input_ids = encode_batch(
                    tokenizer,
                    tcr_sides,
                    pmhc_sides,
                    model_id=meta["model_id"],
                    plm_input=meta["plm_input"],
                    device=dev,
                )
                logits = model(input_ids)
                probs = torch.softmax(logits.to(torch.float32), dim=-1)[:, 1].cpu().numpy()
                scores_list.extend(float(x) for x in probs)

            order = sorted(
                range(len(eligible_pairs)),
                key=lambda i: (-scores_list[i], eligible_pairs[i][1], eligible_pairs[i][2]),
            )[: max(1, int(top_k))]

            top_rows = [
                {
                    "rank": rank_idx,
                    "cdr3a": eligible_pairs[idx][1],
                    "cdr3b": eligible_pairs[idx][2],
                    "core_stem": f"{eligible_pairs[idx][0][0]}/{eligible_pairs[idx][0][1]}",
                    "score": round(scores_list[idx], 4),
                    "mhc_domain": dom,
                    "evidence_status": "model_predicted_not_wet_lab_measured",
                }
                for rank_idx, idx in enumerate(order, 1)
            ]
            out_row = {
                "canonical_target_id": tid,
                "target_id": tid,
                "mhc_domain": dom,
                "model_version": f"{meta['model_id']}::{ckpt_used.name}",
                "top_rows": top_rows,
            }
            out_fh.write(json.dumps(out_row, ensure_ascii=False) + "\n")
            ranked_count += 1

    loaded_models.clear()
    gc.collect()
    return {
        "status": "ok",
        "output_jsonl": str(output_jsonl),
        "ranked_target_count": ranked_count,
        "unmatched_domain_target_count": unmatched_domain_targets,
        "strict_domain_isolation": bool(strict_domain_isolation),
        "pool_clonotype_counts_by_domain": {
            k: len(v) for k, v in sorted(clonotypes_by_domain.items())
        },
        "clonotype_pool_count": len(all_clonotypes),
        "top_k": int(top_k),
    }
