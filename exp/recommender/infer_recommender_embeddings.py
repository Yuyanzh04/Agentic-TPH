#!/usr/bin/env python3
"""Infer matched pMHC representations from trained or pretrained ESM2 weights."""

from __future__ import annotations

import argparse
import csv
import json
import time
from datetime import datetime, timezone
from pathlib import Path

LAYERS = (10, 15, 20, 30)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--inputs",
        type=Path,
        required=True,
        help="validated CSV from the current release/pseudosequence resolver",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        help="Level-3 checkpoint with encoder.* state keys; required for finetuned source",
    )
    parser.add_argument(
        "--hf-root", type=Path, required=True, help="local ESM2 config/tokenizer asset directory"
    )
    parser.add_argument(
        "--encoder-source", choices=("finetuned", "pretrained"), default="finetuned"
    )
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument(
        "--device", default="cuda:0", help="CUDA device; CPU fallback is intentionally disabled"
    )
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args(argv)
    if args.encoder_source == "finetuned" and args.checkpoint is None:
        parser.error("--checkpoint is required for --encoder-source finetuned")
    if args.encoder_source == "pretrained" and args.checkpoint is not None:
        parser.error("--checkpoint cannot be combined with --encoder-source pretrained")
    if args.batch_size < 1:
        raise SystemExit("--batch-size must be positive")

    import numpy as np
    import torch
    from transformers import AutoConfig, AutoModel, AutoTokenizer

    start_wall = datetime.now(timezone.utc).isoformat()
    with args.inputs.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"{args.inputs} has no CSV header")
        required_columns = {
            "coverage_status",
            "target_id",
            "catalog_order",
            "peptide_sequence",
            "pseudo_sequence",
            "sequence",
            "sequence_length",
            "pmhc_id",
            "mhc_allele",
            "mhc_species",
            "mhc_class",
            "peptide_length",
            "ood_flags",
            "pseudo_reference_key",
            "pseudo_reference_method",
            "pseudo_reference_sources",
        }
        missing_columns = sorted(required_columns - set(reader.fieldnames))
        if missing_columns:
            raise ValueError(f"input CSV is missing required columns: {missing_columns}")
        all_rows = list(reader)
    catalog_count = len(all_rows)
    rows = [row for row in all_rows if row.get("coverage_status") == "covered"]
    rows.sort(key=lambda row: int(row["catalog_order"]))
    if not rows:
        raise RuntimeError("No covered catalog rows")
    ids = [row["target_id"] for row in rows]
    if len(ids) != len(set(ids)):
        raise RuntimeError("duplicate target_id in covered input")
    for row in rows:
        peptide = row["peptide_sequence"].upper()
        pseudo = row["pseudo_sequence"].upper()
        sequence = row["sequence"].upper()
        if (
            len(pseudo) != 34
            or sequence != peptide + pseudo
            or int(row["sequence_length"]) != len(sequence)
        ):
            raise RuntimeError(f"input sequence contract failed for {row['target_id']}")
        if len(sequence) > 64:
            raise RuntimeError(f"model input length exceeds 64 for {row['target_id']}")

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; refusing silent CPU fallback")
    device = torch.device(args.device)
    if device.type != "cuda":
        raise RuntimeError("CUDA device required; refusing CPU inference")
    torch.cuda.set_device(device)

    tokenizer = AutoTokenizer.from_pretrained(str(args.hf_root), local_files_only=True)
    config = AutoConfig.from_pretrained(str(args.hf_root), local_files_only=True)
    if args.encoder_source == "finetuned":
        encoder = AutoModel.from_config(config)
        raw = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        state = raw.get("state_dict", raw) if isinstance(raw, dict) else raw
        if not isinstance(state, dict):
            raise TypeError("checkpoint did not contain a state dictionary")
        encoder_state = {}
        for key, value in state.items():
            key = str(key)
            if key.startswith("module."):
                key = key[len("module.") :]
            if key.startswith("encoder."):
                encoder_state[key[len("encoder.") :]] = value
        if not encoder_state:
            raise RuntimeError("no encoder.* tensors found in checkpoint")
        missing, unexpected = encoder.load_state_dict(encoder_state, strict=False)
        if missing or unexpected:
            raise RuntimeError(
                f"encoder state mismatch: missing={len(missing)} unexpected={len(unexpected)}"
            )
    else:
        # CLS readout does not use a pooler. Every backbone tensor must load;
        # only the pretrained masked-LM head is intentionally unused.
        encoder, loading = AutoModel.from_pretrained(
            str(args.hf_root),
            local_files_only=True,
            add_pooling_layer=False,
            output_loading_info=True,
        )
        missing = loading.get("missing_keys", [])
        unexpected = loading.get("unexpected_keys", [])
        bad_extra = [key for key in unexpected if not key.startswith("lm_head.")]
        if missing or bad_extra or loading.get("mismatched_keys") or loading.get("error_msgs"):
            raise RuntimeError(f"pretrained backbone loading mismatch: {loading}")
        encoder_state = encoder.state_dict()
    encoder.to(device)
    encoder.eval()

    n = len(rows)
    matrices = {layer: np.empty((n, int(config.hidden_size)), dtype=np.float32) for layer in LAYERS}
    run_started = time.monotonic()
    with torch.inference_mode():
        for start in range(0, n, args.batch_size):
            batch = rows[start : start + args.batch_size]
            encoded = tokenizer(
                [row["sequence"] for row in batch],
                return_tensors="pt",
                padding=True,
                truncation=False,
                add_special_tokens=True,
            )
            input_ids = encoded["input_ids"].to(device)
            attention_mask = encoded.get("attention_mask")
            if attention_mask is not None:
                attention_mask = attention_mask.to(device)
            outputs = encoder(
                input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True
            )
            hidden_states = outputs.hidden_states
            if hidden_states is None or max(LAYERS) >= len(hidden_states):
                raise RuntimeError(
                    f"hidden-state layers unavailable; count={0 if hidden_states is None else len(hidden_states)}"
                )
            for layer in LAYERS:
                cls = hidden_states[layer][:, 0, :].detach().to(torch.float32).cpu().numpy()
                if cls.shape != (len(batch), int(config.hidden_size)):
                    raise RuntimeError(f"unexpected feature shape at layer {layer}: {cls.shape}")
                matrices[layer][start : start + len(batch)] = cls
            done = start + len(batch)
            if done == n or done % 2048 < args.batch_size:
                elapsed = time.monotonic() - run_started
                print(
                    f"progress={done}/{n} elapsed_s={elapsed:.3f} rows_per_s={done / elapsed:.2f}",
                    flush=True,
                )

    elapsed = time.monotonic() - run_started
    for layer, matrix in matrices.items():
        if matrix.shape != (n, int(config.hidden_size)) or not np.isfinite(matrix).all():
            raise RuntimeError(f"layer {layer} output invalid: shape={matrix.shape}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    npz_path = args.out_dir / (
        "panfull_esm2_level3_embeddings.npz"
        if args.encoder_source == "finetuned"
        else "pretrained_esm2_embeddings.npz"
    )
    prefix = args.encoder_source
    npz_payload: dict[str, object] = {
        "target_id": np.asarray(ids, dtype=np.str_),
        "encoder_source": np.asarray(prefix, dtype=np.str_),
        "main_layer": np.asarray(30, dtype=np.int16),
    }
    for layer in (10, 15, 20, 30):
        npz_payload[f"layer_{layer}"] = matrices[layer]
        npz_payload[f"{prefix}_layer_{layer}"] = matrices[layer]
    np.savez_compressed(npz_path, **npz_payload)
    index_path = args.out_dir / "embedding_index.jsonl"
    with index_path.open("w", encoding="utf-8") as handle:
        for row_index, row in enumerate(rows):
            record = {
                "row_index": row_index,
                "catalog_order": int(row["catalog_order"]),
                "target_id": row["target_id"],
                "pmhc_id": row["pmhc_id"],
                "mhc_allele": row["mhc_allele"],
                "mhc_species": row["mhc_species"],
                "mhc_class": row["mhc_class"],
                "peptide_length": int(row["peptide_length"]),
                "ood_flags": row["ood_flags"],
                "pseudo_reference_key": row["pseudo_reference_key"],
                "pseudo_reference_method": row["pseudo_reference_method"],
                "pseudo_reference_sources": row["pseudo_reference_sources"],
            }
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")

    manifest = {
        "started_at_utc": start_wall,
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "input_metadata": str(args.inputs),
        "strict_catalog_count": catalog_count,
        "embedded_count": n,
        "coverage_fraction": n / catalog_count if catalog_count else 0.0,
        "encoder_source": args.encoder_source,
        "checkpoint": str(args.checkpoint) if args.checkpoint else None,
        "hf_asset_root": str(args.hf_root),
        "checkpoint_state_prefix": "encoder." if args.encoder_source == "finetuned" else None,
        "encoder_state_tensors_loaded": len(encoder_state),
        "missing_encoder_keys": len(missing),
        "unexpected_encoder_keys": len(bad_extra)
        if args.encoder_source == "pretrained"
        else len(unexpected),
        "unused_pretrained_head_keys": list(unexpected)
        if args.encoder_source == "pretrained"
        else [],
        "plm_input": "cat",
        "plm_output": "cls",
        "sequence_contract": "uppercase peptide concatenated directly with exact 34-aa pseudo-sequence; no separator or field padding/truncation",
        "layers": list(LAYERS),
        "layer_index_convention": "hidden_states[0] is token embedding output; hidden_states[k] is output after ESM transformer layer k",
        "feature_readout": "hidden_states[layer][:,0,:] CLS token, no mean pooling",
        "embedding_dimension": int(config.hidden_size),
        "main_layer": 30,
        "matrix_dtype": "float32",
        "device": torch.cuda.get_device_name(device),
        "batch_size": args.batch_size,
        "inference_seconds": elapsed,
        "inference_rows_per_second": n / elapsed,
        "input_sequence_min_max_length": [
            min(len(r["sequence"]) for r in rows),
            max(len(r["sequence"]) for r in rows),
        ],
        "outputs": {
            "npz": str(npz_path),
            "npz_keys": ["target_id", "layer_10", "layer_15", "layer_20", "layer_30", "main_layer"],
            "matrix_shapes": {f"layer_{layer}": list(matrices[layer].shape) for layer in LAYERS},
            "index_jsonl": str(index_path),
            "index_rows": n,
            "index_order": "row_index equals NPZ array index; target_id equals strict_catalog canonical norm_allele|UPPERCASE_PEPTIDE",
        },
    }
    manifest_path = args.out_dir / "inference_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "npz": str(npz_path),
                "index": str(index_path),
                "manifest": str(manifest_path),
                "embedded_count": n,
                "shapes": manifest["outputs"]["matrix_shapes"],
                "device": manifest["device"],
                "inference_seconds": elapsed,
                "rows_per_second": n / elapsed,
                "missing_encoder_keys": len(missing),
                "unexpected_encoder_keys": manifest["unexpected_encoder_keys"],
            },
            ensure_ascii=False,
        ),
        flush=True,
    )


if __name__ == "__main__":
    raise SystemExit(main())
