"""Canonical read/write contract and provenance verification for pMHC embedding archives."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import json
from pathlib import Path
import re
from typing import Any

import numpy as np

_META_RESERVED_KEYS = frozenset(
    {
        "target_id",
        "target_ids",
        "ids",
        "encoder_source",
        "model_id",
        "requested_layer",
        "effective_layer",
        "embedding_dim",
        "main_layer",
    }
)


def _normalize_vector_map(raw_map: Mapping[str, Any]) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    expected_dim: int | None = None
    for k, v in raw_map.items():
        arr = np.asarray(v, dtype=np.float32)
        if arr.ndim != 1 or arr.size == 0 or not np.isfinite(arr).all():
            raise ValueError(f"invalid embedding vector for {k!r}")
        if expected_dim is None:
            expected_dim = int(arr.size)
        elif int(arr.size) != expected_dim:
            raise ValueError(
                f"inconsistent embedding dimension for {k!r}: {arr.size} != {expected_dim}"
            )
        norm = float(np.linalg.norm(arr))
        out[str(k)] = arr / norm if norm > 1e-12 else arr.copy()
    return out


def save_embedding_archive(
    path: str | Path,
    *,
    target_ids: Sequence[str],
    matrix: np.ndarray,
    encoder_source: str,
    model_id: str,
    requested_layer: int,
    effective_layer: int,
    extra_keys: Mapping[str, Any] | None = None,
) -> Path:
    """Validate and save a pMHC embedding NPZ archive with canonical provenance fields."""
    ids = [str(tid) for tid in target_ids]
    if not ids:
        raise ValueError("embedding archive requires at least one target_id")
    if len(ids) != len(set(ids)):
        raise ValueError("embedding archive contains duplicate target_ids")
    mat = np.asarray(matrix, dtype=np.float32)
    if mat.ndim != 2 or mat.shape[0] != len(ids):
        raise ValueError(f"embedding matrix shape {mat.shape} does not match {len(ids)} target_ids")
    if not np.isfinite(mat).all():
        raise ValueError("embedding matrix contains non-finite values")
    src = str(encoder_source).strip().lower()
    if src not in {"finetuned", "pretrained"}:
        raise ValueError(
            f"encoder_source must be 'finetuned' or 'pretrained', got {encoder_source!r}"
        )
    eff_layer = int(effective_layer)
    key_name = f"{src}_layer_{eff_layer}"
    payload: dict[str, Any] = {
        "target_id": np.asarray(ids, dtype=np.str_),
        key_name: mat,
        "vectors": mat,
        "encoder_source": np.asarray(src, dtype=np.str_),
        "model_id": np.asarray(str(model_id), dtype=np.str_),
        "requested_layer": np.asarray(int(requested_layer), dtype=np.int32),
        "effective_layer": np.asarray(eff_layer, dtype=np.int32),
        "embedding_dim": np.asarray(int(mat.shape[1]), dtype=np.int32),
    }
    if src == "finetuned" and eff_layer == 30:
        payload["layer_30"] = mat
    if extra_keys:
        payload.update(extra_keys)
    out = Path(path).expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **payload)
    return out


def load_embedding_archive(
    path: str | Path,
    *,
    expected_encoder_source: str = "finetuned",
    expected_layer: int | None = 30,
    expected_dim: int = 640,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Load and verify a pMHC embedding archive (NPZ or JSON) with strict ID/shape/provenance checks."""
    src_path = Path(path)
    if src_path.suffix.lower() == ".npz":
        with np.load(src_path, allow_pickle=False) as npz:
            files = set(npz.files)
            detected_source = (
                str(npz["encoder_source"].item()).strip().lower()
                if "encoder_source" in files
                else ""
            )
            if not detected_source:
                if any(k.startswith("finetuned_layer_") for k in files):
                    detected_source = "finetuned"
                elif any(k.startswith("pretrained_layer_") for k in files):
                    detected_source = "pretrained"
                else:
                    detected_source = "unknown"

            detected_layer: int | None = None
            if "effective_layer" in files:
                detected_layer = int(npz["effective_layer"].item())
            elif "requested_layer" in files:
                detected_layer = int(npz["requested_layer"].item())
            else:
                layer_matches = [
                    int(m.group(1))
                    for k in files
                    if (m := re.fullmatch(r"(?:finetuned_|pretrained_)?layer_(\d+)", k))
                ]
                if len(set(layer_matches)) == 1:
                    detected_layer = layer_matches[0]

            detected_model = str(npz["model_id"].item()) if "model_id" in files else "unknown"
            exp_src = str(expected_encoder_source or "").strip().lower()
            if exp_src and exp_src != "any":
                if detected_source != "unknown" and detected_source != exp_src:
                    raise ValueError(
                        f"embedding encoder_source mismatch in {src_path.name}: "
                        f"got {detected_source!r}, expected {exp_src!r}"
                    )
                if (
                    exp_src == "finetuned"
                    and detected_source == "unknown"
                    and any(k.startswith("pretrained_") for k in files)
                ):
                    raise ValueError(
                        f"pretrained embedding archive {src_path.name} rejected when finetuned representations are required"
                    )

            has_exp_layer = expected_layer is not None and int(expected_layer) >= 0
            exp_layer = int(expected_layer) if has_exp_layer else None
            if has_exp_layer and detected_layer is not None and detected_layer != exp_layer:
                raise ValueError(
                    f"embedding layer mismatch in {src_path.name}: "
                    f"got layer {detected_layer}, expected layer {exp_layer}"
                )

            id_key = next((k for k in ("target_id", "target_ids", "ids") if k in files), None)
            preferred_keys: list[str] = []
            if exp_src and exp_src != "any" and has_exp_layer:
                preferred_keys.append(f"{exp_src}_layer_{exp_layer}")
            if exp_src == "any" and has_exp_layer:
                preferred_keys.extend(sorted(k for k in files if k.endswith(f"_layer_{exp_layer}")))
            if (
                has_exp_layer
                and (exp_src == "any" or detected_source in {exp_src, "unknown", ""})
                and (
                    not exp_src
                    or exp_src == "any"
                    or not any(k.startswith("pretrained_") for k in files)
                    or exp_src == "pretrained"
                )
            ):
                preferred_keys.append(f"layer_{exp_layer}")
            has_other_layer_keys = has_exp_layer and any(
                (m_other := re.fullmatch(r"(?:finetuned_|pretrained_)?layer_(\d+)", k))
                and int(m_other.group(1)) != exp_layer
                for k in files
            )
            if (
                (exp_src == "any" or detected_source in {exp_src, "unknown", ""})
                and (not has_exp_layer or detected_layer in {exp_layer, None})
                and not has_other_layer_keys
            ):
                preferred_keys.extend(["vectors", "embeddings"])
            if exp_src == "any" and not has_exp_layer:
                preferred_keys.extend(
                    sorted(
                        k
                        for k in files
                        if k.startswith(("finetuned_layer_", "pretrained_layer_", "layer_"))
                    )
                )

            vec_key = next((k for k in preferred_keys if k in files), None)
            if id_key is not None:
                if vec_key is None:
                    raise ValueError(
                        f"no matching {exp_src or 'any'} layer-{expected_layer} representation array "
                        f"found in {src_path.name} (keys={sorted(files)})"
                    )
                ids = [str(x) for x in npz[id_key].tolist()]
                if len(ids) != len(set(ids)):
                    raise ValueError(
                        f"embedding archive {src_path.name} contains duplicate target_ids"
                    )
                vecs = np.asarray(npz[vec_key])
                if vecs.ndim != 2 or vecs.shape[0] != len(ids):
                    raise ValueError(
                        f"embedding matrix shape {vecs.shape} mismatches {len(ids)} target_ids "
                        f"in {src_path.name}"
                    )
                raw_map = {ids[i]: vecs[i] for i in range(len(ids))}
            else:
                raw_map = {
                    str(k): npz[k]
                    for k in npz.files
                    if k not in _META_RESERVED_KEYS
                    and npz[k].ndim == 1
                    and npz[k].dtype.kind in {"f", "i", "u"}
                    and npz[k].size > 1
                }

        normalized = _normalize_vector_map(raw_map)
        if not normalized:
            raise ValueError(
                f"embedding archive {src_path.name} contains zero valid target vectors"
            )
        actual_dim = int(next(iter(normalized.values())).size)
        if expected_dim > 0 and actual_dim != int(expected_dim):
            raise ValueError(
                f"embedding dimension mismatch in {src_path.name}: got {actual_dim}, expected {expected_dim}"
            )
        return normalized, {
            "encoder_source": detected_source,
            "layer": (
                detected_layer
                if detected_layer is not None
                else (
                    int(m_k.group(1))
                    if (
                        vec_key
                        and (
                            m_k := re.fullmatch(r"(?:finetuned_|pretrained_)?layer_(\d+)", vec_key)
                        )
                    )
                    else expected_layer
                )
            ),
            "model_id": detected_model,
            "embedding_dim": actual_dim,
            "array_key": vec_key or "per_target_arrays",
        }

    raw_json = json.loads(src_path.read_text(encoding="utf-8"))
    meta_block: dict[str, Any] = {}
    if isinstance(raw_json, dict) and isinstance(raw_json.get("vectors"), dict):
        meta_block = dict(raw_json.get("metadata") or {})
        vec_map = raw_json["vectors"]
    elif isinstance(raw_json, dict):
        vec_map = raw_json
    else:
        raise ValueError(f"unsupported JSON embedding payload in {src_path.name}")
    detected_source = str(meta_block.get("encoder_source") or "unknown").strip().lower()
    detected_layer_raw = (
        meta_block["effective_layer"]
        if meta_block.get("effective_layer") is not None
        else meta_block.get("layer")
    )
    detected_layer = int(detected_layer_raw) if detected_layer_raw is not None else None
    exp_src = str(expected_encoder_source or "").strip().lower()
    if exp_src and exp_src != "any" and detected_source != "unknown" and detected_source != exp_src:
        raise ValueError(
            f"embedding encoder_source mismatch in {src_path.name}: "
            f"got {detected_source!r}, expected {exp_src!r}"
        )
    has_exp_layer = expected_layer is not None and int(expected_layer) >= 0
    if has_exp_layer and detected_layer is not None and detected_layer != int(expected_layer):
        raise ValueError(
            f"embedding layer mismatch in {src_path.name}: "
            f"got layer {detected_layer}, expected layer {expected_layer}"
        )
    normalized = _normalize_vector_map(vec_map)
    if not normalized:
        raise ValueError(f"embedding archive {src_path.name} contains zero valid target vectors")
    actual_dim = int(next(iter(normalized.values())).size)
    if expected_dim > 0 and actual_dim != int(expected_dim):
        raise ValueError(
            f"embedding dimension mismatch in {src_path.name}: got {actual_dim}, expected {expected_dim}"
        )
    return normalized, {
        "encoder_source": detected_source,
        "layer": detected_layer if detected_layer is not None else expected_layer,
        "model_id": str(meta_block.get("model_id") or "unknown"),
        "embedding_dim": actual_dim,
        "array_key": "json_vectors",
    }
