"""Pretrained backbone asset manifest validation for Trainer models."""

from __future__ import annotations

from collections.abc import Mapping
import json
from pathlib import Path
from typing import Any


class TrainerPreflightError(RuntimeError):
    """Structured fail-closed asset or data-contract validation error."""

    def __init__(self, code: str, message: str, **details: Any) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.details = details

    def to_dict(self) -> dict[str, Any]:
        return {"code": self.code, "message": self.message, "details": self.details}


def load_asset_manifest(config: Any) -> dict[str, Any]:
    path = Path(config.manifest_path)
    if not path.is_file():
        raise TrainerPreflightError(
            "ASSET_MANIFEST_MISSING",
            "Trainer asset manifest does not exist",
            path=str(path),
        )
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise TrainerPreflightError(
            "ASSET_MANIFEST_INVALID",
            "Trainer asset manifest cannot be read",
            path=str(path),
            error=f"{type(exc).__name__}: {exc}",
        ) from exc
    if payload.get("schema_version") != 1 or not isinstance(payload.get("models"), dict):
        raise TrainerPreflightError(
            "ASSET_MANIFEST_INVALID",
            "Trainer asset manifest schema is unsupported",
            path=str(path),
        )
    return payload


def validate_model_asset(
    config: Any, model_id: str, manifest: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    payload = load_asset_manifest(config) if manifest is None else manifest
    raw = payload["models"].get(model_id)
    if not isinstance(raw, dict):
        raise TrainerPreflightError(
            "MODEL_ASSET_UNDECLARED",
            "Requested model is absent from the Trainer asset manifest",
            model_id=model_id,
        )
    relative_root = Path(str(raw.get("relative_root", "")))
    if relative_root.is_absolute() or ".." in relative_root.parts:
        raise TrainerPreflightError(
            "MODEL_ASSET_ROOT_INVALID",
            "Model asset root must stay inside TRAINER_ASSET_ROOT",
            model_id=model_id,
            relative_root=str(relative_root),
        )
    asset_root = Path(config.asset_root).resolve()
    root = (asset_root / relative_root).resolve()
    if root != asset_root and asset_root not in root.parents:
        raise TrainerPreflightError(
            "MODEL_ASSET_ROOT_INVALID",
            "Model asset root escapes TRAINER_ASSET_ROOT",
            model_id=model_id,
            root=str(root),
        )
    missing: list[str] = []
    size_mismatch: list[dict[str, Any]] = []
    files_spec = raw.get("files")
    if not isinstance(files_spec, list) or not files_spec:
        raise TrainerPreflightError(
            "ASSET_MANIFEST_INVALID",
            "Model asset manifest must declare at least one file",
            model_id=model_id,
        )
    for item in files_spec:
        if not isinstance(item, dict) or not str(item.get("path", "")):
            raise TrainerPreflightError(
                "ASSET_MANIFEST_INVALID",
                "Model file entry is invalid",
                model_id=model_id,
            )
        relative_file = Path(str(item["path"]))
        if relative_file.is_absolute() or ".." in relative_file.parts:
            raise TrainerPreflightError(
                "MODEL_ASSET_FILE_INVALID",
                "Model file path must be relative",
                model_id=model_id,
                path=str(relative_file),
            )
        path = root / relative_file
        if not path.is_file():
            missing.append(str(relative_file))
            continue
        raw_size = item.get("size")
        actual = path.stat().st_size
        if raw_size is not None:
            expected = int(raw_size)
            if expected <= 0 or actual != expected:
                size_mismatch.append(
                    {"path": str(relative_file), "expected": expected, "actual": actual}
                )
        elif actual <= 0:
            size_mismatch.append({"path": str(relative_file), "expected": ">0", "actual": actual})
    if missing or size_mismatch:
        raise TrainerPreflightError(
            "MODEL_ASSET_INCOMPLETE",
            "Requested model assets are incomplete",
            model_id=model_id,
            root=str(root),
            missing_files=missing,
            size_mismatch=size_mismatch,
        )
    result = dict(raw)
    result["root"] = str(root)
    return result


__all__ = ["TrainerPreflightError", "load_asset_manifest", "validate_model_asset"]
