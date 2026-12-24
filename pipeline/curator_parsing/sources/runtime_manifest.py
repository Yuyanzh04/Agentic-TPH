"""Pure source manifest helpers shared by the modular Curator source runtime."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Mapping, Sequence


class SourceError(ValueError):
    """A source asset or locator violates the bounded source contract."""


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def safe_asset(raw: Mapping[str, Any]) -> dict[str, Any] | None:
    """Validate one inventory leaf without importing the execution runtime."""
    if (
        str(raw.get("asset_kind") or "leaf") == "container"
        and raw.get("status") != "deferred"
        and str(raw.get("source_format") or "").lower() not in {"docx", "pptx", "xlsx"}
        and Path(str(raw.get("member_path") or "")).suffix.lower()
        not in {".docx", ".pptx", ".xlsx"}
    ):
        return None
    if str(raw.get("status") or "").casefold() in {
        "oversize",
        "unreadable",
        "unsupported",
        "failed",
        "skipped",
    }:
        return None
    source = Path(str(raw.get("source_path") or "")).expanduser()
    if source.is_symlink() or not source.is_file():
        raise SourceError(f"source is not a regular non-symlink file: {source}")
    root_text = str(raw.get("asset_root_path") or raw.get("asset_root") or "").strip()
    if root_text:
        root = Path(root_text).expanduser()
        if root.is_symlink() or not root.is_dir():
            raise SourceError(f"source root is unavailable: {root}")
        try:
            source.resolve().relative_to(root.resolve())
        except ValueError as exc:
            raise SourceError(f"source escapes declared root: {source}") from exc
    return {
        "asset_id": str(raw.get("asset_id") or ""),
        "source_path": str(source),
        "member_path": raw.get("member_path"),
        "source_format": raw.get("source_format"),
        "asset_root_path": root_text or None,
        "ocr_cache_root": raw.get("ocr_cache_root"),
        "parent_asset_id": raw.get("parent_asset_id"),
        "container_asset_id": raw.get("container_asset_id") or raw.get("parent_asset_id"),
        "archive_format": raw.get("archive_format"),
        "article_id": raw.get("article_id"),
    }


def build_source_manifest(
    *,
    article_id: str,
    inventory: Sequence[Mapping[str, Any]],
    routing: Sequence[Mapping[str, Any]] = (),
) -> dict[str, Any]:
    """Build the source-only manifest consumed by source tools."""
    assets = [asset for raw in inventory if (asset := safe_asset(raw)) is not None]
    identities = [(asset["asset_id"], asset.get("member_path")) for asset in assets]
    if not assets or any(not identity[0] for identity in identities):
        raise SourceError("source leaf identities are empty")
    if len(identities) != len(set(identities)):
        raise SourceError("source leaf identities are duplicated")
    hints = {
        (str(row.get("asset_id") or ""), row.get("member_path")): {
            "route": row.get("route"),
            "targets": list(row.get("materialization_targets") or []),
        }
        for row in routing
        if isinstance(row, Mapping)
    }
    for asset in assets:
        hint = hints.get((asset["asset_id"], asset.get("member_path")))
        if hint is not None:
            asset["navigation_hint"] = hint
    return {
        "schema_version": 1,
        "module": "sources",
        "session_id": f"session::{article_id}::article-analysis",
        "article_id": str(article_id),
        "source_access": "read_only",
        "network_access": False,
        "credential_access": False,
        "assets": assets,
    }


def write_source_manifest(path: Path, manifest: Mapping[str, Any]) -> None:
    _write_json(path, manifest)


__all__ = ["SourceError", "safe_asset", "build_source_manifest", "write_source_manifest"]
