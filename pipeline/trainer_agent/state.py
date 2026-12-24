"""Workspace state container and CSV reader for the autonomous Trainer agent."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
import gzip
from pathlib import Path
from typing import Any

from pipeline.workspace.store import SharedWorkspace


def _open_csv(path: Path):
    if path.name.endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8", newline="")
    return path.open("r", encoding="utf-8", newline="")


@dataclass
class TrainerWorkspaceState:
    run_root: Path
    default_release_root: Path | None = None
    default_checkpoint_path: Path | None = None
    default_embeddings_root: Path | None = None
    default_tcr_rankings_path: Path | None = None
    default_asset_root: Path | None = None
    shared_repo: SharedWorkspace | None = None
    allow_execute: bool = False
    inspected_releases: list[dict[str, Any]] = field(default_factory=list)
    materialized_workspaces: list[dict[str, Any]] = field(default_factory=list)
    partition_checks: list[dict[str, Any]] = field(default_factory=list)
    dispatches: list[dict[str, Any]] = field(default_factory=list)
    generated_embeddings_path: Path | None = None
    generated_tcr_rankings_path: Path | None = None
    latest_checkpoint_path: Path | None = None
    latest_pair_count: int = 0
    repository_synced: bool = False
    published_artifact_receipt: dict[str, Any] | None = None
    last_embedding_metadata: dict[str, Any] | None = None

    def snapshot(self) -> dict[str, Any]:
        ckpt = self.latest_checkpoint_path or self.default_checkpoint_path
        return {
            "inspected_release_count": len(self.inspected_releases),
            "materialized_workspace_count": len(self.materialized_workspaces),
            "partition_check_count": len(self.partition_checks),
            "dispatch_count": len(self.dispatches),
            "latest_checkpoint_path": str(ckpt) if ckpt else None,
            "generated_embeddings_path": str(self.generated_embeddings_path)
            if self.generated_embeddings_path
            else None,
            "generated_tcr_rankings_path": str(self.generated_tcr_rankings_path)
            if self.generated_tcr_rankings_path
            else None,
            "repository_synced": self.repository_synced,
            "shared_repository_bound": self.shared_repo is not None,
            "allow_execute": self.allow_execute,
        }

    def to_checkpoint_dict(self) -> dict[str, Any]:
        return {
            "inspected_releases": list(self.inspected_releases),
            "materialized_workspaces": list(self.materialized_workspaces),
            "partition_checks": list(self.partition_checks),
            "dispatches": list(self.dispatches),
            "generated_embeddings_path": (
                str(self.generated_embeddings_path) if self.generated_embeddings_path else None
            ),
            "generated_tcr_rankings_path": (
                str(self.generated_tcr_rankings_path) if self.generated_tcr_rankings_path else None
            ),
            "latest_checkpoint_path": (
                str(self.latest_checkpoint_path) if self.latest_checkpoint_path else None
            ),
            "latest_pair_count": int(self.latest_pair_count),
            "repository_synced": bool(self.repository_synced),
            "published_artifact_receipt": (
                dict(self.published_artifact_receipt)
                if isinstance(self.published_artifact_receipt, Mapping)
                else None
            ),
            "last_embedding_metadata": (
                dict(self.last_embedding_metadata)
                if isinstance(self.last_embedding_metadata, Mapping)
                else None
            ),
        }

    def restore_from_checkpoint_dict(self, data: Mapping[str, Any]) -> None:
        self.inspected_releases = [
            dict(x) for x in (data.get("inspected_releases") or []) if isinstance(x, Mapping)
        ]
        self.materialized_workspaces = [
            dict(x) for x in (data.get("materialized_workspaces") or []) if isinstance(x, Mapping)
        ]
        self.partition_checks = [
            dict(x) for x in (data.get("partition_checks") or []) if isinstance(x, Mapping)
        ]
        self.dispatches = [
            dict(x) for x in (data.get("dispatches") or []) if isinstance(x, Mapping)
        ]
        emb_p = data.get("generated_embeddings_path")
        self.generated_embeddings_path = Path(str(emb_p)).expanduser().resolve() if emb_p else None
        tcr_p = data.get("generated_tcr_rankings_path")
        self.generated_tcr_rankings_path = (
            Path(str(tcr_p)).expanduser().resolve() if tcr_p else None
        )
        ckpt_p = data.get("latest_checkpoint_path")
        self.latest_checkpoint_path = Path(str(ckpt_p)).expanduser().resolve() if ckpt_p else None
        self.latest_pair_count = int(data.get("latest_pair_count") or 0)
        self.repository_synced = bool(data.get("repository_synced"))
        raw_receipt = data.get("published_artifact_receipt")
        self.published_artifact_receipt = (
            dict(raw_receipt) if isinstance(raw_receipt, Mapping) else None
        )
        raw_emb_meta = data.get("last_embedding_metadata")
        self.last_embedding_metadata = (
            dict(raw_emb_meta) if isinstance(raw_emb_meta, Mapping) else None
        )
