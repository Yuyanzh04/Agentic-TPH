"""Local filesystem archival for acquired source files and run artifacts."""

from __future__ import annotations

import datetime as dt
import filecmp
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil

from .agent import _json_write

DEFAULT_PAPERS_ARCHIVE_ROOT = PurePosixPath("./data/curator/literature/papers")
DEFAULT_RUNTIME_ARCHIVE_ROOT = PurePosixPath("./runs/curator-runs")


def _slug(value: object) -> str:
    return re.sub(r"[^a-z0-9._-]+", "_", str(value).lower()).strip("_") or "unknown"


def resolve_cli_archive_roots(args, out: Path, parser) -> None:
    """Default source-only archive roots under the run parent when unset."""
    del parser
    if args.source_only and str(args.archive_root) == str(DEFAULT_PAPERS_ARCHIVE_ROOT):
        args.archive_root = str(out.parent / f"{out.name}_archive" / "papers")
    if args.source_only and str(args.runtime_archive_root) == str(DEFAULT_RUNTIME_ARCHIVE_ROOT):
        args.runtime_archive_root = str(out.parent / f"{out.name}_archive" / "runtime")


def probe_archive_available(archive_root: str) -> bool:
    """Return True when the local archive directory or its nearest existing parent is writable."""
    target = Path(archive_root).expanduser().resolve()
    probe = target
    while not probe.exists():
        probe = probe.parent
    return os.access(probe, os.W_OK)


def _ensure_origin(root: Path, scope_id: str) -> dict:
    origin_path = root / "archive_origin.json"
    if origin_path.is_file():
        return json.loads(origin_path.read_text(encoding="utf-8"))
    origin = {
        "run_root": str(root),
        "task_scope": scope_id,
        "archive_run_id": _slug(scope_id)
        + "-"
        + dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"),
    }
    _json_write(origin_path, origin)
    return origin


def archive_originals(agent, *, archive_root: str = str(DEFAULT_PAPERS_ARCHIVE_ROOT)) -> dict:
    """Copy acquired original source files into a structured local archive directory."""
    root = agent.run_root.resolve()
    target = Path(archive_root).expanduser().resolve()
    target.mkdir(parents=True, exist_ok=True)
    origin = _ensure_origin(root, agent.request.scope.article_id)
    receipts, failures = [], []
    assets = list(agent.acquisition.assets)
    for asset in assets:
        try:
            source = Path(asset["source_path"]).resolve()
            if root not in source.parents or not source.is_file():
                raise ValueError("registered original is missing or outside this Curator run")
            article = asset["original_article"]
            identifier = "doi-" + article["doi"] if article.get("doi") else article["article_id"]
            directory = target / _slug(identifier) / origin["archive_run_id"]
            directory.mkdir(parents=True, exist_ok=True)
            destination = directory / (_slug(asset["asset_id"]) + "-" + source.name)
            if destination.exists():
                if not filecmp.cmp(source, destination, shallow=False):
                    raise ValueError(
                        "archive destination already contains different original bytes"
                    )
            else:
                with source.open("rb") as src, destination.open("xb") as dst:
                    shutil.copyfileobj(src, dst)
            receipts.append(
                {
                    "asset_id": asset["asset_id"],
                    "article_id": article["article_id"],
                    "source_path": str(source),
                    "archive_path": str(destination),
                    "bytes": source.stat().st_size,
                    "source_url": (asset.get("retrieval") or {}).get("requested_url"),
                }
            )
            metadata = {
                "article": article,
                "origin": origin,
                "files": [row for row in receipts if row["article_id"] == article["article_id"]],
            }
            _json_write(directory / "curator_metadata.json", metadata)
        except (OSError, ValueError, RuntimeError) as exc:
            failures.append(
                {"asset_id": asset["asset_id"], "error_type": type(exc).__name__, "error": str(exc)}
            )
    report = {
        "status": "partial" if failures else "complete",
        "file_count": len(receipts),
        "expected_file_count": len(assets),
        "files": receipts,
        "pending": failures,
        "archive_root": str(target),
        "origin": origin,
    }
    _json_write(root / "archive_receipt.json", report)
    return report


def archive_runtime(agent, *, archive_root: str | None = None) -> dict:
    """Copy run reproducibility artifacts into the configured local archive directory."""
    root = agent.run_root.resolve()
    origin = _ensure_origin(root, agent.request.scope.article_id)
    raw_base = archive_root if archive_root is not None else str(DEFAULT_RUNTIME_ARCHIVE_ROOT)
    destination = Path(raw_base).expanduser().resolve() / origin["archive_run_id"]
    destination.mkdir(parents=True, exist_ok=True)
    filenames = {
        "run_manifest.json",
        "run_result.json",
        "article_session.json",
        "source_catalog.json",
        "observed_units.jsonl",
        "records.jsonl",
        "relations.jsonl",
        "delivery_report.json",
        "archive_origin.json",
        "archive_receipt.json",
        "runtime_archive_receipt.json",
        "reading_document.md",
    }
    if agent.task == "recommendation":
        filenames.difference_update({"observed_units.jsonl", "records.jsonl", "relations.jsonl"})
    directories = {
        "inputs",
        "calls",
        "source_work",
        "workspace",
        "collection",
        "normalization",
        "source_verification",
        "delivery",
        "trainer",
        "recommendation",
        "recommendation_sweep",
    }
    selected: list[Path] = []
    for path in root.iterdir():
        if path.name in filenames and path.is_file():
            selected.append(path)
        elif (
            path.name in directories or path.name.startswith("source_verification.partial.")
        ) and path.is_dir():
            selected.extend(p for p in path.rglob("*") if p.is_file() and not p.is_symlink())
    selected.extend(p for p in (root / "acquisition").glob("*.json") if p.is_file())
    report = {
        "status": "complete",
        "archive_path": str(destination),
        "file_count": len(
            {str(p.relative_to(root)) for p in selected} | {"runtime_archive_receipt.json"}
        ),
        "originals": "See archive_receipt.json for separate corpus locations",
    }
    try:
        for src in selected:
            rel = src.relative_to(root)
            dst = destination / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
    except OSError as exc:
        report.update(status="partial", error_type=type(exc).__name__, error=str(exc))
    _json_write(root / "runtime_archive_receipt.json", report)
    for meta_name in ("run_manifest.json", "run_result.json"):
        meta_path = root / meta_name
        if meta_path.is_file():
            value = json.loads(meta_path.read_text(encoding="utf-8"))
            value["runtime_archive"] = report
            if report["status"] != "complete" and value.get("status") == "complete":
                value["status"] = "partial"
            _json_write(meta_path, value)
            if report["status"] == "complete":
                shutil.copy2(meta_path, destination / meta_name)
    if report["status"] == "complete":
        shutil.copy2(
            root / "runtime_archive_receipt.json", destination / "runtime_archive_receipt.json"
        )
    return report
