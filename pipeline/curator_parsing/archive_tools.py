"""Agent-invoked archive opening, registration and explicit failure feedback."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

from .contracts import ModuleInput, Scope
from .sources.file_tools import ArticleScopedFileTools
from .sources.inventory import inventory_article
from .sources.service import run as materialize


def _rows(path):
    return [json.loads(line) for line in Path(path).read_text().split("\n") if line]


def unzip_source(agent, unit_id):
    """Open only the archive selected by the agent; never silently skip a failure."""
    parent = agent.catalog[unit_id]
    if parent.get("unit_type") != "archive":
        raise ValueError("unzip_source requires an archive catalog unit")
    receipts = agent.state.setdefault("archive_attempts", {})
    if unit_id in receipts:
        return receipts[unit_id]
    root = agent.root / "archives" / str(len(receipts) + 1)
    root.mkdir(parents=True, exist_ok=True)
    asset = next(a for a in agent.manifest["assets"] if a["asset_id"] == parent["asset_id"])
    request = {
        "article": {"article_id": agent.request.scope.article_id},
        "asset_roots": [asset.get("asset_root_path") or str(Path(asset["source_path"]).parent)],
        "assets": [asset],
    }
    errors, children, new_assets, skipped = [], [], [], []
    try:
        inventory_article(
            input_workspace=root,
            manifest=request,
            output_root=root / "inventory",
            expand_archives=True,
        )
        result = materialize(
            ModuleInput(
                Scope(agent.request.scope.article_id),
                {"asset_inventory": root / "inventory/asset_inventory.jsonl"},
                root / "sources",
                agent.request.budget,
            )
        )
        errors = result.unresolved
        children = _rows(result.artifacts["units"])
        new_assets = json.loads(Path(result.artifacts["manifest"]).read_text())["assets"]
        skipped = _rows(result.artifacts["skipped"])
        # The selected container itself failing is feedback for the agent, not a host skip.
        errors.extend(
            {"reason": item["reason"], "asset_id": item["asset_id"]}
            for item in skipped
            if item.get("asset_id") == parent["asset_id"]
            and item.get("member_path") == parent["locator"].get("member_path")
        )
    except (zipfile.BadZipFile, OSError, ValueError, EOFError) as exc:
        errors = [{"reason": "archive_open_failed", "error": f"{type(exc).__name__}: {exc}"}]
    existing = {(a["asset_id"], a.get("member_path")) for a in agent.manifest["assets"]}
    new_assets = [a for a in new_assets if (a["asset_id"], a.get("member_path")) not in existing]
    if asset.get("original_article"):
        for item in [*new_assets, *children]:
            item["original_article"] = asset["original_article"]
            item["locator"] = {
                **item.get("locator", {}),
                "original_article": asset["original_article"],
            }
    agent.manifest["assets"].extend(new_assets)
    agent.state.setdefault("expanded_assets", []).extend(new_assets)
    agent.state.setdefault("expanded_catalog", {}).update({u["unit_id"]: u for u in children})
    agent.catalog.update({u["unit_id"]: u for u in children})
    agent.files = ArticleScopedFileTools(
        agent.manifest,
        article_id=agent.request.scope.article_id,
        temp_root=agent.root / "source_work",
    )
    agent.refresh_definitions()
    # Later source verification and execution consume the same expanded declarations.
    Path(agent.request.artifacts["manifest"]).write_text(
        json.dumps(agent.manifest, ensure_ascii=False, indent=2)
    )
    evidence = agent.register(
        parent,
        "archive_result",
        parent["locator"],
        errors=errors,
        skipped=skipped,
        child_unit_ids=[u["unit_id"] for u in children],
    )
    if not errors:
        agent.state["source_assessments"][unit_id] = {
            "disposition": "expanded",
            "decision_by": "article_agent_tool_call",
            "evidence_ids": [evidence["unit_id"]],
            "reason": "Archive opened; child sources have independent coverage.",
        }
    receipt = {
        "status": "read_failed" if errors else "expanded",
        "unit": evidence,
        "sources": children,
        "errors": errors,
        "skipped": skipped,
        "next_action": "Read the registered children. If extraction failed, explicitly assess the archive as skipped using this evidence; continue with other sources.",
    }
    receipts[unit_id] = receipt
    agent.save()
    return receipt
