"""Public source-scoped entry to the persistent article agent."""

from __future__ import annotations
import json
from dataclasses import asdict
from pathlib import Path
from .agent import ArticleAgent
from .contracts import ModuleResult
from .execute.environment import container_shell_available, execution_available


def run(
    module_input,
    *,
    backend,
    goal="",
    allow_execution=None,
    verify_callback=None,
    resume=False,
    focus_unit_ids=None,
):
    """Read supplied sources; optional local review remains an agent-selected tool."""
    if allow_execution is None:
        allow_execution = execution_available()
    manifest = json.loads(Path(module_input.artifacts["manifest"]).read_text())
    allow_shell = bool(
        allow_execution
        and container_shell_available(
            Path(module_input.output_dir),
            [str(asset.get("source_path") or "") for asset in manifest.get("assets", [])],
        )
    )
    agent = ArticleAgent(
        module_input,
        backend,
        goal=goal
        or "Read all supplied article evidence and collect TCR sequences, antigen/peptide-MHC observations, "
        "experimental conditions, continuous values and explicit source relations. Preserve full sequences, "
        "original missing values and evidence gaps; do not infer labels or pairing from co-occurrence. "
        "For manageable original tables collect all relevant rows at once, using collect_table for native "
        "cells. Deliver saved records directly and report unresolved source scope without seeking model approval.",
        allow_execution=allow_execution,
        allow_shell=allow_shell,
        verify_callback=verify_callback,
    )
    if resume:
        agent.resume()
    if focus_unit_ids is not None:
        agent.call("focus_sources", {"unit_ids": list(focus_unit_ids)})
        agent.state["last_result"] = None
        agent.save()
    terminal = (
        agent.state["last_result"]
        if (agent.state.get("last_result") or {}).get("status") == "complete" and agent.can_finish()
        else agent.run()
    )
    root = Path(module_input.output_dir)
    artifacts = {"session": str(agent.path)}
    for name, values in (
        ("units", agent.state["observed"].values()),
        ("records", agent.state["records"].values()),
        ("relations", agent.state["relations"].values()),
        ("reviews", agent.state["reviews"]),
    ):
        path = root / (name + ".jsonl")
        path.write_text(
            "".join(json.dumps(value, ensure_ascii=False, default=str) + "\n" for value in values)
        )
        artifacts[name] = str(path)
    observed_parents = {u["parent_unit_id"] for u in agent.state["observed"].values()}
    terminal["coverage"] = {
        "scope_unit_ids": list(agent.catalog),
        "observed_source_units": [uid for uid in agent.catalog if uid in observed_parents],
        "meaning": "at least one actual observation; not full text or scientific completeness",
    }
    path = root / "reading.json"
    path.write_text(json.dumps(terminal, ensure_ascii=False, indent=2))
    artifacts["reading"] = str(path)
    result = ModuleResult(
        "reading",
        module_input.scope,
        terminal["status"],
        artifacts=artifacts,
        unresolved=terminal.get("unresolved") or [],
        completed_items=sum(uid in observed_parents for uid in agent.catalog),
        total_items=len(agent.catalog),
        calls=list(getattr(backend, "calls", [])),
    )
    (root / "module_result.json").write_text(
        json.dumps(asdict(result), ensure_ascii=False, indent=2, default=str)
    )
    return result
