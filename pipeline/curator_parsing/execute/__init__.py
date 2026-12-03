"""Independently execute explicitly supplied article code."""

from __future__ import annotations
import json
from pathlib import Path
from ..contracts import ModuleInput, ModuleResult
from .article_runtime import run_article_analysis_code
from .environment import execution_available as execution_available


def run(module_input: ModuleInput, *, kind="code"):
    if kind == "delivery":
        from .delivery import run as export_session

        return export_session(module_input)
    if kind != "code":
        raise ValueError("execute kind must be code or delivery")
    module_input.require("manifest", "code")
    manifest = json.loads(Path(module_input.artifacts["manifest"]).read_text())
    if manifest["article_id"] != module_input.scope.article_id:
        raise ValueError("execution article differs from manifest")
    if module_input.scope.asset_ids:
        manifest["assets"] = [
            a for a in manifest["assets"] if a["asset_id"] in module_input.scope.asset_ids
        ]
        if set(module_input.scope.asset_ids) - {a["asset_id"] for a in manifest["assets"]}:
            raise ValueError("execution scope names an unknown asset")
    output = Path(module_input.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    wall_limit = module_input.budget.wall_seconds
    timeout_seconds = 120 if wall_limit is None else min(wall_limit, 120)
    result = run_article_analysis_code(
        Path(module_input.artifacts["code"]).read_text(),
        manifest=manifest,
        scratch_root=output,
        timeout_seconds=timeout_seconds,
    )
    path = output / "execution_result.json"
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2))
    complete = result["status"] in {"completed", "explored"}
    return ModuleResult(
        "execute",
        module_input.scope,
        "complete" if complete else "failed",
        artifacts={"result": str(path)},
        unresolved=[] if complete else [{"reason": result.get("error") or result["status"]}],
        completed_items=int(complete),
        total_items=1,
    )
