"""Explicit, independent Curator capability commands."""

from __future__ import annotations
import argparse
import importlib
import json
from dataclasses import asdict
from pathlib import Path
from .contracts import Budget, ModuleInput, Scope
from .execute.environment import execution_available


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "module", choices=("sources", "reading", "vision", "facts", "execute", "verify")
    )
    parser.add_argument("--article-id", required=True)
    parser.add_argument("--artifact", action="append", default=[], metavar="NAME=PATH")
    parser.add_argument("--asset-id", action="append", default=[])
    parser.add_argument("--unit-id", action="append", default=[])
    parser.add_argument("--relation-id", action="append", default=[])
    parser.add_argument("--task-id", action="append", default=[])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--env-file", type=Path)
    parser.add_argument("--mode", choices=("auto", "text_visual", "multimodal"), default="auto")
    parser.add_argument(
        "--model-config", type=Path, help="JSON role bindings with environment key names"
    )
    parser.add_argument("--max-requests", type=int, help="optional physical model-request ceiling")
    parser.add_argument("--max-turns", type=int, help="optional planner-turn ceiling")
    parser.add_argument("--wall-seconds", type=float, help="optional active-runtime ceiling")
    parser.add_argument("--max-output-tokens", type=int, help="optional response-token ceiling")
    parser.add_argument("--goal", default="")
    parser.add_argument("--allow-execution", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--focus-unit-id",
        action="append",
        help="Resume active context at these source units; the full article scope remains unchanged",
    )
    parser.add_argument("--facts-kind", choices=("material", "table"), default="material")
    parser.add_argument("--execution-kind", choices=("code", "delivery"), default="code")
    args = parser.parse_args(argv)
    if args.allow_execution is None:
        args.allow_execution = execution_available()
    artifacts = {}
    for value in args.artifact:
        name, sep, path = value.partition("=")
        if not sep or not name or not path or name in artifacts:
            parser.error("--artifact must be a unique NAME=PATH")
        artifacts[name] = Path(path).expanduser().resolve()
    scope = Scope(
        args.article_id,
        tuple(args.asset_id),
        tuple(args.unit_id),
        tuple(args.relation_id),
        tuple(args.task_id),
    )
    budget = Budget(args.max_requests, args.max_turns, args.wall_seconds, args.max_output_tokens)
    request = ModuleInput(scope, artifacts, args.out.resolve(), budget)
    required = {
        "sources": ("asset_inventory",),
        "reading": ("manifest", "units"),
        "vision": ("units",),
        "facts": ("manifest", "units"),
        "execute": ("manifest", "code"),
        "verify": ("records", "units"),
    }
    if args.module == "execute" and args.execution_kind == "delivery":
        required["execute"] = ("session",)
    request.require(*required[args.module])
    kwargs = {}
    if args.module not in {"sources", "execute"}:
        if args.env_file is None:
            parser.error("--env-file is required for model capabilities")
        from .backend import configured_backend, source_mode

        mode = args.mode
        if mode == "auto":
            units = [
                json.loads(line)
                for line in artifacts["units"].read_text().split("\n")
                if line.strip()
            ]
            selected = [
                u
                for u in units
                if (not scope.unit_ids or u["unit_id"] in scope.unit_ids)
                and (not scope.asset_ids or u["asset_id"] in scope.asset_ids)
            ]
            mode = source_mode(selected)
        kwargs["backend"] = configured_backend(
            env_file=args.env_file,
            mode=mode,
            budget=budget,
            journal_root=request.output_dir / "calls",
            role_config=json.loads(args.model_config.read_text()) if args.model_config else None,
        )
    if args.module == "reading":
        kwargs.update(
            goal=args.goal,
            allow_execution=args.allow_execution,
            resume=args.resume,
            focus_unit_ids=args.focus_unit_id,
        )
    if args.module == "execute":
        kwargs["kind"] = args.execution_kind
    if args.module == "facts":
        kwargs["kind"] = args.facts_kind
    capability = importlib.import_module("." + args.module, __package__)
    result = capability.run(request, **kwargs)
    request.output_dir.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(asdict(result), ensure_ascii=False, indent=2, default=str)
    (request.output_dir / "module_result.json").write_text(payload + "\n")
    print(payload)
    return 0 if result.status == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
