"""Command line entry point for the autonomous Trainer agent."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .agent import TrainerAgent, TrainerAgentConfig


def _read_goal(args: argparse.Namespace, parser: argparse.ArgumentParser) -> str:
    if args.goal and args.goal_file:
        parser.error("use exactly one of --goal and --goal-file")
    if args.goal_file:
        text = args.goal_file.read_text(encoding="utf-8").strip()
        if not text:
            parser.error("--goal-file is empty")
        return text
    if args.goal and args.goal.strip():
        return args.goal.strip()
    parser.error("one of --goal or --goal-file is required")
    return ""


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m pipeline.trainer_agent",
        description="Autonomous Trainer agent for continual TCR-pMHC binding prediction and natural-language experiment dispatch.",
    )
    parser.add_argument("--goal", type=str, help="Natural-language modeling or experiment goal.")
    parser.add_argument("--goal-file", type=Path, help="File containing the natural-language goal.")
    parser.add_argument(
        "--run-root",
        type=Path,
        required=True,
        help="Directory for agent trajectory and delivery artifacts.",
    )
    parser.add_argument(
        "--env-file",
        type=Path,
        default=None,
        help="Optional .env configuration file (defaults to ./.env if present).",
    )
    parser.add_argument(
        "--release-root",
        type=Path,
        help="Default curated release directory (e.g., ./data/release).",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        help="Optional pre-existing trained checkpoint (.pt or run directory).",
    )
    parser.add_argument(
        "--embeddings-root",
        type=Path,
        help="Optional learned pMHC embeddings or score bundle path.",
    )
    parser.add_argument(
        "--shared-workspace",
        "--shared-repo",
        dest="shared_repo",
        type=Path,
        help="Optional shared repository directory for closed-loop handoff.",
    )
    parser.add_argument(
        "--allow-execute",
        action="store_true",
        help="Allow executing validated standalone Trainer CLI commands.",
    )
    parser.add_argument("--max-turns", type=int, default=12, help="Maximum tool-calling turns.")
    parser.add_argument(
        "--asset-root", type=Path, help="Local PLM backbone asset root containing manifest.json."
    )
    parser.add_argument(
        "--tcr-rankings", type=Path, help="Optional precomputed TCR rankings JSONL."
    )
    parser.add_argument(
        "--tool-plugin",
        action="append",
        default=[],
        help="External Python tool plugin path or module[:symbol].",
    )
    parser.add_argument("--resume", action="store_true", help="Resume an existing run-root state.")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.env_file is not None:
        env_file = args.env_file.expanduser()
        if not env_file.is_file():
            parser.error(f"--env-file does not exist: {args.env_file}")
    else:
        env_file = Path(".env") if Path(".env").is_file() else None
    goal = _read_goal(args, parser)
    agent = TrainerAgent(
        TrainerAgentConfig(
            run_root=args.run_root,
            env_file=env_file,
            release_root=args.release_root,
            checkpoint_path=args.checkpoint,
            embeddings_root=args.embeddings_root,
            tcr_rankings_path=args.tcr_rankings,
            asset_root=args.asset_root,
            tool_plugins=tuple(args.tool_plugin or ()),
            shared_repo_root=args.shared_repo,
            allow_execute=args.allow_execute,
            max_turns=args.max_turns,
        )
    )
    result = agent.run(goal, resume=args.resume)
    sys.stdout.write(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    return 0 if result.get("status") == "completed" else 1
