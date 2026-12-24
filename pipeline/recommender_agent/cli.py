"""Command line entry point for the autonomous, continually updating RecommenderAgent."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .agent import RecommenderAgent, RecommenderAgentConfig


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
        prog="python -m pipeline.recommender_agent",
        description="Autonomous Recommender agent for personalized pMHC target recommendation, report generation, and delivery.",
    )
    parser.add_argument(
        "--goal", type=str, help="Natural-language recommendation, update, or delivery goal."
    )
    parser.add_argument("--goal-file", type=Path, help="File containing the natural-language goal.")
    parser.add_argument(
        "--run-root",
        type=Path,
        required=True,
        help="Directory for trajectory, reports, and delivery artifacts.",
    )
    parser.add_argument(
        "--env-file",
        type=Path,
        default=None,
        help="Optional .env configuration file (defaults to ./.env if present).",
    )
    parser.add_argument(
        "--author-histories", type=Path, help="Optional seed author-antigen histories JSON/JSONL."
    )
    parser.add_argument(
        "--candidate-targets",
        type=Path,
        help="Optional seed candidate pMHC target catalog JSON/JSONL.",
    )
    parser.add_argument(
        "--paper-metadata", type=Path, help="Optional primary article metadata JSON/JSONL."
    )
    parser.add_argument(
        "--embeddings", type=Path, help="Optional fine-tuned pMHC embedding archive (.npz/.json)."
    )
    parser.add_argument(
        "--tcr-rankings", type=Path, help="Optional Trainer TCR partner ranking JSONL."
    )
    parser.add_argument(
        "--curator-run-root",
        type=Path,
        help="Optional completed CuratorAgent run directory to incrementally ingest.",
    )
    parser.add_argument(
        "--shared-workspace",
        "--shared-repo",
        dest="shared_repo",
        type=Path,
        help="Shared multi-agent repository directory (`SharedWorkspace`).",
    )
    parser.add_argument(
        "--asset-root",
        type=Path,
        help="Optional PLM backbone asset directory for de novo pMHC embedding and TCR scoring.",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        help="Optional trained predictor checkpoint (.pt) for de novo pMHC TCR ranking.",
    )
    parser.add_argument(
        "--tool-plugin",
        action="append",
        default=[],
        help="External Python module or .py file exposing @agent_tool functions (repeatable).",
    )
    parser.add_argument(
        "--allow-send-email",
        action="store_true",
        help="Authorize live email sending via RECOMMENDER_MAIL_* transport settings.",
    )
    parser.add_argument("--max-turns", type=int, default=16, help="Maximum tool-calling turns.")
    parser.add_argument("--resume", action="store_true", help="Resume an interrupted run-root.")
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
    agent = RecommenderAgent(
        RecommenderAgentConfig(
            run_root=args.run_root,
            env_file=env_file,
            author_histories_path=args.author_histories,
            candidate_targets_path=args.candidate_targets,
            paper_metadata_path=args.paper_metadata,
            embeddings_path=args.embeddings,
            tcr_rankings_path=args.tcr_rankings,
            curator_run_root=args.curator_run_root,
            shared_repo_root=args.shared_repo,
            asset_root=args.asset_root,
            checkpoint_path=args.checkpoint,
            allow_email_send=True if args.allow_send_email else None,
            max_turns=args.max_turns,
            tool_plugins=tuple(args.tool_plugin or ()),
        )
    )
    result = agent.run(goal, resume=args.resume)
    sys.stdout.write(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    return 0 if result.get("status") == "completed" else 1
