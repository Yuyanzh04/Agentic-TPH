"""CLI entrypoint for the three-agent Agentic-TPH workflow (Curator -> Trainer -> Recommender)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from .workflow import AgenticWorkflow, WorkflowConfig


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m pipeline.workspace",
        description="Run Curator, Trainer, and Recommender across a shared workspace.",
    )
    parser.add_argument(
        "--run-root",
        type=Path,
        required=True,
        help="Output directory for workflow logs and per-agent artifacts.",
    )
    parser.add_argument(
        "--shared-workspace",
        "--shared-repo",
        dest="shared_workspace",
        type=Path,
        help="Shared workspace directory (defaults to <run-root>/shared_workspace).",
    )
    parser.add_argument(
        "--env-file",
        type=Path,
        default=None,
        help="Optional .env configuration file (defaults to ./.env if present).",
    )
    # Curator inputs
    parser.add_argument(
        "--input-files",
        "--paper",
        dest="input_files",
        type=Path,
        nargs="+",
        help="Local article PDF/HTML/XML and supplementary XLSX/CSV/TSV files for Curator.",
    )
    parser.add_argument(
        "--existing-inputs", type=Path, help="Optional article manifest JSONL for Curator."
    )
    parser.add_argument("--doi", help="Optional article DOI when using --input-files.")
    parser.add_argument("--title", help="Optional article title when using --input-files.")
    parser.add_argument(
        "--authors", help="Optional semicolon-separated author names when using --input-files."
    )
    parser.add_argument(
        "--curator-goal", type=str, help="Natural-language goal to run CuratorAgent."
    )
    parser.add_argument(
        "--curator-source-only", action="store_true", help="Run Curator in offline local-file mode."
    )
    parser.add_argument(
        "--curator-run-root", type=Path, help="Existing Curator run directory to ingest."
    )
    parser.add_argument(
        "--release-root", type=Path, help="Existing curated dataset release directory."
    )
    parser.add_argument(
        "--seed-pairs",
        type=Path,
        help="Optional initial curated binding pairs JSON/JSONL to seed SharedWorkspace.",
    )
    parser.add_argument("--skip-curator", action="store_true", help="Skip live Curator execution.")
    # Trainer & Recommender inputs
    parser.add_argument(
        "--checkpoint", type=Path, help="Optional pre-existing trained predictor checkpoint (.pt)."
    )
    parser.add_argument("--asset-root", type=Path, help="Pretrained PLM backbone asset directory.")
    parser.add_argument(
        "--author-histories", type=Path, help="Optional researcher-pMHC histories JSON/JSONL."
    )
    parser.add_argument(
        "--candidate-targets", type=Path, help="Optional candidate pMHC target catalog JSON/JSONL."
    )
    parser.add_argument("--paper-metadata", type=Path, help="Optional paper metadata JSON/JSONL.")
    parser.add_argument("--embeddings", type=Path, help="Optional pMHC embedding archive (.npz).")
    parser.add_argument("--tcr-rankings", type=Path, help="Optional ranked TCR partners JSONL.")
    parser.add_argument(
        "--trainer-goal", type=str, help="Custom natural-language goal for TrainerAgent."
    )
    parser.add_argument(
        "--recommender-goal", type=str, help="Custom natural-language goal for RecommenderAgent."
    )
    parser.add_argument("--skip-trainer", action="store_true", help="Skip TrainerAgent stage.")
    parser.add_argument(
        "--skip-recommender", action="store_true", help="Skip RecommenderAgent stage."
    )
    parser.add_argument(
        "--allow-trainer-execute",
        action="store_true",
        help="Authorize TrainerAgent subprocess execution.",
    )
    parser.add_argument(
        "--tool-plugin",
        action="append",
        default=[],
        help="External @agent_tool Python plugin path or module.",
    )
    parser.add_argument(
        "--allow-send-email", action="store_true", help="Authorize Recommender email dispatch."
    )
    parser.add_argument(
        "--resume", action="store_true", help="Resume an interrupted workflow run-root."
    )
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
    kwargs: dict[str, object] = {
        "run_root": args.run_root,
        "shared_workspace_root": args.shared_workspace,
        "env_file": env_file,
        "input_files": tuple(args.input_files or ()),
        "existing_inputs": args.existing_inputs,
        "doi": args.doi,
        "title": args.title,
        "authors": args.authors,
        "curator_goal": args.curator_goal,
        "curator_source_only": args.curator_source_only,
        "curator_run_root": args.curator_run_root,
        "release_root": args.release_root,
        "seed_pairs_path": args.seed_pairs,
        "skip_curator": args.skip_curator,
        "checkpoint_path": args.checkpoint,
        "asset_root": args.asset_root,
        "author_histories_path": args.author_histories,
        "candidate_targets_path": args.candidate_targets,
        "paper_metadata_path": args.paper_metadata,
        "embeddings_path": args.embeddings,
        "tcr_rankings_path": args.tcr_rankings,
        "skip_trainer": args.skip_trainer,
        "skip_recommender": args.skip_recommender,
        "allow_trainer_execute": args.allow_trainer_execute,
        "tool_plugins": tuple(args.tool_plugin or ()),
        "allow_email_send": args.allow_send_email,
        "resume": args.resume,
    }
    if args.trainer_goal:
        kwargs["trainer_goal"] = args.trainer_goal
    if args.recommender_goal:
        kwargs["recommender_goal"] = args.recommender_goal

    workflow = AgenticWorkflow(WorkflowConfig(**kwargs))  # type: ignore[arg-type]
    result = workflow.run()
    sys.stdout.write(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    return 0 if result.get("status") == "completed" else 1
