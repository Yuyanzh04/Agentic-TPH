"""Command line entry point for the unified autonomous Curator agent."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import signal
from pathlib import Path

from pipeline.curator_parsing.contracts import Budget, ModuleInput, Scope
from pipeline.curator_parsing.backend import BudgetLedger

from .agent import (
    CuratorAgent,
    build_curator_backend,
    execution_available,
    resolve_cdp_url,
    resolve_curator_main_role,
    resolve_curator_visual_role,
)
import importlib.util

from .archive import (
    DEFAULT_PAPERS_ARCHIVE_ROOT,
    DEFAULT_RUNTIME_ARCHIVE_ROOT,
    probe_archive_available,
    resolve_cli_archive_roots,
)

_HAS_BROWSER_ACQUISITION = (
    importlib.util.find_spec("connectors.literature_acquisition.browser") is not None
)


RUN_LIMIT_FIELDS = ("max_requests", "max_turns", "wall_seconds", "max_output_tokens")


def _read_env_file_value(env_file: Path, key: str) -> str | None:
    if not env_file.is_file():
        return None
    try:
        from dotenv import dotenv_values

        return dotenv_values(env_file).get(key)
    except ImportError:
        for raw in env_file.read_text(encoding="utf-8", errors="replace").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            if k.strip() == key:
                return v.strip().strip("\"'")
        return None


def _recommendation_review_mode(env_file: Path, explicit: str | None = None) -> str:
    """Resolve the selected run's recommendation policy without loading credentials."""
    file_mode = _read_env_file_value(env_file, "CURATOR_RECOMMENDATION_REVIEW_MODE")
    value = (
        str(
            explicit
            or os.environ.get("CURATOR_RECOMMENDATION_REVIEW_MODE")
            or file_mode
            or "targeted"
        )
        .strip()
        .lower()
    )
    if value not in {"targeted", "diagnostic"}:
        raise ValueError("CURATOR_RECOMMENDATION_REVIEW_MODE must be targeted or diagnostic")
    return value


def _reading_batch_mode(env_file: Path, explicit: str | None = None) -> str:
    """Resolve optional working-document extraction; direct source reads are default."""
    file_mode = _read_env_file_value(env_file, "CURATOR_READING_BATCH_MODE")
    value = (
        str(explicit or os.environ.get("CURATOR_READING_BATCH_MODE") or file_mode or "direct")
        .strip()
        .lower()
    )
    if value not in {"direct", "diagnostic"}:
        raise ValueError("CURATOR_READING_BATCH_MODE must be direct or diagnostic")
    return value


def _goal(args: argparse.Namespace, parser: argparse.ArgumentParser) -> str:
    if args.goal and args.goal_file:
        parser.error("use exactly one of --goal and --goal-file")
    if args.goal_file:
        try:
            value = args.goal_file.read_text(encoding="utf-8").strip()
        except OSError as exc:
            parser.error(f"cannot read --goal-file: {exc}")
        if not value:
            parser.error("--goal-file is empty")
        return value
    if args.goal:
        return args.goal.strip()
    parser.error("one of --goal or --goal-file is required")
    return ""


def _save_interrupted_result(out: Path, *, status: str, error_type: str, error: str) -> None:
    """Mark the run result incomplete while preserving previously saved fields."""
    path = out / "run_result.json"
    if path.exists():
        try:
            content = path.read_text(encoding="utf-8")
        except OSError as exc:
            raise OSError(f"cannot read prior run result {path}: {exc}") from exc
        try:
            payload = json.loads(content)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{exc.lineno}: invalid run result JSON: {exc}") from exc
        if not isinstance(payload, dict):
            raise ValueError(f"{path}: run result must be a JSON object")
    else:
        payload = {}
    payload.update(
        status=status,
        execution_status=status,
        runtime_error={"type": error_type, "message": error},
    )
    if "collection_status" not in payload:
        payload["collection_status"] = "partial" if status == "interrupted" else "failed"
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _load_existing_inputs(path: Path) -> list[dict]:
    """Read a trusted fixed identity list without creating or changing inputs."""
    from pipeline.curator_parsing.acquisition_tools import _stable_id

    rows, seen = [], set()
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict) or not isinstance(value.get("article"), dict):
                raise ValueError(f"{path}:{number}: article metadata object is required")
            article = dict(value["article"])
            identity = _stable_id(article) or str(article.get("stable_id") or "").strip()
            if not identity or identity in seen:
                raise ValueError(f"{path}:{number}: missing or duplicate selected article identity")
            seen.add(identity)
            article["stable_id"] = identity
            article["article_id"] = identity
            row = {**value, "article": article}
            if row.get("source_path") is not None:
                source = Path(row["source_path"]).expanduser().resolve()
                if not source.is_file():
                    raise ValueError(f"{path}:{number}: existing main-body file is missing")
                row["source_path"] = str(source)
            if "source_files" in row:
                source_files = row["source_files"]
                if not isinstance(source_files, list) or not source_files:
                    raise ValueError(f"{path}:{number}: source_files must be a non-empty list")
                normalized_files, asset_ids = [], set()
                for asset_number, source_file in enumerate(source_files, 1):
                    if not isinstance(source_file, dict):
                        raise ValueError(
                            f"{path}:{number}: source_files[{asset_number}] must be an object"
                        )
                    asset_id = str(source_file.get("asset_id") or "").strip()
                    role = str(source_file.get("role") or "").strip().casefold()
                    if not asset_id or asset_id in asset_ids:
                        raise ValueError(
                            f"{path}:{number}: source asset IDs must be present and unique"
                        )
                    if role not in {"article", "supplementary"}:
                        raise ValueError(f"{path}:{number}: unsupported fixed source role {role!r}")
                    asset_ids.add(asset_id)
                    source = Path(str(source_file.get("path") or "")).expanduser()
                    if source.is_symlink():
                        raise ValueError(f"{path}:{number}: fixed source must be a regular file")
                    try:
                        source = source.resolve(strict=True)
                    except (OSError, ValueError) as exc:
                        raise ValueError(f"{path}:{number}: fixed source file is missing") from exc
                    if not source.is_file():
                        raise ValueError(f"{path}:{number}: fixed source must be a regular file")
                    expected_bytes = source_file.get("bytes")
                    if expected_bytes is not None and int(expected_bytes) != source.stat().st_size:
                        raise ValueError(f"{path}:{number}: fixed source size does not match")
                    normalized_files.append(
                        {**source_file, "asset_id": asset_id, "role": role, "path": str(source)}
                    )
                row["source_files"] = normalized_files
            rows.append(row)
    if not rows:
        raise ValueError("existing-inputs is empty")
    return rows


def _validate_parse_only_inputs(rows: list[dict]) -> None:
    """Require a fixed article body for every article before parse-only execution."""
    missing = []
    for row in rows:
        has_source_path = bool(row.get("source_path"))
        source_files = row.get("source_files")
        has_article_file = isinstance(source_files, list) and any(
            isinstance(source, dict) and str(source.get("role") or "").casefold() == "article"
            for source in source_files
        )
        if not has_source_path and not has_article_file:
            article = row.get("article") if isinstance(row.get("article"), dict) else {}
            missing.append(str(article.get("stable_id") or article.get("article_id") or "unknown"))
    if missing:
        raise ValueError(
            "--parse-only requires fixed article main-body files; missing for " + ", ".join(missing)
        )


def _execute_recommendation(agent, *, parse_only: bool, update_model_config: bool = False):
    if not parse_only:
        return agent.run()
    import inspect
    from .recommendation import run_recommendation

    rec_kwargs = (
        {"allow_confirmed_model_alias_cache_migration": update_model_config}
        if "allow_confirmed_model_alias_cache_migration"
        in inspect.signature(run_recommendation).parameters
        else {}
    )
    result = run_recommendation(agent, **rec_kwargs)
    agent.state["last_result"] = result
    agent.state["acquisition_pending"] = agent._pending_from_acquisition()
    agent.save()
    return result


def _bind_existing_inputs(agent, rows: list[dict]) -> None:
    """Select fixed articles and import real assets through the Curator owner."""
    if agent.task not in {"trainer", "recommendation"}:
        raise ValueError("existing-inputs requires a supported Curator task")
    acquisition = agent.acquisition
    articles = [row["article"] for row in rows]
    # Older acquisition state keyed selected rows by raw article_id on reload,
    # while caps use typed canonical IDs. Rebind only these explicitly selected
    # identical articles; retain the mother key in the trusted input/provenance.
    from pipeline.curator_parsing.acquisition_tools import _stable_id

    selected = getattr(acquisition, "_articles", {})
    for article in articles:
        identity = _stable_id(article)
        for saved_key, saved in list(selected.items()):
            if saved_key != identity and _stable_id(saved) == identity:
                selected[identity] = {**selected.pop(saved_key), **selected.get(identity, {})}
    acquisition._remember_candidates(articles)
    for article in articles:
        acquisition._ensure_article_cap(article)
    acquisition._persist()
    for row in rows:
        article = row["article"]
        if article.get("study_type") in {"review", "pure_prediction", "other"}:
            continue
        if row.get("source_path"):
            from pipeline.curator_parsing.acquisition_tools import AcquisitionToolError

            try:
                acquisition.import_existing_main_body(
                    row["source_path"],
                    original_article=article,
                    source_url=row.get("source_url"),
                    provenance=row.get("provenance"),
                )
            except AcquisitionToolError as exc:
                agent.state.setdefault("existing_input_failures", []).append(
                    {
                        "article_id": article["stable_id"],
                        "source_path": row["source_path"],
                        "error_type": type(exc).__name__,
                        "error": str(exc),
                    }
                )
        for source_file in row.get("source_files", []):
            from pipeline.curator_parsing.acquisition_tools import AcquisitionToolError

            provenance = {
                "kind": "fixed_corpus_manifest",
                "asset_id": source_file["asset_id"],
                "role": source_file["role"],
                "format": source_file.get("format"),
                "version": source_file.get("version"),
                "bytes": source_file.get("bytes"),
                "nas_path": source_file.get("nas_path"),
            }
            for field in ("identity_status", "identity_evidence", "body_manifest_path"):
                if source_file.get(field) is not None:
                    provenance[field] = source_file[field]
            try:
                if source_file["role"] == "article":
                    acquisition.import_existing_main_body(
                        source_file["path"],
                        original_article=article,
                        provenance=provenance,
                    )
                else:
                    acquisition.import_existing_asset(
                        source_file["path"],
                        original_article=article,
                        asset_id=source_file["asset_id"],
                        role=source_file["role"],
                        source_format=source_file.get("format"),
                        version=source_file.get("version"),
                        expected_bytes=source_file.get("bytes"),
                        nas_path=source_file.get("nas_path"),
                    )
            except AcquisitionToolError as exc:
                agent.state.setdefault("existing_input_failures", []).append(
                    {
                        "article_id": article["stable_id"],
                        "asset_id": source_file["asset_id"],
                        "error_type": type(exc).__name__,
                        "error": str(exc),
                    }
                )
    agent.state["selected_article_ids"] = [article["stable_id"] for article in articles]
    agent.save()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run one unified Curator agent. It starts with an empty source scope and "
            "lets the configured main planner choose acquisition and reading tools."
        ),
        epilog="Provide exactly one of --goal or --goal-file.",
    )
    goal = parser.add_mutually_exclusive_group(required=False)
    goal.add_argument("--goal", help="required user goal for this collection run")
    goal.add_argument("--goal-file", type=Path, help="file containing the required user goal")
    parser.add_argument("--task", choices=("trainer", "recommendation"), default="trainer")
    parser.add_argument(
        "--source-only",
        action="store_true",
        help="restrict this run to the supplied fixed source files; requires --existing-inputs",
    )
    parser.add_argument(
        "--recommendation-review-mode",
        choices=("targeted", "diagnostic"),
        default=None,
        help="Recommendation defaults to targeted direct reading; diagnostic explicitly enables additional model verification.",
    )
    parser.add_argument(
        "--reading-batch-mode",
        choices=("direct", "diagnostic"),
        default=None,
        help="direct reads and extracts source evidence in one pass; diagnostic enables automatic reading-document and batch-extraction calls",
    )
    parser.add_argument(
        "--parse-only",
        action="store_true",
        help="recommendation only: parse fixed existing main-body files without acquisition or external contact discovery",
    )
    parser.add_argument("--out", "--run-root", dest="out", type=Path, required=True)
    parser.add_argument(
        "--env-file",
        type=Path,
        default=None,
        help="optional .env file path; defaults to ./.env if present",
    )
    parser.add_argument("--max-requests", type=int, help="optional physical model-request ceiling")
    parser.add_argument("--max-turns", type=int, help="optional planner-turn ceiling")
    parser.add_argument("--wall-seconds", type=float, help="optional active-runtime ceiling")
    parser.add_argument("--max-articles", type=int, default=2)
    parser.add_argument(
        "--max-output-tokens",
        type=int,
        help="optional response-token ceiling; omitted uses the configured provider capability/default",
    )
    parser.add_argument("--task-id")
    parser.add_argument("--public-refs", type=Path)
    parser.add_argument(
        "--shared-workspace",
        "--shared-repo",
        dest="shared_repo",
        type=Path,
        help="Optional SharedWorkspace root to publish curated outputs into.",
    )
    parser.add_argument(
        "--existing-inputs",
        type=Path,
        help="Trusted JSONL of fixed selected articles and optional existing main-body files; no discovery expansion.",
    )
    parser.add_argument(
        "--input-files",
        "--paper",
        dest="input_files",
        nargs="+",
        type=Path,
        help="One or more local article/supplementary files (PDF, HTML, XML, XLSX, CSV, TSV) to parse directly without writing a JSONL manifest.",
    )
    parser.add_argument(
        "--doi",
        type=str,
        help="Optional DOI for --input-files (e.g. 10.1038/s41590-025-00001-1).",
    )
    parser.add_argument(
        "--title",
        type=str,
        help="Optional article title for --input-files.",
    )
    parser.add_argument(
        "--authors",
        type=str,
        help="Optional semicolon- or comma-separated author names for --input-files.",
    )
    parser.add_argument("--rules", type=Path)
    parser.add_argument(
        "--archive-root",
        dest="archive_root",
        default=str(DEFAULT_PAPERS_ARCHIVE_ROOT),
        help="directory for archiving acquired original source files",
    )
    parser.add_argument(
        "--runtime-archive-root",
        default=str(DEFAULT_RUNTIME_ARCHIVE_ROOT),
        help="directory for archiving this run's reproducibility artifacts",
    )
    _has_browser = _HAS_BROWSER_ACQUISITION
    if _has_browser:
        parser.add_argument(
            "--defer-archive",
            action="store_true",
            help="source-only benchmark mode: leave corpus and runtime archival to the host finalizer",
        )
        parser.add_argument("--cdp-url")
        parser.add_argument(
            "--acquisition-route",
            choices=("http_first", "browser_first"),
            help="trusted acquisition route policy; defaults to http_first, preserved on resume",
        )
    parser.add_argument(
        "--budget-ledger",
        "--shared-budget-ledger",
        dest="budget_ledger",
        type=Path,
        help="optional host-wide JSON ledger for atomic physical-request reservations",
    )
    parser.add_argument(
        "--shared-max-requests",
        type=int,
        help="total physical request ceiling of the shared ledger",
    )
    parser.add_argument(
        "--preflight",
        action="store_true",
        help="check configuration and dependencies without a model request or creating a run",
    )
    parser.add_argument("--resume", action="store_true")
    if _has_browser:
        parser.add_argument(
            "--browser-recovery-article",
            help="on resume, article ID whose browser condition was actually repaired",
        )
        parser.add_argument(
            "--browser-recovery-condition",
            choices=(
                "authentication_completed",
                "browser_session_changed",
                "cdp_restored",
                "network_restored",
            ),
            help="trusted caller confirmation; permits one affected browser retry, not a model tool argument",
        )
    parser.add_argument(
        "--update-model-config",
        action="store_true",
        help="on --resume, explicitly accept a changed configuration.model",
    )
    parser.add_argument(
        "--review-feedback-file",
        type=Path,
        help="on --resume, reopen the saved session with trusted user review feedback",
    )
    parser.add_argument(
        "--extend-request-budget",
        action="store_true",
        help="on --resume, raise explicitly supplied request, turn, or wall limits",
    )
    parser.add_argument(
        "--clear-run-limits",
        action="store_true",
        help="on --resume, explicitly remove saved request, turn, wall-time, and output-token limits",
    )
    parser.add_argument(
        "--tool-plugin",
        action="append",
        default=[],
        help="external Python module or .py file exposing @agent_tool functions (repeatable)",
    )
    parser.add_argument(
        "--allow-execution",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="allow ArticleAgent workspace execution; default probes the host Landlock/seccomp capability",
    )
    return parser


def _rows_from_input_files(
    files: list[Path],
    *,
    doi: str | None = None,
    title: str | None = None,
    authors: str | None = None,
) -> list[dict]:
    from pipeline.curator_parsing.acquisition_tools import _stable_id

    resolved: list[Path] = []
    for raw_f in files:
        p = Path(raw_f).expanduser()
        if p.is_symlink():
            raise ValueError(f"input file must be a regular file, not symlink: {p}")
        p = p.resolve(strict=True)
        if not p.is_file():
            raise ValueError(f"input file is not a regular file: {p}")
        resolved.append(p)
    if not resolved:
        raise ValueError("--input-files cannot be empty")

    body_exts = {".pdf", ".html", ".htm", ".xml", ".nxml", ".jats", ".txt", ".md"}
    main_file: Path | None = None
    supp_files: list[Path] = []
    for p in resolved:
        if main_file is None and p.suffix.lower() in body_exts:
            main_file = p
        else:
            supp_files.append(p)

    anchor_stem = (main_file or resolved[0]).stem
    clean_doi = str(doi or "").strip()
    if clean_doi.lower().startswith("doi:"):
        clean_doi = clean_doi[4:].strip()
    raw_id = f"DOI:{clean_doi}" if clean_doi else f"DOI:10.0000/local.{anchor_stem}"
    author_list = [{"name": a.strip()} for a in re.split(r"[;,]", str(authors or "")) if a.strip()]
    article_obj: dict = {
        "article_id": raw_id,
        "title": str(title or anchor_stem).strip(),
        **({"authors": author_list} if author_list else {}),
    }
    if clean_doi:
        article_obj["doi"] = clean_doi
    else:
        article_obj["doi"] = f"10.0000/local.{anchor_stem}"
    identity = _stable_id(article_obj) or raw_id
    article_obj["stable_id"] = identity
    article_obj["article_id"] = identity

    row: dict = {"article": article_obj}
    if main_file is not None:
        row["source_path"] = str(main_file)
    if supp_files:
        row["source_files"] = [
            {
                "asset_id": f"supp_{idx:02d}_{sp.stem[:32]}",
                "role": "supplementary",
                "path": str(sp),
            }
            for idx, sp in enumerate(supp_files, start=1)
        ]
    return [row]


def _validate_source_only_arguments(args, parser) -> None:
    if getattr(args, "input_files", None) and getattr(args, "existing_inputs", None):
        parser.error("use either --input-files or --existing-inputs, not both")
    if getattr(args, "input_files", None) and not getattr(args, "resume", False):
        args.source_only = True
    if not getattr(args, "source_only", False):
        return
    if (
        getattr(args, "existing_inputs", None) is None
        and not getattr(args, "input_files", None)
        and not getattr(args, "resume", False)
    ):
        parser.error("--source-only requires --existing-inputs or --input-files")
    if getattr(args, "public_refs", None) is not None:
        parser.error("--source-only cannot be combined with --public-refs")


def _read_json(path: Path, parser: argparse.ArgumentParser, label: str) -> dict:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        parser.error(f"cannot load {label}: {path}: {exc}")
    if not isinstance(value, dict):
        parser.error(f"{label} must be a JSON object: {path}")
    return value


def _read_review_feedback(path: Path, parser: argparse.ArgumentParser) -> str:
    try:
        feedback = path.read_text(encoding="utf-8").strip()
    except (OSError, UnicodeError) as exc:
        parser.error(f"cannot read --review-feedback-file: {path}: {exc}")
    if not feedback:
        parser.error(f"--review-feedback-file is empty: {path}")
    return feedback


def _model_configuration(env_file: Path) -> dict:
    role = resolve_curator_main_role(env_file=env_file)
    from urllib.parse import urlsplit

    configuration = {
        "provider": getattr(role, "provider", getattr(role.client, "source", "configured_llm")),
        "model": role.client.model,
        "api_host": urlsplit(role.client.api_base).hostname,
        "timeout_seconds": role.client.timeout,
        "tool_mode": role.tool_mode,
        "structured_output_mode": role.structured_output_mode,
        "options": role.options,
        "temperature_mode": role.temperature_mode,
        "image_input": role.image_input,
    }
    visual = resolve_curator_visual_role(env_file=env_file, main_role=role)
    if visual is not role:
        configuration["visual_reader"] = {
            "provider": getattr(
                visual, "provider", getattr(visual.client, "source", "configured_llm")
            ),
            "model": visual.client.model,
            "api_host": urlsplit(visual.client.api_base).hostname,
            "timeout_seconds": visual.client.timeout,
            "tool_mode": visual.tool_mode,
            "structured_output_mode": visual.structured_output_mode,
            "options": visual.options,
            "temperature_mode": visual.temperature_mode,
            "image_input": visual.image_input,
            "output_capacity": visual.output_capacity,
        }
    return configuration


def _configuration(
    *,
    args,
    goal: str,
    task_id: str,
    env_file: Path,
    cdp_url: str,
    allow_execution: bool,
    budget_ledger: Path | None,
) -> dict:
    return {
        "task_id": task_id,
        "task": args.task,
        "source_only": bool(getattr(args, "source_only", False)),
        "recommendation_execution_policy": (
            "parse_only" if getattr(args, "parse_only", False) else "native"
        ),
        "recommendation_review_mode": (
            getattr(args, "recommendation_review_mode", None) or "targeted"
        )
        if args.task == "recommendation"
        else None,
        "reading_batch_mode": getattr(args, "reading_batch_mode", None) or "direct",
        "goal": goal,
        "public_refs": str(args.public_refs.resolve()) if args.public_refs else None,
        "existing_inputs": str(args.existing_inputs.resolve())
        if getattr(args, "existing_inputs", None)
        else None,
        "rules": str(args.rules.resolve()) if args.rules else None,
        "archive_root": args.archive_root,
        "model": _model_configuration(env_file),
        "shared_max_requests": args.shared_max_requests,
        "env_file": str(env_file),
        "max_requests": args.max_requests,
        "max_turns": args.max_turns,
        "wall_seconds": args.wall_seconds,
        "max_output_tokens": args.max_output_tokens,
        "max_articles": int(args.max_articles),
        **(
            {
                "cdp_url": cdp_url,
                "acquisition_route": getattr(args, "acquisition_route", None) or "http_first",
            }
            if _HAS_BROWSER_ACQUISITION
            else {}
        ),
        "allow_execution": bool(allow_execution),
        "budget_ledger": str(budget_ledger) if budget_ledger is not None else None,
    }


def _validate_ledger_limit(*, parser, budget_ledger: Path | None, max_requests: int) -> None:
    if budget_ledger is None or not budget_ledger.is_file():
        return
    payload = _read_json(budget_ledger, parser, "shared budget ledger")
    if int(payload.get("max_requests", 0)) != int(max_requests):
        parser.error(
            "shared budget ledger max_requests differs from --shared-max-requests: "
            f"ledger={payload.get('max_requests')!r}, requested={max_requests}"
        )


def _validate_resume(
    *,
    parser,
    out: Path,
    goal: str,
    args,
    env_file: Path,
    cdp_url: str,
    allow_execution: bool,
    budget_ledger: Path | None,
) -> tuple[dict, str, ModuleInput, float]:
    """Load the existing run without creating replacement input files."""
    manifest_path = out / "run_manifest.json"
    session_path = out / "article_session.json"
    if not manifest_path.is_file():
        parser.error(f"resume requires an existing manifest: {manifest_path}")
    if not session_path.is_file():
        parser.error(f"resume requires an existing session: {session_path}")
    manifest = _read_json(manifest_path, parser, "run manifest")
    session = _read_json(session_path, parser, "article session")
    if manifest.get("architecture") != "unified_curator_agent":
        parser.error("resume requires a unified Curator run manifest")
    scope = session.get("scope")
    task_id = str(scope.get("article_id") or "") if isinstance(scope, dict) else ""
    if not task_id:
        parser.error("resume session has no article scope")
    if args.task_id and args.task_id != task_id:
        parser.error("resumed task ID differs; use a new output directory")
    saved_goal = str(manifest.get("goal") or "")
    if (
        not saved_goal
        or saved_goal != goal
        or not isinstance(session.get("goal"), str)
        or session["goal"] != goal
    ):
        parser.error("resumed goal differs; use a new output directory")
    saved_config = manifest.get("configuration")
    if not isinstance(saved_config, dict):
        parser.error("resume manifest lacks configuration; cannot safely validate the run")
    if (
        manifest.get("task") != args.task
        or saved_config.get("task") != args.task
        or session.get("task") != args.task
    ):
        parser.error("resumed task differs or is undeclared; use a new output directory")
    budget_fields = RUN_LIMIT_FIELDS
    if any(name not in saved_config for name in budget_fields[:3]):
        parser.error("resume manifest lacks saved request, turn, or wall limits")
    try:
        saved_limits = {
            "max_requests": None
            if saved_config["max_requests"] is None
            else int(saved_config["max_requests"]),
            "max_turns": None
            if saved_config["max_turns"] is None
            else int(saved_config["max_turns"]),
            "wall_seconds": None
            if saved_config["wall_seconds"] is None
            else float(saved_config["wall_seconds"]),
            "max_output_tokens": (
                None
                if saved_config.get("max_output_tokens") is None
                else int(saved_config["max_output_tokens"])
            ),
        }
    except (TypeError, ValueError):
        parser.error("resume manifest contains invalid saved budget limits")
    clear_run_limits = bool(getattr(args, "clear_run_limits", False))
    if args.extend_request_budget and clear_run_limits:
        parser.error("--extend-request-budget and --clear-run-limits cannot be combined")
    if args.extend_request_budget or clear_run_limits:
        if budget_ledger is not None:
            parser.error("saved run limits cannot be changed with a shared budget ledger")
    if clear_run_limits:
        if any(getattr(args, name, None) is not None for name in budget_fields):
            parser.error("--clear-run-limits cannot be combined with explicit limit values")
        for name in budget_fields:
            setattr(args, name, None)
    elif args.extend_request_budget:
        for name in budget_fields:
            if getattr(args, name) is None:
                setattr(args, name, saved_limits[name])
        requested_limits = {
            "max_requests": args.max_requests,
            "max_turns": args.max_turns,
            "wall_seconds": args.wall_seconds,
        }
        if any(
            (old is None and new is not None) or (old is not None and new is not None and new < old)
            for name, new in requested_limits.items()
            for old in (saved_limits[name],)
        ):
            parser.error("--extend-request-budget cannot decrease a saved limit")
        if all(requested_limits[name] == saved_limits[name] for name in requested_limits):
            parser.error(
                "--extend-request-budget requires a request, turn, or wall limit to increase"
            )
    else:
        for name in budget_fields:
            if getattr(args, name) is None:
                setattr(args, name, saved_limits[name])
    saved_route = saved_config.get("acquisition_route", "http_first")
    if getattr(args, "acquisition_route", None) is None:
        args.acquisition_route = saved_route
    saved_config.setdefault("acquisition_route", "http_first")
    ignored = set()
    if args.extend_request_budget:
        ignored.update({"max_requests", "max_turns", "wall_seconds"})
    if clear_run_limits:
        ignored.update(budget_fields)
    current = _configuration(
        args=args,
        goal=goal,
        task_id=task_id,
        env_file=env_file,
        cdp_url=cdp_url,
        allow_execution=allow_execution,
        budget_ledger=budget_ledger,
    )
    if args.existing_inputs is None and saved_config.get("existing_inputs"):
        current["existing_inputs"] = saved_config["existing_inputs"]
    if getattr(args, "update_model_config", False):
        # This explicit opt-in permits switching the configured provider route,
        # while all task/input/budget/browser settings remain strict.
        ignored.update({"model", "env_file"})
    if "recommendation_execution_policy" not in saved_config:
        # Legacy fixed-input runs may be explicitly resumed under the current
        # parse-only policy; the selected article identity remains unchanged.
        ignored.add("recommendation_execution_policy")
    # Reading policy is a runtime choice, not a change of article/model identity.
    # Saved scientific records retain their own scope and provenance.
    ignored.add("recommendation_review_mode")
    ignored.add("reading_batch_mode")
    compared = {key: value for key, value in current.items() if key not in ignored}
    mismatches = [key for key, value in compared.items() if saved_config.get(key) != value]
    if mismatches:
        parser.error("resume configuration differs: " + ", ".join(mismatches))
    input_root = out / "inputs"
    manifest_input = input_root / "manifest.json"
    units_input = input_root / "units.jsonl"
    calls_root = out / "calls"
    for required in (manifest_input, units_input, calls_root, calls_root / "budget_state.json"):
        if not required.exists():
            parser.error(f"resume requires existing state file: {required}")
    if budget_ledger is not None and not budget_ledger.is_file():
        parser.error(f"resume requires existing shared budget ledger: {budget_ledger}")
    request = ModuleInput(
        Scope(task_id),
        {"manifest": manifest_input, "units": units_input},
        out,
        Budget(
            max_requests=args.max_requests,
            max_turns=args.max_turns,
            wall_seconds=args.wall_seconds,
            max_output_tokens=args.max_output_tokens,
        ),
    )
    timing = session.get("timing") or {}
    prior_active = float(timing.get("active_elapsed_seconds", 0.0) or 0.0)
    return manifest, task_id, request, prior_active


def _resume_with_review_feedback(agent: CuratorAgent, *, feedback: str, metadata: dict) -> None:
    """Reopen a saved article run, then append trusted feedback after resume control."""
    prior_result = agent.state.get("last_result")
    completed = isinstance(prior_result, dict) and prior_result.get("status") == "complete"
    prior_results = agent.state.setdefault("prior_results", [])
    prior_count = len(prior_results)
    if completed:
        prior_results.append(prior_result)
        agent.state["last_result"] = None
    agent.resume()
    if completed and len(prior_results) > prior_count and prior_results[-1] is None:
        prior_results.pop()
    agent.state["review_feedback"] = dict(metadata)
    agent.state["messages"].append({"role": "user", "content": feedback})
    agent.save()


def _restore_environ(snapshot: dict[str, str]) -> None:
    for key in list(os.environ.keys()):
        if key not in snapshot:
            os.environ.pop(key, None)
    for key, val in snapshot.items():
        if os.environ.get(key) != val:
            os.environ[key] = val


def main(argv=None):
    env_snapshot = dict(os.environ)
    try:
        return _main_impl(argv)
    finally:
        _restore_environ(env_snapshot)


def run_curator_in_process(argv) -> int:
    """Invoke Curator CLI in-process, isolating ``os.environ`` mutations and ``SystemExit``."""
    try:
        return int(main(list(argv)))
    except SystemExit as exc:
        code = exc.code
        if code is None:
            return 0
        if isinstance(code, int):
            return code
        return 1


def _main_impl(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    browser_recovery_article = getattr(args, "browser_recovery_article", None)
    browser_recovery_condition = getattr(args, "browser_recovery_condition", None)
    if bool(browser_recovery_article) != bool(browser_recovery_condition):
        parser.error("browser recovery requires both article ID and condition")
    if browser_recovery_article and not args.resume:
        parser.error("browser recovery confirmation requires --resume")

    if args.extend_request_budget and not args.resume:
        parser.error("--extend-request-budget requires --resume")
    if getattr(args, "clear_run_limits", False) and not args.resume:
        parser.error("--clear-run-limits requires --resume")
    if args.update_model_config and not args.resume:
        parser.error("--update-model-config requires --resume")
    _validate_source_only_arguments(args, parser)
    if getattr(args, "defer_archive", False) and not args.source_only:
        parser.error("--defer-archive requires --source-only")
    if args.parse_only and args.task != "recommendation":
        parser.error("--parse-only is supported only for the recommendation task")
    if args.parse_only and args.review_feedback_file is not None:
        parser.error("--parse-only cannot be combined with --review-feedback-file")
    if args.review_feedback_file is not None and not args.resume:
        parser.error("--review-feedback-file requires --resume")
    out = args.out.expanduser().resolve()
    saved_resume_manifest = None
    if args.resume:
        saved_manifest_path = out / "run_manifest.json"
        if saved_manifest_path.is_file():
            saved_resume_manifest = _read_json(saved_manifest_path, parser, "run manifest")
        if args.goal_file is not None and not args.goal_file.expanduser().is_file():
            args.goal_file = None
        if args.goal is None and args.goal_file is None:
            goal = str((saved_resume_manifest or {}).get("goal") or "").strip()
            if not goal:
                parser.error("resume manifest has no saved goal")
        else:
            goal = _goal(args, parser)
    else:
        goal = _goal(args, parser)
    if args.env_file is not None:
        env_file = args.env_file.expanduser().resolve()
        if not env_file.is_file():
            parser.error(f"--env-file does not exist: {env_file}")
    else:
        env_file = Path(".env").expanduser().resolve()
    if args.task != "recommendation" and args.recommendation_review_mode is not None:
        parser.error("--recommendation-review-mode is supported only for recommendation")
    try:
        args.reading_batch_mode = _reading_batch_mode(env_file, args.reading_batch_mode)
    except ValueError as exc:
        parser.error(str(exc))
    os.environ["CURATOR_READING_BATCH_MODE"] = args.reading_batch_mode
    if args.task == "recommendation":
        try:
            args.recommendation_review_mode = _recommendation_review_mode(
                env_file, args.recommendation_review_mode
            )
        except ValueError as exc:
            parser.error(str(exc))
        os.environ["CURATOR_RECOMMENDATION_REVIEW_MODE"] = args.recommendation_review_mode
    review_feedback_path = None
    review_feedback = None
    if args.review_feedback_file is not None:
        review_feedback_path = args.review_feedback_file.expanduser().resolve()
        review_feedback = _read_review_feedback(review_feedback_path, parser)
    if args.max_articles < 1:
        parser.error("--max-articles must be positive")
    for name in RUN_LIMIT_FIELDS:
        value = getattr(args, name)
        if value is not None and value <= 0:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    for name in ("public_refs", "rules", "existing_inputs"):
        value = getattr(args, name)
        if value is not None:
            value = value.expanduser().resolve()
            if not value.exists() or (name == "rules" and not value.is_file()):
                if args.resume and name == "existing_inputs":
                    # The saved manifest and native inputs already pin this
                    # fixed selection; the launcher JSONL is not needed again.
                    setattr(args, name, None)
                    continue
                parser.error(f"--{name.replace('_', '-')} does not exist: {value}")
            setattr(args, name, value)
    try:
        if getattr(args, "input_files", None):
            existing_rows = _rows_from_input_files(
                list(args.input_files),
                doi=getattr(args, "doi", None),
                title=getattr(args, "title", None),
                authors=getattr(args, "authors", None),
            )
        elif args.existing_inputs:
            existing_rows = _load_existing_inputs(args.existing_inputs)
        else:
            existing_rows = []
        if args.parse_only:
            if not existing_rows:
                parser.error("--parse-only requires --existing-inputs or --input-files")
            _validate_parse_only_inputs(existing_rows)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        parser.error(f"cannot validate fixed inputs: {type(exc).__name__}: {exc}")
    resolve_cli_archive_roots(args, out, parser)
    if out.exists() and any(out.iterdir()) and not args.resume:
        parser.error("output directory already contains files; use --resume to continue")
    task_id = args.task_id or out.name
    allow_execution = (
        execution_available() if args.allow_execution is None else args.allow_execution
    )
    cdp_url = resolve_cdp_url(env_file=env_file, explicit=getattr(args, "cdp_url", None))
    budget_ledger = args.budget_ledger.expanduser().resolve() if args.budget_ledger else None
    if (
        args.extend_request_budget or getattr(args, "clear_run_limits", False)
    ) and budget_ledger is not None:
        parser.error("saved run limits cannot be changed with a shared budget ledger")
    if (budget_ledger is None) != (args.shared_max_requests is None):
        parser.error("--budget-ledger and --shared-max-requests must be supplied together")
    if args.shared_max_requests is not None and args.shared_max_requests <= 0:
        parser.error("--shared-max-requests must be positive")
    _validate_ledger_limit(
        parser=parser, budget_ledger=budget_ledger, max_requests=args.shared_max_requests
    )
    if args.resume:
        manifest, task_id, request, prior_active = _validate_resume(
            parser=parser,
            out=out,
            goal=goal,
            args=args,
            env_file=env_file,
            cdp_url=cdp_url,
            allow_execution=allow_execution,
            budget_ledger=budget_ledger,
        )
    else:
        manifest, request, prior_active = {}, None, None
    budget = Budget(
        max_requests=args.max_requests,
        max_turns=args.max_turns,
        wall_seconds=args.wall_seconds,
        max_output_tokens=args.max_output_tokens,
    )
    review_feedback_metadata = (
        {
            "source_path": str(review_feedback_path),
            "received_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        }
        if review_feedback is not None
        else None
    )
    if args.preflight:
        configuration = _configuration(
            args=args,
            goal=goal,
            task_id=task_id,
            env_file=env_file,
            cdp_url=cdp_url,
            allow_execution=allow_execution,
            budget_ledger=budget_ledger,
        )
        parent = out.parent
        while not parent.exists():
            parent = parent.parent
        if not os.access(parent, os.W_OK):
            parser.error(f"run directory parent is not writable: {parent}")
        archive = "available" if probe_archive_available(args.archive_root) else "unavailable"
        if not _HAS_BROWSER_ACQUISITION:
            ready = archive == "available"
            print(
                json.dumps(
                    {
                        "status": "ready" if ready else "blocked",
                        "configuration": configuration,
                        "acquisition_mode": (
                            "source_only"
                            if bool(getattr(args, "source_only", False))
                            else "open_access_http"
                        ),
                        "ready_for_http": ready,
                        "archive": archive,
                        "model_requests": 0,
                    },
                    ensure_ascii=False,
                )
            )
            return 0 if ready else 1

        import importlib

        try:
            probe_cdp_endpoint = importlib.import_module(
                ".browser_probe", __package__
            ).probe_cdp_endpoint
        except ImportError:
            probe_cdp_endpoint = None

        browser_probe = (
            probe_cdp_endpoint(cdp_url, timeout_seconds=3)
            if callable(probe_cdp_endpoint)
            else {"available": False, "status": "unavailable"}
        )
        browser = "available" if browser_probe.get("available") else "unavailable"
        route = getattr(args, "acquisition_route", None) or "http_first"
        ready = archive == "available" and (
            browser == "available"
            or bool(getattr(args, "parse_only", False))
            or bool(getattr(args, "source_only", False))
            or route == "http_first"
        )
        print(
            json.dumps(
                {
                    "status": "ready" if ready else "blocked",
                    "configuration": configuration,
                    "browser": browser,
                    "browser_probe": browser_probe,
                    "ready_for_http": archive == "available",
                    "ready_for_browser": browser == "available",
                    "institutional_access": "unverified",
                    "archive": archive,
                    "model_requests": 0,
                },
                ensure_ascii=False,
            )
        )
        return 0 if ready else 1
    # Acquisition tool construction may load the repository .env into os.environ.
    # Capture the explicit run configuration before constructing the agent so the
    # manifest records the same endpoint that the backend was bound to.
    configuration = (
        _configuration(
            args=args,
            goal=goal,
            task_id=task_id,
            env_file=env_file,
            cdp_url=cdp_url,
            allow_execution=allow_execution,
            budget_ledger=budget_ledger,
        )
        if not args.resume
        else None
    )
    out.mkdir(parents=True, exist_ok=True)
    ledger = (
        BudgetLedger(budget_ledger, max_requests=args.shared_max_requests)
        if budget_ledger
        else None
    )
    backend = build_curator_backend(
        env_file=env_file,
        budget=budget,
        journal_root=out / "calls",
        budget_ledger=ledger,
        task_id=task_id,
        prior_active_seconds=prior_active,
        extend_request_budget=args.extend_request_budget,
        clear_run_limits=getattr(args, "clear_run_limits", False),
    )
    agent = CuratorAgent(
        request=request,
        backend=backend,
        task=args.task,
        goal=goal,
        root=out,
        env_file=env_file,
        max_articles=args.max_articles,
        budget=budget,
        task_id=task_id,
        cdp_url=cdp_url,
        acquisition_route=getattr(args, "acquisition_route", None) or "http_first",
        allow_execution=allow_execution,
        clear_run_limits=getattr(args, "clear_run_limits", False),
        source_only=bool(args.source_only),
        tool_plugins=tuple(getattr(args, "tool_plugin", None) or ()),
    )
    selected_ids = [row["article"]["stable_id"] for row in existing_rows]
    if args.resume and args.existing_inputs is None and not getattr(args, "input_files", None):
        selected_ids = list(manifest.get("selected_article_ids", []))
    elif args.resume and manifest.get("selected_article_ids", []) != selected_ids:
        parser.error("existing-inputs selected identities differ from the saved Curator run")
    if existing_rows:
        _bind_existing_inputs(agent, existing_rows)
        if (
            getattr(args, "input_files", None)
            and agent.task == "trainer"
            and len(existing_rows) == 1
            and not agent.catalog
        ):
            aid = existing_rows[0]["article"]["stable_id"]
            inv_res = agent.call("inventory_article", {"article_id": aid})
            if not inv_res.get("ok", True):
                raise RuntimeError(
                    f"inventory_article failed for {aid}: {inv_res.get('error') or inv_res}"
                )
            src_res = agent.call("run_sources", {"article_id": aid})
            if not src_res.get("ok", True):
                raise RuntimeError(
                    f"run_sources failed for {aid}: {src_res.get('error') or src_res}"
                )
            agent.refresh_definitions()
    if args.parse_only and agent.state.get("existing_input_failures"):
        first = agent.state["existing_input_failures"][0]
        parser.error(
            "--parse-only fixed body failed native import validation for "
            f"{first.get('article_id', 'selected article')}: {first.get('error_type', 'ImportError')}"
        )
    manifest_path = out / "run_manifest.json"
    if not args.resume:
        manifest = {
            "architecture": "unified_curator_agent",
            "selected_article_ids": selected_ids,
            "status": "running",
            "pid": os.getpid(),
            "goal": goal,
            "task": args.task,
            "source_only": bool(getattr(args, "source_only", False)),
            "configuration": configuration,
            "max_requests": budget.max_requests,
            "max_turns": budget.max_turns,
            "wall_seconds": budget.wall_seconds,
            "max_output_tokens": budget.max_output_tokens,
            "request_budget_changes": [],
            "model_config_changes": [],
            "max_articles": args.max_articles,
            "python_execution": {"enabled": allow_execution, "available": execution_available()},
        }
    else:
        # The prior exception remains in the request journal and log; the active
        # attempt must not display it as its own current error.
        manifest.pop("error", None)
        manifest.pop("error_type", None)
        if args.extend_request_budget or getattr(args, "clear_run_limits", False):
            manifest["request_budget_changes"] = backend.request_budget_changes
            configuration = dict(manifest.get("configuration") or {})
            if getattr(args, "clear_run_limits", False):
                manifest["run_budget_changes"] = backend.run_budget_changes
            for name in RUN_LIMIT_FIELDS[:3]:
                configuration[name] = getattr(budget, name)
                manifest[name] = getattr(budget, name)
            if getattr(args, "clear_run_limits", False):
                configuration["max_output_tokens"] = budget.max_output_tokens
                manifest["max_output_tokens"] = budget.max_output_tokens
            manifest["configuration"] = configuration
        if args.update_model_config:
            configuration = _configuration(
                args=args,
                goal=goal,
                task_id=task_id,
                env_file=env_file,
                cdp_url=cdp_url,
                allow_execution=allow_execution,
                budget_ledger=budget_ledger,
            )
            current_model = configuration["model"]
            saved_configuration = manifest.get("configuration") or {}
            saved_model = saved_configuration.get("model")
            saved_env_file = saved_configuration.get("env_file")
            current_env_file = configuration["env_file"]
            if saved_model != current_model:
                model_config_changes = manifest.get("model_config_changes", [])
                if not isinstance(model_config_changes, list):
                    parser.error("resume manifest has invalid model_config_changes")
                model_config_changes = list(model_config_changes)
                model_config_changes.append(
                    {
                        "old_model": saved_model,
                        "new_model": current_model,
                        "physical_used": int(
                            getattr(backend, "physical_used", len(getattr(backend, "calls", [])))
                        ),
                        "changed_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
                    }
                )
                manifest["model_config_changes"] = model_config_changes
            if saved_env_file != current_env_file:
                env_file_changes = manifest.get("env_file_changes", [])
                if not isinstance(env_file_changes, list):
                    parser.error("resume manifest has invalid env_file_changes")
                env_file_changes = list(env_file_changes)
                env_file_changes.append(
                    {
                        "old_env_file": saved_env_file,
                        "new_env_file": current_env_file,
                        "old_model": saved_model.get("model")
                        if isinstance(saved_model, dict)
                        else None,
                        "new_model": current_model.get("model")
                        if isinstance(current_model, dict)
                        else None,
                        "authorization": "--update-model-config",
                        "physical_used": int(
                            getattr(backend, "physical_used", len(getattr(backend, "calls", [])))
                        ),
                        "changed_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
                    }
                )
                manifest["env_file_changes"] = env_file_changes
            updated_configuration = dict(saved_configuration)
            updated_configuration["model"] = current_model
            updated_configuration["env_file"] = current_env_file
            manifest["configuration"] = updated_configuration
        manifest.update(
            status="running",
            pid=os.getpid(),
            resumed_at=dt.datetime.now(dt.timezone.utc).isoformat(),
            resume_count=int(manifest.get("resume_count", 0)) + 1,
        )
    manifest.setdefault("configuration", {})["recommendation_execution_policy"] = (
        "parse_only" if args.parse_only else "native"
    )
    manifest["configuration"]["reading_batch_mode"] = args.reading_batch_mode
    os.environ["CURATOR_READING_BATCH_MODE"] = args.reading_batch_mode
    if review_feedback_metadata is not None:
        manifest["review_feedback"] = dict(review_feedback_metadata)
    if args.task == "recommendation":
        manifest["configuration"]["recommendation_review_mode"] = args.recommendation_review_mode
        os.environ["CURATOR_RECOMMENDATION_REVIEW_MODE"] = args.recommendation_review_mode
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    def handle_sigterm(signum, frame):
        raise KeyboardInterrupt

    previous_sigterm = signal.getsignal(signal.SIGTERM)
    signal.signal(signal.SIGTERM, handle_sigterm)
    try:
        if browser_recovery_article:
            agent.acquisition.register_browser_recovery(
                {"article_id": browser_recovery_article},
                condition=browser_recovery_condition,
            )
        if args.resume and not args.parse_only:
            if review_feedback is not None:
                _resume_with_review_feedback(
                    agent,
                    feedback=review_feedback,
                    metadata=review_feedback_metadata,
                )
            elif (agent.state.get("last_result") or {}).get("status") != "complete":
                agent.resume()
        saved = agent.state.get("last_result") or {}
        if args.task == "recommendation":
            result = _execute_recommendation(
                agent,
                parse_only=args.parse_only,
                update_model_config=args.update_model_config,
            )
        else:
            result = (
                saved if saved.get("status") == "complete" and agent.can_finish() else agent.run()
            )
        artifacts = agent.write_outputs(result)
        from .archive import archive_originals

        # Originals are mandatory corpus material even when scientific checks
        # fail, except in fixed-source benchmark mode where the host finalizer owns
        # both source and runtime archival.
        if getattr(args, "defer_archive", False):
            archive = {"status": "deferred", "owner": "host_finalizer"}
        else:
            archive = archive_originals(agent, archive_root=args.archive_root)
        manifest.update(
            collection_status=result["status"],
            archive=archive,
            artifacts=artifacts,
            current_stage=(
                "recommendation_sweep" if args.task == "recommendation" else "normalization"
            ),
        )
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
        if args.task == "recommendation":
            from .recommendation import recommendation_delivery_report

            delivery = recommendation_delivery_report(agent, result)
        else:
            from .downstream import finalize_science

            delivery = finalize_science(
                agent, public_refs=args.public_refs, rules=args.rules, task=args.task
            )
        shared_repo_receipt = None
        if args.shared_repo is not None:
            from pipeline.workspace.store import SharedWorkspace

            shared_repo_receipt = SharedWorkspace(args.shared_repo).ingest_curator_delivery(
                curator_run_root=out,
                producer="curator",
            )
        payload = {
            **dict(result),
            "task_scope": agent.request.scope.article_id,
            "status": result["status"],
            "collection_status": result["status"],
            "delivery": delivery,
            "shared_repository_updates": shared_repo_receipt,
            "archive": archive,
            "artifacts": artifacts,
        }
        manifest.update(
            status=payload.get("status"),
            collection_status=result["status"],
            delivery=delivery,
            archive=archive,
            artifacts=artifacts,
        )
        (out / "run_result.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2))
        manifest_path.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    except KeyboardInterrupt:
        agent.save()
        message = "Run interrupted; saved acquisition and reading state can be resumed."
        manifest.update(status="interrupted", error=message)
        manifest_path.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        _save_interrupted_result(
            out, status="interrupted", error_type="KeyboardInterrupt", error=message
        )
        raise
    except Exception as exc:
        manifest.update(status="failed", error_type=type(exc).__name__, error=str(exc))
        manifest_path.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        _save_interrupted_result(
            out, status="failed", error_type=type(exc).__name__, error=str(exc)
        )
        raise
    finally:
        signal.signal(signal.SIGTERM, previous_sigterm)
        agent.close()
        from .archive import archive_runtime, archive_originals

        if not getattr(args, "defer_archive", False):
            if not manifest.get("archive") and agent.acquisition.assets:
                manifest["archive"] = archive_originals(agent, archive_root=args.archive_root)
                manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
            archive_runtime(agent, archive_root=args.runtime_archive_root)
    payload = json.loads((out / "run_result.json").read_text())
    print(json.dumps(payload, ensure_ascii=False, indent=2, default=str))
    return 0 if payload.get("status") == "complete" else 1


__all__ = ["build_parser", "main", "run_curator_in_process"]
