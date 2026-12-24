#!/usr/bin/env python3
"""Launch one article through the native Curator CLI for an isolated benchmark run."""

from __future__ import annotations
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from typing import Any, Mapping

from dotenv import dotenv_values

REPO_ROOT = Path(__file__).resolve().parents[2]
MODEL_PREFIXES = ("CURATOR_MAIN_", "CURATOR_VISUAL_")
ROLE_MAP = {
    "article": "article",
    "supplementary": "supplementary",
    "author-repository-source": "supplementary",
    "author-derived-validation-source": "supplementary",
}
ARTICLE_FIELDS = (
    "stable_id",
    "article_id",
    "pmid",
    "pmcid",
    "doi",
    "title",
    "journal",
    "published",
    "study_type",
    "fulltext_links",
)

_DELIVERY_SAVE_CLAUSE = re.compile(
    r"(?:,\s*)?and\s+save\s+(?:the\s+)?results?\s+to\b.*?"
    r"\bfollowing\b.*?[.!?]?\s*$",
    re.IGNORECASE,
)
_EXTERNAL_OUTPUT_INSTRUCTION = re.compile(
    r"\b(?:save|write|export)\b.*(?:schema|\.json|/output)", re.IGNORECASE
)


def adapt_native_goal(original: str) -> tuple[str, dict[str, Any]]:
    """Remove only the unavailable external-file delivery instruction."""
    original = str(original).strip()
    if not original:
        raise ValueError("goal file is empty")
    if any(token in original for token in ("{input}", "{output}", "{schema}")):
        raise ValueError("goal file contains unresolved benchmark placeholders")
    match = _DELIVERY_SAVE_CLAUSE.search(original)
    if match:
        native_goal = original[: match.start()].rstrip(" ,.")
        if not native_goal:
            raise ValueError("delivery adaptation would remove the whole native goal")
        native_goal += "."
        return native_goal, {
            "changed": True,
            "scope": "delivery_only",
            "removed_instruction": original[match.start() :].strip(),
            "reason": (
                "Native Curator saves findings through its submit tools; a deterministic "
                "benchmark converter handles the external canonical JSON file."
            ),
        }
    if _EXTERNAL_OUTPUT_INSTRUCTION.search(original):
        raise ValueError(
            "goal contains an external output/schema instruction that cannot be adapted safely"
        )
    return original, {
        "changed": False,
        "scope": "none",
        "removed_instruction": None,
        "reason": None,
    }


def slug(value: str) -> str:
    result = re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("._-")
    if not result or result in {".", ".."}:
        raise ValueError("article_id is not a safe path component")
    return result[:100]


def read_single_article(path: Path) -> dict[str, Any]:
    content = path.read_text(encoding="utf-8")
    try:
        parsed = json.loads(content)
    except json.JSONDecodeError:
        parsed = None
    rows = (
        [parsed]
        if isinstance(parsed, dict)
        else [json.loads(line) for line in content.splitlines() if line.strip()]
    )
    if len(rows) != 1:
        raise ValueError(f"expected one article manifest row, found {len(rows)}")
    row = rows[0]
    article_id = str(row.get("annotation_id") or row.get("article_id") or "").strip()
    if not article_id:
        raise ValueError("manifest row has no article identity")
    slug(article_id)
    article = row.get("article")
    assets = row.get("source_files")
    if not isinstance(article, dict) or not isinstance(assets, list) or not assets:
        raise ValueError("manifest must have article metadata and source_files")
    seen = set()
    cleaned = []
    for index, asset in enumerate(assets):
        if not isinstance(asset, dict):
            raise ValueError(f"source_files[{index}] is not an object")
        asset_id = str(asset.get("asset_id") or "").strip()
        original_role = str(asset.get("original_role") or asset.get("role") or "").strip()
        role = ROLE_MAP.get(original_role)
        if not asset_id or asset_id in seen:
            raise ValueError(f"source_files[{index}] has missing or duplicate asset_id")
        seen.add(asset_id)
        if role is None:
            raise ValueError(f"unsupported asset role {original_role!r} for {asset_id}")
        source = Path(str(asset.get("path") or ""))
        if source.is_symlink() or not source.is_file():
            raise ValueError(f"source file is missing or symlinked: {asset_id}")
        expected_size = asset.get("bytes")
        if expected_size is not None and source.stat().st_size != int(expected_size):
            raise ValueError(f"source size mismatch: {asset_id}")
        source_provenance = asset.get("source_provenance")
        source_provenance = source_provenance if isinstance(source_provenance, dict) else {}
        cleaned.append(
            {
                "asset_id": asset_id,
                "role": role,
                "original_role": original_role,
                "format": asset.get("format"),
                "bytes": source.stat().st_size,
                "version": asset.get("version"),
                "path": str(source.resolve()),
                "nas_path": asset.get("nas_path") or source_provenance.get("origin_nas_path"),
                "source_sha256": asset.get("source_sha256")
                or source_provenance.get("source_sha256"),
                "source_provenance": asset.get("source_provenance"),
            }
        )
    normalized_article = {key: article[key] for key in ARTICLE_FIELDS if key in article}
    normalized_article["article_id"] = article_id
    normalized = {
        "annotation_id": article_id,
        "article": normalized_article,
        "source_files": cleaned,
    }
    return normalized


def run_environment(env_file: Path, round_name: str) -> dict[str, str]:
    env = os.environ.copy()
    configured = dotenv_values(env_file)
    for key, value in configured.items():
        if key.startswith(MODEL_PREFIXES):
            env[key] = "" if value is None else str(value)
    if round_name == "sonnet-all":
        for field in ("API_BASE", "API_KEY", "MODEL", "TIMEOUT", "API_PROXY"):
            visual_key = f"CURATOR_VISUAL_{field}"
            if visual_key in env:
                env[f"CURATOR_MAIN_{field}"] = env[visual_key]
        options = {}
        visual_options = env.get("CURATOR_VISUAL_OPTIONS", "").strip()
        if visual_options:
            try:
                options = json.loads(visual_options)
            except json.JSONDecodeError as exc:
                raise ValueError("CURATOR_VISUAL_OPTIONS must be a JSON object") from exc
            if not isinstance(options, dict):
                raise ValueError("CURATOR_VISUAL_OPTIONS must be a JSON object")
        options["tool_choice"] = "auto"
        env["CURATOR_MAIN_OPTIONS"] = json.dumps(options, separators=(",", ":"))
        env["CURATOR_MAIN_TOOL_MODE"] = "native"
        env["CURATOR_MAIN_IMAGE_INPUT"] = "true"
    required = [
        "CURATOR_MAIN_API_BASE",
        "CURATOR_MAIN_API_KEY",
        "CURATOR_MAIN_MODEL",
        "CURATOR_VISUAL_API_BASE",
        "CURATOR_VISUAL_API_KEY",
        "CURATOR_VISUAL_MODEL",
    ]
    missing = [key for key in required if not env.get(key)]
    if missing:
        raise ValueError("required model configuration is missing: " + ", ".join(missing))
    if round_name == "production" and env.get("CURATOR_VISUAL_MODEL") != "claude-sonnet-5-5":
        raise ValueError("production comparison requires claude-sonnet-5-5 for visual calls")
    return env


def mounted_code_provenance(
    repo_root: Path, snapshot_commit: str, source_code_commit: str
) -> dict[str, Any]:
    trusted_path = str(repo_root.resolve())
    git = ["git", "-c", f"safe.directory={trusted_path}", "-C", trusted_path]
    actual_snapshot_commit = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
    snapshot_status = subprocess.check_output([*git, "status", "--porcelain"], text=True).strip()
    if snapshot_commit and actual_snapshot_commit != snapshot_commit:
        raise ValueError("mounted Curator snapshot differs from host execution receipt")
    if snapshot_status:
        raise ValueError("mounted Curator snapshot is dirty")
    return {
        "source_code_commit": source_code_commit,
        "snapshot_commit": actual_snapshot_commit,
        "snapshot_worktree_clean": True,
    }


def _execution_environment(
    env: dict[str, str], row: dict[str, Any], output: Path
) -> dict[str, str]:
    """Configure the fixed outer-container shim and article-only policy."""
    shim = (REPO_ROOT / "exp" / "curator" / "curator_benchmark_execution.py").resolve(strict=True)
    docker = shutil.which("docker", path=env.get("PATH", ""))
    if docker is None or Path(docker).resolve(strict=True) != shim:
        raise ValueError(
            "--allow-execution requires PATH to resolve docker to the read-only "
            "curator_benchmark_execution.py shim"
        )
    preferred = [str(Path(docker).parent), str(Path(sys.executable).parent)]
    path_entries = []
    seen_path_entries = set()
    for entry in preferred + env.get("PATH", "").split(os.pathsep):
        if not entry:
            continue
        identity = str(Path(entry).resolve())
        if identity not in seen_path_entries:
            seen_path_entries.add(identity)
            path_entries.append(entry)
    env["PATH"] = os.pathsep.join(path_entries)
    output = output.resolve(strict=True)
    env.update(
        {
            "CURATOR_PYTHON_SANDBOX": "docker",
            "CURATOR_PYTHON_DOCKER_IMAGE": "python:3.11-slim",
            "CURATOR_BENCHMARK_OUTPUT_ROOT": str(output),
            "CURATOR_BENCHMARK_NATIVE_ROOT": str(output / "native"),
            "CURATOR_ALLOW_GENERAL_SHELL": "1",
            "CURATOR_BENCHMARK_ALLOWED_SOURCE_FILES": json.dumps(
                [asset["path"] for asset in row["source_files"]], separators=(",", ":")
            ),
            "CURATOR_CONTAINER_READONLY_SOURCE_FILES": json.dumps(
                [asset["path"] for asset in row["source_files"]], separators=(",", ":")
            ),
        }
    )
    return env


def run(
    input_path: Path,
    output: Path,
    env_file: Path,
    goal_file: Path,
    round_name: str,
    runtime_archive_root: str | None = None,
    allow_execution: bool = False,
    defer_archive: bool = False,
) -> dict:
    if not input_path.is_file() or not env_file.is_file() or not goal_file.is_file():
        raise FileNotFoundError("input, env-file and goal-file must be regular files")
    row = read_single_article(input_path)
    output = output.expanduser().absolute()
    if output.is_symlink():
        raise ValueError("output directory may not be a symlink")
    output.mkdir(parents=True, exist_ok=True)
    reserved = (
        "native",
        "curator-existing-inputs.jsonl",
        "curator-native-goal.txt",
        "curator-benchmark-run.json",
        "curator-process.log",
        ".curator-execution",
    )
    occupied = [
        str(output / name)
        for name in reserved
        if (output / name).exists() or (output / name).is_symlink()
    ]
    if occupied:
        raise ValueError("benchmark output paths already exist: " + ", ".join(occupied))
    prompt_original = goal_file.read_text(encoding="utf-8").strip()
    native_goal, goal_adaptation = adapt_native_goal(prompt_original)
    env = run_environment(env_file, round_name)
    if allow_execution:
        env = _execution_environment(env, row, output)
    native_goal_file = output / "curator-native-goal.txt"
    native_goal_file.write_text(native_goal + "\n", encoding="utf-8")
    normalized_input = output / "curator-existing-inputs.jsonl"
    normalized_input.write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")
    run_root = output / "native"
    command = [
        sys.executable,
        "-m",
        "pipeline.curator_agent",
        "--task",
        "trainer",
        "--goal-file",
        str(native_goal_file.resolve()),
        "--run-root",
        str(run_root),
        "--env-file",
        str(env_file.resolve()),
        "--max-articles",
        "1",
        "--existing-inputs",
        str(normalized_input),
        "--task-id",
        f"benchmark-{round_name}-{slug(row.get('annotation_id'))}",
    ]
    if allow_execution:
        command.append("--allow-execution")
    # Benchmark input is a fixed, user-supplied corpus. Require the CLI to
    # explicitly enforce source-only operation; older CLIs must fail loudly.
    command.append("--source-only")
    if runtime_archive_root:
        command.extend(["--runtime-archive-root", runtime_archive_root])
    if defer_archive:
        command.append("--defer-archive")
    snapshot_commit = os.environ.get("CURATOR_BENCHMARK_SNAPSHOT_COMMIT")
    source_code_commit = os.environ.get("CURATOR_BENCHMARK_SOURCE_CODE_COMMIT")
    code_provenance = None
    if snapshot_commit or source_code_commit:
        code_provenance = mounted_code_provenance(
            REPO_ROOT, snapshot_commit or "", source_code_commit or ""
        )
    metadata = {
        "article_id": row["annotation_id"],
        "round": round_name,
        "code_provenance": code_provenance,
        "status": "running",
        "started_at": datetime.now(timezone.utc).isoformat(),
        "command": command,
        "user_prompt_original": prompt_original,
        "native_goal": native_goal,
        "goal_adaptation": goal_adaptation,
        "native_goal_file": str(native_goal_file),
        "model": env.get("CURATOR_MAIN_MODEL"),
        "visual_model": env.get("CURATOR_VISUAL_MODEL"),
        "source_asset_count": len(row["source_files"]),
        "source_roles": {
            x["asset_id"]: {"original_role": x["original_role"], "curator_role": x["role"]}
            for x in row["source_files"]
        },
    }
    metadata_path = output / "curator-benchmark-run.json"
    metadata_path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    with (output / "curator-process.log").open("w", encoding="utf-8") as log:
        result = subprocess.run(
            command, cwd=REPO_ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=False
        )
    result_path = run_root / "run_result.json"
    native_result = None
    native_result_error = None
    if result_path.is_symlink():
        native_result_error = "native run_result must not be a symlink"
    elif result_path.is_file():
        try:
            native_result = json.loads(result_path.read_text(encoding="utf-8"))
            if not isinstance(native_result, dict):
                native_result_error = "native run_result must be a JSON object"
                native_result = None
        except (OSError, json.JSONDecodeError) as exc:
            native_result_error = f"{type(exc).__name__}: {exc}"
    technical_status = "cli_process_failed" if result.returncode else "native_result_missing"
    if result.returncode == 0 and native_result_error:
        technical_status = "native_result_invalid"
    elif result.returncode == 0 and native_result is not None:
        native_status = str(native_result.get("status") or "")
        runtime_error = native_result.get("runtime_error")
        traceback_present = "traceback" in native_result or (
            isinstance(runtime_error, dict) and "traceback" in runtime_error
        )
        if native_status == "failed" or runtime_error or traceback_present:
            technical_status = "native_failed"
        elif native_status == "complete":
            technical_status = "native_complete"
        elif native_status == "partial":
            technical_status = "native_partial"
        else:
            technical_status = "native_result_invalid"
            native_result_error = f"unsupported native status: {native_status!r}"
    effective_returncode = int(result.returncode)
    if effective_returncode == 0 and technical_status in {
        "native_result_missing",
        "native_result_invalid",
        "native_failed",
    }:
        effective_returncode = 1
    metadata.update(
        status="process_finished",
        returncode=effective_returncode,
        cli_returncode=int(result.returncode),
        technical_status=technical_status,
        native_status=(native_result.get("status") if native_result else None),
        native_collection_status=(
            native_result.get("collection_status") if native_result else None
        ),
        native_runtime_error=(native_result.get("runtime_error") if native_result else None),
        native_traceback_present=(
            isinstance(native_result, dict)
            and (
                "traceback" in native_result
                or (
                    isinstance(native_result.get("runtime_error"), dict)
                    and "traceback" in native_result["runtime_error"]
                )
            )
        ),
        native_result_error=native_result_error,
        finished_at=datetime.now(timezone.utc).isoformat(),
        run_result=str(result_path) if result_path.is_file() else None,
        run_manifest=str(run_root / "run_manifest.json")
        if (run_root / "run_manifest.json").is_file()
        else None,
        archive_receipt=str(run_root / "archive_receipt.json")
        if (run_root / "archive_receipt.json").is_file()
        else None,
        runtime_archive_receipt=str(run_root / "runtime_archive_receipt.json")
        if (run_root / "runtime_archive_receipt.json").is_file()
        else None,
    )
    metadata_path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return metadata


def _matches(value: Any, expected: str) -> bool:
    return {
        "object": isinstance(value, dict),
        "array": isinstance(value, list),
        "string": isinstance(value, str),
        "boolean": isinstance(value, bool),
        "integer": isinstance(value, int) and not isinstance(value, bool),
        "number": isinstance(value, (int, float)) and not isinstance(value, bool),
        "null": value is None,
    }.get(expected, True)


def _validate_value(value: Any, schema: dict[str, Any], path: str = "$") -> None:
    types = schema.get("type")
    if types is not None and not any(
        _matches(value, t) for t in (types if isinstance(types, list) else [types])
    ):
        raise ValueError(f"{path} has wrong type")
    if "enum" in schema and value not in schema["enum"]:
        raise ValueError(f"{path} is outside its enum")
    if isinstance(value, dict):
        for key in schema.get("required", []):
            if key not in value:
                raise ValueError(f"{path}.{key} is required")
        for key, child in schema.get("properties", {}).items():
            if key in value:
                _validate_value(value[key], child, f"{path}.{key}")
    if isinstance(value, list) and isinstance(schema.get("items"), dict):
        for i, item in enumerate(value):
            _validate_value(item, schema["items"], f"{path}[{i}]")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="one article manifest; in finalize mode this must be the trusted host-side manifest",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--env-file", type=Path)
    parser.add_argument("--goal-file", type=Path)
    parser.add_argument("--round", choices=("production", "sonnet-all"))
    parser.add_argument("--runtime-archive-root", default="./runs/curator_benchmark")
    parser.add_argument(
        "--approved-source-root",
        type=Path,
        help="host-only directory allowed for trusted source material in finalize mode",
    )
    parser.add_argument(
        "--finalize-archive",
        action="store_true",
        help="trusted host-only archive step after the model sandbox exits",
    )
    parser.add_argument(
        "--finalize-prediction",
        action="store_true",
        help="export and schema-validate a prediction from completed native science output",
    )
    parser.add_argument(
        "--defer-archive",
        action="store_true",
        help="skip in-container archival so the host runner can export science and archive later",
    )
    parser.add_argument(
        "--allow-archive-pending",
        action="store_true",
        help="export the same native prediction before archival and mark the receipt archive_pending",
    )
    parser.add_argument(
        "--allow-execution",
        action="store_true",
        help="pass through only after the container runtime supplies the configured Docker sandbox",
    )
    args = parser.parse_args()
    try:
        if args.defer_archive and (args.finalize_archive or args.finalize_prediction):
            parser.error("--defer-archive is only valid in model mode")
        if args.finalize_archive:
            if args.approved_source_root is None:
                parser.error("--finalize-archive requires --approved-source-root")
            result = finalize_archive(
                args.input, args.output, args.approved_source_root, args.runtime_archive_root
            )
        elif args.finalize_prediction:
            result = finalize_prediction(
                args.input,
                args.output,
                allow_archive_pending=args.allow_archive_pending,
            )
        else:
            if args.allow_archive_pending:
                parser.error("--allow-archive-pending requires --finalize-prediction")
            if args.env_file is None or args.goal_file is None or args.round is None:
                parser.error("model mode requires --env-file, --goal-file and --round")
            result = run(
                args.input,
                args.output,
                args.env_file,
                args.goal_file,
                args.round,
                args.runtime_archive_root,
                args.allow_execution,
                defer_archive=args.defer_archive,
            )
    except (OSError, ValueError, json.JSONDecodeError, RuntimeError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if not (args.finalize_archive or args.finalize_prediction):
        raise SystemExit(int(result.get("returncode", 0)))


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        value = json.loads(line)
        if not isinstance(value, dict):
            raise ValueError(f"{path}:{line_number} must contain a JSON object")
        rows.append(value)
    return rows


def _first_value(mappings: list[Mapping[str, Any]], names: tuple[str, ...]) -> Any:
    for mapping in mappings:
        for name in names:
            value = mapping.get(name)
            if value is not None and value != "":
                return value
    return None


def _native_record_label(record: Mapping[str, Any]) -> int | None:
    value = record.get("label")
    return value if type(value) is int and value in {0, 1} else None


def _record_locations(
    record: Mapping[str, Any],
    manifest: Mapping[str, Any],
    acquisition: Mapping[str, Any],
) -> str | None:
    direct = record.get("source_locator")
    if isinstance(direct, str) and direct.strip():
        return direct
    native_assets = {
        str(asset.get("asset_id")): asset
        for asset in acquisition.get("assets", [])
        if isinstance(asset, Mapping)
    }
    source_files = manifest.get("source_files", [])
    source_by_id = {
        str(asset.get("asset_id")): asset for asset in source_files if isinstance(asset, Mapping)
    }
    manifest_id_by_native_id: dict[str, str] = {}
    for native_id, asset in native_assets.items():
        provenance = asset.get("source_provenance")
        provenance = provenance if isinstance(provenance, Mapping) else {}
        nested = provenance.get("provenance")
        nested = nested if isinstance(nested, Mapping) else {}
        manifest_id = provenance.get("manifest_asset_id") or nested.get("asset_id")
        if manifest_id:
            manifest_id_by_native_id[native_id] = str(manifest_id)

    locator_fields = {
        "cdr3_alpha",
        "cdr3_beta",
        "peptide",
        "mhc",
        "mhc.raw",
        "mhc_allele",
        "label",
        "association_status",
    }
    locators: dict[tuple[str, str, str, str, str, str], dict[str, Any]] = {}
    provenance = record.get("field_provenance")
    if isinstance(provenance, Mapping):
        for field, details in provenance.items():
            if field not in locator_fields or not isinstance(details, Mapping):
                continue
            values = details.get("source_locators")
            if not isinstance(values, list):
                continue
            for locator in values:
                if not isinstance(locator, Mapping):
                    continue
                native_id = str(locator.get("asset_id") or "")
                page = locator.get("page")
                sheet = str(locator.get("sheet") or "")
                row = locator.get("row")
                table = locator.get("table") or locator.get("table_id")
                figure = locator.get("figure") or locator.get("figure_id")
                key = (
                    native_id,
                    str(page or ""),
                    sheet,
                    str(row or ""),
                    str(table or ""),
                    str(figure or ""),
                )
                locators[key] = dict(locator)
    if not locators:
        semantic = record.get("semantic_evidence")
        if isinstance(semantic, list):
            for item in semantic:
                if not isinstance(item, Mapping):
                    continue
                scope = item.get("evidence_scope")
                if not isinstance(scope, Mapping):
                    continue
                raw_unit = str(scope.get("unit_id") or "")
                match = re.search(r"::(asset-[0-9]+)::page::page([0-9]+)", raw_unit)
                if match:
                    native_id, page = match.groups()
                    locators[(native_id, page, "", "", "", "")] = {
                        "asset_id": native_id,
                        "page": int(page),
                    }
    if not locators:
        return None

    source_order = {
        str(asset.get("asset_id")): index
        for index, asset in enumerate(source_files)
        if isinstance(asset, Mapping)
    }
    grouped: dict[str, dict[str, set[str]]] = {}
    group_order: dict[str, int] = {}
    for (native_id, _, _, _, _, _), locator in locators.items():
        manifest_id = manifest_id_by_native_id.get(native_id, native_id)
        source_asset = source_by_id.get(manifest_id)
        native_asset = native_assets.get(native_id, {})
        filename = Path(str(source_asset.get("path") or "")).name if source_asset else ""
        if not filename:
            filename = str(
                native_asset.get("label") or Path(str(native_asset.get("source_path") or "")).name
            )
        if not filename:
            continue
        details = grouped.setdefault(filename, {"pages": set(), "other": set()})
        group_order[filename] = min(
            group_order.get(filename, 10**9),
            source_order.get(manifest_id, 10**9),
        )
        page = locator.get("page")
        if page not in (None, ""):
            details["pages"].add(str(page))
        else:
            parts = []
            if locator.get("sheet"):
                parts.append(f"sheet {locator['sheet']}")
            if locator.get("row") not in (None, ""):
                parts.append(f"row {locator['row']}")
            if locator.get("table") or locator.get("table_id"):
                parts.append(f"table {locator.get('table') or locator.get('table_id')}")
            if locator.get("figure") or locator.get("figure_id"):
                parts.append(f"figure {locator.get('figure') or locator.get('figure_id')}")
            if parts:
                details["other"].add(", ".join(parts))

    pieces = []
    for filename in sorted(grouped, key=lambda name: (group_order[name], name)):
        details = grouped[filename]
        suffixes = []
        if details["pages"]:
            pages = sorted(
                details["pages"],
                key=lambda item: (0, int(item)) if item.isdigit() else (1, item),
            )
            extension = Path(filename).suffix.lower()
            page_label = (
                "PDF p."
                if extension == ".pdf" and len(pages) == 1
                else ("PDF pp." if extension == ".pdf" else "p.")
            )
            suffixes.append(f"{page_label} {', '.join(pages)}")
        suffixes.extend(sorted(details["other"]))
        pieces.append(filename + (", " + "; ".join(suffixes) if suffixes else ""))
    return "; ".join(pieces) or None


def _native_prediction(
    input_path: Path,
    output: Path,
    *,
    allow_archive_pending: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    row = read_single_article(input_path)
    run_root = output / "native"
    result_path = run_root / "run_result.json"
    archive_path = output / "benchmark-archive-finalization.json"
    if not result_path.is_file() or (not archive_path.is_file() and not allow_archive_pending):
        raise ValueError(
            "native science result and successful archive finalization are both required"
        )
    result = json.loads(result_path.read_text(encoding="utf-8"))
    archive = (
        json.loads(archive_path.read_text(encoding="utf-8")) if archive_path.is_file() else None
    )
    archive_complete = False
    if archive is not None:
        if archive.get("article_id") != row["annotation_id"]:
            raise ValueError("archive finalization is not complete for this article")
        archive_complete = (
            archive.get("status") == "complete"
            and (archive.get("source_archive") or {}).get("status") == "complete"
            and (archive.get("runtime_archive") or {}).get("status") == "complete"
            and archive.get("model_science_output_modified") is False
        )
        if not archive_complete and not allow_archive_pending:
            if archive.get("status") != "complete":
                raise ValueError("archive finalization is not complete for this article")
            if (archive.get("source_archive") or {}).get("status") != "complete":
                raise ValueError("source archive is incomplete")
            if (archive.get("runtime_archive") or {}).get("status") != "complete":
                raise ValueError("runtime archive is incomplete")
            raise ValueError("archive finalizer did not preserve native science outputs")
    elif not allow_archive_pending:
        raise ValueError(
            "native science result and successful archive finalization are both required"
        )

    delivery = result.get("delivery") if isinstance(result.get("delivery"), Mapping) else {}
    delivery_complete = all(
        isinstance(delivery.get(name), Mapping) and delivery[name].get("status") == "complete"
        for name in ("collection", "normalization", "delivery")
    )
    unresolved = result.get("unresolved") if isinstance(result.get("unresolved"), list) else []
    source_limitations = (
        result.get("source_limitations")
        if isinstance(result.get("source_limitations"), list)
        else []
    )
    handoffs = (
        result.get("scientific_review_handoffs")
        if isinstance(result.get("scientific_review_handoffs"), list)
        else []
    )
    # Scientific uncertainty and human-review handoffs remain visible in the
    # output but do not turn a delivered result into a technical failure.
    technical_reasons = {
        "article_budget_exhausted",
        "budget_exhausted",
        "execution_failed",
        "interrupted_tool",
        "model_output_budget_exhausted",
        "model_request_failed",
        "provider_disabled",
        "technical_review_required",
    }
    technical_unresolved = any(
        isinstance(item, Mapping)
        and (
            item.get("origin") == "technical"
            or item.get("runtime_error")
            or item.get("error_type")
            or str(item.get("reason") or "").strip().lower() in technical_reasons
        )
        for item in unresolved
    )
    science_complete = not (
        result.get("runtime_error")
        or result.get("error_type")
        or technical_unresolved
        or result.get("execution_status") in {"failed", "interrupted", "running"}
    )
    records_path = run_root / "normalization" / "normalized_records.jsonl"
    if not records_path.is_file():
        raise ValueError("native normalized scientific records are missing")
    normalized = _read_jsonl(records_path)
    acquisition_path = run_root / "acquisition" / "acquisition_state.json"
    acquisition_state_present = acquisition_path.is_file()
    acquisition = (
        json.loads(acquisition_path.read_text(encoding="utf-8"))
        if acquisition_state_present
        else {}
    )

    records: list[dict[str, Any]] = []
    records_without_source_locator: list[str | None] = []
    complete_positive_pair = False
    complete_pair_labels: set[int | None] = set()
    task_scope = str(result.get("task_scope") or "")
    for native_record in normalized:
        if native_record.get("record_kind") not in {
            "experimental_observation",
            "experimental_structure",
        }:
            continue
        values = native_record.get("effective_fields")
        values = values if isinstance(values, Mapping) else None
        raw_fields = native_record.get("fields")
        raw_fields = raw_fields if isinstance(raw_fields, Mapping) else {}
        # effective_fields is the native normalized record contract; keep its
        # explicit nulls instead of backfilling from raw source fields.
        mappings = [values] if values is not None else [raw_fields, native_record]
        values = values or {}
        cdr3_alpha = _first_value(mappings, ("cdr3_alpha", "alpha.cdr3", "alpha_cdr3", "cdr3a"))
        cdr3_beta = _first_value(mappings, ("cdr3_beta", "beta.cdr3", "beta_cdr3", "cdr3b"))
        peptide = _first_value(mappings, ("peptide", "antigen.epitope", "minimal_epitope"))
        mhc = _first_value(mappings, ("mhc.raw", "mhc_allele", "mhc.allele", "mhc"))
        label = _native_record_label(native_record)
        locator = _record_locations(native_record, row, acquisition)
        observation_id = str(native_record.get("observation_id") or "")
        if locator is None:
            records_without_source_locator.append(observation_id or None)
        output_record: dict[str, Any] = {
            "cdr3_alpha": cdr3_alpha,
            "cdr3_beta": cdr3_beta,
            "peptide": peptide,
            "mhc": mhc,
            "label": label,
            "source_locator": locator,
        }
        optional_fields = {
            "source_tcr_alpha": ("source_tcr_alpha", "tcr_alpha_full_sequence"),
            "source_tcr_beta": ("source_tcr_beta", "tcr_beta_full_sequence"),
            "assay_type": ("assay_type",),
        }
        for target, aliases in optional_fields.items():
            value = _first_value([native_record, raw_fields, values], aliases)
            if value is not None:
                output_record[target] = value
        author_id = _first_value(
            [native_record, raw_fields, values],
            ("author_record_id", "original_record_id", "source_record_id", "record_id"),
        )
        if isinstance(author_id, str) and author_id.strip():
            generated_id = author_id == observation_id or (
                task_scope and author_id.startswith(task_scope + "::")
            )
            if not generated_id:
                output_record["source_record_id"] = author_id
        if not all(
            value is None or isinstance(value, str)
            for key, value in output_record.items()
            if key != "label"
        ):
            raise ValueError(
                f"native record {observation_id or 'unknown'} contains non-text canonical fields"
            )
        records.append(output_record)
        if (cdr3_alpha or cdr3_beta) and peptide and mhc:
            complete_pair_labels.add(label)
            if label == 1:
                complete_positive_pair = True

    unread_materials = [*unresolved, *handoffs]
    prediction = {
        "article_id": row["annotation_id"],
        "status": "complete" if science_complete else "partial",
        "has_complete_experimental_pair": (
            True if complete_positive_pair else (None if not science_complete else False)
        ),
        # Keep benchmark positive confirmation separate from any observed
        # complete experimental pair, including negative and unlabeled records.
        "pair_discovery": {
            "status": (
                "detected"
                if complete_pair_labels
                else ("no_pair_detected" if science_complete else "unresolved")
            ),
            "observed_association_labels": sorted(
                complete_pair_labels, key=lambda value: (value is None, value or -1)
            ),
        },
        "records": records,
        "unread_materials": unread_materials,
    }
    schema_path = input_path.resolve().parent / "output-schema.json"
    if not schema_path.is_file():
        raise ValueError("benchmark output schema is missing beside the source manifest")
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    _validate_value(prediction, schema)
    if prediction["article_id"] != row["annotation_id"]:
        raise ValueError("native prediction article identity mismatch")
    report = {
        "article_id": row["annotation_id"],
        "status": "complete" if science_complete else "partial",
        "scientific_collection_status": result.get("collection_status"),
        "scientific_delivery_complete": delivery_complete,
        "source_limitations": source_limitations,
        "record_count": len(records),
        "has_complete_experimental_pair": prediction["has_complete_experimental_pair"],
        "archive_only_failure": bool(
            archive.get("archive_only_failure") if archive is not None else False
        ),
        "archive_status": "complete" if archive_complete else "pending",
        "archive_pending": not archive_complete,
        "overall_status": (
            "archive_pending"
            if not archive_complete
            else ("complete" if science_complete else "partial")
        ),
        "prediction_schema_valid": True,
        "model_calls_added": 0,
        "model_science_output_modified": False,
        "source_locator_recovery": {
            "status": (
                "not_needed"
                if not records
                else "partial"
                if records_without_source_locator
                else "complete"
            ),
            "acquisition_state_present": acquisition_state_present,
            "acquisition_state_path": str(acquisition_path),
            "records_without_source_locator": records_without_source_locator,
        },
    }
    return prediction, report


def finalize_prediction(
    input_path: Path,
    output: Path,
    *,
    allow_archive_pending: bool = False,
) -> dict[str, Any]:
    """Export the saved native result without rerunning science or archival."""
    output = output.expanduser().resolve(strict=True)
    prediction, report = _native_prediction(
        input_path, output, allow_archive_pending=allow_archive_pending
    )
    prediction_path = output / "prediction.json"
    if prediction_path.is_symlink():
        raise ValueError("prediction.json may not be a symlink")
    if prediction_path.exists():
        existing = json.loads(prediction_path.read_text(encoding="utf-8"))
        if existing != prediction:
            raise ValueError(
                "existing prediction.json differs from the native scientific export; preserving it"
            )
    else:
        temporary = prediction_path.with_suffix(".json.tmp")
        temporary.write_text(
            json.dumps(prediction, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        temporary.replace(prediction_path)
    report["prediction_path"] = str(prediction_path)
    report["prediction_validation"] = {
        "status": prediction["status"],
        "valid": True,
        "errors": [],
        "records": len(prediction["records"]),
    }
    report_path = output / "benchmark-prediction-finalization.json"
    report["receipt_path"] = str(report_path)
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return report


def _sha256(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def finalize_archive(
    input_path: Path, output: Path, approved_source_root: Path, runtime_archive_root: str
) -> dict[str, Any]:
    """Run production archive functions on trusted, manifest-matched inputs."""
    from types import SimpleNamespace
    from pipeline.curator_agent.archive import archive_originals, archive_runtime

    row = read_single_article(input_path)
    output = output.resolve(strict=True)
    run_root = output / "native"
    if run_root.is_symlink() or not run_root.is_dir():
        raise ValueError("native run root is missing or unsafe")
    run_root = run_root.resolve(strict=True)
    if run_root.parent != output:
        raise ValueError("native run root escapes the benchmark output")
    approved_source_root = approved_source_root.resolve(strict=True)
    state_path = run_root / "acquisition" / "acquisition_state.json"
    if state_path.is_symlink() or not state_path.is_file():
        raise ValueError("native acquisition state is missing or unsafe")
    acquisition = json.loads(state_path.read_text(encoding="utf-8"))
    observed_assets = acquisition.get("assets")
    if not isinstance(observed_assets, list):
        raise ValueError("native acquisition state has no asset list")

    expected = {}
    for source in row["source_files"]:
        source_path = Path(source["path"]).resolve(strict=True)
        try:
            source_path.relative_to(approved_source_root)
        except ValueError as exc:
            raise ValueError(
                f"trusted input source escapes approved root: {source['asset_id']}"
            ) from exc
        if source_path.is_symlink() or not source_path.is_file():
            raise ValueError(f"trusted input source is missing or unsafe: {source['asset_id']}")
        actual_sha = _sha256(source_path)
        expected_sha = str(source.get("source_sha256") or "")
        if expected_sha and actual_sha != expected_sha:
            raise ValueError(f"trusted input source digest mismatch: {source['asset_id']}")
        expected[source["asset_id"]] = {
            **source,
            "path": str(source_path),
            "source_sha256": expected_sha or actual_sha,
        }

    seen = set()
    archive_assets = []
    unexpected = []
    for asset in observed_assets:
        provenance = asset.get("source_provenance")
        if not isinstance(provenance, dict):
            unexpected.append(str(asset.get("asset_id") or "unknown"))
            continue
        nested = provenance.get("provenance")
        nested = nested if isinstance(nested, dict) else {}
        manifest_asset_id = str(provenance.get("manifest_asset_id") or nested.get("asset_id") or "")
        source = expected.get(manifest_asset_id)
        if source is None:
            unexpected.append(str(asset.get("asset_id") or manifest_asset_id or "unknown"))
            continue
        if manifest_asset_id in seen:
            raise ValueError(f"native run registered trusted asset twice: {manifest_asset_id}")
        seen.add(manifest_asset_id)
        nas_path = str(source.get("nas_path") or "")
        observed_origin = provenance.get("origin_nas_path")
        if not nas_path or (observed_origin and observed_origin != nas_path):
            raise ValueError(
                f"native source origin does not match trusted manifest: {manifest_asset_id}"
            )
        if str(provenance.get("source_sha256") or "") != source["source_sha256"]:
            raise ValueError(
                f"native source digest does not match trusted input: {manifest_asset_id}"
            )
        native_path = Path(str(asset.get("source_path") or ""))
        if native_path.is_symlink() or not native_path.is_file():
            raise ValueError(f"native source copy is missing or unsafe: {manifest_asset_id}")
        native_path = native_path.resolve(strict=True)
        try:
            native_path.relative_to(run_root)
        except ValueError as exc:
            raise ValueError(
                f"native source copy escapes the run root: {manifest_asset_id}"
            ) from exc
        if (
            native_path.stat().st_size != int(source["bytes"])
            or _sha256(native_path) != source["source_sha256"]
        ):
            raise ValueError(f"native source copy differs from trusted input: {manifest_asset_id}")
        trusted_article = dict(row["article"])
        trusted_article["stable_id"] = str(
            trusted_article.get("stable_id") or trusted_article.get("doi") or row["annotation_id"]
        )
        trusted_article["article_id"] = trusted_article["stable_id"]
        archive_assets.append(
            {
                "asset_id": str(asset.get("asset_id") or manifest_asset_id),
                "source_path": str(native_path),
                "source_provenance": {
                    "origin_nas_path": nas_path,
                    "source_sha256": source["source_sha256"],
                },
                "original_article": trusted_article,
                "retrieval": {"requested_url": None},
            }
        )
    missing = sorted(set(expected) - seen)
    if unexpected or missing:
        raise ValueError(
            json.dumps(
                {"unexpected_assets": unexpected, "missing_assets": missing}, ensure_ascii=False
            )
        )

    result_path = run_root / "run_result.json"
    result_before = (
        json.loads(result_path.read_text(encoding="utf-8")) if result_path.is_file() else {}
    )
    task_scope = str(result_before.get("task_scope") or row["annotation_id"])
    agent = SimpleNamespace(
        run_root=run_root,
        task="trainer",
        request=SimpleNamespace(scope=SimpleNamespace(article_id=task_scope)),
        acquisition=SimpleNamespace(assets=archive_assets),
    )
    source_receipt = archive_originals(agent)
    runtime_receipt = archive_runtime(agent, archive_root=runtime_archive_root)
    delivery = (
        result_before.get("delivery") if isinstance(result_before.get("delivery"), dict) else {}
    )
    delivery_complete = all(
        isinstance(delivery.get(name), dict) and delivery[name].get("status") == "complete"
        for name in ("collection", "normalization", "delivery")
    )
    archives_complete = (
        source_receipt.get("status") == "complete" and runtime_receipt.get("status") == "complete"
    )
    report = {
        "article_id": row["annotation_id"],
        "status": "complete" if archives_complete else "partial",
        "scientific_collection_status": result_before.get("collection_status"),
        "scientific_delivery_complete": delivery_complete,
        "source_archive": source_receipt,
        "runtime_archive": runtime_receipt,
        "archive_only_failure": result_before.get("status") == "partial" and archives_complete,
        "model_science_output_modified": False,
        "finalized_at": datetime.now(timezone.utc).isoformat(),
    }
    (output / "benchmark-archive-finalization.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return report


if __name__ == "__main__":
    main()
