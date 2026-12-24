#!/usr/bin/env python3
"""Run source-only benchmark agents in one-article Docker sandboxes."""

from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import threading
import signal

LOCK = threading.Lock()


CODE_ROOT = Path(__file__).resolve().parents[2]
CURATOR_HOST_PYTHON = CODE_ROOT / ".venv/bin/python"
CURATOR_NATIVE_SCRIPT = CODE_ROOT / "exp/curator/curator_benchmark_native.py"


def now():
    return datetime.now(timezone.utc).isoformat()


def curator_host_python(profile):
    """Resolve the configured host venv, not a frozen snapshot's empty mountpoint."""
    for mount in profile.get("mounts", []):
        source = Path(mount.get("source", ""))
        if source.name == ".venv":
            for executable in (source / "bin" / "python", source / "bin" / "python3"):
                if executable.is_file():
                    return executable
    command = profile.get("command") or []
    if command:
        executable = Path(command[0])
        if executable.is_file():
            return executable
    if CURATOR_HOST_PYTHON.is_file():
        return CURATOR_HOST_PYTHON
    return CURATOR_HOST_PYTHON


def _archive_is_complete(result):
    return (
        isinstance(result, dict)
        and result.get("status") == "complete"
        and (result.get("source_archive") or {}).get("status") == "complete"
        and (result.get("runtime_archive") or {}).get("status") == "complete"
        and result.get("model_science_output_modified") is False
    )


def _pending_prediction_receipt(output, article_id):
    receipt_path = Path(output) / "benchmark-prediction-finalization.json"
    prediction_path = Path(output) / "prediction.json"
    if not receipt_path.is_file() or not prediction_path.is_file():
        return None
    try:
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    validation = receipt.get("prediction_validation")
    if (
        receipt.get("article_id") != article_id
        or receipt.get("archive_pending") is not True
        or not isinstance(validation, dict)
        or validation.get("valid") is not True
    ):
        return None
    return receipt


def _host_finalizer_env():
    env = os.environ.copy()
    project_path = str(CODE_ROOT)
    existing_pythonpath = env.get("PYTHONPATH")
    env["PYTHONPATH"] = (
        project_path + os.pathsep + existing_pythonpath if existing_pythonpath else project_path
    )
    return env


def finalize_curator_prediction(
    profile, article_id, output, source, *, allow_archive_pending=False
):
    """Export the saved native result without rerunning science or archival."""
    if profile.get("framework") != "curator":
        return None
    output = Path(output)
    command = [
        str(curator_host_python(profile)),
        str(CURATOR_NATIVE_SCRIPT),
        "--input",
        str(source / "manifest.json"),
        "--output",
        str(output),
        "--finalize-prediction",
    ]
    if allow_archive_pending:
        command.append("--allow-archive-pending")
    log_path = output / "prediction-finalizer.log"
    try:
        completed = subprocess.run(
            command,
            cwd=CODE_ROOT,
            env=_host_finalizer_env(),
            text=True,
            capture_output=True,
            check=False,
            timeout=300,
        )
        log_path.write_text(
            completed.stdout + "\n--- stderr ---\n" + completed.stderr,
            encoding="utf-8",
        )
    except (OSError, subprocess.SubprocessError) as exc:
        log_path.write_text(f"{type(exc).__name__}: {exc}\n", encoding="utf-8")
        return {
            "article_id": article_id,
            "status": "failed",
            "archive_status": "pending" if allow_archive_pending else None,
            "archive_pending": allow_archive_pending,
            "prediction_error_type": type(exc).__name__,
            "prediction_error": str(exc),
            "prediction_log_path": str(log_path),
        }
    if completed.returncode != 0:
        return {
            "article_id": article_id,
            "status": "failed",
            "archive_status": "pending" if allow_archive_pending else None,
            "archive_pending": allow_archive_pending,
            "prediction_returncode": completed.returncode,
            "prediction_error": completed.stderr.strip()[-4000:]
            or "native prediction finalizer failed",
            "prediction_log_path": str(log_path),
        }
    try:
        report = json.loads(completed.stdout)
    except json.JSONDecodeError as exc:
        return {
            "article_id": article_id,
            "status": "failed",
            "archive_status": "pending" if allow_archive_pending else None,
            "archive_pending": allow_archive_pending,
            "prediction_error_type": type(exc).__name__,
            "prediction_error": "native prediction finalizer returned invalid JSON",
            "prediction_log_path": str(log_path),
        }
    validation = report.get("prediction_validation")
    if (
        report.get("article_id") != article_id
        or not isinstance(validation, dict)
        or validation.get("valid") is not True
        or not (output / "prediction.json").is_file()
    ):
        return {
            "article_id": article_id,
            "status": "failed",
            "archive_status": "pending" if allow_archive_pending else report.get("archive_status"),
            "archive_pending": allow_archive_pending or report.get("archive_pending", False),
            "prediction_finalization": report,
            "prediction_validation": validation,
            "prediction_log_path": str(log_path),
        }
    archive_pending = report.get("archive_pending") is True
    return {
        "article_id": article_id,
        "status": "archive_pending" if archive_pending else report.get("status", "partial"),
        "scientific_prediction_status": report.get("status", "partial"),
        "scientific_collection_status": report.get("scientific_collection_status"),
        "scientific_delivery_complete": report.get("scientific_delivery_complete"),
        "archive_status": report.get(
            "archive_status", "pending" if archive_pending else "complete"
        ),
        "archive_pending": archive_pending,
        "overall_status": report.get("overall_status"),
        "prediction_validation": validation,
        "prediction_finalization_receipt_path": report.get("receipt_path"),
        "prediction_path": str(output / "prediction.json"),
        "prediction_log_path": str(log_path),
        "model_calls_added": 0,
    }


def finalize_curator_archive(profile, article_id, output, source, container_command):
    # Archive-only finalization runs on the host, outside the model container.
    if profile.get("framework") != "curator":
        return None

    output = Path(output)
    run_root = output / "native"
    required = (
        run_root / "run_result.json",
        run_root / "acquisition" / "acquisition_state.json",
    )
    if not all(path.is_file() for path in required):
        return {"status": "skipped", "reason": "native archive inputs are incomplete"}

    command = [
        str(curator_host_python(profile)),
        str(CURATOR_NATIVE_SCRIPT),
        "--input",
        str(source / "manifest.json"),
        "--output",
        str(output),
        "--approved-source-root",
        str(source),
        "--finalize-archive",
    ]
    try:
        archive_index = container_command.index("--runtime-archive-root")
    except ValueError:
        archive_root = None
    else:
        if archive_index + 1 >= len(container_command):
            return {
                "status": "failed",
                "error_type": "InvalidProfileCommand",
                "error": "--runtime-archive-root has no value",
            }
        archive_root = container_command[archive_index + 1]
    if archive_root:
        command.extend(["--runtime-archive-root", archive_root])

    log_path = output / "archive-finalizer.log"
    try:
        completed = subprocess.run(
            command,
            cwd=CODE_ROOT,
            env=_host_finalizer_env(),
            text=True,
            capture_output=True,
            check=False,
            timeout=900,
        )
        log_path.write_text(
            completed.stdout + "\n--- stderr ---\n" + completed.stderr,
            encoding="utf-8",
        )
    except (OSError, subprocess.SubprocessError) as exc:
        log_path.write_text(f"{type(exc).__name__}: {exc}\n", encoding="utf-8")
        return {
            "status": "failed",
            "error_type": type(exc).__name__,
            "error": str(exc),
            "log_path": str(log_path),
        }

    receipt_path = output / "benchmark-archive-finalization.json"
    if completed.returncode != 0:
        return {
            "status": "failed",
            "archive_status": "pending",
            "archive_pending": True,
            "returncode": completed.returncode,
            "error": completed.stderr.strip()[-4000:] or "host archive finalizer failed",
            "log_path": str(log_path),
            "receipt_path": str(receipt_path) if receipt_path.is_file() else None,
        }
    try:
        result = json.loads(completed.stdout)
    except json.JSONDecodeError as exc:
        return {
            "status": "failed",
            "archive_status": "pending",
            "archive_pending": True,
            "error_type": type(exc).__name__,
            "error": "host archive finalizer returned invalid JSON",
            "log_path": str(log_path),
        }
    archive_complete = _archive_is_complete(result)
    archive_summary = {
        "article_id": article_id,
        "status": result.get("status", "unknown"),
        "archive_status": "complete" if archive_complete else "pending",
        "archive_pending": not archive_complete,
        "overall_status": "complete" if archive_complete else "archive_pending",
        "archive_only_failure": result.get("archive_only_failure"),
        "source_archive_status": (result.get("source_archive") or {}).get("status"),
        "runtime_archive_status": (result.get("runtime_archive") or {}).get("status"),
        "model_science_output_modified": result.get("model_science_output_modified"),
        "receipt_path": str(receipt_path) if receipt_path.is_file() else None,
        "log_path": str(log_path),
        "returncode": completed.returncode,
    }

    pending_prediction = _pending_prediction_receipt(output, article_id)
    if pending_prediction is not None:
        pending_prediction.update(
            archive_status="complete" if archive_complete else "pending",
            archive_pending=not archive_complete,
            overall_status=(
                pending_prediction.get("status", "partial")
                if archive_complete
                else "archive_pending"
            ),
            archive_receipt_path=archive_summary["receipt_path"],
        )
        write_json(output / "benchmark-prediction-finalization.json", pending_prediction)
        archive_summary.update(
            status="complete" if archive_complete else "archive_pending",
            overall_status=pending_prediction.get("overall_status"),
            scientific_prediction_status=pending_prediction.get("status"),
            prediction_validation=pending_prediction["prediction_validation"],
            prediction_finalization_receipt_path=str(
                output / "benchmark-prediction-finalization.json"
            ),
            prediction_log_path=str(output / "prediction-finalizer.log"),
        )
        return archive_summary

    prediction = finalize_curator_prediction(
        profile, article_id, output, source, allow_archive_pending=False
    )
    if prediction is None:
        return None
    if not isinstance(prediction.get("prediction_validation"), dict):
        return {**archive_summary, **prediction, "status": "failed"}
    archive_summary.update(prediction)
    archive_summary["archive_status"] = "complete" if archive_complete else "pending"
    archive_summary["archive_pending"] = not archive_complete
    archive_summary["overall_status"] = (
        prediction.get("scientific_prediction_status", "partial")
        if archive_complete
        else "archive_pending"
    )
    archive_summary["status"] = (
        "complete"
        if archive_complete and prediction.get("scientific_prediction_status") == "complete"
        else ("partial" if archive_complete else "failed")
    )
    return archive_summary


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(path)


def recover_curator_execution(output, finalization, record=None, *, persist=True):
    """Attach validated exports and retain scientific/archive status independently."""
    output = Path(output)
    if record is None:
        receipt_path = output / "execution.json"
        if not receipt_path.is_file():
            return None
        record = json.loads(receipt_path.read_text(encoding="utf-8"))
    else:
        record = dict(record)
    validation = (
        finalization.get("prediction_validation") if isinstance(finalization, dict) else None
    )
    prediction_path = output / "prediction.json"
    if (
        not isinstance(finalization, dict)
        or not isinstance(validation, dict)
        or validation.get("valid") is not True
        or not prediction_path.is_file()
    ):
        return record

    archive_status = finalization.get("archive_status")
    if archive_status not in {"complete", "pending"}:
        archive_status = (
            "pending"
            if finalization.get("archive_pending") is True
            else record.get("archive_status")
        )
    scientific_status = finalization.get("scientific_prediction_status") or validation.get("status")
    record.update(
        prediction_exists=True,
        prediction_validation=validation,
        scientific_prediction_status=scientific_status,
        scientific_collection_status=finalization.get(
            "scientific_collection_status", record.get("scientific_collection_status")
        ),
        scientific_delivery_complete=finalization.get(
            "scientific_delivery_complete", record.get("scientific_delivery_complete")
        ),
        archive_status=archive_status,
        archive_pending=(archive_status != "complete"),
        overall_status=(
            "archive_pending" if archive_status != "complete" else (scientific_status or "partial")
        ),
    )
    recovery = record.get("recovery")
    if isinstance(recovery, dict):
        recovery["prediction_receipt_path"] = finalization.get(
            "prediction_finalization_receipt_path",
            recovery.get("prediction_receipt_path"),
        )

    if archive_status != "complete":
        record["status"] = "archive_pending"
        if persist:
            write_json(output / "execution.json", record)
        return record
    if record.get("status") == "archive_pending":
        record.update(
            status="process_finished",
            technical_status=None
            if record.get("returncode") == 0
            else record.get("technical_status"),
        )
    if record.get("status") != "process_finished":
        return record
    if record.get("returncode") == 0:
        if persist:
            write_json(output / "execution.json", record)
        return record
    if (
        finalization.get("status") != "complete"
        or record.get("returncode") is None
        or not finalization.get("archive_only_failure")
        or finalization.get("model_science_output_modified") is not False
    ):
        if persist:
            write_json(output / "execution.json", record)
        return record

    original_receipt = output / "execution-original-failure.json"
    if not original_receipt.exists():
        write_json(original_receipt, record)
    original_returncode = record.get("returncode")
    record.update(
        status="process_finished",
        returncode=0,
        cli_returncode=record.get("cli_returncode", original_returncode),
        original_returncode=original_returncode,
        original_execution_receipt=str(original_receipt),
        technical_status="recovered_archive_only_failure",
        prediction_exists=True,
        prediction_validation=validation,
        recovery={
            "status": "complete",
            "method": "host_archive_and_native_science_export",
            "original_cli_returncode": original_returncode,
            "archive_receipt_path": finalization.get("receipt_path"),
            "prediction_receipt_path": finalization.get("prediction_finalization_receipt_path"),
            "prediction_path": str(prediction_path),
            "prediction_schema_valid": True,
            "model_calls_added": 0,
            "completed_at": now(),
        },
    )
    if persist:
        write_json(output / "execution.json", record)
    return record


def safe_id(value):
    if not value or any(
        c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_" for c in value
    ):
        raise ValueError("Unsafe system or article identifier")
    return value


def article_source_dir(root, aid):
    """Resolve source-cache aliases once for prompt paths and Docker bind mounts."""
    return (Path(root) / "source-cache" / safe_id(aid)).resolve(strict=True)


def code_provenance(root, profile):
    sidecar_path = root / "runner-code-snapshot.json"
    if not sidecar_path.is_file():
        return None
    sidecar = json.loads(sidecar_path.read_text())
    snapshot = None
    for mount in profile.get("mounts", []):
        source = Path(mount["source"]).resolve()
        if source.name == "runner-code" or (source / ".git").exists():
            snapshot = source
            break
    if snapshot is None:
        if profile.get("framework") == "curator":
            raise ValueError("Curator profile does not mount its frozen code snapshot")
        return None
    if not (snapshot / ".git").exists():
        raise ValueError("Curator snapshot is missing its frozen git metadata")
    actual = subprocess.check_output(
        ["git", "-C", str(snapshot), "rev-parse", "HEAD"], text=True
    ).strip()
    status = subprocess.check_output(
        ["git", "-C", str(snapshot), "status", "--porcelain"], text=True
    ).strip()
    if actual != sidecar.get("snapshot_commit"):
        raise ValueError("Curator snapshot commit differs from its provenance sidecar")
    if status:
        raise ValueError("Curator code snapshot is dirty; freeze it before running")
    return {
        "source_code_commit": sidecar.get("source_code_commit"),
        "snapshot_commit": actual,
        "snapshot_path": str(snapshot),
        "snapshot_worktree_clean": True,
        "snapshot_sidecar": str(sidecar_path),
    }


def replace_profile_tokens(value, replacements):
    result = str(value)
    for key, replacement in replacements.items():
        result = result.replace("{" + key + "}", str(replacement))
    return result


def make_command(profile, root, aid, out, *, defer_curator_archive=False):
    source = article_source_dir(root, aid)
    manifest = source / "manifest.json"
    if not manifest.is_file():
        raise ValueError(f"Unstaged input: {manifest}")
    data = json.loads(manifest.read_text())
    for asset in data["source_files"]:
        p = Path(asset["path"]).resolve()
        if not p.is_relative_to(source.resolve()) or not p.is_file():
            raise ValueError(f"Input asset outside isolated article or missing: {p}")
        if asset.get("bytes") is not None and p.stat().st_size != asset["bytes"]:
            raise ValueError(f"Input byte count mismatch: {p}")
    mounts = [(source, source, "ro"), (out, out, "rw")]
    root_resolved = root.resolve()
    source_cache = root_resolved / "source-cache"
    for item in profile.get("mounts", []):
        host = Path(item["source"]).resolve()
        if host == source_cache or host.is_relative_to(source_cache):
            raise ValueError(
                "Profile source-cache mount is prohibited; inputs are mounted per article"
            )
        if (
            host == root_resolved
            or host.is_relative_to(root_resolved / "reference")
            or host.name in {".ssh", ".secrets"}
        ):
            raise ValueError("Reference or credentials mount is prohibited")
        if not host.exists():
            raise ValueError(f"Missing tool mount: {host}")
        mounts.append((host, Path(item.get("target", str(host))), "ro"))
    replacements = {
        "input": str(manifest),
        "input_dir": str(source),
        "output": str(out),
        "prompt": str(out / "user-prompt.txt"),
        "schema": str(source / "output-schema.json"),
        "root": str(root),
        "system": profile["id"],
        "article_id": aid,
        "area": out.relative_to(root).parts[0],
    }
    command = [
        "docker",
        "run",
        "--rm",
        "--name",
        f"cb-{safe_id(profile['id'])}-{safe_id(aid)}",
        "--network",
        "host",
        "--userns",
        "host",
        "--user",
        "165536:165536",
        "--tmpfs",
        "/root/.local:uid=165536,gid=165536,mode=0755",
        "--cap-drop",
        "ALL",
        "--security-opt",
        "no-new-privileges",
        "--read-only",
        "--tmpfs",
        "/tmp:rw,nosuid,nodev,exec",
        "--workdir",
        str(out),
        "--env",
        f"HOME={out}/home",
        "--env",
        "PYTHONDONTWRITEBYTECODE=1",
        "--env",
        "PYTHONUNBUFFERED=1",
    ]
    for host, target, mode in mounts:
        command += [
            "--mount",
            f"type=bind,source={host},target={target},readonly"
            if mode == "ro"
            else f"type=bind,source={host},target={target}",
        ]
    envfile = profile.get("env_file")
    if envfile:
        command += ["--env-file", str(envfile)]
    for key, value in profile.get("env", {}).items():
        command += ["--env", f"{key}={replace_profile_tokens(value, replacements)}"]
    provenance = code_provenance(root, profile)
    if provenance:
        command += [
            "--env",
            f"CURATOR_BENCHMARK_SOURCE_CODE_COMMIT={provenance['source_code_commit']}",
            "--env",
            f"CURATOR_BENCHMARK_SNAPSHOT_COMMIT={provenance['snapshot_commit']}",
        ]
    command.append(profile.get("image", "curator-benchmark:20261103"))
    command += [replace_profile_tokens(x, replacements) for x in profile["command"]]
    if defer_curator_archive and profile.get("framework") == "curator":
        command.append("--defer-archive")
    return command


def run_one(root, profile, aid, area, *, defer_curator_archive=False):
    system = safe_id(profile["id"])
    aid = safe_id(aid)
    out = root / area / system / aid
    receipt = out / "execution.json"
    if receipt.exists():
        return {"system": system, "article_id": aid, "status": "existing_attempt_preserved"}
    out.mkdir(parents=True, exist_ok=True)
    (out / "home").mkdir(exist_ok=True)
    host_uid = profile.get("container_host_uid")
    if host_uid is not None:
        os.chown(out, int(host_uid), int(host_uid))
        os.chown(out / "home", int(host_uid), int(host_uid))
    record = {
        "system": system,
        "article_id": aid,
        "started_at": now(),
        "status": "preparing",
        "one_user_prompt": True,
        "reference_mounted": False,
    }
    try:
        template = (root / "prompt-template.txt").read_text().strip()
        source = article_source_dir(root, aid)
        prompt = template.format(
            input=str(source / "manifest.json"),
            output=str(out / "prediction.json"),
            schema=str(source / "output-schema.json"),
        )
        if "\n" in prompt or any(token in prompt for token in ("{input}", "{output}", "{schema}")):
            raise ValueError("User prompt must be a resolved single line")
        (out / "user-prompt.txt").write_text(prompt + "\n")
        record["user_prompt"] = prompt
        provenance = code_provenance(root, profile)
        command = make_command(profile, root, aid, out, defer_curator_archive=defer_curator_archive)
        # Command contains paths/explicit public options, never secret values from env_file.
        record["command"] = command
        if provenance:
            record["code_provenance"] = provenance
        record["status"] = "running"
        record["image_id"] = subprocess.check_output(
            [
                "docker",
                "image",
                "inspect",
                "--format",
                "{{.Id}}",
                profile.get("image", "curator-benchmark:20261103"),
            ],
            text=True,
        ).strip()
        write_json(receipt, record)
        with (out / "process.log").open("w") as log:
            proc = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=False)
        interrupted = proc.returncode in {
            -signal.SIGINT,
            -signal.SIGTERM,
            -signal.SIGKILL,
            130,
            137,
            143,
        }
        record.update(
            returncode=proc.returncode,
            status="interrupted" if interrupted else "process_finished",
            technical_status="container_interrupted" if interrupted else None,
            finished_at=now(),
            prediction_exists=(out / "prediction.json").is_file(),
        )
        if not interrupted:
            if defer_curator_archive and profile.get("framework") == "curator":
                finalization = finalize_curator_prediction(
                    profile, aid, out, source, allow_archive_pending=True
                )
            else:
                finalization = finalize_curator_archive(profile, aid, out, source, command)
            if finalization is not None:
                record["archive_finalization"] = finalization
                record = recover_curator_execution(out, finalization, record=record, persist=False)
    except Exception as exc:
        record.update(
            status="infrastructure_failed",
            error_type=type(exc).__name__,
            error=str(exc),
            finished_at=now(),
        )
    write_json(receipt, record)
    with LOCK:
        with (root / f"{area}-events.jsonl").open("a") as f:
            f.write(json.dumps({k: v for k, v in record.items() if k != "command"}) + "\n")
    return record


def _source_access_failure_segments(tail):
    """Return actual command output, excluding command text that can create false matches."""
    for line in tail.splitlines():
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            yield line
            continue
        item = event.get("item") if isinstance(event, dict) else None
        if isinstance(item, dict) and item.get("type") == "command_execution":
            output = item.get("aggregated_output")
            if isinstance(output, str):
                yield output
            continue
        yield line


def blocking_failure(out, record):
    if record.get("status") == "infrastructure_failed":
        return record.get("error", "infrastructure failure")
    if record.get("status") == "interrupted":
        return record.get("technical_status", "process interrupted")
    if record.get("returncode") == 0:
        return None
    patterns = (
        "insufficient balance",
        "insufficient_quota",
        "credit balance is too low",
        "disk quota exceeded",
        "quota exceeded",
        "no space left on device",
        "invalid api key",
        "authentication_error",
        "invalid auth method",
    )
    for name in ("process.log", "native_stderr.log", "native_stdout.jsonl", "run.json"):
        path = out / name
        if path.is_file():
            with path.open("rb") as f:
                f.seek(max(0, path.stat().st_size - 200000))
                tail = f.read().decode("utf-8", errors="replace").lower()
            storage_patterns = ("os error 122", "disk quota exceeded", "no space left on device")
            if any(pattern in tail for pattern in storage_patterns):
                return (
                    "local_output_edquot"
                    if "os error 122" in tail
                    else "local_output_storage_quota"
                )
            for pattern in patterns:
                if pattern in tail:
                    return pattern
            input_access_errors = (
                "permission denied",
                "no such file or directory",
                "file not found",
            )
            article_id = Path(out).name
            source_marker = f"source-cache/{article_id}/".lower()
            if record.get("returncode") in {1, 2} and source_marker in tail:
                for segment in _source_access_failure_segments(tail):
                    segment = segment.lower()
                    if source_marker in segment and any(
                        error in segment for error in input_access_errors
                    ):
                        return "pre_model_source_mount_failure"
    return None


def preflight_source_cache(root, articles, image="curator-benchmark:20261103"):
    """Check staged source paths as the benchmark UID once before any model call."""
    source_root = (root / "source-cache").resolve(strict=True)
    check_script = r"""
import json, pathlib, sys
root = pathlib.Path(sys.argv[1]).resolve(strict=True)
article_ids = json.loads(sys.argv[2])
assets_checked = 0
for article_id in article_ids:
    article_path = root / article_id
    if article_path.is_symlink():
        raise SystemExit("article source directory is a symlink: " + article_id)
    article_root = article_path.resolve(strict=True)
    if not article_root.is_relative_to(root):
        raise SystemExit("invalid article source directory: " + article_id)
    manifest_path = article_root / "manifest.json"
    with manifest_path.open(encoding="utf-8") as stream:
        manifest = json.load(stream)
    assets = manifest.get("source_files")
    if not isinstance(assets, list) or not assets:
        raise SystemExit("manifest has no source_files: " + article_id)
    for asset in assets:
        raw_path = pathlib.Path(asset["path"])
        if raw_path.is_symlink():
            raise SystemExit("source asset is a symlink: " + article_id)
        path = raw_path.resolve(strict=True)
        if not path.is_relative_to(article_root) or not path.is_file():
            raise SystemExit("source path is outside article or not a regular file: " + article_id)
        expected = asset.get("bytes")
        if expected is not None and path.stat().st_size != int(expected):
            raise SystemExit("source byte count mismatch: " + article_id)
        with path.open("rb") as stream:
            stream.read(1)
        assets_checked += 1
print(json.dumps({"status":"ready","articles_checked":len(article_ids),
                  "assets_checked":assets_checked}))
"""
    command = [
        "docker",
        "run",
        "--rm",
        "--network",
        "none",
        "--userns",
        "host",
        "--user",
        "165536:165536",
        "--cap-drop",
        "ALL",
        "--security-opt",
        "no-new-privileges",
        "--read-only",
        "--tmpfs",
        "/tmp",
        "--mount",
        f"type=bind,source={source_root},target={source_root},readonly",
        image,
        "python",
        "-c",
        check_script,
        str(source_root),
        json.dumps(list(articles), separators=(",", ":")),
    ]
    result = subprocess.run(command, text=True, capture_output=True, check=False)
    report = {
        "status": "complete" if result.returncode == 0 else "failed",
        "articles": list(articles),
        "returncode": result.returncode,
        "stdout": result.stdout.strip(),
        "stderr": result.stderr[-4000:],
        "network": "none",
        "model_calls": 0,
        "checked_as_uid": 165536,
    }
    return report


def finalize_pending_curator_archive(root, profile, aid, area):
    system = safe_id(profile["id"])
    aid = safe_id(aid)
    output = Path(root) / area / system / aid
    execution_path = output / "execution.json"
    if not execution_path.is_file():
        return {"system": system, "article_id": aid, "status": "missing_execution"}
    record = json.loads(execution_path.read_text(encoding="utf-8"))
    if record.get("status") != "archive_pending" and record.get("archive_pending") is not True:
        return {"system": system, "article_id": aid, "status": "not_archive_pending"}
    if profile.get("framework") != "curator":
        return {"system": system, "article_id": aid, "status": "not_curator"}
    command = record.get("command")
    if not isinstance(command, list):
        return {"system": system, "article_id": aid, "status": "missing_original_command"}
    source = article_source_dir(root, aid)
    finalization = finalize_curator_archive(profile, aid, output, source, command)
    if finalization is not None:
        record["archive_finalization"] = finalization
        record = recover_curator_execution(output, finalization, record=record, persist=False)
        if record.get("archive_status") != "complete":
            record.update(
                status="archive_pending",
                archive_status="pending",
                archive_pending=True,
                overall_status="archive_pending",
            )
    write_json(execution_path, record)
    return record


def run_batch(root, profiles, articles, area, workers, *, defer_curator_archive=False):
    # Submit only the current concurrency window so account/environment failures
    # can halt queued work without converting unattempted articles to negatives.
    if articles and profiles:
        report = preflight_source_cache(root, articles)
        write_json(root / f"{area}-preflight.json", report)
        if report["status"] != "complete":
            yield {
                "status": "preflight_failed",
                "technical_status": "pre_model_source_mount_failure",
                "error": report.get("stderr")
                or report.get("stdout")
                or "UID 165536 source preflight failed",
            }
            return
    jobs = iter((profile, aid) for aid in articles for profile in profiles)
    blocked = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = {}
        exhausted = False
        while pending or not exhausted:
            while len(pending) < workers and not exhausted:
                try:
                    profile, aid = next(jobs)
                except StopIteration:
                    exhausted = True
                    break
                if profile["id"] in blocked:
                    continue
                if defer_curator_archive:
                    future = pool.submit(
                        run_one, root, profile, aid, area, defer_curator_archive=True
                    )
                else:
                    future = pool.submit(run_one, root, profile, aid, area)
                pending[future] = (profile, aid)
            if not pending:
                break
            done, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in done:
                profile, aid = pending.pop(future)
                record = future.result()
                reason = blocking_failure(root / area / profile["id"] / aid, record)
                if reason:
                    blocked[profile["id"]] = reason
                    write_json(root / (area + "-blocked.json"), blocked)
                yield record


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--profiles", required=True, type=Path)
    p.add_argument("--systems", nargs="+", required=True)
    p.add_argument("--articles", nargs="+", required=True)
    p.add_argument("--area", choices=["pilots", "runs"], default="pilots")
    p.add_argument("--workers", type=int, default=2)
    archive_mode = p.add_mutually_exclusive_group()
    archive_mode.add_argument(
        "--defer-curator-archive",
        action="store_true",
        help="export Curator science output and defer NAS archival for later no-model recovery",
    )
    archive_mode.add_argument(
        "--finalize-pending-curator-archives",
        action="store_true",
        help="run only the host-side archive finalizer for selected archive_pending attempts",
    )
    args = p.parse_args()
    root = args.root.resolve()
    profiles = {x["id"]: x for x in json.loads(args.profiles.read_text())}
    if args.workers < 1 or len(set(args.articles)) != len(args.articles):
        p.error("workers must be positive and articles unique")
    selected_profiles = [profiles[s] for s in args.systems]
    if args.finalize_pending_curator_archives:
        for profile in selected_profiles:
            for aid in args.articles:
                record = finalize_pending_curator_archive(root, profile, aid, args.area)
                print(json.dumps({k: v for k, v in record.items() if k != "command"}), flush=True)
        return
    for record in run_batch(
        root,
        selected_profiles,
        args.articles,
        args.area,
        args.workers,
        defer_curator_archive=args.defer_curator_archive,
    ):
        print(json.dumps({k: v for k, v in record.items() if k != "command"}), flush=True)


if __name__ == "__main__":
    main()
