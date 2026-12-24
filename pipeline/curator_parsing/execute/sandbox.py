"""Bounded subprocess execution for model-authored source analysis scripts.

The model receives only a closed code-writing action.  This module executes
that code in a short-lived process with a small builtin set and three explicit
read/emit tools.  It cannot import packages, inspect the host environment, or
write arbitrary files; ``emit`` is the only writer exposed to the analysis.
"""

from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any


MAX_CODE_BYTES = 128 * 1024
MAX_TIMEOUT_SECONDS = 120
MAX_CONTENT_BYTES = 16 * 1024 * 1024


# Adapted from SWE-agent/mini-swe-agent, commit
# 04d809ceab9df28f9adaed044884180159172930,
# src/minisweagent/environments/local.py:_run
# https://github.com/SWE-agent/mini-swe-agent/blob/04d809ceab9df28f9adaed044884180159172930/src/minisweagent/environments/local.py
# The adaptation preserves argv, shell=False, separate streams and resource limits.
#
# MIT License
# Copyright (c) 2025 Kilian A. Lieret and Carlos E. Jimenez
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
def _run_bounded_process(
    argv: Sequence[str],
    *,
    cwd: str,
    env: Mapping[str, str],
    timeout: float,
    preexec_fn: Any = None,
) -> subprocess.CompletedProcess[str]:
    """Run one bounded child and reap its process group after a timeout."""
    process = subprocess.Popen(
        list(argv),
        cwd=cwd,
        env=dict(env),
        shell=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=(os.name == "posix"),
        preexec_fn=preexec_fn,
    )
    try:
        stdout, stderr = process.communicate(timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        if os.name == "posix":
            import signal

            os.killpg(process.pid, signal.SIGKILL)
        else:
            process.kill()
        stdout, stderr = process.communicate()
        raise subprocess.TimeoutExpired(
            list(argv),
            timeout,
            output=stdout or exc.output,
            stderr=stderr or exc.stderr,
        ) from exc
    return subprocess.CompletedProcess(list(argv), process.returncode, stdout, stderr)


class SandboxContractError(ValueError):
    """Raised when analysis code is outside the bounded execution contract."""


_FORBIDDEN_NAMES = frozenset(
    {
        "__import__",
        "__builtins__",
        "open",
        "input",
        "eval",
        "exec",
        "compile",
        "breakpoint",
        "globals",
        "locals",
        "vars",
        "getattr",
        "setattr",
        "delattr",
        "help",
        "quit",
        "exit",
        "os",
        "sys",
        "socket",
        "subprocess",
        "pathlib",
        "shutil",
        "requests",
        "urllib",
        "json",
        "pandas",
        "openpyxl",
        "print",
        "dir",
        "introspection",
    }
)
_FORBIDDEN_NODES = (
    ast.Import,
    ast.ImportFrom,
    ast.Global,
    ast.Nonlocal,
    ast.Delete,
    ast.AsyncFunctionDef,
    ast.AsyncFor,
    ast.AsyncWith,
    ast.Await,
    ast.Yield,
    ast.YieldFrom,
    ast.ClassDef,
)
_SAFE_BUILTINS = {
    "abs": abs,
    "all": all,
    "any": any,
    "bool": bool,
    "dict": dict,
    "enumerate": enumerate,
    "Exception": Exception,
    "float": float,
    "int": int,
    "isinstance": isinstance,
    "len": len,
    "list": list,
    "max": max,
    "min": min,
    "range": range,
    "round": round,
    "set": set,
    "sorted": sorted,
    "str": str,
    "sum": sum,
    "tuple": tuple,
    "zip": zip,
}


def validate_analysis_code(code: str) -> str:
    """Validate code before it reaches the subprocess."""

    if not isinstance(code, str) or not code.strip():
        raise SandboxContractError("analysis_code must be a non-empty string")
    if len(code.encode("utf-8")) > MAX_CODE_BYTES:
        raise SandboxContractError("analysis_code exceeds 128KiB")
    try:
        tree = ast.parse(code, mode="exec")
    except SyntaxError as exc:
        raise SandboxContractError("analysis_code is not valid Python") from exc
    for node in ast.walk(tree):
        if isinstance(node, _FORBIDDEN_NODES):
            raise SandboxContractError(
                f"analysis_code uses forbidden syntax: {type(node).__name__}"
            )
        if isinstance(node, ast.Name) and node.id in _FORBIDDEN_NAMES:
            raise SandboxContractError(f"analysis_code uses forbidden name: {node.id}")
        if isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            raise SandboxContractError("analysis_code cannot access dunder attributes")
        if isinstance(node, ast.Constant) and isinstance(node.value, bytes):
            raise SandboxContractError("analysis_code cannot embed bytes payloads")
    return code


def _copy_json(value: Any) -> Any:
    return json.loads(json.dumps(value, ensure_ascii=False, default=str))


def _unit_for_runtime(unit: Mapping[str, Any]) -> dict[str, Any]:
    """Keep only source fields the bounded tools are allowed to expose."""

    allowed = {
        "unit_id",
        "object_id",
        "unit_type",
        "locator",
        "values",
        "columns",
        "text",
        "content_path",
        "source_path",
        "member_path",
        "extraction_path",
    }
    return {key: _copy_json(unit[key]) for key in allowed if key in unit}


def _safe_content_path(raw: Any, *, allowed_roots: Sequence[Path]) -> Path:
    if not isinstance(raw, str) or not raw.strip():
        raise SandboxContractError("source unit has no declared content_path")
    candidate = Path(raw).expanduser()
    if candidate.is_symlink() or not candidate.is_file():
        raise SandboxContractError("content_path must be an existing regular non-symlink file")
    resolved = candidate.resolve()
    for root in allowed_roots:
        try:
            resolved.relative_to(root.resolve())
        except ValueError:
            continue
        return resolved
    raise SandboxContractError("content_path is outside the task input root")


def _runner_source(*, code_path: Path, context_path: Path, result_path: Path) -> str:
    """Build a stdlib-only child runner with no importable project code."""

    # Paths are JSON encoded into source, so a model-authored string cannot
    # change the runner's context/result destinations.
    code_literal = json.dumps(str(code_path))
    context_literal = json.dumps(str(context_path))
    result_literal = json.dumps(str(result_path))
    return f"""import builtins as _builtins\nimport json\nimport traceback\nfrom pathlib import Path\n\n_CODE = Path({code_literal})\n_CONTEXT = Path({context_literal})\n_RESULT = Path({result_literal})\n_context = json.loads(_CONTEXT.read_text(encoding=\"utf-8\"))\n_units = {{str(item[\"unit_id\"]): item for item in _context.get(\"units\", [])}}\n_allowed_roots = [Path(item).resolve() for item in _context.get(\"allowed_roots\", [])]\n_read_ids = []\n_emitted = False\n\ndef _clone(value):\n    return json.loads(json.dumps(value, ensure_ascii=False, default=str))\n\ndef read_unit(unit_id):\n    key = str(unit_id)\n    if key not in _units:\n        raise KeyError(\"unknown or unallowed source unit: \" + key)\n    _read_ids.append(key)\n    return _clone(_units[key])\n\ndef read_units():\n    values = []\n    for key in _units:\n        values.append(read_unit(key))\n    return values\n\ndef read_content(unit_id, max_bytes={MAX_CONTENT_BYTES}):\n    unit = read_unit(unit_id)\n    raw = unit.get(\"content_path\") or unit.get(\"source_path\")\n    candidate = Path(str(raw)).expanduser()\n    if candidate.is_symlink() or not candidate.is_file():\n        raise ValueError(\"content_path must be a regular non-symlink file\")\n    resolved = candidate.resolve()\n    if not any(str(resolved).startswith(str(root) + \"/\") or resolved == root for root in _allowed_roots):\n        raise ValueError(\"content_path is outside the task input root\")\n    limit = int(max_bytes)\n    if limit < 0 or limit > {MAX_CONTENT_BYTES}:\n        raise ValueError(\"max_bytes exceeds bounded content read\")\n    if resolved.stat().st_size > limit:\n        raise ValueError(\"content_path exceeds bounded content read\")\n    return resolved.read_text(encoding=\"utf-8\")\n\ndef emit(rows, row_accounting):\n    global _emitted\n    if _emitted:\n        raise ValueError(\"analysis_code may emit only once\")\n    if not isinstance(rows, list):\n        raise TypeError(\"emit rows must be a list\")\n    if not isinstance(row_accounting, dict):\n        raise TypeError(\"emit row_accounting must be an object\")\n    if not _read_ids:\n        raise ValueError(\"analysis_code_must_read_source\")\n    _RESULT.write_text(json.dumps({{\n        \"status\": \"completed\", \"rows\": rows,\n        \"row_accounting\": row_accounting,\n        \"read_unit_ids\": list(dict.fromkeys(_read_ids)),\n        \"read_count\": len(_read_ids),\n    }}, ensure_ascii=False), encoding=\"utf-8\")\n    _emitted = True\n\ntry:\n    _namespace = {{\n        \"__builtins__\": {{name: getattr(_builtins, name) for name in {tuple(_SAFE_BUILTINS)}}},\n        \"read_unit\": read_unit,\n        \"read_units\": read_units,\n        \"read_content\": read_content,\n        \"emit\": emit,\n    }}\n    exec(compile(_CODE.read_text(encoding=\"utf-8\"), str(_CODE), \"exec\"), _namespace, _namespace)\n    if not _emitted:\n        raise ValueError(\"analysis_code_did_not_emit\")\nexcept BaseException as exc:\n    _RESULT.write_text(json.dumps({{\n        \"status\": \"failed\",\n        \"error\": str(exc) or type(exc).__name__,\n        \"error_type\": type(exc).__name__,\n        \"read_unit_ids\": list(dict.fromkeys(_read_ids)),\n        \"read_count\": len(_read_ids),\n        \"traceback\": traceback.format_exc(limit=12),\n    }}, ensure_ascii=False), encoding=\"utf-8\")\n    raise\n"""


def run_analysis_code(
    code: str,
    *,
    task: Mapping[str, Any],
    units: Sequence[Mapping[str, Any]],
    scratch_root: str | Path,
    allowed_roots: Sequence[str | Path],
    timeout_seconds: int | float = MAX_TIMEOUT_SECONDS,
) -> dict[str, Any]:
    """Execute one model-authored analysis attempt in an isolated child."""

    started = time.monotonic()
    try:
        validate_analysis_code(code)
    except SandboxContractError as exc:
        return {
            "status": "failed",
            "error": str(exc),
            "error_code": "analysis_code_contract",
            "read_unit_ids": [],
            "read_count": 0,
            "wall_seconds": round(time.monotonic() - started, 6),
        }
    if isinstance(timeout_seconds, bool) or not isinstance(timeout_seconds, (int, float)):
        return {"status": "failed", "error": "invalid_timeout_seconds"}
    timeout = float(timeout_seconds)
    if timeout <= 0 or timeout > MAX_TIMEOUT_SECONDS:
        return {
            "status": "failed",
            "error": "timeout_exceeds_120_seconds",
            "read_unit_ids": [],
            "read_count": 0,
        }
    scratch = Path(scratch_root).expanduser().resolve()
    scratch.mkdir(parents=True, exist_ok=True)
    code_path = scratch / "analysis_code.py"
    context_path = scratch / "context.json"
    result_path = scratch / "result.json"
    runner_path = scratch / "runner.py"
    code_path.write_text(code, encoding="utf-8")
    context = {
        "task": _copy_json(dict(task)),
        "units": [_unit_for_runtime(unit) for unit in units],
        "allowed_roots": [str(Path(root).expanduser().resolve()) for root in allowed_roots],
    }
    context_path.write_text(json.dumps(context, ensure_ascii=False), encoding="utf-8")
    runner_path.write_text(
        _runner_source(code_path=code_path, context_path=context_path, result_path=result_path),
        encoding="utf-8",
    )
    environment = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "PYTHONIOENCODING": "utf-8",
        "PYTHONHASHSEED": "0",
    }
    try:
        completed = _run_bounded_process(
            [sys.executable, "-I", str(runner_path)],
            cwd=str(scratch),
            env=environment,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired as exc:
        return {
            "status": "timeout",
            "error": "analysis_code_timeout",
            "timed_out": True,
            "stdout": str(exc.stdout or ""),
            "stderr": str(exc.stderr or ""),
            "read_unit_ids": [],
            "read_count": 0,
            "wall_seconds": round(time.monotonic() - started, 6),
        }
    result: dict[str, Any] = {}
    if result_path.is_file():
        try:
            value = json.loads(result_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            value = {"status": "failed", "error": f"sandbox_result_invalid: {exc}"}
        if isinstance(value, Mapping):
            result.update(value)
    result.setdefault("status", "completed" if completed.returncode == 0 else "failed")
    result.setdefault("error", None if completed.returncode == 0 else "analysis_code_failed")
    result.setdefault("stdout", completed.stdout[-8000:])
    result.setdefault("stderr", completed.stderr[-8000:])
    result.setdefault("returncode", completed.returncode)
    result.setdefault("timed_out", False)
    result.setdefault("wall_seconds", round(time.monotonic() - started, 6))
    if completed.returncode != 0 and result.get("status") == "completed":
        result["status"] = "failed"
    return result


__all__ = [
    "MAX_CODE_BYTES",
    "MAX_CONTENT_BYTES",
    "MAX_TIMEOUT_SECONDS",
    "SandboxContractError",
    "_run_bounded_process",
    "run_analysis_code",
    "validate_analysis_code",
]
