#!/usr/bin/env python3
"""Strict compatibility shim for Curator's fixed Docker execution profile inside an article-only outer container."""

from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import re
import sys

IMAGE = "python:3.11-slim"
EXECUTABLE = "/usr/local/bin/python"
ENVIRONMENT = (
    Path(__file__).resolve().parents[2] / "pipeline/curator_parsing/execute/environment.py"
)
NAME = re.compile(r"^curator-article-\d+-\d+$")
ENV_KEYS = {
    "PATH": "/usr/bin:/bin",
    "PYTHONIOENCODING": "utf-8",
    "OPENBLAS_NUM_THREADS": "1",
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
    "PYTHONDONTWRITEBYTECODE": "1",
}


def _within(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def _file(value: str) -> Path:
    p = Path(value)
    if p.is_symlink():
        raise ValueError("symlink paths are denied")
    resolved = p.resolve(strict=True)
    if not resolved.is_file():
        raise ValueError("expected an ordinary file")
    return resolved


def _config(env):
    required = {
        "CURATOR_BENCHMARK_OUTPUT_ROOT",
        "CURATOR_BENCHMARK_ALLOWED_SOURCE_FILES",
    }
    missing = sorted(required - set(env))
    if missing:
        raise ValueError("missing article execution policy: " + ", ".join(missing))
    root = Path(env["CURATOR_BENCHMARK_OUTPUT_ROOT"])
    native = Path(env.get("CURATOR_BENCHMARK_NATIVE_ROOT", str(root / "native")))
    if root.is_symlink() or not root.is_dir():
        raise ValueError("article output root is unavailable")
    root = root.resolve(strict=True)
    if native.is_symlink() or not native.is_dir():
        raise ValueError("article native output root is unavailable")
    native = native.resolve(strict=True)
    if not _within(native, root) or native == root:
        raise ValueError("native output must be a child of article output")
    raw = json.loads(env["CURATOR_BENCHMARK_ALLOWED_SOURCE_FILES"])
    if not isinstance(raw, list) or not raw:
        raise ValueError("article source allowlist must be nonempty")
    sources = {_file(str(x)) for x in raw}
    if len(sources) != len(raw):
        raise ValueError("article source allowlist contains duplicate paths")
    site = (
        Path(sys.prefix)
        / "lib"
        / f"python{sys.version_info.major}.{sys.version_info.minor}"
        / "site-packages"
    ).resolve(strict=True)
    fixed_site = env.get("CURATOR_BENCHMARK_SITE_PACKAGES")
    if fixed_site and Path(fixed_site).resolve(strict=True) != site:
        raise ValueError("site-packages path is not the fixed Curator environment")
    environment = ENVIRONMENT.resolve(strict=True)
    fixed_environment = env.get("CURATOR_BENCHMARK_ENVIRONMENT_PY")
    if fixed_environment and Path(fixed_environment).resolve(strict=True) != environment:
        raise ValueError("environment.py path is not the fixed production module")
    if env.get("CURATOR_PYTHON_DOCKER_IMAGE", IMAGE) != IMAGE:
        raise ValueError("only the fixed Python execution image is accepted")
    return root, native, sources, site, environment


def _mount(value):
    fields = {}
    flags = set()
    for part in value.split(","):
        if "=" in part:
            key, val = part.split("=", 1)
            if key in fields:
                raise ValueError("duplicate mount field")
            fields[key] = val
        else:
            flags.add(part)
    if set(fields) != {"type", "src", "dst"} or fields["type"] != "bind":
        raise ValueError("only explicit bind mounts are accepted")
    if flags not in (set(), {"readonly"}):
        raise ValueError("unsupported mount flags")
    return Path(fields["src"]).resolve(strict=True), fields["dst"], "readonly" in flags


def validate_run(argv, environ=None):
    if not argv or argv[0] != "run":
        raise ValueError("only the fixed Docker run operation is allowed")
    env = dict(os.environ if environ is None else environ)
    root, native, sources, site, environment = _config(env)
    if len(argv) < 30:
        raise ValueError("incomplete native Docker invocation")
    name = argv[5] if len(argv) > 5 else ""
    if not NAME.fullmatch(name):
        raise ValueError("invalid Curator child name")
    fixed = [
        "run",
        "--rm",
        "--pull",
        "never",
        "--name",
        name,
        "--network",
        "none",
        "--read-only",
        "--cap-drop",
        "ALL",
        "--security-opt",
        "no-new-privileges",
        "--userns",
        "host",
        "--user",
        "0:0",
        "--pids-limit",
        "64",
        "--memory",
        "4g",
        "--workdir",
    ]
    if argv[: len(fixed)] != fixed:
        raise ValueError("Docker flags differ from the fixed isolation profile")
    i = len(fixed)
    workspace = Path(argv[i]).resolve(strict=True)
    i += 1
    if not _within(workspace, root) or not workspace.is_dir():
        raise ValueError("workspace must be inside this article output")
    if not _within(workspace, native):
        raise ValueError("workspace must be inside this article's native output")
    policy_path = workspace / ".execution-policy.json"
    if policy_path.is_symlink() or not policy_path.is_file():
        raise ValueError("execution policy must be a regular article workspace file")
    policy = json.loads(policy_path.read_text(encoding="utf-8"))
    keys = {"files", "workspace", "code", "stdout", "stderr", "timeout"}
    if not isinstance(policy, dict) or set(policy) != keys:
        raise ValueError("execution policy schema mismatch")
    if Path(policy["workspace"]).resolve(strict=True) != workspace:
        raise ValueError("workspace policy mismatch")
    code = _file(str(policy["code"]))
    if not _within(code, workspace):
        raise ValueError("code must be inside the article workspace")
    raw_logs = [Path(str(policy[k])) for k in ("stdout", "stderr")]
    if any(p.is_symlink() for p in raw_logs):
        raise ValueError("log paths may not be symlinks")
    logs = [p.resolve(strict=False) for p in raw_logs]
    expected_logs = [code.parent / ".stdout.log", code.parent / ".stderr.log"]
    if logs != expected_logs or logs[0] == logs[1] or not all(_within(p, native) for p in logs):
        raise ValueError("logs must be the fixed distinct paths inside this article workspace")
    if any(p.exists() and not p.is_file() for p in logs):
        raise ValueError("log paths must be ordinary files")
    timeout = policy["timeout"]
    if (
        isinstance(timeout, bool)
        or not isinstance(timeout, (int, float))
        or not 0 < timeout <= 3600
    ):
        raise ValueError("execution timeout exceeds the fixed safety ceiling")
    if not isinstance(policy["files"], list):
        raise ValueError("execution file list is invalid")
    files, seen = [], set()
    for value in policy["files"]:
        if not isinstance(value, str):
            raise ValueError("execution file paths must be strings")
        p = _file(value)
        if p in seen:
            raise ValueError("duplicate execution file")
        seen.add(p)
        if p not in sources and not _within(p, native):
            raise ValueError("execution file is outside this article's inputs and native output")
        files.append(p)
    mounts = []
    while i < len(argv) and argv[i] == "--mount":
        if i + 1 >= len(argv):
            raise ValueError("incomplete bind mount")
        mounts.append(_mount(argv[i + 1]))
        i += 2
    expected = [
        (workspace, str(workspace), False),
        (site, "/venv-site", True),
        (environment, "/sandbox/environment.py", True),
    ]
    expected.extend((p, str(p), True) for p in files)
    if mounts != expected:
        raise ValueError(
            "mounts do not match this article's approved inputs "
            f"(received {mounts!r}; expected {expected!r})"
        )
    passed = {}
    while i < len(argv) and argv[i] == "-e":
        if i + 1 >= len(argv) or "=" not in argv[i + 1]:
            raise ValueError("invalid explicit Docker environment")
        key, value = argv[i + 1].split("=", 1)
        if key in passed:
            raise ValueError("duplicate Docker environment key")
        passed[key] = value
        i += 2
    expected_env = {
        **ENV_KEYS,
        "TMPDIR": str(workspace),
        "XDG_CACHE_HOME": str(workspace / ".cache"),
        "MPLCONFIGDIR": str(workspace / ".matplotlib"),
        "PYTHONPATH": "/venv-site",
    }
    if passed != expected_env:
        raise ValueError("Docker environment contains unexpected values")
    suffix = [
        IMAGE,
        EXECUTABLE,
        "-B",
        "/sandbox/environment.py",
        "--docker-child",
        str(policy_path),
    ]
    if argv[i:] != suffix:
        raise ValueError("Docker image or command is not the production execution request")
    child_env = {
        **ENV_KEYS,
        "TMPDIR": str(workspace),
        "XDG_CACHE_HOME": str(workspace / ".cache"),
        "MPLCONFIGDIR": str(workspace / ".matplotlib"),
        "PYTHONPATH": str(site),
    }
    return [sys.executable, "-B", str(environment), "--docker-child", str(policy_path)], child_env


def handle_shim(argv, environ=None):
    if argv[:2] == ["rm", "-f"]:
        if len(argv) != 3 or not NAME.fullmatch(argv[2]):
            raise ValueError("cleanup accepts only a Curator child name")
        # No Docker container exists in this backend. The parent run_python timeout
        # handler immediately kills this shim child process group after this no-op.
        return 0
    command, child_env = validate_run(argv, environ)
    os.execve(command[0], command, child_env)
    raise AssertionError("execve returned")


def install_shim(directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    if directory.is_symlink():
        raise ValueError("shim directory may not be a symlink")
    shim = directory / "docker"
    target = Path(__file__).resolve()
    if shim.exists() or shim.is_symlink():
        if not shim.is_symlink() or shim.resolve(strict=True) != target:
            raise FileExistsError("refusing to overwrite another docker executable")
    else:
        shim.symlink_to(target)
    return shim


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    if Path(sys.argv[0]).name == "docker" or args[:1] == ["--shim"]:
        if args[:1] == ["--shim"]:
            args.pop(0)
        try:
            return handle_shim(args)
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            print(f"curator docker shim rejected request: {exc}", file=sys.stderr)
            return 125
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    install = sub.add_parser("install")
    install.add_argument("--directory", type=Path, required=True)
    parsed = parser.parse_args(args)
    print(install_shim(parsed.directory))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
