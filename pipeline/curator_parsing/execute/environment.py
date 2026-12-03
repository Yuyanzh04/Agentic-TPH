"""Ordinary Python in a bounded article workspace on the supported Linux host."""

from __future__ import annotations
import ctypes
import ctypes.util
import json
import os
from pathlib import Path
import resource
import re
import runpy
import signal
import subprocess
import sys
import time

LANDLOCK_CREATE_RULESET = 444


def execution_available() -> bool:
    """Return whether this host can install the required Landlock/seccomp sandbox."""
    if sys.platform != "linux" or ctypes.util.find_library("seccomp") is None:
        return False
    try:
        abi = ctypes.CDLL(None, use_errno=True).syscall(LANDLOCK_CREATE_RULESET, 0, 0, 1)
    except (AttributeError, OSError, TypeError):
        return False
    return int(abi) >= 1


def _mount_entry(path: Path):
    """Return the effective mount options and type for a container path."""
    target = Path(path).resolve()
    candidates = []
    try:
        rows = Path("/proc/self/mountinfo").read_text(encoding="utf-8").splitlines()
    except OSError:
        return None
    for row in rows:
        before, separator, after = row.partition(" - ")
        if not separator:
            continue
        fields = before.split()
        tail = after.split()
        if len(fields) < 6 or not tail:
            continue
        mountpoint = re.sub(r"\\([0-7]{3})", lambda m: chr(int(m.group(1), 8)), fields[4])
        mount = Path(mountpoint)
        try:
            target.relative_to(mount)
        except ValueError:
            continue
        candidates.append((len(mount.parts), set(fields[5].split(",")), tail[0], mount))
    if not candidates:
        return None
    _, options, fs_type, mountpoint = max(candidates, key=lambda item: item[0])
    return {"options": options, "fs_type": fs_type, "mountpoint": mountpoint}


def container_shell_available(output_root: Path, source_files: list[str]) -> bool:
    """Expose the general terminal only inside a verified outer task container.

    The explicit CURATOR_ALLOW_GENERAL_SHELL=1 opt-in can be used by production
    containers too. Mount, UID, capability and no-new-privileges checks fail closed
    for ordinary host/local runs.
    """
    if os.environ.get("CURATOR_ALLOW_GENERAL_SHELL") != "1":
        return False
    if sys.platform != "linux" or os.geteuid() == 0:
        return False
    output_mount = _mount_entry(Path(output_root))
    root_mount = _mount_entry(Path("/"))
    tmp_mount = _mount_entry(Path("/tmp"))
    if (
        not output_mount
        or "rw" not in output_mount["options"]
        or output_mount["mountpoint"] == Path("/")
    ):
        return False
    if not root_mount or root_mount["mountpoint"] != Path("/") or "ro" not in root_mount["options"]:
        return False
    if not tmp_mount or tmp_mount["fs_type"] != "tmpfs" or "rw" not in tmp_mount["options"]:
        return False
    try:
        status = Path("/proc/self/status").read_text(encoding="utf-8")
    except OSError:
        return False
    if not re.search(r"^NoNewPrivs:\s+1$", status, re.MULTILINE):
        return False
    if not re.search(r"^CapEff:\s+0+$", status, re.MULTILINE):
        return False
    output = Path(output_root).resolve()
    try:
        readonly_sources = json.loads(
            os.environ.get("CURATOR_CONTAINER_READONLY_SOURCE_FILES", "[]")
        )
    except (TypeError, json.JSONDecodeError):
        return False
    if not isinstance(readonly_sources, list) or any(
        not isinstance(value, str) for value in readonly_sources
    ):
        return False
    readonly = {str(Path(value).resolve()) for value in readonly_sources}
    for value in readonly:
        mount = _mount_entry(Path(value))
        if not mount or "ro" not in mount["options"]:
            return False
    for value in source_files:
        source = Path(value).resolve()
        if str(source) in readonly:
            continue
        try:
            source.relative_to(output)
            # Materials acquired during this run live in the persistent output
            # workspace and are ordinary run artifacts.
            continue
        except ValueError:
            mount = _mount_entry(source)
            if not mount or "ro" not in mount["options"]:
                return False
    return True


def _checked(value):
    if value < 0:
        raise OSError(ctypes.get_errno(), os.strerror(ctypes.get_errno()))
    return value


def _restrict(files: list[str], workspace: Path, timeout: float, *, docker: bool = False) -> None:
    """Install syscall limits; Docker mounts replace Landlock only inside Docker."""
    libc = ctypes.CDLL(None, use_errno=True)
    library = ctypes.util.find_library("seccomp")
    if library is None:
        raise RuntimeError("article execution requires libseccomp")
    sec = ctypes.CDLL(library, use_errno=True)
    if not docker:
        abi = libc.syscall(LANDLOCK_CREATE_RULESET, 0, 0, 1)
        if abi < 1:
            raise RuntimeError("article execution requires Linux Landlock")
    resource.setrlimit(resource.RLIMIT_CPU, (max(1, int(timeout) + 1), max(1, int(timeout) + 1)))
    resource.setrlimit(resource.RLIMIT_AS, (4_000_000_000, 4_000_000_000))
    resource.setrlimit(resource.RLIMIT_FSIZE, (64_000_000, 64_000_000))
    resource.setrlimit(resource.RLIMIT_NOFILE, (128, 128))
    if not docker:

        class Ruleset(ctypes.Structure):
            _fields_ = [("handled_access_fs", ctypes.c_uint64)]

        class Beneath(ctypes.Structure):
            _pack_ = 1
            _fields_ = [("allowed_access", ctypes.c_uint64), ("parent_fd", ctypes.c_int32)]

        mask = (1 << 13) - 1
        ruleset = Ruleset(mask)
        fd = _checked(
            libc.syscall(LANDLOCK_CREATE_RULESET, ctypes.byref(ruleset), ctypes.sizeof(ruleset), 0)
        )
        libraries = [
            Path(sys.prefix),
            Path("/usr/lib"),
            Path("/usr/local/lib"),
            Path("/lib"),
            Path("/lib64"),
            Path("/etc/mime.types"),
            Path("/etc/fonts"),
            Path("/usr/share/fonts"),
            Path("/dev/null"),
            Path("/dev/urandom"),
        ]
        paths = [*libraries, *(Path(x).resolve() for x in files), workspace]
        for path in dict.fromkeys(paths):
            if not path.exists():
                if path in libraries:
                    continue
                raise FileNotFoundError(path)
            rights = (1 << 2) | ((1 << 3) if path.is_dir() else 0)
            if path == workspace:
                rights = sum(1 << x for x in (1, 2, 3, 4, 5, 7, 8, 12))
            elif path == Path("/dev/null"):
                rights |= 1 << 1
            opened = os.open(path, os.O_PATH | os.O_CLOEXEC)
            rule = Beneath(rights, opened)
            _checked(libc.syscall(445, fd, 1, ctypes.byref(rule), 0))
            os.close(opened)
        _checked(libc.prctl(38, 1, 0, 0, 0))
        _checked(libc.syscall(446, fd, 0))
        os.close(fd)
    sec.seccomp_init.argtypes = [ctypes.c_uint32]
    sec.seccomp_init.restype = ctypes.c_void_p
    sec.seccomp_syscall_resolve_name.argtypes = [ctypes.c_char_p]
    sec.seccomp_syscall_resolve_name.restype = ctypes.c_int
    sec.seccomp_rule_add.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int, ctypes.c_uint]
    sec.seccomp_load.argtypes = [ctypes.c_void_p]
    sec.seccomp_release.argtypes = [ctypes.c_void_p]
    context = sec.seccomp_init(0x7FFF0000)
    if not context:
        raise RuntimeError("seccomp initialization failed")
    denied = (
        "socket socketpair connect bind listen accept accept4 ptrace process_vm_readv "
        "process_vm_writev mount umount2 pivot_root chroot unshare setns reboot "
        "kexec_load kexec_file_load bpf perf_event_open userfaultfd open_by_handle_at "
        "truncate ftruncate chmod fchmod fchmodat chown fchown lchown fchownat "
        "kill tkill tgkill pidfd_send_signal setsid setpgid fork vfork clone clone3 "
        "io_uring_setup io_uring_enter io_uring_register mknod mknodat link linkat execve execveat"
    ).split()
    for name in denied:
        number = sec.seccomp_syscall_resolve_name(name.encode())
        if number >= 0:
            _checked(sec.seccomp_rule_add(context, 0x00050001, number, 0))
    _checked(sec.seccomp_load(context))
    sec.seccomp_release(context)


def run_python(
    code_path: Path, *, workspace: Path, input_files: list[Path], timeout_seconds: float = 120
) -> dict:
    """Run one Python program; its files persist and its actual output is returned."""
    workspace = Path(workspace).resolve()
    code_path = Path(code_path).resolve()
    code_path.relative_to(workspace)
    if timeout_seconds <= 0:
        raise ValueError("positive execution timeout required")
    workspace.mkdir(parents=True, exist_ok=True)
    policy = workspace / ".execution-policy.json"
    stdout, stderr = code_path.parent / ".stdout.log", code_path.parent / ".stderr.log"
    policy.write_text(
        json.dumps(
            {
                "files": [str(Path(p).resolve()) for p in input_files],
                "workspace": str(workspace),
                "code": str(code_path),
                "stdout": str(stdout),
                "stderr": str(stderr),
                "timeout": timeout_seconds,
            }
        )
    )
    env = {
        "PATH": "/usr/bin:/bin",
        "PYTHONIOENCODING": "utf-8",
        "TMPDIR": str(workspace),
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
        "XDG_CACHE_HOME": str(workspace / ".cache"),
        "MPLCONFIGDIR": str(workspace / ".matplotlib"),
    }
    started = time.monotonic()
    timed_out = False
    backend = os.environ.get("CURATOR_PYTHON_SANDBOX", "landlock")
    if backend not in {"landlock", "docker"}:
        raise ValueError("CURATOR_PYTHON_SANDBOX must be landlock or docker")
    if backend == "docker":
        site = (
            Path(sys.prefix)
            / "lib"
            / f"python{sys.version_info.major}.{sys.version_info.minor}"
            / "site-packages"
        )
        if not site.is_dir():
            raise RuntimeError("Docker article sandbox requires the project site-packages")
        image = os.environ.get("CURATOR_PYTHON_DOCKER_IMAGE", "python:3.11-slim")
        name = f"curator-article-{os.getpid()}-{time.time_ns()}"
        command = [
            "docker",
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
            str(workspace),
            "--mount",
            f"type=bind,src={workspace},dst={workspace}",
            "--mount",
            f"type=bind,src={site},dst=/venv-site,readonly",
            "--mount",
            f"type=bind,src={Path(__file__).resolve()},dst=/sandbox/environment.py,readonly",
        ]
        for path in dict.fromkeys(Path(p).resolve() for p in input_files):
            if not path.is_file() or path.is_symlink():
                raise ValueError(f"Docker article input is unavailable or symlinked: {path}")
            command += ["--mount", f"type=bind,src={path},dst={path},readonly"]
        for key, value in env.items():
            command += ["-e", f"{key}={value}"]
        command += [
            "-e",
            "PYTHONPATH=/venv-site",
            "-e",
            "PYTHONDONTWRITEBYTECODE=1",
            image,
            "/usr/local/bin/python",
            "-B",
            "/sandbox/environment.py",
            "--docker-child",
            str(policy),
        ]
    else:
        command = [
            sys.executable,
            "-I",
            "-B",
            str(Path(__file__).resolve()),
            "--child",
            str(policy),
        ]
    with stdout.open("wb") as out, stderr.open("wb") as err:
        cli_output = (workspace / ".docker-cli.log").open("wb") if backend == "docker" else None
        try:
            process = subprocess.Popen(
                command,
                cwd=workspace,
                env=None if backend == "docker" else env,
                stdout=cli_output or out,
                stderr=cli_output or err,
                start_new_session=True,
            )
            try:
                process.wait(timeout=timeout_seconds)
            except subprocess.TimeoutExpired:
                timed_out = True
                if backend == "docker":
                    subprocess.run(
                        ["docker", "rm", "-f", name],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        timeout=10,
                        check=False,
                    )
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.wait()
        finally:
            if cli_output is not None:
                cli_output.close()
        if backend == "docker" and process.returncode != 0 and stderr.stat().st_size == 0:
            err.write((workspace / ".docker-cli.log").read_bytes()[-16000:])

    def tail(path):
        with path.open("rb") as stream:
            stream.seek(max(0, path.stat().st_size - 16000))
            return stream.read().decode("utf-8", errors="replace")

    return {
        "returncode": process.returncode,
        "timed_out": timed_out,
        "status": "timeout" if timed_out else "completed" if process.returncode == 0 else "failed",
        "stdout": tail(stdout),
        "stderr": tail(stderr),
        "wall_seconds": time.monotonic() - started,
        "stdout_path": str(stdout),
        "stderr_path": str(stderr),
    }


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] not in {"--child", "--docker-child"}:
        raise SystemExit("internal Python execution bootstrap")
    policy = json.loads(Path(sys.argv[2]).read_text())
    docker = sys.argv[1] == "--docker-child"
    if docker:
        for descriptor, key in ((1, "stdout"), (2, "stderr")):
            fd = os.open(policy[key], os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            os.dup2(fd, descriptor)
            os.close(fd)
    _restrict(policy["files"], Path(policy["workspace"]), float(policy["timeout"]), docker=docker)
    runpy.run_path(policy["code"], run_name="__main__")

__all__ = ["container_shell_available", "execution_available", "run_python"]
