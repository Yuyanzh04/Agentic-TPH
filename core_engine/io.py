"""Shared atomic file I/O, JSON/JSONL readers, and directory lock primitives."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping, Sequence
import contextlib
import json
import os
from pathlib import Path
import shutil
import time
from typing import Any
import uuid


def atomic_write_text(path: str | Path, content: str, *, fsync: bool = True) -> None:
    """Atomically write UTF-8 text via a PID+UUID temp file in the destination directory."""
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f".{dest.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        with tmp.open("w", encoding="utf-8") as handle:
            handle.write(content)
            if fsync:
                handle.flush()
                os.fsync(handle.fileno())
        os.replace(tmp, dest)
    except BaseException:
        with contextlib.suppress(OSError):
            tmp.unlink(missing_ok=True)
        raise


def atomic_write_json(
    path: str | Path,
    payload: Any,
    *,
    indent: int = 2,
    sort_keys: bool = True,
    fsync: bool = True,
) -> None:
    """Atomically serialize a JSON payload with UTF-8 encoding and trailing newline."""
    text = (
        json.dumps(payload, ensure_ascii=False, indent=indent, sort_keys=sort_keys, default=str)
        + "\n"
    )
    atomic_write_text(path, text, fsync=fsync)


def atomic_write_jsonl(
    path: str | Path,
    rows: Iterable[Mapping[str, Any]],
    *,
    sort_keys: bool = False,
    fsync: bool = True,
) -> None:
    """Atomically write an iterable of mapping rows as UTF-8 JSON Lines."""
    content = "".join(
        json.dumps(dict(r), ensure_ascii=False, sort_keys=sort_keys, default=str) + "\n"
        for r in rows
    )
    atomic_write_text(path, content, fsync=fsync)


def read_json_or_jsonl(
    path: str | Path,
    *,
    container_keys: Sequence[str] = ("items", "records", "targets", "authors", "papers", "rows"),
) -> list[dict[str, Any]]:
    """Read a list of mapping records from a JSONL or JSON file (supporting common wrappers)."""
    src = Path(path)
    if not src.is_file():
        return []
    raw = src.read_text(encoding="utf-8").strip()
    if not raw:
        return []
    if src.suffix.lower() == ".jsonl":
        out: list[dict[str, Any]] = []
        for line in raw.splitlines():
            s = line.strip()
            if s:
                obj = json.loads(s)
                if isinstance(obj, Mapping):
                    out.append(dict(obj))
        return out
    parsed = json.loads(raw)
    if isinstance(parsed, list):
        return [dict(x) for x in parsed if isinstance(x, Mapping)]
    if isinstance(parsed, Mapping):
        for key in container_keys:
            val = parsed.get(key)
            if isinstance(val, list):
                return [dict(x) for x in val if isinstance(x, Mapping)]
        return [dict(parsed)]
    return []


@contextlib.contextmanager
def directory_lock(
    lock_dir: str | Path,
    *,
    stale_seconds: float = 90.0,
    poll_seconds: float = 0.05,
) -> Iterator[None]:
    """Acquire an atomic filesystem directory lock, clearing stale lock dirs after timeout."""
    ld = Path(lock_dir)
    ld.parent.mkdir(parents=True, exist_ok=True)
    while True:
        try:
            ld.mkdir()
            break
        except FileExistsError:
            try:
                if time.time() - ld.stat().st_mtime > stale_seconds:
                    shutil.rmtree(ld, ignore_errors=True)
                    continue
            except OSError:
                pass
            time.sleep(poll_seconds)
    try:
        yield
    finally:
        with contextlib.suppress(OSError):
            ld.rmdir()
