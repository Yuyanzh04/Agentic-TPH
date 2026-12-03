"""Write complete JSONL outputs and share explicitly identical transport aliases."""

from __future__ import annotations

import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from uuid import uuid4


def write_rows(path: Path, rows) -> str:
    """Replace a complete output without mutating an existing hard-linked alias."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, prefix="." + path.name + ".", delete=False
        ) as stream:
            temporary = Path(stream.name)
            for row in rows:
                stream.write(json.dumps(dict(row), ensure_ascii=False, default=str) + "\n")
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return str(path.resolve())


def alias_rows(source: Path, target: Path) -> str:
    """Publish an identical output name on the same filesystem without a copy.

    Call only for transport aliases whose rows are identical by contract.
    Writers must replace outputs, rather than truncate their shared inode.
    """
    source, target = Path(source), Path(target)
    temporary = target.with_name("." + target.name + "." + uuid4().hex)
    try:
        os.link(source, temporary)
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)
    return str(target.resolve())
