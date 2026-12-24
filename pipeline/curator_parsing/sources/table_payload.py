"""Persistent, on-demand payloads for native table observations."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Mapping


_SAFE_UNIT = re.compile(r"[^A-Za-z0-9_.-]+")


class TablePayloadStore:
    """Keep complete table values and optional styles outside article_session.json."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self._cached_path: Path | None = None
        self._cached_payload: dict[str, Any] | None = None

    def _filename(self, unit_id: str) -> str:
        name = _SAFE_UNIT.sub("_", str(unit_id)).strip("._") or "table"
        return f"{name}.json"

    def _path(self, unit_id: str) -> Path:
        return self.root / self._filename(unit_id)

    def save(
        self,
        unit_id: str,
        rows: list[list[Any]],
        *,
        raw_cells: list[list[dict[str, Any]]] | None = None,
    ) -> str:
        """Write a complete source payload once and return its relative reference."""
        target = self._path(unit_id)
        temporary = target.with_suffix(target.suffix + ".tmp")
        payload: dict[str, Any] = {
            "version": 1,
            "unit_id": str(unit_id),
            "rows": rows,
        }
        if raw_cells is not None:
            payload["raw_cells"] = raw_cells
        temporary.write_text(json.dumps(payload, ensure_ascii=False, default=str))
        temporary.replace(target)
        self._cached_path = target.resolve()
        self._cached_payload = payload
        return str(target.relative_to(self.root.parent.parent))

    def load(self, reference: str | Mapping[str, Any]) -> dict[str, Any]:
        """Load one payload using the persisted relative reference."""
        if isinstance(reference, Mapping):
            reference = reference.get("path")
        if not isinstance(reference, str) or not reference:
            raise ValueError("table payload reference is missing")
        path = Path(reference)
        if not path.is_absolute():
            path = self.root.parent.parent / path
        path = path.resolve()
        path.relative_to(self.root.resolve())
        if path != self._cached_path:
            self._cached_payload = json.loads(path.read_text())
            self._cached_path = path
        return self._cached_payload


def hydrate_table_unit(
    unit: Mapping[str, Any], session_path: str | Path, *, include_raw_cells: bool = False
) -> dict[str, Any]:
    """Resolve one persisted native-table reference for downstream consumers."""
    if unit.get("unit_type") != "native_table" or not unit.get("table_payload"):
        return dict(unit)
    article_root = Path(session_path).resolve().parent
    store = TablePayloadStore(article_root / "source_work" / "table_payloads")
    payload = store.load(unit["table_payload"])
    view = dict(unit)
    if isinstance(payload.get("rows"), list):
        view["rows"] = payload["rows"]
    if include_raw_cells and isinstance(payload.get("raw_cells"), list):
        view["raw_cells"] = payload["raw_cells"]
    return view
