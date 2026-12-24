"""Read-only mapping of explicit MHC alleles to curated sequence references."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping


UNKNOWN = "(UNK)"


def load_mapping(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise ValueError(f"missing sequence mapping: {path}")
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"sequence mapping must be an object: {path}")
    return value


class HlaMapper:
    """Resolve an exact allele or an unambiguous stored prefix."""

    def __init__(self, custom_path: Path, full_path: Path) -> None:
        self.custom = load_mapping(custom_path)
        self.full = load_mapping(full_path)
        self._prefix: dict[str, list[str]] = {}
        for key in self.full:
            parts = key.split(":")
            for size in range(2, len(parts)):
                self._prefix.setdefault(":".join(parts[:size]), []).append(key)

    @staticmethod
    def _valid(entry: Mapping[str, Any]) -> bool:
        return all(
            str(entry.get(name) or "") not in {"", UNKNOWN}
            for name in ("full sequence", "clip sequence", "short sequence")
        )

    def resolve(self, allele: str) -> tuple[dict[str, str] | None, str | None]:
        allele = str(allele or "").strip()
        for source, table in (("hitph_custom_exact", self.custom), ("ipd_exact", self.full)):
            entry = table.get(allele)
            if isinstance(entry, Mapping) and self._valid(entry):
                return {
                    "hla.full.seq": str(entry["full sequence"]),
                    "hla.clip.seq": str(entry["clip sequence"]),
                    "hla.short.seq": str(entry["short sequence"]),
                }, source
        candidates = self._prefix.get(allele, [])
        valid = [
            key
            for key in sorted(candidates)
            if isinstance(self.full.get(key), Mapping) and self._valid(self.full[key])
        ]
        sequences = {
            tuple(
                str(self.full[key][name])
                for name in ("full sequence", "clip sequence", "short sequence")
            )
            for key in valid
        }
        if len(sequences) == 1:
            full, clip, short = next(iter(sequences))
            return {
                "hla.full.seq": full,
                "hla.clip.seq": clip,
                "hla.short.seq": short,
            }, "ipd_unique_prefix"
        return None, None
