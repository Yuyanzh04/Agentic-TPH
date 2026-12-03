"""Deterministic source-link receipt checks after collection prefiltering."""

from __future__ import annotations

import copy
import json
from collections.abc import Mapping
from pathlib import Path

from . import NORMALIZATION_CONTRACT_VERSION

_DERIVED_UNIT_TYPES = frozenset(
    {
        "analysis",
        "analysis_output",
        "execution",
        "transcription",
        "literal_transcription",
    }
)


def _has_original_source(unit: object, session_path: str | Path | None = None) -> bool:
    """Return True when a saved session unit carries or points to original source content."""
    if not isinstance(unit, Mapping):
        return False
    unit_type = str(unit.get("unit_type") or "").casefold()
    kind = str(unit.get("evidence_kind") or "").split(";", 1)[0].strip().casefold()
    if unit_type in _DERIVED_UNIT_TYPES or kind.startswith("generated"):
        return False
    if any(unit.get(key) is not None for key in ("text", "rows", "values", "value")):
        return True
    path = unit.get("content_path")
    if path and Path(str(path)).is_file():
        return True
    if unit_type == "native_table" and session_path:
        table_payload = unit.get("table_payload")
        reference = (
            table_payload.get("path") if isinstance(table_payload, Mapping) else table_payload
        )
        if isinstance(reference, str) and reference:
            article_root = Path(session_path).resolve().parent
            table_root = (article_root / "source_work" / "table_payloads").resolve()
            payload_path = Path(reference)
            if not payload_path.is_absolute():
                payload_path = article_root / payload_path
            try:
                payload_path = payload_path.resolve()
                payload_path.relative_to(table_root)
            except (OSError, ValueError):
                return False
            return payload_path.is_file()
    return False


class SourceVerification:
    """Resolve cited original-source links and apply deterministic prefilter routing."""

    def __init__(
        self,
        *,
        env_file=None,
        output_dir=None,
        final_output_dir=None,
        backend=None,
        receipts=None,
        record_contract_version=NORMALIZATION_CONTRACT_VERSION,
        source_linked_mode=True,
    ):
        self.sessions: dict[str, dict] = {}
        self.retained: dict[str, set[str]] = {}
        self.receipts: dict[str, dict] = copy.deepcopy(receipts or {})
        self.env_file = env_file
        self.output_dir = output_dir
        self.final_output_dir = final_output_dir or output_dir
        self.backend = backend
        self.record_contract_version = record_contract_version
        self.source_linked_mode = bool(source_linked_mode)

    def _source_linked_receipt(self, record: Mapping, session: Mapping, session_path: str) -> dict:
        from pipeline.curator_parsing.record_support import _refs

        references = _refs(
            {
                "source": record.get("source"),
                "field_provenance": record.get("field_provenance"),
                "semantic_evidence": record.get("semantic_evidence"),
            }
        )
        units = {**session.get("catalog", {}), **session.get("observed", {})}
        missing = sorted(
            unit_id
            for unit_id in references
            if unit_id not in units
            or not isinstance(units[unit_id], Mapping)
            or units[unit_id].get("unit_id") != unit_id
            or not _has_original_source(units[unit_id], session_path)
        )
        if not references:
            return {
                "observation_id": record["observation_id"],
                "status": "direct_extraction_unlinked",
                "reason": "direct extraction retained without a per-record source locator",
                "source_ids": [],
                "missing_source_ids": [],
                "check_scope": "direct_extraction",
                "model_verification_performed": False,
            }
        if missing:
            return {
                "observation_id": record["observation_id"],
                "status": "source_link_missing",
                "reason": "extraction cites source units absent from saved original sources",
                "source_ids": sorted(references),
                "missing_source_ids": missing,
                "check_scope": "source_linked_extraction",
                "model_verification_performed": False,
            }
        return {
            "observation_id": record["observation_id"],
            "status": "source_linked_extraction",
            "reason": "extraction source references resolve to saved original source units",
            "source_ids": sorted(references),
            "check_scope": "source_linked_extraction",
            "model_verification_performed": False,
        }

    def prepare(self, records) -> None:
        for record in records:
            decision = record.get("prefilter")
            if not isinstance(decision, dict):
                raise TypeError("source verification requires saved prefilter output")
            if decision.get("contract_version") != "curator-prefilter-v2":
                raise ValueError("regenerate collection prefilter output with the current contract")
            if not decision["verification_needed"]:
                continue
            rid = record["observation_id"]
            if rid in self.receipts:
                continue
            path = str(record.get("verification_context", {}).get("session_path") or "")
            if not path:
                raise ValueError("Retained record has no original-source session")
            if path not in self.sessions:
                self.sessions[path] = json.loads(Path(path).read_text(encoding="utf-8"))
            self.retained.setdefault(path, set()).add(rid)
            self.receipts[rid] = self._source_linked_receipt(record, self.sessions[path], path)

    def check(self, record):
        from pipeline.curator_parsing.quality import verify_prefiltered

        result = verify_prefiltered(record, self.receipts.get(record["observation_id"]))
        result[0]["contract_version"] = self.record_contract_version
        return result
