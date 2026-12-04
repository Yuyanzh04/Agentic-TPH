"""Deterministic source-link and literal-grounding checks after collection prefiltering."""

from __future__ import annotations

import copy
import json
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from . import NORMALIZATION_CONTRACT_VERSION
from .normalization import is_amino_acid_sequence

_DERIVED_UNIT_TYPES = frozenset(
    {
        "analysis",
        "analysis_output",
        "execution",
        "transcription",
        "literal_transcription",
    }
)
_VISUAL_UNIT_TYPES = frozenset({"image", "image_region", "visual_render", "figure"})
_IMAGE_SUFFIXES = frozenset({".png", ".jpg", ".jpeg", ".tif", ".tiff", ".gif", ".webp", ".bmp"})


def _is_visual_unit(unit: Mapping[str, Any]) -> bool:
    utype = str(unit.get("unit_type") or unit.get("kind") or "").casefold()
    extraction = str(unit.get("extraction_path") or "").casefold()
    role = str(unit.get("source_role") or unit.get("unit_role") or "").casefold()
    if utype in _VISUAL_UNIT_TYPES or extraction == "visual_render":
        return True
    if role in {"original_image", "pdf_original_pixels"}:
        return True
    media_type = str(unit.get("mime_type") or unit.get("media_type") or "").casefold()
    cpath = str(unit.get("content_path") or "")
    return media_type.startswith("image/") or Path(cpath).suffix.casefold() in _IMAGE_SUFFIXES


def _unit_literal_haystack(unit: Mapping[str, Any], session_path: str | Path | None) -> str:
    parts: list[str] = []
    for k in ("text", "rows", "values", "value"):
        val = unit.get(k)
        if val is not None:
            parts.append(json.dumps(val, ensure_ascii=False) if not isinstance(val, str) else val)
    if str(unit.get("unit_type") or "").casefold() == "native_table" and session_path:
        table_payload = unit.get("table_payload")
        reference = (
            table_payload.get("path") if isinstance(table_payload, Mapping) else table_payload
        )
        if isinstance(reference, str) and reference:
            article_root = Path(session_path).resolve().parent
            payload_path = Path(reference)
            if not payload_path.is_absolute():
                payload_path = article_root / payload_path
            try:
                resolved = payload_path.resolve()
                resolved.relative_to((article_root / "source_work" / "table_payloads").resolve())
                if resolved.is_file():
                    parts.append(resolved.read_text(encoding="utf-8", errors="replace"))
            except (OSError, ValueError):
                pass
    cpath = unit.get("content_path")
    if not parts and cpath:
        cp = Path(str(cpath))
        if cp.is_file() and cp.suffix.casefold() in {
            ".txt",
            ".csv",
            ".tsv",
            ".xml",
            ".html",
            ".md",
            ".json",
        }:
            try:
                parts.append(cp.read_text(encoding="utf-8", errors="replace"))
            except OSError:
                pass
    combined = " ".join(parts)
    return re.sub(r"\s+", "", combined).upper()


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
    """Resolve cited original-source links, verify literal sequence grounding, and apply prefilter routing."""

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

    def _verify_sequence_literals(
        self, record: Mapping[str, Any], cited_units: list[Mapping[str, Any]], session_path: str
    ) -> tuple[bool, list[str], str]:
        if any(_is_visual_unit(u) for u in cited_units):
            return True, [], "locator_verified_visual_source"
        if all(str(u.get("unit_type") or "") == "structured_channel_table" for u in cited_units):
            return True, [], "locator_verified_structured_channel"

        haystacks = [_unit_literal_haystack(u, session_path) for u in cited_units]
        combined_haystack = " ".join(h for h in haystacks if h)
        if not combined_haystack:
            return True, [], "locator_only_binary_source"

        all_partial_row_dicts = all(
            isinstance(u.get("values"), Mapping) and u.get("text") is None and u.get("rows") is None
            for u in cited_units
        )
        row_dict_keys = {
            str(k).casefold()
            for u in cited_units
            if isinstance(u.get("values"), Mapping)
            for k in u["values"].keys()
        }

        norm = (record.get("prefilter") or {}).get("normalized") or record.get("normalized") or {}
        norm_fields = norm.get("normalized_fields") or {}
        prov = (
            record.get("field_provenance")
            if isinstance(record.get("field_provenance"), Mapping)
            else {}
        )
        raw_fields = record.get("fields") if isinstance(record.get("fields"), Mapping) else {}

        checks: list[tuple[str, str]] = []
        for canon_path, raw_alias in (
            ("antigen.epitope", "peptide"),
            ("beta.cdr3", "cdr3_beta"),
            ("alpha.cdr3", "cdr3_alpha"),
        ):
            if canon_path == "alpha.cdr3" and all_partial_row_dicts:
                if not any(
                    "alpha" in k or "cdr3a" in k or "cdr3_a" in k or "tra" in k
                    for k in row_dict_keys
                ):
                    continue
            fprov = prov.get(raw_alias) if isinstance(prov, Mapping) else None
            if isinstance(fprov, Mapping) and str(fprov.get("mechanism") or "").lower() == "join":
                continue
            val = str(norm.get(canon_path) or "").strip().upper()
            if not val or not is_amino_acid_sequence(val):
                continue
            raw_entry = norm_fields.get(canon_path) if isinstance(norm_fields, Mapping) else None
            raw_seq = str((raw_entry or {}).get("raw") or val).strip().upper()
            candidates = [re.sub(r"\s+", "", val)]
            if raw_seq and is_amino_acid_sequence(raw_seq):
                candidates.append(re.sub(r"\s+", "", raw_seq))
            for v_key in (
                "tcr_alpha_v_domain_aa",
                "alpha_variable_domain_sequence",
                "tcr_beta_v_domain_aa",
                "beta_variable_domain_sequence",
                "full_alpha",
                "full_beta",
            ):
                v_raw = str(raw_fields.get(v_key) or "").strip().upper()
                if v_raw and val in v_raw:
                    candidates.append(re.sub(r"\s+", "", v_raw))
            if not any(c and c in combined_haystack for c in candidates):
                checks.append((canon_path, val))

        if checks:
            return False, [name for name, _ in checks], "locator_and_literal_check_failed"
        return True, [], "locator_and_literal_verified"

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
                "verification_tier": "unlinked",
                "reason": "extraction lacks per-record source unit references",
                "source_ids": [],
                "missing_source_ids": [],
                "check_scope": "direct_extraction",
                "model_verification_performed": False,
                "human_verified": False,
            }
        if missing:
            return {
                "observation_id": record["observation_id"],
                "status": "source_link_missing",
                "verification_tier": "broken_source_link",
                "reason": "extraction cites source units absent from saved original sources",
                "source_ids": sorted(references),
                "missing_source_ids": missing,
                "check_scope": "source_linked_extraction",
                "model_verification_performed": False,
                "human_verified": False,
            }

        cited_unit_objs = [units[uid] for uid in sorted(references)]
        literals_ok, unmatched_fields, tier = self._verify_sequence_literals(
            record, cited_unit_objs, session_path
        )
        if not literals_ok:
            return {
                "observation_id": record["observation_id"],
                "status": "source_content_mismatch",
                "verification_tier": tier,
                "reason": (
                    "cited text/table source units do not contain extracted sequence literals: "
                    + ", ".join(unmatched_fields)
                ),
                "source_ids": sorted(references),
                "unmatched_fields": unmatched_fields,
                "check_scope": "source_linked_extraction",
                "model_verification_performed": False,
                "human_verified": False,
            }

        return {
            "observation_id": record["observation_id"],
            "status": "source_linked_extraction",
            "verification_tier": tier,
            "reason": "extraction source references resolve to original source units and pass literal sequence checks",
            "source_ids": sorted(references),
            "check_scope": "source_linked_extraction",
            "model_verification_performed": False,
            "human_verified": False,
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
