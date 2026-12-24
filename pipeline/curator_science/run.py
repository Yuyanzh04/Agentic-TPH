"""Normalize and route Curator records against non-destructive cross-species MHC and provenance contracts."""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
import tomllib
from collections import Counter
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Mapping

from . import NORMALIZATION_CONTRACT_VERSION, SOURCE_VERIFICATION_CONTRACT_VERSION
from pipeline.curator_parsing.verify.field_aliases import _SOURCE_FIELD_ALIASES
from .conflicts import add_observation, add_public_refs, create_index, detect
from .gate import REJECTION_REASONS, profile_group
from .normalization import (
    is_amino_acid_sequence,
    normalize_cdr3,
    normalize_gene,
    normalize_mhc,
    normalize_peptide,
    normalized_field,
)

DEFAULT_RULES_PATH = Path(__file__).resolve().parent / "config/rules.toml"

OUTPUT_FILES = (
    "normalized_records.jsonl",
    "cross_conflicts.jsonl",
    "strict_view.jsonl",
    "gate_rejections.jsonl",
    "auxiliary_sets.jsonl",
    "gate_report.json",
)

_FIELD_ALIASES: dict[str, tuple[str, ...]] = {
    "cdr3_alpha": (
        "cdr3_alpha",
        "cdr3_alpha_extended_aa",
        "cdr3_alpha_extended",
        "cdr3a_extended",
        "tcr_1_cdr_3",
        "alpha_cdr3",
        "tcr_alpha_cdr3",
        "cdr3_alpha_sequence",
        "cdr3_alpha_aa",
        "cdr3_a_aa",
        "cdr3a",
    ),
    "alpha_cdr3": ("alpha_cdr3", "cdr3_alpha"),
    "cdr3_beta": (
        "cdr3_beta",
        "cdr3_beta_extended_aa",
        "cdr3_beta_extended",
        "cdr3b_extended",
        "tcr_2_cdr_3",
        "beta_cdr3",
        "tcr_beta_cdr3",
        "cdr3_beta_sequence",
        "cdr3_beta_aa",
        "cdr3_b_aa",
        "cdr3b",
    ),
    "beta_cdr3": ("beta_cdr3", "cdr3_beta"),
}
_FIELD_ALIASES.update(
    {
        name: tuple(dict.fromkeys((*_FIELD_ALIASES.get(name, ()), name, *aliases)))
        for name, aliases in _SOURCE_FIELD_ALIASES.items()
    }
)

_VDOMAIN_CDR3_RE = re.compile(
    r"[YF][A-Z](C[A-Z]{3,30}[FW])(?:(?:[GAW][A-Z]G[TSINQ]|G[A-Z]{2}T)[A-Z][LVIM]|GNVLHCGSGT)"
)

_LOCATOR_ANCHOR_GROUPS = {
    "article_id": "article",
    "reference_id": "article",
    "source_unit_id": "unit",
    "asset_id": "asset",
    "object_id": "object",
    "source_path": "path",
    "content_path": "path",
    "file": "path",
    "member_path": "member",
    "media_member": "member",
}
_LOCATOR_ANCHORS = tuple(_LOCATOR_ANCHOR_GROUPS)


def _commit() -> str:
    supplied = os.environ.get("CURATOR_SOURCE_CODE_COMMIT", "").strip().lower()
    if supplied:
        if len(supplied) != 40 or any(ch not in "0123456789abcdef" for ch in supplied):
            raise ValueError("CURATOR_SOURCE_CODE_COMMIT must be a full Git SHA")
        return supplied
    root = Path(__file__).resolve().parents[2]
    proc = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=root,
        check=False,
        capture_output=True,
        text=True,
    )
    return proc.stdout.strip() if proc.returncode == 0 and proc.stdout.strip() else "unknown"


def _jsonl(path: Path) -> Iterator[dict[str, Any]]:
    if not path.is_file():
        raise ValueError(f"missing input file: {path}")
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSON: {exc}") from exc
            if not isinstance(record, dict):
                raise ValueError(f"{path}:{line_number}: record must be a JSON object")
            yield record


def _public_records(root: Path) -> Iterator[dict[str, Any]]:
    if not root.exists():
        raise ValueError(f"missing public reference path: {root}")
    paths = [root] if root.is_file() else sorted(path for path in root.rglob("*") if path.is_file())
    for path in paths:
        name = path.name.lower()
        if name.endswith((".jsonl", ".jsonl.gz")):
            yield from _jsonl(path)
        elif name.endswith((".csv", ".csv.gz")):
            opener = gzip.open if name.endswith(".gz") else open
            with opener(path, "rt", encoding="utf-8", newline="") as handle:
                yield from csv.DictReader(handle)


def _field(record: Mapping[str, Any], name: str) -> Any:
    fields = record.get("fields")
    if not isinstance(fields, Mapping):
        raise ValueError(f"record {record.get('observation_id')}: fields must be an object")
    aliases = _FIELD_ALIASES.get(name, (name,))
    for alias in aliases:
        if (
            alias in fields
            and fields[alias] is not None
            and (not isinstance(fields[alias], str) or fields[alias].strip())
        ):
            return fields[alias]
    for alias in aliases:
        if alias in fields:
            return fields[alias]
    return None


def _extract_vdomain_cdr3(seq: Any) -> str | None:
    if not isinstance(seq, str) or not seq.strip():
        return None
    matches = _VDOMAIN_CDR3_RE.findall(seq.strip().upper()[:155])
    return matches[-1] if matches else None


def _field_provenance(provenance: Mapping[str, Any], name: str) -> Any:
    aliases = list(_FIELD_ALIASES.get(name, (name,)))
    if name == "cdr3_alpha":
        aliases.extend(
            (
                "tcr_alpha_v_domain_aa",
                "alpha_variable_domain_sequence",
                "tcr_alpha_seq",
                "tcr_1_seq",
                "tcra",
            )
        )
    elif name == "cdr3_beta":
        aliases.extend(
            (
                "tcr_beta_v_domain_aa",
                "beta_variable_domain_sequence",
                "tcr_beta_seq",
                "tcr_2_seq",
                "tcrb",
            )
        )
    for alias in aliases:
        if alias in provenance and provenance[alias] is not None:
            return provenance[alias]
    return None


def _association(
    record: Mapping[str, Any],
) -> tuple[str, Any, str, str | None, str | None, list[str]]:
    association = (
        record.get("association") if isinstance(record.get("association"), Mapping) else {}
    )
    semantic = (
        record.get("semantic_decision")
        if isinstance(record.get("semantic_decision"), Mapping)
        else {}
    )
    association_status = str(association.get("status") or "").strip().lower()
    semantic_status = str(semantic.get("association_status") or "").strip().lower()
    conflicts: list[str] = []
    if association_status and semantic_status and association_status != semantic_status:
        conflicts.append("association_semantic_conflict")
    status = semantic_status or association_status or "association_unknown"

    def canonical_label(value: Any) -> Any:
        if value in (1, "1", True):
            return 1
        if value in (0, "0", False):
            return 0
        return value

    if "label" in association and "label" in semantic:
        if canonical_label(association.get("label")) != canonical_label(semantic.get("label")):
            conflicts.append("association_semantic_conflict")
    label = association["label"] if "label" in association else semantic.get("label")
    nature = str(semantic.get("evidence_nature") or "")
    evidence_kind = semantic.get("evidence_kind")
    if evidence_kind is None:
        evidence_kind = association.get("evidence_kind")
    attribution = semantic.get("label_attribution")
    evidence_kind_value = (
        evidence_kind.strip() if isinstance(evidence_kind, str) and evidence_kind.strip() else None
    )
    return (
        status,
        label,
        nature,
        evidence_kind_value,
        str(attribution) if attribution else None,
        list(dict.fromkeys(conflicts)),
    )


def _anchor_groups(locator: Mapping[str, Any]) -> dict[str, set[str]]:
    result: dict[str, set[str]] = {}
    for name, group in _LOCATOR_ANCHOR_GROUPS.items():
        value = str(locator.get(name) or "").strip()
        if value:
            result.setdefault(group, set()).add(value)
    return result


def _valid_span(span: Any) -> bool:
    return (
        isinstance(span, (list, tuple))
        and len(span) == 2
        and all(isinstance(item, int) and not isinstance(item, bool) and item >= 0 for item in span)
        and span[0] <= span[1]
    )


def _valid_bbox(bbox: Any) -> tuple[float, float, float, float] | None:
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        return None
    try:
        values = tuple(float(item) for item in bbox)
    except (TypeError, ValueError):
        return None
    if not all(math.isfinite(item) for item in values):
        return None
    x0, y0, x1, y1 = values
    return values if (x1 > x0 and y1 > y0) else None


def _coordinates(
    locator: Mapping[str, Any], parent: Mapping[str, Any] | None = None
) -> dict[str, set[Any]]:
    parent = parent or {}
    result: dict[str, set[Any]] = {}
    if locator.get("row") is not None:
        result.setdefault("row", set()).add(str(locator["row"]))
    if locator.get("column") is not None:
        result.setdefault("column", set()).add(str(locator["column"]))
    cell = locator.get("cell") if locator.get("cell") is not None else parent.get("cell")
    if isinstance(cell, Mapping):
        if cell.get("row") is not None:
            result.setdefault("row", set()).add(str(cell["row"]))
        if cell.get("column") is not None:
            result.setdefault("column", set()).add(str(cell["column"]))
    elif cell is not None:
        result.setdefault("cell", set()).add(str(cell))
    for name in ("page", "block_index", "sheet", "member_path", "media_member", "frame"):
        if locator.get(name) is not None:
            result.setdefault(name, set()).add(str(locator[name]))
    span = locator.get("char_span")
    if isinstance(span, (list, tuple)) and len(span) == 2:
        result.setdefault("char_span", set()).add((span[0], span[1]))
    bbox = _valid_bbox(locator.get("bbox"))
    if bbox is not None:
        result.setdefault("bbox", set()).add(bbox)
    return result


def _physical_locator(locator: Any, parent: Mapping[str, Any] | None = None) -> bool:
    if not isinstance(locator, Mapping):
        return False
    if locator.get("bbox") is not None and _valid_bbox(locator.get("bbox")) is None:
        return False
    if locator.get("char_span") is not None and not _valid_span(locator.get("char_span")):
        return False
    anchors = _anchor_groups(locator)
    coordinates = _coordinates(locator, parent)
    if any(len(values) != 1 for values in (*anchors.values(), *coordinates.values())):
        return False
    physical = coordinates.keys() & {
        "row",
        "cell",
        "page",
        "char_span",
        "block_index",
        "frame",
        "bbox",
    }
    return bool(anchors and physical)


def _with_provenance_anchors(
    locator: Mapping[str, Any], provenance: Mapping[str, Any]
) -> Mapping[str, Any]:
    inherited = {
        name: provenance[name]
        for name in _LOCATOR_ANCHORS
        if str(provenance.get(name) or "").strip()
    }
    source_units = provenance.get("source_unit_ids")
    if (
        "source_unit_id" not in inherited
        and isinstance(source_units, list)
        and len(source_units) == 1
    ):
        inherited["source_unit_id"] = source_units[0]
    return {**inherited, **locator}


def _embedded_locator(value: Any) -> Mapping[str, Any] | None:
    if not isinstance(value, Mapping):
        return None
    nested = value.get("source_locator")
    return nested if isinstance(nested, Mapping) else value


def _source_locators(source: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    inherited = {
        name: source[name] for name in _LOCATOR_ANCHORS if str(source.get(name) or "").strip()
    }
    article_ids = source.get("article_ids")
    if "article_id" not in inherited and isinstance(article_ids, list) and len(article_ids) == 1:
        inherited["article_id"] = article_ids[0]
    candidates = (
        [source["source_locator"]] if isinstance(source.get("source_locator"), Mapping) else []
    )
    if isinstance(source.get("source_locators"), list):
        candidates.extend(item for item in source["source_locators"] if isinstance(item, Mapping))
    return [{**inherited, **item} for item in candidates]


def _field_locators(
    provenance: Any,
) -> list[tuple[Mapping[str, Any], Mapping[str, Any]]]:
    if not isinstance(provenance, Mapping) or not isinstance(
        provenance.get("source_locators"), list
    ):
        return []
    result = [
        (_with_provenance_anchors(item, provenance), provenance)
        for item in provenance["source_locators"]
        if isinstance(item, Mapping)
    ]
    mechanism = str(provenance.get("mechanism") or "").strip().lower()
    if mechanism == "broadcast":
        for name in ("source_claim_locator", "source_claim", "target_locator"):
            locator = _embedded_locator(provenance.get(name))
            if locator is not None:
                locator = _with_provenance_anchors(locator, provenance)
                if locator not in [item for item, _ in result]:
                    result.append((locator, provenance))
    elif mechanism == "join" and isinstance(provenance.get("joined_from"), list):
        for endpoint in provenance["joined_from"]:
            locator = _embedded_locator(endpoint)
            if locator is not None:
                locator = _with_provenance_anchors(locator, provenance)
                if locator not in [item for item, _ in result]:
                    result.append((locator, provenance))
    return result


def _same_evidence_location(
    source_locator: Mapping[str, Any],
    field_locator: Mapping[str, Any],
    field_parent: Mapping[str, Any],
) -> bool:
    source_coordinates = _coordinates(source_locator)
    field_coordinates = _coordinates(field_locator, field_parent)
    if any(
        len(values) != 1 for values in (*source_coordinates.values(), *field_coordinates.values())
    ):
        return False
    source_anchors = _anchor_groups(source_locator)
    field_anchors = _anchor_groups(field_locator)
    shared_anchor_groups = source_anchors.keys() & field_anchors.keys()
    if not shared_anchor_groups or any(
        source_anchors[name] != field_anchors[name] for name in shared_anchor_groups
    ):
        return False
    shared_coordinates = source_coordinates.keys() & field_coordinates.keys()
    if not shared_coordinates or any(
        source_coordinates[name] != field_coordinates[name] for name in shared_coordinates
    ):
        return False
    return True


def _valid_source_unit_ids(provenance: Mapping[str, Any], locator_count: int) -> bool:
    raw_units = provenance.get("source_unit_ids")
    if not isinstance(raw_units, list) or not raw_units:
        return False
    clean = [item.strip() for item in raw_units if isinstance(item, str) and item.strip()]
    return len(clean) == len(raw_units) and len(clean) in {1, locator_count}


def _locatable(
    provenance: Any,
    *,
    record: Mapping[str, Any] | None = None,
    field_name: str | None = None,
) -> bool:
    del record, field_name
    if not isinstance(provenance, Mapping):
        return False
    raw_locators = provenance.get("source_locators")
    if (
        not isinstance(raw_locators, list)
        or not raw_locators
        or not all(isinstance(item, Mapping) for item in raw_locators)
    ):
        return False
    locators = [_with_provenance_anchors(item, provenance) for item in raw_locators]
    if not all(_physical_locator(locator, provenance) for locator in locators):
        return False
    mechanism = str(provenance.get("mechanism") or "").strip().lower()
    if mechanism == "literal":
        return _valid_source_unit_ids(provenance, len(locators))
    if mechanism in {"text_layer", "text"}:
        return all(
            _valid_span(locator.get("char_span"))
            or (locator.get("page") is not None and locator.get("block_index") is not None)
            for locator in locators
        )
    if mechanism == "broadcast":
        claim = _embedded_locator(
            provenance.get("source_claim_locator") or provenance.get("source_claim")
        )
        target = _embedded_locator(provenance.get("target_locator"))
        return bool(
            str(provenance.get("scope_claim_id") or "").strip()
            and claim
            and target
            and _physical_locator(claim)
            and _physical_locator(target)
        )
    if mechanism == "join":
        joined = provenance.get("joined_from")
        endpoints = [_embedded_locator(item) for item in joined] if isinstance(joined, list) else []
        if len(endpoints) >= 2 and all(
            endpoint and _physical_locator(endpoint) for endpoint in endpoints
        ):
            return True
        return bool(
            provenance.get("joined_from_record_id")
            and _valid_source_unit_ids(provenance, len(locators))
        )
    return False


def _source_locatable(source: Any) -> bool:
    if not isinstance(source, Mapping):
        return False
    anchors = (
        source.get("article_id"),
        source.get("source_unit_id"),
        source.get("asset_id"),
        source.get("content_path"),
        source.get("source_path"),
    )
    list_anchors = (source.get("article_ids"), source.get("source_unit_ids"))
    anchored = any(str(item or "").strip() for item in anchors) or any(
        isinstance(items, list) and any(str(item).strip() for item in items)
        for items in list_anchors
    )
    raw_candidates = []
    if source.get("source_locator") is not None:
        raw_candidates.append(source.get("source_locator"))
    if source.get("source_locators") is not None:
        raw_candidates.extend(
            source["source_locators"] if isinstance(source.get("source_locators"), list) else [None]
        )
    candidates = _source_locators(source)
    return (
        bool(candidates)
        and len(candidates) == len(raw_candidates)
        and all(_physical_locator(item) for item in candidates)
        and (
            anchored
            or any(
                bool(
                    item.get("source_path")
                    or item.get("content_path")
                    or item.get("asset_id")
                    or item.get("file")
                )
                for item in candidates
            )
        )
    )


def _source_matches_key_fields(
    source: Any,
    provenance: Mapping[str, Any],
    field_names: list[str],
) -> bool:
    if not isinstance(source, Mapping):
        return False
    source_candidates = _source_locators(source)
    for name in field_names:
        fields = _field_locators(_field_provenance(provenance, name))
        if not fields or not all(
            any(
                _same_evidence_location(source_locator, field_locator, field_parent)
                for source_locator in source_candidates
            )
            for field_locator, field_parent in fields
        ):
            return False
    return True


def normalize_record(
    record: Mapping[str, Any],
    *,
    contract_version: str = NORMALIZATION_CONTRACT_VERSION,
) -> dict[str, Any]:
    from pipeline.curator_parsing.verify.field_aliases import mapped_record

    source_fields = dict(record["fields"])
    record = mapped_record(record)
    source_normalizations = record.get("source_normalizations")
    if not isinstance(source_normalizations, Mapping):
        source_normalizations = record.get("normalized_fields")
    source_normalizations = (
        deepcopy(dict(source_normalizations))
        if isinstance(source_normalizations, Mapping)
        else None
    )
    record_id = record.get("observation_id")
    if not isinstance(record_id, str) or not record_id:
        raise ValueError("every Curator record requires a non-empty observation_id")
    provenance = record.get("field_provenance")
    if not isinstance(provenance, Mapping):
        raise ValueError(f"record {record_id}: field_provenance must be an object")
    source = record.get("source")
    if not isinstance(source, Mapping):
        raise ValueError(f"record {record_id}: source must be an object")

    effective_fields = dict(record["fields"])
    record = {**record, "fields": effective_fields}

    raw_alpha = _field(record, "cdr3_alpha")
    if not (
        isinstance(raw_alpha, str)
        and raw_alpha.strip().upper().startswith("C")
        and raw_alpha.strip().upper()[-1:] in {"F", "W"}
    ):
        for vkey in (
            "tcr_alpha_v_domain_aa",
            "alpha_variable_domain_sequence",
            "tcr_alpha_seq",
            "tcr_1_seq",
            "tcra",
        ):
            ext_a = _extract_vdomain_cdr3(effective_fields.get(vkey))
            if ext_a:
                raw_alpha = ext_a
                effective_fields["cdr3_alpha"] = ext_a
                break
    raw_alpha_sec = (
        effective_fields.get("cdr3_alpha_secondary")
        or effective_fields.get("cdr3_alpha_2")
        or effective_fields.get("secondary_cdr3_alpha")
    )
    if (
        isinstance(raw_alpha, str)
        and isinstance(raw_alpha_sec, str)
        and raw_alpha.strip()
        and raw_alpha_sec.strip()
        and raw_alpha.strip().upper() != raw_alpha_sec.strip().upper()
    ):
        effective_fields.setdefault(
            "alpha_chain_candidates", [raw_alpha.strip(), raw_alpha_sec.strip()]
        )
        for alias in ("cdr3_alpha", "alpha.cdr3", "alpha_cdr3", "cdr3a"):
            if alias in effective_fields:
                effective_fields[alias] = None
        raw_alpha = None

    raw_beta = _field(record, "cdr3_beta")
    if not (
        isinstance(raw_beta, str)
        and raw_beta.strip().upper().startswith("C")
        and raw_beta.strip().upper()[-1:] in {"F", "W"}
    ):
        for vkey in (
            "tcr_beta_v_domain_aa",
            "beta_variable_domain_sequence",
            "tcr_beta_seq",
            "tcr_2_seq",
            "tcrb",
        ):
            ext_b = _extract_vdomain_cdr3(effective_fields.get(vkey))
            if ext_b:
                raw_beta = ext_b
                effective_fields["cdr3_beta"] = ext_b
                break
    raw_beta_sec = (
        effective_fields.get("cdr3_beta_secondary")
        or effective_fields.get("cdr3_beta_2")
        or effective_fields.get("secondary_cdr3_beta")
    )
    if (
        isinstance(raw_beta, str)
        and isinstance(raw_beta_sec, str)
        and raw_beta.strip()
        and raw_beta_sec.strip()
        and raw_beta.strip().upper() != raw_beta_sec.strip().upper()
    ):
        effective_fields.setdefault(
            "beta_chain_candidates", [raw_beta.strip(), raw_beta_sec.strip()]
        )
        for alias in ("cdr3_beta", "beta.cdr3", "beta_cdr3", "cdr3b"):
            if alias in effective_fields:
                effective_fields[alias] = None
        raw_beta = None

    raw_peptide = _field(record, "peptide")
    raw_mhc = _field(record, "mhc")
    parser_normalized_mhc = _field(record, "mhc_parser_normalized")
    mhc = normalize_mhc(
        raw_mhc,
        class_hint=_field(record, "mhc_class"),
        species_hint=_field(record, "mhc_species"),
    )
    alpha = normalize_cdr3(raw_alpha)
    beta = normalize_cdr3(raw_beta)
    peptide = normalize_peptide(raw_peptide)
    peptide_sequence_valid = bool(peptide and len(peptide) >= 5 and is_amino_acid_sequence(peptide))
    if not peptide_sequence_valid and raw_peptide is not None:
        if isinstance(raw_peptide, str) and raw_peptide.strip():
            effective_fields.setdefault("epitope_name", raw_peptide.strip())
        for alias in (
            "peptide",
            "antigen.epitope",
            "minimal_epitope",
            "peptide_sequence",
            "peptide_seq",
            "epitope_sequence",
        ):
            if alias in effective_fields:
                effective_fields[alias] = None
        peptide = None

    (
        status,
        label,
        evidence_nature,
        evidence_kind,
        label_attribution,
        association_conflicts,
    ) = _association(record)

    mhc_ev_type = (
        str(
            effective_fields.get("mhc_evidence_type")
            or effective_fields.get("mhc_evidence")
            or effective_fields.get("mhc_basis")
            or ""
        )
        .strip()
        .lower()
    )
    if mhc_ev_type and (
        mhc_ev_type.startswith("predicted")
        or ("predicted" in mhc_ev_type and "only" in mhc_ev_type)
        or mhc_ev_type in {"prediction", "prediction_only", "computational_prediction"}
    ):
        status = "candidate_only_prediction_only_MHC"
        label = None
        if "association_status" in effective_fields:
            effective_fields["association_status"] = status
        if "label" in effective_fields:
            effective_fields["label"] = None

    has_pred_aff_score = any(
        (
            k.lower().startswith("predicted_affinity_score")
            or "ergo" in k.lower()
            or "nettcr" in k.lower()
        )
        and effective_fields.get(k) not in (None, "")
        for k in effective_fields
    )
    has_exp_assay_field = any(
        effective_fields.get(k) not in (None, "")
        for k in (
            "assay",
            "assay_name",
            "assay_type",
            "experimental_assay",
            "binding_assay",
            "functional_assay",
            "tetramer_reagent",
        )
    )
    if has_pred_aff_score and not has_exp_assay_field:
        status = "association_unknown"
        label = None
        if "association_status" in effective_fields:
            effective_fields["association_status"] = status
        if "label" in effective_fields:
            effective_fields["label"] = None

    assay_text_lower = str(
        effective_fields.get("assay_name") or effective_fields.get("assay") or ""
    ).lower()
    if (
        effective_fields.get("clonotype_proportion_raw") not in (None, "")
        and "peptide-expanded til" in assay_text_lower
        and not any(
            tok in assay_text_lower
            for tok in (
                "tetramer",
                "dextramer",
                "multimer",
                "transduc",
                "transfect",
                "re-express",
                "clone",
            )
        )
    ):
        status = "association_unknown"
        label = None
        if "association_status" in effective_fields:
            effective_fields["association_status"] = status
        if "label" in effective_fields:
            effective_fields["label"] = None

    fmap = record.get("field_mapping") if isinstance(record.get("field_mapping"), Mapping) else {}
    pep_map_reason = str(
        (fmap.get("peptide") or {}).get("reason")
        if isinstance(fmap.get("peptide"), Mapping)
        else ""
    ).lower()
    mhc_map_reason = str(
        (fmap.get("mhc") or {}).get("reason") if isinstance(fmap.get("mhc"), Mapping) else ""
    ).lower()
    if (
        "not experimentally mapped" in pep_map_reason
        or "not determined experimentally" in mhc_map_reason
    ) and "tandem minigene" in assay_text_lower:
        status = "association_unknown"
        label = None
        if "association_status" in effective_fields:
            effective_fields["association_status"] = status
        if "label" in effective_fields:
            effective_fields["label"] = None

    verdicts = record.get("verdicts") if isinstance(record.get("verdicts"), Mapping) else {}
    verification_failed = any(
        isinstance(verdicts.get(name), Mapping) and verdicts[name].get("status") == "fail"
        for name in ("existence", "structure", "row_conservation")
    )
    pending_reviews = record.get("manual_review_pending")
    if not isinstance(pending_reviews, list):
        pending_reviews = []
    manual_review_flags: list[str] = []
    for review in pending_reviews:
        if not isinstance(review, Mapping):
            continue
        impact = str(review.get("impact") or "").strip().lower()
        if impact in {"identity", "pairing", "experimental_interpretation"}:
            flag = f"manual_review:{impact}"
            if flag not in manual_review_flags:
                manual_review_flags.append(flag)
    measurement_review_pending = any(
        isinstance(review, Mapping)
        and str(review.get("impact") or "").strip().lower() == "measurement"
        for review in pending_reviews
    )
    review_flags = list(record.get("review_flags") or [])
    for flag in manual_review_flags:
        if flag not in review_flags:
            review_flags.append(flag)
    verification_requires_review = bool(review_flags) or any(
        isinstance(verdicts.get(name), Mapping)
        and str(verdicts[name].get("status") or "").lower() in {"review", "needs_review"}
        for name in ("existence", "structure", "row_conservation")
    )
    if record.get("delivery_policy") == "direct_v1":
        verification_failed = (record.get("quality_control", {}).get("structure") or {}).get(
            "status"
        ) == "fail"
        review_flags = manual_review_flags
        verification_requires_review = bool(review_flags)

    article_ids = source.get("article_ids") if isinstance(source.get("article_ids"), list) else []
    source_key = str(
        record.get("assembly", {}).get("source_record_key")
        if isinstance(record.get("assembly"), Mapping)
        else ""
    )
    if not source_key:
        source_key = str(source.get("source_locator") or record_id)
    chain_scope = str(
        _field(record, "chain_scope")
        or (
            "paired_ab"
            if alpha and beta
            else "alpha_only"
            if alpha
            else "beta_only"
            if beta
            else "none"
        )
    )
    present_raw_fields = [
        name
        for name, raw in (
            ("cdr3_alpha", raw_alpha),
            ("cdr3_beta", raw_beta),
            ("peptide", raw_peptide),
            ("mhc", raw_mhc),
        )
        if raw is not None and str(raw).strip()
    ]
    required_provenance = [
        name
        for name in present_raw_fields
        if not _locatable(_field_provenance(provenance, name), record=record, field_name=name)
    ]
    contract_failures: list[str] = list(association_conflicts)
    if not (alpha or beta) or peptide is None:
        contract_failures.append("required_field_missing")
    if raw_mhc is None or str(raw_mhc).strip() == "":
        contract_failures.append("mhc_raw_missing")
    direct_extraction = record.get("delivery_policy") == "direct_v1"
    if required_provenance and not direct_extraction:
        contract_failures.append("required_provenance_missing")
    source_evidence_located = bool(
        _source_locatable(source)
        and _source_matches_key_fields(source, provenance, present_raw_fields)
    )
    if (
        not source_evidence_located
        and not direct_extraction
        and "required_provenance_missing" not in contract_failures
    ):
        contract_failures.append("required_provenance_missing")
    chain_evidence_located = bool(
        _locatable(
            _field_provenance(provenance, "cdr3_alpha"), record=record, field_name="cdr3_alpha"
        )
        or _locatable(
            _field_provenance(provenance, "cdr3_beta"), record=record, field_name="cdr3_beta"
        )
    )
    positive_evidence_located = bool(
        source_evidence_located
        and chain_evidence_located
        and all(
            _locatable(_field_provenance(provenance, name), record=record, field_name=name)
            for name in present_raw_fields
        )
    )
    strict_positive_evidence_located = bool(
        source_evidence_located
        and _locatable(
            _field_provenance(provenance, "peptide"), record=record, field_name="peptide"
        )
        and _locatable(_field_provenance(provenance, "mhc"), record=record, field_name="mhc")
        and chain_evidence_located
    )
    normalized_fields = {
        "alpha.cdr3": normalized_field(
            raw_alpha,
            alpha,
            "exact_cdr3_v1",
            _field_provenance(provenance, "cdr3_alpha"),
        ),
        "beta.cdr3": normalized_field(
            raw_beta,
            beta,
            "exact_cdr3_v1",
            _field_provenance(provenance, "cdr3_beta"),
        ),
        "antigen.epitope": normalized_field(
            raw_peptide,
            peptide,
            "peptide_format_v1",
            _field_provenance(provenance, "peptide"),
        ),
        "mhc.allele": normalized_field(
            raw_mhc,
            mhc.value,
            mhc.normalization_version,
            _field_provenance(provenance, "mhc"),
        ),
    }
    record_kind_value = _field(record, "observation_kind")
    if record_kind_value is None or (
        isinstance(record_kind_value, str) and not record_kind_value.strip()
    ):
        record_kind_value = _field(record, "record_kind")
    if record_kind_value is None or (
        isinstance(record_kind_value, str) and not record_kind_value.strip()
    ):
        semantic_decision = record.get("semantic_decision")
        if isinstance(semantic_decision, Mapping):
            record_kind_value = semantic_decision.get("record_kind")
    record_kind = str(record_kind_value or "")
    result: dict[str, Any] = {
        "schema_version": 1,
        "contract_version": contract_version,
        "observation_id": record_id,
        "source_observation_key": source_key,
        "source_database": str(
            _field(record, "source_database") or (article_ids[0] if article_ids else "")
        ),
        "source_release": str(_field(record, "source_release") or ""),
        "source_record_id": str(_field(record, "source_record_id") or record_id),
        "source_row_number": _field(record, "source_row_number"),
        "source_url": str(_field(record, "source_url") or ""),
        "reference_id": str(
            _field(record, "reference_id") or (article_ids[0] if article_ids else "")
        ),
        "association_status": status,
        "label": label,
        "record_kind": record_kind,
        "evidence_kind": evidence_kind,
        "evidence_nature": evidence_nature,
        "label_attribution": label_attribution,
        "positive_evidence_located": positive_evidence_located,
        "strict_positive_evidence_located": strict_positive_evidence_located,
        "contract_failures": contract_failures,
        "required_provenance_missing_fields": required_provenance,
        "chain_scope": chain_scope,
        "tcr_origin": str(_field(record, "tcr_origin") or "unspecified"),
        "alpha.cdr3": alpha,
        "beta.cdr3": beta,
        "alpha.v": normalize_gene(_field(record, "v_alpha")),
        "alpha.j": normalize_gene(_field(record, "j_alpha")),
        "beta.v": normalize_gene(_field(record, "v_beta")),
        "beta.j": normalize_gene(_field(record, "j_beta")),
        "antigen.epitope": peptide,
        "peptide_sequence_valid": peptide_sequence_valid,
        "mhc.allele": mhc.value,
        "mhc.parser_normalized": parser_normalized_mhc,
        "mhc.alpha.allele": mhc.chain_alpha,
        "mhc.beta.allele": mhc.chain_beta,
        "mhc.class": mhc.mhc_class,
        "mhc.species": mhc.species,
        "mhc.raw": mhc.raw,
        "mhc_status": mhc.status,
        "mhc_candidates": list(mhc.candidates),
        "mhc_identity_key": mhc.identity_key,
        "mhc_normalization_version": mhc.normalization_version,
        "mhc_resolution": mhc.resolution,
        "mhc_normalize_uncertain": mhc.uncertain,
        "mhc_normalize_reason": mhc.reason,
        "tcr.species": str(
            _field(record, "tcr_species") or _field(record, "host_species") or "unknown"
        ),
        "verification_confidence": None
        if record.get("delivery_policy") == "direct_v1"
        else float(record.get("confidence") or 0.0),
        "delivery_policy": record.get("delivery_policy"),
        "verification_failed": verification_failed,
        "verification_requires_review": verification_requires_review,
        "review_flags": review_flags,
        "manual_review_pending": list(pending_reviews),
        "uncertainty_flag": bool(manual_review_flags) or measurement_review_pending,
        "uncertainty_reasons": [
            str(item.get("reason") or "") for item in pending_reviews if isinstance(item, Mapping)
        ],
        "uncertainty_confidence": [
            item["preferred_interpretation"].get("confidence")
            for item in pending_reviews
            if isinstance(item, Mapping)
            and isinstance(item.get("preferred_interpretation"), Mapping)
        ],
        "preferred_interpretations": [
            deepcopy(item["preferred_interpretation"])
            for item in pending_reviews
            if isinstance(item, Mapping)
            and isinstance(item.get("preferred_interpretation"), Mapping)
        ],
        "scope_claim_id": next(
            (
                item.get("scope_claim_id")
                for item in provenance.values()
                if isinstance(item, Mapping) and item.get("scope_claim_id")
            ),
            None,
        ),
        "normalized_fields": normalized_fields,
        "field_provenance": dict(provenance),
        "literal_refs": record.get("literal_refs", {}),
        "literal_fields": record.get("literal_fields", {}),
        "native_literal_fields": record.get("native_literal_fields", {}),
        "symbol_sensitive_fields": record.get("symbol_sensitive_fields", []),
        "raw_fields": source_fields,
        "effective_fields": effective_fields,
        "field_corrections": {},
        "source": source,
    }
    if source_normalizations is not None:
        result["source_normalizations"] = source_normalizations
    for annotation in (
        "peptide_modifications",
        "peptide_role",
        "peptide_qc_flag",
        "peptide_raw_value",
        "minimal_epitope",
        "minimal_epitope_basis",
    ):
        result[annotation] = _field(record, annotation)
    return result


def _write_line(handle: Any, payload: Mapping[str, Any]) -> None:
    handle.write(
        json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n"
    )


def run_pipeline(
    records_path: Path | None,
    public_refs: Path,
    output_dir: Path,
    rules_path: Path,
    *,
    source_records: list[dict[str, Any]] | None = None,
    database_repository: Any | None = None,
    science_run_id: str | None = None,
    source_run_id: str | None = None,
    source_branch: str | None = None,
    source_run_status: str | None = None,
    source_verification_status: str | None = None,
    env_file: Path | None = None,
    verification_backend=None,
    verification_receipts=None,
    resume: bool = False,
    source_verification_mode: bool = False,
) -> dict[str, Any]:
    report_name = (
        "source_verification_report.json" if source_verification_mode else "gate_report.json"
    )
    previous_report_for_history = None
    if output_dir.exists():
        if not resume:
            raise ValueError(f"output directory already exists: {output_dir}")
        previous = json.loads((output_dir / report_name).read_text(encoding="utf-8"))
        previous_records_path = previous.get("input_paths", {}).get("records")
        if not source_verification_mode and previous_records_path != str(records_path):
            previous_report_for_history = previous
        elif previous_records_path != str(records_path):
            raise ValueError("resumed output belongs to another checked input")
    if records_path is None and source_records is None:
        raise ValueError(
            "Curator normalization and admission require file records or database source records"
        )
    if database_repository is not None and not science_run_id:
        raise ValueError("database science mode requires --run-id")
    with rules_path.open("rb") as handle:
        rules = tomllib.load(handle)
    minimum_confidence = float(rules["gate"]["minimum_confidence"])
    started = time.monotonic()
    started_at = datetime.now(timezone.utc).isoformat()
    implementation_commit = _commit()
    staging = output_dir.with_name(f"{output_dir.name}.partial.{os.getpid()}-{time.monotonic_ns()}")
    staging.mkdir(parents=True)
    if previous_report_for_history is not None:
        history_path = staging / "gate_report_history.jsonl"
        existing_history = output_dir / "gate_report_history.jsonl"
        if existing_history.is_file():
            shutil.copyfile(existing_history, history_path)
        history_reports = []
        if history_path.is_file():
            with history_path.open(encoding="utf-8") as handle:
                for line in handle:
                    if line.strip():
                        history_reports.append(json.loads(line))
        if previous_report_for_history not in history_reports:
            with history_path.open("a", encoding="utf-8") as handle:
                handle.write(
                    json.dumps(previous_report_for_history, ensure_ascii=False, sort_keys=True)
                    + "\n"
                )
    from .verification import SourceVerification

    verification = SourceVerification(
        env_file=env_file,
        output_dir=staging,
        final_output_dir=output_dir,
        backend=verification_backend,
        receipts=verification_receipts,
        record_contract_version=(
            SOURCE_VERIFICATION_CONTRACT_VERSION
            if source_verification_mode
            else NORMALIZATION_CONTRACT_VERSION
        ),
        source_linked_mode=True,
    )
    occurrence_receipts = []
    counts = Counter()
    rejection_reasons = Counter()
    auxiliary_profiles = Counter()
    strict_profiles = Counter()
    normalizers = Counter()
    all_gate_reasons = Counter()
    admission_rows: list[dict[str, Any]] = []
    strata = Counter()
    tcr_species = Counter()
    mhc_classes = Counter()
    try:
        database = create_index(staging / "conflicts.sqlite")
        handles = {
            name: (staging / name).open("w", encoding="utf-8")
            for name in OUTPUT_FILES
            if name.endswith(".jsonl")
        }
        try:
            if source_records is None:
                input_records = ((record, None) for record in _jsonl(records_path))  # type: ignore[arg-type]
            else:
                input_records = (
                    (item["raw_record"], int(item["collection_record_id"]))
                    for item in source_records
                )

            def checked_batches(items):
                from itertools import islice

                iterator = iter(items)
                while batch := list(islice(iterator, 32)):
                    verification.prepare([record for record, _ in batch])
                    yield from batch

            for record, collection_record_id in checked_batches(input_records):
                counts["input_records"] += 1
                normalized, disposition, profile, reasons, consumers, receipt = verification.check(
                    record
                )
                occurrence_receipts.append(receipt)
                for field in normalized["normalized_fields"].values():
                    normalizers[field["normalizer"]] += 1
                if any(reason not in REJECTION_REASONS for reason in reasons):
                    raise ValueError(
                        f"record {normalized['observation_id']}: unsupported gate reason {reasons}"
                    )
                normalized["consumer_admission"] = consumers
                normalized["disposition"] = disposition
                normalized["profile"] = profile
                normalized["profile_group"] = profile_group(normalized)
                normalized["gate_reasons"] = reasons
                all_gate_reasons.update(reasons)
                if database_repository is not None:
                    admission_rows.append(
                        {
                            "science_run_id": science_run_id,
                            "collection_record_id": collection_record_id,
                            "disposition": disposition,
                            "profile": profile,
                            "profile_group": normalized["profile_group"],
                            "trainer_eligible": bool(consumers.get("trainer", {}).get("eligible")),
                            "gate_reasons": reasons,
                            "consumer_admission": consumers,
                            "normalized_record": normalized,
                            "implementation_commit": implementation_commit,
                            "rules_version": str(rules_path),
                        }
                    )
                strata[
                    f"{disposition}:{normalized['profile_group'] or 'unknown'}:{profile or 'none'}"
                ] += 1
                tcr_species[str(normalized.get("tcr.species") or "unknown")] += 1
                mhc_classes[str(normalized.get("mhc.class") or "unknown")] += 1
                _write_line(handles["normalized_records.jsonl"], normalized)
                add_observation(database, normalized)
                if disposition == "strict":
                    _write_line(handles["strict_view.jsonl"], normalized)
                    strict_profiles[f"{normalized['profile_group']}:{profile}"] += 1
                elif disposition == "auxiliary":
                    auxiliary = dict(normalized)
                    auxiliary["is_tcr_pmhc_pair"] = False
                    if profile == "strict_negative":
                        auxiliary["trainer_baseline_negative"] = False
                    _write_line(handles["auxiliary_sets.jsonl"], auxiliary)
                    auxiliary_profiles[profile] += 1
                else:
                    _write_line(handles["gate_rejections.jsonl"], normalized)
                    rejection_reasons.update(reasons)
                counts[disposition] += 1
            public_scanned, public_matched = add_public_refs(database, _public_records(public_refs))
            database.commit()
            conflicts = detect(database)
            for conflict in conflicts:
                _write_line(handles["cross_conflicts.jsonl"], conflict)
        finally:
            for handle in handles.values():
                handle.close()
            database.close()
        (staging / "conflicts.sqlite").unlink()
        if counts["input_records"] != counts["strict"] + counts["auxiliary"] + counts["rejection"]:
            raise RuntimeError("record conservation failed")
        with (staging / "record_source_support.jsonl").open("w", encoding="utf-8") as handle:
            for receipt in occurrence_receipts:
                _write_line(handle, receipt)
        finished_at = datetime.now(timezone.utc).isoformat()
        report = {
            "contract_version": (
                SOURCE_VERIFICATION_CONTRACT_VERSION
                if source_verification_mode
                else NORMALIZATION_CONTRACT_VERSION
            ),
            "artifact_status": "complete",
            "execution_order": ["prefilter", "normalization_and_admission"],
            "prefilter_recomputed": False,
            "source_check": "source_linked_extraction",
            "implementation_commit": implementation_commit,
            "command": [
                sys.executable,
                "-m",
                "pipeline.curator_science.run",
                "--records",
                str(records_path),
                "--public-refs",
                str(public_refs),
                "--out",
                str(output_dir),
                "--rules",
                str(rules_path),
            ],
            "started_at": started_at,
            "finished_at": finished_at,
            "elapsed_seconds": round(time.monotonic() - started, 3),
            "input_paths": {
                "records": str(records_path) if records_path is not None else None,
                "public_refs": str(public_refs),
            },
            "output_path": str(output_dir),
            "input_records": counts["input_records"],
            "dispositions": {name: counts[name] for name in ("strict", "auxiliary", "rejection")},
            "record_conservation": {
                "input_records": counts["input_records"],
                "routed_records": counts["strict"] + counts["auxiliary"] + counts["rejection"],
                "passed": True,
            },
            "current_build_exclusions": dict(sorted(all_gate_reasons.items())),
            "observations_by_stratum": dict(sorted(strata.items())),
            "output_scope_counts": {
                "normalized_records": counts["input_records"],
                "strict_view": counts["strict"],
                "auxiliary_sets": counts["auxiliary"],
                "gate_rejections": counts["rejection"],
                "cross_conflicts": len(conflicts),
            },
            "output_tcr_species_counts": dict(sorted(tcr_species.items())),
            "inferred_mhc_class_counts": dict(sorted(mhc_classes.items())),
            "strict_profiles": dict(sorted(strict_profiles.items())),
            "auxiliary_profiles": dict(sorted(auxiliary_profiles.items())),
            "rejection_reasons": dict(sorted(rejection_reasons.items())),
            "conflicts": {
                kind: sum(1 for item in conflicts if item["kind"] == kind)
                for kind in sorted({item["kind"] for item in conflicts})
            },
            "public_reference_records_scanned": public_scanned,
            "public_reference_tcr_matches": public_matched,
            "normalizers": dict(sorted(normalizers.items())),
            "minimum_confidence": minimum_confidence,
            "raw_preservation": "every normalized_fields entry retains the exact collection input value in raw",
            "trainer_negative_policy": "strict_negative is collected evidence and never a baseline random-negative source",
        }
        if source_run_id is not None:
            report["command"] = [
                sys.executable,
                "-m",
                "pipeline.curator_science.run",
                "--source-run-id",
                source_run_id,
                "--source-branch",
                str(source_branch),
                "--run-id",
                str(science_run_id),
                "--public-refs",
                str(public_refs),
                "--out",
                str(output_dir),
                "--rules",
                str(rules_path),
            ]
            report["database_source"] = {
                "source_run_id": source_run_id,
                "source_branch": source_branch,
                "source_run_status": source_run_status,
                "source_verification_status": source_verification_status,
                "source_record_count": len(source_records or []),
                "science_run_id": science_run_id,
            }
        if database_repository is not None:
            database_repository.insert_curator_science_admissions(admission_rows)
            report["database_persistence"] = {
                "science_run_id": science_run_id,
                "admission_count": len(admission_rows),
                "persisted": True,
            }
            database_repository.upsert_curator_pipeline_run(
                run_id=str(science_run_id),
                stage="science",
                branch="shared",
                status="completed",
                summary=report,
                source_run_id=source_run_id,
                output_dir=str(output_dir),
            )
        (staging / report_name).write_text(
            json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        if output_dir.exists():
            replaced = output_dir.with_name(f"{output_dir.name}.replaced.{os.getpid()}")
            output_dir.rename(replaced)
            try:
                os.replace(staging, output_dir)
            except BaseException:
                replaced.rename(output_dir)
                raise
            shutil.rmtree(replaced)
        else:
            os.replace(staging, output_dir)
        return report
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def _has_database_backend() -> bool:
    import importlib.util

    return importlib.util.find_spec("core_engine.database") is not None


def build_parser() -> argparse.ArgumentParser:
    has_db = _has_database_backend()
    db_help = None if has_db else argparse.SUPPRESS
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, help="Input records JSONL file to normalize")
    parser.add_argument("--source-run-id", help=db_help)
    parser.add_argument(
        "--source-branch",
        choices=("trainer", "recommendation", "all"),
        default="all",
        help=db_help,
    )
    parser.add_argument(
        "--run-id",
        help="Curator science database run id" if has_db else argparse.SUPPRESS,
    )
    parser.add_argument("--public-refs", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--rules", type=Path, default=DEFAULT_RULES_PATH)
    parser.add_argument("--env-file", type=Path)
    parser.add_argument(
        "--offline",
        action="store_true",
        help="explicitly use JSONL file mode" if has_db else argparse.SUPPRESS,
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    has_db = _has_database_backend()
    args = build_parser().parse_args(argv)
    if bool(args.records) == bool(args.source_run_id):
        err_msg = (
            "provide --records <path.jsonl>"
            if not has_db
            else "provide exactly one of --records or --source-run-id"
        )
        print(
            json.dumps({"status": "failed", "error": err_msg}, ensure_ascii=False), file=sys.stderr
        )
        return 2
    if has_db and args.records and not args.offline:
        print(
            json.dumps(
                {"status": "failed", "error": "JSONL mode requires explicit --offline"},
                ensure_ascii=False,
            ),
            file=sys.stderr,
        )
        return 2
    repository = None
    existing_science_run = None
    try:
        if args.source_run_id:
            if not args.run_id:
                raise ValueError("database science mode requires --run-id")
            import importlib

            try:
                db_mod = importlib.import_module("core_engine.database.repository")
                persist_mod = importlib.import_module("pipeline.curator_parsing.verify.persistence")
            except ImportError as exc:
                raise RuntimeError(
                    "Database mode is unavailable in the standalone open-source distribution; "
                    "pass --records <path> --offline."
                ) from exc
            DatabaseRepository = db_mod.DatabaseRepository
            load_database_env_file = persist_mod.load_database_env_file

            if args.env_file:
                load_database_env_file(args.env_file)
            repository = DatabaseRepository()
            branches = (
                ("trainer", "recommendation")
                if args.source_branch == "all"
                else (args.source_branch,)
            )
            source_records, source_runs = [], []
            for branch in branches:
                branch_run = repository.get_curator_pipeline_run(
                    run_id=args.source_run_id, stage="collection", branch=branch
                )
                if branch_run is None or branch_run["status"] not in {"completed", "partial"}:
                    raise ValueError(
                        f"source collection run is missing or incomplete: {args.source_run_id}/{branch}"
                    )
                source_runs.append(branch_run)
                source_records.extend(
                    repository.query_curator_collection_records(
                        run_id=args.source_run_id, branch=branch, record_status=None
                    )
                )
            source_records = [
                row for row in source_records if row.get("record_status") != "filtered"
            ]
            source_run = {
                "status": "partial"
                if any(r["status"] == "partial" for r in source_runs)
                else "completed",
                "summary": {
                    "verification_status": "partial"
                    if any(r["status"] == "partial" for r in source_runs)
                    else "pass"
                },
            }
            existing_science_run = repository.get_curator_pipeline_run(
                run_id=args.run_id, stage="science", branch="shared"
            )
            if existing_science_run is not None:
                if existing_science_run["status"] != "completed":
                    raise ValueError(
                        f"science run already exists with status {existing_science_run['status']}; refusing reuse"
                    )
                if existing_science_run.get("source_run_id") != args.source_run_id:
                    raise ValueError(
                        "science run id is already bound to another source collection run"
                    )
                old_ids = repository.query_curator_science_admission_ids(science_run_id=args.run_id)
                new_ids = {int(item["collection_record_id"]) for item in source_records}
                if old_ids != new_ids:
                    raise ValueError(
                        "science run admissions differ from the current source collection run"
                    )
                old_command = (existing_science_run.get("summary") or {}).get("command") or []
                if str(args.rules) not in [str(item) for item in old_command]:
                    raise ValueError("science run id is already bound to different rules")
            report = run_pipeline(
                None,
                args.public_refs,
                args.out,
                args.rules,
                source_records=source_records,
                env_file=args.env_file,
                database_repository=repository,
                science_run_id=args.run_id,
                source_run_id=args.source_run_id,
                source_branch=args.source_branch,
                source_run_status=source_run["status"],
                source_verification_status=(source_run.get("summary") or {}).get(
                    "verification_status"
                ),
            )
        else:
            report = run_pipeline(
                args.records,
                args.public_refs,
                args.out,
                args.rules,
                env_file=args.env_file,
            )
    except (ValueError, OSError, RuntimeError, KeyError, subprocess.CalledProcessError) as exc:
        if repository is not None and args.run_id and existing_science_run is None:
            repository.upsert_curator_pipeline_run(
                run_id=args.run_id,
                stage="science",
                branch="shared",
                status="failed",
                summary={"error": str(exc), "source_run_id": args.source_run_id},
                source_run_id=args.source_run_id,
            )
        print(
            json.dumps({"status": "failed", "error": str(exc)}, ensure_ascii=False),
            file=sys.stderr,
        )
        return 2
    print(json.dumps({"status": "success", **report}, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
