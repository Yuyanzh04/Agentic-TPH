"""Resolve trusted full MHC chains from explicit versioned local references."""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any, Mapping

from core_engine.config import load_settings
from core_engine.curator.hla_sequences import HlaMapper


_HLA_CHAIN = re.compile(
    r"^HLA-(?P<locus>[A-Z0-9]+)\*(?P<fields>\d+(?::\d+)+)$",
    re.IGNORECASE,
)
_BARE_HLA_CHAIN = re.compile(
    r"^(?:[ABCEFG]|D(?:RA|RB[1-9]?|QA1|QB1|PA1|PB1))\*\d+(?::\d+)+$",
    re.IGNORECASE,
)
_ALPHA_LOCI = {"A", "B", "C", "E", "F", "G", "DRA", "DQA1", "DPA1"}
_BETA_LOCI = {"DRB1", "DRB3", "DRB4", "DRB5", "DQB1", "DPB1"}
_STANDARD_AA = frozenset("ACDEFGHIKLMNPQRSTVWY")
_MANIFEST_ENV = "CURATOR_MHC_REFERENCE_MANIFEST"
_REQUIRED_MANIFEST_FIELDS = {
    "naming_system",
    "release",
    "release_pinned",
    "retrieved_at",
    "source_url",
    "sequence_source_url",
    "source_project",
    "species",
    "mhc_class",
    "locus",
    "chain_role",
    "allele",
    "accession",
    "sequence",
    "sequence_kind",
}


def _asset_paths() -> tuple[Path, Path]:
    settings_pipeline = load_settings().pipeline
    base_dir = os.environ.get("CURATOR_HLA_ASSET_ROOT") or getattr(
        settings_pipeline,
        "hla_asset_root",
        getattr(settings_pipeline, "hitph_root", "./data/hla_reference"),
    )
    asset_root = Path(str(base_dir)).expanduser()
    custom = Path(
        os.environ.get("CURATOR_HLA_CUSTOM_MAP")
        or asset_root / "data" / "hla_custom_allele2seq.json"
    ).resolve()
    full = Path(
        os.environ.get("CURATOR_HLA_MAP") or asset_root / "data" / "hla_allele2seq.json"
    ).resolve()
    return custom, full


def _manifest_path() -> Path | None:
    value = str(os.environ.get(_MANIFEST_ENV) or "").strip()
    return Path(value).expanduser().resolve() if value else None


def _content_version(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return "sha256:" + digest.hexdigest()


def _canonical_allele(value: object) -> str:
    text = "".join(str(value or "").strip().split())
    if not text:
        return ""
    if text.upper().startswith("HLA-"):
        return "HLA-" + text[4:].upper()
    if _BARE_HLA_CHAIN.fullmatch(text):
        return "HLA-" + text.upper()
    return text


def _chain_role(locus: str) -> str | None:
    if locus in _ALPHA_LOCI:
        return "alpha"
    if locus in _BETA_LOCI:
        return "beta"
    return None


def _valid_sequence(sequence: str) -> bool:
    return bool(sequence) and set(sequence) <= _STANDARD_AA


def _unresolved(requested: str, reason: str, **details: object) -> dict[str, object]:
    return {
        "status": "unresolved",
        "requested_allele": requested,
        "reason": reason,
        **details,
    }


def _normalized_chain_role(value: object) -> str | None:
    text = str(value or "").strip().casefold()
    if text in {
        "alpha",
        "mhc class i heavy (alpha) chain",
        "mhc class ii alpha chain",
    }:
        return "alpha"
    if text in {"beta", "mhc class ii beta chain"}:
        return "beta"
    return None


def _load_manifest(path: Path) -> list[dict[str, Any]]:
    text = path.read_text(encoding="utf-8")
    if path.suffix.casefold() == ".jsonl":
        values = [json.loads(line) for line in text.splitlines() if line.strip()]
    else:
        payload = json.loads(text)
        values = payload.get("records") if isinstance(payload, Mapping) else payload
    if not isinstance(values, list) or not all(isinstance(row, Mapping) for row in values):
        raise ValueError("MHC reference manifest must contain a list of records")
    records: list[dict[str, Any]] = []
    for index, raw in enumerate(values, start=1):
        missing = sorted(_REQUIRED_MANIFEST_FIELDS - set(raw))
        if missing:
            raise ValueError(
                f"MHC reference record {index} lacks required fields: {', '.join(missing)}"
            )
        record = dict(raw)
        blank = sorted(
            field
            for field in _REQUIRED_MANIFEST_FIELDS - {"release_pinned"}
            if not str(record[field]).strip()
        )
        if blank:
            raise ValueError(f"MHC reference record {index} has blank fields: {', '.join(blank)}")
        record["allele"] = _canonical_allele(record["allele"])
        record["sequence"] = "".join(str(record["sequence"]).upper().split())
        record["locus"] = str(record["locus"]).strip().rstrip("*")
        record["chain_role"] = _normalized_chain_role(record["chain_role"])
        if record["mhc_class"] not in {"I", "II"}:
            raise ValueError(f"MHC reference record {index} has invalid mhc_class")
        if record["chain_role"] is None:
            raise ValueError(f"MHC reference record {index} has invalid chain_role")
        if record["sequence_kind"] not in {"full_chain", "partial"}:
            raise ValueError(f"MHC reference record {index} has invalid sequence_kind")
        if not isinstance(record["release_pinned"], bool):
            raise ValueError(f"MHC reference record {index} has invalid release_pinned")
        if not _valid_sequence(record["sequence"]):
            raise ValueError(f"MHC reference record {index} has invalid protein sequence")
        records.append(record)
    return records


def _matches_requested(record_allele: str, requested: str) -> bool:
    allele_key = record_allele.casefold()
    requested_key = requested.casefold()
    return allele_key == requested_key or allele_key.startswith(requested_key + ":")


def _resolve_manifest_chain(
    requested: str,
    path: Path,
) -> dict[str, object] | None:
    try:
        records = _load_manifest(path)
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        return _unresolved(
            requested,
            "mhc_reference_manifest_invalid",
            reference_manifest=path.name,
            error=str(exc),
        )
    matched = [record for record in records if _matches_requested(str(record["allele"]), requested)]
    if not matched:
        return None
    complete = [record for record in matched if record["sequence_kind"] == "full_chain"]
    if not complete:
        return _unresolved(
            requested,
            "mhc_full_chain_sequence_unavailable",
            reference_manifest=path.name,
            reference_records=sorted(str(row["accession"]) for row in matched),
        )
    if not all(record["release_pinned"] is True for record in complete):
        return _unresolved(
            requested,
            "mhc_reference_release_unpinned",
            reference_manifest=path.name,
            reference_records=sorted(str(row["accession"]) for row in complete),
        )
    sequences = {str(record["sequence"]) for record in complete}
    if len(sequences) != 1:
        return _unresolved(
            requested,
            "mhc_reference_sequence_ambiguous",
            reference_manifest=path.name,
            reference_records=sorted(str(row["accession"]) for row in complete),
        )
    metadata_fields = (
        "naming_system",
        "release",
        "release_pinned",
        "retrieved_at",
        "sequence_source_url",
        "source_project",
        "species",
        "mhc_class",
        "locus",
        "chain_role",
    )
    metadata = {field: {str(record[field]) for record in complete} for field in metadata_fields}
    if any(len(values) != 1 for values in metadata.values()):
        return _unresolved(
            requested,
            "mhc_reference_metadata_ambiguous",
            reference_manifest=path.name,
            reference_records=sorted(str(row["accession"]) for row in complete),
        )
    selected = sorted(
        complete,
        key=lambda row: (str(row["allele"]), str(row["accession"])),
    )
    details = [
        {
            "accession": str(record["accession"]),
            "allele": str(record["allele"]),
            "reference_file": str(record.get("reference_file") or path.name),
            "source_url": str(record["source_url"]),
            "sequence_kind_basis": record.get("sequence_kind_basis"),
            "protein_length_aa": record.get("protein_length_aa"),
            "observed_release": record.get("observed_release"),
            "record_release_version": record.get("record_release_version"),
        }
        for record in selected
    ]
    exact = any(str(record["allele"]).casefold() == requested.casefold() for record in selected)
    naming_system = next(iter(metadata["naming_system"]))
    release = next(iter(metadata["release"]))
    reference_files = {detail["reference_file"] for detail in details}
    return {
        "status": "resolved",
        "requested_allele": requested,
        "resolved_allele": requested,
        "chain": next(iter(metadata["chain_role"])),
        "standardized_sequence": next(iter(sequences)),
        "reference_name": str(
            selected[0].get("reference_name") or f"{naming_system} protein sequence reference"
        ),
        "accession": details[0]["accession"] if len(details) == 1 else requested,
        "version": f"{release}; {_content_version(path)}",
        "reference_release": release,
        "release_pinned": selected[0]["release_pinned"],
        "retrieved_at": next(iter(metadata["retrieved_at"])),
        "source_url": next(iter(metadata["sequence_source_url"])),
        "source_project": next(iter(metadata["source_project"])),
        "species": next(iter(metadata["species"])),
        "mhc_class": next(iter(metadata["mhc_class"])),
        "locus": next(iter(metadata["locus"])),
        "naming_system": naming_system,
        "reference_file": next(iter(reference_files)) if len(reference_files) == 1 else path.name,
        "reference_manifest": path.name,
        "reference_records": [f"{detail['accession']}|{detail['allele']}" for detail in details],
        "reference_record_details": details,
        "resolution_method": (
            "versioned_manifest_exact"
            if exact and len(selected) == 1
            else "versioned_manifest_unique_full_chain"
        ),
        "sequence_kind": "full_chain",
    }


def _resolve_legacy_hla_chain(requested: str) -> dict[str, object]:
    match = _HLA_CHAIN.fullmatch(requested)
    if match is None:
        return _unresolved(requested, "mhc_reference_manifest_unavailable")
    role = _chain_role(match.group("locus"))
    if role is None:
        return _unresolved(requested, "hla_chain_locus_unsupported")

    custom_path, full_path = _asset_paths()
    if not custom_path.is_file() or not full_path.is_file():
        return _unresolved(
            requested,
            "hla_reference_assets_unavailable",
            missing_assets=[path.name for path in (custom_path, full_path) if not path.is_file()],
        )

    mapper = HlaMapper(custom_path, full_path)
    sequences, method = mapper.resolve(requested)
    if sequences is None or method is None:
        return _unresolved(requested, "hla_chain_sequence_unresolved")
    sequence = sequences["hla.full.seq"]
    if not _valid_sequence(sequence):
        return _unresolved(requested, "hla_full_chain_contains_nonstandard_residues")

    if method == "hitph_custom_exact":
        table = mapper.custom
        entry = table[requested]
        records = [str(entry.get("source allele") or requested)]
        asset = custom_path
    elif method == "ipd_exact":
        records = [requested]
        asset = full_path
    else:
        selected = tuple(
            sequences[key] for key in ("hla.full.seq", "hla.clip.seq", "hla.short.seq")
        )
        records = sorted(
            key
            for key, entry in mapper.full.items()
            if key.startswith(requested + ":")
            and mapper._valid(entry)
            and tuple(
                str(entry[name]) for name in ("full sequence", "clip sequence", "short sequence")
            )
            == selected
        )
        if not records:
            return _unresolved(requested, "hla_reference_records_unresolved")
        asset = full_path

    return {
        "status": "resolved",
        "requested_allele": requested,
        "resolved_allele": requested,
        "chain": role,
        "standardized_sequence": sequence,
        "reference_name": "Hi-TpH HLA full-chain sequence map",
        "accession": records[0] if len(records) == 1 else requested,
        "version": _content_version(asset),
        "reference_file": asset.name,
        "reference_records": records,
        "resolution_method": method,
        "sequence_kind": "full_chain",
        "species": "human",
        "mhc_class": "II" if role == "beta" or match.group("locus") == "DRA" else "I",
        "locus": match.group("locus"),
        "naming_system": "HLA",
    }


def resolve_versioned_mhc_chain(allele: object) -> dict[str, object]:
    """Return one explicit full MHC chain with local reference provenance."""

    requested = _canonical_allele(allele)
    if not requested or any(separator in requested for separator in ("/", ",", ";")):
        return _unresolved(
            requested or str(allele or "").strip(),
            "exact_single_mhc_chain_required",
        )

    manifest_path = _manifest_path()
    if manifest_path is not None:
        if manifest_path.is_file():
            manifest_result = _resolve_manifest_chain(requested, manifest_path)
            if manifest_result is not None:
                return manifest_result
        elif not requested.upper().startswith("HLA-"):
            return _unresolved(
                requested,
                "mhc_reference_manifest_unavailable",
                missing_assets=[manifest_path.name],
            )

    return _resolve_legacy_hla_chain(requested)


def resolve_versioned_hla_chain(allele: object) -> dict[str, object]:
    """Backward-compatible entry point for the MHC chain sequence resolver."""

    return resolve_versioned_mhc_chain(allele)
