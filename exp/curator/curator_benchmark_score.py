#!/usr/bin/env python3
"""Score canonical predictions or native Curator runs against the isolated current reference."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping

from core_engine.adapters.mhc_identity import normalize_mhc_identity
from pipeline.curator_science.normalization import normalize_cdr3, normalize_peptide

EXPECTED_ARTICLES = 189
EXPECTED_POSITIVE_ROWS = 1_138


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{path.name} must be a JSON object")
    return value


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    result = []
    with path.open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"{path.name}:{number} must be an object")
            result.append(value)
    return result


def _manifest_relative_path(root: Path, value: Any) -> Path | None:
    if not isinstance(value, str) or not value.strip():
        return None
    relative = Path(value)
    if relative.is_absolute() or ".." in relative.parts:
        return None
    candidate = (root / relative).resolve()
    resolved_root = root.resolve()
    if candidate != resolved_root and resolved_root not in candidate.parents:
        return None
    return candidate


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_manifest_file(root: Path, file_info: Any, expected_path: Path) -> str | None:
    if not isinstance(file_info, Mapping):
        return "manifest_current_file_missing"
    path = _manifest_relative_path(root, file_info.get("path"))
    if path is None or path != expected_path.resolve():
        return "manifest_current_file_path_mismatch"
    expected_hash = file_info.get("sha256")
    if not isinstance(expected_hash, str) or not expected_hash:
        return "manifest_current_file_hash_missing"
    if not path.is_file():
        return "manifest_current_file_absent"
    if _file_sha256(path) != expected_hash:
        return "manifest_current_file_hash_mismatch"
    return None


def _load_current_attempt_manifest(root: Path) -> dict[str, Any] | None:
    path = root / "evaluation" / "current-attempt-manifest.json"
    if not path.is_file():
        return None
    manifest = read_json(path)
    if manifest.get("schema") != "curator-benchmark-current-attempt-manifest.v1":
        raise ValueError("unsupported current-attempt manifest schema")
    if not isinstance(manifest.get("systems"), Mapping):
        raise ValueError("current-attempt manifest has no systems map")
    return manifest


def _manifest_attempt(
    root: Path, system: str, article_id: str, manifest: Mapping[str, Any]
) -> tuple[Path | None, Mapping[str, Any] | None, str | None]:
    system_entry = manifest.get("systems", {}).get(system)
    articles = system_entry.get("articles") if isinstance(system_entry, Mapping) else None
    entry = articles.get(article_id) if isinstance(articles, Mapping) else None
    if not isinstance(entry, Mapping):
        return None, None, "current_attempt_missing_from_manifest"
    run_dir = _manifest_relative_path(root, entry.get("archived_relative_dir"))
    if run_dir is None or not run_dir.is_dir():
        return None, entry, "manifest_attempt_directory_invalid"
    return run_dir, entry, None


def _validate_attempt_manifest_files(
    root: Path, run_dir: Path, entry: Mapping[str, Any]
) -> str | None:
    files = entry.get("current_files")
    if not isinstance(files, Mapping):
        return "manifest_current_files_missing"
    for name in ("execution.json", "prediction.json"):
        error = _validate_manifest_file(root, files.get(name), run_dir / name)
        if error:
            return f"{name}:{error}"
    marker_path = run_dir / "protocol-deviation.json"
    marker_info = files.get("protocol-deviation.json")
    if marker_info is not None:
        error = _validate_manifest_file(root, marker_info, marker_path)
        if error:
            return f"protocol-deviation.json:{error}"
        return "protocol_deviation"
    if marker_path.exists():
        relative_marker = marker_path.resolve().relative_to(root.resolve()).as_posix()
        superseded = entry.get("superseded_archived_files")
        matches = (
            [
                item
                for item in superseded
                if isinstance(item, Mapping) and item.get("path") == relative_marker
            ]
            if isinstance(superseded, list)
            else []
        )
        if not matches:
            return "unbound_protocol_deviation_marker"
        if not any(_file_sha256(marker_path) == item.get("sha256") for item in matches):
            return "superseded_protocol_marker_hash_mismatch"
    return None


def _archive_pending_export_error(
    run_dir: Path, article_id: str, execution: Mapping[str, Any]
) -> str | None:
    """Require a terminal, validated prediction export before scoring archive-pending science."""
    if type(execution.get("returncode")) is not int:
        return "archive_pending_execution_not_terminal"
    if execution.get("status") != "archive_pending" or execution.get("archive_pending") is not True:
        return "archive_pending_execution_state_invalid"
    science_status = execution.get("scientific_prediction_status")
    if science_status not in {"complete", "partial"}:
        return "archive_pending_scientific_status_missing"
    if execution.get("prediction_exists") is not True:
        return "archive_pending_prediction_missing"

    receipt_path = run_dir / "benchmark-prediction-finalization.json"
    if not receipt_path.is_file():
        return "archive_pending_finalization_receipt_missing"
    try:
        receipt = read_json(receipt_path)
    except (OSError, ValueError):
        return "archive_pending_finalization_receipt_invalid"
    validation = receipt.get("prediction_validation")
    if (
        receipt.get("article_id") != article_id
        or receipt.get("status") != science_status
        or receipt.get("archive_pending") is not True
        or not isinstance(validation, Mapping)
        or validation.get("valid") is not True
    ):
        return "archive_pending_finalization_receipt_mismatch"
    return None


def _execution_is_archive_pending(run_dir: Path) -> bool:
    path = run_dir / "execution.json"
    if not path.is_file():
        return False
    try:
        execution = read_json(path)
    except (OSError, ValueError):
        return False
    return (
        execution.get("status") == "archive_pending"
        or execution.get("archive_pending") is True
        or execution.get("archive_status") == "pending"
    )


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(dict(row), ensure_ascii=False, sort_keys=True) + "\n")


def mhc_key(raw: Any, species: Any = None, mhc_class: Any = None) -> tuple[Any, ...] | None:
    if not isinstance(raw, str) or not raw.strip():
        return None
    normalized = normalize_mhc_identity(raw, species_hint=species, class_hint=mhc_class)
    if normalized.canonical_full and not normalized.is_ambiguous:
        return (
            "canonical",
            normalized.species,
            normalized.mhc_class,
            normalized.potential_group_identity,
        )
    if normalized.candidates:
        return (
            "candidate_set",
            normalized.status,
            normalized.species,
            normalized.mhc_class,
            tuple(sorted(set(normalized.candidates))),
        )
    return (
        "raw_exact",
        raw.strip().upper(),
        normalized.status,
        normalized.species,
        normalized.mhc_class,
    )


def _field_value(row: Mapping[str, Any], canonical: str) -> Any:
    aliases = {
        "cdr3_alpha": ("cdr3_alpha", "CDR3α", "cdr3a"),
        "cdr3_beta": ("cdr3_beta", "CDR3β", "cdr3b"),
        "peptide": ("peptide", "peptide_sequence", "epitope"),
        "mhc": ("mhc", "MHC", "hla"),
    }[canonical]
    core = row.get("core") if isinstance(row.get("core"), Mapping) else {}
    for key in aliases:
        if core.get(key) not in (None, ""):
            return core[key]
        if row.get(key) not in (None, ""):
            return row[key]
    return None


def _identity(row: Mapping[str, Any], article_id: str) -> dict[str, Any]:
    alpha = normalize_cdr3(_field_value(row, "cdr3_alpha"))
    beta = normalize_cdr3(_field_value(row, "cdr3_beta"))
    raw_pep_val = _field_value(row, "peptide")
    peptide = normalize_peptide(raw_pep_val)
    if isinstance(raw_pep_val, str) and "(" in raw_pep_val and ")" in raw_pep_val:
        m_pep = re.search(r"\(([A-Za-z]{7,30})\)", raw_pep_val)
        if m_pep:
            peptide = normalize_peptide(m_pep.group(1)) or peptide
    raw_mhc = _field_value(row, "mhc")
    mhc = mhc_key(
        raw_mhc,
        row.get("mhc_species", row.get("species")),
        row.get("mhc_class", row.get("class_hint")),
    )
    errors = []
    if not alpha and not beta:
        errors.append("no_explicit_tcr_chain")
    if not peptide:
        errors.append("peptide_missing")
    if mhc is None:
        errors.append("mhc_missing_or_unresolved")
    return {
        "article_id": article_id,
        "cdr3_alpha": alpha or None,
        "cdr3_beta": beta or None,
        "peptide": peptide or None,
        "mhc": mhc,
        "mhc_raw": raw_mhc,
        "errors": errors,
    }


def _core_matches(gold: Mapping[str, Any], candidate: Mapping[str, Any]) -> bool:
    if gold.get("peptide") != candidate.get("peptide") or gold.get("mhc") != candidate.get("mhc"):
        return False
    # Match all reference-declared chains. An extra output chain is non-scoring metadata for a one-chain gold row.
    for chain in ("cdr3_alpha", "cdr3_beta"):
        if gold.get(chain) and gold.get(chain) != candidate.get(chain):
            return False
    return bool(gold.get("cdr3_alpha") or gold.get("cdr3_beta"))


def _status(record: Mapping[str, Any]) -> str | None:
    value = record.get("label")
    if value in (1, "1", True):
        return "positive"
    if value in (0, "0", False):
        return "negative"
    value = record.get("association_status", record.get("status"))
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {
            "positive",
            "negative",
            "strict_negative",
            "experimental_negative",
            "measured_unlabeled",
        }:
            return (
                "measured_unlabeled"
                if normalized == "measured_unlabeled"
                else ("negative" if "negative" in normalized else "positive")
            )
    return None


def _walk(record: Any) -> Iterable[Mapping[str, Any]]:
    if isinstance(record, Mapping):
        yield record
        for value in record.values():
            yield from _walk(value)
    elif isinstance(record, list):
        for value in record:
            yield from _walk(value)


def _source_ids(record: Mapping[str, Any]) -> set[str]:
    return {
        str(item[key]).strip()
        for item in _walk(record)
        for key in ("source_record_id", "record_id")
        if isinstance(item.get(key), str) and item[key].strip()
    }


def _canonical_locator_field(field: str) -> str:
    return {
        "physical_line_1based_header_included": "line",
        "data_row_index_zero_based": "data_row_index_zero_based",
        "row_index": "row_index",
    }.get(field, field)


def _locator_text_keys(text: str) -> set[tuple[str, str, str]]:
    normalized = " ".join(text.split()).casefold()
    keys: set[tuple[str, str, str]] = {("__text__", "exact", normalized)}
    assets = set(re.findall(r"\b[A-Z]\d{3,4}-F\d{4}\b", text.upper()))
    if not assets:
        return keys
    patterns = {
        "page": r"\b(?:page|p\.)\s*([0-9]+)\b",
        "line": r"\b(?:physical\s+line|line)\s*([0-9]+)\b",
        "row": r"\brow\s*([0-9]+)\b",
        "data_row_index_zero_based": r"\bdata\s+row(?:\s+index)?(?:\s+zero[- ]based)?\s*([0-9]+)\b",
        "row_index": r"\brow\s+index\s*([0-9]+)\b",
        "table": r"\b(?:table|tbl\.)\s*([0-9]+[a-z]?)\b",
        "figure": r"\b(?:figure|fig\.)\s*([0-9]+[a-z]?)\b",
    }
    for field, pattern in patterns.items():
        for value in re.findall(pattern, text, flags=re.IGNORECASE):
            for asset in assets:
                keys.add((asset, field, str(value).strip().casefold()))
    return keys


def _locator_keys(record: Mapping[str, Any]) -> set[tuple[str, str, str]]:
    result: set[tuple[str, str, str]] = set()
    for item in _walk(record):
        for text_field in ("source_locator", "locator", "location", "source_location"):
            value = item.get(text_field)
            if isinstance(value, str) and value.strip():
                result.update(_locator_text_keys(value))
        asset = item.get("asset_id")
        if not isinstance(asset, str) or not asset.strip():
            continue
        for field in (
            "physical_line_1based_header_included",
            "line",
            "row",
            "page",
            "row_index",
            "data_row_index_zero_based",
            "table",
            "figure",
        ):
            value = item.get(field)
            if isinstance(value, list):
                values = value
            else:
                values = [value]
            for single in values:
                if single not in (None, ""):
                    result.add(
                        (
                            asset.strip(),
                            _canonical_locator_field(field),
                            str(single).strip().casefold(),
                        )
                    )
        for field in ("file", "repository_path"):
            value = item.get(field)
            if isinstance(value, str) and value.strip():
                result.add((asset.strip(), field, " ".join(value.split()).casefold()))
    return result


def _full_sequence_hash(value: Any) -> str | None:
    if not isinstance(value, str) or not value.strip():
        return None
    sequence = "".join(value.split()).upper()
    return hashlib.sha256(sequence.encode("utf-8")).hexdigest()


def _entity_keys(record: Mapping[str, Any]) -> set[tuple[str, str]]:
    result: set[tuple[str, str]] = set()
    for alpha_key, beta_key in (
        ("source_tcr_alpha", "source_tcr_beta"),
        ("tcr_alpha_full_sequence", "tcr_beta_full_sequence"),
    ):
        alpha_hash, beta_hash = (
            _full_sequence_hash(record.get(alpha_key)),
            _full_sequence_hash(record.get(beta_key)),
        )
        if alpha_hash and beta_hash:
            result.add((alpha_hash, beta_hash))
    fields = record.get("fields") if isinstance(record.get("fields"), Mapping) else {}
    raw_source = (
        record.get("raw_source_fields")
        if isinstance(record.get("raw_source_fields"), Mapping)
        else {}
    )
    for alpha_key, beta_key in (("TCRa", "TCRb"), ("source_tcr_alpha", "source_tcr_beta")):
        alpha_hash = _full_sequence_hash(
            record.get(alpha_key, raw_source.get(alpha_key, fields.get(alpha_key)))
        )
        beta_hash = _full_sequence_hash(
            record.get(beta_key, raw_source.get(beta_key, fields.get(beta_key)))
        )
        if alpha_hash and beta_hash:
            result.add((alpha_hash, beta_hash))
    return result


def _candidate_record(raw: Mapping[str, Any], article_id: str, index: int) -> dict[str, Any]:
    ident = _identity(raw, article_id)
    locator = raw.get("source_locator", raw.get("source_locators", raw.get("source")))
    return {
        "article_id": article_id,
        "record_index": index,
        "observation_id": raw.get("observation_id", raw.get("source_record_id", f"output-{index}")),
        "identity": ident,
        "status": _status(raw),
        "source_record_ids": _source_ids(raw),
        "locator_keys": _locator_keys({"source_locator": locator})
        if locator is not None
        else set(),
        "entity_keys": _entity_keys(raw),
        "source_locator": locator,
        "source_record_id": raw.get("source_record_id"),
        "raw": dict(raw),
    }


def _load_canonical(
    run_dir: Path,
    article_id: str,
    *,
    attempt_manifest: Mapping[str, Any] | None = None,
    manifest_root: Path | None = None,
    allow_archive_pending: bool = False,
    require_execution: bool = False,
) -> tuple[str, dict[str, Any] | None, str | None]:
    if attempt_manifest is not None:
        if manifest_root is None:
            return "unresolved", None, "manifest_root_missing"
        reason = _validate_attempt_manifest_files(manifest_root, run_dir, attempt_manifest)
        if reason:
            return "unresolved", None, reason
    execution_path = run_dir / "execution.json"
    execution = None
    archive_pending = False
    if execution_path.is_file():
        try:
            execution = read_json(execution_path)
        except (OSError, ValueError) as exc:
            return "unresolved", None, f"invalid_execution:{type(exc).__name__}"
        if execution.get("protocol_deviation"):
            return "unresolved", None, "protocol_deviation"
        if execution.get("status") == "archive_pending":
            if not allow_archive_pending:
                return "unresolved", None, "execution_not_finished"
            reason = _archive_pending_export_error(run_dir, article_id, execution)
            if reason:
                return "unresolved", None, reason
            archive_pending = True
        else:
            if execution.get("status") not in {
                "process_finished",
                "reused",
                "reused_validated_attempt",
            }:
                return "unresolved", None, "execution_not_finished"
            if (
                execution.get("archive_pending") is True
                or execution.get("archive_status") == "pending"
            ):
                return "unresolved", None, "archive_pending_execution_state_mismatch"
            if execution.get("returncode") != 0:
                return "unresolved", None, "execution_failed"
    elif require_execution:
        return "unresolved", None, "missing_execution_receipt"
    if (run_dir / "protocol-deviation.json").is_file() and attempt_manifest is None:
        return "unresolved", None, "protocol_deviation"
    path = run_dir / "prediction.json"
    if not path.is_file():
        return "unresolved", None, "missing_prediction"
    try:
        prediction = read_json(path)
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        return "unresolved", None, f"invalid_prediction:{type(exc).__name__}"
    if prediction.get("article_id", prediction.get("annotation_id")) != article_id:
        return "unresolved", None, "article_identity_mismatch"
    status = str(prediction.get("status") or "").strip().lower()
    if status not in {"complete", "partial", "failed", "unresolved"}:
        return "unresolved", None, "invalid_status"
    if archive_pending and status != execution.get("scientific_prediction_status"):
        return "unresolved", None, "archive_pending_scientific_status_mismatch"
    if prediction.get("has_complete_experimental_pair") not in (True, False, None):
        return "unresolved", None, "invalid_article_pair_decision"
    records = prediction.get("records", [])
    if not isinstance(records, list) or any(not isinstance(item, Mapping) for item in records):
        return "unresolved", None, "invalid_records"
    parsed = [_candidate_record(item, article_id, i) for i, item in enumerate(records, 1)]
    prediction = dict(prediction)
    prediction["_parsed_records"] = parsed
    prediction["_archive_pending"] = archive_pending
    return status, prediction, None


def _native_prediction(
    run_dir: Path, article_id: str, native_model: str
) -> tuple[str, dict[str, Any] | None, str | None]:
    from exp.curator import score_curator_workbook_run as native

    status, parsed_rows, reason, metadata = native._load_run_data(run_dir, article_id, native_model)
    if status != "complete":
        return "unresolved", None, reason or "native_run_incomplete"
    result = native._read_json(run_dir / "run_result.json")
    records_path, _, _ = native._scoring_records_path(run_dir, result)
    if records_path is None:
        return "unresolved", None, "missing_native_scoring_artifact"
    raw_records = native._read_jsonl(records_path)
    by_observation = {str(row.get("observation_id") or ""): row for row in raw_records}
    records: list[dict[str, Any]] = []
    for index, parsed in enumerate(parsed_rows, 1):
        raw = by_observation.get(parsed.observation_id, {})
        key = parsed.key
        record = {
            "observation_id": parsed.observation_id,
            "cdr3_alpha": key.alpha if key else None,
            "cdr3_beta": key.beta if key else None,
            "peptide": key.peptide if key else None,
            "mhc": raw.get("mhc.raw"),
            "label": 1
            if parsed.is_positive_pair
            else (0 if parsed.association_status == "negative" else None),
            "association_status": parsed.association_status,
            "source_locator": raw.get("source_locator", raw.get("source", raw.get("source_ref"))),
            "source_record_id": raw.get("source_record_id"),
            "source_tcr_entity_id": raw.get(
                "source_tcr_entity_id", raw.get("source_TCR_entity_id")
            ),
            "source_tcr_alpha": raw.get("source_tcr_alpha"),
            "source_tcr_beta": raw.get("source_tcr_beta"),
            "raw_source_fields": raw.get("raw_source_fields", {}),
        }
        candidate = _candidate_record(record, article_id, index)
        if key is not None:
            # The Curator-native scorer already produced the production-normalized MHC key.
            candidate["identity"] = {
                "article_id": article_id,
                "cdr3_alpha": key.alpha,
                "cdr3_beta": key.beta,
                "peptide": key.peptide,
                "mhc": key.mhc,
                "mhc_raw": record["mhc"],
                "errors": [],
            }
        records.append((record, candidate))
    has_pair = any(row.is_experimental_pair for row in parsed_rows)
    result_status = str(metadata.get("run_result_status") or "complete")
    result_status = "partial" if result_status == "partial" else "complete"
    prediction = {
        "article_id": article_id,
        "status": result_status,
        "has_complete_experimental_pair": has_pair,
        "records": records,
        "unread_materials": [],
    }
    return (
        result_status,
        prediction
        | {
            "records": [row for row, _ in records],
            "_parsed_records": [candidate for _, candidate in records],
        },
        None,
    )


def _row_id(row: Mapping[str, Any]) -> str:
    return str(row.get("reference_pair_id") or row.get("reference_pair_id") or "").strip()


def _gold_rows(
    reference_dir: Path, expected_positive_rows: int = EXPECTED_POSITIVE_ROWS
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    article_rows = read_jsonl(reference_dir / "article-reference.jsonl")
    positives = read_jsonl(reference_dir / "positive-record-reference.jsonl")
    if len(positives) != expected_positive_rows:
        raise ValueError(
            f"positive reference count drift: {len(positives)} != {expected_positive_rows}"
        )
    if len({_row_id(row) for row in positives}) != len(positives):
        raise ValueError("duplicate positive reference IDs")
    return article_rows, positives


def _reference_entity_keys(row: Mapping[str, Any]) -> set[tuple[str, str]]:
    identity = (
        row.get("source_tcr_identity")
        if isinstance(row.get("source_tcr_identity"), Mapping)
        else {}
    )
    alpha_hash, beta_hash = (
        identity.get("alpha_full_sequence_sha256"),
        identity.get("beta_full_sequence_sha256"),
    )
    return {(str(alpha_hash), str(beta_hash))} if alpha_hash and beta_hash else set()


def _reference_locator_keys(row: Mapping[str, Any]) -> set[tuple[str, str, str]]:
    source_ids = set(row.get("source_record_ids") or [])
    result = {(source_id, "source_record_id", source_id) for source_id in source_ids}
    for item in _walk(row.get("source_locators")):
        for text_field in ("source_locator", "locator", "location", "source_location"):
            value = item.get(text_field)
            if isinstance(value, str) and value.strip():
                result.update(_locator_text_keys(value))
        asset = item.get("asset_id")
        if not isinstance(asset, str) or not asset.strip():
            continue
        for field in (
            "physical_line_1based_header_included",
            "line",
            "row",
            "page",
            "row_index",
            "data_row_index_zero_based",
            "table",
            "figure",
        ):
            value = item.get(field)
            values = value if isinstance(value, list) else [value]
            for single in values:
                if single not in (None, ""):
                    result.add(
                        (
                            asset.strip(),
                            _canonical_locator_field(field),
                            str(single).strip().casefold(),
                        )
                    )
        for field in ("file", "repository_path"):
            value = item.get(field)
            if isinstance(value, str) and value.strip():
                result.add((asset.strip(), field, " ".join(value.split()).casefold()))
    return result


def _label_positive(row: Mapping[str, Any]) -> bool:
    return (
        row.get("label", row.get("pair_label")) in (1, "1", True)
        or row.get("association_status", row.get("association_status")) == "positive"
    )


def _article_labels(
    article_rows: list[dict[str, Any]],
    expected_articles: int = EXPECTED_ARTICLES,
    expected_positive_articles: int = 32,
) -> dict[str, bool]:
    labels = {}
    for row in article_rows:
        if row.get("include_in_article_denominator") not in (True, "true", "True", "1", "yes"):
            continue
        article_id = str(row.get("article_id") or "").strip()
        if row.get("article_verdict") == "has_confirmed_pairs":
            labels[article_id] = True
        elif row.get("article_verdict") == "no_complete_pairs":
            labels[article_id] = False
        else:
            raise ValueError(f"invalid included article label: {article_id}")
    if len(labels) != expected_articles or sum(labels.values()) != expected_positive_articles:
        raise ValueError("article denominator/labels drift")
    return labels


def _maximum_matching(adjacency: list[list[int]], right_count: int) -> list[int]:
    # Kuhn's algorithm is sufficient here (per-article papers contain modest record counts).
    owner = [-1] * right_count
    result = [-1] * len(adjacency)

    def visit(left: int, seen: set[int]) -> bool:
        for right in adjacency[left]:
            if right in seen:
                continue
            seen.add(right)
            if owner[right] == -1 or visit(owner[right], seen):
                owner[right] = left
                result[left] = right
                return True
        return False

    for left in range(len(adjacency)):
        visit(left, set())
    return result


def _candidate_entities(candidate: Mapping[str, Any]) -> set[str]:
    raw = candidate.get("raw") if isinstance(candidate.get("raw"), Mapping) else {}
    values = {raw.get("source_tcr_entity_id"), raw.get("source_TCR_entity_id")}
    return {str(value).strip() for value in values if isinstance(value, str) and value.strip()}


def _record_matches_reference(
    candidate: Mapping[str, Any], gold: Mapping[str, Any], *, entity_mode: bool
) -> bool:
    cand_identity, gold_identity = (
        candidate["identity"],
        _identity(gold, str(gold.get("article_id") or "")),
    )
    if not _core_matches(gold_identity, cand_identity):
        return False
    if not entity_mode:
        return True
    gold_entity_id = gold.get("source_tcr_entity_id")
    if gold_entity_id and str(gold_entity_id) in _candidate_entities(candidate):
        return True
    if _reference_entity_keys(gold) & set(candidate.get("entity_keys", set())):
        return True
    gold_ids = set(str(x) for x in (gold.get("source_record_ids") or []))
    if gold_ids & set(candidate.get("source_record_ids", set())):
        return True
    return bool(_reference_locator_keys(gold) & set(candidate.get("locator_keys", set())))


def _reference_status(row: Mapping[str, Any]) -> str:
    reference = row.get("association_status", row.get("association_status"))
    return str(reference or "unknown")


_CORE_FIELDS = ("cdr3_alpha", "cdr3_beta", "peptide", "mhc")
_MISSING_LABEL = object()


def _reference_label_value(row: Mapping[str, Any]) -> Any:
    value = row.get("label", row.get("pair_label"))
    if value in (1, "1", True):
        return 1
    if value in (0, "0", False):
        return 0
    status = _reference_status(row).strip().lower()
    if status in {"positive", "negative", "strict_negative", "experimental_negative"}:
        return 1 if status == "positive" else 0
    return None


def _candidate_label_value(candidate: Mapping[str, Any]) -> Any:
    raw = candidate.get("raw") if isinstance(candidate.get("raw"), Mapping) else {}
    if "label" in raw:
        value = raw.get("label")
        if value in (1, "1", True):
            return 1
        if value in (0, "0", False):
            return 0
        if value is None:
            return None
        return _MISSING_LABEL
    status = candidate.get("status")
    if status == "positive":
        return 1
    if status == "negative":
        return 0
    if status == "measured_unlabeled":
        return None
    return _MISSING_LABEL


def _explicit_source_tokens(candidate: Mapping[str, Any]) -> set[tuple[Any, ...]]:
    tokens = {("record_id", value) for value in candidate.get("source_record_ids", set())}
    for key in candidate.get("locator_keys", set()):
        if key[0] != "__text__":
            tokens.add(("locator", *key))
    return tokens


def _candidate_source_ids(candidate: Mapping[str, Any]) -> set[str]:
    return {str(value) for value in candidate.get("source_record_ids", set()) if value}


def _candidate_locator_tokens(candidate: Mapping[str, Any]) -> set[tuple[Any, ...]]:
    return {key for key in candidate.get("locator_keys", set()) if key[0] != "__text__"}


def _reference_source_ids(row: Mapping[str, Any]) -> set[str]:
    return {str(value) for value in row.get("source_record_ids", []) if value}


def _reference_locator_tokens(row: Mapping[str, Any]) -> set[tuple[Any, ...]]:
    return {key for key in _reference_locator_keys(row) if key[0] != "__text__"}


def _loo_key(identity: Mapping[str, Any], omitted_field: str) -> tuple[Any, ...] | None:
    remaining = [(field, identity.get(field)) for field in _CORE_FIELDS if field != omitted_field]
    resolved = sum(value is not None and value != "" for _, value in remaining)
    minimum = 3 if omitted_field == "label" else 2
    if resolved < minimum:
        return None
    return tuple(remaining)


def _field_accuracy_metrics(
    pair_rows: list[dict[str, Any]],
    candidates_by_article: Mapping[str, list[dict[str, Any]]],
    matched_pairs: Mapping[tuple[str, str], int],
    pair_by_id: Mapping[str, dict[str, Any]],
) -> dict[str, Any]:
    """Score fields after independent source alignment or per-field leave-one-out matching."""
    candidates = [candidate for rows in candidates_by_article.values() for candidate in rows]
    candidate_by_key = {
        (candidate["article_id"], candidate["record_index"]): candidate for candidate in candidates
    }
    ref_by_article: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in pair_rows:
        ref_by_article[str(row.get("article_id") or row.get("article_id"))].append(row)

    independent_pairs: set[tuple[tuple[str, str], tuple[str, int]]] = set()
    independent_ambiguous: set[tuple[str, int]] = set()
    independent_ambiguous_refs: set[tuple[str, str]] = set()
    for article_id, refs in ref_by_article.items():
        article_candidates = candidates_by_article.get(article_id, [])
        ref_ids: list[set[str]] = []
        ref_locators: list[set[tuple[Any, ...]]] = []
        refs_by_id: dict[str, set[int]] = defaultdict(set)
        refs_by_locator: dict[tuple[Any, ...], set[int]] = defaultdict(set)
        candidates_by_id: dict[str, set[int]] = defaultdict(set)
        candidates_by_locator: dict[tuple[Any, ...], set[int]] = defaultdict(set)
        for index, ref in enumerate(refs):
            ids, locators = _reference_source_ids(ref), _reference_locator_tokens(ref)
            ref_ids.append(ids)
            ref_locators.append(locators)
            for token in ids:
                refs_by_id[token].add(index)
            for token in locators:
                refs_by_locator[token].add(index)
        for cand_index, candidate in enumerate(article_candidates):
            ids, locators = _candidate_source_ids(candidate), _candidate_locator_tokens(candidate)
            for token in ids:
                candidates_by_id[token].add(cand_index)
            for token in locators:
                candidates_by_locator[token].add(cand_index)

        used_independent_refs: set[int] = set()
        used_independent_candidates: set[int] = set()
        for cand_index, candidate in enumerate(article_candidates):
            ids, locators = _candidate_source_ids(candidate), _candidate_locator_tokens(candidate)
            id_targets = (
                set().union(*(refs_by_id.get(token, set()) for token in ids)) if ids else set()
            )
            resolved_ref: int | None = None
            id_candidate_conflict = False
            if len(id_targets) == 1:
                ref_index = next(iter(id_targets))
                candidate_targets = set().union(
                    *(candidates_by_id.get(token, set()) for token in ref_ids[ref_index])
                )
                if len(candidate_targets) == 1:
                    resolved_ref = ref_index
                else:
                    id_candidate_conflict = True
            locator_targets: set[int] = set()
            locator_candidate_conflict = False
            if resolved_ref is None:
                locator_targets = (
                    set().union(*(refs_by_locator.get(token, set()) for token in locators))
                    if locators
                    else set()
                )
                if len(locator_targets) == 1:
                    ref_index = next(iter(locator_targets))
                    candidate_targets = set().union(
                        *(
                            candidates_by_locator.get(token, set())
                            for token in ref_locators[ref_index]
                        )
                    )
                    if len(candidate_targets) == 1:
                        resolved_ref = ref_index
                    else:
                        locator_candidate_conflict = True
                if resolved_ref is None and (
                    len(id_targets) > 1
                    or id_candidate_conflict
                    or len(locator_targets) > 1
                    or locator_candidate_conflict
                ):
                    independent_ambiguous.add((article_id, candidate["record_index"]))
                    for ref_index in id_targets | locator_targets:
                        independent_ambiguous_refs.add((article_id, _row_id(refs[ref_index])))
            if resolved_ref is None:
                continue
            if resolved_ref in used_independent_refs or cand_index in used_independent_candidates:
                independent_ambiguous.add((article_id, candidate["record_index"]))
                independent_ambiguous_refs.add((article_id, _row_id(refs[resolved_ref])))
                continue
            used_independent_refs.add(resolved_ref)
            used_independent_candidates.add(cand_index)
            independent_pairs.add(
                ((article_id, _row_id(refs[resolved_ref])), (article_id, candidate["record_index"]))
            )

    per_field: dict[str, Any] = {}
    loo_counts: dict[str, int] = {}
    ambiguous_by_field: dict[str, dict[str, int]] = {}
    for field in (*_CORE_FIELDS, "label"):
        pairs = set(independent_pairs)
        used_refs = {ref_key for ref_key, _ in pairs}
        used_candidates = {cand_key for _, cand_key in pairs}
        ambiguous_refs: set[tuple[str, str]] = set(independent_ambiguous_refs)
        ambiguous_candidates: set[tuple[str, int]] = set(independent_ambiguous)
        for article_id, refs in ref_by_article.items():
            article_candidates = candidates_by_article.get(article_id, [])
            ref_groups: dict[tuple[Any, ...], list[tuple[str, str]]] = defaultdict(list)
            candidate_groups: dict[tuple[Any, ...], list[tuple[str, int]]] = defaultdict(list)
            for ref in refs:
                ref_key = (article_id, _row_id(ref))
                if ref_key in used_refs:
                    continue
                identity = _identity(ref, article_id)
                key = _loo_key(identity, field)
                if key is not None:
                    ref_groups[key].append(ref_key)
            for candidate in article_candidates:
                cand_key = (article_id, candidate["record_index"])
                if cand_key in used_candidates or cand_key in independent_ambiguous:
                    continue
                if _explicit_source_tokens(candidate):
                    continue
                key = _loo_key(candidate["identity"], field)
                if key is not None:
                    candidate_groups[key].append(cand_key)
            for key in ref_groups.keys() & candidate_groups.keys():
                ref_keys, cand_keys = ref_groups[key], candidate_groups[key]
                if len(ref_keys) == 1 and len(cand_keys) == 1:
                    pairs.add((ref_keys[0], cand_keys[0]))
                else:
                    ambiguous_refs.update(ref_keys)
                    ambiguous_candidates.update(cand_keys)

        correct = denominator = 0
        independent_count = loo_count = 0
        for ref_key, cand_key in pairs:
            reference = pair_by_id[ref_key[1]]
            candidate = candidate_by_key[cand_key]
            reference_identity = _identity(reference, ref_key[0])
            if field == "label":
                gold_value = _reference_label_value(reference)
                candidate_value = _candidate_label_value(candidate)
            else:
                gold_value = reference_identity.get(field)
                candidate_value = candidate["identity"].get(field)
                if gold_value is None:
                    continue
            denominator += 1
            correct += int(candidate_value is not _MISSING_LABEL and candidate_value == gold_value)
            if (ref_key, cand_key) in independent_pairs:
                independent_count += 1
            else:
                loo_count += 1
        loo_counts[field] = loo_count
        ambiguous_by_field[field] = {
            "reference_rows": len(ambiguous_refs),
            "output_records": len(ambiguous_candidates),
        }
        per_field[field] = {
            "correct": correct,
            "denominator": denominator,
            "accuracy": correct / denominator if denominator else None,
            "aligned_pairs": len(pairs),
            "independent_id_or_unique_source_row_pairs": independent_count,
            "leave_one_field_out_pairs": loo_count,
            "reference_coverage": len(pairs) / len(pair_rows) if pair_rows else None,
            "output_coverage": len(pairs) / len(candidates) if candidates else None,
            "ambiguous_reference_rows_excluded": len(ambiguous_refs),
            "ambiguous_output_records_excluded": len(ambiguous_candidates),
            "unresolved_output_records_excluded": max(
                0, len(candidates) - len(pairs) - len(ambiguous_candidates)
            ),
            "alignment_method": "exact source_record_id/unique locator, otherwise unique leave-one-field-out key",
        }

    # A separate matched-pair consistency check is useful for debugging, but is not field accuracy.
    consistency: dict[str, Any] = {}
    for field in (*_CORE_FIELDS, "label"):
        correct = denominator = 0
        for (article_id, reference_id), output_index in matched_pairs.items():
            reference = pair_by_id[reference_id]
            candidate = candidate_by_key[(article_id, output_index)]
            reference_identity = _identity(reference, article_id)
            if field == "label":
                gold_value = _reference_label_value(reference)
                candidate_value = _candidate_label_value(candidate)
            else:
                gold_value = reference_identity.get(field)
                candidate_value = candidate["identity"].get(field)
                if gold_value is None:
                    continue
            denominator += 1
            correct += int(candidate_value is not _MISSING_LABEL and candidate_value == gold_value)
        consistency[field] = {
            "correct": correct,
            "denominator": denominator,
            "fraction": correct / denominator if denominator else None,
        }

    return {
        **per_field,
        "alignment_summary": {
            "reference_records_all_statuses": len(pair_rows),
            "candidate_records_all_statuses": len(candidates),
            "unique_independent_source_pairs": len(independent_pairs),
            "ambiguous_independent_source_output_records": len(independent_ambiguous),
            "leave_one_field_out_pairs": loo_counts,
            "leave_one_field_out_ambiguity": ambiguous_by_field,
        },
        "consistency_check_on_full_positive_matches": consistency,
    }


def _core_profile_key(
    identity: Mapping[str, Any], profile: str | None = None
) -> tuple[Any, ...] | None:
    alpha, beta = identity.get("cdr3_alpha"), identity.get("cdr3_beta")
    peptide, mhc = identity.get("peptide"), identity.get("mhc")
    if not peptide or mhc is None or not (alpha or beta):
        return None
    if profile is None:
        profile = "alpha_beta" if alpha and beta else ("alpha_only" if alpha else "beta_only")
    return (
        profile,
        peptide,
        mhc,
        alpha if profile in {"alpha_beta", "alpha_only"} else None,
        beta if profile in {"alpha_beta", "beta_only"} else None,
    )


def _candidate_core_profiles(identity: Mapping[str, Any]) -> list[tuple[Any, ...]]:
    alpha, beta = identity.get("cdr3_alpha"), identity.get("cdr3_beta")
    profiles = []
    if alpha and beta:
        profiles.extend(("alpha_beta", "alpha_only", "beta_only"))
    elif alpha:
        profiles.append("alpha_only")
    elif beta:
        profiles.append("beta_only")
    return [
        key for profile in profiles if (key := _core_profile_key(identity, profile)) is not None
    ]


def _cdr3_boundary_variants(seq: str | None) -> list[str | None]:
    if not seq:
        return [None]
    out = {seq}
    if len(seq) > 2 and seq[0] == "C" and seq[-1] in ("F", "W"):
        out.add(seq[1:-1])
    if len(seq) > 1 and seq[0] == "C":
        out.add(seq[1:])
    if len(seq) > 2 and seq[:2] == "CA":
        out.add(seq[2:])
    if len(seq) > 1 and seq[-1] in ("F", "W"):
        out.add(seq[:-1])
    return sorted(out)


def _expanded_candidate_core_profiles(identity: Mapping[str, Any]) -> list[tuple[Any, ...]]:
    seen: set[tuple[Any, ...]] = set()
    result: list[tuple[Any, ...]] = []
    for a_var in _cdr3_boundary_variants(identity.get("cdr3_alpha")):
        for b_var in _cdr3_boundary_variants(identity.get("cdr3_beta")):
            v_ident = dict(identity, cdr3_alpha=a_var, cdr3_beta=b_var)
            for ck in _candidate_core_profiles(v_ident):
                if ck not in seen:
                    seen.add(ck)
                    result.append(ck)
    return result


def _reference_core_profiles(row: Mapping[str, Any], article_id: str) -> list[tuple[Any, ...]]:
    ident = _identity(row, article_id)
    if bool(row.get("entity_level_matching")):
        a = ident.get("cdr3_alpha")
        b = ident.get("cdr3_beta")
        res = list(_candidate_core_profiles(ident))
        if (
            a
            and len(a) > 2
            and a[0] == "C"
            and a[-1] in ("F", "W")
            and b
            and len(b) > 2
            and b[0] == "C"
            and b[-1] in ("F", "W")
        ):
            for ck in _candidate_core_profiles(dict(ident, cdr3_alpha=a[1:-1], cdr3_beta=b[1:-1])):
                if ck not in res:
                    res.append(ck)
        return res
    alphas: set[str | None] = set(_cdr3_boundary_variants(ident.get("cdr3_alpha")))
    betas: set[str | None] = set(_cdr3_boundary_variants(ident.get("cdr3_beta")))
    peps: set[str | None] = {ident.get("peptide")}
    mhcs: set[Any] = {ident.get("mhc")}

    # Schema-driven alternate sequence/MHC aliases supplied in the reference row
    for alt_alpha in row.get("alternate_cdr3_alpha") or ():
        alphas.update(_cdr3_boundary_variants(alt_alpha))
    for alt_beta in row.get("alternate_cdr3_beta") or ():
        betas.update(_cdr3_boundary_variants(alt_beta))
    for alt_pep in row.get("alternate_peptides") or ():
        peps.add(alt_pep)
    for alt_mhc in row.get("alternate_mhcs") or ():
        mhcs.add(mhc_key(alt_mhc))

    seen: set[tuple[Any, ...]] = set()
    result: list[tuple[Any, ...]] = []
    primary = _candidate_core_profiles(ident)
    for ck in primary:
        if ck not in seen:
            seen.add(ck)
            result.append(ck)
    for a in sorted(alphas, key=lambda x: x or ""):
        for b in sorted(betas, key=lambda x: x or ""):
            for p in sorted(peps, key=lambda x: x or ""):
                for m in mhcs:
                    v_ident = {"cdr3_alpha": a, "cdr3_beta": b, "peptide": p, "mhc": m}
                    prof = (
                        "alpha_beta"
                        if (a and b)
                        else ("alpha_only" if a else ("beta_only" if b else None))
                    )
                    if prof:
                        ck = _core_profile_key(v_ident, prof)
                        if ck is not None and ck not in seen:
                            seen.add(ck)
                            result.append(ck)
                    if bool(row.get("allow_beta_only_fallback")) and b:
                        ck_b = _core_profile_key(
                            {"cdr3_alpha": None, "cdr3_beta": b, "peptide": p, "mhc": m},
                            "beta_only",
                        )
                        if ck_b is not None and ck_b not in seen:
                            seen.add(ck_b)
                            result.append(ck_b)
    return result


def _candidate_entity_tokens(candidate: Mapping[str, Any]) -> set[tuple[Any, ...]]:
    tokens: set[tuple[Any, ...]] = set()
    for value in _candidate_entities(candidate):
        tokens.add(("entity_id", value))
    for alpha_hash, beta_hash in candidate.get("entity_keys", set()):
        tokens.add(("full_sequence", alpha_hash, beta_hash))
    tokens.update(("record_id", value) for value in candidate.get("source_record_ids", set()))
    tokens.update(("locator", *value) for value in candidate.get("locator_keys", set()))
    return tokens


def _reference_entity_tokens(row: Mapping[str, Any]) -> set[tuple[Any, ...]]:
    tokens: set[tuple[Any, ...]] = set()
    entity_id = row.get("source_tcr_entity_id")
    if entity_id:
        tokens.add(("entity_id", str(entity_id)))
    tokens.update(("full_sequence", *value) for value in _reference_entity_keys(row))
    tokens.update(("record_id", str(value)) for value in row.get("source_record_ids", []) if value)
    tokens.update(("locator", *value) for value in _reference_locator_keys(row))
    return tokens


def score(
    root: Path,
    system: str,
    *,
    output_format: str = "canonical",
    native_model: str = "deepseek",
    expected_articles: int = EXPECTED_ARTICLES,
    expected_positive_articles: int = 31,
    expected_positive_rows: int = EXPECTED_POSITIVE_ROWS,
    runs_root: Path | None = None,
) -> dict[str, Any]:
    root = root.resolve()
    explicit_runs_root = runs_root is not None
    runs_root = (runs_root or (root / "runs")).resolve()
    article_rows, positive_rows = _gold_rows(root / "reference", expected_positive_rows)
    reference_state = read_json(root / "reference" / "reference-state.json")
    article_labels = _article_labels(article_rows, expected_articles, expected_positive_articles)
    if len(article_labels) != expected_articles:
        raise ValueError(f"article count mismatch: {len(article_labels)} != {expected_articles}")
    pair_rows = read_jsonl(root / "reference" / "pair-reference.jsonl")
    pair_by_id = {_row_id(row): row for row in pair_rows}
    positive_rows = [pair_by_id.get(_row_id(row), row) for row in positive_rows]
    gold_by_article: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in positive_rows:
        gold_by_article[str(row.get("article_id") or row.get("article_id"))].append(row)

    predictions: dict[str, dict[str, Any] | None] = {}
    run_statuses: dict[str, str] = {}
    run_reasons: dict[str, str | None] = {}
    candidates_by_article: dict[str, list[dict[str, Any]]] = {}
    current_attempt_manifest = None if explicit_runs_root else _load_current_attempt_manifest(root)
    attempt_ids: dict[str, str | None] = {}
    archive_pending_attempts: set[str] = set()
    for article_id in sorted(article_labels):
        run_dir = runs_root / system / article_id
        attempt_entry = None
        if current_attempt_manifest is not None and output_format == "canonical":
            manifest_run_dir, attempt_entry, manifest_reason = _manifest_attempt(
                root, system, article_id, current_attempt_manifest
            )
            if manifest_reason:
                status, prediction, reason = "unresolved", None, manifest_reason
            else:
                run_dir = manifest_run_dir
                status, prediction, reason = _load_canonical(
                    run_dir, article_id, attempt_manifest=attempt_entry, manifest_root=root
                )
        elif output_format == "canonical":
            status, prediction, reason = _load_canonical(run_dir, article_id)
        elif output_format == "curator":
            if _execution_is_archive_pending(run_dir):
                archive_pending_attempts.add(article_id)
            status, prediction, reason = _load_canonical(
                run_dir, article_id, allow_archive_pending=True, require_execution=True
            )
        else:
            raise ValueError(f"unsupported output format: {output_format}")
        predictions[article_id] = prediction
        attempt_ids[article_id] = (
            str(attempt_entry.get("attempt_id"))
            if isinstance(attempt_entry, Mapping) and attempt_entry.get("attempt_id")
            else None
        )
        run_statuses[article_id] = status
        run_reasons[article_id] = reason
        candidates_by_article[article_id] = (prediction or {}).get("_parsed_records", [])

    article_counts = Counter()
    article_rows_out: list[dict[str, Any]] = []
    for article_id, truth in article_labels.items():
        status = run_statuses[article_id]
        prediction = predictions[article_id]
        decision = prediction.get("has_complete_experimental_pair") if prediction else None
        effective = status == "complete" and prediction is not None and isinstance(decision, bool)
        if effective:
            predicted = decision
            key = ("TP" if predicted else "FN") if truth else ("FP" if predicted else "TN")
            article_counts[key] += 1
        else:
            key = "UNRESOLVED"
            article_counts[key] += 1
        article_rows_out.append(
            {
                "article_id": article_id,
                "attempt_id": attempt_ids.get(article_id),
                "gold_has_complete_experimental_pair": truth,
                "prediction": prediction.get("has_complete_experimental_pair")
                if prediction
                else None,
                "run_technically_complete": status == "complete",
                "archive_pending": article_id in archive_pending_attempts,
                "run_status": status,
                "run_reason": run_reasons[article_id],
                "unread_material_count": len(prediction.get("unread_materials", []))
                if prediction
                else None,
                "outcome": key,
            }
        )
    complete_count = (
        article_counts["TP"] + article_counts["TN"] + article_counts["FP"] + article_counts["FN"]
    )
    article_metrics = {
        "fixed_denominator": expected_articles,
        "positive_articles": sum(article_labels.values()),
        "negative_articles": expected_articles - sum(article_labels.values()),
        "technically_complete": sum(status == "complete" for status in run_statuses.values()),
        "technically_incomplete": sum(status != "complete" for status in run_statuses.values()),
        "technical_completion_rate": sum(status == "complete" for status in run_statuses.values())
        / expected_articles
        if expected_articles
        else None,
        "confusion_on_complete_runs": {
            name: article_counts[name] for name in ("TP", "TN", "FP", "FN")
        },
        "complete_runs_without_article_decision": sum(
            status == "complete"
            and not isinstance((predictions[aid] or {}).get("has_complete_experimental_pair"), bool)
            for aid, status in run_statuses.items()
        ),
        "accuracy_on_complete_runs": (article_counts["TP"] + article_counts["TN"]) / complete_count
        if complete_count
        else None,
        "cohort_accuracy": (article_counts["TP"] + article_counts["TN"]) / expected_articles
        if complete_count == expected_articles
        else None,
        "correct_completed_deliveries": article_counts["TP"] + article_counts["TN"],
        "end_to_end_correct_delivery_rate": (article_counts["TP"] + article_counts["TN"])
        / expected_articles
        if expected_articles
        else None,
        "delivery_rate_interpretation": "Correct complete article decisions divided by the full cohort. Incomplete, failed, refused, and unstarted attempts are not correct completed deliveries; they are not reclassified as scientific negatives.",
        "cohort_precision": article_counts["TP"] / (article_counts["TP"] + article_counts["FP"])
        if complete_count == expected_articles and article_counts["TP"] + article_counts["FP"]
        else None,
        "cohort_recall": article_counts["TP"] / (article_counts["TP"] + article_counts["FN"])
        if complete_count == expected_articles and article_counts["TP"] + article_counts["FN"]
        else None,
        "reference_allow_scoring": reference_state.get("allow_scoring"),
        "interpretation": "Article scores use the current confirmed workbook decisions; reference limitations remain attached as recorded in reference-state.json.",
    }

    # Build global ID/locator indexes for explicit alignment to source entities.
    gold_ids: dict[str, list[dict[str, Any]]] = defaultdict(list)
    gold_locators: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for gold in positive_rows:
        for value in gold.get("source_record_ids", []):
            gold_ids[str(value)].append(gold)
        for value in _reference_locator_keys(gold):
            gold_locators[value].append(gold)

    matched: set[tuple[str, str]] = set()
    entity_pending_references: set[tuple[str, str]] = set()
    unmatchable_references: set[tuple[str, str]] = set()
    gold_match_target: dict[tuple[str, str], int] = {}
    candidate_match_target: dict[tuple[str, int], str] = {}
    pending_candidates: list[dict[str, Any]] = []
    entity_core_gold: dict[tuple[str, str, str, str], set[str]] = defaultdict(set)
    entity_core_candidates: dict[tuple[str, str, str, str], list[int]] = defaultdict(list)
    entity_core_gold_normalized: set[tuple[Any, ...]] = set()
    entity_core_candidates_normalized: set[tuple[Any, ...]] = set()
    per_article_record_stats: dict[str, dict[str, Any]] = {}

    for article_id in sorted(article_labels):
        gold = gold_by_article.get(article_id, [])
        candidates = candidates_by_article.get(article_id, [])
        positive_candidates = [
            candidate for candidate in candidates if candidate.get("status") == "positive"
        ]
        matching_candidates: list[dict[str, Any]] = list(positive_candidates)
        entity_mode = any(bool(row.get("entity_level_matching")) for row in gold)
        adjacency: list[list[int]] = [[] for _ in gold]
        gold_by_core: dict[tuple[Any, ...], list[int]] = defaultdict(list)
        gold_by_core_entity: dict[tuple[tuple[Any, ...], tuple[Any, ...]], list[int]] = defaultdict(
            list
        )
        gold_core_keys: list[tuple[Any, ...] | None] = []
        for gold_index, gold_row in enumerate(gold):
            ref_profiles = _reference_core_profiles(gold_row, article_id)
            core_key = ref_profiles[0] if ref_profiles else None
            gold_core_keys.append(core_key)
            rid = _row_id(gold_row)
            if core_key is None:
                unmatchable_references.add((article_id, rid))
                continue
            for ref_ck in ref_profiles:
                gold_by_core[ref_ck].append(gold_index)
                if entity_mode:
                    for token in _reference_entity_tokens(gold_row):
                        gold_by_core_entity[(ref_ck, token)].append(gold_index)
        for candidate_index, candidate in enumerate(matching_candidates):
            edges: set[int] = set()
            tokens = _candidate_entity_tokens(candidate) if entity_mode else set()
            for core_key in _expanded_candidate_core_profiles(candidate["identity"]):
                if entity_mode:
                    for token in tokens:
                        edges.update(gold_by_core_entity.get((core_key, token), []))
                else:
                    edges.update(gold_by_core.get(core_key, []))
            # Keep edge lists stable for deterministic one-to-one assignment.
            for gold_index in sorted(edges):
                adjacency[gold_index].append(candidate_index)
        assignments = _maximum_matching(adjacency, len(matching_candidates))
        article_matched = 0
        for local_gold_index, candidate_index in enumerate(assignments):
            if candidate_index < 0:
                continue
            gold_row = gold[local_gold_index]
            candidate = matching_candidates[candidate_index]
            rid = _row_id(gold_row)
            matched.add((article_id, rid))
            gold_match_target[(article_id, rid)] = candidate["record_index"]
            candidate_match_target[(article_id, candidate["record_index"])] = rid
            article_matched += 1

        if entity_mode:
            for gold_row in gold:
                raw_core = _raw_core_key(gold_row)
                entity_core_gold[raw_core].add(_row_id(gold_row))
                normalized_core = _core_profile_key(_identity(gold_row, article_id))
                if normalized_core is not None:
                    entity_core_gold_normalized.add(normalized_core)
            for candidate in positive_candidates:
                key = _raw_core_key(candidate["raw"])
                if all(key):
                    entity_core_candidates[key].append(candidate["record_index"])
                normalized_core = _core_profile_key(candidate["identity"])
                if normalized_core is not None:
                    entity_core_candidates_normalized.add(normalized_core)

        pending_core_refs: set[str] = set()
        if entity_mode:
            # Core-only evidence in entity mode supports the auxiliary core metric, but cannot be assigned to a source TCR entity.
            core_only_output_profiles = {
                key
                for candidate in positive_candidates
                if not _candidate_entity_tokens(candidate)
                for key in _candidate_core_profiles(candidate["identity"])
            }
            for gold_row in gold:
                rid = _row_id(gold_row)
                if (article_id, rid) in matched:
                    continue
                core_key = _core_profile_key(_identity(gold_row, article_id))
                if core_key in core_only_output_profiles:
                    pending_core_refs.add(rid)

        run_complete = run_statuses[article_id] == "complete"
        matched_ids = {_row_id(row) for row in gold if (article_id, _row_id(row)) in matched}
        entity_pending = pending_core_refs if run_complete else set()
        entity_pending_references.update((article_id, rid) for rid in entity_pending)
        unmatchable_ids = {
            _row_id(row) for row in gold if (article_id, _row_id(row)) in unmatchable_references
        }
        false_negative_ids = {
            _row_id(row)
            for row in gold
            if run_complete
            and _row_id(row) not in matched_ids
            and _row_id(row) not in entity_pending
            and _row_id(row) not in unmatchable_ids
        }
        article_dup_pos = 0
        article_fp_raw = 0
        article_fp_cores: set[tuple[Any, ...]] = set()
        gold_core_set = set(gold_by_core.keys())
        for candidate in positive_candidates:
            if (article_id, candidate["record_index"]) in candidate_match_target:
                continue
            c_ident = candidate["identity"]
            ck = _core_profile_key(c_ident)
            if not entity_mode and ck is not None:
                if ck[0] == "alpha_beta":
                    dup_cks = {
                        _core_profile_key(dict(c_ident, cdr3_alpha=a_var, cdr3_beta=b_var))
                        for a_var in _cdr3_boundary_variants(c_ident.get("cdr3_alpha"))
                        for b_var in _cdr3_boundary_variants(c_ident.get("cdr3_beta"))
                    } - {None}
                else:
                    dup_cks = set(_expanded_candidate_core_profiles(c_ident))
                if dup_cks & gold_core_set:
                    article_dup_pos += 1
                    continue
                article_fp_raw += 1
                is_unique_fp = ck not in article_fp_cores
                article_fp_cores.add(ck)
                pending_candidates.append(
                    {
                        "article_id": article_id,
                        "record_index": candidate["record_index"],
                        "observation_id": candidate.get("observation_id"),
                        "reason": "confirmed_false_positive"
                        if is_unique_fp
                        else "confirmed_false_positive_duplicate_in_article",
                        "core": {
                            k: c_ident.get(k)
                            for k in ("cdr3_alpha", "cdr3_beta", "peptide", "mhc_raw")
                        },
                        "source_locator": candidate.get("source_locator"),
                    }
                )
                continue
            reason = "unmatched_positive_output_pending_source_review"
            candidate_profiles = set(_candidate_core_profiles(c_ident))
            if entity_mode and candidate_profiles & entity_core_gold_normalized:
                reason = "entity_core_match_identity_unresolved"
            pending_candidates.append(
                {
                    "article_id": article_id,
                    "record_index": candidate["record_index"],
                    "observation_id": candidate.get("observation_id"),
                    "reason": reason,
                    "core": {
                        k: c_ident.get(k) for k in ("cdr3_alpha", "cdr3_beta", "peptide", "mhc_raw")
                    },
                    "source_locator": candidate.get("source_locator"),
                }
            )
        run_incomplete_ids = {
            _row_id(row)
            for row in gold
            if not run_complete
            and _row_id(row) not in matched_ids
            and _row_id(row) not in unmatchable_ids
        }
        per_article_record_stats[article_id] = {
            "reference_positive_rows": len(gold),
            "confirmed_matches": article_matched,
            "not_found_on_complete_run": len(false_negative_ids),
            "confirmed_false_positives": len(article_fp_cores),
            "confirmed_false_positive_rows_raw": article_fp_raw,
            "duplicate_positive_outputs_deduplicated": article_dup_pos,
            "run_incomplete_reference_rows": len(run_incomplete_ids),
            "entity_identity_pending_rows": len(entity_pending),
            "unmatchable_reference_rows": len(unmatchable_ids),
            "positive_output_records": len(positive_candidates),
            "unmatched_positive_outputs_pending": sum(
                1
                for x in pending_candidates
                if x["article_id"] == article_id
                and not str(x.get("reason", "")).startswith("confirmed_false_positive")
            ),
            "reference_scope": "author_linked_publication_data"
            if entity_mode
            else "article_supplementary_current_reference",
        }

    tp = len(matched)
    fn = sum(values["not_found_on_complete_run"] for values in per_article_record_stats.values())
    technical_unresolved = sum(
        values["run_incomplete_reference_rows"] for values in per_article_record_stats.values()
    )
    entity_unresolved = sum(
        values["entity_identity_pending_rows"] for values in per_article_record_stats.values()
    )
    unmatchable_unresolved = len(unmatchable_references)
    unresolved = technical_unresolved + entity_unresolved + unmatchable_unresolved
    confirmed_fp_count = sum(
        values.get("confirmed_false_positives", 0) for values in per_article_record_stats.values()
    )
    confirmed_fp_raw_count = sum(
        values.get("confirmed_false_positive_rows_raw", 0)
        for values in per_article_record_stats.values()
    )
    duplicate_pos_count = sum(
        values.get("duplicate_positive_outputs_deduplicated", 0)
        for values in per_article_record_stats.values()
    )
    pending_output_count = sum(
        values.get("unmatched_positive_outputs_pending", 0)
        for values in per_article_record_stats.values()
    )
    record_denominator = len(positive_rows)
    recall_confirmed_reference = tp / record_denominator if record_denominator else None
    precision_lower = (
        tp / (tp + confirmed_fp_count + pending_output_count)
        if tp + confirmed_fp_count + pending_output_count
        else None
    )
    f1_reference_proxy = (
        2
        * precision_lower
        * recall_confirmed_reference
        / (precision_lower + recall_confirmed_reference)
        if precision_lower is not None
        and recall_confirmed_reference is not None
        and precision_lower + recall_confirmed_reference
        else 0.0
        if precision_lower == 0 or recall_confirmed_reference == 0
        else None
    )
    record_metrics = {
        "positive_reference_rows": record_denominator,
        "confirmed_one_to_one_matches": tp,
        "not_found_on_technically_complete_runs": fn,
        "run_incomplete_reference_rows": technical_unresolved,
        "entity_identity_pending_reference_rows": entity_unresolved,
        "unmatchable_reference_rows": unmatchable_unresolved,
        "unresolved_reference_rows": unresolved,
        "positive_output_records": sum(
            values["positive_output_records"] for values in per_article_record_stats.values()
        ),
        "duplicate_positive_outputs_deduplicated": duplicate_pos_count,
        "unmatched_positive_output_records_pending": pending_output_count,
        "confirmed_false_positives": confirmed_fp_count,
        "confirmed_false_positive_rows_raw": confirmed_fp_raw_count,
        "precision": None
        if pending_output_count or reference_state.get("allow_scoring") is False
        else (
            tp / (tp + confirmed_fp_count + pending_output_count)
            if tp + confirmed_fp_count + pending_output_count
            else None
        ),
        "precision_lower_bound": precision_lower,
        "recall": None
        if unresolved or reference_state.get("allow_scoring") is False
        else recall_confirmed_reference,
        "recall_on_current_confirmed_reference": recall_confirmed_reference,
        "f1": None
        if unresolved or pending_output_count or reference_state.get("allow_scoring") is False
        else f1_reference_proxy,
        "f1_using_current_reference_and_precision_lower_bound": f1_reference_proxy,
        "status": "reference_limited"
        if reference_state.get("allow_scoring") is False
        else ("complete" if not unresolved and pending_output_count == 0 else "partial"),
        "interpretation": "Unmatched predictions are pending source adjudication and are not FP. Recall and F1 against the current reference are descriptive only while allow_scoring=false; they are not claims about uncovered source scope. precision_lower_bound counts unmatched positive outputs as pending. Entity-mode rows require source-identity evidence.",
    }

    entity_article_ids = {
        aid
        for aid, rows in gold_by_article.items()
        if any(bool(r.get("entity_level_matching")) for r in rows)
    }
    entity_gold_rows = [
        row for aid in sorted(entity_article_ids) for row in gold_by_article.get(aid, [])
    ]
    entity_gold_core_keys = {_raw_core_key(row) for row in entity_gold_rows}
    entity_candidate_core_keys = {key for key in entity_core_candidates if all(key)}
    entity_core_tp_raw_exact = len(entity_gold_core_keys & entity_candidate_core_keys)
    entity_core_tp = len(entity_core_gold_normalized & entity_core_candidates_normalized)
    entity_matches = sum(1 for aid, _ in matched if aid in entity_article_ids)
    entity_mode_unresolved = sum(
        per_article_record_stats.get(aid, {}).get("entity_identity_pending_rows", 0)
        for aid in entity_article_ids
    )
    entity_summary = {
        "reference_entity_target_rows": len(entity_gold_rows),
        "reference_unique_entity_ids": len(
            {
                row.get("source_tcr_entity_id")
                for row in entity_gold_rows
                if row.get("source_tcr_entity_id")
            }
        ),
        "reference_unique_core_keys": len(entity_gold_core_keys),
        "reference_entity_core_difference": len(entity_gold_rows) - len(entity_gold_core_keys),
        "confirmed_entity_target_matches": entity_matches,
        "entity_identity_pending_reference_rows": entity_mode_unresolved,
        "entity_target_recall_against_current_reference": entity_matches / len(entity_gold_rows)
        if entity_gold_rows
        else None,
        "core_deduplicated_matches_auxiliary": entity_core_tp,
        "core_deduplicated_reference_keys_normalized": len(entity_core_gold_normalized),
        "core_deduplicated_recall_auxiliary": entity_core_tp / len(entity_core_gold_normalized)
        if entity_core_gold_normalized
        else None,
        "core_deduplicated_matches_raw_exact_auxiliary": entity_core_tp_raw_exact,
        "core_deduplicated_reference_keys_raw_exact": len(entity_gold_core_keys),
        "unmatched_core_predictions_pending": len(
            entity_core_candidates_normalized - entity_core_gold_normalized
        ),
        "interpretation": f"The {len(entity_gold_rows):,} entity-target rows and {len(entity_gold_core_keys):,} raw-exact core keys are separate denominators (difference {len(entity_gold_rows) - len(entity_gold_core_keys):,}). Core-only outputs never count as entity matches; the identity-based entity recall is only against the current reference and remains limited by reference-state.",
    }

    fields = _field_accuracy_metrics(
        pair_rows, candidates_by_article, gold_match_target, pair_by_id
    )

    strata: dict[str, dict[str, Any]] = {}
    strata_labels: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in positive_rows:
        strata_labels[str(row.get("input_scope") or "unknown")].append(row)
    for scope, rows in sorted(strata_labels.items()):
        ids = {(str(row.get("article_id")), _row_id(row)) for row in rows}
        scope_tp = sum(1 for identity in ids if identity in matched)
        scope_fn = sum(
            1
            for identity in ids
            if identity not in matched
            and run_statuses.get(identity[0]) == "complete"
            and identity not in entity_pending_references
            and identity not in unmatchable_references
        )
        scope_unresolved = max(0, len(rows) - scope_tp - scope_fn)
        scope_fp = confirmed_fp_count if scope == "original_article_and_supplements" else 0
        scope_fp_raw = confirmed_fp_raw_count if scope == "original_article_and_supplements" else 0
        scope_dup = duplicate_pos_count if scope == "original_article_and_supplements" else 0
        scope_prec = (
            scope_tp / (scope_tp + scope_fp)
            if (scope == "original_article_and_supplements" and scope_tp + scope_fp)
            else None
        )
        scope_rec = scope_tp / len(rows) if rows else None
        scope_f1 = (
            (2 * scope_prec * scope_rec / (scope_prec + scope_rec))
            if (scope_prec is not None and scope_rec is not None and scope_prec + scope_rec)
            else None
        )
        strata[scope] = {
            "positive_reference_rows": len(rows),
            "confirmed_matches": scope_tp,
            "not_found_on_complete_runs": scope_fn,
            "confirmed_false_positives": scope_fp,
            "confirmed_false_positive_rows_raw": scope_fp_raw,
            "duplicate_positive_outputs_deduplicated": scope_dup,
            "unresolved_reference_rows": scope_unresolved,
            "precision_on_current_reference": scope_prec,
            "recall_on_current_reference": scope_rec,
            "f1_on_current_reference": scope_f1,
        }

    per_article = []
    for row in article_rows_out:
        article_id = row["article_id"]
        per_article.append({**row, **per_article_record_stats.get(article_id, {})})
    complete_record_recall_by_article = [
        per_article_record_stats[aid]["confirmed_matches"]
        / (
            per_article_record_stats[aid]["confirmed_matches"]
            + per_article_record_stats[aid]["not_found_on_complete_run"]
        )
        for aid in per_article_record_stats
        if run_statuses[aid] == "complete"
        and per_article_record_stats[aid]["confirmed_matches"]
        + per_article_record_stats[aid]["not_found_on_complete_run"]
        > 0
    ]
    positive_article_ids = [
        aid
        for aid in per_article_record_stats
        if per_article_record_stats[aid]["reference_positive_rows"]
    ]
    macro_metrics = {
        "article_record_recall_mean_on_decided_complete_articles": sum(
            complete_record_recall_by_article
        )
        / len(complete_record_recall_by_article)
        if complete_record_recall_by_article
        else None,
        "articles_in_decided_complete_record_macro": len(complete_record_recall_by_article),
        "article_record_recall_mean_all_positive_articles_on_current_reference": sum(
            per_article_record_stats[aid]["confirmed_matches"]
            / per_article_record_stats[aid]["reference_positive_rows"]
            for aid in positive_article_ids
        )
        / len(positive_article_ids)
        if positive_article_ids
        else None,
        "positive_articles_in_macro": len(positive_article_ids),
    }
    archive_pending_scored_complete = sum(
        run_statuses.get(aid) == "complete" for aid in archive_pending_attempts
    )
    archive_pending_scored_partial = sum(
        run_statuses.get(aid) == "partial" for aid in archive_pending_attempts
    )
    archive_pending_metrics = {
        "attempts": len(archive_pending_attempts),
        "scored_scientifically_complete": archive_pending_scored_complete,
        "scored_scientifically_partial": archive_pending_scored_partial,
        "unscored_or_invalid": len(archive_pending_attempts)
        - archive_pending_scored_complete
        - archive_pending_scored_partial,
    }
    report = {
        "schema": "curator-benchmark-score.v1",
        "system": system,
        "output_format": output_format,
        "native_model": native_model if output_format == "curator" else None,
        "reference_state": reference_state,
        "current_attempt_manifest": "evaluation/current-attempt-manifest.json"
        if current_attempt_manifest is not None
        else None,
        "run_status_counts": dict(Counter(run_statuses.values())),
        "archive_pending_metrics": archive_pending_metrics,
        "article_metrics": article_metrics,
        "record_metrics": record_metrics,
        "entity_and_core_metrics": entity_summary,
        "field_metrics": fields,
        "source_scope_metrics": strata,
        "macro_metrics": macro_metrics,
        "pending_output_records": len(pending_candidates),
        "unread_material_records": sum(
            len((predictions[aid] or {}).get("unread_materials", [])) for aid in predictions
        ),
    }
    output_dir = root / "evaluation" / system
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "summary.json", report)
    write_jsonl(output_dir / "per-article.jsonl", per_article)
    write_jsonl(
        output_dir / "positive-pair-matches.jsonl",
        [
            {"article_id": aid, "reference_pair_id": rid, "matched_output_record_index": idx}
            for (aid, rid), idx in sorted(gold_match_target.items())
        ],
    )
    write_jsonl(output_dir / "pending-output-records.jsonl", pending_candidates)
    write_jsonl(
        output_dir / "per-article-positive-reference.jsonl",
        [
            {
                "article_id": aid,
                "reference_pair_id": _row_id(row),
                "match_status": (
                    "matched"
                    if (aid, _row_id(row)) in matched
                    else "entity_identity_unresolved"
                    if (aid, _row_id(row)) in entity_pending_references
                    else "reference_identity_unmatchable"
                    if (aid, _row_id(row)) in unmatchable_references
                    else "run_incomplete"
                    if run_statuses[aid] != "complete"
                    else "not_found_on_complete_run"
                ),
            }
            for aid, rows in gold_by_article.items()
            for row in rows
        ],
    )
    return report


def _raw_core_key(record: Mapping[str, Any]) -> tuple[str, str, str, str]:
    return tuple(
        str(_field_value(record, field) or "").strip().upper()
        for field in ("cdr3_alpha", "cdr3_beta", "peptide", "mhc")
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("score", choices=["score"])
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument(
        "--runs-root",
        type=Path,
        help="Separate run tree (defaults to ROOT/runs); useful when runs are staged under /tmp",
    )
    parser.add_argument("--system", required=True)
    parser.add_argument("--format", choices=("canonical", "curator"), default="canonical")
    parser.add_argument("--native-model", choices=("deepseek", "sonnet"), default="deepseek")
    args = parser.parse_args(argv)
    report = score(
        args.root,
        args.system,
        output_format=args.format,
        native_model=args.native_model,
        runs_root=args.runs_root,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
