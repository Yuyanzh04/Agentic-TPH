#!/usr/bin/env python3
"""Score Curator run outputs against the included positive workbook references.

This scorer compares machine-emitted observations with the workbook-derived
reference JSONL files. It never reads source papers and never emits sequence
values into evaluation artifacts.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping

from core_engine.adapters.mhc_identity import normalize_mhc_identity
from pipeline.curator_parsing.verify.field_aliases import (
    _SOURCE_FIELD_ALIASES,
    mapped_record,
)
from pipeline.curator_science.gate import RECORD_KINDS
from pipeline.curator_science.normalization import normalize_cdr3, normalize_peptide

EXPECTED_INCLUDED_ARTICLES = 190
EXPECTED_POSITIVE_REFERENCES = 10_406
POSITIVE_ARTICLE_LABEL = "has_confirmed_pairs"
NEGATIVE_ARTICLE_LABEL = "no_complete_pairs"
_POSITIVE_STATUSES = {"positive"}
_NEGATIVE_STATUSES = {"negative", "strict_negative", "experimental_negative"}
_MEASURED_UNLABELED_STATUSES = {"measured_unlabeled"}
_POSITIVE_EVIDENCE_KINDS = {"record_positive", "source_row_positive", "table_positive"}
_EXPERIMENTAL_RECORD_KINDS = RECORD_KINDS & {
    "experimental_observation",
    "experimental_structure",
}


@dataclass(frozen=True)
class IdentityKey:
    article_id: str
    alpha: str | None
    beta: str | None
    peptide: str
    mhc: tuple[Any, ...]

    @property
    def profile(self) -> str:
        if self.alpha and self.beta:
            return "alpha_beta"
        return "alpha_only" if self.alpha else "beta_only"

    def duplicate_key(self) -> tuple[Any, ...]:
        return (
            self.article_id,
            bool(self.alpha),
            self.alpha,
            bool(self.beta),
            self.beta,
            self.peptide,
            self.mhc,
        )


@dataclass(frozen=True)
class GoldRow:
    reference_id: str
    article_id: str
    key: IdentityKey | None
    key_error: str | None


@dataclass(frozen=True)
class OutputRow:
    observation_id: str
    article_id: str
    key: IdentityKey | None
    key_error: str | None
    association_status: str
    is_experimental_pair: bool
    is_positive_pair: bool


def _nonempty(value: Any) -> bool:
    return value is not None and (not isinstance(value, str) or bool(value.strip()))


def _field_aliases(canonical: str) -> tuple[str, ...]:
    aliases = _SOURCE_FIELD_ALIASES.get(canonical, (canonical,))
    extras = {
        "cdr3_alpha": ("CDR3α", "α_cdr3"),
        "cdr3_beta": ("CDR3β", "β_cdr3"),
        "peptide": ("peptide", "peptide_sequence"),
        "mhc": ("MHC",),
    }.get(canonical, ())
    return tuple(dict.fromkeys((canonical, *aliases, *extras)))


def _resolve_field(fields: Mapping[str, Any], canonical: str) -> tuple[Any, str | None]:
    """Return one explicit alias value, refusing conflicting direct aliases."""
    present = [
        fields[name]
        for name in _field_aliases(canonical)
        if name in fields and _nonempty(fields[name])
    ]
    if not present:
        return None, None
    if any(not isinstance(value, str) for value in present):
        return None, f"{canonical}_not_scalar_text"
    if canonical in {"cdr3_alpha", "cdr3_beta"}:
        normalized = [normalize_cdr3(value) for value in present]
        if len(set(normalized)) > 1:
            return None, f"{canonical}_alias_conflict"
    elif canonical == "peptide":
        normalized = [normalize_peptide(value) for value in present]
        if len(set(normalized)) > 1:
            return None, "peptide_alias_conflict"
    else:
        normalized = [_mhc_key(value) for value in present]
        if len(set(normalized)) > 1:
            return None, "mhc_alias_conflict"
    return present[0], None


def _mhc_key(
    raw: Any, *, species_hint: Any = None, class_hint: Any = None
) -> tuple[Any, ...] | None:
    """Build a conservative pan-MHC comparison key from the production normalizer."""
    if not isinstance(raw, str) or not raw.strip():
        return None
    normalized = normalize_mhc_identity(raw, species_hint=species_hint, class_hint=class_hint)
    species = normalized.species
    mhc_class = normalized.mhc_class
    if normalized.canonical_full and not normalized.is_ambiguous:
        # The existing grouping identity collapses only allele resolution while
        # preserving species, locus, expression and mutation identity.
        return ("canonical", species, mhc_class, normalized.potential_group_identity)
    if normalized.candidates:
        return (
            "candidate_set",
            normalized.status,
            species,
            mhc_class,
            tuple(sorted(set(normalized.candidates))),
        )
    # If the project normalizer cannot preserve an identity, exact raw spelling
    # is the only permitted fallback; no allele is selected or inferred.
    return ("raw_exact", raw.strip().upper(), normalized.status, species, mhc_class)


def _build_identity(
    article_id: str,
    fields: Mapping[str, Any],
    *,
    allow_empty_chain: bool = False,
) -> tuple[IdentityKey | None, str | None]:
    alpha_raw, alpha_error = _resolve_field(fields, "cdr3_alpha")
    beta_raw, beta_error = _resolve_field(fields, "cdr3_beta")
    peptide_raw, peptide_error = _resolve_field(fields, "peptide")
    mhc_raw, mhc_error = _resolve_field(fields, "mhc")
    errors = [error for error in (alpha_error, beta_error, peptide_error, mhc_error) if error]
    if errors:
        return None, ";".join(errors)
    alpha = normalize_cdr3(alpha_raw)
    beta = normalize_cdr3(beta_raw)
    peptide = normalize_peptide(peptide_raw)
    if not alpha and not beta and not allow_empty_chain:
        return None, "no_explicit_alpha_or_beta_chain"
    if not peptide:
        return None, "peptide_missing"
    species_hint = next(
        (fields.get(name) for name in ("mhc_species", "species") if _nonempty(fields.get(name))),
        None,
    )
    class_hint = next(
        (
            fields.get(name)
            for name in ("mhc_class", "mhc_class_hint")
            if _nonempty(fields.get(name))
        ),
        None,
    )
    mhc = _mhc_key(mhc_raw, species_hint=species_hint, class_hint=class_hint)
    if mhc is None:
        return None, "mhc_missing_or_unresolved"
    return IdentityKey(article_id, alpha, beta, peptide, mhc), None


def _semantic_values(record: Mapping[str, Any]) -> dict[str, Any]:
    semantic = record.get("semantic_decision")
    if not isinstance(semantic, Mapping):
        semantic = {}
    association = record.get("association")
    if not isinstance(association, Mapping):
        association = {}

    def pick(name: str, *fallbacks: Any) -> Any:
        if name in semantic and semantic[name] is not None:
            return semantic[name]
        for value in fallbacks:
            if value is not None:
                return value
        return None

    semantic_status = semantic.get("association_status")
    association_status = association.get("status") or record.get("association_status")
    semantic_label = semantic.get("label")
    association_label = association.get("label")
    if association_label is None:
        association_label = record.get("label")
    status_conflict = bool(
        semantic_status not in (None, "")
        and association_status not in (None, "")
        and str(semantic_status).strip().lower() != str(association_status).strip().lower()
    )
    label_conflict = bool(
        semantic_label is not None
        and association_label is not None
        and semantic_label not in (association_label, str(association_label))
        and association_label not in (semantic_label, str(semantic_label))
    )
    return {
        "record_kind": pick("record_kind", record.get("record_kind")),
        "observation_kind": pick("observation_kind", record.get("observation_kind")),
        "evidence_nature": pick("evidence_nature", record.get("evidence_nature")),
        "status": pick("association_status", association_status),
        "label": pick("label", association_label),
        "evidence_kind": pick(
            "evidence_kind", association.get("evidence_kind"), record.get("evidence_kind")
        ),
        "label_attribution": pick(
            "label_attribution",
            association.get("label_attribution"),
            record.get("label_attribution"),
        ),
        "semantic_conflict": status_conflict or label_conflict,
        "decision_status": semantic.get("status"),
    }


def _positive_label(value: Any) -> bool:
    return value in (1, "1", True)


def _negative_label(value: Any) -> bool:
    return value in (0, "0", False)


def _experimental_pair_status(record: Mapping[str, Any]) -> str | None:
    """Use the source-declared or source-verified Curator decision only."""
    values = _semantic_values(record)
    failures = record.get("contract_failures")
    if not isinstance(failures, (list, tuple)):
        failures = []
    if "association_semantic_conflict" in failures or values["semantic_conflict"]:
        return None
    normalized_artifact = isinstance(record.get("normalized_fields"), Mapping)
    if normalized_artifact:
        # normalized_records.jsonl is emitted by the source-verification stage;
        # do not treat an unresolved/unlocated relationship as observed data.
        if record.get("positive_evidence_located") is not True:
            return None
    elif values["decision_status"] != "labeled":
        # checked_records.jsonl carries the deterministic decision assembled
        # from explicit semantic_evidence and its saved source receipts.
        return None
    record_kind = str(values["record_kind"] or "").strip().lower()
    if record_kind not in _EXPERIMENTAL_RECORD_KINDS:
        return None
    nature = str(values["evidence_nature"] or "").strip().lower()
    if nature != "experimental":
        return None
    observation_kind = str(values["observation_kind"] or "").strip().lower()
    if observation_kind and observation_kind not in {
        "tcr_pmhc_observation",
        "experimental_structure",
    }:
        return None
    status = str(values["status"] or "").strip().lower()
    evidence_kind = str(values["evidence_kind"] or "").strip().lower()
    label = values["label"]
    if status in _POSITIVE_STATUSES:
        attribution = str(values["label_attribution"] or "").strip().lower()
        if (
            not _positive_label(label)
            or evidence_kind not in _POSITIVE_EVIDENCE_KINDS
            or attribution not in {"per_record", "record", "source_row", "table_row"}
            or record.get("positive_evidence_located") is False
            or record.get("strict_positive_evidence_located") is False
            or normalized_artifact
            and record.get("strict_positive_evidence_located") is not True
        ):
            return None
        return "positive"
    if status in _NEGATIVE_STATUSES:
        return "negative" if _negative_label(label) else None
    if status in _MEASURED_UNLABELED_STATUSES:
        return "measured_unlabeled" if label is None else None
    return None


def _output_identity_fields(record: Mapping[str, Any]) -> Mapping[str, Any] | None:
    raw_fields = record.get("fields")
    if isinstance(raw_fields, Mapping):
        mapped = mapped_record(record).get("fields")
        return mapped if isinstance(mapped, Mapping) else None

    raw_fields = record.get("raw_fields")
    if isinstance(raw_fields, Mapping):
        mapped = mapped_record({"fields": dict(raw_fields)}).get("fields")
        fields = dict(mapped) if isinstance(mapped, Mapping) else {}
    else:
        fields = {}

    normalized = record.get("normalized_fields")
    normalized = normalized if isinstance(normalized, Mapping) else {}

    def field_value(name: str, top_level: str, normalized_key: str) -> Any:
        if _nonempty(fields.get(name)):
            return fields[name]
        detail = normalized.get(normalized_key)
        if isinstance(detail, Mapping):
            value = detail.get("raw")
            if not _nonempty(value):
                value = detail.get("normalized")
            if _nonempty(value):
                return value
        value = record.get(top_level)
        if _nonempty(value):
            return value
        if isinstance(detail, Mapping) and _nonempty(detail.get("value")):
            return detail["value"]
        return None

    for name, top_level, normalized_key in (
        ("cdr3_alpha", "alpha.cdr3", "alpha.cdr3"),
        ("cdr3_beta", "beta.cdr3", "beta.cdr3"),
        ("peptide", "antigen.epitope", "antigen.epitope"),
        ("mhc", "mhc.raw", "mhc.allele"),
    ):
        value = field_value(name, top_level, normalized_key)
        if _nonempty(value):
            fields[name] = value
    for name, top_level in (("mhc_species", "mhc.species"), ("mhc_class", "mhc.class")):
        if not _nonempty(fields.get(name)) and _nonempty(record.get(top_level)):
            fields[name] = record[top_level]
    return fields or None


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read {path.name}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"{path.name} must contain a JSON object")
    return value


_TERMINAL_TECHNICAL_REASONS = frozenset(
    {
        "budget_exhausted",
        "execution_failed",
        "model_output_budget_exhausted",
        "model_request_failed",
        "technical_review_required",
    }
)


def _has_technical_manual_review(value: Any) -> bool:
    if not isinstance(value, list):
        return False
    return any(isinstance(item, Mapping) and item.get("origin") == "technical" for item in value)


def _technical_handoff_reason(
    run_dir: Path, result: Mapping[str, Any], manifest: Mapping[str, Any]
) -> str | None:
    """Detect only explicit terminal technical handoffs, never transient call errors."""
    if result.get("runtime_error") or manifest.get("runtime_error"):
        return "run_records_exception"
    if _has_technical_manual_review(result.get("manual_review")) or _has_technical_manual_review(
        manifest.get("manual_review")
    ):
        return "technical_manual_review_pending"

    terminal_owners: list[Mapping[str, Any]] = [result]
    unresolved = result.get("unresolved")
    if not isinstance(unresolved, list):
        unresolved = []
    for item in unresolved:
        if not isinstance(item, Mapping):
            continue
        reason = str(item.get("reason") or "").strip().lower()
        if (
            item.get("origin") == "technical"
            or item.get("runtime_error")
            or item.get("error_type")
            or reason in _TERMINAL_TECHNICAL_REASONS
        ):
            return "terminal_technical_handoff"

    session_path = run_dir / "article_session.json"
    if not session_path.is_file():
        return None
    try:
        session = _read_json(session_path)
    except ValueError:
        return "article_session_metadata_invalid"
    terminal_owners.append(session)
    last_result = session.get("last_result")
    if isinstance(last_result, Mapping):
        terminal_owners.append(last_result)

    for owner in terminal_owners:
        if owner.get("runtime_error") or owner.get("error_type"):
            return "run_records_exception"
        if _has_technical_manual_review(owner.get("manual_review")):
            return "technical_manual_review_pending"
        unresolved_items = owner.get("unresolved")
        if not isinstance(unresolved_items, list):
            continue
        for item in unresolved_items:
            if not isinstance(item, Mapping):
                continue
            reason = str(item.get("reason") or "").strip().lower()
            if (
                item.get("origin") == "technical"
                or item.get("runtime_error")
                or item.get("error_type")
                or reason in _TERMINAL_TECHNICAL_REASONS
            ):
                return "terminal_technical_handoff"
    return None


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path.name}:{line_no} is invalid JSON") from exc
            if not isinstance(value, dict):
                raise ValueError(f"{path.name}:{line_no} must be an object")
            rows.append(value)
    return rows


def _article_id(row: Mapping[str, Any]) -> str:
    value = row.get("article_id")
    if value is None or not str(value).strip():
        raise ValueError("article reference is missing article_id")
    article_id = str(value).strip()
    if re.fullmatch(r"A\d+", article_id) is None:
        raise ValueError("unsupported article ID format")
    return article_id


def _gold_rows(rows: Iterable[Mapping[str, Any]]) -> list[GoldRow]:
    result: list[GoldRow] = []
    seen: set[str] = set()
    for row in rows:
        reference_id = str(row.get("reference_pair_id") or "").strip()
        article_id = _article_id(row)
        if not reference_id:
            raise ValueError("positive reference is missing reference_pair_id")
        if reference_id in seen:
            raise ValueError(f"duplicate reference_pair_id: {reference_id}")
        seen.add(reference_id)
        key, error = _build_identity(article_id, row)
        result.append(GoldRow(reference_id, article_id, key, error))
    return result


def _unkeyable_output_row(article_id: str, position: int, issue: str) -> OutputRow:
    return OutputRow(
        observation_id=f"__unkeyable_output_row_{position}__",
        article_id=article_id,
        key=None,
        key_error=issue,
        association_status="unknown_or_nonexperimental",
        is_experimental_pair=False,
        is_positive_pair=False,
    )


def _output_row(
    record: Mapping[str, Any],
    article_id: str,
    run_task_scope: str,
    position: int,
) -> OutputRow:
    observation_id = str(record.get("observation_id") or "").strip()
    if not observation_id:
        return _unkeyable_output_row(article_id, position, "observation_id_missing")
    declared_scopes = []
    if record.get("task_scope") not in (None, ""):
        declared_scopes.append(str(record["task_scope"]).strip())
    source = record.get("source")
    if isinstance(source, Mapping) and source.get("task_scope") not in (None, ""):
        declared_scopes.append(str(source["task_scope"]).strip())
    if not declared_scopes:
        return _unkeyable_output_row(article_id, position, "record_task_scope_missing")
    if any(scope != run_task_scope for scope in declared_scopes):
        return _unkeyable_output_row(article_id, position, "record_task_scope_mismatch")
    try:
        fields = _output_identity_fields(record)
        if not isinstance(fields, Mapping):
            return _unkeyable_output_row(article_id, position, "fields_missing_or_invalid")
        key, error = _build_identity(article_id, fields, allow_empty_chain=True)
    except (KeyError, TypeError, ValueError):
        return _unkeyable_output_row(article_id, position, "record_fields_invalid")
    if key is not None and not (key.alpha or key.beta):
        key, error = None, "no_explicit_alpha_or_beta_chain"
    status = _experimental_pair_status(record)
    is_pair = bool(key) and status is not None
    return OutputRow(
        observation_id=observation_id,
        article_id=article_id,
        key=key,
        key_error=error,
        association_status=status or "unknown_or_nonexperimental",
        is_experimental_pair=is_pair,
        is_positive_pair=is_pair and status == "positive",
    )


def _status_value(value: Any) -> str | None:
    return str(value).strip().lower() if isinstance(value, str) and value.strip() else None


def _scope_value(value: Any) -> str | None:
    return value.strip() if isinstance(value, str) and value.strip() else None


def _delivery_statuses(value: Any) -> dict[str, Any] | None:
    if not isinstance(value, Mapping):
        return None
    statuses: dict[str, Any] = {}
    for name in ("collection", "source_verification", "delivery"):
        section = value.get(name)
        if isinstance(section, Mapping):
            statuses[name] = _status_value(section.get("status"))
            consumers = section.get("consumers")
            if isinstance(consumers, Mapping):
                statuses[f"{name}_consumers"] = {
                    str(key): _status_value(item.get("status"))
                    for key, item in consumers.items()
                    if isinstance(item, Mapping)
                }
    direct_status = _status_value(value.get("status"))
    if direct_status:
        statuses["overall"] = direct_status
    return statuses or None


def _is_under(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
    except ValueError:
        return False
    return True


def _resolve_run_artifact(
    run_dir: Path,
    value: Any,
    *,
    anchor: str,
) -> Path | None:
    if not isinstance(value, str) or not value.strip():
        return None
    raw = Path(value.strip())
    run_root = run_dir.resolve()
    candidates: list[Path] = []
    if raw.is_absolute():
        candidates.append(raw)
    else:
        candidates.append(run_dir / raw)
    for index, component in enumerate(raw.parts):
        anchored = component == anchor
        if anchor == "source_verification":
            anchored = component == anchor or component.startswith(anchor + ".partial.")
        if anchored:
            candidates.append(run_dir.joinpath(*raw.parts[index:]))
    for candidate in candidates:
        try:
            resolved = candidate.resolve()
        except OSError:
            continue
        if _is_under(resolved, run_root) and resolved.is_file():
            return resolved
    return None


def _source_verification_report(
    run_dir: Path, delivery: Mapping[str, Any]
) -> tuple[Path | None, dict[str, Any] | None]:
    section = delivery.get("source_verification")
    if not isinstance(section, Mapping):
        section = {}
    report_path = _resolve_run_artifact(
        run_dir, section.get("report"), anchor="source_verification"
    )
    if report_path is None:
        for directory in (run_dir / "source_verification",):
            conventional = directory / "source_verification_report.json"
            if conventional.is_file():
                report_path = conventional.resolve()
                break
    if report_path is None:
        return None, None
    try:
        report = _read_json(report_path)
    except ValueError:
        return None, None
    if report.get("artifact_status") not in {"complete", "partial"}:
        return None, None
    return report_path, report


def _scoring_records_path(
    run_dir: Path, result: Mapping[str, Any]
) -> tuple[Path | None, str | None, str | None]:
    delivery = result.get("delivery")
    delivery = delivery if isinstance(delivery, Mapping) else {}
    source_report_path, source_report = _source_verification_report(run_dir, delivery)
    if source_report_path is not None and source_report is not None:
        normalized = source_report_path.parent / "normalized_records.jsonl"
        if normalized.is_file():
            return (
                normalized.resolve(),
                "source_verification.normalized_records",
                str(source_report.get("artifact_status")),
            )

    collection = delivery.get("collection")
    collection = collection if isinstance(collection, Mapping) else {}
    artifacts = collection.get("artifacts")
    artifacts = artifacts if isinstance(artifacts, Mapping) else {}
    checked = _resolve_run_artifact(run_dir, artifacts.get("checked_records"), anchor="collection")
    if checked is None:
        conventional = run_dir / "collection" / "checked_records.jsonl"
        if conventional.is_file():
            checked = conventional.resolve()
    if checked is not None:
        return checked, "collection.checked_records", None
    return None, None, None


def _load_run_data(
    run_dir: Path, article_id: str, model: str
) -> tuple[str, list[OutputRow], str | None, dict[str, Any]]:
    result_path = run_dir / "run_result.json"
    manifest_path = run_dir / "run_manifest.json"
    if not result_path.is_file() or not manifest_path.is_file():
        return "incomplete", [], "missing_run_artifact", {"artifacts_present": False}
    try:
        result = _read_json(result_path)
        manifest = _read_json(manifest_path)
    except ValueError as exc:
        return "incomplete", [], str(exc), {"artifacts_present": True}

    result_status = _status_value(result.get("status"))
    manifest_status = _status_value(manifest.get("status"))
    result_collection = _status_value(result.get("collection_status"))
    manifest_collection = _status_value(manifest.get("collection_status"))
    configuration = manifest.get("configuration")
    configuration = configuration if isinstance(configuration, Mapping) else {}
    result_task_scope = _scope_value(result.get("task_scope"))
    manifest_task_id = _scope_value(configuration.get("task_id"))
    expected_task_scope = f"fixed-{model}-{article_id}"
    metadata = {
        "artifacts_present": True,
        "run_result_status": result_status,
        "run_manifest_status": manifest_status,
        "collection_status": result_collection,
        "manifest_collection_status": manifest_collection,
        "result_task_scope": result_task_scope,
        "manifest_task_id": manifest_task_id,
        "expected_task_scope": expected_task_scope,
        "delivery_statuses": _delivery_statuses(result.get("delivery")),
        "archive_status": _status_value(
            result.get("archive", {}).get("status")
            if isinstance(result.get("archive"), Mapping)
            else None
        ),
    }

    allowed_terminal = {"complete", "partial"}
    if result_status not in allowed_terminal or manifest_status not in allowed_terminal:
        return "incomplete", [], "run_has_no_successful_terminal_status", metadata
    if result_status != manifest_status:
        return "incomplete", [], "run_result_manifest_status_mismatch", metadata
    if result_collection not in allowed_terminal or manifest_collection not in allowed_terminal:
        return "incomplete", [], "missing_or_failed_collection_status", metadata
    if result_collection != manifest_collection:
        return "incomplete", [], "collection_status_mismatch", metadata
    if (
        result.get("error_type")
        or manifest.get("error_type")
        or result.get("runtime_error")
        or manifest.get("runtime_error")
    ):
        return "incomplete", [], "run_records_exception", metadata
    if (
        result_task_scope != expected_task_scope
        or manifest_task_id != expected_task_scope
        or result_task_scope != manifest_task_id
    ):
        return "incomplete", [], "run_task_scope_mismatch", metadata

    technical_handoff = _technical_handoff_reason(run_dir, result, manifest)
    metadata["terminal_technical_handoff"] = technical_handoff
    if technical_handoff is not None:
        return "incomplete", [], technical_handoff, metadata

    records_path, records_layer, source_verification_status = _scoring_records_path(run_dir, result)
    metadata["scoring_artifact"] = records_layer
    metadata["source_verification_artifact_status"] = source_verification_status
    if records_path is None:
        return "incomplete", [], "missing_scoring_artifact", metadata
    try:
        records = _read_jsonl(records_path)
    except ValueError as exc:
        return "incomplete", [], str(exc), metadata

    output_rows: list[OutputRow] = []
    seen_ids: set[str] = set()
    for position, record in enumerate(records, 1):
        parsed = _output_row(record, article_id, expected_task_scope, position)
        if parsed.observation_id in seen_ids:
            parsed = _unkeyable_output_row(article_id, position, "duplicate_observation_id")
            while parsed.observation_id in seen_ids:
                parsed = OutputRow(
                    observation_id=parsed.observation_id + "_",
                    article_id=parsed.article_id,
                    key=None,
                    key_error=parsed.key_error,
                    association_status=parsed.association_status,
                    is_experimental_pair=False,
                    is_positive_pair=False,
                )
        seen_ids.add(parsed.observation_id)
        output_rows.append(parsed)
    return "complete", output_rows, None, metadata


def _run_data(
    runs_roots: Path | Iterable[Path], article_id: str, model: str
) -> tuple[str, list[OutputRow], str | None, int | None, dict[str, Any]]:
    roots = [runs_roots] if isinstance(runs_roots, Path) else list(runs_roots)
    reasons: list[str] = []
    first_metadata: dict[str, Any] = {}
    first_metadata_index: int | None = None
    for index, root in enumerate(roots):
        status, rows, reason, metadata = _load_run_data(root / article_id, article_id, model)
        if metadata.get("artifacts_present") and first_metadata_index is None:
            first_metadata = metadata
            first_metadata_index = index
        if status == "complete":
            return status, rows, None, index, metadata
        reasons.append(reason or "incomplete")
    return (
        "incomplete",
        [],
        ";".join(dict.fromkeys(reasons)) or "no_run_roots",
        first_metadata_index,
        first_metadata,
    )


def _positive_article_ids(articles: Iterable[Mapping[str, Any]]) -> dict[str, bool]:
    result: dict[str, bool] = {}
    for row in articles:
        if row.get("include_in_article_denominator") not in (True, "true", "True", "1", "yes"):
            continue
        article_id = _article_id(row)
        if article_id in result:
            raise ValueError(f"duplicate included article ID: {article_id}")
        label = row.get("article_verdict")
        if label == POSITIVE_ARTICLE_LABEL:
            result[article_id] = True
        elif label == NEGATIVE_ARTICLE_LABEL:
            result[article_id] = False
        else:
            raise ValueError(f"unsupported article label for {article_id}")
    return result


def _maximum_matching(adjacency: list[list[int]], right_count: int) -> list[int]:
    """Return a maximum one-to-one matching; -1 means that gold row is unmatched."""
    left_count = len(adjacency)
    pair_left = [-1] * left_count
    pair_right = [-1] * right_count
    distance = [-1] * left_count

    def bfs() -> bool:
        queue: deque[int] = deque()
        for left in range(left_count):
            if pair_left[left] == -1:
                distance[left] = 0
                queue.append(left)
            else:
                distance[left] = -1
        found = False
        while queue:
            left = queue.popleft()
            for right in adjacency[left]:
                owner = pair_right[right]
                if owner == -1:
                    found = True
                elif distance[owner] == -1:
                    distance[owner] = distance[left] + 1
                    queue.append(owner)
        return found

    def dfs(left: int) -> bool:
        for right in adjacency[left]:
            owner = pair_right[right]
            if owner == -1 or (distance[owner] == distance[left] + 1 and dfs(owner)):
                pair_left[left] = right
                pair_right[right] = left
                return True
        distance[left] = -1
        return False

    while bfs():
        for left in range(left_count):
            if pair_left[left] == -1:
                dfs(left)
    return pair_left


def score_rows(
    article_rows: list[Mapping[str, Any]],
    positive_reference_rows: list[Mapping[str, Any]],
    runs_root: Path | Iterable[Path],
    model: str,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    """Score already-loaded reference rows and write-ready run summaries."""
    article_labels = _positive_article_ids(article_rows)
    if not article_labels:
        raise ValueError("no included articles")
    gold_rows = _gold_rows(positive_reference_rows)
    if any(row.article_id not in article_labels for row in gold_rows):
        raise ValueError("positive reference belongs to an excluded or unknown article")

    duplicate_counts = Counter(row.key.duplicate_key() for row in gold_rows if row.key is not None)
    duplicate_groups = sum(count > 1 for count in duplicate_counts.values())
    duplicate_extra_rows = sum(count - 1 for count in duplicate_counts.values() if count > 1)
    max_multiplicity = max(duplicate_counts.values(), default=0)

    gold_by_article: dict[str, list[int]] = defaultdict(list)
    for i, row in enumerate(gold_rows):
        gold_by_article[row.article_id].append(i)
    per_article: list[dict[str, Any]] = []
    per_gold: list[dict[str, Any] | None] = [None] * len(gold_rows)
    complete_runs = 0
    incomplete_runs = 0
    confusion = Counter()
    total_record_matches = 0
    incomplete_gold_rows = 0
    unresolved_gold_keys = sum(row.key is None for row in gold_rows)
    not_found_complete = 0
    capacity_exhausted = 0
    experimental_pairs_total = 0
    positive_pairs_total = 0
    invalid_output_key_rows = 0

    for article_id, gold_positive in article_labels.items():
        run_status, outputs, run_reason, run_source_index, run_metadata = _run_data(
            runs_root, article_id, model
        )
        is_complete = run_status == "complete"
        complete_runs += int(is_complete)
        incomplete_runs += int(not is_complete)
        experimental_outputs = [row for row in outputs if row.is_experimental_pair]
        positive_outputs = [row for row in outputs if row.is_positive_pair]
        predicted_positive = bool(experimental_outputs) if is_complete else None
        experimental_pairs_total += len(experimental_outputs)
        positive_pairs_total += len(positive_outputs)
        invalid_output_key_rows += sum(row.key is None for row in outputs)
        if is_complete:
            pred = bool(predicted_positive)
            if gold_positive and pred:
                confusion["TP"] += 1
            elif gold_positive and not pred:
                confusion["FN"] += 1
            elif not gold_positive and pred:
                confusion["FP"] += 1
            else:
                confusion["TN"] += 1

        article_gold_indices = gold_by_article.get(article_id, [])
        valid_gold_indices = [i for i in article_gold_indices if gold_rows[i].key is not None]
        local_positive_outputs = [row for row in outputs if row.is_positive_pair]
        output_by_alpha: dict[tuple[Any, ...], list[int]] = defaultdict(list)
        output_by_beta: dict[tuple[Any, ...], list[int]] = defaultdict(list)
        output_by_pair: dict[tuple[Any, ...], list[int]] = defaultdict(list)
        for output_index, output in enumerate(local_positive_outputs):
            key = output.key
            if key is None:
                continue
            base = (key.article_id, key.peptide, key.mhc)
            if key.alpha:
                output_by_alpha[(*base, key.alpha)].append(output_index)
            if key.beta:
                output_by_beta[(*base, key.beta)].append(output_index)
            if key.alpha and key.beta:
                output_by_pair[(*base, key.alpha, key.beta)].append(output_index)
        adjacency: list[list[int]] = []
        candidate_counts: dict[int, int] = {}
        for gold_index in valid_gold_indices:
            gold_key = gold_rows[gold_index].key
            assert gold_key is not None
            base = (gold_key.article_id, gold_key.peptide, gold_key.mhc)
            if gold_key.alpha and gold_key.beta:
                candidates = output_by_pair.get((*base, gold_key.alpha, gold_key.beta), [])
            elif gold_key.alpha:
                candidates = output_by_alpha.get((*base, gold_key.alpha), [])
            elif gold_key.beta:
                candidates = output_by_beta.get((*base, gold_key.beta), [])
            else:
                candidates = []
            adjacency.append(candidates)
            candidate_counts[gold_index] = len(candidates)
        assignments = (
            _maximum_matching(adjacency, len(local_positive_outputs)) if is_complete else []
        )
        assigned_by_gold = (
            {
                gold_index: assignments[offset]
                for offset, gold_index in enumerate(valid_gold_indices)
            }
            if is_complete
            else {}
        )
        local_matched = 0
        local_unmatched = 0
        local_incomplete = 0
        local_unresolved = 0
        local_capacity = 0
        for gold_index in article_gold_indices:
            gold = gold_rows[gold_index]
            matched_output: OutputRow | None = None
            candidate_count = None
            if not is_complete:
                status = "run_incomplete"
                incomplete_gold_rows += 1
                local_incomplete += 1
            elif gold.key is None:
                status = "gold_key_unresolved"
                local_unresolved += 1
            else:
                candidate_count = candidate_counts.get(gold_index, 0)
                output_index = assigned_by_gold.get(gold_index, -1)
                if output_index >= 0:
                    status = "matched"
                    matched_output = local_positive_outputs[output_index]
                    total_record_matches += 1
                    local_matched += 1
                else:
                    status = "not_found"
                    not_found_complete += 1
                    local_unmatched += 1
                    if candidate_count:
                        capacity_exhausted += 1
                        local_capacity += 1
            per_gold[gold_index] = {
                "reference_id": gold.reference_id,
                "article_id": gold.article_id,
                "key_status": "comparable" if gold.key is not None else "unresolved",
                "key_issue": gold.key_error,
                "match_status": status,
                "matched_observation_id": matched_output.observation_id if matched_output else None,
                "matching_positive_observation_count": candidate_count,
                "gold_key_multiplicity": duplicate_counts.get(gold.key.duplicate_key(), 0)
                if gold.key
                else None,
            }
        per_article.append(
            {
                "article_id": article_id,
                "gold_article_label": "positive" if gold_positive else "negative",
                "technical_status": run_status,
                "run_reason": run_reason,
                "run_source_index": run_source_index,
                "run_result_status": run_metadata.get("run_result_status"),
                "run_manifest_status": run_metadata.get("run_manifest_status"),
                "collection_status": run_metadata.get("collection_status"),
                "manifest_collection_status": run_metadata.get("manifest_collection_status"),
                "result_task_scope": run_metadata.get("result_task_scope"),
                "manifest_task_id": run_metadata.get("manifest_task_id"),
                "expected_task_scope": run_metadata.get("expected_task_scope"),
                "scoring_artifact": run_metadata.get("scoring_artifact"),
                "source_verification_artifact_status": run_metadata.get(
                    "source_verification_artifact_status"
                ),
                "delivery_statuses": run_metadata.get("delivery_statuses"),
                "archive_status": run_metadata.get("archive_status"),
                "output_record_count": len(outputs) if is_complete else None,
                "experimental_pair_record_count": len(experimental_outputs)
                if is_complete
                else None,
                "positive_pair_record_count": len(positive_outputs) if is_complete else None,
                "predicted_pair": predicted_positive,
                "positive_gold_count": len(article_gold_indices),
                "positive_gold_matched": local_matched,
                "positive_gold_not_found": local_unmatched,
                "positive_gold_run_incomplete": local_incomplete,
                "positive_gold_key_unresolved": local_unresolved,
                "positive_gold_capacity_exhausted": local_capacity,
            }
        )

    denominator = len(article_labels)
    article_metrics: dict[str, Any] = {
        "status": "complete" if complete_runs == denominator else "withheld_incomplete_runs",
        "denominator": denominator,
        "complete_runs": complete_runs,
        "incomplete_runs": incomplete_runs,
        "positive_gold_articles": sum(article_labels.values()),
        "negative_gold_articles": denominator - sum(article_labels.values()),
        "confusion": None,
        "accuracy": None,
        "precision": None,
        "recall": None,
    }
    if complete_runs == denominator:
        tp, tn, fp, fn = (confusion[name] for name in ("TP", "TN", "FP", "FN"))
        article_metrics.update(
            confusion={"TP": tp, "TN": tn, "FP": fp, "FN": fn},
            accuracy=(tp + tn) / denominator if denominator else None,
            precision=tp / (tp + fp) if tp + fp else None,
            recall=tp / (tp + fn) if tp + fn else None,
        )

    gold_total = len(gold_rows)
    record_metrics = {
        "positive_gold_rows": gold_total,
        "matched_one_to_one": total_record_matches,
        "not_correctly_found": gold_total - total_record_matches,
        "not_found_on_complete_runs": not_found_complete,
        "run_incomplete_gold_rows": incomplete_gold_rows,
        "unresolved_gold_keys": unresolved_gold_keys,
        "candidate_capacity_exhausted_rows": capacity_exhausted,
        "recall": total_record_matches / gold_total if gold_total else None,
        "precision": None,
        "precision_note": "Not computed: the reference contains positive records only.",
    }
    result_status_counts = Counter(
        str(row.get("run_result_status") or "missing") for row in per_article
    )
    collection_status_counts = Counter(
        str(row.get("collection_status") or "missing") for row in per_article
    )
    summary = {
        "model": model,
        "run_status_counts": {
            "technically_evaluable": complete_runs,
            "technically_incomplete": incomplete_runs,
            "run_result_status": dict(sorted(result_status_counts.items())),
            "collection_status": dict(sorted(collection_status_counts.items())),
        },
        "article_metrics": article_metrics,
        "record_metrics": record_metrics,
        "positive_gold_key_duplicates": {
            "duplicate_distinct_keys": duplicate_groups,
            "duplicate_extra_rows": duplicate_extra_rows,
            "max_key_multiplicity": max_multiplicity,
            "matching_rule": "one-to-one between each gold row and a distinct positive output observation",
        },
        "output_quality": {
            "experimental_pair_records": experimental_pairs_total,
            "positive_experimental_pair_records": positive_pairs_total,
            "unkeyable_output_records": invalid_output_key_rows,
            "cross_record_relations_joined": 0,
        },
        "matching_contract": {
            "cdr3": "trim and uppercase only; no endpoint or fuzzy correction",
            "gold_chain_rule": "match every explicit gold chain; for one-chain gold, ignore any extra output chain",
            "same_observation_required": True,
            "mhc": "production pan-MHC normalizer compatibility key; identical complete candidate sets or exact raw fallback only when normalization cannot preserve identity",
            "candidate_chain_metadata": "retained as non-scoring metadata; never expanded",
            "article_pair_rule": "only explicitly declared experimental observations with positive, negative, or measured_unlabeled association and an explicit CDR3 chain, peptide, and MHC in one observation",
            "relations": "not joined: current Curator relation contract records source-supported links but does not create pairs",
            "technical_completion": "outer and manifest statuses must agree and be complete/partial; collection statuses must agree and be complete/partial; failed, interrupted, running, missing terminal status, exception/runtime_error, explicit technical handoff, or missing artifacts are technically incomplete",
            "run_root_precedence": "first terminal and parseable run in caller-provided order; partial statuses remain evaluable; no mtime-based selection",
            "record_artifact_precedence": "source-verification normalized_records.jsonl, then collection checked_records.jsonl; raw records.jsonl is never treated as a semantic decision",
            "task_scope_mapping": "result task_scope, manifest configuration task_id, and each record task_scope must match fixed-{model}-{external article ID}; only then map to the external article ID",
        },
    }
    return summary, per_article, [row for row in per_gold if row is not None]


def validate_reference_files(
    reference_dir: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    article_rows = _read_jsonl(reference_dir / "article-reference.jsonl")
    record_rows = _read_jsonl(reference_dir / "record-reference.jsonl")
    positive_rows = _read_jsonl(reference_dir / "positive-record-reference.jsonl")
    included_positive_rows = [
        row
        for row in record_rows
        if row.get("included_in_reference") in (True, "true", "True", "1", "yes")
        and row.get("pair_label") in (1, "1")
    ]
    positive_id_list = [str(row.get("reference_pair_id") or "") for row in included_positive_rows]
    given_id_list = [str(row.get("reference_pair_id") or "") for row in positive_rows]
    positive_ids = set(positive_id_list)
    given_ids = set(given_id_list)
    if (
        len(positive_id_list) != EXPECTED_POSITIVE_REFERENCES
        or len(positive_ids) != EXPECTED_POSITIVE_REFERENCES
        or len(given_id_list) != EXPECTED_POSITIVE_REFERENCES
        or len(given_ids) != EXPECTED_POSITIVE_REFERENCES
    ):
        raise ValueError(
            "positive reference count/ID drift: "
            f"record-reference={len(positive_id_list)} rows/{len(positive_ids)} IDs, "
            f"positive-record-reference={len(given_id_list)} rows/{len(given_ids)} IDs, "
            f"expected={EXPECTED_POSITIVE_REFERENCES}"
        )
    if positive_ids != given_ids:
        raise ValueError(
            "positive-record-reference is not the included positive filter of record-reference"
        )
    article_labels = _positive_article_ids(article_rows)
    if len(article_labels) != EXPECTED_INCLUDED_ARTICLES:
        raise ValueError(
            f"included article count drift: {len(article_labels)} != {EXPECTED_INCLUDED_ARTICLES}"
        )
    label_counts = Counter(article_labels.values())
    if label_counts != Counter({True: 32, False: 158}):
        raise ValueError(
            f"article label counts drift: positive={label_counts[True]}, negative={label_counts[False]}"
        )
    return article_rows, positive_rows


def _write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(dict(row), ensure_ascii=False, sort_keys=True) + "\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-dir", type=Path, required=True)
    parser.add_argument(
        "--runs-root",
        type=Path,
        action="append",
        required=True,
        help="Directory containing A### runs; repeat to add fallback roots after the primary",
    )
    parser.add_argument("--model", required=True, choices=("deepseek", "sonnet"))
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)

    article_rows, positive_rows = validate_reference_files(args.reference_dir)
    summary, per_article, per_gold = score_rows(
        article_rows, positive_rows, args.runs_root, args.model
    )
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise ValueError(f"output directory is not empty: {args.output_dir}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    _write_jsonl(args.output_dir / "per-article.jsonl", per_article)
    _write_jsonl(args.output_dir / "positive-gold-matches.jsonl", per_gold)
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
