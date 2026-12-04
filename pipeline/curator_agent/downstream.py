"""Reuse scientific delivery and admission; expose consumer views without a release."""

from __future__ import annotations

from copy import deepcopy
from collections.abc import Mapping
import json
from pathlib import Path

from .agent import _json_write
from pipeline.curator_parsing.contracts import ModuleInput, Scope
from pipeline.curator_parsing.execute.delivery import run as deliver
from pipeline.curator_science.run import DEFAULT_RULES_PATH, run_pipeline
from core_engine.curator.task_contract import task_contract


def _rows(path):
    with Path(path).open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))


def _source_parts(record: Mapping) -> list[dict]:
    """Keep source anchors useful for a human check without requiring row numbers."""
    parts: list[dict] = []
    source = record.get("source")
    if isinstance(source, Mapping):
        for name in (
            "article_ids",
            "evidence_ids",
            "source_unit_ids",
            "source_locator",
            "source_locators",
            "source_path",
            "content_path",
        ):
            value = source.get(name)
            if value not in (None, "", [], {}):
                parts.append({"part": name, "value": deepcopy(value)})
    provenance = record.get("field_provenance")
    if isinstance(provenance, Mapping):
        for field, declaration in sorted(provenance.items()):
            if not isinstance(declaration, Mapping):
                continue
            locators = {
                name: deepcopy(declaration[name])
                for name in (
                    "source_unit_ids",
                    "source_locator",
                    "source_locators",
                )
                if declaration.get(name) not in (None, "", [], {})
            }
            if locators:
                parts.append({"part": f"field:{field}", **locators})
    return parts


def _record_values(record: Mapping) -> dict:
    values = {
        name: deepcopy(record.get(name))
        for name in (
            "association_status",
            "label",
            "record_kind",
            "evidence_kind",
            "evidence_nature",
            "alpha.cdr3",
            "beta.cdr3",
            "antigen.epitope",
            "mhc.allele",
        )
        if name in record
    }
    for name in ("raw_fields", "effective_fields", "normalized_fields", "source_normalizations"):
        value = record.get(name)
        if isinstance(value, Mapping):
            values[name] = deepcopy(value)
    return values


def _related_source_parts(record_ids: list[str], by_id: Mapping[str, Mapping]) -> list[dict]:
    return [
        {"record_id": record_id, "parts": _source_parts(by_id[record_id])}
        for record_id in record_ids
        if record_id in by_id
    ]


def _limitation_needs_review(limitation: Mapping) -> bool:
    if (
        limitation.get("requires_manual_review") is True
        or limitation.get("scientific_review") is True
    ):
        return True
    text = json.dumps(limitation, ensure_ascii=False, default=str).lower()
    return (
        ("affinity" in text and any(word in text for word in ("cutoff", "threshold", "definition")))
        or ("prose" in text and "figure" in text)
        or any(word in text for word in ("source discrepancy", "suspected typo", "source conflict"))
    )


def _limitation_kind(limitation: Mapping) -> str:
    text = json.dumps(limitation, ensure_ascii=False, default=str).lower()
    return (
        "extraction_source_mismatch"
        if any(word in text for word in ("model", "extraction", "contradicted"))
        else "source_discrepancy"
    )


def _limitation_source_parts(
    limitation: Mapping, record_ids: list[str], by_id: Mapping[str, Mapping]
) -> list[dict]:
    provided = limitation.get("source_parts")
    if provided:
        return deepcopy(provided)
    parts = _related_source_parts(record_ids, by_id)
    for name in (
        "scope",
        "evidence_ids",
        "source_ids",
        "source_unit_ids",
        "source_locator",
        "source_locators",
    ):
        value = limitation.get(name)
        if value not in (None, "", [], {}):
            parts.append({"part": name, "value": deepcopy(value)})
    return parts


def _limitation_review_rows(limitations: list[Mapping], by_id: Mapping[str, Mapping]) -> list[dict]:
    rows: list[dict] = []
    for index, limitation in enumerate(limitations, 1):
        if not isinstance(limitation, Mapping) or not _limitation_needs_review(limitation):
            continue
        record_ids = [
            str(record_id)
            for record_id in (
                limitation.get("related_record_ids") or limitation.get("record_ids") or []
            )
            if str(record_id).strip()
        ]
        kind = _limitation_kind(limitation)
        rows.append(
            {
                "review_id": f"limitation:{index}",
                "kind": kind,
                "record_ids": record_ids,
                "source_parts": _limitation_source_parts(limitation, record_ids, by_id),
                "values": {"limitation": deepcopy(dict(limitation))},
                "reason": (
                    "The saved model extraction disagrees with a source-backed value; "
                    "review the source before changing the record."
                    if kind == "extraction_source_mismatch"
                    else "The source contains a suspected discrepancy; preserve both values "
                    "and resolve it manually without asserting a typo or rounding."
                ),
            }
        )
    return rows


def _support_review_rows(support_path: Path | None, by_id: Mapping[str, Mapping]) -> list[dict]:
    if support_path is None or not support_path.is_file():
        return []
    rows: list[dict] = []
    for receipt in _rows(support_path):
        status = str(receipt.get("status") or "").strip().lower()
        if status not in {
            "contradicted",
            "insufficient_evidence",
            "source_content_mismatch",
            "source_link_missing",
            "direct_extraction_unlinked",
        }:
            continue
        record_id = str(receipt.get("observation_id") or receipt.get("record_id") or "")
        if not record_id:
            continue
        source_ids = receipt.get("source_ids") or []
        parts = _related_source_parts([record_id], by_id)
        if source_ids:
            parts.append({"part": "support_source_ids", "value": deepcopy(source_ids)})
        rows.append(
            {
                "review_id": f"support:{record_id}:{status}",
                "kind": "extraction_source_mismatch"
                if status in {"contradicted", "source_content_mismatch"}
                else "source_support_incomplete",
                "record_ids": [record_id],
                "source_parts": parts,
                "values": {
                    "support_status": status,
                    "support_reason": receipt.get("reason"),
                    "source_ids": deepcopy(source_ids),
                    "record": _record_values(by_id[record_id]) if record_id in by_id else {},
                },
                "reason": (
                    "The source-support check disagrees with the saved extraction; this is "
                    "an extraction/source mismatch, not evidence that the article is wrong."
                    if status == "contradicted"
                    else "The source-support check could not confirm the saved extraction; "
                    "retain it and send it for human review."
                ),
            }
        )
    return rows


def scientific_review_rows(
    normalized_path: Path,
    conflicts_path: Path | None = None,
    source_limitations: list[Mapping] | None = None,
    support_path: Path | None = None,
) -> list[dict]:
    """Build explicit scientific handoffs while retaining every collected row."""
    rows = _rows(normalized_path)
    by_id = {str(row.get("observation_id")): row for row in rows if row.get("observation_id")}
    review: list[dict] = []
    for record_id, record in by_id.items():
        if str(record.get("association_status") or "").strip().lower() == "measured_unlabeled":
            review.append(
                {
                    "review_id": f"measurement:{record_id}",
                    "kind": "measured_unlabeled",
                    "record_ids": [record_id],
                    "source_parts": _source_parts(record),
                    "values": _record_values(record),
                    "reason": (
                        "The record currently has association_status=measured_unlabeled. "
                        "Preserve its raw value and review the source’s own label and "
                        "scope under the canonical Curator data contract before revising; "
                        "keep distinct assay and condition observations separate."
                    ),
                }
            )
        if "association_semantic_conflict" in {
            str(item) for item in record.get("contract_failures") or []
        }:
            review.append(
                {
                    "review_id": f"source-conflict:{record_id}:association_semantic_conflict",
                    "kind": "source_conflict",
                    "record_ids": [record_id],
                    "source_parts": _source_parts(record),
                    "values": _record_values(record),
                    "reason": (
                        "The saved source declarations disagree; preserve the original "
                        "values and resolve the concrete scientific scope manually."
                    ),
                }
            )
    if conflicts_path is not None and conflicts_path.is_file():
        for index, conflict in enumerate(_rows(conflicts_path), 1):
            record_ids = [
                str(record_id)
                for record_id in conflict.get("records", conflict.get("record_ids", []))
                if str(record_id).strip()
            ]
            conflict_id = str(conflict.get("conflict_id") or f"source-conflict-{index}")
            record_values = {
                record_id: _record_values(by_id[record_id])
                for record_id in record_ids
                if record_id in by_id
            }
            source_parts = [
                {"record_id": record_id, "parts": _source_parts(by_id[record_id])}
                for record_id in record_ids
                if record_id in by_id
            ]
            review.append(
                {
                    "review_id": f"conflict:{conflict_id}",
                    "kind": (
                        "association_variation"
                        if conflict.get("kind") == "same_tcr_different_pmhc"
                        else "source_conflict"
                    ),
                    "record_ids": record_ids,
                    "source_parts": source_parts,
                    "values": {
                        "field": conflict.get("field"),
                        "conflict_values": deepcopy(conflict.get("values", [])),
                        "record_values": record_values,
                    },
                    "reason": (
                        "The same reported TCR sequence occurs with multiple fully specified pMHC targets. "
                        "This alone does not establish a contradiction or cross-reactivity; compare the "
                        "receptor-chain resolution and experimental scope. Records remain unchanged."
                        if conflict.get("kind") == "same_tcr_different_pmhc"
                        else "The source-verification conflict detector found incompatible source values; "
                        "inspect the cited source parts for a suspected typo or other "
                        "scientific discrepancy. Records remain unchanged."
                    ),
                    "conflict": deepcopy(conflict),
                }
            )
    review.extend(_limitation_review_rows(source_limitations or [], by_id))
    review.extend(_support_review_rows(support_path, by_id))
    return review


def write_scientific_review(
    root: Path,
    normalized_path: Path,
    conflicts_path: Path | None = None,
    *,
    source_limitations: list[Mapping] | None = None,
    support_path: Path | None = None,
) -> tuple[Path, int]:
    path = root / "scientific_review_queue.jsonl"
    rows = scientific_review_rows(
        normalized_path,
        conflicts_path,
        source_limitations=source_limitations,
        support_path=support_path,
    )
    _write_rows(path, rows)
    return path, len(rows)


def consumer_views(
    root: Path,
    normalized_path: Path,
    *,
    task: str,
    uncertain_pair_policy: str = "exclude",
    conflicts_path: Path | None = None,
) -> dict:
    """Project only the consumer profile selected by the explicit Curator task."""
    if uncertain_pair_policy not in {"exclude", "include_flagged"}:
        raise ValueError("uncertain_pair_policy must be exclude or include_flagged")
    selected_task = task_contract(task)
    rows = _rows(normalized_path)
    conflicted_record_ids: set[str] = set()
    if conflicts_path is not None and conflicts_path.is_file():
        for conflict in _rows(conflicts_path):
            if conflict.get("kind") in {
                "outcome_disagreement",
                "duplicate_disagreement",
                "intra_group_inconsistent",
            }:
                for rid in conflict.get("records", conflict.get("record_ids", [])):
                    if str(rid).strip():
                        conflicted_record_ids.add(str(rid).strip())
    report = {}
    consumer = "trainer" if selected_task.requires_tcr_pair else "recommendation"
    filename = "eligible_records.jsonl" if consumer == "trainer" else "interest_records.jsonl"
    for consumer, filename in ((consumer, filename),):

        def eligible(row):
            if str(row.get("observation_id") or "") in conflicted_record_ids:
                return False
            if row.get("manual_review_pending") or row.get("review_flags"):
                return False
            if not row.get("consumer_admission", {}).get(consumer, {}).get("eligible"):
                return False
            if row.get("record_support", {}).get("status") not in {
                "supported",
                "source_linked_extraction",
            }:
                return False
            if consumer != "trainer":
                return True
            # Trainer input must carry an explicitly positive, source-backed
            # sequence observation.  Auxiliary/measured rows stay available
            # for review and recommendation without entering this view.
            return (
                str(row.get("association_status") or "").strip().lower() == "positive"
                and row.get("label") in {1, "1"}
                and bool(str(row.get("beta.cdr3") or "").strip())
                and bool(str(row.get("antigen.epitope") or "").strip())
                and bool(str(row.get("mhc.allele") or "").strip())
            )

        def flagged_candidate(row):
            # This is an explicit inclusion policy, not a scientific confirmation.
            # It only relaxes review exclusions, never missing/invalid pair data.
            if consumer != "trainer" or uncertain_pair_policy != "include_flagged":
                return False
            reasons = set(row.get("gate_reasons") or [])
            if not reasons or not reasons <= {"needs_review", "record_source_support_unconfirmed"}:
                return False
            reviews = row.get("manual_review_pending") or []
            from pipeline.curator_parsing.review_interpretation import (
                validated_saved_interpretation,
            )

            candidates = [
                item
                for item in reviews
                if item.get("impact")
                in {"identity", "pairing", "experimental_interpretation", "measurement"}
                and item.get("origin", "scientific") == "scientific"
            ]
            if not any(
                validated_saved_interpretation(item, row["observation_id"]) for item in candidates
            ):
                return False
            return (
                not row.get("verification_failed")
                and row.get("record_support", {}).get("status")
                in {"supported", "contradicted", "insufficient_evidence"}
                and str(row.get("association_status") or "").lower() == "positive"
                and row.get("label") in {1, "1"}
                and all(
                    str(row.get(field) or "").strip()
                    for field in ("beta.cdr3", "antigen.epitope", "mhc.allele")
                )
            )

        selected = []
        flagged_ids = []
        for row in rows:
            strict = eligible(row)
            flagged = not strict and flagged_candidate(row)
            if not (strict or flagged):
                continue
            projected = deepcopy(row)
            projected["uncertainty_flag"] = bool(projected.get("uncertainty_flag") or flagged)
            projected["selection_policy"] = (
                uncertain_pair_policy if consumer == "trainer" else "interest"
            )
            projected["selected_as_uncertain"] = flagged
            # Retain consumer_admission, source-support status and raw values exactly;
            # inclusion must remain distinguishable from the strict scientific gate.
            projected["strict_training_eligible"] = bool(
                row.get("consumer_admission", {}).get("trainer", {}).get("eligible")
            )
            selected.append(projected)
            if flagged:
                flagged_ids.append(row["observation_id"])
        path = root / consumer / filename
        _write_rows(path, selected)
        missing_authors = [
            row["observation_id"]
            for row in selected
            if consumer == "recommendation" and not row.get("source", {}).get("authors")
        ]
        report[consumer] = {
            "status": "partial" if missing_authors else "complete",
            "record_count": len(selected),
            "records": str(path),
            "missing_author_record_ids": missing_authors,
            "uncertain_pair_policy": uncertain_pair_policy
            if consumer == "trainer"
            else "not_applicable",
            "included_uncertain_count": len(flagged_ids),
            "included_uncertain_record_ids": flagged_ids,
        }
    return report


def finalize_science(
    agent,
    *,
    task: str,
    public_refs: Path | None = None,
    rules: Path | None = None,
) -> dict:
    """Normalize the saved extraction once and project its task-specific view."""
    if task != agent.task:
        raise ValueError("delivery task differs from the Curator run task")
    root = agent.run_root
    from .agent import _config_values, _config_value

    uncertain_pair_policy = (
        _config_value(
            _config_values(getattr(agent, "env_file", None)),
            "CURATOR_UNCERTAIN_PAIR_POLICY",
            default="exclude",
        )
        .strip()
        .lower()
    )
    if uncertain_pair_policy not in {"exclude", "include_flagged"}:
        raise ValueError("CURATOR_UNCERTAIN_PAIR_POLICY must be exclude or include_flagged")
    collection = deliver(
        ModuleInput(
            Scope(agent.request.scope.article_id),
            {"session": agent.path},
            root / "collection",
            agent.request.budget,
        )
    )
    report = {"collection": {"status": collection.status, "artifacts": collection.artifacts}}
    checked = Path(collection.artifacts["checked_records"])
    if public_refs is None:
        public_refs = root / "public-refs-not-supplied"
        public_refs.mkdir(exist_ok=True)
    rules = rules or DEFAULT_RULES_PATH
    normalization_root = root / "normalization"
    delivery_root = root / "delivery"
    normalization_report_path = normalization_root / "gate_report.json"
    normalization = run_pipeline(
        checked,
        public_refs,
        normalization_root,
        rules,
        env_file=getattr(agent, "env_file", None),
        verification_backend=None,
        verification_receipts=None,
        resume=normalization_root.exists(),
        source_verification_mode=False,
    )

    observations_path = Path(collection.artifacts.get("observations", ""))
    observations = (
        json.loads(observations_path.read_text(encoding="utf-8"))
        if observations_path.is_file()
        else {}
    )
    normalized_path = normalization_root / "normalized_records.jsonl"
    conflict_path = normalization_root / "cross_conflicts.jsonl"
    support_path = normalization_root / "record_source_support.jsonl"
    review_path, review_count = write_scientific_review(
        normalization_root,
        normalized_path,
        conflict_path,
        source_limitations=observations.get("source_limitations", []),
        support_path=support_path,
    )
    consumers = consumer_views(
        delivery_root,
        normalized_path,
        task=task,
        uncertain_pair_policy=uncertain_pair_policy,
        conflicts_path=conflict_path,
    )
    delivery_status = (
        "partial"
        if any(item.get("status") != "complete" for item in consumers.values())
        else "complete"
    )
    report["normalization"] = {
        "status": normalization["artifact_status"],
        "report": str(normalization_report_path),
        "source_support_mode": "source_linked_extraction",
        "public_reference_records_scanned": normalization["public_reference_records_scanned"],
        "public_reference_comparison": "provided"
        if public_refs.name != "public-refs-not-supplied"
        else "not_requested",
        "scientific_review_queue": str(review_path),
        "scientific_review_count": review_count,
    }
    report["delivery"] = {
        "status": delivery_status,
        "consumers": consumers,
    }
    _json_write(delivery_root / "report.json", report)
    return report
