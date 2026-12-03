"""Deliver raw extracted records with deterministic prefilter annotations.

No model is called here. Source-linked normalization and consumer admission run
downstream. Prefilter checks and review notes do not rewrite or null raw fields.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

from ..contracts import ModuleInput, ModuleResult
from ..facts.semantic import _decision, _explicit_evidence
from ..quality import prefilter_record
from ..tcr_harness import auto_join_article_records
from ..jsonl_output import alias_rows, write_rows


def _write_rows(root: Path, name: str, values) -> str:
    return write_rows(root / (name + ".jsonl"), values)


_BLOCKING_REVIEW_IMPACTS = frozenset({"identity", "pairing", "experimental_interpretation"})
_TERMINAL_RESOLVED_STATUSES = frozenset(
    {"resolved", "closed", "complete", "source_note", "source_note_saved"}
)


def _saved_blocking_reviews(session: dict) -> tuple[list[dict], dict[str, list[dict]]]:
    """Collect explicit unresolved record reviews without broadening their scope.

    Active ``manual_review`` entries and terminal ``unresolved`` entries are both
    persisted handoffs.  The exported manual artifact keeps every active manual
    entry, while only entries naming concrete records and a scientific
    identity/pairing/interpretation impact can affect Trainer admission.  Source
    notes, measurement-only annotations, and source-wide items remain visible
    without marking every record pending.
    """
    manual_values = session.get("manual_review", [])
    manual = copy.deepcopy(manual_values) if isinstance(manual_values, list) else []
    collected: list[dict] = []
    seen: set[str] = set()

    def review_key(value: dict) -> str:
        return json.dumps(
            {
                "record_ids": [str(item) for item in value.get("record_ids", [])],
                "field_paths": value.get("field_paths", {}),
                "impact": str(value.get("impact") or "").strip().lower(),
                "reason": str(value.get("reason") or ""),
            },
            sort_keys=True,
            ensure_ascii=False,
            default=str,
        )

    export_keys = {
        review_key(value)
        for value in manual
        if isinstance(value, dict)
        and str(value.get("impact") or "").strip().lower() in _BLOCKING_REVIEW_IMPACTS
        and isinstance(value.get("record_ids"), list)
        and value.get("record_ids")
    }
    terminal = session.get("last_result") or {}
    candidates = [
        ("manual_review", manual),
        (
            "unresolved",
            terminal.get("unresolved", []) if isinstance(terminal, dict) else [],
        ),
    ]
    for origin, values in candidates:
        if not isinstance(values, list):
            continue
        for value in values:
            if not isinstance(value, dict):
                continue
            impact = str(value.get("impact") or "").strip().lower()
            record_ids = value.get("record_ids")
            if (
                impact not in _BLOCKING_REVIEW_IMPACTS
                or not isinstance(record_ids, list)
                or not record_ids
            ):
                continue
            status = str(value.get("status") or "").strip().lower()
            if status in _TERMINAL_RESOLVED_STATUSES:
                continue
            key = review_key(value)
            if key in seen:
                continue
            seen.add(key)
            collected.append(copy.deepcopy(value))
            if origin == "unresolved":
                # The terminal handoff was previously report-only. Export it as
                # a human-review item too, without changing the saved session.
                if key not in export_keys:
                    manual.append(copy.deepcopy(value))
                    export_keys.add(key)

    by_record: dict[str, list[dict]] = {}
    for review in collected:
        for record_id in review.get("record_ids", []):
            by_record.setdefault(str(record_id), []).append(copy.deepcopy(review))
    return manual, by_record


def run(module_input: ModuleInput):
    """Export original records and deterministic prefilter decisions from a session."""
    module_input.require("session")
    session = json.loads(Path(module_input.artifacts["session"]).read_text())
    scope = module_input.scope
    if session["scope"]["article_id"] != scope.article_id:
        raise ValueError("session article differs from export scope")
    if scope.task_ids or scope.unit_ids or scope.asset_ids or scope.relation_ids:
        raise ValueError("delivery takes a complete explicitly supplied session")
    records = list(session.get("records", {}).values())
    units = session.get("observed", {})
    terminal = session.get("last_result") or {}
    manual, reviews_by_record = _saved_blocking_reviews(session)
    root = Path(module_input.output_dir)
    root.mkdir(parents=True, exist_ok=True)
    artifacts = {
        "records": _write_rows(root, "records", records),
        "delivered_records": alias_rows(root / "records.jsonl", root / "delivered_records.jsonl"),
    }
    # These source indexes are constant throughout one article delivery.
    unit_rows = list(units.values())
    units_by_id = {str(item["unit_id"]): item for item in unit_rows if item.get("unit_id")}
    context_sources = [
        item for item in unit_rows if isinstance(item.get("semantic_evidence"), (list, dict))
    ]
    joined_by_id, auto_join_summary = auto_join_article_records(
        session.get("records", {}), units, in_place=False
    )
    joined_records = [joined_by_id.get(str(item.get("observation_id")), item) for item in records]
    checked, native_confirmed, needs_inspection, quality = [], [], [], []
    for original in joined_records:
        # Derived metadata is attached only to a new object. records.jsonl stays exact.
        record = copy.deepcopy(original)
        record["delivery_policy"] = "direct_v1"
        record["verification_status"] = "not_requested"
        record.setdefault("source", {})["verification_status"] = "not_requested"
        from ..facts.table_row_provenance import attach_unique_table_row_provenance

        attach_unique_table_row_provenance(
            record,
            units_by_id,
            article_root=Path(module_input.artifacts["session"]).resolve().parent,
        )
        # Evidence interpretation is authored by the reader in semantic_evidence.
        # This adapter validates/assembles declarations; it never infers labels.
        evidence = _explicit_evidence(
            record,
            [],
            [],
            unit_rows,
            units_by_id=units_by_id,
            context_sources=context_sources,
        )
        record["semantic_decision"] = _decision(record, record["observation_id"], evidence)
        record["association"] = {
            key: record["semantic_decision"][key]
            for key in ("evidence_nature", "association_status", "label")
        }
        pending_reviews = reviews_by_record.get(str(record["observation_id"]), [])
        if pending_reviews:
            # This marker belongs only to the derived collection handoff. The raw
            # record remains byte-for-byte represented in records.jsonl.
            record["manual_review_pending"] = copy.deepcopy(pending_reviews)
        result = prefilter_record(record)
        quality.append(result)
        record["prefilter"] = result
        record["verification_context"] = {
            "session_path": str(Path(module_input.artifacts["session"]).resolve())
        }
        checked.append(record)
        if result["verification_needed"]:
            needs_inspection.append(record)
        # Transport partitions carry all records; no record is called verified
        # before source verification inspects its original source.
    relations = list(session.get("relations", {}).values())
    source_requests = list(
        session.get("source_requests", session.get("pending_source_requests", []))
    )
    for name, values in (
        ("checked_records", checked),
        ("verified_records", native_confirmed),
        ("quality_checks", quality),
        ("manual_review", manual),
        ("transcriptions", list(session.get("transcriptions", {}).values())),
        ("literal_reviews", []),
        ("review_requests", []),
        ("source_assessment_reviews", []),
        ("source_requests", source_requests),
        (
            "source_assessments",
            [
                {"unit_id": uid, **value}
                for uid, value in session.get("source_assessments", {}).items()
            ],
        ),
        ("normalizations", session.get("normalizations", [])),
        ("filtered_out", []),
        ("units", list(units.values())),
        ("relations", relations),
        ("verified_relations", []),
    ):
        artifacts[name] = _write_rows(root, name, values)
    for name, source in (
        ("review_queue", "checked_records"),
        ("prefilter_decisions", "quality_checks"),
    ):
        artifacts[name] = alias_rows(root / (source + ".jsonl"), root / (name + ".jsonl"))
    unresolved = copy.deepcopy(terminal.get("unresolved", []))
    if not terminal or session.get("pending"):
        unresolved.append({"reason": "article_not_submitted"})
    # Scientific handoffs and source limitations can coexist with completion.
    # Require the model's explicit report and the host's actual execution result.
    status = (
        "complete"
        if terminal.get("completion_status") == "complete"
        and terminal.get("execution_status") == "complete"
        and terminal.get("status") == "complete"
        and not session.get("pending")
        else "partial"
    )
    lines = [
        f"# Manual Review: {scope.article_id}",
        "",
        f"Delivered {len(records)} raw record(s); {len(needs_inspection)} flagged for provenance inspection.",
        "",
        "All extracted records are preserved. Flagged items do not trigger automatic model edits; the strict view filters records independently.",
        "",
    ]
    for item in manual:
        lines += [json.dumps(item, ensure_ascii=False), ""]
    for item in quality:
        if item["verification_needed"]:
            lines += [
                "## " + item["observation_id"],
                "",
                "Prefilter notes before downstream normalization/admission: "
                + json.dumps(item["reasons"], ensure_ascii=False),
                "",
            ]
    human = root / "human_review.md"
    human.write_text("\n".join(lines), encoding="utf-8")
    artifacts["human_review"] = str(human.resolve())
    report = {
        "contract_version": "curator-direct-delivery-v1",
        "article_id": scope.article_id,
        "status": status,
        "files": artifacts,
        "record_count": len(records),
        "delivered_count": len(records),
        "native_confirmed_count": len(native_confirmed),
        "occurrence_attention_count": len(needs_inspection),
        "prefilter_count": len(quality),
        "auto_join_summary": auto_join_summary,
        "model_verification_performed": False,
        "raw_values_overwritten": False,
        "strict_admission_performed": False,
        "strict_preview_performed": False,
        "prefilter_performed": True,
        "source_verification_performed": False,
        "production_write_performed": False,
        "unresolved": unresolved,
        "source_limitations": copy.deepcopy(terminal.get("source_limitations", [])),
        "partition_meaning": "These are raw collection records before downstream source-linked normalization and consumer admission; prefilter annotations do not discard raw values.",
    }
    path = root / "observations.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    artifacts["observations"] = str(path.resolve())
    return ModuleResult(
        "execute",
        scope,
        status,
        artifacts=artifacts,
        unresolved=unresolved,
        completed_items=len(records),
        total_items=len(records),
    )
