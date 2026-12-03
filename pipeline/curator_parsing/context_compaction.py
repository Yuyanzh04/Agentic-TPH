"""Lossless-by-reference views used when rebuilding the planner context.

The saved reading memory remains the authoritative, unit-addressable record. A
planner request only needs one copy of an identical source assessment; the full
assessment is still available through ``read_memory`` and ``focus_sources``.
"""

from __future__ import annotations

import json
from typing import Any

from .reading_memory import memory_summary


_SHARED_ASSESSMENT_FIELDS = (
    "status",
    "conclusion",
    "purpose",
    "related_source_units",
    "next_action",
)


def compact_reading_memory(agent) -> dict[str, Any]:
    """Return a compact planner view without dropping source coverage facts.

    Source assessments often apply to a batch of units. Repeating the same
    explanation and related-unit list once per unit was responsible for most of
    the planner prompt growth in large article sessions. Unit-specific ranges,
    counts and IDs stay on each item; repeated assessment prose is moved to a
    keyed table. The persisted ``state[\"reading_memory\"]`` is never changed.
    """

    entries = memory_summary(agent)
    groups: dict[str, list[dict[str, Any]]] = {}
    for entry in entries:
        shared = {
            key: entry.get(key) for key in _SHARED_ASSESSMENT_FIELDS if entry.get(key) is not None
        }
        key = json.dumps(shared, sort_keys=True, ensure_ascii=False, default=str)
        groups.setdefault(key, []).append(entry)

    shared_assessments: dict[str, dict[str, Any]] = {}
    units: list[dict[str, Any]] = []
    next_ref = 1
    for entry in entries:
        shared = {
            key: entry.get(key) for key in _SHARED_ASSESSMENT_FIELDS if entry.get(key) is not None
        }
        key = json.dumps(shared, sort_keys=True, ensure_ascii=False, default=str)
        group = groups[key]
        view = dict(entry)
        # A single entry is cheaper and clearer inline. Shared values are
        # referenced only when the same assessment is repeated for >=2 units.
        if len(group) >= 2:
            ref = None
            for existing_ref, assessment in shared_assessments.items():
                if assessment.get("_key") == key:
                    ref = existing_ref
                    break
            if ref is None:
                ref = f"reading-assessment-{next_ref}"
                next_ref += 1
                shared_assessments[ref] = {
                    **shared,
                    "unit_ids": [item["unit_id"] for item in group],
                    "_key": key,
                }
            view["assessment_ref"] = ref
            for field in _SHARED_ASSESSMENT_FIELDS:
                view.pop(field, None)
        # Empty coverage arrays are common for every unvisited text block and
        # made the same source summary dominate the wire context.  Keep the
        # unit and assessment references, together with non-empty coverage;
        # exact text and receipts remain in saved state and are restored by
        # read_memory/focus_sources when needed.
        units.append({key: value for key, value in view.items() if value not in (None, [], {}, "")})

    # _key is an implementation detail used only to merge groups above.
    for assessment in shared_assessments.values():
        assessment.pop("_key", None)
    return {
        "units": units,
        "shared_assessments": shared_assessments,
        "presentation": (
            "Unit-specific coverage remains on each unit. Repeated assessment "
            "prose is in shared_assessments by assessment_ref. Full receipts and "
            "source text remain saved; use read_memory or focus_sources to inspect."
        ),
    }


def transcription_for_context(value: dict[str, Any]) -> dict[str, Any]:
    """Present literal candidates once while keeping raw OCR receipts on disk."""
    view = {
        key: item
        for key, item in value.items()
        if key not in {"ocr_unit", "ocr_tokens", "ocr_preflight"}
    }
    if value.get("ocr_derived"):
        view["raw_evidence_presentation"] = (
            "Full OCR unit and raw TSV remain saved. read_transcription selects "
            "literal items; raw receipt paths do not imply native text or verified symbols."
        )
    return view


def reference_repeated_evidence(context: dict[str, Any]) -> dict[str, Any]:
    """Deduplicate exact article metadata and semantic claims in the wire view.

    References belong only to this request. Original locator trees, records and
    state remain unchanged, so inspect_state still returns their full evidence.
    """
    articles: dict[str, Any] = {}
    semantics: dict[str, Any] = {}
    article_keys: dict[str, str] = {}
    semantic_keys: dict[str, str] = {}

    def reference(value, registry, keys, prefix):
        key = json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)
        if key not in keys:
            ref = f"{prefix}-{len(keys) + 1}"
            keys[key] = ref
            registry[ref] = value
        return keys[key]

    def visit(value):
        if isinstance(value, list):
            return [visit(item) for item in value]
        if not isinstance(value, dict):
            return value
        view = {}
        for key, item in value.items():
            if key == "original_article" and isinstance(item, dict) and item:
                view["article_metadata_ref"] = reference(item, articles, article_keys, "article")
            elif key == "semantic_evidence" and isinstance(item, list) and item:
                view["semantic_evidence_refs"] = [
                    reference(claim, semantics, semantic_keys, "semantic") for claim in item
                ]
            else:
                view[key] = visit(item)
        return view

    projected = visit(context)
    if articles:
        projected["article_metadata"] = articles
    if semantics:
        projected["semantic_evidence_details"] = semantics
    if articles or semantics:
        projected["evidence_reference_policy"] = (
            "article_metadata_ref resolves in article_metadata; semantic_evidence_refs "
            "resolve in semantic_evidence_details. Exact content is present once here. "
            "These are presentation references only; source IDs, literal strings, "
            "saved records and original provenance are unchanged."
        )
    return projected
