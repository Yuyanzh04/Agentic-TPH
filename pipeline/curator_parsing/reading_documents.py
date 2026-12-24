"""Structured, source-addressed working documents for Curator reading."""

from __future__ import annotations

from pathlib import Path


TEXT_FIELDS = ("material_type", "description", "main_contents", "how_to_use")
CONTEXT_LIMITS = {
    "material_type": 80,
    "description": 220,
    "main_contents": 520,
    "how_to_use": 320,
}
LOCATOR_KEYS = (
    "member_path",
    "page",
    "sheet",
    "table",
    "section",
    "block",
    "xpath",
    "css_selector",
    "row",
    "row_range",
    "cell",
    "char_span",
    "bbox",
)


def _required_text(value, field):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be non-empty text")
    return value.strip()


def normalize_material_update(update, *, agent, known_assets):
    """Validate one complete per-asset upsert against this article's source scope."""
    if not isinstance(update, dict):
        raise ValueError("each material document must be an object")
    allowed = {
        "asset_id",
        *TEXT_FIELDS,
        "source_unit_ids",
        "evidence_ids",
        "context_source_evidence_ids",
        "related_asset_ids",
        "open_questions",
    }
    unknown = set(update) - allowed
    if unknown:
        raise ValueError("unknown material document fields: " + ", ".join(sorted(unknown)))

    asset_id = update.get("asset_id")
    if not isinstance(asset_id, str) or asset_id not in known_assets:
        raise ValueError("asset_id must identify a material in the current article scope")

    normalized = {"asset_id": asset_id}
    for field in TEXT_FIELDS:
        normalized[field] = _required_text(update.get(field), field)

    source_ids = update.get("source_unit_ids") or []
    evidence_ids = update.get("evidence_ids") or []
    context_ids = update.get("context_source_evidence_ids") or []
    related_ids = update.get("related_asset_ids") or []
    questions = update.get("open_questions") or []
    for field, value in (
        ("source_unit_ids", source_ids),
        ("evidence_ids", evidence_ids),
        ("context_source_evidence_ids", context_ids),
        ("related_asset_ids", related_ids),
        ("open_questions", questions),
    ):
        if not isinstance(value, list):
            raise ValueError(f"{field} must be an array")

    if any(
        not isinstance(value, str)
        for value in (source_ids + evidence_ids + context_ids + related_ids)
    ):
        raise ValueError("source, evidence, and related asset IDs must be strings")
    # Restore through the canonical evidence-ID channel so direct callers and
    # legacy messages cannot persist eN aliases.
    context_ids = agent.wire_ids({"evidence_ids": context_ids}, restore=True)["evidence_ids"]
    normalized["related_asset_ids"] = [
        related_id for related_id in dict.fromkeys(related_ids) if related_id != asset_id
    ]
    if set(normalized["related_asset_ids"]) - known_assets:
        raise ValueError("related_asset_ids must name other assets in this article")

    if not evidence_ids:
        raise ValueError("evidence_ids must include an actual source read")
    if set(evidence_ids) - agent.state["observed"].keys():
        raise ValueError("evidence_ids must reference source reads saved in this run")
    if set(context_ids) - agent.state["observed"].keys():
        raise ValueError(
            "context_source_evidence_ids must reference source reads saved in this run"
        )
    from .reading_batches import is_original_source_read

    if any(
        not is_original_source_read(agent.state["observed"].get(evidence_id))
        for evidence_id in context_ids
    ):
        raise ValueError(
            "context_source_evidence_ids must reference observed original-source reads"
        )
    roots = set(agent.source_roots(evidence_ids))
    if context_ids:
        roots.update(agent.source_roots(context_ids))
    if source_ids:
        roots.update(agent.source_roots(source_ids))
    root_assets = {agent.catalog[root]["asset_id"] for root in roots}
    if asset_id not in {
        agent.catalog[root]["asset_id"] for root in agent.source_roots(evidence_ids)
    }:
        raise ValueError("cite at least one actual read from this material's own asset")
    allowed_evidence_assets = {asset_id, *normalized["related_asset_ids"]}
    evidence_assets = {
        agent.catalog[root]["asset_id"]
        for root in agent.source_roots([*evidence_ids, *context_ids])
    }
    if evidence_assets - allowed_evidence_assets:
        raise ValueError("cross-material evidence must be named in related_asset_ids")
    if root_assets - allowed_evidence_assets:
        raise ValueError("source_unit_ids outside this material must be named in related_asset_ids")
    normalized["source_unit_ids"] = sorted(roots)
    normalized["evidence_ids"] = list(dict.fromkeys(evidence_ids))
    normalized["context_source_evidence_ids"] = list(dict.fromkeys(context_ids))
    normalized["open_questions"] = [
        _required_text(question, "open_questions item") for question in questions
    ]
    return normalized


def document_context(documents, asset_ids, *, limit=6, full=False):
    """Select short notes for active materials and their directly linked sources."""
    if not isinstance(documents, dict) or not documents:
        return {
            "items": [],
            "total_selected_documents": 0,
            "documents_truncated": False,
            "instruction": "No material reading documents saved yet.",
        }
    active = list(dict.fromkeys(asset_ids))
    active_set = set(active)
    reverse_links = [
        asset_id
        for asset_id, item in documents.items()
        if active_set.intersection(item.get("related_asset_ids") or [])
    ]
    linked = [
        related
        for asset_id in active
        for related in (documents.get(asset_id, {}).get("related_asset_ids") or [])
    ]
    ordered = list(dict.fromkeys([*active, *linked, *reverse_links]))
    items = []
    for asset_id in ordered:
        item = documents.get(asset_id)
        if not item:
            continue
        view = {"asset_id": asset_id}
        truncated_fields = []
        for field in TEXT_FIELDS:
            value = item[field]
            maximum = CONTEXT_LIMITS[field]
            view[field] = value if full else value[:maximum]
            if not full and len(value) > maximum:
                truncated_fields.append(field)
        for field in (
            "source_unit_ids",
            "evidence_ids",
            "context_source_evidence_ids",
            "related_asset_ids",
        ):
            value = list(item.get(field) or [])
            view[field] = value if full else value[:8]
            if not full and len(value) > 8:
                truncated_fields.append(field)
        questions = list(item.get("open_questions") or [])
        view["open_questions"] = (
            questions if full else [str(question)[:180] for question in questions[:3]]
        )
        if not full and len(questions) > 3:
            truncated_fields.append("open_questions")
        if not full and any(len(str(question)) > 180 for question in questions[:3]):
            truncated_fields.append("open_questions")
        if truncated_fields:
            view["truncated_fields"] = list(dict.fromkeys(truncated_fields))
            view["full_note_available_via"] = "read_memory(reading_document_asset_ids=[asset_id])"
        view["revision"] = item.get("revision", 1)
        items.append(view)
        if len(items) >= limit:
            break
    return {
        "items": items,
        "total_selected_documents": len(ordered),
        "documents_truncated": len(items) < len(ordered),
        "instruction": (
            "These are saved working notes for active or linked materials. Use them "
            "to orient cross-material reading, then inspect the cited original evidence "
            "IDs or source ranges before making a scientific claim. Notes are not source "
            "evidence. A listed truncated field can be loaded in full with "
            "read_memory(reading_document_asset_ids=[asset_id])."
        ),
    }


def _locator_label(unit):
    locator = unit.get("locator") or {}
    values = [
        f"{key}={locator[key]}"
        for key in LOCATOR_KEYS
        if key in locator and locator[key] not in (None, "", [], {})
    ]
    return ", ".join(values) if values else unit.get("unit_type", "source unit")


def render_reading_document(documents, *, assets, catalog, observed):
    """Render current structured notes as a human-readable Markdown artifact."""
    lines = [
        "# Curator Reading Notes",
        "",
        "> Structured working notes summarizing source materials and cross-file relationships; verify primary claims against the source coordinates below.",
        "",
    ]
    if not documents:
        lines.extend(["No material reading notes recorded yet.", ""])
        return "\n".join(lines)

    assets_by_id = {item.get("asset_id"): item for item in assets if item.get("asset_id")}
    for asset_id, item in documents.items():
        asset = assets_by_id.get(asset_id, {})
        label = (
            asset.get("filename")
            or asset.get("title")
            or asset.get("name")
            or asset.get("member_path")
            or (Path(str(asset.get("source_path"))).name if asset.get("source_path") else asset_id)
        )
        lines.extend(
            [
                f"## {label}",
                "",
                f"- Material type: {item['material_type']}",
                f"- Description: {item['description']}",
                f"- Main contents: {item['main_contents']}",
                f"- Usage notes: {item['how_to_use']}",
            ]
        )
        related = item.get("related_asset_ids") or []
        if related:
            lines.append("- Related materials: " + ", ".join(related))
        questions = item.get("open_questions") or []
        if questions:
            lines.append("- Open questions: " + "; ".join(questions))
        citations = []
        for uid in item.get("evidence_ids") or []:
            unit = observed.get(uid) or catalog.get(uid)
            if unit:
                citations.append(f"{uid} ({_locator_label(unit)})")
        if citations:
            lines.append("- Source citations: " + "; ".join(citations))
        context_citations = []
        for uid in item.get("context_source_evidence_ids") or []:
            unit = observed.get(uid) or catalog.get(uid)
            if unit:
                context_citations.append(f"{uid} ({_locator_label(unit)})")
        if context_citations:
            lines.append("- Retained context excerpts: " + "; ".join(context_citations))
        roots = item.get("source_unit_ids") or []
        if roots:
            lines.append("- Source groups: " + ", ".join(roots))
        lines.append(f"- Revision: {item.get('revision', 1)}")
        lines.append("")
    return "\n".join(lines)


def write_reading_document(path, documents, *, assets, catalog, observed):
    """Atomically keep the human-readable artifact aligned with the saved state."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".tmp")
    temporary.write_text(
        render_reading_document(documents, assets=assets, catalog=catalog, observed=observed),
        encoding="utf-8",
    )
    temporary.replace(target)
    return target
