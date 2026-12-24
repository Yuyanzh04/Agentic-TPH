"""Actionable input errors without supplying scientific interpretations."""

from __future__ import annotations


class ToolInputError(ValueError):
    """Carry a field-level repair contract into the agent's tool response."""

    def __init__(self, field, current, expected, *, record_id=None, example=None, reusable=None):
        self.feedback = {
            "field": field,
            "current_value": current,
            "expected": expected,
            "record_id": record_id,
            "reusable": reusable
            or "Saved records and source receipts remain available; resubmit only the affected declaration.",
        }
        if example is not None:
            self.feedback["example"] = example
        super().__init__(f"{record_id + ': ' if record_id else ''}{field}: {expected}")


class UnknownTranscriptionReference(ToolInputError):
    def __init__(self, occurrences):
        occurrences = [dict(item) for item in occurrences]
        first = occurrences[0] if occurrences else {}
        current = (
            first.get("current_value")
            if len(occurrences) == 1
            else [item.get("current_value") for item in occurrences]
        )
        source_reference_present = any(
            item.get("reference_kind") == "saved_source_evidence_not_transcription"
            for item in occurrences
        )
        source_reference_note = (
            "The supplied ID is a saved source-evidence ID, not a transcription ID. "
            if source_reference_present
            else ""
        )
        expected = (
            "literal_refs.transcription_id must identify a saved transcription. "
            + source_reference_note
            + "literal_refs is optional: remove the invalid binding and preserve the field value. "
            "Use existing observed source evidence in evidence_ids or field_evidence_ids when it "
            "supports this field; preserve only existing valid evidence IDs. A visual read can be cited directly and does not need a "
            "transcription_id. Never copy an ID classified as not_a_saved_transcription into "
            "field_evidence_ids. Use transcribe_region only when a specific source glyph remains "
            "unclear and a separate literal transcription is useful; do not reread clear image text "
            "just to create a transcription ID. Do not invent source evidence or a transcription."
        )
        super().__init__(
            "literal_refs.transcription_id",
            current,
            expected,
            record_id=first.get("record_id"),
            example={
                "fields": {"<same raw field>": "<keep the source-supported value>"},
                "field_evidence_ids": {
                    "<same field>": ["<existing observed source ID, if verified>"]
                },
                "literal_refs": {},
            },
            reusable=(
                "The batch records and original source receipts are unchanged; "
                "repair only the listed literal reference declarations."
            ),
        )
        self.feedback.update(
            error_type="UnknownTranscriptionReference",
            invalid_references=occurrences,
            repair_route=(
                "optional_literal_binding: remove the invalid literal_refs entry and preserve "
                "the source-supported field value. Cite actual text/image observations through "
                "evidence_ids or field_evidence_ids; image evidence does not require OCR or a "
                "transcription ID. Never copy an ID classified not_a_saved_transcription into "
                "field_evidence_ids. visual_literal: use transcribe_region only for a concrete "
                "unreadable glyph when a separate literal transcription is useful."
            ),
            available_transcription_count=first.get("available_transcription_count", 0),
        )


def _example(schema):
    """Show JSON shape only; placeholders never assert scientific content."""
    if schema.get("enum"):
        return schema["enum"][0]
    kind = schema.get("type")
    if kind == "array":
        return [_example(schema.get("items", {}))]
    if kind == "object":
        return {
            key: _example(schema.get("properties", {}).get(key, {}))
            for key in schema.get("required", [])
        }
    return {"integer": 1, "number": 1, "boolean": False}.get(kind, "<supply the requested value>")


def require_arguments(name, args, definitions):
    """Report all missing top-level parameters using the exposed tool schema."""
    definition = next((d["function"] for d in definitions if d["function"]["name"] == name), None)
    if definition is None:
        return
    schema = definition.get("parameters", {})
    missing = [key for key in schema.get("required", []) if key not in args]
    if missing:
        error = ToolInputError(
            ", ".join(missing),
            None,
            "Supply the missing required parameters.",
            example={key: _example(schema.get("properties", {}).get(key, {})) for key in missing},
        )
        error.feedback["required_fields"] = schema.get("required", [])
        error.feedback["field_schemas"] = {
            key: schema.get("properties", {}).get(key, {}) for key in missing
        }
        error.feedback["missing_fields"] = missing
        raise error
