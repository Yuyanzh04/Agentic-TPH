"""Typed recovery guidance for Curator source-reading failures."""

ERROR_RECOVERY_INDEX = {
    "NumericUnitMismatch": {
        "applies_when": "Table frequencies, totals, headers or denominators appear inconsistent.",
        "execution_effect": "First distinguish percentage, count and denominator. If the discrepancy cannot change any requested extracted field, omit it and continue extraction. Otherwise compare original structure or another source, then hand off a preferred interpretation with evidence; do not repeatedly recalculate an irrelevant total.",
        "recovery_routes": ["structured_source", "same_article_source", "scientific_handoff"],
    },
    "RepeatedReadNoNewInformation": {
        "applies_when": "A requested source range or the same reader/question has already produced a saved receipt and this call adds no new evidence.",
        "execution_effect": "Continue from saved evidence; this condition is not a source failure and does not close unread scope.",
        "recovery_routes": [
            "saved_evidence",
            "structured_source",
            "visual_source",
            "same_article_source",
            "scientific_handoff",
        ],
    },
    "ToolInputError": {
        "applies_when": "The host rejected an argument or declaration before completing the requested operation.",
        "execution_effect": "No scientific conclusion or coverage receipt was produced. Correct the named input using the returned schema feedback.",
        "recovery_routes": ["correct_arguments", "same_article_source"],
    },
    "UnknownTranscriptionReference": {
        "applies_when": (
            "literal_refs.transcription_id does not identify a saved transcription; "
            "the supplied ID may instead be a source-evidence ID."
        ),
        "execution_effect": (
            "The record batch is rejected before any records are written. For "
            "native text/table text, remove the invalid literal_refs binding and "
            "keep only existing field_evidence_ids that resolve to observed "
            "source evidence supporting that same field. Never copy an ID "
            "classified not_a_saved_transcription into field_evidence_ids. A "
            "saved source-evidence ID may be cited only if it is present in "
            "observed and supports the field. If no valid evidence remains, leave "
            "the field unresolved; do not invent evidence. For visual/OCR "
            "literals, call transcribe_region and use only its returned saved "
            "transcription_id and item_label. Do not fabricate a transcription "
            "or change the scientific field value."
        ),
        "recovery_routes": [
            "correct_arguments",
            "retain_verified_source_evidence_for_native_text",
            "transcribe_region_for_visual_literal",
        ],
    },
    "ValueError": {
        "applies_when": "A host-side source, scope, or data-contract validation rejected the operation.",
        "execution_effect": "No scientific conclusion or coverage receipt was produced. Inspect the actual source and returned constraint before retrying.",
        "recovery_routes": ["saved_evidence", "structured_source", "same_article_source"],
    },
    "FileNotFoundError": {
        "applies_when": "A registered source file or required source member is unavailable at its recorded location.",
        "execution_effect": "Keep the affected source scope unfinished; a missing file does not establish irrelevance or absence.",
        "recovery_routes": ["same_article_source", "acquisition"],
    },
    "PermissionError": {
        "applies_when": "The process cannot read a registered source or required source member.",
        "execution_effect": "Keep the affected source scope unfinished; do not treat access denial as scientific evidence.",
        "recovery_routes": ["same_article_source", "acquisition"],
    },
    "TimeoutError": {
        "applies_when": "A source read, parser, or provider operation exceeded its bounded wait.",
        "execution_effect": "Keep the affected source scope unfinished. Retry only with a narrower supported operation or a different source.",
        "recovery_routes": ["smaller_source_operation", "same_article_source"],
    },
    "UnidentifiedImageError": {
        "applies_when": "The registered content is not a raster image that the image reader can open.",
        "execution_effect": "Do not recommend raster rendering for HTML/XML or another unsupported source format; keep unread scope open.",
        "recovery_routes": ["html_dom", "pdf_visual", "same_article_source"],
    },
    "ChatJsonNetworkError": {
        "applies_when": "The configured model endpoint could not complete a network request.",
        "execution_effect": "This is an execution failure, not a scientific handoff. Preserve current evidence and keep unfinished work partial.",
        "recovery_routes": ["bounded_retry", "same_article_source"],
    },
    "ChatJsonHTTPError": {
        "applies_when": "The configured model endpoint returned an HTTP error.",
        "execution_effect": "This is an execution failure, not a scientific handoff. Preserve current evidence and keep unfinished work partial.",
        "recovery_routes": ["bounded_retry", "same_article_source"],
    },
    "ChatJsonResponseError": {
        "applies_when": "The configured model endpoint returned an unusable response or invalid structured output.",
        "execution_effect": "This is an execution failure unless the source-backed scientific task was separately completed. Preserve the provider error.",
        "recovery_routes": ["smaller_output", "saved_evidence", "same_article_source"],
    },
    "ScientificConflict": {
        "applies_when": "Two observed source claims could change record identity, pairing, experimental interpretation, or a collected measurement.",
        "execution_effect": "Preserve source values; save a best-supported candidate explanation with its evidence and a scoped human task. Scientific review status can remain pending after automatic extraction completes.",
        "recovery_routes": ["saved_evidence", "same_article_source", "scientific_handoff"],
    },
    "unknown": {
        "applies_when": "The exact error type is not indexed.",
        "execution_effect": "Treat it as an execution limitation until a source read succeeds; do not infer science from the failure.",
        "recovery_routes": ["saved_evidence", "same_article_source"],
    },
}


def lookup_error_type(error_type):
    """Return guidance for an exact exception/type name."""
    name = str(error_type or "").rsplit(".", 1)[-1]
    value = ERROR_RECOVERY_INDEX.get(name, ERROR_RECOVERY_INDEX["unknown"])
    return {"error_type": name or "unknown", **value}
