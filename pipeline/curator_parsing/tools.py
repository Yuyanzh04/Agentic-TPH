"""Public tool schemas for direct source reading.

Schemas describe executable host operations. Optional post-delivery re-extraction
is intentionally absent: it cannot feed verdicts into the reading agent.
"""

from __future__ import annotations

import copy
from collections.abc import Mapping
from typing import Any


def _tool(name, description, properties, required=()):
    """Construct one strict native-function schema."""
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": list(required),
                "additionalProperties": False,
            },
        },
    }


HUMAN_REVIEW_IMPACTS = ("none", "identity", "pairing", "experimental_interpretation", "measurement")


# Shared by direct extraction and batch annotation of script-copied rows.
RECORD_CONTRACT_PROPERTIES = {
    "semantic_evidence_mode": {
        "type": "string",
        "enum": ["append", "replace"],
        "description": "Default append preserves earlier observation evidence when adding context. Use replace only to intentionally revise the complete evidence list.",
    },
    "field_mapping": {
        "type": "object",
        "description": "Record-local raw field -> {canonical, evidence_ids, reason}. Declare source-specific names without modifying shared defaults; this does not rewrite raw fields or infer scientific meaning.",
        "additionalProperties": {
            "type": "object",
            "properties": {
                "canonical": {"type": "string"},
                "evidence_ids": {"type": "array", "items": {"type": "string"}},
                "reason": {"type": "string"},
            },
            "required": ["canonical", "evidence_ids", "reason"],
        },
    },
    "semantic_evidence": {
        "type": "array",
        "description": "Optional shared interpretation of a record group/table. Give a source-based reason; supply known nature/association/label and, for positive delivery, evidence_kind=record_positive, source_row_positive, or table_positive with matching label_attribution. Missing classifications remain unknown. Omitted source IDs and locators inherit the record's actual read receipts.",
        "items": {
            "type": "object",
            "properties": {
                "evidence_role": {
                    "type": "string",
                    "enum": ["observation", "context"],
                    "description": "observation classifies the target relationship; context describes ancillary measurements and must not determine its label.",
                },
                "evidence_nature": {
                    "type": ["string", "null"],
                    "enum": ["experimental", "prediction", "design", None],
                },
                "association_status": {
                    "type": "string",
                    "enum": [
                        "positive",
                        "strict_negative",
                        "measured_unlabeled",
                        "no_association",
                        "association_unknown",
                    ],
                },
                "label": {"type": ["integer", "null"], "enum": [0, 1, None]},
                "source_unit_ids": {"type": "array", "items": {"type": "string"}},
                "source_locators": {"type": "array", "items": {"type": "object"}},
                "evidence_scope": {
                    "type": "object",
                    "description": "Generic source scope for the declared evidence. Preserve the selector used by the source (for example a table, figure, document section, image region, or assay split). For table_positive, retain the cited table/read unit and declared row/block range when available. The host can append a physical row locator only from a unique exact CDR3 token in the same saved table receipt; it does not invent missing semantic scope.",
                    "properties": {
                        "kind": {
                            "type": "string",
                            "description": "Generic scope kind; keep source-specific selectors and values. Table examples include table and table_rows.",
                        },
                        "object_id": {
                            "type": "string",
                            "description": "Source object identity from the registered read receipt.",
                        },
                        "sheet": {
                            "type": "string",
                            "description": "Spreadsheet or CSV sheet identity from the registered read receipt.",
                        },
                        "unit_id": {
                            "type": "string",
                            "description": "Exact observed source unit whose text and row blocks support this scope.",
                        },
                        "row_range": {
                            "type": "array",
                            "items": {"type": "integer"},
                            "minItems": 2,
                            "maxItems": 2,
                            "description": "Inclusive physical tbody row bounds, one-based.",
                        },
                        "block_indices": {
                            "type": "array",
                            "items": {"type": "integer"},
                            "description": "Exact saved source block indices covered by the declaration.",
                        },
                        "table_rows": {
                            "type": "string",
                            "description": "Legacy human-readable row range; retain when already present.",
                        },
                        "table_id": {
                            "type": "string",
                            "description": "Stable table identity derived from the registered asset and table XPath.",
                        },
                        "table_xpath": {"type": "string"},
                        "resolved_row": {
                            "type": "object",
                            "description": "Host-added mechanical row locator; not an agent-authored scientific label.",
                        },
                    },
                },
                "evidence_kind": {
                    "type": "string",
                    "description": "Use record_positive, source_row_positive, or table_positive only when the cited source scope supports that exact claim; otherwise leave it absent.",
                },
                "label_attribution": {
                    "type": "string",
                    "description": "For strict positives use per_record/record, source_row, or table_row according to evidence_kind; group_only is not a Trainer record label.",
                },
                "record_kind": {
                    "type": "string",
                    "description": "Optional source-grounded kind such as experimental_observation or auxiliary_observation.",
                },
                "label_basis": {"type": "string"},
                "quote": {"type": "string"},
                "reason": {"type": "string"},
            },
            "required": ["reason"],
        },
    },
}


NORMALIZATION_APPLICABILITY_SCHEMA = {
    "type": "object",
    "properties": {
        "record_ids": {"type": "array", "items": {"type": "string"}},
        "field_paths": {"type": "array", "items": {"type": "string"}},
        "record_match": {
            "type": "object",
            "description": "Exact saved field values required for this definition to apply.",
            "additionalProperties": {"type": ["string", "number", "boolean", "null"]},
        },
    },
    "additionalProperties": False,
}


NORMALIZATION_DEFINITION_SCHEMA = {
    "type": "object",
    "properties": {
        "kind": {
            "type": "string",
            "enum": [
                "peptide_alias",
                "mhc_name_to_sequence",
                "cdr3_source_endpoints",
            ],
        },
        "field_type": {
            "type": "string",
            "enum": ["peptide", "mhc", "allele", "cdr3", "cdr3_alpha", "cdr3_beta"],
        },
        "source_value": {
            "type": "string",
            "description": "Exact saved source literal, such as a peptide/MHC name or source CDR3 notation.",
        },
        "standardized_sequence": {
            "type": "string",
            "description": "Uppercase amino-acid sequence explicitly supported by the cited source.",
        },
        "source_evidence_ids": {
            "type": "array",
            "items": {"type": "string"},
            "description": "Observed evidence containing the definition, source value, and sequence or boundary evidence.",
        },
        "source_quote": {
            "type": "string",
            "description": "Exact excerpt present in source_evidence_ids; a confirmed flag is not evidence.",
        },
        "applies_to": NORMALIZATION_APPLICABILITY_SCHEMA,
        "mhc_sequence_source": {
            "type": "object",
            "properties": {
                "kind": {
                    "type": "string",
                    "enum": ["explicit_paper_sequence", "versioned_chain_reference"],
                },
                "sequence_kind": {
                    "type": "string",
                    "enum": ["full_chain", "paper_reported_chain"],
                    "description": "Pseudosequences are not accepted.",
                },
                "reference_name": {"type": "string"},
                "accession": {"type": "string"},
                "version": {"type": "string"},
                "chain": {"type": "string"},
                "reference_resolution_id": {"type": "string"},
                "allele": {"type": "string"},
                "resolution_method": {"type": "string"},
                "reference_file": {"type": "string"},
                "reference_records": {
                    "type": "array",
                    "items": {"type": "string"},
                },
            },
            "required": ["kind", "sequence_kind", "chain"],
            "additionalProperties": False,
        },
        "cdr3_boundary_source": {
            "type": "object",
            "properties": {
                "mode": {
                    "type": "string",
                    "enum": ["explicit_source_boundaries", "mapped_variable_domain"],
                },
                "chain": {
                    "type": "string",
                    "enum": ["alpha", "beta", "gamma", "delta"],
                },
                "variant_id": {"type": "string"},
                "source_convention": {"type": "string"},
                "target_convention": {
                    "type": "string",
                    "enum": ["anchor_inclusive_junction"],
                },
                "source_has_n_terminal_anchor": {"type": "boolean"},
                "source_has_c_terminal_anchor": {"type": "boolean"},
                "n_terminal_anchor": {"type": "string", "enum": ["C"]},
                "c_terminal_anchor": {"type": "string", "enum": ["F", "W"]},
                "n_terminal_boundary_quote": {"type": "string"},
                "c_terminal_boundary_quote": {"type": "string"},
                "full_variable_domain_sequence": {"type": "string"},
                "n_terminal_flank_sequence": {"type": "string"},
                "c_terminal_flank_sequence": {"type": "string"},
                "boundary_start": {
                    "type": "integer",
                    "description": "Zero-based inclusive start in full_variable_domain_sequence.",
                },
                "boundary_end": {
                    "type": "integer",
                    "description": "Zero-based exclusive end in full_variable_domain_sequence.",
                },
            },
            "required": [
                "mode",
                "chain",
                "variant_id",
                "source_convention",
                "target_convention",
                "source_has_n_terminal_anchor",
                "source_has_c_terminal_anchor",
                "n_terminal_anchor",
                "c_terminal_anchor",
                "n_terminal_boundary_quote",
                "c_terminal_boundary_quote",
            ],
            "additionalProperties": False,
        },
    },
    "required": [
        "kind",
        "field_type",
        "source_value",
        "standardized_sequence",
        "source_evidence_ids",
        "source_quote",
    ],
    "additionalProperties": False,
}


NORMALIZATION_ITEM_SCHEMA = {
    "type": "object",
    "properties": {
        "record_id": {"type": "string"},
        "field_path": {"type": "string"},
        "raw_text": {"type": "string"},
        "field_type": {"type": "string"},
        "definition_id": {
            "type": "string",
            "description": "Registered article definition. Omit for formatting-only rules.",
        },
        "rules": {
            "type": "array",
            "items": {
                "type": "string",
                "enum": [
                    "micro_unit_prefix",
                    "unicode_nfc",
                    "layout_whitespace",
                    "superscript_subscript",
                    "range_separator",
                    "style_spans",
                    "bracket_variants",
                ],
            },
        },
        "styled_spans": {"type": "array", "items": {"type": "object"}},
        "annotations": {"type": "array", "items": {"type": "object"}},
        "source_evidence_ids": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["field_type"],
    "additionalProperties": False,
}


_TOOL_DEFINITIONS = [
    _tool(
        "set_record_contract",
        "Optionally attach an explicit source-specific field mapping or semantic declaration to saved records when the task requires it. Existing fields, evidence links, automatic source locations, and saved labels remain usable without this call; this tool is not a routine row-by-row validation step. The host never assigns labels.",
        {
            "record_ids": {"type": "array", "items": {"type": "string"}},
            "source_unit_ids": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Alternative to record_ids: apply shared evidence to all saved records citing these table/source units.",
            },
            **RECORD_CONTRACT_PROPERTIES,
        },
        [],
    ),
    _tool(
        "unzip_source",
        "Open the selected archive and register actual child sources. Use a child’s format-specific reader when useful. On an observed failure, assess that archive as skipped; opening is not child reading.",
        {"unit_id": {"type": "string"}},
        ["unit_id"],
    ),
    _tool(
        "select_images",
        "Choose which already rendered images the planner sees. Reuse saved images; do not render the same request again. Empty unit_ids clears attached images.",
        {"unit_ids": {"type": "array", "items": {"type": "string"}}},
        ["unit_ids"],
    ),
    _tool(
        "update_notebook",
        "Save a reading plan, working notes, and/or concise per-material reading documents. Each material upsert replaces only that asset's note; cite actual read evidence. Use context_source_evidence_ids for exact already-read original-source IDs needed by current or later batch extraction. The reading-document stage requires an explicit array; current-batch IDs may be retained for later, and the host removes overlap with the current reads before extraction. Notes guide cross-material reading but are never source evidence or a completion requirement.",
        {
            "materials": {
                "type": "array",
                "description": "Batch one concise entry per read material/asset group, not per page or row. Updating one asset preserves all other entries.",
                "items": {
                    "type": "object",
                    "properties": {
                        "asset_id": {"type": "string"},
                        "material_type": {
                            "type": "string",
                            "description": "What kind of material this is.",
                        },
                        "description": {
                            "type": "string",
                            "description": "What this material is and its role.",
                        },
                        "main_contents": {
                            "type": "string",
                            "description": "What it says or contains, in brief.",
                        },
                        "how_to_use": {
                            "type": "string",
                            "description": "How it relates to extraction or interpretation, including needed headers, captions, notes, or other materials.",
                        },
                        "source_unit_ids": {"type": "array", "items": {"type": "string"}},
                        "evidence_ids": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Observed source-read IDs supporting this note.",
                        },
                        "context_source_evidence_ids": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Exact observed original-source IDs needed for current or later batch extraction. Reading-document calls must choose an array, including []; current-batch IDs may be retained for later batches. Do not list every prior read.",
                        },
                        "related_asset_ids": {"type": "array", "items": {"type": "string"}},
                        "open_questions": {"type": "array", "items": {"type": "string"}},
                    },
                    "required": [
                        "asset_id",
                        "material_type",
                        "description",
                        "main_contents",
                        "how_to_use",
                        "evidence_ids",
                    ],
                },
            },
            "plan": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "step": {"type": "string"},
                        "status": {
                            "type": "string",
                            "enum": ["pending", "in_progress", "done", "human_review"],
                        },
                        "unit_ids": {"type": "array", "items": {"type": "string"}},
                    },
                    "required": ["step", "status"],
                },
            },
            "notes": {"type": "string"},
        },
        [],
    ),
    _tool(
        "read_history",
        "Retrieve actual conversation/tool history by message offset, or one exact substring query (not a bag of keywords). Search excludes previous history-lookup requests/results to avoid self-matches; offset access still includes all messages. Use when earlier details are absent from working context. Returns the requested max_chars page (bounded only by the run's context budget), with explicit next_start/next_content_offset; resume both to read an oversized message completely. The returned page is shown exactly as requested, not summarized or silently clipped a second time.",
        {
            "start": {"type": "integer", "description": "First saved message index to inspect."},
            "limit": {
                "type": "integer",
                "description": "Maximum number of saved messages to inspect.",
            },
            "query": {
                "type": "string",
                "description": "Optional exact substring to search in saved messages.",
            },
            "content_offset": {
                "type": "integer",
                "description": "Character offset within the first returned message.",
            },
            "max_chars": {
                "type": "integer",
                "description": "Requested characters to return. The effective maximum is the run's context budget; use returned next_start/next_content_offset to continue.",
            },
        },
        [],
    ),
    _tool(
        "focus_sources",
        "Set the active context to complete selected source units and their already saved observations. Other originals remain saved and listed in the catalog; select them later to continue. Include necessary caption/method context. Empty unit_ids clears explicit focus; completed sources stay saved and retrievable by ID.",
        {"unit_ids": {"type": "array", "items": {"type": "string"}}},
        ["unit_ids"],
    ),
    _tool(
        "lookup_error_guidance",
        "Look up recovery guidance for a failed tool. When available, include its original arguments so the host can give a direct file-path and run_shell/Python repair route. Guidance does not request manual source registration, repeat unchanged checks, or change coverage.",
        {
            "error_type": {"type": "string"},
            "failed_tool": {"type": "string"},
            "unit_ids": {"type": "array", "items": {"type": "string"}},
            "record_ids": {"type": "array", "items": {"type": "string"}},
            "field_paths": {"type": "object"},
            "failed_args": {"type": "object"},
        },
        ["error_type"],
    ),
    _tool(
        "read_memory",
        "Read saved source receipts, scopes, conclusions, and remaining ranges. This does not read a source. To read saved working notes, set reading_document_asset_ids and page with reading_document_offset/reading_document_limit. The tool returns the exact saved note characters with asset, revision, field, and field-relative boundaries; continue at next_offset. Notes are not original source evidence.",
        {
            "unit_ids": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Optional source-unit IDs for exact saved source receipts. If omitted, the tool normally returns a source directory; when selected note assets are requested, no unrelated global directory is appended.",
            },
            "reading_document_asset_ids": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Optional: select up to two saved material notes. Only explicitly selected notes are returned.",
            },
            "reading_document_offset": {
                "type": "integer",
                "description": "Character offset in the concatenated selected note fields. Resume with the previous response's next_offset.",
            },
            "reading_document_limit": {
                "type": "integer",
                "description": "Requested number of exact saved-note characters, default 16000. The effective page is bounded by the run's context budget.",
            },
            "offset": {
                "type": "integer",
                "description": "Source-memory directory/receipt page offset.",
            },
            "limit": {
                "type": "integer",
                "description": "Maximum number of source-memory IDs in this page.",
            },
        },
        [],
    ),
    _tool(
        "inspect_state",
        "Inspect saved evidence IDs and current records. record_ids selects complete saved fields and source provenance; no source reading or model review. Without record_ids, the requested directory page (up to 16 rows) is returned visibly with identity-field summaries and explicit next offsets.",
        {
            "record_ids": {"type": "array", "items": {"type": "string"}},
            "offset": {
                "type": "integer",
                "description": "Directory page offset when record_ids is omitted.",
            },
            "limit": {
                "type": "integer",
                "description": "Requested directory page size, bounded to 16 rows; the response returns the actual rows and next_record_offset.",
            },
        },
        [],
    ),
    _tool(
        "collect_image",
        "Delegate one concrete image question and save its records. Use an observed image or an original source with a bounded question; no second verification runs.",
        {
            "unit_id": {"type": "string"},
            "question": {"type": "string"},
            "bbox": {"type": "array", "items": {"type": "number"}},
            "dpi": {"type": "number"},
            "record_ids": {"type": "array", "items": {"type": "string"}},
            "reader_role": {
                "type": "string",
                "enum": ["planner", "visual_reader"],
                "description": "Optional configured image-capable reader; default visual_reader. Select an alternative for a concrete unresolved source question. Model capabilities are listed in context.",
            },
            "reread_reason": {
                "type": "string",
                "description": "Optional concrete new scientific question or unresolved glyph/region reason. Without it, a saved collect output for the same observed pixels and reader is reused without a model call.",
            },
            "relative_bbox": {
                "type": "array",
                "items": {"type": "number"},
                "description": "Normalized [left,top,right,bottom] in the supplied observed image, as requested by its visual reader. Values 0..1. Requires an observed image unit_id; do not combine with bbox.",
            },
        },
        ["unit_id", "question"],
    ),
    _tool(
        "read_image",
        "Read a PNG or other supported raster file already created inside this article run's workspace. Pass its workspace_path and the exact original source_path shown by inspect_environment; page is an optional one-based PDF page locator. The host validates both paths, links the image to the original source, and creates its internal evidence ID automatically. No page registration, request ID, or observed unit ID is needed. Original mounted sources remain read-only.",
        {
            "workspace_path": {
                "type": "string",
                "description": "Image file path relative to the article workspace, or an absolute path inside this run's output root.",
            },
            "source_path": {
                "type": "string",
                "description": "Exact original source path returned by inspect_environment; used to attach source provenance automatically.",
            },
            "member_path": {
                "type": "string",
                "description": "Optional exact archive member path when the supplied source_path is an archive.",
            },
            "page": {
                "type": "integer",
                "description": "Optional one-based physical page in the original PDF rendered into this image.",
            },
            "unit_id": {
                "type": "string",
                "description": "Legacy saved-image lookup for historical sessions. New workspace images should use workspace_path and source_path.",
            },
            "question": {"type": "string"},
            "reader_role": {
                "type": "string",
                "enum": ["planner", "visual_reader"],
                "description": "Optional configured image-capable reader; default visual_reader. Select an alternative for a concrete unresolved source question. Model capabilities are listed in context.",
            },
            "reread_reason": {
                "type": "string",
                "description": "Optional concrete new scientific question or unresolved glyph/region reason. Without it, a prior read of the same observed pixels by the same reader is reused without a model call.",
            },
        },
        ["workspace_path", "source_path", "question"],
    ),
    _tool(
        "read_text",
        "Read native text directly from a source asset or a saved legacy unit. For PDFs, use asset_id with optional page_start/page_end or char_start/char_end; the harness extracts/searches cached fulltext and returns an evidence ID with original page and character spans. You do not need page/unit IDs. For historical sessions, unit_id/unit_ids remain supported. Use max_chars to keep a relevant range focused; if paginated, continue at next_char_start only when remaining text can change a task-relevant fact.",
        {
            "unit_id": {"type": "string"},
            "unit_ids": {"type": "array", "items": {"type": "string"}},
            "asset_id": {"type": "string"},
            "page_start": {"type": "integer"},
            "page_end": {"type": "integer"},
            "char_start": {
                "type": "integer",
                "description": "Optional zero-based start character in the asset's extracted fulltext.",
            },
            "char_end": {
                "type": "integer",
                "description": "Optional exclusive end character in the asset's extracted fulltext.",
            },
            "next_char_start": {
                "type": "integer",
                "description": "Resume a bounded file-backed read at this exact fulltext offset.",
            },
            "next_char_end": {
                "type": "integer",
                "description": "Exclusive fulltext end offset to preserve the original page/character range while continuing.",
            },
            "unit_offset": {"type": "integer"},
            "unit_limit": {"type": "integer"},
            "read_mode": {
                "type": "string",
                "enum": ["preview", "full", "selected_range"],
                "description": "Intent only: returned reading_scope states the actual range. Small tables use read_table for full content.",
            },
            "offset": {"type": "integer", "description": "Character offset for a single unit."},
            "text_offset": {
                "type": "integer",
                "description": "Character offset in the first unit of a batch, used with next_text_offset.",
            },
            "max_chars": {
                "type": "integer",
                "description": "Maximum characters from one unit; each page still respects the native reader page limit.",
            },
            "max_total_chars": {
                "type": "integer",
                "description": "Optional total source-character ceiling for a batch. The effective ceiling is also bounded by the request's remaining context budget.",
            },
        },
        [],
    ),
    _tool(
        "search_source_text",
        "Search native source text by literal term. For PDFs, search the cached fulltext of asset_id (or all in-scope PDF assets when omitted) and return exact character offsets plus original page locations; no page-unit IDs are needed. Other formats can be searched by optional unit_ids or across the registered catalog. Search does not create read evidence. Use read_text with the returned asset_id and char_start/char_end when a matching passage is needed. Continue with next_offset only when more hits could change a task-relevant field.",
        {
            "query": {
                "type": "string",
                "description": "One literal source term or phrase to locate, such as a scientific name, peptide label, MHC allele, or assay name; matching is case-insensitive.",
            },
            "unit_ids": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Optional original source unit IDs to search; omit to search all registered text units.",
            },
            "asset_id": {
                "type": "string",
                "description": "Optional source asset to search; PDFs use the file-backed fulltext cache and return page/character locators.",
            },
            "max_results": {
                "type": "integer",
                "description": "Optional upper bound on matching units in this result page; defaults to 2 and is capped at 40. The serialized match preview budget may return fewer units. Continue only when further matches could change a task-relevant field.",
            },
            "offset": {
                "type": "integer",
                "description": "Zero-based matching-unit offset for a later page when additional matches could change a task-relevant field.",
            },
            "context_chars": {
                "type": "integer",
                "description": "Characters of context on each side of the match; defaults to 160 and is capped at 240.",
            },
        },
        ["query"],
    ),
    _tool(
        "render_region",
        "Render original pixels by an observed image unit or directly by PDF asset_id and page. For the latter no pre-registered page unit is needed. The returned observed image unit can be used for read_image or inspect_glyph. Omit bbox for a whole source; PDF bbox uses points from the top-left. An already rendered request is reused.",
        {
            "unit_id": {"type": "string"},
            "asset_id": {
                "type": "string",
                "description": "Use with page to render a PDF directly from its source asset.",
            },
            "page": {
                "type": "integer",
                "description": "One-based physical PDF page; use with asset_id.",
            },
            "bbox": {"type": "array", "items": {"type": "number"}},
            "dpi": {"type": "number"},
            "question": {"type": "string"},
            "relative_bbox": {
                "type": "array",
                "items": {"type": "number"},
                "description": "Normalized [left,top,right,bottom] in the supplied observed image, as requested by its visual reader. Values 0..1. Requires an observed image unit_id; do not combine with bbox.",
            },
        },
        ["question"],
    ),
    _tool(
        "read_rows",
        "Read physical table rows from the selected table unit; source row numbers start at 1.",
        {
            "unit_id": {"type": "string"},
            "read_mode": {
                "type": "string",
                "enum": ["preview", "full", "selected_range"],
                "description": "Intent only: returned reading_scope states the actual range. Small tables use read_table for full content.",
            },
            "include_cell_metadata": {
                "type": "boolean",
                "description": "Include original styles and rich text for these selected rows only.",
            },
            "start": {"type": "integer"},
            "limit": {"type": "integer"},
        },
        ["unit_id"],
    ),
    _tool(
        "record_facts",
        "Save source-grounded records with fields. Supply either records inline or records_path to a JSON file in the article workspace; the host imports the saved array and applies the same source/evidence checks and record-saving logic. Use records_path to avoid copying large generated batches into a tool call. The host attaches the sole active observed source unit when unambiguous; "
        "otherwise provide evidence_ids or field_evidence_ids for source binding. "
        "When observation_id names an existing record, update only the fields supplied in "
        "that item and preserve all other saved fields; field_evidence_ids applies only to "
        "those changed fields. To repair a saved literal field source without changing its value, "
        "resupply that one field value with its corrected field_evidence_ids; whole-record "
        "semantic evidence and findings do not repair a literal field source binding. "
        "Automatic source locations are retained with the saved records; no separate "
        "row-by-row validation or admission review is required to save or deliver them. "
        "Use set_record_contract only when an explicit source-specific mapping or "
        "semantic declaration is needed for the requested output. A findings summary "
        "does not update records, and raw values "
        "must never be inferred.",
        {
            "records": {
                "type": "array",
                "items": {
                    "type": "object",
                    "required": ["fields"],
                    "properties": {
                        **RECORD_CONTRACT_PROPERTIES,
                        "observation_id": {
                            "type": "string",
                            "description": "Optional existing observation_id to revise a saved record. Only the supplied fields are updated; omit other old fields.",
                        },
                        "fields": {
                            "type": "object",
                            "description": "Save any source-grounded observation, including named TCR/clone, epitope, or MHC identities and explicit structural or functional relationships, even when sequences are unavailable. Keep names in identity fields such as tcr_id, epitope_name, and mhc; peptide and CDR3 fields contain literal amino-acid sequences only. Leave unavailable sequences absent or null; never substitute names or infer a pair or positive label. These partial observations remain useful collected evidence; downstream Trainer admission independently requires its contract fields and explicit positive-pair evidence. Preserve complete source CDR3 strings. On an existing observation_id, supply only fields to revise.",
                        },
                        "evidence_ids": {"type": "array", "items": {"type": "string"}},
                        "field_evidence_ids": {
                            "type": "object",
                            "additionalProperties": {
                                "type": "array",
                                "items": {"type": "string"},
                            },
                        },
                        "field_provenance": {"type": "object"},
                        "symbol_sensitive_fields": {
                            "type": "array",
                            "items": {"type": "string"},
                        },
                        "literal_refs": {
                            "type": "object",
                            "description": "Map a field name or JSON Pointer such as /group_rows/0/peptide to {transcription_id,item_label,normalized_value?,interpretation_evidence_ids?,interpretation_note?}. The selected scalar must equal saved raw_text exactly; interpreted value is separate and needs observed context.",
                        },
                    },
                },
            },
            "records_path": {
                "type": "string",
                "description": "Workspace-relative or run-root path to a UTF-8 JSON file containing a records array, or an array directly. The host reads only files inside this article run's output root.",
            },
            "evidence_ids": {"type": "array", "items": {"type": "string"}},
        },
        [],
    ),
    _tool(
        "declare_relation",
        "Save an explicit source-supported relation; requires record_ids,evidence_ids,claim. Does not join records or create pairs.",
        {
            "record_ids": {"type": "array", "items": {"type": "string"}},
            "evidence_ids": {"type": "array", "items": {"type": "string"}},
            "claim": {"type": "string"},
        },
        ["record_ids", "evidence_ids", "claim"],
    ),
    _tool(
        "transcribe_region",
        "Read visible glyphs and styles literally before interpreting a symbol-sensitive region. Reuse an observed crop or choose a new source bbox/dpi. Saves an immutable transcription; does not produce normalized scientific fields. Set engine=local_tesseract only when a bounded local OCR read is useful; it returns raw text, word boxes, and engine confidence as unresolved auxiliary evidence and never falls back to a model or upgrades a label.",
        {
            "unit_id": {"type": "string"},
            "question": {"type": "string"},
            "bbox": {"type": "array", "items": {"type": "number"}},
            "dpi": {"type": "number"},
            "engine": {
                "type": "string",
                "enum": ["visual_reader", "local_tesseract"],
                "description": "Default visual_reader preserves the existing configured image reader. local_tesseract runs the explicitly selected local engine with no API fallback.",
            },
            "ocr_psm": {
                "type": "integer",
                "enum": [3, 6, 11, 12],
                "description": "Tesseract page segmentation mode for engine=local_tesseract; choose one bounded layout mode.",
            },
            "ocr_language": {
                "type": "string",
                "description": "Installed Tesseract language for engine=local_tesseract, default eng.",
            },
            "reader_role": {"type": "string"},
            "relative_bbox": {
                "type": "array",
                "items": {"type": "number"},
                "description": "Normalized [left,top,right,bottom] in the supplied observed image, as requested by its visual reader. Values 0..1. Requires an observed image unit_id; do not combine with bbox.",
            },
        },
        ["unit_id", "question"],
    ),
    _tool(
        "read_transcription",
        "Retrieve one saved literal transcription by its explicit transcription_id. Default returns metadata and item labels only; use view=full for the complete raw-text item or item_labels for a bounded word/item view. The complete OCR unit and raw TSV/token table remain saved at the reported path and are never copied into this response.",
        {
            "transcription_id": {"type": "string"},
            "item_labels": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Optional exact saved item labels such as item-word-24. Only these items are returned, preserving raw_text and source-region coordinates.",
            },
            "view": {
                "type": "string",
                "enum": ["items", "full"],
                "description": "items returns only selected item_labels (or no text when omitted); full returns the complete raw-text item without the word/token table.",
            },
        },
        ["transcription_id"],
    ),
    _tool(
        "inspect_glyph",
        "Inspect a region of an observed image. Use the unit.unit_id returned by render_region, with bbox in ORIGINAL source coordinates. Native spans remain separate; raster enlargement adds no detail.",
        {
            "unit_id": {"type": "string"},
            "bbox": {"type": "array", "items": {"type": "number"}},
            "scale": {"type": "number"},
            "context_pixels": {"type": "number"},
            "relative_bbox": {
                "type": "array",
                "items": {"type": "number"},
                "description": "Normalized [left,top,right,bottom] in the supplied observed image, as requested by its visual reader. Values 0..1. Requires an observed image unit_id; do not combine with bbox.",
            },
        },
        ["unit_id"],
    ),
    _tool(
        "normalization_rules",
        "Inspect deterministic formatting rules, supported source-identity types, and this article's registered definition table; no model call.",
        {},
        [],
    ),
    _tool(
        "resolve_mhc_reference",
        "Resolve one exact MHC allele to a trusted full-chain sequence in the configured local versioned reference. Human and non-human class-I and class-II records require explicit species, class, locus, chain, release, and sequence provenance. Query class-II chains separately; missing, partial, paired, or ambiguous records return unresolved and no partner chain is inferred.",
        {"allele": {"type": "string"}},
        ["allele"],
    ),
    _tool(
        "register_normalization_definitions",
        "Register article-scoped peptide aliases, MHC chain sequences, or source-declared CDR3/junction boundaries from observed evidence. For a versioned MHC reference, first call resolve_mhc_reference and copy its sequence and complete mhc_sequence_source. Exact quotes are required. Conflicting definitions remain ambiguous and never use last-wins resolution.",
        {
            "definitions": {
                "type": "array",
                "items": NORMALIZATION_DEFINITION_SCHEMA,
            }
        },
        ["definitions"],
    ),
    _tool(
        "normalize_values",
        "Create separate normalized_fields receipts without overwriting source literals. Formatting items use explicit rules. Source identity items require record_id, field_path, and a registered definition_id; conflicts stay unresolved.",
        {"items": {"type": "array", "items": NORMALIZATION_ITEM_SCHEMA}},
        ["items"],
    ),
    _tool(
        "compare_values",
        "Batch compare formatting equivalence. Each item has left/right objects containing raw_text, field_type, optional styled_spans/annotations, and explicit rules. Equivalence does not prove matching clone, antigen or group assignment.",
        {"items": {"type": "array", "items": {"type": "object"}}},
        ["items"],
    ),
    _tool(
        "defer_review",
        "Save a scoped human review item with its scientific impact and observed reason; this never changes raw extracted values or blocks completion. preferred_interpretation is optional and is stored as supplied. Include only details already supported by known evidence; omit uncertain candidate values, confidence, citations, or alternatives instead of investigating to fill them. Images need not be reread just to create a human handoff. impact=none is ignored as irrelevant to extraction and creates no source note or human task. Use field_paths for local issues or whole_record=true.",
        {
            "unit_ids": {"type": "array", "items": {"type": "string"}},
            "record_ids": {"type": "array", "items": {"type": "string"}},
            "relation_ids": {"type": "array", "items": {"type": "string"}},
            "field_paths": {
                "type": "object",
                "description": "record_id -> concrete JSON Pointer paths for affected values/rows. Required for record-local deferral unless whole_record:true.",
            },
            "whole_record": {"type": "boolean"},
            "impact": {
                "type": "string",
                "enum": list(HUMAN_REVIEW_IMPACTS),
                "description": "none means this difference does not affect extraction and is not persisted. Other values identify the affected scientific claim.",
            },
            "reason": {"type": "string"},
            "preferred_interpretation": {
                "type": "object",
                "description": "Optional unverified hypothesis. Omit unsupported details; the host stores this object as supplied and does not infer missing values or validate it as fact.",
                "properties": {
                    "summary": {"type": "string"},
                    "confidence": {"type": "string"},
                    "evidence_ids": {"type": "array", "items": {"type": "string"}},
                    "field_candidates": {"type": "array", "items": {"type": "object"}},
                    "alternatives": {"type": "array", "items": {"type": "object"}},
                },
                "additionalProperties": True,
            },
        },
        ["unit_ids", "record_ids", "reason", "impact"],
    ),
    _tool(
        "reopen_review",
        "Reopen an agent-created human task when new source evidence, a new reading method, or a corrected assessment of its impact is available. This never consumes independent second-read feedback.",
        {"item_index": {"type": "integer"}, "reason": {"type": "string"}},
        ["item_index", "reason"],
    ),
    _tool(
        "assess_sources",
        "Record a source conclusion when there is a concrete disposition to state. no_relevant_data completes a read source even with zero records; reviewed completes a processed relevant source; in_progress saves an interim conclusion without closing it. Ordinary source reads can be reused without a separate assessment call. Give a source-based reason. Existing direct read receipts for each selected source are inherited; evidence_ids may be empty. Supply specific receipts for script-derived or archive-failure evidence. For irrelevant, exclude an entire file or page group from this collection goal without reading every page: supply purpose, a specific reason, and observed article/caption or related_source_units evidence proving the material scope is unrelated. This saves a scope exclusion, not a full-read receipt. Empty text, access failure, or unreadability do not establish irrelevance. Other unread sources are returned without saving the assessment. skipped requires observed archive failure. For duplicate, related_source_units must name the retained source IDs with saved read evidence; explain the observed equivalence in reason. The duplicate itself needs no independent read. Readable children remain independent. Group related pages only when each has evidence.",
        {
            "unit_ids": {"type": "array", "items": {"type": "string"}},
            "asset_ids": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Select every cataloged unit of these files, avoiding manual page-ID enumeration. Use unit_ids for a narrower scope.",
            },
            "retained_unit_ids": {
                "type": "array",
                "items": {"type": "string"},
                "description": "With asset_ids and irrelevant, retain these relevant source units and exclude only the file remainder. Give observed section/caption evidence for that scope decision. Retained units keep their records, readings and current completion status.",
            },
            "evidence_ids": {"type": "array", "items": {"type": "string"}},
            "record_ids": {"type": "array", "items": {"type": "string"}},
            "reason": {"type": "string"},
            "purpose": {
                "type": "string",
                "description": "What this source contributes to the extraction goal.",
            },
            "related_source_units": {"type": "array", "items": {"type": "string"}},
            "next_action": {
                "type": "string",
                "description": "Concrete remaining work, or an empty string when finished.",
            },
            "disposition": {
                "type": "string",
                "enum": [
                    "no_relevant_data",
                    "irrelevant",
                    "duplicate",
                    "skipped",
                    "reviewed",
                    "in_progress",
                ],
            },
        },
        ["evidence_ids", "reason", "disposition"],
    ),
    _tool(
        "read_table",
        "Read the complete original native table with physical row/column indices, including headers.",
        {
            "unit_id": {"type": "string"},
            "read_mode": {
                "type": "string",
                "enum": ["preview", "full", "selected_range"],
                "description": "Intent only; reading_scope reports the rows actually returned.",
            },
        },
        ["unit_id"],
    ),
    _tool(
        "collect_table",
        "Copy explicitly mapped physical rows and columns from an observed native table. Preserve cells and locators; no LLM verification, filtering, or inferred labels. Use explicit start_row/end_row and field-to-column mapping. Returns run_id and copied_rows only; use read_table_report for complete saved records and coverage.",
        {
            "unit_id": {"type": "string"},
            "columns": {"type": "object", "additionalProperties": {"type": "integer"}},
            "start_row": {"type": "integer"},
            "end_row": {"type": "integer"},
        },
        ["unit_id", "columns", "start_row", "end_row"],
    ),
    _tool(
        "table_reading_guide",
        "Optional reference for native-table operations. No model call.",
        {},
        [],
    ),
    _tool(
        "inspect_table",
        "Use when helpful for native table units; it accepts no PDF pages or native_text. Scan physical structure and return row/column and block/anomaly counts, column indices, header candidates, five preview rows, and inventory_id. Use read_table_report for block details; no scientific meanings are inferred.",
        {"unit_id": {"type": "string"}},
        ["unit_id"],
    ),
    _tool(
        "read_table_report",
        "Read a page of the saved structural inventory or copied-record report. blocks/anomalies use inventory_id; records/coverage/errors use run_id returned by either collect_table or collect_table_blocks. next_offset gives continuation; no model call.",
        {
            "inventory_id": {"type": "string"},
            "run_id": {"type": "string"},
            "kind": {
                "type": "string",
                "enum": ["blocks", "anomalies", "records", "coverage", "errors"],
            },
            "offset": {"type": "integer"},
            "limit": {"type": "integer"},
        },
        ["kind"],
    ),
    _tool(
        "collect_table_blocks",
        "Copy all target rows in confirmed structural blocks with host code. Supply inventory_id, block mappings and source-supported reasons. Return saved run_id and complete target/copied/unresolved counts; never retype rows through a model.",
        {
            "inventory_id": {"type": "string"},
            "blocks": {"type": "array", "items": {"type": "object"}},
            "normalization_rules": {"type": "object"},
        },
        ["inventory_id", "blocks"],
    ),
    _tool(
        "write_code",
        "Save Python in the workspace when a custom script is useful. Available helpers include list_article_files, article_file, iter_table_rows, read_table_cell, and export_table_rows. Set analysis_result when a structured result is useful; source_provenance is optional. Stdout is a preview. Original assets are read-only.",
        {"filename": {"type": "string"}, "code": {"type": "string"}},
        ["filename", "code"],
    ),
    _tool(
        "read_code",
        "Read saved program.",
        {"filename": {"type": "string"}},
        ["filename"],
    ),
    _tool(
        "revise_code",
        "Replace one exact text occurrence in a saved program.",
        {
            "filename": {"type": "string"},
            "old": {"type": "string"},
            "new": {"type": "string"},
        },
        ["filename", "old", "new"],
    ),
    _tool(
        "run_code",
        "Execute the saved program; actual stdout, errors and source access return. Supply source_unit_ids to attach the relevant original source units and their saved locators to the execution observation. A dict analysis_result may include optional source_provenance for extra detail, but missing or imprecise source_provenance does not require rewriting or rerunning the program. Generated output is not original evidence; use original source units for extracted scientific claims and collect exact physical rows from native tables when available. Do not rerun the same unchanged script against unchanged sources just to inspect the same output again.",
        {
            "filename": {"type": "string"},
            "timeout_seconds": {"type": "number"},
            "source_unit_ids": {"type": "array", "items": {"type": "string"}},
        },
        ["filename"],
    ),
    _tool(
        "run_shell",
        "Run Python, PyMuPDF, or other command-line processing directly in this article's persistent workspace. Use source_path values returned by inspect_environment to read supplied originals; those mounts are read-only, while the run output/workspace is writable. The container root is read-only, /tmp is temporary, and network follows the outer container policy. You may write scripts and outputs in the workspace without a separate code-registration call. Do not access credentials or modify original sources. The command has a bounded timeout; stdout/stderr are saved and previews returned.",
        {"command": {"type": "string"}, "timeout_seconds": {"type": "number"}},
        ["command"],
    ),
    _tool(
        "read_workspace",
        "Read a text, JSON, log, or other UTF-8 workspace file by character range. Paths may address any regular file inside this article run's output root; relative paths start in the writable article workspace. The host rejects paths that resolve outside the run root. Generated output is not original source evidence.",
        {
            "filename": {"type": "string"},
            "offset": {"type": "integer"},
            "max_chars": {"type": "integer"},
        },
        ["filename"],
    ),
    _tool(
        "strict_requirements",
        "Read the compact scientific contract for canonical mappings, positive evidence scope, labels and consumer-specific admission. This guides extraction and does not turn collection into strict filtering.",
        {},
        [],
    ),
    _tool(
        "reading_guide",
        "Load the guide selected by the overview when it is not already active. The detailed guide is on demand and replaces the previous one; no guide is auto-injected.",
        {
            "kind": {
                "type": "string",
                "enum": [
                    "overview",
                    "table",
                    "text",
                    "pdf",
                    "image",
                    "script",
                    "archive",
                    "evidence",
                ],
            }
        },
        ["kind"],
    ),
    _tool(
        "inspect_environment",
        "Inspect installed reading libraries, the writable article workspace/output root, and exact read-only source file paths already supplied to this article run. Use those paths directly with Python or run_shell; this does not scan files or call a model.",
        {},
        [],
    ),
]


def reading_tools(
    catalog: Mapping[str, Any],
    roles: Mapping[str, Any],
    *,
    allow_execution: bool,
    allow_shell: bool = False,
):
    """Select tools by actual material and execution capabilities."""
    definitions = copy.deepcopy(_TOOL_DEFINITIONS)
    if not any(unit.get("unit_type") in {"table", "native_table"} for unit in catalog.values()):
        definitions = [
            d
            for d in definitions
            if d["function"]["name"] not in {"read_rows", "read_table", "collect_table"}
        ]
    if not allow_execution:
        names = {
            "write_code",
            "read_code",
            "revise_code",
            "run_code",
            "run_shell",
            "read_workspace",
        }
        definitions = [d for d in definitions if d["function"]["name"] not in names]
    elif not allow_shell:
        definitions = [d for d in definitions if d["function"]["name"] != "run_shell"]
    else:
        # A verified general shell supersedes the restricted saved-script executor.
        # Keep read_workspace for inspecting large command outputs saved to disk.
        restricted_code_tools = {"write_code", "read_code", "revise_code", "run_code"}
        definitions = [d for d in definitions if d["function"]["name"] not in restricted_code_tools]
    image_roles = [
        name for name, role in roles.items() if role.image_input and name != "second_reader"
    ]
    for definition in definitions:
        params = definition["function"]["parameters"]
        properties = params["properties"]
        if "reader_role" in properties:
            if image_roles:
                properties["reader_role"] = {
                    "type": "string",
                    "enum": image_roles,
                    "description": "Select the main model or the image expert for an actual source-reading question.",
                }
            else:
                properties.pop("reader_role", None)
                if isinstance(params.get("required"), list):
                    params["required"] = [r for r in params["required"] if r != "reader_role"]
    return definitions
