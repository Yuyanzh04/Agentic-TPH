"""Literal transcription and independent comparison for symbolic image text.

This module deliberately keeps transcription separate from scientific meaning.
The model is asked what is visibly printed; callers can interpret variants only
after two independent literal observations have been retained.
"""

from __future__ import annotations

import copy
import difflib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .contracts import Budget, ContentBlock, ModelRequest


_STYLE_VOCABULARY = (
    "underline",
    "overline",
    "bold",
    "superscript",
    "subscript",
    "strikethrough",
    "boxed",
    "italic",
    "other-explicit-style",
)


def _copy(value: Any) -> Any:
    """Copy model data without normalising Unicode or text whitespace."""

    return copy.deepcopy(value)


def _literal_system(blind: bool) -> str:
    prompt = (
        "Transcribe only characters visibly printed in the supplied original image. "
        "Return one JSON object with an items array and an uncertainties array. "
        "When a focus_bbox is supplied, transcribe only glyphs in that normalized image box. Surrounding pixels are context for glyph shape and typography, not additional transcription targets. "
        "For every item preserve raw_text exactly, including Unicode symbols, case, "
        "spacing, punctuation, superscripts, subscripts, and ambiguous glyphs. "
        "Represent superscript/subscript glyphs with their Unicode character when available (for example ᵇ, ⁺, ₅); put the style in the corresponding text_run. When no Unicode glyph exists, retain the base character with its explicit text_run style. "
        "Do not normalize Unicode, trim or uppercase text, correct common spellings, "
        "expand variants, or explain any scientific meaning. Keep Greek α/β distinct from Latin a/b and preserve slash versus backslash. If the actual font leaves two glyph identities indistinguishable, record that specific ambiguity instead of silently transliterating. "
        "After reading the characters, inspect typography glyph by glyph: compare stroke weight and slant with neighboring glyphs in the same row; inspect above and below the baseline for rules and raised/lowered text. A single residue may be bold while adjacent residues are regular. Record the actually visible local contrast, without inferring a mutation or biological meaning. A table grid or crop edge is not a boxed-residue or underline style unless it is attached to the printed target itself. "
        "Use text_runs as the primary style representation: an ordered list of "
        "contiguous runs, each with the exact visible text and a styles list. Do "
        "not calculate character ranges in text_runs. The host will concatenate "
        "the runs in order and derive Unicode codepoint styled_spans. The run "
        "concatenation must equal raw_text exactly. Put the exact visible span "
        "text in the host-derived spans. Record every unreadable or ambiguous glyph "
        "with its range, alternatives, and reason in that item ambiguities; never silently fill it in. "
        "Set each ambiguity kind to glyph, style, or annotation. Use glyph for uncertain character identity and style/annotation only when the characters themselves are clear. For an uncertainty limited to one item, use that item ambiguities or include its item_label. Reserve top-level unscoped uncertainties for a problem affecting the whole region. "
        "Visually confusable Greek/Latin letters and I/l/1/O/0 require actual glyph evidence: if the source font or resolution cannot distinguish them, record the competing glyphs as an ambiguity rather than selecting the Latin-looking shape. Preserve the observed number of repeated residues; do not reconstruct a plausible sequence. Uncertainties are only specific unresolved visual glyphs or styles. Clear glyphs need no external confirmation; lack of biological context or native text is not a transcription uncertainty. Use an empty uncertainties array when all printed glyphs are clear. "
        "If a model-relative bounding box is available, label it as approximate "
        "relative image coordinates rather than native precise coordinates. "
        "Each item must have label, raw_text, text_runs, and ambiguities; omit "
        "styled_spans in a new response because the host derives it. "
        "styles include underline, overline, bold, superscript, subscript, "
        "strikethrough, boxed, italic, or another explicitly named style."
    )
    if blind:
        return (
            prompt
            + " Read the requested visual region neutrally without using any prior text or expected spelling."
        )
    return (
        prompt
        + " A separately supplied native text reference is context only; copy it only when the pixels support it."
    )


def _literal_instruction(observed: Mapping[str, Any], question: str, blind: bool) -> str:
    locator = observed.get("locator") or {}
    focus, bounds = locator.get("glyph_focus_bbox"), locator.get("bbox")
    focus_bbox = None
    if focus and bounds:
        x0, y0, x1, y1 = bounds
        focus_bbox = [
            (focus[0] - x0) / (x1 - x0),
            (focus[1] - y0) / (y1 - y0),
            (focus[2] - x0) / (x1 - x0),
            (focus[3] - y0) / (y1 - y0),
        ]
    if blind:
        # Coordinates identify only the target pixels. Neither the question,
        # prior characters, nor native source text enters this independent read.
        return "Read the supplied image literally. " + json.dumps({"focus_bbox": focus_bbox})
    reference = {
        "focus_bbox": focus_bbox,
        "question": question,
        "source_unit_id": observed.get("unit_id"),
        "locator": _copy(observed.get("locator")),
        "native_text": observed.get("text"),
    }
    return "Literal transcription request:\n" + json.dumps(
        reference, ensure_ascii=False, default=str
    )


def _model_name(backend: Any, role: str) -> str | None:
    try:
        return getattr(backend.roles[role].client, "model", None)
    except (AttributeError, KeyError, TypeError):
        return None


def _payload(content: Any) -> dict[str, Any]:
    if isinstance(content, Mapping):
        return dict(content)
    if isinstance(content, str):
        try:
            parsed = json.loads(content)
        except json.JSONDecodeError as exc:
            raise ValueError("literal transcription response is not a JSON object") from exc
        if isinstance(parsed, Mapping):
            return dict(parsed)
    raise ValueError("literal transcription response must be a JSON object")


def _range(value: Any, *, field: str, length: int) -> list[int]:
    if (
        not isinstance(value, (list, tuple))
        or len(value) != 2
        or any(isinstance(x, bool) or not isinstance(x, int) for x in value)
    ):
        raise ValueError(f"{field} must be a two-element integer range")
    start, end = int(value[0]), int(value[1])
    if start < 0 or end < start or end > length:
        raise ValueError(f"{field} is outside raw_text codepoint range")
    return [start, end]


def _validate_text_runs(
    raw: Any, raw_text: str
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any] | None]:
    """Validate runs and derive spans, isolating a literal/run value conflict.

    The model supplies literal run text and explicit styles, never character
    offsets. Python string offsets are Unicode codepoint offsets, matching the
    legacy styled_spans contract. No trimming, case conversion, or Unicode
    normalization is performed. A concatenation mismatch is retained as a
    glyph ambiguity for this item so other items in the same response survive;
    malformed run structure remains an error.
    """

    if not isinstance(raw, list):
        raise ValueError("text_runs must be a list")
    runs: list[dict[str, Any]] = []
    spans: list[dict[str, Any]] = []
    offset = 0
    for index, run in enumerate(raw):
        if not isinstance(run, Mapping):
            raise ValueError(f"text_runs[{index}] must be an object")
        run_text = run.get("text")
        styles = run.get("styles")
        if not isinstance(run_text, str):
            raise ValueError(f"text_runs[{index}].text must be a string")
        if not isinstance(styles, list) or not all(
            isinstance(style, str) and style for style in styles
        ):
            raise ValueError(f"text_runs[{index}].styles must be a list of non-empty strings")
        end = offset + len(run_text)
        runs.append({"text": run_text, "styles": _copy(styles)})
        for style in styles:
            spans.append({"text": run_text, "character_range": [offset, end], "style": style})
        offset = end
    joined = "".join(run["text"] for run in runs)
    if joined != raw_text:
        # Keep both model claims. The host cannot decide whether a missing
        # space, punctuation mark, or glyph belongs in the literal, and must
        # not repair either representation or derive misleading style ranges.
        return (
            runs,
            [],
            {
                "kind": "glyph",
                "character_range": [0, len(raw_text)],
                "candidates": [raw_text, joined],
                "reason": "text_runs do not concatenate to raw_text; both literal representations are retained without reconciliation",
                "raw_text": raw_text,
                "text_runs_text": joined,
            },
        )
    return runs, spans, None


def _validate_item(raw: Any, source_region: Any, index: int) -> dict[str, Any]:
    if not isinstance(raw, Mapping):
        raise ValueError("literal transcription items must be objects")
    label = raw.get("label")
    text = raw.get("raw_text")
    if not isinstance(label, str) or not isinstance(text, str):
        raise ValueError("literal transcription item requires string label and raw_text")
    item: dict[str, Any] = {
        # Labels are host-assigned and positional only.  A model cannot smuggle
        # a biological interpretation into the alignment key.
        "label": f"item-{index + 1}",
        "raw_text": text,
        "styled_spans": [],
        "ambiguities": [],
        "source_region": _copy(source_region),
    }
    run_ambiguity = None
    if "text_runs" in raw:
        # Ignore any model-supplied styled_spans when runs are present. Ranges
        # are derived here so a model cannot hallucinate or shift an index.
        text_runs, spans, run_ambiguity = _validate_text_runs(raw["text_runs"], text)
        item["text_runs"] = text_runs
        item["styled_spans"] = spans
    else:
        # Backward compatibility for saved transcriptions produced before the
        # text_runs interface. These ranges are still checked strictly.
        spans = raw.get("styled_spans") or []
        if not isinstance(spans, list):
            raise ValueError("styled_spans must be a list")
        for span in spans:
            if not isinstance(span, Mapping) or not isinstance(span.get("text"), str):
                raise ValueError("each styled span requires text and character_range")
            character_range = _range(
                span.get("character_range"), field="styled span character_range", length=len(text)
            )
            if span["text"] != text[character_range[0] : character_range[1]]:
                raise ValueError("styled span text does not match raw_text at character_range")
            style = span.get("style")
            if not isinstance(style, str) or not style:
                raise ValueError("styled span style must be a non-empty string")
            item["styled_spans"].append(
                {"text": span["text"], "character_range": character_range, "style": style}
            )
    ambiguities = raw.get("ambiguities") or []
    if not isinstance(ambiguities, list):
        raise ValueError("ambiguities must be a list")
    for ambiguity in ambiguities:
        if not isinstance(ambiguity, Mapping):
            raise ValueError("each ambiguity must be an object")
        character_range = _range(
            ambiguity.get("character_range"), field="ambiguity character_range", length=len(text)
        )
        candidates = ambiguity.get("candidates")
        reason = ambiguity.get("reason")
        if (
            not isinstance(candidates, list)
            or not all(isinstance(candidate, str) for candidate in candidates)
            or not isinstance(reason, str)
            or not reason
        ):
            raise ValueError("ambiguities require string candidates and reason")
        kind = ambiguity.get("kind", "glyph")
        if kind not in {"glyph", "style", "annotation"}:
            raise ValueError("ambiguity kind must be glyph, style or annotation")
        item["ambiguities"].append(
            {
                "kind": kind,
                "character_range": character_range,
                "candidates": _copy(candidates),
                "reason": reason,
            }
        )
    if run_ambiguity is not None:
        item["ambiguities"].append(run_ambiguity)
    if "relative_bbox" in raw:
        item["relative_bbox"] = {
            "coordinates": _copy(raw["relative_bbox"]),
            "coordinate_space": "model_relative_image",
        }
    elif "bbox" in raw:
        item["relative_bbox"] = {
            "coordinates": _copy(raw["bbox"]),
            "coordinate_space": "model_relative_image",
        }
    return item


def transcribe(
    *,
    backend: Any,
    budget: Budget,
    observed: Mapping[str, Any],
    question: str,
    role: str = "visual_reader",
    blind: bool = False,
) -> dict[str, Any]:
    """Ask a visual model for literal text while retaining source provenance."""

    if not isinstance(observed, Mapping):
        raise TypeError("observed must be a mapping")
    content_path = Path(str(observed.get("content_path") or "")).expanduser()
    if not content_path.is_file() or content_path.is_symlink():
        raise FileNotFoundError(content_path)
    if not isinstance(question, str):
        raise TypeError("question must be a string")
    content = (
        ContentBlock(
            "text",
            text=_literal_instruction(observed, question, blind),
            source_unit_id=str(observed.get("unit_id") or ""),
        ),
        ContentBlock(
            "image", image_path=content_path, source_unit_id=str(observed.get("unit_id") or "")
        ),
    )
    if observed.get("context_image_path"):
        content += (
            ContentBlock(
                "text",
                text="The FIRST image is the transcription target. The following original neighborhood is context for glyph shape and local typography only; do not add neighboring cells to the output. All item bounding boxes refer to the first target image.",
            ),
            ContentBlock(
                "image",
                image_path=Path(observed["context_image_path"]),
                source_unit_id=str(observed.get("unit_id") or ""),
            ),
        )
    response = backend.generate(
        ModelRequest(
            role=role,
            system=_literal_system(blind),
            content=content,
            budget=budget,
            output_schema=_output_schema(),
        )
    )
    payload = _payload(getattr(response, "content", response))
    raw_items = payload.get("items")
    if not isinstance(raw_items, list):
        raise ValueError("literal transcription response requires an items array")
    uncertainties = payload.get("uncertainties") or []
    if not isinstance(uncertainties, list):
        raise ValueError("literal transcription uncertainties must be a list")
    source_region = observed.get("locator")
    result = {
        "items": [
            _validate_item(item, source_region, index) for index, item in enumerate(raw_items)
        ],
        "uncertainties": _copy(uncertainties),
        "response_ref": getattr(response, "response_ref", None),
        "role": role,
        "model": _model_name(backend, role),
        "model_metadata": {"role": role, "model": _model_name(backend, role), "blind": bool(blind)},
    }
    return result


def _freeze(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)


def _item_key(item: Mapping[str, Any], *, require_spatial: bool = False) -> tuple[str, str] | None:
    if require_spatial:
        if item.get("relative_bbox") is not None:
            return ("relative_bbox", _freeze(item.get("relative_bbox")))
        return None
    label = item.get("label")
    if isinstance(label, str) and label:
        return ("label", label)
    if item.get("source_region") is not None:
        return ("source_region", _freeze(item.get("source_region")))
    return None


def _output_schema() -> dict[str, Any]:
    span = {
        "type": "object",
        "required": ["text", "character_range", "style"],
        "properties": {
            "text": {"type": "string"},
            "character_range": {
                "type": "array",
                "prefixItems": [{"type": "integer"}, {"type": "integer"}],
                "maxItems": 2,
                "minItems": 2,
            },
            "style": {
                "type": "string",
                "description": "One of "
                + ", ".join(_STYLE_VOCABULARY)
                + "; preserve another explicit style name.",
            },
        },
        "additionalProperties": True,
    }
    text_run = {
        "type": "object",
        "required": ["text", "styles"],
        "properties": {
            "text": {"type": "string"},
            "styles": {"type": "array", "items": {"type": "string"}},
        },
        "additionalProperties": True,
    }
    ambiguity = {
        "type": "object",
        "required": ["character_range", "candidates", "reason"],
        "properties": {
            "kind": {"type": "string", "enum": ["glyph", "style", "annotation"]},
            "character_range": {
                "type": "array",
                "items": {"type": "integer"},
                "minItems": 2,
                "maxItems": 2,
            },
            "candidates": {"type": "array", "items": {"type": "string"}},
            "reason": {"type": "string"},
        },
        "additionalProperties": True,
    }
    return {
        "type": "object",
        "required": ["items", "uncertainties"],
        "properties": {
            "items": {
                "type": "array",
                "items": {
                    "type": "object",
                    "required": ["label", "raw_text", "text_runs", "ambiguities"],
                    "properties": {
                        "label": {"type": "string"},
                        "raw_text": {"type": "string"},
                        "text_runs": {"type": "array", "items": text_run},
                        "ambiguities": {"type": "array", "items": ambiguity},
                        # Legacy saved transcriptions may still contain these;
                        # new model responses must use text_runs instead.
                        "styled_spans": {"type": "array", "items": span},
                        "relative_bbox": {
                            "description": "Approximate model-relative image coordinates; never native precise coordinates."
                        },
                    },
                    "additionalProperties": True,
                },
            },
            "uncertainties": {"type": "array"},
        },
        "additionalProperties": True,
    }


def _char_differences(primary: str, secondary: str) -> list[dict[str, Any]]:
    matcher = difflib.SequenceMatcher(a=primary, b=secondary, autojunk=False)
    differences = []
    for tag, a_start, a_end, b_start, b_end in matcher.get_opcodes():
        if tag != "equal":
            differences.append(
                {
                    "operation": tag,
                    "primary_range": [a_start, a_end],
                    "secondary_range": [b_start, b_end],
                    "primary_text": primary[a_start:a_end],
                    "secondary_text": secondary[b_start:b_end],
                }
            )
    return differences


def style_glyphs(spans: Sequence[Mapping[str, Any]]) -> frozenset[tuple[int, str]]:
    """Compare styling of actual glyphs, independent of equivalent run splits."""
    return frozenset(
        (position, span["style"]) for span in spans for position in range(*span["character_range"])
    )


def _style_differences(
    primary: Sequence[Mapping[str, Any]], secondary: Sequence[Mapping[str, Any]]
) -> list[dict[str, Any]]:
    left, right = style_glyphs(primary), style_glyphs(secondary)
    if left == right:
        return []
    return [
        {
            "operation": "glyph_style_difference",
            "primary_only": sorted(left - right),
            "secondary_only": sorted(right - left),
            "primary_spans": _copy(list(primary)),
            "secondary_spans": _copy(list(secondary)),
        }
    ]


def compare_transcriptions(
    primary: Mapping[str, Any],
    secondary: Mapping[str, Any],
    native_text: str | Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Compare two literal results without correcting either value."""

    if not isinstance(primary, Mapping) or not isinstance(secondary, Mapping):
        raise TypeError("primary and secondary transcriptions must be mappings")
    left = primary.get("items") or []
    right = secondary.get("items") or []
    if not isinstance(left, list) or not isinstance(right, list):
        raise ValueError("transcription items must be lists")
    require_spatial = max(len(left), len(right)) > 1
    alignment = None
    spatial_keys = {"primary": {}, "secondary": {}}
    if require_spatial:
        from .literal_alignment import align_regions

        alignment = align_regions(left, right)
        for index, pair in enumerate(alignment["pairs"]):
            spatial_keys["primary"][pair["primary_index"]] = ("aligned_region", str(index))
            spatial_keys["secondary"][pair["secondary_index"]] = ("aligned_region", str(index))
    left_by_key: dict[tuple[str, str], list[tuple[int, Mapping[str, Any]]]] = {}
    right_by_key: dict[tuple[str, str], list[tuple[int, Mapping[str, Any]]]] = {}
    unresolved: list[dict[str, Any]] = []
    for side, values, target in (
        ("primary", left, left_by_key),
        ("secondary", right, right_by_key),
    ):
        for index, item in enumerate(values):
            if not isinstance(item, Mapping):
                unresolved.append({"side": side, "index": index, "reason": "item_is_not_object"})
                continue
            key = spatial_keys[side].get(index) if require_spatial else _item_key(item)
            if key is None:
                unresolved.append(
                    {
                        "side": side,
                        "index": index,
                        "reason": "multi_item_requires_explicit_spatial_alignment"
                        if require_spatial
                        else "missing_label_or_explicit_coordinate",
                    }
                )
                continue
            target.setdefault(key, []).append((index, item))
    for side, values in (("primary", left_by_key), ("secondary", right_by_key)):
        for key, entries in values.items():
            if len(entries) > 1:
                unresolved.append(
                    {
                        "side": side,
                        "key": list(key),
                        "indices": [index for index, _ in entries],
                        "reason": "duplicate_alignment_key",
                    }
                )
    if alignment is not None:
        unresolved.extend(alignment["unresolved"])
    comparisons = []
    all_keys = set(left_by_key) | set(right_by_key)
    for key in sorted(all_keys):
        left_entries, right_entries = left_by_key.get(key, []), right_by_key.get(key, [])
        if len(left_entries) != 1 or len(right_entries) != 1:
            unresolved.append({"key": list(key), "reason": "unresolved_alignment"})
            comparisons.append(
                {
                    "key": list(key),
                    "status": "unresolved",
                    "primary": _copy(left_entries[0][1]) if len(left_entries) == 1 else None,
                    "secondary": _copy(right_entries[0][1]) if len(right_entries) == 1 else None,
                }
            )
            continue
        first, second = left_entries[0][1], right_entries[0][1]
        first_text, second_text = first.get("raw_text"), second.get("raw_text")
        char_differences = (
            _char_differences(first_text, second_text)
            if isinstance(first_text, str) and isinstance(second_text, str)
            else [{"operation": "invalid_text"}]
        )
        style_differences = _style_differences(
            first.get("styled_spans") or [], second.get("styled_spans") or []
        )
        comparisons.append(
            {
                "key": list(key),
                "status": "matched"
                if not char_differences and not style_differences
                else "different",
                "primary": _copy(first),
                "secondary": _copy(second),
                "raw_text_match": not char_differences,
                "character_differences": char_differences,
                "style_match": not style_differences,
                "style_differences": style_differences,
            }
        )
    differences = [item for item in comparisons if item.get("status") == "different"]
    for side, payload in (("primary", primary), ("secondary", secondary)):
        uncertainties = payload.get("uncertainties") or []
        if uncertainties:
            differences.append({"kind": f"{side}_uncertainties", "values": _copy(uncertainties)})
        for index, item in enumerate(payload.get("items") or []):
            if isinstance(item, Mapping) and item.get("ambiguities"):
                differences.append(
                    {
                        "kind": f"{side}_ambiguities",
                        "item_index": index,
                        "values": _copy(item["ambiguities"]),
                    }
                )
    native_conflicts: list[dict[str, Any]] = []
    result: dict[str, Any] = {
        "items": comparisons,
        "unresolved": unresolved,
        "spatial_alignment": alignment,
        "primary_uncertainties": _copy(primary.get("uncertainties") or []),
        "secondary_uncertainties": _copy(secondary.get("uncertainties") or []),
    }
    if native_text is not None:
        if not isinstance(native_text, (str, Mapping)):
            raise TypeError("native_text must be a string, label mapping, or None")
        native_matches = []
        if (
            isinstance(native_text, str)
            and len(comparisons) == 1
            and comparisons[0].get("status") != "unresolved"
        ):
            item = comparisons[0]
            native_matches.append(
                {
                    "key": item["key"],
                    "primary_exact": item.get("primary", {}).get("raw_text") == native_text,
                    "secondary_exact": item.get("secondary", {}).get("raw_text") == native_text,
                }
            )
        elif isinstance(native_text, Mapping):
            for item in comparisons:
                if item.get("status") == "unresolved":
                    continue
                label = item.get("primary", {}).get("label") or item.get("secondary", {}).get(
                    "label"
                )
                if label in native_text:
                    native_matches.append(
                        {
                            "key": item["key"],
                            "primary_exact": item.get("primary", {}).get("raw_text")
                            == native_text[label],
                            "secondary_exact": item.get("secondary", {}).get("raw_text")
                            == native_text[label],
                        }
                    )
        native_conflicts = [
            match
            for match in native_matches
            if not (match["primary_exact"] and match["secondary_exact"])
        ]
        result["native_text"] = {
            "text": _copy(native_text),
            "matches": native_matches,
            "conflicts": native_conflicts,
            "comparison_scope": "single_item" if isinstance(native_text, str) else "label_mapping",
        }
    differences = [
        *differences,
        *([{"kind": "native_conflict", **conflict} for conflict in native_conflicts]),
    ]
    result["differences"] = differences
    passed = bool(comparisons) and not unresolved and not differences
    result["status"] = "pass" if passed else "unresolved"
    result["confidence"] = (
        "native_and_dual_visual_agreement"
        if passed and native_text is not None and len(native_matches) == len(comparisons)
        else "dual_visual_agreement"
        if passed
        else "unresolved"
    )
    return result


__all__ = ["transcribe", "compare_transcriptions"]
