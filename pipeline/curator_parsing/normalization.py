"""Explicit, deterministic scientific formatting; never infer scientific identity."""

from __future__ import annotations
import copy
import re
import unicodedata as ud
from collections.abc import Mapping

RULES = {
    "micro_unit_prefix": "For an explicit unit/concentration_unit field containing one recognized micro-prefixed unit atom, encode micro sign or Greek mu as ASCII u (UCUM prefix convention). Preserve magnitude, unit case, residues and identifiers; no general Unicode folding or unit conversion.",
    "unicode_nfc": "Canonical Unicode composition only, not compatibility folding or lookalike repair.",
    "layout_whitespace": "Remove whitespace only in a scientific scalar with an explicit confirmed layout_whitespace annotation.",
    "superscript_subscript": "Represent explicitly encoded superscript/subscript glyphs as base characters plus position annotations; preserve existing styles.",
    "range_separator": "For declared residue_range or position fields matching digits separated by hyphen or en-dash, represent only that range separator as a hyphen.",
    "style_spans": "Compare effective per-character styles independent of run segmentation; preserve original spans.",
    "bracket_variants": "Parse bracket alternatives structurally, without expanding sequences or assigning MT/WT.",
}

SOURCE_IDENTITY_TYPES = {
    "peptide_alias": {
        "field_types": ["peptide"],
        "description": "Map a source peptide name to a sequence explicitly defined in this article.",
    },
    "mhc_name_to_sequence": {
        "field_types": ["mhc", "allele"],
        "description": "Map a source MHC name to an observed paper sequence or a versioned chain reference.",
    },
    "cdr3_source_endpoints": {
        "field_types": ["cdr3", "cdr3_alpha", "cdr3_beta"],
        "description": "Represent an exact source sequence in the project anchor-inclusive junction convention.",
    },
}

_AA_SEQUENCE = re.compile(r"[ACDEFGHIKLMNPQRSTVWY]+")
_TCR_IDENTITY_FIELDS = {
    "tcr_id",
    "clone_id",
    "clonotype",
    "clonotype_id",
    "variant_id",
    "parent_tcr_id",
    "tcr_name",
}
SCALAR_TYPES = {
    "sequence",
    "peptide",
    "cdr3",
    "cdr3_alpha",
    "cdr3_beta",
    "mutation",
    "mhc",
    "allele",
    "identifier",
    "tcr_id",
    "scientific_literal",
    "scientific_literal_scalar",
}
SUPER = {c: ud.normalize("NFKC", c) for c in "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁼⁽⁾ⁿⁱᵃᵇᶜᵈᵉᶠᵍʰʲᵏˡᵐᵒᵖʳˢᵗᵘᵛʷˣʸᶻ"}
SUB = {c: ud.normalize("NFKC", c) for c in "₀₁₂₃₄₅₆₇₈₉₊₋₌₍₎ₐₑₕᵢⱼₖₗₘₙₒₚᵣₛₜᵤᵥₓ"}


def list_rules():
    return [{"id": key, "applicability": value} for key, value in RULES.items()]


def source_identity_types():
    """Return the supported evidence-backed identity transformations."""
    return copy.deepcopy(SOURCE_IDENTITY_TYPES)


def _source_strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, Mapping):
        for key in ("text", "raw_text", "value", "values", "rows", "raw_cells"):
            if key in value:
                yield from _source_strings(value[key])
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _source_strings(item)


def _visual_source_strings(value):
    """Expose text from a saved visual interpretation attached to this evidence."""
    if isinstance(value, str):
        yield value
    elif isinstance(value, Mapping):
        for item in value.values():
            yield from _visual_source_strings(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _visual_source_strings(item)


def _evidence_strings(evidence_ids, observed):
    strings = []
    for evidence_id in evidence_ids:
        evidence = observed[evidence_id]
        strings.extend(_source_strings(evidence))
        if isinstance(evidence, Mapping) and "visual_observation" in evidence:
            strings.extend(_visual_source_strings(evidence["visual_observation"]))
    return strings


def _fold_quote_whitespace(text):
    """Collapse Unicode whitespace only; preserve all scientific characters."""
    return " ".join(text.split())


def _contains_sequence(strings, sequence):
    target = "".join(sequence.split()).upper()
    return any(target in "".join(text.split()).upper() for text in strings)


def _normalized_applicability(value):
    value = copy.deepcopy(value or {})
    records = value.get("record_ids", [])
    paths = value.get("field_paths", [])
    match = value.get("record_match", {})
    if not isinstance(records, list) or any(not isinstance(x, str) for x in records):
        raise ValueError("applies_to.record_ids must be a string array")
    if not isinstance(paths, list) or any(not isinstance(x, str) for x in paths):
        raise ValueError("applies_to.field_paths must be a string array")
    if not isinstance(match, Mapping) or any(not isinstance(k, str) for k in match):
        raise ValueError("applies_to.record_match must be an object")
    value["record_ids"] = list(dict.fromkeys(records))
    value["field_paths"] = list(dict.fromkeys(paths))
    value["record_match"] = dict(match)
    return value


def _validate_record_scope(definition, records):
    applies_to = definition["applies_to"]
    record_ids = applies_to["record_ids"]
    field_paths = applies_to["field_paths"]
    if set(record_ids) - records.keys():
        raise ValueError("normalization definition names an unknown record")
    if record_ids and not field_paths:
        raise ValueError("record-scoped normalization definitions need field_paths")
    for record_id in record_ids:
        fields = records[record_id].get("fields", {})
        for path in field_paths:
            if fields.get(path) != definition["source_value"]:
                raise ValueError(
                    f"normalization definition source_value does not match {record_id}.{path}"
                )
        for field, expected in applies_to["record_match"].items():
            if fields.get(field) != expected:
                raise ValueError(
                    f"normalization definition record_match does not match {record_id}.{field}"
                )


def _boundary_target(source_value, boundary):
    prefix = boundary["n_terminal_anchor"]
    suffix = boundary["c_terminal_anchor"]
    interior = source_value
    if boundary["source_has_n_terminal_anchor"]:
        if not interior.startswith(prefix):
            raise ValueError("declared source N-terminal anchor is absent")
        interior = interior[len(prefix) :]
    if boundary["source_has_c_terminal_anchor"]:
        if not interior.endswith(suffix):
            raise ValueError("declared source C-terminal anchor is absent")
        interior = interior[: -len(suffix)]
    return prefix + interior + suffix


def _is_tcr_identity_field(name):
    normalized = name.casefold().replace("-", "_").replace(" ", "_")
    return normalized in _TCR_IDENTITY_FIELDS or normalized.endswith(
        ("_tcr_id", "_clone_id", "_clonotype_id", "_variant_id")
    )


def _validate_cdr3_definition(definition, evidence_strings):
    boundary = definition.get("cdr3_boundary_source")
    if not isinstance(boundary, Mapping):
        raise ValueError("cdr3_source_endpoints needs cdr3_boundary_source")
    required = {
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
    }
    if required - boundary.keys():
        raise ValueError(
            "cdr3_boundary_source is missing " + ", ".join(sorted(required - boundary.keys()))
        )
    if boundary["mode"] not in {"explicit_source_boundaries", "mapped_variable_domain"}:
        raise ValueError("unsupported CDR3 boundary evidence mode")
    if boundary["chain"] not in {"alpha", "beta", "gamma", "delta"}:
        raise ValueError("CDR3 boundary evidence needs an explicit TCR chain")
    if not str(boundary["variant_id"]).strip():
        raise ValueError("CDR3 boundary evidence needs an explicit clone or variant ID")
    if boundary["target_convention"] != "anchor_inclusive_junction":
        raise ValueError("CDR3 standardization target must be anchor_inclusive_junction")
    for key in ("source_has_n_terminal_anchor", "source_has_c_terminal_anchor"):
        if type(boundary[key]) is not bool:
            raise ValueError(f"{key} must be a boolean")
    if boundary["n_terminal_anchor"] != "C" or boundary["c_terminal_anchor"] not in {"F", "W"}:
        raise ValueError("anchor-inclusive junction needs a declared C and F/W boundary")
    quote = definition["source_quote"]
    for key in ("n_terminal_boundary_quote", "c_terminal_boundary_quote"):
        fragment = boundary[key]
        if not isinstance(fragment, str) or len(fragment.strip()) < 2 or fragment not in quote:
            raise ValueError(f"{key} must be a substantive exact fragment of source_quote")
    applies_to = definition["applies_to"]
    if not applies_to["record_ids"] or not applies_to["field_paths"]:
        raise ValueError("CDR3 endpoint definitions must identify exact records and fields")
    expected_path = "cdr3_" + boundary["chain"]
    if any(
        path.startswith("cdr3_") and path != expected_path for path in applies_to["field_paths"]
    ):
        raise ValueError("CDR3 endpoint chain conflicts with the selected field path")
    variant = boundary["variant_id"]
    identity_matches = {
        str(value)
        for field, value in applies_to["record_match"].items()
        if _is_tcr_identity_field(field) and value is not None
    }
    if variant not in identity_matches:
        raise ValueError(
            "CDR3 variant_id must be bound by a TCR/clone/variant identity field "
            "in applies_to.record_match"
        )
    target = definition["standardized_sequence"]
    if not target.startswith("C") or target[-1:] not in {"F", "W"}:
        raise ValueError("anchor-inclusive junction must start with C and end with F or W")
    if boundary["mode"] == "explicit_source_boundaries":
        if target != _boundary_target(definition["source_value"], boundary):
            raise ValueError(
                "CDR3 standardization contains an unsupported internal or endpoint edit"
            )
        return
    full = boundary.get("full_variable_domain_sequence")
    start = boundary.get("boundary_start")
    end = boundary.get("boundary_end")
    if not isinstance(full, str) or not _AA_SEQUENCE.fullmatch(full):
        raise ValueError("mapped CDR3 boundaries need an amino-acid full_variable_domain_sequence")
    if (
        not isinstance(start, int)
        or not isinstance(end, int)
        or not (0 <= start < end <= len(full))
    ):
        raise ValueError("mapped CDR3 boundaries need valid zero-based half-open bounds")
    if full[start:end] != target:
        raise ValueError("mapped variable-domain bounds do not equal standardized_sequence")
    n_flank = boundary.get("n_terminal_flank_sequence")
    c_flank = boundary.get("c_terminal_flank_sequence")
    if (
        not isinstance(n_flank, str)
        or not _AA_SEQUENCE.fullmatch(n_flank)
        or not full[:start].endswith(n_flank)
    ):
        raise ValueError("mapped CDR3 needs an exact N-terminal outside flank")
    if (
        not isinstance(c_flank, str)
        or not _AA_SEQUENCE.fullmatch(c_flank)
        or not full[end:].startswith(c_flank)
    ):
        raise ValueError("mapped CDR3 needs an exact C-terminal outside flank")
    if not _contains_sequence(evidence_strings, full):
        raise ValueError("full variable-domain sequence is absent from cited observed evidence")
    endpoint_variants = {target, target[1:], target[:-1], target[1:-1]}
    if definition["source_value"] not in endpoint_variants:
        raise ValueError("mapped CDR3 standardization changes internal residues")


def validate_source_definition(
    definition, *, article_id, observed, records, mhc_reference_resolutions=None
):
    """Validate and normalize one article-scoped source identity definition."""
    if not isinstance(definition, Mapping):
        raise ValueError("normalization definition must be an object")
    value = copy.deepcopy(dict(definition))
    kind = value.get("kind")
    if kind not in SOURCE_IDENTITY_TYPES:
        raise ValueError("unknown source normalization kind")
    source_value = value.get("source_value")
    target = value.get("standardized_sequence")
    field_type = value.get("field_type")
    if not isinstance(source_value, str) or not source_value:
        raise ValueError("normalization definition needs a nonempty source_value")
    if not isinstance(target, str) or not _AA_SEQUENCE.fullmatch(target):
        raise ValueError("standardized_sequence must use uppercase amino-acid letters")
    if field_type not in SOURCE_IDENTITY_TYPES[kind]["field_types"]:
        raise ValueError("field_type is incompatible with normalization kind")
    evidence_ids = value.get("source_evidence_ids")
    if (
        not isinstance(evidence_ids, list)
        or not evidence_ids
        or any(evidence_id not in observed for evidence_id in evidence_ids)
    ):
        raise ValueError("source_evidence_ids must cite observed evidence in this article")
    quote = value.get("source_quote")
    if not isinstance(quote, str) or not quote.strip():
        raise ValueError("source_quote must be a nonempty literal excerpt")
    evidence_strings = _evidence_strings(evidence_ids, observed)
    folded_quote = _fold_quote_whitespace(quote)
    if not any(folded_quote in _fold_quote_whitespace(text) for text in evidence_strings):
        raise ValueError("source_quote is absent from cited observed evidence")
    value["applies_to"] = _normalized_applicability(value.get("applies_to"))
    _validate_record_scope(value, records)
    if not any(source_value in text for text in evidence_strings):
        raise ValueError("source_value is absent from cited observed evidence")
    if kind == "peptide_alias" and not _contains_sequence(evidence_strings, target):
        raise ValueError("standardized_sequence is absent from cited observed evidence")
    if kind == "mhc_name_to_sequence":
        provenance = value.get("mhc_sequence_source")
        if not isinstance(provenance, Mapping):
            raise ValueError("MHC sequence definitions need mhc_sequence_source")
        if provenance.get("kind") not in {"explicit_paper_sequence", "versioned_chain_reference"}:
            raise ValueError(
                "MHC sequence source must be explicit paper sequence or versioned chain reference"
            )
        if provenance.get("sequence_kind") not in {"full_chain", "paper_reported_chain"}:
            raise ValueError("MHC sequence_kind cannot be a pseudosequence")
        chain = provenance.get("chain")
        if not isinstance(chain, str) or not chain.strip():
            raise ValueError("MHC sequence source needs an explicit chain")
        if provenance["kind"] == "explicit_paper_sequence":
            if not _contains_sequence(evidence_strings, target):
                raise ValueError("standardized_sequence is absent from cited observed evidence")
            if not any(chain in text for text in evidence_strings):
                raise ValueError("MHC source chain is absent from cited observed evidence")
        else:
            resolution_id = provenance.get("reference_resolution_id")
            resolutions = mhc_reference_resolutions or {}
            resolution = resolutions.get(resolution_id)
            if resolution is None:
                raise ValueError("versioned MHC chain reference needs a saved reference resolution")
            expected_source = resolution["mhc_sequence_source"]
            if dict(provenance) != expected_source:
                raise ValueError("MHC sequence source differs from the saved reference resolution")
            if target != resolution["standardized_sequence"]:
                raise ValueError(
                    "standardized_sequence differs from the saved reference resolution"
                )
            requested = resolution["requested_allele"]
            if not any(requested in text for text in evidence_strings):
                raise ValueError("resolved MHC allele is absent from cited observed evidence")
    if kind == "cdr3_source_endpoints":
        _validate_cdr3_definition(value, evidence_strings)
    value["article_id"] = article_id
    value["source_evidence_ids"] = list(dict.fromkeys(evidence_ids))
    return value


def definition_applies(definition, *, record_id, field_path, fields, field_type, raw_text):
    if definition.get("source_value") != raw_text or definition.get("field_type") != field_type:
        return False
    applies_to = definition.get("applies_to") or {}
    if applies_to.get("record_ids") and record_id not in applies_to["record_ids"]:
        return False
    if applies_to.get("field_paths") and field_path not in applies_to["field_paths"]:
        return False
    return all(
        fields.get(key) == value for key, value in (applies_to.get("record_match") or {}).items()
    )


def source_identity_receipt(
    raw_text, field_type, *, record_id, field_path, fields, definitions, definition_id
):
    """Resolve one saved field against the complete matching article definition set."""
    selected = next(
        (item for item in definitions if item.get("definition_id") == definition_id),
        None,
    )
    if selected is None:
        raise ValueError("unknown normalization definition_id")
    if not definition_applies(
        selected,
        record_id=record_id,
        field_path=field_path,
        fields=fields,
        field_type=field_type,
        raw_text=raw_text,
    ):
        raise ValueError("normalization definition does not apply to this record field")
    candidates = [
        item
        for item in definitions
        if item.get("kind") == selected["kind"]
        and definition_applies(
            item,
            record_id=record_id,
            field_path=field_path,
            fields=fields,
            field_type=field_type,
            raw_text=raw_text,
        )
    ]
    targets = {item["standardized_sequence"] for item in candidates}
    evidence_ids = list(
        dict.fromkeys(
            evidence_id for item in candidates for evidence_id in item["source_evidence_ids"]
        )
    )
    definition_ids = [item["definition_id"] for item in candidates]
    unresolved = []
    target = raw_text
    applied = []
    changes = []
    if len(targets) != 1:
        unresolved.append(
            {
                "reason": "conflicting_source_identity_definitions",
                "definition_ids": definition_ids,
                "candidate_sequences": sorted(targets),
            }
        )
    else:
        target = next(iter(targets))
        applied = [selected["kind"]]
        if target != raw_text:
            changes = [{"rule": selected["kind"], "before": raw_text, "after": target}]
    return {
        "raw_text": raw_text,
        "field_type": field_type,
        "normalized_value": target,
        "applied_rules": applied,
        "changes": changes,
        "requested_rules": [selected["kind"]],
        "skipped_rules": [],
        "value_issues": copy.deepcopy(unresolved),
        "annotation_issues": [],
        "unresolved": unresolved,
        "parsed_structure": None,
        "effective_styles": [],
        "position_map": [],
        "position_annotations": [],
        "raw_values_overwritten": False,
        "normalization_class": "source_supported_identity",
        "target_convention": (
            (selected.get("cdr3_boundary_source") or {}).get("target_convention")
        ),
        "source_convention": (
            (selected.get("cdr3_boundary_source") or {}).get("source_convention")
        ),
        "definition_ids": definition_ids,
        "requested_definition_id": definition_id,
        "source_evidence_ids": evidence_ids,
        "source_quotes": [item["source_quote"] for item in candidates],
        "source_definition_contexts": [
            {
                key: copy.deepcopy(item[key])
                for key in (
                    "definition_id",
                    "kind",
                    "applies_to",
                    "mhc_sequence_source",
                    "cdr3_boundary_source",
                )
                if key in item
            }
            for item in candidates
        ],
        "source_definition_validated": len(targets) == 1,
        "scientific_assignment_checked": False,
        "formatting_equivalence_checked": False,
    }


def _variants(text):
    parts, issues, offset = [], [], 0
    while offset < len(text):
        start = text.find("[", offset)
        if start < 0:
            parts.append({"kind": "literal", "text": text[offset:], "range": [offset, len(text)]})
            break
        if start > offset:
            parts.append({"kind": "literal", "text": text[offset:start], "range": [offset, start]})
        end = text.find("]", start + 1)
        if end < 0:
            issues.append({"reason": "unclosed_variant_bracket", "range": [start, len(text)]})
            break
        token = text[start : end + 1]
        alternatives = token[1:-1].split("/")
        if len(alternatives) < 2 or any(not x or "[" in x or "]" in x for x in alternatives):
            issues.append(
                {
                    "reason": "variant_structure_unresolved",
                    "raw_token": token,
                    "range": [start, end + 1],
                }
            )
        parts.append(
            {
                "kind": "alternatives",
                "raw_token": token,
                "alternatives": alternatives,
                "range": [start, end + 1],
                "scientific_assignment": None,
            }
        )
        offset = end + 1
    return parts, issues


def normalize_literal(raw_text, field_type, styled_spans=(), annotations=(), rules=()):
    if not isinstance(raw_text, str) or not isinstance(field_type, str):
        raise TypeError("raw_text and field_type must be strings")
    rules = list(dict.fromkeys(rules))
    if set(rules) - RULES.keys():
        raise ValueError("unknown normalization rules: " + str(sorted(set(rules) - RULES.keys())))
    spans, annotations = copy.deepcopy(list(styled_spans)), copy.deepcopy(list(annotations))
    styles = [set() for _ in raw_text]
    for span in spans:
        a, b = span["character_range"]
        if not (0 <= a < b <= len(raw_text)) or span.get("text", raw_text[a:b]) != raw_text[a:b]:
            raise ValueError("style span must match its original character range")
        for i in range(a, b):
            styles[i].add(span["style"])
    chars = [{"text": ch, "raw_indices": [i], "styles": styles[i]} for i, ch in enumerate(raw_text)]
    changes, applied, skipped, value_issues, annotation_issues = [], [], [], [], []
    for rule in rules:
        before = "".join(x["text"] for x in chars)
        if rule == "layout_whitespace":
            confirmed = any(
                isinstance(a, dict)
                and a.get("type") == "layout_whitespace"
                and a.get("confirmed") is True
                for a in annotations
            )
            if field_type not in SCALAR_TYPES or not confirmed:
                value_issues.append(
                    {
                        "rule": rule,
                        "reason": "layout_whitespace_not_confirmed_for_scientific_scalar",
                    }
                )
                continue
            chars = [x for x in chars if not x["text"].isspace()]
        elif rule == "micro_unit_prefix":
            # UCUM section 27 lists printed mu and ASCII u for the same 10^-6
            # prefix. This is a unit-display spelling rule, not a UCUM parser.
            atoms = {
                "m",
                "g",
                "L",
                "l",
                "s",
                "M",
                "mol",
                "A",
                "V",
                "W",
                "Hz",
                "Pa",
                "F",
                "H",
                "S",
                "kat",
            }
            if (
                field_type not in {"unit", "concentration_unit"}
                or not before
                or before[0] not in "uµμ"
                or before[1:] not in atoms
            ):
                value_issues.append({"rule": rule, "reason": "not_a_declared_supported_micro_unit"})
                continue
            chars[0]["text"] = "u"
        elif rule == "range_separator":
            if field_type not in {"position", "residue_range"} or not re.fullmatch(
                r"[0-9]+[–-][0-9]+", before
            ):
                value_issues.append({"rule": rule, "reason": "not_a_declared_numeric_range"})
                continue
            for char in chars:
                if char["text"] == "–":
                    char["text"] = "-"
        elif rule == "superscript_subscript":
            for char in chars:
                text = char["text"]
                for mapping, style in ((SUPER, "superscript"), (SUB, "subscript")):
                    if text in mapping:
                        char["text"] = mapping[text]
                        char["styles"].add(style)
                        break
        elif rule == "unicode_nfc":
            # Canonical combining clusters keep their original positions and styles.
            clusters = []
            for char in chars:
                if clusters and (
                    ud.combining(char["text"])
                    or ud.normalize("NFC", clusters[-1]["text"] + char["text"])
                    != clusters[-1]["text"] + char["text"]
                ):
                    previous = clusters[-1]
                    previous["text"] = ud.normalize("NFC", previous["text"] + char["text"])
                    previous["raw_indices"].extend(char["raw_indices"])
                    previous["styles"].update(char["styles"])
                else:
                    clusters.append(copy.deepcopy(char))
            chars = clusters
        after = "".join(x["text"] for x in chars)
        meaningful = (
            before != after
            or (rule == "bracket_variants" and "[" in before)
            or (rule == "style_spans" and bool(spans))
        )
        if meaningful:
            applied.append(rule)
        else:
            skipped.append({"rule": rule, "reason": "no_change_needed"})
        if before != after:
            changes.append({"rule": rule, "before": before, "after": after})
    normalized = "".join(x["text"] for x in chars)
    position_map, effective_styles = [], []
    offset = 0
    for char in chars:
        for j in range(len(char["text"])):
            position_map.append(
                {"normalized_index": offset + j, "raw_indices": char["raw_indices"]}
            )
            effective_styles.extend(
                {"index": offset + j, "style": style} for style in sorted(char["styles"])
            )
        offset += len(char["text"])
    parsed = None
    if "bracket_variants" in applied:
        parsed, parse_issues = _variants(normalized)
        value_issues.extend(parse_issues)
        if any(x["kind"] == "alternatives" for x in parsed):
            annotation_issues.append(
                {
                    "reason": "variant_scientific_assignment_requires_source",
                    "scope": "interpretation",
                }
            )
    position_annotations = []
    for note in annotations:
        if isinstance(note, dict) and note.get("type") == "style_meaning":
            if note.get("confirmed") is True and note.get("meaning") and note.get("style"):
                position_annotations.append(
                    {
                        **note,
                        "normalized_positions": [
                            x["index"] for x in effective_styles if x["style"] == note["style"]
                        ],
                    }
                )
            else:
                annotation_issues.append({"reason": "style_meaning_unresolved", "annotation": note})
    return {
        "raw_text": raw_text,
        "field_type": field_type,
        "styled_spans": spans,
        "annotations": annotations,
        "normalized_value": normalized,
        "applied_rules": applied,
        "changes": changes,
        "requested_rules": rules,
        "skipped_rules": skipped,
        "value_issues": value_issues,
        "annotation_issues": annotation_issues,
        "unresolved": [*value_issues, *annotation_issues],
        "parsed_structure": parsed,
        "effective_styles": effective_styles,
        "position_map": position_map,
        "position_annotations": position_annotations,
        "raw_values_overwritten": False,
    }


def compare_literals(left, right, *, rules=()):
    def norm(value):
        return normalize_literal(
            value["raw_text"],
            value["field_type"],
            value.get("styled_spans", []),
            value.get("annotations", []),
            rules,
        )

    a, b = norm(left), norm(right)
    issues = [*a["value_issues"], *b["value_issues"]]
    if a["field_type"] != b["field_type"]:
        issues.append({"reason": "field_types_differ"})
    if a["normalized_value"] != b["normalized_value"]:
        issues.append(
            {
                "reason": "characters_differ",
                "left": a["normalized_value"],
                "right": b["normalized_value"],
            }
        )
    # Numeric superscripts/subscripts can change the value (e.g. exponent vs
    # ordinary digit). Base glyph agreement alone does not prove this meaning.
    numeric = re.fullmatch(r"[+−-]?[0-9]+(?:[.,][0-9]+)?", a["normalized_value"])

    def numeric_styles(value):
        return [
            span
            for span in value["effective_styles"]
            if span["style"] in {"superscript", "subscript"}
        ]

    if numeric and numeric_styles(a) != numeric_styles(b):
        issues.append(
            {
                "reason": "numeric_script_meaning_differs",
                "left": numeric_styles(a),
                "right": numeric_styles(b),
            }
        )
    annotation_issues = [*a["annotation_issues"], *b["annotation_issues"]]
    if a["effective_styles"] != b["effective_styles"]:
        annotation_issues.append(
            {
                "reason": "style_annotations_differ",
                "left": a["effective_styles"],
                "right": b["effective_styles"],
            }
        )
    return {
        "equivalent": not issues,
        "left": a,
        "right": b,
        "value_issues": issues,
        "annotation_issues": annotation_issues,
        "scientific_assignment_checked": False,
    }
