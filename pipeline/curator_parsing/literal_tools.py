"""Agent-selected literal reading, immutable source text, and field bindings."""

from __future__ import annotations

import copy
import time


def _local_tesseract_transcription(agent, observed, args):
    """Run the explicitly selected local OCR engine through the OCR journal."""

    from .sources.ocr_transcription import (
        LocalTesseractOcrProvider,
        transcribe_visual_unit,
    )

    psm = args.get("ocr_psm", 6)
    language = args.get("ocr_language", "eng")
    provider = LocalTesseractOcrProvider(language=language, psm=psm)
    cache_root = agent.root / "ocr-diagnostic" / "local-tesseract"
    task = {
        "kind": "literal_region",
        "instructions": str(
            args.get("question")
            or "Read visible printed text literally; do not infer or correct symbols."
        ),
        "engine": "local_tesseract",
        "language": language,
        "psm": psm,
    }
    ocr_unit = transcribe_visual_unit(observed, provider=provider, cache_root=cache_root, task=task)
    raw_text = str(ocr_unit.get("text") or "")
    source_region = copy.deepcopy(observed.get("locator") or {})
    items = []
    if raw_text:
        # Keep the complete unmodified OCR stream available as one reading item.
        items.append(
            {
                "label": "item-1",
                "raw_text": raw_text,
                "text_runs": [{"text": raw_text, "styles": []}],
                "styled_spans": [],
                "ambiguities": [],
                "source_region": source_region,
                "item_role": "complete_region_transcription",
            }
        )
    # Tesseract's words are separate literal candidates. Their boxes are in the
    # OCR input crop coordinate system; the original source locator stays intact
    # and is never silently rewritten into source-image coordinates.
    for item_index, token in enumerate(ocr_unit.get("ocr_tokens") or [], 1):
        raw_word = str(token.get("text") or "")
        if not raw_word:
            continue
        word_region = copy.deepcopy(source_region)
        word_region.update(
            {
                "ocr_token_index": item_index,
                "ocr_input_bbox": copy.deepcopy(token.get("bbox")),
                "ocr_input_bbox_format": token.get("bbox_format", "xyxy"),
                "ocr_input_coordinate_space": token.get("coordinate_space", "ocr_input_pixels"),
                "ocr_input_bbox_raw": copy.deepcopy(token.get("bbox_raw")),
                "ocr_input_bbox_raw_format": token.get("bbox_raw_format", "xywh"),
                "ocr_token_confidence": token.get("confidence"),
            }
        )
        items.append(
            {
                "label": f"item-word-{item_index}",
                "raw_text": raw_word,
                "text_runs": [{"text": raw_word, "styles": []}],
                "styled_spans": [],
                "ambiguities": [],
                "source_region": word_region,
                "item_role": "ocr_word",
            }
        )
    return {
        "items": items,
        "uncertainties": [
            {
                "kind": "annotation",
                "reason": "Local OCR is auxiliary evidence; verify every symbol against the original pixels before scientific use.",
            }
        ],
        "response_ref": ocr_unit.get("provider_call_id"),
        "role": "local_tesseract",
        "model": None,
        "model_metadata": {
            "engine": ocr_unit.get("ocr_engine"),
            "engine_version": ocr_unit.get("ocr_engine_version"),
            "language": language,
            "psm": psm,
            "verification_status": ocr_unit.get("verification_status", "unresolved"),
        },
        "ocr_derived": True,
        "ocr_unit_id": ocr_unit.get("unit_id"),
        "ocr_engine": ocr_unit.get("ocr_engine"),
        "ocr_engine_version": ocr_unit.get("ocr_engine_version"),
        "ocr_preflight": copy.deepcopy(getattr(provider, "preflight_result", {})),
        "ocr_tokens": copy.deepcopy(ocr_unit.get("ocr_tokens") or []),
        "ocr_token_coordinate_space": ocr_unit.get(
            "ocr_token_coordinate_space", "ocr_input_pixels"
        ),
        "ocr_token_bbox_format": ocr_unit.get("ocr_token_bbox_format", "xyxy"),
        # The complete unit is retained in the saved transcription, but is
        # removed from the immediate model-facing response by handle().
        "ocr_unit": ocr_unit,
        "ocr_raw_response_path": (ocr_unit.get("locator") or {}).get("ocr_raw_response_path"),
        "ocr_manifest_path": (ocr_unit.get("locator") or {}).get("ocr_manifest_path"),
        "verification_status": "unresolved",
        "next_action": "Use the returned token boxes to locate candidates, then inspect the original pixels before binding a scientific field; OCR confidence is not scientific confidence.",
    }


def _read_transcription(agent, args):
    """Return a bounded view of one saved transcription.

    Transcriptions are immutable source-reading receipts. The complete OCR
    unit (including its raw TSV/token table) stays in the saved session and is
    deliberately not copied into a tool response. The planner can request
    the complete raw-text item or explicitly name the word items it needs for
    a literal binding.
    """

    transcription_id = args.get("transcription_id")
    if not isinstance(transcription_id, str) or not transcription_id:
        raise ValueError("read_transcription requires a non-empty transcription_id")
    transcription = agent.state.get("transcriptions", {}).get(transcription_id)
    if not isinstance(transcription, dict):
        raise ValueError("unknown transcription_id: " + transcription_id)

    view = args.get("view", "items")
    if view not in {"items", "full"}:
        raise ValueError("read_transcription view must be items or full")
    labels = args.get("item_labels")
    if labels is not None:
        if not isinstance(labels, list) or any(
            not isinstance(label, str) or not label for label in labels
        ):
            raise ValueError("item_labels must be a list of non-empty strings")
        if len(labels) != len(set(labels)):
            raise ValueError("item_labels must not contain duplicates")

    saved_items = transcription.get("items") or []
    by_label = {
        item.get("label"): item
        for item in saved_items
        if isinstance(item, dict) and isinstance(item.get("label"), str)
    }
    if labels is not None:
        unknown = [label for label in labels if label not in by_label]
        if unknown:
            raise ValueError("unknown transcription item label(s): " + ", ".join(unknown))
        selected = [copy.deepcopy(by_label[label]) for label in labels]
    elif view == "full":
        # A local OCR receipt has one complete raw-text item and many word
        # candidates. Full means that complete text item, never the whole
        # word/token table. Other readers may not provide such an item.
        selected = [
            copy.deepcopy(item)
            for item in saved_items
            if item.get("item_role") == "complete_region_transcription"
        ]
        if not selected:
            # Model-reader receipts may not mark one item as complete. Their
            # explicit full view is still allowed to return the saved items;
            # local OCR uses the compact complete item above to avoid replaying
            # duplicate word candidates.
            selected = copy.deepcopy(saved_items)
    else:
        # Listing labels lets the planner choose a bounded word view without
        # silently replaying all OCR text into the next model request.
        selected = []

    raw_tsv_path = transcription.get("ocr_raw_response_path")
    manifest_path = transcription.get("ocr_manifest_path")
    return {
        "transcription_id": transcription_id,
        "source_unit_id": transcription.get("source_unit_id"),
        "source_region": copy.deepcopy(transcription.get("source_region") or {}),
        "role": transcription.get("role"),
        "ocr_derived": bool(transcription.get("ocr_derived", False)),
        "verification_status": transcription.get("verification_status", "unresolved"),
        "ocr_engine": transcription.get("ocr_engine"),
        "ocr_engine_version": transcription.get("ocr_engine_version"),
        "ocr_raw_response_path": raw_tsv_path,
        "ocr_manifest_path": manifest_path,
        "raw_tsv_available": bool(raw_tsv_path),
        "item_count": len(saved_items),
        "available_item_labels": [item.get("label") for item in saved_items if item.get("label")],
        "view": view,
        "selected_item_labels": [item.get("label") for item in selected],
        "items": selected,
        "next_action": (
            "Use view=full for the complete raw-text item or pass exact item_labels for bounded word reads. "
            "The raw TSV/token table remains at ocr_raw_response_path and is not returned here."
        ),
    }


def handle(agent, name, args):
    from .literals import transcribe, compare_transcriptions

    if name == "read_transcription":
        return _read_transcription(agent, args)

    if name == "verify_literal":
        primary = agent.state["transcriptions"][args["transcription_id"]]
        observed = agent.observed([primary["source_unit_id"]])[0]
        explicit_role = args.get("reader_role")
        if explicit_role is not None:
            if explicit_role not in agent.backend.roles:
                raise ValueError(
                    "reader_role is not configured: "
                    + str(explicit_role)
                    + "; configure an independent image-capable reader first"
                )
            role = explicit_role
        else:
            # Unified deployments expose planner/visual_reader only. Do not
            # silently call one of those same roles as an "independent"
            # verifier; require a separately configured reader instead.
            role = next(
                (
                    candidate
                    for candidate in ("literal_verifier", "verifier", "second_reader")
                    if candidate in agent.backend.roles
                    and agent.backend.roles[candidate].image_input
                ),
                None,
            )
            if role is None:
                raise ValueError(
                    "literal verification is unavailable: configure an independent "
                    "image-capable role (literal_verifier, verifier, or second_reader)"
                )
        if not agent.backend.roles[role].image_input:
            raise ValueError("literal verification requires an image-capable role")
        model = getattr(agent.backend.roles[role].client, "model", None)
        primary_role = primary.get("role")
        primary_model = primary.get("model")
        if role == primary_role or (primary_model and model and primary_model == model):
            raise ValueError(
                "literal verification requires a distinct reader role and model; "
                "do not repeat the primary literal reader"
            )
        for previous in reversed(agent.state.get("literal_reviews", [])):
            secondary = agent.state["transcriptions"].get(
                previous.get("independent_transcription_id"), {}
            )
            if (
                previous["transcription_id"] == primary["transcription_id"]
                and previous.get("native_unit_id") == args.get("native_unit_id")
                and secondary.get("role") == role
                and secondary.get("model") == model
            ):
                return {
                    **previous,
                    "reused_existing_review": True,
                    "next_action": "These unchanged original pixels already have this independent reading. Resolve the saved glyph/style differences with a new region or another configured reader; repeating the same request adds no evidence.",
                }
        started = time.monotonic()
        secondary = transcribe(
            backend=agent.backend,
            budget=agent.request.budget,
            observed=observed,
            question="",
            role=role,
            blind=True,
        )
        secondary_id = _save_transcription(agent, observed, secondary)
        # Native text is compared only when the agent explicitly selects an
        # observed character span corresponding to this same bounded item.
        native = None
        native_id = args.get("native_unit_id")
        if native_id:
            source = agent.observed([native_id])[0]
            if source.get("unit_type") != "native_text":
                raise ValueError("native_unit_id must be an observed native text span")
            if not (agent.source_roots([native_id]) & agent.source_roots([observed["unit_id"]])):
                raise ValueError(
                    "native text must refer to the same original source scope; cross-source disagreements remain separate"
                )
            native = source.get("text")
        result = compare_transcriptions(primary, secondary, native_text=native)
        result.update(
            transcription_id=primary["transcription_id"],
            independent_transcription_id=secondary_id,
            native_unit_id=native_id,
            elapsed_seconds=time.monotonic() - started,
        )
        _save_literal_review(agent, observed, result)
        agent.save()
        return result

    unit = agent.unit(args["unit_id"])
    if name == "inspect_glyph":
        if unit["unit_id"] not in agent.state["observed"] or not unit.get("content_path"):
            from .tool_feedback import ToolInputError

            images = [
                item["unit_id"]
                for item in agent.state["observed"].values()
                if item.get("content_path") and item.get("asset_id") == unit["asset_id"]
            ]
            raise ToolInputError(
                "unit_id",
                args["unit_id"],
                'Use the unit.unit_id returned by render_region. See reading_guide(kind="image"). '
                + (
                    "Reuse an existing rendered image; no new render is needed."
                    if images
                    else "Render the selected source region first."
                ),
                example={"available_image_unit_ids": images},
            )
        rendered = agent.files.inspect_glyph(
            asset_id=unit["asset_id"],
            image_path=unit["content_path"],
            locator=unit["locator"],
            bbox=args.get("bbox", unit["locator"].get("bbox")),
            scale=args.get("scale", 6),
            context_pixels=args.get("context_pixels", 50),
        )
    elif unit["unit_id"] not in agent.state["observed"] or args.get("bbox") or "dpi" in args:
        loc = unit["locator"]
        rendered = agent.files.render_region(
            asset_id=unit["asset_id"],
            member_path=loc.get("member_path"),
            page=loc.get("page"),
            frame=loc.get("frame"),
            media_member=loc.get("media_member"),
            bbox=args.get("bbox"),
            dpi=args.get("dpi", 600),
        )
    else:
        rendered = None
    if rendered is not None:
        unit = agent.register(
            unit,
            "image_region",
            rendered["locator"],
            content_path=rendered["crop_path"],
            text=rendered.get("text", ""),
            native_spans=rendered.get("native_spans", []),
            context_binding=unit.get("context_binding"),
        )
        if args.get("engine") != "local_tesseract":
            agent.show_image(unit)
    if not unit.get("content_path"):
        raise ValueError("literal reading requires original image pixels")
    if name == "inspect_glyph":
        agent.save()
        return {
            "unit": unit,
            "native_spans": rendered.get("native_spans", []),
            "native_text_policy": rendered.get("native_text_policy"),
            "instruction": "Inspect the attached original region. Native spans are separate evidence, not corrected visual text. Choose transcribe_region for a literal read; only then interpret using caption or native data.",
        }
    if unit["locator"].get("glyph_focus_bbox"):
        # Keep the exact target and its original neighborhood as separate
        # views. The context view must not turn adjacent cells into targets.
        context_unit = unit
        loc = unit["locator"]
        target = agent.files.render_region(
            asset_id=unit["asset_id"],
            member_path=loc.get("member_path"),
            page=loc.get("page"),
            frame=loc.get("frame"),
            media_member=loc.get("media_member"),
            bbox=loc["glyph_focus_bbox"],
            dpi=loc.get("render_dpi", 600),
        )
        unit = agent.register(
            context_unit,
            "image_region",
            target["locator"],
            content_path=target["crop_path"],
            text=target.get("text", ""),
            context_image_path=context_unit["content_path"],
            context_source_region=context_unit["locator"],
        )
        if args.get("engine") != "local_tesseract":
            agent.show_image(unit)
    if name == "transcribe_region" and args.get("engine") == "local_tesseract":
        started = time.monotonic()
        result = _local_tesseract_transcription(agent, unit, args)
        result["elapsed_seconds"] = time.monotonic() - started
        # Persist the complete OCR unit (including raw TSV and token evidence)
        # once. The model-facing response keeps only the compact token list and
        # item references, avoiding a second nested copy of the same payload.
        stored_result = copy.deepcopy(result)
        stored_result.pop("ocr_tokens", None)
        transcription_id = _save_transcription(agent, unit, stored_result)
        result["transcription_id"] = transcription_id
        result.pop("ocr_unit", None)
        # Word items carry the small literal bbox needed for binding. Keep the
        # complete token table only inside the saved OCR unit; returning it here
        # would repeat every word and confidence alongside those items.
        result.pop("ocr_tokens", None)
        agent.save()
        return result
    role = args.get("reader_role", "planner")
    if not agent.backend.roles[role].image_input:
        raise ValueError("literal transcription requires an image-capable role")
    started = time.monotonic()
    result = transcribe(
        backend=agent.backend,
        budget=agent.request.budget,
        observed=unit,
        question=args["question"],
        role=role,
    )
    result["elapsed_seconds"] = time.monotonic() - started
    _save_transcription(agent, unit, result)
    agent.save()
    return result


def _save_literal_review(agent, observed, result):
    result["source_unit_id"] = observed["unit_id"]
    receipt_fields = {
        "transcription_id",
        "independent_transcription_id",
        "elapsed_seconds",
    }
    comparison = {key: value for key, value in result.items() if key not in receipt_fields}
    reviews = agent.state["literal_reviews"]
    if not any(
        {key: value for key, value in previous.items() if key not in receipt_fields} == comparison
        for previous in reviews
    ):
        agent._mark_semantic_progress()
    reviews.append(result)


def _save_transcription(agent, observed, value):
    semantic_fields = (
        "items",
        "uncertainties",
        "requested_regions",
        "ocr_unit",
        "ocr_tokens",
    )
    has_scientific_content = any(value.get(key) for key in semantic_fields)
    already_saved = any(
        previous.get("source_unit_id") == observed["unit_id"]
        and previous.get("source_region") == observed.get("locator")
        and all(previous.get(key) == value.get(key) for key in semantic_fields)
        for previous in agent.state["transcriptions"].values()
    )
    uid = (
        agent.request.scope.article_id
        + "::transcription::"
        + str(len(agent.state["transcriptions"]) + 1)
    )
    value.update(
        transcription_id=uid,
        source_unit_id=observed["unit_id"],
        source_region=copy.deepcopy(observed["locator"]),
    )
    agent.state["transcriptions"][uid] = copy.deepcopy(value)
    if has_scientific_content and not already_saved:
        agent._mark_semantic_progress()
    return uid


def field_root(path):
    return (
        path[1:].split("/")[0].replace("~1", "/").replace("~0", "~")
        if path.startswith("/")
        else path
    )


def _field_value(fields, path):
    if not path.startswith("/"):
        return fields[path]
    current = fields
    for encoded in path[1:].split("/"):
        token = encoded.replace("~1", "/").replace("~0", "~")
        current = current[int(token)] if isinstance(current, list) else current[token]
    return current


def validate_field_paths(fields, paths):
    for path in paths:
        if not isinstance(path, str) or not isinstance(_field_value(fields, path), str):
            raise ValueError("A symbol-sensitive path must identify one string scalar")


def validate_transcription_references(state, records):
    """Validate literal transcription IDs before processing any batch records."""
    from .tool_feedback import UnknownTranscriptionReference

    transcriptions = state.get("transcriptions") or {}
    observed = state.get("observed") or {}
    invalid = []
    if not isinstance(records, list):
        return
    for record_index, record in enumerate(records):
        if not isinstance(record, dict):
            continue
        literal_refs = record.get("literal_refs") or {}
        if not isinstance(literal_refs, dict):
            continue
        for field, binding in literal_refs.items():
            if not isinstance(binding, dict):
                continue
            transcription_id = binding.get("transcription_id")
            if isinstance(transcription_id, str) and transcription_id in transcriptions:
                continue
            is_source_evidence = isinstance(transcription_id, str) and transcription_id in observed
            invalid.append(
                {
                    "record_index": record_index,
                    "record_id": record.get("observation_id"),
                    "field": str(field),
                    "current_value": transcription_id,
                    "reference_kind": (
                        "saved_source_evidence_not_transcription"
                        if is_source_evidence
                        else "not_a_saved_transcription"
                    ),
                    "available_transcription_count": len(transcriptions),
                }
            )
    if invalid:
        raise UnknownTranscriptionReference(invalid)


def bind_fields(state, prior, incoming, fields):
    """Raw text is resolved from saved transcription, never supplied/rewritten by the planner."""

    def path_key(key):
        return field_root(key) if key.startswith("/") and key.count("/") == 1 else key

    refs = {path_key(k): copy.deepcopy(v) for k, v in prior.get("literal_refs", {}).items()}
    literals = {path_key(k): copy.deepcopy(v) for k, v in prior.get("literal_fields", {}).items()}
    supplied = {path_key(k): v for k, v in (incoming.get("literal_refs") or {}).items()}
    validate_transcription_references(state, [incoming])
    for field, binding in supplied.items():
        if not isinstance(binding, dict):
            raise ValueError("literal_refs must map a saved field to a transcription item")
        transcription = state["transcriptions"].get(binding["transcription_id"])
        matches = [x for x in transcription["items"] if x["label"] == binding["item_label"]]
        if len(matches) != 1:
            raise ValueError("literal item label must identify one saved item")
        item = matches[0]
        if _field_value(fields, field) != item["raw_text"]:
            raise ValueError(
                "A literal-bound fields value must equal raw_text exactly. Store an interpreted value separately in literal_refs.normalized_value; never replace raw text."
            )
        interpretation_ids = binding.get("interpretation_evidence_ids", [])
        if set(interpretation_ids) - state["observed"].keys():
            raise ValueError("interpretation requires observed evidence IDs")
        if "normalized_value" in binding and binding["normalized_value"] != item["raw_text"]:
            if not interpretation_ids or not binding.get("interpretation_note"):
                raise ValueError("An interpreted value requires its source context and explanation")
        refs[field] = copy.deepcopy(binding)
        literals[field] = {
            "raw_value": item["raw_text"],
            # Reading origin is separate from experimental/source support.
            # Preserve it downstream instead of treating OCR as native text.
            "ocr_derived": bool(transcription.get("ocr_derived", False)),
            "reading_engine": transcription.get("ocr_engine") or transcription.get("role"),
            "reading_engine_version": transcription.get("ocr_engine_version"),
            "character_verification_status": transcription.get("verification_status", "unresolved"),
            "ocr_raw_response_path": transcription.get("ocr_raw_response_path"),
            "styled_spans": copy.deepcopy(item["styled_spans"]),
            "ambiguities": copy.deepcopy(item["ambiguities"]),
            "source_region": copy.deepcopy(item["source_region"]),
            "transcription_id": binding["transcription_id"],
            "item_label": binding["item_label"],
            "normalized_value": copy.deepcopy(binding.get("normalized_value")),
            "interpretation_evidence_ids": list(interpretation_ids),
            "interpretation_note": binding.get("interpretation_note"),
        }
    for field, item in literals.items():
        if _field_value(fields, field) != item["raw_value"]:
            raise ValueError(
                "Changing a literal-bound field requires a new saved transcription binding; previous raw observations remain immutable"
            )
    sensitive = list(
        dict.fromkeys(
            path_key(k)
            for k in [
                *prior.get("symbol_sensitive_fields", []),
                *incoming.get("symbol_sensitive_fields", []),
                *refs,
            ]
        )
    )
    return {
        "literal_refs": refs,
        "literal_fields": literals,
        "symbol_sensitive_fields": sensitive,
    }


def literal_quality(record, state):
    """Gate actual value uncertainty; typography alone is local annotation metadata."""
    checks = {}
    for field, binding in record.get("literal_refs", {}).items():
        primary = state["transcriptions"][binding["transcription_id"]]
        item = next(x for x in primary["items"] if x["label"] == binding["item_label"])
        value_issues, annotation_issues, resolved_format_issues = [], [], []
        receipt = record.get("normalized_fields", {}).get(field)

        def add_uncertainties(values, raw_text=None):
            raw_text = item["raw_text"] if raw_text is None else raw_text
            for issue in values:
                candidates = issue.get("candidates", []) if isinstance(issue, dict) else []
                if (
                    receipt
                    and receipt.get("raw_text") == item["raw_text"]
                    and isinstance(issue, dict)
                    and issue.get("kind") == "glyph"
                    and issue.get("character_range") == [0, len(raw_text)]
                    and len(candidates) >= 2
                    and raw_text in candidates
                    and all(isinstance(value, str) for value in candidates)
                ):
                    from .normalization import compare_literals

                    request = receipt["normalization_input"]
                    base = {
                        "raw_text": item["raw_text"],
                        "field_type": request["field_type"],
                        "annotations": request["annotations"],
                    }
                    comparisons = [
                        compare_literals(
                            base,
                            {**base, "raw_text": candidate},
                            rules=request["rules"],
                        )
                        for candidate in candidates
                    ]
                    if all(result["equivalent"] for result in comparisons):
                        resolved_format_issues.append(
                            {
                                "issue": copy.deepcopy(issue),
                                "normalization_id": receipt.get("normalization_id"),
                                "rules": request["rules"],
                            }
                        )
                        continue
                (
                    annotation_issues
                    if isinstance(issue, dict) and issue.get("kind") in {"style", "annotation"}
                    else value_issues
                ).append(issue)

        add_uncertainties(item.get("ambiguities", []))
        add_uncertainties(
            [
                x
                for x in primary.get("uncertainties", [])
                if not isinstance(x, dict)
                or not x.get("item_label")
                or x["item_label"] == item["label"]
            ]
        )
        reviews = [
            r
            for r in state.get("literal_reviews", [])
            if r["transcription_id"] == binding["transcription_id"]
        ]
        confidence = "single_literal_reading"
        if reviews:
            latest = reviews[-1]
            selected = next(
                (
                    x
                    for x in latest.get("items", [])
                    if (x.get("primary") or {}).get("label") == item["label"]
                ),
                None,
            )
            if selected is None or not selected.get("secondary"):
                value_issues.append(
                    {
                        "reason": "comparison_scope_unresolved",
                        "review": latest.get("unresolved", []),
                    }
                )
            else:
                secondary = selected["secondary"]
                equivalent = item["raw_text"] == secondary["raw_text"]
                receipt = record.get("normalized_fields", {}).get(field)
                if receipt and receipt.get("raw_text") == item["raw_text"]:
                    from .normalization import compare_literals

                    request = receipt["normalization_input"]
                    compared = compare_literals(
                        {
                            "raw_text": item["raw_text"],
                            "field_type": request["field_type"],
                            "styled_spans": item.get("styled_spans", []),
                            "annotations": request["annotations"],
                        },
                        {
                            "raw_text": secondary["raw_text"],
                            "field_type": request["field_type"],
                            "styled_spans": secondary.get("styled_spans", []),
                            "annotations": request["annotations"],
                        },
                        rules=request["rules"],
                    )
                    equivalent = compared["equivalent"]
                    annotation_issues.extend(compared["annotation_issues"])
                if not equivalent:
                    value_issues.append(
                        {
                            "reason": "character_disagreement",
                            "primary": item["raw_text"],
                            "secondary": secondary["raw_text"],
                            "differences": selected.get("character_differences", []),
                        }
                    )
                add_uncertainties(secondary.get("ambiguities", []), secondary["raw_text"])
                add_uncertainties(
                    [
                        x
                        for x in latest.get("secondary_uncertainties", [])
                        if not isinstance(x, dict)
                        or not x.get("item_label")
                        or x["item_label"] == secondary["label"]
                    ]
                )
                if selected.get("style_differences"):
                    annotation_issues.append(
                        {
                            "reason": "style_disagreement",
                            "differences": selected["style_differences"],
                        }
                    )
                conflicts = [
                    x
                    for x in (latest.get("native_text") or {}).get("conflicts", [])
                    if x.get("key") == selected.get("key")
                ]
                for conflict in conflicts:
                    native_text = (latest.get("native_text") or {}).get("text")
                    if isinstance(native_text, dict):
                        native_text = native_text.get(item["label"])
                    if receipt and isinstance(native_text, str):
                        native_compare = compare_literals(
                            {
                                "raw_text": item["raw_text"],
                                "field_type": request["field_type"],
                                "styled_spans": item.get("styled_spans", []),
                                "annotations": request["annotations"],
                            },
                            {
                                "raw_text": native_text,
                                "field_type": request["field_type"],
                                "annotations": request["annotations"],
                            },
                            rules=request["rules"],
                        )
                        if native_compare["equivalent"]:
                            annotation_issues.extend(native_compare["annotation_issues"])
                            continue
                    value_issues.append(conflict)
                confidence = "independent_characters_agree" if not value_issues else "unresolved"
        checks[field] = {
            "status": "unresolved" if value_issues else "pass",
            "reason": "literal_value_uncertainty" if value_issues else "literal_value_supported",
            "confidence": confidence,
            "value_issues": value_issues,
            "annotation_issues": annotation_issues,
            "resolved_format_issues": resolved_format_issues,
            "transcription_id": binding["transcription_id"],
        }
        if value_issues:
            checks[field]["next_action"] = (
                "Check whether an explicitly applicable normalization rule proves format equivalence; otherwise inspect the affected glyph/source or leave this value unresolved. Do not guess characters or block unrelated values."
            )
    return checks


# Advisory field hints help the agent locate scientific strings; they do not
# require a transcription receipt or a second model reading.
VISUAL_LITERAL_FIELDS = frozenset(
    {"cdr3_alpha", "cdr3_beta", "peptide", "mutation", "tcr_id", "clonotype", "mhc"}
)


def visual_sensitive_paths(fields):
    paths = []

    def visit(value, path, field_name=None):
        if isinstance(value, dict):
            for key, child in value.items():
                token = str(key).replace("~", "~0").replace("/", "~1")
                visit(child, path + "/" + token, str(key).lower())
        elif isinstance(value, list):
            for index, child in enumerate(value):
                visit(child, path + "/" + str(index), field_name)
        elif isinstance(value, str) and value and field_name in VISUAL_LITERAL_FIELDS:
            paths.append(field_root(path) if path.count("/") == 1 else path)

    visit(fields, "")
    return paths
