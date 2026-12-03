"""Extract from material notes together with their original source receipts."""

from __future__ import annotations
from copy import deepcopy
import json
import re
from .contracts import ContentBlock, ModelRequest
from .reading_batches import is_original_source_read, original_source_reads


_LEGACY_EVIDENCE_IDS_ARRAY_ERROR = "Each new field requires evidence_ids as a JSON array; existing revision fields may preserve their saved references."


def _legacy_validation_feedback(validation_error):
    """Convert only the known pre-structured evidence_ids error into repair feedback."""
    if validation_error != _LEGACY_EVIDENCE_IDS_ARRAY_ERROR:
        return None
    return {
        "field": "evidence_ids",
        "schema_path": "evidence_ids",
        "current_value": None,
        "expected": _LEGACY_EVIDENCE_IDS_ARRAY_ERROR,
        "record_id": None,
        "example": ["<saved_observation_id>"],
        "reusable": (
            "The saved records and source receipts are unchanged; repair only the evidence_ids JSON shape."
        ),
    }


def _ordered_ids(*groups):
    """Flatten evidence ID groups without losing their first-seen order."""
    result = []
    for group in groups:
        if isinstance(group, str):
            group = [group]
        if not isinstance(group, (list, tuple)):
            continue
        for evidence_id in group:
            if isinstance(evidence_id, str) and evidence_id and evidence_id not in result:
                result.append(evidence_id)
    return result


def _saved_batch_result(agent, record_ids, *, base=None, **extra):
    """Build a compact extraction receipt without a per-record admission review."""
    result = deepcopy(base) if isinstance(base, dict) else {}
    result["record_ids"] = _ordered_ids(record_ids)
    result.update(extra)
    result.pop("prefilter_feedback", None)
    return result


def _batch_evidence_groups(document, batch_event):
    """Separate this batch's reads from explicitly selected earlier context."""
    document_ids = _ordered_ids(document.get("evidence_ids", []))
    explicit_new = batch_event.get("new_source_evidence_ids")
    if explicit_new is not None:
        new_ids = _ordered_ids(explicit_new)
    elif batch_event.get("evidence_ids") is not None:
        # Reading-batch events identify only the source receipts consolidated now.
        new_ids = _ordered_ids(batch_event.get("evidence_ids"))
    elif batch_event.get("source_evidence_ids") is not None:
        # Legacy direct callers used this field as their selected source set.
        new_ids = _ordered_ids(batch_event.get("source_evidence_ids"))
    else:
        new_ids = list(document_ids)

    explicit_context = batch_event.get("context_source_evidence_ids")
    if explicit_context is not None:
        context_ids = _ordered_ids(explicit_context)
    elif document.get("context_source_evidence_ids") is not None:
        context_ids = _ordered_ids(document.get("context_source_evidence_ids"))
    else:
        # Compatibility for saved documents written before context IDs were
        # explicit. New documents persist even an empty array and never take
        # this cumulative-history fallback.
        new_set = set(new_ids)
        context_ids = [evidence_id for evidence_id in document_ids if evidence_id not in new_set]

    context_ids = [evidence_id for evidence_id in context_ids if evidence_id not in set(new_ids)]
    return new_ids, context_ids, _ordered_ids(new_ids, context_ids)


_IDENTITY_FIELD_RE = re.compile(
    r"(?:cdr\d|sequence|clone|clonotype|tcr|receptor|junction|"
    r"(?:alpha|beta|gamma|delta)_chain)",
    re.IGNORECASE,
)
_ROW_CELL_XPATH = re.compile(
    r"^(?P<row>.+/table\[\d+\]/tbody\[\d+\]/tr\[\d+\])/(?:td|th)\[\d+\](?:/.*)?$"
)
_ROW_DISPOSITION_STATES = {
    "saved_new",
    "enriched_existing",
    "already_covered",
    "insufficient_required_evidence",
    "non_data",
    "non_target_data",
}
_NON_DATA_REASON_CODES = {
    "header_or_repeated_header",
    "caption_or_footnote",
    "blank_or_formatting",
    "not_scientific_data",
}
_NON_TARGET_REASON_CODES = {
    "aggregate_only_summary_statistic",
    "background_or_method_context",
    "outside_selected_trainer_scope",
}


def _identity_field_values(fields, field_mapping=None):
    """Return scalar values from generic sequence/clone identity fields."""
    if not isinstance(fields, dict):
        return {}
    field_mapping = field_mapping if isinstance(field_mapping, dict) else {}
    values = {}
    for field, value in fields.items():
        mapping = field_mapping.get(field)
        names = [field]
        if isinstance(mapping, dict):
            names.extend((mapping.get("canonical"), mapping.get("raw_key")))
        if not any(isinstance(name, str) and _IDENTITY_FIELD_RE.search(name) for name in names):
            continue
        if value is None or isinstance(value, (dict, list, tuple, set)):
            continue
        text = str(value).strip()
        minimum = (
            2
            if any(
                isinstance(name, str) and re.search(r"clone|clonotype", name, re.IGNORECASE)
                for name in names
            )
            else 4
        )
        if len(text) >= minimum:
            values[field] = text
    return values


def _row_identity_field_values(fields, field_mapping=None):
    """Return exact scalar identity tokens, including nested nucleotide-variant lists."""
    if not isinstance(fields, dict):
        return {}
    field_mapping = field_mapping if isinstance(field_mapping, dict) else {}
    values = {}

    def scalar_strings(value):
        if isinstance(value, str):
            text = value.strip()
            if text:
                yield text
        elif isinstance(value, (list, tuple)):
            for child in value:
                yield from scalar_strings(child)

    for field, value in fields.items():
        mapping = field_mapping.get(field)
        names = [field]
        if isinstance(mapping, dict):
            names.extend((mapping.get("canonical"), mapping.get("raw_key")))
        is_identity = any(
            isinstance(name, str)
            and (
                _IDENTITY_FIELD_RE.search(name)
                or re.search(r"nucleotide.*variant|variant.*nucleotide", name, re.IGNORECASE)
            )
            for name in names
        )
        if not is_identity:
            continue
        text_values = list(dict.fromkeys(scalar_strings(value)))
        minimum = (
            2
            if any(
                isinstance(name, str) and re.search(r"clone|clonotype", name, re.IGNORECASE)
                for name in names
            )
            else 4
        )
        text_values = [text for text in text_values if len(text) >= minimum]
        if text_values:
            values[field] = text_values
    return values


def _contains_exact_field_value(source_text, value):
    if not isinstance(source_text, str) or not source_text:
        return False
    pattern = rf"(?<![A-Za-z0-9]){re.escape(value)}(?![A-Za-z0-9])"
    return re.search(pattern, source_text) is not None


def _existing_record_views(records, evidence_ids, source_reads=None):
    """Expose only directly cited or exact-identity-matched saved records."""
    requested = set(evidence_ids)
    source_texts = [read.get("text", "") for read in (source_reads or []) if isinstance(read, dict)]
    existing = []
    for record_id, record in records.items():
        source = record.get("source", {})
        source_ids = source.get("evidence_ids", [])
        field_ids = source.get("field_evidence_ids", {})
        referenced_ids = [*source_ids]
        referenced_ids.extend(
            evidence_id
            for refs in field_ids.values()
            for evidence_id in (refs if isinstance(refs, (list, tuple)) else [refs])
        )
        identity_values = _identity_field_values(record.get("fields"), record.get("field_mapping"))
        identity_match = any(
            _contains_exact_field_value(source_text, value)
            for source_text in source_texts
            for value in identity_values.values()
        )
        if not requested.intersection(referenced_ids) and not identity_match:
            continue
        view = {
            "observation_id": record_id,
            "fields": deepcopy(record.get("fields")),
            "field_mapping": deepcopy(record.get("field_mapping")),
            "source_evidence_ids": deepcopy(source_ids),
            "field_evidence_ids": deepcopy(field_ids),
        }
        if "semantic_evidence" in record:
            view["semantic_evidence"] = deepcopy(record["semantic_evidence"])
        existing.append(view)
    return existing


def _compact_semantic_locator_index(records):
    """Move repeated semantic-claim locators into one exact, de-duplicated index."""
    locator_index = {}
    locator_catalog = []
    for record in records:
        claims = record.get("semantic_evidence")
        if not isinstance(claims, list):
            continue
        for claim in claims:
            if not isinstance(claim, dict) or "source_locators" not in claim:
                continue
            locators = claim.get("source_locators")
            if not isinstance(locators, list):
                # Preserve malformed or legacy declarations verbatim; do not
                # silently reinterpret their scientific provenance.
                continue
            indices = []
            for locator in locators:
                key = json.dumps(locator, ensure_ascii=False, sort_keys=True, default=str)
                index = locator_index.get(key)
                if index is None:
                    index = len(locator_catalog)
                    locator_index[key] = index
                    locator_catalog.append(deepcopy(locator))
                indices.append(index)
            claim.pop("source_locators")
            claim["source_locator_indices"] = indices
    return locator_catalog


def _model_response_format_feedback(exc, batch_id, calls):
    """Project safe parse-location feedback for a returned, unexecuted tool call."""
    from connectors.chat_json_client import ChatJsonResponseError

    if not isinstance(exc, ChatJsonResponseError):
        return None
    call = calls[-1] if calls and isinstance(calls[-1], dict) else {}
    evidence = call.get("evidence") or getattr(exc, "evidence", {}) or {}
    code = getattr(exc, "code", None) or evidence.get("error_code")
    if code != "NOT_JSON":
        return None
    body = evidence.get("raw_response_body")
    choices = body.get("choices") if isinstance(body, dict) else None
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        return None
    choice = choices[0]
    finish_reason = evidence.get("finish_reason") or choice.get("finish_reason")
    if finish_reason == "length":
        return None
    message = choice.get("message")
    if not isinstance(message, dict):
        return None
    tool_calls = message.get("tool_calls")
    if not isinstance(tool_calls, list):
        return None
    invalid_arguments = []
    for index, tool_call in enumerate(tool_calls):
        if not isinstance(tool_call, dict):
            continue
        function = tool_call.get("function")
        if not isinstance(function, dict):
            continue
        name = function.get("name")
        arguments = function.get("arguments")
        if name not in {"record_facts", "defer_extraction", "complete_without_changes"}:
            continue
        if not isinstance(arguments, str):
            continue
        try:
            json.loads(arguments)
        except json.JSONDecodeError as parse_error:
            invalid_arguments.append(
                {
                    "tool_name": name,
                    "tool_call_index": index,
                    "parameter": "function.arguments",
                    "json_error": {
                        "message": parse_error.msg[:120],
                        "position": parse_error.pos,
                        "line": parse_error.lineno,
                        "column": parse_error.colno,
                    },
                }
            )
    if not invalid_arguments:
        return None
    return {
        "status": "model_response_not_executed",
        "response_returned": True,
        "tool_actions_executed": False,
        "batch_id": batch_id,
        "call_id": call.get("call_id"),
        "error_type": type(exc).__name__,
        "error_code": "NOT_JSON",
        "finish_reason": finish_reason,
        "invalid_tool_arguments": invalid_arguments,
        "instruction": (
            "The provider returned this response, but the host did not execute its tool actions. "
            "Repair only the listed function.arguments JSON for this extraction batch using the "
            "same supplied source evidence. Preserve supported values and do not reread sources "
            "to fix output syntax."
        ),
    }


def _update_batch_handoff(agent, event, record_ids_before):
    """Persist a compact, current extraction outcome for the next planner turn."""
    handoff = agent.state.setdefault("reading_batch_handoff", {})
    handoff["extraction"] = deepcopy(event)
    completion = {
        "batch_id": event.get("batch_id"),
        "status": event.get("status"),
        "new_source_evidence_ids": deepcopy(event.get("new_source_evidence_ids", [])),
        "context_source_evidence_ids": deepcopy(event.get("context_source_evidence_ids", [])),
    }
    result = event.get("result") or {}
    status = event.get("status")
    if event.get("model_response_feedback"):
        completion["model_response_feedback"] = deepcopy(event["model_response_feedback"])
    if status == "saved":
        record_ids = _ordered_ids(result.get("record_ids", []))
        new_record_ids = [rid for rid in record_ids if rid not in record_ids_before]
        revised_record_ids = [rid for rid in record_ids if rid in record_ids_before]
        records = []
        for record_id in record_ids:
            record = agent.state.get("records", {}).get(record_id, {})
            fields = record.get("fields") or {}
            identity_fields = _identity_field_values(fields, record.get("field_mapping"))
            field_evidence = (record.get("source") or {}).get("field_evidence_ids") or {}
            identity_evidence = {
                field: deepcopy(field_evidence[field])
                for field in identity_fields
                if field in field_evidence
            }
            records.append(
                {
                    "record_id": record_id,
                    "identity_fields": identity_fields,
                    "identity_field_evidence_ids": identity_evidence,
                }
            )
        completion.update(
            {
                "new_record_ids": new_record_ids,
                "revised_record_ids": revised_record_ids,
                "records": records,
            }
        )
        prior_failure_feedback = event.get("prior_failure_feedback") or []
        repair_pending = bool(result.get("repair_error_type"))
        if prior_failure_feedback and not repair_pending:
            completion["resolved_prior_attempt_error_count"] = len(prior_failure_feedback)
        if repair_pending:
            validation_note = (
                "A tool repair remains unresolved; already-saved records are preserved. "
            )
        elif prior_failure_feedback:
            validation_note = (
                "Validation errors from earlier attempts of this extraction batch were resolved before "
                "this save. "
            )
        else:
            validation_note = ""
        handoff["instruction"] = (
            f"Extraction batch {event.get('batch_id')} was accepted by the host with status saved. "
            f"New records: {', '.join(new_record_ids) or 'none'}; revised records: "
            f"{', '.join(revised_record_ids) or 'none'}. The latest_batch_completion receipt "
            "lists their exact sequence/clone identity fields and source IDs. Do not resubmit "
            f"these saved declarations. {validation_note}This receipt does not resolve unrelated "
            "earlier tool failures. Continue only if another task-relevant fact is missing."
        )
    elif status == "completed_no_changes":
        completion["reason"] = result.get("reason")
        completion["evidence_ids"] = deepcopy(result.get("evidence_ids", []))
        handoff["instruction"] = (
            f"Extraction batch {event.get('batch_id')} completed with no new or corrected records. "
            "This records only the current extraction batch. Reuse its saved evidence; "
            "no per-source registration is needed. Continue only if a task-relevant fact is missing."
        )
    elif status == "needs_context":
        completion["reason"] = result.get("reason")
        completion["missing_context"] = deepcopy(result.get("missing_context", []))
        handoff["instruction"] = (
            f"Extraction batch {event.get('batch_id')} needs context and is not complete. "
            "Read the exact missing context listed in latest_batch_completion, then resume this "
            "batch; do not repeat the same extraction with unchanged inputs."
        )
    elif status == "failed":
        completion["error_type"] = event.get("error_type")
        if event.get("validation_error"):
            completion["validation_error"] = event["validation_error"]
        if event.get("validation_feedback"):
            completion["validation_feedback"] = deepcopy(event["validation_feedback"])
        handoff["instruction"] = (
            f"Extraction batch {event.get('batch_id')} failed before a completed save. "
            "Use the current error details in latest_batch_completion to repair or choose a "
            "supported next action; do not claim this batch is complete."
        )
        if event.get("model_response_feedback"):
            handoff["instruction"] += (
                " The provider response was returned but its tool action was not executed; "
                "repair the exact function.arguments syntax identified in model_response_feedback "
                "using the same source evidence, without rereading."
            )
    else:
        completion["reason"] = event.get("reason")
        completion["requested_evidence_ids"] = deepcopy(event.get("requested_evidence_ids", []))
        handoff["instruction"] = (
            f"Extraction batch {event.get('batch_id')} did not execute because no original "
            "source read was available. Read the listed source IDs or report the concrete gap; "
            "do not treat this batch as complete."
        )
    handoff["latest_batch_completion"] = completion


def prepare_resume_batch_extraction_retries(agent):
    """Group unresolved same-asset batches for one reuse of their latest saved note."""
    reading_events = {}
    reading_order = {}
    for index, event in enumerate(agent.state.get("reading_batches", {}).get("events", [])):
        if isinstance(event, dict) and event.get("batch_id") is not None:
            reading_events[event["batch_id"]] = event
            reading_order[event["batch_id"]] = index

    extraction_status = {}
    extraction_events = agent.state.get("batch_extractions", [])
    for index, event in enumerate(extraction_events):
        if not isinstance(event, dict) or event.get("batch_id") is None:
            continue
        targets = event.get("retry_of_batch_ids") or [event["batch_id"]]
        for target in targets:
            extraction_status[target] = (index, event)

    pending_by_asset = {}
    for batch_id, (index, event) in extraction_status.items():
        if event.get("status") not in {"failed", "started"}:
            continue
        reading_event = reading_events.get(batch_id)
        if not isinstance(reading_event, dict) or reading_event.get("status") != "saved":
            continue
        asset_id = reading_event.get("asset_id")
        if not asset_id:
            continue
        pending_by_asset.setdefault(asset_id, []).append(batch_id)

    handoff = agent.state.get("reading_batch_handoff") or {}
    saved_documents = agent.state.get("notebook", {}).get("materials", {})
    observed_ids = set(agent.state.get("observed", {}))
    retries = []
    for asset_id, batch_ids in pending_by_asset.items():
        batch_ids.sort(key=lambda batch_id: reading_order.get(batch_id, -1))
        document = saved_documents.get(asset_id)
        if not isinstance(document, dict) and handoff.get("batch_id") in batch_ids:
            document = handoff.get("reading_document")
        if not isinstance(document, dict):
            latest_event = extraction_status[batch_ids[-1]][1]
            document = latest_event.get("reading_document")
        if not isinstance(document, dict):
            continue

        new_evidence_ids = _ordered_ids(
            *(reading_events[batch_id].get("evidence_ids", []) for batch_id in batch_ids)
        )
        # Old extraction events predate explicit reading-batch linkage. Use
        # their saved source IDs only when the reading event has none.
        if not new_evidence_ids:
            new_evidence_ids = _ordered_ids(
                *(
                    extraction_status[batch_id][1].get("source_evidence_ids", [])
                    for batch_id in batch_ids
                )
            )
        if document.get("context_source_evidence_ids") is not None:
            context_evidence_ids = _ordered_ids(document.get("context_source_evidence_ids"))
        else:
            document_evidence_ids = _ordered_ids(document.get("evidence_ids", []))
            new_set = set(new_evidence_ids)
            context_evidence_ids = [eid for eid in document_evidence_ids if eid not in new_set]
        context_evidence_ids = [
            eid for eid in context_evidence_ids if eid not in set(new_evidence_ids)
        ]
        evidence_ids = _ordered_ids(new_evidence_ids, context_evidence_ids)
        if not evidence_ids or set(evidence_ids) - observed_ids:
            continue
        prior_feedback = []
        for batch_id in batch_ids:
            failed_event = extraction_status[batch_id][1]
            prior_feedback.extend(deepcopy(failed_event.get("prior_failure_feedback") or []))
            if failed_event.get("validation_feedback"):
                prior_feedback.append(
                    {
                        "batch_id": batch_id,
                        "feedback": deepcopy(failed_event["validation_feedback"]),
                    }
                )
            elif failed_event.get("validation_error"):
                legacy_feedback = _legacy_validation_feedback(failed_event["validation_error"])
                if legacy_feedback is not None:
                    prior_feedback.append(
                        {
                            "batch_id": batch_id,
                            "feedback": legacy_feedback,
                        }
                    )
        retries.append(
            {
                "batch_id": batch_ids[-1],
                "retry_of_batch_ids": batch_ids,
                "evidence_ids": evidence_ids,
                "new_source_evidence_ids": new_evidence_ids,
                "context_source_evidence_ids": context_evidence_ids,
                "reading_document": deepcopy(document),
                "prior_failure_feedback": prior_feedback,
            }
        )
    return retries


def _batch_extraction_budget_available(agent):
    backend = agent.backend
    calls = getattr(backend, "calls", [])
    if isinstance(calls, list):
        used = len(calls)
    elif isinstance(calls, int):
        used = calls
    else:
        used = int(getattr(backend, "physical_used", 0) or 0)

    request_limit = getattr(backend, "_request_limit", None)
    if request_limit is None:
        request_limit = agent.request.budget.max_requests
    available = None if request_limit is None else max(0, int(request_limit) - used)

    if available is not None and available <= 0:
        return False

    remaining_seconds = getattr(backend, "remaining_seconds", None)
    if callable(remaining_seconds) and remaining_seconds() <= 0:
        return False
    wall_limit = getattr(backend, "_wall_limit", None)
    if wall_limit is None:
        wall_limit = agent.request.budget.wall_seconds
    if wall_limit is not None and agent.elapsed() >= float(wall_limit):
        return False
    return True


def retry_queued_batch_extractions(agent):
    """Attempt each explicitly queued extraction at most once, leaving budget-blocked work queued."""
    queue = agent.state.get("batch_extraction_retry_queue", [])
    attempted = 0
    while queue and _batch_extraction_budget_available(agent):
        retry = queue.pop(0)
        new_ids = retry.get("new_source_evidence_ids")
        context_ids = retry.get("context_source_evidence_ids")
        if new_ids is None:
            # Recover groups for a persisted legacy queue where possible.
            reading_events = {
                event.get("batch_id"): event
                for event in agent.state.get("reading_batches", {}).get("events", [])
                if isinstance(event, dict)
            }
            batch_ids = retry.get("retry_of_batch_ids") or [retry.get("batch_id")]
            new_ids = _ordered_ids(
                *(
                    reading_events.get(batch_id, {}).get("evidence_ids", [])
                    for batch_id in batch_ids
                )
            )
            if not new_ids:
                new_ids = _ordered_ids(retry.get("evidence_ids", []))
        if context_ids is None:
            document = retry["reading_document"]
            if document.get("context_source_evidence_ids") is not None:
                context_ids = _ordered_ids(document.get("context_source_evidence_ids"))
            else:
                new_set = set(new_ids or [])
                context_ids = [
                    evidence_id
                    for evidence_id in _ordered_ids(document.get("evidence_ids", []))
                    if evidence_id not in new_set
                ]
        context_ids = [eid for eid in context_ids if eid not in set(new_ids or [])]
        requested_ids = _ordered_ids(new_ids, context_ids)
        extract_reading_batch(
            agent,
            retry["reading_document"],
            {
                "batch_id": retry["batch_id"],
                "source_evidence_ids": requested_ids,
                "new_source_evidence_ids": new_ids,
                "context_source_evidence_ids": context_ids,
                "retry_of_batch_ids": retry["retry_of_batch_ids"],
                "prior_failure_feedback": retry.get("prior_failure_feedback", []),
            },
        )
        attempted += 1
    agent.save()
    return attempted


def extract_reading_batch(agent, document, batch_event):
    new_ids, context_ids, requested_ids = _batch_evidence_groups(document, batch_event)
    observed = agent.state.get("observed", {})
    records_before = set(agent.state.get("records", {}))
    invalid_new_ids = [
        evidence_id
        for evidence_id in new_ids
        if not is_original_source_read(observed.get(evidence_id))
    ]
    invalid_context_ids = [
        evidence_id
        for evidence_id in context_ids
        if not is_original_source_read(observed.get(evidence_id))
    ]
    valid_new_ids = [eid for eid in new_ids if eid not in invalid_new_ids]
    valid_context_ids = [eid for eid in context_ids if eid not in invalid_context_ids]
    ids = _ordered_ids(valid_new_ids, valid_context_ids)
    reads = original_source_reads(agent.state, ids)
    new_source_evidence_aliases = agent.wire_ids({"new_source_evidence_ids": valid_new_ids})[
        "new_source_evidence_ids"
    ]
    # The extraction model receives both current reads and selected earlier
    # context. Surface matching saved records from that same evidence window so
    # context replay cannot make an already-extracted row look new.
    existing = _existing_record_views(agent.state.get("records", {}), ids, reads)
    existing_locator_catalog = _compact_semantic_locator_index(existing)
    definition = deepcopy(
        next(d for d in agent.definitions if d["function"]["name"] == "record_facts")
    )
    defer = {
        "type": "function",
        "function": {
            "name": "defer_extraction",
            "description": "State the specific original evidence still missing; do not invent a record.",
            "parameters": {
                "type": "object",
                "properties": {
                    "reason": {"type": "string"},
                    "missing_context": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["reason", "missing_context"],
                "additionalProperties": False,
            },
        },
    }
    complete_without_changes = {
        "type": "function",
        "function": {
            "name": "complete_without_changes",
            "description": (
                "Finish this evidence batch without changing records when its source adds no new "
                "or corrected in-scope record. This does not declare the whole paper complete. "
                "This records only the outcome of this extraction batch; source-scope notes are optional "
                "and are not needed to finish the article extraction."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "reason": {"type": "string"},
                    "evidence_ids": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["reason", "evidence_ids"],
                "additionalProperties": False,
            },
        },
    }
    if new_source_evidence_aliases:
        complete_without_changes["function"]["parameters"]["properties"]["evidence_ids"]["items"][
            "enum"
        ] = list(new_source_evidence_aliases)
        complete_without_changes["function"]["parameters"]["properties"]["evidence_ids"][
            "description"
        ] = "Cite one or more eN aliases from this batch's new_source_evidence_ids."
    extraction_tools = [definition, defer, complete_without_changes]
    event = {
        "batch_id": batch_event["batch_id"],
        "status": "started",
        "call_ids": [],
        "reading_document": deepcopy(document),
        "source_evidence_ids": list(ids),
        "new_source_evidence_ids": list(valid_new_ids),
        "context_source_evidence_ids": list(valid_context_ids),
    }
    if batch_event.get("retry_of_batch_ids"):
        event["retry_of_batch_ids"] = list(batch_event["retry_of_batch_ids"])
    if batch_event.get("retry_of_event_index") is not None:
        event["retry_of_event_index"] = batch_event["retry_of_event_index"]
    if invalid_new_ids:
        event.update(
            status="failed",
            error_type="MissingOriginalSourceRead",
            validation_error=(
                "current batch IDs are missing or are not original-source reads: "
                + ", ".join(invalid_new_ids)
            ),
            requested_evidence_ids=list(dict.fromkeys(requested_ids)),
        )
        agent.state.setdefault("batch_extractions", []).append(event)
        _update_batch_handoff(agent, event, records_before)
        agent.save()
        return event
    if invalid_context_ids:
        event.update(
            status="needs_context",
            result={
                "reason": "Selected earlier context IDs are unavailable as original-source reads.",
                "missing_context": invalid_context_ids,
            },
        )
        agent.state.setdefault("batch_extractions", []).append(event)
        _update_batch_handoff(agent, event, records_before)
        agent.save()
        return event
    if not ids:
        event.update(
            status="skipped",
            reason="no_original_source_reads",
            requested_evidence_ids=list(dict.fromkeys(requested_ids)),
        )
        agent.state.setdefault("batch_extractions", []).append(event)
        _update_batch_handoff(agent, event, records_before)
        agent.save()
        return event
    agent.state.setdefault("batch_extractions", []).append(event)
    agent.save()
    calls = getattr(agent.backend, "calls", [])
    start = len(calls) if isinstance(calls, list) else 0
    from .tool_feedback import ToolInputError

    prior_feedback = deepcopy(batch_event.get("prior_failure_feedback") or [])
    if prior_feedback:
        event["prior_failure_feedback"] = deepcopy(prior_feedback)
    last_validation_error = None
    saved_record_ids = []
    try:
        for attempt in range(2):
            if attempt and not _batch_extraction_budget_available(agent):
                if last_validation_error is not None:
                    raise last_validation_error
                break
            existing = _existing_record_views(agent.state.get("records", {}), ids, reads)
            existing_locator_catalog = _compact_semantic_locator_index(existing)
            payload_data = {
                "goal": agent.goal,
                "reading_document": deepcopy(document),
                "original_source_reads": reads,
                "existing_records": existing,
            }
            payload_data["new_source_evidence_ids"] = agent.wire_ids(
                [evidence_id for evidence_id in new_ids if evidence_id in ids], in_ids=True
            )
            payload_data["context_source_evidence_ids"] = agent.wire_ids(
                [evidence_id for evidence_id in context_ids if evidence_id in ids], in_ids=True
            )
            if existing_locator_catalog:
                payload_data["existing_record_source_locator_catalog"] = existing_locator_catalog
            payload = agent.wire_ids(payload_data)
            if prior_feedback:
                payload["prior_failure_feedback"] = agent.wire_ids(deepcopy(prior_feedback))
            system = (
                "Extract source-supported observations for the stated goal from the saved material "
                "reading document AND the original source reads below. Choose record_facts, "
                "defer_extraction, or complete_without_changes when offered. The document is "
                "orientation only: every scientific field and "
                "pairing must be supported by original reads. Link table rows to captions, headings, "
                "footnotes and methods only where scope is unambiguous. Save all currently supported "
                "in-scope records that are new or need an evidence-backed correction; do not resubmit "
                "unchanged existing records. Existing records include their saved semantic and field "
                "evidence declarations: retain them unless the supplied source reads support a concrete "
                "change. All semantic claim fields are retained exactly. Each claim's "
                "source_locator_indices refers to existing_record_source_locator_catalog; its "
                "source_unit_ids and field evidence IDs are exact wire IDs linked to the original reads. "
                "If this batch adds no new or corrected in-scope record, whether the existing "
                "record set is empty or not, choose complete_without_changes and cite one or more "
                "IDs from new_source_evidence_ids; this completes the batch only and does not close "
                "whole-paper coverage. Treat "
                "new_source_evidence_ids as reads delivered in this batch and "
                "context_source_evidence_ids as earlier source context, not as new observations merely because "
                "they are supplied again. Existing records found through those reads are supplied so unchanged "
                "observations are not resubmitted. A new caption or heading that only labels earlier rows adds "
                "no new row or pairing; if no new observation or evidence-backed correction is supported by this "
                "batch, choose complete_without_changes and cite the relevant new source ID. If a new read supports "
                "a concrete enrichment or correction of the same observation, reuse its existing observation_id. "
                "Do not add page-level scope registrations or per-row disposition reviews. Reuse saved "
                "reads and let the host retain their original source locations. Do not reread or repeat "
                "extraction just to reuse an already saved source read. "
                "Do not merge distinct observations or experiments on sequence identity alone. Use field_evidence_ids, "
                "field_mapping and semantic_evidence in the existing record_facts contract, with source-backed reasons "
                "for experimental association and labels. Preserve literal sequence strings; do not "
                "add endpoints or infer absent alpha chains, peptides, MHC or positive labels. "
                "The reading_document is explanatory only and cannot create required fields. For trainer, "
                "preserve every directly supported source observation; missing pair evidence or unresolved MHC "
                "does not prohibit saving a source-backed incomplete/auxiliary observation, and strict trainer "
                "admission remains separate. Do not make J-gene or an explicit length annotation a collection "
                "requirement where the selected profile does not require it. Do not infer associations or merge "
                "distinct source observations by CDR3 alone. If unsupported as a complete pair, preserve supported "
                "literal values and preserve missing pair evidence as unknown. For new records omit observation_id. When enriching records use only an "
                "observation_id listed in existing_records; never invent an ID. Missing optional "
                "descriptive details must not prevent saving an otherwise supported pair. Do not "
                "plan more reading when supplied originals already establish the pair."
            )
            if prior_feedback:
                system += (
                    " A prior structured tool-validation feedback is included in the payload. "
                    "Correct the indicated tool-input issue using the same original evidence; "
                    "do not alter scientific claims to satisfy formatting."
                )
            response = agent.backend.generate(
                ModelRequest(
                    role="planner",
                    stage="batch_extraction",
                    budget=agent.request.budget,
                    system=system,
                    tools=tuple(extraction_tools),
                    content=(ContentBlock("text", text=json.dumps(payload, ensure_ascii=False)),),
                )
            )
            actions = response.actions or (
                response.content.get("tool_calls", [response.content])
                if isinstance(response.content, dict)
                else []
            )
            if len(actions) != 1:
                raise ValueError("batch extraction expects one record batch or explicit deferral")
            action = agent.wire_ids(dict(actions[0]), restore=True)
            name = action.get("tool_name") or action.get("tool")
            args = action.get("arguments", action.get("args", {}))
            if isinstance(args, str):
                args = json.loads(args)

            if name == "record_facts":
                try:
                    if not isinstance(args, dict):
                        error = ToolInputError(
                            "arguments",
                            type(args).__name__,
                            "record_facts arguments must be an object containing a non-empty records array.",
                            example={
                                "records": [
                                    {"fields": {"<raw_field_name>": "<source-supported value>"}}
                                ]
                            },
                        )
                        error.feedback.update(
                            required_fields=["records"],
                            invalid_fields=["arguments"],
                        )
                        raise error
                    saved = agent.call(name, args)
                except ToolInputError as exc:
                    feedback = deepcopy(exc.feedback)
                    event["validation_feedback"] = feedback
                    prior_feedback.append(
                        {
                            "tool": "record_facts",
                            "attempt": attempt + 1,
                            "feedback": feedback,
                        }
                    )
                    event["prior_failure_feedback"] = deepcopy(prior_feedback)
                    last_validation_error = exc
                    if attempt == 0 and _batch_extraction_budget_available(agent):
                        continue
                    raise
                saved_record_ids = _ordered_ids(saved_record_ids, saved.get("record_ids", []))
                event.update(
                    status="saved",
                    result=_saved_batch_result(agent, saved_record_ids, base=saved),
                )
            elif name == "defer_extraction":
                reason = args.get("reason")
                missing_context = args.get("missing_context")
                if not isinstance(reason, str) or not reason.strip():
                    raise ValueError("defer_extraction reason must be non-empty text")
                if (
                    not isinstance(missing_context, list)
                    or not missing_context
                    or any(
                        not isinstance(item, str) or not item.strip() for item in missing_context
                    )
                ):
                    raise ValueError(
                        "defer_extraction missing_context must be a non-empty array of non-empty strings"
                    )
                if saved_record_ids:
                    event.update(
                        status="saved",
                        result=_saved_batch_result(
                            agent,
                            saved_record_ids,
                            pending_context=[item.strip() for item in missing_context],
                        ),
                    )
                else:
                    event.update(
                        status="needs_context",
                        result={
                            "reason": reason.strip(),
                            "missing_context": [item.strip() for item in missing_context],
                        },
                    )
            elif name == "complete_without_changes":
                reason = args.get("reason")
                evidence_ids = args.get("evidence_ids")
                allowed_ids = {evidence_id for evidence_id in new_ids if evidence_id in ids}
                if not isinstance(reason, str) or not reason.strip():
                    raise ValueError("complete_without_changes reason must be non-empty text")
                if (
                    not isinstance(evidence_ids, list)
                    or not evidence_ids
                    or any(not isinstance(item, str) or not item.strip() for item in evidence_ids)
                ):
                    raise ValueError(
                        "complete_without_changes evidence_ids must be a non-empty array of IDs from this batch"
                    )
                cited_ids = list(dict.fromkeys(item.strip() for item in evidence_ids))
                if not set(cited_ids).issubset(allowed_ids):
                    raise ValueError(
                        "complete_without_changes may cite only original reads delivered in this batch"
                    )
                if saved_record_ids:
                    event.update(
                        status="saved",
                        result=_saved_batch_result(agent, saved_record_ids),
                    )
                else:
                    event.update(
                        status="completed_no_changes",
                        result={"reason": reason.strip(), "evidence_ids": cited_ids},
                    )
            else:
                raise ValueError("invalid batch extraction action")
            break
    except Exception as exc:
        calls_now = getattr(agent.backend, "calls", [])
        calls_now = calls_now if isinstance(calls_now, list) else []
        response_feedback = _model_response_format_feedback(
            exc, batch_event.get("batch_id"), calls_now
        )
        if response_feedback is not None:
            event["model_response_feedback"] = response_feedback
        if saved_record_ids:
            event.update(
                status="saved",
                result=_saved_batch_result(
                    agent, saved_record_ids, repair_error_type=type(exc).__name__
                ),
            )
        else:
            event.update(status="failed", error_type=type(exc).__name__)
        if isinstance(exc, ToolInputError):
            event["validation_feedback"] = deepcopy(exc.feedback)
        elif type(exc) is ValueError:
            event["validation_error"] = str(exc)[:1000]
    finally:
        calls = getattr(agent.backend, "calls", [])
        calls = calls if isinstance(calls, list) else []
        event["call_ids"] = [c.get("call_id") for c in calls[start:]]
        event["usage"] = [dict(c.get("usage") or {}) for c in calls[start:]]
        _update_batch_handoff(agent, event, records_before)
        agent.save()
    return event
