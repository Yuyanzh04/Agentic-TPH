"""Execute reading-document consolidation at source-reading batch boundaries."""

from __future__ import annotations

import json
from collections import defaultdict
from copy import deepcopy

from .contracts import ContentBlock, ModelRequest

BATCH_SIZE = 3


def reading_batch_enabled(agent):
    """Automatic note consolidation is opt-in because it triggers extra model calls."""
    mode = str(getattr(agent, "reading_batch_mode", "direct")).strip().lower()
    if mode not in {"direct", "diagnostic"}:
        raise ValueError("reading_batch_mode must be direct or diagnostic")
    return mode == "diagnostic"


SOURCE_READ_FIELDS = (
    "unit_id",
    "parent_unit_id",
    "article_id",
    "asset_id",
    "object_id",
    "unit_type",
    "source_role",
    "evidence_kind",
    "extraction_ready",
    "original_article",
    "task_scope",
    "locator",
    "text",
    "raw_transcription",
    "raw_transcription_scope",
)


def is_original_source_read(observed):
    """Return whether an observed unit is actual source text/transcription."""
    if not isinstance(observed, dict):
        return False
    if observed.get("unit_type") == "analysis_output":
        return False
    kind = observed.get("evidence_kind")
    if isinstance(kind, str):
        marker = kind.split(";", 1)[0].strip()
        if marker in {"generated_analysis", "generated_workspace_output"}:
            return False
    return bool(observed.get("text") or observed.get("raw_transcription"))


def source_read_view(observed):
    """Project an original read with its source identity and provenance intact."""
    return {
        key: observed[key]
        for key in SOURCE_READ_FIELDS
        if key in observed and observed[key] is not None
    }


def original_source_reads(state, evidence_ids):
    """Return only original-source receipts for the requested observation IDs."""
    observed = state.get("observed", {})
    reads = []
    for evidence_id in dict.fromkeys(evidence_ids):
        unit = observed.get(evidence_id)
        if is_original_source_read(unit):
            reads.append(source_read_view(unit))
    return reads


def _has_request_budget(agent):
    backend = agent.backend
    calls = getattr(backend, "calls", [])
    used = len(calls) if isinstance(calls, list) else int(calls or 0)
    limit = getattr(backend, "_request_limit", None)
    if limit is None:
        limit = agent.request.budget.max_requests
    available = None if limit is None else int(limit) - used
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


def _not_json_tool_feedback(exc, calls):
    """Extract only the failed update_notebook arguments, never model reasoning."""
    from connectors.chat_json_client import ChatJsonResponseError

    if not isinstance(exc, ChatJsonResponseError):
        return None
    code = getattr(exc, "code", None)
    if code != "NOT_JSON":
        return None
    evidence = {}
    if calls and isinstance(calls[-1], dict):
        evidence = calls[-1].get("evidence") or {}
    if not evidence:
        evidence = getattr(exc, "evidence", {}) or {}
    body = evidence.get("raw_response_body") or {}
    choices = body.get("choices") if isinstance(body, dict) else None
    choices = choices if isinstance(choices, list) else []
    choice = choices[0] if choices and isinstance(choices[0], dict) else {}
    finish_reason = evidence.get("finish_reason") or choice.get("finish_reason")
    if finish_reason == "length":
        return None
    message = choice.get("message") or {}
    tool_calls = message.get("tool_calls") or []
    if len(tool_calls) != 1 or not isinstance(tool_calls[0], dict):
        return None
    function = tool_calls[0].get("function") or {}
    if function.get("name") != "update_notebook":
        return None
    arguments = function.get("arguments")
    if isinstance(arguments, dict):
        arguments = json.dumps(arguments, ensure_ascii=False)
    if not isinstance(arguments, str):
        return None
    return {
        "code": "NOT_JSON",
        "finish_reason": finish_reason,
        "tool_calls": [{"name": "update_notebook", "arguments": arguments}],
    }


def consolidate_reading_batch(agent, *, flush=False):
    """Write a source-addressed working document; never manufacture observations."""
    state = agent.state

    def journal():
        calls = getattr(agent.backend, "calls", [])
        return calls if isinstance(calls, list) else []

    limit = getattr(agent.backend, "_request_limit", None)
    if limit is None:
        limit = agent.request.budget.max_requests
    available = None if limit is None else limit - len(journal())
    remaining_seconds = getattr(agent.backend, "remaining_seconds", None)
    if (available is not None and available <= 0) or (
        callable(remaining_seconds) and remaining_seconds() <= 0
    ):
        return None
    ledger = state.setdefault("reading_batches", {"attempted_evidence_ids": [], "events": []})
    attempted = set(ledger["attempted_evidence_ids"])
    pending_by_asset = ledger.setdefault("pending_evidence_ids_by_asset", {})
    for prior_event in ledger.get("events", []):
        prior_asset = prior_event.get("asset_id")
        prior_ids = prior_event.get("evidence_ids") or []
        if prior_event.get("status") == "failed" and prior_asset:
            pending_by_asset[prior_asset] = list(
                dict.fromkeys([*pending_by_asset.get(prior_asset, []), *prior_ids])
            )
        elif prior_event.get("status") == "saved" and prior_asset:
            pending_by_asset[prior_asset] = [
                eid for eid in pending_by_asset.get(prior_asset, []) if eid not in set(prior_ids)
            ]
            if not pending_by_asset[prior_asset]:
                pending_by_asset.pop(prior_asset, None)
    # Old failed batches can contain generated analysis observations. Keep the
    # historical event, but do not retry those diagnostic values as source text.
    for asset_id, ids in list(pending_by_asset.items()):
        original_ids = [
            eid for eid in ids if is_original_source_read(state.get("observed", {}).get(eid))
        ]
        if original_ids:
            pending_by_asset[asset_id] = list(dict.fromkeys(original_ids))
        else:
            pending_by_asset.pop(asset_id, None)
    pending_ids = {eid for ids in pending_by_asset.values() for eid in ids}
    groups = defaultdict(list)
    for eid, observed in state.get("observed", {}).items():
        if eid not in attempted and eid not in pending_ids and is_original_source_read(observed):
            groups[observed.get("asset_id")].append(eid)
    resume_pending_asset = None
    if state.get("reading_flush_requested"):
        resume_pending_asset = next((asset for asset, ids in pending_by_asset.items() if ids), None)
    chosen = next(
        (
            (asset, ids[:BATCH_SIZE])
            for asset, ids in groups.items()
            if len(ids) >= BATCH_SIZE or (flush and ids)
        ),
        None,
    )
    if resume_pending_asset is not None:
        asset_id = resume_pending_asset
        new_evidence_ids = groups.get(asset_id, [])[:BATCH_SIZE]
        evidence_ids = list(dict.fromkeys([*pending_by_asset.get(asset_id, []), *new_evidence_ids]))
    else:
        if chosen is None:
            return None
        asset_id, new_evidence_ids = chosen
        evidence_ids = list(dict.fromkeys([*pending_by_asset.get(asset_id, []), *new_evidence_ids]))
    documents = state.get("notebook", {}).get("materials", {})
    previous = deepcopy(documents.get(asset_id))
    if previous:
        previous.pop("revision", None)
    source_reads = original_source_reads(state, evidence_ids)
    evidence_ids = [read["unit_id"] for read in source_reads]
    if not evidence_ids:
        return None
    payload = {
        "goal": agent.goal,
        "asset_id": asset_id,
        "previous_reading_document": previous,
        "new_original_source_reads": source_reads,
        "related_reading_documents": [
            deepcopy(documents[x])
            for x in (previous or {}).get("related_asset_ids", [])
            if x in documents
        ],
    }
    event = {
        "batch_id": len(ledger["events"]) + 1,
        "asset_id": asset_id,
        "evidence_ids": list(evidence_ids),
        "status": "started",
        "call_ids": [],
    }
    ledger["events"].append(event)
    ledger["attempted_evidence_ids"] = list(
        dict.fromkeys([*ledger["attempted_evidence_ids"], *evidence_ids])
    )
    agent.save()
    start = len(journal())
    document_saved = False
    repair_feedback_history = []
    try:
        definition = deepcopy(
            next(d for d in agent.definitions if d["function"]["name"] == "update_notebook")
        )
        parameters = definition["function"]["parameters"]
        parameters["properties"] = {"materials": parameters["properties"]["materials"]}
        parameters["required"] = ["materials"]
        parameters["additionalProperties"] = False
        material_schema = parameters["properties"]["materials"]["items"]
        material_schema["additionalProperties"] = False
        material_schema["required"] = list(
            dict.fromkeys([*material_schema.get("required", []), "context_source_evidence_ids"])
        )
        system = (
            "You are consolidating a batch of material already read by Curator. "
            "This is an execution stage: call update_notebook exactly once with one material document "
            "for the given asset. Do not produce a plan instead. Preserve useful prior findings, "
            "then incorporate the actual source text supplied here. Explain what this material is, "
            "what was learned, how headers/rows/footnotes/prose relate, and how to use that evidence "
            "for the extraction goal. Include exact candidate sequence/identity facts when supported, "
            "and the precise missing context otherwise. State which supported records can be saved "
            "next and which original section must be read next. The note is working memory, not "
            "scientific evidence; do not infer absent fields or call a partial read a whole-paper review. "
            "Include every actual supplied evidence ID supporting this note, including each ID in "
            "the current batch, and retain relevant earlier citations. Concise wording is a style "
            "target only: there is no hard character or item-count limit, so preserve the complete "
            "interpretation needed for the requested extraction. Set context_source_evidence_ids "
            "to an explicit array, including [] when no context is needed. List only exact already-read "
            "original-source IDs needed to interpret this or a later extraction, such as a table header, "
            "caption, footnote, or method definition. You may include current-batch IDs so the document "
            "can preserve them for later batches; the current extraction already receives those as new "
            "source reads and will not send them twice. Do not list every prior read. These selected "
            "context receipts will be supplied to extraction; keep cross-material IDs only "
            "when the corresponding asset is listed in related_asset_ids. Keep open questions only when their "
            "answer could change an extracted field, chain identity, peptide, MHC, experimental "
            "association/label, or an explicitly requested measurement. Do not create or retain "
            "tasks to reconcile population frequencies, clone counts, percentage sums, prose "
            "magnitudes or study-wide statistical claims when they cannot change that extraction. "
            "Remove such unrelated questions from prior notes instead of carrying them forward. "
            "Keep a spelling discrepancy only if it can change the extracted identity; if the "
            "literal peptide and MHC already disambiguate it, proceed with that source-backed "
            "identity without a separate discrepancy task. Never repeat a read to obtain an ID "
            "already supplied."
        )

        def make_request(feedback=None):
            request_payload = payload
            request_system = system
            if feedback is not None:
                request_payload = {**payload, "format_repair_feedback": feedback}
                request_system += (
                    " The immediately preceding response was not executed because its "
                    "update_notebook arguments were invalid JSON. The payload contains the "
                    "specific NOT_JSON error code, finish reason, and only the malformed "
                    "update_notebook function arguments; it contains no hidden reasoning. "
                    "Repair the call format using this same original evidence and previous note. "
                    "Do not reread any source or change supported scientific content to fix syntax."
                )
            return ModelRequest(
                role="planner",
                stage="reading_document",
                budget=agent.request.budget,
                system=request_system,
                tools=(definition,),
                content=(
                    ContentBlock(
                        "text", text=json.dumps(agent.wire_ids(request_payload), ensure_ascii=False)
                    ),
                ),
            )

        response = None
        for attempt in range(2):
            try:
                response = agent.backend.generate(
                    make_request(repair_feedback_history[-1] if attempt else None)
                )
                break
            except Exception as model_error:
                feedback = _not_json_tool_feedback(model_error, journal())
                if feedback is None:
                    raise
                repair_feedback_history.append(feedback)
                event["format_repair_feedback"] = deepcopy(feedback)
                event["format_repair_feedback_history"] = deepcopy(repair_feedback_history)
                if attempt == 0 and _has_request_budget(agent):
                    continue
                raise
        if response is None:
            raise RuntimeError("reading-document correction produced no response")
        if repair_feedback_history:
            event["format_repair_feedback_history"] = deepcopy(repair_feedback_history)
        actions = response.actions
        if not actions:
            content = response.content
            actions = content.get("tool_calls", [content]) if isinstance(content, dict) else []
        if len(actions) != 1:
            raise ValueError("reading batch requires one material-document update")
        action = agent.wire_ids(dict(actions[0]), restore=True)
        name = action.get("tool_name") or action.get("tool")
        args = action.get("arguments", action.get("args", {}))
        if isinstance(args, str):
            args = json.loads(args)
        materials = args.get("materials", [])
        if (
            name != "update_notebook"
            or len(materials) != 1
            or materials[0].get("asset_id") != asset_id
        ):
            raise ValueError("reading batch must update the selected material")
        # Revision is host-owned bookkeeping, never a model-supplied scientific field.
        materials[0].pop("revision", None)
        if not set(evidence_ids).issubset(materials[0].get("evidence_ids", [])):
            raise ValueError("reading document must cite all supplied batch evidence")
        agent.call("update_notebook", args)
        document_saved = True
        pending_by_asset[asset_id] = [
            eid for eid in pending_by_asset.get(asset_id, []) if eid not in set(evidence_ids)
        ]
        if not pending_by_asset[asset_id]:
            pending_by_asset.pop(asset_id, None)
        document = deepcopy(state["notebook"]["materials"][asset_id])
        state["reading_batch_handoff"] = {
            "batch_id": event["batch_id"],
            "reading_document": document,
            "original_source_reads": source_reads,
            "instruction": "The reading document has actually been saved. Use it with these original "
            "read receipts to record supported facts now, or select the specific missing "
            "context it identifies. Do not read the same unchanged spans to reconstruct memory.",
        }
        event.update(status="saved", document_revision=document.get("revision"))
        if _has_request_budget(agent):
            from .batch_extraction import extract_reading_batch

            extract_reading_batch(agent, document, event)
    except Exception as exc:
        # Preserve observed source reads for the next fresh batch or explicit resume.
        if not document_saved:
            pending_by_asset[asset_id] = list(
                dict.fromkeys([*pending_by_asset.get(asset_id, []), *evidence_ids])
            )
            # Keep diagnostics safe: provider messages may include credential fragments.
            event.update(status="failed", error_type=type(exc).__name__)
            if type(exc) is ValueError:
                event["validation_error"] = str(exc)[:1000]
            state["reading_batch_handoff"] = {
                "batch_id": event["batch_id"],
                "status": "document_write_failed",
                "error_type": type(exc).__name__,
                "original_source_reads": source_reads,
                **(
                    {
                        "format_repair_feedback": deepcopy(repair_feedback_history[-1]),
                        "format_repair_feedback_history": deepcopy(repair_feedback_history),
                    }
                    if repair_feedback_history
                    else {}
                ),
                "instruction": "These original reads remain usable. Continue extraction; this note-writing "
                "failure does not invalidate source evidence or require rereading. For a "
                "recorded NOT_JSON feedback, use its exact failed update_notebook arguments "
                "to repair the output format without rereading the source.",
            }
        else:
            # The reading document is durable even if a later extraction step raises.
            event["post_save_error_type"] = type(exc).__name__
    finally:
        event["call_ids"] = [c.get("call_id") for c in journal()[start:]]
        event["usage"] = [dict(c.get("usage") or {}) for c in journal()[start:]]
        agent.save()
    return event
