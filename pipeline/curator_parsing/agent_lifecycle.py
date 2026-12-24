"""Session lifecycle, progress tracking, recovery selection, and `run()` loop mixin."""

from __future__ import annotations

from .agent_common import (
    IDS,
    STRING,
    BudgetExhausted,
    ContentBlock,
    Mapping,
    ModelRequest,
    Path,
    _ACTIVE_SOURCE_PAGE_SIZE,
    _MEMORY_PAGE_SIZE,
    _NO_PROGRESS_WINDOW_ACTIONS,
    _tool,
    copy,
    hashlib,
    json,
    public,
    time,
)


class ArticleLifecycleMixin:
    def elapsed(self):
        return self._prior_seconds + time.monotonic() - self._run_started

    def _mark_semantic_progress(self):
        """Record a new candidate, source receipt, decision, or saved result."""
        self.state["semantic_progress_revision"] = (
            int(self.state.get("semantic_progress_revision", 0)) + 1
        )

    @staticmethod
    def _assessment_progress_view(assessment):
        if not isinstance(assessment, Mapping):
            return None
        return (
            assessment.get("status", "complete"),
            assessment.get("disposition"),
            assessment.get("coverage_basis"),
            assessment.get("scope_decision"),
            tuple(sorted(set(assessment.get("evidence_ids") or ()))),
        )

    def _directory_navigation_context(self):
        """Expose prior directory browsing without implying the source was read."""
        ordered = list(self.catalog)
        presented = self.state.get("directory_memory_presented", {})
        offsets = [index for index, uid in enumerate(ordered) if uid in presented]
        ranges = []
        for offset in offsets:
            if ranges and offset == ranges[-1]["end_offset_inclusive"] + 1:
                ranges[-1]["end_offset_inclusive"] = offset
            else:
                ranges.append({"start_offset": offset, "end_offset_inclusive": offset})
        presented_ids = {ordered[index] for index in offsets}
        next_offset = next(
            (index for index, uid in enumerate(ordered) if uid not in presented_ids),
            None,
        )
        entries = []
        for offset in offsets:
            entries.append(
                {
                    "directory_offset": offset,
                    **self._memory_directory_entry(ordered[offset]),
                }
            )
        return {
            "meaning": "navigation_only_not_source_reading_or_evidence",
            "total_source_units": len(ordered),
            "presented_source_count": len(offsets),
            "unpresented_source_count": len(ordered) - len(offsets),
            "presented_offset_ranges_inclusive": ranges,
            "next_unpresented_offset": next_offset,
            "next_unpresented_action": (
                {"tool": "read_memory", "args": {"offset": next_offset, "limit": _MEMORY_PAGE_SIZE}}
                if next_offset is not None
                and getattr(self, "reading_batch_mode", "direct") != "direct"
                else None
            ),
            "last_directory_page": copy.deepcopy(self.state.get("directory_memory_last_page")),
            "presented_entries": entries,
            "instruction": (
                (
                    "These previews show prior navigation only. You do not need to inspect "
                    "unpresented pages by default. Use focus_sources for a specific relevant "
                    "saved source, or read a task-relevant source that is still unread."
                )
                if getattr(self, "reading_batch_mode", "direct") == "direct"
                else (
                    "These literal previews show which directory entries were browsed and "
                    "whether their source text was actually read. To revisit a page, call "
                    "read_memory with its exact offset and limit. Browsing a preview does "
                    "not count as reading the original or establishing a finding."
                )
            ),
        }

    def _record_memory_directory_presentation(self, action, observation):
        """Count new directory or record content as navigation, never evidence."""
        args = action.get("args") or {}
        tool = action.get("tool")
        if tool == "read_memory":
            if args.get("unit_ids") or args.get("reading_document_asset_ids"):
                return False
            sources = observation.get("sources") if isinstance(observation, dict) else None
            if not isinstance(sources, dict):
                return False
            presented = self.state.setdefault("directory_memory_presented", {})
            new_ids = []
            for unit_id, entry in sources.items():
                if unit_id not in self.catalog:
                    continue
                serialized = json.dumps(entry, ensure_ascii=False, sort_keys=True, default=str)
                digest = hashlib.sha256(serialized.encode("utf-8")).hexdigest()
                if presented.get(unit_id) != digest:
                    new_ids.append(unit_id)
                    presented[unit_id] = digest
            self.state["directory_memory_last_page"] = {
                "offset": observation.get("offset", max(0, int(args.get("offset", 0)))),
                "limit": observation.get(
                    "limit", max(1, int(args.get("limit", _MEMORY_PAGE_SIZE)))
                ),
                "returned_unit_ids": [uid for uid in sources if uid in self.catalog],
                "newly_presented_unit_ids": new_ids,
                "total_sources": observation.get("total_sources", len(self.catalog)),
                "next_offset": observation.get("next_offset"),
            }
            return bool(new_ids)

        if tool != "inspect_state" or not isinstance(observation, dict):
            return False
        selected = observation.get("selected_records")
        rows = selected if isinstance(selected, list) else observation.get("records")
        if not isinstance(rows, list):
            return False
        presented = self.state.setdefault("record_memory_presented", {})
        projection = "selected" if isinstance(selected, list) else "directory"
        known_records = self.state.get("records", {})
        newly_presented_ids = []
        seen_new = set()
        for row in rows:
            if not isinstance(row, Mapping):
                continue
            record_id = row.get("record_id") or row.get("observation_id") or row.get("id")
            if not isinstance(record_id, str) or record_id not in known_records:
                continue
            serialized = json.dumps(row, ensure_ascii=False, sort_keys=True, default=str)
            digest = hashlib.sha256(serialized.encode("utf-8")).hexdigest()
            stored_slots = presented.get(record_id)
            if isinstance(stored_slots, Mapping):
                slots = {
                    name: value
                    for name, value in stored_slots.items()
                    if name in {"directory", "selected"} and isinstance(value, str)
                }
            else:
                slots = {}
            if slots.get(projection) != digest:
                if record_id not in seen_new:
                    newly_presented_ids.append(record_id)
                    seen_new.add(record_id)
            slots[projection] = digest
            presented[record_id] = slots
        return bool(newly_presented_ids)

    def _advance_no_progress_counter(self, action, observation, progress_before, progress_after):
        """Track navigation separately; only state progress resets the existing recovery counter."""
        directory_progress = self._record_memory_directory_presentation(action, observation)
        if progress_after != progress_before:
            self.state["no_progress_steps"] = 0
        else:
            self.state["no_progress_steps"] = int(self.state.get("no_progress_steps", 0)) + 1
        return directory_progress

    def _progress_signature(self):
        """Use maintained revisions instead of serializing the saved session."""
        return (
            int(self.state.get("catalog_revision", 0)),
            int(self.state.get("semantic_progress_revision", 0)),
        )

    def mark_time(self, name):
        self.state.setdefault("timing", {}).setdefault(name, self.elapsed())

    def prepare_initial(self):
        """Persist only a source directory; source content is read on demand."""
        if self.state.get("initial_sources_prepared"):
            return
        catalog_page, catalog_page_info = self._catalog_context_page(set())
        self.mark_time("source_preparation_seconds")
        self.state["messages"].append(
            {
                "role": "user",
                "content": json.dumps(
                    {
                        "initial_complete_sources": [],
                        "source_catalog": catalog_page,
                        "source_catalog_page": catalog_page_info,
                        "source_count": len(self.catalog),
                        "input_policy": (
                            "Initial preparation supplies a bounded source directory "
                            "only. Complete source text, table cells and image pixels "
                            "remain on disk and are read by explicit focus/read tools; "
                            "no scientific text is silently truncated or omitted from "
                            "the retrieval path."
                        ),
                        "text_supplied_in_full": False,
                    },
                    ensure_ascii=False,
                ),
            }
        )
        self.state["initial_sources_prepared"] = True
        self.save()

    def resume(self):
        """Resume after a terminal interruption; keep scientific handoffs and all receipts."""
        if (
            (self.state.get("last_result") or {}).get("status") == "complete"
            and not self.pending_record_ids()
            and not self.pending_relation_ids()
            and not self.pending_source_requests()
        ):
            return
        self.state.setdefault("prior_results", []).append(self.state.get("last_result"))
        # A terminal partial result starts a fresh execution window on explicit
        # resume. Preserve source observations and saved findings, but do not let
        # the previous run's exhausted no-progress recovery window stop the first
        # resumed action before it can make progress.
        self.state["no_progress_steps"] = 0
        self.state["reading_flush_requested"] = True
        batches = self.state.get("reading_batches")
        if batches:
            # Explicit resume retries failed/interrupted notes using saved reads.
            batches["attempted_evidence_ids"] = list(
                dict.fromkeys(
                    eid
                    for event in batches.get("events", [])
                    if event.get("status") == "saved"
                    for eid in event.get("evidence_ids", [])
                )
            )
        from .batch_extraction import prepare_resume_batch_extraction_retries

        self.state["batch_extraction_retry_queue"] = prepare_resume_batch_extraction_retries(self)
        technical = (
            "Planner request failed",
            "Source scope unfinished when automatic processing ended",
            "Automatic article processing stopped",
        )
        active = []
        for item in self.state["manual_review"]:
            transport_handoff = item["reason"].startswith(
                ("Repeated batch failure", "Repeated source-tool failure")
            ) and any(
                marker in item["reason"]
                for marker in (
                    "ChatJsonHTTPError",
                    "ChatJsonNetworkError",
                    "ChatJsonResponseError",
                )
            )
            if item["reason"].startswith(technical) or transport_handoff:
                self.state.setdefault("manual_review_history", []).append(
                    {**item, "status": "resumed"}
                )
            else:
                active.append(item)
        self.state["manual_review"] = active
        pending = self.state.get("pending")
        if pending:
            answered = {
                m.get("tool_call_id") for m in self.state["messages"] if m.get("role") == "tool"
            }
            for message in list(self.state["messages"]):
                for call in message.get("tool_calls", []):
                    if call["id"] not in answered:
                        self.record_tool_observation(
                            {
                                "status": "interrupted",
                                "reason": "No completed result was saved; inspect saved records before retrying.",
                            },
                            call["id"],
                        )
        self.state["pending"] = None
        self.state["last_result"] = None
        self.state["messages"].append(
            {
                "role": "user",
                "content": "Resume this same article with its saved source observations and candidates. The transport/configuration has been updated. Continue remaining source reading; do not reread already supplied data. Existing scientific human-review items remain explicit.",
            }
        )
        self.save()

    def run(self):
        if getattr(self, "reading_batch_mode", "direct") == "direct":
            self.state["reading_flush_requested"] = False
            self.state["recent_covered_read_warnings"] = {}
        timing = self.state.get("timing", {})
        self._prior_seconds = max(
            timing.get("total_seconds", 0), timing.get("active_elapsed_seconds", 0)
        )
        self._run_started = time.monotonic()
        if self.state["pending"]:
            return {
                "status": "partial",
                "unresolved": [{"reason": "interrupted_tool", "pending": self.state["pending"]}],
            }
        catalog, catalog_page = self._catalog_context_page(set())
        self.state["messages"].append(
            {
                "role": "user",
                "content": json.dumps(
                    {
                        "goal": self.goal,
                        "source_catalog": catalog,
                        "source_catalog_page": catalog_page,
                        "source_count": len(self.catalog),
                        "code_access": "selected original assets readonly; workspace persistent",
                    },
                    ensure_ascii=False,
                ),
            }
        )
        self.prepare_initial()
        result = {
            "status": "partial",
            "unresolved": [{"reason": "article_budget_exhausted"}],
        }
        consecutive_tool_errors = 0
        consecutive_model_errors = 0
        turn_limit = getattr(self.backend, "_turn_limit", None)
        if turn_limit is None:
            turn_limit = self.request.budget.max_turns
        wall_limit = getattr(self.backend, "_wall_limit", None)
        if wall_limit is None:
            wall_limit = self.request.budget.wall_seconds
        turn_allowance = (
            None if turn_limit is None else max(0, int(turn_limit) - int(self.state["turns"]))
        )
        iterations = 0
        from .reading_batches import reading_batch_enabled

        if (
            reading_batch_enabled(self)
            and self.state.get("batch_extraction_retry_queue")
            and (turn_allowance is None or turn_allowance > 0)
            and (wall_limit is None or self.elapsed() < float(wall_limit))
        ):
            from .batch_extraction import retry_queued_batch_extractions

            retry_queued_batch_extractions(self)
        while turn_allowance is None or iterations < turn_allowance:
            iterations += 1
            if wall_limit is not None and self.elapsed() >= float(wall_limit):
                break
            from .reading_batches import consolidate_reading_batch

            batch_event = (
                consolidate_reading_batch(
                    self,
                    flush=bool(
                        self.state.get("reading_flush_requested")
                        or self.state.get("no_progress_steps", 0) >= 2
                    ),
                )
                if reading_batch_enabled(self)
                else None
            )
            if batch_event is not None:
                self.state["reading_flush_requested"] = False
            images = []
            if self.backend.roles["planner"].image_input:
                for unit in self.state["observed"].values():
                    if (
                        unit.get("content_path")
                        and unit["unit_id"]
                        in self.state["active_image_ids"][:_ACTIVE_SOURCE_PAGE_SIZE]
                        and (
                            not self.state.get("active_source_units")
                            or self.source_roots([unit["unit_id"]])
                            & set(
                                sorted(self.state["active_source_units"])[:_ACTIVE_SOURCE_PAGE_SIZE]
                            )
                        )
                    ):
                        images.extend(
                            [
                                ContentBlock(
                                    "text",
                                    text=json.dumps(
                                        self.wire_ids(
                                            {
                                                "image_unit_id": unit["unit_id"],
                                                "locator": public(unit["locator"]),
                                            }
                                        )
                                    ),
                                ),
                                ContentBlock(
                                    "image",
                                    image_path=Path(unit["content_path"]),
                                    source_unit_id=unit["unit_id"],
                                ),
                            ]
                        )
            request_limit = getattr(self.backend, "_request_limit", None)
            if request_limit is None:
                request_limit = self.request.budget.max_requests
            remaining = (
                None
                if request_limit is None
                else max(
                    0,
                    int(request_limit) - len(getattr(self.backend, "calls", [])),
                )
            )
            if remaining is not None and remaining <= 0:
                result = {
                    "status": "partial",
                    "unresolved": [{"reason": "budget_exhausted", "remaining_requests": remaining}],
                }
                break
            native = self.backend.roles["planner"].tool_mode == "native"
            definitions = list(self.definitions)
            if native:
                definitions.append(
                    _tool(
                        "submit",
                        "Report whether you judge the requested reading/extraction task complete. Do not wait for every catalog entry, source assessment, or file to be registered. Choose complete when the requested result is supported and any scientific uncertainty or human review need is clearly reported; choose incomplete only when a specific task requirement remains unfinished. A source limitation or scientific handoff can coexist with complete. The host separately reports real tool/execution failures. Findings are a concise narrative summary, not an inventory: do not call inspect_state or enumerate IDs just to fill findings. Reference only a few directly relevant record/evidence IDs when useful; empty reference arrays are allowed. Use defer_review only for a concrete source-backed scientific issue that needs a person; do not investigate further just to fill a handoff.",
                        {
                            "completion_status": {
                                "type": "string",
                                "enum": ["complete", "incomplete"],
                                "description": "Your judgement of whether the requested reading/extraction task is complete. Scientific handoffs and source limitations may coexist with complete.",
                            },
                            "findings": {
                                "type": "array",
                                "items": {
                                    "type": "object",
                                    "properties": {
                                        "record_ids": {
                                            **IDS,
                                            "description": "Optional references to a few relevant saved records; do not enumerate all records. Use an empty array when the summary is not record-specific.",
                                        },
                                        "evidence_ids": {
                                            **IDS,
                                            "description": "Optional references to evidence supporting this concise summary; use an empty array when not needed.",
                                        },
                                        "summary": STRING,
                                    },
                                    "required": ["record_ids", "evidence_ids"],
                                },
                            },
                            "unresolved": {
                                "type": "array",
                                "items": {"type": "object"},
                            },
                            "source_limitations": {
                                "type": "array",
                                "items": {"type": "object"},
                                "description": "Source omissions after completed reading, not execution gaps; these do not make reading partial.",
                            },
                        },
                        ["completion_status", "findings", "unresolved"],
                    )
                )
            phase_tools = getattr(self, "planner_phase_tools", None)
            if callable(phase_tools):
                definitions = phase_tools(definitions)
            if getattr(self, "reading_batch_mode", "direct") == "direct":
                from .tcr_harness import filter_direct_planner_tools

                definitions = filter_direct_planner_tools(definitions)
            protocol = (
                "Use the provided native function tools for every action, including submit."
                if native
                else 'Return one JSON object: {"action":"tool","tool":"name","args":{...}} '
                'or {"action":"submit","completion_status":"complete","findings":[{"record_ids":["r1"],"evidence_ids":["e1"],"summary":"supported finding"}],"unresolved":[],"source_limitations":[]}. '
                "For submit, set completion_status to complete or incomplete from your own judgement; do not treat source assessments, file registration, human review, or an unresolved list as completion gates. Use actual saved record IDs and observed evidence IDs; findings entries are objects, never strings."
            )
            remaining_text = "unlimited by the run budget" if remaining is None else str(remaining)
            source_instruction = (
                ""
                if self.backend.roles["planner"].image_input
                else "You are the text planner. The supplied visual_observation values are completed "
                "readings from the configured visual model, with their original evidence IDs. "
                "Use them alongside the complete native text. render_region calls that visual reader "
                "again; use it only for a specifically identified gap or conflict. Already supplied "
                "readings and evidence IDs need no inspect_state or second full-page reading."
            )
            phase_request_hook = getattr(self, "planner_phase_request", None)
            phase_request = (
                phase_request_hook(definitions) if callable(phase_request_hook) else None
            )
            try:
                if phase_request is not None:
                    response = self.backend.generate(phase_request)
                else:
                    planner_system = (
                        self.reading_system()
                        + "\n"
                        + source_instruction
                        + "\n"
                        + protocol
                        + "\nCurrent extraction goal: "
                        + self.goal
                    )
                    if remaining is not None:
                        request_text = (
                            f"Physical requests remaining for this response and its source reads: "
                            f"{remaining_text}."
                        )
                    else:
                        request_text = ""
                    request_content = (
                        [ContentBlock("text", text=request_text)] if request_text else []
                    ) + list(images)
                    additional_context_chars = len(request_text) + sum(
                        len(getattr(item, "text", "") or "") for item in images
                    )
                    planner_messages = self.wire_messages(
                        system=planner_system,
                        tools=definitions,
                        additional_context_chars=additional_context_chars,
                    )
                    self._planner_fixed_context_chars = (
                        len(planner_system)
                        + len(json.dumps(definitions, ensure_ascii=False, default=str))
                        + additional_context_chars
                        + sum(
                            len(json.dumps(message, ensure_ascii=False, default=str)) + 1
                            for message in planner_messages
                        )
                    )
                    response = self.backend.generate(
                        ModelRequest(
                            role="planner",
                            stage=None,
                            system=planner_system,
                            budget=self.request.budget,
                            tools=tuple(definitions),
                            messages=tuple(planner_messages),
                            content=tuple(request_content),
                        )
                    )
            except BudgetExhausted as exc:
                result = {
                    "status": "partial",
                    "unresolved": [{"reason": "budget_exhausted", "error": str(exc)}],
                }
                break
            except Exception as exc:
                from connectors.chat_json_client import (
                    ChatJsonHTTPError,
                    ChatJsonNetworkError,
                    ChatJsonResponseError,
                )

                consecutive_model_errors += 1
                call_journal = (getattr(self.backend, "calls", []) or [{}])[-1]
                evidence = call_journal.get("evidence", {})
                raw_response_body = evidence.get("raw_response_body") or {}
                raw_choices = (
                    raw_response_body.get("choices")
                    if isinstance(raw_response_body, dict)
                    else None
                ) or []
                finish_reason = evidence.get("finish_reason")
                if not finish_reason and raw_choices:
                    first_choice = raw_choices[0]
                    if isinstance(first_choice, dict):
                        finish_reason = first_choice.get("finish_reason")
                if isinstance(exc, ChatJsonResponseError) and finish_reason == "length":
                    import traceback

                    usage = evidence.get("usage")
                    if not usage and isinstance(raw_response_body, dict):
                        usage = raw_response_body.get("usage")
                    usage = usage or {}
                    effective_options = call_journal.get("effective_options") or {}
                    max_output = (
                        effective_options.get("max_tokens")
                        or evidence.get("max_output")
                        or self.request.budget.max_output_tokens
                    )
                    code = getattr(exc, "code", None) or evidence.get("error_code")
                    result = {
                        "status": "partial",
                        "unresolved": [
                            {
                                "reason": "model_output_budget_exhausted",
                                "error_type": type(exc).__name__,
                                "error": str(exc),
                                "code": code,
                                "error_code": code,
                                "finish_reason": finish_reason,
                                "observed_usage": usage,
                                "usage": usage,
                                "max_output": max_output,
                                "call_id": call_journal.get("call_id"),
                                "usage_status": call_journal.get("usage_status"),
                                "traceback": traceback.format_exc(),
                            }
                        ],
                    }
                    # A length-terminated provider response has no executable
                    # action. Preserve the failed call journal and stop here;
                    # JSON-repair retries cannot recover content that was never
                    # returned and would consume another physical request.
                    self.state["messages"].append({"role": "user", "content": json.dumps(result)})
                    break
                http_status = evidence.get("http_status")
                error_code = str(evidence.get("error_code") or "").strip().lower()
                error_message = str(
                    evidence.get("error_message")
                    or getattr(exc, "provider_message", "")
                    or str(exc)
                ).lower()
                route_stopped = http_status in {502, 503, 504} and (
                    error_code == "route_stopped"
                    or "route stopped after prior failure" in error_message
                )
                quota_exhausted = http_status == 429 and any(
                    marker in error_code or marker in error_message
                    for marker in (
                        "quota_exhausted",
                        "insufficient_quota",
                        "insufficient balance",
                    )
                )
                transient_overload = (
                    http_status == 429
                    and not quota_exhausted
                    and (
                        error_code
                        in {
                            "serveroverloaded",
                            "too_many_requests",
                            "rate_limit_exceeded",
                        }
                        or any(
                            marker in error_message
                            for marker in ("server overload", "too many requests", "rate limit")
                        )
                    )
                )
                # Explicit overload may get one delayed retry. A route-stopped
                # response or an exhausted account quota is terminal for this
                # run; another planner turn cannot restore the route and only
                # repeats a known provider failure. Unknown transport outcomes
                # remain non-retryable at this layer.
                recoverable = (
                    isinstance(exc, ChatJsonResponseError)
                    or (
                        isinstance(exc, ChatJsonHTTPError)
                        and not route_stopped
                        and http_status in {500, 502, 503, 504}
                    )
                    or (transient_overload and consecutive_model_errors < 2)
                )
                if transient_overload and recoverable:
                    retry_after = evidence.get("retry_after_seconds")
                    try:
                        retry_after = float(retry_after)
                    except (TypeError, ValueError):
                        retry_after = 10.0
                    time.sleep(min(60.0, max(5.0, retry_after)))
                if recoverable and consecutive_model_errors < 3:
                    raw = evidence.get("raw_response_text")
                    choices = (evidence.get("raw_response_body") or {}).get("choices") or []
                    if not raw and choices:
                        message = choices[0].get("message") or {}
                        raw = message.get("tool_calls") or message.get("content")
                    self.state["messages"].append(
                        {
                            "role": "user",
                            "content": json.dumps(
                                {
                                    "status": "model_response_not_executed",
                                    "error": str(exc),
                                    "unexecuted_response": raw,
                                    "instruction": "No action in this response was executed. Correct the function arguments/JSON using the saved source evidence; do not reread sources to repair an output-format error. A transient transport failure may be retried within the bounded request budget.",
                                },
                                ensure_ascii=False,
                            ),
                        }
                    )
                    self.save()
                    continue
                import traceback

                provider_error = isinstance(
                    exc, (ChatJsonHTTPError, ChatJsonNetworkError, ChatJsonResponseError)
                )
                result = {
                    "status": "partial",
                    "unresolved": [
                        {
                            "reason": "model_request_failed"
                            if provider_error
                            else "execution_failed",
                            "error_type": type(exc).__name__,
                            "error": str(exc),
                            "traceback": traceback.format_exc(),
                        }
                    ],
                }
                self.state["messages"].append({"role": "user", "content": json.dumps(result)})
                # Transport/response failure is an execution limitation, not a
                # scientific ambiguity requiring human judgment. The final result
                # retains unfinished sources, records and existing agent handoffs.
                break
            consecutive_model_errors = 0
            try:
                if native:
                    if not response.actions:
                        raise ValueError("Native response contained no function actions")
                    actions = []
                    tool_calls = []
                    for selected in response.actions:
                        name, arguments = selected["tool_name"], selected["arguments"]
                        action = (
                            {"action": "submit", **arguments}
                            if name == "submit"
                            else {"action": "tool", "tool": name, "args": arguments}
                        )
                        action = self.wire_ids(action, restore=True)
                        actions.append((action, selected["tool_call_id"]))
                        native_args = (
                            action["args"]
                            if action["action"] == "tool"
                            else {key: value for key, value in action.items() if key != "action"}
                        )
                        tool_calls.append(
                            {
                                "id": selected["tool_call_id"],
                                "type": "function",
                                "function": {
                                    "name": name,
                                    "arguments": json.dumps(native_args, ensure_ascii=False),
                                },
                            }
                        )
                    assistant = {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": tool_calls,
                    }
                    raw_choices = (response.evidence.get("raw_response_body") or {}).get(
                        "choices"
                    ) or []
                    if raw_choices:
                        original_message = raw_choices[0].get("message") or {}
                        assistant["content"] = original_message.get("content") or ""
                        if "reasoning_content" in original_message:
                            assistant["reasoning_content"] = original_message["reasoning_content"]
                    self.state["messages"].append(assistant)
                else:
                    action = self.wire_ids(dict(response.content), restore=True)
                    actions = [(action, None)]
                    self.state["messages"].append(
                        {
                            "role": "assistant",
                            "content": json.dumps(action, ensure_ascii=False),
                        }
                    )
            except (KeyError, TypeError, ValueError) as exc:
                consecutive_tool_errors += 1
                self.state["messages"].append(
                    {
                        "role": "user",
                        "content": "Invalid action response: "
                        + str(exc)
                        + ". Return valid function arguments using the supplied source IDs.",
                    }
                )
                if consecutive_tool_errors >= 2:
                    result = {
                        "status": "partial",
                        "unresolved": [{"reason": "repeated_invalid_action", "error": str(exc)}],
                    }
                    break
                self.save()
                continue
            self.state["turns"] += 1
            stop = False
            for action, tool_call_id in actions:
                progress_before = self._progress_signature()
                try:
                    if action.get("action") == "submit":
                        completion_status = action.get("completion_status")
                        if completion_status not in {"complete", "incomplete"}:
                            raise ValueError(
                                "submit needs completion_status complete or incomplete"
                            )
                        if not isinstance(action.get("unresolved"), list) or not isinstance(
                            action.get("findings"), list
                        ):
                            raise ValueError("submit needs findings and unresolved arrays")
                        if any(not isinstance(item, (dict, str)) for item in action["unresolved"]):
                            raise ValueError(
                                "unresolved entries must be source-issue objects or plain text reasons"
                            )
                        action["unresolved"] = [
                            {"reason": item} if isinstance(item, str) else item
                            for item in action["unresolved"]
                        ]
                        limitations = action.get("source_limitations", [])
                        if not isinstance(limitations, list) or any(
                            not isinstance(item, dict) for item in limitations
                        ):
                            raise ValueError(
                                "source_limitations must be an array of source-issue objects"
                            )
                        limitations = [item for item in limitations if item.get("impact") != "none"]
                        # Irrelevant discrepancies are omitted. A source-backed scientific conflict with a
                        # cited preferred explanation becomes a durable human task; actual gaps stay unresolved.
                        retained_unresolved = []
                        scientific_handoffs = []
                        for issue in action["unresolved"]:
                            impact = str(issue.get("impact") or "").strip().lower()
                            if impact == "none":
                                continue
                            candidate = issue.get("preferred_interpretation")
                            if (
                                impact
                                in {
                                    "identity",
                                    "pairing",
                                    "experimental_interpretation",
                                    "measurement",
                                }
                                and candidate
                                and issue.get("origin", "scientific") == "scientific"
                            ):
                                handoff = self.defer_review(
                                    unit_ids=issue.get("unit_ids") or [],
                                    record_ids=issue.get("record_ids") or [],
                                    relation_ids=issue.get("relation_ids") or [],
                                    field_paths=issue.get("field_paths") or {},
                                    reason=issue.get("reason")
                                    or issue.get("detail")
                                    or "Source claims conflict and need scoped human confirmation.",
                                    impact=impact,
                                    origin="scientific",
                                    preferred_interpretation=candidate,
                                )
                                scientific_handoffs.append(handoff)
                            else:
                                retained_unresolved.append(issue)
                        action["unresolved"] = retained_unresolved
                        for finding in action["findings"]:
                            if not isinstance(finding, dict) or "evidence_ids" not in finding:
                                raise ValueError(
                                    "Each finding must be an object with record_ids and evidence_ids, not a string"
                                )
                            self.observed(finding["evidence_ids"])
                        from .record_contract import validate_contract

                        for rid, record in self.state["records"].items():
                            try:
                                validate_contract(record, observed=self.state["observed"])
                            except (ValueError, TypeError) as exc:
                                raise ValueError(
                                    f"Record {rid} needs a complete source declaration: {exc}"
                                ) from exc
                        pending_sources = self.pending_source_requests()
                        action["unresolved"].extend(pending_sources)
                        # Reaching this explicit model report means the current execution
                        # window completed; prior recovered tool errors and unresolved
                        # scientific notes remain report data, not host completion gates.
                        result = {
                            "status": "complete" if completion_status == "complete" else "partial",
                            "completion_status": completion_status,
                            "execution_status": "complete",
                            "findings": action["findings"],
                            "unresolved": action["unresolved"],
                            "source_limitations": limitations,
                            "scientific_review_handoffs": scientific_handoffs,
                        }
                        if native:
                            self.record_tool_observation(result, tool_call_id)
                        self.save()
                        stop = True
                        break
                    if action.get("action") != "tool":
                        raise ValueError(
                            'Use {"action":"tool","tool":"function_name","args":{...}} for every tool call; use the available function name and put all its parameters inside args.'
                        )
                    self.state["pending"] = action
                    self.save()
                    progress_before = self._progress_signature()
                    tool_started = time.monotonic()
                    observation = self.call(action["tool"], action.get("args") or {}, persist=False)
                    consecutive_tool_errors = 0
                    self.state.setdefault("tool_timings", []).append(
                        {
                            "tool": action["tool"],
                            "seconds": time.monotonic() - tool_started,
                        }
                    )
                    if observation.pop("finished", False):
                        # A completed acquisition/read tool is not the model's
                        # terminal report; keep the result visible and continue.
                        observation["acquisition_stage_completed"] = True
                except (NameError, ImportError) as exc:
                    self.state["pending"] = None
                    result = {
                        "status": "failed",
                        "unresolved": [
                            {
                                "reason": "host_implementation_error",
                                "error_type": type(exc).__name__,
                                "error": str(exc),
                            }
                        ],
                    }
                    self.record_tool_observation(result, tool_call_id)
                    stop = True
                    break
                except Exception as exc:
                    consecutive_tool_errors += 1
                    observation = {
                        "status": "failed",
                        "error_type": type(exc).__name__,
                        "error": str(exc),
                    }
                    if hasattr(exc, "feedback"):
                        observation["input_error"] = exc.feedback
                    if hasattr(exc, "sanitized_record"):
                        transport = exc.sanitized_record()
                        observation["provider_error"] = {
                            key: transport[key]
                            for key in (
                                "error_code",
                                "error_message",
                                "http_status",
                                "provider_request_id",
                            )
                            if key in transport
                        }
                    observation["consecutive_tool_errors"] = consecutive_tool_errors
                    action_args = action.get("args") or {}
                    observation["recovery_guidance"] = self._error_recovery_guidance(
                        type(exc).__name__,
                        failed_tool=action.get("tool"),
                        unit_ids=action_args.get("unit_ids")
                        or ([action_args.get("unit_id")] if action_args.get("unit_id") else []),
                        record_ids=action_args.get("record_ids"),
                        field_paths=action_args.get("field_paths"),
                        failed_args=action_args,
                    )
                    observation["next_action"] = (
                        "This tool action failed; the error is not scientific evidence and no human decision "
                        "was made for you. Inspect the actual saved state, correct the arguments or choose "
                        "a different supported tool/source. Defer only a concrete unresolved scope and then "
                        "continue other materials. Do not repeat the unchanged failed arguments."
                    )
                progress_after = self._progress_signature()
                self._advance_no_progress_counter(
                    action, observation, progress_before, progress_after
                )
                no_progress_steps = int(self.state.get("no_progress_steps", 0))
                if no_progress_steps >= _NO_PROGRESS_WINDOW_ACTIONS * 2:
                    result = {
                        "status": "partial",
                        "unresolved": [
                            {
                                "reason": "no_progress_limit_reached",
                                "no_progress_steps": no_progress_steps,
                            }
                        ],
                    }
                    stop = True
                self.state["pending"] = None
                self.record_tool_observation(observation, tool_call_id)
                self.save()
                if stop:
                    break
            if stop:
                if native:
                    answered = {
                        m.get("tool_call_id")
                        for m in self.state["messages"]
                        if m.get("role") == "tool"
                    }
                    for _, pending_id in actions:
                        if pending_id not in answered:
                            self.record_tool_observation(
                                {
                                    "status": "not_executed",
                                    "reason": "article_processing_ended",
                                },
                                pending_id,
                            )
                break
        from .reading_batches import consolidate_reading_batch

        if reading_batch_enabled(self) and "findings" in result:
            while consolidate_reading_batch(self, flush=True) is not None:
                pass
        # Source assessments and previously handled tool errors are context only.
        self.state.setdefault("timing", {})["total_seconds"] = self.elapsed()
        result["timing"] = dict(self.state["timing"])
        result["source_limitations"] = [
            item for item in result.get("source_limitations", []) if item.get("impact") != "none"
        ]
        pending_scientific_reviews = [
            copy.deepcopy(item)
            for item in self.state.get("manual_review", [])
            if item.get("origin", "scientific") == "scientific"
            and item.get("status") == "needs_human_review"
        ]
        result.setdefault("execution_status", result.get("status", "partial"))
        result["scientific_review_status"] = (
            "pending_human" if pending_scientific_reviews else "none"
        )
        result["human_review_count"] = len(pending_scientific_reviews)
        result["scientific_review_items"] = pending_scientific_reviews
        self.state["last_result"] = result
        self.save()
        return result
