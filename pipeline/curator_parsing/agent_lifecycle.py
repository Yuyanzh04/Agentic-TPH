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
            self.state["no_progress_recovery_steps"] = 0
            self.state["no_progress_recovery_turn"] = None
        else:
            self.state["no_progress_steps"] = int(self.state.get("no_progress_steps", 0)) + 1
        return directory_progress

    @staticmethod
    def _recovery_action_signature(action):
        return json.dumps(
            {"tool": action.get("tool"), "args": action.get("args") or {}},
            ensure_ascii=False,
            sort_keys=True,
            default=str,
        )

    def _same_recovery_action_scope(self, attempted, candidate, observation):
        attempted_tool = attempted.get("tool")
        if attempted_tool != candidate.get("tool"):
            return False
        attempted_args = attempted.get("args") or {}
        candidate_args = candidate.get("args") or {}
        if attempted_args == candidate_args:
            return True
        if attempted_tool == "read_text":
            if attempted_args.get("unit_id") != candidate_args.get("unit_id"):
                return False
            try:
                attempted_start = max(0, int(attempted_args.get("offset", 0)))
                candidate_start = max(0, int(candidate_args.get("offset", 0)))
                attempted_end = attempted_start + max(
                    1, int(attempted_args.get("max_chars", 12000))
                )
                candidate_end = candidate_start + max(
                    1, int(candidate_args.get("max_chars", 12000))
                )
            except (TypeError, ValueError):
                return True
            return max(attempted_start, candidate_start) < min(attempted_end, candidate_end)
        if attempted_tool in {"read_image", "render_region", "collect_image"}:
            scope_keys = ("unit_id", "bbox", "relative_bbox", "dpi", "reader_role", "reread_reason")
            return all(attempted_args.get(key) == candidate_args.get(key) for key in scope_keys)
        if attempted_tool == "read_memory" and attempted_args.get("unit_ids"):
            return sorted(set(attempted_args.get("unit_ids") or [])) == sorted(
                set(candidate_args.get("unit_ids") or [])
            ) and (attempted_args.get("reading_document_asset_ids") or []) == (
                candidate_args.get("reading_document_asset_ids") or []
            )
        return False

    def _no_progress_recovery_candidates(self, attempted, observation):
        """Derive a short executable menu from current source state and indexed guidance."""
        args = attempted.get("args") or {}
        scope_ids = list(args.get("unit_ids") or [])
        for key in ("unit_id", "source_unit_id"):
            if args.get(key):
                scope_ids.append(args[key])
        if isinstance(observation, dict):
            for key in ("unit_id", "source_unit_id"):
                if observation.get(key):
                    scope_ids.append(observation[key])
            result_unit = observation.get("unit")
            if isinstance(result_unit, dict) and result_unit.get("unit_id"):
                scope_ids.append(result_unit["unit_id"])
            sources = observation.get("sources")
            if isinstance(sources, dict):
                scope_ids.extend(sources.keys())
            for evidence_id in observation.get("evidence_ids") or []:
                scope_ids.extend(self.source_roots([evidence_id]))
        for record_id in args.get("record_ids") or []:
            record = self.state.get("records", {}).get(record_id) or {}
            scope_ids.extend(self.source_roots(record.get("source", {}).get("evidence_ids", [])))
        scope_ids = list(dict.fromkeys(uid for uid in scope_ids if uid in self.catalog))
        if not scope_ids:
            scope_ids = list(self.remaining_sources()[:4])

        enabled = {definition["function"]["name"] for definition in self.definitions}
        executable = {
            "read_text",
            "read_memory",
            "inspect_table",
            "read_table",
            "read_rows",
            "read_image",
            "render_region",
            "assess_sources",
        }
        prior_ineffective = {
            entry.get("action_signature")
            for entry in self.state.get("no_progress_recovery_history", [])
            if entry.get("made_progress") is False
        }
        candidates = []
        seen = set()
        for unit_id in scope_ids[:6]:
            guidance = self._error_recovery_guidance(
                "RepeatedReadNoNewInformation",
                failed_tool=attempted.get("tool"),
                unit_ids=[unit_id],
                record_ids=args.get("record_ids"),
            )
            for suggestion in guidance.get("actions", []):
                tool = suggestion.get("tool")
                tool_args = suggestion.get("args") or {}
                steps = suggestion.get("steps") or []
                if steps:
                    step_tools = [step.get("tool") for step in steps if isinstance(step, dict)]
                    if (
                        len(step_tools) != len(steps)
                        or len(steps) > 3
                        or any(step_tool not in enabled for step_tool in step_tools)
                        or any(
                            step_tool
                            not in {
                                "reading_guide",
                                "write_code",
                                "run_code",
                                "inspect_table",
                                "read_table",
                                "read_rows",
                            }
                            for step_tool in step_tools
                        )
                        or any(step_tool in {"write_code", "run_code"} for step_tool in step_tools)
                        and not self.allow_execution
                    ):
                        continue
                    try:
                        from .tool_feedback import require_arguments

                        for step in steps:
                            require_arguments(
                                step["tool"], step.get("args") or {}, self.definitions
                            )
                    except (KeyError, TypeError, ValueError):
                        continue
                    candidate_action = {"tool": "__recovery_sequence__", "args": {"steps": steps}}
                    display_tool = " → ".join(step_tools)
                else:
                    if tool not in executable or tool not in enabled:
                        continue
                    try:
                        from .tool_feedback import require_arguments

                        require_arguments(tool, tool_args, self.definitions)
                    except (KeyError, TypeError, ValueError):
                        continue
                    candidate_action = {"tool": tool, "args": tool_args}
                    display_tool = tool
                signature = self._recovery_action_signature(candidate_action)
                if (
                    signature in seen
                    or signature in prior_ineffective
                    or self._same_recovery_action_scope(attempted, candidate_action, observation)
                ):
                    continue
                seen.add(signature)
                priority = {
                    "read_text": 0,
                    "inspect_table": 1,
                    "read_table": 1,
                    "read_rows": 1,
                    "render_region": 2,
                    "read_image": 2,
                    "assess_sources": 3,
                    "read_memory": 4,
                    "__recovery_sequence__": 2,
                }.get(candidate_action["tool"], 5)
                candidates.append(
                    {
                        "candidate_id": f"route_{len(candidates) + 1}",
                        "purpose": suggestion.get("purpose")
                        or f"Execute {display_tool} on the registered source scope.",
                        "tool": candidate_action["tool"],
                        "args": candidate_action["args"],
                        "display_tool": display_tool,
                        "source_unit_ids": [unit_id],
                        "_priority": priority,
                    }
                )
        candidates.sort(key=lambda item: (item.pop("_priority"), item["candidate_id"]))
        candidates = candidates[:5]
        for index, candidate in enumerate(candidates, start=1):
            candidate["candidate_id"] = f"route_{index}"
        return candidates

    def _no_progress_gap(self, attempted, observation):
        args = attempted.get("args") or {}
        scope_ids = list(args.get("unit_ids") or [])
        if args.get("unit_id"):
            scope_ids.append(args["unit_id"])
        if isinstance(observation, dict):
            sources = observation.get("sources")
            if isinstance(sources, dict):
                scope_ids.extend(sources.keys())
            if observation.get("unit_id"):
                scope_ids.append(observation["unit_id"])
        scope_ids = list(dict.fromkeys(uid for uid in scope_ids if uid in self.catalog))
        remaining = self.remaining_sources()
        relevant = [uid for uid in remaining if not scope_ids or uid in scope_ids]
        if not relevant:
            relevant = remaining[:8]
        unresolved = []
        for uid in relevant[:8]:
            unit = self.catalog[uid]
            coverage = self._source_text_coverage(uid)
            item = {"unit_id": uid, "unit_type": unit.get("unit_type")}
            if coverage is not None:
                item["remaining_char_spans"] = coverage["remaining_char_spans"]
            assessment = self.state.get("source_assessments", {}).get(uid)
            item["assessment_status"] = (assessment or {}).get("status", "unassessed")
            unresolved.append(item)
        return {
            "status": "no_executable_alternative",
            "trigger_tool": attempted.get("tool"),
            "affected_unit_ids": scope_ids[:8],
            "registered_unresolved_sources": unresolved,
            "available_tools": sorted({d["function"]["name"] for d in self.definitions}),
            "instruction": (
                "No different executable read/inspection route was derivable from the current registered scope. "
                "Open source-scope notes are organizational metadata and do not block completion. "
                "Continue with a different registered source/tool only if it can change the requested result, "
                "or surface the concrete missing capability. "
                "Do not repeat the same ineffective action scope."
            ),
        }

    @staticmethod
    def _recovery_choice_tool(candidates):
        candidate_ids = [candidate["candidate_id"] for candidate in candidates]
        return _tool(
            "choose_recovery_action",
            "Choose exactly one candidate_id from the supplied executable recovery routes. The host will execute the stored tool and arguments; this selection itself is not evidence.",
            {"candidate_id": {"type": "string", "enum": candidate_ids}},
            ["candidate_id"],
        )

    @staticmethod
    def _recovery_observation_summary(observation, attempted=None):
        """Return a typed, compact execution receipt without replaying source bodies."""
        if not isinstance(observation, Mapping):
            return {}
        if observation.get("result_type") == "tool_execution_result_v1":
            return dict(observation)

        attempted = attempted if isinstance(attempted, Mapping) else {}
        attempted_args = attempted.get("args") or {}
        tool = attempted.get("tool") or observation.get("tool")
        result_status = observation.get("status")
        failed = bool(observation.get("error_type")) or result_status in {"failed", "error"}
        summary = {
            "result_type": "tool_execution_result_v1",
            "execution_status": "failed" if failed else "returned",
            "success": not failed,
        }
        if tool:
            summary["tool"] = tool
        if result_status is not None:
            summary["status"] = result_status
        elif tool == "inspect_state" and isinstance(observation.get("selected_records"), list):
            summary["status"] = "success" if not failed else "failed"

        for key in (
            "error_type",
            "failed_step",
            "unit_id",
            "source_unit_id",
            "offset",
            "limit",
            "next_offset",
            "total_sources",
            "returned_sources",
            "coverage_complete",
            "selected_char_span",
            "read_char_spans",
            "remaining_char_spans",
            "executed_tools",
            "requested_limit",
            "returned_units",
            "total_units",
            "unit_count",
            "record_count",
            "returned_records",
            "total_records",
            "next_unit_offset",
            "next_record_offset",
            "page_projection",
        ):
            value = observation.get(key)
            if value is None:
                continue
            if key in {"read_char_spans", "remaining_char_spans"} and isinstance(value, list):
                summary[key] = value[:16]
                if len(value) > 16:
                    summary[key + "_omitted_count"] = len(value) - 16
            elif key == "executed_tools" and isinstance(value, list):
                summary[key] = value[:8]
                if len(value) > 8:
                    summary[key + "_omitted_count"] = len(value) - 8
            else:
                summary[key] = value

        selected_records = observation.get("selected_records")
        directory_records = observation.get("records")
        is_inspect_state = tool == "inspect_state"
        if isinstance(selected_records, list) or (
            is_inspect_state and isinstance(directory_records, list)
        ):
            explicit_record_lookup = isinstance(selected_records, list)
            records = selected_records if explicit_record_lookup else directory_records
            summary["result_kind"] = (
                "inspect_state_page" if explicit_record_lookup else "inspect_state_directory_page"
            )
            if observation.get("selected_records_projection") is not None:
                summary["selected_records_projection"] = observation["selected_records_projection"]
            for key in ("requested_count", "returned_count"):
                if key in observation:
                    summary[key] = observation[key]
            selected_ids = []
            for record in records:
                if not isinstance(record, Mapping):
                    continue
                record_id = (
                    record.get("record_id") or record.get("observation_id") or record.get("id")
                )
                if record_id is not None:
                    selected_ids.append(record_id)
            summary["record_ids"] = selected_ids[:128]
            summary["record_id_count"] = len(selected_ids)
            if len(selected_ids) > 128:
                summary["record_ids_omitted_count"] = len(selected_ids) - 128

            requested_ids = attempted_args.get("record_ids")
            if isinstance(requested_ids, list):
                summary["requested_record_ids"] = requested_ids[:128]
                summary["requested_record_id_count"] = len(requested_ids)
                if len(requested_ids) > 128:
                    summary["requested_record_ids_omitted_count"] = len(requested_ids) - 128

            remaining_ids = observation.get("remaining_record_ids")
            if isinstance(remaining_ids, list):
                summary["remaining_record_ids"] = remaining_ids[:128]
                summary["remaining_record_count"] = len(remaining_ids)
                if len(remaining_ids) > 128:
                    summary["remaining_record_ids_omitted_count"] = len(remaining_ids) - 128

            review_issues = observation.get("current_review_issues")
            if isinstance(review_issues, list):
                summary["review_issue_count"] = len(review_issues)
                issue_codes = []
                for issue in review_issues:
                    if isinstance(issue, Mapping):
                        code = issue.get("code") or issue.get("issue_code")
                        if code:
                            issue_codes.append(code)
                summary["review_issue_codes"] = issue_codes[:32]
                if len(issue_codes) > 32:
                    summary["review_issue_codes_omitted_count"] = len(issue_codes) - 32

        evidence_ids = observation.get("evidence_ids")
        if isinstance(evidence_ids, list) and evidence_ids:
            summary["evidence_ids"] = evidence_ids[:16]
            if len(evidence_ids) > 16:
                summary["evidence_ids_omitted_count"] = len(evidence_ids) - 16
        sources = observation.get("sources")
        if isinstance(sources, Mapping):
            summary["returned_source_ids"] = list(sources)[:24]
            summary["returned_source_count"] = len(sources)
            summary["returned_source_read_status"] = {
                uid: item.get("read_status")
                for uid, item in list(sources.items())[:24]
                if isinstance(item, Mapping) and item.get("read_status") is not None
            }
        recovery = observation.get("no_progress_recovery")
        if isinstance(recovery, Mapping):
            summary["recovery_status"] = recovery.get("status")
        return summary

    def _recovery_source_state(self, pending, attempted, observation):
        """Show real read coverage for candidate sources, separate from directory browsing."""
        ids = []
        args = (attempted or {}).get("args") or {}
        for key in ("unit_id", "source_unit_id"):
            if args.get(key):
                ids.append(args[key])
        ids.extend(args.get("unit_ids") or [])
        if isinstance(observation, Mapping):
            for key in ("unit_id", "source_unit_id"):
                if observation.get(key):
                    ids.append(observation[key])
            ids.extend(observation.get("returned_source_ids") or [])
        for candidate in (pending or {}).get("candidates", []):
            ids.extend(candidate.get("source_unit_ids") or [])
            candidate_args = candidate.get("args") or {}
            for key in ("unit_id", "source_unit_id"):
                if candidate_args.get(key):
                    ids.append(candidate_args[key])
            ids.extend(candidate_args.get("unit_ids") or [])
        ids = list(dict.fromkeys(uid for uid in ids if uid in self.catalog))
        if not ids:
            ids = list(self.remaining_sources()[:8])
        units = []
        for uid in ids[:12]:
            item = self._memory_directory_entry(uid)
            coverage = self._source_text_coverage(uid)
            if coverage is not None:
                item["read_char_spans"] = coverage["read_char_spans"][:16]
                item["remaining_char_spans"] = coverage["remaining_char_spans"][:16]
                item["text_coverage_complete"] = coverage["coverage_complete"]
                item["text_length"] = coverage["text_length"]
            units.append(item)
        return {
            "total_source_units": len(self.catalog),
            "remaining_unassessed_source_count": len(self.remaining_sources()),
            "relevant_source_units": units,
            "instruction": (
                "read_char_spans and remaining_char_spans come from saved original-source "
                "receipts. A directory preview is not a source read."
            ),
        }

    def _latest_recovery_failure(self, pending):
        saved = (pending or {}).get("latest_choice_error")
        if isinstance(saved, Mapping):
            return dict(saved)
        calls = getattr(self.backend, "calls", []) or []
        if calls:
            call = calls[-1]
            if call.get("stage") == "recovery_choice" and call.get("status") == "failed":
                evidence = call.get("evidence") or {}
                return {
                    "status": "failed",
                    "error_type": call.get("error_type"),
                    "error_code": evidence.get("error_code"),
                }
        return None

    def _build_recovery_choice_request(self, pending, attempted=None, observation=None):
        """Build the isolated one-choice request; never replay the ordinary planner transcript."""
        candidates = list((pending or {}).get("candidates") or [])
        if not candidates:
            raise ValueError("controlled recovery requires at least one executable candidate")
        planner = self.backend.roles["planner"]
        native = planner.tool_mode == "native"
        attempted = attempted or (pending or {}).get("trigger_action") or {}
        observation = observation or (pending or {}).get("trigger_observation") or {}
        observation_summary = self._recovery_observation_summary(observation, attempted)
        candidate_views = [
            {
                "candidate_id": item.get("candidate_id"),
                "purpose": item.get("purpose"),
                "tool": item.get("tool"),
                "display_tool": item.get("display_tool"),
                "args": item.get("args") or {},
                "source_unit_ids": item.get("source_unit_ids") or [],
            }
            for item in candidates
        ]
        payload = {
            "current_extraction_goal": self.goal,
            "attempted_action_that_led_to_recovery": attempted,
            "latest_tool_result": observation_summary,
            "latest_recovery_request_failure": self._latest_recovery_failure(pending),
            "source_read_state": self._recovery_source_state(
                pending, attempted, observation_summary
            ),
            "directory_navigation": self._directory_navigation_context(),
            "executable_recovery_candidates": candidate_views,
            "decision_rule": (
                "Choose one listed candidate_id only. Candidate actions are executable "
                "host-stored routes, not scientific findings. Directory browsing and "
                "recovery selection are not evidence. Continue ordinary source reading "
                "after the chosen action runs."
            ),
        }
        if native:
            system = (
                "Select exactly one supplied recovery candidate. Call the native "
                "choose_recovery_action tool once with its candidate_id; do not call "
                "another tool or submit findings."
            )
            options = {"tool_choice": "required", "parallel_tool_calls": False}
        else:
            system = (
                "Return exactly one JSON object of the form "
                '{"action":"tool","tool":"choose_recovery_action","args":{"candidate_id":"..."}}, '
                "using a candidate_id listed in the supplied menu. Do not return another "
                "tool, multiple actions, or scientific findings."
            )
            options = {}
        return ModelRequest(
            role="planner",
            stage="recovery_choice",
            system=system,
            content=(
                ContentBlock(
                    "text",
                    text=json.dumps(
                        self.wire_ids(payload),
                        ensure_ascii=False,
                        default=str,
                    ),
                ),
            ),
            budget=self.request.budget,
            tools=(self._recovery_choice_tool(candidates),),
            messages=(),
            options=options,
        )

    def _select_no_progress_recovery(self, candidate_id, *, usage=None, call_id=None):
        pending = self.state.get("no_progress_recovery_pending")
        if not pending:
            raise ValueError("No controlled recovery choice is pending.")
        candidate = next(
            (
                item
                for item in pending.get("candidates", [])
                if item.get("candidate_id") == candidate_id
            ),
            None,
        )
        if candidate is None:
            raise ValueError("candidate_id is not in the host-provided recovery menu.")
        action = (
            {"action": "tool", "tool": "__recovery_sequence__", "args": candidate["args"]}
            if candidate.get("tool") == "__recovery_sequence__"
            else {"action": "tool", "tool": candidate["tool"], "args": candidate["args"]}
        )
        history = self.state.setdefault("no_progress_recovery_history", [])
        history.append(
            {
                "trigger_turn": pending.get("trigger_turn"),
                "choice_turn": int(self.state.get("turns", 0)),
                "candidate_id": candidate_id,
                "purpose": candidate.get("purpose"),
                "selected_action": action,
                "action_signature": self._recovery_action_signature(action),
                "model_usage": usage or {},
                "model_call_id": call_id,
                "status": "selected",
            }
        )
        log_index = len(history) - 1
        self.state["no_progress_recovery_pending"] = None
        self.state["pending"] = action
        self.save()
        return action, log_index

    def _execute_recovery_sequence(self, steps):
        """Run a bounded existing guidance sequence and restore its main-flow guide."""
        if not isinstance(steps, list) or not steps or len(steps) > 3:
            raise ValueError("recovery sequence must contain one to three registered steps")
        enabled = {definition["function"]["name"] for definition in self.definitions}
        executed = []
        evidence_ids = []
        original_guide_present = "active_reading_guide" in self.state
        original_guide = self.state.get("active_reading_guide")
        original_guide_history = copy.deepcopy(self.state.get("reading_guide_history", []))
        internal_guide_events = []
        guide_history_conflict = False
        try:
            for step in steps:
                tool = step.get("tool") if isinstance(step, dict) else None
                args = step.get("args") or {} if isinstance(step, dict) else {}
                if tool not in enabled:
                    return {
                        "status": "failed",
                        "error_type": "RecoveryToolUnavailable",
                        "failed_step": tool,
                        "executed_tools": [item["tool"] for item in executed],
                        "recovery_steps": executed,
                        "instruction": "No later sequence step was executed.",
                    }
                started = time.monotonic()
                history_before_step = copy.deepcopy(self.state.get("reading_guide_history", []))
                try:
                    result = self.call(tool, args, persist=False)
                except Exception as exc:
                    executed.append(
                        {
                            "tool": tool,
                            "status": "failed",
                            "error_type": type(exc).__name__,
                            "error": str(exc),
                            "seconds": time.monotonic() - started,
                        }
                    )
                    self.save()
                    return {
                        "status": "failed",
                        "error_type": type(exc).__name__,
                        "failed_step": tool,
                        "executed_tools": [item["tool"] for item in executed],
                        "recovery_steps": executed,
                        "instruction": "The failed execution is not source evidence; later steps were not executed.",
                    }
                finally:
                    if tool == "reading_guide":
                        history_after_step = copy.deepcopy(
                            self.state.get("reading_guide_history", [])
                        )
                        appended_events = history_after_step[len(history_before_step) :]
                        if (
                            history_after_step[: len(history_before_step)] == history_before_step
                            and len(appended_events) == 1
                            and isinstance(appended_events[0], Mapping)
                            and appended_events[0].get("kind") == args.get("kind")
                        ):
                            internal_guide_events.append(appended_events[0])
                        else:
                            guide_history_conflict = True
                step_status = result.get("status") if isinstance(result, dict) else None
                executed.append(
                    {
                        "tool": tool,
                        "status": step_status or "returned",
                        "result": result,
                        "seconds": time.monotonic() - started,
                    }
                )
                if isinstance(result, dict):
                    evidence_ids.extend(result.get("evidence_ids") or [])
                self.save()
                if (
                    step_status in {"failed", "error"}
                    or isinstance(result, dict)
                    and result.get("error_type")
                ):
                    return {
                        "status": "failed",
                        "error_type": (result or {}).get("error_type", "RecoveryStepFailed"),
                        "failed_step": tool,
                        "executed_tools": [item["tool"] for item in executed],
                        "recovery_steps": executed,
                        "instruction": "The failed execution is not source evidence; later steps were not executed.",
                    }
            return {
                "status": "executed",
                "executed_tools": [item["tool"] for item in executed],
                "recovery_steps": executed,
                "evidence_ids": list(dict.fromkeys(evidence_ids)),
                "instruction": "This reports completed tool execution only; interpret any returned source observations normally.",
            }
        finally:
            if internal_guide_events and not guide_history_conflict:
                current_history = copy.deepcopy(self.state.get("reading_guide_history", []))
                appended_events = current_history[len(original_guide_history) :]
                expected_active_guide = internal_guide_events[-1].get("kind")
                if (
                    current_history[: len(original_guide_history)] == original_guide_history
                    and appended_events == internal_guide_events
                    and self.state.get("active_reading_guide") == expected_active_guide
                ):
                    if original_guide_present:
                        self.state["active_reading_guide"] = original_guide
                    else:
                        self.state.pop("active_reading_guide", None)
                    self.save()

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
        self.state["no_progress_recovery_steps"] = 0
        self.state["no_progress_recovery_turn"] = None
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
            self.state["no_progress_recovery_pending"] = None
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
            recovery_pending = self.state.get("no_progress_recovery_pending")
            definitions = (
                [self._recovery_choice_tool(recovery_pending["candidates"])]
                if recovery_pending and recovery_pending.get("candidates")
                else list(self.definitions)
            )
            if native and not recovery_pending:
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
            if not recovery_pending and callable(phase_tools):
                definitions = phase_tools(definitions)
            if not recovery_pending and getattr(self, "reading_batch_mode", "direct") == "direct":
                from .tcr_harness import filter_direct_planner_tools

                definitions = filter_direct_planner_tools(definitions)
            protocol = (
                "This is a controlled recovery choice. Call choose_recovery_action exactly once with one supplied candidate_id; do not submit or call another tool. The host executes the selected stored action, then ordinary reading resumes."
                if recovery_pending
                else (
                    "Use the provided native function tools for every action, including submit."
                    if native
                    else 'Return one JSON object: {"action":"tool","tool":"name","args":{...}} '
                    'or {"action":"submit","completion_status":"complete","findings":[{"record_ids":["r1"],"evidence_ids":["e1"],"summary":"supported finding"}],"unresolved":[],"source_limitations":[]}. '
                    "For submit, set completion_status to complete or incomplete from your own judgement; do not treat source assessments, file registration, human review, or an unresolved list as completion gates. Use actual saved record IDs and observed evidence IDs; findings entries are objects, never strings."
                )
            )
            if recovery_pending:
                protocol += "\nExecutable recovery menu: " + json.dumps(
                    [
                        {
                            key: candidate[key]
                            for key in (
                                "candidate_id",
                                "purpose",
                                "display_tool",
                                "source_unit_ids",
                            )
                            if key in candidate
                        }
                        for candidate in recovery_pending.get("candidates", [])
                    ],
                    ensure_ascii=False,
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
                phase_request_hook(definitions)
                if not recovery_pending and callable(phase_request_hook)
                else None
            )
            try:
                if phase_request is not None:
                    response = self.backend.generate(phase_request)
                elif recovery_pending:
                    response = self.backend.generate(
                        self._build_recovery_choice_request(
                            recovery_pending,
                            recovery_pending.get("trigger_action"),
                            recovery_pending.get("trigger_observation"),
                        )
                    )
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
                            stage="recovery_choice" if recovery_pending else None,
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
                if recovery_pending and isinstance(recovery_pending, dict):
                    failure_evidence = call_journal.get("evidence") or {}
                    recovery_pending["latest_choice_error"] = {
                        "status": "failed",
                        "error_type": type(exc).__name__,
                        "error_code": failure_evidence.get("error_code"),
                    }
                    self.state["no_progress_recovery_pending"] = recovery_pending
                    self.save()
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
                            else {"action": "choose_recovery_action", **arguments}
                            if name == "choose_recovery_action"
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
                if recovery_pending and isinstance(recovery_pending, dict):
                    recovery_pending["latest_choice_error"] = {
                        "status": "rejected",
                        "error_type": "InvalidRecoveryAction",
                        "error_code": None,
                    }
                    self.state["no_progress_recovery_pending"] = recovery_pending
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
            if recovery_pending and len(actions) != 1:
                result = {
                    "status": "partial",
                    "unresolved": [
                        {
                            "reason": "invalid_recovery_choice",
                            "detail": "Expected exactly one recovery candidate selection.",
                        }
                    ],
                }
                recovery_pending["latest_choice_error"] = {
                    "status": "rejected",
                    "error_type": "InvalidRecoveryChoice",
                    "error_code": None,
                }
                self.state["no_progress_recovery_pending"] = recovery_pending
                if native:
                    for _, rejected_call_id in actions:
                        self.record_tool_observation(
                            {
                                "status": "rejected",
                                "error_type": "InvalidRecoveryChoice",
                                "error": "Select exactly one supplied recovery route.",
                            },
                            rejected_call_id,
                        )
                else:
                    self.state["messages"].append(
                        {"role": "user", "content": json.dumps(result, ensure_ascii=False)}
                    )
                self.save()
                continue
            self.state["turns"] += 1
            stop = False
            for action, tool_call_id in actions:
                recovery_log_index = None
                progress_before = self._progress_signature()
                action_started = time.monotonic()
                if (
                    action.get("action") == "tool"
                    and action.get("tool") == "choose_recovery_action"
                ):
                    action = {"action": "choose_recovery_action", **(action.get("args") or {})}
                try:
                    if recovery_pending and action.get("action") != "choose_recovery_action":
                        raise ValueError(
                            "A recovery candidate selection is required before normal tools can be called."
                        )
                    if action.get("action") == "choose_recovery_action":
                        usage = response.usage or response.evidence.get("usage") or {}
                        action, recovery_log_index = self._select_no_progress_recovery(
                            action.get("candidate_id"),
                            usage=usage,
                            call_id=response.response_ref or response.evidence.get("call_id"),
                        )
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
                    observation = (
                        self._execute_recovery_sequence((action.get("args") or {}).get("steps"))
                        if action.get("tool") == "__recovery_sequence__"
                        else self.call(action["tool"], action.get("args") or {}, persist=False)
                    )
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
                    if recovery_pending and isinstance(recovery_pending, dict):
                        recovery_pending["latest_choice_error"] = {
                            "status": "rejected",
                            "error_type": type(exc).__name__,
                            "error_code": None,
                        }
                        self.state["no_progress_recovery_pending"] = recovery_pending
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
                directory_progress = self._advance_no_progress_counter(
                    action, observation, progress_before, progress_after
                )
                if recovery_log_index is not None:
                    recovery_entry = self.state["no_progress_recovery_history"][recovery_log_index]
                    recovery_entry["execution"] = {
                        "tool": action.get("tool"),
                        "executed_tools": observation.get("executed_tools", [action.get("tool")]),
                        "status": observation.get("status", "returned"),
                        "error_type": observation.get("error_type"),
                        "unit_id": observation.get("unit_id")
                        or (observation.get("unit") or {}).get("unit_id"),
                        "evidence_ids": observation.get("evidence_ids", []),
                        "directory_progress": directory_progress,
                    }
                    recovery_entry["status"] = (
                        "failed" if observation.get("status") in {"failed", "error"} else "executed"
                    )
                    recovery_entry["execution_seconds"] = time.monotonic() - action_started
                    recovery_entry["made_progress"] = progress_after != progress_before
                no_progress_steps = int(self.state.get("no_progress_steps", 0))
                if (
                    no_progress_steps >= _NO_PROGRESS_WINDOW_ACTIONS
                    and getattr(self, "reading_batch_mode", "direct") != "direct"
                ):
                    candidates = self._no_progress_recovery_candidates(action, observation)
                    self.state["no_progress_steps"] = 0
                    self.state["no_progress_recovery_turn"] = int(self.state.get("turns", 0))
                    self.state["no_progress_recovery_steps"] = 0
                    if candidates:
                        self.state["no_progress_recovery_pending"] = {
                            "trigger_turn": int(self.state.get("turns", 0)),
                            "trigger_action": {
                                "tool": action.get("tool"),
                                "args": action.get("args") or {},
                            },
                            "trigger_observation": self._recovery_observation_summary(observation),
                            "candidates": candidates,
                        }
                        observation["no_progress_recovery"] = {
                            "status": "choice_required",
                            "candidates": [
                                {
                                    key: candidate[key]
                                    for key in (
                                        "candidate_id",
                                        "purpose",
                                        "display_tool",
                                        "source_unit_ids",
                                    )
                                    if key in candidate
                                }
                                | (
                                    {"tool": candidate["tool"]}
                                    if not candidate.get("display_tool")
                                    else {}
                                )
                                for candidate in candidates
                            ],
                            "instruction": (
                                "Select one listed candidate on the next turn. The host will execute its exact registered tool and arguments. "
                                "The selector and directory metadata are not source evidence; continue normal reading after execution."
                            ),
                        }
                    else:
                        self.state["no_progress_recovery_pending"] = None
                        observation["no_progress_recovery"] = self._no_progress_gap(
                            action, observation
                        )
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
