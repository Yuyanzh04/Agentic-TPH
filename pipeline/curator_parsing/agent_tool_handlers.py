"""Reading, literal-binding, script, and record tool handlers mixin for `ArticleAgent`."""

from __future__ import annotations

from .agent_common import (
    Path,
    _INSPECT_STATE_PAGE_SIZE,
    _READ_TEXT_PAGE_CHARS,
    _deepcopy,
    _dumpable,
    bind_fields,
    dt,
    field_root,
    handle_literal_tool,
    json,
    normalize_material_update,
    os,
    public,
    run_article_analysis_code,
    signal,
    subprocess,
    uuid,
    visual_sensitive_paths,
)


class ArticleToolHandlersMixin:
    def _call(self, name, args):
        if name not in {d["function"]["name"] for d in self.definitions}:
            raise ValueError("tool not enabled: " + name)
        if name in {
            "normalization_rules",
            "resolve_mhc_reference",
            "register_normalization_definitions",
            "normalize_values",
            "compare_values",
        }:
            from .normalization_tools import handle

            return public(handle(self, name, args))
        if name in {"transcribe_region", "inspect_glyph", "read_transcription"}:
            result = public(handle_literal_tool(self, name, args))
            if name in {"transcribe_region", "read_transcription"}:
                return self._compact_transcription_feedback(result)
            return result
        for handler in (
            self._handle_session_tool,
            self._handle_text_or_visual_tool,
            self._handle_table_tool,
            self._handle_execution_tool,
            self._handle_record_tool,
        ):
            result = handler(name, args)
            if result is not None:
                return result
        raise ValueError("unknown tool")

    def _handle_session_tool(self, name, args):
        if name == "select_images":
            selected = args["unit_ids"]
            if selected and any(not u.get("content_path") for u in self.observed(selected)):
                raise ValueError("select_images requires observed image IDs")
            unchanged = set(selected) == set(self.state["active_image_ids"])
            self.state["active_image_ids"] = list(dict.fromkeys(selected))
            self.save()
            return {
                "status": "already_selected" if unchanged else "images_selected",
                "active_image_ids": self.state["active_image_ids"],
                "reading_instruction": "These saved pixels are attached to your next request. Selecting them does not transcribe them. Read and save supported facts, call read_image for another reader, or isolate unresolved fields; another identical selection supplies no new evidence.",
            }
        if name == "reopen_review":
            index = int(args["item_index"]) - 1
            if (
                not str(args["reason"]).strip()
                or index < 0
                or index >= len(self.state["manual_review"])
            ):
                raise ValueError(
                    "Choose an existing one-based manual_review index and explain the new approach or corrected impact"
                )
            entry = self.state["manual_review"].pop(index)
            self.state.setdefault("manual_review_history", []).append(
                {
                    **entry,
                    "status": "reopened_by_agent",
                    "reopen_reason": args["reason"],
                }
            )
            self._mark_semantic_progress()
            self.save()
            return {
                "status": "reopened",
                "item": entry,
                "pending_record_ids": self.pending_record_ids(),
                "remaining_source_units": self.pending_source_scopes(),
            }
        if name == "update_notebook":
            if not args or set(args) - {"plan", "notes", "materials"}:
                raise ValueError("Supply plan, notes, and/or material documents")

            # Validate and stage the complete request before changing any saved
            # notebook state. The run loop saves state after tool errors, so an
            # invalid later material must not persist an earlier partial update.
            staged_plan = None
            staged_notes = None
            if "plan" in args:
                if not isinstance(args["plan"], list):
                    raise ValueError("plan must be an array")
                staged_plan = _deepcopy(args["plan"])
                for item in staged_plan:
                    if (
                        not isinstance(item, dict)
                        or not str(item.get("step") or "").strip()
                        or item.get("status")
                        not in {"pending", "in_progress", "done", "human_review"}
                    ):
                        raise ValueError("Each plan step needs text and a valid status")
                    self.source_roots(item.get("unit_ids") or [])
            if "notes" in args:
                if not isinstance(args["notes"], str):
                    raise ValueError("notes must be text")
                staged_notes = args["notes"]

            updated_materials = []
            staged_material_updates = []
            if "materials" in args:
                if not isinstance(args["materials"], list):
                    raise ValueError("materials must be an array")
                known_assets = {
                    item.get("asset_id")
                    for item in self.manifest.get("assets", [])
                    if item.get("asset_id")
                }
                documents = self.state["notebook"].get("materials", {})
                if not isinstance(documents, dict):
                    raise ValueError("saved material documents must be an object")
                seen_asset_ids = set()
                for update in args["materials"]:
                    normalized = normalize_material_update(
                        update, agent=self, known_assets=known_assets
                    )
                    asset_id = normalized["asset_id"]
                    if asset_id in seen_asset_ids:
                        raise ValueError("materials can update each asset at most once per batch")
                    seen_asset_ids.add(asset_id)
                    previous = documents.get(asset_id)
                    prior_revision = int((previous or {}).get("revision", 0))
                    comparable_previous = (
                        {key: value for key, value in previous.items() if key != "revision"}
                        if isinstance(previous, dict)
                        else None
                    )
                    if comparable_previous != normalized:
                        normalized["revision"] = prior_revision + 1
                        staged_material_updates.append((asset_id, normalized))
                        updated_materials.append(
                            {
                                "asset_id": asset_id,
                                "revision": normalized["revision"],
                                "status": "updated" if previous else "created",
                            }
                        )
                    else:
                        updated_materials.append(
                            {
                                "asset_id": asset_id,
                                "revision": prior_revision,
                                "status": "unchanged",
                            }
                        )

            if staged_plan is not None:
                self.state["notebook"]["plan"] = staged_plan
            if "notes" in args:
                self.state["notebook"]["notes"] = staged_notes
            if staged_material_updates:
                documents = self.state["notebook"].setdefault("materials", {})
                for asset_id, normalized in staged_material_updates:
                    documents[asset_id] = normalized

            self.save()
            return {
                "status": "notebook_saved",
                "plan_and_notes_saved": bool({"plan", "notes"} & set(args)),
                "materials": updated_materials,
                "reading_document_path": "reading_document.md",
                "instruction": (
                    "Only the listed material groups were updated; other saved "
                    "documents remain unchanged. The Markdown reading document is "
                    "current. Revise a material entry by upserting that same asset_id."
                ),
            }
        if name == "read_history":
            messages = self.state["messages"]
            limit = max(1, min(int(args.get("limit", 12)), 50))
            start = int(
                args.get("start", 0 if args.get("query") else max(0, len(messages) - limit))
            )
            if start < 0:
                start = max(0, len(messages) + start)
            query = str(args.get("query") or "").casefold()
            history_call_ids = {
                call.get("id")
                for message in messages
                for call in message.get("tool_calls", [])
                if call.get("function", {}).get("name") == "read_history"
            }

            def is_history_lookup(message):
                calls = message.get("tool_calls", [])
                return (
                    bool(calls)
                    and all(call.get("id") in history_call_ids for call in calls)
                    or message.get("role") == "tool"
                    and message.get("tool_call_id") in history_call_ids
                )

            selected = [
                {"message_index": i, "message": m}
                for i, m in enumerate(messages)
                if i >= start
                and (
                    not query
                    or not is_history_lookup(m)
                    and query in json.dumps(m, ensure_ascii=False).casefold()
                )
            ]
            requested_budget = max(
                1,
                int(args.get("max_chars", self.request.budget.initial_context_chars)),
            )
            effective_budget = max(
                1,
                min(
                    requested_budget,
                    int(self.request.budget.initial_context_chars),
                ),
            )
            budget = effective_budget
            offset = max(0, int(args.get("content_offset", 0)))
            page = []
            next_start = selected[limit]["message_index"] if len(selected) > limit else None
            next_offset = 0
            for index, item in enumerate(selected[:limit]):
                message = dict(item["message"])
                content = str(message.get("content") or "")
                begin = offset if index == 0 else 0
                end = min(len(content), begin + budget)
                message["content"] = content[begin:end]
                page.append(
                    {
                        **item,
                        "message": message,
                        "content_offset": begin,
                        "content_characters": len(content),
                        "content_truncated": end < len(content),
                    }
                )
                budget -= end - begin
                if end < len(content):
                    next_start, next_offset = item["message_index"], end
                    break
                if budget <= 0:
                    next_start = (
                        selected[index + 1]["message_index"] if index + 1 < len(selected) else None
                    )
                    break
            return {
                "messages": page,
                "total_messages": len(messages),
                "next_start": next_start,
                "next_content_offset": next_offset,
                "requested_max_chars": requested_budget,
                "effective_max_chars": effective_budget,
                "history_page_projection": "exact_char_range_v1",
            }
        if name == "focus_sources":
            selected = args["unit_ids"]
            if not isinstance(selected, list):
                raise ValueError("focus_sources needs an array of source/evidence IDs")
            roots = self.source_roots(selected)
            already_active = roots == set(self.state.get("active_source_units") or [])
            self.state["active_source_units"] = sorted(roots)
            self.state["active_evidence_ids"] = [
                uid for uid in selected if uid in self.state["observed"]
            ]
            coverage_hints = []
            for uid in sorted(roots):
                coverage = self._source_text_coverage(uid)
                if coverage is not None:
                    coverage_hints.append(
                        {
                            "unit_id": uid,
                            "coverage_hint": self._text_next_action(uid, coverage),
                        }
                    )
            self.save()
            return {
                "status": "already_active" if already_active else "context_selected",
                "active_source_units": sorted(roots),
                "remaining_source_units": self.pending_source_scopes(),
                "coverage_hints": coverage_hints,
                "instruction": (
                    "Complete saved evidence for these sources is now in working_sources. "
                    "Use it for supported records or submission; selecting it again adds no "
                    "information. Read only if a task-relevant fact is missing, and use "
                    "assess_sources only for a source-scope decision that actually needs saving."
                    if getattr(self, "reading_batch_mode", "direct") == "direct"
                    else "Complete saved evidence for these sources is now in working_sources. Read that content and collect/record/assess it. Selecting it again adds no information. Only switch focus when another source is needed. This does not mark anything complete or excluded."
                ),
            }
        if name == "inspect_state":
            if args.get("record_ids"):
                ids = args["record_ids"]
                missing = [rid for rid in ids if rid not in self.state["records"]]
                if missing:
                    raise ValueError("Unknown saved record IDs: " + ", ".join(missing))
                # Return every explicitly requested scientific record that fits
                # the current request budget. Complete provenance remains persisted;
                # this projection prioritizes exact values, decisions, and evidence IDs.
                budget = max(1, int(self.request.budget.initial_context_chars))
                page_ids, selected = [], []
                for rid in ids:
                    item = self._compact_science_record(self.state["records"][rid])
                    trial = selected + [item]
                    trial_result = {
                        "selected_records": trial,
                        "selected_records_projection": "science_core_v1",
                    }
                    if (
                        len(json.dumps(trial_result, ensure_ascii=False, default=str)) > budget
                        and selected
                    ):
                        break
                    selected = trial
                    page_ids.append(rid)
                remaining_ids = ids[len(page_ids) :]
                compact = {
                    "selected_records": selected,
                    "selected_records_projection": "science_core_v1",
                }
                compact.update(
                    {
                        "requested_count": len(ids),
                        "returned_count": len(page_ids),
                        "remaining_record_ids": remaining_ids,
                    }
                )
                compact["current_review_issues"] = [
                    public(issue)
                    for review in self.state["reviews"]
                    if not review.get("superseded")
                    for issue in review.get("fields", [])
                    if issue.get("observation_id") in page_ids
                    and issue.get("observation_id") not in review.get("superseded_record_ids", [])
                    and issue.get("status") != "pass"
                ]
                from .tcr_harness import evaluate_domain_records

                compact["domain_status"] = evaluate_domain_records(
                    self.state, self.state["observed"]
                )
                compact["instruction"] = (
                    "Returned records include their exact scientific field values, admission "
                    "decision, label/association claims, and source/evidence IDs. Full source "
                    "locators and field-level extraction details remain saved in the session. "
                    "If remaining_record_ids is non-empty, only those records did not fit this "
                    "request's character budget."
                )
                return compact
            offset = max(0, int(args.get("offset", 0)))
            requested_limit = int(args.get("limit", _INSPECT_STATE_PAGE_SIZE))
            limit = max(1, min(_INSPECT_STATE_PAGE_SIZE, requested_limit))
            units = list(self.state["observed"].values())
            records = list(self.state["records"].values())
            unit_page = units[offset : offset + limit]
            record_page = records[offset : offset + limit]
            self.state["record_context_offset"] = offset
            self.state["record_context_limit"] = limit
            return {
                "status": "saved_state_reference",
                "page_projection": "inspect_state_directory_v1",
                "units": [
                    {
                        "unit_id": unit["unit_id"],
                        "locator": self._compact_source_locator(unit.get("locator", {})),
                        "kind": unit["unit_type"],
                    }
                    for unit in unit_page
                ],
                "records": [
                    {
                        "observation_id": record["observation_id"],
                        "source_unit_ids": sorted(
                            self.source_roots(record["source"]["evidence_ids"])
                        ),
                        "field_names": sorted(record.get("fields", {})),
                        "identity_fields": self._record_identity_summary(record),
                        "field_evidence_ids": record["source"].get("field_evidence_ids", {}),
                        "presentation": (
                            "Directory entry; inspect_state(record_ids=[this ID]) "
                            "restores exact fields and provenance."
                        ),
                    }
                    for record in record_page
                ],
                "offset": offset,
                "limit": limit,
                "requested_limit": requested_limit,
                "returned_units": len(unit_page),
                "returned_records": len(record_page),
                "total_units": len(units),
                "total_records": len(records),
                "unit_count": len(units),
                "record_count": len(records),
                "source": "saved_state",
                "domain_status": __import__(
                    "pipeline.curator_parsing.tcr_harness", fromlist=["evaluate_domain_records"]
                ).evaluate_domain_records(self.state, self.state["observed"]),
                "next_unit_offset": (
                    offset + len(unit_page) if offset + len(unit_page) < len(units) else None
                ),
                "next_record_offset": (
                    offset + len(record_page) if offset + len(record_page) < len(records) else None
                ),
                "instruction": (
                    (
                        "This is a bounded saved-observation/record directory. Use explicit "
                        "record_ids when a particular saved record needs its complete fields. "
                        "Use saved source evidence directly; read a source only when a "
                        "task-relevant detail is missing."
                    )
                    if getattr(self, "reading_batch_mode", "direct") == "direct"
                    else (
                        "This is a bounded saved-observation/record directory. "
                        "Use explicit record_ids for complete exact records; use "
                        "read_text/read_rows/read_memory for exact source evidence."
                    )
                ),
            }
        return None

    def _handle_text_or_visual_tool(self, name, args):
        if name == "search_source_text":
            from .source_search import search_source_text

            asset_id = args.get("asset_id")
            if asset_id and self._is_file_backed_pdf(asset_id):
                result = self._search_document(
                    str(asset_id),
                    str(args.get("query") or "").strip(),
                    offset=int(args.get("offset", 0)),
                    limit=min(40, max(1, int(args.get("max_results", 2)))),
                    context=min(240, max(0, int(args.get("context_chars", 160)))),
                )
            elif asset_id:
                selected_catalog = {
                    uid: unit
                    for uid, unit in self.catalog.items()
                    if str(unit.get("asset_id")) == str(asset_id)
                }
                result = search_source_text(
                    selected_catalog, args, coverage_provider=self._source_text_coverage
                )
            elif args.get("unit_ids") or not self.file_backed_pdf_asset_ids:
                result = search_source_text(
                    self.catalog, args, coverage_provider=self._source_text_coverage
                )
            else:
                offset = max(0, int(args.get("offset", 0)))
                limit = min(40, max(1, int(args.get("max_results", 2))))
                context = min(240, max(0, int(args.get("context_chars", 160))))
                query = str(args.get("query") or "").strip()
                matches = []
                total_candidates = matched_units = total_occurrences = searched_units = 0
                # File-backed PDFs are searched as whole documents below.
                # Excluding their catalog row/page anchors avoids reporting
                # the same text once from the PDF and again from a saved row.
                non_pdf_catalog = {
                    uid: unit
                    for uid, unit in self.catalog.items()
                    if str(unit.get("asset_id")) not in self.file_backed_pdf_asset_ids
                }
                catalog_result = search_source_text(
                    non_pdf_catalog,
                    {**args, "offset": offset, "max_results": limit},
                    coverage_provider=self._source_text_coverage,
                )
                catalog_total = int(catalog_result.get("total_matches", 0) or 0)
                matches.extend(catalog_result.get("matches") or [])
                total_candidates += catalog_total
                matched_units += int(catalog_result.get("matched_units", 0) or 0)
                total_occurrences += int(
                    catalog_result.get("total_match_occurrences", catalog_total) or 0
                )
                searched_units += int(catalog_result.get("searched_text_units", 0) or 0)
                consumed = len(matches)
                # Fetch only the current global page from each source in stable
                # order; PDF hit 41+ stays addressable without materializing
                # every PDF's first 40 previews.
                for pdf_asset_id in sorted(self.file_backed_pdf_asset_ids):
                    local_offset = max(0, offset - total_candidates)
                    remaining = max(0, limit - consumed)
                    doc_result = self._search_document(
                        pdf_asset_id,
                        query,
                        offset=local_offset,
                        limit=max(1, remaining),
                        context=context,
                    )
                    pdf_total = int(doc_result.get("total_matches", 0) or 0)
                    pdf_matches = list(doc_result.get("matches") or [])
                    if remaining:
                        matches.extend(pdf_matches[:remaining])
                        consumed += len(pdf_matches[:remaining])
                    total_candidates += pdf_total
                    total_occurrences += int(
                        doc_result.get("total_match_occurrences", pdf_total) or 0
                    )
                    matched_units += int(doc_result.get("matched_units", 0) or 0)
                    searched_units += int(doc_result.get("searched_text_units", 0) or 0)
                next_offset = offset + len(matches)
                if next_offset >= total_candidates:
                    next_offset = None
                result = {
                    "query": query,
                    "matches": matches,
                    "matched_units": matched_units,
                    "total_candidates": total_candidates,
                    "total_matches": total_candidates,
                    "total_match_occurrences": total_occurrences,
                    "searched_text_units": searched_units,
                    "offset": offset,
                    "limit": limit,
                    "returned_matches": len(matches),
                    "next_offset": next_offset,
                    "truncated": next_offset is not None,
                    "preview_only": True,
                    "match_characters": len(json.dumps(matches, ensure_ascii=False, default=str)),
                    "match_char_budget": 2800,
                }
            seen_candidates = self.state.setdefault("semantic_search_candidate_ids", {})
            new_candidate = False
            for match in result.get("matches") or []:
                unit_id = str(match.get("candidate_id") or match.get("unit_id") or "")
                if unit_id and unit_id not in seen_candidates:
                    seen_candidates[unit_id] = True
                    new_candidate = True
            if new_candidate:
                self._mark_semantic_progress()
            self._remember_search_lookup(args, result)
            return result
        if name == "read_text":
            if args.get("asset_id") and self._is_file_backed_pdf(args.get("asset_id")):
                return self._read_file_backed_pdf(args)
            if isinstance(args.get("unit_ids"), list) and len(args["unit_ids"]) == 1:
                root_unit = self.catalog.get(args["unit_ids"][0])
                if (
                    root_unit
                    and root_unit.get("unit_role") == "document_source"
                    and self._is_file_backed_pdf(root_unit.get("asset_id"))
                ):
                    return self._read_file_backed_pdf(
                        {
                            **args,
                            "asset_id": str(root_unit["asset_id"]),
                        }
                    )
            if isinstance(args.get("unit_id"), str):
                requested_unit = self.catalog.get(args["unit_id"])
                if (
                    requested_unit
                    and requested_unit.get("unit_role") == "document_source"
                    and self._is_file_backed_pdf(requested_unit.get("asset_id"))
                ):
                    return self._read_file_backed_pdf(
                        {
                            **args,
                            "asset_id": str(requested_unit["asset_id"]),
                        }
                    )
            if "unit_ids" in args or "asset_id" in args:
                return self._read_text_batch(args)
            if not isinstance(args.get("unit_id"), str):
                raise ValueError("read_text requires unit_id, unit_ids, or asset_id")
            unit = self.unit(args["unit_id"])
            text = str(unit.get("text") or "")
            start, requested_limit = (
                args.get("offset", 0),
                args.get("max_chars", max(1, len(text))),
            )
            if (
                not isinstance(start, int)
                or not isinstance(requested_limit, int)
                or start < 0
                or start > len(text)
                or requested_limit < 1
            ):
                raise ValueError("invalid text offset or max_chars")
            limit = min(requested_limit, _READ_TEXT_PAGE_CHARS)
            page_limit_applied = limit < requested_limit
            end = min(len(text), start + limit)
            base = (
                (unit["locator"].get("char_span") or [0])[0]
                if unit["unit_id"] in self.state["observed"]
                else 0
            )
            span = [base + start, base + end]
            roots = self.source_roots([unit["unit_id"]])
            source_id = next(iter(roots)) if len(roots) == 1 else None
            coverage_before = self._source_text_coverage(source_id) if source_id else None
            existing = next(
                (
                    u
                    for u in self.state["observed"].values()
                    if u.get("unit_type") == "native_text"
                    and u["locator"].get("char_span") == span
                    and u.get("text") == text[start:end]
                    and self.source_roots([u["unit_id"]]) == roots
                ),
                None,
            )
            if (
                source_id
                and coverage_before
                and self._span_is_covered(span, coverage_before["read_char_spans"])
                and existing is None
            ):
                coverage = self._source_text_coverage(source_id)
                selected_coverage = self._source_text_coverage(source_id, selected_span=span)
                evidence_ids = selected_coverage["evidence_ids"]
                return {
                    "read_text_projection": "already_covered_v1",
                    "status": "already_covered",
                    "unit_id": unit["unit_id"],
                    "source_unit_id": source_id,
                    "selected_char_span": span,
                    "selected_text": text[start:end],
                    "source_characters": coverage["text_length"],
                    "requested_max_chars": requested_limit,
                    "effective_max_chars": limit,
                    "page_limit_applied": page_limit_applied,
                    "next_offset": end if end < len(text) else None,
                    "next_unread_span": (
                        coverage["remaining_char_spans"][0]
                        if coverage["remaining_char_spans"]
                        else None
                    ),
                    "coverage_complete": coverage["coverage_complete"],
                    "source_coverage": coverage,
                    "evidence_ids": evidence_ids,
                    "evidence_units": [{"unit_id": evidence_id} for evidence_id in evidence_ids],
                    "next_action": self._text_next_action(source_id, coverage),
                }

            observed = existing or self.register(
                unit,
                "native_text",
                {**unit["locator"], "char_span": span},
                text=text[start:end],
                raw_transcription=unit.get("raw_transcription"),
                raw_transcription_scope="original source unit offsets; char_span gives selected range",
            )
            coverage = self._source_text_coverage(source_id) if source_id else None
            selected_coverage = (
                self._source_text_coverage(source_id, selected_span=span) if source_id else None
            )
            newly_covered = None
            if coverage is not None:
                previous_covered = coverage_before["covered_characters"] if coverage_before else 0
                newly_covered = max(0, coverage["covered_characters"] - previous_covered)
            result = {
                "unit": public(observed),
                "next_offset": end if end < len(text) else None,
                "source_characters": len(text),
                "status": "already_observed" if existing else "observed",
                "coverage_extended": bool(newly_covered),
                "newly_covered_characters": newly_covered,
                "instruction": (
                    "The exact selected source range is inline. If next_offset is set, "
                    "continue with read_text using the same unit_id and offset=next_offset; "
                    "do not treat a partial page as full-source coverage. Repeating a "
                    "covered range adds no evidence."
                ),
                "requested_max_chars": requested_limit,
                "effective_max_chars": limit,
                "page_limit_applied": page_limit_applied,
            }
            if coverage is not None:
                result.update(
                    {
                        "source_unit_id": source_id,
                        "coverage_complete": coverage["coverage_complete"],
                        "source_coverage": coverage,
                        "evidence_ids": selected_coverage["evidence_ids"],
                        "next_action": self._text_next_action(source_id, coverage),
                    }
                )
            return result
        if name == "read_image":
            if args.get("workspace_path"):
                return self._read_workspace_image(args)
            if not args.get("unit_id"):
                raise ValueError(
                    "read_image requires workspace_path/source_path or a legacy saved unit_id"
                )
            if args["unit_id"] in self.catalog:
                return {
                    "status": "requires_original_render",
                    "unit_id": args["unit_id"],
                    "instruction": "This is an original catalog source, not rendered evidence. Call collect_image with this same unit_id and question to render, read, save its observations; or render_region to inspect it first.",
                }
            observed = self.observed([args["unit_id"]])[0]
            if not observed.get("content_path"):
                raise ValueError(
                    "read_image requires saved original image pixels; render_region first"
                )
            return self.read_visual(
                observed,
                args["question"],
                reader_role=args.get("reader_role", "visual_reader"),
                reread_reason=args.get("reread_reason"),
            )
        if name in {"render_region", "collect_image"}:
            if args.get("asset_id") and args.get("page") is not None:
                asset_id = str(args["asset_id"])
                if not self._is_file_backed_pdf(asset_id):
                    raise ValueError("asset_id/page rendering requires an in-scope PDF asset")
                asset, document = self._document_text(asset_id)
                parent = self._document_parent(asset_id, asset, document)
                page = args["page"]
                if type(page) is not int or page < 1:
                    raise ValueError("page must be a positive PDF page number")
                unit = {
                    **parent,
                    "locator": {
                        **(parent.get("locator") or {}),
                        "asset_id": asset_id,
                        "member_path": asset.get("member_path"),
                        "page": page,
                        "coordinate_space": "pdf_points",
                    },
                }
            else:
                unit = self.unit(args["unit_id"])
            if (
                name == "collect_image"
                and unit.get("content_path")
                and unit["unit_id"] in self.state["observed"]
                and not args.get("bbox")
                and "dpi" not in args
            ):
                reader_role = args.get("reader_role", "visual_reader")
                reread_reason = args.get("reread_reason")
                cached = self._cached_visual_collect(
                    unit,
                    args["question"],
                    reader_role,
                    args.get("record_ids"),
                )
                if cached is not None and (
                    cached.get("question_reused")
                    and cached.get("record_ids_reused")
                    or reread_reason is None
                ):
                    return cached
                return self.read_visual(
                    unit,
                    args["question"],
                    collect=True,
                    record_ids=args.get("record_ids"),
                    reader_role=reader_role,
                    reread_reason=reread_reason,
                )
            loc = unit["locator"]
            render_request = {
                "asset_id": unit["asset_id"],
                "member_path": loc.get("member_path"),
                "page": loc.get("page"),
                "frame": loc.get("frame"),
                "bbox": args.get("bbox"),
                "dpi": args.get("dpi", loc.get("render_dpi", 300)),
                "media_member": loc.get("media_member"),
            }
            existing = next(
                (
                    value
                    for value in self.state["observed"].values()
                    if value.get("render_request") == render_request
                ),
                None,
            )
            if existing is not None:
                self.show_image(existing)
                if name == "collect_image":
                    reader_role = args.get("reader_role", "visual_reader")
                    reread_reason = args.get("reread_reason")
                    if reread_reason is None:
                        cached = self._cached_visual_collect(
                            existing,
                            args["question"],
                            reader_role,
                            args.get("record_ids"),
                        )
                        if cached is not None:
                            return cached
                    return self.read_visual(
                        existing,
                        args["question"],
                        collect=True,
                        record_ids=args.get("record_ids"),
                        reader_role=reader_role,
                        reread_reason=reread_reason,
                    )
                if (
                    not self.backend.roles["planner"].image_input
                    and existing.get("visual_observation") is None
                ):
                    # Rendering is persisted before the visual-reader request.
                    # A transient provider failure can therefore leave valid
                    # cached pixels without any saved reading. Reuse those pixels
                    # and retry the missing visual step instead of reporting a
                    # successful render cache hit.
                    return self.read_visual(existing, args["question"])
                return {
                    "unit": public(existing),
                    "status": "already_rendered",
                    "reading_instruction": "These exact source pixels at this resolution were already rendered and are attached now. Re-rendering or selecting them again adds no information. Read the pixels and save supported facts; use read_image for an independent reader, inspect a genuinely different region/source, or defer only the still-unreadable fields. The question on render_region is an annotation, not a request to another reader.",
                }
            rendered = self.files.render_region(
                asset_id=unit["asset_id"],
                member_path=loc.get("member_path"),
                page=loc.get("page"),
                frame=loc.get("frame"),
                bbox=args.get("bbox"),
                dpi=args.get("dpi", loc.get("render_dpi", 300)),
                media_member=loc.get("media_member"),
            )
            observed = self.register(
                unit,
                "image_region",
                rendered["locator"],
                content_path=rendered["crop_path"],
                text=rendered.get("text") or unit.get("text", ""),
                context_binding=unit.get("context_binding"),
                render_request=render_request,
            )
            self.show_image(observed)
            question = args["question"]
            if name == "collect_image":
                return self.read_visual(
                    observed,
                    question,
                    collect=True,
                    record_ids=args.get("record_ids"),
                    reader_role=args.get("reader_role", "visual_reader"),
                    reread_reason=args.get("reread_reason"),
                )
            if self.backend.roles["planner"].image_input:
                return {
                    "unit": public(observed),
                    "image": "attached to planner",
                    "reading_instruction": "Rendering is complete. Read the attached pixels yourself alongside the original legend; this tool does not transcribe or answer questions. Save the supported in-scope observations with record_facts. A remaining unreadable detail does not erase other readable panels.",
                }
            return self.read_visual(observed, question)
        return None

    def _handle_table_tool(self, name, args):
        if name == "read_table":
            unit = self.unit(args["unit_id"])
            if unit.get("unit_type") not in {"table", "native_table"}:
                raise ValueError("read_table requires a native table, not a PDF page")
            if unit.get("unit_type") == "native_table":
                return {
                    "unit": public(
                        self.attach_native_cell_evidence(
                            unit,
                            include_rows=True,
                            include_raw_cells=self._table_metadata_eager(unit),
                        )
                    )
                }
            roots = self.source_roots([unit["unit_id"]])
            existing = next(
                (
                    u
                    for u in self.state["observed"].values()
                    if u.get("unit_type") == "native_table"
                    and self.source_roots([u["unit_id"]]) == roots
                ),
                None,
            )
            if existing is not None:
                return {
                    "unit": public(
                        self.attach_native_cell_evidence(
                            existing,
                            include_rows=True,
                            include_raw_cells=self._table_metadata_eager(existing),
                        )
                    ),
                    "reused_original_table": True,
                }
            loc = unit["locator"]
            if "rows" in unit:
                native_rows = unit["rows"]
            elif unit.get("table_payload"):
                native_rows = self._table_rows(unit)
            else:
                reader, _, _ = self._table_reader(unit)
                native_rows = list(reader.iter_rows(loc["sheet"]))
            date_cells = [
                {
                    "row": row_number,
                    "column": column,
                    "native_type": type(value).__name__,
                }
                for row_number, row in enumerate(native_rows, 1)
                for column, value in enumerate(row, 1)
                if isinstance(value, (dt.datetime, dt.date, dt.time))
            ]
            rows = [
                [
                    value.isoformat()
                    if isinstance(value, (dt.datetime, dt.date, dt.time))
                    else value
                    for value in row
                ]
                for row in native_rows
            ]
            observed = self.register(
                unit,
                "native_table",
                loc,
                native_date_cells=date_cells,
                dimensions={
                    "rows": len(rows),
                    "columns": max(map(len, rows), default=0),
                },
                indexing="Original physical rows and columns start at 1; headers are included. Native date/time cells are ISO strings with original cell types listed separately; never infer gene names from dates.",
            )
            reference = self._table_payloads.save(
                observed["unit_id"],
                rows,
                raw_cells=unit.get("raw_cells")
                if isinstance(unit.get("raw_cells"), list)
                else None,
            )
            observed["preview_rows"] = [
                {"row": i, "values": row} for i, row in enumerate(rows[:5], 1)
            ]
            observed["table_payload"] = {"version": 1, "path": reference}
            return {
                "unit": public(
                    self.attach_native_cell_evidence(
                        observed,
                        include_rows=True,
                        include_raw_cells=self._table_metadata_eager(observed),
                    )
                )
            }
        if name == "table_reading_guide":
            return self.load_reading_guide("table")
        if name == "inspect_table":
            from .sources.table_structure import inspect_table_structure

            parent = self.unit(args["unit_id"])
            if parent.get("unit_type") not in {"table", "native_table"}:
                from .tool_feedback import ToolInputError

                raise ToolInputError(
                    "unit_id",
                    args["unit_id"],
                    "Select a catalog table or observed native_table. PDF pages and native_text are not native table units; load the pdf guide for text or the image guide for a rendered/scanned table.",
                    reusable={
                        "source_unit_id": parent["unit_id"],
                        "source_type": parent.get("unit_type"),
                    },
                )
            if parent.get("unit_type") != "native_table":
                parent = self._call("read_table", {"unit_id": args["unit_id"]})["unit"]
            parent = self._table_view(parent, include_rows=True)
            uid = parent["unit_id"]
            found = next(
                (
                    (key, value)
                    for key, value in self.state["table_inventories"].items()
                    if value["unit_id"] == uid
                ),
                None,
            )
            if found:
                inventory_id, entry = found
            else:
                inventory_id = (
                    self.request.scope.article_id
                    + "::table_inventory::"
                    + str(len(self.state["table_inventories"]) + 1)
                )
                path = (
                    self.root
                    / "source_work"
                    / "table_reports"
                    / ("inventory-" + str(len(self.state["table_inventories"]) + 1) + ".jsonl")
                )
                structure = inspect_table_structure(
                    parent["rows"],
                    raw_cells=parent.get("raw_cells"),
                    metadata={
                        **(parent.get("locator") or {}),
                        "native_date_cells": parent.get("native_date_cells") or [],
                        **(parent.get("native_metadata") or {}),
                    },
                    report_path=path,
                )
                evidence = self.register(
                    parent,
                    "table_structure",
                    parent["locator"],
                    summary=structure["summary"],
                    report_path=str(path),
                    scope="complete physical structure scan; scientific meanings require source-grounded block confirmation",
                )
                entry = {
                    "unit_id": uid,
                    "structure": {
                        key: value
                        for key, value in structure.items()
                        if key not in {"blocks", "anomalies"}
                    },
                    "evidence_id": evidence["unit_id"],
                }
                self.state["table_inventories"][inventory_id] = entry
                self.save()
            self.state.setdefault("table_presentation", {})[uid] = "structure_only"
            return {
                "inventory_id": inventory_id,
                "unit_id": uid,
                "evidence_id": entry["evidence_id"],
                "summary": entry["structure"]["summary"],
                "preview_rows": [
                    {"row": i, "values": row} for i, row in enumerate(parent["rows"][:5], 1)
                ],
                "column_indices": list(range(1, entry["structure"]["summary"]["max_width"] + 1)),
                "column_name_candidates": parent["rows"][0] if parent["rows"] else [],
                "header_note": "The first physical row is a header candidate, not an inferred schema; confirm multi-row headers and first-column row names from the source.",
                "report_path": entry["structure"]["report_path"],
                "instruction": "Statistics and first-five-row preview only; complete data remain inside native tools. Use read_table_report(kind=blocks or anomalies, inventory_id, offset, limit) for structural detail and read_rows for explicitly selected cells. Use deterministic bulk copying for full target ranges.",
            }
        if name == "read_table_report":
            offset, limit = int(args.get("offset", 0)), int(args.get("limit", 100))
            if offset < 0 or limit < 1:
                raise ValueError("report offset must be nonnegative and limit positive")
            kind = args["kind"]
            if kind in {"blocks", "anomalies"}:
                entry = self.state["table_inventories"][args["inventory_id"]]
                if kind == "blocks":
                    values = self._table_structure(entry)["blocks"]
                else:
                    values = [
                        json.loads(line)
                        for line in Path(entry["structure"]["report_path"]).read_text().split("\n")
                        if line.strip() and json.loads(line).get("kind") == "anomaly"
                    ]
            else:
                run = self.table_copy_runs()[args["run_id"]]
                if kind == "coverage":
                    values = [
                        {
                            key: value
                            for key, value in block.items()
                            if key not in {"record_ids", "row_unit_ids"}
                        }
                        for block in run["result"].get(
                            "blocks", [run["result"].get("copy_coverage", {})]
                        )
                    ]
                elif kind == "errors":
                    values = run["result"].get("errors", [])
                else:
                    values = [self.state["records"][rid] for rid in run["result"]["record_ids"]]
            page, size = [], 0
            for value in values[offset : offset + limit]:
                count = len(json.dumps(value, ensure_ascii=False, default=str))
                if page and size + count > self.request.budget.initial_context_chars:
                    break
                page.append(public(value))
                size += count
            return {
                "kind": kind,
                "items": page,
                "total_items": len(values),
                "offset": offset,
                "next_offset": offset + len(page) if offset + len(page) < len(values) else None,
            }
        if name == "collect_table_blocks":
            from .facts.native_table import collect_blocks

            entry = self.state["table_inventories"][args["inventory_id"]]
            identical = next(
                (
                    (key, value)
                    for key, value in self.state["table_block_runs"].items()
                    if value["inventory_id"] == args["inventory_id"]
                    and value["arguments"]["blocks"] == args["blocks"]
                    and (value["arguments"].get("normalization_rules") or {})
                    == (args.get("normalization_rules") or {})
                ),
                None,
            )
            if identical:
                key, run = identical
                return {
                    "run_id": key,
                    "status": "already_copied",
                    "copied_rows": run["result"].get("count", 0),
                    "verification_status": run["verification_status"],
                    "instruction": "These exact source rows and mapping are already saved. Use read_table_report for exact values; do not copy the same rows again.",
                }
            run_id = (
                self.request.scope.article_id
                + "::table_run::"
                + str(len(self.state["table_block_runs"]) + 1)
            )
            path = (
                self.root
                / "source_work"
                / "table_reports"
                / ("run-" + str(len(self.state["table_block_runs"]) + 1) + ".jsonl")
            )
            arguments = {
                **args,
                "unit_id": entry["unit_id"],
                "structure": self._table_structure(entry),
                "report_path": str(path),
            }
            result = collect_blocks(self, arguments)
            self.state["table_block_runs"][run_id] = {
                "inventory_id": args["inventory_id"],
                "unit_id": entry["unit_id"],
                "arguments": {key: value for key, value in arguments.items() if key != "structure"},
                "result": result,
                "verification_status": "not_requested",
            }
            if result.get("record_ids") or result.get("source_scope_complete"):
                self._mark_semantic_progress()
            self.save()
            response = {
                "run_id": run_id,
                "status": result["status"],
                "copied_rows": result.get("count", 0),
                "block_count": len(result.get("blocks", [])),
                "report_path": result.get("report_path"),
                "errors": result.get("errors", []),
                "verification_status": "not_requested",
                "instruction": "All candidate rows and exact IDs are saved by run_id. Use read_table_report for rows and coverage. Scientific mappings are the extracting agent's source-grounded decisions. No need to retype cells or all record IDs.",
            }
            return response
        if name == "collect_table":
            from .facts.native_table import collect

            # Catalog and observed table IDs refer to the same original cells.
            # Reuse the native receipt so callers need not switch ID namespaces.
            if self.unit(args["unit_id"]).get("unit_type") == "table":
                native = self._call("read_table", {"unit_id": args["unit_id"]})["unit"]
                args = {**args, "unit_id": native["unit_id"]}
            result = collect(self, args)
            if "run_id" not in result:
                return result
            if not result.get("reused") and result.get("record_ids"):
                self._mark_semantic_progress()
            return {
                "run_id": result["run_id"],
                "status": result["status"],
                "copied_rows": result.get("count", 0),
                "reused": result.get("reused", False),
                "verification_status": result.get("verification_status"),
                "instruction": "All candidate rows and exact IDs are saved by run_id. Use read_table_report for records and coverage; do not retype or recopy them.",
            }
        if name == "read_rows":
            unit = self.unit(args["unit_id"])
            locator = unit["locator"]
            if not locator.get("sheet"):
                raise ValueError("read_rows requires a selected table unit")
            if "rows" in unit or unit.get("table_payload"):
                table_rows = (
                    unit.get("rows")
                    if isinstance(unit.get("rows"), list)
                    else self._table_rows(unit)
                )
                start, limit = int(args.get("start", 1)), int(args.get("limit", 1000))
                if start < 1 or limit < 1:
                    raise ValueError("row range must be positive")
                result = {
                    "rows": [
                        {"values": row, "locator": {"row": i}}
                        for i, row in enumerate(table_rows, 1)
                        if start <= i < start + limit
                    ]
                }
            else:
                result = self.files.preview_rows(
                    unit["asset_id"],
                    locator["sheet"],
                    start=args.get("start", 1),
                    limit=args.get("limit", 1000),
                    member_path=locator.get("member_path"),
                )
            rows = []
            roots = self.source_roots([unit["unit_id"]])
            requested_rows = result["rows"]
            raw_cells = self._table_raw_cells(unit) if args.get("include_cell_metadata") else None
            metadata = {}
            if args.get("include_cell_metadata"):
                for row in requested_rows:
                    raw_row = self._table_raw_row(unit, row["locator"]["row"], raw_cells=raw_cells)
                    if raw_row is not None:
                        metadata[row["locator"]["row"]] = raw_row
            selected_rows, chars = [], 0
            for row in requested_rows:
                size = len(json.dumps(row, ensure_ascii=False, default=str))
                if row["locator"]["row"] in metadata:
                    size += len(
                        json.dumps(metadata[row["locator"]["row"]], ensure_ascii=False, default=str)
                    )
                if selected_rows and chars + size > self.request.budget.initial_context_chars:
                    break
                selected_rows.append(row)
                chars += size
            existing_rows = {
                json.dumps(u.get("locator"), sort_keys=True): u
                for u in self.state["observed"].values()
                if u.get("unit_type") in {"table_row", "native_table_row"}
            }
            for row in selected_rows:
                row_locator = {**locator, **row["locator"]}
                existing = existing_rows.get(json.dumps(row_locator, sort_keys=True))
                if existing is not None and (
                    existing.get("values") != row["values"]
                    or self.source_roots([existing["unit_id"]]) != roots
                ):
                    existing = None
                observed = existing or self.register(
                    unit,
                    "table_row",
                    row_locator,
                    values=row["values"],
                    column_index_base=1,
                    kind="row",
                    row_reference_kind="source_row",
                )
                if row_locator["row"] in metadata:
                    observed["raw_cells"] = metadata[row_locator["row"]]
                rows.append(public(observed))
            self.state["active_row_ids"] = [row["unit_id"] for row in rows]
            next_row = (
                requested_rows[len(selected_rows)]["locator"]["row"]
                if len(selected_rows) < len(requested_rows)
                else None
            )
            return {
                "rows": rows,
                "status": "partial_range" if next_row is not None else "complete_range",
                "requested_row_count": len(requested_rows),
                "returned_row_count": len(rows),
                "next_row": next_row,
                "instruction": (
                    "These exact original physical rows are saved and selected in working_sources. "
                    "A partial_range is an explicit context-sized slice, not a claim that later rows were read. "
                    + (
                        "Continue at next_row when relevant, or use run_shell for a useful bulk inspection; "
                        if self.allow_shell
                        else "Continue at next_row when relevant, or use run_code to inspect the complete native table; "
                    )
                    + "use collect_table to copy physical rows without retranscribing them. Repeating this range adds no evidence."
                ),
            }
        return None

    def _handle_execution_tool(self, name, args):
        if name == "run_shell":
            command = args.get("command")
            if not isinstance(command, str) or not command.strip():
                raise ValueError("run_shell requires a non-empty command")
            if len(command.encode("utf-8")) > 64_000:
                raise ValueError("run_shell command exceeds 64 KB")
            requested_timeout = args.get("timeout_seconds", 120)
            if isinstance(requested_timeout, bool) or not isinstance(
                requested_timeout, (int, float)
            ):
                raise ValueError("timeout_seconds must be a number")
            timeout = min(max(1.0, float(requested_timeout)), 120.0)
            wall_limit = self.request.budget.wall_seconds
            if wall_limit is not None:
                timeout = min(timeout, max(1.0, float(wall_limit)))
            self.code_root.mkdir(parents=True, exist_ok=True)
            run_id = uuid.uuid4().hex[:12]
            stdout_path = self.code_root / f"shell-{run_id}.stdout.log"
            stderr_path = self.code_root / f"shell-{run_id}.stderr.log"
            # Child tools receive only an explicit runtime environment whitelist.
            # The credential-bearing parent is non-dumpable during shell use; this
            # is a concrete procfs boundary, not universal secret isolation.
            safe_env = {
                key: os.environ[key]
                for key in (
                    "PATH",
                    "HOME",
                    "TMPDIR",
                    "LANG",
                    "LC_ALL",
                    "LC_CTYPE",
                    "PYTHONPATH",
                    "PYTHONIOENCODING",
                    "PYTHONUNBUFFERED",
                    "VIRTUAL_ENV",
                    "XDG_CACHE_HOME",
                    "MPLCONFIGDIR",
                )
                if key in os.environ
            }
            process = None
            timed_out = False
            # Exclusive creation prevents a workspace symlink from redirecting a log.
            stdout_fd = os.open(
                stdout_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600
            )
            try:
                stderr_fd = os.open(
                    stderr_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600
                )
            except BaseException:
                os.close(stdout_fd)
                stdout_path.unlink(missing_ok=True)
                raise
            with os.fdopen(stdout_fd, "wb") as stdout, os.fdopen(stderr_fd, "wb") as stderr:
                # Keep the credential-bearing Curator process non-dumpable after
                # the first shell call. A command may daemonize or outlive its
                # shell, so restoring this flag would reopen /proc/<pid>/environ.
                _dumpable(0)
                process = subprocess.Popen(
                    command,
                    shell=True,
                    cwd=self.code_root,
                    env=safe_env,
                    stdout=stdout,
                    stderr=stderr,
                    start_new_session=True,
                    preexec_fn=lambda: _dumpable(0),
                )
                try:
                    process.wait(timeout=timeout)
                except subprocess.TimeoutExpired:
                    timed_out = True
                finally:
                    # Also reap background children after normal shell exit.
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    if process.poll() is None:
                        process.wait()

            def _tail(path):
                with path.open("rb") as stream:
                    stream.seek(max(0, path.stat().st_size - 16_000))
                    return stream.read().decode("utf-8", errors="replace")

            result = {
                "status": "timeout"
                if timed_out
                else "completed"
                if process.returncode == 0
                else "failed",
                "returncode": process.returncode,
                "timed_out": timed_out,
                "stdout": _tail(stdout_path),
                "stderr": _tail(stderr_path),
                "stdout_path": str(stdout_path.relative_to(self.code_root)),
                "stderr_path": str(stderr_path.relative_to(self.code_root)),
                "cwd": str(self.code_root),
                "workspace_persistent": True,
                "execution_boundary": "verified_outer_container",
                "original_sources_read_only_by_outer_mounts": True,
                "network_policy": "outer_container_network_host",
            }
            shell_runs = self.state.setdefault("shell_runs", [])
            shell_runs.append(
                {
                    "command": command,
                    "status": result["status"],
                    "returncode": process.returncode,
                    "timed_out": timed_out,
                    "stdout_path": result["stdout_path"],
                    "stderr_path": result["stderr_path"],
                }
            )
            calls_since_record = 0
            for m in reversed(self.state.get("messages", [])):
                if m.get("role") != "assistant":
                    continue
                tcs = m.get("tool_calls") or []
                if any(
                    (tc.get("function") or {}).get("name") in {"record_facts", "collect_image"}
                    for tc in tcs
                ):
                    break
                calls_since_record += len(tcs)
            if len(shell_runs) >= 12 and calls_since_record >= 10:
                ws_list = []
                if isinstance(self.code_root, Path) and self.code_root.is_dir():
                    for p in sorted(self.code_root.iterdir()):
                        if p.name.startswith("shell-") and p.name.endswith(".log"):
                            continue
                        if p.is_dir() and p.name == "vision_notes":
                            for vp in sorted(p.iterdir())[:20]:
                                ws_list.append(f"vision_notes/{vp.name}")
                        else:
                            ws_list.append(p.name)
                result["stagnation_warning"] = (
                    f"You have executed {len(shell_runs)} run_shell commands ({calls_since_record} tool calls since last record_facts) "
                    f"and already have {len(self.state.get('records', {}))} saved records. "
                    f"Existing workspace files: {ws_list[:35]}. "
                    "Do NOT repeat directory listings or re-search already-inspected files. "
                    "If remaining fields (such as peptide or CDR3) or experimental pairs are genuinely unreported in the sources, "
                    "leave unreported fields empty, save any final records with record_facts, and call submit(completion_status='complete', ...) now."
                )
            return result
        if name == "read_workspace":
            path, run_relative_path = self._workspace_file_path(args["filename"])
            text = path.read_text(encoding="utf-8")
            offset = max(0, int(args.get("offset", 0)))
            limit = max(1, int(args.get("max_chars", self.request.budget.initial_context_chars)))
            end = min(len(text), offset + limit)
            return {
                "filename": args["filename"],
                "run_relative_path": run_relative_path,
                "text": text[offset:end],
                "char_span": [offset, end],
                "total_characters": len(text),
                "next_offset": end if end < len(text) else None,
                "evidence_kind": "generated_workspace_output",
            }
        if name in {"write_code", "read_code", "revise_code", "run_code"}:
            path = self.code_path(args["filename"])
            if name == "write_code":
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(args["code"])
                return {"saved": args["filename"]}
            if name == "read_code":
                return {"filename": args["filename"], "code": path.read_text()}
            if name == "revise_code":
                code = path.read_text()
                if not args["old"] or code.count(args["old"]) != 1:
                    raise ValueError("revision old text must match exactly once")
                path.write_text(code.replace(args["old"], args["new"], 1))
                return {"revised": args["filename"]}
            declared = sorted(self.source_roots(args.get("source_unit_ids") or []))
            execution_number = len(self.state.setdefault("script_runs", [])) + 1
            wall_limit = self.request.budget.wall_seconds
            timeout_candidates = [args.get("timeout_seconds", 120), 120]
            if wall_limit is not None:
                timeout_candidates.append(wall_limit)
            result = run_article_analysis_code(
                path.read_text(),
                manifest=self.manifest,
                scratch_root=self.code_root / ".runs" / f"execution-{execution_number:05d}",
                workspace_root=self.code_root,
                source_cache_root=self.root / "source_cache",
                timeout_seconds=min(timeout_candidates),
            )
            result_path = result.get("analysis_result_path")
            if result_path:
                result["result_filename"] = str(Path(result_path).relative_to(self.code_root))
            self.state.setdefault("script_runs", []).append(
                {
                    "filename": args["filename"],
                    "result_filename": result.get("result_filename"),
                    "status": result.get("status"),
                    "source_provenance": result.get("source_provenance"),
                }
            )
            if declared:
                accessed = {
                    (x["asset_id"], x.get("member_path")) for x in result.get("accessed_files", [])
                }
                if any(
                    (
                        self.catalog[uid]["asset_id"],
                        self.catalog[uid]["locator"].get("member_path"),
                    )
                    not in accessed
                    for uid in declared
                ):
                    return {
                        **result,
                        "evidence_registration_error": "Declared source units include an asset not accessed through article_file; output remains saved but is not evidence.",
                    }
                script_result_is_new = result.get(
                    "status"
                ) == "completed" and not self._script_result_already_saved(
                    args["filename"], declared, result
                )
                observed = self.register(
                    self.catalog[declared[0]],
                    "analysis_output",
                    {
                        "filename": args["filename"],
                        "source_locators": [self.catalog[uid]["locator"] for uid in declared],
                    },
                    source_unit_ids=declared,
                    execution=result,
                    semantic_progress=script_result_is_new,
                    extraction_ready=result.get("status") == "completed",
                    text=result.get("stdout", ""),
                    original_source_units=[
                        {
                            "unit_id": uid,
                            "asset_id": self.catalog[uid]["asset_id"],
                            "locator": public(self.catalog[uid]["locator"]),
                        }
                        for uid in declared
                    ],
                    evidence_kind="generated_analysis; declared scope does not prove source coverage",
                )
                self.save()
                return {**result, "unit": public(observed)}
            return result
        return None

    def _handle_record_tool(self, name, args):
        if name == "set_record_contract":
            ids = args.get("record_ids") or []
            sources = args.get("source_unit_ids") or []
            if sources and ids:
                from .tool_feedback import ToolInputError

                raise ToolInputError(
                    "record_ids/source_unit_ids",
                    {"record_ids": ids, "source_unit_ids": sources},
                    "Select records by record_ids OR source_unit_ids. Additional evidence belongs in semantic_evidence[].source_unit_ids.",
                    example={
                        "record_ids": ids,
                        "semantic_evidence": [
                            {
                                "source_unit_ids": sources,
                                "reason": "<your source-based interpretation>",
                            }
                        ],
                    },
                )
            if sources:
                for uid in sources:
                    self.unit(uid)
                selected_roots = self.source_roots(sources)
                ids = [
                    rid
                    for rid, record in self.state["records"].items()
                    if set(record.get("source", {}).get("evidence_ids", [])) & set(sources)
                    or self.source_roots(record.get("source", {}).get("evidence_ids", []))
                    & selected_roots
                ]
            if not ids or set(ids) - self.state["records"].keys():
                raise ValueError(
                    "set_record_contract needs saved records selected by record_ids or source_unit_ids"
                )
            import copy

            from .record_contract import attach_contract

            # Validate the entire batch before saving any declaration.
            updated = []
            for rid in dict.fromkeys(ids):
                prior = self.state["records"][rid]
                updated.append(
                    attach_contract(copy.deepcopy(prior), args, prior, self.state["observed"])
                )
            from .record_contract import validate_contract

            for record in updated:
                validate_contract(record, observed=self.state["observed"])
            contract_progress = any(
                self.state["records"].get(record["observation_id"]) != record for record in updated
            )
            for record in updated:
                self.state["records"][record["observation_id"]] = record
            if contract_progress:
                self._mark_semantic_progress()
            self.save()
            return {
                "record_ids": ids,
                "status": "agent_contract_saved",
                "raw_values_overwritten": False,
            }
        if name == "record_facts":
            from .tool_feedback import ToolInputError

            if args.get("records_path") is not None:
                if args.get("records") is not None:
                    raise ValueError("supply records inline or records_path, not both")
                records_path, _ = self._workspace_file_path(args["records_path"])
                try:
                    file_payload = json.loads(records_path.read_text(encoding="utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                    raise ValueError(
                        "records_path must contain a UTF-8 JSON array or object with a records array"
                    ) from exc
                if isinstance(file_payload, list):
                    file_rows = file_payload
                elif isinstance(file_payload, dict):
                    file_rows = file_payload.get("records")
                    if (
                        args.get("evidence_ids") is None
                        and file_payload.get("evidence_ids") is not None
                    ):
                        evidence_payload = {"evidence_ids": file_payload["evidence_ids"]}
                        args = {
                            **args,
                            "evidence_ids": self.wire_ids(evidence_payload, restore=True)[
                                "evidence_ids"
                            ],
                        }
                else:
                    file_rows = None
                if not isinstance(file_rows, list):
                    raise ToolInputError(
                        "records_path",
                        args["records_path"],
                        "The JSON file must be an array of record objects or an object containing a records array.",
                        example={
                            "records": [
                                {"fields": {"<raw_field_name>": "<source-supported value>"}}
                            ]
                        },
                    )
                args = {**args, "records": self.wire_ids(file_rows, restore=True)}
            rows = args.get("records")
            if not isinstance(rows, list) or not rows:
                missing = ["records"] if "records" not in args else []
                invalid = [] if missing else ["records"]
                error = ToolInputError(
                    "records",
                    None if missing else ("empty list" if rows == [] else type(rows).__name__),
                    "Supply a non-empty array of record objects.",
                    example={
                        "records": [{"fields": {"<raw_field_name>": "<source-supported value>"}}]
                    },
                )
                error.feedback.update(
                    required_fields=["records"],
                    missing_fields=missing,
                    invalid_fields=invalid,
                )
                raise error
            from .literal_tools import validate_transcription_references

            # Validate all references before record creation or writes.
            validate_transcription_references(self.state, rows)

            for index, item in enumerate(rows):
                if not isinstance(item, dict):
                    error = ToolInputError(
                        f"records[{index}]",
                        type(item).__name__,
                        "Each records item must be an object.",
                        example={"fields": {"<raw_field_name>": "<source-supported value>"}},
                    )
                    error.feedback.update(
                        record_index=index,
                        required_fields=["fields"],
                        invalid_fields=["record"],
                    )
                    raise error
                fields = item.get("fields")
                if not isinstance(fields, dict) or not fields:
                    missing = ["fields"] if "fields" not in item else []
                    invalid = [] if missing else ["fields"]
                    error = ToolInputError(
                        f"records[{index}].fields",
                        None if missing else ({} if fields == {} else type(fields).__name__),
                        "Each record requires a non-empty fields object. For a revision, include the existing source-supported value for every field whose evidence is being updated; field_evidence_ids alone cannot revise a record. Do not invent a value.",
                        record_id=item.get("observation_id")
                        if isinstance(item.get("observation_id"), str)
                        else None,
                        example={"fields": {"<raw_field_name>": "<source-supported value>"}},
                    )
                    error.feedback.update(
                        record_index=index,
                        required_fields=["fields"],
                        missing_fields=missing,
                        invalid_fields=invalid,
                    )
                    raise error

            saved = []
            pending = []

            # Only records with the same field evidence can be duplicates.
            # Keep the original field equality and first-match ordering.
            def evidence_key(refs):
                return tuple(sorted((field, tuple(ids)) for field, ids in refs.items()))

            by_evidence = {}
            for existing in self.state["records"].values():
                key = evidence_key(existing["source"]["field_evidence_ids"])
                by_evidence.setdefault(key, []).append(existing)

            # Allocate monotonically after the greatest article-local record ID.
            # Revisions in pending retain their existing IDs and do not consume
            # a number; every generated ID is reserved before the next row.
            record_id_prefix = self.request.scope.article_id + "::record::"
            allocated_record_ids = set(self.state["records"])
            allocated_record_ids.update(
                record.get("observation_id")
                for record in self.state["records"].values()
                if record.get("observation_id")
            )
            next_record_number = (
                max(
                    (
                        int(record_id[len(record_id_prefix) :])
                        for record_id in allocated_record_ids
                        if isinstance(record_id, str)
                        and record_id.startswith(record_id_prefix)
                        and record_id[len(record_id_prefix) :].isdecimal()
                    ),
                    default=0,
                )
                + 1
            )

            def allocate_record_id():
                nonlocal next_record_number
                allocated_record_ids.update(
                    record.get("observation_id")
                    for record in pending
                    if record.get("observation_id")
                )
                while True:
                    candidate = record_id_prefix + str(next_record_number)
                    next_record_number += 1
                    if candidate not in allocated_record_ids:
                        allocated_record_ids.add(candidate)
                        return candidate

            for value in args["records"]:
                value = dict(value)
                if (
                    value.get("evidence_ids") is None
                    and value.get("field_evidence_ids") is None
                    and args.get("evidence_ids") is not None
                ):
                    value["evidence_ids"] = args["evidence_ids"]
                updated_fields = value["fields"]
                if not isinstance(updated_fields, dict) or not updated_fields:
                    raise ValueError("fields must be a nonempty object")
                prior = self.state["records"].get(value.get("observation_id"), {})
                fields = {**prior.get("fields", {}), **updated_fields}
                prior_refs = prior.get("source", {}).get("field_evidence_ids", {})
                explicit_refs = value.get("field_evidence_ids") or {}
                # Attach a source on the host only when the active read context
                # identifies one observed unit; never guess among multiple sources.
                active_evidence_ids = [
                    uid
                    for uid in self.state.get("active_evidence_ids", [])
                    if uid in self.state.get("observed", {})
                ]
                inferred_evidence_ids = (
                    list(dict.fromkeys(active_evidence_ids))
                    if len(set(active_evidence_ids)) == 1
                    else None
                )
                if set(explicit_refs) - set(updated_fields):
                    from .tool_feedback import ToolInputError

                    raise ToolInputError(
                        "field_evidence_ids",
                        explicit_refs,
                        "Only supply evidence for fields included in this revision's fields object. Other saved fields retain their evidence.",
                        record_id=value.get("observation_id"),
                        example={
                            "allowed_fields": list(updated_fields),
                            "remove_evidence_keys": sorted(
                                set(explicit_refs) - set(updated_fields)
                            ),
                        },
                    )
                refs = {}
                for key, item in fields.items():
                    if item is None:
                        continue
                    if key not in updated_fields:
                        refs[key] = prior_refs.get(key)
                    elif key in explicit_refs:
                        refs[key] = explicit_refs[key]
                    else:
                        refs[key] = (
                            value.get("evidence_ids")
                            if value.get("evidence_ids") is not None
                            else prior_refs.get(key) or inferred_evidence_ids or []
                        )

                if (
                    not isinstance(fields, dict)
                    or not fields
                    or not refs
                    or set(refs) != {key for key, val in fields.items() if val is not None}
                ):
                    raise ValueError("record fields could not be prepared")
                image_literals = [
                    path
                    for path in visual_sensitive_paths(fields)
                    if any(
                        self.state["observed"].get(uid, {}).get("content_path")
                        for uid in refs.get(field_root(path), [])
                    )
                ]
                value["symbol_sensitive_fields"] = list(
                    dict.fromkeys([*value.get("symbol_sensitive_fields", []), *image_literals])
                )
                literal_data = bind_fields(self.state, prior, value, fields)
                for field, binding in literal_data["literal_refs"].items():
                    literal = self.state["transcriptions"][binding["transcription_id"]]
                    root_field = field_root(field)
                    refs[root_field] = list(
                        dict.fromkeys(
                            [
                                *refs[root_field],
                                literal["source_unit_id"],
                                *binding.get("interpretation_evidence_ids", []),
                            ]
                        )
                    )
                provenance = {}
                unresolved_source = False
                for field, ids in refs.items():
                    if not ids:
                        unresolved_source = True
                        continue
                    units = self.observed(ids)
                    supplied = (value.get("field_provenance") or {}).get(field)
                    if (
                        supplied is None
                        and field not in {field_root(k) for k in (value.get("literal_refs") or {})}
                        and (
                            field not in updated_fields
                            or (value.get("evidence_ids") is None and field not in explicit_refs)
                        )
                    ):
                        supplied = prior.get("field_provenance", {}).get(field)
                    if supplied is None:
                        supplied = {
                            "mechanism": "literal",
                            "evidence_precision": "source_region",
                        }
                    if not isinstance(supplied, dict):
                        raise ValueError(
                            "field_provenance values must be objects with mechanism and source_unit_ids"
                        )
                    if set(supplied.get("source_unit_ids", ids)) != set(ids):
                        raise ValueError(
                            f"Field {field}: provenance source_unit_ids must equal its observed field_evidence_ids, not catalog IDs. Omit optional field_provenance for literal reading; retain explicit provenance for actual broadcast/join."
                        )
                    if supplied.get("mechanism") not in {
                        "literal",
                        "broadcast",
                        "join",
                    }:
                        raise ValueError(
                            "field_provenance requires mechanism literal, broadcast or join"
                        )
                    provenance[field] = {
                        **supplied,
                        "source_unit_ids": ids,
                        "source_locators": [u["locator"] for u in units],
                    }
                key = evidence_key(refs)
                identical = next(
                    (
                        r["observation_id"]
                        for r in by_evidence.get(key, ())
                        if r["fields"] == fields and r["source"]["field_evidence_ids"] == refs
                    ),
                    None,
                )
                uid = value.get("observation_id") or identical or allocate_record_id()
                if value.get("observation_id") and uid not in self.state["records"]:
                    raise ValueError("revision names an unknown observation")
                all_ids = list(dict.fromkeys(uid for ids in refs.values() for uid in ids))
                from .normalization_tools import retained_normalizations

                record = {
                    "normalized_fields": retained_normalizations(
                        prior, fields, field_evidence_ids=refs
                    ),
                    "observation_id": uid,
                    "article_id": self.request.scope.article_id,
                    "fields": fields,
                    "field_provenance": provenance,
                    **literal_data,
                    "native_literal_fields": {
                        k: v
                        for k, v in prior.get("native_literal_fields", {}).items()
                        if fields.get(k) == prior.get("fields", {}).get(k)
                    },
                    "source": {
                        "article_ids": [self.request.scope.article_id],
                        "evidence_ids": all_ids,
                        "field_evidence_ids": refs,
                        "source_locators": [self.state["observed"][i]["locator"] for i in all_ids],
                        **({"verification_status": "unresolved"} if unresolved_source else {}),
                    },
                    "verification_status": "not_requested",
                }
                from .record_contract import attach_contract

                attach_contract(
                    record,
                    value,
                    prior or self.state["records"].get(uid, {}),
                    self.state["observed"],
                    article_root=self.root,
                )
                from .record_contract import validate_contract

                validate_contract(record, observed=self.state["observed"])
                if uid not in saved:
                    pending.append(record)
                    by_evidence.setdefault(key, []).append(record)
                    saved.append(uid)
            record_progress = any(
                self.state["records"].get(record["observation_id"]) != record for record in pending
            )
            for record in pending:
                self.state["records"][record["observation_id"]] = record
            if record_progress:
                self._mark_semantic_progress()
            record_roots = {
                root_id
                for record in pending
                for root_id in self.source_roots(record["source"]["evidence_ids"])
            }
            self._reopen_irrelevant_sources(
                record_roots,
                trigger="record_facts",
                evidence_ids=[
                    evidence_id
                    for record in pending
                    for evidence_id in record["source"]["evidence_ids"]
                ],
            )
            from .tcr_harness import evaluate_domain_records

            self.mark_time("first_candidate_seconds")
            # call() checkpoints direct use; bulk callers checkpoint the batch.
            result = {
                "record_ids": saved,
                "status": "candidate_observations",
                "domain_status": evaluate_domain_records(self.state, self.state["observed"]),
            }
            return result
        if name == "declare_relation":
            self.observed(args["evidence_ids"])
            if not args["record_ids"] or set(args["record_ids"]) - self.state["records"].keys():
                raise ValueError("relation must use known record IDs")
            relation_records = set(args["record_ids"])
            relation_evidence = set(args["evidence_ids"])
            claim = str(args["claim"]).strip()
            for existing_id, existing in self.state["relations"].items():
                if (
                    set(existing.get("record_ids") or ()) == relation_records
                    and set(existing.get("evidence_ids") or ()) == relation_evidence
                    and str(existing.get("claim") or "").strip() == claim
                ):
                    return {"relation_id": existing_id, "status": "already_declared"}
            uid = (
                self.request.scope.article_id
                + "::relation::"
                + str(len(self.state["relations"]) + 1)
            )
            self.state["relations"][uid] = {
                "relation_id": uid,
                "article_id": self.request.scope.article_id,
                **args,
                "verification_status": "not_requested",
            }
            self._mark_semantic_progress()
            return {"relation_id": uid, "status": "declared_not_joined"}
        return None
