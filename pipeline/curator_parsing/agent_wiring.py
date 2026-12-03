"""Context compaction, search-lookup indexing, and message wiring mixin for `ArticleAgent`."""

from __future__ import annotations

from .agent_common import (
    TEXT_FIELDS,
    Path,
    _ACTIVE_OBSERVED_PAGE_SIZE,
    _ACTIVE_SOURCE_PAGE_SIZE,
    _CATALOG_PAGE_SIZE,
    _CONTEXT_PAGE_SIZE,
    _DIRECT_SOURCE_RETURN_RESERVE_CHARS,
    _HISTORY_CONTEXT_CHARS,
    _HISTORY_INLINE_CHARS,
    _INLINE_RECORD_CHARS,
    _INLINE_SOURCE_TEXT_BUDGET,
    _INLINE_SOURCE_TEXT_CHARS,
    _INLINE_STRUCTURED_PAGE_CHARS,
    _INSPECT_STATE_PAGE_SIZE,
    _MEMORY_PAGE_SIZE,
    _MEMORY_RESPONSE_CHARS,
    _READ_TEXT_PAGE_CHARS,
    _RECORD_PAGE_SIZE,
    _SEARCH_LOOKUP_LIMIT,
    _SEARCH_NEXT_READ_LIMIT,
    _SEARCH_PAGE_OFFSET_LIMIT,
    _deepcopy,
    compact_reading_memory,
    copy,
    document_context,
    guide_catalog,
    json,
    public,
    reference_repeated_evidence,
)


class ArticleWiringMixin:
    def _compact_source_locator(locator):
        """Keep exact source coordinates while dropping repeated layout payloads."""
        if not isinstance(locator, dict):
            return locator
        compact = public(locator)
        # Layout grids and per-child source_blocks are useful on the saved
        # native reading unit, but repeating their DOM locators in every
        # inspect_state directory entry can dwarf the bounded page. Preserve
        # the parent locator and block indices, and expose the omitted count;
        # the complete blocks remain available from the saved source receipt.
        compact.pop("layout", None)
        source_blocks = compact.pop("source_blocks", None)
        if isinstance(source_blocks, (list, tuple)):
            compact["source_block_count"] = len(source_blocks)
            if "block_indices" not in compact:
                block_indices = [
                    block["block_index"]
                    for block in source_blocks
                    if isinstance(block, dict)
                    and isinstance(block.get("block_index"), int)
                    and not isinstance(block.get("block_index"), bool)
                ]
                if block_indices:
                    compact["block_indices"] = block_indices
        article = compact.get("original_article")
        if isinstance(article, dict):
            # Article abstracts, provider payloads, and author lists remain in
            # the saved acquisition/session record. A locator reference only
            # needs stable identity for the next focus/read action.
            compact["original_article"] = {
                key: article[key]
                for key in (
                    "article_id",
                    "stable_id",
                    "doi",
                    "pmid",
                    "pmcid",
                    "title",
                    "published",
                    "url",
                    "source_url",
                )
                if key in article
            }
        return compact

    @staticmethod
    def _compact_text_locator(locator):
        """Project only exact page/sheet/member and character coordinates to the model."""
        if not isinstance(locator, dict):
            return {}
        keys = (
            "asset_id",
            "member_path",
            "sheet",
            "page",
            "frame",
            "char_span",
            "pages",
            "page_range",
            "row",
            "row_range",
            "section",
            "section_id",
            "section_title",
            "paragraph",
            "paragraph_index",
            "line",
            "line_range",
            "block_index",
            "anchor",
        )
        return {key: public(locator[key]) for key in keys if key in locator}

    def _compact_direct_read_text_feedback(self, value, inline_source_text_by_id):
        """Keep source text and evidence addressable without replaying acquisition metadata."""
        if not isinstance(value, dict):
            return value
        if value.get("read_text_batch_projection") == "units_v1" and isinstance(
            value.get("units"), list
        ):
            compact = {
                key: public(value[key])
                for key in (
                    "read_text_batch_projection",
                    "status",
                    "asset_id",
                    "unit_offset",
                    "requested_unit_count",
                    "next_unit_offset",
                    "next_text_offset",
                    "next_char_start",
                    "next_char_end",
                    "requested_char_span",
                    "selected_char_span",
                    "reused_char_spans",
                    "reused_evidence_ids",
                    "source_characters_returned",
                    "instruction",
                    "reason",
                    "next_action",
                )
                if key in value
            }
            compact["units"] = []
            compact["selected_text_segments"] = []
            for segment in value.get("selected_text_segments", []):
                if not isinstance(segment, dict):
                    continue
                projected_segment = {
                    key: public(segment[key])
                    for key in ("char_span", "evidence_ids")
                    if key in segment
                }
                text = segment.get("text")
                if isinstance(text, str):
                    projected_segment["text_characters"] = len(text)
                    evidence_ids = segment.get("evidence_ids") or []
                    if any(
                        isinstance(inline_source_text_by_id.get(evidence_id), str)
                        and text in inline_source_text_by_id[evidence_id]
                        for evidence_id in evidence_ids
                    ):
                        projected_segment["text_inline_in_current_state"] = True
                    else:
                        projected_segment["text"] = text
                compact["selected_text_segments"].append(projected_segment)
            for page in value["units"]:
                if not isinstance(page, dict) or not isinstance(page.get("unit"), dict):
                    continue
                unit = page["unit"]
                evidence_id = unit.get("unit_id")
                projected_unit = {
                    key: public(unit[key])
                    for key in ("unit_id", "asset_id", "unit_type")
                    if key in unit
                }
                locator = self._compact_text_locator(unit.get("locator"))
                if locator:
                    projected_unit["locator"] = locator
                projected_page = {
                    key: public(page[key])
                    for key in (
                        "status",
                        "source_unit_id",
                        "source_characters",
                        "selected_char_span",
                        "next_offset",
                        "next_unread_span",
                        "coverage_complete",
                        "evidence_ids",
                    )
                    if key in page
                }
                scope = page.get("reading_scope")
                if isinstance(scope, dict):
                    projected_page["reading_scope"] = {
                        "mode": scope.get("mode"),
                        "scope_note": scope.get("scope_note")
                        or "The mode describes the returned source range; full means that range was returned, not that every relevant scientific record was extracted.",
                    }
                projected_page.setdefault(
                    "source_unit_id", unit.get("parent_unit_id") or evidence_id
                )
                if not projected_page.get("evidence_ids") and evidence_id:
                    projected_page["evidence_ids"] = [evidence_id]
                text = unit.get("text")
                if isinstance(text, str):
                    projected_page["text_characters"] = len(text)
                    if inline_source_text_by_id.get(evidence_id) == text:
                        projected_page["text_inline_in_current_state"] = True
                    else:
                        projected_unit["text"] = text
                projected_page["unit"] = projected_unit
                compact["units"].append(projected_page)
            return compact

        unit = value.get("unit")
        if isinstance(unit, dict) and unit.get("unit_type") == "native_text":
            compact = {
                key: public(value[key])
                for key in (
                    "read_text_projection",
                    "status",
                    "source_unit_id",
                    "source_characters",
                    "selected_char_span",
                    "next_offset",
                    "next_unread_span",
                    "coverage_complete",
                    "evidence_ids",
                    "page_limit_applied",
                )
                if key in value
            }
            evidence_id = unit.get("unit_id")
            projected_unit = {
                key: public(unit[key])
                for key in ("unit_id", "asset_id", "unit_type")
                if key in unit
            }
            locator = self._compact_text_locator(unit.get("locator"))
            if locator:
                projected_unit["locator"] = locator
            text = unit.get("text")
            if isinstance(text, str):
                compact["text_characters"] = len(text)
                if inline_source_text_by_id.get(evidence_id) == text:
                    compact["text_inline_in_current_state"] = True
                else:
                    projected_unit["text"] = text
            scope = value.get("reading_scope")
            if isinstance(scope, dict):
                compact["reading_scope"] = {
                    "mode": scope.get("mode"),
                    "scope_note": scope.get("scope_note")
                    or "The mode describes the returned source range; full means that range was returned, not that every relevant scientific record was extracted.",
                }
            compact["unit"] = projected_unit
            if not compact.get("evidence_ids") and evidence_id:
                compact["evidence_ids"] = [evidence_id]
            return compact

        if value.get("read_text_projection") == "already_covered_v1":
            compact = {
                key: public(value[key])
                for key in (
                    "read_text_projection",
                    "status",
                    "unit_id",
                    "source_unit_id",
                    "selected_text",
                    "source_characters",
                    "selected_char_span",
                    "next_offset",
                    "next_unread_span",
                    "coverage_complete",
                    "evidence_ids",
                )
                if key in value
            }
            source_id = value.get("source_unit_id") or value.get("unit_id")
            selected_span = value.get("selected_char_span")
            source = self.catalog.get(source_id, {})
            locator = dict(source.get("locator") or {})
            if selected_span is not None:
                locator["char_span"] = selected_span
            compact["unit_locator"] = self._compact_text_locator(locator)
            return compact
        return value

    @staticmethod
    def _compact_direct_search_text_feedback(
        value,
        inline_source_text_by_id,
        inline_source_texts_by_source,
        inline_evidence_ids_by_source,
    ):
        """Drop exact search excerpts already present in the active source text."""
        if not isinstance(value, dict) or not isinstance(value.get("matches"), list):
            return value
        projected = {
            key: public(value[key])
            for key in (
                "query",
                "matched_units",
                "total_matches",
                "searched_text_units",
                "offset",
                "limit",
                "returned_matches",
                "match_characters",
                "match_char_budget",
                "next_offset",
                "truncated",
                "preview_only",
            )
            if key in value
        }
        matches = []
        all_inline = True
        for match in value["matches"]:
            if not isinstance(match, dict):
                matches.append(public(match))
                all_inline = False
                continue
            source_id = match.get("unit_id")
            source_texts = inline_source_texts_by_source.get(source_id, [])
            if not source_texts:
                direct = inline_source_text_by_id.get(source_id)
                source_texts = [direct] if isinstance(direct, str) else []
            snippet = match.get("snippet")
            if not isinstance(snippet, str) or not any(snippet in text for text in source_texts):
                matches.append(public(match))
                all_inline = False
                continue
            item = {
                key: public(match[key])
                for key in (
                    "unit_id",
                    "match_start",
                    "match_end",
                    "matched_text",
                    "match_locations",
                    "unit_match_count",
                    "unit_matches_truncated",
                    "snippet_start",
                    "snippet_end",
                    "source_location",
                )
                if key in match
            }
            evidence_ids = list(match.get("evidence_ids") or [])
            evidence_ids.extend(inline_evidence_ids_by_source.get(source_id, []))
            if source_id in inline_source_text_by_id:
                evidence_ids.append(source_id)
            item["evidence_ids"] = list(dict.fromkeys(evidence_ids))
            item["snippet_inline_in_current_state"] = True
            matches.append(item)
        projected["matches"] = matches
        if all_inline:
            projected["instruction"] = (
                "The exact matching source text and evidence IDs are already inline in working_sources. "
                "Reuse them directly; this search result does not require another read to recover its excerpts."
            )
        elif value.get("instruction"):
            projected["instruction"] = value["instruction"]
        return projected

    @classmethod
    def _compact_selected_record(cls, record, *, locator_state=None):
        """Compact an inspect_state record without losing fields or evidence IDs.

        ``inspect_state(record_ids=...)`` is an explicit lookup. The complete
        record, including field provenance and original source locators, remains
        in the persisted session; the wire reply only needs the exact values,
        mappings, IDs, and a de-duplicated locator index so the planner can
        decide what to focus/read next.
        """
        if not isinstance(record, dict):
            return record
        source = record.get("source") if isinstance(record.get("source"), dict) else {}
        compact = {
            key: record[key]
            for key in (
                "observation_id",
                "article_id",
                "fields",
                "normalized_fields",
                "literal_refs",
                "literal_fields",
                "symbol_sensitive_fields",
                "native_literal_fields",
                "verification_status",
                "field_mapping",
            )
            if key in record
        }
        field_provenance = record.get("field_provenance")
        provenance = {}
        if locator_state is None:
            locator_index = {}
            locators = []
        else:
            locator_index = locator_state["index"]
            locators = locator_state["locators"]

        def add_locator(locator):
            if not isinstance(locator, dict):
                return None
            compact_locator = cls._compact_source_locator(locator)
            key = json.dumps(compact_locator, ensure_ascii=False, sort_keys=True, default=str)
            index = locator_index.get(key)
            if index is None:
                index = len(locators)
                locator_index[key] = index
                locators.append(compact_locator)
            return index

        semantic_evidence = record.get("semantic_evidence")
        if isinstance(semantic_evidence, list):
            compact_evidence = []
            for evidence in semantic_evidence:
                if not isinstance(evidence, dict):
                    compact_evidence.append(public(evidence))
                    continue
                item = {
                    key: public(value)
                    for key, value in evidence.items()
                    if key != "source_locators"
                }
                indices = [
                    add_locator(locator) for locator in (evidence.get("source_locators") or ())
                ]
                if indices:
                    item["source_locator_indices"] = [
                        index for index in indices if index is not None
                    ]
                compact_evidence.append(item)
            compact["semantic_evidence"] = compact_evidence

        if isinstance(field_provenance, dict):
            for field, details in field_provenance.items():
                if not isinstance(details, dict):
                    provenance[field] = details
                    continue
                # Preserve lightweight extraction/OCR decisions (engine,
                # version, verification status, etc.). Only repeated source
                # locators are moved into the shared catalog below.
                item = {
                    key: public(value)
                    for key, value in details.items()
                    if key not in {"source_locators", "locator"}
                }
                indices = [add_locator(locator) for locator in details.get("source_locators", ())]
                item["source_locator_indices"] = [index for index in indices if index is not None]
                provenance[field] = item
        if provenance:
            compact["field_provenance"] = provenance
        source_view = {}
        for key in ("article_ids", "evidence_ids", "field_evidence_ids", "source_urls"):
            if key in source:
                source_view[key] = source[key]
        source_locators = [add_locator(locator) for locator in source.get("source_locators", ())]
        source_view["source_locator_indices"] = [
            index for index in source_locators if index is not None
        ]
        if "task_scope" in source:
            source_view["task_scope"] = source["task_scope"]
        if source_view:
            compact["source"] = source_view
        if locator_state is None and locators:
            compact["source_locator_catalog"] = locators
        return compact

    @classmethod
    def _compact_selected_records(cls, records):
        """Compact selected records with one shared source-locator catalog."""
        locator_state = {"index": {}, "locators": []}
        selected = [
            cls._compact_selected_record(record, locator_state=locator_state) for record in records
        ]
        result = {
            "selected_records": selected,
            "selected_records_projection": "compact_v1",
        }
        if locator_state["locators"]:
            result["source_locator_catalog"] = locator_state["locators"]
        return result

    @staticmethod
    def _catalog_signature(catalog):
        """Track source-scope changes without copying source text into lookup memory."""
        if not isinstance(catalog, dict):
            return ()
        signature = []
        for uid, unit in catalog.items():
            if not isinstance(unit, dict):
                signature.append((str(uid), None))
                continue
            text = unit.get("text")
            locator = unit.get("locator") or {}
            # IDs, source identity, content length and stable page/member location
            # are enough to detect scope updates while keeping the projection small.
            location = tuple(
                (key, locator.get(key))
                for key in ("asset_id", "page", "sheet", "member_path", "block_index")
                if key in locator
            )
            signature.append(
                (
                    str(uid),
                    unit.get("asset_id"),
                    unit.get("object_id"),
                    unit.get("unit_type"),
                    len(text) if isinstance(text, str) else None,
                    unit.get("content_path"),
                    unit.get("source_path"),
                    location,
                )
            )
        return tuple(signature)

    def _stored_catalog_revision(self):
        try:
            return int(self.state.get("catalog_revision", 0))
        except (TypeError, ValueError):
            return 0

    def _current_catalog_revision(self):
        """Read the live revision without mutating state during context wiring."""
        current = self._catalog_signature(self.catalog)
        if current != getattr(self, "_catalog_snapshot", None):
            return self._stored_catalog_revision() + 1
        return self._stored_catalog_revision()

    def _sync_catalog_revision(self):
        """Mark persisted search lookups stale when the live source catalog changes."""
        current = self._catalog_signature(self.catalog)
        if current != getattr(self, "_catalog_snapshot", None):
            self.state["catalog_revision"] = self._stored_catalog_revision() + 1
            self._catalog_snapshot = current
            # Keep the existing complete catalog snapshot on disk. Search memory
            # stores only this revision/count, never a repeated source directory.
            self.state["catalog"] = self.catalog
        return self._stored_catalog_revision()

    @staticmethod
    def _search_scope(args):
        if args.get("asset_id"):
            return {"kind": "asset", "asset_id": str(args["asset_id"])}
        selected = args.get("unit_ids")
        if selected is None:
            return {"kind": "catalog"}
        return {
            "kind": "explicit_units",
            "unit_ids": sorted({str(uid) for uid in selected}),
        }

    @staticmethod
    def _search_next_reads(result, existing=()):
        matches = [match for match in result.get("matches") or [] if isinstance(match, dict)]
        refreshed_units = {str(match.get("unit_id")) for match in matches if match.get("unit_id")}
        next_reads = [
            item
            for item in (existing or [])
            if not isinstance(item, dict) or str(item.get("unit_id") or "") not in refreshed_units
        ]
        for match in matches:
            read = match.get("next_read")
            if not isinstance(read, dict):
                continue
            candidate = {
                key: read[key]
                for key in ("unit_id", "asset_id", "offset", "char_start", "char_end", "max_chars")
                if key in read
            }
            coverage = match.get("read_coverage")
            if isinstance(coverage, dict):
                candidate["_coverage_snapshot"] = {
                    "text_length": coverage.get("text_length"),
                    "read_char_spans": copy.deepcopy(coverage.get("read_char_spans") or []),
                }
            if candidate and candidate not in next_reads:
                next_reads.append(candidate)
        return next_reads[-_SEARCH_NEXT_READ_LIMIT:]

    def _remember_search_lookup(self, args, result):
        """Persist only reusable search facts; the complete result stays in history."""
        if not isinstance(result, dict):
            return
        query = str(result.get("query") or args.get("query") or "").strip()
        if not query:
            return
        revision = self._sync_catalog_revision()
        scope = self._search_scope(args)
        catalog_count = len(self.catalog)
        lookups = self.state.setdefault("search_lookups", [])
        index = next(
            (
                index
                for index, item in enumerate(lookups)
                if isinstance(item, dict)
                and item.get("query") == query
                and item.get("scope") == scope
                and item.get("catalog_revision") == revision
            ),
            None,
        )
        if index is None:
            entry = {
                "query": query,
                "scope": scope,
                "catalog_revision": revision,
                "catalog_count": catalog_count,
                "total_matches": 0,
                "matched_units": 0,
                "searched_text_units": 0,
                "page_offsets": [],
                "page_count": 0,
                "next_reads": [],
            }
        else:
            # Move an updated lookup to the recent end without creating a second
            # directory item for a subsequent offset page.
            entry = lookups.pop(index)

        try:
            page_offset = max(0, int(result.get("offset", 0)))
        except (TypeError, ValueError):
            page_offset = 0
        offsets = list(entry.get("page_offsets") or [])
        if page_offset not in offsets:
            offsets.append(page_offset)
            offsets = offsets[-_SEARCH_PAGE_OFFSET_LIMIT:]
        entry["page_offsets"] = offsets
        entry["page_count"] = len(offsets)
        entry["last_offset"] = page_offset
        entry["next_offset"] = result.get("next_offset")
        entry["returned_matches"] = int(result.get("returned_matches", 0) or 0)
        entry["total_matches"] = int(
            result.get("total_matches", result.get("matched_units", 0)) or 0
        )
        entry["matched_units"] = int(result.get("matched_units", entry["total_matches"]) or 0)
        entry["searched_text_units"] = int(result.get("searched_text_units", 0) or 0)
        entry["truncated"] = bool(result.get("truncated"))
        entry["catalog_count"] = catalog_count
        entry["catalog_revision"] = revision
        entry["next_reads"] = self._search_next_reads(result, entry.get("next_reads"))
        lookups.append(entry)
        del lookups[:-_SEARCH_LOOKUP_LIMIT]

    def _migrate_search_lookup_history(self):
        """Project legacy search receipts without claiming their old catalog is current."""
        if self.state.get("search_lookup_history_migrated"):
            return
        if self.state.get("search_lookups"):
            self.state["search_lookup_history_migrated"] = True
            return
        lookups = self.state.setdefault("search_lookups", [])
        pending = {}
        for message in self.state.get("messages", []):
            if message.get("role") == "assistant":
                for call in message.get("tool_calls", []):
                    function = call.get("function") or {}
                    if function.get("name") != "search_source_text":
                        continue
                    try:
                        pending[call.get("id")] = json.loads(function.get("arguments") or "{}")
                    except (TypeError, ValueError):
                        continue
                continue
            if message.get("role") != "tool":
                continue
            args = pending.get(message.get("tool_call_id"))
            if not isinstance(args, dict):
                continue
            raw = str(message.get("content") or "")
            raw = raw.removeprefix("Observed tool result:\n")
            try:
                result = json.loads(raw)
            except (TypeError, ValueError):
                continue
            if not isinstance(result, dict):
                continue
            query = str(result.get("query") or args.get("query") or "").strip()
            if not query:
                continue
            scope = self._search_scope(args)
            index = next(
                (
                    index
                    for index, item in enumerate(lookups)
                    if item.get("query") == query and item.get("scope") == scope
                ),
                None,
            )
            if index is None:
                entry = {
                    "query": query,
                    "scope": scope,
                    "historical_unknown": True,
                    "catalog_revision": None,
                    "catalog_count": None,
                    "total_matches": 0,
                    "matched_units": 0,
                    "searched_text_units": 0,
                    "page_offsets": [],
                    "page_count": 0,
                    "next_reads": [],
                }
            else:
                entry = lookups.pop(index)
            try:
                page_offset = max(0, int(result.get("offset", 0)))
            except (TypeError, ValueError):
                page_offset = 0
            offsets = list(entry.get("page_offsets") or [])
            if page_offset not in offsets:
                offsets.append(page_offset)
                offsets = offsets[-_SEARCH_PAGE_OFFSET_LIMIT:]
            entry["page_offsets"] = offsets
            entry["page_count"] = len(offsets)
            entry["last_offset"] = page_offset
            entry["next_offset"] = result.get("next_offset")
            entry["returned_matches"] = int(result.get("returned_matches", 0) or 0)
            entry["total_matches"] = int(
                result.get("total_matches", result.get("matched_units", 0)) or 0
            )
            entry["matched_units"] = int(result.get("matched_units", entry["total_matches"]) or 0)
            entry["searched_text_units"] = int(result.get("searched_text_units", 0) or 0)
            entry["truncated"] = bool(result.get("truncated"))
            entry["next_reads"] = self._search_next_reads(result, entry.get("next_reads"))
            lookups.append(entry)
            del lookups[:-_SEARCH_LOOKUP_LIMIT]
        self.state["search_lookup_history_migrated"] = True

    def _search_lookup_context(self):
        """Expose recent search facts without replaying snippets or source text."""
        revision = self._current_catalog_revision()
        catalog_count = len(self.catalog)
        views = []
        for entry in self.state.get("search_lookups", [])[-_SEARCH_LOOKUP_LIMIT:]:
            if not isinstance(entry, dict):
                continue
            historical = bool(entry.get("historical_unknown"))
            is_current = (
                not historical
                and entry.get("catalog_revision") == revision
                and entry.get("catalog_count") == catalog_count
            )
            next_reads = []
            filtered_next_reads = False
            for candidate in (entry.get("next_reads") or [])[-_SEARCH_NEXT_READ_LIMIT:]:
                if not isinstance(candidate, dict):
                    continue
                source_id = candidate.get("unit_id")
                coverage = (
                    self._source_text_coverage(source_id) if source_id in self.catalog else None
                )
                snapshot = candidate.get("_coverage_snapshot")
                if coverage is not None:
                    current_spans = coverage.get("read_char_spans") or []
                    stale_after_read = (
                        bool(coverage.get("coverage_complete"))
                        or (
                            bool(current_spans)
                            and (
                                not isinstance(snapshot, dict)
                                or snapshot.get("read_char_spans") != current_spans
                                or snapshot.get("text_length") != coverage.get("text_length")
                            )
                        )
                        or (
                            isinstance(snapshot, dict)
                            and (
                                snapshot.get("read_char_spans") != current_spans
                                or snapshot.get("text_length") != coverage.get("text_length")
                            )
                        )
                    )
                    if stale_after_read:
                        filtered_next_reads = True
                        continue
                next_reads.append(
                    {
                        key: candidate[key]
                        for key in ("unit_id", "offset", "max_chars")
                        if key in candidate
                    }
                )
            view = {
                "query": entry.get("query"),
                "scope": copy.deepcopy(entry.get("scope") or {"kind": "catalog"}),
                "status": (
                    "historical_unknown"
                    if historical
                    else "current"
                    if is_current
                    else "stale_catalog"
                ),
                "catalog_count_at_lookup": entry.get("catalog_count"),
                "current_catalog_count": catalog_count,
                "total_matches": entry.get("total_matches", entry.get("matched_units", 0)),
                "searched_text_units": entry.get("searched_text_units", 0),
                "returned_matches": entry.get("returned_matches", 0),
                "page_count": entry.get("page_count", 0),
                "last_offset": entry.get("last_offset", 0),
                "next_offset": entry.get("next_offset"),
                "truncated": bool(entry.get("truncated")),
                "next_reads": next_reads,
            }
            if filtered_next_reads:
                view["next_reads_filtered_after_reading"] = True
            if historical:
                view["stale_reason"] = "historical_scope_or_catalog_unknown"
            elif not is_current:
                view["stale_reason"] = "catalog_changed_since_lookup"
            views.append(view)
        return {
            "lookups": views,
            "total": len(self.state.get("search_lookups", [])),
            "limit": _SEARCH_LOOKUP_LIMIT,
            "instruction": (
                "These are bounded native-text search facts, not observations or "
                "scientific conclusions. Reuse a lookup only when its query, scope, "
                "and status=current match the intended search; rerun stale_catalog "
                "entries and treat historical_unknown entries as orientation only. "
                "A next_read suggestion is omitted when saved coverage changed after its "
                "search; rerun that search to get a current unread-range suggestion. A zero "
                "native-text match does not show that images or tables contain no content; "
                "use the corresponding read/render tools."
            ),
        }

    def _recent_tool_actions_context(self, limit=16):
        """Expose compact objective tool history after older conversation batches are trimmed."""
        messages = self.state.get("messages", [])
        results = {
            m.get("tool_call_id"): m.get("content") or ""
            for m in messages
            if m.get("role") == "tool" and m.get("tool_call_id")
        }
        actions = []
        for message in messages:
            if message.get("role") != "assistant":
                continue
            for call in message.get("tool_calls") or []:
                fn = call.get("function") or {}
                name = str(fn.get("name") or "unknown_tool")
                try:
                    args = json.loads(fn.get("arguments") or "{}")
                except (TypeError, ValueError):
                    args = {}
                compact = {}
                if isinstance(args, dict):
                    for key, value in args.items():
                        if key in {"records", "fields"}:
                            compact[key + "_present"] = True
                            if isinstance(value, list):
                                compact[key + "_count"] = len(value)
                        elif isinstance(value, list):
                            compact[key + "_count"] = len(value)
                            if key in {"record_ids", "unit_ids", "evidence_ids"}:
                                compact[key + "_sample"] = value[:2]
                        elif isinstance(value, dict):
                            compact[key + "_keys"] = list(value)[:6]
                        elif isinstance(value, (str, int, float, bool, type(None))):
                            compact[key] = (
                                value[:180]
                                if isinstance(value, str)
                                and key
                                in {
                                    "query",
                                    "asset_id",
                                    "unit_id",
                                    "filename",
                                    "records_path",
                                    "command",
                                    "workspace_path",
                                    "source_path",
                                    "question",
                                    "kind",
                                }
                                else (len(value) if isinstance(value, str) else value)
                            )
                raw = results.get(call.get("id"))
                payload = None
                if isinstance(raw, str):
                    prefix = "Observed tool result:\n"
                    if raw.startswith(prefix):
                        raw = raw[len(prefix) :]
                    try:
                        payload = json.loads(raw)
                    except (TypeError, ValueError):
                        pass
                row = {"tool": name, "arguments": compact}
                if payload is None:
                    row["status"] = (
                        "pending_or_unavailable" if raw is None else "returned_unstructured"
                    )
                else:
                    row["status"] = str(
                        payload.get("status")
                        or (
                            "failed"
                            if payload.get("error") or payload.get("error_type")
                            else "returned"
                        )
                    )[:60]
                    if payload.get("error") or payload.get("error_type"):
                        row["error"] = str(payload.get("error") or payload.get("error_type"))[:120]
                    if name == "inspect_state":
                        records = payload.get("selected_records") or payload.get("records") or []
                        row["returned_records"] = len(records) if isinstance(records, list) else 0
                        for key in ("total_records", "offset", "next_offset", "returned_count"):
                            if key in payload:
                                row[key] = payload[key]
                    elif name == "record_facts":
                        for key in (
                            "created_count",
                            "updated_count",
                            "saved_count",
                            "record_count",
                        ):
                            if key in payload:
                                row[key] = payload[key]
                    elif name == "search_source_text":
                        for key in ("total_matches", "returned_matches", "next_offset"):
                            if key in payload:
                                row[key] = payload[key]
                    elif name == "read_text":
                        for key in (
                            "selected_char_span",
                            "effective_max_chars",
                            "next_char_start",
                            "next_offset",
                        ):
                            if key in payload:
                                row[key] = payload[key]
                    elif name == "run_shell":
                        row["returncode"] = payload.get("returncode")
                        stdout_text = str(payload.get("stdout") or "").strip()
                        if stdout_text:
                            row["stdout_preview"] = stdout_text[:240]
                    elif name in {"read_image", "collect_image"}:
                        for key in ("unit_id", "vision_note_path", "record_ids"):
                            if key in payload and payload[key]:
                                row[key] = payload[key]
                actions.append(row)
        ws_files = []
        ws_root = getattr(self, "code_root", None) or getattr(self, "workspace_root", None)
        if isinstance(ws_root, Path) and ws_root.is_dir():
            try:
                for p in sorted(ws_root.iterdir()):
                    if p.name.startswith("shell-") and p.name.endswith(".log"):
                        continue
                    if p.is_dir() and p.name == "vision_notes":
                        for vp in sorted(p.iterdir())[:30]:
                            ws_files.append(f"vision_notes/{vp.name}")
                    else:
                        ws_files.append(p.name)
            except OSError:
                pass
        return {
            "saved_record_count": len(self.state.get("records", {})),
            "workspace_files": ws_files[:60],
            "actions": actions[-max(1, int(limit)) :],
            "instruction": (
                "Objective recent tool history, not a checklist. Use it to avoid repeating an equivalent "
                "inspection/read when its result is already saved. Findings are a concise summary; do not "
                "enumerate all saved record IDs to submit."
            ),
        }

    @staticmethod
    def _context_page(values, *, offset=0, limit=_CONTEXT_PAGE_SIZE):
        values = list(values)
        offset = max(0, int(offset))
        limit = max(1, min(int(limit), _CONTEXT_PAGE_SIZE))
        page = values[offset : offset + limit]
        return page, {
            "offset": offset,
            "limit": limit,
            "total": len(values),
            "next_offset": offset + len(page) if offset + len(page) < len(values) else None,
        }

    def _catalog_context_page(self, active):
        """Expose a bounded directory; complete source content stays on disk."""
        # Directory offsets share catalog insertion order with read_memory.
        # Active evidence is displayed separately in working_sources.
        ordered = list(self.catalog)
        page, paging = self._context_page(ordered, limit=_CATALOG_PAGE_SIZE)
        items = []
        for uid in page:
            unit = self.catalog[uid]
            decision = self.state["source_assessments"].get(uid)
            view = {
                "unit_id": uid,
                "asset_id": unit["asset_id"],
                "kind": unit.get("unit_type"),
                "text_length": len(unit.get("text") or ""),
                "content_available": bool(unit.get("text") or unit.get("content_path")),
                "locator": self._compact_source_locator(unit.get("locator", {})),
            }
            if decision is not None:
                view["assessment_status"] = decision.get("status", "complete")
            if unit.get("dimensions") is not None:
                view["dimensions"] = unit["dimensions"]
            items.append(view)
        if getattr(self, "reading_batch_mode", "direct") == "direct":
            paging["instruction"] = (
                "Source-directory pages are navigation aids, not a reading checklist. "
                "Use focus_sources with explicit IDs to restore a relevant saved source; "
                "read a specific source or range only when task-relevant content is still "
                "needed. Do not page through the directory by default."
            )
        else:
            paging["instruction"] = (
                "Bounded source directory. Source text is never preview-truncated here. "
                "Use read_memory(offset, limit) for the next page, focus_sources with "
                "explicit IDs, and read_text/read_table/read_image for exact evidence."
            )
        return items, paging

    def _context_record_view(self, rid, *, detailed):
        record = self.state["records"][rid]
        roots = self.source_roots(record["source"]["evidence_ids"])
        view = self._compact_science_record(record)
        view["source_unit_ids"] = sorted(roots)
        if not detailed:
            # Directory rows remain compact, but retain exact scientific values
            # so records outside the current source focus are still reviewable.
            view.pop("semantic_evidence", None)
            view.pop("fields", None)
            view["identity_fields"] = self._record_identity_summary(record)
        return view

    @staticmethod
    def _compact_science_record(record, admission=None):
        """Project saved science values and provenance IDs without repeated locator payloads."""
        if not isinstance(record, dict):
            return record
        source = record.get("source") if isinstance(record.get("source"), dict) else {}
        semantic_keys = (
            "evidence_role",
            "evidence_nature",
            "association_status",
            "label",
            "record_kind",
            "evidence_kind",
            "label_attribution",
            "label_basis",
            "quote",
            "reason",
            "source_unit_ids",
            "evidence_ids",
        )
        semantic = []
        for claim in record.get("semantic_evidence") or []:
            if isinstance(claim, dict):
                semantic.append({key: public(claim[key]) for key in semantic_keys if key in claim})
            else:
                semantic.append(public(claim))
        compact = {
            "observation_id": record.get("observation_id"),
            "article_id": record.get("article_id"),
            "fields": public(record.get("fields") or {}),
            "field_mapping": public(record.get("field_mapping") or {}),
            "verification_status": record.get("verification_status"),
            "semantic_evidence": semantic,
            "source": {
                key: public(source[key])
                for key in ("article_ids", "evidence_ids", "field_evidence_ids", "source_urls")
                if key in source
            },
        }
        if admission is not None:
            compact["admission"] = public(admission)
        return compact

    @staticmethod
    def _record_identity_summary(record):
        """Expose exact scalar sequence/clone identity values in compact directories."""
        fields = record.get("fields") if isinstance(record, dict) else None
        mapping = record.get("field_mapping") if isinstance(record, dict) else None
        if not isinstance(fields, dict):
            return {}
        mapping = mapping if isinstance(mapping, dict) else {}
        identity_terms = (
            "cdr3",
            "sequence",
            "clone",
            "clonotype",
            "tcr",
            "receptor",
            "junction",
            "alpha_chain",
            "beta_chain",
            "gamma_chain",
            "delta_chain",
        )
        summary = {}
        for field, value in fields.items():
            field_map = mapping.get(field)
            names = [field]
            if isinstance(field_map, dict):
                names.extend((field_map.get("canonical"), field_map.get("raw_key")))
            if not any(
                isinstance(name, str) and any(term in name.casefold() for term in identity_terms)
                for name in names
            ):
                continue
            if value is None or isinstance(value, (dict, list, tuple, set)):
                continue
            text = str(value).strip()
            if text:
                summary[field] = text
        return summary

    def _reading_batch_handoff_context(self):
        """Project the latest extraction receipt without replaying stale instructions or payloads."""
        handoff = self.state.get("reading_batch_handoff")
        if not isinstance(handoff, dict):
            return {
                "instruction": (
                    "No current batch handoff is available. Saved reads can be used directly "
                    "for supported records or submission; continue only if a task-relevant fact "
                    "is missing."
                    if getattr(self, "reading_batch_mode", "direct") == "direct"
                    else (
                        "No current batch handoff is available. Use the pending-source history "
                        "projection when it contains prior no-change reads; do not infer a source "
                        "decision from its free-text reason."
                    )
                ),
            }
        latest = handoff.get("latest_batch_completion")
        batch_id = handoff.get("batch_id")
        document = handoff.get("reading_document")
        document_revision = document.get("revision") if isinstance(document, dict) else None
        if not isinstance(latest, dict):
            return {
                "batch_id": batch_id,
                "document_revision": document_revision,
                "status": handoff.get("status", "completion_receipt_missing"),
                "instruction": (
                    "A reading document was saved, but this handoff has no extraction "
                    "completion receipt. Do not assume records were saved; use existing source "
                    "evidence for supported records or continue only if a task-relevant fact is missing."
                    if getattr(self, "reading_batch_mode", "direct") == "direct"
                    else (
                        "A reading document was saved, but this handoff has no extraction "
                        "completion receipt. Do not assume records were saved; inspect the "
                        "current batch status or resume extraction from the saved note and reads. "
                        "Use pending-source history for already completed no-change reads instead "
                        "of rereading them."
                    )
                ),
            }
        allowed = {
            "batch_id",
            "status",
            "new_source_evidence_ids",
            "context_source_evidence_ids",
            "new_record_ids",
            "revised_record_ids",
            "records",
            "reason",
            "evidence_ids",
            "missing_context",
            "error_type",
            "validation_error",
            "requested_evidence_ids",
            "model_response_feedback",
        }
        receipt = {key: latest[key] for key in allowed if key in latest}
        records = receipt.get("records")
        if isinstance(records, list):
            receipt["records"] = [
                {
                    key: item[key]
                    for key in ("record_id", "identity_fields", "identity_field_evidence_ids")
                    if key in item
                }
                for item in records
                if isinstance(item, dict)
            ]
        status = receipt.get("status", "unknown")
        if status == "saved":
            instruction = (
                (
                    "The latest extraction batch was accepted and saved. Its receipt lists "
                    "the exact new/revised record IDs, identity values and source evidence IDs. "
                    "Do not submit those same saved declarations again. Use the saved results "
                    "for submission; continue only if a specific task-relevant source fact is missing."
                )
                if getattr(self, "reading_batch_mode", "direct") == "direct"
                else (
                    "The latest extraction batch was accepted and saved. Its receipt lists "
                    "the exact new/revised record IDs, identity values and source evidence IDs. "
                    "Do not submit those same saved declarations again. Earlier failures remain "
                    "historical attempts; this receipt only reports this batch outcome and does "
                    "not automatically resolve unrelated errors. Continue only if a task-relevant fact is missing."
                )
            )
        elif status == "needs_context":
            instruction = (
                "The latest extraction batch is not complete and needs the exact context "
                "listed in its receipt. Read that missing context, then resume the batch; "
                "do not repeat unchanged extraction inputs."
            )
        elif status == "failed":
            instruction = (
                "The latest extraction batch failed before a completed save. Use only the "
                "current receipt's validation details to choose a supported next action. "
                "Earlier attempts remain in chronological history."
            )
            response_feedback = receipt.get("model_response_feedback")
            if (
                isinstance(response_feedback, dict)
                and response_feedback.get("status") == "model_response_not_executed"
            ):
                instruction += (
                    " The provider returned a response but the tool action was not executed; "
                    "repair the listed function.arguments syntax using the same source evidence, "
                    "without rereading."
                )
        elif status == "completed_no_changes":
            instruction = (
                (
                    "The latest extraction batch completed with no new or corrected records. "
                    "Reuse its saved evidence IDs to record supported results or submit; do not "
                    "repeat unchanged extraction or read covered ranges. This outcome alone does "
                    "not require another assessment."
                )
                if getattr(self, "reading_batch_mode", "direct") == "direct"
                else (
                    "The latest extraction batch completed with no new or corrected records. "
                    "Reuse saved evidence for supported results or submission. Source assessments "
                    "are optional notes and are not required to complete the extraction."
                )
            )
        else:
            instruction = (
                "Use the latest extraction receipt to determine the next action. A saved "
                "reading note alone does not prove that records were extracted."
            )
        return {
            "batch_id": batch_id or receipt.get("batch_id"),
            "document_revision": document_revision,
            "latest_batch_completion": receipt,
            "instruction": instruction,
        }

    def _context_record_page(self, active, pending, bulk_records):
        """Inline a record set only when its serialized science projection fits."""
        ordered = list(self.state["records"])
        if getattr(self, "reading_batch_mode", "direct") == "direct":
            # A full record projection is considered only while its serialized
            # size remains within the configured request budget. wire_messages
            # accounts for system/tools/history and can compact it further if needed.
            record_budget = max(1, int(self.request.budget.initial_context_chars))
            detailed = []
            used = 0
            fits_all = True
            for rid in ordered:
                view = self._context_record_view(rid, detailed=True)
                view_size = len(json.dumps(view, ensure_ascii=False, default=str)) + 1
                if used + view_size > record_budget:
                    fits_all = False
                    break
                detailed.append(view)
                used += view_size

            if fits_all:
                # Reuse saved records as-is; do not turn admission previews
                # into a model-facing per-record review task.
                views = detailed
                return views, {
                    "offset": 0,
                    "limit": len(ordered),
                    "total": len(ordered),
                    "next_offset": None,
                    "record_ids": ordered,
                    "projection": "science_inline_v1",
                    "instruction": (
                        "All saved scientific fields, labels, associations, and evidence IDs "
                        "for this record set fit inline. Reuse them directly; "
                        "inspect_state is only needed for a specific unresolved question."
                    ),
                }

            # Large collections stay in the saved session; show only a finite
            # sample and stable source links. Exact rows remain available through
            # the existing inspect_state offset/record_ids interface.
            def directory_view(rid):
                record = self.state["records"][rid]
                source = record.get("source") if isinstance(record.get("source"), dict) else {}
                evidence_ids = source.get("evidence_ids")
                evidence_ids = list(evidence_ids) if isinstance(evidence_ids, list) else []
                fields = record.get("fields") if isinstance(record.get("fields"), dict) else {}
                return {
                    "observation_id": rid,
                    "source_unit_ids": sorted(self.source_roots(evidence_ids)),
                    "source_evidence_ids": evidence_ids,
                    "field_names": sorted(fields),
                    "identity_fields": self._record_identity_summary(record),
                    "verification_status": record.get("verification_status"),
                    "presentation": (
                        "saved_record_reference; inspect_state(record_ids=[this ID]) returns "
                        "exact scientific fields and evidence provenance"
                    ),
                }

            sample_limit = min(_INSPECT_STATE_PAGE_SIZE, len(ordered))
            offset = max(0, int(self.state.get("record_context_offset", 0)))
            page, paging = self._context_page(ordered, offset=offset, limit=sample_limit)
            views = [directory_view(rid) for rid in page]
            while (
                len(json.dumps(views, ensure_ascii=False, default=str)) > record_budget
                and len(page) > 1
            ):
                sample_limit = max(1, len(page) // 2)
                page, paging = self._context_page(ordered, offset=offset, limit=sample_limit)
                views = [directory_view(rid) for rid in page]
            paging["record_ids"] = page
            paging["projection"] = "record_directory_v1"
            paging["instruction"] = (
                "This is a finite sample of saved record IDs, identity summaries, field names, "
                "and source evidence links. The full saved records are unchanged. Use an exact "
                "record_ids lookup or offset/limit only when a particular record is needed; "
                "there is no need to walk all record pages by default."
            )
            return views, paging

        completed_sources = {
            uid
            for uid, decision in self.state["source_assessments"].items()
            if decision.get("status", "complete") == "complete"
        }
        related = set()
        active, pending = set(active), set(pending)
        for rid, record in self.state["records"].items():
            roots = self.source_roots(record["source"]["evidence_ids"])
            if (
                rid in pending
                or bool(roots & active)
                or (not active and (not roots or not roots <= completed_sources))
            ):
                related.add(rid)
        page, paging = self._context_page(
            ordered,
            offset=self.state.get("record_context_offset", 0),
            limit=min(
                _INSPECT_STATE_PAGE_SIZE, self.state.get("record_context_limit", _RECORD_PAGE_SIZE)
            ),
        )
        views = [
            self._context_record_view(rid, detailed=rid in related and rid not in bulk_records)
            for rid in page
        ]
        paging["record_ids"] = page
        paging["instruction"] = (
            "Use inspect_state(record_ids=[...]) for complete saved scientific fields, labels, associations, admission, and evidence IDs."
        )
        return views, paging

    def _set_coverage_hint(self, entry, source_id, coverage):
        """Expose computed coverage guidance without changing a saved handoff."""
        entry["coverage_hint"] = self._text_next_action(source_id, coverage)

    def _reading_document_context(self, source_ids, *, limit=6):
        """Expose compact notes for active asset groups and directly linked assets."""
        asset_ids = []
        for source_id in source_ids:
            if source_id in self.catalog:
                asset_id = self.catalog[source_id].get("asset_id")
                if asset_id and asset_id not in asset_ids:
                    asset_ids.append(asset_id)
        documents = self.state.get("notebook", {}).get("materials", {})
        context = document_context(documents, asset_ids, limit=limit)
        # Read receipts are already available. Give the planner directly usable
        # references for unwritten material notes instead of sending it back
        # through the global receipt directory to rediscover the same text.
        unwritten = []
        for asset_id in asset_ids:
            if asset_id in documents:
                continue
            evidence_ids = []
            roots = []
            for evidence_id in self.state.get("observed", {}):
                matching = [
                    uid
                    for uid in self.source_roots([evidence_id])
                    if self.catalog.get(uid, {}).get("asset_id") == asset_id
                ]
                if matching:
                    evidence_ids.append(evidence_id)
                    roots.extend(matching)
            if evidence_ids:
                unwritten.append(
                    {
                        "asset_id": asset_id,
                        "observed_evidence_count": len(evidence_ids),
                        "evidence_ids": evidence_ids[-8:],
                        "source_unit_ids": list(dict.fromkeys(roots))[-8:],
                    }
                )
            if len(unwritten) >= limit:
                break
        if getattr(self, "reading_batch_mode", "direct") == "direct":
            return context
        context["materials_without_notes"] = unwritten
        if unwritten:
            context["next_action"] = (
                "You have already read the listed material but have not saved what "
                "it contains or how to use it. After the current useful batch, call "
                "update_notebook(materials=[...]) using these saved evidence IDs: "
                "describe the material, summarize what you learned, explain how "
                "headers/rows/notes/prose connect, and name missing context as open "
                "questions. You do not need to reread these unchanged ranges or "
                "page through the global read_memory directory to obtain IDs. "
                "Use the document to choose the next original source or save "
                "supported records. This is a reading aid, not a completion gate."
            )
        return context

    def _context_memory(self, source_ids):
        compact = compact_reading_memory(self)
        wanted = set(source_ids)
        units = [item for item in compact["units"] if item.get("unit_id") in wanted]
        for item in units:
            source_id = item.get("unit_id")
            coverage = self._source_text_coverage(source_id)
            if coverage is None:
                continue
            item.update(
                {
                    "text_coverage_complete": coverage["coverage_complete"],
                    "text_length": coverage["text_length"],
                }
            )
            if coverage["evidence_ids"] or not item.get("read_char_spans"):
                item.update(
                    {
                        "read_char_spans": coverage["read_char_spans"],
                        "remaining_char_spans": coverage["remaining_char_spans"],
                        "coverage_evidence_ids": coverage["evidence_ids"],
                    }
                )
            self._set_coverage_hint(item, source_id, coverage)
        refs = {item.get("assessment_ref") for item in units if item.get("assessment_ref")}
        return {
            "units": units,
            "shared_assessments": {
                key: value for key, value in compact["shared_assessments"].items() if key in refs
            },
            "presentation": (
                (
                    "Use already-read source text and evidence directly from the current context. "
                    "Request a specific source range only when a task-relevant fact is missing."
                )
                if getattr(self, "reading_batch_mode", "direct") == "direct"
                else (
                    "Only active or directory-page source memory is inline. Use "
                    "read_memory(unit_ids=[...]) for exact receipts, conclusions, "
                    "coverage ranges, and unread ranges."
                )
            ),
        }

    def _recent_history_tool_ids(self):
        starts = [
            index
            for index, message in enumerate(self.state["messages"])
            if message.get("role") == "assistant"
        ]
        if not starts:
            return set()
        start = starts[max(0, len(starts) - 2)]
        return {
            message.get("tool_call_id")
            for message in self.state["messages"][start:]
            if message.get("role") == "tool" and message.get("tool_call_id")
        }

    @classmethod
    def _compact_scope_value(cls, value):
        """Compact locator trees without changing saved reading receipts."""
        if isinstance(value, list):
            return [cls._compact_scope_value(item) for item in value]
        if not isinstance(value, dict):
            return value
        compact = {}
        for key, item in value.items():
            if key in {"locator", "source_locator"} and isinstance(item, dict):
                compact[key] = cls._compact_source_locator(item)
            elif key in {"locators", "source_locators"} and isinstance(item, list):
                compact[key] = [
                    cls._compact_source_locator(locator)
                    if isinstance(locator, dict)
                    else cls._compact_scope_value(locator)
                    for locator in item
                ]
            elif key == "original_article" and isinstance(item, dict):
                compact[key] = cls._compact_source_locator({"original_article": item}).get(
                    "original_article", {}
                )
            else:
                compact[key] = cls._compact_scope_value(item)
        return compact

    @classmethod
    def _compact_reading_scope(cls, value):
        """Keep actual ranges and IDs while dropping repeated article payloads."""
        return cls._compact_scope_value(value)

    @staticmethod
    def _is_read_text_feedback(value):
        """Identify a native-text read receipt without relying on its tool name.

        Tool replies are persisted as ordinary JSON and older sessions do not
        carry a tool marker inside the result. The native unit plus its source
        character count and continuation cursor are the stable read_text
        contract; image/table receipts do not have this combination.
        """
        if not isinstance(value, dict):
            return False
        if value.get("read_text_projection") == "already_covered_v1":
            return True
        if not isinstance(value.get("unit"), dict):
            return False
        unit = value["unit"]
        return (
            unit.get("unit_type") == "native_text"
            and "source_characters" in value
            and "next_offset" in value
            and value.get("status") in {"observed", "already_observed"}
        )

    @classmethod
    def _compact_read_text_feedback(cls, value, *, direct=False):
        """Keep an exact selected native range usable in the recent wire.

        ``read_text`` receipts commonly contain the acquisition article and
        task scope alongside the selected characters. Those fields remain in
        the saved message, but repeating them can push the actual text behind
        the generic history reference. This projection keeps the complete
        selected string (when it fits the existing bounded source budget), its
        exact locator and the continuation metadata needed to read the next
        range.
        """
        if not cls._is_read_text_feedback(value):
            return value
        if value.get("read_text_projection") == "already_covered_v1":
            projected = {
                key: value[key]
                for key in (
                    "read_text_projection",
                    "status",
                    "unit_id",
                    "source_unit_id",
                    "selected_char_span",
                    "selected_text",
                    "source_characters",
                    "requested_max_chars",
                    "effective_max_chars",
                    "page_limit_applied",
                    "next_offset",
                    "next_unread_span",
                    "coverage_complete",
                    "source_coverage",
                    "evidence_ids",
                    "evidence_units",
                    "next_action",
                )
                if key in value
            }
            if direct:
                projected["instruction"] = (
                    "This is the existing saved read, with its original evidence IDs and text. "
                    "Use it for supported records or submission; no fresh read, directory lookup, "
                    "or assessment is needed just to reuse it."
                )
            return projected
        unit = value["unit"]
        compact_unit = {}
        for key in (
            "unit_id",
            "parent_unit_id",
            "source_unit_id",
            "article_id",
            "asset_id",
            "unit_type",
            "text",
            "raw_transcription_scope",
        ):
            if key in unit and unit[key] not in (None, ""):
                compact_unit[key] = unit[key]
        if isinstance(unit.get("locator"), dict):
            compact_unit["locator"] = cls._compact_source_locator(unit["locator"])
        if isinstance(unit.get("source_locator"), dict):
            compact_unit["source_locator"] = cls._compact_source_locator(unit["source_locator"])

        projected = {
            "unit": compact_unit,
            "unit_id": unit.get("unit_id"),
            "status": value.get("status"),
            "next_offset": value.get("next_offset"),
            "source_characters": value.get("source_characters"),
            "read_text_projection": "selected_text_v1",
            "source_unit_id": value.get("source_unit_id"),
            "requested_max_chars": value.get("requested_max_chars"),
            "effective_max_chars": value.get("effective_max_chars"),
            "page_limit_applied": value.get("page_limit_applied"),
            "coverage_complete": value.get("coverage_complete"),
            "source_coverage": value.get("source_coverage"),
            "evidence_ids": value.get("evidence_ids"),
            "next_action": value.get("next_action"),
            "instruction": (
                (
                    "The exact selected native source text is inline (not a summary). "
                    "Reuse its saved evidence IDs. Record supported observations or submit "
                    "using this text; read a remaining span only when a specific task-relevant "
                    "fact is missing. No extra assessment is required solely because a receipt "
                    "is marked pending."
                )
                if direct
                else (
                    "The exact selected native source text is inline (not a summary). "
                    "Use source_coverage.remaining_char_spans to select relevant unread "
                    "text, or use the saved evidence IDs to reuse an existing range. "
                    "Save supported results directly. A source assessment is optional and "
                    "is only needed to preserve a concrete source-scope disposition."
                )
            ),
        }
        text = compact_unit.get("text")
        if isinstance(text, str):
            projected["text_characters"] = len(text)
        locator = compact_unit.get("locator") or {}
        if isinstance(locator, dict) and locator.get("char_span") is not None:
            projected["selected_char_span"] = locator["char_span"]
        if isinstance(value.get("reading_scope"), dict):
            projected["reading_scope"] = cls._compact_reading_scope(value["reading_scope"])
        if direct:
            projected["instruction"] = (
                "This exact selected text is already saved and its evidence IDs are reusable. "
                "Record supported observations or submit from this evidence. Read only a needed "
                "uncovered range; no additional assessment is required solely because this receipt "
                "is pending."
            )
        return projected

    @staticmethod
    def _is_transcription_feedback(value):
        """Identify a saved literal-reading receipt or its bounded tool view."""
        return (
            isinstance(value, dict)
            and isinstance(value.get("transcription_id"), str)
            and isinstance(value.get("items"), list)
            and ("source_unit_id" in value or isinstance(value.get("source_region"), dict))
        )

    @classmethod
    def _compact_transcription_feedback(cls, value):
        """Share one source locator while retaining every literal item.

        Visual transcription responses attach the same source-region object to
        every item, which would otherwise repeat full article metadata across
        every literal candidate. Items remain immutable evidence: keep their
        raw text, styles, and ambiguities intact while hoisting a shared
        locator to the receipt level and compacting repeated article metadata.
        """
        if not cls._is_transcription_feedback(value):
            return value

        source_region = value.get("source_region")
        compact_source = (
            cls._compact_source_locator(source_region) if isinstance(source_region, dict) else None
        )
        item_regions = []
        for item in value.get("items", []):
            region = item.get("source_region") if isinstance(item, dict) else None
            item_regions.append(
                cls._compact_source_locator(region) if isinstance(region, dict) else None
            )
        shared_source = (
            compact_source
            if compact_source is not None
            and all(region in (None, compact_source) for region in item_regions)
            else None
        )
        if shared_source is None and compact_source is None:
            nonempty = [region for region in item_regions if region is not None]
            if nonempty and all(region == nonempty[0] for region in nonempty):
                shared_source = nonempty[0]

        projection = {}
        for key, item in value.items():
            if key in {"items", "source_region", "ocr_unit", "ocr_tokens", "ocr_preflight"}:
                continue
            projection[key] = item
        if shared_source is not None:
            projection["source_region"] = shared_source
            projection["items_source_region"] = "source_region"

        items = []
        for item, region in zip(value.get("items", []), item_regions):
            if not isinstance(item, dict):
                items.append(item)
                continue
            compact_item = {key: item[key] for key in item if key != "source_region"}
            if region is not None:
                if shared_source is not None and region == shared_source:
                    compact_item["source_region_ref"] = "source_region"
                else:
                    compact_item["source_region"] = region
            items.append(compact_item)
        projection["items"] = items
        projection["item_count"] = value.get("item_count", len(items))
        projection["transcription_projection"] = "items_v1"
        return projection

    def _memory_directory_entry(self, unit_id):
        """Return a literal, compact directory item; exact receipts stay in memory."""
        unit = self.catalog[unit_id]
        locator = unit.get("locator") or {}
        if not isinstance(locator, dict):
            locator = {}
        # Directory browsing needs coordinates, not a second copy of long locators,
        # coverage prose, captions, or headings. The literal preview carries source text.
        locator_keys = (
            "page",
            "page_number",
            "pages",
            "table",
            "table_number",
            "figure",
            "figure_number",
            "section_number",
            "row",
            "char_span",
            "range",
        )
        locator_summary = {}
        for key in locator_keys:
            value = locator.get(key)
            if isinstance(value, (str, int, float, bool)):
                locator_summary[key] = value if not isinstance(value, str) else value[:80]
            elif (
                isinstance(value, (list, tuple))
                and len(value) <= 8
                and all(isinstance(item, (str, int, float, bool)) for item in value)
            ):
                locator_summary[key] = list(value)
        text = unit.get("text")
        preview = text[:180] if isinstance(text, str) and text else None
        title = unit.get("title")
        if not isinstance(title, str) or not title:
            title = next(
                (
                    locator.get(key)
                    for key in ("heading", "caption", "label")
                    if isinstance(locator.get(key), str) and locator.get(key)
                ),
                None,
            )
        assessment = self.state.get("source_assessments", {}).get(unit_id) or {}
        coverage = self._source_text_coverage(unit_id)
        observed_ids = [
            evidence_id
            for evidence_id in self.state.get("observed", {})
            if unit_id in self.source_roots([evidence_id])
        ]
        if coverage is not None:
            read_status = (
                "unread"
                if not coverage["read_char_spans"]
                else "text_covered"
                if coverage["coverage_complete"]
                else "partially_read"
            )
        else:
            read_status = "observed" if observed_ids else "unread"
        entry = {
            "unit_id": unit_id,
            "asset_id": unit.get("asset_id"),
            "unit_type": unit.get("unit_type"),
            "read_status": read_status,
            "assessment_status": assessment.get("status"),
        }
        if preview:
            entry["text_preview_literal"] = preview
        elif isinstance(title, str) and title:
            entry["source_title_literal"] = title[:180]
        if locator_summary:
            entry["locator"] = locator_summary
        if coverage is not None:
            remaining_spans = coverage.get("remaining_char_spans") or []
            if remaining_spans:
                entry["next_unread_char_span"] = remaining_spans[0]
                entry["remaining_range_count"] = len(remaining_spans)
        elif observed_ids:
            entry["observed_evidence_count"] = len(observed_ids)
        return entry

    @classmethod
    def _compact_memory_page(
        cls,
        memory,
        ids,
        start,
        limit,
        *,
        extra=None,
        response_char_budget=_MEMORY_RESPONSE_CHARS,
    ):
        """Return complete locator-compacted memory entries within a char budget.

        reading_memory is the canonical receipt projection. The response
        is built from copies so repeated article abstracts/authors never leave
        the saved state, while exact IDs, assessment values, read ranges and
        locator coordinates remain available to the caller. Pagination is
        based on the number of IDs actually emitted, not the requested limit;
        this matters when a compact entry is still large enough to consume the
        whole feedback budget.
        """

        def build_payload(items, response_characters):
            consumed = len(items)
            next_offset = start + consumed if start + consumed < len(ids) else None
            return {
                **(extra or {}),
                "sources": items,
                "total_sources": len(ids),
                "offset": start,
                "limit": limit,
                "returned_sources": consumed,
                "next_offset": next_offset,
                "truncated": next_offset is not None,
                "response_char_budget": response_char_budget,
                "response_characters": response_characters,
                "response_budget_exceeded": (response_characters > response_char_budget),
                "memory_projection": "locator_compact_v1",
            }

        def serialized_size(items):
            # Include the envelope in the budget calculation. Iterating a few
            # times accounts for the digits in response_characters itself.
            response_characters = 0
            for _ in range(4):
                measured = len(
                    json.dumps(
                        build_payload(items, response_characters),
                        ensure_ascii=False,
                        default=str,
                    )
                )
                if measured == response_characters:
                    return measured
                response_characters = measured
            return response_characters

        page = {}
        end = min(len(ids), start + limit)
        for index in range(start, end):
            uid = ids[index]
            candidate = cls._compact_scope_value(public(memory[uid]))
            candidate_page = {**page, uid: candidate}
            candidate_size = serialized_size(candidate_page)
            # Never slice an entry. If the first complete entry is larger than
            # the budget, include it and make that fact explicit below.
            if page and candidate_size > response_char_budget:
                break
            page[uid] = candidate
            if candidate_size > response_char_budget:
                break

        response_characters = serialized_size(page)
        return build_payload(page, response_characters)

    def _reading_document_page(self, asset_ids, *, offset, limit):
        """Return exact saved note text with explicit document and field ranges."""
        materials = self.state.get("notebook", {}).get("materials", {})
        selected = []
        missing = []
        for asset_id in asset_ids:
            document = materials.get(asset_id)
            if not isinstance(document, dict):
                missing.append(asset_id)
                continue
            selected.append((asset_id, document))

        segments_source = []
        for asset_id, document in selected:
            for field in TEXT_FIELDS:
                value = document.get(field)
                if isinstance(value, str) and value:
                    segments_source.append(
                        (asset_id, document.get("revision", 1), field, None, value)
                    )
            questions = document.get("open_questions") or []
            if isinstance(questions, list):
                for item_index, question in enumerate(questions):
                    if isinstance(question, str) and question:
                        segments_source.append(
                            (
                                asset_id,
                                document.get("revision", 1),
                                "open_questions",
                                item_index,
                                question,
                            )
                        )

        total_characters = sum(len(item[4]) for item in segments_source)
        start = max(0, int(offset))
        requested_limit = max(1, int(limit))
        end = min(total_characters, start + requested_limit)
        segments = []
        absolute = 0
        for asset_id, revision, field, item_index, text in segments_source:
            field_start = absolute
            field_end = absolute + len(text)
            absolute = field_end
            left = max(start, field_start)
            right = min(end, field_end)
            if left >= right:
                continue
            segment = {
                "asset_id": asset_id,
                "revision": revision,
                "field": field,
                "field_offset": left - field_start,
                "field_characters": len(text),
                "page_offset": left - start,
                "text": text[left - field_start : right - field_start],
            }
            if item_index is not None:
                segment["item_index"] = item_index
            segments.append(segment)

        documents = []
        for asset_id, document in selected:
            documents.append(
                {
                    "asset_id": asset_id,
                    "revision": document.get("revision", 1),
                    "source_unit_ids": list(document.get("source_unit_ids") or []),
                    "evidence_ids": list(document.get("evidence_ids") or []),
                    "context_source_evidence_ids": list(
                        document.get("context_source_evidence_ids") or []
                    ),
                    "related_asset_ids": list(document.get("related_asset_ids") or []),
                }
            )
        returned = max(0, end - start)
        return {
            "status": "exact_saved_note_page",
            "reading_document_page_projection": "exact_saved_note_fields_v1",
            "documents": documents,
            "missing_asset_ids": missing,
            "offset": start,
            "limit": requested_limit,
            "total_characters": total_characters,
            "returned_characters": returned,
            "next_offset": end if end < total_characters else None,
            "truncated": end < total_characters,
            "segments": segments,
            "instruction": (
                "These are exact slices of the saved working-note fields, not original "
                "source evidence. Each segment names its asset, revision, field and "
                "field-relative offset. Continue at next_offset to retrieve the next "
                "characters without losing field boundaries."
            ),
        }

    def _recent_tool_observation_ids(self):
        """Return recently read observation IDs newest first for context projection."""
        ordered = []
        seen = set()

        def add(uid):
            if isinstance(uid, str) and uid in self.state["observed"] and uid not in seen:
                seen.add(uid)
                ordered.append(uid)

        for uid in reversed(self.state.get("recent_observation_ids", [])):
            add(uid)

        # Older sessions do not have the recency ledger. Tool receipts still
        # carry the exact unit IDs, so recover only a bounded recent suffix.
        for message in reversed(self.state["messages"][-64:]):
            if message.get("role") != "tool" and not (
                message.get("role") == "user"
                and str(message.get("content") or "").startswith("Observed tool result:\n")
            ):
                continue
            content = str(message.get("content") or "")
            if content.startswith("Observed tool result:\n"):
                content = content[len("Observed tool result:\n") :]
            try:
                value = json.loads(content)
            except (TypeError, ValueError):
                continue

            def visit(item):
                if isinstance(item, dict):
                    uid = item.get("unit_id")
                    if isinstance(uid, str) and uid in self.state["observed"]:
                        add(uid)
                    for child in item.values():
                        visit(child)
                elif isinstance(item, list):
                    for child in item:
                        visit(child)

            visit(value)
        return ordered

    def _latest_read_text_observation_ids(self):
        """Return every observation produced by the latest read_text tool batch."""
        messages = self.state.get("messages", [])
        for index in range(len(messages) - 1, -1, -1):
            message = messages[index]
            if message.get("role") != "assistant":
                continue
            calls = message.get("tool_calls") or []
            if not any(call.get("function", {}).get("name") == "read_text" for call in calls):
                continue

            end = next(
                (
                    result_index
                    for result_index in range(index + 1, len(messages))
                    if messages[result_index].get("role") == "assistant"
                ),
                len(messages),
            )
            batch_messages = messages[index + 1 : end]
            results_by_id = {
                result.get("tool_call_id"): result
                for result in batch_messages
                if result.get("role") == "tool" and result.get("tool_call_id")
            }
            # Older saved sessions represented tool results as user messages and
            # did not persist tool_call_id. Their replies are sequential, matching
            # the original assistant tool-call order.
            legacy_results = []
            for result in batch_messages:
                if result.get("role") != "user":
                    continue
                content = str(result.get("content") or "")
                prefix = "Observed tool result:\n"
                if content.startswith(prefix):
                    legacy_results.append(content[len(prefix) :])

            legacy_call_indices = [
                call_index
                for call_index, call in enumerate(calls)
                if call.get("id") not in results_by_id
            ]
            if len(legacy_results) == len(calls):
                legacy_result_by_call = dict(enumerate(legacy_results))
            else:
                legacy_result_by_call = dict(zip(legacy_call_indices, legacy_results))

            found = []
            seen = set()

            def visit(value):
                if isinstance(value, dict):
                    uid = value.get("unit_id")
                    if isinstance(uid, str) and uid in self.state["observed"] and uid not in seen:
                        seen.add(uid)
                        found.append(uid)
                    for key in ("unit_ids", "evidence_ids"):
                        ids = value.get(key)
                        if isinstance(ids, list):
                            for candidate in ids:
                                if (
                                    isinstance(candidate, str)
                                    and candidate in self.state["observed"]
                                    and candidate not in seen
                                ):
                                    seen.add(candidate)
                                    found.append(candidate)
                    for child in value.values():
                        visit(child)
                elif isinstance(value, list):
                    for child in value:
                        visit(child)

            for call_index, call in enumerate(calls):
                if call.get("function", {}).get("name") != "read_text":
                    continue
                result = results_by_id.get(call.get("id"))
                if result is None and call_index in legacy_result_by_call:
                    try:
                        visit(json.loads(legacy_result_by_call[call_index]))
                    except (TypeError, ValueError):
                        pass
                    continue
                if result is not None:
                    content = str(result.get("content") or "")
                    prefix = "Observed tool result:\n"
                    if content.startswith(prefix):
                        content = content[len(prefix) :]
                    try:
                        visit(json.loads(content))
                    except (TypeError, ValueError):
                        continue
            if found:
                return found
            break
        # Direct tool-level callers and older sessions may not have a native
        # assistant/tool batch; retain the newest saved read.
        recent = self._recent_tool_observation_ids()
        return recent[:1]

    def _touch_recent_observation_ids(self, value):
        """Persist read recency without changing the observed ID dictionary."""
        touched = []

        def visit(item):
            if isinstance(item, dict):
                uid = item.get("unit_id")
                if isinstance(uid, str) and uid in self.state["observed"] and uid not in touched:
                    touched.append(uid)
                for child in item.values():
                    visit(child)
            elif isinstance(item, list):
                for child in item:
                    visit(child)

        visit(value)
        if not touched:
            return
        recent = self.state.setdefault("recent_observation_ids", [])
        recent[:] = [uid for uid in recent if uid not in touched]
        recent.extend(touched)
        del recent[:-64]

    def wire_messages(self, *, system=None, tools=None, additional_context_chars=0):
        """Reconstruct working context and retain as much complete history as fits."""
        direct_mode = getattr(self, "reading_batch_mode", "direct") == "direct"
        active = set(self.state.get("active_source_units") or [])
        recent_observed_ids = self._recent_tool_observation_ids()
        recent_root_order = []
        for uid in recent_observed_ids:
            for root in self.source_roots([uid]):
                if root in active and root not in recent_root_order:
                    recent_root_order.append(root)
        active_root_order = recent_root_order + [
            uid for uid in sorted(active) if uid not in recent_root_order
        ]
        active_context_roots = set(active_root_order[:_ACTIVE_SOURCE_PAGE_SIZE])
        active_asset_ids = {
            self.unit(uid).get("asset_id")
            for uid in active
            if uid in self.catalog or uid in self.state.get("observed", {})
        }
        active_asset_ids.discard(None)
        presented = set()

        def remember(value):
            if isinstance(value, dict):
                uid = value.get("unit_id")
                if (
                    isinstance(uid, str)
                    and uid in self.state["observed"]
                    and value.get("unit_type")
                ):
                    presented.add(uid)
                for item in value.values():
                    remember(item)
            elif isinstance(value, list):
                for item in value:
                    remember(item)

        for message in self.state["messages"]:
            content = message.get("content") or ""
            if content.startswith("Observed tool result:\n"):
                content = content[len("Observed tool result:\n") :]
            try:
                remember(json.loads(content))
            except (TypeError, ValueError):
                pass
        source_views, text_seen, text_views = [], {}, set()
        active_observed_ids = []
        recent_rank = {uid: index for index, uid in enumerate(recent_observed_ids)}
        observed_items = list(self.state["observed"].items())
        observed_position = {uid: index for index, (uid, _unit) in enumerate(observed_items)}
        # This only changes the bounded working-set projection. The persisted
        # observed dictionary keeps its insertion order and stable aliases.
        selected_rank = {
            uid: index
            for index, uid in enumerate(
                dict.fromkeys(
                    [
                        *self.state.get("active_evidence_ids", []),
                        *self.state.get("active_image_ids", []),
                    ]
                )
            )
        }
        latest_read_ids = self._latest_read_text_observation_ids() if direct_mode else []
        latest_read_rank = {uid: rank for rank, uid in enumerate(latest_read_ids)}
        focused_rank = {
            uid: rank for rank, uid in enumerate(self.state.get("active_evidence_ids", []))
        }
        observed_items.sort(
            key=lambda item: (
                (0, latest_read_rank[item[0]])
                if item[0] in latest_read_rank
                else (1, focused_rank[item[0]])
                if item[0] in focused_rank
                else (2, recent_rank[item[0]])
                if item[0] in recent_rank
                else (3, selected_rank[item[0]])
                if item[0] in selected_rank
                else (4, observed_position[item[0]])
            )
        )
        inline_source_chars = 0
        # Direct mode admits saved source text before the wire-level request
        # budget selects it. A separate 8k prefilter discarded useful memory
        # while later history replay filled the same space with duplicate reads.
        inline_source_budget = (
            sum(
                len(item.get("text"))
                for _uid, item in observed_items
                if item.get("unit_type") == "native_text" and isinstance(item.get("text"), str)
            )
            if direct_mode
            else _INLINE_SOURCE_TEXT_BUDGET
        )
        for uid, unit in observed_items:
            roots = self.source_roots([uid])
            inline_direct_text = (
                direct_mode
                and unit.get("unit_type") == "native_text"
                and unit.get("asset_id") in active_asset_ids
            )
            if (
                not active
                and roots
                and roots
                <= {
                    uid
                    for uid, item in self.state["source_assessments"].items()
                    if item.get("status", "complete") == "complete"
                }
            ):
                continue
            if active:
                if not (roots & active_context_roots) and not inline_direct_text:
                    continue
            elif uid not in presented:
                continue
            if unit.get("unit_type") == "native_text":
                key = (
                    tuple(sorted(roots)),
                    tuple(unit.get("locator", {}).get("char_span") or []),
                    unit.get("text"),
                )
                if key in text_views:
                    continue
                text_views.add(key)
            if unit.get("unit_type") in {
                "table_row",
                "native_table_row",
            } and uid not in self.state.get("active_row_ids", []):
                # Old physical rows remain saved and addressable; read_rows
                # selects the range currently needed rather than replaying every
                # previously visited row in each subsequent model request.
                continue
            active_observed_ids.append(uid)
            if len(source_views) >= _ACTIVE_OBSERVED_PAGE_SIZE and not inline_direct_text:
                continue
            if inline_direct_text:
                view = {
                    key: public(unit[key])
                    for key in ("unit_id", "parent_unit_id", "asset_id", "unit_type", "text")
                    if key in unit
                }
                view["locator"] = self._compact_text_locator(unit.get("locator"))
            else:
                view = public(dict(unit))
            if (
                unit.get("unit_type") == "native_table"
                and self.state.get("table_presentation", {}).get(uid) == "content_requested"
            ):
                # Whole-table styles remain in native tools. Rehydrating them
                # here repeats every cell's metadata on each planner request;
                # read_rows(include_cell_metadata=True) restores requested styles.
                view = public(self._table_view(unit, include_rows=True, include_raw_cells=False))
            if unit.get("unit_type") == "analysis_output":
                execution = unit.get("execution") or {}
                view.pop("text", None)
                view["execution"] = {
                    key: execution.get(key)
                    for key in (
                        "status",
                        "source_provenance",
                        "reading_scope",
                        "analysis_result_path",
                        "result_filename",
                    )
                }
                view["presentation"] = (
                    "Saved structured script result; use read_workspace with result_filename for exact values. stdout is preview only."
                )
            if (
                unit.get("content_path")
                and uid not in self.state["active_image_ids"]
                and uid not in self.state.get("active_evidence_ids", [])
            ):
                view["presentation"] = (
                    "saved_image_view; visual_observation text is retained inline and in workspace/vision_notes/"
                )
            # Internal identifiers/provenance remain in saved units, not repeated
            # as verbose model context. The source/evidence IDs stay addressable.
            # Acquisition attaches the same article payload to the unit and its
            # locator; retain only the compact locator identity in this projection.
            for key in (
                "object_id",
                "article_id",
                "evidence_refs",
                "original_article",
                "task_scope",
            ):
                view.pop(key, None)
            view["locator"] = self._compact_source_locator(view.get("locator") or {})
            text = view.get("text")
            if text:
                if text in text_seen:
                    view.pop("text")
                    view["same_text_as"] = text_seen[text]
                else:
                    text_seen[text] = uid
            text = view.get("text")
            if text:
                text_size = len(text)
                if (
                    inline_source_chars + text_size > inline_source_budget
                    if direct_mode
                    else text_size > _INLINE_SOURCE_TEXT_CHARS
                    or inline_source_chars + text_size > _INLINE_SOURCE_TEXT_BUDGET
                ):
                    view.pop("text")
                    view["text_presentation"] = {
                        "status": "saved_observation",
                        "unit_id": uid,
                        "available_range": [0, text_size],
                        "instruction": (
                            (
                                "This text is already saved. Reuse its evidence ID; read an "
                                "exact range only if the needed text itself exceeds the current "
                                "context budget."
                            )
                            if direct_mode
                            else (
                                "Read exact source characters with read_text(unit_id, offset, max_chars); "
                                "the saved range is not truncated."
                            )
                        ),
                    }
                else:
                    inline_source_chars += text_size
            inventory = next(
                (
                    value
                    for value in self.state["table_inventories"].values()
                    if value["unit_id"] == uid
                ),
                None,
            )
            if inventory is not None:
                table_rows = view.pop("rows", None)
                full_view_size = len(
                    json.dumps({**view, "rows": table_rows or []}, ensure_ascii=False, default=str)
                )
                show_preview = (
                    self.state.get("table_presentation", {}).get(uid) != "content_requested"
                    or full_view_size > _INLINE_SOURCE_TEXT_BUDGET
                )
                if show_preview:
                    view.pop("raw_cells", None)
                    view["preview_rows"] = unit.get("preview_rows", []) or [
                        {"row": i, "values": row} for i, row in enumerate((table_rows or [])[:5], 1)
                    ]
                    view["complete_structure_inventory"] = inventory["structure"]["summary"]
                    view["structure_evidence_id"] = inventory["evidence_id"]
                    view["presentation"] = (
                        "All original cells remain saved. inspect_table/read_table_report describe complete physical coverage; read_rows accesses exact cells. Confirm scientific mapping before collect_table_blocks."
                    )
                elif isinstance(table_rows, list):
                    view["rows"] = table_rows
            if isinstance(view.get("rows"), list):
                rows, chars = [], 0
                for index, row in enumerate(view["rows"]):
                    metadata = view.get("raw_cells") or []
                    size = len(json.dumps(row, ensure_ascii=False, default=str))
                    if index < len(metadata):
                        size += len(json.dumps(metadata[index], ensure_ascii=False, default=str))
                    if rows and chars + size > self.request.budget.initial_context_chars:
                        break
                    rows.append(row)
                    chars += size
                if len(rows) < len(view["rows"]):
                    view["presentation"] = {
                        "status": "partial",
                        "start_row": 1,
                        "end_row": len(rows),
                        "total_rows": len(view["rows"]),
                        "next_row": len(rows) + 1,
                        "instruction": "Explicit whole-row range of a large table. Full original cells remain saved; read_rows retrieves the remainder (include_cell_metadata=true restores selected styles).",
                    }
                    view["rows"] = rows
                    if isinstance(view.get("raw_cells"), list):
                        view["raw_cells"] = view["raw_cells"][: len(rows)]
            source_views.append(view)
        inline_observed_ids = [item["unit_id"] for item in source_views if item.get("unit_id")]
        working_sources_page = {
            "offset": 0,
            "limit": len(inline_observed_ids),
            "total": len(active_observed_ids),
            "next_offset": len(inline_observed_ids)
            if len(inline_observed_ids) < len(active_observed_ids)
            else None,
            "unit_ids": inline_observed_ids,
            "instruction": (
                (
                    "Already-read native text from active assets is inline with its evidence IDs. "
                    "Reuse it directly; read only a specific task-relevant range whose text is not "
                    "already present. No page-by-page source traversal is needed."
                )
                if getattr(self, "reading_batch_mode", "direct") == "direct"
                else (
                    "Only a bounded observed-unit page is inline. Use read_text/read_rows "
                    "with exact source ranges or inspect_state(offset, limit) for other "
                    "saved observation IDs."
                )
            ),
        }
        catalog, catalog_page = self._catalog_context_page(active)
        copy_runs = self.table_copy_runs()
        bulk_records = {
            rid for run in copy_runs.values() for rid in run.get("result", {}).get("record_ids", [])
        }
        table_runs = [
            {
                "run_id": run_id,
                "unit_id": run["unit_id"],
                "copied_rows": run.get("result", {}).get("count", 0),
                "start_row": run.get("start_row"),
                "end_row": run.get("end_row"),
                "block_count": len(run.get("result", {}).get("blocks", [])),
                "report_path": run.get("result", {}).get("report_path"),
                "instruction": "Copied rows remain saved; use read_table_report only when a specific extracted value needs review.",
            }
            for run_id, run in copy_runs.items()
        ]
        pending_records_for_context = set(self.pending_record_ids())
        records, record_page = self._context_record_page(
            active_context_roots, pending_records_for_context, bulk_records
        )
        if record_page.get("projection") == "record_directory_v1":
            record_page["source_ranges"] = [
                {
                    "run_id": item["run_id"],
                    "unit_id": item["unit_id"],
                    "start_row": item["start_row"],
                    "end_row": item["end_row"],
                    "copied_rows": item["copied_rows"],
                }
                for item in table_runs
                if item.get("start_row") is not None or item.get("end_row") is not None
            ]
        # The first context message carries complete current transcriptions and
        # saved records. Recent tool replies must keep the assistant/tool contract,
        # but repeating those immutable payloads wastes the planner context.
        closed_sources = {
            uid
            for uid, item in self.state["source_assessments"].items()
            if item.get("status", "complete") == "complete"
        }
        transcription_ids = list(self.state["transcriptions"])
        transcription_ids.sort(
            key=lambda tid: (
                not bool(
                    self.source_roots([self.state["transcriptions"][tid]["source_unit_id"]])
                    & active_context_roots
                )
            )
        )
        transcription_page_ids, transcription_page = self._context_page(transcription_ids)
        transcription_views = []
        for tid in transcription_page_ids:
            value = self.state["transcriptions"][tid]
            roots = self.source_roots([value["source_unit_id"]])
            if roots & active_context_roots or not roots or not roots <= closed_sources:
                transcription_views.append(self._compact_transcription_feedback(value))
            else:
                transcription_views.append(
                    {
                        "transcription_id": tid,
                        "source_unit_id": value["source_unit_id"],
                        "presentation": "focus_sources restores literal text",
                    }
                )
        transcription_page["instruction"] = (
            (
                "The shown transcription items are saved literal evidence; use them directly "
                "for supported results. Select a source only when a specific omitted "
                "transcription is needed, and reread only to resolve a concrete ambiguity."
            )
            if getattr(self, "reading_batch_mode", "direct") == "direct"
            else (
                "Only a bounded transcription page is inline. Select the source with "
                "focus_sources and use read_text/read_transcription for exact content."
            )
        )
        complete_transcription_ids = {
            value.get("transcription_id")
            for value in transcription_views
            if isinstance(value, dict) and value.get("items") is not None
        }

        current_browser = None

        def browser_view(value):
            if isinstance(value, dict):
                if "selected_item_labels" in value and "transcription_id" in value:
                    # An explicit saved-item lookup may target a closed source,
                    # whose transcription is not present in the active context.
                    # Keep the requested small items in the tool reply.
                    return value
                if value.get("browser_mode") == "direct_cdp_no_model" and "observation" in value:
                    return value["observation"]
                for item in value.values():
                    found = browser_view(item)
                    if found is not None:
                        return found
            elif isinstance(value, list):
                for item in reversed(value):
                    found = browser_view(item)
                    if found is not None:
                        return found
            return None

        for message in reversed(self.state["messages"][-3:]):
            raw = (message.get("content") or "").removeprefix("Observed tool result:\n")
            try:
                current_browser = browser_view(json.loads(raw))
            except (TypeError, ValueError):
                continue
            if current_browser is not None:
                break
        if current_browser is not None:
            browser_size = len(json.dumps(current_browser, ensure_ascii=False, default=str))
            if browser_size > _INLINE_RECORD_CHARS:
                current_browser = {
                    "url": current_browser.get("url")
                    if isinstance(current_browser, dict)
                    else None,
                    "presentation": (
                        "Saved browser observation is larger than the inline "
                        "working budget. Use read_history with its message "
                        "offset/content range or browser_inspect for a fresh "
                        "bounded observation."
                    ),
                    "available_characters": browser_size,
                }

        def compact_feedback(value):
            if isinstance(value, dict):
                value = {key: item for key, item in value.items() if key != "prefilter_feedback"}
                if {
                    "record_contract",
                    "positive_evidence_kinds",
                    "label_attribution",
                    "semantic_evidence",
                    "requirements",
                } <= value.keys():
                    # This deterministic contract is a short, actionable tool
                    # result. Preserve its complete schema/requirements inline.
                    return {
                        **value,
                        "strict_requirements_projection": "record_contract_v1",
                    }
                if (
                    value.get("history_page_projection") == "exact_char_range_v1"
                    or isinstance(value.get("reading_document_page"), dict)
                    and value["reading_document_page"].get("reading_document_page_projection")
                    == "exact_saved_note_fields_v1"
                ):
                    # These are already explicit, bounded pages. Do not replace
                    # requested rows or note text with a generic reference.
                    return value
                if value.get("page_projection") == "inspect_state_directory_v1":
                    compact_page = dict(value)
                    compact_page["units"] = [
                        {
                            **dict(unit),
                            "locator": self._compact_source_locator(unit.get("locator", {})),
                        }
                        if isinstance(unit, dict)
                        else unit
                        for unit in value.get("units", [])
                    ]
                    compact_page["instruction"] = (
                        str(value.get("instruction") or "")
                        + " Compact feedback keeps record/evidence IDs, statuses, reasons and next actions; "
                        "use inspect_state(record_ids=[...]) for full fields/provenance and read_history "
                        "for complete locator receipts."
                    )
                    return compact_page
            read_text_feedback = self._is_read_text_feedback(value)
            transcription_feedback = self._is_transcription_feedback(value)
            if isinstance(value, dict):
                value = self._compact_tool_observation(value)
                if isinstance(value.get("reading_scope"), dict):
                    value = dict(value)
                    value["reading_scope"] = self._compact_reading_scope(value["reading_scope"])
                if isinstance(value.get("unit"), dict):
                    value = dict(value)
                    unit = self._compact_scope_value(value["unit"])
                    unit.pop("original_article", None)
                    unit.pop("task_scope", None)
                    value["unit"] = unit
                if read_text_feedback:
                    # Return the selected-range projection before the generic
                    # recursive pass can mistake its nested unit for a bare
                    # saved-unit reference and replace the text with a pointer.
                    direct_feedback = getattr(self, "reading_batch_mode", "direct") == "direct"
                    projected = self._compact_read_text_feedback(value, direct=direct_feedback)
                    if (
                        direct_feedback
                        and value.get("read_text_projection") == "already_covered_v1"
                    ):
                        source_id = value.get("source_unit_id") or value.get("unit_id")
                        selected_span = value.get("selected_char_span")
                        inline_text = (
                            self._saved_source_text(
                                source_id,
                                selected_span,
                                allowed_evidence_ids=set(inline_source_text_by_id),
                            )
                            if isinstance(selected_span, (list, tuple)) and len(selected_span) == 2
                            else None
                        )
                        if (
                            isinstance(projected.get("selected_text"), str)
                            and inline_text == projected["selected_text"]
                        ):
                            projected.pop("selected_text", None)
                            projected["selected_text_inline_in_current_state"] = True
                    return projected
                if transcription_feedback:
                    return self._compact_transcription_feedback(value)
            script_feedback = self._script_result_feedback(value)
            if script_feedback is not None:
                return {key: compact_feedback(item) for key, item in script_feedback.items()}
            if isinstance(value, dict) and "guide" in value:
                return {
                    **{k: v for k, v in value.items() if k != "guide"},
                    "guide_content": "The active guide is supplied in the system prompt; reading_guide switches workflows.",
                }
            if isinstance(value, dict):
                if "selected_records" in value and isinstance(value.get("selected_records"), list):
                    already_compact = value.get(
                        "selected_records_projection"
                    ) == "compact_v1" or isinstance(value.get("source_locator_catalog"), list)
                    # ``inspect_state(record_ids=...)`` already returns this
                    # projection. Preserve its shared catalog and indices when a
                    # saved tool reply passes through wire compaction again.
                    compact = (
                        dict(value)
                        if already_compact
                        else self._compact_selected_records(value["selected_records"])
                    )
                    compact["instruction"] = value.get("instruction") or (
                        "Exact fields, semantic claims, field evidence IDs, field provenance, and "
                        "source locator references are shown for the returned records. "
                        "source_locator_indices resolve in source_locator_catalog. Use focus_sources "
                        "with the referenced evidence IDs and read the needed source region when "
                        "reviewing or correcting a value."
                    )
                    if "current_review_issues" in value:
                        compact["current_review_issues"] = value["current_review_issues"]
                    return compact
                if value.get("browser_mode") == "direct_cdp_no_model" and "observation" in value:
                    observation = value["observation"]
                    return {
                        "ok": value.get("ok"),
                        "status": value.get("status"),
                        "url": observation.get("url"),
                        "presentation": "The recent page appears once under current_browser. Earlier full observations remain in saved history; inspect_history restores them, browser_inspect refreshes the current live page.",
                    }
                if {
                    "status",
                    "completed_source_units",
                    "disposition",
                    "remaining_source_units",
                } <= value.keys():
                    return {
                        "status": value.get("status"),
                        "disposition": value.get("disposition"),
                        "completed_source_count": len(value.get("completed_source_units") or []),
                        "remaining_source_count": len(value.get("remaining_source_units") or []),
                        "presentation": (
                            (
                                "Source assessment is saved. Reuse the saved evidence and text for "
                                "records or submission; retrieve a specific receipt only if a "
                                "task-relevant detail is missing."
                            )
                            if getattr(self, "reading_batch_mode", "direct") == "direct"
                            else (
                                "Source assessment is saved in source_assessments and reading_memory. "
                                "Use focus_sources with source IDs, then read_text/read_table/read_image as appropriate to restore exact source evidence."
                            )
                        ),
                    }
                if (
                    set(value).issubset({"status", "unit_ids", "next_action"})
                    and "unit_ids" in value
                ):
                    return {
                        "status": value.get("status"),
                        "unit_ids": value.get("unit_ids"),
                        "unit_count": len(value.get("unit_ids") or []),
                        "next_action": value.get("next_action"),
                        "presentation": (
                            (
                                "The source IDs are saved. Use focus_sources only for a "
                                "specific task-relevant source; already-read evidence can be "
                                "reused directly, and only unread needed content requires a read."
                            )
                            if getattr(self, "reading_batch_mode", "direct") == "direct"
                            else (
                                "The source IDs are saved; use focus_sources with an explicit "
                                "source scope, then read the needed source tool to restore evidence."
                            )
                        ),
                    }
                if "copy_coverage" in value:
                    # Old direct-copy replies remain on disk; replay only their
                    # receipt, never all copied IDs and per-row evidence.
                    return {
                        "status": value.get("status"),
                        "copied_rows": value.get("count", 0),
                        "run_id": value.get("run_id"),
                        "instruction": "Full copied records and coverage are saved; use table_runs and read_table_report.",
                    }
                if "messages" in value and "total_messages" in value:
                    # Old sessions can contain a full table or nested prior
                    # lookup in a history reply. Keep the original on disk and
                    # expose a resumable excerpt in the working context.
                    remaining = _HISTORY_CONTEXT_CHARS
                    page = []
                    next_start = value.get("next_start")
                    next_offset = value.get("next_content_offset", 0)
                    for index, item in enumerate(value["messages"]):
                        entry = dict(item)
                        message = dict(entry["message"])
                        content = str(message.get("content") or "")
                        taken = content[:remaining]
                        message["content"] = taken
                        entry["message"] = message
                        page.append(entry)
                        remaining -= len(taken)
                        original_truncated = bool(item.get("content_truncated"))
                        if len(taken) < len(content):
                            next_start = entry["message_index"]
                            next_offset = entry.get("content_offset", 0) + len(taken)
                            entry["content_truncated"] = True
                            break
                        if remaining <= 0:
                            # A previous read_history call may have already
                            # supplied exactly this 3,000-character page. Its
                            # continuation points must survive this projection.
                            if not original_truncated:
                                # Prefer an in-page continuation when this
                                # projection cuts between two messages. If the
                                # saved page already points beyond its visible
                                # messages, preserve that exact pointer.
                                if index + 1 < len(value["messages"]):
                                    next_start = value["messages"][index + 1]["message_index"]
                                    next_offset = 0
                                elif value.get("next_start") is None:
                                    next_start = None
                                    next_offset = 0
                            break
                    return {
                        **value,
                        "messages": page,
                        "next_start": next_start,
                        "next_content_offset": next_offset,
                    }
                uid = value.get("unit_id")
                if (
                    isinstance(uid, str)
                    and uid in self.state["observed"]
                    and value.get("unit_type")
                ):
                    return {
                        "unit_id": uid,
                        "presentation": "saved in working_sources or available through focus_sources",
                    }
                transcription_id = value.get("transcription_id")
                if (
                    transcription_id in self.state["transcriptions"]
                    and value.get("independent_transcription_id") is None
                    and ("items" in value or "source_unit_id" in value)
                ):
                    presentation = (
                        "complete transcription is in current context under transcriptions"
                        if transcription_id in complete_transcription_ids
                        else "saved transcription is in current context; focus_sources restores literal text"
                    )
                    saved = self.state["transcriptions"][transcription_id]
                    return {
                        "transcription_id": transcription_id,
                        "source_unit_id": saved.get("source_unit_id"),
                        "source_region": saved.get("source_region"),
                        "presentation": presentation,
                    }
                if (
                    "units" in value
                    and "records" in value
                    and isinstance(value.get("units"), list)
                    and isinstance(value.get("records"), list)
                ):
                    # inspect_state is a paginated snapshot. The old
                    # projection exposed only page lengths as *_count; after
                    # a second wire projection that made a page of six units
                    # look like the complete nine-unit catalog. Keep totals
                    # and returned page sizes under distinct names, together
                    # with every cursor/status scalar needed to continue the
                    # exact snapshot from disk.
                    reference = {
                        "status": "saved_state_reference",
                        "total_units": value.get(
                            "total_units", value.get("unit_count", len(value["units"]))
                        ),
                        "returned_units": len(value["units"]),
                        "total_records": value.get(
                            "total_records",
                            value.get("record_count", len(value["records"])),
                        ),
                        "returned_records": len(value["records"]),
                        "presentation": "inspect_state is represented by current working_sources and saved_records; full snapshot remains saved",
                    }
                    for key, item in value.items():
                        if (
                            key.startswith("total_")
                            or key.startswith("next_")
                            or key
                            in {
                                "offset",
                                "limit",
                                "truncated",
                                "source",
                            }
                        ) and key not in reference:
                            reference[key] = compact_feedback(item)
                    return reference
                return {
                    k: compact_feedback(v)
                    for k, v in value.items()
                    if k
                    not in {
                        "saved_records",
                        "source_catalog",
                        "initial_complete_sources",
                    }
                }
            if isinstance(value, list):
                return [compact_feedback(v) for v in value]
            return value

        feedback = []
        recent_history_tool_ids = self._recent_history_tool_ids()
        for message in self.state["messages"][-3:]:
            content = message.get("content") or ""
            observed_user_result = message.get("role") == "user" and content.startswith(
                "Observed tool result:\n"
            )
            if message.get("role") != "tool" and not observed_user_result:
                continue
            if message.get("tool_call_id") in recent_history_tool_ids:
                continue
            if content.startswith("Observed tool result:\n"):
                content = content[len("Observed tool result:\n") :]
            try:
                value = compact_feedback(json.loads(content))
            except (TypeError, ValueError):
                value = content
            feedback.append(value)
        pending_records = self.pending_record_ids()
        pending_relations = self.pending_relation_ids()
        remaining_sources = self.pending_source_scopes()
        pending_sources = self.pending_source_requests()
        pending_record_page, pending_record_page_info = self._context_page(
            [rid for rid in pending_records if rid not in bulk_records]
        )
        pending_relation_page, pending_relation_page_info = self._context_page(pending_relations)
        remaining_page, remaining_page_info = self._context_page(remaining_sources)
        table_run_page, table_run_page_info = self._context_page(list(table_runs))
        table_inventory_values = [
            {
                "inventory_id": key,
                "unit_id": value["unit_id"],
                "summary": value["structure"]["summary"],
                "evidence_id": value["evidence_id"],
            }
            for key, value in self.state["table_inventories"].items()
        ]
        table_inventory_page, table_inventory_page_info = self._context_page(table_inventory_values)
        manual_review_page, manual_review_page_info = self._context_page(
            public(self.state["manual_review"])
        )
        relation_values = list(self.state["relations"].values())
        relation_page, relation_page_info = self._context_page(relation_values)
        active_image_page, active_image_page_info = self._context_page(
            self.state["active_image_ids"], limit=_ACTIVE_SOURCE_PAGE_SIZE
        )

        memory_context_ids = set(active_context_roots)
        if not memory_context_ids:
            for rid in pending_records_for_context:
                memory_context_ids.update(
                    self.source_roots(self.state["records"][rid]["source"]["evidence_ids"])
                )
            if not memory_context_ids:
                memory_context_ids.update(list(self.catalog)[:_MEMORY_PAGE_SIZE])
        compact_memory = self._context_memory(memory_context_ids)
        context = {
            "reading_documents": self._reading_document_context(memory_context_ids),
            "reading_batch_handoff": self._reading_batch_handoff_context(),
            "completion": {
                "ready_to_submit": not (pending_records or pending_relations),
                "pending_record_ids": pending_record_page,
                "pending_record_count": len(pending_records),
                "pending_table_run_ids": [
                    run_id
                    for run_id, run in self.state["table_block_runs"].items()
                    if set(run.get("result", {}).get("record_ids", [])) & set(pending_records)
                ][:_CONTEXT_PAGE_SIZE],
                "pending_relation_ids": pending_relation_page,
                "instruction": (
                    "Read the material needed for the requested result, save supported observations, then report "
                    "completion_status from your own judgement. The source catalog and assessment states are "
                    "not a checklist. A genuine source limitation or scientific item for human review can be "
                    "reported while complete; choose incomplete only when a specific task requirement remains "
                    "unfinished. Real host tool failures are shown separately in execution_status."
                ),
            },
            "goal": self.goal,
            "source_catalog": catalog,
            "source_catalog_page": catalog_page,
            "active_source_units": sorted(active_context_roots),
            "active_source_page": {
                "inline_ids": sorted(active_context_roots),
                "total": len(active),
                "limit": _ACTIVE_SOURCE_PAGE_SIZE,
                "next_offset": _ACTIVE_SOURCE_PAGE_SIZE
                if len(active) > _ACTIVE_SOURCE_PAGE_SIZE
                else None,
                "instruction": (
                    (
                        "Already-read native text from active assets is inline in working_sources "
                        "with its evidence IDs. Other catalog entries are not a reading checklist; "
                        "read a specific unobserved range only when the task needs it."
                    )
                    if getattr(self, "reading_batch_mode", "direct") == "direct"
                    else (
                        "Only the first active-source page is inline. Use the source "
                        "directory/read_memory pages and focus_sources with explicit IDs "
                        "to select another active source page."
                    )
                ),
            },
            "working_sources": source_views,
            "working_sources_page": working_sources_page,
            "saved_records": records,
            "saved_records_page": record_page,
            "current_reviews": [],
            "table_runs": table_run_page,
            "table_runs_page": table_run_page_info,
            "table_inventories": table_inventory_page,
            "table_inventories_page": table_inventory_page_info,
            "notebook": {
                "plan": self.state["notebook"].get("plan", []),
                "notes": self.state["notebook"].get("notes", ""),
            },
            "reading_memory": compact_memory["units"],
            "reading_memory_shared_assessments": compact_memory["shared_assessments"],
            "reading_memory_page": {
                "source_ids": sorted(memory_context_ids),
                "total_inline": len(compact_memory["units"]),
                "instruction": compact_memory["presentation"],
            },
            "directory_navigation": self._directory_navigation_context(),
            "reading_guides": {
                "active": self.state.get("active_reading_guide", "overview"),
                "loaded": list(
                    dict.fromkeys(x["kind"] for x in self.state.get("reading_guide_history", []))
                ),
                "catalog": {
                    kind: {"file": item["file"], "description": item["description"]}
                    for kind, item in guide_catalog.items()
                },
            },
            "active_image_ids": active_image_page,
            "active_image_page": active_image_page_info,
            "transcriptions": transcription_views,
            "transcriptions_page": transcription_page,
            "literal_reviews": [],
            "available_models": {
                name: {
                    "model": getattr(role.client, "model", name)
                    if hasattr(role, "client")
                    else name,
                    "image_input": role.image_input,
                }
                for name, role in self.backend.roles.items()
                if name != "second_reader"
            },
            "manual_review": manual_review_page,
            "manual_review_page_info": manual_review_page_info,
            "declared_relations": relation_page,
            "declared_relations_page": relation_page_info,
            "tcr_domain_map": self._get_tcr_domain_map(),
            "domain_status": __import__(
                "pipeline.curator_parsing.tcr_harness", fromlist=["evaluate_domain_records"]
            ).evaluate_domain_records(self.state, self.state["observed"]),
            "latest_tool_feedback": feedback,
            "recent_tool_actions": self._recent_tool_actions_context(),
            "recent_covered_read_warnings": self._covered_read_warning_context(),
            "recent_search_lookups": self._search_lookup_context(),
            "current_browser": current_browser,
            "remaining_source_units": remaining_page,
            "remaining_source_page": remaining_page_info,
            "source_coverage_hints": self.source_coverage_hints(remaining_page),
            "pending_source_requests": pending_sources,
            "pending_record_page": pending_record_page_info,
            "pending_relation_page": pending_relation_page_info,
            "completion_page_policy": (
                "Saved records are already retained for delivery. Do not enumerate IDs or inspect every page "
                "to complete the task. Findings are a concise summary; reference only a few specific records "
                "when useful, and leave reference arrays empty when they are not needed."
            ),
            "context_policy": (
                (
                    "This is current saved state, not a replay of every prior prompt. "
                    "Use saved text and evidence already inline to record supported results. "
                    "Already-read native text from active assets is directly reusable. Read only "
                    "a specific task-relevant range whose text is not already present; the source "
                    "catalog is not a page-by-page checklist. "
                    "Search lookup facts are reusable only when the query/scope entry is current; "
                    "a zero native-text match is not evidence that images or tables contain no "
                    "content. Reading documents are notes, not evidence; consult their cited "
                    "originals only when needed. Physical LLM requests are distinct from local "
                    "tool calls; shared visual-ledger calls also consume the physical request "
                    "budget. No scientific string is silently truncated."
                )
                if getattr(self, "reading_batch_mode", "direct") == "direct"
                else (
                    "This is current saved state, not a replay of every prior prompt. "
                    "The source catalog, memory, assessments, records and passive receipts "
                    "are bounded pages. Complete originals remain on disk: use read_memory "
                    "for receipt pages, focus_sources with explicit IDs, read_text with "
                    "offset/max_chars, read_rows for exact table ranges, inspect_state "
                    "with record_ids for complete records, and read_history for older "
                    "tool receipts. Search lookup facts are reusable only when the "
                    "query/scope entry is current; a zero native-text match is not "
                    "evidence that images or tables contain no content. Reading documents "
                    "are concise working notes, not evidence; consult their cited originals. "
                    "Physical LLM requests are distinct from local tool calls; shared visual-ledger "
                    "calls also consume the physical request budget. No scientific "
                    "string is silently truncated."
                )
            ),
        }
        context = reference_repeated_evidence(context)
        # Direct mode puts the current source text in working_sources while the
        # conversation history still contains the original read_text tool reply.
        # Replaying both copies spends the fixed request budget twice and pushes
        # older, unique source reads out of the rolling history window. Keep an
        # exact-text index for the current inline source views so prepare() can
        # compact only byte-for-byte identical historical copies.
        inline_source_text_by_id = {
            str(item.get("unit_id")): item.get("text")
            for item in context.get("working_sources", [])
            if isinstance(item, dict)
            and isinstance(item.get("unit_id"), str)
            and isinstance(item.get("text"), str)
        }
        inline_source_texts_by_source = {}
        inline_evidence_ids_by_source = {}
        for item in context.get("working_sources", []):
            if not isinstance(item, dict) or not isinstance(item.get("text"), str):
                continue
            source_id = item.get("parent_unit_id")
            evidence_id = item.get("unit_id")
            if source_id:
                inline_source_texts_by_source.setdefault(source_id, []).append(item["text"])
                if evidence_id:
                    inline_evidence_ids_by_source.setdefault(source_id, []).append(evidence_id)
        messages = [
            {
                "role": "user",
                "content": json.dumps(
                    self.wire_ids(public(context)), ensure_ascii=False, default=str
                ),
            }
        ]
        # Saved-state reconstruction alone erases the conversational action/result
        # contract. Keep complete assistant/tool batches while they fit the actual
        # request budget. A real user/control instruction may sit in older history,
        # so retain the latest one separately.
        latest_control = None
        for index in range(len(self.state["messages"]) - 1, -1, -1):
            message = self.state["messages"][index]
            if message.get("role") != "user":
                continue
            content = message.get("content") or ""
            if not isinstance(content, str) or not content.strip():
                continue
            if content.startswith("Observed tool result:\n"):
                continue
            try:
                json.loads(content)
            except (TypeError, ValueError):
                latest_control = (index, message)
                break
        starts = [
            i
            for i, message in enumerate(self.state["messages"])
            if message.get("role") == "assistant"
        ]
        latest_assistant_index = max(starts, default=-1)
        latest_control_is_stale = bool(
            latest_control is not None and latest_control[0] < latest_assistant_index
        )
        if latest_control_is_stale:
            context["prior_user_control"] = {
                "text": latest_control[1].get("content") or "",
                "instruction": (
                    "This saved user control is followed by assistant/tool history. "
                    "Treat it as prior run context, not a new conversation turn."
                ),
            }
            messages[0]["content"] = json.dumps(
                self.wire_ids(public(context)), ensure_ascii=False, default=str
            )
        prepared_control = None
        if starts:
            read_history_tool_ids = {
                call.get("id")
                for message in self.state["messages"]
                if message.get("role") == "assistant"
                for call in message.get("tool_calls", [])
                if call.get("function", {}).get("name") == "read_history"
            }
            # Diagnostic mode keeps its historical two-batch window. Direct
            # mode starts at the first saved assistant turn and trims only whole
            # oldest batches after accounting for the current request overhead.
            history_start = starts[0] if direct_mode else starts[max(0, len(starts) - 2)]
            history = self.state["messages"][history_start:]
            history_indices = {
                id(message): index for index, message in enumerate(self.state["messages"])
            }
            tool_names_by_call_id = {
                call.get("id"): call.get("function", {}).get("name")
                for message in self.state["messages"]
                if message.get("role") == "assistant"
                for call in message.get("tool_calls", [])
                if call.get("id")
            }

            def prepare(original, message_index=None):
                message = dict(original)
                # DeepSeek thinking-mode tool calls require the full returned
                # reasoning_content on replay. Retain it for the bounded recent
                # assistant/tool pairs; older reasoning stays in saved history.
                if direct_mode and message.get("role") == "assistant" and message.get("tool_calls"):
                    # Paired calls/results carry executable history. Drop only the assistant
                    # narration from this wire projection so earlier source receipts can fit;
                    # the saved session and all protocol fields remain intact.
                    message["content"] = ""
                if message.get("tool_calls"):
                    calls = []
                    for call in message["tool_calls"]:
                        function = dict(call["function"])
                        function["arguments"] = json.dumps(
                            self.wire_ids(json.loads(function["arguments"])),
                            ensure_ascii=False,
                        )
                        calls.append({**call, "function": function})
                    message["tool_calls"] = calls
                content = message.get("content") or ""
                prefix = "Observed tool result:\n"
                raw = content[len(prefix) :] if content.startswith(prefix) else content
                try:
                    value = json.loads(raw)
                    if direct_mode and message.get("role") == "tool":
                        tool_name = tool_names_by_call_id.get(message.get("tool_call_id"))
                        if tool_name == "read_text":
                            value = self._compact_direct_read_text_feedback(
                                value, inline_source_text_by_id
                            )
                        elif tool_name == "search_source_text":
                            value = self._compact_direct_search_text_feedback(
                                value,
                                inline_source_text_by_id,
                                inline_source_texts_by_source,
                                inline_evidence_ids_by_source,
                            )
                    if message["role"] != "assistant":
                        value = compact_feedback(value)
                    serialized = json.dumps(
                        self.wire_ids(public(value)),
                        ensure_ascii=False,
                        default=str,
                    )
                    read_text_projection = (
                        value.get("read_text_projection") if isinstance(value, dict) else None
                    )
                    read_text_value = None
                    if read_text_projection == "selected_text_v1" and isinstance(
                        value.get("unit"), dict
                    ):
                        read_text_value = value["unit"].get("text")
                    elif read_text_projection == "already_covered_v1":
                        read_text_value = value.get("selected_text")
                    read_text_inline = (
                        isinstance(read_text_value, str)
                        and len(read_text_value) <= _READ_TEXT_PAGE_CHARS
                        and len(serialized) <= _INLINE_STRUCTURED_PAGE_CHARS
                    )
                    transcription_inline = (
                        isinstance(value, dict)
                        and value.get("transcription_projection") == "items_v1"
                        and isinstance(value.get("items"), list)
                        and len(serialized) <= _INLINE_SOURCE_TEXT_BUDGET
                    )
                    structured_page_inline = (
                        isinstance(value, dict)
                        and len(serialized) <= _INLINE_STRUCTURED_PAGE_CHARS
                        and (
                            value.get("history_page_projection") == "exact_char_range_v1"
                            or value.get("page_projection") == "inspect_state_directory_v1"
                            or value.get("strict_requirements_projection") == "record_contract_v1"
                            or value.get("selected_records_projection") == "compact_v1"
                            or isinstance(value.get("reading_document_page"), dict)
                            and value["reading_document_page"].get(
                                "reading_document_page_projection"
                            )
                            == "exact_saved_note_fields_v1"
                        )
                    )
                    if (
                        not direct_mode
                        and message.get("role") == "tool"
                        and len(serialized) > _HISTORY_INLINE_CHARS
                        and not read_text_inline
                        and not transcription_inline
                        and not structured_page_inline
                        and not (
                            message.get("tool_call_id") in read_history_tool_ids
                            and isinstance(value, dict)
                            and "messages" in value
                            and "total_messages" in value
                        )
                    ):
                        reference = {
                            "status": "saved_tool_result_reference",
                            "tool_call_id": message.get("tool_call_id"),
                            "message_index": message_index,
                            "content_characters": len(raw),
                            "instruction": (
                                "The complete paired tool result remains in "
                                "saved history. Use read_history(start="
                                f"{message_index}, limit=1, content_offset=0, "
                                "max_chars=...) to retrieve exact content."
                            ),
                        }
                        if isinstance(value, dict) and isinstance(
                            value.get("selected_records"), list
                        ):
                            # An explicit record lookup must reveal current values even
                            # when its full provenance exceeds the history display limit.
                            # Otherwise the planner is sent back to a large raw reply and
                            # can spend its budget paging repeated article metadata.
                            previews = []
                            for record in value["selected_records"]:
                                preview = {
                                    key: record[key]
                                    for key in (
                                        "observation_id",
                                        "article_id",
                                        "fields",
                                        "normalized_fields",
                                        "literal_fields",
                                        "verification_status",
                                    )
                                    if key in record
                                }
                                mappings = record.get("field_mapping") or {}
                                preview["field_mapping"] = {
                                    field: {
                                        key: details[key]
                                        for key in ("canonical", "evidence_ids")
                                        if key in details
                                    }
                                    for field, details in mappings.items()
                                    if isinstance(details, dict)
                                }
                                preview["semantic_evidence"] = [
                                    {
                                        key: item[key]
                                        for key in (
                                            "evidence_role",
                                            "evidence_nature",
                                            "association_status",
                                            "label",
                                            "evidence_kind",
                                            "label_attribution",
                                            "record_kind",
                                            "source_unit_ids",
                                        )
                                        if key in item
                                    }
                                    for item in record.get("semantic_evidence", [])
                                    if isinstance(item, dict)
                                ]
                                source = record.get("source") or {}
                                preview["evidence_ids"] = source.get("evidence_ids", [])
                                previews.append(preview)
                            reference["selected_records"] = previews
                            reference["instruction"] = (
                                "These are the exact current saved values and field evidence IDs. "
                                "Update the existing observation_id using record_facts; only supplied "
                                "fields change. Focus/read the referenced evidence IDs when source "
                                "details are needed. Full contracts and provenance remain in the "
                                "saved result at this message_index."
                            )
                        if isinstance(value, dict) and isinstance(value.get("sources"), dict):
                            reference["source_memory_preview"] = {
                                uid: {
                                    key: entry[key]
                                    for key in (
                                        "status",
                                        "record_ids",
                                        "read_char_spans",
                                        "remaining_char_spans",
                                        "read_rows",
                                        "remaining_rows",
                                        "text_length",
                                        "total_rows",
                                    )
                                    if key in entry
                                }
                                for uid, entry in value["sources"].items()
                                if isinstance(entry, dict)
                            }
                            if value.get("saved_visual_readings"):
                                reference["saved_visual_readings"] = value["saved_visual_readings"]
                            reference["instruction"] = (
                                "Saved source coverage and record IDs are shown. Reuse saved "
                                "visual readings when present; source receipts remain in the "
                                "saved result. Focus source/evidence IDs for the exact material "
                                "rather than paging repeated article metadata."
                            )
                        if (
                            isinstance(value, dict)
                            and value.get("transcription_projection") == "items_v1"
                        ):
                            # A very large item page still exposes the stable
                            # transcription and item IDs; read_transcription
                            # can then return selected labels without paging the
                            # raw repeated source metadata.
                            reference["transcription_projection"] = "items_v1"
                            reference["transcription_id"] = value.get("transcription_id")
                            reference["source_unit_id"] = value.get("source_unit_id")
                            reference["item_count"] = value.get("item_count")
                            reference["available_item_labels"] = [
                                item.get("label")
                                for item in value.get("items", [])
                                if isinstance(item, dict) and item.get("label")
                            ]
                            reference["source_region"] = value.get("source_region")
                            reference["instruction"] = (
                                "Use read_transcription with this transcription_id "
                                "and explicit item_labels for exact literal items; "
                                "the full receipt remains saved and source_region is "
                                "the shared locator for these items."
                            )
                        if isinstance(value, dict) and "visual_reading" in value:
                            # Keep the paid reader's scientific observations directly
                            # usable; the large image/locator envelope stays on disk.
                            reference["visual_reading"] = value["visual_reading"]
                            unit = value.get("unit") or {}
                            reference["unit_id"] = unit.get("unit_id")
                            reference["parent_unit_id"] = unit.get("parent_unit_id")
                            reference["instruction"] = (
                                "The saved visual observations are shown below. Record "
                                "source-supported facts using this unit_id, or focus it "
                                "for exact saved image/text evidence. The complete render "
                                "envelope remains in saved history; do not reread the image "
                                "only to recover these observations."
                            )
                        if isinstance(value, dict) and value.get("read_text_projection") in {
                            "selected_text_v1",
                            "already_covered_v1",
                        }:
                            # If a requested range is larger than the bounded
                            # inline source budget, retain its exact address so
                            # a narrower read_text request can recover content
                            # without paging through the raw article envelope.
                            unit = value.get("unit") or {}
                            reference["read_text_projection"] = value.get("read_text_projection")
                            reference["unit_id"] = (
                                unit.get("unit_id")
                                or value.get("unit_id")
                                or value.get("source_unit_id")
                            )
                            reference["parent_unit_id"] = unit.get("parent_unit_id")
                            reference["source_unit_id"] = value.get("source_unit_id")
                            reference["selected_char_span"] = value.get("selected_char_span")
                            reference["text_characters"] = value.get(
                                "text_characters",
                                len(value.get("selected_text") or ""),
                            )
                            reference["source_characters"] = value.get("source_characters")
                            reference["coverage_complete"] = value.get("coverage_complete")
                            reference["evidence_ids"] = value.get("evidence_ids", [])
                            reference["next_offset"] = value.get("next_offset")
                            reference["unit_locator"] = unit.get("locator")
                            reference["instruction"] = (
                                "The exact selected range remains saved with its evidence IDs. "
                                "To see source text inline, call read_text for this unit_id "
                                "using the saved selected_char_span offset and a max_chars "
                                "no larger than the returned page limit. Continue at next_offset "
                                "when present; do not infer unseen text."
                            )
                        if isinstance(value, dict):
                            scalar_keys = {
                                "offset",
                                "limit",
                                "total",
                                "total_sources",
                                "total_records",
                                "total_units",
                                "total_messages",
                                "next_offset",
                                "next_start",
                                "next_content_offset",
                                "next_record_offset",
                                "next_unit_offset",
                                "next_relation_offset",
                                "truncated",
                                "content_truncated",
                                "finished",
                                "complete",
                                "status",
                                "count",
                                "copied_rows",
                                "source_characters",
                                "row_count",
                                "column_count",
                                "run_id",
                                "unit_id",
                                "tool",
                                "error_type",
                            }
                            for key, item in value.items():
                                if not isinstance(item, (str, int, float, bool, type(None))):
                                    continue
                                if (
                                    key in scalar_keys
                                    or key.startswith(("next_", "total_"))
                                    or key.endswith(
                                        (
                                            "_offset",
                                            "_count",
                                            "_rows",
                                            "_sources",
                                            "_units",
                                            "_records",
                                            "_characters",
                                        )
                                    )
                                ):
                                    # Keep the transport status stable while
                                    # retaining the receipt's own status value.
                                    reference["original_status" if key == "status" else key] = item
                        serialized = json.dumps(self.wire_ids(reference), ensure_ascii=False)
                    message["content"] = serialized
                except (TypeError, ValueError):
                    if (
                        not direct_mode
                        and message.get("role") == "tool"
                        and len(raw) > _HISTORY_INLINE_CHARS
                    ):
                        message["content"] = json.dumps(
                            {
                                "status": "saved_tool_result_reference",
                                "tool_call_id": message.get("tool_call_id"),
                                "message_index": message_index,
                                "content_characters": len(raw),
                                "instruction": (
                                    "Use read_history with this message index "
                                    "and explicit content range for the exact "
                                    "saved tool result."
                                ),
                            },
                            ensure_ascii=False,
                        )
                return message

            if direct_mode:
                # Select already-read text by the actual request budget. Keep the
                # newest complete action/result pair in the request alongside it;
                # remaining old batches are added only while the same budget allows.
                source_text_candidates = []
                base_context = _deepcopy(context)
                for index, item in enumerate(base_context.get("working_sources", [])):
                    text = item.pop("text", None)
                    if not isinstance(text, str):
                        continue
                    source_text_candidates.append((index, text))
                    item["text_presentation"] = {
                        "status": "saved_observation",
                        "unit_id": item.get("unit_id"),
                        "available_range": item.get("locator", {}).get("char_span")
                        or [0, len(text)],
                        "text_characters": len(text),
                        "instruction": (
                            "The exact source text is saved under this evidence ID. It is omitted "
                            "from this request only if the current context budget cannot hold it; "
                            "use it only when a specific task-relevant fact is missing."
                        ),
                    }

                latest_batch_chars = 0
                recent_history_chars = 0
                recent_batches_seen = 0
                latest_batch_originals = None
                state_messages = self.state.get("messages", [])
                for index in range(len(state_messages) - 1, -1, -1):
                    original = state_messages[index]
                    calls = original.get("tool_calls") or []
                    call_ids = [call.get("id") for call in calls if call.get("id")]
                    if original.get("role") != "assistant" or not call_ids:
                        continue
                    found = {}
                    for result_index in range(index + 1, len(state_messages)):
                        candidate = state_messages[result_index]
                        call_id = candidate.get("tool_call_id")
                        if candidate.get("role") == "tool" and call_id in call_ids:
                            found[call_id] = (result_index, candidate)
                    if set(found) != set(call_ids):
                        continue
                    prepared_batch = [prepare(original, index)] + [
                        prepare(found[call_id][1], found[call_id][0]) for call_id in call_ids
                    ]
                    batch_chars = sum(
                        len(json.dumps(item, ensure_ascii=False, default=str)) + 1
                        for item in prepared_batch
                    )
                    if latest_batch_originals is None:
                        latest_batch_chars = batch_chars
                        latest_batch_originals = [(original, index)] + [
                            (found[call_id][1], found[call_id][0]) for call_id in call_ids
                        ]
                    if recent_batches_seen < 12 and recent_history_chars + batch_chars <= 28000:
                        recent_history_chars += batch_chars
                        recent_batches_seen += 1
                    elif latest_batch_originals is not None:
                        break

                current_system = system if isinstance(system, str) else self.reading_system()
                current_tools = self.definitions if tools is None else tools
                request_budget_chars = max(0, int(self.request.budget.initial_context_chars))
                fixed_request_chars = (
                    len(current_system)
                    + len(json.dumps(current_tools, ensure_ascii=False, default=str))
                    + max(0, int(additional_context_chars or 0))
                )
                source_return_reserve_chars = (
                    min(
                        _DIRECT_SOURCE_RETURN_RESERVE_CHARS,
                        max(0, request_budget_chars - fixed_request_chars),
                    )
                    if self.file_backed_pdf_asset_ids
                    else 0
                )
                direct_context_budget_chars = request_budget_chars - source_return_reserve_chars
                latest_control_chars = (
                    len(json.dumps(prepare(latest_control[1]), ensure_ascii=False, default=str)) + 1
                    if latest_control is not None and not latest_control_is_stale
                    else 0
                )
                non_context_chars = (
                    len(current_system)
                    + len(json.dumps(current_tools, ensure_ascii=False, default=str))
                    + max(0, int(additional_context_chars or 0))
                    + latest_control_chars
                    + latest_batch_chars
                )

                def serialized_context_size(value):
                    content = json.dumps(
                        self.wire_ids(public(value)), ensure_ascii=False, default=str
                    )
                    message = {"role": "user", "content": content}
                    return len(json.dumps(message, ensure_ascii=False, default=str)) + 1

                def compact_inline_record_context(value):
                    page = value.get("saved_records_page")
                    records = value.get("saved_records")
                    if (
                        not isinstance(page, dict)
                        or page.get("projection") != "science_inline_v1"
                        or not isinstance(records, list)
                        or not records
                    ):
                        return False
                    record_ids = page.get("record_ids") or [
                        item.get("observation_id") for item in records if isinstance(item, dict)
                    ]
                    record_ids = [rid for rid in record_ids if rid in self.state["records"]]
                    if not record_ids:
                        return False
                    total = int(page.get("total", len(record_ids)))
                    sample_limit = min(_INSPECT_STATE_PAGE_SIZE, len(record_ids))
                    source_ranges = page.get("source_ranges")
                    if not source_ranges:
                        source_ranges = [
                            {
                                key: item.get(key)
                                for key in (
                                    "run_id",
                                    "unit_id",
                                    "start_row",
                                    "end_row",
                                    "copied_rows",
                                )
                            }
                            for item in value.get("table_runs", [])
                            if isinstance(item, dict)
                            and (
                                item.get("start_row") is not None or item.get("end_row") is not None
                            )
                        ]

                    def directory_view(rid):
                        record = self.state["records"][rid]
                        source = (
                            record.get("source") if isinstance(record.get("source"), dict) else {}
                        )
                        evidence_ids = source.get("evidence_ids")
                        evidence_ids = list(evidence_ids) if isinstance(evidence_ids, list) else []
                        fields = (
                            record.get("fields") if isinstance(record.get("fields"), dict) else {}
                        )
                        return {
                            "observation_id": rid,
                            "source_unit_ids": sorted(self.source_roots(evidence_ids)),
                            "source_evidence_ids": evidence_ids,
                            "field_names": sorted(fields),
                            "identity_fields": self._record_identity_summary(record),
                            "verification_status": record.get("verification_status"),
                            "presentation": (
                                "saved_record_reference; inspect_state(record_ids=[this ID]) returns "
                                "exact scientific fields and evidence provenance"
                            ),
                        }

                    while True:
                        sample_ids = record_ids[:sample_limit]
                        candidate = _deepcopy(value)
                        candidate["saved_records"] = [directory_view(rid) for rid in sample_ids]
                        candidate_page = {
                            "offset": 0,
                            "limit": len(sample_ids),
                            "total": total,
                            "next_offset": len(sample_ids) if len(sample_ids) < total else None,
                            "record_ids": sample_ids,
                            "projection": "record_directory_v1",
                            "source_ranges": source_ranges,
                            "instruction": (
                                "This is a finite sample of saved record IDs, identity summaries, field names, "
                                "and source evidence links. The full saved records are unchanged. Use an exact "
                                "record_ids lookup or offset/limit only when a particular record is needed; "
                                "there is no need to walk all record pages by default."
                            ),
                        }
                        candidate["saved_records_page"] = candidate_page
                        if (
                            non_context_chars
                            + latest_batch_chars
                            + serialized_context_size(candidate)
                            <= direct_context_budget_chars
                            or sample_limit <= 1
                        ):
                            value.clear()
                            value.update(candidate)
                            return True
                        sample_limit = max(1, sample_limit // 2)

                selected_context = base_context
                used_context_chars = serialized_context_size(selected_context)
                if (
                    non_context_chars + used_context_chars + latest_batch_chars
                    > direct_context_budget_chars
                ):
                    selected_context = _deepcopy(base_context)
                    compact_inline_record_context(selected_context)
                    used_context_chars = serialized_context_size(selected_context)
                raw_remaining_source_chars = max(
                    0,
                    direct_context_budget_chars - non_context_chars - used_context_chars,
                )
                extra_history_reserve = max(
                    0,
                    min(
                        max(0, recent_history_chars - latest_batch_chars),
                        max(0, raw_remaining_source_chars - 24000),
                    ),
                )
                remaining_source_chars = max(0, raw_remaining_source_chars - extra_history_reserve)
                for index, text in source_text_candidates:
                    candidate_context = _deepcopy(selected_context)
                    item = candidate_context["working_sources"][index]
                    item.pop("text_presentation", None)
                    item["text"] = text
                    candidate_size = serialized_context_size(candidate_context)
                    added_chars = candidate_size - used_context_chars
                    if added_chars <= remaining_source_chars:
                        selected_context = candidate_context
                        used_context_chars = candidate_size
                        remaining_source_chars -= added_chars

                context = selected_context
                page = context.get("working_sources_page")
                if isinstance(page, dict):
                    page["inline_text_count"] = sum(
                        1
                        for item in context.get("working_sources", [])
                        if isinstance(item.get("text"), str)
                    )
                    page["omitted_text_count"] = sum(
                        1
                        for item in context.get("working_sources", [])
                        if item.get("text_presentation")
                    )
                    page["inline_text_characters"] = sum(
                        len(item.get("text", ""))
                        for item in context.get("working_sources", [])
                        if isinstance(item.get("text"), str)
                    )

                def refresh_inline_source_text_index():
                    inline = {}
                    text_by_id = {}
                    source_texts = {}
                    source_evidence_ids = {}
                    for item in context.get("working_sources", []):
                        if not isinstance(item, dict) or not isinstance(item.get("unit_id"), str):
                            continue
                        if isinstance(item.get("text"), str):
                            text_by_id[item["unit_id"]] = item["text"]
                    for item in context.get("working_sources", []):
                        if not isinstance(item, dict) or not isinstance(item.get("unit_id"), str):
                            continue
                        text = item.get("text")
                        if not isinstance(text, str) and item.get("same_text_as") in text_by_id:
                            text = text_by_id[item["same_text_as"]]
                        if isinstance(text, str):
                            inline[item["unit_id"]] = text
                            source_id = item.get("parent_unit_id")
                            if source_id:
                                source_texts.setdefault(source_id, []).append(text)
                                source_evidence_ids.setdefault(source_id, []).append(
                                    item["unit_id"]
                                )
                    return inline, source_texts, source_evidence_ids

                (
                    inline_source_text_by_id,
                    inline_source_texts_by_source,
                    inline_evidence_ids_by_source,
                ) = refresh_inline_source_text_index()
                fixed_without_history = (
                    len(current_system)
                    + len(json.dumps(current_tools, ensure_ascii=False, default=str))
                    + max(0, int(additional_context_chars or 0))
                    + latest_control_chars
                )
                included_candidates = [
                    index
                    for index, _text in source_text_candidates
                    if isinstance(context["working_sources"][index].get("text"), str)
                ]
                while True:
                    latest_batch_actual_chars = 0
                    if latest_batch_originals is not None:
                        latest_batch_actual_chars = sum(
                            len(
                                json.dumps(
                                    prepare(original, index), ensure_ascii=False, default=str
                                )
                            )
                            + 1
                            for original, index in latest_batch_originals
                        )
                    if (
                        fixed_without_history
                        + serialized_context_size(context)
                        + latest_batch_actual_chars
                        <= direct_context_budget_chars
                    ):
                        break
                    if not included_candidates:
                        break
                    drop_index = included_candidates.pop()
                    omitted = base_context["working_sources"][drop_index]
                    current = context["working_sources"][drop_index]
                    current.pop("text", None)
                    if omitted.get("text_presentation"):
                        current["text_presentation"] = _deepcopy(omitted["text_presentation"])
                    (
                        inline_source_text_by_id,
                        inline_source_texts_by_source,
                        inline_evidence_ids_by_source,
                    ) = refresh_inline_source_text_index()
                page = context.get("working_sources_page")
                if isinstance(page, dict):
                    page["inline_text_count"] = sum(
                        1
                        for item in context.get("working_sources", [])
                        if isinstance(item.get("text"), str)
                    )
                    page["omitted_text_count"] = sum(
                        1
                        for item in context.get("working_sources", [])
                        if item.get("text_presentation")
                    )
                    page["inline_text_characters"] = sum(
                        len(item.get("text", ""))
                        for item in context.get("working_sources", [])
                        if isinstance(item.get("text"), str)
                    )
                messages[0]["content"] = json.dumps(
                    self.wire_ids(public(context)), ensure_ascii=False, default=str
                )

            # A resumed run can be interrupted between responses in a parallel
            # tool batch. The persisted history may then contain a policy/resume
            # message between assistant tool_calls and the remaining tool
            # messages. Reconstruct a valid API sequence in memory while leaving
            # the persisted scientific history untouched.
            repaired = []
            control_message = latest_control[1] if latest_control is not None else None
            remaining = list(history)
            while remaining:
                original = remaining.pop(0)
                if control_message is not None and original is control_message:
                    continue
                calls = original.get("tool_calls") or []
                if not calls:
                    if original.get("role") != "tool":
                        repaired.append(prepare(original, history_indices.get(id(original))))
                    continue

                repaired.append(prepare(original, history_indices.get(id(original))))
                call_ids = [call.get("id") for call in calls if call.get("id")]
                found = {}
                deferred = []
                while remaining and len(found) < len(call_ids):
                    candidate = remaining.pop(0)
                    call_id = candidate.get("tool_call_id")
                    if (
                        candidate.get("role") == "tool"
                        and call_id in call_ids
                        and call_id not in found
                    ):
                        found[call_id] = prepare(candidate, history_indices.get(id(candidate)))
                    else:
                        deferred.append(candidate)
                for call_id in call_ids:
                    repaired.append(
                        found.get(
                            call_id,
                            {
                                "role": "tool",
                                "tool_call_id": call_id,
                                "content": json.dumps(
                                    {
                                        "status": "interrupted",
                                        "reason": "No completed result was saved; inspect saved records before retrying.",
                                    },
                                    ensure_ascii=False,
                                ),
                            },
                        )
                    )
                remaining = deferred + remaining
            if direct_mode:
                prepared_control = (
                    prepare(latest_control[1])
                    if latest_control is not None and not latest_control_is_stale
                    else None
                )
                current_system = system if isinstance(system, str) else self.reading_system()
                current_tools = self.definitions if tools is None else tools
                budget_chars = direct_context_budget_chars
                fixed_chars = (
                    len(current_system)
                    + len(json.dumps(current_tools, ensure_ascii=False, default=str))
                    + max(0, int(additional_context_chars or 0))
                    + sum(
                        len(json.dumps(message, ensure_ascii=False, default=str)) + 1
                        for message in messages
                    )
                    + (
                        len(json.dumps(prepared_control, ensure_ascii=False, default=str)) + 1
                        if prepared_control is not None
                        else 0
                    )
                )
                history_chars = max(0, budget_chars - fixed_chars)
                batches = []
                current_batch = []
                for message in repaired:
                    if message.get("role") == "assistant" and current_batch:
                        batches.append(current_batch)
                        current_batch = []
                    current_batch.append(message)
                if current_batch:
                    batches.append(current_batch)
                retained_reversed = []
                retained_chars = 0
                for batch in reversed(batches):
                    batch_chars = sum(
                        len(json.dumps(message, ensure_ascii=False, default=str)) + 1
                        for message in batch
                    )
                    if retained_chars + batch_chars > history_chars:
                        break
                    retained_reversed.append(batch)
                    retained_chars += batch_chars
                repaired = [message for batch in reversed(retained_reversed) for message in batch]
            messages.extend(repaired)
        if latest_control is not None and not latest_control_is_stale:
            # Only an unresponded user control belongs after saved tool history.
            control_message = prepared_control
            if control_message is None:
                control_message = prepare(latest_control[1]) if starts else dict(latest_control[1])
            messages.append(control_message)
        return messages
