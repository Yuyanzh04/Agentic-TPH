"""Literal lookup over original native text, without creating read evidence."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping


_DEFAULT_RESULT_LIMIT = 2
_MAX_RESULT_LIMIT = 40
_MATCH_CHAR_BUDGET = 2_800


def _serialized_matches(matches) -> int:
    return len(json.dumps(matches, ensure_ascii=False, default=str))


def _span_is_covered(span, covered_spans) -> bool:
    start, end = span
    cursor = start
    for covered_start, covered_end in sorted(covered_spans):
        if covered_start > cursor:
            return False
        cursor = max(cursor, covered_end)
        if cursor >= end:
            return True
    return False


def search_source_text(catalog: Mapping, args: Mapping, *, coverage_provider=None) -> dict:
    """Locate a phrase in saved source text and return bounded read locations."""
    query = args.get("query")
    if not isinstance(query, str) or not query.strip():
        raise ValueError("search_source_text requires a non-empty literal query")
    query = query.strip()
    selected = args.get("unit_ids")
    if selected is not None:
        missing = [uid for uid in selected if uid not in catalog]
        if missing:
            raise ValueError("Unknown source unit IDs: " + ", ".join(missing))
        selected = set(selected)
    try:
        offset = int(args.get("offset", 0))
    except (TypeError, ValueError) as exc:
        raise ValueError("search_source_text offset must be a non-negative integer") from exc
    if offset < 0:
        raise ValueError("search_source_text offset must be a non-negative integer")
    limit = min(
        _MAX_RESULT_LIMIT,
        max(1, int(args.get("max_results", _DEFAULT_RESULT_LIMIT))),
    )
    context = min(240, max(0, int(args.get("context_chars", 160))))
    pattern = re.compile(re.escape(query), re.IGNORECASE)
    matches, total, total_occurrences, scanned = [], 0, 0, 0
    page_budget_exhausted = False
    for uid, unit in catalog.items():
        if selected is not None and uid not in selected:
            continue
        text = unit.get("text")
        if not isinstance(text, str) or not text:
            continue
        scanned += 1
        occurrences = list(pattern.finditer(text))
        if not occurrences:
            continue
        match = occurrences[0]
        total += 1  # one returnable candidate per matching source unit
        total_occurrences += len(occurrences)
        if total <= offset or len(matches) >= limit or page_budget_exhausted:
            continue
        start = max(0, match.start() - context)
        end = min(len(text), match.end() + context)
        locator = unit.get("locator") or {}
        match_locations = [{"start": item.start(), "end": item.end()} for item in occurrences[:20]]
        candidate = {
            "unit_id": uid,
            "match_start": match.start(),
            "match_end": match.end(),
            "matched_text": match.group(),
            "snippet": text[start:end],
            "match_locations": match_locations,
            "unit_match_count": len(occurrences),
            "unit_matches_truncated": len(occurrences) > 20,
            "snippet_start": start,
            "snippet_end": end,
            "source_location": {
                key: locator[key]
                for key in ("asset_id", "page", "sheet", "member_path", "block_index")
                if key in locator
            },
        }
        coverage = coverage_provider(uid) if callable(coverage_provider) else None
        if isinstance(coverage, dict):
            read_spans = coverage.get("read_char_spans") or []
            remaining_spans = coverage.get("remaining_char_spans") or []
            unread_occurrences = [
                item
                for item in occurrences
                if not _span_is_covered((item.start(), item.end()), read_spans)
            ]
            if coverage.get("coverage_complete"):
                coverage_status = "complete"
            elif read_spans:
                coverage_status = "partial"
            else:
                coverage_status = "unread"
            candidate["read_coverage"] = {
                "status": coverage_status,
                "text_length": coverage.get("text_length", len(text)),
                "read_char_spans": read_spans[:8],
                "read_spans_truncated": len(read_spans) > 8,
                "remaining_char_spans": remaining_spans[:8],
                "remaining_spans_truncated": len(remaining_spans) > 8,
                "evidence_ids": (coverage.get("evidence_ids") or [])[:8],
                "covered_match_count": len(occurrences) - len(unread_occurrences),
                "unread_match_count": len(unread_occurrences),
            }
            candidate["unread_match_locations"] = [
                {"start": item.start(), "end": item.end()} for item in unread_occurrences[:20]
            ]
            for unread_match in unread_occurrences:
                gap = next(
                    (
                        span
                        for span in remaining_spans
                        if span[0] <= unread_match.start() and unread_match.end() <= span[1]
                    ),
                    None,
                )
                if gap is None:
                    continue
                read_start = max(gap[0], unread_match.start() - context)
                read_end = min(gap[1], unread_match.end() + context, read_start + 4000)
                candidate["next_read"] = {
                    "unit_id": uid,
                    "offset": read_start,
                    "max_chars": max(1, read_end - read_start),
                }
                break
            if "next_read" not in candidate:
                candidate["read_coverage"]["next_read_status"] = (
                    "matching_ranges_already_covered"
                    if not unread_occurrences
                    else "no_complete_unread_match_range"
                )
        else:
            candidate["next_read"] = {
                "unit_id": uid,
                "offset": start,
                "max_chars": min(
                    4000,
                    min(
                        len(text),
                        occurrences[min(19, len(occurrences) - 1)].end() + context,
                    )
                    - start,
                ),
            }
        candidate_chars = _serialized_matches([*matches, candidate])
        # Preserve a complete first hit even if a pathological locator exceeds
        # the preview budget; subsequent hits can be retrieved by next_offset.
        if matches and candidate_chars > _MATCH_CHAR_BUDGET:
            page_budget_exhausted = True
            continue
        matches.append(candidate)
        if _serialized_matches(matches) >= _MATCH_CHAR_BUDGET:
            page_budget_exhausted = True
    next_offset = offset + len(matches)
    if next_offset >= total:
        next_offset = None
    return {
        "query": query,
        "matches": matches,
        "matched_units": total,
        "total_candidates": total,
        "total_matches": total,
        "total_match_occurrences": total_occurrences,
        "searched_text_units": scanned,
        "offset": offset,
        "limit": limit,
        "returned_matches": len(matches),
        "match_characters": _serialized_matches(matches),
        "match_char_budget": _MATCH_CHAR_BUDGET,
        "next_offset": next_offset,
        "truncated": next_offset is not None,
        "preview_only": True,
        "instruction": (
            "Search previews locate original text; they do not create observed evidence or "
            "complete a source assessment. Use read_text only when a match has next_read; "
            "the proposed range is limited to an unread occurrence. If matching ranges are "
            "already covered, reuse the cited saved evidence IDs or assess the source instead "
            "of rereading them. A missing next_read is not evidence that the source has no "
            "other relevant content. If next_offset is present, repeat the search with that "
            "offset to retrieve the next matching source units; max_results is only an upper "
            "bound and the serialized preview budget may make a page smaller. Narrow with "
            "unit_ids or a more specific phrase only when scientifically appropriate."
        ),
    }
