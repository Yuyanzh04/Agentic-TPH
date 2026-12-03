"""Compact, persistent source coverage derived from actual tool receipts."""

from __future__ import annotations

import json


def merge_ranges(ranges):
    """Merge inclusive physical row ranges; never infer absent rows."""
    merged = []
    for start, end in sorted(ranges):
        if end < start:
            continue
        if merged and start <= merged[-1][1] + 1:
            merged[-1][1] = max(end, merged[-1][1])
        else:
            merged.append([start, end])
    return merged


def remaining_ranges(total, ranges):
    if total is None:
        return None
    cursor, remaining = 1, []
    for start, end in merge_ranges(ranges):
        if cursor < start:
            remaining.append([cursor, min(start - 1, total)])
        cursor = max(cursor, end + 1)
    if cursor <= total:
        remaining.append([cursor, total])
    return remaining


def _locator_key(value):
    """Make JSON locators hashable while preserving mapping/numeric equality."""
    if isinstance(value, dict):
        return ("object", frozenset((key, _locator_key(item)) for key, item in value.items()))
    if isinstance(value, list):
        return ("array", tuple(_locator_key(item) for item in value))
    return ("scalar", value)


def refresh_memory(agent):
    """Rebuild summaries without copying source text, records, or script output."""
    memory = agent.state.setdefault("reading_memory", {})
    for uid, source in agent.catalog.items():
        entry = memory.setdefault(uid, {"reads": {}, "conclusions": []})
        entry.update(
            asset_id=source["asset_id"],
            kind=source.get("unit_type"),
            locator=source.get("locator", {}),
            text_length=len(source["text"]) if isinstance(source.get("text"), str) else None,
        )
        archive = agent.state.get("archive_attempts", {}).get(uid)
        if archive:
            entry["archive"] = {
                "status": archive["status"],
                "evidence_id": archive["unit"]["unit_id"],
                "child_unit_ids": archive["unit"].get("child_unit_ids", []),
                "errors": archive.get("errors", []),
                "skipped": archive.get("skipped", []),
            }
        assessment = agent.state["source_assessments"].get(uid)
        entry["status"] = assessment.get("status", "complete") if assessment else "unassessed"
        if assessment:
            entry["conclusion"] = assessment["reason"]
            entry["disposition"] = assessment["disposition"]
            for key in ("purpose", "related_source_units", "next_action"):
                if key in assessment:
                    entry[key] = assessment[key]
        entry["record_ids"] = []
        entry["extracted_locators"] = []
    locator_keys = {uid: set() for uid in agent.catalog}
    for rid, record in agent.state["records"].items():
        for uid in agent.source_roots(record["source"]["evidence_ids"]):
            if uid in memory:
                memory[uid]["record_ids"].append(rid)
                # Broad evidence references do not prove that every row was copied.
                for loc in record["source"].get("source_locators", []):
                    source_loc = agent.catalog[uid].get("locator", {})
                    same_source = all(
                        loc.get(key, source_loc.get(key)) == source_loc.get(key)
                        for key in ("asset_id", "member_path", "sheet", "page")
                    )
                    if same_source and any(
                        key in loc for key in ("row", "row_range", "cell", "char_span", "bbox")
                    ):
                        key = _locator_key(loc)
                        if key not in locator_keys[uid]:
                            locator_keys[uid].add(key)
                            memory[uid]["extracted_locators"].append(loc)
    for entry in memory.values():
        for receipt in entry["reads"].values():
            observed = agent.state["observed"].get(receipt.get("evidence_id"), {})
            if observed.get("visual_observation"):
                receipt["conclusion"] = observed["visual_observation"]
        reads = list(entry["reads"].values())
        totals = [r["total_rows"] for r in reads if r.get("total_rows") is not None]
        total = max(totals) if totals else None
        entry["total_rows"] = total
        for mode, field in (("preview", "previewed_rows"), ("read", "read_rows")):
            entry[field] = merge_ranges(
                [
                    r["row_range"]
                    for r in reads
                    if r.get("row_range") and (mode == "read" or r["mode"] == "preview")
                ]
            )
        entry["remaining_rows"] = remaining_ranges(total, entry["read_rows"])
        # Text locators use half-open character spans, unlike inclusive table rows.
        spans = [r["char_span"] for r in reads if r.get("char_span")]
        merged_spans = []
        for start, end in sorted(spans):
            if merged_spans and start <= merged_spans[-1][1]:
                merged_spans[-1][1] = max(merged_spans[-1][1], end)
            else:
                merged_spans.append([start, end])
        entry["read_char_spans"] = merged_spans
        cursor, remaining = 0, []
        length = entry.get("text_length")
        if length is not None:
            for start, end in entry["read_char_spans"]:
                if cursor < start:
                    remaining.append([cursor, start])
                cursor = max(cursor, end)
            if cursor < length:
                remaining.append([cursor, length])
        entry["remaining_char_spans"] = remaining if length is not None else None
        entry["extracted_rows"] = merge_ranges(
            [
                loc.get("row_range", [loc.get("row"), loc.get("row")])
                for loc in entry["extracted_locators"]
                if loc.get("row_range") or isinstance(loc.get("row"), int)
            ]
        )
        entry["unextracted_rows"] = remaining_ranges(total, entry["extracted_rows"])
        entry["extraction_scope_note"] = (
            "Only explicit record locators count as extracted; headers, irrelevant rows and blanks need not become records."
        )
    return memory


def remember_result(agent, name, args, result):
    """Attach an honest reading mode to feedback and retain addressed source scopes."""
    if not isinstance(result, dict):
        return result
    if name == "run_code":
        # Validate every declared range before mutating any persistent receipt.
        for scope_index, scope in enumerate(
            (result.get("source_provenance") or {}).get("sources", [])
        ):
            for locator_index, locator in enumerate(scope.get("locators", [])):
                for key, minimum in (("row_range", 1), ("char_span", 0)):
                    bounds = locator.get(key)
                    if bounds is not None and not (
                        isinstance(bounds, list)
                        and len(bounds) == 2
                        and all(type(value) is int for value in bounds)
                        and minimum <= bounds[0] <= bounds[1]
                    ):
                        raise ValueError(
                            f"source_provenance.sources[{scope_index}].locators[{locator_index}].{key} "
                            f"must be [start, end] integers with {minimum} <= start <= end; "
                            "revise the script's analysis_result and rerun. No reading ranges were registered."
                        )
    units = [result["unit"]] if isinstance(result.get("unit"), dict) else []
    units += [u for u in result.get("rows", []) if isinstance(u, dict) and u.get("unit_id")]
    if name == "read_image" and not units and args.get("unit_id") in agent.state["observed"]:
        units = [agent.state["observed"][args["unit_id"]]]
    receipts = []
    for unit in units:
        kind, loc = unit.get("unit_type"), unit.get("locator", {})
        if name not in {
            "read_text",
            "read_rows",
            "read_table",
            "render_region",
            "collect_image",
            "read_image",
        }:
            continue
        roots = agent.source_roots([unit["unit_id"]])
        for root in roots:
            source = agent.catalog[root]
            receipt = {
                "evidence_id": unit["unit_id"],
                "tool": name,
                "locator": loc,
                "mode": "selected_range",
            }
            if kind == "native_table":
                total = len(unit.get("rows", []))
                visible, chars = 0, 0
                for index, row in enumerate(unit.get("rows", [])):
                    size = len(json.dumps(row, ensure_ascii=False))
                    metadata = unit.get("raw_cells") or []
                    if index < len(metadata):
                        size += len(json.dumps(metadata[index], ensure_ascii=False))
                    if visible and chars + size > agent.request.budget.initial_context_chars:
                        break
                    visible += 1
                    chars += size
                receipt.update(
                    mode="full" if visible == total else "selected_range",
                    row_range=[1, visible],
                    total_rows=total,
                )
            elif kind in {"table_row", "native_table_row"}:
                total = (source.get("dimensions") or {}).get("rows")
                receipt.update(row_range=[loc["row"], loc["row"]], total_rows=total)
            elif kind == "native_text":
                span = loc.get("char_span", [])
                receipt["mode"] = (
                    "full" if span == [0, len(source.get("text") or "")] else "selected_range"
                )
                receipt["char_span"] = span
            elif kind == "image_region":
                receipt["mode"] = (
                    "full"
                    if agent._evidence_covers_source(root, [unit["unit_id"]])
                    else "selected_range"
                )
                receipt["conclusion"] = (
                    unit.get("visual_observation")
                    or "Pixels supplied; scientific conclusion not yet recorded."
                )
            if args.get("read_mode") == "preview":
                receipt["mode"] = "preview"
            entry = agent.state.setdefault("reading_memory", {}).setdefault(
                root, {"reads": {}, "conclusions": []}
            )
            # A later full read must not erase an earlier preview receipt.
            entry["reads"][unit["unit_id"] + ":" + receipt["mode"]] = receipt
            receipts.append(receipt)
    if name == "inspect_table" and result.get("preview_rows"):
        for uid in agent.source_roots([result["unit_id"]]):
            receipt = {
                "tool": name,
                "evidence_id": result["unit_id"],
                "mode": "preview",
                "row_range": [1, len(result["preview_rows"])],
                "total_rows": result["summary"]["row_count"],
                "locator": agent.catalog[uid].get("locator", {}),
            }
            agent.state.setdefault("reading_memory", {}).setdefault(
                uid, {"reads": {}, "conclusions": []}
            )["reads"][result["unit_id"] + ":preview"] = receipt
            receipts.append(receipt)
    if name == "run_code":
        # File access is remembered even for exploratory scripts, but is never
        # promoted to a known page/row coverage claim from stdout alone.
        accessed = {
            (item["asset_id"], item.get("member_path")) for item in result.get("accessed_files", [])
        }
        for uid in agent.source_roots(args.get("source_unit_ids") or []):
            source = agent.catalog[uid]
            loc = source.get("locator", {})
            if (source["asset_id"], loc.get("member_path")) not in accessed:
                continue
            entry = agent.state.setdefault("reading_memory", {}).setdefault(
                uid, {"reads": {}, "conclusions": []}
            )
            entry["reads"][str(result.get("result_filename")) + ":access"] = {
                "tool": "run_code",
                "mode": "preview",
                "locator": loc,
                "scope_status": "asset_access_only; displayed page/row range not established",
                "total_rows": (source.get("dimensions") or {}).get("rows"),
                "result_filename": result.get("result_filename"),
                "accessed_tables": [
                    item
                    for item in result.get("accessed_tables", [])
                    if item["asset_id"] == source["asset_id"]
                    and item.get("sheet") == loc.get("sheet")
                ],
            }
        declared_scopes = (result.get("source_provenance") or {}).get("sources", [])
        for scope in declared_scopes:
            for uid, source in agent.catalog.items():
                loc = source.get("locator", {})
                if source["asset_id"] != scope.get("asset_id"):
                    continue
                if any(
                    scope.get(key) != loc.get(key)
                    for key in ("member_path", "sheet", "page")
                    if key in scope
                ):
                    continue
                selected_locators = [
                    selected
                    for selected in scope.get("locators", [])
                    if all(
                        selected.get(key, scope.get(key, loc.get(key))) == loc.get(key)
                        for key in ("asset_id", "member_path", "sheet", "page")
                    )
                ]
                if not selected_locators:
                    continue
                entry = agent.state.setdefault("reading_memory", {}).setdefault(
                    uid, {"reads": {}, "conclusions": []}
                )
                output = {
                    "filename": result.get("result_filename"),
                    "mode": scope.get("mode"),
                    "locators": selected_locators,
                    "complete": scope.get("complete", False),
                    "total_rows": scope.get("total_rows"),
                }
                entry.setdefault("structured_outputs", {})[
                    result.get("result_filename", "unknown")
                ] = output
                for i, selected in enumerate(selected_locators):
                    entry["reads"][str(result.get("result_filename")) + ":" + str(i)] = {
                        "tool": "run_code",
                        "mode": scope.get("mode", "preview"),
                        "locator": {**loc, **selected},
                        "row_range": selected.get("row_range"),
                        "char_span": selected.get("char_span"),
                        "total_rows": scope.get("total_rows"),
                        "result_filename": result.get("result_filename"),
                    }
        result["reading_scope"] = {
            "mode": "preview"
            if not declared_scopes
            else (
                "full"
                if all(s.get("mode") == "full" for s in declared_scopes)
                else "selected_range"
            ),
            "sources": declared_scopes,
            "stdout_mode": "preview",
            "instruction": "Use the structured result artifact with original locators for extraction. Accessing a file or printing text does not prove complete extraction.",
        }
    if receipts:
        modes = {r["mode"] for r in receipts}
        reading_scope = {
            "mode": next(iter(modes)) if len(modes) == 1 else "selected_range",
            "receipts": receipts,
        }
        if getattr(agent, "reading_batch_mode", "direct") == "direct":
            reading_scope["scope_note"] = (
                "The mode describes the returned source range; full means that range was "
                "returned, not that every relevant scientific record was extracted."
            )
        else:
            reading_scope["scope_note"] = (
                "The returned range is reusable evidence. A separate source assessment "
                "is optional and only records a concrete scope disposition."
            )
        result["reading_scope"] = reading_scope
    if receipts and args.get("read_mode") == "full" and any(r["mode"] != "full" for r in receipts):
        result["reading_scope"]["requested_full_not_returned"] = True
    refresh_memory(agent)
    return result


def memory_summary(agent):
    """Keep model context compact; detailed page/bbox receipts remain addressable."""
    return [
        {
            "unit_id": uid,
            **{
                key: entry.get(key)
                for key in (
                    "status",
                    "conclusion",
                    "purpose",
                    "related_source_units",
                    "next_action",
                    "previewed_rows",
                    "read_rows",
                    "remaining_rows",
                    "extracted_rows",
                    "unextracted_rows",
                    "read_char_spans",
                    "remaining_char_spans",
                )
            },
            "read_views": len(entry["reads"]),
            "record_count": len(entry.get("record_ids", [])),
        }
        for uid, entry in refresh_memory(agent).items()
    ]
