"""Group adjacent markup blocks for reading without discarding source anchors."""

from __future__ import annotations

import re
from .fulltext import TextBlock


def _container(block):
    path = str((block.locator or {}).get("xpath", ""))
    # Keep tables separate from surrounding prose, with their physical rows in order.
    for tag in ("table", "section", "sec", "article", "body"):
        matches = list(re.finditer(r"/" + tag + r"\[\d+\]", path))
        if matches:
            return path[: matches[-1].end()]
    return path.rsplit("/", 1)[0]


def markup_reading_units(blocks, *, max_chars=12000):
    """Pack one structural region per unit; long regions remain explicit pages.

    This changes presentation only. Every original normalized block and locator
    occurs exactly once in source_blocks. The raw source interval is never
    inferred by adding normalized-text offsets.
    """
    groups = []
    group = []
    size = 0
    key = None
    for block in blocks:
        candidate = _container(block)
        if group and (candidate != key or size + 1 + len(block.text) > max_chars):
            groups.append(group)
            group, size = [], 0
        group.append(block)
        key = candidate
        size += len(block.text) + (1 if len(group) > 1 else 0)
    if group:
        groups.append(group)
    result = []
    for group in groups:
        if len(group) == 1:
            result.append(group[0])
            continue
        text = "\n".join(block.text for block in group)
        source_blocks = []
        offset = 0
        for block in group:
            source_blocks.append(
                {
                    "block_index": block.index,
                    "char_span": [offset, offset + len(block.text)],
                    "locator": dict(block.locator or {}),
                }
            )
            offset += len(block.text) + 1
        locator = dict(group[0].locator or {})
        locator.update(
            {
                "char_span": [0, len(text)],
                "reading_container_xpath": _container(group[0]),
                "block_indices": [block.index for block in group],
                "source_blocks": source_blocks,
            }
        )
        spans = [(block.locator or {}).get("source_char_span") for block in group]
        if all(isinstance(span, (list, tuple)) and len(span) == 2 for span in spans):
            locator["source_char_span"] = [spans[0][0], spans[-1][1]]
            locator["source_span"] = list(locator["source_char_span"])
        result.append(TextBlock("reading_region", group[0].index, text, locator))
    return result
