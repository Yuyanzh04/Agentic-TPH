"""Geometry-only alignment for independent literal transcription items."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any


def _coordinates(item: Any) -> tuple[float, float, float, float] | None:
    if not isinstance(item, Mapping):
        return None
    value = item.get("relative_bbox", item.get("bbox"))
    if isinstance(value, Mapping):
        value = value.get("coordinates", value.get("bbox"))
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)) or len(value) != 4:
        return None
    if any(isinstance(number, bool) or not isinstance(number, (int, float)) for number in value):
        return None
    values = tuple(float(number) for number in value)
    if not all(math.isfinite(number) and 0.0 <= number <= 1.0 for number in values):
        return None
    x0, y0, x1, y1 = values
    if x1 <= x0 or y1 <= y0:
        return None
    return values


def _has_bbox(item: Any) -> bool:
    return isinstance(item, Mapping) and ("relative_bbox" in item or "bbox" in item)


def _region_identity(item: Any) -> tuple[str, Any] | None:
    if not isinstance(item, Mapping):
        return None
    source = item.get("source_region")
    if isinstance(source, Mapping) and source:
        return ("source_region", repr(sorted(source.items(), key=lambda entry: str(entry[0]))))
    unit_id = item.get("source_unit_id") or item.get("unit_id")
    if unit_id:
        return ("source_unit_id", str(unit_id))
    return None


def _iou(left: Sequence[float], right: Sequence[float]) -> float:
    ix0, iy0 = max(left[0], right[0]), max(left[1], right[1])
    ix1, iy1 = min(left[2], right[2]), min(left[3], right[3])
    intersection = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    left_area = (left[2] - left[0]) * (left[3] - left[1])
    right_area = (right[2] - right[0]) * (right[3] - right[1])
    return intersection / (left_area + right_area - intersection)


def align_regions(
    left_items: Sequence[Mapping[str, Any]],
    right_items: Sequence[Mapping[str, Any]],
    min_iou: float = 0.5,
) -> dict[str, Any]:
    """Align items using only normalized-bbox IoU and unique candidates.

    A pair is accepted only when it is the sole threshold-passing candidate on
    both sides.  When each side contains one item from the same host region,
    the host region itself is sufficient evidence and yields ``iou=1.0``.
    """

    if (
        isinstance(min_iou, bool)
        or not isinstance(min_iou, (int, float))
        or not 0.0 <= float(min_iou) <= 1.0
    ):
        raise ValueError("min_iou must be a number between 0 and 1")
    left = list(left_items or ())
    right = list(right_items or ())
    threshold = float(min_iou)
    result: dict[str, Any] = {
        "pairs": [],
        "unresolved": [],
        "algorithm": "normalized_bbox_iou_unique_candidates",
        "min_iou": threshold,
        "coordinate_space": "normalized_image",
    }
    if len(left) == len(right) == 1 and not _has_bbox(left[0]) and not _has_bbox(right[0]):
        left_identity, right_identity = _region_identity(left[0]), _region_identity(right[0])
        if left_identity is not None and left_identity == right_identity:
            result["pairs"].append(
                {
                    "primary_index": 0,
                    "secondary_index": 0,
                    "iou": 1.0,
                    "evidence": {
                        "method": "single_region",
                        "reason": "same_host_region",
                        "coordinate_space": "host_region",
                    },
                }
            )
            return result
        result["unresolved"].extend(
            [
                {
                    "side": "primary",
                    "index": 0,
                    "reason": "single_region_identity_missing_or_mismatched",
                },
                {
                    "side": "secondary",
                    "index": 0,
                    "reason": "single_region_identity_missing_or_mismatched",
                },
            ]
        )
        return result

    left_boxes: list[tuple[float, float, float, float] | None] = [
        _coordinates(item) for item in left
    ]
    right_boxes: list[tuple[float, float, float, float] | None] = [
        _coordinates(item) for item in right
    ]
    for side, items, boxes in (("primary", left, left_boxes), ("secondary", right, right_boxes)):
        for index, (item, box) in enumerate(zip(items, boxes)):
            if box is None:
                result["unresolved"].append(
                    {
                        "side": side,
                        "index": index,
                        "reason": "invalid_or_missing_normalized_bbox"
                        if _has_bbox(item)
                        else "missing_normalized_bbox",
                    }
                )
    left_candidates: dict[int, list[tuple[int, float]]] = {}
    right_candidates: dict[int, list[tuple[int, float]]] = {}
    for left_index, left_box in enumerate(left_boxes):
        if left_box is None:
            continue
        for right_index, right_box in enumerate(right_boxes):
            if right_box is None:
                continue
            score = _iou(left_box, right_box)
            if score >= threshold:
                left_candidates.setdefault(left_index, []).append((right_index, score))
                right_candidates.setdefault(right_index, []).append((left_index, score))
    for index, box in enumerate(left_boxes):
        if box is not None and not left_candidates.get(index):
            result["unresolved"].append(
                {"side": "primary", "index": index, "reason": "no_unique_iou_candidate"}
            )
    for index, box in enumerate(right_boxes):
        if box is not None and not right_candidates.get(index):
            result["unresolved"].append(
                {"side": "secondary", "index": index, "reason": "no_unique_iou_candidate"}
            )
    for left_index, candidates in left_candidates.items():
        if len(candidates) != 1:
            result["unresolved"].append(
                {
                    "side": "primary",
                    "index": left_index,
                    "reason": "multiple_iou_candidates",
                    "candidates": [index for index, _ in candidates],
                }
            )
            continue
        right_index, score = candidates[0]
        reverse = right_candidates.get(right_index, [])
        if len(reverse) != 1:
            result["unresolved"].append(
                {
                    "side": "secondary",
                    "index": right_index,
                    "reason": "multiple_iou_candidates",
                    "candidates": [index for index, _ in reverse],
                }
            )
            continue
        result["pairs"].append(
            {
                "primary_index": left_index,
                "secondary_index": right_index,
                "iou": score,
                "evidence": {
                    "method": "bbox_iou",
                    "coordinate_space": "normalized_image",
                    "threshold": threshold,
                    "primary_bbox": list(left_boxes[left_index]),
                    "secondary_bbox": list(right_boxes[right_index]),
                },
            }
        )
    return result


__all__ = ["align_regions"]
