"""Lightweight public-prior computation for benchmark masked queries.

This module intentionally computes only the benchmark popularity vector.  It
uses the same paper-version/target deduplication and query-specific source
closure mask as ``run_research_direction.build_snapshot_stats`` while avoiding
construction of author, evidence, temporal, and co-occurrence statistics.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np


def build_benchmark_popularity_only(
    data: Any,
    snapshot_id: str,
    *,
    hidden_source_groups: Sequence[str] = (),
    hidden_paper_version_group_ids: Sequence[str] = (),
    hidden_positive_indices: Sequence[int] = (),
) -> np.ndarray:
    """Return float32 popularity matching native benchmark snapshot statistics.

    Popularity is the number of distinct ``(paper-version group, target)``
    pairs in the snapshot after applying the same benchmark closure rule as the
    full statistics builder: an event is removed only when its paper-version
    group or source group is hidden *and* its target is one of the hidden
    positives. The snapshot already defines the event visibility boundary.

    The function accepts the runner's prepared-data object by duck typing so it
    remains independently testable and does not create an import cycle.
    """
    if str(getattr(data, "task", "")) != "benchmark":
        raise ValueError("popularity-only helper is restricted to benchmark data")

    snapshots = getattr(data, "snapshots", None)
    if not isinstance(snapshots, Mapping):
        raise TypeError("prepared data must expose snapshots mapping")
    key = str(snapshot_id)
    if key not in snapshots:
        raise KeyError(f"unknown background snapshot: {key}")
    snapshot = snapshots[key]

    items = getattr(data, "items", None)
    if not isinstance(items, Sequence):
        raise TypeError("prepared data must expose an item sequence")
    n_items = len(items)

    event_by_id = getattr(data, "background_event_by_id", None)
    if not event_by_id:
        background_events = getattr(data, "background_events", None)
        if not isinstance(background_events, Sequence):
            raise TypeError("prepared data must expose background events")
        event_by_id = {}
        for row in background_events:
            event_id = int(row["event_index"])
            if event_id in event_by_id:
                raise ValueError(f"duplicate background event_index: {event_id}")
            event_by_id[event_id] = row

    hidden = set(map(str, hidden_source_groups))
    hidden_pvgs = set(map(str, hidden_paper_version_group_ids))
    hidden_positive = set(map(int, hidden_positive_indices))
    popularity = np.zeros(n_items, dtype=np.float32)
    seen_pairs: set[tuple[str, int]] = set()

    for raw_event_id in snapshot.get("visible_event_indices", []):
        event_id = int(raw_event_id)
        try:
            event = event_by_id[event_id]
        except KeyError as exc:
            raise ValueError(
                f"snapshot {key} references unknown background event {event_id}"
            ) from exc

        target = int(event["item_index"])
        if target < 0 or target >= n_items:
            raise ValueError(f"background event {event_id} has out-of-range item_index {target}")

        paper_version_group = str(
            event.get("paper_version_group_id") or event.get("paper_id") or ""
        )
        event_groups = set(map(str, event.get("source_group_ids", []) or []))
        if event.get("source_group_id"):
            event_groups.add(str(event["source_group_id"]))
        closure_match = bool(
            (paper_version_group and paper_version_group in hidden_pvgs)
            or (hidden and hidden.intersection(event_groups))
        )
        if closure_match and target in hidden_positive:
            continue

        group = str(event.get("paper_version_group_id") or event.get("paper_id"))
        pair = (group, target)
        if pair not in seen_pairs:
            seen_pairs.add(pair)
            popularity[target] += np.float32(1.0)

    return popularity
