"""Exact NumPy full-ranking helpers for research-direction recommendations."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def rank_indices_lexsort(
    scores: np.ndarray,
    candidate_indices: np.ndarray,
    canonical_item_ids: Sequence[str] | np.ndarray,
) -> np.ndarray:
    """Return a complete ranking: score descending, canonical ID ascending.

    The score key is converted to float64 because the reference Python sorter
    converts each NumPy scalar with ``float`` before comparing. This preserves
    that comparison semantics for supported real numeric scores, including
    signed zero ties.
    """
    values = np.asarray(scores)
    candidates = np.asarray(candidate_indices)
    ids = np.asarray(canonical_item_ids, dtype=np.str_)
    if values.ndim != 1 or candidates.ndim != 1 or values.shape != candidates.shape:
        raise ValueError("scores and candidate indices must be one-dimensional and aligned")
    if not np.issubdtype(values.dtype, np.number) or np.iscomplexobj(values):
        raise ValueError("ranking scores must be real numeric values")
    if not np.isfinite(values).all():
        raise ValueError("ranking scores must be finite")
    if not np.issubdtype(candidates.dtype, np.integer):
        raise ValueError("candidate indices must be integers")
    if ids.ndim != 1:
        raise ValueError("canonical item IDs must be one-dimensional strings")
    if candidates.size and (int(candidates.min()) < 0 or int(candidates.max()) >= len(ids)):
        raise ValueError("candidate index is outside canonical item ID range")

    # Python's stable sort resolves equal score+ID keys by original candidate
    # order; np.lexsort is stable as well. IDs are Unicode strings, so NumPy's
    # elementwise lexical ordering matches Python str ordering.
    score_key = -np.asarray(values, dtype=np.float64)
    id_key = ids[candidates]
    offsets = np.lexsort((id_key, score_key))
    return candidates[offsets]
