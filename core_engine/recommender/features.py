"""Shared 38-feature schema, similarity kernels, and HGB ensemble helpers for Recommender."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

QUERY_BIO_NAMES: tuple[str, ...] = (
    "mhc_class_match",
    "mhc_class_candidate_known",
    "mhc_species_match",
    "mhc_species_candidate_known",
    "mhc_allele_match",
    "mhc_allele_candidate_known",
    "antigen_match",
    "antigen_candidate_known",
    "category_match",
    "category_candidate_known",
    "history_annotation_coverage",
    "history_annotation_missing",
    "candidate_annotation_coverage",
    "candidate_annotation_missing",
)
STATIC_BIO_NAMES: tuple[str, ...] = (
    "mhc_class_i",
    "mhc_class_ii",
    "mhc_class_unknown",
    "mhc_species_human",
    "mhc_species_nonhuman",
    "mhc_species_unknown",
)
COLLAB_NAMES: tuple[str, ...] = (
    "collab_public_popularity",
    "collab_history_cooccurrence_sum",
    "collab_history_cooccurrence_max",
    "collab_known_coauthor_item_affinity",
)
FEATURE_NAMES: tuple[str, ...] = (
    "log_public_paper_count",
    "recent_public_paper_count",
    "log_public_author_count",
    "log_public_version_count",
    "embedding_max_cosine",
    "embedding_mean_cosine",
    "embedding_min_cosine",
    "embedding_top3_mean_cosine",
    "embedding_max_mean_cosine",
    "public_itemcf_sum",
    "public_itemcf_max",
    "log_history_item_count",
    "log_history_paper_version_count",
    *QUERY_BIO_NAMES,
    *STATIC_BIO_NAMES,
    "has_history",
    *COLLAB_NAMES,
)

FEATURE_INDEX: dict[str, int] = {name: idx for idx, name in enumerate(FEATURE_NAMES)}

HGB_SEEDS: tuple[int, ...] = (17, 42, 73)

SELECTED_HGB_CONFIG: dict[str, Any] = {
    "max_leaf_nodes": 31,
    "learning_rate": 0.1,
    "l2_regularization": 0.1,
    "max_iter": 100,
    "early_stopping": False,
    "n_iter_no_change": 10,
}


def compute_embedding_similarity_features(
    cand_vecs: np.ndarray,
    hist_vecs: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute ``(max, mean, min, top3_mean, 0.7*max + 0.3*mean)`` cosine similarity features."""
    n = int(cand_vecs.shape[0])
    zeros = np.zeros(n, dtype=np.float32)
    if n == 0 or hist_vecs.size == 0 or cand_vecs.shape[1] == 0:
        return zeros.copy(), zeros.copy(), zeros.copy(), zeros.copy(), zeros.copy()
    sim = np.asarray(cand_vecs, dtype=np.float32) @ np.asarray(hist_vecs, dtype=np.float32).T
    emb_max = sim.max(axis=1).astype(np.float32)
    emb_mean = sim.mean(axis=1).astype(np.float32)
    emb_min = sim.min(axis=1).astype(np.float32)
    k = min(3, sim.shape[1])
    emb_top3 = np.sort(sim, axis=1)[:, -k:].mean(axis=1).astype(np.float32)
    emb_max_mean = (0.7 * emb_max + 0.3 * emb_mean).astype(np.float32)
    return emb_max, emb_mean, emb_min, emb_top3, emb_max_mean


def build_hgb_classifier(config: Mapping[str, Any] | None, seed: int) -> Any:
    """Instantiate a HistGradientBoostingClassifier using the shared selected defaults."""
    from sklearn.ensemble import HistGradientBoostingClassifier

    cfg = SELECTED_HGB_CONFIG if config is None else config
    return HistGradientBoostingClassifier(
        max_leaf_nodes=int(cfg.get("max_leaf_nodes", SELECTED_HGB_CONFIG["max_leaf_nodes"])),
        learning_rate=float(cfg.get("learning_rate", SELECTED_HGB_CONFIG["learning_rate"])),
        l2_regularization=float(
            cfg.get("l2_regularization", SELECTED_HGB_CONFIG["l2_regularization"])
        ),
        max_iter=int(cfg.get("max_iter", SELECTED_HGB_CONFIG["max_iter"])),
        early_stopping=bool(cfg.get("early_stopping", SELECTED_HGB_CONFIG["early_stopping"])),
        n_iter_no_change=int(cfg.get("n_iter_no_change", SELECTED_HGB_CONFIG["n_iter_no_change"])),
        random_state=int(seed),
    )


def score_hgb_ensemble(models: Sequence[Any], X: np.ndarray) -> np.ndarray:
    """Return mean positive-class probability across an ensemble of HGB classifiers."""
    preds = [np.asarray(m.predict_proba(X)[:, 1], dtype=np.float64) for m in models]
    return np.mean(preds, axis=0)
