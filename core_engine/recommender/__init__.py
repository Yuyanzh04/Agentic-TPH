"""Shared Recommender contracts: embedding archives, feature schema, and HGB ensemble."""

from .embedding_archive import load_embedding_archive, save_embedding_archive
from .features import (
    FEATURE_INDEX,
    FEATURE_NAMES,
    HGB_SEEDS,
    SELECTED_HGB_CONFIG,
    build_hgb_classifier,
    compute_embedding_similarity_features,
    score_hgb_ensemble,
)

__all__ = [
    "FEATURE_INDEX",
    "FEATURE_NAMES",
    "HGB_SEEDS",
    "SELECTED_HGB_CONFIG",
    "build_hgb_classifier",
    "compute_embedding_similarity_features",
    "load_embedding_archive",
    "save_embedding_archive",
    "score_hgb_ensemble",
]
