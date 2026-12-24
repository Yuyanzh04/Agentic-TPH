"""Open-source Curator recommendation-task adapter.

Screens candidate articles for experimental/analytical pMHC relevance (using the
configured LLM backend when available, with a deterministic keyword fallback)
and extracts author names alongside sequence-resolved pMHC targets through the
native `ArticleAgent` without scraping author emails or contact directories.
"""

from __future__ import annotations

from collections.abc import Mapping
import json
import re
from typing import Any

from .downstream import finalize_science

_MAIN_BODY_ROLES = {"article_fulltext", "fulltext", "main_body"}
_PMHC_RELEVANCE_RE = re.compile(
    r"\b(tcr|t[- ]cell receptor|pmhc|phla|mhc|hla|epitope|peptide[- ]mhc|tetramer|multimer|dextramer|cdr3|h-2|mamu)\b",
    re.IGNORECASE,
)

_SCREEN_SYSTEM_PROMPT = (
    "You screen candidate immunology articles for whether they likely report or analyze "
    "specific peptide-MHC (pMHC) or HLA targets (human or non-human, class I or class II). "
    'Respond strictly with JSON: {"decision": "included" | "excluded", "reason": "<concise>"}.'
)


def _article_id(article: Mapping[str, Any] | None) -> str:
    if not isinstance(article, Mapping):
        return ""
    for key in ("article_id", "stable_id", "doi", "pmid", "pmcid"):
        val = str(article.get(key) or "").strip()
        if val:
            return val
    return ""


def _article_for_asset(agent: Any, asset: Mapping[str, Any]) -> dict[str, Any]:
    orig = asset.get("original_article")
    if isinstance(orig, Mapping) and _article_id(orig):
        return dict(orig)
    aid = _article_id(asset)
    candidates = getattr(getattr(agent, "_acquisition", None), "_candidate_articles", None)
    if aid and isinstance(candidates, Mapping) and aid in candidates:
        return dict(candidates[aid])
    return {"article_id": aid} if aid else {}


def eligible_main_body_assets(agent: Any) -> list[dict[str, Any]]:
    """Return acquired main-body full-text assets available for recommendation extraction."""
    assets_out: list[dict[str, Any]] = []
    seen: set[str] = set()

    acq = getattr(agent, "_acquisition", None)
    for asset in getattr(acq, "assets", ()) or ():
        if not isinstance(asset, Mapping):
            continue
        role = str(asset.get("content_role") or asset.get("asset_kind") or "").strip().lower()
        if role in _MAIN_BODY_ROLES or bool(asset.get("fulltext_available")):
            aid = str(asset.get("asset_id") or asset.get("source_path") or "")
            if aid not in seen:
                seen.add(aid)
                assets_out.append(dict(asset))

    if assets_out:
        return assets_out

    catalog = (
        agent.state.get("catalog") if isinstance(getattr(agent, "state", None), Mapping) else {}
    )
    for unit in catalog.values() if isinstance(catalog, Mapping) else ():
        if not isinstance(unit, Mapping):
            continue
        role = str(unit.get("content_role") or "").strip().lower()
        if role in _MAIN_BODY_ROLES:
            uid = str(unit.get("unit_id") or unit.get("asset_id") or "")
            if uid not in seen:
                seen.add(uid)
                assets_out.append(dict(unit))
    return assets_out


def _requested_articles(agent: Any, assets: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[str] = set()
    rows: list[dict[str, Any]] = []
    for asset in assets:
        article = _article_for_asset(agent, asset)
        aid = _article_id(article)
        if aid and aid not in seen:
            seen.add(aid)
            rows.append(article)
    return rows


def _keyword_screen(article: Mapping[str, Any]) -> dict[str, Any]:
    text = " ".join(
        str(article.get(k) or "") for k in ("title", "abstract", "journal", "keywords")
    ).strip()
    if not text:
        return {
            "decision": "included",
            "reason": "no_metadata_supplied_default_include",
            "method": "fallback",
        }
    hits = sorted({m.group(0).lower() for m in _PMHC_RELEVANCE_RE.finditer(text)})
    if hits:
        return {
            "decision": "included",
            "reason": f"pmhc_metadata_match:{','.join(hits[:5])}",
            "method": "keyword",
        }
    return {
        "decision": "excluded",
        "reason": "no_pmhc_or_tcr_terms_in_metadata",
        "method": "keyword",
    }


def screen_recommendation_articles(
    agent: Any, requested: list[dict[str, Any]]
) -> dict[str, dict[str, Any]]:
    """Screen candidate articles for pMHC study relevance before full-text reading."""
    backend = getattr(agent, "backend", None)
    complete_json = getattr(backend, "complete_json", None) if backend is not None else None
    decisions: dict[str, dict[str, Any]] = {}
    for article in requested:
        aid = _article_id(article)
        if not aid:
            continue
        meta_text = " ".join(str(article.get(k) or "") for k in ("title", "abstract")).strip()
        if callable(complete_json) and meta_text:
            try:
                payload = {
                    "article_id": aid,
                    "title": article.get("title"),
                    "abstract": str(article.get("abstract") or "")[:3000],
                    "journal": article.get("journal"),
                }
                resp = complete_json(
                    system=_SCREEN_SYSTEM_PROMPT,
                    user=json.dumps(payload, ensure_ascii=False),
                    max_tokens=200,
                )
                decision = str((resp or {}).get("decision") or "").strip().lower()
                if decision in {"included", "excluded"}:
                    decisions[aid] = {
                        "decision": decision,
                        "reason": str((resp or {}).get("reason") or "").strip() or decision,
                        "method": "llm",
                    }
                    continue
            except Exception:
                pass
        decisions[aid] = _keyword_screen(article)
    return decisions


def run_recommendation(agent: Any) -> dict[str, Any]:
    """Run recommendation-task extraction through the base `ArticleAgent` loop."""
    result = super(type(agent), agent).run()
    return agent._guard_terminal(result)


def recommendation_delivery_report(agent: Any, result: Mapping[str, Any]) -> dict[str, Any]:
    del result
    return finalize_science(agent, task="recommendation")


__all__ = [
    "_article_for_asset",
    "_article_id",
    "_requested_articles",
    "eligible_main_body_assets",
    "recommendation_delivery_report",
    "run_recommendation",
    "screen_recommendation_articles",
]
