"""Curator recommendation-task adapter delegating to ArticleAgent."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from .downstream import finalize_science


def _article_id(article: Mapping[str, Any] | None) -> str:
    if not isinstance(article, Mapping):
        return ""
    for key in ("article_id", "doi", "pmid", "pmcid"):
        val = str(article.get(key) or "").strip()
        if val:
            return val
    return ""


def _article_for_asset(agent: Any, asset: Mapping[str, Any]) -> dict[str, Any]:
    del agent
    aid = str(asset.get("article_id") or "")
    return {"article_id": aid} if aid else {}


def eligible_main_body_assets(agent: Any) -> list[dict[str, Any]]:
    catalog = (
        agent.state.get("catalog") if isinstance(getattr(agent, "state", None), Mapping) else {}
    )
    return [
        dict(unit)
        for unit in (catalog.values() if isinstance(catalog, Mapping) else ())
        if isinstance(unit, Mapping)
        and str(unit.get("content_role") or "fulltext") in {"fulltext", "main_body"}
    ]


def _requested_articles(agent: Any, assets: list[dict[str, Any]]) -> list[dict[str, Any]]:
    del agent
    seen: set[str] = set()
    rows: list[dict[str, Any]] = []
    for asset in assets:
        aid = _article_id(asset)
        if aid and aid not in seen:
            seen.add(aid)
            rows.append({"article_id": aid})
    return rows


def screen_recommendation_articles(
    agent: Any, requested: list[dict[str, Any]]
) -> dict[str, dict[str, Any]]:
    del agent
    return {_article_id(item): {"decision": "included"} for item in requested if _article_id(item)}


def run_recommendation(agent: Any) -> dict[str, Any]:
    result = super(type(agent), agent).run()
    return agent._guard_terminal(result)


def recommendation_delivery_report(agent: Any, result: Mapping[str, Any]) -> dict[str, Any]:
    del result
    return finalize_science(agent, task="recommendation")
