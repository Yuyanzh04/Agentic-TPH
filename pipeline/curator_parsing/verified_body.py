"""Small identity gate for reusing an already acquired main-body file."""

from __future__ import annotations

from pathlib import Path
import re
from typing import Any, Mapping
from urllib.parse import urlsplit

from core_engine.curator.task_contract import validated_main_body_content_kind


_ID_FIELDS = ("doi", "pmid", "pmcid")
_ID_PREFIX = re.compile(r"^(doi|pmid|pmcid)\s*:\s*(.*)$")
_ROLE_PROOFS = {
    "official_epmc_fulltext_xml_identity",
    "official_pmc_canonical_html_identity",
}
_MAIN_LINK_ROLES = {
    "article_fulltext",
    "article_pdf",
    "full_text",
    "fulltext",
    "main_body",
    "main_full_text",
    "main_fulltext",
    "main_pdf",
}


def _id_value(kind: str, value: Any) -> str:
    value = str(value or "").strip()
    if kind == "doi":
        value = re.sub(r"^https?://(?:dx\.)?doi\.org/", "", value, flags=re.I)
        value = re.sub(r"^doi\s*:\s*", "", value, flags=re.I)
        return value.rstrip(".,;").casefold()
    if kind == "pmid":
        match = _ID_PREFIX.match(value)
        return re.sub(r"\D", "", match.group(2) if match else value)
    match = _ID_PREFIX.match(value)
    return (match.group(2) if match else value).upper()


def article_identity_ids(row: Any) -> dict[str, str]:
    if not isinstance(row, Mapping):
        return {}
    ids = {
        kind: normalized for kind in _ID_FIELDS if (normalized := _id_value(kind, row.get(kind)))
    }
    for key in ("article_id", "stable_id", "paper_id"):
        match = _ID_PREFIX.match(str(row.get(key) or "").strip())
        if match:
            kind = match.group(1).casefold()
            ids.setdefault(kind, _id_value(kind, match.group(2)))
    return ids


def _same_identity(left: Mapping[str, str], right: Mapping[str, str]) -> bool:
    shared = set(left) & set(right)
    return bool(shared) and all(left[key] == right[key] for key in shared)


def _article(asset: Mapping[str, Any]) -> Mapping[str, Any]:
    value = asset.get("original_article")
    if isinstance(value, Mapping):
        return value
    locator = asset.get("locator")
    return locator.get("original_article", {}) if isinstance(locator, Mapping) else {}


def candidate_for_asset(asset: Any, candidates: Any) -> Mapping[str, Any] | None:
    """Match an asset to exactly one current candidate using stable article IDs."""
    if not isinstance(asset, Mapping):
        return None
    rows = candidates.values() if isinstance(candidates, Mapping) else candidates
    original_ids = article_identity_ids(_article(asset))
    matches = [
        row
        for row in rows or ()
        if isinstance(row, Mapping) and _same_identity(original_ids, article_identity_ids(row))
    ]
    return matches[0] if len(matches) == 1 else None


def verified_main_body_asset(
    asset: Any,
    assets: Any,
    contract: Any,
    *,
    run_root: str | Path | None,
    candidate: Any = None,
) -> dict[str, str] | None:
    """Return a validated in-run body only when its role and article identity are bound."""
    if not isinstance(asset, Mapping) or contract is None:
        return None
    retrieval = asset.get("retrieval")
    retrieval = retrieval if isinstance(retrieval, Mapping) else {}
    evidence = asset.get("fulltext_role_evidence") or retrieval.get("fulltext_role_evidence")
    current_evidence = isinstance(evidence, Mapping)

    fixed = asset.get("source_provenance")
    fixed = fixed if isinstance(fixed, Mapping) else {}
    fixed_input = fixed.get("provenance")
    fixed_input = fixed_input if isinstance(fixed_input, Mapping) else {}
    fixed_verified = (
        fixed.get("kind") == "existing_main_body_file"
        and fixed_input.get("kind") == "fixed_corpus_manifest"
        and fixed_input.get("identity_status") == "verified"
        and bool(fixed_input.get("identity_evidence"))
    )
    proof = str(asset.get("fulltext_role_proof") or retrieval.get("fulltext_role_proof") or "")
    if current_evidence:
        if evidence.get("status") != "verified" or evidence.get("role") != "main_body":
            return None
    elif (
        proof not in _ROLE_PROOFS
        and not _observed_main_link(asset, retrieval)
        and not fixed_verified
    ):
        return None

    content_kind = validated_main_body_content_kind(asset)
    if content_kind is None:
        return None
    if current_evidence:
        document = evidence.get("document")
        if not isinstance(document, Mapping) or document.get("content_kind") != content_kind:
            return None
    try:
        if not contract.permits_materialization(asset, assets):
            return None
    except (AttributeError, TypeError, ValueError):
        return None

    original_ids = article_identity_ids(_article(asset))
    candidate_ids = article_identity_ids(candidate)
    if not original_ids or (candidate_ids and not _same_identity(original_ids, candidate_ids)):
        return None
    if current_evidence:
        source = evidence.get("source")
        source = source if isinstance(source, Mapping) else {}
        source_ids = article_identity_ids(source.get("record_identity"))
        if source.get("pmcid"):
            source_ids.setdefault("pmcid", _id_value("pmcid", source.get("pmcid")))
        document_ids = article_identity_ids(evidence.get("document"))
        if any(source_ids[key] != document_ids[key] for key in set(source_ids) & set(document_ids)):
            return None
        proof_ids = {**source_ids, **document_ids}
        if not _same_identity(original_ids, proof_ids):
            return None
        if candidate_ids and not _same_identity(candidate_ids, proof_ids):
            return None
    elif fixed_verified:
        manifest_ids = article_identity_ids(fixed_input)
        if manifest_ids and not _same_identity(original_ids, manifest_ids):
            return None

    locator = asset.get("locator")
    locator = locator if isinstance(locator, Mapping) else {}
    raw_path = asset.get("source_path") or locator.get("source_path")
    if not raw_path:
        return None
    path = Path(str(raw_path)).expanduser().resolve()
    if run_root is not None:
        root = Path(run_root).expanduser().resolve()
        if root != path and root not in path.parents:
            return None
    try:
        if not path.is_file():
            return None
        declared_bytes = asset.get("bytes")
        if declared_bytes is not None and int(declared_bytes) != path.stat().st_size:
            return None
    except (OSError, TypeError, ValueError):
        return None
    return {"path": str(path), "content_kind": content_kind}


def _observed_main_link(asset: Mapping[str, Any], retrieval: Mapping[str, Any]) -> bool:
    link = asset.get("observed_link_evidence") or retrieval.get("observed_link_evidence")
    if not isinstance(link, Mapping):
        return False
    role = (
        str(
            asset.get("observed_link_kind")
            or retrieval.get("observed_link_kind")
            or link.get("role")
            or link.get("asset_role")
            or link.get("kind")
            or link.get("link_kind")
            or ""
        )
        .strip()
        .casefold()
    )
    role = re.sub(r"[\s-]+", "_", role)
    if role not in _MAIN_LINK_ROLES:
        return False
    locator = asset.get("locator")
    locator = locator if isinstance(locator, Mapping) else {}
    source_url = str(
        asset.get("source_url") or locator.get("source_url") or retrieval.get("requested_url") or ""
    ).strip()
    observed_url = str(link.get("url") or "").strip()
    try:
        source, observed = urlsplit(source_url), urlsplit(observed_url)
    except ValueError:
        return False
    return bool(
        source.scheme.casefold() in {"http", "https"}
        and source.netloc.casefold() == observed.netloc.casefold()
        and source.path == observed.path
        and source.query == observed.query
    )
