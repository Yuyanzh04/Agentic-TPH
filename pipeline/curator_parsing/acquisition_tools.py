"""Open-access and user-configured provider acquisition tools for Curator.

Copyright & Publisher Terms Notice
----------------------------------
This module acquires bibliographic metadata from public scholarly indexes
(`Europe PMC`, `PubMed`, `OpenAlex`, `Crossref`, and `Semantic Scholar`),
open-access full text and supplementary tables from public scientific
repositories (`Europe PMC`, `Zenodo`, `GitHub`, `NCBI GEO`, `Figshare`,
`IEDB`, `VDJdb`, and `McPAS-TCR`), and local files supplied via
`--input-files` or `--existing-inputs`.

Retrieval of subscription or publisher-hosted content is delegated exclusively
to the pluggable `DocumentAcquisitionProvider` interface
(`connectors.literature_acquisition.provider`, configured via
`CURATOR_DOCUMENT_PROVIDER`). Users must supply legitimately obtained local
files or configure an institutionally licensed provider in compliance with
publisher copyright and Terms of Service.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import mimetypes
from pathlib import Path
import re
import shutil
from typing import Any, Mapping, Sequence

from connectors.literature_acquisition.provider import (
    COPYRIGHT_PROVIDER_NOTICE,
    DocumentAcquisitionProvider,
    DocumentFetchRequest,
    load_document_provider,
)
from connectors.literature_acquisition.validators import validate_article_bytes
from core_engine.curator.task_contract import (
    MAIN_BODY_SOURCE_FORMATS,
    CuratorTask,
    sanitize_acquisition_payload,
)

from .bibliographic_search import (
    SUPPORTED_BIBLIOGRAPHIC_SOURCES,
    merge_canonical_studies,
    resolve_requested_sources,
    search_crossref,
    search_openalex,
    search_pubmed_entrez,
    search_semantic_scholar,
)
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlsplit
from urllib.request import Request, urlopen

from .contracts import Budget, ModuleInput, Scope
from .sources.inventory import detect_format, inventory_article
from .sources.service import run as run_sources
from .tools import _tool

_SAFE = re.compile(r"[^A-Za-z0-9._-]+")


class AcquisitionToolError(RuntimeError):
    """Raised when a bounded acquisition operation cannot be completed."""

    def __init__(self, message: str, *, code: str = "acquisition_error") -> None:
        super().__init__(message)
        self.code = code


def _now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _first_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, (list, tuple)):
        for item in value:
            text = _first_text(item)
            if text:
                return text
        return ""
    return str(value).strip()


def _safe_name(value: Any, default: str = "item", limit: int = 96) -> str:
    cleaned = _SAFE.sub("_", str(value or "").strip()).strip("._-")
    return (cleaned[:limit] if cleaned else default) or default


def _stable_id(metadata: Mapping[str, Any]) -> str:
    for key, prefix in (("pmid", "PMID"), ("pmcid", "PMCID"), ("doi", "DOI")):
        value = _first_text(metadata.get(key))
        if value:
            return f"{prefix}:{value}"
    return _first_text(metadata.get("article_id"))


def _json_safe(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(v) for v in value]
    return value


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(_json_safe(payload), ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    tmp.replace(path)


def _write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(json.dumps(_json_safe(row), ensure_ascii=False) + "\n" for row in rows)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


class AcquisitionTools:
    """Provider-backed open-access and local-asset acquisition facade for `ArticleAgent`."""

    _TOOL_NAMES = (
        "search_literature",
        "download_asset",
        "inventory_article",
        "run_sources",
        "assess_acquisition",
        "acquisition_status",
        "query_public_databases",
        "discover_external_repositories",
        "inspect_external_repository",
        "parse_external_repository",
    )

    _DIRECTORY_ASSET_PAGE_SIZE = 8
    _DIRECTORY_LINK_HEAD_SIZE = 3

    def __init__(
        self,
        agent: Any,
        *,
        root: str | Path | None = None,
        env_file: str | Path | None = None,
        max_articles: int = 2,
        max_asset_bytes: int = 256 * 1024 * 1024,
        timeout_seconds: float = 30.0,
        document_provider: DocumentAcquisitionProvider | None = None,
        **_legacy_kwargs: Any,
    ) -> None:
        del _legacy_kwargs
        self.agent = agent
        self.task_contract = getattr(agent, "task_contract", None)
        request = getattr(agent, "request", None)
        scope = getattr(request, "scope", None)
        task_scope = str(getattr(scope, "article_id", "") or "").strip()
        self.task_scope = task_scope or Path(root or getattr(agent, "root", ".")).name
        self.root = Path(root or getattr(agent, "root", ".")).expanduser().resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.env_file = Path(env_file).expanduser() if env_file else None
        self.max_articles = max(1, int(max_articles))
        self.max_asset_bytes = max(1, int(max_asset_bytes))
        self.timeout_seconds = float(timeout_seconds)
        if self.timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")
        self.provider: DocumentAcquisitionProvider = document_provider or load_document_provider(
            env_file=self.env_file
        )
        self.state_root = self.root / "acquisition"
        self.state_path = self.state_root / "acquisition_state.json"
        self.manifest_path = self.state_root / "acquisition_manifest.json"
        self.catalog_path = self.state_root / "catalog.jsonl"
        self._assets: dict[str, dict[str, Any]] = {}
        self._articles: dict[str, dict[str, Any]] = {}
        self._search_candidates: dict[str, str] = {}
        self._candidate_articles: dict[str, dict[str, Any]] = {}
        self._units: dict[str, dict[str, Any]] = {}
        self._searches: list[dict[str, Any]] = []
        self._source_attempts: list[dict[str, Any]] = []
        self._assessment: dict[str, Any] = {
            "status": "in_progress",
            "reason": "acquisition not assessed",
        }
        self._inventory_file: Path | None = None
        self._sources_result: dict[str, Any] | None = None
        self._load_state()
        self.definitions = self._definitions()

    @property
    def assets(self) -> tuple[dict[str, Any], ...]:
        return tuple(self._assets.values())

    @property
    def units(self) -> tuple[dict[str, Any], ...]:
        return tuple(self._units.values())

    @property
    def assessment(self) -> dict[str, Any]:
        return dict(self._assessment)

    @property
    def pending(self) -> list[dict[str, Any]]:
        return self._current_pending()

    def _load_state(self) -> None:
        if not self.state_path.is_file():
            return
        try:
            saved = json.loads(self.state_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        if not isinstance(saved, Mapping):
            return
        for row in saved.get("articles", ()) or ():
            if isinstance(row, Mapping) and _stable_id(row):
                key = _stable_id(row)
                self._articles[key] = dict(row)
                self._candidate_articles.setdefault(key, dict(row))
        for row in saved.get("candidates", ()) or ():
            if isinstance(row, Mapping) and _stable_id(row):
                self._candidate_articles[_stable_id(row)] = dict(row)
        for row in saved.get("assets", ()) or ():
            if isinstance(row, Mapping) and row.get("asset_id"):
                self._assets[str(row["asset_id"])] = dict(row)
        for row in saved.get("units", ()) or ():
            if isinstance(row, Mapping) and row.get("unit_id"):
                self._units[str(row["unit_id"])] = dict(row)
        if isinstance(saved.get("searches"), list):
            self._searches = [dict(item) for item in saved["searches"] if isinstance(item, Mapping)]
        if isinstance(saved.get("source_attempts"), list):
            self._source_attempts = [
                dict(item) for item in saved["source_attempts"] if isinstance(item, Mapping)
            ]
        if isinstance(saved.get("assessment"), Mapping):
            self._assessment = dict(saved["assessment"])
        if saved.get("inventory_file"):
            cand = Path(str(saved["inventory_file"]))
            if cand.is_file():
                self._inventory_file = cand
        if isinstance(saved.get("sources_result"), Mapping):
            self._sources_result = dict(saved["sources_result"])

    def _manifest_payload(self) -> dict[str, Any]:
        assets: list[dict[str, Any]] = []
        for raw in self._assets.values():
            row = dict(raw)
            row.setdefault("asset_root", "acquisition")
            row.setdefault("asset_root_path", str(self.root))
            assets.append(row)
        return {
            "schema_version": "curator-acquisition-manifest-v1",
            "article": {"article_id": self.task_scope},
            "asset_roots": [{"root_id": "acquisition", "path": str(self.root)}],
            "assets": assets,
            "acquisition_scope": {
                "task_scope": self.task_scope,
                "original_articles": list(self._articles.values()),
            },
        }

    def _persist(self) -> None:
        self.state_root.mkdir(parents=True, exist_ok=True)
        _write_json(self.manifest_path, self._manifest_payload())
        state = {
            "task_scope": self.task_scope,
            "articles": list(self._articles.values()),
            "candidates": list(self._candidate_articles.values()),
            "assets": list(self._assets.values()),
            "units": list(self._units.values()),
            "searches": self._searches,
            "source_attempts": self._source_attempts,
            "assessment": self._assessment,
            "inventory_file": str(self._inventory_file) if self._inventory_file else None,
            "sources_result": self._sources_result,
            "updated_at": _now(),
        }
        _write_json(self.state_path, state)
        if self._units:
            _write_jsonl(self.catalog_path, list(self._units.values()))

    def _remember_candidates(self, articles: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for raw in articles:
            if not isinstance(raw, Mapping):
                continue
            ident = _stable_id(raw)
            if not ident:
                continue
            merged = {**self._candidate_articles.get(ident, {}), **dict(raw), "stable_id": ident}
            merged.setdefault("article_id", ident)
            self._candidate_articles[ident] = merged
            out.append(merged)
        return out

    def _ensure_article_cap(self, article: Mapping[str, Any]) -> dict[str, Any]:
        ident = _stable_id(article)
        if not ident:
            raise AcquisitionToolError(
                "article metadata requires DOI, PMID, PMCID, or article_id",
                code="article_identity_required",
            )
        if ident not in self._articles and len(self._articles) >= self.max_articles:
            raise AcquisitionToolError(
                f"run article cap ({self.max_articles}) reached before registering {ident}",
                code="article_cap_reached",
            )
        normalized = {
            **self._candidate_articles.get(ident, {}),
            **dict(article),
            "stable_id": ident,
        }
        normalized.setdefault("article_id", ident)
        self._articles[ident] = normalized
        self._candidate_articles[ident] = normalized
        return normalized

    def _register_file_bytes(
        self,
        source_file: Path,
        *,
        article: Mapping[str, Any],
        asset_id: str,
        content_role: str,
        source_url: str = "",
        route: str = "local_import",
        provenance: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        raw_bytes = source_file.read_bytes()
        if not raw_bytes:
            raise AcquisitionToolError("source file is empty", code="empty_response")
        if len(raw_bytes) > self.max_asset_bytes:
            raise AcquisitionToolError(
                "source file exceeds max_asset_bytes", code="asset_too_large"
            )
        sha256 = hashlib.sha256(raw_bytes).hexdigest()
        dest_dir = self.state_root / "files" / _safe_name(_stable_id(article), default="article")
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest_path = dest_dir / f"{_safe_name(asset_id)}-{_safe_name(source_file.name)}"
        if not dest_path.exists():
            shutil.copy2(source_file, dest_path)

        guessed_mime = mimetypes.guess_type(dest_path.name)[0] or "application/octet-stream"
        fmt = detect_format(dest_path)
        validation = validate_article_bytes(
            raw_bytes, content_type=guessed_mime, url=source_url or dest_path.name
        )
        is_main = content_role in {"article_fulltext", "fulltext", "main_body"}
        row = {
            "asset_id": asset_id,
            "asset_kind": "main_body" if is_main else "supplementary",
            "source_path": str(dest_path),
            "relative_path": str(dest_path.relative_to(self.root)),
            "asset_root": "acquisition",
            "asset_root_path": str(self.root),
            "source_format": fmt,
            "media_type": guessed_mime,
            "bytes": len(raw_bytes),
            "sha256": sha256,
            "status": "downloaded",
            "content_role": "article_fulltext" if is_main else "supplementary",
            "validated_document": bool(validation.valid or not is_main),
            "claimed_fulltext": is_main,
            "fulltext_available": is_main,
            "original_article": dict(article),
            "source_provenance": dict(provenance or {}),
            "retrieval": {
                "route": route,
                "requested_url": source_url or None,
                "final_url": source_url or None,
                "content_type": guessed_mime,
                "local_source_path": str(source_file),
                "retrieved_at": _now(),
            },
        }
        self._assets[asset_id] = row
        self._persist()
        return row

    def import_existing_main_body(
        self,
        path: str | Path,
        *,
        original_article: Mapping[str, Any],
        source_url: str | None = None,
        provenance: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Import a caller-supplied local main-body PDF/HTML/XML file."""
        source_path = Path(path).expanduser()
        if source_path.is_symlink() or not source_path.is_file():
            raise AcquisitionToolError(
                "main-body path must be an existing regular file", code="invalid_path"
            )
        self._remember_candidates([original_article])
        article = self._ensure_article_cap(original_article)
        asset_id = f"body_{_safe_name(_stable_id(article), limit=48)}"
        return self._register_file_bytes(
            source_path.resolve(),
            article=article,
            asset_id=asset_id,
            content_role="article_fulltext",
            source_url=str(source_url or ""),
            route="local_import",
            provenance=provenance,
        )

    def import_existing_asset(
        self,
        path: str | Path,
        *,
        original_article: Mapping[str, Any],
        asset_id: str,
        role: str,
        source_format: str | None = None,
        version: str | None = None,
        expected_bytes: int | None = None,
        nas_path: str | None = None,
    ) -> dict[str, Any]:
        """Import a caller-supplied local supplementary file."""
        del source_format, version
        source_path = Path(path).expanduser()
        if source_path.is_symlink() or not source_path.is_file():
            raise AcquisitionToolError(
                "supplementary path must be an existing regular file", code="invalid_path"
            )
        resolved = source_path.resolve()
        if expected_bytes is not None and resolved.stat().st_size != int(expected_bytes):
            raise AcquisitionToolError("supplementary file size mismatch", code="source_changed")
        self._remember_candidates([original_article])
        article = self._ensure_article_cap(original_article)
        prov = {"role": role}
        if nas_path:
            prov["origin_path"] = nas_path
        return self._register_file_bytes(
            resolved,
            article=article,
            asset_id=str(asset_id).strip() or f"supp_{len(self._assets) + 1}",
            content_role="supplementary",
            route="local_import",
            provenance=prov,
        )

    @staticmethod
    def _request_bytes(
        url: str, *, timeout: float, accept: str = "*/*", max_bytes: int = 8 * 1024 * 1024
    ) -> tuple[bytes, str]:
        request = Request(
            url, headers={"Accept": accept, "User-Agent": "agentic-tph-curator/1.0"}, method="GET"
        )
        try:
            with urlopen(request, timeout=timeout) as response:
                content_type = str(response.headers.get("Content-Type") or "")
                body = response.read(max_bytes + 1)
        except HTTPError as exc:
            raise AcquisitionToolError(
                f"HTTP {exc.code} while requesting {url}", code=f"http_{exc.code}"
            ) from exc
        except (URLError, TimeoutError, OSError) as exc:
            raise AcquisitionToolError(
                f"request failed for {url}: {type(exc).__name__}: {exc}", code="network_error"
            ) from exc
        if len(body) > max_bytes:
            raise AcquisitionToolError(
                f"response exceeds max_bytes={max_bytes}", code="asset_too_large"
            )
        return body, content_type

    def _req_bytes_adapter(
        self, url: str, timeout: float, accept: str, max_bytes: int
    ) -> tuple[bytes, str]:
        return self._request_bytes(url, timeout=timeout, accept=accept, max_bytes=max_bytes)

    @staticmethod
    def _fulltext_links(record: Mapping[str, Any]) -> list[str]:
        links: list[str] = []
        raw = record.get("fullTextUrlList")
        if isinstance(raw, Mapping):
            raw = raw.get("fullTextUrl")
        for item in raw or ():
            url = _first_text(item.get("url") if isinstance(item, Mapping) else item)
            if url and url not in links and urlsplit(url).scheme in {"http", "https"}:
                links.append(url)
        pmid = _first_text(record.get("pmid"))
        pmcid = _first_text(record.get("pmcid") or record.get("pmcId"))
        doi = _first_text(record.get("doi"))
        if pmid:
            links.append(f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/")
        if pmcid:
            links.extend(
                [
                    f"https://europepmc.org/articles/{pmcid}",
                    f"https://www.ebi.ac.uk/europepmc/webservices/rest/{pmcid}/fullTextXML",
                ]
            )
        if doi:
            links.insert(0, "https://doi.org/" + doi)
        return list(dict.fromkeys(links))

    def _search_europe_pmc(
        self, *, query: str, retstart: int, limit: int
    ) -> tuple[int, list[dict[str, Any]]]:
        params = urlencode(
            {
                "query": query,
                "format": "json",
                "resultType": "core",
                "pageSize": limit,
                "firstIndex": retstart + 1,
            }
        )
        endpoint = "https://www.ebi.ac.uk/europepmc/webservices/rest/search?" + params
        payload_bytes, _ = self._request_bytes(
            endpoint,
            timeout=self.timeout_seconds,
            accept="application/json",
            max_bytes=8 * 1024 * 1024,
        )
        try:
            payload = json.loads(payload_bytes.decode("utf-8"))
            raw_results = payload["resultList"].get("result", [])
            total = int(payload.get("hitCount") or 0)
        except (UnicodeDecodeError, ValueError, KeyError, TypeError) as exc:
            raise AcquisitionToolError(
                "Europe PMC returned an invalid search response", code="search_response_invalid"
            ) from exc
        if isinstance(raw_results, Mapping):
            raw_results = [raw_results]
        articles: list[dict[str, Any]] = []
        for raw in raw_results:
            if not isinstance(raw, Mapping):
                continue
            pmid = _first_text(raw.get("pmid"))
            pmcid = _first_text(raw.get("pmcid") or raw.get("pmcId"))
            doi = _first_text(raw.get("doi"))
            stable_id = (
                (f"PMID:{pmid}" if pmid else "")
                or (f"PMCID:{pmcid}" if pmcid else "")
                or (f"DOI:{doi}" if doi else "")
                or _stable_id(raw)
            )
            if not stable_id:
                continue
            article = {
                "article_id": stable_id,
                "stable_id": stable_id,
                "pmid": pmid or None,
                "pmcid": pmcid or None,
                "doi": doi or None,
                "title": _first_text(raw.get("title")),
                "journal": _first_text(raw.get("journalTitle") or raw.get("journal")),
                "published": _first_text(raw.get("firstPublicationDate") or raw.get("pubYear")),
                "abstract": _first_text(raw.get("abstractText")),
                "authors": _json_safe(raw.get("authorList") or raw.get("authorString")),
                "source": "europe_pmc",
                "fulltext_links": self._fulltext_links(raw),
            }
            articles.append({k: v for k, v in article.items() if v not in (None, "", [])})
        return total, articles

    def _record_search(
        self,
        *,
        query: str,
        retstart: int,
        limit: int,
        total: int,
        articles: Sequence[Mapping[str, Any]],
        source: str,
    ) -> dict[str, Any]:
        remembered = self._remember_candidates(articles)
        search_record = {
            "query": query,
            "retstart": retstart,
            "limit": limit,
            "total": total,
            "returned": len(remembered),
            "retrieved_at": _now(),
            "source": source,
        }
        self._searches.append(search_record)
        self._assessment = {
            "status": "in_progress",
            "reason": "search completed; asset acquisition and coverage assessment remain",
            "pending": self._current_pending(),
        }
        self._persist()
        return {
            "ok": True,
            "status": "success",
            "query": query,
            "total": total,
            "articles": [dict(a) for a in remembered],
            "search": search_record,
            "pending": self._current_pending(),
        }

    def _search_multi_source_literature(
        self,
        *,
        query: str,
        sources: Sequence[str],
        limit: int,
        retstart: int,
        year_from: int | None = None,
        year_to: int | None = None,
    ) -> dict[str, Any]:
        raw_pool: list[dict[str, Any]] = []
        provider_summaries: dict[str, dict[str, Any]] = {}
        total_reported = 0
        epmc_query = query
        if year_from is not None and year_to is not None:
            epmc_query = f"({query}) AND PUB_YEAR:[{year_from} TO {year_to}]"
        elif year_from is not None:
            epmc_query = f"({query}) AND PUB_YEAR:[{year_from} TO 2099]"
        elif year_to is not None:
            epmc_query = f"({query}) AND PUB_YEAR:[1900 TO {year_to}]"

        for src in sources:
            try:
                if src == "europe_pmc":
                    try:
                        cnt, items = self._search_europe_pmc(
                            query=epmc_query, retstart=retstart, limit=limit
                        )
                    except (AcquisitionToolError, OSError, ValueError):
                        cnt, items = search_pubmed_entrez(
                            query=query,
                            limit=limit,
                            retstart=retstart,
                            request_bytes=self._req_bytes_adapter,
                            timeout=self.timeout_seconds,
                        )
                elif src == "openalex":
                    cnt, items = search_openalex(
                        query=query,
                        limit=limit,
                        retstart=retstart,
                        request_bytes=self._req_bytes_adapter,
                        timeout=self.timeout_seconds,
                        year_from=year_from,
                        year_to=year_to,
                    )
                elif src == "crossref":
                    cnt, items = search_crossref(
                        query=query,
                        limit=limit,
                        retstart=retstart,
                        request_bytes=self._req_bytes_adapter,
                        timeout=self.timeout_seconds,
                        year_from=year_from,
                        year_to=year_to,
                    )
                elif src == "semantic_scholar":
                    cnt, items = search_semantic_scholar(
                        query=query,
                        limit=limit,
                        retstart=retstart,
                        request_bytes=self._req_bytes_adapter,
                        timeout=self.timeout_seconds,
                        year_from=year_from,
                        year_to=year_to,
                    )
                elif src == "pubmed":
                    cnt, items = search_pubmed_entrez(
                        query=query,
                        limit=limit,
                        retstart=retstart,
                        request_bytes=self._req_bytes_adapter,
                        timeout=self.timeout_seconds,
                    )
                else:
                    continue
                raw_pool.extend(items)
                total_reported += int(cnt)
                provider_summaries[src] = {"ok": True, "total": int(cnt), "returned": len(items)}
            except (
                AcquisitionToolError,
                OSError,
                ValueError,
                KeyError,
                TypeError,
                RuntimeError,
            ) as exc:
                provider_summaries[src] = {
                    "ok": False,
                    "error_type": type(exc).__name__,
                    "error": str(exc)[:300],
                    "returned": 0,
                }

        if not any(item.get("ok") for item in provider_summaries.values()):
            raise AcquisitionToolError(
                "all requested bibliographic indices failed: " + json.dumps(provider_summaries),
                code="multi_source_search_failed",
            )
        canonical = merge_canonical_studies(raw_pool)
        recorded = self._record_search(
            query=query,
            retstart=retstart,
            limit=limit,
            total=total_reported,
            articles=canonical,
            source="+".join(sources),
        )
        recorded["sources_queried"] = list(sources)
        recorded["supported_sources"] = list(SUPPORTED_BIBLIOGRAPHIC_SOURCES)
        recorded["raw_candidate_count"] = len(raw_pool)
        recorded["canonical_study_count"] = len(canonical)
        recorded["provider_summaries"] = provider_summaries
        return recorded

    def _search_literature(self, args: Mapping[str, Any]) -> dict[str, Any]:
        query = _first_text(args.get("query"))
        if not query:
            raise AcquisitionToolError(
                "query is required for search_literature", code="missing_query"
            )
        limit = max(1, int(args.get("limit", self.max_articles)))
        retstart = max(0, int(args.get("retstart", 0)))
        requested_sources = resolve_requested_sources(args.get("sources"))
        year_from = int(args["year_from"]) if args.get("year_from") is not None else None
        year_to = int(args["year_to"]) if args.get("year_to") is not None else None
        if requested_sources:
            return self._search_multi_source_literature(
                query=query,
                sources=requested_sources,
                limit=limit,
                retstart=retstart,
                year_from=year_from,
                year_to=year_to,
            )
        try:
            total, articles = self._search_europe_pmc(query=query, retstart=retstart, limit=limit)
            return self._record_search(
                query=query,
                retstart=retstart,
                limit=limit,
                total=total,
                articles=articles,
                source="europe_pmc",
            )
        except (AcquisitionToolError, OSError, ValueError):
            total, articles = search_pubmed_entrez(
                query=query,
                limit=limit,
                retstart=retstart,
                request_bytes=self._req_bytes_adapter,
                timeout=self.timeout_seconds,
            )
            return self._record_search(
                query=query,
                retstart=retstart,
                limit=limit,
                total=total,
                articles=articles,
                source="ncbi_pubmed",
            )

    def _download_asset(self, args: Mapping[str, Any]) -> dict[str, Any]:
        url = _first_text(args.get("url"))
        if not url:
            raise AcquisitionToolError("url is required for download_asset", code="missing_url")
        cand_key = _first_text(args.get("candidate_key") or args.get("article_id"))
        raw_article = args.get("original_article")
        if isinstance(raw_article, Mapping):
            article = self._ensure_article_cap(raw_article)
        elif cand_key and cand_key in self._candidate_articles:
            article = self._ensure_article_cap(self._candidate_articles[cand_key])
        else:
            article = {
                "article_id": cand_key or self.task_scope,
                "stable_id": cand_key or self.task_scope,
            }

        role = _first_text(args.get("role") or args.get("expect") or "article_fulltext")
        dest_dir = (
            self.state_root / "downloads" / _safe_name(_stable_id(article), default="article")
        )
        fetch_req = DocumentFetchRequest(
            url=url,
            destination_dir=dest_dir,
            article_id=_stable_id(article),
            doi=_first_text(article.get("doi")) or None,
            pmid=_first_text(article.get("pmid")) or None,
            pmcid=_first_text(article.get("pmcid")) or None,
            role=role,
            filename_hint=_first_text(args.get("filename")),
            max_bytes=self.max_asset_bytes,
            timeout_seconds=self.timeout_seconds,
        )
        outcome = self.provider.fetch_document(fetch_req)
        attempt = {
            "tool": "download_asset",
            "article_id": _stable_id(article),
            "url": url,
            "status": outcome.status,
            "ok": outcome.ok,
            "route": outcome.route,
            "reason": outcome.reason,
            "timestamp": _now(),
        }
        self._source_attempts.append(attempt)
        if not outcome.ok or outcome.path is None:
            self._persist()
            return {
                "ok": False,
                "status": outcome.status,
                "url": url,
                "route": outcome.route,
                "reason": outcome.reason or COPYRIGHT_PROVIDER_NOTICE,
                "http_status": outcome.http_status,
            }

        is_main = role.lower() in {"article_fulltext", "fulltext", "main_body"}
        asset_id = _first_text(args.get("asset_id")) or f"asset_{len(self._assets) + 1:03d}"
        registered = self._register_file_bytes(
            outcome.path,
            article=article,
            asset_id=asset_id,
            content_role="article_fulltext" if is_main else "supplementary",
            source_url=outcome.final_url or url,
            route=outcome.route,
        )
        return {
            "ok": True,
            "status": "downloaded",
            "asset": registered,
            "route": outcome.route,
        }

    def _inventory_article(self, args: Mapping[str, Any]) -> dict[str, Any]:
        if not self._assets:
            return {
                "ok": False,
                "status": "no_assets",
                "pending": [
                    {
                        "next_tool": "search_literature or download_asset",
                        "reason": "no acquired assets",
                    }
                ],
            }
        self._persist()
        inv_parent = self.state_root / "inventory"
        index = len(list(inv_parent.glob("run-*"))) + 1 if inv_parent.is_dir() else 1
        output = inv_parent / f"run-{index:03d}"
        manifest = self._manifest_payload()
        summary = inventory_article(
            input_workspace=self.root,
            manifest=manifest,
            output_root=output,
            expand_archives=bool(args.get("expand_archives", False)),
        )
        inv_path = output / str(summary.get("inventory_file") or "asset_inventory.jsonl")
        rows = [
            json.loads(line)
            for line in inv_path.read_text(encoding="utf-8").split("\n")
            if line.strip()
        ]
        for row in rows:
            source = self._assets.get(str(row.get("asset_id") or ""))
            if source:
                original_article = dict(source.get("original_article") or {})
                row["original_article"] = original_article
                row["task_scope"] = self.task_scope
                row["collection_status"] = "pending"
                row["ingestion_status"] = "pending"
                row["locator"] = {
                    **dict(source.get("locator") or {}),
                    **dict(row.get("locator") or {}),
                    "task_scope": self.task_scope,
                    "original_article": original_article,
                }
                row["available_links"] = list(source.get("available_links") or ())
                if source.get("content_role") == "article_landing_page":
                    row.update(
                        status="skipped",
                        skip_reason="article_landing_page_not_fulltext",
                        content_role="article_landing_page",
                        fulltext_available=False,
                        available_links=list(source.get("available_links") or ()),
                    )
                source.update(
                    {"inventory_status": row.get("status"), "inventory_path": str(inv_path)}
                )
        _write_jsonl(inv_path, rows)
        self._inventory_file = inv_path
        self._assessment = {
            "status": "in_progress",
            "reason": "assets inventoried; native source materialisation remains",
            "pending": self._current_pending(),
        }
        self._persist()
        return {
            "ok": True,
            "status": "success",
            "summary": summary,
            "inventory_file": str(inv_path),
            "manifest": str(self.manifest_path),
            "asset_count": len(rows),
            "pending": self._current_pending(),
        }

    def _materialized_assets(self) -> list[dict[str, Any]]:
        if not self._sources_result:
            return []
        artifacts = self._sources_result.get("artifacts")
        if not isinstance(artifacts, Mapping) or not artifacts.get("manifest"):
            return []
        mpath = Path(str(artifacts["manifest"])).expanduser()
        if not mpath.is_file():
            return []
        rows = json.loads(mpath.read_text(encoding="utf-8")).get("assets", ())
        result = []
        for raw in rows:
            if not isinstance(raw, Mapping):
                continue
            row = dict(raw)
            parent = self._assets.get(
                str(
                    row.get("parent_asset_id")
                    or row.get("container_asset_id")
                    or row.get("asset_id")
                    or ""
                ),
                {},
            )
            row["original_article"] = dict(parent.get("original_article") or {})
            row["task_scope"] = self.task_scope
            result.append(row)
        return result

    def _run_sources(self, args: Mapping[str, Any]) -> dict[str, Any]:
        if self._inventory_file is None or not self._inventory_file.is_file():
            raise AcquisitionToolError(
                "run_sources requires inventory_article first", code="inventory_required"
            )
        out_dir = (
            self.state_root
            / "sources"
            / f"run-{len(list((self.state_root / 'sources').glob('run-*'))) + 1:03d}"
        )
        seconds = min(
            self.timeout_seconds, max(1.0, float(args.get("timeout_seconds", self.timeout_seconds)))
        )
        mod_input = ModuleInput(
            Scope(self.task_scope, asset_ids=tuple(self._assets)),
            {"asset_inventory": self._inventory_file},
            out_dir,
            Budget(max_requests=1, max_turns=1, wall_seconds=seconds, max_output_tokens=1024),
        )
        result = run_sources(mod_input)
        self._sources_result = {
            "status": result.status,
            "artifacts": dict(result.artifacts),
            "unresolved": list(result.unresolved),
            "completed_items": result.completed_items,
            "total_items": result.total_items,
        }
        materialized = {
            row["asset_id"]: row for row in self._materialized_assets() if row.get("asset_id")
        }
        units_path = Path(result.artifacts["units"])
        units = [
            json.loads(line)
            for line in units_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        for unit in units:
            asset = materialized.get(str(unit.get("asset_id") or ""), {})
            original = dict(asset.get("original_article") or {})
            unit["article_id"] = self.task_scope
            unit["task_scope"] = self.task_scope
            unit["original_article"] = original
            unit["locator"] = {
                **dict(unit.get("locator") or {}),
                "article_id": self.task_scope,
                "task_scope": self.task_scope,
                "original_article": original,
            }
            if unit.get("unit_id"):
                self._units[str(unit["unit_id"])] = unit
        _write_jsonl(units_path, units)
        self._persist()
        return {
            "ok": True,
            "status": result.status,
            "artifacts": dict(result.artifacts),
            "unresolved": list(result.unresolved),
            "unit_count": len(units),
            "pending": self._current_pending(),
        }

    def _current_pending(self) -> list[dict[str, Any]]:
        if self._assessment.get("status") == "complete":
            return []
        if not self._assets and not self._searches:
            return [
                {
                    "kind": "article_scope",
                    "next_tool": "search_literature",
                    "reason": "no assets or searches recorded yet",
                }
            ]
        return []

    def _assess_acquisition(self, args: Mapping[str, Any]) -> dict[str, Any]:
        disposition = _first_text(args.get("disposition")) or "complete"
        reason = _first_text(args.get("reason")) or "acquisition assessed"
        status = "complete" if disposition in {"complete", "no_relevant_data"} else "in_progress"
        self._assessment = {
            "status": status,
            "disposition": disposition,
            "reason": reason,
            "pending": [],
        }
        self._persist()
        return {"ok": True, **self._assessment}

    def _acquisition_status(self, _args: Mapping[str, Any]) -> dict[str, Any]:
        return self.acquisition_directory()

    def acquisition_directory(self) -> dict[str, Any]:
        return {
            "ok": True,
            "task_scope": self.task_scope,
            "provider": type(self.provider).__name__,
            "article_count": len(self._articles),
            "asset_count": len(self._assets),
            "unit_count": len(self._units),
            "assets": [
                {
                    "asset_id": row.get("asset_id"),
                    "content_role": row.get("content_role"),
                    "source_format": row.get("source_format"),
                    "bytes": row.get("bytes"),
                    "original_article_id": _stable_id(row.get("original_article") or {}),
                }
                for row in list(self._assets.values())[: self._DIRECTORY_ASSET_PAGE_SIZE]
            ],
            "assessment": dict(self._assessment),
            "pending": self._current_pending(),
        }

    def check_article_outcome(
        self, article_id: str, *, outcome: str = "unavailable"
    ) -> dict[str, Any]:
        has_body = any(
            _stable_id(a.get("original_article") or {}) == article_id
            and a.get("fulltext_available")
            for a in self._assets.values()
        )
        return {
            "allowed": True,
            "outcome": "acquired" if has_body else outcome,
            "article_id": article_id,
            "violation": None,
            "next_actions": [],
            "state": "acquired" if has_body else "unavailable",
        }

    def acquisition_route_status(self) -> dict[str, Any]:
        return {
            "provider": type(self.provider).__name__,
            "articles": {aid: self.check_article_outcome(aid) for aid in self._candidate_articles},
        }

    def _register_structured_channel_records(
        self,
        *,
        channel_tag: str,
        unit_label: str,
        records: Sequence[Mapping[str, Any]],
    ) -> int:
        target = self.agent
        if target is None or not hasattr(target, "state") or not records:
            return 0
        observed = target.state.setdefault("observed", {})
        saved_records = target.state.setdefault("records", {})
        unit_id = f"unit::{channel_tag}::{_safe_name(unit_label, default='batch')}"
        if unit_id not in observed:
            observed[unit_id] = {
                "evidence_id": unit_id,
                "unit_id": unit_id,
                "article_id": self.task_scope,
                "unit_type": "structured_channel_table",
                "locator": {"channel": channel_tag, "source": unit_label},
                "text": f"Deterministic {channel_tag} ingestion ({len(records)} records) from {unit_label}",
            }
        added = 0
        for idx, rec in enumerate(records, start=1):
            fields = dict(rec.get("fields") or {})
            loc = rec.get("source_locator") or {}
            loc_file = _safe_name(loc.get("file") or loc.get("database") or "src", limit=48)
            loc_row = loc.get("physical_row") or "-".join(
                str(r) for r in (loc.get("physical_rows") or [idx])
            )
            obs_id = (
                f"{self.task_scope}::{channel_tag}::{_safe_name(unit_label)}::{loc_file}::{loc_row}"
            )
            if obs_id in saved_records:
                continue
            saved_records[obs_id] = {
                "observation_id": obs_id,
                "record_id": obs_id,
                "channel": channel_tag,
                "fields": fields,
                "evidence_ids": [unit_id],
                "source_locator": dict(rec.get("source_locator") or {}),
                "source": {
                    "evidence_ids": [unit_id],
                    "channel": channel_tag,
                    "parent_doi": rec.get("parent_doi"),
                    "parent_pmid": rec.get("parent_pmid"),
                    "database": rec.get("database"),
                    "repository_url": rec.get("repository_url"),
                },
            }
            added += 1
        save_fn = getattr(target, "save", None)
        if callable(save_fn):
            save_fn()
        return added

    def _query_public_databases(self, args: Mapping[str, Any]) -> dict[str, Any]:
        from pipeline.curator_agent.public_db_channel import PublicDatabaseChannel

        channel = PublicDatabaseChannel(run_root=self.root)
        summary = channel.query(args)
        registered = 0
        if bool(args.get("register_to_session", True)) and summary.get("records_path"):
            p = Path(str(summary["records_path"]))
            if p.is_file():
                rows = [
                    json.loads(line)
                    for line in p.read_text(encoding="utf-8").splitlines()
                    if line.strip()
                ]
                registered = self._register_structured_channel_records(
                    channel_tag="public_database",
                    unit_label="+".join(summary.get("databases_requested") or ["public_db"]),
                    records=rows,
                )
        summary["registered_to_session_count"] = registered
        self.state_root.mkdir(parents=True, exist_ok=True)
        return summary

    def _discover_external_repositories(self, args: Mapping[str, Any]) -> dict[str, Any]:
        from pipeline.curator_agent.external_repo_channel import ExternalRepositoryChannel

        article_texts: list[str] = []
        default_doi, default_pmid = "", ""
        if self.agent is not None and hasattr(self.agent, "state"):
            for obs in (self.agent.state.get("observed") or {}).values():
                if isinstance(obs, Mapping) and obs.get("text"):
                    article_texts.append(str(obs["text"]))
        for art in self._articles.values():
            if not default_doi and art.get("doi"):
                default_doi = str(art["doi"])
            if not default_pmid and art.get("pmid"):
                default_pmid = str(art["pmid"])
        channel = ExternalRepositoryChannel(run_root=self.root)
        return channel.discover(
            args,
            article_texts=article_texts,
            default_parent_doi=default_doi,
            default_parent_pmid=default_pmid,
        )

    def _inspect_external_repository(self, args: Mapping[str, Any]) -> dict[str, Any]:
        from pipeline.curator_agent.external_repo_channel import ExternalRepositoryChannel

        channel = ExternalRepositoryChannel(run_root=self.root)
        return channel.inspect(args)

    def _parse_external_repository(self, args: Mapping[str, Any]) -> dict[str, Any]:
        from pipeline.curator_agent.external_repo_channel import ExternalRepositoryChannel

        channel = ExternalRepositoryChannel(run_root=self.root)
        result = channel.parse(args)
        registered = 0
        if (
            result.get("mode") == "extract"
            and bool(args.get("register_to_session", True))
            and result.get("records_path")
        ):
            p = Path(str(result["records_path"]))
            if p.is_file():
                rows = [
                    json.loads(line)
                    for line in p.read_text(encoding="utf-8").splitlines()
                    if line.strip()
                ]
                registered = self._register_structured_channel_records(
                    channel_tag="external_repository",
                    unit_label=str(result.get("repo_id") or "external_repo"),
                    records=rows,
                )
        result["registered_to_session_count"] = registered
        return result

    def _definitions(self) -> list[dict[str, Any]]:
        raw_defs = [
            (
                "search_literature",
                "Search public bibliographic indexes (PubMed, Europe PMC, OpenAlex, Crossref, Semantic Scholar) and merge preprint/published records.",
                {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string"},
                        "sources": {"type": "array", "items": {"type": "string"}},
                        "limit": {"type": "integer"},
                        "retstart": {"type": "integer"},
                        "year_from": {"type": "integer"},
                        "year_to": {"type": "integer"},
                    },
                    "required": ["query"],
                },
            ),
            (
                "download_asset",
                "Fetch an open-access full-text XML/PDF or supplementary asset via the configured DocumentAcquisitionProvider. Subscription publisher URLs require user-supplied local files or a licensed custom provider.",
                {
                    "type": "object",
                    "properties": {
                        "url": {"type": "string"},
                        "candidate_key": {"type": "string"},
                        "role": {"type": "string"},
                        "filename": {"type": "string"},
                    },
                    "required": ["url"],
                },
            ),
            (
                "inventory_article",
                "Inventory registered local and open-access assets prior to source materialization.",
                {
                    "type": "object",
                    "properties": {"expand_archives": {"type": "boolean"}},
                },
            ),
            (
                "run_sources",
                "Materialize inventoried text, figure, and native spreadsheet units.",
                {"type": "object", "properties": {}},
            ),
            (
                "assess_acquisition",
                "Record completion or remaining gaps for the acquisition stage.",
                {
                    "type": "object",
                    "properties": {
                        "disposition": {"type": "string"},
                        "reason": {"type": "string"},
                    },
                    "required": ["reason"],
                },
            ),
            (
                "acquisition_status",
                "Inspect registered articles, assets, materialized units, and provider status.",
                {"type": "object", "properties": {}},
            ),
            (
                "query_public_databases",
                "Query and standardize records from public TCR-pMHC databases (IEDB, VDJdb, McPAS-TCR).",
                {
                    "type": "object",
                    "properties": {
                        "databases": {"type": "array", "items": {"type": "string"}},
                        "local_snapshot_dir": {"type": "string"},
                        "limit_per_db": {"type": "integer"},
                    },
                },
            ),
            (
                "discover_external_repositories",
                "Extract Zenodo, GitHub, NCBI GEO, and Figshare dataset links from article text.",
                {
                    "type": "object",
                    "properties": {"text": {"type": "string"}, "parent_doi": {"type": "string"}},
                },
            ),
            (
                "inspect_external_repository",
                "Inspect tabular files in an article-linked external repository.",
                {
                    "type": "object",
                    "properties": {
                        "repo_id": {"type": "string"},
                        "local_path": {"type": "string"},
                        "url": {"type": "string"},
                        "parent_doi": {"type": "string"},
                    },
                },
            ),
            (
                "parse_external_repository",
                "Profile or deterministically extract TCR-pMHC rows from an external repository.",
                {
                    "type": "object",
                    "properties": {
                        "repo_id": {"type": "string"},
                        "mode": {"type": "string", "enum": ["profile", "extract"]},
                        "files": {"type": "array", "items": {"type": "string"}},
                    },
                    "required": ["repo_id", "mode"],
                },
            ),
        ]
        return [
            _tool(name, desc, params.get("properties", {}), params.get("required", ()))
            for name, desc, params in raw_defs
        ]

    def call(self, name: str, args: Mapping[str, Any] | None = None) -> dict[str, Any]:
        if name not in self._TOOL_NAMES:
            raise ValueError(f"unknown acquisition tool: {name}")
        arguments = dict(args or {})
        handlers = {
            "search_literature": self._search_literature,
            "download_asset": self._download_asset,
            "inventory_article": self._inventory_article,
            "run_sources": self._run_sources,
            "assess_acquisition": self._assess_acquisition,
            "acquisition_status": self._acquisition_status,
            "query_public_databases": self._query_public_databases,
            "discover_external_repositories": self._discover_external_repositories,
            "inspect_external_repository": self._inspect_external_repository,
            "parse_external_repository": self._parse_external_repository,
        }
        try:
            result = _json_safe(handlers[name](arguments))
        except (
            AcquisitionToolError,
            OSError,
            ValueError,
            KeyError,
            TypeError,
            RuntimeError,
        ) as exc:
            code = getattr(exc, "code", "tool_error")
            result = {
                "ok": False,
                "status": "error",
                "tool": name,
                "error": {"code": code, "type": type(exc).__name__, "message": str(exc)},
                "pending": self._current_pending(),
            }
        if self.task_contract is not None and self.task_contract.task is CuratorTask.RECOMMENDATION:
            result = sanitize_acquisition_payload(result, navigation_only=True)
        return result

    def restore(self, agent: Any | None = None) -> dict[str, Any]:
        target = agent or self.agent
        manifest = dict(getattr(target, "manifest", {}) or {})
        manifest["article_id"] = self.task_scope
        manifest["article"] = {"article_id": self.task_scope}
        existing = {
            (str(item.get("asset_id") or ""), item.get("member_path"))
            for item in manifest.get("assets", ())
            if isinstance(item, Mapping)
        }
        merged_assets = [
            dict(item) for item in manifest.get("assets", ()) if isinstance(item, Mapping)
        ]
        for asset in [*self._assets.values(), *self._materialized_assets()]:
            key = (str(asset.get("asset_id") or ""), asset.get("member_path"))
            if key not in existing:
                merged_assets.append(dict(asset))
                existing.add(key)
        manifest["assets"] = merged_assets
        manifest.setdefault("asset_roots", [{"root_id": "acquisition", "path": str(self.root)}])
        target.manifest = manifest
        invalidate = getattr(target, "_invalidate_task_asset_rows_cache", None)
        if callable(invalidate):
            invalidate()
        catalog = getattr(target, "catalog", {})
        metadata = {
            str(row.get("asset_id") or ""): row.get("original_article", {}) for row in merged_assets
        }
        for unit_id, unit in self._units.items():
            original = metadata.get(str(unit.get("asset_id") or ""), {})
            if original:
                unit["original_article"] = original
                unit["locator"] = {**dict(unit.get("locator") or {}), "original_article": original}
            catalog[unit_id] = dict(unit)
        target.catalog = catalog
        target.state.setdefault("acquisition", {})
        target.state["acquisition"].update(
            {
                "task_scope": self.task_scope,
                "manifest": str(self.manifest_path),
                "state": str(self.state_path),
                "articles": list(self._articles.values()),
                "assets": list(self._assets.values()),
                "units": list(self._units.values()),
                "assessment": dict(self._assessment),
            }
        )
        target.state["acquisition_assets"] = list(self._assets.values())
        target.state["acquisition_articles"] = list(self._articles.values())
        target.state["acquisition_pending"] = self._current_pending()
        return {
            "article_count": len(self._articles),
            "asset_count": len(self._assets),
            "unit_count": len(self._units),
        }

    def close(self) -> None:
        return None


__all__ = ["AcquisitionToolError", "AcquisitionTools", "MAIN_BODY_SOURCE_FORMATS", "_stable_id"]
