"""Multi-source bibliographic search and canonical study deduplication.

Queries public bibliographic indices (Europe PMC, OpenAlex, Crossref,
Semantic Scholar, and NCBI PubMed) and merges preprints, accepted manuscripts,
corrigenda, and versions of record sharing persistent identifiers (DOI, PMID,
or PMCID) into canonical study entries, prioritizing the version of record.
Exact normalized title, author surname list, and publication year are used as
fallback matching only when persistent identifiers are absent.
"""

from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET
from collections.abc import Callable, Mapping, Sequence
from typing import Any
from urllib.parse import urlencode

from core_engine.curator.sources.article_identity import normalize_title

SUPPORTED_BIBLIOGRAPHIC_SOURCES: tuple[str, ...] = (
    "europe_pmc",
    "openalex",
    "crossref",
    "semantic_scholar",
    "pubmed",
)

DEFAULT_MULTI_SOURCES: tuple[str, ...] = (
    "europe_pmc",
    "openalex",
    "crossref",
    "semantic_scholar",
)

_SOURCE_ALIASES: dict[str, str] = {
    "epmc": "europe_pmc",
    "europepmc": "europe_pmc",
    "europe_pmc": "europe_pmc",
    "europe-pmc": "europe_pmc",
    "pmc": "europe_pmc",
    "oa": "openalex",
    "openalex": "openalex",
    "open_alex": "openalex",
    "cr": "crossref",
    "crossref": "crossref",
    "s2": "semantic_scholar",
    "semanticscholar": "semantic_scholar",
    "semantic_scholar": "semantic_scholar",
    "semantic-scholar": "semantic_scholar",
    "pubmed": "pubmed",
    "ncbi_pubmed": "pubmed",
    "entrez": "pubmed",
}

_PREPRINT_VENUES = (
    "biorxiv",
    "medrxiv",
    "arxiv",
    "chemrxiv",
    "research square",
    "researchsquare",
    "ssrn",
    "preprints",
    "authorea",
)

_CORRIGENDUM_RE = re.compile(
    r"\b(?:corrigendum|erratum|author\s+correction|publisher\s+correction|retraction)\b",
    re.IGNORECASE,
)

_TAG_RE = re.compile(r"<[^>]+>")
_YEAR_RE = re.compile(r"\b(19\d{2}|20\d{2})\b")
_DOI_PREFIX_RE = re.compile(r"^https?://(?:dx\.)?doi\.org/", re.IGNORECASE)


RequestBytesFn = Callable[[str, float, str, int], tuple[bytes, str]]


def normalize_doi(value: Any) -> str:
    text = str(value or "").strip()
    if not text:
        return ""
    text = _DOI_PREFIX_RE.sub("", text).strip().rstrip(".")
    if text.lower().startswith("doi:"):
        text = text[4:].strip()
    return text.lower() if text.startswith("10.") and "/" in text else ""


def normalize_pmid(value: Any) -> str:
    text = str(value or "").strip()
    if text.upper().startswith("PMID:"):
        text = text[5:].strip()
    if "pubmed.ncbi.nlm.nih.gov/" in text:
        text = text.rstrip("/").rsplit("/", 1)[-1]
    return text if text.isdigit() else ""


def normalize_pmcid(value: Any) -> str:
    text = str(value or "").strip().upper()
    if text.startswith("PMCID:"):
        text = text[6:].strip()
    if text and text.isdigit():
        text = "PMC" + text
    return text if text.startswith("PMC") and text[3:].isdigit() else ""


def resolve_requested_sources(raw_sources: Any) -> list[str]:
    """Normalize caller-supplied bibliographic source list."""
    if raw_sources is None:
        return []
    if isinstance(raw_sources, str):
        items = [part.strip() for part in raw_sources.split(",") if part.strip()]
    elif isinstance(raw_sources, Sequence):
        items = [str(item).strip() for item in raw_sources if str(item or "").strip()]
    else:
        raise ValueError("sources must be a list of bibliographic index names")
    resolved: list[str] = []
    for item in items:
        lowered = item.casefold()
        if lowered == "all":
            for default_src in DEFAULT_MULTI_SOURCES:
                if default_src not in resolved:
                    resolved.append(default_src)
            continue
        mapped = _SOURCE_ALIASES.get(lowered)
        if not mapped:
            raise ValueError(
                f"unsupported bibliographic source {item!r}; choose from "
                + ", ".join([*SUPPORTED_BIBLIOGRAPHIC_SOURCES, "all"])
            )
        if mapped not in resolved:
            resolved.append(mapped)
    return resolved


def _strip_markup(text: Any) -> str:
    cleaned = _TAG_RE.sub(" ", str(text or ""))
    return re.sub(r"\s+", " ", cleaned).strip()


def _extract_year(value: Any) -> str:
    match = _YEAR_RE.search(str(value or ""))
    return match.group(1) if match else ""


def _author_surnames_key(authors: Any) -> str:
    """Build deterministic lowercase author-list key for fallback matching."""
    tokens: list[str] = []
    if isinstance(authors, str):
        parts = [p.strip() for p in re.split(r"[;,]| and ", authors) if p.strip()]
        for part in parts:
            words = [re.sub(r"[^a-z]", "", w.casefold()) for w in part.split()]
            words = [w for w in words if len(w) >= 2]
            if words:
                tokens.append(words[0] if "," in part else words[-1])
    elif isinstance(authors, Mapping):
        inner = authors.get("author")
        if isinstance(inner, Sequence) and not isinstance(inner, str):
            return _author_surnames_key(inner)
    elif isinstance(authors, Sequence):
        for entry in authors:
            if isinstance(entry, str):
                words = [re.sub(r"[^a-z]", "", w.casefold()) for w in entry.split()]
                words = [w for w in words if len(w) >= 2]
                if words:
                    tokens.append(words[-1])
            elif isinstance(entry, Mapping):
                family = (
                    entry.get("lastName")
                    or entry.get("family")
                    or entry.get("surname")
                    or entry.get("author", {}).get("display_name")
                    or entry.get("name")
                    or ""
                )
                words = [re.sub(r"[^a-z]", "", w.casefold()) for w in str(family).split()]
                words = [w for w in words if len(w) >= 2]
                if words:
                    tokens.append(
                        words[-1]
                        if " " in str(family).strip()
                        and not entry.get("family")
                        and not entry.get("lastName")
                        else words[0]
                    )
    return "|".join(tokens)


def classify_publication_version(record: Mapping[str, Any]) -> str:
    """Classify a record as version_of_record, accepted_manuscript, corrigendum, or preprint."""
    title = str(record.get("title") or "")
    journal = str(record.get("journal") or "").casefold()
    pub_type = str(record.get("publication_type") or "").casefold()
    doi = normalize_doi(record.get("doi"))

    if _CORRIGENDUM_RE.search(title) or "erratum" in pub_type or "correction" in pub_type:
        return "corrigendum"
    if (
        pub_type in {"posted-content", "preprint"}
        or any(v in journal for v in _PREPRINT_VENUES)
        or doi.startswith(("10.1101/", "10.21203/", "10.48550/arxiv."))
    ):
        return "preprint"
    if "accepted" in pub_type or "early-access" in pub_type:
        return "accepted_manuscript"
    return "version_of_record"


_VERSION_PRIORITY = {
    "version_of_record": 4,
    "accepted_manuscript": 3,
    "preprint": 2,
    "corrigendum": 1,
}


def _reconstruct_openalex_abstract(inverted_index: Any) -> str:
    if not isinstance(inverted_index, Mapping) or not inverted_index:
        return ""
    positions: dict[int, str] = {}
    for token, indices in inverted_index.items():
        if not isinstance(indices, Sequence):
            continue
        for idx in indices:
            if isinstance(idx, int) and idx >= 0:
                positions[idx] = str(token)
    if not positions:
        return ""
    return " ".join(positions[i] for i in sorted(positions))


def search_openalex(
    *,
    query: str,
    limit: int,
    retstart: int,
    request_bytes: RequestBytesFn,
    timeout: float,
    year_from: int | None = None,
    year_to: int | None = None,
) -> tuple[int, list[dict[str, Any]]]:
    page = (retstart // max(1, limit)) + 1
    params: dict[str, Any] = {
        "search": query,
        "per-page": min(max(1, limit), 100),
        "page": page,
    }
    filters: list[str] = []
    if year_from is not None:
        filters.append(f"from_publication_date:{int(year_from)}-01-01")
    if year_to is not None:
        filters.append(f"to_publication_date:{int(year_to)}-12-31")
    if filters:
        params["filter"] = ",".join(filters)
    url = "https://api.openalex.org/works?" + urlencode(params)
    payload_bytes, _ = request_bytes(url, timeout, "application/json", 8 * 1024 * 1024)
    payload = json.loads(payload_bytes.decode("utf-8"))
    total = int((payload.get("meta") or {}).get("count") or 0)
    articles: list[dict[str, Any]] = []
    for raw in payload.get("results") or []:
        if not isinstance(raw, Mapping):
            continue
        ids = raw.get("ids") if isinstance(raw.get("ids"), Mapping) else {}
        doi = normalize_doi(raw.get("doi") or ids.get("doi"))
        pmid = normalize_pmid(ids.get("pmid"))
        pmcid = normalize_pmcid(ids.get("pmcid"))
        openalex_id = str(raw.get("id") or "").rstrip("/").rsplit("/", 1)[-1]
        stable_id = (
            (f"PMID:{pmid}" if pmid else "")
            or (f"PMCID:{pmcid}" if pmcid else "")
            or (f"DOI:{doi}" if doi else "")
            or (f"OPENALEX:{openalex_id}" if openalex_id else "")
        )
        if not stable_id:
            continue
        primary_loc = (
            raw.get("primary_location") if isinstance(raw.get("primary_location"), Mapping) else {}
        )
        source_info = (
            primary_loc.get("source") if isinstance(primary_loc.get("source"), Mapping) else {}
        )
        oa_info = raw.get("open_access") if isinstance(raw.get("open_access"), Mapping) else {}
        links: list[str] = []
        for candidate_url in (
            oa_info.get("oa_url"),
            primary_loc.get("pdf_url"),
            primary_loc.get("landing_page_url"),
            f"https://doi.org/{doi}" if doi else "",
        ):
            if candidate_url and str(candidate_url).startswith(("http://", "https://")):
                u = str(candidate_url).strip()
                if u not in links:
                    links.append(u)
        if pmcid:
            for epmc_url in (
                f"https://www.ebi.ac.uk/europepmc/webservices/rest/{pmcid}/fullTextXML",
                f"https://pmc.ncbi.nlm.nih.gov/articles/{pmcid}/pdf/",
            ):
                if epmc_url not in links:
                    links.append(epmc_url)
        authors = [
            str((auth.get("author") or {}).get("display_name") or "").strip()
            for auth in (raw.get("authorships") or [])
            if isinstance(auth, Mapping) and isinstance(auth.get("author"), Mapping)
        ]
        authors = [a for a in authors if a]
        article: dict[str, Any] = {
            "article_id": stable_id,
            "stable_id": stable_id,
            "pmid": pmid or None,
            "pmcid": pmcid or None,
            "doi": doi or None,
            "title": _strip_markup(raw.get("title") or raw.get("display_name")),
            "journal": _strip_markup(source_info.get("display_name")),
            "published": str(
                raw.get("publication_date") or raw.get("publication_year") or ""
            ).strip(),
            "abstract": _reconstruct_openalex_abstract(raw.get("abstract_inverted_index")),
            "authors": authors,
            "publication_type": str(raw.get("type") or ""),
            "source": "openalex",
            "fulltext_links": links,
            "provider_record": {
                "id": raw.get("id"),
                "doi": doi or None,
                "pmid": pmid or None,
                "pmcid": pmcid or None,
                "type": raw.get("type"),
                "publication_date": raw.get("publication_date"),
                "is_oa": oa_info.get("is_oa"),
            },
        }
        article = {k: v for k, v in article.items() if v not in (None, "", [])}
        articles.append(article)
    return total, articles


def search_crossref(
    *,
    query: str,
    limit: int,
    retstart: int,
    request_bytes: RequestBytesFn,
    timeout: float,
    year_from: int | None = None,
    year_to: int | None = None,
) -> tuple[int, list[dict[str, Any]]]:
    params: dict[str, Any] = {
        "query": query,
        "rows": min(max(1, limit), 100),
        "offset": max(0, retstart),
    }
    filters: list[str] = []
    if year_from is not None:
        filters.append(f"from-pub-date:{int(year_from)}-01-01")
    if year_to is not None:
        filters.append(f"until-pub-date:{int(year_to)}-12-31")
    if filters:
        params["filter"] = ",".join(filters)
    url = "https://api.crossref.org/works?" + urlencode(params)
    payload_bytes, _ = request_bytes(url, timeout, "application/json", 8 * 1024 * 1024)
    payload = json.loads(payload_bytes.decode("utf-8"))
    message = payload.get("message") if isinstance(payload.get("message"), Mapping) else {}
    total = int(message.get("total-results") or 0)
    articles: list[dict[str, Any]] = []
    for raw in message.get("items") or []:
        if not isinstance(raw, Mapping):
            continue
        doi = normalize_doi(raw.get("DOI"))
        titles = raw.get("title") or []
        title = _strip_markup(titles[0] if isinstance(titles, list) and titles else "")
        if not doi and not title:
            continue
        stable_id = f"DOI:{doi}" if doi else f"CROSSREF:{normalize_title(title)[:64]}"
        containers = raw.get("container-title") or []
        journal = _strip_markup(
            containers[0]
            if isinstance(containers, list) and containers
            else raw.get("institution", [{}])[0].get("name")
            if isinstance(raw.get("institution"), list) and raw.get("institution")
            else ""
        )
        published = ""
        for date_field in ("published-online", "published-print", "published", "issued", "created"):
            date_obj = raw.get(date_field)
            if isinstance(date_obj, Mapping):
                parts_list = date_obj.get("date-parts")
                if (
                    isinstance(parts_list, list)
                    and parts_list
                    and isinstance(parts_list[0], list)
                    and parts_list[0]
                ):
                    published = "-".join(
                        f"{int(x):02d}" if i > 0 else str(int(x))
                        for i, x in enumerate(parts_list[0][:3])
                    )
                    break
        authors: list[dict[str, str]] = []
        for auth in raw.get("author") or []:
            if isinstance(auth, Mapping):
                given = str(auth.get("given") or "").strip()
                family = str(auth.get("family") or auth.get("name") or "").strip()
                if family or given:
                    authors.append({"given": given, "family": family})
        links: list[str] = []
        for link_item in raw.get("link") or []:
            if isinstance(link_item, Mapping):
                u = str(link_item.get("URL") or "").strip()
                if u.startswith(("http://", "https://")) and u not in links:
                    links.append(u)
        if doi:
            doi_url = f"https://doi.org/{doi}"
            if doi_url not in links:
                links.insert(0, doi_url)
        related_dois: list[str] = []
        relations = raw.get("relation") if isinstance(raw.get("relation"), Mapping) else {}
        for rel_key in (
            "is-preprint-of",
            "has-preprint",
            "is-version-of",
            "has-version",
            "updates",
            "is-updated-by",
        ):
            for rel_item in relations.get(rel_key) or []:
                if (
                    isinstance(rel_item, Mapping)
                    and str(rel_item.get("id-type") or "").lower() == "doi"
                ):
                    rdoi = normalize_doi(rel_item.get("id"))
                    if rdoi and rdoi not in related_dois:
                        related_dois.append(rdoi)
        article: dict[str, Any] = {
            "article_id": stable_id,
            "stable_id": stable_id,
            "doi": doi or None,
            "title": title,
            "journal": journal,
            "published": published,
            "abstract": _strip_markup(raw.get("abstract")),
            "authors": authors,
            "publication_type": str(raw.get("type") or ""),
            "related_dois": related_dois,
            "source": "crossref",
            "fulltext_links": links,
            "provider_record": {
                "DOI": doi or None,
                "type": raw.get("type"),
                "published": published,
                "related_dois": related_dois,
            },
        }
        article = {k: v for k, v in article.items() if v not in (None, "", [])}
        articles.append(article)
    return total, articles


def search_semantic_scholar(
    *,
    query: str,
    limit: int,
    retstart: int,
    request_bytes: RequestBytesFn,
    timeout: float,
    year_from: int | None = None,
    year_to: int | None = None,
) -> tuple[int, list[dict[str, Any]]]:
    params: dict[str, Any] = {
        "query": query,
        "fields": "paperId,externalIds,title,venue,year,publicationDate,authors,abstract,openAccessPdf,publicationTypes",
    }
    if year_from is not None or year_to is not None:
        y_start = str(year_from) if year_from is not None else ""
        y_end = str(year_to) if year_to is not None else ""
        params["year"] = f"{y_start}-{y_end}"
    bulk_url = "https://api.semanticscholar.org/graph/v1/paper/search/bulk?" + urlencode(params)
    payload_bytes, _ = request_bytes(bulk_url, timeout, "application/json", 8 * 1024 * 1024)
    payload = json.loads(payload_bytes.decode("utf-8"))
    total = int(payload.get("total") or 0)
    articles: list[dict[str, Any]] = []
    for raw in (payload.get("data") or [])[retstart : retstart + max(1, limit)]:
        if not isinstance(raw, Mapping):
            continue
        ext = raw.get("externalIds") if isinstance(raw.get("externalIds"), Mapping) else {}
        doi = normalize_doi(ext.get("DOI"))
        pmid = normalize_pmid(ext.get("PubMed"))
        pmcid = normalize_pmcid(ext.get("PubMedCentral"))
        s2_id = str(raw.get("paperId") or "").strip()
        stable_id = (
            (f"PMID:{pmid}" if pmid else "")
            or (f"PMCID:{pmcid}" if pmcid else "")
            or (f"DOI:{doi}" if doi else "")
            or (f"S2:{s2_id}" if s2_id else "")
        )
        if not stable_id:
            continue
        links: list[str] = []
        oa_pdf = raw.get("openAccessPdf") if isinstance(raw.get("openAccessPdf"), Mapping) else {}
        if oa_pdf.get("url") and str(oa_pdf["url"]).startswith(("http://", "https://")):
            links.append(str(oa_pdf["url"]).strip())
        if doi:
            doi_url = f"https://doi.org/{doi}"
            if doi_url not in links:
                links.insert(0, doi_url)
        if pmcid:
            epmc_xml = f"https://www.ebi.ac.uk/europepmc/webservices/rest/{pmcid}/fullTextXML"
            if epmc_xml not in links:
                links.append(epmc_xml)
        pub_types = raw.get("publicationTypes") or []
        pub_type = (
            ",".join(str(x) for x in pub_types)
            if isinstance(pub_types, list)
            else str(pub_types or "")
        )
        authors = [
            str(a.get("name") or "").strip()
            for a in (raw.get("authors") or [])
            if isinstance(a, Mapping) and a.get("name")
        ]
        article: dict[str, Any] = {
            "article_id": stable_id,
            "stable_id": stable_id,
            "pmid": pmid or None,
            "pmcid": pmcid or None,
            "doi": doi or None,
            "title": _strip_markup(raw.get("title")),
            "journal": _strip_markup(raw.get("venue")),
            "published": str(raw.get("publicationDate") or raw.get("year") or "").strip(),
            "abstract": _strip_markup(raw.get("abstract")),
            "authors": authors,
            "publication_type": pub_type,
            "source": "semantic_scholar",
            "fulltext_links": links,
            "provider_record": {
                "paperId": s2_id or None,
                "externalIds": dict(ext),
                "year": raw.get("year"),
                "publicationTypes": pub_types,
            },
        }
        article = {k: v for k, v in article.items() if v not in (None, "", [])}
        articles.append(article)
    return total, articles


def search_pubmed_entrez(
    *,
    query: str,
    limit: int,
    retstart: int,
    request_bytes: RequestBytesFn,
    timeout: float,
) -> tuple[int, list[dict[str, Any]]]:
    params = urlencode(
        {
            "db": "pubmed",
            "term": query,
            "retmode": "json",
            "retmax": min(max(1, limit), 100),
            "retstart": max(0, retstart),
        }
    )
    esearch_url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?" + params
    payload_bytes, _ = request_bytes(esearch_url, timeout, "application/json", 4 * 1024 * 1024)
    payload = json.loads(payload_bytes.decode("utf-8"))
    ids = [str(item) for item in payload["esearchresult"]["idlist"]]
    count = int(payload["esearchresult"].get("count") or 0)
    if not ids:
        return count, []
    fetch_url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?" + urlencode(
        {"db": "pubmed", "id": ",".join(ids), "retmode": "xml"}
    )
    xml_bytes, _ = request_bytes(fetch_url, timeout, "application/xml", 16 * 1024 * 1024)
    root = ET.fromstring(xml_bytes)
    articles: list[dict[str, Any]] = []
    for article_node in root.findall(".//PubmedArticle"):
        pmid_node = article_node.find(".//MedlineCitation/PMID")
        pmid = normalize_pmid(pmid_node.text if pmid_node is not None else "")
        if not pmid:
            continue
        identifiers: dict[str, str] = {"pmid": pmid}
        for node in article_node.findall(".//PubmedData/ArticleIdList/ArticleId"):
            kind = str(node.attrib.get("IdType") or "").lower()
            val = (node.text or "").strip()
            if kind == "doi":
                ndoi = normalize_doi(val)
                if ndoi:
                    identifiers["doi"] = ndoi
            elif kind in {"pmc", "pmcid"}:
                npmc = normalize_pmcid(val)
                if npmc:
                    identifiers["pmcid"] = npmc
        title = _strip_markup("".join(article_node.findtext(".//ArticleTitle") or ""))
        journal = _strip_markup(article_node.findtext(".//Journal/Title") or "")
        year = (
            article_node.findtext(".//JournalIssue/PubDate/Year")
            or article_node.findtext(".//JournalIssue/PubDate/MedlineDate")
            or ""
        ).strip()
        abstract = _strip_markup(
            " ".join(
                "".join(node.itertext())
                for node in article_node.findall(".//Abstract/AbstractText")
            )
        )
        authors: list[str] = []
        for auth_node in article_node.findall(".//AuthorList/Author"):
            last = (auth_node.findtext("LastName") or "").strip()
            fore = (auth_node.findtext("ForeName") or "").strip()
            if last or fore:
                authors.append(f"{fore} {last}".strip())
        links = [f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/"]
        if identifiers.get("pmcid"):
            pmcid = identifiers["pmcid"]
            links.extend(
                [
                    f"https://europepmc.org/articles/{pmcid}",
                    f"https://www.ebi.ac.uk/europepmc/webservices/rest/{pmcid}/fullTextXML",
                    f"https://pmc.ncbi.nlm.nih.gov/articles/{pmcid}/",
                    f"https://pmc.ncbi.nlm.nih.gov/articles/{pmcid}/pdf/",
                ]
            )
        if identifiers.get("doi"):
            links.insert(0, "https://doi.org/" + identifiers["doi"])
        entry: dict[str, Any] = {
            "article_id": f"PMID:{pmid}",
            "stable_id": f"PMID:{pmid}",
            **identifiers,
            "title": title,
            "journal": journal,
            "published": year,
            "abstract": abstract,
            "authors": authors,
            "source": "ncbi_pubmed",
            "fulltext_links": links,
        }
        entry = {k: v for k, v in entry.items() if v not in (None, "", [])}
        articles.append(entry)
    return count, articles


def merge_canonical_studies(articles: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Merge preprints, accepted manuscripts, corrigenda, and versions of record.

    Grouping rules:
    1. Records sharing any persistent identifier (DOI, PMID, PMCID, or explicit
       preprint-to-VoR relation DOI) are merged into a single canonical study,
       prioritizing the version of record when accessible.
    2. Exact normalized title + author surname list + publication year is used
       for fallback matching strictly when BOTH records lack persistent identifiers.
    """
    n = len(articles)
    if n <= 1:
        return [dict(a) for a in articles]

    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i: int, j: int) -> None:
        ri, rj = find(i), find(j)
        if ri != rj:
            # Keep the smaller index as root to preserve discovery rank order
            if ri < rj:
                parent[rj] = ri
            else:
                parent[ri] = rj

    id_owner: dict[str, int] = {}
    fallback_owner: dict[tuple[str, str, str], int] = {}

    for idx, raw in enumerate(articles):
        doi = normalize_doi(raw.get("doi"))
        pmid = normalize_pmid(raw.get("pmid"))
        pmcid = normalize_pmcid(raw.get("pmcid"))
        related = [normalize_doi(r) for r in (raw.get("related_dois") or ()) if normalize_doi(r)]
        persistent_keys: list[str] = []
        if doi:
            persistent_keys.append(f"doi:{doi}")
        if pmid:
            persistent_keys.append(f"pmid:{pmid}")
        if pmcid:
            persistent_keys.append(f"pmcid:{pmcid}")
        for rdoi in related:
            persistent_keys.append(f"doi:{rdoi}")

        if persistent_keys:
            for key in persistent_keys:
                if key in id_owner:
                    union(id_owner[key], idx)
                else:
                    id_owner[key] = idx
        else:
            norm_title = normalize_title(raw.get("title"))
            auth_key = _author_surnames_key(raw.get("authors"))
            year_key = _extract_year(raw.get("published"))
            if norm_title and auth_key and year_key:
                fb_key = (norm_title, auth_key, year_key)
                if fb_key in fallback_owner:
                    union(fallback_owner[fb_key], idx)
                else:
                    fallback_owner[fb_key] = idx

    clusters: dict[int, list[dict[str, Any]]] = {}
    for idx, raw in enumerate(articles):
        clusters.setdefault(find(idx), []).append(dict(raw))

    merged_list: list[dict[str, Any]] = []
    for root_idx in sorted(clusters):
        members = clusters[root_idx]
        if len(members) == 1:
            merged_list.append(members[0])
            continue

        def rank_member(item: Mapping[str, Any]) -> tuple[int, int, int, int]:
            vclass = classify_publication_version(item)
            has_pmcid = 1 if normalize_pmcid(item.get("pmcid")) else 0
            has_pmid = 1 if normalize_pmid(item.get("pmid")) else 0
            has_abstract = 1 if item.get("abstract") else 0
            return (_VERSION_PRIORITY.get(vclass, 0), has_pmcid, has_pmid, has_abstract)

        ordered = sorted(members, key=rank_member, reverse=True)
        primary = dict(ordered[0])

        # Consolidate persistent identifiers preferring primary (version of record)
        for member in ordered[1:]:
            for field in (
                "pmid",
                "pmcid",
                "doi",
                "title",
                "journal",
                "published",
                "abstract",
                "authors",
            ):
                if not primary.get(field) and member.get(field):
                    primary[field] = member[field]

        pmid = normalize_pmid(primary.get("pmid"))
        pmcid = normalize_pmcid(primary.get("pmcid"))
        doi = normalize_doi(primary.get("doi"))
        canonical_id = (
            (f"PMID:{pmid}" if pmid else "")
            or (f"PMCID:{pmcid}" if pmcid else "")
            or (f"DOI:{doi}" if doi else "")
            or str(primary.get("stable_id") or primary.get("article_id") or "")
        )
        primary["stable_id"] = canonical_id
        primary["article_id"] = canonical_id

        combined_links: list[str] = []
        merged_sources: list[str] = []
        version_records: list[dict[str, Any]] = []
        for member in ordered:
            src = str(member.get("source") or "").strip()
            if src and src not in merged_sources:
                merged_sources.append(src)
            for link in member.get("fulltext_links") or ():
                if link and str(link) not in combined_links:
                    combined_links.append(str(link))
            version_records.append(
                {
                    "version_class": classify_publication_version(member),
                    "source": src,
                    "doi": normalize_doi(member.get("doi")) or None,
                    "pmid": normalize_pmid(member.get("pmid")) or None,
                    "pmcid": normalize_pmcid(member.get("pmcid")) or None,
                    "journal": member.get("journal"),
                    "published": member.get("published"),
                }
            )
        if combined_links:
            primary["fulltext_links"] = combined_links
        primary["merged_sources"] = merged_sources
        primary["merged_versions"] = version_records
        merged_list.append(primary)

    return merged_list
