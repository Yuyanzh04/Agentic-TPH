"""Pluggable document-acquisition interface and open-access default provider.

Copyright, Licensing, and Publisher Terms-of-Service Notice
-----------------------------------------------------------
Agentic-TPH retrieves bibliographic metadata from public scholarly indexes
(Europe PMC, PubMed, OpenAlex, Crossref, and Semantic Scholar), open-access
full-text XML/PDF and supplementary files from Europe PMC, and datasets from
public scientific repositories (Zenodo, GitHub, NCBI GEO, Figshare, Dryad,
IEDB, VDJdb, and McPAS-TCR), or ingests local files supplied directly by the
user (`--input-files` / `--existing-inputs`).

Automated scraping, paywall circumvention, or credentialed retrieval of
subscription publisher content is NOT included in this repository. Users who
wish to retrieve subscription or publisher-hosted articles programmatically
must supply their own `DocumentAcquisitionProvider` implementation (configured
via `CURATOR_DOCUMENT_PROVIDER=package.module:factory`) backed by institutional
or publisher-authorized APIs (such as licensed Text and Data Mining endpoints)
in strict compliance with applicable copyright law, institutional agreements,
and each publisher's Terms of Service.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import importlib
import mimetypes
import os
from pathlib import Path
import re
from typing import Any, Mapping, Protocol, runtime_checkable
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

COPYRIGHT_PROVIDER_NOTICE = (
    "Subscription or publisher-hosted full text is not fetched by the built-in open-access "
    "provider. Supply local files obtained under legitimate access (--input-files or "
    "--existing-inputs) or configure a custom licensed DocumentAcquisitionProvider via "
    "CURATOR_DOCUMENT_PROVIDER in compliance with publisher copyright and Terms of Service."
)

ALLOWED_OPEN_ACCESS_HOST_SUFFIXES: tuple[str, ...] = (
    "ebi.ac.uk",
    "ncbi.nlm.nih.gov",
    "zenodo.org",
    "figshare.com",
    "ndownloader.figshare.com",
    "datadryad.org",
    "api.github.com",
    "iedb.org",
    "vdjdb.cdr3.net",
    "weizmann.ac.il",
    "rcsb.org",
)

_SAFE_NAME = re.compile(r"[^A-Za-z0-9._-]+")
_EXT_BY_TYPE = {
    "application/pdf": ".pdf",
    "application/xml": ".xml",
    "application/jats+xml": ".xml",
    "text/xml": ".xml",
    "text/html": ".html",
    "application/xhtml+xml": ".xhtml",
    "application/json": ".json",
    "text/csv": ".csv",
    "text/tab-separated-values": ".tsv",
    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet": ".xlsx",
    "application/vnd.ms-excel": ".xls",
    "application/zip": ".zip",
    "application/gzip": ".gz",
}


def is_open_access_url(url: str) -> bool:
    """Return True only when `url` targets an allowlisted open-access or public repository host."""
    try:
        parsed = urlsplit(str(url or "").strip())
    except ValueError:
        return False
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        return False
    host = parsed.hostname.lower().rstrip(".")
    return any(
        host == suffix or host.endswith("." + suffix)
        for suffix in ALLOWED_OPEN_ACCESS_HOST_SUFFIXES
    )


@dataclass(frozen=True)
class DocumentFetchRequest:
    """Normalized request passed to a `DocumentAcquisitionProvider`."""

    url: str
    destination_dir: Path
    article_id: str = ""
    doi: str | None = None
    pmid: str | None = None
    pmcid: str | None = None
    role: str = "article_fulltext"
    filename_hint: str = ""
    max_bytes: int = 256 * 1024 * 1024
    timeout_seconds: float = 30.0
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class DocumentFetchResult:
    """Structured outcome returned by a `DocumentAcquisitionProvider`."""

    ok: bool
    status: str
    source_url: str
    final_url: str = ""
    path: Path | None = None
    content_type: str = ""
    byte_length: int = 0
    sha256: str = ""
    route: str = "open_access_http"
    reason: str = ""
    http_status: int | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "status": self.status,
            "source_url": self.source_url,
            "final_url": self.final_url or self.source_url,
            "path": str(self.path) if self.path is not None else None,
            "content_type": self.content_type,
            "bytes": self.byte_length,
            "sha256": self.sha256,
            "route": self.route,
            "reason": self.reason,
            "http_status": self.http_status,
            "metadata": dict(self.metadata),
        }


@runtime_checkable
class DocumentAcquisitionProvider(Protocol):
    """Protocol for compliant article and supplementary document retrieval.

    Implementations may wrap institutional or publisher-licensed TDM APIs
    configured by the user under valid licensing terms.
    """

    def fetch_document(self, request: DocumentFetchRequest) -> DocumentFetchResult:
        """Fetch `request.url` into `request.destination_dir` or return a structured refusal."""


class OpenAccessDocumentProvider:
    """Default open-source provider restricted to public open-access repositories.

    Refuses commercial or subscription publisher hosts with
    `status="PROVIDER_NOT_CONFIGURED"` and `COPYRIGHT_PROVIDER_NOTICE` rather
    than attempting unauthenticated scraping or session reuse.
    """

    user_agent = "Agentic-TPH/1.0 (+https://github.com/Yuyanzh04/Agentic-TPH)"

    def fetch_document(self, request: DocumentFetchRequest) -> DocumentFetchResult:
        url = str(request.url or "").strip()
        if not url:
            return DocumentFetchResult(
                ok=False,
                status="INVALID_URL",
                source_url="",
                route="open_access_http",
                reason="Request URL is empty.",
            )
        if not is_open_access_url(url):
            return DocumentFetchResult(
                ok=False,
                status="PROVIDER_NOT_CONFIGURED",
                source_url=url,
                route="provider_boundary",
                reason=COPYRIGHT_PROVIDER_NOTICE,
            )

        dest_dir = Path(request.destination_dir).expanduser().resolve()
        dest_dir.mkdir(parents=True, exist_ok=True)
        req = Request(
            url,
            headers={
                "User-Agent": self.user_agent,
                "Accept": "application/xml,application/jats+xml,application/pdf,text/csv,text/tab-separated-values,application/octet-stream,*/*;q=0.5",
            },
        )
        try:
            with urlopen(req, timeout=max(1.0, float(request.timeout_seconds))) as resp:
                status_code = int(getattr(resp, "status", 200) or 200)
                final_url = str(getattr(resp, "url", url) or url)
                raw_ctype = str(resp.headers.get("Content-Type", "") or "")
                ctype = raw_ctype.split(";", 1)[0].strip().lower()
                chunks: list[bytes] = []
                total = 0
                digest = hashlib.sha256()
                while True:
                    chunk = resp.read(65536)
                    if not chunk:
                        break
                    total += len(chunk)
                    if total > request.max_bytes:
                        return DocumentFetchResult(
                            ok=False,
                            status="ASSET_TOO_LARGE",
                            source_url=url,
                            final_url=final_url,
                            content_type=ctype,
                            byte_length=total,
                            route="open_access_http",
                            http_status=status_code,
                            reason=f"Response exceeded max_bytes ({request.max_bytes}).",
                        )
                    digest.update(chunk)
                    chunks.append(chunk)
                body = b"".join(chunks)
        except HTTPError as exc:
            return DocumentFetchResult(
                ok=False,
                status="HTTP_ERROR",
                source_url=url,
                route="open_access_http",
                http_status=int(exc.code),
                reason=f"HTTP {exc.code}: {exc.reason}",
            )
        except (URLError, TimeoutError, OSError) as exc:
            return DocumentFetchResult(
                ok=False,
                status="NETWORK_ERROR",
                source_url=url,
                route="open_access_http",
                reason=f"{type(exc).__name__}: {exc}",
            )

        if not body:
            return DocumentFetchResult(
                ok=False,
                status="EMPTY_RESPONSE",
                source_url=url,
                final_url=final_url,
                content_type=ctype,
                route="open_access_http",
                http_status=status_code,
                reason="Server returned an empty response body.",
            )

        sha = digest.hexdigest()
        ext = (
            _EXT_BY_TYPE.get(ctype)
            or Path(urlsplit(final_url).path).suffix
            or mimetypes.guess_extension(ctype)
            or ".bin"
        )
        stem_source = (
            request.filename_hint
            or Path(urlsplit(final_url).path).stem
            or request.article_id
            or "document"
        )
        safe_stem = _SAFE_NAME.sub("_", stem_source).strip("._")[:80] or "document"
        if safe_stem.lower().endswith(ext.lower()):
            filename = f"{safe_stem[:64]}-{sha[:10]}{ext}"
        else:
            filename = f"{safe_stem[:64]}-{sha[:10]}{ext}"
        out_path = dest_dir / filename
        out_path.write_bytes(body)
        return DocumentFetchResult(
            ok=True,
            status="DOWNLOADED",
            source_url=url,
            final_url=final_url,
            path=out_path,
            content_type=ctype,
            byte_length=len(body),
            sha256=sha,
            route="open_access_http",
            http_status=status_code,
        )


def _read_env_provider_spec(env_file: str | Path | None) -> str:
    direct = os.environ.get("CURATOR_DOCUMENT_PROVIDER", "").strip()
    if direct:
        return direct
    if not env_file:
        return ""
    path = Path(env_file).expanduser()
    if not path.is_file():
        return ""
    try:
        for raw in path.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            if key.strip() == "CURATOR_DOCUMENT_PROVIDER":
                return val.strip().strip("'").strip('"')
    except OSError:
        return ""
    return ""


def load_document_provider(
    spec: str | None = None, *, env_file: str | Path | None = None
) -> DocumentAcquisitionProvider:
    """Instantiate a user-configured `DocumentAcquisitionProvider` or the OA default.

    Accepts `module.path:callable_or_class` via `spec` or `CURATOR_DOCUMENT_PROVIDER`.
    """
    resolved = str(spec or _read_env_provider_spec(env_file) or "").strip()
    if not resolved or resolved.lower() in {"default", "open_access", "oa"}:
        return OpenAccessDocumentProvider()
    if ":" not in resolved:
        raise ValueError(
            "CURATOR_DOCUMENT_PROVIDER must follow 'package.module:factory_or_class' format"
        )
    module_name, attr_name = resolved.split(":", 1)
    module = importlib.import_module(module_name.strip())
    factory = getattr(module, attr_name.strip())
    provider = factory() if callable(factory) else factory
    if not isinstance(provider, DocumentAcquisitionProvider):
        raise TypeError(
            f"Loaded provider {resolved!r} does not implement DocumentAcquisitionProvider.fetch_document"
        )
    return provider


__all__ = [
    "ALLOWED_OPEN_ACCESS_HOST_SUFFIXES",
    "COPYRIGHT_PROVIDER_NOTICE",
    "DocumentAcquisitionProvider",
    "DocumentFetchRequest",
    "DocumentFetchResult",
    "OpenAccessDocumentProvider",
    "is_open_access_url",
    "load_document_provider",
]
