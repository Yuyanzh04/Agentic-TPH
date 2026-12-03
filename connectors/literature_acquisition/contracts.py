"""Public contracts for the literature acquisition download slice.

The contracts deliberately keep transport details out of the result objects so
that the orchestrator can be exercised with real or injected backends.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Mapping, Sequence


class DownloadStatus(str, Enum):
    """Stable outcome categories exposed by the download route."""

    SUCCESS = "SUCCESS"
    HTML_OR_CHALLENGE = "HTML_OR_CHALLENGE"
    TRUNCATED_PDF = "TRUNCATED_PDF"
    IDENTITY_MISMATCH = "IDENTITY_MISMATCH"
    RATE_LIMITED = "RATE_LIMITED"
    AUTOMATION_BLOCKED_BROWSER_AVAILABLE = "AUTOMATION_BLOCKED_BROWSER_AVAILABLE"
    INSTITUTION_TDM_NOT_AUTHORIZED = "INSTITUTION_TDM_NOT_AUTHORIZED"
    AUTH_REQUIRED = "AUTH_REQUIRED"
    NO_LEGAL_ROUTE = "NO_LEGAL_ROUTE"
    UNSUPPORTED_RECORD = "UNSUPPORTED_RECORD"
    NOT_CONFIGURED = "NOT_CONFIGURED"
    TRANSIENT_NETWORK = "TRANSIENT_NETWORK"
    CAPTCHA_OR_CLOUDFLARE = "CAPTCHA_OR_CLOUDFLARE"
    WAITING_USER = "WAITING_USER"

    @property
    def is_success(self) -> bool:
        return self is DownloadStatus.SUCCESS


@dataclass(frozen=True, slots=True)
class LegalResource:
    """A URL that the caller has identified as a permitted source."""

    source: str
    url: str
    kind: str = "publisher"
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(slots=True, init=False)
class DownloadRequest:
    """Input to one bounded acquisition pass.

    ``known_legal_resources`` is preferred for new callers.  ``source_urls``
    and the aliases ``sources``/``source_url`` keep the small slice convenient
    for existing callers that already have a source map.
    """

    article_id: str
    source_urls: dict[str, str]
    known_legal_resources: tuple[LegalResource, ...]
    output_path: Path | None
    allow_browser_fallback: bool
    browser_urls: tuple[str, ...]
    max_bytes: int
    metadata: dict[str, Any]

    def __init__(
        self,
        article_id: str = "",
        source_urls: Mapping[str, str] | None = None,
        known_legal_resources: Sequence[LegalResource | Mapping[str, Any]] | None = None,
        output_path: str | Path | None = None,
        allow_browser_fallback: bool = False,
        browser_urls: Sequence[str] | None = None,
        max_bytes: int = 100 * 1024 * 1024,
        metadata: Mapping[str, Any] | None = None,
        *,
        identifier: str | None = None,
        sources: Mapping[str, str] | None = None,
        source_url: str | None = None,
        browser_fallback: bool | None = None,
    ) -> None:
        if identifier is not None:
            article_id = identifier

        merged_sources: dict[str, str] = {}
        for source_map in (source_urls, sources):
            if source_map:
                merged_sources.update(
                    {
                        str(source): str(url)
                        for source, url in source_map.items()
                        if str(url).strip()
                    }
                )
        if source_url and not merged_sources:
            merged_sources["unknown"] = str(source_url)

        resources: list[LegalResource] = []
        for item in known_legal_resources or ():
            if isinstance(item, LegalResource):
                resource = item
            elif isinstance(item, Mapping):
                resource = LegalResource(
                    source=str(item.get("source") or item.get("name") or "unknown"),
                    url=str(item.get("url") or item.get("source_url") or ""),
                    kind=str(item.get("kind") or "publisher"),
                    metadata=dict(item.get("metadata") or {}),
                )
            else:
                raise TypeError(
                    "known_legal_resources must contain LegalResource or mapping values"
                )
            if resource.url.strip():
                resources.append(resource)

        for source, url in merged_sources.items():
            if not any(item.source == source and item.url == url for item in resources):
                resources.append(LegalResource(source=source, url=url))

        self.article_id = str(article_id)
        self.source_urls = merged_sources
        self.known_legal_resources = tuple(resources)
        self.output_path = Path(output_path) if output_path else None
        self.allow_browser_fallback = bool(
            allow_browser_fallback if browser_fallback is None else browser_fallback
        )
        self.browser_urls = tuple(str(url) for url in (browser_urls or ()) if str(url).strip())
        self.max_bytes = max(int(max_bytes), 1)
        self.metadata = dict(metadata or {})

    @property
    def identifier(self) -> str:
        return self.article_id

    @property
    def source_url(self) -> str | None:
        """Return the first supplied URL for callers using a single source."""

        return next(iter(self.source_urls.values()), None)

    def resources(self) -> tuple[LegalResource, ...]:
        return self.known_legal_resources


@dataclass(slots=True)
class SourceAttempt:
    """One call to one source, including a terminal reason when applicable."""

    source: str
    status: DownloadStatus
    url: str | None = None
    reason: str = ""
    http_status: int | None = None
    content_type: str = ""
    bytes_received: int = 0
    backend: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class DownloadResult:
    """Final result of a bounded acquisition pass."""

    status: DownloadStatus
    content: bytes | None = None
    output_path: Path | None = None
    source: str | None = None
    attempts: list[SourceAttempt] = field(default_factory=list)
    reason: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def succeeded(self) -> bool:
        return self.status is DownloadStatus.SUCCESS

    @property
    def body(self) -> bytes | None:
        """Compatibility alias for callers that call the payload a body."""

        return self.content
