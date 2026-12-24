"""Pluggable document-acquisition protocol, open-access provider, and validators."""

from __future__ import annotations

from .contracts import DownloadRequest, DownloadResult, DownloadStatus, LegalResource, SourceAttempt
from .provider import (
    ALLOWED_OPEN_ACCESS_HOST_SUFFIXES,
    COPYRIGHT_PROVIDER_NOTICE,
    DocumentAcquisitionProvider,
    DocumentFetchRequest,
    DocumentFetchResult,
    OpenAccessDocumentProvider,
    is_open_access_url,
    load_document_provider,
)
from .validators import (
    ContentValidation,
    validate_article_bytes,
    validate_article_file,
    validate_jpeg_asset_bytes,
)

__all__ = [
    "ALLOWED_OPEN_ACCESS_HOST_SUFFIXES",
    "COPYRIGHT_PROVIDER_NOTICE",
    "ContentValidation",
    "DocumentAcquisitionProvider",
    "DocumentFetchRequest",
    "DocumentFetchResult",
    "DownloadRequest",
    "DownloadResult",
    "DownloadStatus",
    "LegalResource",
    "OpenAccessDocumentProvider",
    "SourceAttempt",
    "is_open_access_url",
    "load_document_provider",
    "validate_article_bytes",
    "validate_article_file",
    "validate_jpeg_asset_bytes",
]
