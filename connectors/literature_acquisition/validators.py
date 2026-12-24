"""Minimal format and integrity validators for open-access and local article files.

Commercial publisher paywall, challenge-page, and HTML scraping heuristics are
intentionally excluded from the open-source distribution.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class ContentValidation:
    """Structured result of basic byte-level document validation."""

    kind: str
    content_type: str
    reason: str
    byte_length: int

    @property
    def valid(self) -> bool:
        return self.kind in {"pdf", "xml", "html", "text", "spreadsheet", "archive", "jpeg", "png"}


def _detect_kind(data: bytes, content_type: str = "", url: str = "") -> tuple[str, str]:
    ctype = str(content_type or "").split(";", 1)[0].strip().lower()
    lower_url = str(url or "").lower().split("?", 1)[0].split("#", 1)[0]
    head = data[:1024].lstrip()
    head_lower = head.lower()

    if data.startswith(b"%PDF-"):
        return "pdf", "PDF magic header matched"
    if data.startswith(b"\xff\xd8\xff"):
        return "jpeg", "JPEG magic header matched"
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "png", "PNG magic header matched"
    if data.startswith(b"PK\x03\x04"):
        if lower_url.endswith((".xlsx", ".xlsm")) or "spreadsheetml" in ctype:
            return "spreadsheet", "OOXML spreadsheet archive matched"
        return "archive", "ZIP archive magic header matched"
    if data.startswith(b"\x1f\x8b"):
        return "archive", "GZIP archive magic header matched"
    if head_lower.startswith(b"<?xml") or b"<article" in head_lower or b"<jats:" in head_lower:
        return "xml", "XML/JATS markup header matched"
    if ctype in {"application/xml", "application/jats+xml", "text/xml"} or lower_url.endswith(
        ".xml"
    ):
        return "xml", "XML content type or extension matched"
    if head_lower.startswith((b"<!doctype html", b"<html")) or ctype in {
        "text/html",
        "application/xhtml+xml",
    }:
        return "html", "HTML document markup matched"
    if lower_url.endswith((".csv", ".tsv", ".txt", ".md", ".json", ".jsonl")) or ctype.startswith(
        "text/"
    ):
        return "text", "Plain-text or tabular format matched"
    if lower_url.endswith((".xls",)):
        return "spreadsheet", "Legacy Excel extension matched"
    return "unknown", f"Unrecognized document signature (content-type={ctype or 'unset'})"


def validate_jpeg_asset_bytes(data: bytes, *, min_bytes: int = 100) -> ContentValidation:
    """Validate that `data` is a non-empty JPEG payload."""
    if not data:
        return ContentValidation("empty", "image/jpeg", "Empty image payload", 0)
    if len(data) < min_bytes or not data.startswith(b"\xff\xd8\xff"):
        return ContentValidation("invalid", "image/jpeg", "Payload is not a valid JPEG", len(data))
    return ContentValidation("jpeg", "image/jpeg", "JPEG signature verified", len(data))


def validate_article_bytes(
    data: bytes,
    *,
    content_type: str = "",
    url: str = "",
) -> ContentValidation:
    """Perform basic non-empty and magic-header validation on downloaded or local files."""
    if not data:
        return ContentValidation("empty", str(content_type or ""), "Response body is empty", 0)
    kind, reason = _detect_kind(data, content_type=content_type, url=url)
    return ContentValidation(
        kind=kind,
        content_type=str(content_type or ""),
        reason=reason,
        byte_length=len(data),
    )


def validate_article_file(
    path: str | Path, *, content_type: str = "", url: str = ""
) -> ContentValidation:
    """Validate a local file using `validate_article_bytes`."""
    file_path = Path(path)
    if not file_path.is_file():
        return ContentValidation("missing", content_type, f"File does not exist: {file_path}", 0)
    return validate_article_bytes(
        file_path.read_bytes(),
        content_type=content_type,
        url=url or file_path.name,
    )


__all__ = [
    "ContentValidation",
    "validate_article_bytes",
    "validate_article_file",
    "validate_jpeg_asset_bytes",
]
