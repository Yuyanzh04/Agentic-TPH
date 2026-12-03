"""Stub browser probe for the open-source distribution.

Browser-driven publisher scraping is intentionally excluded from open-source
Agentic-TPH. Supply local files (`--input-files` / `--existing-inputs`) or
configure a licensed `DocumentAcquisitionProvider` (`CURATOR_DOCUMENT_PROVIDER`).
"""

from __future__ import annotations

from typing import Any


def probe_cdp_endpoint(
    cdp_url: str | None = None, *, timeout_seconds: float = 3.0
) -> dict[str, Any]:
    del cdp_url, timeout_seconds
    return {
        "available": False,
        "status": "disabled_in_open_source",
        "institutional_access": "unverified",
        "reason": (
            "Browser acquisition is excluded from open-source Agentic-TPH. "
            "Supply local files or configure CURATOR_DOCUMENT_PROVIDER."
        ),
    }


__all__ = ["probe_cdp_endpoint"]
