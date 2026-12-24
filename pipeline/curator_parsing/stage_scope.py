"""Open-access acquisition stage runner for Curator (no browser/CDP automation).

Executes bounded bibliographic discovery and open-access/provider-backed asset
acquisition through `AcquisitionTools`, returning an `AcquisitionHandoff`
summary for downstream parsing.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True, slots=True)
class AcquisitionHandoff:
    """Structured result passed from acquisition stages to main-body reading."""

    status: str
    asset_count: int = 0
    article_count: int = 0
    unresolved: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "asset_count": self.asset_count,
            "article_count": self.article_count,
            "unresolved": list(self.unresolved),
        }


def run_acquisition_stages(agent: Any) -> AcquisitionHandoff:
    """Run open-access acquisition assessment on the agent's current `AcquisitionTools`."""
    acquisition = getattr(agent, "acquisition", None) or getattr(agent, "_acquisition", None)
    if acquisition is None:
        return AcquisitionHandoff(
            status="partial",
            unresolved=[{"reason": "acquisition_tools_unavailable"}],
        )

    assets = list(getattr(acquisition, "assets", ()) or ())
    articles = dict(getattr(acquisition, "_articles", {}) or {})
    if not assets:
        return AcquisitionHandoff(
            status="partial",
            asset_count=0,
            article_count=len(articles),
            unresolved=[{"reason": "main_body_unavailable"}],
        )

    assessor = getattr(acquisition, "_assess_acquisition", None)
    if callable(assessor):
        try:
            assessment = assessor({})
        except Exception as exc:
            return AcquisitionHandoff(
                status="partial",
                asset_count=len(assets),
                article_count=len(articles),
                unresolved=[{"reason": f"assessment_failed:{type(exc).__name__}"}],
            )
        pending = list(assessment.get("pending") or [])
        status = "complete" if not pending else "partial"
        return AcquisitionHandoff(
            status=status,
            asset_count=len(assets),
            article_count=len(articles),
            unresolved=pending,
        )

    return AcquisitionHandoff(
        status="complete",
        asset_count=len(assets),
        article_count=len(articles),
        unresolved=[],
    )


__all__ = ["AcquisitionHandoff", "run_acquisition_stages"]
