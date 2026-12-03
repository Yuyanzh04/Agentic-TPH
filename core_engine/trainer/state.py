from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import Enum
from typing import Any, TypedDict


class RetrainMode(str, Enum):
    REUSE = "reuse"
    FULL = "full"


@dataclass(frozen=True, slots=True)
class RetrainDecision:
    mode: RetrainMode
    reason_code: str
    reason: str
    eligible_total: int
    eligible_new: int
    eligible_delta_ratio: float

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["mode"] = self.mode.value
        return payload


class TrainerGraphState(TypedDict, total=False):
    model_id: str
    goal: str
    legacy_level: str | None
    species_group: str
    mhc_class: str | None
    observed_fields: list[str]
    eligible_total: int
    eligible_new: int
    counts_available: bool
    usable_checkpoint: bool
    force_full: bool
    data_contract_changed: bool
    full_retrain_due: bool
    full_ratio_threshold: float
    model_spec: dict[str, Any]
    data_slice: dict[str, Any]
    decision: dict[str, Any]
    next_action: str
