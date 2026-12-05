from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import Enum
from typing import Any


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
