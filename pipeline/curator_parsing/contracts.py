"""Public boundaries for scoped Curator parsing; scientific payloads retain provenance."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Mapping, Protocol

MODULES = ("sources", "reading", "vision", "facts", "execute", "verify", "backend")
Status = Literal["complete", "partial", "failed"]
Role = Literal["planner", "visual_reader", "second_reader"]


class MissingInputError(ValueError):
    """The selected module lacks an explicitly supplied upstream artifact."""


@dataclass(frozen=True)
class Scope:
    article_id: str
    asset_ids: tuple[str, ...] = ()
    unit_ids: tuple[str, ...] = ()
    relation_ids: tuple[str, ...] = ()
    task_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class Budget:
    max_requests: int | None = None
    max_turns: int | None = None
    wall_seconds: float | None = None
    max_output_tokens: int | None = None
    initial_context_chars: int = 240000
    initial_image_pages: int = 12
    max_reviews_per_record: int = 12
    max_reads_per_image: int = 4

    def __post_init__(self):
        limits = (
            self.max_requests,
            self.max_turns,
            self.wall_seconds,
            self.max_output_tokens,
            self.max_reads_per_image,
        )
        if any(value is not None and value <= 0 for value in limits):
            raise ValueError("configured request, turn, time and output limits must be positive")


@dataclass(frozen=True)
class ModuleInput:
    scope: Scope
    artifacts: Mapping[str, Path]
    output_dir: Path
    budget: Budget

    def require(self, *names: str) -> None:
        missing = [
            name
            for name in names
            if name not in self.artifacts or not Path(self.artifacts[name]).exists()
        ]
        if missing:
            raise MissingInputError("missing upstream artifacts: " + ", ".join(missing))


@dataclass
class ModuleResult:
    module: str
    scope: Scope
    status: Status
    artifacts: dict[str, str] = field(default_factory=dict)
    unresolved: list[dict[str, Any]] = field(default_factory=list)
    completed_items: int = 0
    total_items: int | None = None
    calls: list[dict[str, Any]] = field(default_factory=list)

    def __post_init__(self):
        if self.module not in MODULES or self.status not in (
            "complete",
            "partial",
            "failed",
        ):
            raise ValueError("invalid module or result status")


@dataclass(frozen=True)
class ContentBlock:
    kind: Literal["text", "image"]
    text: str | None = None
    image_path: Path | None = None
    source_unit_id: str | None = None


@dataclass(frozen=True)
class ModelRequest:
    role: Role
    system: str
    content: tuple[ContentBlock, ...]
    budget: Budget
    tools: tuple[Mapping[str, Any], ...] = ()
    output_schema: Mapping[str, Any] | None = None
    messages: tuple[Mapping[str, Any], ...] = ()
    options: Mapping[str, Any] = field(default_factory=dict)
    stage: str | None = None


@dataclass
class ModelResult:
    content: Any
    actions: list[dict[str, Any]] = field(default_factory=list)
    finish_reason: str | None = None
    usage: Mapping[str, Any] | None = None
    response_ref: str | None = None
    evidence: dict[str, Any] = field(default_factory=dict)


class Backend(Protocol):
    def generate(self, request: ModelRequest) -> ModelResult: ...


# Source units retain host-issued unit_id, article_id, asset_id, object_id,
# locator and evidence_refs. No new source-ID system or implicit conversion.
# Module artifacts retain existing field_provenance/claims/tasks schemas;
# parsing never supplies missing pairing evidence or a default positive label.
