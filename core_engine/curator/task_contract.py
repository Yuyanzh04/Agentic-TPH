"""Task-specific source and evidence rules for Curator runs."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from enum import Enum
from pathlib import PurePosixPath
from typing import Any


class CuratorTask(str, Enum):
    """Scientific collection task selected explicitly by the caller."""

    TRAINER = "trainer"
    RECOMMENDATION = "recommendation"


@dataclass(frozen=True, slots=True)
class TaskContract:
    task: CuratorTask
    requires_tcr_pair: bool
    prompt_instruction: str

    def extraction_contract(self) -> dict[str, Any]:
        """Return structured collection guidance, separate from strict admission."""
        if self.task is CuratorTask.TRAINER:
            return {
                "task": self.task.value,
                "collectable_source_observations": {
                    "policy": "Preserve any directly source-supported observation, including incomplete or auxiliary observations; do not label an incomplete observation as a TCR-pMHC pair.",
                    "unresolved_mhc_raw_value_may_be_saved": True,
                    "pair_evidence_codes": [
                        "peptide_sequence",
                        "mhc_restriction_reported",
                        "mhc_identity_resolvable",
                        "chain_identified_tcr_sequence",
                        "unambiguous_experimental_association",
                        "field_source_evidence",
                    ],
                    "optional_for_curator_collection": [
                        "tcr_j_gene",
                        "cdr3_length_annotation",
                        "second_tcr_chain",
                        "nucleotide_variant",
                    ],
                    "optional_field_scope": (
                        "J-gene and explicit length annotations do not gate source collection or beta-only observation. "
                        "J genes are required only when a separately selected Level IV full-variable reconstruction profile requires them."
                    ),
                },
                "profile_specific_requirements": {
                    "selected_profile_for_this_batch": "curator_collection",
                    "downstream_trainer_profile_is_not_selected_by_curator": True,
                    "curator_collection_and_beta_only_observation": {
                        "requires_j_beta": False,
                        "requires_explicit_cdr3_length_annotation": False,
                        "sequence_length_is_available_from_literal_sequence": True,
                    },
                    "level_iv_full_variable_reconstruction": {
                        "requires_j_beta": True,
                    },
                    "current_pan_mhc_trainer_profile_not_a_collection_gate": {
                        "paired_alpha_beta_consumption_is_downstream_only": True,
                        "do_not_infer_missing_alpha_or_beta_chain": True,
                    },
                },
                "source_row_accounting": {
                    "internal_bookkeeping_only": True,
                    "non_target_data_reason_codes": {
                        "aggregate_only_summary_statistic": "Scientific aggregate or summary values that do not identify a source observation in the selected task.",
                        "background_or_method_context": "Scientific context that is not a target observation for this extraction task.",
                        "outside_selected_trainer_scope": "A source row outside the selected trainer collection scope.",
                    },
                    "non_target_rows_create_no_records_or_scientific_notes": True,
                    "record_references_must_be_tied_to_the_specific_source_row": True,
                },
                "strict_training_admission_is_separate_from_collection": True,
                "do_not_merge_source_observations_by_cdr3_alone": True,
                "do_not_use_reading_document_as_an_admission_rule": True,
            }
        return {
            "task": self.task.value,
            "collectable_source_observations": {
                "policy": "Preserve directly source-supported observations under the selected task contract.",
                "pair_evidence_codes": [],
                "optional_pair_descriptors": [],
            },
            "strict_training_admission_is_separate_from_collection": True,
            "do_not_use_reading_document_as_an_admission_rule": True,
        }

    def allows_scientific_unit(
        self,
        unit: Mapping[str, Any],
        assets: Iterable[Mapping[str, Any]] | Mapping[str, Mapping[str, Any]],
    ) -> bool:
        """Check whether a source unit may support scientific extraction."""
        if self.task is CuratorTask.TRAINER:
            return True
        asset_id = _unit_asset_id(unit)
        asset = _asset_by_id(asset_id, assets)
        root = _root_asset(unit, assets)
        if asset is None or root is None or str(root.get("asset_id") or "") != asset_id:
            return False
        if _is_auxiliary_asset(asset) or _is_auxiliary_asset(root):
            return False
        locator = unit.get("locator")
        if not isinstance(locator, Mapping):
            locator = {}
        if any(
            value not in (None, "")
            for value in (
                unit.get("parent_asset_id"),
                unit.get("container_asset_id"),
                unit.get("member_path"),
                locator.get("member_path"),
            )
        ):
            return False
        content_kind = validated_main_body_content_kind(asset)
        root_content_kind = validated_main_body_content_kind(root)
        if content_kind is None or content_kind != root_content_kind:
            return False
        accepted_formats = _FORMATS_BY_CONTENT_KIND[content_kind]
        return (
            _format(unit) in accepted_formats
            and _format(asset) in accepted_formats
            and _format(root) in accepted_formats
            and str(asset.get("content_role") or "").casefold() == "fulltext"
            and str(root.get("content_role") or "").casefold() == "fulltext"
            and asset.get("fulltext_available") is True
            and root.get("fulltext_available") is True
            and asset.get("claimed_fulltext") is True
            and root.get("claimed_fulltext") is True
        )

    def permits_materialization(
        self,
        asset: Mapping[str, Any],
        assets: Iterable[Mapping[str, Any]] | Mapping[str, Mapping[str, Any]],
    ) -> bool:
        """Allow source materialization only for declared science inputs."""
        if self.task is CuratorTask.TRAINER:
            return True
        return self.allows_scientific_unit(
            {"asset_id": asset.get("asset_id"), "source_format": asset.get("source_format")},
            assets,
        )

    def keeps_pending_item(
        self,
        item: Mapping[str, Any],
        assets: Iterable[Mapping[str, Any]] | Mapping[str, Mapping[str, Any]],
    ) -> bool:
        """Keep unresolved acquisition work only when it belongs to this task."""
        if self.task is CuratorTask.TRAINER:
            return True
        kind = str(item.get("kind") or "")
        if kind == "linked_asset":
            return False
        asset_id = str(item.get("asset_id") or "")
        asset = _asset_by_id(asset_id, assets)
        if asset is not None and _is_auxiliary_asset(asset):
            return False
        if kind in {"inventory", "sources"}:
            if asset is None:
                return True
            return _format(asset) in MAIN_BODY_SOURCE_FORMATS
        return True


def task_contract(task: CuratorTask | str) -> TaskContract:
    """Return the immutable contract for one explicitly selected task."""
    try:
        selected = task if isinstance(task, CuratorTask) else CuratorTask(str(task).strip().lower())
    except ValueError as exc:
        raise ValueError("task must be 'trainer' or 'recommendation'") from exc
    common = (
        "Apply the shared source-grounded normalization definitions to both tasks. "
        "Keep source values and evidence exact; do not infer missing scientific fields."
    )
    if selected is CuratorTask.TRAINER:
        return TaskContract(
            selected,
            True,
            f"Task: trainer. Collect source-supported TCR-pMHC observations from article text and relevant supplements. "
            f"Trainer delivery requires the existing explicit pair and positive-evidence checks; author interest alone is insufficient. {common}",
        )
    return TaskContract(
        selected,
        False,
        "Task: recommendation. Identify the paper's authors and every specific pMHC they studied. "
        "Include papers with wet-lab research, including computational papers with wet-lab validation; "
        "skip purely computational papers, reviews, and papers without wet-lab research. "
        "Keep distinct peptide–MHC combinations separate. Use the article body and author metadata; "
        "background citations alone do not establish that these authors studied a target.",
    )


def _rows(
    assets: Iterable[Mapping[str, Any]] | Mapping[str, Mapping[str, Any]],
) -> list[dict[str, Any]]:
    values = assets.values() if isinstance(assets, Mapping) else assets
    result: list[dict[str, Any]] = []
    for value in values:
        if isinstance(value, Mapping):
            result.append(dict(value))
    return result


MAIN_BODY_CONTENT_KINDS = frozenset({"article_pdf", "fulltext_html", "fulltext_xml"})
MAIN_BODY_SOURCE_FORMATS = frozenset({"pdf", "html", "htm", "xhtml", "xml", "jats", "nxml"})
_FORMATS_BY_CONTENT_KIND = {
    "article_pdf": frozenset({"pdf"}),
    "fulltext_html": frozenset({"html", "htm", "xhtml"}),
    "fulltext_xml": frozenset({"xml", "jats", "nxml"}),
}


def _format(value: Mapping[str, Any]) -> str:
    locator = value.get("locator")
    if not isinstance(locator, Mapping):
        locator = {}
    raw = value.get("source_format") or locator.get("source_format") or ""
    result = str(raw).strip().casefold().split(";", 1)[0].lstrip(".")
    result = {
        "application/pdf": "pdf",
        "text/html": "html",
        "application/xhtml+xml": "xhtml",
        "application/xml": "xml",
        "text/xml": "xml",
        "application/jats+xml": "xml",
    }.get(result, result)
    if result:
        return result
    member = str(
        value.get("member_path")
        or locator.get("member_path")
        or value.get("source_path")
        or locator.get("source_path")
        or ""
    )
    return PurePosixPath(member).suffix.casefold().lstrip(".")


def validated_main_body_content_kind(asset: Mapping[str, Any]) -> str | None:
    """Return the validator's complete-body class for a supported source asset."""
    if asset.get("validated_document") is not True:
        return None
    retrieval = asset.get("retrieval")
    retrieval = retrieval if isinstance(retrieval, Mapping) else {}
    validation = retrieval.get("validation")
    validation = validation if isinstance(validation, Mapping) else {}
    raw_status = validation.get("status")
    status = str(getattr(raw_status, "value", raw_status) or "").strip().upper()
    successful_statuses = {"SUCCESS", "SUCCEEDED", "DOWNLOADED", "OK", "REUSED"}
    if status and status not in successful_statuses:
        return None
    source_format = _format(asset)
    if source_format == "pdf":
        raw_kind = validation.get("content_kind") or asset.get("content_kind")
        content_kind = _normalize_asset_role(raw_kind)
        # Older validated PDFs have no stored class in some manifests; retain
        # that path only when the asset itself was marked as a validated PDF.
        if not content_kind:
            return "article_pdf"
    else:
        # Non-PDF formats are new scientific inputs. Require the shared
        # validator's persisted status and class; suffixes and copied claims
        # alone must never turn a landing page into article text.
        if status not in successful_statuses:
            return None
        content_kind = _normalize_asset_role(validation.get("content_kind"))
    if content_kind not in MAIN_BODY_CONTENT_KINDS:
        return None
    if source_format not in _FORMATS_BY_CONTENT_KIND[content_kind]:
        return None
    return content_kind


def _is_auxiliary_asset(asset: Mapping[str, Any]) -> bool:
    """Identify assets whose recorded role excludes main-text use."""
    role = _normalize_asset_role(asset.get("content_role"))
    retrieval = asset.get("retrieval")
    retrieval = retrieval if isinstance(retrieval, Mapping) else {}
    link_kind = _normalize_asset_role(
        asset.get("observed_link_kind") or retrieval.get("observed_link_kind")
    )
    auxiliary_roles = {
        "abstract",
        "abstract_page",
        "article_abstract",
        "attachment",
        "bibliographic_metadata",
        "citation",
        "citations",
        "data",
        "dataset",
        "external_data",
        "external_dataset",
        "figure",
        "graphic",
        "metadata_page",
        "navigation",
        "navigation_only",
        "reference",
        "references",
        "supplement",
        "supplementary",
        "supplementary_asset",
        "supplementary_material",
        "table",
    }
    return (
        role in auxiliary_roles
        or link_kind in auxiliary_roles
        or role.startswith("supplementary_")
        or link_kind.startswith("supplementary_")
    )


def _normalize_asset_role(value: Any) -> str:
    return "_".join(str(value or "").strip().casefold().replace("-", " ").split())


def _unit_asset_id(unit: Mapping[str, Any]) -> str:
    locator = unit.get("locator")
    if not isinstance(locator, Mapping):
        locator = {}
    return str(unit.get("asset_id") or locator.get("asset_id") or "")


def _asset_by_id(
    asset_id: str,
    assets: Iterable[Mapping[str, Any]] | Mapping[str, Mapping[str, Any]],
) -> dict[str, Any] | None:
    if not asset_id:
        return None
    candidates = _rows(assets)
    base_id = asset_id.split("::", 1)[0]
    matches = [
        candidate
        for candidate in candidates
        if str(candidate.get("asset_id") or "") in {asset_id, base_id}
    ]
    if not matches:
        return None
    exact = [candidate for candidate in matches if str(candidate.get("asset_id") or "") == asset_id]
    merged: dict[str, Any] = {}
    for candidate in [*matches, *exact]:
        merged.update(
            {name: value for name, value in candidate.items() if value not in (None, "", [], {})}
        )
    return merged


def sanitize_acquisition_payload(value: Any, *, navigation_only: bool = False) -> Any:
    """Preserve acquisition text and optionally mark its non-scientific boundary."""
    if isinstance(value, Mapping):
        projected = {str(key): sanitize_acquisition_payload(child) for key, child in value.items()}
        if navigation_only:
            projected["navigation_only"] = True
            projected["scientific_evidence"] = False
        return projected
    if isinstance(value, list):
        return [sanitize_acquisition_payload(child) for child in value]
    if isinstance(value, tuple):
        return tuple(sanitize_acquisition_payload(child) for child in value)
    return value


def _root_asset(
    unit: Mapping[str, Any],
    assets: Iterable[Mapping[str, Any]] | Mapping[str, Mapping[str, Any]],
) -> dict[str, Any] | None:
    asset_id = _unit_asset_id(unit)
    candidates = _rows(assets)
    by_id: dict[str, dict[str, Any]] = {}
    for candidate in candidates:
        key = str(candidate.get("asset_id") or "")
        if not key:
            continue
        previous = by_id.get(key, {})
        by_id[key] = {
            **previous,
            **{name: value for name, value in candidate.items() if value not in (None, "", [], {})},
        }
    current = by_id.get(asset_id) or by_id.get(asset_id.split("::", 1)[0])
    visited: set[str] = set()
    while current is not None:
        current_id = str(current.get("asset_id") or "")
        if not current_id or current_id in visited:
            return None
        visited.add(current_id)
        parent_id = str(current.get("parent_asset_id") or current.get("container_asset_id") or "")
        if parent_id and parent_id in by_id:
            current = by_id[parent_id]
            continue
        return current
    return None
