"""Unified autonomous Curator runtime.

Trainer uses one ArticleAgent conversation to acquire, materialise and read
sources. Recommendation uses isolated acquisition stages before its dedicated
main-body reader. Both expose the same native acquisition tools where allowed.
"""

from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path
from typing import Any, Mapping

from pipeline.curator_parsing.agent import ArticleAgent
from pipeline.curator_parsing.execute.environment import container_shell_available
from pipeline.curator_parsing.contracts import Backend, Budget, ModuleInput, Scope
from core_engine.curator.task_contract import CuratorTask, task_contract
from .role_config import (
    DEFAULT_CURATOR_MAIN_MODEL as DEFAULT_CURATOR_MAIN_MODEL,
    DEFAULT_CURATOR_VISUAL_MODEL as DEFAULT_CURATOR_VISUAL_MODEL,
    _SOURCE_ONLY_DISALLOWED_ACQUISITION_TOOLS,
    _config_value as _config_value,
    _config_values as _config_values,
    build_curator_backend,
    build_deepseek_backend,
    build_source_workflow,
    resolve_curator_main_role,
    resolve_curator_visual_role,
    resolve_deepseek_role,
)

try:
    from .role_config import resolve_cdp_url
except ImportError:

    def resolve_cdp_url(*, env_file: Path | None, explicit: str | None = None) -> str:
        del env_file
        return str(explicit or "").strip()


DEFAULT_GOAL = (
    "Find and preserve source-grounded TCR-pMHC observations relevant to the user's request. "
    "Acquire the smallest useful set of real articles and their attachments, keep each source's "
    "original article metadata, then read the material and deliver records with exact provenance."
)


RECOMMENDATION_GOAL = (
    "Identify the authors and all specific pMHC targets studied in papers containing wet-lab research, "
    "including computational papers with wet-lab validation."
)


def execution_available() -> bool:
    """Use the shared execution capability probe without running article code."""
    from pipeline.curator_parsing.execute.environment import execution_available as probe

    return bool(probe())


def _json_write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name("." + path.name + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def _empty_request(root: Path, task_id: str, budget: Budget) -> ModuleInput:
    """Create the immutable empty source input used by every fresh task.

    Acquired assets and source units are kept in the acquisition session state;
    the initial manifest deliberately remains empty so resuming cannot append
    the same downloaded asset through both input and acquisition state.
    """
    input_root = root / "inputs"
    input_root.mkdir(parents=True, exist_ok=True)
    manifest_path = input_root / "manifest.json"
    units_path = input_root / "units.jsonl"
    manifest = {
        "schema_version": "curator-empty-input-v1",
        "article_id": task_id,
        "article": {"article_id": task_id},
        "asset_roots": [],
        "assets": [],
        "task_scope": task_id,
    }
    # The file is intentionally rewritten to the empty contract.  Acquisition
    # restore merges its own manifest in memory and ArticleAgent persists the
    # scientific session separately.
    _json_write(manifest_path, manifest)
    units_path.write_text("", encoding="utf-8")
    return ModuleInput(
        Scope(task_id),
        {"manifest": manifest_path, "units": units_path},
        root,
        budget,
    )


def _tool_name(schema: Mapping[str, Any]) -> str:
    function = schema.get("function") if isinstance(schema, Mapping) else None
    return str(function.get("name") or "") if isinstance(function, Mapping) else ""


def _recommendation_scope_tokens(value: Any, *, assets_by_id=None, units_by_id=None) -> set[str]:
    """Collect paper identities and source locations linked to quarantined input."""
    assets_by_id = assets_by_id or {}
    units_by_id = units_by_id or {}
    tokens: set[str] = set()
    visited: set[tuple[str, str]] = set()
    identity_keys = {"candidate_key", "paper_id", "article_id", "stable_id"}
    location_keys = {
        "source_original_path",
        "source_location",
        "source_url",
        "requested_url",
        "final_url",
        "url",
        "source_path",
    }
    reference_keys = {
        "evidence_id",
        "evidence_ids",
        "source_evidence_id",
        "source_evidence_ids",
        "source_unit_id",
        "source_unit_ids",
        "parent_unit_id",
    }

    def references(raw):
        if isinstance(raw, (list, tuple, set)):
            return [str(item) for item in raw if item is not None and str(item)]
        if raw is None or isinstance(raw, Mapping):
            return []
        return [str(raw)] if str(raw) else []

    def visit(item):
        if isinstance(item, Mapping):
            for raw_key, child in item.items():
                key = str(raw_key).casefold()
                if key in identity_keys and child is not None and str(child).strip():
                    tokens.add(str(child).strip())
                elif key in {"pmid", "pmcid", "doi"} and child is not None and str(child).strip():
                    prefix = {"pmid": "PMID:", "pmcid": "PMCID:", "doi": "DOI:"}[key]
                    tokens.add(prefix + str(child).strip())
                    tokens.add(str(child).strip())
                elif key in location_keys and child is not None and str(child).strip():
                    tokens.add(str(child).strip())
                if key in {"asset_id", "source_asset_id"}:
                    for asset_id in references(child):
                        marker = ("asset", asset_id)
                        asset = assets_by_id.get(asset_id)
                        if asset is not None and marker not in visited:
                            visited.add(marker)
                            visit(asset)
                if key in reference_keys:
                    for unit_id in references(child):
                        marker = ("unit", unit_id)
                        unit = units_by_id.get(unit_id)
                        if unit is not None and marker not in visited:
                            visited.add(marker)
                            visit(unit)
                visit(child)
        elif isinstance(item, (list, tuple, set)):
            for child in item:
                visit(child)

    visit(value)
    return tokens


class CuratorAgent(ArticleAgent):
    """Native task runner with shared acquisition tools and completion guards."""

    def __init__(
        self,
        request: ModuleInput | None = None,
        backend: Backend | None = None,
        *,
        task: str,
        goal: str | None = None,
        root: str | Path = ".",
        env_file: str | Path | None = None,
        max_articles: int = 2,
        task_id: str | None = None,
        budget: Budget | None = None,
        allow_execution: bool = True,
        cdp_url: str | None = None,
        acquisition_route: str = "http_first",
        acquisition: Any | None = None,
        budget_ledger: str | Path | None = None,
        prior_active_seconds: float | None = None,
        extend_request_budget: bool = False,
        clear_run_limits: bool = False,
        source_only: bool = False,
        tool_plugins: tuple[str, ...] | list[str] = (),
        extra_tools: tuple[Any, ...] | list[Any] = (),
    ) -> None:
        self.task_contract = task_contract(task)
        self.task = self.task_contract.task.value
        self.source_only = bool(source_only)
        self.run_root = Path(root).expanduser().resolve()
        self.run_root.mkdir(parents=True, exist_ok=True)
        existing_session = (self.run_root / "article_session.json").is_file()
        self.env_file = Path(env_file).expanduser().resolve() if env_file else None
        self.max_articles = max(1, int(max_articles))
        self.cdp_url = resolve_cdp_url(env_file=self.env_file, explicit=cdp_url)
        if acquisition_route not in {"http_first", "browser_first"}:
            raise ValueError("invalid acquisition route policy")
        self.acquisition_route = acquisition_route
        if request is None:
            selected_budget = budget or Budget(
                max_requests=None,
                max_turns=None,
                wall_seconds=None,
                max_output_tokens=None,
            )
            stable_task_id = str(task_id or self.run_root.name).strip() or "curator-task"
            request = _empty_request(self.run_root, stable_task_id, selected_budget)
        elif budget is not None and budget != request.budget:
            raise ValueError("budget must be supplied through ModuleInput when request is provided")
        if backend is None:
            if self.env_file is None:
                raise ValueError("env_file is required when backend is not supplied")
            backend = build_curator_backend(
                env_file=self.env_file,
                budget=request.budget,
                journal_root=self.run_root / "calls",
                budget_ledger=budget_ledger,
                task_id=request.scope.article_id,
                prior_active_seconds=prior_active_seconds,
                extend_request_budget=extend_request_budget,
                clear_run_limits=clear_run_limits,
            )
        self._acquisition = None
        self._task_asset_rows_cache = None
        self._task_source_scope_ready = False
        source_manifest = json.loads(
            Path(request.artifacts["manifest"]).read_text(encoding="utf-8")
        )
        shell_sources = [
            str(asset.get("source_path") or asset.get("path"))
            for asset in source_manifest.get("assets", [])
            if isinstance(asset, Mapping) and (asset.get("source_path") or asset.get("path"))
        ]
        allow_shell = bool(
            allow_execution and container_shell_available(self.run_root, shell_sources)
        )
        super().__init__(
            request,
            backend,
            goal=str(
                goal or (RECOMMENDATION_GOAL if self.task == "recommendation" else DEFAULT_GOAL)
            ),
            allow_execution=allow_execution,
            allow_shell=allow_shell,
            allow_empty_sources=True,
        )
        saved_task = self.state.get("task")
        if existing_session and saved_task != self.task:
            raise ValueError(
                "resumed Curator session task differs or is undeclared; use a new output directory"
            )
        if saved_task not in (None, self.task):
            raise ValueError("Curator session task differs from the requested task")
        self.state["task"] = self.task
        if acquisition is None:
            from pipeline.curator_parsing.acquisition_tools import AcquisitionTools

            acquisition = AcquisitionTools(
                self,
                root=self.run_root,
                env_file=self.env_file,
                max_articles=self.max_articles,
                cdp_url=self.cdp_url,
                route_policy=self.acquisition_route,
            )
        self._acquisition = acquisition
        self._task_source_scope_ready = True
        restore = getattr(self._acquisition, "restore", None)
        if callable(restore):
            restore(self)
        self._restore_acquisition_metadata()
        from pipeline.workspace.runtime import load_external_tools

        loaded_ext = [*load_external_tools(tool_plugins), *extra_tools]
        self._external_tools = {t.name: t for t in loaded_ext}
        self.additional_tools = [
            *self._acquisition_definitions(),
            *(t.as_openai_tool() for t in self._external_tools.values()),
        ]
        self.refresh_definitions()

    def _invalidate_task_asset_rows_cache(self) -> None:
        """Invalidate task-scope rows after any acquisition role/catalog change."""
        self._task_asset_rows_cache = None

    def _task_asset_rows(self) -> list[dict[str, Any]]:
        cached = getattr(self, "_task_asset_rows_cache", None)
        if cached is not None:
            return cached
        assets = [
            dict(item) for item in self.manifest.get("assets", ()) if isinstance(item, Mapping)
        ]
        if self._acquisition is not None:
            acquired = getattr(self._acquisition, "assets", ())
            assets.extend(dict(item) for item in acquired if isinstance(item, Mapping))
            materialized = getattr(self._acquisition, "_materialized_assets", None)
            if callable(materialized):
                assets.extend(dict(item) for item in materialized() if isinstance(item, Mapping))
        self._task_asset_rows_cache = assets
        return assets

    @staticmethod
    def _acquisition_progress_ids(acquisition) -> set[tuple[str, str]]:
        """Return stable IDs only; do not serialize mutable acquisition rows."""
        progress_ids: set[tuple[str, str]] = set()
        for kind, attribute in (
            ("candidate", "_candidate_articles"),
            ("article", "_articles"),
            ("asset", "_assets"),
            ("unit", "_units"),
        ):
            values = getattr(acquisition, attribute, None)
            if isinstance(values, Mapping):
                progress_ids.update((kind, str(key)) for key in values)
        return progress_ids

    @staticmethod
    def _pending_acquisition_candidate_ids(acquisition) -> set[str]:
        candidates = getattr(acquisition, "_candidate_articles", None)
        articles = getattr(acquisition, "_articles", None)
        if not isinstance(candidates, Mapping) or not isinstance(articles, Mapping):
            return set()
        return {str(key) for key in set(candidates) - set(articles)}

    @staticmethod
    def _acquisition_assessment_progress_view(acquisition):
        assessment = getattr(acquisition, "_assessment", None)
        if not isinstance(assessment, Mapping):
            return None
        pending = []
        for bucket in ("missing", "excluded", "pending"):
            for item in assessment.get(bucket) or ():
                if not isinstance(item, Mapping):
                    continue
                pending.append(
                    (
                        bucket,
                        str(item.get("kind") or ""),
                        str(item.get("article_id") or ""),
                        str(item.get("asset_id") or ""),
                        str(item.get("url") or item.get("download_url") or ""),
                        str(item.get("status") or item.get("disposition") or ""),
                    )
                )
        return (
            assessment.get("disposition"),
            tuple(sorted(pending)),
        )

    def _task_unit_allowed(self, unit: Mapping[str, Any], *, assets=None, catalog=None) -> bool:
        if self.task_contract.task is CuratorTask.TRAINER:
            return True
        assets = self._task_asset_rows() if assets is None else assets
        catalog = self.catalog if catalog is None else catalog
        observed = self.state.get("observed", {})
        current = unit
        visited: set[str] = set()
        while isinstance(current, Mapping):
            unit_id = str(current.get("unit_id") or "")
            if unit_id and unit_id in visited:
                return False
            if unit_id:
                visited.add(unit_id)
            if unit_id in catalog:
                return self.task_contract.allows_scientific_unit(catalog[unit_id], assets)
            parent_id = str(current.get("parent_unit_id") or "")
            if not parent_id:
                return self.task_contract.allows_scientific_unit(current, assets)
            if parent_id in catalog:
                return self.task_contract.allows_scientific_unit(catalog[parent_id], assets)
            current = observed.get(parent_id)
        return False

    def _apply_task_source_scope(self) -> None:
        self._invalidate_task_asset_rows_cache()
        if self.task_contract.task is CuratorTask.TRAINER:
            return
        if not self._task_source_scope_ready:
            # The base article initializer runs before acquisition state is restored.
            return
        assets = self._task_asset_rows()
        catalog = dict(self.catalog)
        observed = self.state.get("observed", {})
        disallowed = [
            unit_id
            for unit_id, unit in observed.items()
            if isinstance(unit, Mapping)
            and not self._task_unit_allowed(unit, assets=assets, catalog=catalog)
        ]
        allowed_catalog = {
            unit_id: unit
            for unit_id, unit in catalog.items()
            if self.task_contract.allows_scientific_unit(unit, assets)
        }
        blocked_ids = set(disallowed) | (set(catalog) - set(allowed_catalog))
        blocked_asset_ids = {
            str(unit.get("asset_id") or "")
            for unit_id, unit in [*catalog.items(), *observed.items()]
            if unit_id in blocked_ids and isinstance(unit, Mapping) and unit.get("asset_id")
        }
        assets_by_id = {
            str(asset.get("asset_id")): asset for asset in assets if asset.get("asset_id")
        }
        scope_units = {
            **{
                str(unit_id): unit
                for unit_id, unit in self.state.get("expanded_catalog", {}).items()
                if isinstance(unit, Mapping)
            },
            **{str(unit_id): unit for unit_id, unit in catalog.items()},
            **{str(unit_id): unit for unit_id, unit in observed.items()},
        }
        scope_impact_tokens: set[str] = set()
        for unit_id in disallowed:
            scope_impact_tokens.update(
                _recommendation_scope_tokens(
                    observed.get(unit_id), assets_by_id=assets_by_id, units_by_id=scope_units
                )
            )
        if blocked_ids:
            archived_observations = self.state.setdefault("out_of_scope_observations", {})
            for unit_id in disallowed:
                archived = dict(observed.pop(unit_id))
                archived["task_scope_disposition"] = "out_of_scope"
                archived["task_scope_reason"] = (
                    "recommendation_requires_validated_complete_main_body"
                )
                archived_observations[unit_id] = archived

            records = self.state.get("records", {})
            archived_records = self.state.setdefault("out_of_scope_records", {})
            source_reference_keys = {
                "evidence_id",
                "evidence_ids",
                "source_unit_id",
                "source_unit_ids",
            }

            def referenced_ids(value, keys):
                found = set()
                if isinstance(value, Mapping):
                    for key, child in value.items():
                        if str(key).casefold() in keys:
                            if isinstance(child, (list, tuple, set)):
                                found.update(str(item) for item in child)
                            elif isinstance(child, str) and child:
                                found.add(child)
                        else:
                            found.update(referenced_ids(child, keys))
                elif isinstance(value, (list, tuple)):
                    for child in value:
                        found.update(referenced_ids(child, keys))
                return found

            quarantined_record_ids = set()
            if isinstance(records, dict):
                for record_id, record in list(records.items()):
                    record_source_ids = referenced_ids(record, source_reference_keys) & blocked_ids
                    if not record_source_ids:
                        continue
                    scope_impact_tokens.update(
                        _recommendation_scope_tokens(
                            record, assets_by_id=assets_by_id, units_by_id=scope_units
                        )
                    )
                    scope_impact_tokens.update(
                        _recommendation_scope_tokens(
                            [scope_units.get(source_id) for source_id in record_source_ids],
                            assets_by_id=assets_by_id,
                            units_by_id=scope_units,
                        )
                    )
                    archived = dict(record)
                    archived["task_scope_disposition"] = "out_of_scope"
                    archived["task_scope_reason"] = "depends_on_out_of_scope_source_evidence"
                    archived_records[record_id] = archived
                    records.pop(record_id, None)
                    quarantined_record_ids.add(str(record_id))

            record_reference_keys = {
                "record_id",
                "record_ids",
                "source_record_id",
                "source_record_ids",
                "left_record_id",
                "right_record_id",
                "subject_record_id",
                "object_record_id",
                "observation_id",
            }
            relation_values = self.state.get("relations", {})
            archived_relations = self.state.setdefault("out_of_scope_relations", {})
            if isinstance(relation_values, dict):
                for relation_id, relation in list(relation_values.items()):
                    relation_source_ids = (
                        referenced_ids(relation, source_reference_keys) & blocked_ids
                    )
                    relation_record_ids = (
                        referenced_ids(relation, record_reference_keys) & quarantined_record_ids
                    )
                    if relation_source_ids or relation_record_ids:
                        scope_impact_tokens.update(
                            _recommendation_scope_tokens(
                                relation, assets_by_id=assets_by_id, units_by_id=scope_units
                            )
                        )
                        scope_impact_tokens.update(
                            _recommendation_scope_tokens(
                                [scope_units.get(source_id) for source_id in relation_source_ids],
                                assets_by_id=assets_by_id,
                                units_by_id=scope_units,
                            )
                        )
                        archived = (
                            dict(relation) if isinstance(relation, Mapping) else {"value": relation}
                        )
                        archived["task_scope_disposition"] = "out_of_scope"
                        archived["task_scope_reason"] = "depends_on_out_of_scope_source_evidence"
                        archived_relations[relation_id] = archived
                        relation_values.pop(relation_id, None)

            review_keys = (
                "reviews",
                "manual_review",
                "literal_reviews",
                "transcriptions",
                "normalizations",
            )
            for key in review_keys:
                values = self.state.get(key)
                if not isinstance(values, (list, dict)):
                    continue
                is_mapping = isinstance(values, dict)
                active = {} if is_mapping else []
                archived_values = self.state.setdefault(
                    "out_of_scope_" + key, {} if is_mapping else []
                )
                entries = values.items() if is_mapping else enumerate(values)
                for item_id, value in entries:
                    review_source_ids = referenced_ids(value, source_reference_keys) & blocked_ids
                    review_record_ids = (
                        referenced_ids(value, record_reference_keys) & quarantined_record_ids
                    )
                    if review_source_ids or review_record_ids:
                        scope_impact_tokens.update(
                            _recommendation_scope_tokens(
                                value, assets_by_id=assets_by_id, units_by_id=scope_units
                            )
                        )
                        scope_impact_tokens.update(
                            _recommendation_scope_tokens(
                                [scope_units.get(source_id) for source_id in review_source_ids],
                                assets_by_id=assets_by_id,
                                units_by_id=scope_units,
                            )
                        )
                        archived = dict(value) if isinstance(value, Mapping) else {"value": value}
                        archived["task_scope_disposition"] = "out_of_scope"
                        if is_mapping:
                            archived_values[item_id] = archived
                        else:
                            archived_values.append(archived)
                    elif is_mapping:
                        active[item_id] = value
                    else:
                        active.append(value)
                self.state[key] = active

            for key in ("verification", "verification_receipts", "review_attempts"):
                values = self.state.get(key)
                if not isinstance(values, Mapping):
                    continue
                self.state[key] = {
                    item_id: item
                    for item_id, item in values.items()
                    if str(item_id) not in quarantined_record_ids
                    and not (
                        referenced_ids(item, source_reference_keys) & blocked_ids
                        or referenced_ids(item, record_reference_keys) & quarantined_record_ids
                    )
                }
                for item_id, item in values.items():
                    source_ids = referenced_ids(item, source_reference_keys) & blocked_ids
                    record_ids = (
                        referenced_ids(item, record_reference_keys) & quarantined_record_ids
                    )
                    if str(item_id) in quarantined_record_ids or source_ids or record_ids:
                        scope_impact_tokens.update(
                            _recommendation_scope_tokens(
                                item, assets_by_id=assets_by_id, units_by_id=scope_units
                            )
                        )
                        scope_impact_tokens.update(
                            _recommendation_scope_tokens(
                                [scope_units.get(source_id) for source_id in source_ids],
                                assets_by_id=assets_by_id,
                                units_by_id=scope_units,
                            )
                        )

            for key in ("active_evidence_ids", "active_image_ids", "active_source_units"):
                values = self.state.get(key)
                if isinstance(values, list):
                    self.state[key] = [item for item in values if item not in blocked_ids]
            assessments = self.state.get("source_assessments")
            if isinstance(assessments, Mapping):
                self.state["source_assessments"] = {
                    unit_id: assessment
                    for unit_id, assessment in assessments.items()
                    if unit_id not in blocked_ids
                }
            recovery = {
                "coverage_hint": (
                    f"{len(blocked_ids)} source unit(s) are outside the validated recommendation main-body scope. "
                    "Only observations and derived records that cite them are excluded; unused catalog entries "
                    "do not invalidate completed main-body results."
                ),
                "recovery": (
                    "Continue from validated complete main-body batches. If a used source was quarantined, the next "
                    "normal recommendation run rebuilds aggregate outputs from eligible main-body assets and reuses only "
                    "unaffected paper checkpoints."
                ),
                "blocked_source_ids": sorted(blocked_ids),
                "blocked_asset_ids": sorted(blocked_asset_ids),
            }
            self.state["source_scope_recovery"] = recovery
        allowed_asset_ids = {
            str(asset.get("asset_id") or "")
            for asset in assets
            if self.task_contract.permits_materialization(asset, assets)
        }
        self.catalog = allowed_catalog
        self.manifest = {
            **self.manifest,
            "assets": [
                asset
                for asset in self.manifest.get("assets", ())
                if str(asset.get("asset_id") or "") in allowed_asset_ids
            ],
        }
        from pipeline.curator_parsing.sources.file_tools import ArticleScopedFileTools

        self.files = ArticleScopedFileTools(
            self.manifest,
            article_id=self.request.scope.article_id,
            temp_root=self.root / "source_work",
        )
        self.state["catalog"] = self.catalog
        self.state["expanded_catalog"] = {
            unit_id: unit
            for unit_id, unit in self.state.get("expanded_catalog", {}).items()
            if unit_id in allowed_catalog
        }
        self.state["expanded_assets"] = [
            asset
            for asset in self.state.get("expanded_assets", ())
            if str(asset.get("asset_id") or "") in allowed_asset_ids
        ]
        if blocked_ids and scope_impact_tokens:
            self._invalidate_out_of_scope_recommendation_results(
                self.state.get("source_scope_recovery", {}), scope_impact_tokens
            )
        signature = self._catalog_signature(self.catalog)
        if signature != getattr(self, "_catalog_snapshot", signature):
            self.state["catalog_revision"] = int(self.state.get("catalog_revision", 0)) + 1
            self._catalog_snapshot = signature
        self._invalidate_task_asset_rows_cache()
        if blocked_ids:
            self.save()

    def _invalidate_out_of_scope_recommendation_results(
        self, recovery: Mapping[str, Any], source_tokens: set[str]
    ) -> None:
        """Mark only paper checkpoints and deliveries tied to quarantined evidence."""
        reason = "a recommendation source dependency was quarantined by task scope"
        output_dir = self.run_root / "recommendation_sweep" / "output"
        papers_dir = output_dir / "papers"
        affected_keys: set[str] = set()

        if papers_dir.is_dir():
            for path in papers_dir.glob("*.json"):
                if path.is_symlink() or not path.is_file():
                    continue
                try:
                    cached = json.loads(path.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    continue
                if not isinstance(cached, dict) or cached.get("status") != "success":
                    continue
                if not (_recommendation_scope_tokens(cached) & source_tokens):
                    continue
                key = str(cached.get("candidate_key") or "")
                if key:
                    affected_keys.add(key)
                cached.update(status="scope_invalidated", invalidated_reason=reason)
                _json_write(path, cached)

        # Root JSONL rows are retained for recovery, but they identify stale papers too.
        for name in ("paper_relevance.jsonl", "target_interest_records.jsonl"):
            path = output_dir / name
            if not path.is_file():
                continue
            try:
                rows = [
                    json.loads(line)
                    for line in path.read_text(encoding="utf-8").splitlines()
                    if line.strip()
                ]
            except (OSError, ValueError):
                continue
            for row in rows:
                if isinstance(row, Mapping) and _recommendation_scope_tokens(row) & source_tokens:
                    key = str(row.get("candidate_key") or row.get("paper_id") or "")
                    if key:
                        affected_keys.add(key)

        pending = {
            "status": "pending_rebuild",
            "affected_candidate_keys": sorted(affected_keys),
            "reason": reason,
            "scope_recovery": dict(recovery),
        }
        self.state["recommendation_sweep_rebuild_pending"] = pending
        self.state.pop("recommendation_sweep", None)
        last_result = self.state.get("last_result")
        if isinstance(last_result, Mapping):
            updated = dict(last_result)
            updated["status"] = "partial"
            updated.pop("recommendation_sweep", None)
            updated["recommendation_rebuild_pending"] = pending
            unresolved = list(updated.get("unresolved") or [])
            unresolved.append(
                {
                    "reason": "out_of_scope_source_quarantined",
                    "candidate_keys": sorted(affected_keys),
                    "detail": reason,
                }
            )
            updated["unresolved"] = unresolved
            if isinstance(updated.get("artifacts"), Mapping):
                updated["artifacts"] = {
                    key: value
                    for key, value in updated["artifacts"].items()
                    if "recommendation" not in str(key).casefold()
                }
            self.state["last_result"] = updated

        if output_dir.is_dir():
            summary_path = output_dir / "summary.json"
            if summary_path.is_file():
                try:
                    summary = json.loads(summary_path.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    summary = {}
                if isinstance(summary, dict):
                    summary.update(
                        status="partial",
                        rebuild_pending=True,
                        invalidated_candidate_keys=sorted(affected_keys),
                        scope_recovery=dict(recovery),
                    )
                    _json_write(summary_path, summary)

        def clear_recommendation_artifacts(payload):
            for section_name in ("collection", "source_verification"):
                section = payload.get(section_name)
                if not isinstance(section, Mapping):
                    continue
                section = dict(section)
                artifacts = section.get("artifacts")
                if isinstance(artifacts, Mapping):
                    section["artifacts"] = {
                        key: value
                        for key, value in artifacts.items()
                        if "recommendation" not in str(key).casefold()
                        and "recommendation_sweep" not in str(value).casefold()
                    }
                payload[section_name] = section
            artifacts = payload.get("artifacts")
            if isinstance(artifacts, Mapping):
                payload["artifacts"] = {
                    key: value
                    for key, value in artifacts.items()
                    if "recommendation" not in str(key).casefold()
                }
            delivery = payload.get("delivery")
            if not isinstance(delivery, Mapping):
                return
            delivery = dict(delivery)
            delivery["status"] = "partial"
            collection = delivery.get("collection")
            if isinstance(collection, Mapping):
                collection = dict(collection)
                artifacts = collection.get("artifacts")
                if isinstance(artifacts, Mapping):
                    collection["artifacts"] = {
                        key: value
                        for key, value in artifacts.items()
                        if "recommendation" not in str(key).casefold()
                        and "recommendation_sweep" not in str(value).casefold()
                    }
                delivery["collection"] = collection
            consumers = delivery.get("consumers")
            if isinstance(consumers, Mapping):
                delivery["consumers"] = {
                    name: (
                        {**dict(item), "status": "partial", "artifact": None}
                        if isinstance(item, Mapping)
                        and (
                            "recommendation" in str(name).casefold()
                            or "recommendation_sweep" in str(item.get("artifact") or "").casefold()
                        )
                        else item
                    )
                    for name, item in consumers.items()
                }
            payload["delivery"] = delivery

        for filename in ("run_result.json", "run_manifest.json"):
            path = self.run_root / filename
            if not path.is_file():
                continue
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if not isinstance(payload, dict):
                continue
            payload.update(status="partial", collection_status="partial")
            payload.pop("recommendation_sweep", None)
            payload["recommendation_rebuild_pending"] = pending
            clear_recommendation_artifacts(payload)
            _json_write(path, payload)

        for relative in ("delivery/report.json",):
            path = self.run_root / relative
            if not path.is_file():
                continue
            try:
                report = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if not isinstance(report, dict):
                continue
            report["status"] = "partial"
            report["recommendation_rebuild_pending"] = pending
            clear_recommendation_artifacts(report)
            _json_write(path, report)

    def _filter_source_only_definitions(self, definitions):
        """Keep local inventory/materialisation tools for fixed supplied sources."""
        values = list(definitions)
        if not self.source_only:
            return values
        return [
            tool
            for tool in values
            if _tool_name(tool) not in _SOURCE_ONLY_DISALLOWED_ACQUISITION_TOOLS
        ]

    def _append_external_definitions(self) -> None:
        ext_map = getattr(self, "_external_tools", {})
        if not ext_map:
            return
        existing = {_tool_name(item) for item in self.definitions}
        for ext_t in ext_map.values():
            if ext_t.name not in existing:
                self.definitions.append(ext_t.as_openai_tool())

    def refresh_definitions(self):
        """Expose task-scoped source operations after materialization."""
        self._apply_task_source_scope()
        if self.task == "recommendation":
            self.definitions = self._filter_source_only_definitions(
                getattr(self, "additional_tools", ())
            )
            self._append_external_definitions()
            return
        super().refresh_definitions()
        if self.catalog or self.state.get("observed") or self.state.get("records"):
            self.definitions = self._filter_source_only_definitions(self.definitions)
            self._append_external_definitions()
            return
        # Empty tasks can inventory/materialize fixed inputs, then reading tools
        # become available automatically when real source units are registered.
        context_tools = {
            "update_notebook",
            "read_history",
            "read_memory",
            "inspect_state",
            "focus_sources",
            "reading_guide",
            "inspect_environment",
        }
        context_tools.update(
            _tool_name(tool)
            for tool in self.additional_tools
            if _tool_name(tool) not in _SOURCE_ONLY_DISALLOWED_ACQUISITION_TOOLS
            or not self.source_only
        )
        self.definitions = self._filter_source_only_definitions(
            [tool for tool in self.definitions if _tool_name(tool) in context_tools]
        )
        self._append_external_definitions()

    def unit(self, uid):
        unit = super().unit(uid)
        if not self._task_unit_allowed(unit):
            raise ValueError("source unit is outside the declared Curator task scope")
        return unit

    def observed(self, ids):
        units = super().observed(ids)
        if any(not self._task_unit_allowed(unit) for unit in units):
            raise ValueError("evidence is outside the declared Curator task scope")
        return units

    @property
    def acquisition(self) -> Any:
        return self._acquisition

    def _acquisition_definitions(self) -> list[Mapping[str, Any]]:
        definitions = getattr(self._acquisition, "definitions", ())
        if callable(definitions):
            definitions = definitions()
        if definitions is None:
            return []
        if not isinstance(definitions, (list, tuple)):
            raise TypeError("AcquisitionTools.definitions must be a list of tool schemas")
        return [dict(item) for item in definitions]

    def _acquisition_names(self) -> set[str]:
        names = {_tool_name(item) for item in self.additional_tools}
        names.discard("")
        declared = getattr(self._acquisition, "_TOOL_NAMES", ())
        names.update(str(item) for item in declared if item)
        return names - set(getattr(self, "_external_tools", {}).keys())

    def _pending_from_acquisition(self) -> list[dict[str, Any]]:
        if self._acquisition is None:
            return []
        pending = getattr(self._acquisition, "pending", None)
        if callable(pending):
            pending = pending()
        if pending is None:
            pending = self.state.get("acquisition_pending")
        if pending is None:
            assessment = getattr(self._acquisition, "_assessment", None)
            if isinstance(assessment, Mapping):
                pending = assessment.get("pending")
        if pending is None:
            private = getattr(self._acquisition, "_pending_items", None)
            if callable(private):
                pending = private()
        if isinstance(pending, Mapping):
            pending = [dict(pending)]
        if not isinstance(pending, (list, tuple)):
            return []
        rows = [
            dict(item) if isinstance(item, Mapping) else {"reason": str(item)} for item in pending
        ]
        if self.task_contract.task is CuratorTask.RECOMMENDATION:
            assets = self._task_asset_rows()
            rows = [item for item in rows if self.task_contract.keeps_pending_item(item, assets)]
        return rows

    def _asset_count(self) -> int:
        assets = getattr(self._acquisition, "assets", None)
        if assets is not None:
            try:
                return len(assets)
            except TypeError:
                pass
        assets = self.manifest.get("assets") or []
        return len(assets) if isinstance(assets, (list, tuple)) else 0

    def _acquisition_assessment(self) -> dict[str, Any]:
        """Return the explicit acquisition assessment without starting a tool call."""
        if self._acquisition is None:
            return {}
        assessment = getattr(self._acquisition, "assessment", None)
        if callable(assessment):
            assessment = assessment()
        if isinstance(assessment, Mapping):
            return dict(assessment)
        assessment = getattr(self._acquisition, "_assessment", None)
        if isinstance(assessment, Mapping):
            return dict(assessment)
        state_assessment = self.state.get("acquisition", {}).get("assessment")
        return dict(state_assessment) if isinstance(state_assessment, Mapping) else {}

    def _acquisition_article_count(self) -> int:
        articles = getattr(self._acquisition, "_articles", None)
        if isinstance(articles, Mapping):
            return len(articles)
        articles = self.state.get("acquisition_articles") or ()
        return len(articles) if isinstance(articles, (list, tuple)) else 0

    def _has_search_receipt(self) -> bool:
        searches = getattr(self._acquisition, "_searches", None)
        if isinstance(searches, (list, tuple)):
            return bool(searches)
        searches = self.state.get("acquisition", {}).get("searches")
        return isinstance(searches, (list, tuple)) and bool(searches)

    def _allows_no_relevant_data(self, assessment: Mapping[str, Any]) -> bool:
        """Allow an empty result only after a recorded real search says so."""
        return (
            str(assessment.get("status") or "") == "complete"
            and str(assessment.get("disposition") or "") == "no_relevant_data"
            and self._asset_count() == 0
            and self._acquisition_article_count() == 0
            and self._has_search_receipt()
        )

    def pending_source_requests(self):
        """Expose acquisition gaps through ArticleAgent's submit contract."""
        inherited = list(super().pending_source_requests())
        pending = self._pending_from_acquisition()
        assessment = self._acquisition_assessment()
        assessment_open = bool(assessment) and str(assessment.get("status") or "") != "complete"
        if not pending and (not assessment_open or self._asset_count() > 0):
            return inherited
        if not any(
            isinstance(item, Mapping) and item.get("kind") == "acquisition" for item in inherited
        ):
            page_limit = 8
            wire_pending = []
            link_summary = getattr(self._acquisition, "_link_summary", None)
            for item in pending[:page_limit]:
                if not isinstance(item, Mapping):
                    wire_pending.append(item)
                    continue
                view = dict(item)
                links = list(view.pop("available_links", ()) or ())
                if links:
                    view["available_link_count"] = len(links)
                    if callable(link_summary):
                        view["available_links_head"] = [link_summary(link) for link in links[:3]]
                view.pop("observed_metadata", None)
                wire_pending.append(view)
            inherited.append(
                {
                    "kind": "acquisition",
                    "task_scope": self.request.scope.article_id,
                    "pending": wire_pending,
                    "pending_count": len(pending),
                    "pending_page": {
                        "offset": 0,
                        "limit": page_limit,
                        "total": len(pending),
                        "next_offset": page_limit if len(pending) > page_limit else None,
                        "next_action": (
                            {
                                "tool": "acquisition_status",
                                "args": {
                                    "detail": "summary",
                                    "offset": page_limit,
                                    "limit": page_limit,
                                },
                            }
                            if len(pending) > page_limit
                            else None
                        ),
                    },
                    "reason": assessment.get("reason")
                    or "Acquisition coverage remains open; acquire or explicitly assess the missing scope.",
                }
            )
        return inherited

    def reading_system(self):
        if self.task == "recommendation":
            return self.task_contract.prompt_instruction
        system = super().reading_system()
        available = {_tool_name(tool) for tool in self.definitions}
        source_workflow = build_source_workflow(
            source_only=self.source_only,
            available=available,
            acquisition_route=self.acquisition_route,
        )
        return (
            system
            + "\n\n"
            + (
                "You are the unified Curator agent. The execution scope ID is an internal task identifier; "
                "it is not a scientific article identity. Preserve real metadata for every acquired article "
                "(PMID, PMCID, DOI, title, authors/journal/date when available, provider and source URL) "
                "inside acquisition provenance and the records' source context.\n"
                + (
                    "Curator multi-channel capabilities (when enabled in the tool list): "
                    "1) Public databases channel: call query_public_databases for IEDB, VDJdb, and McPAS-TCR across all four MHC domains. "
                    "2) Literature & supplement channel: call search_literature (optionally with sources=['all'] or any subset of "
                    "['europe_pmc', 'openalex', 'crossref', 'semantic_scholar', 'pubmed']), acquire full-text/supplementary files, "
                    "then materialize and read with article and supplementary-file tools. "
                    "3) Decoupled external-repository channel: when articles cite Zenodo, GitHub, GEO (GSE/GSM), or Figshare datasets, "
                    "use discover_external_repositories -> inspect_external_repository -> parse_external_repository in the isolated "
                    "external-repository workspace rather than mixing large external tables into article and supplementary-file reading units.\n"
                )
                + f"Declared task contract:\n{self.task_contract.prompt_instruction}\n"
                f"Overall user goal:\n{self.goal}\n" + source_workflow
            )
        )

    def planner_phase_request(self, definitions):
        """Let the ordinary planner choose when to inspect, extract, or submit."""
        return None

    def _needs_acquisition_scope_decision(self):
        """Do not require a second vote when no concrete acquisition gap exists.

        Pending acquisition items and route violations remain visible through the
        regular acquisition tools and terminal guard. An empty assessment by
        itself is bookkeeping, not work the parser must perform before delivery.
        """
        return False

    def planner_phase_tools(self, definitions):
        """Keep extraction, acquisition, and submit tools available together."""
        return definitions

    def can_finish(self):
        """Apply structural and real technical checks, not acquisition bookkeeping."""
        return super().can_finish()

    def _acquisition_route_feedback(self) -> dict[str, Any] | None:
        checker = getattr(getattr(self, "_acquisition", None), "acquisition_route_status", None)
        if not callable(checker):
            return None
        route_status = checker()
        violations = list(route_status.get("violations") or [])
        if not violations:
            return None
        return {
            "code": "acquisition_route_pending",
            "route_policy": route_status.get("policy", self.acquisition_route),
            "violations": violations,
            "next_tool": "acquisition_status",
            "instruction": "This records the observed route policy and outstanding actions. Use the available material to judge whether they affect the requested task; do not repeat unchanged calls or treat route state as a scientific conclusion. Report your completion_status from that judgement.",
        }

    def _acquisition_completion_feedback(self) -> dict[str, Any] | None:
        """Expose acquisition facts as context; the model decides task completion."""
        route_feedback = self._acquisition_route_feedback()
        assessment = self._acquisition_assessment()
        pending = self._pending_from_acquisition()
        asset_count = self._asset_count()
        assessment_status = str(assessment.get("status") or "")
        if (
            route_feedback is None
            and not pending
            and asset_count > 0
            and (not assessment or assessment_status == "complete")
        ):
            return None
        return {
            "route_feedback": route_feedback,
            "assessment_status": assessment_status or None,
            "pending": pending,
            "asset_count": asset_count,
            "instruction": (
                "This is factual acquisition context, not a completion gate. Do not make an extra "
                "assessment call or continue acquisition solely to close bookkeeping. Judge whether "
                "the material you have read satisfies the task. If a missing source affects the "
                "requested result, name it as a limitation and report your own completion_status."
            ),
        }

    def _project_acquisition_completion(self, context):
        feedback = self._acquisition_completion_feedback()
        if feedback is None:
            return context
        completion = context.setdefault("completion", {})
        completion["acquisition_state"] = feedback
        instruction = str(completion.get("instruction") or "").strip()
        note = feedback["instruction"]
        if note not in instruction:
            completion["instruction"] = (instruction + " " + note).strip()
        return context

    def _wire_acquisition_directory(self) -> dict[str, Any] | None:
        """Build the bounded acquisition index from canonical saved state."""
        # Source-only continuation phases remove directory actions, but any
        # scope-recovery guidance must remain visible while the task continues.
        has_acquisition_tools = "acquisition_status" in {
            _tool_name(tool) for tool in self.definitions
        }
        directory = getattr(self._acquisition, "acquisition_directory", None)
        value = directory() if has_acquisition_tools and callable(directory) else None
        from core_engine.curator.task_contract import sanitize_acquisition_payload

        projected = dict(value) if isinstance(value, Mapping) else {}
        if self.task_contract.task is CuratorTask.RECOMMENDATION:
            projected = sanitize_acquisition_payload(projected, navigation_only=True)
        recovery = self.state.get("source_scope_recovery")
        if isinstance(recovery, Mapping):
            projected["source_scope_recovery"] = dict(recovery)
        feedback = self._acquisition_completion_feedback()
        if feedback is not None:
            projected["completion_blocker"] = feedback
        return projected or None

    def wire_messages(self, *, system=None, tools=None, additional_context_chars=0):
        """Keep acquisition links addressable after recent browser receipts age out."""
        if self.task == "recommendation":
            # Stage runners own their dialogue; do not expose the shared
            # ArticleAgent notebook, records or previous parsing conversations.
            return [
                {
                    "role": "user",
                    "content": json.dumps(
                        {
                            "acquisition_directory": self._wire_acquisition_directory(),
                        },
                        ensure_ascii=False,
                        default=str,
                    ),
                }
            ]
        directory = self._wire_acquisition_directory()
        directory_chars = (
            len(json.dumps({"acquisition_directory": directory}, ensure_ascii=False, default=str))
            if directory is not None
            else 0
        )
        messages = super().wire_messages(
            system=system,
            tools=tools,
            additional_context_chars=additional_context_chars + directory_chars,
        )
        if directory is None or not messages:
            return messages
        first = messages[0]
        if first.get("role") != "user":
            return messages
        try:
            context = json.loads(first.get("content") or "")
        except (TypeError, ValueError):
            return messages
        if not isinstance(context, dict):
            return messages
        context["acquisition_directory"] = directory
        context = self._project_acquisition_completion(context)
        updated = dict(first)
        updated["content"] = json.dumps(context, ensure_ascii=False, default=str)
        messages[0] = updated
        return messages

    def call(self, name, args, *, persist=True):
        """Dispatch acquisition or external plugin actions into the persistent Curator session."""
        ext_map = getattr(self, "_external_tools", {})
        if name in ext_map:
            ext_out = ext_map[name].handler(dict(args or {}))
            if not isinstance(ext_out, dict):
                ext_out = {"status": "ok", "result": ext_out}
            ext_out = dict(ext_out)
            ext_out.setdefault("finished", False)
            self.state.setdefault("external_tool_calls", []).append(
                {
                    "tool_name": name,
                    "arguments": dict(args or {}),
                    "status": ext_out.get("status", "ok"),
                }
            )
            if persist:
                self.save()
            return ext_out
        if self.source_only and name in _SOURCE_ONLY_DISALLOWED_ACQUISITION_TOOLS:
            raise ValueError("source-only mode does not permit discovery or online acquisition")
        if self.task == "recommendation" and name not in self._acquisition_names():
            raise ValueError("tool is outside the recommendation acquisition scope")
        if name == "submit":
            route_feedback = self._acquisition_route_feedback()
            if route_feedback is not None:
                return {
                    "ok": False,
                    "finished": False,
                    "status": "acquisition_route_pending",
                    "acquisition_blocker": route_feedback,
                    "next_action": route_feedback["instruction"],
                }
        if name not in self._acquisition_names():
            result = super().call(name, args, persist=persist)
            if name == "submit" and not result.get("finished"):
                feedback = self._acquisition_completion_feedback()
                if feedback is not None:
                    result["acquisition_state"] = feedback
            if name == "assess_sources":
                completed = {
                    uid
                    for uid, decision in self.state["source_assessments"].items()
                    if decision.get("status", "complete") == "complete"
                }
                selected = [
                    uid
                    for uid in self.state["active_image_ids"]
                    if not (self.source_roots([uid]) and self.source_roots([uid]) <= completed)
                ]
                if selected != self.state["active_image_ids"]:
                    self.state["active_image_ids"] = selected
                    if persist:
                        self.save()
            return result
        progress_ids_before = self._acquisition_progress_ids(self._acquisition)
        pending_candidates_before = self._pending_acquisition_candidate_ids(self._acquisition)
        assessment_before = self._acquisition_assessment_progress_view(self._acquisition)
        result = self._acquisition.call(name, args or {})
        restore = getattr(self._acquisition, "restore", None)
        if callable(restore):
            restore(self)
        self._invalidate_task_asset_rows_cache()
        self._restore_acquisition_metadata(persist=persist)
        progress_delta = self._acquisition_progress_ids(self._acquisition) - progress_ids_before
        new_candidates = {identifier for kind, identifier in progress_delta if kind == "candidate"}
        other_new_ids = any(kind != "candidate" for kind, _ in progress_delta)
        assessment_changed = (
            self._acquisition_assessment_progress_view(self._acquisition) != assessment_before
        )
        if (
            other_new_ids
            or assessment_changed
            or (new_candidates and not pending_candidates_before)
        ):
            self._mark_semantic_progress()
        if not isinstance(result, dict):
            result = {"status": "success", "result": result}
        # Acquisition and scientific output are separate operations. The model
        # can submit supported results when ready; actual acquisition failures
        # remain visible through pending and completion feedback.
        result = dict(result)
        result["finished"] = False
        result.setdefault("pending", self._pending_from_acquisition())
        if name == "acquisition_status":
            feedback = self._acquisition_completion_feedback()
            if feedback is not None:
                result["acquisition_context"] = feedback
        if self.task == "recommendation" and name == "run_sources":
            from .recommendation import eligible_main_body_assets

            if eligible_main_body_assets(self):
                result["finished"] = True
                result["record_ids"] = []
        if persist:
            self.save()
        return result

    def _guard_terminal(self, result: Mapping[str, Any]) -> dict[str, Any]:
        guarded = dict(result)
        unresolved = list(guarded.get("unresolved") or [])
        route_feedback = self._acquisition_route_feedback()
        pending = self._pending_from_acquisition()
        assessment = self._acquisition_assessment()
        asset_count = self._asset_count()
        acquisition_state = {
            "asset_count": asset_count,
            "pending": pending,
            "assessment_status": str(assessment.get("status") or "") or None,
            "route_feedback": route_feedback,
        }
        if (
            route_feedback is not None
            or pending
            or asset_count <= 0
            or (assessment and assessment.get("status") != "complete")
        ):
            guarded["acquisition_state"] = acquisition_state

        if "execution_status" not in guarded:
            if guarded.get("completion_status") in {"complete", "incomplete"}:
                guarded["execution_status"] = "complete"
            elif guarded.get("status") == "complete":
                guarded["execution_status"] = "complete"
            else:
                guarded["execution_status"] = guarded.get("status", "partial")
        if unresolved:
            guarded["unresolved"] = unresolved
        return guarded

    def run(self):
        if self.task == "recommendation":
            from .recommendation import (
                _article_for_asset,
                _article_id,
                _requested_articles,
                eligible_main_body_assets,
                run_recommendation,
                screen_recommendation_articles,
            )
            from pipeline.curator_parsing.stage_scope import run_acquisition_stages

            requested = _requested_articles(self, eligible_main_body_assets(self))
            screening = screen_recommendation_articles(self, requested) if requested else {}
            explicitly_excluded = bool(screening) and all(
                decision.get("decision") == "excluded" for decision in screening.values()
            )

            def acquire_recommendation_body():
                # Acquisition has separate stage prompts, tools and memory. It
                # must never enter ArticleAgent's Trainer reading/submit loop.
                excluded_ids = {
                    article_id
                    for article_id, decision in screening.items()
                    if decision.get("decision") == "excluded"
                }
                removed: dict[str, Any] = {}
                for name in ("_candidate_articles", "_articles"):
                    values = getattr(self._acquisition, name, None)
                    if not isinstance(values, dict):
                        continue
                    removed[name] = {
                        article_id: values.pop(article_id)
                        for article_id in list(values)
                        if article_id in excluded_ids
                    }
                search_candidates = getattr(self._acquisition, "_search_candidates", None)
                if isinstance(search_candidates, dict):
                    removed["_search_candidates"] = {
                        url: search_candidates.pop(url)
                        for url in list(search_candidates)
                        if search_candidates[url] in excluded_ids
                    }
                try:
                    return run_acquisition_stages(self)
                finally:
                    for name, values in removed.items():
                        target = getattr(self._acquisition, name, None)
                        if isinstance(target, dict):
                            target.update(values)
                    persist = getattr(self._acquisition, "_persist", None)
                    if removed and callable(persist):
                        persist()
                    self.state.pop("recommendation_body_retry", None)
                    self.save()

            if explicitly_excluded or eligible_main_body_assets(self):
                result = run_recommendation(self)
            else:
                handoff = acquire_recommendation_body()
                self.state["acquisition_handoff"] = handoff.to_dict()
                if eligible_main_body_assets(self):
                    result = run_recommendation(self)
                else:
                    previous = self.state.get("last_result")
                    if (
                        isinstance(previous, Mapping)
                        and previous.get("task") == "recommendation"
                        and self.state.get("recommendation_failed_asset_ids")
                    ):
                        result = dict(previous)
                    else:
                        result = {
                            "status": "partial",
                            "task": "recommendation",
                            "findings": [],
                            "unresolved": handoff.to_dict().get("unresolved")
                            or [{"reason": "main_body_unavailable"}],
                        }

            sweep = result.get("recommendation_sweep") if isinstance(result, Mapping) else None
            body_failures = sweep.get("body_read_failures") if isinstance(sweep, Mapping) else None
            if isinstance(body_failures, list) and body_failures:
                failed_articles = {
                    str(row.get("article_id") or "")
                    for row in body_failures
                    if isinstance(row, Mapping) and row.get("article_id")
                }
                handoff = acquire_recommendation_body()
                handoff_value = handoff.to_dict()
                self.state["acquisition_handoff"] = handoff_value
                alternatives = [
                    asset
                    for asset in eligible_main_body_assets(self)
                    if _article_id(_article_for_asset(self, asset)) in failed_articles
                ]
                if alternatives:
                    result = run_recommendation(self)
                else:
                    sweep = result.get("recommendation_sweep")
                    if isinstance(sweep, dict):
                        sweep["alternative_acquisition"] = handoff_value
        else:
            result = self._guard_terminal(super().run())
        self.state["last_result"] = result
        self.state["acquisition_pending"] = self._pending_from_acquisition()
        self.save()
        return result

    def close(self) -> None:
        """Close browser resources and persist acquisition receipts."""
        close = getattr(self._acquisition, "close", None)
        try:
            if callable(close):
                close()
        finally:
            self.save()
            checkpoint = getattr(self.backend, "record_active_elapsed", None)
            if callable(checkpoint):
                checkpoint()

    @staticmethod
    def _article_metadata(value: Any) -> dict[str, Any]:
        if not isinstance(value, Mapping):
            return {}
        article = dict(value)
        identifier = str(article.get("article_id") or article.get("stable_id") or "").strip()
        if not identifier:
            for key, prefix in (("pmid", "PMID:"), ("pmcid", "PMCID:"), ("doi", "DOI:")):
                candidate = str(article.get(key) or "").strip()
                if candidate:
                    identifier = prefix + candidate
                    break
        if not identifier:
            return {}
        article["article_id"] = identifier
        return article

    def _restore_acquisition_metadata(self, *, persist: bool = True) -> bool:
        """Merge already-saved search metadata into acquired article identities.

        A resumed run can have a complete ``candidate_articles`` row while the
        older acquired ``articles`` row only contains DOI/title/url.  Carry the
        candidate's public metadata (especially authors) back through assets,
        source units, and record provenance.  The candidate is used only when
        its identity matches an actually acquired article; no metadata is
        guessed from the task or from a different search result.
        """
        acquisition = self._acquisition
        articles = getattr(acquisition, "_articles", None)
        candidates = getattr(acquisition, "_candidate_articles", None)
        if not isinstance(articles, Mapping) or not isinstance(candidates, Mapping):
            return False

        def identity(value: Any) -> tuple[str, str]:
            article = self._article_metadata(value)
            return (
                str(article.get("article_id") or ""),
                str(article.get("doi") or "").strip().lower(),
            )

        candidate_by_id: dict[str, Mapping[str, Any]] = {}
        candidate_by_doi: dict[str, Mapping[str, Any]] = {}
        for candidate in candidates.values():
            if not isinstance(candidate, Mapping):
                continue
            article_id, doi = identity(candidate)
            if article_id:
                candidate_by_id[article_id] = candidate
            if doi:
                candidate_by_doi[doi] = candidate

        def candidate_for(value: Any) -> Mapping[str, Any] | None:
            article_id, doi = identity(value)
            return candidate_by_id.get(article_id) or candidate_by_doi.get(doi)

        def merge(current: Any, complete: Mapping[str, Any]) -> dict[str, Any]:
            existing = dict(current) if isinstance(current, Mapping) else {}
            merged = dict(complete)
            # Preserve acquired URL/locator values and other non-empty fields;
            # fill only absent or empty fields from the source-backed candidate.
            for key, value in existing.items():
                if value not in (None, "", [], {}):
                    merged[key] = value
                elif key not in merged:
                    merged[key] = value
            return merged

        changed = False
        for key, current in list(articles.items()):
            complete = candidate_for(current)
            if complete is None:
                continue
            merged = merge(current, complete)
            if merged != current:
                articles[key] = merged
                changed = True

        acquired_by_id: dict[str, Mapping[str, Any]] = {}
        acquired_by_doi: dict[str, Mapping[str, Any]] = {}
        for article in articles.values():
            article_id, doi = identity(article)
            if article_id:
                acquired_by_id[article_id] = article
            if doi:
                acquired_by_doi[doi] = article

        def acquired_for(value: Any, asset_id: str = "") -> Mapping[str, Any] | None:
            article_id, doi = identity(value)
            return acquired_by_id.get(article_id) or acquired_by_doi.get(doi)

        asset_articles: dict[str, Mapping[str, Any]] = {}
        assets = getattr(acquisition, "_assets", {})
        if isinstance(assets, Mapping):
            for asset_id, asset in assets.items():
                if not isinstance(asset, dict):
                    continue
                asset_key = str(asset_id or asset.get("asset_id") or "")
                current = asset.get("original_article")
                complete = acquired_for(current, asset_key)
                if complete is not None:
                    merged = merge(current, complete)
                    if merged != current:
                        asset["original_article"] = merged
                        changed = True
                    asset_articles[asset_key] = asset["original_article"]

        def walk(value: Any, inherited_asset_id: str = "") -> None:
            nonlocal changed
            if isinstance(value, dict):
                asset_id = str(value.get("asset_id") or inherited_asset_id or "")
                if "original_article" in value:
                    current = value.get("original_article")
                    complete = acquired_for(current, asset_id)
                    if complete is None and asset_id:
                        complete = asset_articles.get(asset_id)
                    if complete is not None:
                        merged = merge(current, complete)
                        if merged != current:
                            value["original_article"] = merged
                            changed = True
                if isinstance(value.get("original_articles"), list):
                    merged_articles = []
                    for current in value["original_articles"]:
                        complete = acquired_for(current, asset_id)
                        merged_articles.append(
                            merge(current, complete) if complete is not None else current
                        )
                        if complete is not None and merged_articles[-1] != current:
                            changed = True
                    value["original_articles"] = merged_articles
                for key, child in list(value.items()):
                    if key == "original_article":
                        continue
                    walk(child, asset_id)
            elif isinstance(value, list):
                for child in value:
                    walk(child, inherited_asset_id)

        # The saved article session contains source locators in catalog,
        # observations, and record evidence. Updating all existing
        # ``original_article`` objects keeps export and resume behavior aligned.
        walk(self.manifest)
        walk(self.state)
        if isinstance(self.catalog, Mapping):
            walk(self.catalog)

        if changed:
            self.state["acquisition_articles"] = list(articles.values())
            self.state["acquisition_assets"] = (
                list(assets.values()) if isinstance(assets, Mapping) else []
            )
            acquisition_persist = getattr(acquisition, "_persist", None)
            if persist and callable(acquisition_persist):
                acquisition_persist()
            if persist:
                self.save()
        return changed

    def _unit_article_metadata(self, unit_id: Any) -> dict[str, Any]:
        """Resolve evidence through observed/parent units to original article metadata."""
        current = str(unit_id or "")
        visited: set[str] = set()
        while current and current not in visited:
            visited.add(current)
            unit = self.state.get("observed", {}).get(current) or self.catalog.get(current)
            if not isinstance(unit, Mapping):
                break
            candidates = [
                unit.get("original_article"),
                (unit.get("locator") or {}).get("original_article"),
                (unit.get("source") or {}).get("original_article"),
            ]
            for candidate in candidates:
                article = self._article_metadata(candidate)
                if article and article.get("article_id") != self.request.scope.article_id:
                    return article
            locator = unit.get("locator") or {}
            parent = unit.get("parent_unit_id") or locator.get("parent_unit_id")
            if not parent or str(parent) == current:
                break
            current = str(parent)
        asset_id = ""
        unit = self.state.get("observed", {}).get(str(unit_id)) or self.catalog.get(str(unit_id))
        if isinstance(unit, Mapping):
            asset_id = str(
                unit.get("asset_id") or (unit.get("locator") or {}).get("asset_id") or ""
            )
        for asset in getattr(self._acquisition, "assets", ()) or ():
            if (
                isinstance(asset, Mapping)
                and asset_id
                and str(asset.get("asset_id") or "") == asset_id
            ):
                article = self._article_metadata(asset.get("original_article"))
                if article and article.get("article_id") != self.request.scope.article_id:
                    return article
        return {}

    def _export_record(self, record: Mapping[str, Any]) -> dict[str, Any]:
        """Export records with scientific article identity separate from task scope."""
        exported = deepcopy(dict(record))
        source = dict(exported.get("source") or {})
        metadata: list[dict[str, Any]] = []
        seen: set[str] = set()

        def add(value: Any) -> None:
            article = self._article_metadata(value)
            identifier = str(article.get("article_id") or "")
            if identifier and identifier not in seen:
                # Unit receipts can carry a thin article identity. Recover
                # public author metadata only from the same acquired article.
                for candidate in getattr(self._acquisition, "_articles", {}).values():
                    acquired = self._article_metadata(candidate)
                    if acquired.get("article_id") == identifier:
                        article = {
                            **acquired,
                            **{
                                key: val
                                for key, val in article.items()
                                if val not in (None, "", [], {})
                            },
                        }
                        break
                seen.add(identifier)
                metadata.append(article)

        evidence_ids = source.get("evidence_ids") or []
        for evidence_id in evidence_ids if isinstance(evidence_ids, (list, tuple)) else ():
            add(self._unit_article_metadata(evidence_id))
        field_evidence = source.get("field_evidence_ids") or {}
        if isinstance(field_evidence, Mapping):
            for ids in field_evidence.values():
                for evidence_id in ids if isinstance(ids, (list, tuple)) else ():
                    add(self._unit_article_metadata(evidence_id))
        for locator in source.get("source_locators") or ():
            if isinstance(locator, Mapping):
                add(locator.get("original_article"))
        article_ids = [str(article["article_id"]) for article in metadata]
        source_urls: list[str] = []
        for article in metadata:
            for key in ("url", "source_url"):
                value = str(article.get(key) or "").strip()
                if value:
                    source_urls.append(value)
            links = article.get("fulltext_links") or ()
            if isinstance(links, (list, tuple)):
                source_urls.extend(str(value).strip() for value in links if str(value).strip())
            doi = str(article.get("doi") or "").strip()
            if doi:
                source_urls.append(doi if doi.startswith("http") else "https://doi.org/" + doi)
        for locator in source.get("source_locators") or ():
            if isinstance(locator, Mapping):
                for key in ("source_url", "final_url", "url"):
                    value = str(locator.get(key) or "").strip()
                    if value:
                        source_urls.append(value)
        exported["task_scope"] = self.request.scope.article_id
        exported["article_id"] = article_ids[0] if article_ids else None
        source["task_scope"] = self.request.scope.article_id
        source["article_ids"] = article_ids
        previous_articles = source.get("original_articles") or []
        if len(previous_articles) == 1 and source.get("authors") == previous_articles[0].get(
            "authors"
        ):
            source.pop("authors", None)
        source["original_articles"] = metadata
        # Author identity follows the original articles, not the task owner.
        if len(metadata) == 1 and metadata[0].get("authors"):
            source["authors"] = metadata[0]["authors"]
        source["source_urls"] = list(dict.fromkeys(source_urls))
        exported["source"] = source
        return exported

    def write_outputs(self, result: Mapping[str, Any]) -> dict[str, str]:
        """Write bounded run artifacts for the CLI and downstream UI."""
        if self.task == "recommendation":
            self.save()
            output: dict[str, str] = {}
            result_path = self.run_root / "run_result.json"
            _json_write(result_path, dict(result))
            output["run_result"] = str(result_path)
            catalog_path = self.run_root / "source_catalog.json"
            _json_write(
                catalog_path,
                {
                    "task_scope": self.request.scope.article_id,
                    "catalog": list(self.catalog.values()),
                    "acquisition_articles": list(
                        getattr(self.acquisition, "_articles", {}).values()
                    ),
                    "acquisition_assets": list(getattr(self.acquisition, "assets", ())),
                    "pending": self._pending_from_acquisition(),
                },
            )
            output["source_catalog"] = str(catalog_path)
            summary_path = self.run_root / "recommendation_sweep" / "output" / "summary.json"
            if summary_path.is_file():
                summary = json.loads(summary_path.read_text(encoding="utf-8"))
                output["recommendation_summary"] = str(summary_path)
                for name, artifact_path in (summary.get("outputs") or {}).items():
                    output[f"recommendation_{Path(str(name)).stem}"] = str(artifact_path)
            return output
        # Enrich provenance in the authoritative session before existing
        # delivery consumes it. Scientific fields and observation IDs stay exact.
        self.state["records"] = {
            rid: self._export_record(value) for rid, value in self.state["records"].items()
        }
        self.save()
        output: dict[str, str] = {}
        result_path = self.run_root / "run_result.json"
        _json_write(result_path, dict(result))
        output["run_result"] = str(result_path)
        records_path = self.run_root / "records.jsonl"
        records_path.write_text(
            "".join(
                json.dumps(self._export_record(value), ensure_ascii=False, default=str) + "\n"
                for value in self.state["records"].values()
            ),
            encoding="utf-8",
        )
        output["records"] = str(records_path)
        relations_path = self.run_root / "relations.jsonl"
        relations_path.write_text(
            "".join(
                json.dumps(
                    {**dict(value), "task_scope": self.request.scope.article_id},
                    ensure_ascii=False,
                    default=str,
                )
                + "\n"
                for value in self.state["relations"].values()
            ),
            encoding="utf-8",
        )
        output["relations"] = str(relations_path)
        units_path = self.run_root / "observed_units.jsonl"
        units_path.write_text(
            "".join(
                json.dumps(value, ensure_ascii=False, default=str) + "\n"
                for value in self.state["observed"].values()
            ),
            encoding="utf-8",
        )
        output["observed_units"] = str(units_path)
        catalog_path = self.run_root / "source_catalog.json"
        _json_write(
            catalog_path,
            {
                "task_scope": self.request.scope.article_id,
                "catalog": list(self.catalog.values()),
                "acquisition_articles": list(getattr(self.acquisition, "_articles", {}).values()),
                "acquisition_assets": list(getattr(self.acquisition, "assets", ())),
                "pending": self._pending_from_acquisition(),
            },
        )
        output["source_catalog"] = str(catalog_path)
        return output


__all__ = [
    "CuratorAgent",
    "DEFAULT_GOAL",
    "build_curator_backend",
    "build_deepseek_backend",
    "execution_available",
    "resolve_cdp_url",
    "resolve_curator_main_role",
    "resolve_curator_visual_role",
    "resolve_deepseek_role",
]
