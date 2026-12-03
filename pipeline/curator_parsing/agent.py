"""Persistent article-reading session over explicit tools and verifiable source locators."""

from __future__ import annotations

from .agent_common import (
    IDS,
    STRING,
    SYSTEM,
    ArticleScopedFileTools,
    Mapping,
    Path,
    TablePayloadStore,
    _INLINE_TOOL_ID_PAGE_SIZE,
    _NO_PROGRESS_RECOVERY_VERSION,
    _dumpable,
    _field_value,
    _save,
    copy,
    dt,
    get_reading_guide,
    guide_catalog,
    json,
    os,
    public,
    reading_tools,
    refresh_memory,
    write_reading_document,
)

from .agent_dispatch import ArticleDispatchMixin
from .agent_lifecycle import ArticleLifecycleMixin
from .agent_tool_handlers import ArticleToolHandlersMixin
from .agent_wiring import ArticleWiringMixin


class ArticleAgent(
    ArticleWiringMixin,
    ArticleDispatchMixin,
    ArticleToolHandlersMixin,
    ArticleLifecycleMixin,
):
    """One saved conversation and evidence registry over source units."""

    def __init__(
        self,
        request,
        backend,
        *,
        goal,
        allow_execution,
        allow_shell=False,
        verify_callback=None,
        allow_empty_sources=False,
    ):
        self.request, self.backend, self.goal = request, backend, goal
        self.reading_batch_mode = (
            str(os.environ.get("CURATOR_READING_BATCH_MODE", "direct")).strip().lower()
        )
        if self.reading_batch_mode not in {"direct", "diagnostic"}:
            raise ValueError("CURATOR_READING_BATCH_MODE must be direct or diagnostic")
        self.allow_execution, self.verify_callback = allow_execution, verify_callback
        self.allow_shell = bool(allow_execution and allow_shell)
        self._read_only_tool_cache = {}
        request.require("manifest", "units")
        self.root = Path(request.output_dir).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.path = self.root / "article_session.json"
        self.manifest = json.loads(Path(request.artifacts["manifest"]).read_text())
        if self.manifest["article_id"] != request.scope.article_id:
            raise ValueError("article scope differs from manifest")
        if request.scope.task_ids or request.scope.relation_ids:
            raise ValueError("article reading takes explicit source scope, not task/relation IDs")
        units = [
            json.loads(line)
            for line in Path(request.artifacts["units"]).read_text().split("\n")
            if line.strip()
        ]
        existing_scope_unit_ids = set()
        if self.path.exists():
            try:
                existing_scope = json.loads(self.path.read_text()).get("scope") or {}
                existing_scope_unit_ids = set(existing_scope.get("unit_ids") or [])
            except (OSError, ValueError, TypeError):
                existing_scope_unit_ids = set()
        scoped_units = [
            u
            for u in units
            if (not request.scope.unit_ids or u["unit_id"] in request.scope.unit_ids)
            and (not request.scope.asset_ids or u["asset_id"] in request.scope.asset_ids)
        ]
        source_assets = [
            asset
            for asset in self.manifest.get("assets", [])
            if not request.scope.asset_ids or asset.get("asset_id") in request.scope.asset_ids
        ]

        def is_pdf_asset(asset):
            fmt = str(asset.get("source_format") or "").strip().lower()
            source_suffix = Path(str(asset.get("source_path") or "")).suffix.lower()
            member_suffix = Path(str(asset.get("member_path") or "")).suffix.lower()
            return (
                fmt == "pdf"
                or fmt.endswith("/pdf")
                or source_suffix == ".pdf"
                or member_suffix == ".pdf"
            )

        pdf_asset_ids = {
            str(asset.get("asset_id")) for asset in source_assets if is_pdf_asset(asset)
        }
        if not pdf_asset_ids:
            pdf_asset_ids = {
                str(unit.get("asset_id"))
                for unit in scoped_units
                if str(unit.get("source_format") or "").lower().lstrip(".") == "pdf"
            }

        def is_pdf_page_view(unit):
            locator = unit.get("locator") or {}
            return (
                str(unit.get("asset_id")) in pdf_asset_ids
                and unit.get("unit_type") in {"native_text", "text"}
                and (
                    unit.get("unit_role") == "page_view"
                    or unit.get("source_role") == "native_pdf_page"
                    or isinstance(locator.get("page"), int)
                )
            )

        self._hidden_pdf_page_units = {u["unit_id"]: u for u in scoped_units if is_pdf_page_view(u)}
        self.legacy_pdf_catalog = {
            uid: unit
            for uid, unit in self._hidden_pdf_page_units.items()
            if uid in existing_scope_unit_ids or uid in request.scope.unit_ids
        }
        scoped_document_assets = {
            str(unit.get("asset_id"))
            for unit in scoped_units
            if unit.get("unit_role") == "document_source" and unit.get("document_text_path")
        }
        self.file_backed_pdf_asset_ids = {
            asset_id
            for asset_id in pdf_asset_ids
            if not any(
                str(unit.get("asset_id")) == asset_id for unit in self.legacy_pdf_catalog.values()
            )
            and (not request.scope.unit_ids or asset_id in scoped_document_assets)
        }
        self.catalog = {
            u["unit_id"]: u for u in scoped_units if u["unit_id"] not in self._hidden_pdf_page_units
        }
        self.catalog.update(self.legacy_pdf_catalog)
        deferred_empty_source_scope = bool(
            allow_empty_sources and not self.manifest.get("assets") and not units
        )
        if (
            not self.catalog and not allow_empty_sources and not self.file_backed_pdf_asset_ids
        ) or (
            not deferred_empty_source_scope
            and set(request.scope.unit_ids) - self.catalog.keys() - self.legacy_pdf_catalog.keys()
        ):
            raise ValueError("unknown or empty source scope")
        if any(u["article_id"] != request.scope.article_id for u in scoped_units):
            raise ValueError("source units contain another article")
        for unit in self.catalog.values():
            if unit.get("unit_type") in {"image", "figure"} and unit.get("content_path"):
                from PIL import Image

                try:
                    with Image.open(unit["content_path"]) as original:
                        unit["dimensions"] = {
                            "width": original.width,
                            "height": original.height,
                            "units": "original_pixels",
                        }
                except (OSError, ValueError) as exc:
                    unit["dimensions"] = {
                        "unavailable": type(exc).__name__,
                        "detail": str(exc),
                    }
        asset_ids = {str(u["asset_id"]) for u in self.catalog.values()}
        asset_ids.update(str(u["asset_id"]) for u in self.legacy_pdf_catalog.values())
        asset_ids.update(self.file_backed_pdf_asset_ids)
        asset_ids.update(str(item) for item in request.scope.asset_ids)
        known_manifest_assets = {
            str(asset.get("asset_id")) for asset in self.manifest.get("assets", [])
        }
        known_manifest_assets.update(str(u["asset_id"]) for u in scoped_units)
        deferred_empty_asset_scope = bool(
            allow_empty_sources and not known_manifest_assets and not scoped_units
        )
        if not deferred_empty_asset_scope and set(request.scope.asset_ids) - known_manifest_assets:
            raise ValueError("unknown source assets")
        self.manifest = {
            **self.manifest,
            "assets": [a for a in self.manifest["assets"] if str(a["asset_id"]) in asset_ids],
        }
        self.files = ArticleScopedFileTools(
            self.manifest,
            article_id=request.scope.article_id,
            temp_root=self.root / "source_work",
        )
        self._document_text_cache = {}
        self._document_parent_ids = {}
        self._fulltext_cache_root = self.root / ".source-scratch" / "fulltext"
        identity = {
            "article_id": request.scope.article_id,
            "unit_ids": list(self.catalog),
        }
        self.state = (
            json.loads(self.path.read_text())
            if self.path.exists()
            else {
                "scope": identity,
                "messages": [],
                "observed": {},
                "records": {},
                "relations": {},
                "reviews": [],
                "turns": 0,
                "pending": None,
            }
        )
        previous_catalog = self.state.get("catalog")
        previous_catalog_signature = (
            self._catalog_signature(previous_catalog)
            if isinstance(previous_catalog, dict)
            else None
        )
        if self.state["scope"] != identity:
            raise ValueError(
                "resumed session source scope changed; supply a distinct output directory"
            )
        for key, value in {
            "messages": [],
            "pending": None,
            "turns": 0,
            "observed": {},
            "records": {},
            "relations": {},
            "reviews": [],
        }.items():
            self.state.setdefault(key, value)
        self.state.setdefault("recent_observation_ids", [])
        self.state.setdefault("manual_review", [])
        self.state.setdefault("review_attempts", {})
        self.state.setdefault("image_reads", {})
        self.state.setdefault("source_assessments", {})
        self.state.setdefault("notebook", {"plan": [], "notes": "", "materials": {}})
        self.state["notebook"].setdefault("materials", {})
        self.state.setdefault("active_image_ids", [])
        self.state.setdefault("transcriptions", {})
        self.state.setdefault("literal_reviews", [])
        self.state.setdefault("normalizations", [])
        self.state.setdefault("normalization_definitions", [])
        self.state.setdefault("mhc_reference_resolutions", [])
        self.state.setdefault("table_inventories", {})
        self.state.setdefault("table_block_runs", {})
        self.state.setdefault("search_lookups", [])
        self.state.setdefault("catalog_revision", 0)
        self.catalog.update(self.state.get("expanded_catalog", {}))
        current_catalog_signature = self._catalog_signature(self.catalog)
        if (
            previous_catalog_signature is not None
            and previous_catalog_signature != current_catalog_signature
        ):
            self.state["catalog_revision"] = int(self.state.get("catalog_revision", 0)) + 1
        self._catalog_snapshot = current_catalog_signature
        if self.state.get("expanded_assets"):
            self.manifest["assets"].extend(self.state["expanded_assets"])
            self.files = ArticleScopedFileTools(
                self.manifest,
                article_id=request.scope.article_id,
                temp_root=self.root / "source_work",
            )
        self._table_payloads = TablePayloadStore(self.root / "source_work" / "table_payloads")
        self._migrate_table_state()
        self._compact_saved_messages()
        self._migrate_search_lookup_history()
        # Keep the catalog contract for downstream verification, after compacting
        # any inline table payloads so it does not duplicate source matrices.
        self.state["catalog"] = self.catalog
        if self.path.exists() and self.state.get("delivery_policy") != "direct_v1":
            raise ValueError(
                "Legacy review-driven sessions require a new direct-delivery run; originals are unchanged"
            )
        self.state["delivery_policy"] = "direct_v1"
        self.state.setdefault("complex_source_unit_ids", [])
        self.state.setdefault("semantic_progress_revision", 0)
        self.state.setdefault("semantic_search_candidate_ids", {})
        if self.state.get("no_progress_recovery_version") != _NO_PROGRESS_RECOVERY_VERSION:
            # Old sessions used action signatures and could stop before the model
            # received a recovery response. Begin the semantic window cleanly.
            self.state["no_progress_steps"] = 0
            self.state["no_progress_recovery_steps"] = 0
            self.state["no_progress_recovery_turn"] = None
            self.state["no_progress_recovery_version"] = _NO_PROGRESS_RECOVERY_VERSION
        else:
            self.state.setdefault("no_progress_steps", 0)
            self.state.setdefault("no_progress_recovery_steps", 0)
            self.state.setdefault("no_progress_recovery_turn", None)
        self.state.setdefault("directory_memory_presented", {})
        self.state.setdefault("record_memory_presented", {})
        self.state.setdefault("recent_covered_read_warnings", {})
        self.state.setdefault("no_progress_recovery_pending", None)
        self.state.setdefault("no_progress_recovery_history", [])
        self._native_readers = {}
        self.code_root = self.root / "workspace"
        self.code_root.mkdir(exist_ok=True)
        self.additional_tools = []
        self.refresh_definitions()

    def _refresh_file_backed_pdf_asset_ids(self):
        """Refresh file-backed PDF routing from the live acquisition catalog."""
        scope = self.request.scope
        assets = [
            asset
            for asset in self.manifest.get("assets", [])
            if not scope.asset_ids or str(asset.get("asset_id")) in scope.asset_ids
        ]

        def is_pdf_asset(asset):
            fmt = str(asset.get("source_format") or "").strip().lower()
            source_suffix = Path(str(asset.get("source_path") or "")).suffix.lower()
            member_suffix = Path(str(asset.get("member_path") or "")).suffix.lower()
            return (
                fmt == "pdf"
                or fmt.endswith("/pdf")
                or source_suffix == ".pdf"
                or member_suffix == ".pdf"
            )

        pdf_asset_ids = {
            str(asset.get("asset_id"))
            for asset in assets
            if asset.get("asset_id") and is_pdf_asset(asset)
        }
        if not pdf_asset_ids:
            pdf_asset_ids = {
                str(unit.get("asset_id"))
                for unit in self.catalog.values()
                if unit.get("asset_id")
                and str(unit.get("source_format") or "").lower().lstrip(".") == "pdf"
                and (not scope.asset_ids or str(unit.get("asset_id")) in scope.asset_ids)
            }
        document_roots = {
            str(unit.get("asset_id")): str(unit.get("unit_id"))
            for unit in self.catalog.values()
            if unit.get("unit_role") == "document_source"
            and unit.get("document_text_path")
            and (not scope.asset_ids or str(unit.get("asset_id")) in scope.asset_ids)
        }
        legacy_assets = {
            str(unit.get("asset_id"))
            for unit in self.legacy_pdf_catalog.values()
            if unit.get("asset_id")
        }
        scoped_unit_ids = set(scope.unit_ids)
        self.file_backed_pdf_asset_ids = {
            asset_id
            for asset_id in pdf_asset_ids
            if asset_id not in legacy_assets
            and (not scoped_unit_ids or document_roots.get(asset_id) in scoped_unit_ids)
        }

    def _get_tcr_domain_map(self):
        """Return cached compact TCR-pMHC domain map and write full map to workspace."""
        cache_key = (
            len(self.catalog),
            len(self.manifest.get("assets", [])) if isinstance(self.manifest, dict) else 0,
        )
        if getattr(self, "_tcr_domain_map_key", None) != cache_key:
            from .tcr_harness import scan_article_domain_map

            full_map = scan_article_domain_map(
                self.manifest, self.catalog, workspace_root=getattr(self, "code_root", None)
            )
            self._tcr_domain_map_cache = {
                "high_signal_pages": full_map.get("high_signal_pages", [])[:6],
                "low_text_or_raster_pages": full_map.get("low_text_or_raster_pages", [])[:4],
                "tabular_asset_profiles": full_map.get("tabular_asset_profiles", [])[:4],
                "workspace_file": "tcr_domain_map.json",
                "usage_hint": full_map.get("usage_hint", ""),
            }
            self._tcr_domain_map_key = cache_key
        return self._tcr_domain_map_cache

    def refresh_definitions(self):
        """Refresh source routing and format tools after live catalog changes."""
        self._refresh_file_backed_pdf_asset_ids()
        self.definitions = reading_tools(
            self.catalog,
            self.backend.roles,
            allow_execution=self.allow_execution,
            allow_shell=self.allow_shell,
        ) + list(self.additional_tools)

    def wire_ids(self, value, *, restore=False, in_ids=False):
        """Transport aliases only; scientific strings and stored source IDs are unchanged."""
        forward = {}
        for prefix, collection in (
            ("u", self.catalog),
            ("e", self.state["observed"]),
            ("r", self.state["records"]),
            ("l", self.state["relations"]),
            ("t", self.state["transcriptions"]),
        ):
            forward.update({uid: prefix + str(i) for i, uid in enumerate(collection, 1)})
        mapping = {alias: uid for uid, alias in forward.items()} if restore else forward
        id_keys = {
            "transcription_id",
            "independent_transcription_id",
            "native_unit_id",
            "interpretation_evidence_ids",
            "unit_id",
            "unit_ids",
            "source_unit_id",
            "source_unit_ids",
            "parent_unit_id",
            "image_unit_id",
            "image_source_unit_id",
            "observation_id",
            "record_id",
            "record_ids",
            "source_evidence_ids",
            "new_source_evidence_ids",
            "context_source_evidence_ids",
            "identity_field_evidence_ids",
            "new_record_ids",
            "revised_record_ids",
            "relation_id",
            "relation_ids",
            "evidence_ids",
            "field_evidence_ids",
            "active_source_units",
            "related_source_units",
            "retained_unit_ids",
            "remaining_source_units",
            "full_source_image_ids",
            "active_image_ids",
            "pending_record_ids",
            "requested_record_ids",
            "remaining_record_ids",
            "pending_relation_ids",
            "superseded_record_ids",
            "same_text_as",
        }

        def visit(item, context):
            if isinstance(item, dict):
                return {
                    mapping.get(key, key): visit(val, context or key in id_keys)
                    for key, val in item.items()
                }
            if isinstance(item, list):
                return [visit(val, context) for val in item]
            if isinstance(item, str) and context:
                return mapping.get(item, item)
            return item

        return visit(value, in_ids)

    def reading_system(self):
        """Keep routing always-on and only the currently selected workflow in context."""
        kind = self.state.get("active_reading_guide", "overview")
        return SYSTEM if kind == "overview" else SYSTEM + "\n\n" + get_reading_guide(kind)

    def load_reading_guide(self, kind):
        """Persist a guide switch so a resumed run restores the same working rules."""
        guide = get_reading_guide(kind)
        self.state["active_reading_guide"] = kind
        self.state.setdefault("reading_guide_history", []).append(
            {"kind": kind, "turn": self.state["turns"]}
        )
        available = {d["function"]["name"] for d in self.definitions}
        guide_tools = guide_catalog[kind]["tools"]
        source_import_pending = not bool(self.catalog)
        return {
            "kind": kind,
            "guide": guide,
            "guide_file": guide_catalog[kind]["file"],
            "available_tools": [tool for tool in guide_tools if tool in available],
            "currently_unavailable_tools": [tool for tool in guide_tools if tool not in available],
            "pending_source_import": source_import_pending,
            "availability_note": (
                "Tool availability reflects the source units and reader capabilities "
                "currently loaded. Source import is pending; recheck the guide after "
                "import to see which tools are callable."
                if source_import_pending
                else "Tool availability reflects the source units and reader capabilities "
                "currently loaded. Recheck the guide after importing additional source units."
            ),
            "instruction": "This workflow replaces the previous active guide; the overview remains active. Saved materials and conclusions are unchanged.",
        }

    def table_copy_runs(self):
        """Expose block and contiguous copies through the same paginated interface."""
        runs = dict(self.state["table_block_runs"])
        for index, run in enumerate(self.state.get("native_table_runs", {}).values(), 1):
            result = run.get("result") or {}
            runs[result.get("run_id", f"native-table-run-{index}")] = run
        return runs

    def save(self):
        self.state["goal"] = self.goal
        refresh_memory(self)
        active_elapsed = None
        if hasattr(self, "_run_started"):
            active_elapsed = self.elapsed()
            self.state.setdefault("timing", {})["active_elapsed_seconds"] = active_elapsed
        sync_active_elapsed = getattr(self.backend, "record_active_elapsed", None)
        if callable(sync_active_elapsed) and active_elapsed is not None:
            sync_active_elapsed(active_elapsed)
        self.state["pending_source_requests"] = self.pending_source_requests()
        self.state["remaining_source_units"] = self.pending_source_scopes()
        _save(self.path, self.state)
        write_reading_document(
            self.root / "reading_document.md",
            self.state.get("notebook", {}).get("materials", {}),
            assets=self.manifest.get("assets", []),
            catalog=self.catalog,
            observed=self.state.get("observed", {}),
        )

    def record_tool_observation(self, observation, tool_call_id=None):
        content = json.dumps(
            public(self._compact_tool_observation(observation)),
            ensure_ascii=False,
            default=str,
        )
        self.state["messages"].append(
            {"role": "tool", "tool_call_id": tool_call_id, "content": content}
            if tool_call_id
            else {"role": "user", "content": "Observed tool result:\n" + content}
        )

    @staticmethod
    def _script_result_feedback(value):
        """Expose saved script results by reference, never as an unbounded dump."""
        if (
            not isinstance(value, dict)
            or not value.get("analysis_result_path")
            or "observation" not in value
        ):
            return None
        result = {key: item for key, item in value.items() if key != "observation"}
        observation = value["observation"]
        serialized = json.dumps(observation, ensure_ascii=False, default=str)
        complete = len(serialized) <= 2000
        if complete:
            result["observation_preview"] = serialized
        result["observation_preview_complete"] = complete
        result["observation_char_count"] = len(serialized)
        result["observation_range"] = [0, len(serialized)]
        result["instruction"] = (
            "The complete structured analysis_result remains in result_filename. "
            "For a large result no scientific characters are repeated or truncated "
            "here: use read_workspace with an explicit range or a follow-up script "
            "to inspect the saved artifact; use native bulk-copy tools for large "
            "source tables, not model retranscription."
        )
        return result

    def _compact_tool_observation(self, value):
        """Keep complete native tables out of the repeatedly saved conversation."""
        if isinstance(value, list):
            return [self._compact_tool_observation(item) for item in value]
        if not isinstance(value, dict):
            return value
        script_feedback = self._script_result_feedback(value)
        if script_feedback is not None:
            return {
                key: self._compact_tool_observation(item) for key, item in script_feedback.items()
            }
        if value.get("unit_type") == "native_table":
            compact = {
                key: self._compact_tool_observation(item)
                for key, item in value.items()
                if key not in {"rows", "raw_cells"}
            }
            compact["payload_presentation"] = (
                "Complete values and cell styles remain in the local table payload. "
                "Use read_rows with an explicit range when exact cells are needed."
            )
            return compact
        compact = {key: self._compact_tool_observation(item) for key, item in value.items()}
        for key in ("record_ids", "unit_ids", "relation_ids"):
            ids = compact.get(key)
            if isinstance(ids, list) and len(ids) > _INLINE_TOOL_ID_PAGE_SIZE:
                compact.pop(key)
                compact[f"{key}_page"] = {
                    "ids": ids[:_INLINE_TOOL_ID_PAGE_SIZE],
                    "offset": 0,
                    "limit": _INLINE_TOOL_ID_PAGE_SIZE,
                    "total": len(ids),
                    "next_offset": _INLINE_TOOL_ID_PAGE_SIZE,
                    "instruction": (
                        (
                            "This result is a saved-ID page. Retrieve another page only "
                            "when a specific needed ID is not shown; there is no need to "
                            "walk pages as a completion checklist."
                        )
                        if getattr(self, "reading_batch_mode", "direct") == "direct"
                        else (
                            "This result is a saved-ID page. Use inspect_state, "
                            "read_memory, or read_history with an explicit offset "
                            "to retrieve the next page."
                        )
                    ),
                }
        saved = compact.get("saved_records")
        if (
            isinstance(saved, list)
            and len(saved) > _INLINE_TOOL_ID_PAGE_SIZE
            and getattr(self, "reading_batch_mode", "direct") != "direct"
        ):
            compact.pop("saved_records")
            compact["saved_record_page"] = {
                "observation_ids": [
                    item.get("observation_id")
                    for item in saved[:_INLINE_TOOL_ID_PAGE_SIZE]
                    if isinstance(item, dict) and item.get("observation_id")
                ],
                "offset": 0,
                "limit": _INLINE_TOOL_ID_PAGE_SIZE,
                "total": len(saved),
                "next_offset": _INLINE_TOOL_ID_PAGE_SIZE,
                "instruction": (
                    "Complete saved records remain addressable with "
                    "inspect_state(record_ids=[...])."
                ),
            }
        return compact

    def _compact_saved_messages(self):
        """Compact legacy table tool results before the next session save."""
        for message in self.state.get("messages", []):
            if not isinstance(message, dict):
                continue
            content = message.get("content")
            if not isinstance(content, str):
                continue
            prefix = ""
            raw = content
            if content.startswith("Observed tool result:\n"):
                prefix = "Observed tool result:\n"
                raw = content[len(prefix) :]
            try:
                parsed = json.loads(raw)
            except (TypeError, ValueError):
                continue
            compact = self._compact_tool_observation(parsed)
            if compact != parsed:
                message["content"] = prefix + json.dumps(
                    public(compact), ensure_ascii=False, default=str
                )

    def unit(self, uid):
        if (
            uid not in self.catalog
            and uid not in self.legacy_pdf_catalog
            and uid not in self.state["observed"]
        ):
            raise ValueError("unit outside explicit source scope: " + str(uid))
        return (
            self.state["observed"].get(uid) or self.catalog.get(uid) or self.legacy_pdf_catalog[uid]
        )

    def observed(self, ids):
        if not isinstance(ids, list):
            from .tool_feedback import ToolInputError

            error = ToolInputError(
                "evidence_ids",
                ids,
                "Each new field requires evidence_ids as a JSON array; existing revision fields may preserve their saved references.",
                example=["<saved_observation_id>"],
            )
            error.feedback["schema_path"] = "evidence_ids"
            raise error
        if ids:
            resolved_ids = []
            for uid in ids:
                if uid in self.state["observed"]:
                    resolved_ids.append(uid)
                    continue
                children = [
                    key
                    for key, unit in self.state["observed"].items()
                    if isinstance(unit, Mapping)
                    and unit.get("parent_unit_id") == uid
                    and unit.get("unit_type") != "analysis_output"
                ]
                if children:
                    resolved_ids.extend(children)
                    continue
                parent = self.catalog.get(uid) or self.legacy_pdf_catalog.get(uid)
                if isinstance(parent, Mapping):
                    reg = self.register(
                        parent,
                        str(parent.get("unit_type") or "native_text"),
                        copy.deepcopy(dict(parent.get("locator") or {})),
                        semantic_progress=False,
                    )
                    resolved_ids.append(reg["unit_id"])
                else:
                    resolved_ids.append(uid)
            ids[:] = list(dict.fromkeys(resolved_ids))
        if not ids or set(ids) - self.state["observed"].keys():
            from .tool_feedback import ToolInputError

            raise ToolInputError(
                "evidence_ids",
                ids,
                "Use saved observation IDs returned by reading tools; inspect_state lists available IDs. Do not invent or reconstruct IDs.",
                example={"unknown_ids": [uid for uid in ids if uid not in self.state["observed"]]},
            )
        return [self.state["observed"][uid] for uid in ids]

    def register(self, parent, unit_type, locator, *, semantic_progress=True, **content):
        uid = parent["unit_id"] + "::observation::" + str(len(self.state["observed"]) + 1)
        unit = {
            "unit_id": uid,
            "parent_unit_id": parent["unit_id"],
            "article_id": self.request.scope.article_id,
            "asset_id": parent["asset_id"],
            "object_id": parent["object_id"],
            "unit_type": unit_type,
            "locator": locator,
            **content,
        }
        if parent.get("original_article"):
            unit["original_article"] = parent["original_article"]
            unit["task_scope"] = self.request.scope.article_id
            unit["locator"] = {**locator, "original_article": parent["original_article"]}
        if unit_type == "native_table" and (
            isinstance(unit.get("rows"), list) or isinstance(unit.get("raw_cells"), list)
        ):
            reference = self._table_payloads.save(
                uid,
                unit.get("rows") if isinstance(unit.get("rows"), list) else [],
                raw_cells=unit.get("raw_cells")
                if isinstance(unit.get("raw_cells"), list)
                else None,
            )
            unit["preview_rows"] = [
                {"row": i, "values": row} for i, row in enumerate(unit.get("rows", [])[:5], 1)
            ]
            unit["table_payload"] = {"version": 1, "path": reference}
            unit.pop("rows", None)
            unit.pop("raw_cells", None)
        self.state["observed"][uid] = unit
        if semantic_progress:
            self._mark_semantic_progress()
        return unit

    def _script_result_already_saved(self, filename, source_unit_ids, result):
        result_fields = (
            "status",
            "returncode",
            "observation",
            "source_provenance",
            "provenance_error",
            "accessed_files",
            "accessed_tables",
            "stdout",
            "stderr",
        )
        for unit in self.state["observed"].values():
            if (
                not isinstance(unit, Mapping)
                or unit.get("unit_type") != "analysis_output"
                or (unit.get("locator") or {}).get("filename") != filename
                or unit.get("source_unit_ids") != source_unit_ids
            ):
                continue
            previous = unit.get("execution") or {}
            if all(previous.get(key) == result.get(key) for key in result_fields):
                return True
        return False

    @staticmethod
    def _normalize_table_value(value):
        if isinstance(value, (dt.datetime, dt.date, dt.time)):
            return value.isoformat()
        return value

    def _table_source(self, unit):
        loc = unit.get("locator") or {}
        ref = self.files._asset(unit["asset_id"], loc.get("member_path"))
        return self.files._source(ref), loc

    def _table_reader(self, unit):
        from .sources.source_reader import open_source_reader

        source, loc = self._table_source(unit)
        if source not in self._native_readers:
            self._native_readers[source] = open_source_reader(source, deterministic_only=True)
        return self._native_readers[source], loc, source

    def _table_style_reader(self, unit):
        """Return the native style reader only for documented spreadsheet formats."""
        from .sources.source_reader import open_source_reader

        source, loc = self._table_source(unit)
        if source.suffix.lower() not in {".xlsx", ".xlsm"}:
            return None, loc
        if source not in self._native_readers:
            self._native_readers[source] = open_source_reader(source, deterministic_only=True)
        return self._native_readers[source], loc

    def _migrate_table_state(self):
        """Move legacy inline table matrices to payload files before the next save."""
        collections = [
            self.state.get("observed", {}),
            self.state.get("expanded_catalog", {}),
            self.catalog,
        ]
        # Older sessions duplicated the catalog in state; migrate it before dropping it.
        collections.append(self.state.get("catalog", {}))
        for collection in collections:
            if not isinstance(collection, dict):
                continue
            for unit_id, unit in list(collection.items()):
                if not isinstance(unit, dict) or unit.get("unit_type") not in {
                    "table",
                    "native_table",
                }:
                    continue
                rows = unit.get("rows")
                raw_cells = unit.get("raw_cells")
                if not isinstance(rows, list) and not isinstance(raw_cells, list):
                    continue
                rows = rows if isinstance(rows, list) else []
                reference = self._table_payloads.save(
                    unit.get("unit_id", unit_id),
                    rows,
                    raw_cells=raw_cells if isinstance(raw_cells, list) else None,
                )
                unit["preview_rows"] = [
                    {"row": i, "values": row} for i, row in enumerate(rows[:5], 1)
                ]
                unit["table_payload"] = {"version": 1, "path": reference}
                unit.pop("rows", None)
                unit.pop("raw_cells", None)

        for entry in self.state.get("table_inventories", {}).values():
            structure = entry.get("structure", {})
            if structure.get("report_path"):
                structure.pop("blocks", None)
                structure.pop("anomalies", None)

    @staticmethod
    def _table_structure(entry):
        """Load block geometry from its existing report only for a block operation."""
        structure = dict(entry["structure"])
        if "blocks" not in structure:
            blocks = []
            with Path(structure["report_path"]).open() as handle:
                for line in handle:
                    if not line.strip():
                        continue
                    item = json.loads(line)
                    if item.get("kind") == "block":
                        blocks.append({key: value for key, value in item.items() if key != "kind"})
            structure["blocks"] = blocks
        return structure

    def _table_rows(self, unit):
        """Load complete values only for the current operation."""
        rows = unit.get("rows")
        if isinstance(rows, list):
            return rows
        reference = unit.get("table_payload")
        if reference:
            payload = self._table_payloads.load(reference)
            rows = payload.get("rows")
            if isinstance(rows, list):
                return rows
        reader, loc, _ = self._table_reader(unit)
        return [
            [self._normalize_table_value(value) for value in row]
            for row in reader.iter_rows(loc["sheet"])
        ]

    def _table_raw_cells(self, unit):
        raw_cells = unit.get("raw_cells")
        if isinstance(raw_cells, list):
            return raw_cells
        reference = unit.get("table_payload")
        if reference:
            raw_cells = self._table_payloads.load(reference).get("raw_cells")
            if isinstance(raw_cells, list):
                return raw_cells
        return None

    def _table_raw_row(self, unit, row_number, raw_cells=None):
        if raw_cells is None:
            raw_cells = self._table_raw_cells(unit)
        if isinstance(raw_cells, list) and 1 <= row_number <= len(raw_cells):
            return raw_cells[row_number - 1]
        reader, loc = self._table_style_reader(unit)
        if reader is None:
            return None
        read_metadata = getattr(reader, "read_cell_metadata", None)
        if not callable(read_metadata):
            return None
        _, width = reader.dimensions(loc["sheet"])
        return [read_metadata(loc["sheet"], row_number, column) for column in range(1, width + 1)]

    def _table_view(self, unit, *, include_rows=False, include_raw_cells=False):
        """Return an operation-local table view without mutating observed state."""
        view = dict(unit)
        if "native_metadata" not in view:
            reader, loc = self._table_style_reader(unit)
            if reader is not None:
                view["native_metadata"] = {
                    "merged_regions": [
                        {
                            "min_row": item.min_row,
                            "max_row": item.max_row,
                            "min_col": item.min_col,
                            "max_col": item.max_col,
                        }
                        for item in reader.merged_regions(loc["sheet"])
                    ]
                }
        if include_rows:
            view["rows"] = self._table_rows(unit)
        if include_raw_cells:
            raw_cells = self._table_raw_cells(unit)
            if raw_cells is None:
                reader, loc = self._table_style_reader(unit)
                read_metadata = getattr(reader, "read_cell_metadata", None)
                if callable(read_metadata):
                    _, width = reader.dimensions(loc["sheet"])
                    row_values = view.get("rows")
                    if not isinstance(row_values, list):
                        row_values = self._table_rows(unit)
                    raw_cells = [
                        [
                            read_metadata(loc["sheet"], index, column)
                            for column in range(1, width + 1)
                        ]
                        for index in range(1, len(row_values) + 1)
                    ]
            if raw_cells is not None:
                view["raw_cells"] = raw_cells
        return view

    def _table_metadata_eager(self, unit):
        """Retain the legacy full-style response only for genuinely small tables."""
        dimensions = unit.get("dimensions") or {}
        cells = int(dimensions.get("rows") or 0) * int(dimensions.get("columns") or 0)
        return cells <= 10_000

    def attach_native_cell_evidence(self, unit, *, include_rows=False, include_raw_cells=False):
        """Return a bounded operation-local view of native values and styles."""
        return self._table_view(
            unit, include_rows=include_rows, include_raw_cells=include_raw_cells
        )

    def code_path(self, filename):
        path = (self.code_root / filename).resolve()
        path.relative_to(self.code_root)
        if path.suffix != ".py":
            raise ValueError("program filename must end with .py")
        return path

    @staticmethod
    def _merge_character_spans(spans):
        """Merge half-open character intervals without inventing coverage."""
        merged = []
        for start, end in sorted(spans):
            if end <= start:
                continue
            if merged and start <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], end)
            else:
                merged.append([start, end])
        return merged

    @staticmethod
    def _span_is_covered(span, covered_spans):
        """Return whether existing half-open intervals cover the full span."""
        start, end = span
        if end <= start:
            return False
        cursor = start
        for covered_start, covered_end in covered_spans:
            if covered_start > cursor:
                return False
            cursor = max(cursor, covered_end)
            if cursor >= end:
                return True
        return False

    def _saved_source_text(self, source_id, selected_span, *, allowed_evidence_ids=None):
        """Assemble an exact source-relative range from saved observations."""
        start, end = selected_span
        if end < start:
            return None
        if end == start:
            return ""
        allowed = set(allowed_evidence_ids) if allowed_evidence_ids is not None else None
        candidates = []
        for evidence_id, unit in self.state.get("observed", {}).items():
            if allowed is not None and evidence_id not in allowed:
                continue
            if unit.get("unit_type") != "native_text":
                continue
            if source_id not in self.source_roots([evidence_id]):
                continue
            locator = unit.get("locator") or {}
            span = locator.get("char_span")
            text = unit.get("text")
            if (
                not isinstance(span, (list, tuple))
                or len(span) != 2
                or any(type(value) is not int for value in span)
                or not isinstance(text, str)
                or len(text) != span[1] - span[0]
            ):
                continue
            if span[0] < end and span[1] > start:
                candidates.append((span[0], span[1], evidence_id, text))

        pieces = []
        cursor = start
        while cursor < end:
            available = [item for item in candidates if item[0] <= cursor < item[1]]
            if not available:
                return None
            chosen = max(available, key=lambda item: (item[1], -item[0]))
            stop = min(end, chosen[1])
            pieces.append(chosen[3][cursor - chosen[0] : stop - chosen[0]])
            cursor = stop
        return "".join(pieces)

    def _source_text_coverage(self, source_id, selected_span=None):
        """Summarize exact native-text coverage using source-relative offsets."""
        source = self.catalog.get(source_id)
        if source is None or source.get("unit_type") != "native_text":
            return None
        text = source.get("text")
        if not isinstance(text, str):
            return None
        length = int(source.get("text_length", len(text)) or 0)
        receipts = []
        for evidence_id, unit in self.state.get("observed", {}).items():
            if unit.get("unit_type") != "native_text":
                continue
            locator = unit.get("locator") or {}
            span = locator.get("char_span")
            if (
                not isinstance(span, (list, tuple))
                or len(span) != 2
                or any(type(value) is not int for value in span)
                or source_id not in self.source_roots([evidence_id])
            ):
                continue
            start, end = max(0, span[0]), min(length, span[1])
            if start < end:
                receipts.append((start, end, evidence_id))

        merged = self._merge_character_spans([(start, end) for start, end, _ in receipts])
        remaining = []
        cursor = 0
        for start, end in merged:
            if cursor < start:
                remaining.append([cursor, start])
            cursor = max(cursor, end)
        if cursor < length:
            remaining.append([cursor, length])

        targets = merged
        if selected_span is not None:
            start = max(0, int(selected_span[0]))
            end = min(length, int(selected_span[1]))
            targets = [[start, end]] if start < end else []
        evidence_ids = []
        for target_start, target_end in targets:
            position = target_start
            while position < target_end:
                candidates = [item for item in receipts if item[0] <= position < item[1]]
                if not candidates:
                    break
                chosen = max(candidates, key=lambda item: (item[1], -item[0]))
                if chosen[2] not in evidence_ids:
                    evidence_ids.append(chosen[2])
                position = min(target_end, chosen[1])

        covered = sum(end - start for start, end in merged)
        return {
            "source_unit_id": source_id,
            "text_length": length,
            "read_char_spans": merged,
            "remaining_char_spans": remaining,
            "covered_characters": covered,
            "coverage_complete": length > 0 and covered == length,
            "evidence_ids": evidence_ids,
        }

    def _text_next_action(self, source_id, coverage):
        if coverage and coverage["coverage_complete"]:
            return (
                "This source text is fully covered. Reuse its saved evidence IDs for supported "
                "results or submission; no source assessment is required."
            )
        return (
            "Read a remaining character span only if a task-relevant fact is still needed. "
            "Reuse saved evidence IDs for covered ranges; overlapping reads add no information."
        )

    def source_roots(self, ids):
        roots = set()
        for uid in ids:
            if not uid:
                continue
            unit = self.unit(uid)
            if unit.get("unit_type") == "analysis_output":
                roots.update(self.source_roots(unit.get("source_unit_ids") or []))
                continue
            while unit["unit_id"] not in self.catalog and unit.get("parent_unit_id"):
                unit = self.unit(unit["parent_unit_id"])
            if unit["unit_id"] in self.catalog:
                roots.add(unit["unit_id"])
        return roots

    @staticmethod
    def _spans_cover(length, spans):
        cursor = 0
        for span in sorted(spans, key=lambda item: item[0]):
            start, end = span
            if start > cursor:
                return False
            cursor = max(cursor, end)
            if cursor >= length:
                return True
        return cursor >= length

    @staticmethod
    def _full_bbox(bbox, width, height):
        if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
            return False
        try:
            values = [float(value) for value in bbox]
            width, height = float(width), float(height)
        except (TypeError, ValueError):
            return False
        tolerance = max(1e-6, 1e-5 * max(width, height, 1.0))
        return (
            abs(values[0]) <= tolerance
            and abs(values[1]) <= tolerance
            and abs(values[2] - width) <= tolerance
            and abs(values[3] - height) <= tolerance
        )

    def _evidence_covers_source(self, root_id, review_unit_ids):
        """Return whether the saved evidence spans the complete source unit."""
        root = self.catalog[root_id]
        units = []
        for unit_id in review_unit_ids:
            if unit_id not in self.catalog and unit_id not in self.state["observed"]:
                continue
            if root_id in self.source_roots([unit_id]):
                units.append(self.unit(unit_id))
        if not units:
            return False
        kind = root.get("unit_type")
        locator = root.get("locator") or {}
        # Once a review uses original pixels from this root, full native caption
        # text cannot stand in for the unseen part of those pixels.
        image_units = [unit for unit in units if unit.get("content_path")]
        if image_units:
            page_size = (locator.get("layout") or {}).get("page_size") or locator.get("page_size")
            for unit in image_units:
                loc = unit.get("locator") or {}
                width, height = (
                    loc.get("original_pixel_width"),
                    loc.get("original_pixel_height"),
                )
                if width and height and self._full_bbox(loc.get("bbox"), width, height):
                    return True
                if page_size and self._full_bbox(loc.get("bbox"), *page_size):
                    return True
            return False
        text_kinds = {
            "native_text",
            "text",
            "text_block",
            "caption",
            "pdf_page",
            "page_view",
            "pdf_text",
        }
        if kind in text_kinds:
            total = len(root.get("text") or "")
            if not total:
                return False
            spans = []
            for unit in units:
                span = (unit.get("locator") or {}).get("char_span")
                if (
                    span is None
                    and unit.get("unit_id") == root_id
                    and unit.get("text") == root.get("text")
                ):
                    span = [0, total]
                if isinstance(span, (list, tuple)) and len(span) == 2:
                    try:
                        start, end = int(span[0]), int(span[1])
                    except (TypeError, ValueError):
                        continue
                    if 0 <= start <= end <= total:
                        spans.append((start, end))
            return self._spans_cover(total, spans)
        if kind in {"table", "native_table"} or root.get("source_role") == "native_table":

            def dimensions(item):
                declared = item.get("dimensions") or {}
                locator = item.get("locator") or {}
                row_range = locator.get("row_range") or item.get("row_range")
                column_range = locator.get("column_range") or item.get("column_range")
                rows = (
                    declared.get("rows")
                    or item.get("physical_rows")
                    or locator.get("physical_rows")
                )
                columns = (
                    declared.get("columns")
                    or item.get("physical_columns")
                    or locator.get("physical_columns")
                )
                if rows is None and isinstance(row_range, (list, tuple)) and len(row_range) == 2:
                    rows = int(row_range[1]) - int(row_range[0]) + 1
                if (
                    columns is None
                    and isinstance(column_range, (list, tuple))
                    and len(column_range) == 2
                ):
                    columns = int(column_range[1]) - int(column_range[0]) + 1
                if rows is None:
                    rows = len(item.get("rows") or [])
                if columns is None and item.get("rows"):
                    columns = max(
                        (len(row) for row in item["rows"] if isinstance(row, list)),
                        default=0,
                    )
                return int(rows or 0), int(columns or 0)

            expected_rows, expected_columns = dimensions(root)
            if not expected_rows or not expected_columns:
                return False
            for unit in units:
                if unit.get("unit_type") not in {"table", "native_table"}:
                    continue
                if (unit.get("source_visibility") or {}).get("complete") is False:
                    continue
                rows, columns = dimensions(unit)
                if rows >= expected_rows and columns >= expected_columns:
                    return True
            return False
        image_kinds = {"image", "image_region", "visual_render", "figure"}
        if kind in image_kinds:
            layout = locator.get("layout") or {}
            page_size = layout.get("page_size") or locator.get("page_size")
            for unit in units:
                unit_locator = unit.get("locator") or {}
                raster_width = unit_locator.get("original_pixel_width") or locator.get(
                    "original_pixel_width"
                )
                raster_height = unit_locator.get("original_pixel_height") or locator.get(
                    "original_pixel_height"
                )
                if (
                    raster_width
                    and raster_height
                    and self._full_bbox(unit_locator.get("bbox"), raster_width, raster_height)
                ):
                    return True
                if (
                    page_size
                    and len(page_size) == 2
                    and self._full_bbox(unit_locator.get("bbox"), page_size[0], page_size[1])
                ):
                    return True
            return False
        return any(unit.get("unit_id") == root_id for unit in units)

    def _reopen_irrelevant_sources(self, source_unit_ids, *, trigger, evidence_ids=()):
        """Reopen an exclusion when later source evidence reaches that root.

        An earlier irrelevant decision is a scoped agent conclusion, not a
        permanent host-side filter. Keep it in history, then require the
        article agent to assess the newly observed material before submitting.
        """
        roots = set()
        for unit_id in source_unit_ids:
            roots.update(self.source_roots([unit_id]))
        if not roots:
            return []
        evidence_ids = list(dict.fromkeys(str(item) for item in evidence_ids if item))
        history = self.state.setdefault("source_assessment_history", {})
        reopened = []
        for root_id in sorted(roots):
            previous = self.state["source_assessments"].get(root_id)
            if (
                not previous
                or previous.get("disposition") != "irrelevant"
                or previous.get("status", "complete") != "complete"
            ):
                continue
            history.setdefault(root_id, []).append(
                {
                    "assessment": copy.deepcopy(previous),
                    "trigger": trigger,
                    "evidence_ids": evidence_ids,
                }
            )
            current = copy.deepcopy(previous)
            current.pop("coverage_basis", None)
            current.pop("scope_decision", None)
            current.update(
                {
                    "disposition": "in_progress",
                    "status": "in_progress",
                    "reason": (
                        "New source evidence was read or recorded after the prior "
                        "irrelevant assessment; explicitly reassess this source "
                        "before submitting."
                    ),
                    "decision_by": "host_reopened_for_agent_reassessment",
                    "reopened_from": "irrelevant",
                    "reopen_trigger": trigger,
                }
            )
            if evidence_ids:
                current["evidence_ids"] = list(
                    dict.fromkeys(
                        [
                            *(previous.get("evidence_ids") or []),
                            *evidence_ids,
                        ]
                    )
                )
            self.state["source_assessments"][root_id] = current
            reopened.append(root_id)
        return reopened

    def show_image(self, unit):
        # A new render becomes the current view for its source, like opening a
        # new image in a reader. The agent can explicitly select earlier views.
        roots = self.source_roots([unit["unit_id"]])
        previous = [
            uid for uid in self.state["active_image_ids"] if not (self.source_roots([uid]) & roots)
        ]
        self.state["active_image_ids"] = [*previous, unit["unit_id"]]

    def can_finish(self):
        # Unassessed scientific scope can be reported as a limitation; it is not
        # an execution blocker once saved records and required declarations are valid.
        return not (self.pending_record_ids() or self.pending_relation_ids())

    def _technical_manual_reviews(self):
        """Return only explicit technical handoffs that keep processing partial."""
        return [
            item
            for item in self.state.get("manual_review", [])
            if isinstance(item, dict) and item.get("origin") == "technical"
        ]

    def pending_record_ids(self):
        """Check supplied declaration structure without adapting saved records."""
        from .record_contract import validate_contract

        pending = []
        for rid, record in self.state["records"].items():
            try:
                validate_contract(copy.deepcopy(record), observed=self.state["observed"])
            except (ValueError, TypeError):
                pending.append(rid)
        return pending

    def pending_relation_ids(self):
        """Relations remain source-grounded claims, without a model-verdict prerequisite."""
        return []

    def pending_source_requests(self):
        """Return acquisition gaps explicitly recorded by the article agent."""
        return list(self.state.get("source_requests", []))

    def source_coverage_hints(self, source_ids):
        """Point to existing whole-source pixels; never infer unobserved content."""
        hints = {uid: {"unit_id": uid, "full_source_image_ids": []} for uid in source_ids}
        for unit in self.state["observed"].values():
            if not unit.get("content_path"):
                continue
            for uid in self.source_roots([unit["unit_id"]]) & hints.keys():
                loc = unit.get("locator") or {}
                root_loc = self.catalog[uid].get("locator") or {}
                size = (root_loc.get("layout") or {}).get("page_size") or root_loc.get("page_size")
                width, height = (
                    loc.get("original_pixel_width"),
                    loc.get("original_pixel_height"),
                )
                if (
                    width
                    and height
                    and self._full_bbox(loc.get("bbox"), width, height)
                    or size
                    and self._full_bbox(loc.get("bbox"), *size)
                ):
                    hints[uid]["full_source_image_ids"].append(unit["unit_id"])
        return list(hints.values())

    def pending_source_scopes(self):
        """Return unfinished task work separately from the source inventory."""
        if getattr(self, "reading_batch_mode", "direct") != "direct":
            return self.remaining_sources()
        return [
            uid
            for uid, assessment in self.state.get("source_assessments", {}).items()
            if assessment.get("status") == "in_progress"
        ]

    def remaining_sources(self):
        """Track source accounting separately from extraction quality."""
        covered = {
            uid
            for uid, item in self.state["source_assessments"].items()
            if item.get("status", "complete") == "complete"
        }
        for record in self.state["records"].values():
            evidence = record["source"]["evidence_ids"]
            for uid in self.source_roots(evidence):
                if self._evidence_covers_source(uid, evidence):
                    covered.add(uid)
        for run in self.state["table_block_runs"].values():
            if run.get("result", {}).get("source_scope_complete"):
                covered.update(self.source_roots([run["unit_id"]]))
        for item in self.state["manual_review"]:
            if not item["record_ids"] and not item.get("relation_ids"):
                covered.update(self.source_roots(item["unit_ids"]))
        return [
            uid
            for uid in self.catalog
            if uid not in covered
            or self.state["source_assessments"].get(uid, {}).get("status") == "in_progress"
        ]

    def defer_review(
        self,
        *,
        unit_ids,
        record_ids,
        reason,
        impact,
        relation_ids=None,
        field_paths=None,
        origin="scientific",
        preferred_interpretation=None,
    ):
        from .tools import HUMAN_REVIEW_IMPACTS
        from .tool_feedback import ToolInputError

        if impact not in HUMAN_REVIEW_IMPACTS:
            raise ToolInputError(
                "impact",
                impact,
                f"Choose one of {HUMAN_REVIEW_IMPACTS}; use none for a nonblocking annotation conflict.",
            )
        if origin not in {"scientific", "technical"}:
            raise ToolInputError("origin", origin, "Choose scientific or technical.")
        if not str(reason).strip():
            raise ValueError("human review requires a concrete observed reason")
        relation_ids = relation_ids or []
        if set(relation_ids) - self.state["relations"].keys():
            raise ValueError("human review names unknown relations")
        unit_ids = list(
            dict.fromkeys(
                [
                    *unit_ids,
                    *(
                        uid
                        for rid in relation_ids
                        for uid in self.state["relations"][rid]["evidence_ids"]
                    ),
                ]
            )
        )
        units = [self.unit(uid) for uid in unit_ids]
        if set(record_ids) - self.state["records"].keys():
            raise ValueError("human review names unknown records")
        if not units and not record_ids:
            raise ValueError("human review needs original sources or saved records")
        for rid in record_ids:
            for uid in self.state["records"][rid]["source"]["evidence_ids"]:
                if uid not in {u["unit_id"] for u in units}:
                    units.append(self.unit(uid))
        field_paths = field_paths or {}
        # Tool callers sometimes address a saved record as /fields/x
        # because the public record envelope contains a fields object.
        # defer_review validates paths against that object, so accept the
        # envelope prefix and persist the canonical path relative to fields.
        normalized_field_paths = {}
        for rid, paths in field_paths.items():
            if isinstance(paths, list):
                normalized_field_paths[rid] = [
                    path.removeprefix("/fields")
                    if isinstance(path, str) and path.startswith("/fields/")
                    else path
                    for path in paths
                ]
            else:
                normalized_field_paths[rid] = paths
        field_paths = normalized_field_paths
        if set(field_paths) - set(record_ids):
            raise ValueError("field_paths must refer to deferred record_ids")
        for rid, paths in field_paths.items():
            if not isinstance(paths, list) or not paths:
                raise ValueError("local human review needs nonempty field paths")
            for path in paths:
                if not isinstance(path, str) or not path.startswith("/"):
                    raise ValueError("human field paths must be JSON Pointers")
                _field_value(self.state["records"][rid]["fields"], path)
        candidate_refs = []
        candidate_validation = None
        if isinstance(preferred_interpretation, Mapping) and impact != "none":
            # Full hypotheses may be marked as structurally checked for optional
            # downstream policies. Invalid or incomplete hypotheses remain verbatim
            # handoff notes and never prevent saving the human task.
            candidate_for_validation = copy.deepcopy(preferred_interpretation)
            for field_candidate in candidate_for_validation.get("field_candidates") or []:
                if isinstance(field_candidate, dict):
                    path = field_candidate.get("field_path")
                    if isinstance(path, str) and path.startswith("/fields/"):
                        field_candidate["field_path"] = path.removeprefix("/fields")
            try:
                from .review_interpretation import INTERPRETATION_CONTRACT, validate_interpretation

                candidate_refs = validate_interpretation(
                    candidate_for_validation,
                    record_ids=record_ids,
                    field_paths=field_paths,
                    observed_ids=self.state["observed"],
                )
            except (KeyError, TypeError, ValueError):
                candidate_refs = []
            if candidate_refs:
                candidate_validation = {
                    "contract": INTERPRETATION_CONTRACT,
                    "evidence_ids": candidate_refs,
                    "scope": "optional candidate structure and observed references checked; scientific truth remains unconfirmed",
                }
                known_units = {unit["unit_id"] for unit in units}
                for evidence_id in candidate_refs:
                    if evidence_id not in known_units:
                        units.append(self.unit(evidence_id))
                        known_units.add(evidence_id)
        entry = {
            "article_id": self.request.scope.article_id,
            "field_paths": field_paths,
            "record_ids": list(record_ids),
            "relation_ids": list(relation_ids),
            "unit_ids": [u["unit_id"] for u in units],
            "scope": "records" if record_ids else "relations" if relation_ids else "source",
            "reason": str(reason),
            "status": "source_note"
            if impact == "none" and origin != "technical"
            else "needs_human_review",
            "impact": impact,
            "origin": origin,
            "prior_review_refs": list(
                dict.fromkeys(
                    review.get("response_ref")
                    for review in self.state["reviews"]
                    if review.get("response_ref")
                    and not review.get("superseded")
                    and (
                        set(record_ids) & set(review.get("record_ids", []))
                        or set(relation_ids)
                        & {item.get("relation_id") for item in review.get("relations", [])}
                    )
                )
            ),
            "sources": [
                {
                    "unit_id": u["unit_id"],
                    "locator": u["locator"],
                    "content_path": u.get("content_path"),
                }
                for u in units
            ],
            "session_path": str(self.path),
            "last_call_id": (getattr(self.backend, "calls", []) or [{}])[-1].get("call_id"),
        }
        if preferred_interpretation is not None and impact != "none":
            # Optional scientific hypotheses are retained as provided.
            entry["preferred_interpretation"] = copy.deepcopy(preferred_interpretation)
        if candidate_validation is not None:
            entry["interpretation_validation"] = candidate_validation

        def same_issue(item):
            return (
                item.get("scope") == entry["scope"]
                and set(item["record_ids"]) == set(entry["record_ids"])
                and set(item.get("relation_ids", [])) == set(entry["relation_ids"])
                and item.get("field_paths", {}) == entry["field_paths"]
                and self.source_roots(item["unit_ids"]) == self.source_roots(entry["unit_ids"])
                and item.get("origin", "scientific") == origin
            )

        # The agent declares scientific impact; the host must not infer it from field names.
        # Disagreements irrelevant to the extraction are not scientific outputs.
        if impact == "none" and origin != "technical":
            return {
                "status": "irrelevant_to_extraction",
                "impact": "none",
                "origin": origin,
                "record_ids": list(record_ids),
                "reason": str(reason),
                "persisted": False,
                "next_action": "This difference does not affect the requested extraction. It was not saved as a source note, limitation, or human task; continue without changing the supported record.",
            }

        previous = next((item for item in self.state["manual_review"] if same_issue(item)), None)
        if previous is None:
            self.state["manual_review"].append(entry)
            self._mark_semantic_progress()
        else:
            if reason != previous["reason"]:
                previous.setdefault("additional_observations", []).append(str(reason))
            if preferred_interpretation is not None:
                previous["preferred_interpretation"] = copy.deepcopy(preferred_interpretation)
                if candidate_validation is not None:
                    previous["interpretation_validation"] = candidate_validation
                    previous["sources"] = list(
                        {
                            item["unit_id"]: item
                            for item in [*previous.get("sources", []), *entry["sources"]]
                        }.values()
                    )
                    previous["unit_ids"] = list(
                        dict.fromkeys([*previous.get("unit_ids", []), *entry["unit_ids"]])
                    )
                else:
                    previous.pop("interpretation_validation", None)
            entry = previous
        self.save()
        return {
            "status": "human_review",
            "origin": origin,
            "record_ids": list(record_ids),
            "unit_ids": entry["unit_ids"],
            "reason": str(reason),
            "next_action": "This scope is left for human review. Continue other sources, or submit if the remaining scope is complete.",
        }


__all__ = ["ArticleAgent", "IDS", "STRING", "_dumpable", "_save", "public"]
