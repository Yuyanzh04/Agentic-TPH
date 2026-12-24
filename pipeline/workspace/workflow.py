"""End-to-end three-agent workflow (Curator -> SharedWorkspace -> Trainer -> Recommender)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import datetime as dt
import json
from pathlib import Path
from typing import Any

from connectors.chat_json_client import ChatJsonClient

from .runtime import ToolDefinition, load_external_tools
from .store import SharedWorkspace, atomic_write_json


def _utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat().replace("+00:00", "Z")


@dataclass(frozen=True)
class WorkflowConfig:
    run_root: Path
    shared_workspace_root: Path | None = None
    env_file: Path | None = None
    # Stage 1: Curator live execution or pre-existing Curator/release directory
    input_files: tuple[Path, ...] = ()
    existing_inputs: Path | None = None
    doi: str | None = None
    title: str | None = None
    authors: str | None = None
    curator_goal: str | None = None
    curator_task: str = "trainer"
    curator_source_only: bool = False
    curator_run_root: Path | None = None
    release_root: Path | None = None
    seed_pairs_path: Path | None = None
    skip_curator: bool = False
    # Stage 2 & 3: Trainer & Recommender
    checkpoint_path: Path | None = None
    asset_root: Path | None = None
    author_histories_path: Path | None = None
    candidate_targets_path: Path | None = None
    paper_metadata_path: Path | None = None
    embeddings_path: Path | None = None
    tcr_rankings_path: Path | None = None
    allow_trainer_execute: bool = False
    allow_email_send: bool = False
    skip_trainer: bool = False
    skip_recommender: bool = False
    resume: bool = False
    tool_plugins: tuple[str, ...] = ()
    trainer_goal: str = (
        "Inspect curated TCR-pMHC binding pairs in the shared workspace, plan or execute predictor updates, "
        "evaluate generalization on held-out splits when applicable, publish checkpoint, layer-30 pMHC embeddings, "
        "and ranked TCR clonotypes to the shared workspace, and submit the Trainer delivery."
    )
    recommender_goal: str = (
        "Inspect researcher-pMHC profiles and Trainer pMHC representations from the shared workspace, "
        "update researcher summaries, run chronological holdout validation when applicable, rank novel "
        "candidate pMHC targets aligned with each researcher's MHC class and host species, generate "
        "source-linked Markdown/HTML/PDF reports, and submit delivery."
    )


class AgenticWorkflow:
    """Runs Curator -> Trainer -> Recommender around a versioned SharedWorkspace."""

    def __init__(
        self,
        config: WorkflowConfig,
        *,
        clients: Sequence[ChatJsonClient] | None = None,
        trainer_extra_tools: Sequence[ToolDefinition] = (),
        recommender_extra_tools: Sequence[ToolDefinition] = (),
    ) -> None:
        self.config = config
        self.run_root = config.run_root.expanduser().resolve()
        ws_path = (
            config.shared_workspace_root.expanduser().resolve()
            if config.shared_workspace_root is not None
            else self.run_root / "shared_workspace"
        )
        self.workspace = SharedWorkspace(ws_path)
        self.clients = list(clients) if clients is not None else None
        plugin_tools = load_external_tools(config.tool_plugins)
        self.trainer_extra_tools = [*plugin_tools, *trainer_extra_tools]
        self.recommender_extra_tools = [*plugin_tools, *recommender_extra_tools]

    def _run_curator_stage(self) -> tuple[dict[str, Any], Path | None]:
        has_live_curator_request = bool(
            self.config.input_files
            or self.config.existing_inputs is not None
            or self.config.curator_goal
        )
        if self.config.skip_curator or not has_live_curator_request:
            return {"status": "skipped"}, self.config.curator_run_root

        from pipeline.curator_agent.cli import run_curator_in_process

        cur_out = (
            self.config.curator_run_root.expanduser().resolve()
            if self.config.curator_run_root is not None
            else self.run_root / "curator_run"
        )
        goal_text = (
            self.config.curator_goal
            or "Extract all experimentally verified TCR-pMHC binding pairs and source metadata."
        )
        argv: list[str] = [
            "--task",
            self.config.curator_task,
            "--goal",
            goal_text,
            "--out",
            str(cur_out),
            "--shared-workspace",
            str(self.workspace.root),
        ]
        if self.config.env_file is not None and (
            self.config.env_file.expanduser().is_file() or self.config.env_file != Path(".env")
        ):
            argv.extend(["--env-file", str(self.config.env_file.expanduser().resolve())])
        if self.config.input_files:
            argv.append("--input-files")
            argv.extend(str(Path(p).expanduser().resolve()) for p in self.config.input_files)
        elif self.config.existing_inputs is not None:
            argv.extend(
                ["--existing-inputs", str(self.config.existing_inputs.expanduser().resolve())]
            )
        if self.config.curator_source_only:
            argv.append("--source-only")
        if self.config.doi:
            argv.extend(["--doi", self.config.doi])
        if self.config.title:
            argv.extend(["--title", self.config.title])
        if self.config.authors:
            argv.extend(["--authors", self.config.authors])
        for tp in self.config.tool_plugins:
            argv.extend(["--tool-plugin", tp])
        if self.config.resume and (cur_out / "run_manifest.json").is_file():
            argv.append("--resume")

        rc = int(run_curator_in_process(argv))
        return {
            "status": "completed" if rc == 0 else "failed",
            "returncode": rc,
            "curator_run_root": str(cur_out),
        }, cur_out

    def run(self, *, resume: bool | None = None) -> dict[str, Any]:
        from pipeline.recommender_agent.agent import RecommenderAgent, RecommenderAgentConfig
        from pipeline.trainer_agent.agent import TrainerAgent, TrainerAgentConfig

        do_resume = self.config.resume if resume is None else bool(resume)
        self.run_root.mkdir(parents=True, exist_ok=True)
        wf_state_path = self.run_root / "workflow_state.json"
        saved_wf: dict[str, Any] = {}
        if do_resume and wf_state_path.is_file():
            saved_wf = json.loads(wf_state_path.read_text(encoding="utf-8"))

        started_at = str(saved_wf.get("started_at_utc") or _utc_now())

        if (
            do_resume
            and isinstance(saved_wf.get("curator_result"), dict)
            and saved_wf["curator_result"].get("status") in {"completed", "skipped"}
        ):
            curator_stage = dict(saved_wf["curator_result"])
            saved_croot = saved_wf.get("effective_curator_root")
            effective_curator_root = (
                Path(str(saved_croot)).expanduser().resolve() if saved_croot else None
            )
        else:
            curator_stage, effective_curator_root = self._run_curator_stage()
            atomic_write_json(
                wf_state_path,
                {
                    **saved_wf,
                    "started_at_utc": started_at,
                    "updated_at_utc": _utc_now(),
                    "curator_result": curator_stage,
                    "effective_curator_root": (
                        str(effective_curator_root) if effective_curator_root else None
                    ),
                },
            )
            saved_wf = json.loads(wf_state_path.read_text(encoding="utf-8"))

        if curator_stage.get("status") == "failed":
            summary = {
                "schema_version": "agentic_tph.workflow_result.1",
                "status": "partial",
                "failed_stage": "curator",
                "started_at_utc": started_at,
                "completed_at_utc": _utc_now(),
                "curator_result": curator_stage,
                "shared_workspace": self.workspace.snapshot_summary(),
            }
            atomic_write_json(self.run_root / "workflow_summary.json", summary)
            return summary

        if do_resume and saved_wf.get("ingest_completed") is True:
            curator_bindings = dict(saved_wf.get("curator_workspace_bindings") or {})
        else:
            has_extra_inputs = any(
                (
                    self.config.release_root,
                    self.config.seed_pairs_path,
                    self.config.author_histories_path,
                    self.config.candidate_targets_path,
                    self.config.paper_metadata_path,
                )
            )
            if curator_stage.get("status") == "completed" and not has_extra_inputs:
                snap_slots = self.workspace.snapshot_summary().get("slots") or {}
                curator_bindings = {
                    slot: dict(snap_slots[slot])
                    for slot in ("curated_binding_pairs", "researcher_pmhc_profiles")
                    if slot in snap_slots
                }
            else:
                curator_bindings = self.workspace.ingest_curator_delivery(
                    release_root=self.config.release_root,
                    curator_run_root=(
                        None
                        if curator_stage.get("status") == "completed"
                        else effective_curator_root
                    ),
                    seed_pairs_path=self.config.seed_pairs_path,
                    author_histories_path=self.config.author_histories_path,
                    candidate_targets_path=self.config.candidate_targets_path,
                    paper_metadata_path=self.config.paper_metadata_path,
                    producer="curator",
                )
            saved_wf.update(
                {
                    "started_at_utc": started_at,
                    "updated_at_utc": _utc_now(),
                    "ingest_completed": True,
                    "curator_workspace_bindings": curator_bindings,
                }
            )
            atomic_write_json(wf_state_path, saved_wf)

        trainer_result: dict[str, Any] = {"status": "skipped"}
        if not self.config.skip_trainer:
            if (
                do_resume
                and saved_wf.get("trainer_completed") is True
                and isinstance(saved_wf.get("trainer_result"), dict)
            ):
                trainer_result = dict(saved_wf["trainer_result"])
            else:
                trainer = TrainerAgent(
                    TrainerAgentConfig(
                        run_root=self.run_root / "trainer_run",
                        env_file=self.config.env_file,
                        release_root=self.config.release_root,
                        checkpoint_path=self.config.checkpoint_path,
                        embeddings_root=self.config.embeddings_path,
                        tcr_rankings_path=self.config.tcr_rankings_path,
                        asset_root=self.config.asset_root,
                        shared_repo_root=self.workspace.root,
                        allow_execute=self.config.allow_trainer_execute,
                    ),
                    clients=self.clients,
                    extra_tools=self.trainer_extra_tools,
                )
                trainer_result = trainer.run(self.config.trainer_goal, resume=do_resume)

            trainer_sub = trainer_result.get("submission") or {}
            trainer_closed_loop_invalid = False
            if (
                trainer_result.get("status") == "completed"
                and trainer_sub.get("mode") == "closed_loop_trainer_delivery"
            ):
                ckpt_slot = self.workspace.read_slot("predictor_checkpoints")
                ckpt_uris = ((ckpt_slot.get("payload") or {}).get("data") or {}).get(
                    "checkpoint_uris"
                ) or []
                has_real_ckpt = ckpt_slot.get("status") == "ready" and any(
                    Path(str(u)).expanduser().is_file() for u in ckpt_uris
                )
                if not has_real_ckpt:
                    trainer_closed_loop_invalid = True

            saved_wf.update(
                {
                    "updated_at_utc": _utc_now(),
                    "trainer_result": trainer_result,
                    "trainer_completed": bool(
                        trainer_result.get("status") == "completed"
                        and not trainer_closed_loop_invalid
                    ),
                }
            )
            atomic_write_json(wf_state_path, saved_wf)

            if trainer_result.get("status") != "completed" or trainer_closed_loop_invalid:
                summary = {
                    "schema_version": "agentic_tph.workflow_result.1",
                    "status": "partial",
                    "failed_stage": "trainer",
                    "started_at_utc": started_at,
                    "completed_at_utc": _utc_now(),
                    "curator_result": curator_stage,
                    "curator_workspace_bindings": curator_bindings,
                    "trainer_result": trainer_result,
                    "shared_workspace": self.workspace.snapshot_summary(),
                }
                atomic_write_json(self.run_root / "workflow_summary.json", summary)
                return summary

        recommender_result: dict[str, Any] = {"status": "skipped"}
        if not self.config.skip_recommender:
            if (
                do_resume
                and saved_wf.get("recommender_completed") is True
                and isinstance(saved_wf.get("recommender_result"), dict)
            ):
                recommender_result = dict(saved_wf["recommender_result"])
            else:
                recommender = RecommenderAgent(
                    RecommenderAgentConfig(
                        run_root=self.run_root / "recommender_run",
                        env_file=self.config.env_file,
                        author_histories_path=self.config.author_histories_path,
                        candidate_targets_path=self.config.candidate_targets_path,
                        paper_metadata_path=self.config.paper_metadata_path,
                        embeddings_path=self.config.embeddings_path,
                        tcr_rankings_path=self.config.tcr_rankings_path,
                        asset_root=self.config.asset_root,
                        shared_repo_root=self.workspace.root,
                        allow_email_send=self.config.allow_email_send,
                    ),
                    clients=self.clients,
                    extra_tools=self.recommender_extra_tools,
                )
                recommender_result = recommender.run(self.config.recommender_goal, resume=do_resume)
                saved_wf.update(
                    {
                        "updated_at_utc": _utc_now(),
                        "recommender_result": recommender_result,
                        "recommender_completed": recommender_result.get("status") == "completed",
                    }
                )
                atomic_write_json(wf_state_path, saved_wf)

        overall_status = (
            "completed"
            if recommender_result.get("status") in {"completed", "skipped"}
            else "partial"
        )
        summary = {
            "schema_version": "agentic_tph.workflow_result.1",
            "status": overall_status,
            "started_at_utc": started_at,
            "completed_at_utc": _utc_now(),
            "curator_result": curator_stage,
            "curator_workspace_bindings": curator_bindings,
            "trainer_result": trainer_result,
            "recommender_result": recommender_result,
            "shared_workspace": self.workspace.snapshot_summary(),
        }
        atomic_write_json(self.run_root / "workflow_summary.json", summary)
        return summary
