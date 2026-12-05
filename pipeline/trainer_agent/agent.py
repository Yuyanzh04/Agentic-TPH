"""Autonomous Trainer agent runtime."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from connectors.chat_json_client import ChatJsonClient
from pipeline.workspace.runtime import (
    ToolDefinition,
    ToolLoopAgentRuntime,
    load_external_tools,
    resolve_agent_clients,
)
from pipeline.workspace.store import SharedRepository

from .prompts import SYSTEM_PROMPT
from .tools import TrainerWorkspaceState, build_trainer_tools


@dataclass(frozen=True)
class TrainerAgentConfig:
    run_root: Path
    env_file: Path | None = None
    release_root: Path | None = None
    checkpoint_path: Path | None = None
    embeddings_root: Path | None = None
    tcr_rankings_path: Path | None = None
    asset_root: Path | None = None
    shared_repo_root: Path | None = None
    allow_execute: bool = False
    max_turns: int = 14
    max_output_tokens: int = 4096
    tool_plugins: tuple[str, ...] = ()


class TrainerAgent:
    """Goal-driven continual TCR-pMHC binding predictor agent."""

    def __init__(
        self,
        config: TrainerAgentConfig,
        *,
        clients: Sequence[ChatJsonClient] | None = None,
        extra_tools: Sequence[ToolDefinition] = (),
    ) -> None:
        self.config = config
        self.shared_repo = (
            SharedRepository(config.shared_repo_root)
            if config.shared_repo_root is not None
            else None
        )
        resolved_clients = (
            list(clients)
            if clients is not None
            else resolve_agent_clients(prefix="TRAINER_AGENT", env_file=config.env_file)
        )
        self.workspace = TrainerWorkspaceState(
            run_root=config.run_root.expanduser().resolve(),
            default_release_root=config.release_root.expanduser().resolve()
            if config.release_root
            else None,
            default_checkpoint_path=config.checkpoint_path.expanduser().resolve()
            if config.checkpoint_path
            else None,
            default_embeddings_root=config.embeddings_root.expanduser().resolve()
            if config.embeddings_root
            else None,
            default_tcr_rankings_path=config.tcr_rankings_path.expanduser().resolve()
            if config.tcr_rankings_path
            else None,
            default_asset_root=config.asset_root.expanduser().resolve()
            if config.asset_root
            else None,
            shared_repo=self.shared_repo,
            allow_execute=config.allow_execute,
        )
        plugin_tools = load_external_tools(config.tool_plugins)
        all_tools = [*build_trainer_tools(self.workspace), *plugin_tools, *extra_tools]
        self.runtime = ToolLoopAgentRuntime(
            agent_role="trainer",
            system_prompt=SYSTEM_PROMPT,
            tools=all_tools,
            run_root=self.workspace.run_root,
            clients=resolved_clients,
            max_turns=config.max_turns,
            max_output_tokens=config.max_output_tokens,
        )

    def run(self, goal: str, *, resume: bool = False) -> dict[str, Any]:
        initial_context = {
            "default_release_root": str(self.workspace.default_release_root)
            if self.workspace.default_release_root
            else None,
            "default_checkpoint_path": str(self.workspace.default_checkpoint_path)
            if self.workspace.default_checkpoint_path
            else None,
            "default_asset_root": str(self.workspace.default_asset_root)
            if self.workspace.default_asset_root
            else None,
            "allow_execute": self.workspace.allow_execute,
            "shared_repository": self.shared_repo.snapshot_summary()
            if self.shared_repo is not None
            else None,
            "external_tools": [
                t.name
                for t in self.runtime.tools.values()
                if t.name
                not in {
                    "inspect_sequential_releases",
                    "materialize_training_workspace",
                    "verify_partition_and_leakage",
                    "dispatch_trainer_job",
                    "extract_and_rank_for_recommender",
                    "compare_trainer_runs",
                    "answer_trainer_query",
                    "publish_trainer_repository_state",
                    "submit_trainer_delivery",
                }
            ],
        }
        return self.runtime.run(
            goal=goal,
            initial_context=initial_context,
            state_snapshot_fn=self.workspace.snapshot,
            serialize_state_fn=self.workspace.to_checkpoint_dict,
            restore_state_fn=self.workspace.restore_from_checkpoint_dict,
            resume=resume,
        )
