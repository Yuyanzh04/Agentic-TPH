"""Autonomous, interactive, and continually updating RecommenderAgent runtime."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import os
from pathlib import Path
from typing import Any

from connectors.chat_json_client import ChatJsonClient
from pipeline.workspace.store import SharedRepository
from pipeline.workspace.runtime import (
    ToolDefinition,
    ToolLoopAgentRuntime,
    load_external_tools,
    resolve_agent_clients,
)

from .prompts import SYSTEM_PROMPT
from .tools import RecommenderWorkspaceState, build_recommender_tools


@dataclass(frozen=True)
class RecommenderAgentConfig:
    run_root: Path
    env_file: Path | None = None
    author_histories_path: Path | None = None
    candidate_targets_path: Path | None = None
    paper_metadata_path: Path | None = None
    embeddings_path: Path | None = None
    tcr_rankings_path: Path | None = None
    curator_run_root: Path | None = None
    shared_repo_root: Path | None = None
    asset_root: Path | None = None
    checkpoint_path: Path | None = None
    allow_email_send: bool | None = None
    allow_kmer_fallback: bool = False
    expected_encoder_source: str = "finetuned"
    expected_layer: int = 30
    expected_embedding_dim: int = 640
    max_turns: int = 16
    max_output_tokens: int = 4096
    tool_plugins: tuple[str, ...] = ()


class RecommenderAgent:
    """Goal-driven continual TCR-pMHC graph querying, hybrid ranking, report synthesis, and delivery agent."""

    def __init__(
        self,
        config: RecommenderAgentConfig,
        *,
        clients: Sequence[ChatJsonClient] | None = None,
        extra_tools: Sequence[ToolDefinition] = (),
    ) -> None:
        if config.embeddings_path is not None and not config.embeddings_path.expanduser().is_file():
            raise FileNotFoundError(
                f"explicit embeddings_path does not exist: {config.embeddings_path}"
            )
        self.config = config
        self.shared_repo = (
            SharedRepository(config.shared_repo_root)
            if config.shared_repo_root is not None
            else None
        )
        resolved_clients = (
            list(clients)
            if clients is not None
            else resolve_agent_clients(prefix="RECOMMENDER_AGENT", env_file=config.env_file)
        )
        allow_send = (
            os.environ.get("RECOMMENDER_ALLOW_EMAIL_SEND", "").strip().lower()
            in {"1", "true", "yes", "on"}
            if config.allow_email_send is None
            else bool(config.allow_email_send)
        )
        self.workspace = RecommenderWorkspaceState(
            run_root=config.run_root.expanduser().resolve(),
            profile_client=resolved_clients[0],
            env_file=config.env_file.expanduser().resolve() if config.env_file else None,
            author_histories_path=(
                config.author_histories_path.expanduser().resolve()
                if config.author_histories_path
                else None
            ),
            candidate_targets_path=(
                config.candidate_targets_path.expanduser().resolve()
                if config.candidate_targets_path
                else None
            ),
            paper_metadata_path=(
                config.paper_metadata_path.expanduser().resolve()
                if config.paper_metadata_path
                else None
            ),
            embeddings_path=(
                config.embeddings_path.expanduser().resolve() if config.embeddings_path else None
            ),
            tcr_rankings_path=(
                config.tcr_rankings_path.expanduser().resolve()
                if config.tcr_rankings_path
                else None
            ),
            curator_run_root=(
                config.curator_run_root.expanduser().resolve() if config.curator_run_root else None
            ),
            shared_repo=self.shared_repo,
            asset_root=(
                config.asset_root.expanduser().resolve()
                if config.asset_root
                else (
                    Path(os.environ["TRAINER_ASSET_ROOT"]).expanduser().resolve()
                    if os.environ.get("TRAINER_ASSET_ROOT")
                    else None
                )
            ),
            checkpoint_path=(
                config.checkpoint_path.expanduser().resolve() if config.checkpoint_path else None
            ),
            allow_email_send=allow_send,
            allow_kmer_fallback=bool(config.allow_kmer_fallback),
            expected_encoder_source=str(config.expected_encoder_source),
            expected_layer=int(config.expected_layer),
            expected_embedding_dim=int(config.expected_embedding_dim),
        )
        base_tools = build_recommender_tools(self.workspace)
        base_names = {t.name for t in base_tools}
        plugin_tools = load_external_tools(config.tool_plugins)
        all_tools = [*base_tools, *plugin_tools, *extra_tools]
        self._external_tool_names = [t.name for t in all_tools if t.name not in base_names]
        self.runtime = ToolLoopAgentRuntime(
            agent_role="recommender",
            system_prompt=SYSTEM_PROMPT,
            tools=all_tools,
            run_root=self.workspace.run_root,
            clients=resolved_clients,
            max_turns=config.max_turns,
            max_output_tokens=config.max_output_tokens,
        )

    def run(self, goal: str, *, resume: bool = False) -> dict[str, Any]:
        initial_context = {
            "author_histories_path": (
                str(self.workspace.author_histories_path)
                if self.workspace.author_histories_path
                else None
            ),
            "candidate_targets_path": (
                str(self.workspace.candidate_targets_path)
                if self.workspace.candidate_targets_path
                else None
            ),
            "embeddings_path": (
                str(self.workspace.embeddings_path) if self.workspace.embeddings_path else None
            ),
            "tcr_rankings_path": (
                str(self.workspace.tcr_rankings_path) if self.workspace.tcr_rankings_path else None
            ),
            "curator_run_root": (
                str(self.workspace.curator_run_root) if self.workspace.curator_run_root else None
            ),
            "allow_email_send": self.workspace.allow_email_send,
            "shared_repository": (
                self.shared_repo.snapshot_summary() if self.shared_repo is not None else None
            ),
            "external_tools": self._external_tool_names,
        }
        return self.runtime.run(
            goal=goal,
            initial_context=initial_context,
            state_snapshot_fn=self.workspace.snapshot,
            serialize_state_fn=self.workspace.to_checkpoint_dict,
            restore_state_fn=self.workspace.restore_from_checkpoint_dict,
            resume=resume,
        )
