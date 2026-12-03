# Multi-Agent Architecture & Shared Workspace

Agentic-TPH coordinates **Curator**, **Trainer**, and **Recommender** through a versioned shared workspace (`pipeline/workspace/store.py`) comprising six state slots and a cumulative store (`<shared_workspace>/store/`):

1. `curated_binding_pairs` (`Curator -> Trainer`): Deduplicated, source-verified experimental TCR–pMHC binding pairs across human and non-human MHC classes I and II (`store/curated_binding_pairs.jsonl`).
2. `researcher_pmhc_profiles` (`Curator -> Recommender`): Publication-linked researcher–pMHC histories, disambiguated author records, and sequence-resolved candidate pMHC targets.
3. `predictor_checkpoints` (`Trainer -> Recommender & Inference`): Fine-tuned `ESM2-150M` model checkpoints with training and evaluation summaries.
4. `pmhc_embeddings_and_tcr_scores` (`Trainer -> Recommender`): Layer-30 pMHC vector archives (`.npz`) and domain-matched top-ranked paired TCR clonotypes.
5. `researcher_summaries` (`Recommender` state): Structured researcher specialization summaries updated incrementally as new publications or researcher preferences arrive.
6. `recommendation_reports` (`Recommender` output): Source-linked Markdown, HTML, and PDF (`report.pdf`) recommendation reports with prioritized pMHC targets and paired TCRs.

## Three-Stage Workflow & Custom Tool Plugins

- **Unified Three-Agent Cycle (`python -m pipeline.workspace` / `AgenticWorkflow`)**: Runs `CuratorAgent` (on newly retrieved studies, public databases, or supplied `--input-files`), registers curated pairs and researcher–pMHC profiles in the shared workspace, updates predictors and embeddings via `TrainerAgent`, and generates personalized target/TCR reports via `RecommenderAgent`. New experimental assay tables or studies re-enter the cycle through `CuratorAgent` under identical provenance and standardization gates.
- **Custom Tool Plugins (`@agent_tool`, `ToolExtensionRegistry`, `make_http_webhook_tool`, `--tool-plugin`)**: Python functions or HTTP endpoints decorated with `@agent_tool` are automatically converted into JSON tool schemas and exposed to `CuratorAgent`, `TrainerAgent`, `RecommenderAgent`, and `AgenticWorkflow`.
- **Pluggable LLM Function Interface (`connectors.llm_client`)**: Built-in HTTP clients implement standard OpenAI Chat Completions (`POST /chat/completions` via `ChatJsonClient`) and Anthropic Messages (`POST /messages` with `x-api-key` via `AnthropicMessagesClient`). To integrate a custom model SDK or local inference engine, pass `FunctionLLMClient(fn)` in Python or set `CURATOR_MAIN_LLM_CLIENT`, `CURATOR_VISUAL_LLM_CLIENT`, `TRAINER_AGENT_LLM_CLIENT`, or `RECOMMENDER_AGENT_LLM_CLIENT` (`package.module:callable`) in `.env` where `callable(payload: Mapping[str, Any]) -> Mapping[str, Any]` returns an OpenAI-format completion dictionary.
