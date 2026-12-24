# Manuscript Experiments (`exp/`)

Standalone evaluation, dataset-construction, and ablation scripts supporting the Agentic-TPH manuscript experiments. These scripts are decoupled from live multi-agent orchestration (`pipeline/` and `connectors/`), reuse shared schema/IO helpers from `core_engine/`, and are excluded from the installable package wheel (`pyproject.toml`).

## Scope and Exclusions

- **Included**: Agentic-TPH's own experiment runners, split and within-MHC 1:1 degree-balanced negative-pairing builders, ablation scripts, scoring utilities, and evaluation protocols across Curator, Trainer, and Recommender.
- **Excluded**: Copyrighted full-text benchmark articles and manual overrides, investigator contact records or email scripts, cluster-specific paths/hostnames, and third-party external baseline repositories.

## Manuscript Mapping

| Suite | Manuscript Figures / Tables | Contents |
| --- | --- | --- |
| `exp/curator/` | Fig. 2d · Extended Data Table 1 · Supplementary Table 8 | Isolated single-article Curator benchmark runner (`curator_benchmark_run.py`, `curator_benchmark_native.py`, `curator_benchmark_execution.py`) and reference scorers (`curator_benchmark_score.py`, `score_curator_workbook_run.py`). |
| `exp/trainer/` | Figs. 3–4 · Extended Data Figs. 2–3 · Extended Data Table 2 · Supplementary Tables 2–3 | Within-MHC 1:1 degree-balanced bipartite negative pairing (`build_balanced_unseen_test.py`), chronological release splits (`build_tph25_temporal_split.py`, `build_level4_temporal_retrain.py`), source-stream and equal-sample ablations (`build_source_and_scale_ablations.py`), unified campaign runner (`run_trainer_campaign.py`), Level III/IV unseen-peptide edit-distance shells (`d = 1, 2, >= 3`), and four-domain cross-MHC transfer matrix builder (`build_pan_mhc_transfer_matrix.py`). |
| `exp/recommender/` | Fig. 5 · Extended Data Figs. 4–5 · Supplementary Tables 4–7, 9–10 | Multi-task holdout benchmark runner (`run_research_direction.py`; `Last-one`, `Last-three`, `Last-paper`; 38-feature three-seed HGB, Popularity, Item-CF, Max-KNN, Mean-KNN, Max-Mean KNN, Embedding Item-CF, direct-set, and discrete-flow models), metrics and cluster-bootstrap evaluator (`direction_evaluation.py`), representation controls (`run_hgb_representation_controls.py`), feature-group attribution controls (`run_hgb_attribution_controls.py`), pMHC embedding export/inference (`export_recommender_pmhc_embedding_inputs.py`, `infer_recommender_embeddings.py`), and single-report evaluation protocol (`report_eval_protocol.py`). |

## Public Data and Checkpoints

Run these scripts against the public dataset and checkpoint releases on Hugging Face:

- **Datasets & Benchmarks**: [`https://huggingface.co/datasets/AI4Immu/Agentic-TPH`](https://huggingface.co/datasets/AI4Immu/Agentic-TPH)
- **Pretrained Predictors**: [`https://huggingface.co/AI4Immu/Agentic-TPH`](https://huggingface.co/AI4Immu/Agentic-TPH)
- **Base Backbone**: [`https://huggingface.co/facebook/esm2_t30_150M_UR50D`](https://huggingface.co/facebook/esm2_t30_150M_UR50D)

Trainer scripts invoke the standalone native CLI at `scripts/run_trainer_native.py`. Override default locations via CLI flags or environment variables (`AGENTIC_TPH_CODE_ROOT`, `AGENTIC_TPH_PYTHON`, `AGENTIC_TPH_ASSET_ROOT`, `AGENTIC_TPH_EXP_ROOT`).

## External Baselines and Prior Releases (Not Bundled)

Third-party baselines compared in the manuscript are evaluated from their official upstream repositories and are never vendored inside this repository:

### Curator 189-Article Benchmark (5 systems / 6 baseline configurations)
- **OpenHands**: https://github.com/All-Hands-AI/OpenHands
- **Smolagents**: https://github.com/huggingface/smolagents
- **Biomni A1**: https://github.com/snap-stanford/Biomni
- **Claude Code**: official CLI release (Anthropic)
- **Codex CLI**: https://github.com/openai/codex

### Trainer IMMREP23 Predictors (9 published predictors) and Prior Release
- **Hi-TpH** (prior April 2024 release): https://github.com/Jiadong001/Hi-TpH
- **PanPep**, **UnifyImmun**, **DAISY**, **epiTCR**, **TEIM-Seq**, **PISTE**, **ERGO-II**, **STAPLER**, **TcrDesign-B-pan**: evaluated directly from their official released checkpoints and repositories (see Supplementary Table 3 and Supplementary References).

### Recommender External Baseline
- **FlowCF**: https://github.com/chengkai-liu/FlowCF
