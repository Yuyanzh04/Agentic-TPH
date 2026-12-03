# Agentic-TPH

**Continual evolution of TCR–pMHC binding prediction with a multi-agent virtual dry–wet loop**

Agentic-TPH is a multi-agent framework that connects experimental immunology studies, T-cell receptor (TCR)–peptide–major histocompatibility complex (pMHC) binding prediction, and personalized target prioritization in an iterative discovery cycle. Coordinating around a shared workspace across human and non-human MHC classes I and II (`human HLA class I`, `human HLA class II`, `non-human MHC class I`, and `non-human MHC class II`), three domain-specialized agents divide the loop:

1. **Curator (`pipeline.curator_agent`)**: Extracts source-verified experimental TCR–pMHC binding pairs alongside researcher–pMHC publication profiles from four sources:
   - **Public immune-receptor databases**: Queries and standardizes `IEDB`, `VDJdb`, and `McPAS-TCR`.
   - **Article text and figures**: Searches bibliographic metadata across `Europe PMC`, `PubMed`, `OpenAlex`, `Crossref`, and `Semantic Scholar`, consolidates preprints and peer-reviewed versions of record by `DOI`/`PMID`, and reads open-access full text from `Europe PMC`, user-supplied local PDF/HTML/XML files, or a caller-configured `DocumentAcquisitionProvider` (`CURATOR_DOCUMENT_PROVIDER`), extracting prose and figure evidence with verified source coordinates.
   - **Supplementary files**: Parses native spreadsheets (`XLSX`, `CSV`, `TSV`) deterministically in Python with cell-level row/column provenance and clone-identifier pairing across tables.
   - **Article-linked external repositories**: Discovers and extracts tabular datasets deposited on `Zenodo`, `GitHub`, `NCBI GEO`, and `Figshare` while preserving parent study provenance.
   Verified positive pairs are organized into four sequence-completeness levels (`Level I`–`Level IV`) and mapped to 34-position MHC binding-groove pseudosequences, while experimental non-binders and computational predictions are kept strictly separate.

2. **Trainer (`pipeline.trainer_agent` & `core_engine.trainer`)**: Fine-tunes and evaluates `ESM2-150M` binding predictors across sequence completeness `Levels I`–`IV` and custom MHC domain or antigen subsets. Clusters identical receptor groups (including terminal `C`/`F`/`W` variants) to prevent split leakage, constructs unseen-peptide evaluation sets ($d = 1, 2, \ge 3$) under within-MHC 1:1 degree-balanced negative pairing, extracts 640-dimensional layer-30 pMHC embeddings, and ranks candidate paired $\alpha\beta$ TCR clonotypes per MHC domain.

3. **Recommender (`pipeline.recommender_agent`)**: Resolves author identities via ORCID, institutional email, and coauthor metadata to construct researcher–pMHC publication histories. Prioritizes novel candidate pMHC targets aligned with each laboratory's host species, MHC class, and antigen focus by combining fine-tuned layer-30 pMHC embeddings with three-seed regularized histogram gradient-boosted decision trees over 38 domain-conservation, publication-history, and sequence-similarity features. Supports interactive natural-language target/investigator queries, unseen-peptide analysis, autonomous research-association network figure generation (`render_research_context_figures`), and multi-page visual PDF/HTML/Markdown recommendation reports (`report.pdf`, `report.html`, `report.md`).

All three agents read and write standardized artifacts in the **Shared Workspace (`pipeline.workspace`)**, and any agent can load custom laboratory tools or HTTP webhooks via `@agent_tool` and `--tool-plugin`.

## Installation & Verification

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env

# Verify installation and scientific contracts (~10s, no API keys or GPU required)
pytest -q
```

## Quick Start (Functional Walkthrough with Included `examples/` Fixtures)

The `examples/` directory includes a real CC BY 4.0 open-access viral immunology study (`PMC10009332.xml` & `articles.jsonl`: Clark et al., *Frontiers in Immunology* 2023, `DOI: 10.3389/fimmu.2022.1011935`, containing inline tetramer-sorted paired $\alpha\beta$ TCR tables across `HLA-A*02:01` influenza M1 and EBV epitopes; attribution in [examples/ATTRIBUTION.md](examples/ATTRIBUTION.md)) alongside multi-domain demonstration fixtures (`curated_pairs_demo.jsonl`, `eval_pairs_demo.csv`). To reproduce the manuscript's `TPH26` benchmarks, unseen-peptide splits, and pretrained checkpoints, see **[Manuscript Reproducibility & Data/Checkpoint Guide](docs/reproducibility.md)**.

### 1. Curator Agent: Preflight Check & Local Article/Table Parsing

```bash
# Verify configuration and local archive readiness without sending LLM requests
python -m pipeline.curator_agent --preflight --goal "Verify readiness" --out ./runs/preflight --env-file .env

# Parse the included example article manifest in source-only mode
python -m pipeline.curator_agent \
  --existing-inputs ./examples/articles.jsonl \
  --source-only \
  --goal "Extract experimentally verified TCR-pMHC binding pairs from the supplied study." \
  --shared-workspace ./runs/shared_workspace \
  --out ./runs/curator_example \
  --env-file .env

# Or parse your own article PDF/HTML/XML together with supplementary spreadsheets (XLSX/CSV/TSV)
python -m pipeline.curator_agent \
  --input-files ./my_paper.pdf ./Supp_Table_S1.xlsx \
  --doi "10.1038/s41590-025-00001-1" \
  --authors "First Author; Corresponding Author" \
  --goal "Extract all experimentally confirmed TCR-pMHC binding pairs from the article and supplementary table." \
  --shared-workspace ./runs/shared_workspace \
  --out ./runs/my_paper_curation \
  --env-file .env
```

### 2. Trainer CLI & Agent: Workspace Materialization, Training & Evaluation

Place pretrained `facebook/esm2_t30_150M_UR50D` weights under `./data/trainer_assets/esm2-150M/` with `./data/trainer_assets/manifest.json` (see [docs/trainer.md](docs/trainer.md)).

```bash
# Materialize a leak-free Level III workspace from curated binding pairs (no LLM key or GPU required)
python scripts/run_trainer_native.py materialize-workspace \
  --pairs ./examples/curated_pairs_demo.jsonl \
  --level 3 \
  --output-dir ./runs/demo_workspace

# Train a pan-MHC Level III predictor on the materialized workspace (--pep-max-len 30 covers Class I & II)
python scripts/run_trainer_native.py train \
  --data-dir ./runs/demo_workspace \
  --asset-root ./data/trainer_assets \
  --model-id esm2-150M \
  --level 3 \
  --pep-max-len 30 \
  --device cpu \
  --precision fp32 \
  --epochs 1 \
  --output-dir ./runs/demo_trainer_model

# Evaluate a trained checkpoint on a static-label evaluation CSV
python scripts/run_trainer_native.py eval \
  --test-csv ./examples/eval_pairs_demo.csv \
  --asset-root ./data/trainer_assets \
  --checkpoint ./runs/demo_trainer_model \
  --level 3 \
  --device cpu \
  --precision fp32 \
  --batch-size 16 \
  --num-workers 0 \
  --output-json ./runs/demo_eval_report.json

# Or drive custom subset filtering, training, and evaluation in natural language
python -m pipeline.trainer_agent \
  --shared-workspace ./runs/shared_workspace \
  --asset-root ./data/trainer_assets \
  --allow-execute \
  --run-root ./runs/trainer_agent \
  --goal "Materialize a Level III training workspace from the shared workspace, train an ESM2-150M predictor, and summarize validation performance." \
  --env-file .env
```

### 3. Recommender Agent, Interactive Queries & Full Three-Agent Loop

```bash
# Interactive researcher lookup and unseen-peptide TCR ranking
python -m pipeline.recommender_agent \
  --shared-workspace ./runs/shared_workspace \
  --asset-root ./data/trainer_assets \
  --run-root ./runs/recommender_query \
  --goal "Identify which investigators studied GILGFVFTL (HLA-A*02:01) and SIINFEKL (H-2-Kb), and rank candidate paired TCRs for the single-mutant peptide SIITFEKL (H-2-Kb)." \
  --env-file .env

# Generate personalized pMHC target and TCR recommendation reports (Markdown/HTML/PDF)
python -m pipeline.recommender_agent \
  --shared-workspace ./runs/shared_workspace \
  --run-root ./runs/recommender_reports \
  --goal "Update researcher-pMHC profiles from the shared workspace, rank novel candidate pMHC targets and paired TCRs, and generate source-linked PDF reports." \
  --env-file .env

# Run all three agents (Curator -> Trainer -> Recommender) in one workflow:
# Curator extracts multi-epitope paired TCRs from PMC10009332.xml while --seed-pairs seeds
# cross-species/class pairs into SharedWorkspace; --allow-trainer-execute enables training.
python -m pipeline.workspace \
  --run-root ./runs/cycle_01 \
  --shared-workspace ./runs/shared_workspace \
  --existing-inputs ./examples/articles.jsonl \
  --curator-source-only \
  --seed-pairs ./examples/curated_pairs_demo.jsonl \
  --asset-root ./data/trainer_assets \
  --allow-trainer-execute \
  --env-file .env
```

## Reproducing Manuscript Results

See **[docs/reproducibility.md](docs/reproducibility.md)** for:
- Access to the curated **TPH26** dataset release (`Levels I`–`IV` across human HLA class I/II and non-human MHC class I/II), longitudinal snapshots (`Hi-TPH`, `TPH25`, `TPH26`), unseen-peptide ($d = 1, 2, \ge 3$) and external (`IMMREP23`, `IMMREP25`) splits, chronological researcher–pMHC holdout benchmarks, and fine-tuned `ESM2-150M` checkpoints + `resolved_config.json`.
- Exact directory layouts, CSV column contracts, and multi-seed evaluation commands corresponding to Figures 2–5 and Extended Data Figures 1–5.

## Document Acquisition, Copyright & Publisher Terms

By default, **Curator** retrieves bibliographic metadata from public scholarly indexes (`Europe PMC`, `PubMed`, `OpenAlex`, `Crossref`, `Semantic Scholar`), open-access full text from `Europe PMC`, and datasets from public scientific repositories (`Zenodo`, `GitHub`, `NCBI GEO`, `Figshare`, `IEDB`, `VDJdb`, `McPAS-TCR`), or reads local files supplied directly via `--input-files` / `--existing-inputs`.

Automated scraping or paywall circumvention for subscription publisher content is **not** included. Users who wish to retrieve subscription or publisher-hosted full text programmatically must supply legitimately obtained local files or implement the `DocumentAcquisitionProvider` protocol (`connectors.literature_acquisition.provider`, configured via `CURATOR_DOCUMENT_PROVIDER=package.module:factory`) using authorized institutional or publisher Text and Data Mining (TDM) credentials in strict compliance with applicable copyright laws and each publisher's Terms of Service.

## Documentation

See [docs/README.md](docs/README.md) for architecture, reproducibility, data contracts, training specifications, and recommendation protocols.

## License

Released under the [Apache License 2.0](LICENSE).
