# Agentic-TPH

[![Python 3.11 | 3.12](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue.svg)](pyproject.toml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-green.svg)](LICENSE)
[![Scope: Pan-MHC I & II](https://img.shields.io/badge/MHC-Human%20%26%20Non--Human%20Class%20I%2FII-0ea5e9.svg)](docs/architecture.md)
[![Web Portal: Agentic-TPH](https://img.shields.io/badge/Web%20Portal-ustc--ai4immu.com%2Fagentic--tph-0f766e.svg)](http://www.ustc-ai4immu.com/agentic-tph)
[![Dataset: AI4Immu/Agentic-TPH](https://img.shields.io/badge/%F0%9F%A4%97%20Dataset-AI4Immu%2FAgentic--TPH-f59e0b.svg)](https://huggingface.co/datasets/AI4Immu/Agentic-TPH)
[![Models: AI4Immu/Agentic-TPH](https://img.shields.io/badge/%F0%9F%A4%97%20Models-AI4Immu%2FAgentic--TPH-f59e0b.svg)](https://huggingface.co/AI4Immu/Agentic-TPH)

**Agentic-TPH** is an autonomous multi-agent framework establishing a virtual dry–wet loop for continuous T-cell receptor (TCR)–peptide–major histocompatibility complex (pMHC) data curation, binding prediction, and personalized target recommendation across human and non-human MHC classes I and II. Three domain-specialized agents—**Curator**, **Trainer**, and **Recommender**—coordinate around a versioned **Shared Workspace** to connect newly published immunology studies with updated predictors and candidate experiments.

![Agentic-TPH Overview](./assets/overview.png)

## Online Web Portal

An interactive web portal (English / 中文) is hosted at **[http://www.ustc-ai4immu.com/agentic-tph](http://www.ustc-ai4immu.com/agentic-tph)** for browser-based pan-MHC TCR screening, literature exploration, and dataset access without local setup:

- **Workspace (`/agentic-tph/research`)** — Screen peptide–MHC targets across human (`HLA-I`, `HLA-II`) and non-human (`Mouse MHC-I/II`, `Rhesus MHC-I`) alleles with domain-matched `ESM2-150M` (`Level III`) predictors over species-isolated paired $\alpha\beta$ CDR3 pools, inspect full-pool score distributions and source assay records, export ranked candidates (`CSV`), verify paired CDR3 evidence, and subscribe to target updates.
- **Overview & Benchmark Explorer (`/agentic-tph/`)** — Compare `Hi-TPH`, `TPH25`, and `TPH26` across `Levels I`–`IV` and explore interactive `AUROC` and `AUPRC` benchmarks (`IMMREP23`, `IMMREP25`, and unseen-peptide edit-distance shells).
- **Literature & Releases (`/agentic-tph/literature`, `/agentic-tph/updates`)** — Search curated publications by DOI, PMID, or keywords, inspect longitudinal release timelines, and download `TPH26` datasets, benchmark sets, and species TCR pools.

## Architecture Overview

| Component | Package | Role | Shared Workspace I/O |
| --- | --- | --- | --- |
| **Curator** | `pipeline.curator_agent` | Extracts source-verified TCR–pMHC binding pairs and researcher–pMHC histories from public databases (`IEDB`, `VDJdb`, `McPAS-TCR`), articles, supplementary spreadsheets (`XLSX`/`CSV`/`TSV`), and external repositories (`Zenodo`, `GitHub`, `GEO`, `Figshare`) | Writes `curated_binding_pairs`, `researcher_pmhc_profiles` |
| **Trainer** | `pipeline.trainer_agent` · `core_engine.trainer` | Materializes receptor-clustered, within-MHC 1:1 balanced workspaces; fine-tunes and evaluates `ESM2-150M` predictors across `Levels I`–`IV`; exports 640-d layer-30 pMHC representations and domain-matched TCR rankings | Reads `curated_binding_pairs`; writes `predictor_checkpoints`, `pmhc_embeddings_and_tcr_scores` |
| **Recommender** | `pipeline.recommender_agent` | Resolves author identities via ORCID and coauthor networks; ranks novel candidate pMHC targets and paired $\alpha\beta$ TCR clonotypes; generates source-linked Markdown, HTML, and vector PDF reports | Reads profiles & representations; writes `researcher_summaries`, `recommendation_reports` |
| **Shared Workspace** | `pipeline.workspace` | Versioned six-slot state store, end-to-end `Curator → Trainer → Recommender` coordinator, and `@agent_tool` / custom LLM plugin runtime | Coordinates all six workspace slots |

## Pan-MHC Sequence Completeness Tiers

Expanding the hierarchical design of [Hi-TpH](https://github.com/Jiadong001/Hi-TpH) from human HLA class I to **human and non-human MHC classes I and II**, records and predictors are organized into four sequence tiers:

| Tier | Peptide | MHC (34-aa groove) | CDR3$\alpha$ | CDR3$\beta$ | Full $V\alpha$ / $V\beta$ (70–127 aa) | Native Trainer CSV Columns |
| :---: | :---: | :---: | :---: | :---: | :---: | --- |
| **Level I** | ✓ | | | ✓ | | `pep`, `beta`, `label` |
| **Level II** | ✓ | ✓ | | ✓ | | `pep`, `hla`, `beta`, `label` |
| **Level III** | ✓ | ✓ | ✓ | ✓ | | `pep`, `hla`, `ab` (`CDR3a/CDR3b`), `label` |
| **Level IV** | ✓ | ✓ | ✓ | ✓ | ✓ | `pep`, `hla`, `ab` (`Va/Vb`), `label` |

- **MHC pseudosequence (`hla`)**: Fixed 34-residue binding-groove representation across human HLA and non-human MHC classes I and II (NetMHCpan 4.1 / NetMHCIIpan 4.0).
- **Peptide window**: `13` aa for MHC class I workspaces; `30` aa whenever MHC class II records are included.

## Installation

```bash
git clone https://github.com/Yuyanzh04/Agentic-TPH.git
cd Agentic-TPH

python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt  # or: pip install -r requirements-lock.txt for pinned versions
cp .env.example .env

# Run fast offline contract tests (~10s, no API keys or GPU required)
make test-fast
# Full test suite including PyTorch model & closed-loop training tests (GPU recommended)
# make test
```

**Platform support**: Linux and macOS are supported. Native Windows is not currently supported due to POSIX `fcntl` workspace locking.

Configure LLM API credentials (`*_API_BASE`, `*_API_KEY`, `*_MODEL`) in `.env` before running LLM-driven agents. For predictor training and embedding extraction, place upstream [`facebook/esm2_t30_150M_UR50D`](https://huggingface.co/facebook/esm2_t30_150M_UR50D) weights under `./data/trainer_assets/esm2-150M/` alongside `./data/trainer_assets/manifest.json` (see [docs/trainer.md](docs/trainer.md)). Curated `TPH26` datasets/benchmarks and fine-tuned Agentic-TPH predictors are hosted on Hugging Face at [`datasets/AI4Immu/Agentic-TPH`](https://huggingface.co/datasets/AI4Immu/Agentic-TPH) and [`AI4Immu/Agentic-TPH`](https://huggingface.co/AI4Immu/Agentic-TPH).

## Quick Start

`examples/` ships a CC BY 4.0 open-access wet-lab TCR–pMHC study (`PMC12225687.xml` & `articles.jsonl`; [attribution](examples/ATTRIBUTION.md)) together with multi-domain demonstration fixtures (`curated_pairs_demo.jsonl`, `eval_pairs_demo.csv`).

### End-to-End Three-Agent Cycle

Run **Curator → Trainer → Recommender** via CLI:

```bash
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

Or invoke `AgenticWorkflow` from Python:

```python
from pathlib import Path
from pipeline.workspace import AgenticWorkflow, WorkflowConfig

result = AgenticWorkflow(
    WorkflowConfig(
        run_root=Path("./runs/cycle_01"),
        shared_workspace_root=Path("./runs/shared_workspace"),
        existing_inputs=Path("./examples/articles.jsonl"),
        curator_source_only=True,
        seed_pairs_path=Path("./examples/curated_pairs_demo.jsonl"),
        asset_root=Path("./data/trainer_assets"),
        allow_trainer_execute=True,
        env_file=Path(".env"),
    )
).run()
```

### Running Individual Agents & Native Predictor CLI

**1. Curator — Literature, Spreadsheet & Repository Extraction**

```bash
# Parse the bundled CC BY 4.0 study (or any local PDF/HTML/XML + XLSX/CSV/TSV) into Shared Workspace.
# Reads credentials from ./.env or shell environment (`--env-file` is optional).
python -m pipeline.curator_agent \
  --input-files ./examples/PMC12225687.xml \
  --doi "10.1126/sciadv.ads5589" \
  --goal "Extract experimentally confirmed TCR-pMHC binding pairs from the article and tables." \
  --shared-workspace ./runs/shared_workspace \
  --out ./runs/curator_pmc12225687
```

**2. Trainer — Workspace Materialization, Fine-Tuning, Evaluation & Representation Export**

```bash
# Materialize a leak-free, within-MHC 1:1 balanced Level III workspace
python scripts/run_trainer_native.py materialize-workspace \
  --pairs ./examples/curated_pairs_demo.jsonl --level 3 --output-dir ./runs/demo_workspace

# Train ESM2-150M (--device cuda --precision bf16 on GPU, or --device cpu --precision fp32)
# Use --fixed-validation to evaluate on the materialized balanced valid_data_fold0.csv;
# when redrawing negatives dynamically, pass --negative-blacklist ./runs/demo_workspace/negative_blacklist_corpus.csv.
python scripts/run_trainer_native.py train \
  --data-dir ./runs/demo_workspace --asset-root ./data/trainer_assets \
  --model-id esm2-150M --level 3 --pep-max-len 30 --fixed-validation \
  --negative-blacklist ./runs/demo_workspace/negative_blacklist_corpus.csv \
  --output-dir ./runs/demo_model

# Evaluate on a held-out CSV, export layer-30 pMHC embeddings, or dispatch via TrainerAgent
python scripts/run_trainer_native.py eval \
  --test-csv ./examples/eval_pairs_demo.csv --asset-root ./data/trainer_assets \
  --checkpoint ./runs/demo_model --level 3 --output-json ./runs/eval_report.json
```

**3. Recommender — Investigator Queries & Personalized Target/TCR Reports**

```bash
python -m pipeline.recommender_agent \
  --shared-workspace ./runs/shared_workspace \
  --run-root ./runs/recommender_reports \
  --goal "Update researcher-pMHC profiles, rank domain-matched candidate pMHCs and paired TCRs, and generate source-linked PDF/HTML/Markdown reports." \
  --env-file .env
```

### Extending Agents with Custom Tools (`@agent_tool`)

Any Python callable decorated with `@agent_tool` can be loaded into `Curator`, `Trainer`, `Recommender`, or `AgenticWorkflow` via `--tool-plugin path/to/plugin.py`:

```python
from pipeline.workspace import agent_tool


@agent_tool(description="Look up internal wet-lab peptide synthesis stock.")
def check_peptide_inventory(peptide: str) -> dict:
    return {"peptide": peptide, "in_stock": True}
```

## Repository Layout

```text
Agentic-TPH/
├── assets/                 # Architecture overview figure
├── connectors/             # OpenAI/Anthropic LLM clients & open-access document provider
├── core_engine/
│   ├── adapters/           # MHC taxonomy & allele normalization (human and non-human)
│   ├── curator/            # Task contracts & HLA/MHC reference sequence mappers
│   ├── domain/             # Shared TCR–pMHC binding record extraction & admission guards
│   ├── io.py               # Atomic UTF-8/JSON/JSONL I/O & directory locking
│   ├── recommender/        # Shared 38-feature schema, HGB ensemble & embedding archive I/O
│   └── trainer/            # Native ESM2/PLM models, checkpoints, 34-aa pseudosequences & balanced splits
├── pipeline/
│   ├── curator_agent/      # Autonomous Curator CLI, public DB & external repo channels
│   ├── curator_parsing/    # Text, spreadsheet & figure parsing with coordinate provenance
│   ├── curator_science/    # Sequence verification, conflict detection & normalization gates
│   ├── trainer_agent/      # Autonomous Trainer agent & validated job dispatcher
│   ├── recommender_agent/  # Researcher disambiguation, 38-feature HGB + ESM2 ranking & PDF reports
│   └── workspace/          # Versioned 6-slot Shared Workspace & 3-agent workflow coordinator
├── scripts/                # Standalone native Trainer CLI (run_trainer_native.py)
├── exp/                    # Standalone manuscript benchmark & ablation scripts (Curator, Trainer, Recommender)
├── examples/               # CC BY 4.0 article XML & multi-domain demo fixtures
├── docs/                   # Architecture, data contracts, module guides & verification specs
└── tests/                  # Offline contract tests for Curator, Trainer, Recommender & Workspace
```

## Documentation & Data Availability

- **[Online Web Portal (`ustc-ai4immu.com/agentic-tph`)](http://www.ustc-ai4immu.com/agentic-tph)** — Interactive pan-MHC TCR candidate screening, experimental evidence lookup, indexed literature search, benchmark explorer, and `TPH26` release downloads.
- **[Curated Dataset & Benchmarks (`datasets/AI4Immu/Agentic-TPH`)](https://huggingface.co/datasets/AI4Immu/Agentic-TPH)** — Curated four-domain `TPH26` positive records (`Levels I`–`IV` across human HLA-I/II and non-human MHC-I/II) and held-out evaluation benchmarks (`IMMREP23`, `IMMREP25`, unseen-peptide edit-distance shells, and cross-domain within-MHC 1:1 balanced splits).
- **[Pretrained Predictors (`AI4Immu/Agentic-TPH`)](https://huggingface.co/AI4Immu/Agentic-TPH)** — Fine-tuned `ESM2-150M` checkpoints (`all_domains_level3`, `all_domains_level4`, `domain_predictors_level3/{human_hla_i,human_hla_ii,nonhuman_mhc_i,nonhuman_mhc_ii}`, and `domain_predictors_level4/{human_hla_i,human_hla_ii,nonhuman_mhc_i,nonhuman_mhc_ii}`) with `resolved_config.json`.
- **[Architecture & Shared Workspace](docs/architecture.md)** — Six-slot state contract, workflow orchestration, custom `@agent_tool` plugins, and `FunctionLLMClient`.
- **[Curator Guide](docs/curator.md)** & **[Data Contract](docs/curator/data_contract.md)** — Multi-source extraction, sequence literal grounding, positivity criteria, and open-access / licensed TDM provider (`CURATOR_DOCUMENT_PROVIDER`) configuration.
- **[Trainer Guide](docs/trainer.md)** — Sequence tiers (`Levels I`–`IV`), receptor-cluster splitting, within-MHC balanced negative pairing, and backbone asset manifest format.
- **[Recommender Guide](docs/recommender.md)** — Author disambiguation, online three-seed HGB + layer-30 representation ranking, representation provenance verification, and visual report synthesis.
- **[Verification & Data/Checkpoint Guide](docs/reproducibility.md)** — Input/output schemas and CLI usage with the `AI4Immu/Agentic-TPH` dataset and pretrained predictors.
- **[Manuscript Experiments (`exp/`)](exp/README.md)** — Standalone Curator, Trainer, and Recommender evaluation, longitudinal/edit-distance/pan-MHC transfer, and 38-feature HGB holdout scripts decoupled from the live agent packages (excluding copyrighted articles, investigator PII, and third-party baseline repositories).

By default, Curator retrieves metadata from public indexes and full text/tables from open-access repositories (`Europe PMC`, `Zenodo`, `GitHub`, `NCBI GEO`, `Figshare`, `IEDB`, `VDJdb`, `McPAS-TCR`) or local files; subscription publisher access requires user-supplied files or an institutionally licensed `DocumentAcquisitionProvider` in compliance with applicable copyright and publisher Terms of Service.

## License

Released under the [Apache License 2.0](LICENSE).
