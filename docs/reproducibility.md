# Functional Verification & Data/Checkpoint Contracts

This repository provides the standalone **Agentic-TPH** multi-agent system (**Curator**, **Trainer**, **Recommender**, and **SharedWorkspace**), strictly decoupled from the standalone manuscript benchmark and ablation scripts under `exp/` (`exp/curator/`, `exp/trainer/`, `exp/recommender/`). Copyrighted full-text articles, private investigator contact records, and third-party baseline repositories are excluded.

## 1. Repository Fixtures & External Resources

| Tier | Contents | Access |
| --- | --- | --- |
| **In-Repository Code & Demo Fixtures** | Full Agentic-TPH source code, standalone manuscript experiment scripts (`exp/`), 34-position MHC pseudosequence tables (`core_engine/trainer/mhc_pseudosequence.py`), offline contract test suite (`pytest -q`), CC BY 4.0 open-access demonstration article (`examples/PMC12225687.xml`, `DOI: 10.1126/sciadv.ads5589`), and multi-domain demo tables (`examples/curated_pairs_demo.jsonl`, `examples/eval_pairs_demo.csv`) | Included directly in this Git repository |
| **Public Upstream Backbones & Databases** | Pretrained `facebook/esm2_t30_150M_UR50D` weights; public immune-receptor repositories (`IEDB`, `VDJdb`, `McPAS-TCR`) | Hugging Face (`facebook/esm2_t30_150M_UR50D`), `https://www.iedb.org/`, `https://vdjdb.cdr3.net/`, `https://friedmanlab.weizmann.ac.il/McPAS-TCR/` |
| **Curated Dataset Releases & Trained Checkpoints** | Curated four-domain `TPH26` dataset (`Levels I`–`IV` across human and non-human MHC classes I and II), evaluation benchmarks, and fine-tuned `ESM2-150M` checkpoints (`all_domains_level3`, `all_domains_level4`, `domain_predictors_level3/*`, `domain_predictors_level4/*`) + `resolved_config.json` (with zero personal contact/email PII) | Dataset & benchmarks: `https://huggingface.co/datasets/AI4Immu/Agentic-TPH`<br>Pretrained predictors: `https://huggingface.co/AI4Immu/Agentic-TPH` |
| **Online Web Portal** | Browser-based pan-MHC peptide–MHC target screening (`Level III` domain-matched `ESM2-150M` predictors over species-isolated paired $\alpha\beta$ TCR pools), experimental evidence lookup, indexed literature catalog, interactive benchmark explorer, and `TPH26` release downloads | `http://www.ustc-ai4immu.com/agentic-tph` |

## 2. CSV & Representation Contracts for `run_trainer_native.py`

Workspace splits (`train_data_fold0.csv`, `valid_data_fold0.csv`, `test_data_fold0.csv`) and standalone `--test-csv` files require exact columns:
- **Level I (`--level 1`)**: `pep`, `beta`, `label`
- **Level II (`--level 2`)**: `pep`, `hla` (34-position MHC binding-groove pseudosequence), `beta`, `label`
- **Level III (`--level 3`)**: `pep`, `hla` (34-position pseudosequence), `ab` (`CDR3alpha/CDR3beta`, max 28 aa per chain), `label`
- **Level IV (`--level 4`)**: `pep`, `hla` (34-position pseudosequence), `ab` (`Valpha/Vbeta` full variable domains, 70–127 aa per chain), `label`

To materialize a receptor-clustered, within-MHC 1:1 degree-balanced workspace from any curated CSV/JSON/JSONL file:

```bash
python scripts/run_trainer_native.py materialize-workspace \
  --pairs ./examples/curated_pairs_demo.jsonl \
  --level 3 --seed 42 \
  --output-dir ./runs/demo_workspace
```

## 3. End-to-End Pipeline Commands

### A. Curator Extraction (`pipeline.curator_agent`)

`--env-file` is optional when `./.env` exists or credentials are exported in the shell. Run directly on the bundled CC BY 4.0 XML file or via the offline article manifest:

```bash
# Direct local-file extraction (matches README Quick Start)
python -m pipeline.curator_agent \
  --input-files ./examples/PMC12225687.xml \
  --doi "10.1126/sciadv.ads5589" \
  --goal "Extract experimentally verified TCR-pMHC binding pairs from the supplied study." \
  --shared-workspace ./runs/shared_workspace \
  --out ./runs/curator_pmc12225687

# Offline manifest mode
python -m pipeline.curator_agent \
  --existing-inputs ./examples/articles.jsonl \
  --source-only \
  --goal "Extract experimentally verified TCR-pMHC binding pairs from the supplied study." \
  --shared-workspace ./runs/shared_workspace \
  --out ./runs/curator_demo
```

### B. Predictor Training & Standalone Evaluation (`scripts/run_trainer_native.py` / `pipeline.trainer_agent`)

Class-I-only models default to `--pep-max-len 13`; pan-MHC or MHC class II models use `--pep-max-len 30`:

```bash
python scripts/run_trainer_native.py train \
  --data-dir ./runs/demo_workspace \
  --asset-root ./data/trainer_assets \
  --model-id esm2-150M --level 3 --pep-max-len 30 --fixed-validation \
  --negative-blacklist ./runs/demo_workspace/negative_blacklist_corpus.csv \
  --seed 42 --precision fp32 --device cpu --epochs 1 \
  --output-dir ./runs/demo_trainer_model

python scripts/run_trainer_native.py eval \
  --test-csv ./examples/eval_pairs_demo.csv \
  --asset-root ./data/trainer_assets \
  --checkpoint ./runs/demo_trainer_model \
  --level 3 --device cpu --precision fp32 --batch-size 16 --num-workers 0 \
  --output-json ./runs/demo_eval_report.json
```

### C. Layer-30 pMHC Embeddings, Domain-Isolated TCR Ranking & Recommender (`pipeline.recommender_agent`)

`embed-pmhc` exports provenance-tagged 640-dimensional fine-tuned layer-30 representations (`finetuned_layer_30`, `encoder_source="finetuned"`, `effective_layer=30`, `embedding_dim=640`), and `rank-tcrs` scores candidate TCR clonotypes strictly within each target's matching MHC domain (`human_I`, `human_II`, `nonhuman_I`, `nonhuman_II`):

```bash
python scripts/run_trainer_native.py embed-pmhc \
  --targets ./runs/shared_workspace/store/candidate_targets.json \
  --asset-root ./data/trainer_assets \
  --checkpoint ./runs/demo_trainer_model \
  --layer 30 \
  --output-npz ./runs/pmhc_embeddings_layer30.npz

python scripts/run_trainer_native.py rank-tcrs \
  --targets ./runs/shared_workspace/store/candidate_targets.json \
  --tcr-pool ./runs/shared_workspace/store/curated_binding_pairs.jsonl \
  --asset-root ./data/trainer_assets \
  --checkpoint ./runs/demo_trainer_model \
  --top-k 3 \
  --output-jsonl ./runs/tcr_rankings.jsonl

python -m pipeline.recommender_agent \
  --shared-workspace ./runs/shared_workspace \
  --embeddings ./runs/pmhc_embeddings_layer30.npz \
  --tcr-rankings ./runs/tcr_rankings.jsonl \
  --run-root ./runs/recommender_demo \
  --goal "Update researcher-pMHC profiles, rank novel domain-matched candidate pMHCs and paired TCRs, and generate source-linked PDF/HTML/Markdown reports." \
  --env-file .env
```
