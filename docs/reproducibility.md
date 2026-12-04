# Manuscript Reproducibility & Data/Checkpoint Guide

This guide separates **runnable functional verification** (using CC BY 4.0 and multi-domain fixtures shipped inside `examples/`) from **full reproduction of every benchmark in the manuscript** (*Continual evolution of TCR–pMHC binding prediction with a multi-agent virtual dry–wet loop*).

## 1. Where Each Material Lives

| Tier | Contents | Exact Location / Access |
| --- | --- | --- |
| **In-Repository Code & Demo Fixtures** | Full Agentic-TPH source code, 34-position MHC pseudosequence tables (`core_engine/trainer/mhc_pseudosequence.py`), contract test suite (`pytest -q`), CC BY 4.0 open-access demonstration article (`examples/PMC10009332.xml`, `DOI: 10.3389/fimmu.2022.1011935`), and multi-domain demo tables (`examples/curated_pairs_demo.jsonl`, `examples/eval_pairs_demo.csv`) | Included directly in this Git repository |
| **Public Upstream Backbones & Databases** | Pretrained `facebook/esm2_t30_150M_UR50D` weights; public immune-receptor and benchmark repositories (`IEDB`, `VDJdb`, `McPAS-TCR`, `Hi-TPH`, `TCRDiff`, `IMMREP23`, `IMMREP25`) | Hugging Face (`facebook/esm2_t30_150M_UR50D`), `https://www.iedb.org/`, `https://vdjdb.cdr3.net/`, `https://friedmanlab.weizmann.ac.il/McPAS-TCR/`, `https://github.com/Jiadong001/Hi-TpH`, `https://doi.org/10.64898/2026.06.10.730756`, `https://github.com/justin-barton/IMMREP23/`, `https://doi.org/10.64898/2026.03.30.715276` |
| **Manuscript Reproduction Archive (`Agentic-TPH-repro-bundle-v1.tar.gz`)** | Curated `TPH26` release across all 6 species/MHC profiles (`Levels I`–`IV`), longitudinal snapshots (`Hi-TPH`, `TPH25`, `TPH26`), unseen-peptide ($d = 1, 2, \ge 3$) and deduplicated `IMMREP23`/`IMMREP25` test splits, 11 cross-domain MHC workspaces, 189-article curation benchmark (`A001`–`A189`), de-identified researcher–pMHC chronological splits ($n = 1,451$ validation / $n = 15,367$ test queries), and fine-tuned `ESM2-150M` checkpoints + `resolved_config.json` | Provided to editors and referees via editorial peer-review access (per the manuscript *Data Availability* and *Code Availability* statements) and deposited on Zenodo upon publication (unpack to `./data/repro_bundle/`) |

Expected directory structure after unpacking `Agentic-TPH-repro-bundle-v1.tar.gz` to `./data/repro_bundle/`:

```text
data/repro_bundle/
├── curation_benchmark_189/             # Fig. 2d & Extended Data Table 1 (A001–A189 manifests)
├── tph26/release/                      # Fig. 2b,c & Extended Data Fig. 1 (163,228 Level III positives)
│   ├── TPH_HiTPHplus_human_hla_i/      # Human HLA class I (Levels I–IV CSVs)
│   ├── TPH_human_hla_ii/               # Human HLA class II (Levels I–IV CSVs)
│   ├── TPH_mouse_mhc_i/                # Murine MHC class I (Levels I–IV CSVs)
│   ├── TPH_mouse_mhc_ii/               # Murine MHC class II (Levels I–IV CSVs)
│   ├── TPH_other_mhc_i/                # Non-murine non-human MHC class I (Levels I–IV CSVs)
│   ├── TPH_other_mhc_ii/               # Non-murine non-human MHC class II (Levels I–IV CSVs)
│   └── references.json                 # Bibliographic metadata & source provenance map
├── splits/
│   ├── longitudinal/                   # Fig. 3 & Extended Data Fig. 2d (hitph, tph25, tph26; Levels 3 & 4)
│   ├── source_ablations/               # Extended Data Fig. 2a (public_db, published_articles, external_repos)
│   ├── unseen_peptide/                 # Fig. 3 & Fig. 4 static 1:1 degree-balanced CSVs (d0, d1, d2, dge3)
│   ├── external/                       # Fig. 3 & Extended Data Fig. 2b,c (immrep23_level3.csv, immrep25_level3.csv)
│   └── pan_mhc_11_compositions/        # Fig. 4 & Extended Data Table 2 (all 11 MHC domain compositions)
├── checkpoints/                        # Fine-tuned 3-seed ESM2-150M checkpoints + resolved_config.json
│   ├── longitudinal/{hitph,tph25,tph26}_level{3,4}_seed{1559874338,590526454,1675157519}/
│   └── pan_mhc_11/{composition}_seed{1559874338,590526454,1675157519}/
└── recommender_benchmark/              # De-identified pMHC catalog & representations (zero personal contact/email PII)
    ├── author_histories.json           # De-identified canonical researcher-pMHC trajectories (no personal contact fields)
    ├── candidate_targets.json          # 21,051 sequence-resolved pMHC targets with 34-aa pseudosequences
    ├── pmhc_embeddings_layer30.npz     # 640-d fine-tuned layer-30 pMHC representations
    └── tcr_rankings.jsonl              # Strictly domain-isolated top-3 paired TCR clonotype rankings
```

## 2. CSV Column Contracts for `run_trainer_native.py`

Workspace splits (`train_data_fold0.csv`, `valid_data_fold0.csv`, `test_data_fold0.csv`) and standalone `--test-csv` files require exact columns:
- **Level I (`--level 1`)**: `pep`, `beta`, `label`
- **Level II (`--level 2`)**: `pep`, `hla` (34-position MHC binding-groove pseudosequence), `beta`, `label`
- **Level III (`--level 3`)**: `pep`, `hla` (34-position pseudosequence), `ab` (`CDR3alpha/CDR3beta`), `label`
- **Level IV (`--level 4`)**: `pep`, `hla` (34-position pseudosequence), `ab` (`Valpha/Vbeta` variable domains), `label`

To materialize a receptor-clustered, 1:1 degree-balanced workspace from any curated CSV/JSONL release:

```bash
python scripts/run_trainer_native.py materialize-workspace \
  --pairs ./data/repro_bundle/tph26/release/TPH_HiTPHplus_human_hla_i/level3.csv \
  --level 3 --seed 42 \
  --output-dir ./runs/workspaces/tph26_hlai_l3
```

## 3. Figure-by-Figure Reproduction Commands

### A. Curator Extraction & 189-Article Benchmark (Fig. 2, Extended Data Fig. 1, Extended Data Table 1)

```bash
python -m pipeline.curator_agent \
  --existing-inputs ./data/repro_bundle/curation_benchmark_189/articles.jsonl \
  --source-only \
  --goal "Extract experimentally verified TCR-pMHC binding pairs from the supplied study." \
  --out ./runs/curation_benchmark_run \
  --env-file .env
```

### B. Longitudinal Scaling, Source Ablations, `IMMREP23`/`IMMREP25` & Multi-Seed Summary (Fig. 3, Extended Data Fig. 2a–d)

Train across `n = 3` seeds (`1559874338`, `590526454`, `1675157519`), evaluate every checkpoint across all unseen-peptide edit-distance shells (`d1`, `d2`, `dge3`), `IMMREP23`, and `IMMREP25`, then aggregate arithmetic `mean ± s.d.` via `summarize-seeds`:

```bash
for RELEASE in hitph tph25 tph26; do
  for SEED in 1559874338 590526454 1675157519; do
    OUT_DIR="./runs/longitudinal/${RELEASE}_l3_seed${SEED}"
    python scripts/run_trainer_native.py train \
      --data-dir "./data/repro_bundle/splits/longitudinal/${RELEASE}_level3" \
      --asset-root ./data/trainer_assets \
      --model-id esm2-150M --level 3 --pep-max-len 13 \
      --seed "${SEED}" --precision bf16 --device cuda \
      --output-dir "${OUT_DIR}"

    for BENCH in unseen_d1 unseen_d2 unseen_dge3 immrep23 immrep25; do
      TEST_CSV="./data/repro_bundle/splits/unseen_peptide/${BENCH}_level3.csv"
      if [[ "${BENCH}" == immrep* ]]; then
        TEST_CSV="./data/repro_bundle/splits/external/${BENCH}_level3.csv"
      fi
      python scripts/run_trainer_native.py eval \
        --test-csv "${TEST_CSV}" \
        --asset-root ./data/trainer_assets \
        --checkpoint "${OUT_DIR}" \
        --level 3 --device cuda --precision fp32 --batch-size 128 \
        --output-json "${OUT_DIR}/eval_${BENCH}.json"
    done
  done

  for BENCH in unseen_d1 unseen_d2 unseen_dge3 immrep23 immrep25; do
    python scripts/run_trainer_native.py summarize-seeds \
      --eval-jsons ./runs/longitudinal/${RELEASE}_l3_seed{1559874338,590526454,1675157519}/eval_${BENCH}.json \
      --output-json "./runs/longitudinal/summary_${RELEASE}_${BENCH}.json"
  done
done
```

For Level IV scaling (Extended Data Fig. 2d), substitute `--level 4` and `*_level4` workspaces/test CSVs. For source-stream ablations (Extended Data Fig. 2a), iterate `STREAM in public_db published_articles external_repos` under `./data/repro_bundle/splits/source_ablations/${STREAM}` and aggregate with `summarize-seeds`.

### C. 11-Composition Cross-Domain MHC Transfer Matrix (Fig. 4, Extended Data Fig. 3, Extended Data Table 2)

Class-I-only compositions (`human_I`, `nonhuman_I`, `human_I__nonhuman_I`) use `--pep-max-len 13`; all compositions containing MHC class II (`human_II`, `nonhuman_II`, pairwise class I+II, and `all_four_domains`) use `--pep-max-len 30`:

```bash
for COMP in human_I human_II nonhuman_I nonhuman_II human_I__human_II human_I__nonhuman_I human_I__nonhuman_II human_II__nonhuman_I human_II__nonhuman_II nonhuman_I__nonhuman_II all_four_domains; do
  PEP_LEN=30
  if [[ "${COMP}" == "human_I" || "${COMP}" == "nonhuman_I" || "${COMP}" == "human_I__nonhuman_I" ]]; then
    PEP_LEN=13
  fi
  for SEED in 1559874338 590526454 1675157519; do
    OUT_DIR="./runs/pan_mhc/${COMP}_seed${SEED}"
    python scripts/run_trainer_native.py train \
      --data-dir "./data/repro_bundle/splits/pan_mhc_11_compositions/${COMP}" \
      --asset-root ./data/trainer_assets \
      --model-id esm2-150M --level 3 --pep-max-len "${PEP_LEN}" \
      --seed "${SEED}" --precision bf16 --device cuda \
      --output-dir "${OUT_DIR}"

    for DOM in human_I human_II nonhuman_I nonhuman_II; do
      if [[ "${PEP_LEN}" == "13" && "${DOM}" == *_II ]]; then continue; fi
      for STRATUM in d0 d1 d2 dge3; do
        python scripts/run_trainer_native.py eval \
          --test-csv "./data/repro_bundle/splits/unseen_peptide/${DOM}_${STRATUM}_level3.csv" \
          --asset-root ./data/trainer_assets \
          --checkpoint "${OUT_DIR}" \
          --level 3 --device cuda --precision fp32 --batch-size 128 \
          --output-json "${OUT_DIR}/eval_${DOM}_${STRATUM}.json"
      done
    done
  done

  for DOM in human_I human_II nonhuman_I nonhuman_II; do
    if [[ "${PEP_LEN}" == "13" && "${DOM}" == *_II ]]; then continue; fi
    for STRATUM in d0 d1 d2 dge3; do
      python scripts/run_trainer_native.py summarize-seeds \
        --eval-jsons ./runs/pan_mhc/${COMP}_seed{1559874338,590526454,1675157519}/eval_${DOM}_${STRATUM}.json \
        --output-json "./runs/pan_mhc/summary_${COMP}_on_${DOM}_${STRATUM}.json"
    done
  done
done
```

### D. Layer-30 pMHC Embeddings, Strictly Domain-Isolated TCR Ranking & Autonomous Recommender Agent

Pass the full multi-domain release directory (`./data/repro_bundle/tph26/release`, or multiple domain CSVs) to `--tcr-pool`. `rank-tcrs` enforces strict MHC-domain isolation (`human_I`, `human_II`, `nonhuman_I`, `nonhuman_II`): candidate TCR clonotypes are scored exclusively within each target's matching MHC domain, and any target whose MHC domain has no clonotypes in the supplied pool receives `top_rows: []` with `pool_status: "no_matching_domain_clonotypes"` (never cross-species or cross-class fallback). To protect investigator privacy and prevent unsolicited outreach, no personal contact or email records are distributed; `pipeline.recommender_agent` operates over user-supplied or de-identified workspace histories and verified 640-d fine-tuned layer-30 representations:

```bash
python scripts/run_trainer_native.py embed-pmhc \
  --targets ./data/repro_bundle/recommender_benchmark/candidate_targets.json \
  --asset-root ./data/trainer_assets \
  --checkpoint ./data/repro_bundle/checkpoints/pan_mhc_11/all_four_domains_seed1559874338/esm2-150M_fold0_best.pt \
  --layer 30 \
  --output-npz ./runs/pmhc_embeddings_layer30.npz

python scripts/run_trainer_native.py rank-tcrs \
  --targets ./data/repro_bundle/recommender_benchmark/candidate_targets.json \
  --tcr-pool ./data/repro_bundle/tph26/release \
  --asset-root ./data/trainer_assets \
  --checkpoint ./data/repro_bundle/checkpoints/pan_mhc_11/all_four_domains_seed1559874338/esm2-150M_fold0_best.pt \
  --top-k 3 \
  --output-jsonl ./runs/tcr_rankings.jsonl

python -m pipeline.recommender_agent \
  --author-histories ./data/repro_bundle/recommender_benchmark/author_histories.json \
  --candidate-targets ./data/repro_bundle/recommender_benchmark/candidate_targets.json \
  --embeddings ./runs/pmhc_embeddings_layer30.npz \
  --tcr-rankings ./runs/tcr_rankings.jsonl \
  --run-root ./runs/recommender_holdout \
  --goal "Run chronological coauthor-masked holdout validation across Last-one, Last-three, and Last-paper tasks (seeds 17, 42, 73), rank novel domain-matched candidate pMHCs and paired TCRs, and generate source-linked PDF/HTML/Markdown reports." \
  --env-file .env
```
