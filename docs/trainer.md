# Trainer Agent, Sequence Levels & Predictor CLI

## Sequence Completeness Levels (`core_engine.trainer`)

- **Level I**: Peptide + CDR3$\beta$
- **Level II**: Peptide + CDR3$\beta$ + 34-position MHC pseudosequence
- **Level III**: Peptide + paired CDR3$\alpha$ and CDR3$\beta$ (capped at 28 residues each) + 34-position MHC pseudosequence
- **Level IV**: Peptide + full-length $\alpha$ and $\beta$ variable domains (capped at 127 residues each) + 34-position MHC pseudosequence

Peptide sequence windows default to `13` residues for MHC class I models and expand to `30` residues whenever MHC class II data are included.

## Receptor Clustering & Within-MHC Balanced Negative Pairing

- Identical peptide–MHC–TCR groups (including terminal `C`/`F`/`W` variants) are clustered prior to splitting to prevent receptor leakage across training, validation, and test sets.
- Unseen-peptide ($d = 1, 2, \ge 3$) and cross-domain evaluation splits use within-MHC 1:1 degree-balanced bipartite negative pairing (`core_engine.trainer.data.balanced_pairing`), pairing each test pMHC exclusively with test-set TCRs restricted by the same 34-position MHC pseudosequence while excluding known positives.
- `materialize-workspace` accepts canonical MHC domain filters `human_I`, `human_II`, `nonhuman_I`, and `nonhuman_II` (common aliases `human_hla_i`, `human_hla_ii`, `nonhuman_mhc_i`, and `nonhuman_mhc_ii` are normalized automatically; unknown names raise `ValueError`). Standalone workspaces default to a `70/15/15` receptor-clustered train/validation/test split; pass `--val-fraction 0.10 --test-fraction 0.0` for a `90:10` train/validation split when evaluating exclusively on external benchmark CSVs.

## Pretrained Backbone Layout & CLI (`scripts/run_trainer_native.py`)

Place `facebook/esm2_t30_150M_UR50D` weights under `<asset_root>/esm2-150M/` alongside `<asset_root>/manifest.json` (`size` in bytes is optional: when provided, exact byte count is verified; when omitted, existence and non-zero file size are verified):

```json
{
  "schema_version": 1,
  "models": {
    "esm2-150M": {
      "relative_root": "esm2-150M",
      "files": [
        {"path": "config.json"},
        {"path": "pytorch_model.bin"},
        {"path": "special_tokens_map.json"},
        {"path": "tokenizer_config.json"},
        {"path": "vocab.txt"}
      ]
    }
  }
}
```

Evaluate any checkpoint (including pretrained directories from [`AI4Immu/Agentic-TPH`](https://huggingface.co/AI4Immu/Agentic-TPH)) on a standalone CSV (`--test-csv`, such as benchmark splits from [`datasets/AI4Immu/Agentic-TPH`](https://huggingface.co/datasets/AI4Immu/Agentic-TPH)) or workspace directory (`--data-dir`):

```bash
python scripts/run_trainer_native.py eval \
  --test-csv ./data/eval_pairs.csv \
  --asset-root ./data/trainer_assets \
  --checkpoint ./runs/trainer_model \
  --level 3 --device cpu --precision fp32 --batch-size 64 --num-workers 0 \
  --output-json ./runs/eval_report.json
```
