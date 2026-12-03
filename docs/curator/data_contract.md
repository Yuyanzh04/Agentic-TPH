# Curator Data & Experimental Outcome Contract

## Scope

Curator extracts TCR sequences, peptide epitopes, MHC restrictions, experimental assays, and primary-source coordinates across human and non-human MHC classes I and II (`human HLA class I`, `human HLA class II`, `non-human MHC class I`, and `non-human MHC class II`). Raw extracted strings are preserved verbatim alongside normalized fields.

## Outcome Types and Labels

Record categories and experimental association outcomes are represented orthogonally:

```text
record_kind:
  experimental_observation
  prediction
  design_candidate
  auxiliary_observation

association_status:
  positive
  strict_negative
  measured_unlabeled
  inconclusive
  not_tested
  association_unknown

label:
  1       experimentally confirmed positive TCR-pMHC binding pairs
  0       experimentally tested non-binding pairs
  null    unthresholded measurements, computational predictions, or incomplete records
```

### Admission Rules

- **Confirmed experimental positives (`label = 1`)**: Supported by explicit per-record experimental evidence (`record_positive`), author-designated positive assay tables (`table_positive`), or curated immune-receptor database entries (`source_row_positive`), such as pMHC multimer/tetramer staining, biophysical binding (`SPR`, `BLI`, $K_\text{D}$), antigen-specific T-cell activation matched to an exact receptor–pMHC pair, or experimental ternary structures.
- **Author positivity criteria & continuous readouts**: Each study's stated positivity threshold is preserved without transferring cutoffs across distinct assays. Continuous measurements without an author-defined cutoff retain `record_kind = experimental_observation`, `association_status = measured_unlabeled`, and `label = null` alongside `assay_name`, `measurement_value_raw`, `measurement_unit`, `measurement_direction`, `paper_qc_and_preprocessing`, and `evidence_location`.
- **Experimental non-binders (`label = 0`) vs computational predictions**: A `0` label requires that the exact TCR, peptide, and MHC were experimentally tested and reported negative. *In silico* binding predictions, docking models, and designed sequences are stored as `prediction` or `design_candidate` (`label = null`) and are excluded from training sets.
- **Haplotype or broad-serotype records**: Entries resolved only to broad serotypes or haplotypes (such as murine `H-2b`) lacking an unambiguous 34-position binding-groove pseudosequence are routed to auxiliary tables rather than predictor training sets.

### Storage and Release Mapping

Normalized paired-chain and single-chain records are emitted deterministically by `pipeline.curator_science` and registered in the shared workspace (`curated_binding_pairs` and `researcher_pmhc_profiles`).
