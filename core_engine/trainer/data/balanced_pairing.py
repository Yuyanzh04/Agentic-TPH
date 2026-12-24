"""Within-MHC 1:1 degree-balanced bipartite negative pairing and training workspace builder.

Implements the leak-free generalization evaluation and workspace construction protocol:
- Clusters TCR-pMHC observations by exact peptide, 34-position MHC pseudosequence, and
  core CDR3 stems (stripping conserved terminal C and F/W anchors) before split assignment.
- Within each 34-position MHC pseudosequence group, constructs 1:1 degree-balanced negatives
  via bipartite capacity matching (enforcing max_p count(p) <= floor(N_pos / 2) and excluding
  all known positive pairs and CFW-equivalent stems), so peptide-blind marginal priors yield
  an expected AUROC of 0.500.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
import csv
from pathlib import Path
import random
import re
from typing import Any

import numpy as np

from core_engine.adapters.mhc_taxonomy import (
    classify_mhc_allele,
    normalize_species_bucket,
    resolve_mhc_domain,
)
from core_engine.domain.binding_record import (
    FULL_ALPHA_FIELDS,
    FULL_BETA_FIELDS,
    extract_full_v_chains,
    extract_pair_fields,
    is_training_excluded_record,
)
from core_engine.trainer.mhc_pseudosequence import (
    PSEUDOSEQUENCE_LENGTH,
    default_table,
    resolve_allele_pseudosequence,
)

WORKSPACE_COLUMNS = ("pep", "hla", "hla.allele", "ab", "label", "beta")

__all__ = [
    "FULL_ALPHA_FIELDS",
    "FULL_BETA_FIELDS",
    "WORKSPACE_COLUMNS",
    "extract_full_v_chains",
]


def cfw_stem(seq: str) -> str:
    s = str(seq or "").strip().upper()
    return s.lstrip("C").rstrip("FW") or s


def tcr_cfw_signature(ab_or_beta: str) -> tuple[str, str]:
    raw = str(ab_or_beta or "").strip().upper()
    if "/" in raw:
        a, b = raw.split("/", 1)
        return (cfw_stem(a), cfw_stem(b))
    return ("", cfw_stem(raw))


def extract_source_cdr3_pair(row: Mapping[str, Any]) -> tuple[str, str]:
    """Extract (cdr3_alpha, cdr3_beta) prioritizing explicit CDR3 columns over model ab."""
    for col in ("split_cdr3_ab", "cdr3_ab", "ab_cdr3"):
        val = str(row.get(col) or "").strip().upper()
        if "/" in val:
            a, b = val.split("/", 1)
            return a.strip(), b.strip()
        if val:
            return "", val
    c3a = (
        str(row.get("alpha.cdr3") or row.get("cdr3a") or row.get("cdr3_alpha") or "")
        .strip()
        .upper()
    )
    c3b = (
        str(row.get("beta.cdr3") or row.get("cdr3b") or row.get("cdr3_beta") or "").strip().upper()
    )
    if c3a or c3b:
        return c3a, c3b
    ab = str(row.get("ab") or "").strip().upper()
    if "/" in ab:
        a, b = ab.split("/", 1)
        return a.strip(), b.strip()
    beta = str(row.get("beta") or "").strip().upper()
    return ("", beta or ab)


CANONICAL_MHC_DOMAINS = ("human_I", "human_II", "nonhuman_I", "nonhuman_II")
MHC_DOMAIN_ALIASES: dict[str, str] = {
    "human_i": "human_I",
    "human_hla_i": "human_I",
    "human_mhc_i": "human_I",
    "human_ii": "human_II",
    "human_hla_ii": "human_II",
    "human_mhc_ii": "human_II",
    "nonhuman_i": "nonhuman_I",
    "nonhuman_mhc_i": "nonhuman_I",
    "nonhuman_ii": "nonhuman_II",
    "nonhuman_mhc_ii": "nonhuman_II",
}


def normalize_mhc_domain_name(raw: str) -> str:
    """Normalize a canonical MHC domain ID or common alias, rejecting unknown values."""
    token = str(raw).strip()
    if token in CANONICAL_MHC_DOMAINS:
        return token
    resolved = MHC_DOMAIN_ALIASES.get(token.lower())
    if resolved is not None:
        return resolved
    raise ValueError(
        f"unsupported MHC domain {raw!r}; expected one of {list(CANONICAL_MHC_DOMAINS)}"
    )


def infer_mhc_domain(allele: str, mhc_class: str = "", mhc_species: str = "") -> str:
    return resolve_mhc_domain(allele, mhc_class, mhc_species)


def _solve_within_mhc_bipartite_matching(
    group_rows: list[dict[str, Any]],
    forbidden_stems: set[tuple[str, str, str, str]],
    rng: random.Random,
) -> list[dict[str, Any]] | None:
    """Exact 1:1 bipartite matching pairing each positive peptide slot i with TCR slot j."""
    n = len(group_rows)
    if n < 2:
        return None
    hla = str(group_rows[0]["hla"]).strip().upper()

    adj: list[list[int]] = []
    for i, row_i in enumerate(group_rows):
        pep_i = str(row_i["pep"]).strip().upper()
        candidates: list[int] = []
        for j, row_j in enumerate(group_rows):
            if i == j:
                continue
            src_j = str(
                row_j.get("_cdr3_ab")
                or row_j.get("cdr3_ab")
                or row_j.get("ab")
                or row_j.get("beta")
                or ""
            )
            c3a_j, c3b_j = tcr_cfw_signature(src_j)
            if (pep_i, hla, c3a_j, c3b_j) in forbidden_stems:
                continue
            candidates.append(j)
        rng.shuffle(candidates)
        adj.append(candidates)

    match_r = [-1] * n

    def dfs(u: int, visited: list[bool]) -> bool:
        for v in adj[u]:
            if visited[v]:
                continue
            visited[v] = True
            if match_r[v] == -1 or dfs(match_r[v], visited):
                match_r[v] = u
                return True
        return False

    order = list(range(n))
    rng.shuffle(order)
    for u in order:
        if not dfs(u, [False] * n):
            return None

    match_l = [-1] * n
    for right_idx, left_idx in enumerate(match_r):
        if left_idx < 0:
            return None
        match_l[left_idx] = right_idx

    negatives: list[dict[str, Any]] = []
    for i, row_i in enumerate(group_rows):
        donor = group_rows[match_l[i]]
        neg_row: dict[str, Any] = {
            "pep": str(row_i["pep"]).strip().upper(),
            "hla": hla,
            "hla.allele": str(row_i.get("hla.allele") or ""),
            "ab": str(donor.get("ab") or ""),
            "label": 0,
            "beta": str(donor.get("beta") or ""),
        }
        if donor.get("cdr3_ab"):
            neg_row["cdr3_ab"] = str(donor["cdr3_ab"])
        if donor.get("_cdr3_ab"):
            neg_row["_cdr3_ab"] = str(donor["_cdr3_ab"])
        negatives.append(neg_row)
    return negatives


def build_within_mhc_balanced_negatives(
    positive_rows: Sequence[Mapping[str, Any]],
    *,
    extra_blacklist_rows: Iterable[Mapping[str, Any]] = (),
    seed: int = 42,
    enforce_half_cap: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Construct within-MHC 1:1 degree-balanced positives + negatives for unbiased evaluation."""
    rng = random.Random(int(seed))
    table = default_table()

    def _coerce(row: Mapping[str, Any]) -> dict[str, Any] | None:
        pep = (
            str(row.get("pep") or row.get("peptide") or row.get("antigen.epitope") or "")
            .strip()
            .upper()
        )
        allele = str(
            row.get("hla.allele") or row.get("mhc_allele") or row.get("mhc.allele") or ""
        ).strip()
        hla = str(row.get("hla") or row.get("pseudo_sequence") or "").strip().upper()
        if len(hla) != PSEUDOSEQUENCE_LENGTH and allele:
            res = resolve_allele_pseudosequence(allele, table)
            if res is not None:
                hla = res.sequence
        src_a, src_b = extract_source_cdr3_pair(row)
        ab = str(row.get("ab") or "").strip().upper()
        beta = (
            str(row.get("beta") or row.get("cdr3b") or row.get("beta.cdr3") or src_b or "")
            .strip()
            .upper()
        )
        if not ab and src_a and src_b:
            ab = f"{src_a}/{src_b}"
        if not beta and "/" in ab:
            beta = ab.split("/", 1)[1]
        cdr3_ab = f"{src_a}/{src_b}" if src_a else src_b
        if not pep or not hla or not (ab or beta):
            return None
        coerced_row: dict[str, Any] = {
            "pep": pep,
            "hla": hla,
            "hla.allele": allele,
            "ab": ab,
            "label": 1,
            "beta": beta,
            "_cdr3_ab": cdr3_ab or ab or beta,
        }
        if row.get("cdr3_ab"):
            coerced_row["cdr3_ab"] = str(row["cdr3_ab"]).strip().upper()
        return coerced_row

    forbidden_stems: set[tuple[str, str, str, str]] = set()
    for row in (*positive_rows, *extra_blacklist_rows):
        coerced = _coerce(row)
        if coerced is not None:
            c3a, c3b = tcr_cfw_signature(coerced["_cdr3_ab"])
            forbidden_stems.add((coerced["pep"], coerced["hla"], c3a, c3b))

    by_hla: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in positive_rows:
        norm_row = _coerce(row)
        if norm_row is not None:
            by_hla[norm_row["hla"]].append(norm_row)

    balanced_rows: list[dict[str, Any]] = []
    matched_groups = 0
    infeasible_groups: list[dict[str, Any]] = []
    trimmed_positives = 0

    for hla, rows in sorted(by_hla.items()):
        working = list(rows)
        if enforce_half_cap and len(working) >= 2:
            # Iteratively trim dominant peptides so max_p count(p) <= floor(N_pos / 2)
            while len(working) >= 2:
                cap = len(working) // 2
                counts = Counter(r["pep"] for r in working)
                worst_pep, worst_cnt = counts.most_common(1)[0]
                if worst_cnt <= cap:
                    break
                keep_pep = [r for r in working if r["pep"] == worst_pep]
                others = [r for r in working if r["pep"] != worst_pep]
                if not others:
                    working = []
                    break
                rng.shuffle(keep_pep)
                target_keep = min(len(others), cap)
                trimmed_positives += len(keep_pep) - target_keep
                working = others + keep_pep[:target_keep]

        if len(working) < 2:
            infeasible_groups.append(
                {"hla": hla, "reason": "fewer_than_2_diverse_positives", "count": len(rows)}
            )
            continue

        negs = _solve_within_mhc_bipartite_matching(working, forbidden_stems, rng)
        if negs is None:
            infeasible_groups.append(
                {"hla": hla, "reason": "no_complete_bipartite_matching", "count": len(working)}
            )
            continue

        matched_groups += 1
        balanced_rows.extend(working)
        balanced_rows.extend(negs)

    summary = {
        "input_positive_count": len(positive_rows),
        "matched_positive_count": len(balanced_rows) // 2,
        "matched_negative_count": len(balanced_rows) // 2,
        "total_balanced_rows": len(balanced_rows),
        "matched_mhc_groups": matched_groups,
        "trimmed_dominant_positives": trimmed_positives,
        "infeasible_mhc_groups": infeasible_groups,
    }
    return balanced_rows, summary


def _write_workspace_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    has_cdr3_ab = any(bool(r.get("cdr3_ab")) for r in rows)
    cols = (*WORKSPACE_COLUMNS, "cdr3_ab") if has_cdr3_ab else WORKSPACE_COLUMNS
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(cols))
        writer.writeheader()
        for r in rows:
            writer.writerow({col: r.get(col, "") for col in cols})


def materialize_training_workspace(
    pair_records: Sequence[Mapping[str, Any]],
    output_dir: Path,
    *,
    level: str = "3",
    domains: Sequence[str] | None = None,
    species: Sequence[str] | None = None,
    mhc_classes: Sequence[str] | None = None,
    mhc_alleles: Sequence[str] | None = None,
    peptides: Sequence[str] | None = None,
    antigen_keywords: Sequence[str] | None = None,
    min_peptide_len: int | None = None,
    max_peptide_len: int | None = None,
    max_records: int | None = None,
    seed: int = 42,
    val_fraction: float = 0.15,
    test_fraction: float = 0.15,
    pseudosequence_paths: Iterable[Path] = (),
) -> dict[str, Any]:
    """Convert curated TCR-pMHC binding pairs into a receptor-disjoint training workspace with custom filters."""
    output_dir = Path(output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    table = default_table(pseudosequence_paths)
    allowed_domains = (
        {normalize_mhc_domain_name(d) for d in domains if str(d).strip()} if domains else None
    )
    allowed_species = (
        {str(s).strip().lower() for s in species if str(s).strip()} if species else None
    )
    allowed_classes = (
        {str(c).strip().upper() for c in mhc_classes if str(c).strip()} if mhc_classes else None
    )
    allele_filters = (
        [str(a).strip().upper() for a in mhc_alleles if str(a).strip()] if mhc_alleles else None
    )
    peptide_filters = (
        {str(p).strip().upper() for p in peptides if str(p).strip()} if peptides else None
    )
    kw_filters = (
        [str(k).strip().lower() for k in antigen_keywords if str(k).strip()]
        if antigen_keywords
        else None
    )

    standard_aa = frozenset("ACDEFGHIKLMNPQRSTVWY")
    vdomain_cdr3_re = re.compile(
        r"[YF][A-Z](C[A-Z]{3,27}[FW])(?:(?:[GAW][A-Z]G[TSINQ]|G[A-Z]{2}T)[A-Z][LVIM]|GNVLHCGSGT)"
    )

    def _valid_vdomain(seq: str) -> bool:
        return 70 <= len(seq) <= 127 and set(seq) <= standard_aa

    def _infer_cdr3_from_vdomain(seq: str) -> str:
        matches = vdomain_cdr3_re.findall(seq[:155])
        return matches[-1] if matches else ""

    normalized_positives: list[dict[str, Any]] = []
    seen_exact: set[tuple[str, str, str, str]] = set()
    unresolved_alleles: Counter[str] = Counter()
    skipped_missing_variable_domains = 0

    for rec in pair_records:
        if is_training_excluded_record(rec):
            continue
        vals = rec.get("values") if isinstance(rec.get("values"), Mapping) else rec
        pep, allele, ext_c3a, ext_c3b = extract_pair_fields(rec)
        lvl_raw = str(level).strip().upper()
        lvl = {"I": "1", "II": "2", "III": "3", "IV": "4"}.get(lvl_raw, lvl_raw)
        c3a, c3b = extract_source_cdr3_pair(vals)
        if not (c3a and c3b):
            ra, rb = extract_source_cdr3_pair(rec)
            c3a = c3a or ra or ext_c3a
            c3b = c3b or rb or ext_c3b
        vseq_a, vseq_b = extract_full_v_chains(rec)
        ab_raw = str(rec.get("ab") or vals.get("ab") or "").strip().upper()
        if ab_raw and "/" in ab_raw and ab_raw.count("/") == 1 and not (c3a and c3b):
            cand_a, cand_b = ab_raw.split("/", 1)
            if _valid_vdomain(cand_a) and _valid_vdomain(cand_b):
                c3a = c3a or _infer_cdr3_from_vdomain(cand_a) or cand_a
                c3b = c3b or _infer_cdr3_from_vdomain(cand_b) or cand_b
            else:
                c3a = c3a or cand_a
                c3b = c3b or cand_b
        if lvl == "4" and not (c3a and c3b) and _valid_vdomain(vseq_a) and _valid_vdomain(vseq_b):
            c3a = c3a or _infer_cdr3_from_vdomain(vseq_a) or vseq_a
            c3b = c3b or _infer_cdr3_from_vdomain(vseq_b) or vseq_b
        if not pep or not c3b:
            continue
        if lvl in {"3", "4"} and not c3a:
            continue

        tax = classify_mhc_allele(allele) if allele else None
        sp_val = (
            str(rec.get("mhc_species") or (tax.species if tax and tax.species else "") or "")
            .strip()
            .lower()
        )
        cls_val = (
            str(rec.get("mhc_class") or (tax.mhc_class if tax and tax.mhc_class else "") or "")
            .strip()
            .upper()
        )
        dom = infer_mhc_domain(allele, cls_val, sp_val)
        if allowed_domains is not None and dom not in allowed_domains:
            continue
        if allowed_species is not None:
            matched_species = False
            for raw_s in allowed_species:
                s = str(raw_s).strip().lower()
                if not s:
                    continue
                if sp_val == s:
                    matched_species = True
                    break
                if s in {"human", "nonhuman"} and normalize_species_bucket(sp_val) == s:
                    matched_species = True
                    break
                if re.search(rf"(?<![a-z]){re.escape(s)}(?![a-z])", sp_val):
                    matched_species = True
                    break
            if not matched_species:
                continue
        if allowed_classes is not None and cls_val not in allowed_classes:
            continue
        if allele_filters is not None and not any(af in allele.upper() for af in allele_filters):
            continue
        if peptide_filters is not None and pep not in peptide_filters:
            continue
        if min_peptide_len is not None and len(pep) < int(min_peptide_len):
            continue
        if max_peptide_len is not None and len(pep) > int(max_peptide_len):
            continue
        if kw_filters is not None:
            src_meta = rec.get("source") if isinstance(rec.get("source"), Mapping) else {}
            blob = " ".join(
                str(x or "")
                for x in (
                    vals.get("antigen.protein"),
                    vals.get("antigen.category"),
                    rec.get("antigen"),
                    rec.get("category"),
                    src_meta.get("doi"),
                    src_meta.get("title"),
                )
            ).lower()
            if not any(kw in blob for kw in kw_filters):
                continue

        pseudo = str(rec.get("pseudo_sequence") or rec.get("hla") or "").strip().upper()
        if len(pseudo) != PSEUDOSEQUENCE_LENGTH and allele:
            res = resolve_allele_pseudosequence(allele, table)
            if res is not None:
                pseudo = res.sequence
        if lvl in {"2", "3", "4"} and len(pseudo) != PSEUDOSEQUENCE_LENGTH:
            unresolved_alleles[allele or "missing"] += 1
            continue

        cdr3_pair = f"{c3a}/{c3b}" if c3a else c3b
        if lvl == "4":
            if _valid_vdomain(vseq_a) and _valid_vdomain(vseq_b):
                ab_val = f"{vseq_a}/{vseq_b}"
                beta_val = vseq_b
            elif ab_raw and ab_raw.count("/") == 1:
                raw_va, raw_vb = ab_raw.split("/", 1)
                if _valid_vdomain(raw_va) and _valid_vdomain(raw_vb):
                    ab_val = f"{raw_va}/{raw_vb}"
                    beta_val = raw_vb
                else:
                    skipped_missing_variable_domains += 1
                    continue
            else:
                skipped_missing_variable_domains += 1
                continue
        else:
            if lvl == "3" and (len(c3a) > 28 or len(c3b) > 28):
                continue
            if lvl in {"1", "2"} and len(c3b) > 28:
                continue
            ab_val = cdr3_pair
            beta_val = c3b
        exact_key = (pep, pseudo, ab_val, cdr3_pair)
        if exact_key in seen_exact:
            continue
        seen_exact.add(exact_key)
        pos_entry: dict[str, Any] = {
            "pep": pep,
            "hla": pseudo,
            "hla.allele": allele,
            "ab": ab_val,
            "label": 1,
            "beta": beta_val,
            "_cdr3_ab": cdr3_pair,
            "_domain": dom,
        }
        if lvl == "4" or ab_val != cdr3_pair:
            pos_entry["cdr3_ab"] = cdr3_pair
        normalized_positives.append(pos_entry)

    if (
        max_records is not None
        and int(max_records) > 0
        and len(normalized_positives) > int(max_records)
    ):
        sub_rng = random.Random(int(seed))
        normalized_positives = sub_rng.sample(normalized_positives, int(max_records))

    if len(normalized_positives) < 2:
        raise ValueError(
            f"Need at least 2 resolved positive pairs to materialize a Trainer workspace, got {len(normalized_positives)}"
        )

    # Cluster by CFW receptor-pMHC group so no receptor variant leaks between train/val/test
    clusters: dict[tuple[str, str, str, str], list[dict[str, Any]]] = defaultdict(list)
    all_positive_stems: set[tuple[str, str, str, str]] = set()
    for row in normalized_positives:
        c3a_s, c3b_s = tcr_cfw_signature(row["_cdr3_ab"])
        clusters[(row["pep"], row["hla"], c3a_s, c3b_s)].append(row)
        all_positive_stems.add((row["pep"], row["hla"], c3a_s, c3b_s))

    cluster_keys = sorted(clusters.keys())
    rng = random.Random(int(seed))
    rng.shuffle(cluster_keys)

    n_clusters = len(cluster_keys)
    if n_clusters == 2:
        n_test = 0
        n_val = 1 if val_fraction > 0 else 0
    elif n_clusters == 3:
        n_test = 1 if test_fraction > 0 else 0
        n_val = 1 if (val_fraction > 0 and n_clusters - n_test >= 2) else 0
    else:
        n_test = max(1, int(round(n_clusters * test_fraction))) if test_fraction > 0 else 0
        n_val = max(1, int(round(n_clusters * val_fraction))) if val_fraction > 0 else 0
        if n_clusters - n_test - n_val < 1:
            if val_fraction > 0:
                n_val = min(1, n_clusters - 1)
            if test_fraction > 0 and n_clusters - n_val >= 2:
                n_test = min(1, n_clusters - n_val - 1)
            else:
                n_test = 0

    test_keys = set(cluster_keys[:n_test])
    val_keys = set(cluster_keys[n_test : n_test + n_val])

    train_pos = [
        r for k in cluster_keys if k not in test_keys and k not in val_keys for r in clusters[k]
    ]
    val_pos = [r for k in cluster_keys if k in val_keys for r in clusters[k]]
    test_pos = [r for k in cluster_keys if k in test_keys for r in clusters[k]]

    val_rows, val_balance = build_within_mhc_balanced_negatives(
        val_pos, extra_blacklist_rows=normalized_positives, seed=seed + 1
    )
    if not val_rows:
        # Fallback for tiny synthetic sets with <2 rows per MHC in val: pair strictly within MHC
        val_rows = list(val_pos)
        for vp in val_pos:
            for donor in train_pos:
                if donor["hla"] != vp["hla"]:
                    continue
                dc3a, dc3b = tcr_cfw_signature(donor["_cdr3_ab"])
                if (vp["pep"], vp["hla"], dc3a, dc3b) not in all_positive_stems:
                    neg_item = {**vp, "ab": donor["ab"], "beta": donor["beta"], "label": 0}
                    if "cdr3_ab" in donor:
                        neg_item["cdr3_ab"] = donor["cdr3_ab"]
                    val_rows.append(neg_item)
                    break

    test_rows, test_balance = build_within_mhc_balanced_negatives(
        test_pos, extra_blacklist_rows=normalized_positives, seed=seed + 2
    )
    if not test_rows:
        test_rows = list(test_pos)
        for tp in test_pos:
            for donor in train_pos:
                if donor["hla"] != tp["hla"]:
                    continue
                dc3a, dc3b = tcr_cfw_signature(donor["_cdr3_ab"])
                if (tp["pep"], tp["hla"], dc3a, dc3b) not in all_positive_stems:
                    neg_item = {**tp, "ab": donor["ab"], "beta": donor["beta"], "label": 0}
                    if "cdr3_ab" in donor:
                        neg_item["cdr3_ab"] = donor["cdr3_ab"]
                    test_rows.append(neg_item)
                    break

    _write_workspace_csv(output_dir / "train_data_fold0.csv", train_pos)
    _write_workspace_csv(output_dir / "valid_data_fold0.csv", val_rows)
    _write_workspace_csv(output_dir / "test_data_fold0.csv", test_rows)

    lvl_norm = {"I": "1", "II": "2", "III": "3", "IV": "4"}.get(
        str(level).strip().upper(), str(level).strip()
    )
    pool_col = "ab" if lvl_norm in {"3", "4"} else "beta"
    pool_by_stem: dict[tuple[str, str], set[str]] = defaultdict(set)
    for r in train_pos:
        pool_by_stem[tcr_cfw_signature(r["_cdr3_ab"])].add(str(r[pool_col]))
    blacklist_by_pep: dict[str, set[str]] = defaultdict(set)
    for r in (*train_pos, *val_pos):
        blacklist_by_pep[r["pep"]].add(str(r[pool_col]))
    for r in normalized_positives:
        stem = tcr_cfw_signature(r["_cdr3_ab"])
        blacklist_by_pep[r["pep"]].update(pool_by_stem.get(stem, ()))
    with (output_dir / "negative_blacklist_corpus.csv").open(
        "w", encoding="utf-8", newline=""
    ) as fh:
        bl_writer = csv.writer(fh)
        bl_writer.writerow(["pep", "ab"])
        for pep_key in sorted(blacklist_by_pep):
            for partner in sorted(blacklist_by_pep[pep_key]):
                bl_writer.writerow([pep_key, partner])
    unique_tcrs = sorted({str(r[pool_col]) for r in train_pos if str(r.get(pool_col) or "")})
    np.save(
        output_dir / "tcr2candidates_pools.npy",
        np.asarray(unique_tcrs, dtype=np.str_),
        allow_pickle=False,
    )

    domain_counts = Counter(r["_domain"] for r in normalized_positives)
    max_obs_pep = max((len(r["pep"]) for r in normalized_positives), default=13)
    return {
        "max_observed_peptide_len": max_obs_pep,
        "recommended_pep_max_len": 30
        if (max_obs_pep > 13 or any("II" in d for d in domain_counts))
        else 13,
        "status": "ok",
        "workspace_dir": str(output_dir),
        "level": str(level),
        "resolved_positive_count": len(normalized_positives),
        "domain_counts": dict(sorted(domain_counts.items())),
        "train_positive_rows": len(train_pos),
        "val_rows": len(val_rows),
        "test_rows": len(test_rows),
        "candidate_tcr_pool_size": len(unique_tcrs),
        "val_balanced_pairing": val_balance,
        "test_balanced_pairing": test_balance,
        "unresolved_allele_counts": dict(unresolved_alleles.most_common(15)),
        "skipped_missing_variable_domain_count": skipped_missing_variable_domains,
    }
