"""Public immune-receptor database ingestion (IEDB, VDJdb, and McPAS-TCR) for CuratorAgent.

Provides a deterministic, natural-language-callable tool (`query_public_databases`)
covering IEDB, VDJdb, and McPAS-TCR across all four MHC domains (human HLA class I,
human HLA class II, non-human MHC class I, and non-human MHC class II).
"""

from __future__ import annotations

import csv
import gzip
import io
import json
import re
import zipfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from core_engine.adapters.mhc_taxonomy import (
    MHC_CLASS_I,
    MHC_CLASS_II,
    SPECIES_HUMAN,
    classify_mhc_allele,
)

SUPPORTED_PUBLIC_DATABASES: tuple[str, ...] = ("IEDB", "VDJdb", "McPAS-TCR")

_DB_ALIASES: dict[str, str] = {
    "iedb": "IEDB",
    "vdjdb": "VDJdb",
    "vdjdb-db": "VDJdb",
    "mcpas": "McPAS-TCR",
    "mcpas-tcr": "McPAS-TCR",
    "mcpas_tcr": "McPAS-TCR",
}

_AA_SEQ_RE = re.compile(r"^[ACDEFGHIKLMNPQRSTVWY]{4,200}$")
_NA_TOKENS = frozenset({"", "NA", "N/A", "NONE", "NULL", "NAN", "-", "UNKNOWN", "UNSPECIFIED"})

VDJDB_RELEASES_API = "https://api.github.com/repos/antigenomics/vdjdb-db/releases"
MCPAS_DUMP_URL = "https://friedmanlab.weizmann.ac.il/McPAS-TCR.csv"
IEDB_TCR_API = "https://query-api.iedb.org/api/v1/tcr_export"


def _clean_str(value: Any) -> str:
    text = str(value or "").strip()
    return "" if text.upper() in _NA_TOKENS else text


def _clean_aa(value: Any) -> str:
    """Trim outer whitespace and uppercase intact amino-acid strings without inferring C/F/W."""
    raw = _clean_str(value)
    if not raw:
        return ""
    base = raw.split(" +")[0].strip().upper()
    return base if _AA_SEQ_RE.fullmatch(base) else ""


def classify_four_mhc_domain(mhc_text: str, species_hint: str = "", class_hint: str = "") -> str:
    """Map an MHC designation into one of the four MHC domains or 'unclassified'."""
    label = classify_mhc_allele(mhc_text)
    mhc_class = label.mhc_class
    species = label.species

    if mhc_class not in (MHC_CLASS_I, MHC_CLASS_II) and class_hint:
        ch = class_hint.strip().upper()
        if ch in {"I", "1", "MHCI", "MHC-I", "CLASS I", "HLA-I"}:
            mhc_class = MHC_CLASS_I
        elif ch in {"II", "2", "MHCII", "MHC-II", "CLASS II", "HLA-II"}:
            mhc_class = MHC_CLASS_II

    if species in ("unknown", "") and species_hint:
        sh = species_hint.strip().casefold()
        if sh in {"homosapiens", "homo sapiens", "human"}:
            species = SPECIES_HUMAN
        elif any(
            tok in sh
            for tok in (
                "mus musculus",
                "musmusculus",
                "mouse",
                "murine",
                "macaca",
                "macaque",
                "rhesus",
                "rat",
                "rattus",
                "swine",
                "sus scrofa",
            )
        ):
            species = "nonhuman"

    if mhc_class == MHC_CLASS_I:
        if species == SPECIES_HUMAN:
            return "human_hla_i"
        if species not in ("unknown", ""):
            return "nonhuman_mhc_i"
    elif mhc_class == MHC_CLASS_II:
        if species == SPECIES_HUMAN:
            return "human_hla_ii"
        if species not in ("unknown", ""):
            return "nonhuman_mhc_ii"
    return "unclassified"


def resolve_requested_databases(raw: Any) -> list[str]:
    if raw is None:
        return list(SUPPORTED_PUBLIC_DATABASES)
    if isinstance(raw, str):
        items = [x.strip() for x in raw.split(",") if x.strip()]
    elif isinstance(raw, Sequence):
        items = [str(x).strip() for x in raw if str(x or "").strip()]
    else:
        raise ValueError("databases must be a list of database names")
    if not items or [x.casefold() for x in items] == ["all"]:
        return list(SUPPORTED_PUBLIC_DATABASES)
    out: list[str] = []
    for item in items:
        if item.casefold() == "all":
            for db in SUPPORTED_PUBLIC_DATABASES:
                if db not in out:
                    out.append(db)
            continue
        mapped = _DB_ALIASES.get(item.casefold())
        if not mapped:
            raise ValueError(
                f"unsupported public database {item!r}; choose from {', '.join(SUPPORTED_PUBLIC_DATABASES)}"
            )
        if mapped not in out:
            out.append(mapped)
    return out


def _http_get_bytes(
    url: str, *, timeout: float = 45.0, accept: str = "*/*", direct_first: bool = True
) -> bytes:
    del direct_first
    headers = {
        "User-Agent": "Agentic-TPH-Curator/1.0",
        "Accept": accept,
    }
    req = Request(url, headers=headers)
    with urlopen(req, timeout=timeout) as resp:
        return resp.read()


def _matches_filters(
    record: Mapping[str, Any],
    *,
    mhc_filter: str = "",
    peptide_filter: str = "",
    mhc_domain_filter: str = "all",
) -> bool:
    fields = record.get("fields") or {}
    if mhc_domain_filter and mhc_domain_filter != "all":
        if record.get("mhc_domain") != mhc_domain_filter:
            return False
    if mhc_filter:
        mhc_val = str(fields.get("mhc") or "").upper()
        if mhc_filter.upper() not in mhc_val:
            return False
    if peptide_filter:
        pep_val = str(fields.get("peptide") or "").upper()
        if peptide_filter.upper() not in pep_val:
            return False
    return True


def _parse_vdjdb_tsv_stream(
    text_stream: io.TextIOBase,
    *,
    release_tag: str,
    file_label: str,
    mhc_filter: str = "",
    peptide_filter: str = "",
    mhc_domain_filter: str = "all",
    min_vdjdb_score: int = 0,
    limit: int = 500,
) -> list[dict[str, Any]]:
    reader = csv.DictReader(text_stream, delimiter="\t")
    headers = set(reader.fieldnames or ())
    is_full = "cdr3.alpha" in headers or "cdr3.beta" in headers

    records: list[dict[str, Any]] = []
    complex_groups: dict[str, dict[str, Any]] = {}

    for row_idx, row in enumerate(reader, start=2):
        if is_full:
            pep = _clean_aa(row.get("antigen.epitope"))
            cdr3_a = _clean_aa(row.get("cdr3.alpha"))
            cdr3_b = _clean_aa(row.get("cdr3.beta"))
            if not pep or (not cdr3_a and not cdr3_b):
                continue
            score_raw = _clean_str(row.get("vdjdb.score"))
            score = int(score_raw) if score_raw.isdigit() else 0
            if score < min_vdjdb_score:
                continue
            mhc_a = _clean_str(row.get("mhc.a"))
            mhc_b = _clean_str(row.get("mhc.b"))
            mhc_class = _clean_str(row.get("mhc.class"))
            species = _clean_str(row.get("species"))
            mhc_str = (
                f"{mhc_a}/{mhc_b}"
                if (
                    mhc_a
                    and mhc_b
                    and mhc_class.upper() in {"MHCII", "II"}
                    and not mhc_b.upper().startswith("B2M")
                )
                else (mhc_a or mhc_b)
            )
            domain = classify_four_mhc_domain(mhc_str, species_hint=species, class_hint=mhc_class)
            ref_id = _clean_str(row.get("reference.id"))
            pmid = ref_id.split(":", 1)[-1] if ref_id.upper().startswith("PMID:") else ""
            rec = {
                "channel": "public_database",
                "database": "VDJdb",
                "release_version": release_tag,
                "source_record_id": f"VDJdb:{release_tag}:row-{row_idx}",
                "mhc_domain": domain,
                "fields": {
                    "peptide": pep,
                    "mhc": mhc_str or None,
                    "cdr3_alpha": cdr3_a or None,
                    "cdr3_beta": cdr3_b or None,
                    "v_alpha": _clean_str(row.get("v.alpha")) or None,
                    "j_alpha": _clean_str(row.get("j.alpha")) or None,
                    "v_beta": _clean_str(row.get("v.beta")) or None,
                    "j_beta": _clean_str(row.get("j.beta")) or None,
                    "antigen_name": _clean_str(row.get("antigen.gene")) or None,
                    "antigen_species": _clean_str(row.get("antigen.species")) or None,
                    "host_species": species or None,
                    "assay_type": _clean_str(row.get("method.identification"))
                    or "VDJdb curated assay",
                    "label": 1,
                },
                "source_locator": {
                    "database": "VDJdb",
                    "release": release_tag,
                    "file": file_label,
                    "physical_row": row_idx,
                    "reference_id": ref_id or None,
                    "pmid": pmid or None,
                    "vdjdb_score": score,
                },
            }
            if _matches_filters(
                rec,
                mhc_filter=mhc_filter,
                peptide_filter=peptide_filter,
                mhc_domain_filter=mhc_domain_filter,
            ):
                records.append(rec)
                if limit > 0 and len(records) >= limit:
                    break
        else:
            pep = _clean_aa(row.get("antigen.epitope"))
            cdr3 = _clean_aa(row.get("cdr3"))
            gene = _clean_str(row.get("gene")).upper()
            if not pep or not cdr3 or gene not in {"TRA", "TRB"}:
                continue
            score_raw = _clean_str(row.get("vdjdb.score"))
            score = int(score_raw) if score_raw.isdigit() else 0
            if score < min_vdjdb_score:
                continue
            cid = _clean_str(row.get("complex.id"))
            mhc_a = _clean_str(row.get("mhc.a"))
            mhc_b = _clean_str(row.get("mhc.b"))
            mhc_class = _clean_str(row.get("mhc.class"))
            species = _clean_str(row.get("species"))
            mhc_str = (
                f"{mhc_a}/{mhc_b}"
                if (
                    mhc_a
                    and mhc_b
                    and mhc_class.upper() in {"MHCII", "II"}
                    and not mhc_b.upper().startswith("B2M")
                )
                else (mhc_a or mhc_b)
            )
            ref_id = _clean_str(row.get("reference.id"))
            key = (
                f"cid:{cid}:{pep}:{mhc_str}:{ref_id}" if (cid and cid != "0") else f"row:{row_idx}"
            )
            grp = complex_groups.get(key)
            if grp is None:
                domain = classify_four_mhc_domain(
                    mhc_str, species_hint=species, class_hint=mhc_class
                )
                pmid = ref_id.split(":", 1)[-1] if ref_id.upper().startswith("PMID:") else ""
                grp = {
                    "channel": "public_database",
                    "database": "VDJdb",
                    "release_version": release_tag,
                    "source_record_id": f"VDJdb:{release_tag}:{key}",
                    "mhc_domain": domain,
                    "fields": {
                        "peptide": pep,
                        "mhc": mhc_str or None,
                        "cdr3_alpha": None,
                        "cdr3_beta": None,
                        "v_alpha": None,
                        "j_alpha": None,
                        "v_beta": None,
                        "j_beta": None,
                        "antigen_name": _clean_str(row.get("antigen.gene")) or None,
                        "antigen_species": _clean_str(row.get("antigen.species")) or None,
                        "host_species": species or None,
                        "assay_type": "VDJdb curated assay",
                        "label": 1,
                    },
                    "source_locator": {
                        "database": "VDJdb",
                        "release": release_tag,
                        "file": file_label,
                        "physical_rows": [row_idx],
                        "reference_id": ref_id or None,
                        "pmid": pmid or None,
                        "vdjdb_score": score,
                    },
                }
                complex_groups[key] = grp
            else:
                grp["source_locator"]["physical_rows"].append(row_idx)
            if gene == "TRA":
                grp["fields"]["cdr3_alpha"] = cdr3
                grp["fields"]["v_alpha"] = _clean_str(row.get("v.segm")) or None
                grp["fields"]["j_alpha"] = _clean_str(row.get("j.segm")) or None
            else:
                grp["fields"]["cdr3_beta"] = cdr3
                grp["fields"]["v_beta"] = _clean_str(row.get("v.segm")) or None
                grp["fields"]["j_beta"] = _clean_str(row.get("j.segm")) or None

    if not is_full:
        for grp in complex_groups.values():
            if _matches_filters(
                grp,
                mhc_filter=mhc_filter,
                peptide_filter=peptide_filter,
                mhc_domain_filter=mhc_domain_filter,
            ):
                records.append(grp)
                if limit > 0 and len(records) >= limit:
                    break
    return records


def _parse_mcpas_csv_stream(
    text_stream: io.TextIOBase,
    *,
    release_label: str,
    file_label: str,
    mhc_filter: str = "",
    peptide_filter: str = "",
    mhc_domain_filter: str = "all",
    limit: int = 500,
) -> list[dict[str, Any]]:
    reader = csv.DictReader(text_stream)
    records: list[dict[str, Any]] = []
    for row_idx, row in enumerate(reader, start=2):
        pep = _clean_aa(
            row.get("Epitope.peptide") or row.get("epitope.peptide") or row.get("peptide")
        )
        cdr3_a = _clean_aa(row.get("CDR3.alpha.aa") or row.get("cdr3.alpha.aa"))
        cdr3_b = _clean_aa(row.get("CDR3.beta.aa") or row.get("cdr3.beta.aa"))
        if not pep or (not cdr3_a and not cdr3_b):
            continue
        mhc_str = _clean_str(row.get("MHC") or row.get("mhc"))
        species = _clean_str(row.get("Species") or row.get("species"))
        domain = classify_four_mhc_domain(mhc_str, species_hint=species)
        pmid = _clean_str(row.get("PubMed.ID") or row.get("pubmed.id"))
        assay = (
            _clean_str(row.get("Antigen.identification.method") or row.get("NGS"))
            or "McPAS-TCR curated assay"
        )
        rec = {
            "channel": "public_database",
            "database": "McPAS-TCR",
            "release_version": release_label,
            "source_record_id": f"McPAS-TCR:{release_label}:row-{row_idx}",
            "mhc_domain": domain,
            "fields": {
                "peptide": pep,
                "mhc": mhc_str or None,
                "cdr3_alpha": cdr3_a or None,
                "cdr3_beta": cdr3_b or None,
                "v_alpha": _clean_str(row.get("TRAV")) or None,
                "j_alpha": _clean_str(row.get("TRAJ")) or None,
                "v_beta": _clean_str(row.get("TRBV")) or None,
                "j_beta": _clean_str(row.get("TRBJ")) or None,
                "antigen_name": _clean_str(row.get("Antigen.protein")) or None,
                "disease": _clean_str(row.get("Pathology")) or None,
                "host_species": species or None,
                "assay_type": assay,
                "label": 1,
            },
            "source_locator": {
                "database": "McPAS-TCR",
                "release": release_label,
                "file": file_label,
                "physical_row": row_idx,
                "pmid": pmid or None,
            },
        }
        if _matches_filters(
            rec,
            mhc_filter=mhc_filter,
            peptide_filter=peptide_filter,
            mhc_domain_filter=mhc_domain_filter,
        ):
            records.append(rec)
            if limit > 0 and len(records) >= limit:
                break
    return records


def _parse_iedb_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    release_label: str,
    file_label: str,
    mhc_filter: str = "",
    peptide_filter: str = "",
    mhc_domain_filter: str = "all",
    limit: int = 500,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for idx, row in enumerate(rows, start=1):
        pep = _clean_aa(
            row.get("linear_sequence")
            or row.get("epitope__name")
            or row.get("epitope_name")
            or row.get("Description")
            or row.get("Epitope - Name")
            or row.get("antigen.epitope")
        )
        cdr3_a = _clean_aa(
            row.get("chain_1_cdr3_curated")
            or row.get("chain_1_cdr3_calculated")
            or row.get("chain_1__cdr3_curated")
            or row.get("chain_1__cdr3_calculated")
            or row.get("Chain 1 - CDR3 Curated")
            or row.get("Chain 1 - CDR3 Calculated")
            or row.get("cdr3.alpha")
        )
        cdr3_b = _clean_aa(
            row.get("chain_2_cdr3_curated")
            or row.get("chain_2_cdr3_calculated")
            or row.get("chain_2__cdr3_curated")
            or row.get("chain_2__cdr3_calculated")
            or row.get("Chain 2 - CDR3 Curated")
            or row.get("Chain 2 - CDR3 Calculated")
            or row.get("cdr3.beta")
        )
        if not pep or (not cdr3_a and not cdr3_b):
            continue
        mhc_raw = (
            row.get("mhc_allele_names")
            or row.get("MHC Allele Names")
            or row.get("Assay - MHC Allele Names")
            or row.get("mhc_allele_names")
            or row.get("mhc_restriction__name")
            or row.get("mhc.allele")
            or ""
        )
        if isinstance(mhc_raw, list):
            mhc_str = _clean_str(mhc_raw[0] if mhc_raw else "")
        else:
            mhc_str = _clean_str(mhc_raw)
        mhc_class = _clean_str(row.get("mhc_classes") or row.get("MHC Classes") or "")
        host_raw = row.get("host_organism_names") or row.get("Host - Name") or ""
        species = _clean_str(host_raw[0] if isinstance(host_raw, list) and host_raw else host_raw)
        domain = classify_four_mhc_domain(mhc_str, species_hint=species, class_hint=mhc_class)
        rec_id = _clean_str(
            row.get("receptor_group_id")
            or row.get("receptor_id")
            or row.get("Receptor - Receptor Group ID")
            or f"row-{idx}"
        )
        pmids = row.get("pubmed_ids") or row.get("Reference - PMID") or ""
        pmid = _clean_str(pmids[0] if isinstance(pmids, list) and pmids else pmids)
        rec = {
            "channel": "public_database",
            "database": "IEDB",
            "release_version": release_label,
            "source_record_id": f"IEDB:{rec_id}",
            "mhc_domain": domain,
            "fields": {
                "peptide": pep,
                "mhc": mhc_str or None,
                "cdr3_alpha": cdr3_a or None,
                "cdr3_beta": cdr3_b or None,
                "v_alpha": _clean_str(
                    row.get("chain_1_v_gene") or row.get("Chain 1 - Curated V Gene")
                )
                or None,
                "j_alpha": _clean_str(
                    row.get("chain_1_j_gene") or row.get("Chain 1 - Curated J Gene")
                )
                or None,
                "v_beta": _clean_str(
                    row.get("chain_2_v_gene") or row.get("Chain 2 - Curated V Gene")
                )
                or None,
                "j_beta": _clean_str(
                    row.get("chain_2_j_gene") or row.get("Chain 2 - Curated J Gene")
                )
                or None,
                "full_alpha": _clean_aa(
                    row.get("chain_1_protein_sequence") or row.get("Chain 1 - Protein Sequence")
                )
                or None,
                "full_beta": _clean_aa(
                    row.get("chain_2_protein_sequence") or row.get("Chain 2 - Protein Sequence")
                )
                or None,
                "host_species": species or None,
                "assay_type": _clean_str(row.get("assay_names") or row.get("Assay - Method"))
                or "IEDB curated T-cell assay",
                "label": 1,
            },
            "source_locator": {
                "database": "IEDB",
                "release": release_label,
                "file": file_label,
                "physical_row": idx,
                "receptor_id": rec_id,
                "pmid": pmid or None,
            },
        }
        if _matches_filters(
            rec,
            mhc_filter=mhc_filter,
            peptide_filter=peptide_filter,
            mhc_domain_filter=mhc_domain_filter,
        ):
            records.append(rec)
            if limit > 0 and len(records) >= limit:
                break
    return records


class PublicDatabaseChannel:
    """Deterministic public-database synchronization and query channel for CuratorAgent."""

    def __init__(self, *, run_root: Path) -> None:
        self.run_root = Path(run_root)
        self.channel_root = self.run_root / "public_databases"

    def query(self, args: Mapping[str, Any]) -> dict[str, Any]:
        databases = resolve_requested_databases(args.get("databases"))
        mhc_filter = _clean_str(args.get("mhc_filter"))
        peptide_filter = _clean_str(args.get("peptide_filter"))
        mhc_domain_filter = _clean_str(args.get("mhc_domain_filter")) or "all"
        if mhc_domain_filter not in {
            "all",
            "human_hla_i",
            "human_hla_ii",
            "nonhuman_mhc_i",
            "nonhuman_mhc_ii",
        }:
            raise ValueError(
                "mhc_domain_filter must be one of: all, human_hla_i, human_hla_ii, nonhuman_mhc_i, nonhuman_mhc_ii"
            )
        min_vdjdb_score = max(0, int(args.get("min_vdjdb_score", 0)))
        limit_per_db = int(args.get("limit_per_db", 200))
        local_dir_raw = _clean_str(args.get("local_snapshot_dir"))
        local_dir = Path(local_dir_raw).expanduser().resolve() if local_dir_raw else None
        if local_dir is not None and not local_dir.is_dir():
            raise ValueError(f"local_snapshot_dir does not exist: {local_dir}")

        self.channel_root.mkdir(parents=True, exist_ok=True)
        all_records: list[dict[str, Any]] = []
        db_summaries: dict[str, dict[str, Any]] = {}

        for db_name in databases:
            try:
                if db_name == "VDJdb":
                    recs, meta = self._fetch_vdjdb(
                        local_dir=local_dir,
                        mhc_filter=mhc_filter,
                        peptide_filter=peptide_filter,
                        mhc_domain_filter=mhc_domain_filter,
                        min_vdjdb_score=min_vdjdb_score,
                        limit=limit_per_db,
                    )
                elif db_name == "McPAS-TCR":
                    recs, meta = self._fetch_mcpas(
                        local_dir=local_dir,
                        mhc_filter=mhc_filter,
                        peptide_filter=peptide_filter,
                        mhc_domain_filter=mhc_domain_filter,
                        limit=limit_per_db,
                    )
                elif db_name == "IEDB":
                    recs, meta = self._fetch_iedb(
                        local_dir=local_dir,
                        mhc_filter=mhc_filter,
                        peptide_filter=peptide_filter,
                        mhc_domain_filter=mhc_domain_filter,
                        limit=limit_per_db,
                    )
                else:
                    continue
                all_records.extend(recs)
                domain_counts: dict[str, int] = {}
                for r in recs:
                    d = str(r.get("mhc_domain") or "unclassified")
                    domain_counts[d] = domain_counts.get(d, 0) + 1
                db_summaries[db_name] = {
                    "ok": True,
                    "record_count": len(recs),
                    "domain_counts": domain_counts,
                    **meta,
                }
            except Exception as exc:
                db_summaries[db_name] = {
                    "ok": False,
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                    "record_count": 0,
                }

        records_path = self.channel_root / "public_db_records.jsonl"
        with records_path.open("w", encoding="utf-8") as handle:
            for row in all_records:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")

        summary_path = self.channel_root / "public_db_summary.json"
        summary_payload = {
            "ok": any(item.get("ok") for item in db_summaries.values()),
            "databases_requested": databases,
            "filters": {
                "mhc_filter": mhc_filter or None,
                "peptide_filter": peptide_filter or None,
                "mhc_domain_filter": mhc_domain_filter,
                "min_vdjdb_score": min_vdjdb_score,
                "limit_per_db": limit_per_db,
            },
            "total_records": len(all_records),
            "database_summaries": db_summaries,
            "records_path": str(records_path),
            "sample_records": all_records[:5],
        }
        summary_path.write_text(
            json.dumps(summary_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        return summary_payload

    def _fetch_vdjdb(
        self,
        *,
        local_dir: Path | None,
        mhc_filter: str,
        peptide_filter: str,
        mhc_domain_filter: str,
        min_vdjdb_score: int,
        limit: int,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        if local_dir is not None:
            for candidate in sorted(local_dir.iterdir()):
                low = candidate.name.lower()
                if "vdjdb" in low and low.endswith(".zip"):
                    with zipfile.ZipFile(candidate) as zf:
                        member = next(
                            (n for n in zf.namelist() if n.endswith("vdjdb_full.txt")),
                            next((n for n in zf.namelist() if n.endswith("vdjdb.txt")), ""),
                        )
                        if not member:
                            raise ValueError(f"no vdjdb_full.txt or vdjdb.txt inside {candidate}")
                        text_io = io.TextIOWrapper(
                            io.BytesIO(zf.read(member)), encoding="utf-8", errors="replace"
                        )
                        recs = _parse_vdjdb_tsv_stream(
                            text_io,
                            release_tag=candidate.stem,
                            file_label=f"{candidate.name}:{member}",
                            mhc_filter=mhc_filter,
                            peptide_filter=peptide_filter,
                            mhc_domain_filter=mhc_domain_filter,
                            min_vdjdb_score=min_vdjdb_score,
                            limit=limit,
                        )
                        return recs, {"source_mode": "local_snapshot", "artifact": str(candidate)}
                if "vdjdb" in low and low.endswith((".txt", ".tsv")):
                    with candidate.open("r", encoding="utf-8", errors="replace") as handle:
                        recs = _parse_vdjdb_tsv_stream(
                            handle,
                            release_tag="local",
                            file_label=candidate.name,
                            mhc_filter=mhc_filter,
                            peptide_filter=peptide_filter,
                            mhc_domain_filter=mhc_domain_filter,
                            min_vdjdb_score=min_vdjdb_score,
                            limit=limit,
                        )
                        return recs, {"source_mode": "local_snapshot", "artifact": str(candidate)}
            raise FileNotFoundError(f"no VDJdb snapshot file found in {local_dir}")

        releases_raw = _http_get_bytes(
            VDJDB_RELEASES_API, accept="application/vnd.github+json", direct_first=False
        )
        releases = json.loads(releases_raw.decode("utf-8"))
        if not isinstance(releases, list) or not releases:
            raise RuntimeError("VDJdb GitHub releases returned empty payload")
        latest = releases[0]
        tag = str(latest.get("tag_name") or "latest")
        assets = latest.get("assets") or []
        zip_asset = next(
            (
                a
                for a in assets
                if isinstance(a, Mapping) and str(a.get("name") or "").endswith(".zip")
            ),
            None,
        )
        if zip_asset is None or not zip_asset.get("browser_download_url"):
            raise RuntimeError(f"VDJdb release {tag} has no zip asset")
        dl_url = str(zip_asset["browser_download_url"])
        zip_bytes = _http_get_bytes(dl_url, timeout=90.0, direct_first=False)
        cache_zip = self.channel_root / f"vdjdb_{tag}.zip"
        cache_zip.write_bytes(zip_bytes)
        with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
            member = next(
                (n for n in zf.namelist() if n.endswith("vdjdb_full.txt")),
                next((n for n in zf.namelist() if n.endswith("vdjdb.txt")), ""),
            )
            if not member:
                raise RuntimeError(f"VDJdb archive {tag} missing vdjdb_full.txt / vdjdb.txt")
            text_io = io.TextIOWrapper(
                io.BytesIO(zf.read(member)), encoding="utf-8", errors="replace"
            )
            recs = _parse_vdjdb_tsv_stream(
                text_io,
                release_tag=tag,
                file_label=f"vdjdb_{tag}.zip:{member}",
                mhc_filter=mhc_filter,
                peptide_filter=peptide_filter,
                mhc_domain_filter=mhc_domain_filter,
                min_vdjdb_score=min_vdjdb_score,
                limit=limit,
            )
        return recs, {"source_mode": "live_release", "release_tag": tag, "endpoint": dl_url}

    def _fetch_mcpas(
        self,
        *,
        local_dir: Path | None,
        mhc_filter: str,
        peptide_filter: str,
        mhc_domain_filter: str,
        limit: int,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        if local_dir is not None:
            for candidate in sorted(local_dir.iterdir()):
                low = candidate.name.lower()
                if "mcpas" in low and low.endswith(".csv"):
                    with candidate.open("r", encoding="utf-8", errors="replace") as handle:
                        recs = _parse_mcpas_csv_stream(
                            handle,
                            release_label="local",
                            file_label=candidate.name,
                            mhc_filter=mhc_filter,
                            peptide_filter=peptide_filter,
                            mhc_domain_filter=mhc_domain_filter,
                            limit=limit,
                        )
                    return recs, {"source_mode": "local_snapshot", "artifact": str(candidate)}
            raise FileNotFoundError(f"no McPAS-TCR CSV found in {local_dir}")

        csv_bytes = _http_get_bytes(MCPAS_DUMP_URL, timeout=90.0, direct_first=True)
        cache_csv = self.channel_root / "McPAS-TCR.csv"
        cache_csv.write_bytes(csv_bytes)
        text_io = io.TextIOWrapper(io.BytesIO(csv_bytes), encoding="utf-8", errors="replace")
        recs = _parse_mcpas_csv_stream(
            text_io,
            release_label="live-dump",
            file_label="McPAS-TCR.csv",
            mhc_filter=mhc_filter,
            peptide_filter=peptide_filter,
            mhc_domain_filter=mhc_domain_filter,
            limit=limit,
        )
        return recs, {"source_mode": "live_dump", "endpoint": MCPAS_DUMP_URL}

    def _fetch_iedb(
        self,
        *,
        local_dir: Path | None,
        mhc_filter: str,
        peptide_filter: str,
        mhc_domain_filter: str,
        limit: int,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        if local_dir is not None:
            for candidate in sorted(local_dir.iterdir()):
                low = candidate.name.lower()
                if "iedb" in low and low.endswith((".json", ".csv", ".csv.gz")):
                    if low.endswith(".json"):
                        rows = json.loads(candidate.read_text(encoding="utf-8"))
                    elif low.endswith(".gz"):
                        with gzip.open(candidate, "rt", encoding="utf-8", errors="replace") as gz:
                            rows = list(csv.DictReader(gz))
                    else:
                        with candidate.open("r", encoding="utf-8", errors="replace") as handle:
                            rows = list(csv.DictReader(handle))
                    recs = _parse_iedb_rows(
                        rows,
                        release_label="local",
                        file_label=candidate.name,
                        mhc_filter=mhc_filter,
                        peptide_filter=peptide_filter,
                        mhc_domain_filter=mhc_domain_filter,
                        limit=limit,
                    )
                    return recs, {"source_mode": "local_snapshot", "artifact": str(candidate)}
            raise FileNotFoundError(f"no IEDB snapshot file found in {local_dir}")

        fetch_limit = min(max(limit * 3, 100), 2000) if limit > 0 else 1000
        params: dict[str, str] = {
            "limit": str(fetch_limit),
            "offset": "0",
        }
        if peptide_filter:
            params["epitope__name"] = f"ilike.*{peptide_filter.upper()}*"
        url = IEDB_TCR_API + "?" + urlencode(params)
        payload_bytes = _http_get_bytes(
            url, timeout=60.0, accept="application/json", direct_first=False
        )
        rows = json.loads(payload_bytes.decode("utf-8"))
        if not isinstance(rows, list):
            raise RuntimeError("IEDB query-api returned unexpected JSON structure")
        recs = _parse_iedb_rows(
            rows,
            release_label="query-api-v1",
            file_label=url,
            mhc_filter=mhc_filter,
            peptide_filter=peptide_filter,
            mhc_domain_filter=mhc_domain_filter,
            limit=limit,
        )
        return recs, {"source_mode": "live_api", "endpoint": url}
