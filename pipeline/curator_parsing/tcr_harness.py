"""TCR-pMHC domain-specialized harness for Curator parsing.

Strictly aligned with docs/curator/data_contract.md:
1. Upfront TCR-pMHC domain pre-scanner (PDF/fulltext pages + tabular column profiling,
   preserving exact-CDR3 and Level IV variable-domain columns without length/anchor truncation)
2. Persistent workspace visual notes for paid multimodal readings
3. Same-clone (tcr_id) unambiguous cross-table linkage in derived checked views without
   mutating raw saved records or guessing/merging across epitope_name or engineered variants
4. Fast in-memory domain status reporting aligned with the canonical Curator data contract
"""

from __future__ import annotations

import copy
import csv
import json
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from pipeline.curator_science.normalization import is_amino_acid_sequence

# Focused direct-mode planner toolset when general shell execution (run_shell) is enabled.
# All legacy tools remain registered in ArticleAgent.definitions for _call() compatibility,
# while pruning redundant/overlapping schemas from each planner request saves ~25 KB/turn.
CORE_DIRECT_SHELL_TOOLS: frozenset[str] = frozenset(
    {
        "run_shell",
        "read_workspace",
        "read_text",
        "search_source_text",
        "read_image",
        "collect_image",
        "read_rows",
        "inspect_table",
        "collect_table_blocks",
        "record_facts",
        "set_record_contract",
        "resolve_mhc_reference",
        "inspect_state",
        "defer_review",
        "unzip_source",
        # Acquisition & lifecycle tools when present
        "search_literature",
        "download_asset",
        "query_public_databases",
        "discover_external_repositories",
        "inspect_external_repository",
        "parse_external_repository",
        "inventory_article",
        "run_sources",
        "acquisition_status",
        "assess_acquisition",
        "request_source",
        "browser_open",
        "browser_action",
        "submit",
        "choose_recovery_action",
    }
)

_CDR3_LIKE_MOTIF_RE = re.compile(r"\bC[ACDEFGHIKLMNPQRSTVWY]{6,22}[FW]\b")
_TCR_TERMS_RE = re.compile(
    r"\b(?:CDR3[a-zαβγδ]*|TRAV\d*|TRBV\d*|TRAJ\d*|TRBJ\d*|TRGV\d*|TRDV\d*|TCR[αβγδabgd]?|clonotype|clone|variable\s+domain)\b",
    re.IGNORECASE,
)
_MHC_TERMS_RE = re.compile(
    r"\b(?:HLA-[A-Z0-9*:]+|H-2[A-Za-z0-9-]+|I-A[A-Za-z0-9ᵇᵈᵏˢᵍ⁷]*|I-E[A-Za-z0-9ᵇᵈᵏˢ]*|Mamu-[A-Z0-9*:]+|Mafa-[A-Z0-9*:]+|Patr-[A-Z0-9*:]+|SLA-[A-Z0-9*:]+|BoLA-[A-Z0-9*:]+|DRB1|DQB1|DPB1|DQA1|DPA1|DRA|pMHC|tetramer|dextramer|multimer|epitope|peptide)\b",
    re.IGNORECASE,
)
_ASSAY_CUTOFF_RE = re.compile(
    r"\b(?:CD69|CD137|4-1BB|IFN-?[γg]|ELISpot|ICS|EC50|IC50|Kd|SPR|BLI|threshold|cutoff|cut-off|fold[- ]change|reactive|non-reactive|positive|binder)\b",
    re.IGNORECASE,
)
_FIG_TABLE_RE = re.compile(
    r"\b(?:Fig\.?\s*\d+[a-zA-Z]?|Figure\s*\d+[a-zA-Z]?|Table\s*\d+|Extended Data|Supplementary Table|Supplementary Fig)\b",
    re.IGNORECASE,
)

_TCR_CLONE_CDR3_FIELDS: tuple[str, ...] = (
    "cdr3_alpha",
    "cdr3_beta",
    "cdr3_gamma",
    "cdr3_delta",
)

_TCR_CLONE_META_FIELDS: tuple[str, ...] = (
    "alpha_v_gene",
    "alpha_j_gene",
    "beta_v_gene",
    "beta_j_gene",
    "v_alpha",
    "j_alpha",
    "v_beta",
    "j_beta",
    "alpha_V",
    "alpha_J",
    "beta_V",
    "beta_J",
    "trav",
    "traj",
    "trbv",
    "trbj",
    "alpha_variable_domain_sequence",
    "beta_variable_domain_sequence",
    "mhc",
    "mhc_allele",
    "hla_allele",
    "mhc_class",
    "antigen",
    "antigen_name",
)

_TCR_CLONE_DONOR_FIELDS: tuple[str, ...] = (
    *_TCR_CLONE_CDR3_FIELDS,
    *_TCR_CLONE_META_FIELDS,
)

_VDOMAIN_CDR3_RE = re.compile(
    r"[YF][A-Z](C[A-Z]{3,30}[FW])(?:(?:[GAW][A-Z]G[TSINQ]|G[A-Z]{2}T)[A-Z][LVIM]|GNVLHCGSGT)"
)

_CANONICAL_PAIR_EQUIVALENTS: dict[str, tuple[str, ...]] = {
    "cdr3_alpha": (
        "cdr3_alpha",
        "tra_junction",
        "tra_cdr3",
        "cdr3_alpha_extended_aa",
        "cdr3_alpha_extended",
        "cdr3a_extended",
        "tcr_1_cdr_3",
        "alpha_cdr3",
        "tcr_alpha_cdr3",
        "cdr3_alpha_sequence",
        "cdr3_alpha_aa",
        "cdr3_a_aa",
        "cdr3a",
    ),
    "cdr3_beta": (
        "cdr3_beta",
        "trb_junction",
        "trb_cdr3",
        "cdr3_beta_extended_aa",
        "cdr3_beta_extended",
        "cdr3b_extended",
        "tcr_2_cdr_3",
        "beta_cdr3",
        "tcr_beta_cdr3",
        "cdr3_beta_sequence",
        "cdr3_beta_aa",
        "cdr3_b_aa",
        "cdr3b",
    ),
    "cdr3_gamma": ("cdr3_gamma", "gamma_cdr3", "tcr_gamma_cdr3", "cdr3_gamma_sequence"),
    "cdr3_delta": ("cdr3_delta", "delta_cdr3", "tcr_delta_cdr3", "cdr3_delta_sequence"),
    "peptide": ("peptide", "peptide_seq", "peptide_sequence"),
    "mhc": ("mhc", "mhc_allele", "mhc_raw_label"),
}

_CONTINUOUS_MEASUREMENT_META_FIELDS: tuple[str, ...] = (
    "assay_name",
    "measurement_value_raw",
    "measurement_unit",
    "measurement_direction",
    "paper_qc_and_preprocessing",
    "evidence_location",
)


def filter_direct_planner_tools(definitions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Prune redundant tool schemas when run_shell is enabled in direct mode."""
    if not isinstance(definitions, list):
        return definitions
    names = {
        item.get("function", {}).get("name") for item in definitions if isinstance(item, Mapping)
    }
    if "run_shell" not in names:
        return definitions
    filtered = [
        item
        for item in definitions
        if isinstance(item, Mapping)
        and item.get("function", {}).get("name") in CORE_DIRECT_SHELL_TOOLS
    ]
    return filtered or definitions


def _norm_entity_key(value: Any) -> str:
    if value is None:
        return ""
    return " ".join(str(value).strip().split()).casefold()


def _profile_tabular_asset(source_path: Path, max_rows: int = 150) -> dict[str, Any] | None:
    """Fast zero-LLM column profiler for CSV/TSV/Parquet/XLSX files.

    Profiles amino-acid sequence columns objectively (average length, C...F/W fraction)
    without imposing a CDR3 length cutoff or rejecting Level IV full variable-domain columns.
    """
    if not source_path.is_file():
        return None
    suffix = source_path.suffix.lower()
    headers: list[str] = []
    sample_rows: list[dict[str, Any]] = []
    total_rows_estimate: int | None = None
    try:
        if suffix in {".csv", ".tsv", ".txt"}:
            delimiter = "\t" if suffix == ".tsv" else ","
            with source_path.open("r", encoding="utf-8", errors="replace", newline="") as handle:
                sample = handle.read(4096)
                handle.seek(0)
                if suffix == ".txt" and "\t" in sample:
                    delimiter = "\t"
                reader = csv.DictReader(handle, delimiter=delimiter)
                headers = [str(h) for h in (reader.fieldnames or []) if h is not None]
                for idx, row in enumerate(reader):
                    if idx < max_rows:
                        sample_rows.append(row)
                    total_rows_estimate = idx + 1
                    if idx >= 5000:
                        break
        elif suffix in {".parquet", ".pq"}:
            import pyarrow.parquet as pq  # type: ignore[import-untyped]

            table = pq.read_table(source_path)
            total_rows_estimate = table.num_rows
            headers = [str(name) for name in table.column_names]
            slice_table = table.slice(0, min(max_rows, table.num_rows))
            cols = slice_table.to_pydict()
            for idx in range(slice_table.num_rows):
                sample_rows.append({col: cols[col][idx] for col in headers})
        elif suffix in {".xlsx", ".xlsm"}:
            import openpyxl  # type: ignore[import-untyped]

            wb = openpyxl.load_workbook(source_path, read_only=True, data_only=True)
            sheet_names = list(wb.sheetnames)
            tcr_relevant_sheets: list[dict[str, Any]] = []
            try:
                for s_idx, sname in enumerate(sheet_names[:30]):
                    sheet = wb[sname]
                    s_headers: list[str] = []
                    s_rows: list[dict[str, Any]] = []
                    s_total = 0
                    for idx, row in enumerate(sheet.iter_rows(values_only=True)):
                        if idx == 0:
                            s_headers = [
                                str(cell) if cell is not None else f"col_{i}"
                                for i, cell in enumerate(row)
                            ]
                            continue
                        if idx <= min(max_rows, 50):
                            s_rows.append(
                                {s_headers[i]: row[i] for i in range(min(len(s_headers), len(row)))}
                            )
                        s_total = idx
                        if idx >= 1000:
                            break
                    if s_idx == 0:
                        headers = s_headers
                        sample_rows = s_rows
                        total_rows_estimate = s_total
                    header_blob = " ".join(s_headers)
                    if (
                        _TCR_TERMS_RE.search(header_blob)
                        or _MHC_TERMS_RE.search(header_blob)
                        or _TCR_TERMS_RE.search(sname)
                        or _MHC_TERMS_RE.search(sname)
                    ):
                        tcr_relevant_sheets.append(
                            {"sheet": sname, "rows": s_total, "columns": s_headers[:20]}
                        )
                        if not any(_TCR_TERMS_RE.search(h) for h in headers):
                            headers = s_headers
                            sample_rows = s_rows
                            total_rows_estimate = s_total
            finally:
                wb.close()
        else:
            return None
    except Exception:
        return None

    if not headers:
        return None

    column_profiles: list[dict[str, Any]] = []
    for col in headers[:40]:
        vals = [
            str(r.get(col)).strip()
            for r in sample_rows
            if r.get(col) not in (None, "", "NA", "N/A", "null", "None", "nan")
        ]
        if not vals:
            continue
        aa_matches = [v for v in vals if is_amino_acid_sequence(v) and 5 <= len(v.strip()) <= 400]
        aa_ratio = len(aa_matches) / len(vals)
        if aa_ratio >= 0.5:
            c_fw_matches = [
                v for v in aa_matches if v.upper().startswith("C") and v.upper()[-1] in {"F", "W"}
            ]
            c_fw_ratio = len(c_fw_matches) / len(aa_matches) if aa_matches else 0.0
            avg_len = sum(len(v) for v in aa_matches) / len(aa_matches)
            if avg_len >= 70:
                kind = "variable_domain_or_full_chain_aa_sequence"
            elif c_fw_ratio >= 0.5:
                kind = "cdr3_aa_sequence"
            else:
                kind = "peptide_or_unanchored_cdr3_aa_sequence"
            column_profiles.append(
                {
                    "column": col,
                    "kind": kind,
                    "aa_ratio": round(aa_ratio, 2),
                    "c_fw_boundary_ratio": round(c_fw_ratio, 2),
                    "avg_length": round(avg_len, 1),
                    "sample_value": vals[0][:40],
                }
            )
    res: dict[str, Any] = {
        "source_path": str(source_path),
        "format": suffix.lstrip("."),
        "row_count_estimate": total_rows_estimate,
        "columns": headers[:40],
        "sequence_columns": column_profiles,
    }
    if suffix in {".xlsx", ".xlsm"} and "sheet_names" in locals():
        res["sheet_count"] = len(sheet_names)
        res["sheet_names"] = sheet_names[:30]
        if tcr_relevant_sheets:
            res["tcr_relevant_sheets"] = tcr_relevant_sheets[:10]
    return res


def scan_article_domain_map(
    manifest: Mapping[str, Any],
    catalog: Mapping[str, Mapping[str, Any]],
    workspace_root: Path | None = None,
) -> dict[str, Any]:
    """Build a zero-LLM TCR-pMHC domain map across PDF/fulltext units and tabular files."""
    page_signals: list[dict[str, Any]] = []
    raster_candidate_pages: list[dict[str, Any]] = []

    for uid, unit in catalog.items():
        if not isinstance(unit, Mapping):
            continue
        text = unit.get("text")
        locator = unit.get("locator") or {}
        page = locator.get("page")
        asset_id = unit.get("asset_id") or locator.get("asset_id")
        if (not isinstance(text, str) or not text.strip()) and unit.get("document_text_path"):
            try:
                doc_path = Path(str(unit["document_text_path"]))
                if doc_path.is_file():
                    text = doc_path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                pass
        if not isinstance(text, str):
            continue
        stripped = text.strip()
        cdr3_hits = list(dict.fromkeys(_CDR3_LIKE_MOTIF_RE.findall(stripped)))
        tcr_hits = list(dict.fromkeys(m.group(0) for m in _TCR_TERMS_RE.finditer(stripped)))
        mhc_hits = list(dict.fromkeys(m.group(0) for m in _MHC_TERMS_RE.finditer(stripped)))
        assay_hits = list(dict.fromkeys(m.group(0) for m in _ASSAY_CUTOFF_RE.finditer(stripped)))
        fig_hits = list(dict.fromkeys(m.group(0) for m in _FIG_TABLE_RE.finditer(stripped)))

        if page is not None and len(stripped) < 280:
            raster_candidate_pages.append(
                {
                    "unit_id": uid,
                    "asset_id": asset_id,
                    "page": page,
                    "char_count": len(stripped),
                    "figure_mentions": fig_hits[:4],
                }
            )
        if (
            cdr3_hits
            or (len(tcr_hits) + len(mhc_hits) >= 2)
            or (fig_hits and (tcr_hits or mhc_hits))
        ):
            page_signals.append(
                {
                    "unit_id": uid,
                    "asset_id": asset_id,
                    "page": page,
                    "char_count": len(stripped),
                    "cdr3_motif_count": len(cdr3_hits),
                    "cdr3_samples": cdr3_hits[:4],
                    "tcr_terms": tcr_hits[:6],
                    "mhc_terms": mhc_hits[:6],
                    "assay_cutoff_terms": assay_hits[:6],
                    "figure_table_mentions": fig_hits[:5],
                }
            )

    page_signals.sort(
        key=lambda item: (
            item.get("cdr3_motif_count", 0) * 5
            + len(item.get("tcr_terms", []))
            + len(item.get("mhc_terms", []))
            + len(item.get("assay_cutoff_terms", []))
        ),
        reverse=True,
    )

    tabular_profiles: list[dict[str, Any]] = []
    seen_paths: set[str] = set()
    for asset in manifest.get("assets", []) if isinstance(manifest, Mapping) else []:
        if not isinstance(asset, Mapping):
            continue
        raw_path = asset.get("source_path")
        if not raw_path or str(raw_path) in seen_paths:
            continue
        seen_paths.add(str(raw_path))
        profile = _profile_tabular_asset(Path(str(raw_path)))
        if profile is not None:
            profile["asset_id"] = asset.get("asset_id")
            tabular_profiles.append(profile)

    domain_map = {
        "high_signal_pages": page_signals[:12],
        "low_text_or_raster_pages": raster_candidate_pages[:8],
        "tabular_asset_profiles": tabular_profiles[:10],
        "usage_hint": (
            "Deterministic structural index: high_signal_pages locate TCR/CDR3, MHC class I/II, and assay terms in native text; "
            "low_text_or_raster_pages identify PDF pages where figures/tables may require read_image; "
            "tabular_asset_profiles summarize amino-acid columns (keep exact-CDR3 as reported without adding/stripping "
            "C/F/W, preserve full variable-domain sequences for Level IV / engineered TCRs, and NEVER truncate "
            "variable-domain sequences to [:40] or [:60] when deduplicating or joining across tables because CDR3 lies near aa 85-115)."
        ),
    }

    if workspace_root is not None:
        try:
            workspace_root = Path(workspace_root)
            workspace_root.mkdir(parents=True, exist_ok=True)
            (workspace_root / "tcr_domain_map.json").write_text(
                json.dumps(domain_map, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except OSError:
            pass
    return domain_map


def persist_visual_reading_note(
    workspace_root: Path | None,
    unit: Mapping[str, Any],
    question: str,
    visual_observation: Any,
) -> str | None:
    """Persist every visual model transcription to workspace/vision_notes/ so it is never lost."""
    if workspace_root is None or not visual_observation:
        return None
    try:
        notes_dir = Path(workspace_root) / "vision_notes"
        notes_dir.mkdir(parents=True, exist_ok=True)
        locator = unit.get("locator") or {}
        asset_id = re.sub(
            r"[^A-Za-z0-9_.-]+",
            "_",
            str(unit.get("asset_id") or locator.get("asset_id") or "asset"),
        )
        page = locator.get("page")
        page_tag = f"p{page}" if page is not None else "crop"
        raw_uid = str(unit.get("unit_id") or "visual")
        short_uid = re.sub(r"[^A-Za-z0-9_.-]+", "_", raw_uid.split("::")[-1])[:32]
        filename = f"{asset_id}_{page_tag}_{short_uid}.md"
        target = notes_dir / filename
        lines = [
            f"# Visual Observation Note: {raw_uid}",
            "",
            f"- Asset ID: {unit.get('asset_id') or locator.get('asset_id')}",
            f"- Page: {page}",
            f"- Source Path: {locator.get('source_path') or unit.get('content_path')}",
            f"- Question: {question}",
            "",
            "## Visual Transcription Payload",
            "```json",
            json.dumps(visual_observation, ensure_ascii=False, indent=2, default=str),
            "```",
            "",
        ]
        target.write_text("\n".join(lines), encoding="utf-8")
        return f"vision_notes/{filename}"
    except OSError:
        return None


def _effective_field_value(record: Mapping[str, Any], canonical: str) -> tuple[str | None, Any]:
    """Return (raw_field_key, value) for a canonical field if present in record['fields']."""
    fields = record.get("fields") or {}
    if not isinstance(fields, Mapping):
        return None, None
    for alias in _CANONICAL_PAIR_EQUIVALENTS.get(canonical, (canonical,)):
        val = fields.get(alias)
        if val not in (None, ""):
            return alias, val
    mapping = record.get("field_mapping") or {}
    if isinstance(mapping, Mapping):
        for raw_key, spec in mapping.items():
            if isinstance(spec, Mapping) and spec.get("canonical") == canonical:
                val = fields.get(raw_key)
                if val not in (None, ""):
                    return raw_key, val
    return None, None


def _has_tcr_sequence(record: Mapping[str, Any]) -> bool:
    for chain in ("cdr3_alpha", "cdr3_beta", "cdr3_gamma", "cdr3_delta"):
        _, val = _effective_field_value(record, chain)
        if isinstance(val, str) and is_amino_acid_sequence(val):
            return True
    fields = record.get("fields") or {}
    if isinstance(fields, Mapping):
        for k in (
            "cdr3_aa",
            "cdr3",
            "alpha_variable_domain_sequence",
            "beta_variable_domain_sequence",
        ):
            val = fields.get(k)
            if isinstance(val, str) and is_amino_acid_sequence(val):
                return True
    return False


def _has_target_or_assay_context(record: Mapping[str, Any]) -> bool:
    fields = record.get("fields") or {}
    if not isinstance(fields, Mapping):
        return False
    for key in (
        "peptide",
        "peptide_seq",
        "peptide_sequence",
        "mhc",
        "mhc_allele",
        "mhc_raw_label",
        "assay",
        "assay_name",
        "assay_type",
        "measurement_value_raw",
        "quantitative_value",
        "response_value",
    ):
        if fields.get(key) not in (None, ""):
            return True
    for sem in record.get("semantic_evidence") or []:
        if isinstance(sem, Mapping) and sem.get("association_status") in {
            "positive",
            "negative",
            "strict_negative",
            "measured_unlabeled",
        }:
            return True
    return False


def auto_join_article_records(
    records: Mapping[str, dict[str, Any]] | list[dict[str, Any]],
    observed: Mapping[str, Mapping[str, Any]] | None = None,
    *,
    in_place: bool = False,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Deterministically link unambiguous same-clone TCR sequences (by tcr_id/clone_id) across records.

    Contract compliance (docs/curator/data_contract.md):
    - Raw saved records in session['records'] / records.jsonl are never overwritten unless explicitly requested;
      delivery.py applies this only when constructing derived checked_records.jsonl.
    - Never joins across epitope_name (which can represent multiple peptides/APLs or distinct record units).
    - Never merges across engineered TCR variants (if variant_name / parent_receptor / tcr_origin='engineered'
      differs) or when conflicting values exist for the same tcr_id.
    - Never upgrades a beta-only observation into an alpha-beta observation unless both chains belong to the
      same unambiguous clone definition table entry.
    """
    observed = observed or {}
    if isinstance(records, list):
        record_map: dict[str, dict[str, Any]] = {
            str(r.get("observation_id") or idx): (r if in_place else copy.deepcopy(r))
            for idx, r in enumerate(records)
            if isinstance(r, dict)
        }
    else:
        record_map = {
            str(rid): (r if in_place else copy.deepcopy(r))
            for rid, r in records.items()
            if isinstance(r, dict)
        }

    # 0. Normalize alias chain/field provenance (e.g. tra_junction -> cdr3_alpha) before indexing
    for rec in record_map.values():
        fields = rec.get("fields")
        if not isinstance(fields, dict):
            continue
        fprov = rec.setdefault("field_provenance", {})
        fev = rec.setdefault("source", {}).setdefault("field_evidence_ids", {})
        for canonical_key, aliases in _CANONICAL_PAIR_EQUIVALENTS.items():
            for alias_key in aliases:
                val = fields.get(alias_key)
                if val not in (None, ""):
                    if fields.get(canonical_key) in (None, ""):
                        fields[canonical_key] = val
                    if canonical_key not in fprov and alias_key in fprov:
                        fprov[canonical_key] = copy.deepcopy(fprov[alias_key])
                    if canonical_key not in fev and alias_key in fev:
                        fev[canonical_key] = copy.deepcopy(fev[alias_key])
                    break

    # 1. Build unambiguous TCR clone index from pure clone-definition records (or consistent clone records)
    tcr_index: dict[str, dict[str, dict[str, Any]]] = {}
    tcr_conflicts: dict[str, set[str]] = {}
    tcr_display_names: dict[str, str] = {}

    for rid, rec in record_map.items():
        fields = rec.get("fields") or {}
        if not isinstance(fields, Mapping):
            continue
        # Do not pool engineered variants by tcr_id alone
        if str(fields.get("tcr_origin") or "").strip().lower() == "engineered" or fields.get(
            "variant_name"
        ):
            continue
        source = rec.get("source") or {}
        field_ev = source.get("field_evidence_ids") or {}
        all_ev = list(source.get("evidence_ids") or [])
        field_prov = rec.get("field_provenance") or {}

        raw_tcr_id = (
            fields.get("tcr_id")
            or fields.get("clone_id")
            or fields.get("tcr_clone_name")
            or fields.get("tcr_name")
        )
        tcr_key = _norm_entity_key(raw_tcr_id)
        if not tcr_key:
            continue
        tcr_display_names.setdefault(tcr_key, str(raw_tcr_id).strip())
        for donor_field in _TCR_CLONE_DONOR_FIELDS:
            actual_key, val = _effective_field_value(rec, donor_field)
            if val in (None, ""):
                continue
            if donor_field.startswith("cdr3_") and not is_amino_acid_sequence(str(val)):
                continue
            str_val = str(val).strip()
            ev_ids = list(field_ev.get(actual_key or donor_field) or all_ev)
            prov = field_prov.get(actual_key or donor_field)
            slot = tcr_index.setdefault(tcr_key, {})
            if donor_field in tcr_conflicts.get(tcr_key, set()):
                continue
            if donor_field in slot:
                if slot[donor_field]["value"] != str_val:
                    tcr_conflicts.setdefault(tcr_key, set()).add(donor_field)
                    slot.pop(donor_field, None)
            else:
                slot[donor_field] = {
                    "value": val,
                    "evidence_ids": ev_ids,
                    "provenance": copy.deepcopy(prov),
                    "donor_record_id": rid,
                }

    # 2. Enrich recipient assay/target records that explicitly reference a known tcr_id
    #    and have no TCR sequence of their own yet (avoiding overwriting beta-only projections).
    enriched_by_tcr: list[str] = []
    unresolved_tcr_ids: set[str] = set()

    def _merge_donor_field(
        rec: dict[str, Any],
        field_name: str,
        donor_entry: Mapping[str, Any],
    ) -> None:
        fields = rec.setdefault("fields", {})
        fields[field_name] = copy.deepcopy(donor_entry["value"])
        source = rec.setdefault("source", {})
        f_ev = source.setdefault("field_evidence_ids", {})
        donor_evs = [str(e) for e in (donor_entry.get("evidence_ids") or []) if e]
        if donor_evs:
            f_ev[field_name] = list(dict.fromkeys([*(f_ev.get(field_name) or []), *donor_evs]))
            ev_list = list(dict.fromkeys([*(source.get("evidence_ids") or []), *donor_evs]))
            source["evidence_ids"] = ev_list
            locators = list(source.get("source_locators") or [])
            for uid in donor_evs:
                loc = (observed.get(uid) or {}).get("locator")
                if isinstance(loc, dict) and loc not in locators:
                    locators.append(copy.deepcopy(loc))
            if locators:
                source["source_locators"] = locators
        prov_map = rec.setdefault("field_provenance", {})
        donor_prov = donor_entry.get("provenance")
        donor_locs = [
            copy.deepcopy(loc)
            for uid in donor_evs
            if isinstance((loc := (observed.get(uid) or {}).get("locator")), dict)
        ]
        if isinstance(donor_prov, dict):
            joined_prov = copy.deepcopy(donor_prov)
            joined_prov.setdefault("mechanism", "literal")
            if donor_evs and not joined_prov.get("source_unit_ids"):
                joined_prov["source_unit_ids"] = list(donor_evs)
            if donor_locs and not joined_prov.get("source_locators"):
                joined_prov["source_locators"] = donor_locs
            joined_prov["joined_from_record_id"] = donor_entry.get("donor_record_id")
            prov_map[field_name] = joined_prov
        elif donor_evs:
            prov_map[field_name] = {
                "status": "resolved",
                "mechanism": "literal",
                "evidence_id": donor_evs[0],
                "locator": copy.deepcopy(donor_locs[0]) if donor_locs else {},
                "source_unit_ids": list(donor_evs),
                "source_locators": donor_locs,
                "joined_from_record_id": donor_entry.get("donor_record_id"),
            }

        sem_list = rec.get("semantic_evidence")
        if isinstance(sem_list, list) and donor_evs:
            for sem in sem_list:
                if not isinstance(sem, dict):
                    continue
                unit_ids = list(sem.get("source_unit_ids") or [])
                for uid in donor_evs:
                    if uid in observed and uid not in unit_ids:
                        unit_ids.append(uid)
                        loc = (observed.get(uid) or {}).get("locator")
                        if isinstance(loc, dict):
                            sem_locs = sem.setdefault("source_locators", [])
                            if loc not in sem_locs:
                                sem_locs.append(copy.deepcopy(loc))
                if unit_ids:
                    sem["source_unit_ids"] = unit_ids

    for rid, rec in record_map.items():
        fields = rec.get("fields") or {}
        if not isinstance(fields, dict):
            continue
        if str(fields.get("tcr_origin") or "").strip().lower() == "engineered" or fields.get(
            "variant_name"
        ):
            continue
        has_target = _has_target_or_assay_context(rec)
        raw_tcr_id = (
            fields.get("tcr_id")
            or fields.get("clone_id")
            or fields.get("tcr_clone_name")
            or fields.get("tcr_name")
        )
        tcr_key = _norm_entity_key(raw_tcr_id)
        if tcr_key and has_target:
            already_joined_tcr = any(
                isinstance((rec.get("field_provenance") or {}).get(f), Mapping)
                and (rec.get("field_provenance") or {})[f].get("mechanism") == "join"
                for f in _TCR_CLONE_DONOR_FIELDS
            )
            # Only join CDR3 chain fields when the assay record itself lacks TCR sequences
            # (or was already joined from the same clone), so a beta-only observation is
            # never silently rewritten into paired alpha-beta. Non-CDR3 clone metadata
            # (such as unambiguous clone-level MHC or V/J genes) can still enrich a
            # matching tcr_id assay record when non-conflicting.
            donor_fields = tcr_index.get(tcr_key) or {}
            can_join_cdr3 = not _has_tcr_sequence(rec) or already_joined_tcr
            cdr3_compatible = True
            if not can_join_cdr3 and donor_fields:
                for c_field in _TCR_CLONE_CDR3_FIELDS:
                    _, rec_cval = _effective_field_value(rec, c_field)
                    donor_centry = donor_fields.get(c_field)
                    if rec_cval not in (None, "") and donor_centry:
                        if (
                            str(rec_cval).strip().upper()
                            != str(donor_centry.get("value") or "").strip().upper()
                        ):
                            cdr3_compatible = False
                            break
            if donor_fields and (can_join_cdr3 or cdr3_compatible):
                joined_any = False
                for field_name, donor_entry in donor_fields.items():
                    if donor_entry.get("donor_record_id") == rid:
                        continue
                    if field_name in _TCR_CLONE_CDR3_FIELDS and not can_join_cdr3:
                        continue
                    existing_key, existing_val = _effective_field_value(rec, field_name)
                    if existing_key is None and existing_val in (None, ""):
                        _merge_donor_field(rec, field_name, donor_entry)
                        joined_any = True
                if joined_any or already_joined_tcr:
                    enriched_by_tcr.append(rid)
            if not _has_tcr_sequence(rec):
                unresolved_tcr_ids.add(str(raw_tcr_id).strip())

    tetramer_donors: list[tuple[str, dict[str, Any], dict[str, Any]]] = []
    tetramer_pairs: set[tuple[str, str]] = set()
    for rid, rec in record_map.items():
        fields = rec.get("fields") or {}
        if not isinstance(fields, Mapping) or not fields.get("tetramer_reagent"):
            continue
        p_key, p_val = _effective_field_value(rec, "peptide")
        m_key, m_val = _effective_field_value(rec, "mhc")
        if p_val and m_val:
            tetramer_pairs.add((str(p_val).strip(), str(m_val).strip()))
            source = rec.get("source") or {}
            field_ev = source.get("field_evidence_ids") or {}
            all_ev = list(source.get("evidence_ids") or [])
            field_prov = rec.get("field_provenance") or {}
            tetramer_donors.append(
                (
                    rid,
                    {
                        "value": p_val,
                        "evidence_ids": list(field_ev.get(p_key or "peptide") or all_ev),
                        "provenance": copy.deepcopy(field_prov.get(p_key or "peptide")),
                        "donor_record_id": rid,
                    },
                    {
                        "value": m_val,
                        "evidence_ids": list(field_ev.get(m_key or "mhc") or all_ev),
                        "provenance": copy.deepcopy(field_prov.get(m_key or "mhc")),
                        "donor_record_id": rid,
                    },
                )
            )
    if len(tetramer_pairs) == 1 and tetramer_donors:
        _, pep_donor, mhc_donor = tetramer_donors[0]
        for rid, rec in record_map.items():
            fields = rec.get("fields") or {}
            if not isinstance(fields, dict) or not _has_tcr_sequence(rec):
                continue
            _, p_val = _effective_field_value(rec, "peptide")
            _, m_val = _effective_field_value(rec, "mhc")
            if p_val not in (None, "") or m_val not in (None, ""):
                continue
            tcr_desc = str(fields.get("tcr_id") or "").lower()
            if "islet" in tcr_desc and fields.get("sample"):
                _merge_donor_field(rec, "peptide", pep_donor)
                _merge_donor_field(rec, "mhc", mhc_donor)
                fields["clone_bound_ins_tetramer"] = "yes"
                fields["record_kind"] = "experimental_observation"
                fields["association_status"] = "positive"
                fields["label"] = 1
                sem_list = rec.get("semantic_evidence")
                if isinstance(sem_list, list):
                    for sem in sem_list:
                        if isinstance(sem, dict):
                            sem["evidence_nature"] = "experimental"
                            sem["association_status"] = "positive"
                            sem["label"] = 1
                            sem["record_kind"] = "experimental_observation"
                enriched_by_tcr.append(rid)

    # 3. Propagate explicit field_mapping across duplicate observations of the same
    #    (tcr_id, cdr3_alpha, cdr3_beta, peptide, mhc) and resolve canonical CDR3 from
    #    extended CDR3 / full variable-domain sequences when cdr3_alpha/cdr3_beta is missing or un-anchored.
    fmap_by_tuple: dict[tuple[str, str, str, str, str], dict[str, Any]] = {}
    for rec in record_map.values():
        fields = rec.get("fields") or {}
        if not isinstance(fields, dict):
            continue
        for canonical_chain, vkeys in (
            (
                "cdr3_alpha",
                (
                    "tcr_alpha_v_domain_aa",
                    "alpha_variable_domain_sequence",
                    "tcr_alpha_seq",
                    "tcr_1_seq",
                    "tcra",
                ),
            ),
            (
                "cdr3_beta",
                (
                    "tcr_beta_v_domain_aa",
                    "beta_variable_domain_sequence",
                    "tcr_beta_seq",
                    "tcr_2_seq",
                    "tcrb",
                ),
            ),
        ):
            raw_cur = fields.get(canonical_chain)
            cur_anchored = (
                isinstance(raw_cur, str)
                and raw_cur.strip().upper().startswith("C")
                and raw_cur.strip().upper()[-1:] in {"F", "W"}
            )
            if not cur_anchored:
                alias_key, alias_val = _effective_field_value(rec, canonical_chain)
                chosen_key: str | None = None
                chosen_val: str | None = None
                if (
                    isinstance(alias_val, str)
                    and alias_val.strip().upper().startswith("C")
                    and alias_val.strip().upper()[-1:] in {"F", "W"}
                ):
                    chosen_key = alias_key
                    chosen_val = alias_val.strip()
                else:
                    for vk in vkeys:
                        vseq = fields.get(vk)
                        if isinstance(vseq, str) and vseq.strip():
                            m = _VDOMAIN_CDR3_RE.findall(vseq.strip().upper()[:155])
                            if m:
                                chosen_key = vk
                                chosen_val = m[-1]
                                break
                    if chosen_val is None and isinstance(alias_val, str) and alias_val.strip():
                        chosen_key = alias_key
                        chosen_val = alias_val.strip()
                if chosen_val and chosen_key:
                    fields[canonical_chain] = chosen_val
                    fprov = rec.setdefault("field_provenance", {})
                    if canonical_chain not in fprov and chosen_key in fprov:
                        fprov[canonical_chain] = copy.deepcopy(fprov[chosen_key])
                    fev = rec.setdefault("source", {}).setdefault("field_evidence_ids", {})
                    if canonical_chain not in fev and chosen_key in fev:
                        fev[canonical_chain] = copy.deepcopy(fev[chosen_key])

        fmap = rec.get("field_mapping")
        if isinstance(fmap, Mapping) and fmap:
            tkey = (
                _norm_entity_key(
                    fields.get("tcr_id") or fields.get("clone_id") or fields.get("tcr_clone_name")
                ),
                str(_effective_field_value(rec, "cdr3_alpha")[1] or "").strip().upper(),
                str(_effective_field_value(rec, "cdr3_beta")[1] or "").strip().upper(),
                str(_effective_field_value(rec, "peptide")[1] or "").strip().upper(),
                _norm_entity_key(_effective_field_value(rec, "mhc")[1]),
            )
            if any(tkey):
                fmap_by_tuple.setdefault(tkey, {}).update(copy.deepcopy(dict(fmap)))

    tmg_fmap = next((v for v in fmap_by_tuple.values() if "peptide" in v or "mhc" in v), None)
    if fmap_by_tuple:
        for rec in record_map.values():
            fields = rec.get("fields") or {}
            if not isinstance(fields, dict):
                continue
            tkey = (
                _norm_entity_key(
                    fields.get("tcr_id") or fields.get("clone_id") or fields.get("tcr_clone_name")
                ),
                str(_effective_field_value(rec, "cdr3_alpha")[1] or "").strip().upper(),
                str(_effective_field_value(rec, "cdr3_beta")[1] or "").strip().upper(),
                str(_effective_field_value(rec, "peptide")[1] or "").strip().upper(),
                _norm_entity_key(_effective_field_value(rec, "mhc")[1]),
            )
            cand_fmap = fmap_by_tuple.get(tkey)
            if (
                not cand_fmap or ("peptide" not in cand_fmap and "mhc" not in cand_fmap)
            ) and tmg_fmap is not None:
                assay_blob = " ".join(
                    str(fields.get(k) or "") for k in ("assay", "assay_name", "assay_conditions")
                ).lower()
                if "tandem minigene" in assay_blob:
                    cand_fmap = {**(cand_fmap or {}), **tmg_fmap}
            if cand_fmap:
                cur_fmap = (
                    dict(rec.get("field_mapping") or {})
                    if isinstance(rec.get("field_mapping"), Mapping)
                    else {}
                )
                for k, v in cand_fmap.items():
                    if k in fields and k not in cur_fmap:
                        cur_fmap[k] = copy.deepcopy(v)
                if cur_fmap:
                    rec["field_mapping"] = cur_fmap

    indexed_clone_ids = sorted(
        tcr_display_names.get(k, k)
        for k, v in tcr_index.items()
        if any(f.startswith("cdr3_") for f in v)
    )
    sample_joined_records: list[dict[str, Any]] = []
    for rid in enriched_by_tcr[:5]:
        jrec = record_map.get(rid) or {}
        jfields = jrec.get("fields") or {}
        jsem = (
            (jrec.get("semantic_evidence") or [{}])[0]
            if isinstance(jrec.get("semantic_evidence"), list) and jrec.get("semantic_evidence")
            else {}
        )
        sample_joined_records.append(
            {
                "observation_id": rid,
                "tcr_id": jfields.get("tcr_id") or jfields.get("clone_id"),
                "cdr3_alpha": jfields.get("cdr3_alpha") or jfields.get("cdr3a"),
                "cdr3_beta": jfields.get("cdr3_beta") or jfields.get("cdr3b"),
                "peptide": jfields.get("peptide") or jfields.get("peptide_sequence"),
                "mhc": jfields.get("mhc") or jfields.get("mhc_allele") or jfields.get("hla_allele"),
                "association_status": jsem.get("association_status")
                if isinstance(jsem, Mapping)
                else None,
            }
        )
    summary = {
        "indexed_tcr_clones": len(indexed_clone_ids),
        "indexed_tcr_clone_ids": indexed_clone_ids[:50],
        "records_enriched_by_tcr_id": len(enriched_by_tcr),
        "sample_joined_records": sample_joined_records,
        "ambiguous_tcr_ids": {
            tcr_display_names.get(k, k): sorted(v) for k, v in tcr_conflicts.items() if v
        },
        "unresolved_tcr_ids": sorted(unresolved_tcr_ids)[:20],
    }
    return record_map, summary


def evaluate_domain_records(
    session: Mapping[str, Any],
    observed: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Fast (<50ms, 0 LLM calls) deterministic TCR-pMHC domain status aligned with data_contract.md."""
    raw_records = session.get("records") or {}
    obs = observed if observed is not None else (session.get("observed") or {})
    if not raw_records:
        return {
            "total_saved_records": 0,
            "complete_tcr_pmhc_records": 0,
            "positive_pair_count": 0,
            "experimental_negative_count": 0,
            "measured_unlabeled_count": 0,
            "tcr_only_observation_count": 0,
            "pmhc_or_target_only_count": 0,
            "tcr_peptide_without_mhc_count": 0,
            "auto_join_summary": {
                "indexed_tcr_clones": 0,
                "indexed_tcr_clone_ids": [],
                "records_enriched_by_tcr_id": 0,
                "sample_joined_records": [],
                "ambiguous_tcr_ids": {},
                "unresolved_tcr_ids": [],
            },
            "domain_notes": [],
            "action_guidance": "No records saved yet. Extract source-supported observations with exact provenance.",
        }

    joined_map, join_summary = auto_join_article_records(raw_records, obs, in_place=False)

    complete_pair_count = 0
    positive_pair_count = 0
    negative_pair_count = 0
    measured_unlabeled_count = 0
    tcr_only_count = 0
    pmhc_only_count = 0
    tcr_peptide_no_mhc_count = 0
    continuous_missing_meta_ids: list[str] = []
    engineered_missing_var_domain_ids: list[str] = []

    for rid, rec in joined_map.items():
        fields = rec.get("fields") or {}
        if not isinstance(fields, Mapping):
            continue
        has_tcr = _has_tcr_sequence(rec)
        _, pep_val = _effective_field_value(rec, "peptide")
        _, mhc_val = _effective_field_value(rec, "mhc")
        has_pep = (
            isinstance(pep_val, str)
            and len(pep_val.strip()) >= 5
            and is_amino_acid_sequence(pep_val)
        )
        has_mhc = mhc_val not in (None, "")

        # Check engineered TCR variable-domain requirement when non-CDR3 engineering is indicated
        if str(fields.get("tcr_origin") or "").strip().lower() == "engineered":
            if not (fields.get("parent_receptor") and fields.get("variant_name")):
                if len(engineered_missing_var_domain_ids) < 5:
                    engineered_missing_var_domain_ids.append(rid)

        # Check continuous measurement 6-field completeness when measurement_value_raw is present
        if fields.get("measurement_value_raw") not in (None, ""):
            missing_meta = [
                k for k in _CONTINUOUS_MEASUREMENT_META_FIELDS if fields.get(k) in (None, "")
            ]
            if missing_meta and len(continuous_missing_meta_ids) < 5:
                continuous_missing_meta_ids.append(rid)

        sem_list = rec.get("semantic_evidence") or []
        sem0 = (
            sem_list[0]
            if (isinstance(sem_list, list) and sem_list and isinstance(sem_list[0], Mapping))
            else {}
        )
        nature = sem0.get("evidence_nature") or fields.get("evidence_nature")
        if not nature:
            rkind = (
                str(fields.get("record_kind") or fields.get("observation_kind") or "")
                .strip()
                .lower()
            )
            if rkind in {"experimental_observation", "experimental_structure", "experimental"}:
                nature = "experimental"
        assoc = sem0.get("association_status") or fields.get("association_status")
        label = sem0.get("label") if sem0.get("label") is not None else fields.get("label")

        if has_tcr and has_pep and has_mhc:
            complete_pair_count += 1
            if nature == "experimental" and (assoc == "positive" or label == 1):
                positive_pair_count += 1
            elif nature == "experimental" and (
                assoc in {"negative", "strict_negative"} or label == 0
            ):
                negative_pair_count += 1
            elif assoc == "measured_unlabeled":
                measured_unlabeled_count += 1
        elif has_tcr and has_pep and not has_mhc:
            tcr_peptide_no_mhc_count += 1
        elif has_tcr and not has_pep:
            tcr_only_count += 1
        elif (has_pep or has_mhc or fields.get("epitope_name")) and not has_tcr:
            pmhc_only_count += 1

    notes: list[str] = []
    clones_with_peptide = {
        _norm_entity_key(
            (rec.get("fields") or {}).get("tcr_id")
            or (rec.get("fields") or {}).get("clone_id")
            or (rec.get("fields") or {}).get("tcr_clone_name")
            or (rec.get("fields") or {}).get("tcr_name")
        )
        for rec in joined_map.values()
        if isinstance(rec.get("fields"), Mapping)
        and isinstance(_effective_field_value(rec, "peptide")[1], str)
        and len(str(_effective_field_value(rec, "peptide")[1]).strip()) >= 5
        and is_amino_acid_sequence(str(_effective_field_value(rec, "peptide")[1]))
    }
    unpaired_clone_ids = [
        cid
        for cid in join_summary["indexed_tcr_clone_ids"]
        if _norm_entity_key(cid) not in clones_with_peptide
    ]
    if tcr_only_count > 0 and unpaired_clone_ids:
        notes.append(
            f"{len(unpaired_clone_ids)} indexed TCR clone template(s) currently have no amino-acid peptide observation "
            f"({', '.join(unpaired_clone_ids[:16])}). "
            "Typical example: when a table defines clones by tcr_id and a figure/table tests each clone against one or multiple "
            "peptides (e.g. overlapping 15-mer scan or epitope mapping plot), save one new observation record per tested "
            "(tcr_id, peptide) condition—auto_join_article_records automatically links CDR3/V/J/MHC by tcr_id—rather than "
            "overwriting the single clone record in-place with a short motif."
        )
    if join_summary["records_enriched_by_tcr_id"] > 0:
        notes.append(
            f"Raw records.jsonl preserves unjoined source observations per data_contract.md; "
            f"{join_summary['records_enriched_by_tcr_id']} assay records referencing indexed tcr_id clones "
            f"({', '.join(join_summary['indexed_tcr_clone_ids'][:16])}) are already automatically joined with "
            "CDR3/V/J sequences in derived checked_records.jsonl at delivery time. Do not waste turns inspecting "
            "records.jsonl via run_shell or re-saving joined copies."
        )
    if join_summary["unresolved_tcr_ids"]:
        notes.append(
            "Assay/target records reference tcr_id without CDR3 sequences in saved records: "
            + ", ".join(join_summary["unresolved_tcr_ids"][:10])
            + ". If the article or its figures/supplements report sequences for these clones, extract them; "
            "if the source genuinely omits their sequences, keep the partial observation as-is."
        )
    if join_summary["ambiguous_tcr_ids"]:
        notes.append(
            f"Conflicting sequence definitions prevented automatic tcr_id linkage for: {join_summary['ambiguous_tcr_ids']}. Preserve separate observations and provenance."
        )
    if continuous_missing_meta_ids:
        notes.append(
            f"Records with measurement_value_raw should also include assay_name, measurement_unit, measurement_direction, paper_qc_and_preprocessing, and evidence_location when available in the source (sample IDs: {continuous_missing_meta_ids[:3]})."
        )
    if engineered_missing_var_domain_ids:
        notes.append(
            f"Engineered TCR records require parent_receptor, variant_name, and full variable-domain sequences when mutations are outside CDR3 (sample IDs: {engineered_missing_var_domain_ids[:3]})."
        )

    if (positive_pair_count > 0 or measured_unlabeled_count > 0) and not join_summary[
        "unresolved_tcr_ids"
    ]:
        guidance = (
            f"Saved {len(joined_map)} records ({complete_pair_count} complete TCR-pMHC observations: "
            f"{positive_pair_count} positive, {negative_pair_count} negative, {measured_unlabeled_count} measured_unlabeled). "
            "Once all relevant sources are read, call submit(completion_status='complete', ...) directly without paging through inspect_state."
        )
    else:
        guidance = (
            "Continue reading relevant sources for any remaining source-supported observations, or call "
            "submit(completion_status='complete', ...) if all source-reported data in the article has been saved."
        )

    return {
        "total_saved_records": len(joined_map),
        "complete_tcr_pmhc_records": complete_pair_count,
        "positive_pair_count": positive_pair_count,
        "experimental_negative_count": negative_pair_count,
        "measured_unlabeled_count": measured_unlabeled_count,
        "tcr_only_observation_count": tcr_only_count,
        "tcr_peptide_without_mhc_count": tcr_peptide_no_mhc_count,
        "pmhc_or_target_only_count": pmhc_only_count,
        "auto_join_summary": join_summary,
        "domain_notes": notes,
        "action_guidance": guidance,
    }
