"""Deterministic cross-record and public-reference conflict detection."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any, Iterable, Mapping

from .normalization import normalize_cdr3, normalize_mhc, normalize_peptide


def create_index(path: Path) -> sqlite3.Connection:
    connection = sqlite3.connect(path)
    connection.executescript(
        """
        CREATE TABLE observations(record_id TEXT PRIMARY KEY, tcr_key TEXT, target_key TEXT,
          source_key TEXT, scope_key TEXT, mhc TEXT, peptide TEXT, outcome TEXT, payload TEXT);
        CREATE INDEX observations_tcr ON observations(tcr_key);
        CREATE INDEX observations_source ON observations(source_key);
        CREATE INDEX observations_scope ON observations(scope_key);
        CREATE TABLE public_refs(ref_id TEXT, tcr_key TEXT, target_key TEXT);
        CREATE INDEX public_tcr ON public_refs(tcr_key);
        CREATE TABLE broadcasts(scope_key TEXT, field_name TEXT, value TEXT, record_id TEXT);
        CREATE INDEX broadcasts_scope ON broadcasts(scope_key,field_name);
        """
    )
    return connection


def add_observation(connection: sqlite3.Connection, record: Mapping[str, Any]) -> None:
    alpha = str(record.get("alpha.cdr3") or "")
    beta = str(record.get("beta.cdr3") or "")
    tcr_key = f"{alpha}|{beta}" if alpha or beta else ""
    target = f"{record.get('antigen.epitope') or ''}|{record.get('mhc.allele') or ''}"
    assoc_val = str(record.get("association_status") or "").strip().lower()
    lbl_val = record.get("label")
    outcome_bucket = (
        "positive"
        if (assoc_val == "positive" or lbl_val in {1, "1"})
        else (
            "negative"
            if (
                assoc_val in {"negative", "strict_negative", "experimental_negative"}
                or lbl_val in {0, "0"}
            )
            else (assoc_val if assoc_val in {"inconclusive", "association_inconclusive"} else "")
        )
    )
    connection.execute(
        "INSERT INTO observations VALUES (?,?,?,?,?,?,?,?,?)",
        (
            record["observation_id"],
            tcr_key,
            target,
            str(record.get("source_observation_key") or record["observation_id"]),
            str(record.get("scope_claim_id") or ""),
            str(record.get("mhc.allele") or ""),
            str(record.get("antigen.epitope") or ""),
            outcome_bucket,
            json.dumps(record, ensure_ascii=False, separators=(",", ":")),
        ),
    )
    raw_fields = record.get("raw_fields") if isinstance(record.get("raw_fields"), Mapping) else {}
    provenance = (
        record.get("field_provenance")
        if isinstance(record.get("field_provenance"), Mapping)
        else {}
    )
    normalized_names = {
        "cdr3_alpha": "alpha.cdr3",
        "cdr3_beta": "beta.cdr3",
        "peptide": "antigen.epitope",
        "mhc": "mhc.allele",
    }
    for field_name, field_provenance in provenance.items():
        if (
            not isinstance(field_provenance, Mapping)
            or field_provenance.get("mechanism") != "broadcast"
        ):
            continue
        scope_key = str(field_provenance.get("scope_claim_id") or "")
        if not scope_key:
            continue
        value = (
            record.get(normalized_names[field_name])
            if field_name in normalized_names
            else raw_fields.get(field_name)
        )
        connection.execute(
            "INSERT INTO broadcasts VALUES (?,?,?,?)",
            (scope_key, str(field_name), str(value or ""), record["observation_id"]),
        )


def add_public_refs(
    connection: sqlite3.Connection, refs: Iterable[Mapping[str, Any]]
) -> tuple[int, int]:
    observed_tcrs = {
        row[0]
        for row in connection.execute("SELECT DISTINCT tcr_key FROM observations WHERE tcr_key<>''")
    }
    scanned = matched = 0
    for index, record in enumerate(refs, 1):
        scanned += 1
        alpha = normalize_cdr3(record.get("alpha_cdr3") or record.get("alpha.cdr3")) or ""
        beta = normalize_cdr3(record.get("beta_cdr3") or record.get("beta.cdr3")) or ""
        peptide = normalize_peptide(record.get("peptide") or record.get("antigen.epitope")) or ""
        raw_mhc = record.get("mhc_allele") or record.get("hla.allele") or record.get("mhc.allele")
        mhc = (
            normalize_mhc(
                raw_mhc,
                class_hint=record.get("mhc_class") or record.get("mhc.class"),
                species_hint=record.get("mhc_species") or record.get("mhc.species"),
            ).value
            or ""
        )
        tcr_key = f"{alpha}|{beta}"
        if not (alpha or beta) or tcr_key not in observed_tcrs:
            continue
        matched += 1
        ref_id = str(record.get("source_record_id") or record.get("record_id") or f"public:{index}")
        connection.execute(
            "INSERT INTO public_refs VALUES (?,?,?)", (ref_id, tcr_key, f"{peptide}|{mhc}")
        )
    return scanned, matched


def detect(connection: sqlite3.Connection) -> list[dict[str, Any]]:
    conflicts: list[dict[str, Any]] = []
    for tcr_key, ids, targets in connection.execute(
        "SELECT tcr_key,group_concat(record_id),group_concat(DISTINCT target_key) FROM observations "
        "WHERE tcr_key<>'' AND peptide<>'' AND mhc<>'' "
        "GROUP BY tcr_key HAVING count(DISTINCT target_key)>1 ORDER BY tcr_key"
    ):
        conflicts.append(
            {
                "kind": "same_tcr_different_pmhc",
                "records": ids.split(","),
                "values": targets.split(","),
                "external_ref": None,
            }
        )
    for tcr_key, target_key, ids, outcomes in connection.execute(
        "SELECT tcr_key,target_key,group_concat(record_id),group_concat(DISTINCT outcome) FROM observations "
        "WHERE tcr_key<>'' AND peptide<>'' AND mhc<>'' AND outcome<>'' "
        "GROUP BY tcr_key,target_key HAVING count(DISTINCT outcome)>1 ORDER BY tcr_key,target_key"
    ):
        conflicts.append(
            {
                "kind": "outcome_disagreement",
                "field": "association_status",
                "records": ids.split(","),
                "values": outcomes.split(","),
                "external_ref": None,
            }
        )
    for source_key, ids, targets in connection.execute(
        "SELECT source_key,group_concat(record_id),group_concat(DISTINCT target_key) FROM observations "
        "GROUP BY source_key HAVING count(DISTINCT target_key)>1 ORDER BY source_key"
    ):
        conflicts.append(
            {
                "kind": "duplicate_disagreement",
                "records": ids.split(","),
                "values": targets.split(","),
                "external_ref": None,
            }
        )
    for scope_key, field_name, ids, values in connection.execute(
        "SELECT scope_key,field_name,group_concat(record_id),group_concat(DISTINCT value) FROM broadcasts "
        "GROUP BY scope_key,field_name HAVING count(DISTINCT value)>1 ORDER BY scope_key,field_name"
    ):
        conflicts.append(
            {
                "kind": "intra_group_inconsistent",
                "field": field_name,
                "records": ids.split(","),
                "values": values.split(","),
                "external_ref": None,
            }
        )
    for record_id, target_key, refs, targets in connection.execute(
        "SELECT o.record_id,o.target_key,group_concat(p.ref_id),group_concat(DISTINCT p.target_key) "
        "FROM observations o JOIN public_refs p ON p.tcr_key=o.tcr_key "
        "WHERE p.target_key<>o.target_key GROUP BY o.record_id,o.target_key ORDER BY o.record_id"
    ):
        conflicts.append(
            {
                "kind": "public_db_mismatch",
                "records": [record_id],
                "values": [target_key, *targets.split(",")],
                "external_ref": refs,
            }
        )
    for index, conflict in enumerate(conflicts, 1):
        conflict["conflict_id"] = f"cx{index:08d}"
        conflict.setdefault("field", "pmhc")
        conflict["note"] = "reported only; no record was rewritten or removed"
    return conflicts
