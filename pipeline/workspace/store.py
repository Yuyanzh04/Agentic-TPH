"""Shared workspace connecting Curator, Trainer, and Recommender across iterative updates.

Maintains versioned state slots and a cumulative store (`<root>/store/`) for:
1. curated_binding_pairs          (Curator -> Trainer & Recommender)
2. researcher_pmhc_profiles       (Curator -> Recommender)
3. predictor_checkpoints          (Trainer -> Recommender & inference)
4. pmhc_embeddings_and_tcr_scores (Trainer -> Recommender)
5. researcher_summaries           (Recommender profile cache)
6. recommendation_reports         (Recommender -> personalized target & TCR reports)
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import re
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from core_engine.adapters.mhc_taxonomy import classify_mhc_allele
from core_engine.trainer.mhc_pseudosequence import resolve_allele_pseudosequence

SHARED_SLOTS = (
    "curated_binding_pairs",
    "researcher_pmhc_profiles",
    "predictor_checkpoints",
    "pmhc_embeddings_and_tcr_scores",
    "researcher_summaries",
    "recommendation_reports",
)

SLOT_ALIASES: dict[str, str] = {
    "author_pmhc_interest_graph": "researcher_pmhc_profiles",
    "learned_pmhc_embeddings_and_scores": "pmhc_embeddings_and_tcr_scores",
    "longitudinal_researcher_profiles": "researcher_summaries",
    "target_rankings_and_evidence_briefs": "recommendation_reports",
}


def resolve_slot_name(slot: str) -> str:
    return SLOT_ALIASES.get(slot, slot)


SLOT_WRITERS: dict[str, frozenset[str]] = {
    "curated_binding_pairs": frozenset({"curator", "workflow"}),
    "researcher_pmhc_profiles": frozenset({"curator", "workflow", "recommender"}),
    "predictor_checkpoints": frozenset({"trainer", "workflow"}),
    "pmhc_embeddings_and_tcr_scores": frozenset({"trainer", "workflow"}),
    "researcher_summaries": frozenset({"recommender"}),
    "recommendation_reports": frozenset({"recommender"}),
}


def _utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat().replace("+00:00", "Z")


def atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )
    tmp.replace(path)


def _read_json_or_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    if path.suffix.lower() == ".jsonl":
        rows: list[dict[str, Any]] = []
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                s = line.strip()
                if s:
                    obj = json.loads(s)
                    if isinstance(obj, dict):
                        rows.append(obj)
        return rows
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, list):
        return [dict(item) for item in payload if isinstance(item, Mapping)]
    if isinstance(payload, Mapping) and isinstance(payload.get("records"), list):
        return [dict(item) for item in payload["records"] if isinstance(item, Mapping)]
    return []


def _clean_orcid(raw: Any) -> str:
    cleaned = re.sub(r"[^0-9X-]", "", str(raw or "").upper().strip())
    return cleaned if len(cleaned) >= 16 else ""


def _slug_researcher_id(name: str, orcid: str = "", *, source_scope: str = "") -> str:
    clean_orcid = _clean_orcid(orcid)
    if clean_orcid:
        return f"orcid:{clean_orcid}"
    norm = re.sub(r"\s+", " ", name.strip()).lower()
    scope = str(source_scope or "").strip()
    seed_str = f"{scope}|{norm}" if scope else norm
    digest = hashlib.sha1(seed_str.encode("utf-8")).hexdigest()[:10]
    slug = re.sub(r"[^a-z0-9]+", "_", norm).strip("_")[:32] or "author"
    return f"author:{slug}:{digest}"


def _canonical_target_key(peptide: str, mhc_allele: str) -> str:
    pep = peptide.strip().upper()
    mhc = mhc_allele.strip()
    return f"{pep}__{mhc}"


def _extract_date_str(obj: Mapping[str, Any]) -> str:
    for key in ("published_at", "publication_date", "month", "date", "year"):
        val = obj.get(key)
        if val not in (None, ""):
            s = str(val).strip()
            if s:
                return s
    return ""


def _normalized_date_sort_key(raw: str) -> tuple[int, str]:
    text = str(raw or "").strip()
    if not text:
        return (0, "")
    m = re.match(r"^(\d{4})(?:[-/.](\d{1,2}))?(?:[-/.](\d{1,2}))?", text)
    if m:
        yyyy = int(m.group(1))
        mm = int(m.group(2)) if m.group(2) else 0
        dd = int(m.group(3)) if m.group(3) else 0
        return (1, f"{yyyy:04d}-{mm:02d}-{dd:02d}")
    return (1, text)


def _pair_record_key(row: Mapping[str, Any]) -> str:
    for k in ("observation_id", "record_id", "id"):
        val = str(row.get(k) or "").strip()
        if val:
            return val
    values = row.get("values") if isinstance(row.get("values"), Mapping) else row
    sig = "|".join(
        str(values.get(f) or row.get(f) or "").strip().upper()
        for f in (
            "antigen.epitope",
            "mhc.allele",
            "alpha.cdr3",
            "beta.cdr3",
            "reference_id",
        )
    )
    if sig.replace("|", ""):
        return "pair:" + hashlib.sha256(sig.encode("utf-8")).hexdigest()[:20]
    flat_sig = "|".join(
        str(row.get(k) or "").strip().upper()
        for k in (
            "peptide",
            "pep",
            "mhc_allele",
            "hla.allele",
            "cdr3a",
            "cdr3b",
            "ab",
            "source_doi",
        )
    )
    if flat_sig.replace("|", ""):
        return "pair:" + hashlib.sha256(flat_sig.encode("utf-8")).hexdigest()[:20]
    return ""


def _disambiguate_author_records(
    authors_by_id: dict[str, dict[str, Any]],
    targets_by_id: Mapping[str, Mapping[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Deterministically merge duplicate investigator records sharing ORCID or institutional email,
    and annotate each investigator's host-species and MHC-class history distribution.
    """
    keys = list(authors_by_id.keys())
    parent = {k: k for k in keys}
    root_orcids: dict[str, set[str]] = {}
    root_explicit_ids: dict[str, set[str]] = {}
    for k in keys:
        rec_k = authors_by_id[k]
        orc_k = _clean_orcid(rec_k.get("orcid")) or (
            _clean_orcid(k.split(":", 1)[1]) if k.startswith("orcid:") else ""
        )
        root_orcids[k] = {orc_k} if orc_k else set()
        root_explicit_ids[k] = {k} if not k.startswith(("author:", "orcid:")) else set()

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def can_union(ra: str, rb: str) -> bool:
        o_a, o_b = root_orcids[ra], root_orcids[rb]
        if o_a and o_b and o_a != o_b:
            return False
        e_a, e_b = root_explicit_ids[ra], root_explicit_ids[rb]
        if e_a and e_b and e_a != e_b and not (o_a and o_a == o_b):
            return False
        return True

    def union(a: str, b: str) -> bool:
        ra, rb = find(a), find(b)
        if ra == rb:
            return True
        if not can_union(ra, rb):
            return False
        # Prefer explicit IDs or `orcid:` IDs over generic `author:` slugs
        if rb.startswith("orcid:") and not ra.startswith("orcid:"):
            ra, rb = rb, ra
        elif not rb.startswith("author:") and ra.startswith("author:"):
            ra, rb = rb, ra
        parent[rb] = ra
        root_orcids[ra] |= root_orcids[rb]
        root_explicit_ids[ra] |= root_explicit_ids[rb]
        return True

    by_orcid: dict[str, str] = {}
    by_email: dict[str, str] = {}
    by_norm_name: dict[str, list[str]] = {}
    paper_to_rids: dict[str, set[str]] = {}
    for rid, rec in authors_by_id.items():
        for pid in rec.get("paper_ids") or []:
            paper_to_rids.setdefault(str(pid), set()).add(rid)

    for rid, rec in authors_by_id.items():
        orc = _clean_orcid(rec.get("orcid")) or (
            _clean_orcid(rid.split(":", 1)[1]) if rid.startswith("orcid:") else ""
        )
        if orc:
            if orc in by_orcid:
                union(by_orcid[orc], rid)
            else:
                by_orcid[orc] = rid
        em = str(rec.get("email") or "").strip().lower()
        if em and "@" in em:
            if em in by_email:
                union(by_email[em], rid)
            else:
                by_email[em] = rid
        nname = re.sub(r"\s+", " ", str(rec.get("display_name") or "").strip().lower())
        if nname:
            by_norm_name.setdefault(nname, []).append(rid)

    # Merge same normalized name only when conflict-free AND sharing either a resolved
    # coauthor identity (after ORCID/email resolution) or identical non-empty affiliation.
    for _nname, group in by_norm_name.items():
        if len(group) < 2:
            continue
        for i in range(len(group)):
            for j in range(i + 1, len(group)):
                r1, r2 = group[i], group[j]
                if not can_union(find(r1), find(r2)):
                    continue
                af1 = str(authors_by_id[r1].get("affiliation") or "").strip().lower()
                af2 = str(authors_by_id[r2].get("affiliation") or "").strip().lower()
                if af1 and af2 and af1 != af2:
                    # Distinct explicit affiliations without shared ORCID/email stay separate
                    resolved_co1 = {
                        find(other)
                        for p in (authors_by_id[r1].get("paper_ids") or [])
                        for other in paper_to_rids.get(str(p), set())
                        if find(other) != find(r1)
                    }
                    resolved_co2 = {
                        find(other)
                        for p in (authors_by_id[r2].get("paper_ids") or [])
                        for other in paper_to_rids.get(str(p), set())
                        if find(other) != find(r2)
                    }
                    if resolved_co1 & resolved_co2:
                        union(r1, r2)
                    continue
                co1 = {
                    find(other)
                    for p in (authors_by_id[r1].get("paper_ids") or [])
                    for other in paper_to_rids.get(str(p), set())
                    if find(other) != find(r1)
                }
                co2 = {
                    find(other)
                    for p in (authors_by_id[r2].get("paper_ids") or [])
                    for other in paper_to_rids.get(str(p), set())
                    if find(other) != find(r2)
                }
                if (af1 and af1 == af2) or bool(co1 & co2):
                    union(r1, r2)

    clusters: dict[str, list[str]] = {}
    for rid in keys:
        clusters.setdefault(find(rid), []).append(rid)

    merged_out: dict[str, dict[str, Any]] = {}
    for canon_rid, members in clusters.items():
        base = dict(authors_by_id[canon_rid])
        base["researcher_id"] = canon_rid
        hist: list[str] = []
        pids: list[str] = []
        cp_map: dict[str, list[str]] = {}
        aliases: list[str] = []
        for m_id in members:
            if m_id != canon_rid:
                aliases.append(m_id)
            m_rec = authors_by_id[m_id]
            if not base.get("email") and m_rec.get("email"):
                base["email"] = m_rec["email"]
            if not base.get("orcid") and m_rec.get("orcid"):
                base["orcid"] = m_rec["orcid"]
            if not base.get("affiliation") and m_rec.get("affiliation"):
                base["affiliation"] = m_rec["affiliation"]
            for t in m_rec.get("history_target_ids") or []:
                if t not in hist:
                    hist.append(t)
            for p in m_rec.get("paper_ids") or []:
                if p not in pids:
                    pids.append(p)
            for cp in m_rec.get("chronological_papers") or []:
                if isinstance(cp, Mapping) and cp.get("paper_id"):
                    cp_pid = str(cp["paper_id"])
                    cur_t = cp_map.setdefault(cp_pid, [])
                    for ct in cp.get("target_ids") or []:
                        if ct not in cur_t:
                            cur_t.append(ct)
        base["history_target_ids"] = hist
        base["paper_ids"] = pids
        base["chronological_papers"] = [{"paper_id": k, "target_ids": v} for k, v in cp_map.items()]
        if aliases:
            base["merged_alias_ids"] = sorted(set(aliases))

        # Summarize researcher host-species and MHC-class footprint
        sp_counts: dict[str, int] = {}
        cls_counts: dict[str, int] = {}
        for tid in hist:
            t_meta = targets_by_id.get(tid) or {}
            sp = str(t_meta.get("mhc_species") or "unknown").lower()
            cl = str(t_meta.get("mhc_class") or "unknown").upper()
            sp_counts[sp] = sp_counts.get(sp, 0) + 1
            cls_counts[cl] = cls_counts.get(cl, 0) + 1
        base["species_counts"] = sp_counts
        base["mhc_class_counts"] = cls_counts
        merged_out[canon_rid] = base
    return merged_out


class SharedWorkspace:
    """Interface-mediated versioned shared repository across Curator, Trainer, and Recommender."""

    SCHEMA_VERSION = "agentic_tph.shared_repository.1"

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root).expanduser().resolve()
        self.store_dir = self.root / "store"
        self.manifest_path = self.root / "shared_repository.json"
        self._ensure_initialized()

    def _ensure_initialized(self) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        self.store_dir.mkdir(parents=True, exist_ok=True)
        for slot in SHARED_SLOTS:
            (self.root / slot).mkdir(parents=True, exist_ok=True)
        if not self.manifest_path.exists():
            payload = {
                "schema_version": self.SCHEMA_VERSION,
                "created_at_utc": _utc_now(),
                "updated_at_utc": _utc_now(),
                "slots": {
                    slot: {
                        "revision": 0,
                        "status": "empty",
                        "producer": None,
                        "updated_at_utc": None,
                        "artifact_path": None,
                        "summary": {},
                    }
                    for slot in SHARED_SLOTS
                },
                "history": [],
            }
            atomic_write_json(self.manifest_path, payload)

    def read_manifest(self) -> dict[str, Any]:
        payload = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict) or payload.get("schema_version") != self.SCHEMA_VERSION:
            raise ValueError(f"invalid shared repository manifest: {self.manifest_path}")
        return payload

    def read_slot(self, slot: str, *, revision: int | None = None) -> dict[str, Any]:
        slot = resolve_slot_name(slot)
        if slot not in SHARED_SLOTS:
            raise ValueError(f"unsupported shared repository slot: {slot!r}")
        manifest = self.read_manifest()
        entry = dict(manifest["slots"][slot])
        if revision is not None:
            rev_path = self.root / slot / f"rev_{int(revision):04d}.json"
            if rev_path.is_file():
                entry["artifact_path"] = str(rev_path)
                entry["revision"] = int(revision)
        artifact_path = entry.get("artifact_path")
        if artifact_path and Path(artifact_path).exists():
            try:
                entry["payload"] = json.loads(Path(artifact_path).read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                entry["payload"] = None
        return entry

    def snapshot_summary(self) -> dict[str, Any]:
        manifest = self.read_manifest()
        return {
            "repository_root": str(self.root),
            "store_dir": str(self.store_dir),
            "updated_at_utc": manifest.get("updated_at_utc"),
            "slots": {
                slot: {
                    "revision": info["revision"],
                    "status": info["status"],
                    "producer": info["producer"],
                    "updated_at_utc": info["updated_at_utc"],
                    "artifact_path": info["artifact_path"],
                    "summary": info["summary"],
                }
                for slot in SHARED_SLOTS
                for info in (manifest["slots"][slot],)
            },
            "feedback_event_count": len(self.read_feedback_events()),
            "outbox_entry_count": len(self.read_delivery_outbox()),
        }

    def publish_slot(
        self,
        *,
        slot: str,
        producer: str,
        payload: Mapping[str, Any],
        summary: Mapping[str, Any],
    ) -> dict[str, Any]:
        slot = resolve_slot_name(slot)
        if slot not in SHARED_SLOTS:
            raise ValueError(f"unsupported shared repository slot: {slot!r}")
        allowed = SLOT_WRITERS[slot]
        if producer not in allowed:
            raise PermissionError(
                f"producer {producer!r} is not permitted to write slot {slot!r}; allowed={sorted(allowed)}"
            )
        manifest = self.read_manifest()
        revision = int(manifest["slots"][slot]["revision"]) + 1
        now = _utc_now()
        slot_file = self.root / slot / f"rev_{revision:04d}.json"
        record = {
            "slot": slot,
            "revision": revision,
            "producer": producer,
            "published_at_utc": now,
            "summary": dict(summary),
            "data": dict(payload),
        }
        atomic_write_json(slot_file, record)
        entry = {
            "revision": revision,
            "status": "ready",
            "producer": producer,
            "updated_at_utc": now,
            "artifact_path": str(slot_file),
            "summary": dict(summary),
        }
        manifest["slots"][slot] = entry
        manifest["updated_at_utc"] = now
        manifest["history"].append(
            {
                "slot": slot,
                "revision": revision,
                "producer": producer,
                "updated_at_utc": now,
                "artifact_path": str(slot_file),
            }
        )
        atomic_write_json(self.manifest_path, manifest)
        return dict(entry)

    # ------------------------------------------------------------------
    # Continual Materialized Store: Curator -> Trainer & Recommender
    # ------------------------------------------------------------------
    def _extract_observation_entities(
        self,
        records: Iterable[Mapping[str, Any]],
    ) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
        """Convert normalized Curator observations into targets, authors, and papers."""
        targets: dict[str, dict[str, Any]] = {}
        authors: dict[str, dict[str, Any]] = {}
        papers: dict[str, dict[str, Any]] = {}

        for row in records:
            values = row.get("values") if isinstance(row.get("values"), Mapping) else row
            pep = (
                str(
                    values.get("antigen.epitope")
                    or row.get("antigen.epitope")
                    or row.get("peptide_sequence")
                    or ""
                )
                .strip()
                .upper()
            )
            mhc = str(
                values.get("mhc.allele")
                or row.get("mhc.allele")
                or values.get("mhc.raw")
                or row.get("mhc_allele")
                or ""
            ).strip()
            if not pep or not mhc:
                continue

            tid = str(row.get("canonical_target_id") or _canonical_target_key(pep, mhc))
            src = row.get("source") if isinstance(row.get("source"), Mapping) else {}
            article_ids = src.get("article_ids") if isinstance(src.get("article_ids"), list) else []
            paper_id = str(
                row.get("reference_id")
                or src.get("doi")
                or (article_ids[0] if article_ids else "")
                or row.get("paper_id")
                or "curated_source"
            ).strip()

            inferred_mhc = classify_mhc_allele(mhc)
            mhc_class = str(
                values.get("mhc.class")
                or row.get("mhc.class")
                or row.get("mhc_class")
                or inferred_mhc.mhc_class
                or "unknown"
            ).strip()
            mhc_species = str(
                values.get("mhc.species")
                or row.get("mhc.species")
                or row.get("mhc_species")
                or inferred_mhc.species
                or "unknown"
            ).strip()

            pseudo_res = resolve_allele_pseudosequence(mhc)
            antigen_name = str(
                values.get("antigen.protein")
                or values.get("antigen.name")
                or row.get("antigen")
                or ""
            ).strip()
            category_name = str(
                values.get("antigen.category")
                or values.get("antigen.organism")
                or row.get("category")
                or ""
            ).strip()
            t_entry = targets.setdefault(
                tid,
                {
                    "canonical_target_id": tid,
                    "target_id": tid,
                    "peptide_sequence": pep,
                    "mhc_allele": mhc,
                    "norm_mhc_allele": re.sub(r"[^A-Z0-9]", "", mhc.upper()),
                    "mhc_class": mhc_class,
                    "mhc_species": mhc_species,
                    "pseudo_sequence": pseudo_res.sequence
                    if pseudo_res
                    else str(row.get("pseudo_sequence") or ""),
                    "antigen": antigen_name,
                    "category": category_name,
                    "paper_ids": [],
                },
            )
            if not t_entry.get("antigen") and antigen_name:
                t_entry["antigen"] = antigen_name
            if not t_entry.get("category") and category_name:
                t_entry["category"] = category_name
            if paper_id and paper_id not in t_entry["paper_ids"]:
                t_entry["paper_ids"].append(paper_id)

            pub_date = _extract_date_str(src) or _extract_date_str(row)
            if paper_id:
                p_entry = papers.setdefault(
                    paper_id,
                    {
                        "paper_id": paper_id,
                        "title": str(src.get("title") or row.get("title") or ""),
                        "published_at": pub_date,
                    },
                )
                if not p_entry.get("title") and src.get("title"):
                    p_entry["title"] = str(src["title"])
                if not p_entry.get("published_at") and pub_date:
                    p_entry["published_at"] = pub_date

            raw_authors = src.get("authors") if isinstance(src.get("authors"), list) else []
            paper_scope = paper_id or f"obs:{_pair_record_key(row)}"
            for author_idx, author in enumerate(raw_authors):
                a_orcid = ""
                a_affil = ""
                author_scope = f"{paper_scope}#{author_idx}"
                if isinstance(author, str) and author.strip():
                    a_name = author.strip()
                    rid = _slug_researcher_id(a_name, source_scope=author_scope)
                    a_email = ""
                elif isinstance(author, Mapping):
                    a_name = str(author.get("name") or author.get("display_name") or "").strip()
                    if not a_name:
                        continue
                    a_orcid = _clean_orcid(author.get("orcid"))
                    a_affil = str(author.get("affiliation") or "").strip()
                    rid = str(
                        author.get("researcher_id")
                        or _slug_researcher_id(a_name, a_orcid, source_scope=author_scope)
                    )
                    a_email = str(author.get("email") or "").strip().lower()
                else:
                    continue
                a_entry = authors.setdefault(
                    rid,
                    {
                        "researcher_id": rid,
                        "display_name": a_name,
                        "email": a_email or None,
                        "orcid": a_orcid or None,
                        "affiliation": a_affil or None,
                        "history_target_ids": [],
                        "paper_ids": [],
                        "chronological_papers": [],
                    },
                )
                if a_email and not a_entry.get("email"):
                    a_entry["email"] = a_email
                if a_orcid and not a_entry.get("orcid"):
                    a_entry["orcid"] = a_orcid
                if a_affil and not a_entry.get("affiliation"):
                    a_entry["affiliation"] = a_affil
                if tid not in a_entry["history_target_ids"]:
                    a_entry["history_target_ids"].append(tid)
                if paper_id and paper_id not in a_entry["paper_ids"]:
                    a_entry["paper_ids"].append(paper_id)
                if paper_id:
                    existing_cp = next(
                        (
                            cp
                            for cp in a_entry["chronological_papers"]
                            if cp["paper_id"] == paper_id
                        ),
                        None,
                    )
                    if existing_cp is None:
                        a_entry["chronological_papers"].append(
                            {"paper_id": paper_id, "target_ids": [tid]}
                        )
                    elif tid not in existing_cp["target_ids"]:
                        existing_cp["target_ids"].append(tid)

        for a_entry in authors.values():
            cps = list(a_entry.get("chronological_papers") or [])
            cps.sort(
                key=lambda item: (
                    *_normalized_date_sort_key(
                        _extract_date_str(papers.get(str(item.get("paper_id") or ""), {}))
                    ),
                    str(item.get("paper_id") or ""),
                )
            )
            a_entry["chronological_papers"] = cps
            a_entry["paper_ids"] = [cp["paper_id"] for cp in cps]
        return targets, authors, papers

    def ingest_curator_delivery(
        self,
        *,
        release_root: str | Path | None = None,
        curator_run_root: str | Path | None = None,
        seed_pairs_path: str | Path | None = None,
        author_histories_path: str | Path | None = None,
        candidate_targets_path: str | Path | None = None,
        paper_metadata_path: str | Path | None = None,
        producer: str = "curator",
    ) -> dict[str, Any]:
        """Incrementally merge Curator outputs and/or seed graphs into the shared store."""
        targets_store_path = self.store_dir / "candidate_targets.json"
        authors_store_path = self.store_dir / "author_histories.json"
        papers_store_path = self.store_dir / "paper_metadata.json"
        pairs_store_path = self.store_dir / "curated_binding_pairs.jsonl"

        existing_targets = {
            str(r.get("canonical_target_id") or r.get("target_id")): dict(r)
            for r in _read_json_or_jsonl(targets_store_path)
            if r.get("canonical_target_id") or r.get("target_id")
        }
        existing_authors = {
            str(r.get("researcher_id") or r.get("person_id")): dict(r)
            for r in _read_json_or_jsonl(authors_store_path)
            if r.get("researcher_id") or r.get("person_id")
        }
        existing_papers = {
            str(r.get("paper_id") or r.get("doi")): dict(r)
            for r in _read_json_or_jsonl(papers_store_path)
            if r.get("paper_id") or r.get("doi")
        }

        prev_target_ids = set(existing_targets)
        prev_author_snapshot = {
            rid: (tuple(a.get("history_target_ids") or []), tuple(a.get("paper_ids") or []))
            for rid, a in existing_authors.items()
        }

        # 1. Merge explicit seed files when supplied
        if candidate_targets_path and Path(candidate_targets_path).expanduser().is_file():
            for row in _read_json_or_jsonl(Path(candidate_targets_path).expanduser()):
                tid = str(
                    row.get("canonical_target_id")
                    or row.get("target_key")
                    or row.get("target_id")
                    or row.get("pmhc_id")
                    or ""
                ).strip()
                if not tid:
                    continue
                merged = dict(existing_targets.get(tid, {}))
                prev_papers = list(merged.get("paper_ids") or [])
                merged.update(row)
                merged["canonical_target_id"] = tid
                new_papers = [
                    str(p)
                    for p in (
                        row.get("paper_ids") or row.get("candidate_target_evidence_paper_ids") or []
                    )
                    if p
                ]
                merged["paper_ids"] = list(dict.fromkeys([*prev_papers, *new_papers]))
                existing_targets[tid] = merged

        if paper_metadata_path and Path(paper_metadata_path).expanduser().is_file():
            for row in _read_json_or_jsonl(Path(paper_metadata_path).expanduser()):
                pid = str(row.get("paper_id") or row.get("doi") or "").strip()
                if pid:
                    merged_p = dict(existing_papers.get(pid, {}))
                    merged_p.update(row)
                    merged_p["paper_id"] = pid
                    existing_papers[pid] = merged_p

        if author_histories_path and Path(author_histories_path).expanduser().is_file():
            for row in _read_json_or_jsonl(Path(author_histories_path).expanduser()):
                rid = str(row.get("researcher_id") or row.get("person_id") or "").strip()
                if not rid:
                    continue
                hist_block = row.get("history") if isinstance(row.get("history"), Mapping) else row
                merged_a = dict(existing_authors.get(rid, {}))
                prev_tids = list(merged_a.get("history_target_ids") or [])
                prev_pids = list(merged_a.get("paper_ids") or [])
                inc_tids = [
                    str(t)
                    for t in (
                        hist_block.get("history_target_ids") or hist_block.get("target_ids") or []
                    )
                    if t
                ]
                inc_pids = [
                    str(p) for p in (hist_block.get("paper_ids") or row.get("paper_ids") or []) if p
                ]
                merged_a.update(row)
                merged_a["researcher_id"] = rid
                merged_a["display_name"] = str(
                    row.get("display_name")
                    or row.get("name")
                    or merged_a.get("display_name")
                    or rid
                )
                merged_a["history_target_ids"] = list(dict.fromkeys([*prev_tids, *inc_tids]))
                merged_a["paper_ids"] = list(dict.fromkeys([*prev_pids, *inc_pids]))
                existing_authors[rid] = merged_a

        # 1b. Merge explicit seed binding pairs (JSON/JSONL/CSV) when supplied
        added_pair_count = 0
        seed_p = Path(seed_pairs_path).expanduser().resolve() if seed_pairs_path else None
        if seed_p and seed_p.is_file():
            seed_rows = _read_json_or_jsonl(seed_p)
            if seed_rows:
                existing_pairs = {
                    _pair_record_key(r): r
                    for r in _read_json_or_jsonl(pairs_store_path)
                    if _pair_record_key(r)
                }
                for prow in seed_rows:
                    oid = _pair_record_key(prow)
                    if oid and oid not in existing_pairs:
                        saved_row = dict(prow)
                        saved_row.setdefault("observation_id", oid)
                        existing_pairs[oid] = saved_row
                        added_pair_count += 1
                pairs_store_path.write_text(
                    "".join(
                        json.dumps(v, ensure_ascii=False, sort_keys=True) + "\n"
                        for v in existing_pairs.values()
                    ),
                    encoding="utf-8",
                )
                s_targets, s_authors, s_papers = self._extract_observation_entities(seed_rows)
                for tid, item in s_targets.items():
                    cur_t = existing_targets.get(tid, {})
                    merged_papers = list(
                        dict.fromkeys([*(cur_t.get("paper_ids") or []), *item["paper_ids"]])
                    )
                    existing_targets[tid] = {**item, **cur_t, "paper_ids": merged_papers}
                for pid, item in s_papers.items():
                    existing_papers[pid] = {**item, **existing_papers.get(pid, {})}
                for rid, item in s_authors.items():
                    cur_a = existing_authors.get(rid)
                    if cur_a is None:
                        existing_authors[rid] = item
                    else:
                        cur_a["history_target_ids"] = list(
                            dict.fromkeys(
                                [
                                    *(cur_a.get("history_target_ids") or []),
                                    *item["history_target_ids"],
                                ]
                            )
                        )
                        cur_a["paper_ids"] = list(
                            dict.fromkeys([*(cur_a.get("paper_ids") or []), *item["paper_ids"]])
                        )

        # 2. Merge live Curator run delivery records if curator_run_root is supplied
        cur_path = Path(curator_run_root).expanduser().resolve() if curator_run_root else None
        if cur_path and cur_path.is_dir():
            obs_files = [
                cur_path / "delivery" / "recommendation" / "interest_records.jsonl",
                cur_path / "delivery" / "trainer" / "eligible_records.jsonl",
                cur_path / "delivery" / "trainer" / "pairs.jsonl",
                cur_path / "normalization" / "strict_view.jsonl",
                cur_path / "normalization" / "normalized_records.jsonl",
            ]
            catalog_articles: dict[str, dict[str, Any]] = {}
            cat_file = cur_path / "source_catalog.json"
            if cat_file.is_file():
                try:
                    cat_obj = json.loads(cat_file.read_text(encoding="utf-8"))
                    for art in cat_obj.get("acquisition_articles") or []:
                        if isinstance(art, Mapping):
                            for k in (art.get("article_id"), art.get("stable_id"), art.get("doi")):
                                if k:
                                    catalog_articles[str(k)] = dict(art)
                except (OSError, json.JSONDecodeError):
                    pass

            obs_rows: list[dict[str, Any]] = []
            for ofile in obs_files:
                if ofile.is_file():
                    for r in _read_json_or_jsonl(ofile):
                        if str(r.get("record_kind") or "").lower() in {
                            "prediction",
                            "design_candidate",
                        }:
                            continue
                        src_d = (
                            dict(r.get("source") or {})
                            if isinstance(r.get("source"), Mapping)
                            else {}
                        )
                        if not src_d.get("authors"):
                            for aid in src_d.get("article_ids") or []:
                                art_meta = catalog_articles.get(str(aid))
                                if art_meta:
                                    if art_meta.get("authors"):
                                        src_d["authors"] = art_meta["authors"]
                                    if art_meta.get("title") and not src_d.get("title"):
                                        src_d["title"] = art_meta["title"]
                                    if art_meta.get("doi") and not src_d.get("doi"):
                                        src_d["doi"] = (
                                            f"doi:{art_meta['doi']}"
                                            if not str(art_meta["doi"]).lower().startswith("doi:")
                                            else art_meta["doi"]
                                        )
                                    break
                        obs_rows.append({**r, "source": src_d})
            if obs_rows:
                c_targets, c_authors, c_papers = self._extract_observation_entities(obs_rows)
                for tid, item in c_targets.items():
                    cur_t = existing_targets.get(tid, {})
                    merged_papers = list(
                        dict.fromkeys([*(cur_t.get("paper_ids") or []), *item["paper_ids"]])
                    )
                    existing_targets[tid] = {**item, **cur_t, "paper_ids": merged_papers}
                for pid, item in c_papers.items():
                    existing_papers[pid] = {**item, **existing_papers.get(pid, {})}
                for rid, item in c_authors.items():
                    cur_a = existing_authors.get(rid)
                    if cur_a is None:
                        existing_authors[rid] = item
                    else:
                        cur_a["history_target_ids"] = list(
                            dict.fromkeys(
                                [
                                    *(cur_a.get("history_target_ids") or []),
                                    *item["history_target_ids"],
                                ]
                            )
                        )
                        cur_a["paper_ids"] = list(
                            dict.fromkeys([*(cur_a.get("paper_ids") or []), *item["paper_ids"]])
                        )
                        cp_by_id = {
                            str(cp["paper_id"]): list(cp.get("target_ids") or [])
                            for cp in (cur_a.get("chronological_papers") or [])
                            if isinstance(cp, Mapping) and cp.get("paper_id")
                        }
                        for cp in item["chronological_papers"]:
                            pid = cp["paper_id"]
                            cp_by_id[pid] = list(
                                dict.fromkeys([*cp_by_id.get(pid, []), *cp["target_ids"]])
                            )
                        cur_a["chronological_papers"] = [
                            {"paper_id": k, "target_ids": v} for k, v in cp_by_id.items()
                        ]

            trainer_pair_files = [
                cur_path / "delivery" / "trainer" / "eligible_records.jsonl",
                cur_path / "delivery" / "trainer" / "pairs.jsonl",
            ]
            incoming_pair_rows: list[dict[str, Any]] = []
            for tfile in trainer_pair_files:
                if tfile.is_file():
                    incoming_pair_rows.extend(_read_json_or_jsonl(tfile))
            if incoming_pair_rows:
                existing_pairs = {
                    _pair_record_key(r): r
                    for r in _read_json_or_jsonl(pairs_store_path)
                    if _pair_record_key(r)
                }
                for prow in incoming_pair_rows:
                    oid = _pair_record_key(prow)
                    if oid and oid not in existing_pairs:
                        saved_row = dict(prow)
                        saved_row.setdefault("observation_id", oid)
                        existing_pairs[oid] = saved_row
                        added_pair_count += 1
                pairs_store_path.write_text(
                    "".join(
                        json.dumps(v, ensure_ascii=False, sort_keys=True) + "\n"
                        for v in existing_pairs.values()
                    ),
                    encoding="utf-8",
                )

        updates: dict[str, Any] = {}
        rel_path = Path(release_root).expanduser().resolve() if release_root else None
        if (
            rel_path is not None
            or cur_path is not None
            or (seed_p is not None and seed_p.is_file())
        ):
            counts_summary: dict[str, Any] = {}
            if rel_path and (rel_path / "counts.json").exists():
                raw_counts = json.loads((rel_path / "counts.json").read_text(encoding="utf-8"))
                counts_summary = dict(raw_counts.get("counts") or {})
            updates["curated_binding_pairs"] = self.publish_slot(
                slot="curated_binding_pairs",
                producer=producer,
                payload={
                    "release_root": str(rel_path) if rel_path else None,
                    "curator_run_root": str(cur_path) if cur_path else None,
                    "pairs_store_path": str(pairs_store_path)
                    if pairs_store_path.is_file()
                    else None,
                    "added_pair_count": added_pair_count,
                    "profile_counts": counts_summary,
                },
                summary={
                    "release_root": str(rel_path) if rel_path else None,
                    "curator_run_root": str(cur_path) if cur_path else None,
                    "added_pair_count": added_pair_count,
                    "profile_count": len(counts_summary),
                },
            )

        if existing_targets or existing_authors:
            existing_authors = _disambiguate_author_records(existing_authors, existing_targets)
            for a_entry in existing_authors.values():
                cps = [
                    dict(cp)
                    for cp in (a_entry.get("chronological_papers") or [])
                    if isinstance(cp, Mapping) and cp.get("paper_id")
                ]
                if cps:
                    cps.sort(
                        key=lambda item: (
                            *_normalized_date_sort_key(
                                _extract_date_str(
                                    existing_papers.get(str(item.get("paper_id") or ""), {})
                                )
                            ),
                            str(item.get("paper_id") or ""),
                        )
                    )
                    a_entry["chronological_papers"] = cps
                    ordered_pids = [str(cp["paper_id"]) for cp in cps]
                    for extra_pid in a_entry.get("paper_ids") or []:
                        if str(extra_pid) not in ordered_pids:
                            ordered_pids.append(str(extra_pid))
                    a_entry["paper_ids"] = ordered_pids
            atomic_write_json(targets_store_path, list(existing_targets.values()))
            atomic_write_json(authors_store_path, list(existing_authors.values()))
            atomic_write_json(papers_store_path, list(existing_papers.values()))

            added_targets = sorted(set(existing_targets) - prev_target_ids)
            updated_researchers = sorted(
                rid
                for rid, a in existing_authors.items()
                if prev_author_snapshot.get(rid)
                != (tuple(a.get("history_target_ids") or []), tuple(a.get("paper_ids") or []))
            )
            updates["researcher_pmhc_profiles"] = self.publish_slot(
                slot="researcher_pmhc_profiles",
                producer=producer,
                payload={
                    "author_histories_path": str(authors_store_path),
                    "candidate_targets_path": str(targets_store_path),
                    "paper_metadata_path": str(papers_store_path),
                    "delta": {
                        "added_target_ids": added_targets,
                        "updated_researcher_ids": updated_researchers,
                    },
                },
                summary={
                    "has_author_histories": True,
                    "has_candidate_targets": True,
                    "has_paper_metadata": bool(existing_papers),
                    "researcher_count": len(existing_authors),
                    "candidate_target_count": len(existing_targets),
                    "added_target_count": len(added_targets),
                    "updated_researcher_count": len(updated_researchers),
                },
            )
        return updates

    def bind_curator_outputs(
        self,
        *,
        release_root: str | Path | None = None,
        curator_run_root: str | Path | None = None,
        author_histories_path: str | Path | None = None,
        candidate_targets_path: str | Path | None = None,
        paper_metadata_path: str | Path | None = None,
        producer: str = "curator",
    ) -> dict[str, Any]:
        """Register and incrementally merge Curator releases and author-pMHC interest graphs."""
        return self.ingest_curator_delivery(
            release_root=release_root,
            curator_run_root=curator_run_root,
            author_histories_path=author_histories_path,
            candidate_targets_path=candidate_targets_path,
            paper_metadata_path=paper_metadata_path,
            producer=producer,
        )

    # ------------------------------------------------------------------
    # Continual Feedback & Idempotent Delivery Outbox
    # ------------------------------------------------------------------
    def read_feedback_events(self) -> list[dict[str, Any]]:
        return _read_json_or_jsonl(self.store_dir / "feedback_events.jsonl")

    def append_feedback_event(self, event: Mapping[str, Any]) -> dict[str, Any]:
        record = {
            "recorded_at_utc": _utc_now(),
            **dict(event),
        }
        path = self.store_dir / "feedback_events.jsonl"
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
        return record

    def read_delivery_outbox(self) -> dict[str, dict[str, Any]]:
        path = self.store_dir / "delivery_outbox.json"
        if not path.is_file():
            return {}
        data = json.loads(path.read_text(encoding="utf-8"))
        return dict(data) if isinstance(data, Mapping) else {}

    def upsert_delivery_outbox(
        self, idempotency_key: str, entry: Mapping[str, Any]
    ) -> dict[str, Any]:
        outbox = self.read_delivery_outbox()
        merged = {
            **outbox.get(idempotency_key, {}),
            **dict(entry),
            "idempotency_key": idempotency_key,
            "updated_at_utc": _utc_now(),
        }
        outbox[idempotency_key] = merged
        atomic_write_json(self.store_dir / "delivery_outbox.json", outbox)
        return merged

    def read_pairs_store(self) -> list[dict[str, Any]]:
        return _read_json_or_jsonl(self.store_dir / "curated_binding_pairs.jsonl")


SharedRepository = SharedWorkspace
