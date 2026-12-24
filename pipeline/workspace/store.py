"""File-based shared workspace connecting Curator, Trainer, and Recommender.

Maintains six versioned artifact slots and a cumulative store under `<root>/store/`:
1. curated_binding_pairs          (Curator -> Trainer & Recommender)
2. researcher_pmhc_profiles       (Curator -> Recommender)
3. predictor_checkpoints          (Trainer -> Recommender & inference)
4. pmhc_embeddings_and_tcr_scores (Trainer -> Recommender)
5. researcher_summaries           (Recommender profile cache)
6. recommendation_reports         (Recommender -> personalized target & TCR reports)
"""

from __future__ import annotations

import contextlib
import datetime as dt
import fcntl
import hashlib
import json
import re
import shutil
import threading
from collections.abc import Iterable, Iterator, Mapping
from pathlib import Path
from typing import Any

from core_engine.adapters.mhc_taxonomy import classify_mhc_allele
from core_engine.domain.binding_record import (
    canonical_target_key,
    extract_full_v_chains,
    extract_pair_fields,
    is_eviction_record,
    is_prediction_record,
    is_training_excluded_record,
)
from core_engine.io import (
    atomic_write_json,
    atomic_write_jsonl as _write_jsonl,
    read_json_or_jsonl as _read_json_or_jsonl,
)
from core_engine.trainer.mhc_pseudosequence import resolve_allele_pseudosequence

SHARED_SLOTS = (
    "curated_binding_pairs",
    "researcher_pmhc_profiles",
    "predictor_checkpoints",
    "pmhc_embeddings_and_tcr_scores",
    "researcher_summaries",
    "recommendation_reports",
)

SLOT_WRITERS: dict[str, frozenset[str]] = {
    "curated_binding_pairs": frozenset({"curator", "workflow"}),
    "researcher_pmhc_profiles": frozenset({"curator", "workflow", "recommender"}),
    "predictor_checkpoints": frozenset({"trainer", "workflow"}),
    "pmhc_embeddings_and_tcr_scores": frozenset({"trainer", "workflow"}),
    "researcher_summaries": frozenset({"recommender"}),
    "recommendation_reports": frozenset({"recommender"}),
}

_THREAD_LOCKS_GUARD = threading.Lock()
_THREAD_LOCKS: dict[Path, threading.RLock] = {}
_LOCK_DEPTH = threading.local()

_NEGATIVE_STATUSES = frozenset(
    {
        "negative",
        "non_binding",
        "nonbinding",
        "non_positive",
        "nonpositive",
        "not_binding",
        "unbound",
    }
)


def _utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat().replace("+00:00", "Z")


def _get_thread_lock(lock_path: Path) -> threading.RLock:
    with _THREAD_LOCKS_GUARD:
        return _THREAD_LOCKS.setdefault(lock_path, threading.RLock())


def _clean_orcid(raw: Any) -> str:
    m = re.search(r"(\d{4}-\d{4}-\d{4}-\d{3}[\dX])", str(raw or "").upper())
    return m.group(1) if m else ""


def _slug_researcher_id(name: str, orcid: str = "", *, source_scope: str = "") -> str:
    cleaned_orcid = _clean_orcid(orcid)
    if cleaned_orcid:
        return f"orcid:{cleaned_orcid}"
    slug = re.sub(r"[^a-z0-9]+", "_", name.strip().lower()).strip("_") or "unknown"
    if source_scope:
        digest = hashlib.sha1(f"{slug}|{source_scope}".encode("utf-8")).hexdigest()[:10]
        return f"author:{slug}:{digest}"
    return f"author:{slug}"


def _canonical_target_key(peptide: str, mhc_allele: str) -> str:
    return canonical_target_key(peptide, mhc_allele)


def _extract_date_str(obj: Mapping[str, Any]) -> str:
    for key in ("published_at", "publication_date", "date", "year", "published_year", "month"):
        val = obj.get(key)
        if val is not None and str(val).strip():
            return str(val).strip()
    return ""


def _date_sort_key(raw: str) -> tuple[int, str]:
    s = raw.strip()
    m = re.search(r"(\d{4})", s)
    return (int(m.group(1)), s) if m else (9999, s)


def _extract_year(raw: str) -> int | None:
    m = re.search(r"(\d{4})", raw)
    return int(m.group(1)) if m else None


def _pair_values(row: Mapping[str, Any]) -> Mapping[str, Any]:
    return row["values"] if isinstance(row.get("values"), Mapping) else row


def _extract_pair_fields(row: Mapping[str, Any]) -> tuple[str, str, str, str]:
    return extract_pair_fields(row)


def _extract_full_v_fields(row: Mapping[str, Any]) -> tuple[str, str]:
    return extract_full_v_chains(row)


def _pair_key(row: Mapping[str, Any]) -> str:
    pep, mhc, cdr3a, cdr3b = _extract_pair_fields(row)
    if pep and (cdr3b or cdr3a):
        full_a, full_b = _extract_full_v_fields(row)
        if full_a or full_b:
            return f"{pep}|{mhc.upper()}|{cdr3a}|{cdr3b}|{full_a}|{full_b}"
        return f"{pep}|{mhc.upper()}|{cdr3a}|{cdr3b}"
    return str(
        row.get("observation_id") or row.get("record_id") or row.get("pair_id") or ""
    ).strip()


def _merge_pair_sources(prev: Mapping[str, Any], incoming: Mapping[str, Any]) -> dict[str, Any]:
    merged = {**prev, **incoming}
    prev_src = prev.get("source") if isinstance(prev.get("source"), Mapping) else {}
    inc_src = incoming.get("source") if isinstance(incoming.get("source"), Mapping) else {}
    if prev_src or inc_src:
        merged_src = {**prev_src, **inc_src}
        prev_aids = (
            prev_src.get("article_ids") if isinstance(prev_src.get("article_ids"), list) else []
        )
        inc_aids = (
            inc_src.get("article_ids") if isinstance(inc_src.get("article_ids"), list) else []
        )
        extra_aids = [prev_src.get("doi"), inc_src.get("doi"), *prev_aids, *inc_aids]
        combined_aids = list(dict.fromkeys(str(x) for x in extra_aids if x))
        if combined_aids:
            merged_src["article_ids"] = combined_aids
        prev_authors = prev_src.get("authors") if isinstance(prev_src.get("authors"), list) else []
        inc_authors = inc_src.get("authors") if isinstance(inc_src.get("authors"), list) else []
        if prev_authors or inc_authors:
            seen_a: list[Any] = []
            seen_keys: set[str] = set()
            for a in [*prev_authors, *inc_authors]:
                ak = json.dumps(a, sort_keys=True, default=str)
                if ak not in seen_keys:
                    seen_keys.add(ak)
                    seen_a.append(a)
            merged_src["authors"] = seen_a
        merged["source"] = merged_src
    prev_sources = prev.get("sources") if isinstance(prev.get("sources"), list) else []
    inc_sources = incoming.get("sources") if isinstance(incoming.get("sources"), list) else []
    if prev_sources or inc_sources or (prev_src and inc_src and prev_src != inc_src):
        all_sources: list[Any] = []
        seen_s: set[str] = set()
        for item in [
            *prev_sources,
            *([prev_src] if prev_src else []),
            *inc_sources,
            *([inc_src] if inc_src else []),
        ]:
            sk = json.dumps(item, sort_keys=True, default=str)
            if sk not in seen_s:
                seen_s.add(sk)
                all_sources.append(item)
        if len(all_sources) > 1 or prev_sources or inc_sources:
            merged["sources"] = all_sources
    return merged


def _is_retracted(row: Mapping[str, Any]) -> bool:
    for key in ("status", "disposition", "record_status", "publication_status"):
        val = str(row.get(key) or "").strip().lower()
        if val in {"retracted", "withdrawn", "removed"}:
            return True
    return bool(row.get("retracted")) or bool(row.get("is_retracted"))


def _is_nonpositive(row: Mapping[str, Any]) -> bool:
    if is_training_excluded_record(row):
        return True
    v = _pair_values(row)
    for key in ("association_status", "binding_status", "outcome", "assay.result"):
        val = str(row.get(key) or v.get(key) or "").strip().lower()
        if val in _NEGATIVE_STATUSES:
            return True
    return False


def _paper_id_from_row(row: Mapping[str, Any]) -> str:
    src = row.get("source") if isinstance(row.get("source"), Mapping) else {}
    aids = src.get("article_ids") if isinstance(src.get("article_ids"), list) else []
    return str(
        row.get("reference_id")
        or src.get("doi")
        or row.get("source_doi")
        or (aids[0] if aids else "")
        or row.get("paper_id")
        or "curated_source"
    ).strip()


def _disambiguate_authors(
    authors_by_id: dict[str, dict[str, Any]],
    targets_by_id: Mapping[str, Mapping[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Merge duplicate investigator records by ORCID, email, or conflict-free name+affiliation/coauthor."""
    keys = list(authors_by_id)
    parent = {k: k for k in keys}
    root_orcids: dict[str, set[str]] = {}
    root_explicit: dict[str, set[str]] = {}
    for k in keys:
        orc = _clean_orcid(authors_by_id[k].get("orcid")) or (
            _clean_orcid(k.split(":", 1)[1]) if k.startswith("orcid:") else ""
        )
        root_orcids[k] = {orc} if orc else set()
        root_explicit[k] = {k} if not k.startswith(("author:", "orcid:")) else set()

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def can_union(ra: str, rb: str) -> bool:
        oa, ob = root_orcids[ra], root_orcids[rb]
        if oa and ob and oa != ob:
            return False
        ea, eb = root_explicit[ra], root_explicit[rb]
        if ea and eb and ea != eb and not (oa and oa == ob):
            return False
        return True

    def union(a: str, b: str) -> bool:
        ra, rb = find(a), find(b)
        if ra == rb or not can_union(ra, rb):
            return ra == rb
        if (rb.startswith("orcid:") and not ra.startswith("orcid:")) or (
            not rb.startswith("author:") and ra.startswith("author:")
        ):
            ra, rb = rb, ra
        parent[rb] = ra
        root_orcids[ra] |= root_orcids[rb]
        root_explicit[ra] |= root_explicit[rb]
        return True

    by_orcid: dict[str, str] = {}
    by_email: dict[str, str] = {}
    by_name: dict[str, list[str]] = {}
    paper_to_rids: dict[str, set[str]] = {}

    for rid, rec in authors_by_id.items():
        for pid in rec.get("paper_ids") or []:
            paper_to_rids.setdefault(str(pid), set()).add(rid)
        orc = _clean_orcid(rec.get("orcid")) or (
            _clean_orcid(rid.split(":", 1)[1]) if rid.startswith("orcid:") else ""
        )
        if orc:
            union(by_orcid.setdefault(orc, rid), rid)
        email = str(rec.get("email") or "").strip().lower()
        if email and "@" in email:
            union(by_email.setdefault(email, rid), rid)
        nname = re.sub(r"\s+", " ", str(rec.get("display_name") or "").strip().lower())
        if nname:
            by_name.setdefault(nname, []).append(rid)

    def resolved_coauthors(rid: str) -> set[str]:
        me = find(rid)
        return {
            find(other)
            for p in (authors_by_id[rid].get("paper_ids") or [])
            for other in paper_to_rids.get(str(p), ())
            if find(other) != me
        }

    for group in by_name.values():
        for i in range(len(group)):
            for j in range(i + 1, len(group)):
                r1, r2 = group[i], group[j]
                if not can_union(find(r1), find(r2)):
                    continue
                af1 = str(authors_by_id[r1].get("affiliation") or "").strip().lower()
                af2 = str(authors_by_id[r2].get("affiliation") or "").strip().lower()
                same_affil = bool(af1 and af1 == af2)
                diff_affil = bool(af1 and af2 and af1 != af2)
                shared_coauthor = bool(resolved_coauthors(r1) & resolved_coauthors(r2))
                if (same_affil and not diff_affil) or shared_coauthor:
                    union(r1, r2)

    clusters: dict[str, list[str]] = {}
    for rid in keys:
        clusters.setdefault(find(rid), []).append(rid)

    merged: dict[str, dict[str, Any]] = {}
    for canon_id, members in clusters.items():
        base = dict(authors_by_id[canon_id])
        base["researcher_id"] = canon_id
        hist: list[str] = []
        pids: list[str] = []
        cp_map: dict[str, list[str]] = {}
        aliases: list[str] = []
        for mid in members:
            if mid != canon_id:
                aliases.append(mid)
            rec = authors_by_id[mid]
            for field in ("email", "orcid", "affiliation"):
                if not base.get(field) and rec.get(field):
                    base[field] = rec[field]
            for t in rec.get("history_target_ids") or []:
                if t not in hist:
                    hist.append(t)
            for p in rec.get("paper_ids") or []:
                if p not in pids:
                    pids.append(p)
            for cp in rec.get("chronological_papers") or []:
                if isinstance(cp, Mapping) and cp.get("paper_id"):
                    bucket = cp_map.setdefault(str(cp["paper_id"]), [])
                    for ct in cp.get("target_ids") or []:
                        if ct not in bucket:
                            bucket.append(ct)
        base["history_target_ids"] = hist
        base["paper_ids"] = pids
        base["chronological_papers"] = [{"paper_id": k, "target_ids": v} for k, v in cp_map.items()]
        if aliases:
            base["merged_alias_ids"] = sorted(set(aliases))
        sp_counts: dict[str, int] = {}
        cls_counts: dict[str, int] = {}
        for tid in hist:
            meta = targets_by_id.get(tid) or {}
            sp = str(meta.get("mhc_species") or "unknown").lower()
            cl = str(meta.get("mhc_class") or "unknown").upper()
            sp_counts[sp] = sp_counts.get(sp, 0) + 1
            cls_counts[cl] = cls_counts.get(cl, 0) + 1
        base["species_counts"] = sp_counts
        base["mhc_class_counts"] = cls_counts
        merged[canon_id] = base
    return merged


class SharedWorkspace:
    """Versioned file-based shared workspace across Curator, Trainer, and Recommender."""

    SCHEMA_VERSION = "agentic_tph.shared_workspace.1"

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root).expanduser().resolve()
        self.store_dir = self.root / "store"
        self.manifest_path = self.root / "manifest.json"
        self.feedback_path = self.root / "feedback_events.jsonl"
        self.outbox_path = self.root / "delivery_outbox.json"
        self._lock_path = self.root / ".workspace.lock"
        self._ensure_initialized()

    @contextlib.contextmanager
    def _exclusive_lock(self) -> Iterator[None]:
        self.root.mkdir(parents=True, exist_ok=True)
        depths = getattr(_LOCK_DEPTH, "depths", None)
        if depths is None:
            depths = {}
            _LOCK_DEPTH.depths = depths
        tlock = _get_thread_lock(self._lock_path)
        with tlock:
            if depths.get(self._lock_path, 0) > 0:
                depths[self._lock_path] += 1
                try:
                    yield
                finally:
                    depths[self._lock_path] -= 1
                return
            with self._lock_path.open("a+", encoding="utf-8") as handle:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
                depths[self._lock_path] = 1
                try:
                    yield
                finally:
                    depths[self._lock_path] = 0
                    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)

    def _ensure_initialized(self) -> None:
        with self._exclusive_lock():
            self.store_dir.mkdir(parents=True, exist_ok=True)
            for slot in SHARED_SLOTS:
                (self.root / slot).mkdir(parents=True, exist_ok=True)
            if not self.manifest_path.is_file():
                now = _utc_now()
                manifest = {
                    "schema_version": self.SCHEMA_VERSION,
                    "created_at_utc": now,
                    "updated_at_utc": now,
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
                atomic_write_json(self.manifest_path, manifest)

    def _check_slot(self, slot: str) -> str:
        if slot not in SHARED_SLOTS:
            raise ValueError(f"unsupported shared workspace slot: {slot!r}")
        return slot

    def read_manifest(self) -> dict[str, Any]:
        payload = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict) or payload.get("schema_version") != self.SCHEMA_VERSION:
            raise ValueError(f"invalid shared workspace manifest: {self.manifest_path}")
        return payload

    def read_slot(self, slot: str, *, revision: int | None = None) -> dict[str, Any]:
        slot = self._check_slot(slot)
        if revision is not None:
            rev = int(revision)
            if rev < 1:
                raise ValueError(f"slot revision must be >= 1, got {revision!r}")
            rev_path = self.root / slot / f"rev_{rev:04d}.json"
            if not rev_path.is_file():
                raise KeyError(f"slot {slot!r} has no revision {rev}")
            rec = json.loads(rev_path.read_text(encoding="utf-8"))
            return {
                "revision": rev,
                "status": "ready",
                "producer": rec.get("producer"),
                "updated_at_utc": rec.get("published_at_utc"),
                "artifact_path": str(rev_path),
                "summary": dict(rec.get("summary") or {}),
                "payload": rec,
            }
        entry = dict(self.read_manifest()["slots"][slot])
        ap = entry.get("artifact_path")
        if ap and Path(ap).is_file():
            entry["payload"] = json.loads(Path(ap).read_text(encoding="utf-8"))
        return entry

    def snapshot_summary(self) -> dict[str, Any]:
        manifest = self.read_manifest()
        return {
            "repository_root": str(self.root),
            "store_dir": str(self.store_dir),
            "updated_at_utc": manifest.get("updated_at_utc"),
            "slots": {slot: dict(manifest["slots"][slot]) for slot in SHARED_SLOTS},
            "feedback_event_count": len(self.read_feedback_events()),
            "outbox_entry_count": len(self.read_delivery_outbox()),
        }

    def publish_slot(
        self,
        *,
        slot: str,
        producer: str,
        payload: Mapping[str, Any],
        summary: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        slot = self._check_slot(slot)
        allowed = SLOT_WRITERS[slot]
        if producer not in allowed:
            raise PermissionError(
                f"producer {producer!r} cannot write slot {slot!r}; allowed={sorted(allowed)}"
            )
        with self._exclusive_lock():
            manifest = self.read_manifest()
            rev = int(manifest["slots"][slot]["revision"]) + 1
            now = _utc_now()
            slot_file = self.root / slot / f"rev_{rev:04d}.json"
            record = {
                "slot": slot,
                "revision": rev,
                "producer": producer,
                "published_at_utc": now,
                "summary": dict(summary or {}),
                "data": dict(payload),
            }
            atomic_write_json(slot_file, record)
            entry = {
                "revision": rev,
                "status": "ready",
                "producer": producer,
                "updated_at_utc": now,
                "artifact_path": str(slot_file),
                "summary": dict(summary or {}),
            }
            manifest["slots"][slot] = entry
            manifest["updated_at_utc"] = now
            manifest["history"].append(
                {
                    "slot": slot,
                    "revision": rev,
                    "producer": producer,
                    "updated_at_utc": now,
                    "artifact_path": str(slot_file),
                }
            )
            atomic_write_json(self.manifest_path, manifest)
            return entry

    def _extract_entities(
        self, records: Iterable[Mapping[str, Any]]
    ) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
        targets: dict[str, dict[str, Any]] = {}
        authors: dict[str, dict[str, Any]] = {}
        papers: dict[str, dict[str, Any]] = {}

        for row in records:
            if _is_retracted(row):
                continue
            values = _pair_values(row)
            pep, mhc, _, _ = _extract_pair_fields(row)
            if not pep or not mhc:
                continue
            tid = str(row.get("canonical_target_id") or _canonical_target_key(pep, mhc))
            src = row.get("source") if isinstance(row.get("source"), Mapping) else {}
            article_ids = src.get("article_ids") if isinstance(src.get("article_ids"), list) else []
            paper_id = _paper_id_from_row(row)
            inferred = classify_mhc_allele(mhc)
            pseudo = resolve_allele_pseudosequence(mhc)
            antigen = str(
                values.get("antigen.protein")
                or values.get("antigen.name")
                or row.get("antigen")
                or ""
            ).strip()
            category = str(
                values.get("antigen.category")
                or values.get("antigen.organism")
                or row.get("category")
                or ""
            ).strip()
            t = targets.setdefault(
                tid,
                {
                    "canonical_target_id": tid,
                    "target_id": tid,
                    "peptide_sequence": pep,
                    "mhc_allele": mhc,
                    "norm_mhc_allele": re.sub(r"[^A-Z0-9]", "", mhc.upper()),
                    "mhc_class": str(
                        values.get("mhc.class")
                        or row.get("mhc.class")
                        or row.get("mhc_class")
                        or inferred.mhc_class
                        or "unknown"
                    ).strip(),
                    "mhc_species": str(
                        values.get("mhc.species")
                        or row.get("mhc.species")
                        or row.get("mhc_species")
                        or inferred.species
                        or "unknown"
                    ).strip(),
                    "pseudo_sequence": pseudo.sequence
                    if pseudo
                    else str(row.get("pseudo_sequence") or ""),
                    "antigen": antigen,
                    "category": category,
                    "paper_ids": [],
                },
            )
            if not t["antigen"] and antigen:
                t["antigen"] = antigen
            if not t["category"] and category:
                t["category"] = category
            if paper_id and paper_id not in t["paper_ids"]:
                t["paper_ids"].append(paper_id)

            pub_date = _extract_date_str(src) or _extract_date_str(row)
            p = papers.setdefault(
                paper_id,
                {
                    "paper_id": paper_id,
                    "title": str(src.get("title") or row.get("title") or ""),
                    "published_at": pub_date,
                    "article_ids": [],
                },
            )
            if not p["title"] and src.get("title"):
                p["title"] = str(src["title"])
            if not p["published_at"] and pub_date:
                p["published_at"] = pub_date
            seen_aids = list(p["article_ids"])
            for aid in [paper_id, src.get("doi"), row.get("reference_id"), *article_ids]:
                s = str(aid or "").strip()
                if s and s not in seen_aids:
                    seen_aids.append(s)
            p["article_ids"] = seen_aids
            p["version_count"] = max(int(p.get("version_count") or 1), len(seen_aids))

            raw_authors = src.get("authors") if isinstance(src.get("authors"), list) else []
            for idx, author in enumerate(raw_authors):
                scope = f"{paper_id}#{idx}"
                if isinstance(author, str) and author.strip():
                    name, orcid, affil, email = author.strip(), "", "", ""
                    rid = _slug_researcher_id(name, source_scope=scope)
                elif isinstance(author, Mapping):
                    name = str(author.get("name") or author.get("display_name") or "").strip()
                    if not name:
                        continue
                    orcid = _clean_orcid(author.get("orcid"))
                    affil = str(author.get("affiliation") or "").strip()
                    email = str(author.get("email") or "").strip().lower()
                    rid = str(
                        author.get("researcher_id")
                        or _slug_researcher_id(name, orcid, source_scope=scope)
                    )
                else:
                    continue
                a = authors.setdefault(
                    rid,
                    {
                        "researcher_id": rid,
                        "display_name": name,
                        "email": email or None,
                        "orcid": orcid or None,
                        "affiliation": affil or None,
                        "history_target_ids": [],
                        "paper_ids": [],
                        "chronological_papers": [],
                    },
                )
                for field, val in (("email", email), ("orcid", orcid), ("affiliation", affil)):
                    if val and not a.get(field):
                        a[field] = val
                if tid not in a["history_target_ids"]:
                    a["history_target_ids"].append(tid)
                if paper_id not in a["paper_ids"]:
                    a["paper_ids"].append(paper_id)
                cp = next((c for c in a["chronological_papers"] if c["paper_id"] == paper_id), None)
                if cp is None:
                    a["chronological_papers"].append({"paper_id": paper_id, "target_ids": [tid]})
                elif tid not in cp["target_ids"]:
                    cp["target_ids"].append(tid)

        return targets, authors, papers

    def _merge_entities(
        self,
        existing_targets: dict[str, dict[str, Any]],
        existing_authors: dict[str, dict[str, Any]],
        existing_papers: dict[str, dict[str, Any]],
        new_targets: Mapping[str, Mapping[str, Any]],
        new_authors: Mapping[str, Mapping[str, Any]],
        new_papers: Mapping[str, Mapping[str, Any]],
    ) -> None:
        for tid, item in new_targets.items():
            cur = existing_targets.get(tid, {})
            merged_papers = list(
                dict.fromkeys([*(cur.get("paper_ids") or []), *(item.get("paper_ids") or [])])
            )
            existing_targets[tid] = {**item, **cur, "paper_ids": merged_papers}
        for pid, item in new_papers.items():
            cur = existing_papers.get(pid, {})
            merged_aids = list(
                dict.fromkeys([*(cur.get("article_ids") or []), *(item.get("article_ids") or [])])
            )
            existing_papers[pid] = {
                **item,
                **cur,
                "article_ids": merged_aids,
                "version_count": max(
                    int(cur.get("version_count") or 1),
                    int(item.get("version_count") or 1),
                    len(merged_aids),
                ),
            }
        for rid, item in new_authors.items():
            cur = existing_authors.get(rid)
            if cur is None:
                existing_authors[rid] = dict(item)
                continue
            cur["history_target_ids"] = list(
                dict.fromkeys(
                    [
                        *(cur.get("history_target_ids") or []),
                        *(item.get("history_target_ids") or []),
                    ]
                )
            )
            cur["paper_ids"] = list(
                dict.fromkeys([*(cur.get("paper_ids") or []), *(item.get("paper_ids") or [])])
            )
            cps = {
                str(c["paper_id"]): list(c.get("target_ids") or [])
                for c in (cur.get("chronological_papers") or [])
                if isinstance(c, Mapping) and c.get("paper_id")
            }
            for c in item.get("chronological_papers") or []:
                if isinstance(c, Mapping) and c.get("paper_id"):
                    bucket = cps.setdefault(str(c["paper_id"]), [])
                    for t in c.get("target_ids") or []:
                        if t not in bucket:
                            bucket.append(t)
            cur["chronological_papers"] = [{"paper_id": k, "target_ids": v} for k, v in cps.items()]

    def _check_writer(self, slot: str, producer: str) -> None:
        slot = self._check_slot(slot)
        allowed = SLOT_WRITERS[slot]
        if producer not in allowed:
            raise PermissionError(
                f"producer {producer!r} cannot write slot {slot!r}; allowed={sorted(allowed)}"
            )

    def _ingest_delivery_impl(
        self,
        *,
        release_root: str | Path | None = None,
        curator_run_root: str | Path | None = None,
        seed_pairs_path: str | Path | None = None,
        author_histories_path: str | Path | None = None,
        candidate_targets_path: str | Path | None = None,
        paper_metadata_path: str | Path | None = None,
        producer: str = "curator",
        update_pairs: bool = True,
    ) -> dict[str, Any]:
        """Internal transactional ingest with upfront producer authorization checks."""
        rel_path = Path(release_root).expanduser().resolve() if release_root else None
        cur_path = Path(curator_run_root).expanduser().resolve() if curator_run_root else None
        seed_p = Path(seed_pairs_path).expanduser().resolve() if seed_pairs_path else None
        will_publish_pairs = bool(
            update_pairs
            and (
                rel_path is not None
                or cur_path is not None
                or (seed_p is not None and seed_p.is_file())
            )
        )
        if will_publish_pairs:
            self._check_writer("curated_binding_pairs", producer)
        if (
            author_histories_path
            or candidate_targets_path
            or paper_metadata_path
            or cur_path is not None
            or (seed_p is not None and seed_p.is_file())
        ):
            self._check_writer("researcher_pmhc_profiles", producer)

        with self._exclusive_lock():
            targets_path = self.store_dir / "candidate_targets.json"
            authors_path = self.store_dir / "author_histories.json"
            papers_path = self.store_dir / "paper_metadata.json"
            pairs_path = self.store_dir / "curated_binding_pairs.jsonl"
            audit_path = self.store_dir / "retracted_or_nonpositive_pairs.jsonl"

            existing_targets = {
                str(r.get("canonical_target_id") or r.get("target_id")): dict(r)
                for r in _read_json_or_jsonl(targets_path)
                if r.get("canonical_target_id") or r.get("target_id")
            }
            existing_authors = {
                str(r.get("researcher_id") or r.get("person_id")): dict(r)
                for r in _read_json_or_jsonl(authors_path)
                if r.get("researcher_id") or r.get("person_id")
            }
            existing_papers = {
                str(r.get("paper_id") or r.get("doi")): dict(r)
                for r in _read_json_or_jsonl(papers_path)
                if r.get("paper_id") or r.get("doi")
            }
            existing_pairs = (
                {_pair_key(r): dict(r) for r in _read_json_or_jsonl(pairs_path) if _pair_key(r)}
                if update_pairs
                else {}
            )

            prev_target_ids = set(existing_targets)
            prev_author_snap = {
                rid: (tuple(a.get("history_target_ids") or []), tuple(a.get("paper_ids") or []))
                for rid, a in existing_authors.items()
            }

            added = updated = evicted = 0
            pairs_dirty = False
            audit_events: list[dict[str, Any]] = []

            def apply_pairs(rows: Iterable[Mapping[str, Any]]) -> None:
                nonlocal added, updated, evicted, pairs_dirty
                if not update_pairs:
                    return
                for row in rows:
                    key = _pair_key(row)
                    if not key:
                        continue
                    if is_prediction_record(row):
                        # Predictions/design candidates (top-level or nested) never enter training
                        # or evict real positives, even if mistakenly tagged retracted=True.
                        continue
                    if _is_retracted(row) or is_eviction_record(row):
                        reason = "retracted" if _is_retracted(row) else "nonpositive"
                        if key in existing_pairs:
                            del existing_pairs[key]
                            evicted += 1
                            pairs_dirty = True
                        audit_events.append(
                            {"pair_key": key, "reason": reason, "record": dict(row)}
                        )
                        continue
                    if _is_nonpositive(row):
                        # Non-positive / prediction / unconfirmed rows are excluded from training
                        # without evicting existing experimentally confirmed positives.
                        continue
                    if key in existing_pairs:
                        merged = _merge_pair_sources(existing_pairs[key], dict(row))
                        if existing_pairs[key] != merged:
                            existing_pairs[key] = merged
                            updated += 1
                            pairs_dirty = True
                    else:
                        existing_pairs[key] = dict(row)
                        added += 1
                        pairs_dirty = True

            # 1. Explicit seed metadata files
            if candidate_targets_path and Path(candidate_targets_path).expanduser().is_file():
                for r in _read_json_or_jsonl(Path(candidate_targets_path).expanduser()):
                    tid = str(
                        r.get("canonical_target_id")
                        or r.get("target_key")
                        or r.get("target_id")
                        or ""
                    ).strip()
                    if tid:
                        existing_targets[tid] = {
                            **existing_targets.get(tid, {}),
                            **r,
                            "canonical_target_id": tid,
                        }
            if paper_metadata_path and Path(paper_metadata_path).expanduser().is_file():
                for r in _read_json_or_jsonl(Path(paper_metadata_path).expanduser()):
                    pid = str(r.get("paper_id") or r.get("doi") or "").strip()
                    if pid:
                        existing_papers[pid] = {
                            **existing_papers.get(pid, {}),
                            **r,
                            "paper_id": pid,
                        }
            if author_histories_path and Path(author_histories_path).expanduser().is_file():
                for r in _read_json_or_jsonl(Path(author_histories_path).expanduser()):
                    rid = str(r.get("researcher_id") or r.get("person_id") or "").strip()
                    if rid:
                        cur = existing_authors.get(rid, {})
                        existing_authors[rid] = {
                            **cur,
                            **r,
                            "researcher_id": rid,
                            "display_name": str(
                                r.get("display_name")
                                or r.get("name")
                                or cur.get("display_name")
                                or rid
                            ),
                            "history_target_ids": list(
                                dict.fromkeys(
                                    [
                                        *(cur.get("history_target_ids") or []),
                                        *(r.get("history_target_ids") or []),
                                    ]
                                )
                            ),
                            "paper_ids": list(
                                dict.fromkeys(
                                    [*(cur.get("paper_ids") or []), *(r.get("paper_ids") or [])]
                                )
                            ),
                        }

            # 2. Explicit seed binding pairs
            if update_pairs and seed_p and seed_p.is_file():
                seed_rows = _read_json_or_jsonl(seed_p)
                apply_pairs(seed_rows)
                self._merge_entities(
                    existing_targets,
                    existing_authors,
                    existing_papers,
                    *self._extract_entities(seed_rows),
                )

            # 3. Live Curator run outputs
            if cur_path and cur_path.is_dir():
                pair_files = [
                    cur_path / "delivery" / "trainer" / "eligible_records.jsonl",
                    cur_path / "delivery" / "trainer" / "pairs.jsonl",
                ]
                interest_files = [
                    cur_path / "delivery" / "recommendation" / "interest_records.jsonl",
                ]
                obs_rows: list[dict[str, Any]] = []
                for f in pair_files:
                    rows = _read_json_or_jsonl(f)
                    if rows:
                        apply_pairs(rows)
                        obs_rows.extend(r for r in rows if not _is_nonpositive(r))
                for f in interest_files:
                    rows = _read_json_or_jsonl(f)
                    if rows:
                        obs_rows.extend(rows)
                        for r in rows:
                            if _is_retracted(r) or _is_nonpositive(r):
                                apply_pairs([r])
                catalog_articles: dict[str, dict[str, Any]] = {}
                cat_file = cur_path / "source_catalog.json"
                if cat_file.is_file():
                    try:
                        cat_obj = json.loads(cat_file.read_text(encoding="utf-8"))
                        for art in cat_obj.get("acquisition_articles") or []:
                            if isinstance(art, Mapping):
                                for k in (
                                    art.get("article_id"),
                                    art.get("stable_id"),
                                    art.get("doi"),
                                ):
                                    if k:
                                        catalog_articles[str(k)] = dict(art)
                    except (OSError, json.JSONDecodeError):
                        pass

                filtered = []
                for r in obs_rows:
                    if str(r.get("record_kind") or "").lower() in {
                        "prediction",
                        "design_candidate",
                    }:
                        continue
                    src_d = (
                        dict(r.get("source") or {}) if isinstance(r.get("source"), Mapping) else {}
                    )
                    if not src_d.get("authors"):
                        for aid in src_d.get("article_ids") or ():
                            art_meta = catalog_articles.get(str(aid))
                            if art_meta:
                                if art_meta.get("authors"):
                                    src_d["authors"] = art_meta["authors"]
                                if art_meta.get("title") and not src_d.get("title"):
                                    src_d["title"] = art_meta["title"]
                                if art_meta.get("doi") and not src_d.get("doi"):
                                    doi_val = str(art_meta["doi"])
                                    src_d["doi"] = (
                                        doi_val
                                        if doi_val.lower().startswith("doi:")
                                        else f"doi:{doi_val}"
                                    )
                                break
                    filtered.append({**r, "source": src_d})
                if filtered:
                    self._merge_entities(
                        existing_targets,
                        existing_authors,
                        existing_papers,
                        *self._extract_entities(filtered),
                    )

            # Validate optional release counts.json before mutating live pairs on disk.
            counts_summary: dict[str, Any] = {}
            if will_publish_pairs and rel_path and (rel_path / "counts.json").is_file():
                counts_summary = dict(
                    json.loads((rel_path / "counts.json").read_text(encoding="utf-8")).get("counts")
                    or {}
                )

            if update_pairs:
                if pairs_dirty or not pairs_path.is_file():
                    _write_jsonl(pairs_path, existing_pairs.values())
                if audit_events:
                    existing_audit = _read_json_or_jsonl(audit_path)
                    _write_jsonl(audit_path, [*existing_audit, *audit_events])

            updates: dict[str, Any] = {}
            if will_publish_pairs:
                next_rev = (
                    int(self.read_manifest()["slots"]["curated_binding_pairs"]["revision"]) + 1
                )
                snap_pairs_path = (
                    self.root / "curated_binding_pairs" / f"pairs_rev_{next_rev:04d}.jsonl"
                )
                snap_pairs_path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(pairs_path, snap_pairs_path)
                updates["curated_binding_pairs"] = self.publish_slot(
                    slot="curated_binding_pairs",
                    producer=producer,
                    payload={
                        "release_root": str(rel_path) if rel_path else None,
                        "curator_run_root": str(cur_path) if cur_path else None,
                        "pairs_store_path": str(pairs_path) if pairs_path.is_file() else None,
                        "pairs_snapshot_path": str(snap_pairs_path),
                        "added_pair_count": added,
                        "updated_pair_count": updated,
                        "evicted_pair_count": evicted,
                        "active_pair_count": len(existing_pairs),
                        "profile_counts": counts_summary,
                    },
                    summary={
                        "release_root": str(rel_path) if rel_path else None,
                        "curator_run_root": str(cur_path) if cur_path else None,
                        "added_pair_count": added,
                        "updated_pair_count": updated,
                        "evicted_pair_count": evicted,
                        "active_pair_count": len(existing_pairs),
                    },
                )

            if existing_targets or existing_authors or prev_target_ids or prev_author_snap:
                self._check_writer("researcher_pmhc_profiles", producer)
                existing_authors = _disambiguate_authors(existing_authors, existing_targets)
                for a in existing_authors.values():
                    cps = [
                        dict(c)
                        for c in (a.get("chronological_papers") or [])
                        if isinstance(c, Mapping) and c.get("paper_id")
                    ]
                    if cps:
                        cps.sort(
                            key=lambda c: (
                                *_date_sort_key(
                                    _extract_date_str(existing_papers.get(str(c["paper_id"]), {}))
                                ),
                                str(c["paper_id"]),
                            )
                        )
                        a["chronological_papers"] = cps
                        ordered = [str(c["paper_id"]) for c in cps]
                        for extra in a.get("paper_ids") or []:
                            if str(extra) not in ordered:
                                ordered.append(str(extra))
                        a["paper_ids"] = ordered

                paper_years = {
                    pid: yr
                    for pid, p in existing_papers.items()
                    if (yr := _extract_year(_extract_date_str(p))) is not None
                }
                for pid, yr in paper_years.items():
                    existing_papers[pid]["published_year"] = yr
                max_year = max(paper_years.values()) if paper_years else None

                target_authors: dict[str, set[str]] = {}
                for rid, a in existing_authors.items():
                    for tid in a.get("history_target_ids") or []:
                        target_authors.setdefault(str(tid), set()).add(rid)
                for tid, t in existing_targets.items():
                    pids = [str(p) for p in (t.get("paper_ids") or []) if p]
                    t["author_count"] = max(
                        int(t.get("author_count") or 0), len(target_authors.get(tid, ()))
                    )
                    t["version_count"] = max(
                        int(t.get("version_count") or 0),
                        sum(
                            max(1, int((existing_papers.get(p) or {}).get("version_count") or 1))
                            for p in pids
                        ),
                    )
                    if max_year is not None and pids:
                        t["recent_paper_count"] = sum(
                            1 for p in pids if p in paper_years and paper_years[p] >= max_year - 1
                        )

                atomic_write_json(targets_path, list(existing_targets.values()))
                atomic_write_json(authors_path, list(existing_authors.values()))
                atomic_write_json(papers_path, list(existing_papers.values()))

                added_targets = sorted(set(existing_targets) - prev_target_ids)
                updated_researchers = sorted(
                    rid
                    for rid, a in existing_authors.items()
                    if prev_author_snap.get(rid)
                    != (tuple(a.get("history_target_ids") or []), tuple(a.get("paper_ids") or []))
                )
                updates["researcher_pmhc_profiles"] = self.publish_slot(
                    slot="researcher_pmhc_profiles",
                    producer=producer,
                    payload={
                        "author_histories_path": str(authors_path),
                        "candidate_targets_path": str(targets_path),
                        "paper_metadata_path": str(papers_path),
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
        """Merge Curator delivery JSONL files or explicit seed files into the shared store."""
        return self._ingest_delivery_impl(
            release_root=release_root,
            curator_run_root=curator_run_root,
            seed_pairs_path=seed_pairs_path,
            author_histories_path=author_histories_path,
            candidate_targets_path=candidate_targets_path,
            paper_metadata_path=paper_metadata_path,
            producer=producer,
            update_pairs=True,
        )

    def ingest_researcher_profiles(
        self,
        *,
        curator_run_root: str | Path | None = None,
        author_histories_path: str | Path | None = None,
        candidate_targets_path: str | Path | None = None,
        paper_metadata_path: str | Path | None = None,
        producer: str = "recommender",
    ) -> dict[str, Any]:
        """Extract and publish only ``researcher_pmhc_profiles`` without mutating ``curated_binding_pairs``."""
        return self._ingest_delivery_impl(
            curator_run_root=curator_run_root,
            author_histories_path=author_histories_path,
            candidate_targets_path=candidate_targets_path,
            paper_metadata_path=paper_metadata_path,
            producer=producer,
            update_pairs=False,
        )

    def read_feedback_events(self) -> list[dict[str, Any]]:
        return _read_json_or_jsonl(self.feedback_path)

    def append_feedback_event(self, event: Mapping[str, Any]) -> dict[str, Any]:
        with self._exclusive_lock():
            entry = dict(event)
            entry.setdefault("recorded_at_utc", _utc_now())
            events = self.read_feedback_events()
            events.append(entry)
            _write_jsonl(self.feedback_path, events)
            return entry

    def read_delivery_outbox(self) -> dict[str, dict[str, Any]]:
        if not self.outbox_path.is_file():
            return {}
        data = json.loads(self.outbox_path.read_text(encoding="utf-8"))
        return (
            {str(k): dict(v) for k, v in data.items() if isinstance(v, Mapping)}
            if isinstance(data, dict)
            else {}
        )

    def upsert_delivery_outbox(self, key: str, record: Mapping[str, Any]) -> dict[str, Any]:
        with self._exclusive_lock():
            outbox = self.read_delivery_outbox()
            saved = dict(record)
            saved.setdefault("updated_at_utc", _utc_now())
            outbox[str(key)] = saved
            atomic_write_json(self.outbox_path, outbox)
            return saved

    def read_pairs_store(self, *, revision: int | None = None) -> list[dict[str, Any]]:
        if revision is not None:
            slot = self.read_slot("curated_binding_pairs", revision=revision)
            snap = ((slot.get("payload") or {}).get("data") or {}).get("pairs_snapshot_path")
            return _read_json_or_jsonl(Path(str(snap))) if snap else []
        return _read_json_or_jsonl(self.store_dir / "curated_binding_pairs.jsonl")
