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

import contextlib
import datetime as dt
import fcntl
import hashlib
import json
import os
import re
import shutil
import threading
import uuid
from collections.abc import Iterable, Iterator, Mapping
from pathlib import Path
from typing import Any

from core_engine.adapters.mhc_taxonomy import classify_mhc_allele
from core_engine.trainer.mhc_pseudosequence import resolve_allele_pseudosequence

_THREAD_LOCKS_GUARD = threading.Lock()
_THREAD_LOCKS: dict[Path, threading.RLock] = {}
_LOCK_DEPTH_LOCAL = threading.local()
_MAX_SNAPSHOT_BLOB_BYTES = 128 * 1024 * 1024  # 128 MiB cap to avoid duplicating huge .pt weights
_SKIP_SNAPSHOT_SUFFIXES = frozenset({".pt", ".pth", ".ckpt", ".safetensors", ".bin"})


def _get_thread_rlock(lock_path: Path) -> threading.RLock:
    with _THREAD_LOCKS_GUARD:
        lock = _THREAD_LOCKS.get(lock_path)
        if lock is None:
            lock = threading.RLock()
            _THREAD_LOCKS[lock_path] = lock
        return lock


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


def atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        handle.write(content)
        handle.flush()
        os.fsync(handle.fileno())
    tmp.replace(path)


def atomic_write_json(path: Path, payload: Any) -> None:
    text = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True, default=str) + "\n"
    atomic_write_text(path, text)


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


def _extract_year_int(raw: Any) -> int | None:
    m = re.match(r"^(\d{4})", str(raw or "").strip())
    if not m:
        return None
    yr = int(m.group(1))
    return yr if 1900 <= yr <= 2100 else None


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


def _biological_pair_signature(row: Mapping[str, Any]) -> str:
    """Stable study-level biological pair identity `(paper_key|peptide|norm_mhc|cdr3a|cdr3b)`."""
    values = row.get("values") if isinstance(row.get("values"), Mapping) else row
    src = row.get("source") if isinstance(row.get("source"), Mapping) else {}
    pep = (
        str(
            values.get("antigen.epitope")
            or row.get("antigen.epitope")
            or values.get("peptide")
            or row.get("peptide")
            or row.get("pep")
            or row.get("peptide_sequence")
            or ""
        )
        .strip()
        .upper()
    )
    mhc_raw = str(
        values.get("mhc.allele")
        or row.get("mhc.allele")
        or values.get("mhc_allele")
        or row.get("mhc_allele")
        or row.get("hla.allele")
        or values.get("mhc.raw")
        or ""
    ).strip()
    norm_mhc = re.sub(r"[^A-Z0-9]", "", mhc_raw.upper())
    c3a = (
        str(values.get("alpha.cdr3") or row.get("alpha.cdr3") or row.get("cdr3a") or "")
        .strip()
        .upper()
    )
    c3b = (
        str(
            values.get("beta.cdr3")
            or row.get("beta.cdr3")
            or row.get("cdr3b")
            or row.get("beta")
            or ""
        )
        .strip()
        .upper()
    )
    ab = str(row.get("cdr3_ab") or row.get("ab") or values.get("ab") or "").strip().upper()
    if ab and "/" in ab and ab.count("/") == 1:
        pa, pb = ab.split("/", 1)
        c3a = c3a or pa
        c3b = c3b or pb
    if not (pep and norm_mhc and c3b):
        return ""
    article_ids = src.get("article_ids") if isinstance(src.get("article_ids"), list) else []
    paper_raw = (
        str(
            row.get("reference_id")
            or src.get("doi")
            or row.get("source_doi")
            or row.get("paper_id")
            or (article_ids[0] if article_ids else "")
            or ""
        )
        .strip()
        .lower()
    )
    if paper_raw.startswith("doi:"):
        paper_raw = paper_raw[4:].strip()
    return f"{paper_raw}|{pep}|{norm_mhc}|{c3a}|{c3b}"


_NONPOSITIVE_STATUSES = frozenset(
    {
        "negative",
        "strict_negative",
        "experimental_negative",
        "retracted",
        "withdrawn",
        "inconclusive",
        "unbound",
        "non_binder",
        "contradicted",
        "unverified",
    }
)


def _is_retracted_record(row: Mapping[str, Any]) -> bool:
    if row.get("retracted") is True or row.get("withdrawn") is True:
        return True
    src = row.get("source") if isinstance(row.get("source"), Mapping) else {}
    if src.get("retracted") is True or src.get("withdrawn") is True:
        return True
    values = row.get("values") if isinstance(row.get("values"), Mapping) else row
    status = (
        str(row.get("association_status") or values.get("association_status") or "").strip().lower()
    )
    return status in {"retracted", "withdrawn"}


def _classify_pair_disposition(row: Mapping[str, Any]) -> str:
    """Return 'evict' for negative/retracted/contradicted rows, 'positive' otherwise."""
    if _is_retracted_record(row):
        return "evict"
    values = row.get("values") if isinstance(row.get("values"), Mapping) else row
    status = (
        str(row.get("association_status") or values.get("association_status") or "").strip().lower()
    )
    if status in _NONPOSITIVE_STATUSES:
        return "evict"
    support = row.get("record_support") if isinstance(row.get("record_support"), Mapping) else {}
    if str(support.get("status") or "").strip().lower() == "contradicted":
        return "evict"
    lbl = values.get("label") if "label" in values else row.get("label")
    if lbl is False or lbl in {0, "0", -1, "-1"}:
        return "evict"
    if isinstance(lbl, str) and lbl.strip().lower() in {"false", "negative", "neg", "0", "-1"}:
        return "evict"
    return "positive"


def _reconcile_pair_records(
    existing_pairs: dict[str, dict[str, Any]],
    incoming_rows: Iterable[Mapping[str, Any]],
    *,
    allow_insert_positive: bool,
    conflicted_ids: set[str] | None = None,
) -> tuple[int, int, int, list[dict[str, Any]]]:
    """Upsert positive pairs and evict records flipped to negative, retracted, or conflicted."""
    sig_to_oids: dict[str, set[str]] = {}
    for e_oid, e_rec in existing_pairs.items():
        e_sig = _biological_pair_signature(e_rec)
        if e_sig:
            sig_to_oids.setdefault(e_sig, set()).add(e_oid)

    added = 0
    updated = 0
    evicted = 0
    audit_events: list[dict[str, Any]] = []

    if conflicted_ids:
        for cid in sorted(conflicted_ids):
            old_c = existing_pairs.pop(cid, None)
            if old_c is not None:
                evicted += 1
                old_sig = _biological_pair_signature(old_c)
                if old_sig and old_sig in sig_to_oids:
                    sig_to_oids[old_sig].discard(cid)
                audit_events.append(
                    {
                        "recorded_at_utc": _utc_now(),
                        "observation_id": cid,
                        "action": "evicted_conflicted_pair",
                        "previous_record": old_c,
                    }
                )

    for prow in incoming_rows:
        oid = _pair_record_key(prow)
        bio_sig = _biological_pair_signature(prow)
        matched_oids: set[str] = set()
        if oid and oid in existing_pairs:
            matched_oids.add(oid)
        if bio_sig and bio_sig in sig_to_oids:
            matched_oids |= set(sig_to_oids[bio_sig])

        disp = _classify_pair_disposition(prow)
        if oid and conflicted_ids and oid in conflicted_ids:
            disp = "evict"

        if disp == "evict":
            if matched_oids:
                for m_oid in sorted(matched_oids):
                    old_rec = existing_pairs.pop(m_oid, None)
                    if old_rec is not None:
                        evicted += 1
                        old_sig = _biological_pair_signature(old_rec)
                        if old_sig and old_sig in sig_to_oids:
                            sig_to_oids[old_sig].discard(m_oid)
                        audit_events.append(
                            {
                                "recorded_at_utc": _utc_now(),
                                "observation_id": m_oid,
                                "action": "evicted_nonpositive_or_retracted_pair",
                                "incoming_record": dict(prow),
                                "previous_record": old_rec,
                            }
                        )
            elif allow_insert_positive and oid:
                audit_events.append(
                    {
                        "recorded_at_utc": _utc_now(),
                        "observation_id": oid,
                        "action": "rejected_nonpositive_pair",
                        "incoming_record": dict(prow),
                    }
                )
            continue

        if allow_insert_positive and disp == "positive" and oid:
            saved_row = dict(prow)
            saved_row.setdefault("observation_id", oid)
            if matched_oids:
                prior_rec = existing_pairs.get(oid)
                for m_oid in sorted(matched_oids):
                    if m_oid != oid:
                        old_dup = existing_pairs.pop(m_oid, None)
                        if old_dup is not None:
                            prior_rec = prior_rec or old_dup
                            old_sig = _biological_pair_signature(old_dup)
                            if old_sig and old_sig in sig_to_oids:
                                sig_to_oids[old_sig].discard(m_oid)
                if prior_rec != saved_row:
                    updated += 1
                existing_pairs[oid] = saved_row
            else:
                existing_pairs[oid] = saved_row
                added += 1
            if bio_sig:
                sig_to_oids.setdefault(bio_sig, set()).add(oid)

    return added, updated, evicted, audit_events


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
        self.blobs_dir = self.root / "blobs"
        self.manifest_path = self.root / "shared_repository.json"
        self._lock_path = self.root / ".workspace.lock"
        self._ensure_initialized()

    @contextlib.contextmanager
    def _exclusive_lock(self) -> Iterator[None]:
        """Reentrant cross-process (`flock`) + cross-thread (`RLock`) exclusive lock."""
        self.root.mkdir(parents=True, exist_ok=True)
        depths: dict[Path, tuple[int, Any]] = getattr(_LOCK_DEPTH_LOCAL, "depths", None) or {}
        _LOCK_DEPTH_LOCAL.depths = depths
        cur_depth, cur_fh = depths.get(self._lock_path, (0, None))
        if cur_depth > 0:
            depths[self._lock_path] = (cur_depth + 1, cur_fh)
            try:
                yield
            finally:
                d_now, fh_now = depths[self._lock_path]
                depths[self._lock_path] = (d_now - 1, fh_now)
            return

        t_lock = _get_thread_rlock(self._lock_path)
        t_lock.acquire()
        fh = None
        try:
            fh = self._lock_path.open("a+", encoding="utf-8")
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
            depths[self._lock_path] = (1, fh)
            yield
        finally:
            depths.pop(self._lock_path, None)
            if fh is not None:
                with contextlib.suppress(OSError):
                    fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
                with contextlib.suppress(OSError):
                    fh.close()
            t_lock.release()

    def _ensure_initialized(self) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        self.store_dir.mkdir(parents=True, exist_ok=True)
        self.blobs_dir.mkdir(parents=True, exist_ok=True)
        for slot in SHARED_SLOTS:
            (self.root / slot).mkdir(parents=True, exist_ok=True)
        if not self.manifest_path.exists():
            with self._exclusive_lock():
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

    def _freeze_file_blob(self, src_path: Path) -> tuple[Path, str]:
        """Copy `src_path` into a content-addressed immutable blob if not already stored."""
        self.blobs_dir.mkdir(parents=True, exist_ok=True)
        hasher = hashlib.sha256()
        with src_path.open("rb") as handle:
            while True:
                chunk = handle.read(1024 * 1024)
                if not chunk:
                    break
                hasher.update(chunk)
        digest = hasher.hexdigest()
        safe_name = re.sub(r"[^A-Za-z0-9._-]", "_", src_path.name)
        blob_path = self.blobs_dir / f"{digest[:24]}__{safe_name}"
        if not blob_path.is_file():
            tmp = self.blobs_dir / f".{blob_path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"
            shutil.copyfile(src_path, tmp)
            with tmp.open("rb") as fh:
                os.fsync(fh.fileno())
            tmp.replace(blob_path)
        return blob_path, digest

    def _snapshot_payload(
        self, payload: Mapping[str, Any]
    ) -> tuple[dict[str, Any], dict[str, dict[str, str]]]:
        snapshot_data = dict(payload)
        digests: dict[str, dict[str, str]] = {}
        for key, val in payload.items():
            if not isinstance(key, str) or not isinstance(val, (str, Path)):
                continue
            if not (key.endswith("_path") or key in {"embeddings_or_scores_path"}):
                continue
            raw_str = str(val).strip()
            if not raw_str:
                continue
            cand = Path(raw_str).expanduser()
            if not cand.is_file():
                continue
            resolved = cand.resolve()
            if resolved.suffix.lower() in _SKIP_SNAPSHOT_SUFFIXES:
                continue
            try:
                size_bytes = resolved.stat().st_size
            except OSError:
                continue
            if size_bytes > _MAX_SNAPSHOT_BLOB_BYTES:
                continue
            blob_path, digest = self._freeze_file_blob(resolved)
            snapshot_data[key] = str(blob_path)
            digests[key] = {
                "sha256": digest,
                "blob_path": str(blob_path),
                "source_path": str(resolved),
            }
        return snapshot_data, digests

    def read_manifest(self) -> dict[str, Any]:
        payload = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict) or payload.get("schema_version") != self.SCHEMA_VERSION:
            raise ValueError(f"invalid shared repository manifest: {self.manifest_path}")
        return payload

    def read_slot(self, slot: str, *, revision: int | None = None) -> dict[str, Any]:
        slot = resolve_slot_name(slot)
        if slot not in SHARED_SLOTS:
            raise ValueError(f"unsupported shared repository slot: {slot!r}")
        if revision is not None:
            rev_num = int(revision)
            if rev_num < 1:
                raise ValueError(f"slot revision must be >= 1, got {revision!r}")
            rev_path = self.root / slot / f"rev_{rev_num:04d}.json"
            if not rev_path.is_file():
                raise KeyError(f"slot {slot!r} has no revision {rev_num} (missing {rev_path.name})")
            rev_record = json.loads(rev_path.read_text(encoding="utf-8"))
            return {
                "revision": rev_num,
                "status": "ready",
                "producer": rev_record.get("producer"),
                "updated_at_utc": rev_record.get("published_at_utc"),
                "artifact_path": str(rev_path),
                "summary": dict(rev_record.get("summary") or {}),
                "payload": rev_record,
            }
        manifest = self.read_manifest()
        entry = dict(manifest["slots"][slot])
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
        with self._exclusive_lock():
            manifest = self.read_manifest()
            revision = int(manifest["slots"][slot]["revision"]) + 1
            now = _utc_now()
            snapshot_data, artifact_digests = self._snapshot_payload(payload)
            slot_file = self.root / slot / f"rev_{revision:04d}.json"
            record = {
                "slot": slot,
                "revision": revision,
                "producer": producer,
                "published_at_utc": now,
                "summary": dict(summary),
                "data": snapshot_data,
                "working_data": dict(payload),
                "artifact_digests": artifact_digests,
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
            if _is_retracted_record(row):
                continue
            values = row.get("values") if isinstance(row.get("values"), Mapping) else row
            pep = (
                str(
                    values.get("antigen.epitope")
                    or row.get("antigen.epitope")
                    or values.get("peptide")
                    or row.get("peptide")
                    or row.get("pep")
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
                or row.get("hla.allele")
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
                or row.get("source_doi")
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
                        "article_ids": [],
                    },
                )
                if not p_entry.get("title") and src.get("title"):
                    p_entry["title"] = str(src["title"])
                if not p_entry.get("published_at") and pub_date:
                    p_entry["published_at"] = pub_date
                seen_aids = list(p_entry.get("article_ids") or [])
                for aid_val in [paper_id, src.get("doi"), row.get("reference_id"), *article_ids]:
                    s_aid = str(aid_val or "").strip()
                    if s_aid and s_aid not in seen_aids:
                        seen_aids.append(s_aid)
                p_entry["article_ids"] = seen_aids
                p_entry["version_count"] = max(
                    int(p_entry.get("version_count") or 1), len(seen_aids)
                )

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
        with self._exclusive_lock():
            targets_store_path = self.store_dir / "candidate_targets.json"
            authors_store_path = self.store_dir / "author_histories.json"
            papers_store_path = self.store_dir / "paper_metadata.json"
            pairs_store_path = self.store_dir / "curated_binding_pairs.jsonl"
            audit_store_path = self.store_dir / "retracted_or_nonpositive_pairs.jsonl"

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
            existing_pairs = {
                _pair_record_key(r): dict(r)
                for r in _read_json_or_jsonl(pairs_store_path)
                if _pair_record_key(r)
            }

            prev_target_ids = set(existing_targets)
            prev_author_snapshot = {
                rid: (tuple(a.get("history_target_ids") or []), tuple(a.get("paper_ids") or []))
                for rid, a in existing_authors.items()
            }

            retracted_paper_ids: set[str] = set()
            added_pair_count = 0
            updated_pair_count = 0
            evicted_pair_count = 0
            pair_store_dirty = False
            audit_events_batch: list[dict[str, Any]] = []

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
                            row.get("paper_ids")
                            or row.get("candidate_target_evidence_paper_ids")
                            or []
                        )
                        if p
                    ]
                    merged["paper_ids"] = list(dict.fromkeys([*prev_papers, *new_papers]))
                    existing_targets[tid] = merged

            if paper_metadata_path and Path(paper_metadata_path).expanduser().is_file():
                for row in _read_json_or_jsonl(Path(paper_metadata_path).expanduser()):
                    pid = str(row.get("paper_id") or row.get("doi") or "").strip()
                    if not pid:
                        continue
                    if row.get("retracted") is True or row.get("withdrawn") is True:
                        retracted_paper_ids.add(pid)
                    merged_p = dict(existing_papers.get(pid, {}))
                    merged_p.update(row)
                    merged_p["paper_id"] = pid
                    aids = list(
                        dict.fromkeys(
                            [
                                str(x).strip()
                                for x in [
                                    *(merged_p.get("article_ids") or []),
                                    *(row.get("article_ids") or []),
                                    pid,
                                    row.get("doi"),
                                    row.get("pmid"),
                                    row.get("pmcid"),
                                    row.get("preprint_doi"),
                                ]
                                if str(x or "").strip()
                            ]
                        )
                    )
                    merged_p["article_ids"] = aids
                    merged_p["version_count"] = max(
                        int(row.get("version_count") or merged_p.get("version_count") or 1),
                        len(aids),
                    )
                    existing_papers[pid] = merged_p

            if author_histories_path and Path(author_histories_path).expanduser().is_file():
                for row in _read_json_or_jsonl(Path(author_histories_path).expanduser()):
                    rid = str(row.get("researcher_id") or row.get("person_id") or "").strip()
                    if not rid:
                        continue
                    hist_block = (
                        row.get("history") if isinstance(row.get("history"), Mapping) else row
                    )
                    merged_a = dict(existing_authors.get(rid, {}))
                    prev_tids = list(merged_a.get("history_target_ids") or [])
                    prev_pids = list(merged_a.get("paper_ids") or [])
                    inc_tids = [
                        str(t)
                        for t in (
                            hist_block.get("history_target_ids")
                            or hist_block.get("target_ids")
                            or []
                        )
                        if t
                    ]
                    inc_pids = [
                        str(p)
                        for p in (hist_block.get("paper_ids") or row.get("paper_ids") or [])
                        if p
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

            # 1b. Merge explicit seed binding pairs (JSON/JSONL) when supplied
            seed_p = Path(seed_pairs_path).expanduser().resolve() if seed_pairs_path else None
            if seed_p and seed_p.is_file():
                seed_rows = _read_json_or_jsonl(seed_p)
                if seed_rows:
                    for srow in seed_rows:
                        if _is_retracted_record(srow):
                            s_src = (
                                srow.get("source")
                                if isinstance(srow.get("source"), Mapping)
                                else {}
                            )
                            r_pid = str(
                                srow.get("reference_id")
                                or s_src.get("doi")
                                or srow.get("source_doi")
                                or srow.get("paper_id")
                                or ""
                            ).strip()
                            if r_pid:
                                retracted_paper_ids.add(r_pid)
                    s_add, s_upd, s_ev, s_aud = _reconcile_pair_records(
                        existing_pairs,
                        seed_rows,
                        allow_insert_positive=True,
                    )
                    added_pair_count += s_add
                    updated_pair_count += s_upd
                    evicted_pair_count += s_ev
                    audit_events_batch.extend(s_aud)
                    pair_store_dirty = True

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
                conflicted_ids: set[str] = set()
                for cfile in (
                    cur_path / "verification" / "conflicts.jsonl",
                    cur_path / "normalization" / "conflicts.jsonl",
                    cur_path / "conflicts.jsonl",
                ):
                    if cfile.is_file():
                        for crow in _read_json_or_jsonl(cfile):
                            if crow.get("kind") in {
                                "outcome_disagreement",
                                "duplicate_disagreement",
                                "intra_group_inconsistent",
                            }:
                                for crid in crow.get("records") or crow.get("record_ids") or []:
                                    if str(crid).strip():
                                        conflicted_ids.add(str(crid).strip())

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
                                for k in (
                                    art.get("article_id"),
                                    art.get("stable_id"),
                                    art.get("doi"),
                                ):
                                    if k:
                                        catalog_articles[str(k)] = dict(art)
                    except (OSError, json.JSONDecodeError):
                        pass

                obs_rows: list[dict[str, Any]] = []
                norm_rows_for_eviction: list[dict[str, Any]] = []
                for ofile in obs_files:
                    if ofile.is_file():
                        is_norm_file = ofile.parent.name == "normalization"
                        for r in _read_json_or_jsonl(ofile):
                            if _is_retracted_record(r):
                                r_src = (
                                    r.get("source") if isinstance(r.get("source"), Mapping) else {}
                                )
                                r_pid = str(
                                    r.get("reference_id")
                                    or r_src.get("doi")
                                    or r.get("paper_id")
                                    or ""
                                ).strip()
                                if r_pid:
                                    retracted_paper_ids.add(r_pid)
                            if is_norm_file:
                                norm_rows_for_eviction.append(r)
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
                                                if not str(art_meta["doi"])
                                                .lower()
                                                .startswith("doi:")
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
                        cur_p = existing_papers.get(pid, {})
                        merged_aids = list(
                            dict.fromkeys(
                                [
                                    *(cur_p.get("article_ids") or []),
                                    *(item.get("article_ids") or []),
                                ]
                            )
                        )
                        ver_c = max(
                            int(cur_p.get("version_count") or 1),
                            int(item.get("version_count") or 1),
                            len(merged_aids),
                        )
                        existing_papers[pid] = {
                            **item,
                            **cur_p,
                            "article_ids": merged_aids,
                            "version_count": ver_c,
                        }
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

                if incoming_pair_rows or norm_rows_for_eviction or conflicted_ids:
                    c_add, c_upd, c_ev, c_aud = _reconcile_pair_records(
                        existing_pairs,
                        incoming_pair_rows,
                        allow_insert_positive=True,
                        conflicted_ids=conflicted_ids,
                    )
                    added_pair_count += c_add
                    updated_pair_count += c_upd
                    evicted_pair_count += c_ev
                    audit_events_batch.extend(c_aud)

                    if norm_rows_for_eviction:
                        _, _, n_ev, n_aud = _reconcile_pair_records(
                            existing_pairs,
                            norm_rows_for_eviction,
                            allow_insert_positive=False,
                            conflicted_ids=conflicted_ids,
                        )
                        evicted_pair_count += n_ev
                        audit_events_batch.extend(n_aud)
                    pair_store_dirty = True

            if retracted_paper_ids:
                for e_oid in list(existing_pairs.keys()):
                    e_row = existing_pairs[e_oid]
                    e_src = e_row.get("source") if isinstance(e_row.get("source"), Mapping) else {}
                    e_pid = str(
                        e_row.get("reference_id")
                        or e_src.get("doi")
                        or e_row.get("source_doi")
                        or e_row.get("paper_id")
                        or ""
                    ).strip()
                    if e_pid and e_pid in retracted_paper_ids:
                        old_r = existing_pairs.pop(e_oid)
                        evicted_pair_count += 1
                        pair_store_dirty = True
                        audit_events_batch.append(
                            {
                                "recorded_at_utc": _utc_now(),
                                "observation_id": e_oid,
                                "action": "evicted_retracted_paper_pair",
                                "paper_id": e_pid,
                                "previous_record": old_r,
                            }
                        )
                for tid in list(existing_targets.keys()):
                    t_item = existing_targets[tid]
                    orig_pids = [str(p) for p in (t_item.get("paper_ids") or []) if p]
                    kept_pids = [p for p in orig_pids if p not in retracted_paper_ids]
                    t_item["paper_ids"] = kept_pids
                    if orig_pids and not kept_pids:
                        existing_targets.pop(tid, None)
                for rid in list(existing_authors.keys()):
                    a_item = existing_authors[rid]
                    a_item["paper_ids"] = [
                        str(p)
                        for p in (a_item.get("paper_ids") or [])
                        if str(p) not in retracted_paper_ids
                    ]
                    kept_cps = [
                        cp
                        for cp in (a_item.get("chronological_papers") or [])
                        if isinstance(cp, Mapping)
                        and str(cp.get("paper_id") or "") not in retracted_paper_ids
                    ]
                    a_item["chronological_papers"] = kept_cps
                    if kept_cps:
                        valid_tids = {
                            str(t)
                            for cp in kept_cps
                            for t in (cp.get("target_ids") or [])
                            if str(t) in existing_targets
                        }
                        a_item["history_target_ids"] = [
                            t for t in (a_item.get("history_target_ids") or []) if t in valid_tids
                        ]
                    else:
                        a_item["history_target_ids"] = [
                            t
                            for t in (a_item.get("history_target_ids") or [])
                            if t in existing_targets
                        ]

            if pair_store_dirty or pairs_store_path.is_file():
                if pair_store_dirty:
                    atomic_write_text(
                        pairs_store_path,
                        "".join(
                            json.dumps(v, ensure_ascii=False, sort_keys=True) + "\n"
                            for v in existing_pairs.values()
                        ),
                    )
            if audit_events_batch:
                audit_store_path.parent.mkdir(parents=True, exist_ok=True)
                with audit_store_path.open("a", encoding="utf-8") as handle:
                    for ev in audit_events_batch:
                        handle.write(json.dumps(ev, ensure_ascii=False, sort_keys=True) + "\n")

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
                        "updated_pair_count": updated_pair_count,
                        "evicted_pair_count": evicted_pair_count,
                        "active_pair_count": len(existing_pairs),
                        "profile_counts": counts_summary,
                    },
                    summary={
                        "release_root": str(rel_path) if rel_path else None,
                        "curator_run_root": str(cur_path) if cur_path else None,
                        "added_pair_count": added_pair_count,
                        "updated_pair_count": updated_pair_count,
                        "evicted_pair_count": evicted_pair_count,
                        "active_pair_count": len(existing_pairs),
                        "profile_count": len(counts_summary),
                    },
                )

            if existing_targets or existing_authors or prev_target_ids or prev_author_snapshot:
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

                # Enrich papers & targets with author_count, version_count, and recent_paper_count
                paper_years: dict[str, int] = {}
                for pid, p_item in existing_papers.items():
                    yr = _extract_year_int(_extract_date_str(p_item))
                    if yr is not None:
                        p_item["published_year"] = yr
                        paper_years[pid] = yr
                max_corpus_year = max(paper_years.values()) if paper_years else None

                target_authors_map: dict[str, set[str]] = {}
                for rid, a_item in existing_authors.items():
                    for tid in a_item.get("history_target_ids") or []:
                        target_authors_map.setdefault(str(tid), set()).add(rid)

                for tid, t_item in existing_targets.items():
                    pids = [str(p) for p in (t_item.get("paper_ids") or []) if p]
                    t_item["author_count"] = max(
                        int(t_item.get("author_count") or 0),
                        len(target_authors_map.get(tid, set())),
                    )
                    ver_sum = sum(
                        max(1, int((existing_papers.get(p) or {}).get("version_count") or 1))
                        for p in pids
                    )
                    t_item["version_count"] = max(int(t_item.get("version_count") or 0), ver_sum)
                    if max_corpus_year is not None and pids:
                        recent_cnt = sum(
                            1
                            for p in pids
                            if paper_years.get(p) is not None
                            and paper_years[p] >= max_corpus_year - 1
                        )
                        t_item["recent_paper_count"] = recent_cnt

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
        with self._exclusive_lock():
            record = {
                "recorded_at_utc": _utc_now(),
                **dict(event),
            }
            path = self.store_dir / "feedback_events.jsonl"
            with path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
                handle.flush()
                os.fsync(handle.fileno())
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
        with self._exclusive_lock():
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

    def read_pairs_store(self, *, revision: int | None = None) -> list[dict[str, Any]]:
        if revision is not None:
            slot_entry = self.read_slot("curated_binding_pairs", revision=revision)
            data = ((slot_entry.get("payload") or {}).get("data")) or {}
            snap_path = data.get("pairs_store_path")
            if not snap_path:
                return []
            return _read_json_or_jsonl(Path(str(snap_path)))
        return _read_json_or_jsonl(self.store_dir / "curated_binding_pairs.jsonl")


SharedRepository = SharedWorkspace
