"""Paper-level conditional set prediction with absorbing-mask discrete flow."""

from __future__ import annotations
from dataclasses import dataclass
from collections import OrderedDict
import math
import json
import time
from typing import Mapping
from pathlib import Path
import random
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

MASK, EMPTY, PAD = -1, -2, -3
DEFAULT_SLOTS = 32
STATIC_BIO_FEATURE_NAMES = (
    "mhc_class_i",
    "mhc_class_ii",
    "mhc_class_unknown",
    "mhc_species_human",
    "mhc_species_nonhuman",
    "mhc_species_unknown",
)
QUERY_BIO_FIELDS = ("mhc_class", "mhc_species", "mhc_allele", "antigen", "category")
QUERY_BIO_FEATURE_NAMES = (
    "mhc_class_match",
    "mhc_class_candidate_known",
    "mhc_species_match",
    "mhc_species_candidate_known",
    "mhc_allele_match",
    "mhc_allele_candidate_known",
    "antigen_match",
    "antigen_candidate_known",
    "category_match",
    "category_candidate_known",
    "history_annotation_coverage",
    "history_annotation_missing",
    "candidate_annotation_coverage",
    "candidate_annotation_missing",
)


def _row(r):
    if isinstance(r, Mapping):
        return dict(r)
    return dict(vars(r))


def _paper_month_or_none(paper):
    """Return a known month, or None for explicitly/missing unknown date precision."""
    if str(paper.get("date_precision", "")).strip().casefold() == "unknown":
        return None
    value = paper.get("month")
    if value in (None, ""):
        return None
    return _month(value)


def _month(x):
    if x is None or x == "":
        raise ValueError("month is required")
    if isinstance(x, (int, np.integer)):
        return int(x)
    try:
        y, m = map(int, str(x)[:7].split("-"))
        if not 1 <= m <= 12:
            raise ValueError
        return y * 12 + m
    except Exception as e:
        raise ValueError(f"invalid month {x!r}; expected YYYY-MM") from e


def _matrix(x):
    a = np.asarray(x, dtype=np.float32)
    if a.ndim != 2 or not a.shape[0] or not a.shape[1] or not np.isfinite(a).all():
        raise ValueError("embedding matrix must be finite non-empty [items, dim]")
    norms = np.linalg.norm(a, axis=1)
    if np.any(norms <= 1e-12):
        raise ValueError("zero candidate embedding")
    return np.asarray(a / norms[:, None], dtype=np.float32)


def prepare_training_chunks(
    records, *, max_slots=DEFAULT_SLOTS, seed=17, epoch=0, single_target=False
):
    """Shuffle/partition all positives each epoch; divide paper weight by chunk count."""
    if max_slots < 1:
        raise ValueError("max_slots must be positive")
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), int(epoch)]))
    out = []
    for raw in records:
        r = _row(raw)
        pos = list(map(int, r.get("positive_indices", ())))
        if not pos:
            continue
        if len(pos) != len(set(pos)):
            raise ValueError(f"duplicate targets: {r.get('query_id')}")
        if set(pos) & set(map(int, r.get("history_item_indices", ()))):
            raise ValueError(f"history/positive overlap: {r.get('query_id')}")
        overflow = len(pos) > max_slots
        if single_target:
            chunks = [[int(i)] for i in rng.permutation(pos)]
        elif overflow:
            shuffled = rng.permutation(pos).tolist()
            chunks = [shuffled[i : i + max_slots] for i in range(0, len(shuffled), max_slots)]
        else:
            chunks = [pos]
        weight = float(r.get("source_weight", 1.0))
        if not math.isfinite(weight) or weight < 0:
            raise ValueError("invalid source_weight")
        for chunk in chunks:
            fraction = len(chunk) / len(pos)
            row = dict(r)
            row["positive_indices"] = tuple(map(int, chunk))
            # Overflow chunks are source-preserving target subsets, not new papers.
            # Weight by target fraction so each observed target receives the same
            # source-level contribution; ordinary <=32 sets retain real EMPTY slots.
            row["source_weight"] = weight * fraction if (overflow or single_target) else weight
            row["target_chunk_fraction"] = fraction
            row["target_full_positive_count"] = len(pos)
            row["target_overflow_chunk"] = overflow
            row["target_chunk_count"] = len(chunks)
            out.append(row)
    return out


@dataclass
class DirectionBatch:
    paper_tokens: torch.Tensor
    paper_item_tokens: torch.Tensor
    paper_item_bio_tokens: torch.Tensor
    paper_item_padding: torch.Tensor
    paper_age_months: torch.Tensor
    paper_time_known: torch.Tensor
    paper_padding: torch.Tensor
    paper_weights: torch.Tensor
    targets: torch.Tensor
    candidate_mask: torch.Tensor
    history_items: torch.Tensor
    history_padding: torch.Tensor
    sample_weights: torch.Tensor
    target_chunk_counts: torch.Tensor
    target_chunk_fractions: torch.Tensor
    collab_features: torch.Tensor
    query_bio_features: torch.Tensor
    query_ids: list[str]
    split: list[str]

    def to(self, device):
        return DirectionBatch(
            **{k: (v.to(device) if torch.is_tensor(v) else v) for k, v in vars(self).items()}
        )


def _normalised_values(value):
    if value is None or value == "":
        return set()
    values = value if isinstance(value, (list, tuple, set)) else [value]
    return {
        " ".join(str(x).strip().casefold().split())
        for x in values
        if x is not None and str(x).strip()
    }


def _is_temporal_task(task):
    """Whether paper timestamps must be strictly before the query cutoff."""
    return str(task) in {"temporal", "temporal_paper_set"}


def _uses_bitemporal_annotations(task):
    """Whether item annotations must be filtered by their source-visible month."""
    return str(task) in {"temporal", "temporal_paper_set", "full_observed", "deployment"}


def _canonical_task(task):
    if _is_temporal_task(task):
        return "temporal"
    return str(task)


def _annotation_values(annotation, field):
    if field == "mhc_allele":
        # Prefer canonical normalized alleles, with the raw label as fallback.
        values = _normalised_values(annotation.get("norm_mhc_allele"))
        return values or _normalised_values(annotation.get("mhc_allele"))
    return _normalised_values(annotation.get(field))


def _visible_annotation(item, cutoff, task):
    """Merge item-level stable MHC and all bitemporal source-visible values."""
    if not _uses_bitemporal_annotations(task):
        raw = item.get("annotations", item)
        return raw if isinstance(raw, Mapping) else {}
    rows = item.get("temporal_annotations") or []
    visible_rows = []
    for row in rows:
        if not isinstance(row, Mapping) or row.get("visible_month") in (None, ""):
            continue
        if _month(row["visible_month"]) < cutoff:
            ann = row.get("annotations", {})
            if isinstance(ann, Mapping):
                visible_rows.append(ann)
    result = {}
    # Stable catalog values stay visible; source evidence contributes only after
    # its own month is visible at the query cutoff.
    for field in ("mhc_class", "mhc_species"):
        values = _normalised_values(item.get(field))
        for ann in visible_rows:
            values.update(_normalised_values(ann.get(field)))
        if values:
            result[field] = sorted(values)
    allele_norm = _normalised_values(item.get("norm_mhc_allele"))
    allele_raw = _normalised_values(item.get("mhc_allele"))
    for ann in visible_rows:
        allele_norm.update(_normalised_values(ann.get("norm_mhc_allele")))
        allele_raw.update(_normalised_values(ann.get("mhc_allele")))
    allele_values = allele_norm or allele_raw
    if allele_values:
        result["mhc_allele"] = sorted(allele_values)
    for field in ("antigen", "category"):
        values = set()
        for ann in visible_rows:
            values.update(_normalised_values(ann.get(field)))
        if values:
            result[field] = sorted(values)
    return result


_VISIBLE_BIO_INDEX_CACHE = OrderedDict()
_VISIBLE_BIO_INDEX_CACHE_MAX = 256


def _visible_bio_index(items, cutoff, task):
    """Per-cutoff sparse inverted index; avoids repeating annotation scans per query."""
    # Include the full object identity sequence: catalogs may share endpoints but differ inside.
    key = (tuple(id(item) for item in items), int(cutoff), str(task))
    if key in _VISIBLE_BIO_INDEX_CACHE:
        _VISIBLE_BIO_INDEX_CACHE.move_to_end(key)
        return _VISIBLE_BIO_INDEX_CACHE[key]
    fields = QUERY_BIO_FIELDS
    known = np.zeros((len(items), len(fields)), dtype=np.bool_)
    inverted = [dict() for _ in fields]
    for ix, item in enumerate(items):
        ann = _visible_annotation(item, cutoff, task)
        for fi, field in enumerate(fields):
            values = _annotation_values(ann, field)
            known[ix, fi] = bool(values)
            for value in values:
                inverted[fi].setdefault(value, []).append(ix)
    value = (
        known,
        [{k: np.asarray(v, dtype=np.int32) for k, v in field.items()} for field in inverted],
    )
    _VISIBLE_BIO_INDEX_CACHE[key] = value
    while len(_VISIBLE_BIO_INDEX_CACHE) > _VISIBLE_BIO_INDEX_CACHE_MAX:
        _VISIBLE_BIO_INDEX_CACHE.popitem(last=False)
    return value


def _query_bio_array(record, items, cutoff):
    """Build one row's dense [items,14] features from compact history values."""
    fields = QUERY_BIO_FIELDS
    context = record.get("query_bio_context") or {}
    task = str(record.get("task", context.get("task", "")))
    if context:
        context_task = context.get("task")
        if context_task not in (None, "") and _canonical_task(context_task) != _canonical_task(
            task
        ):
            raise ValueError(f"query_bio_context task mismatch: {record.get('query_id')}")
        if (
            context.get("cutoff_month") not in (None, "")
            and _month(context["cutoff_month"]) != cutoff
        ):
            raise ValueError(f"query_bio_context cutoff mismatch: {record.get('query_id')}")
    history_ids = {int(i) for i in record.get("history_item_indices", ())}
    history_values = {name: set() for name in fields}
    for ix in history_ids:
        ann = _visible_annotation(items[ix], cutoff, task)
        for name in fields:
            history_values[name].update(_annotation_values(ann, name))
    supplied = context.get("history_values", {})
    for name in fields:
        if not _normalised_values(supplied.get(name)).issubset(history_values[name]):
            raise ValueError(
                f"query_bio_context contains non-visible {name}: {record.get('query_id')}"
            )
    hist_coverage = sum(bool(history_values[name]) for name in fields) / float(len(fields))
    known, inverted = _visible_bio_index(items, cutoff, task)
    matches = np.zeros_like(known)
    for fi, field in enumerate(fields):
        for value in history_values[field]:
            ids = inverted[fi].get(value)
            if ids is not None:
                matches[ids, fi] = True
    out = np.zeros((len(items), len(QUERY_BIO_FEATURE_NAMES)), np.float32)
    for fi in range(len(fields)):
        out[:, 2 * fi] = matches[:, fi]
        out[:, 2 * fi + 1] = known[:, fi]
    coverage = known.sum(1, dtype=np.float32) / float(len(fields))
    coverage_offset = 2 * len(fields)
    out[:, coverage_offset] = hist_coverage
    out[:, coverage_offset + 1] = float(hist_coverage == 0)
    out[:, coverage_offset + 2] = coverage
    out[:, coverage_offset + 3] = coverage == 0
    return out


def collate_direction_records(
    records,
    embeddings,
    items,
    *,
    max_slots=DEFAULT_SLOTS,
    bio_features=None,
    query_bio_dim=0,
    collab_dim=0,
    include_targets=True,
    candidate_mode="catalog",
):
    """Build paper histories. catalog is retrospective; temporal uses strict first-seen."""
    if candidate_mode not in {"catalog", "temporal"}:
        raise ValueError("invalid candidate_mode")
    if not records:
        raise ValueError("empty batch")
    emb = _matrix(embeddings)
    n, d = emb.shape
    if len(items) != n:
        raise ValueError("sidecar/embedding rows differ")
    bio = (
        np.empty((n, 0), np.float32)
        if bio_features is None
        else np.asarray(bio_features, np.float32)
    )
    if bio.ndim == 1:
        bio = bio[:, None]
    if bio.ndim != 2 or bio.shape[0] != n or not np.isfinite(bio).all():
        raise ValueError("bio_features must be finite [items, features]")
    if bio.shape[1] not in (0, len(STATIC_BIO_FEATURE_NAMES)):
        raise ValueError(f"static bio feature dim must be 0 or {len(STATIC_BIO_FEATURE_NAMES)}")
    if query_bio_dim not in (0, len(QUERY_BIO_FEATURE_NAMES)):
        raise ValueError(f"query bio feature dim must be 0 or {len(QUERY_BIO_FEATURE_NAMES)}")
    side = [None] * n
    for j, item in enumerate(items):
        ix = int(item.get("index", j))
        if not 0 <= ix < n or side[ix] is not None:
            raise ValueError("item indices must be unique")
        side[ix] = item
    if any(x is None for x in side):
        raise ValueError("sidecar indices must cover catalog")
    rows = [_row(r) for r in records]
    b = len(rows)
    pmax = max(1, max(len(r.get("history_papers", ())) for r in rows))
    hmax = max(
        1,
        max(
            len(
                {int(i) for p in r.get("history_papers", ()) for i in p.get("item_indices", ())}
                | set(map(int, r.get("history_item_indices", ())))
            )
            for r in rows
        ),
    )
    smax = max(
        1,
        max(
            len(set(map(int, p.get("item_indices", ()))))
            for r in rows
            for p in r.get("history_papers", ())
        )
        if any(r.get("history_papers") for r in rows)
        else 1,
    )
    paper = torch.zeros((b, pmax, 2 * d))
    paper_items = torch.zeros((b, pmax, smax, d))
    paper_item_bio = torch.zeros((b, pmax, smax, bio.shape[1]))
    paper_item_pad = torch.ones((b, pmax, smax), dtype=torch.bool)
    age = torch.zeros((b, pmax))
    time_known = torch.zeros((b, pmax), dtype=torch.bool)
    pmask = torch.ones((b, pmax), dtype=torch.bool)
    pweight = torch.zeros((b, pmax))
    targets = torch.full((b, max_slots), EMPTY, dtype=torch.long)
    cmask = (
        torch.ones((b, n), dtype=torch.bool)
        if candidate_mode == "catalog"
        else torch.zeros((b, n), dtype=torch.bool)
    )
    hist = torch.full((b, hmax), PAD, dtype=torch.long)
    hmask = torch.ones((b, hmax), dtype=torch.bool)
    sw = torch.ones(b)
    chunk_counts = torch.ones(b)
    chunk_fractions = torch.ones(b)
    collab = torch.zeros((b, n, max(0, collab_dim)))
    query_bio = torch.zeros((b, n, query_bio_dim))
    qids, splits = [], []
    for bi, r in enumerate(rows):
        qid = str(r.get("query_id", f"row-{bi}"))
        qids.append(qid)
        splits.append(str(r.get("split", "")))
        cut = _month(r.get("cutoff_month"))
        seen = set()
        for pi, p in enumerate(r.get("history_papers", ())):
            pm = _paper_month_or_none(p)
            temporal_task = _is_temporal_task(r.get("task"))
            if pm is None and temporal_task:
                raise ValueError(f"temporal history paper has unknown date in {qid}")
            if pm is not None and temporal_task and pm >= cut:
                raise ValueError(f"history paper is not before temporal cutoff in {qid}")
            ids = list(dict.fromkeys(map(int, p.get("item_indices", ()))))
            if not ids:
                continue
            if min(ids) < 0 or max(ids) >= n:
                raise ValueError(f"history ID out of catalog in {qid}")
            v = emb[ids]
            paper[bi, pi, :d] = torch.from_numpy(v.mean(0))
            paper[bi, pi, d:] = torch.from_numpy(v.max(0))
            paper_items[bi, pi, : len(ids)] = torch.from_numpy(v)
            if bio.shape[1]:
                paper_item_bio[bi, pi, : len(ids)] = torch.from_numpy(bio[ids])
            paper_item_pad[bi, pi, : len(ids)] = False
            if pm is not None:
                age[bi, pi] = max(0, cut - pm)
                time_known[bi, pi] = True
            weight = float(p.get("paper_weight", p.get("source_weight", 1.0)))
            if not math.isfinite(weight) or weight <= 0:
                raise ValueError("invalid paper weight")
            pweight[bi, pi] = weight
            pmask[bi, pi] = False
            seen.update(ids)
        explicit = set(map(int, r.get("history_item_indices", ())))
        if explicit and explicit != seen:
            raise ValueError(f"history fields disagree in {qid}")
        ids = sorted(seen)
        if ids:
            hist[bi, : len(ids)] = torch.tensor(ids)
            hmask[bi, : len(ids)] = False
            cmask[bi, ids] = False
        if candidate_mode == "temporal":
            for ix, item in enumerate(side):
                first = item.get("first_seen_month")
                if first not in (None, "") and _month(first) < cut:
                    cmask[bi, ix] = True
            if ids:
                cmask[bi, ids] = False
        if include_targets:
            pos = list(map(int, r.get("positive_indices", ())))
            if not pos or len(pos) > max_slots:
                raise ValueError(f"targets must be nonempty/chunked: {qid}")
            if len(pos) != len(set(pos)) or seen.intersection(pos):
                raise ValueError(f"duplicate/visible target: {qid}")
            if min(pos) < 0 or max(pos) >= n or not cmask[bi, pos].all():
                raise ValueError(f"positive outside available pool: {qid}")
            if r.get("target_overflow_chunk", False):
                # A capped paper chunk is not a smaller clean set: its unused
                # output slots are inactive PAD, not observed EMPTY targets.
                targets[bi].fill_(PAD)
            targets[bi, : len(pos)] = torch.tensor(pos)
        weight = float(r.get("source_weight", 1.0))
        if not math.isfinite(weight) or weight < 0:
            raise ValueError("invalid source_weight")
        sw[bi] = weight
        chunk_counts[bi] = float(r.get("target_chunk_count", 1))
        fraction = float(r.get("target_chunk_fraction", 1.0))
        if not math.isfinite(fraction) or not 0 < fraction <= 1:
            raise ValueError(f"invalid target_chunk_fraction: {qid}")
        chunk_fractions[bi] = fraction
        if collab_dim and r.get("collab_features") is not None:
            cf = np.asarray(r["collab_features"], np.float32)
            if cf.shape != (n, collab_dim) or not np.isfinite(cf).all():
                raise ValueError(f"collab_features shape mismatch: {qid}")
            collab[bi] = torch.from_numpy(cf)
        if query_bio_dim:
            query_bio[bi] = torch.from_numpy(_query_bio_array(r, side, cut))
    return DirectionBatch(
        paper_tokens=paper,
        paper_item_tokens=paper_items,
        paper_item_bio_tokens=paper_item_bio,
        paper_item_padding=paper_item_pad,
        paper_age_months=age,
        paper_time_known=time_known,
        paper_padding=pmask,
        paper_weights=pweight,
        targets=targets,
        candidate_mask=cmask,
        history_items=hist,
        history_padding=hmask,
        sample_weights=sw,
        target_chunk_counts=chunk_counts,
        target_chunk_fractions=chunk_fractions,
        collab_features=collab,
        query_bio_features=query_bio,
        query_ids=qids,
        split=splits,
    )


def flow_transition_probability(t0, t1):
    """Absorbing path kappa(t)=t: rate=1/(1-t); interval jump=(t1-t0)/(1-t0)."""
    if torch.is_tensor(t0) or torch.is_tensor(t1):
        a, b = torch.as_tensor(t0), torch.as_tensor(t1)
        if torch.any(a < 0) or torch.any(b > 1) or torch.any(b < a):
            raise ValueError("need 0 <= t0 <= t1 <= 1")
        p = ((b - a) / (1 - a).clamp_min(torch.finfo(torch.float32).eps)).clamp(0, 1)
        return torch.where(b >= 1, torch.ones_like(p), p)
    a, b = float(t0), float(t1)
    if a < 0 or b > 1 or b < a:
        raise ValueError("need 0 <= t0 <= t1 <= 1")
    return 1.0 if b >= 1 else max(0.0, min(1.0, (b - a) / (1 - a)))


class _PaperSetEncoder(nn.Module):
    """Within-paper inducing set attention, then time-aware cross-paper interests."""

    def __init__(self, item_dim, bio_dim, hidden, interests, inducing=4):
        super().__init__()
        self.item_dim, self.bio_dim = int(item_dim), int(bio_dim)
        self.target = nn.Linear(item_dim + bio_dim, hidden)
        self.induce_q = nn.Parameter(torch.randn(inducing, hidden) / math.sqrt(hidden))
        self.induce_k = nn.Linear(hidden, hidden, bias=False)
        self.induce_v = nn.Linear(hidden, hidden, bias=False)
        self.target_q = nn.Linear(hidden, hidden, bias=False)
        self.latent_k = nn.Linear(hidden, hidden, bias=False)
        self.latent_v = nn.Linear(hidden, hidden, bias=False)
        self.refine = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.GELU(), nn.LayerNorm(hidden))
        self.paper_pool = nn.Parameter(torch.randn(interests, hidden) / math.sqrt(hidden))
        self.paper_token = nn.Sequential(nn.Linear(hidden, hidden), nn.GELU())
        self.time = nn.Sequential(nn.Linear(3, hidden), nn.GELU(), nn.Linear(hidden, hidden))
        self.key = nn.Linear(hidden, hidden, bias=False)
        self.value = nn.Linear(hidden, hidden, bias=False)
        self.interest = nn.Parameter(torch.randn(interests, hidden) / math.sqrt(hidden))
        self.empty_target = nn.Parameter(torch.zeros(hidden))
        self.empty_history = nn.Parameter(torch.zeros(hidden))
        self.unknown_time = nn.Parameter(torch.randn(hidden) / math.sqrt(hidden))
        self.scale = hidden**-0.5

    def forward(self, batch, no_embedding, no_source_weight):
        x = batch.paper_item_tokens
        if no_embedding:
            x = torch.zeros_like(x)
        if self.bio_dim:
            x = torch.cat((x, batch.paper_item_bio_tokens), dim=-1)
        b, p, s, d = x.shape
        h = self.target(x).reshape(b * p, s, -1)
        pad = batch.paper_item_padding.reshape(b * p, s).clone()
        empty = pad.all(1)
        if empty.any():
            pad[empty, 0] = False
            h = h.clone()
            h[empty, 0] = self.empty_target
        # Inducing latents attend to the whole unordered target set.
        score = torch.einsum("rh,bsh->brs", self.induce_q, self.induce_k(h)) * self.scale
        score = score.masked_fill(pad[:, None], torch.finfo(score.dtype).min)
        z = self.induce_q[None] + torch.einsum(
            "brs,bsh->brh", torch.softmax(score, -1), self.induce_v(h)
        )
        # Targets read back from the shared latents, enabling within-paper
        # interaction without a quadratic target-target attention matrix.
        back = torch.einsum("bsh,brh->bsr", self.target_q(h), self.latent_k(z)) * self.scale
        back = torch.softmax(back, -1)
        h = self.refine(torch.cat((h, torch.einsum("bsr,brh->bsh", back, self.latent_v(z))), -1))
        pool = torch.einsum("mh,bsh->bms", self.paper_pool, h) * self.scale
        pool = pool.masked_fill(pad[:, None], torch.finfo(pool.dtype).min)
        # Preserve each learned within-paper direction token. Averaging over M
        # here makes a one-paper author reduce to a fixed-interest offset plus
        # one shared history vector, erasing author-conditioned multimodality.
        paper = self.paper_token(torch.einsum("bms,bsh->bmh", torch.softmax(pool, -1), h))
        paper = paper.reshape(b, p, -1, paper.shape[-1])
        direction_count = paper.shape[2]
        delta = batch.paper_age_months
        tf = torch.stack(
            (
                torch.log1p(delta),
                torch.sin(delta * 2 * math.pi / 12),
                torch.cos(delta * 2 * math.pi / 12),
            ),
            -1,
        )
        unknown_time = (~batch.paper_time_known).to(paper.dtype).unsqueeze(-1)
        paper = (
            paper
            + self.time(tf).unsqueeze(2)
            + unknown_time.unsqueeze(2) * self.unknown_time[None, None, None]
        )
        mask = batch.paper_padding.clone()
        no_hist = mask.all(1)
        if no_hist.any():
            mask[no_hist, 0] = False
            paper = paper.clone()
            paper[no_hist, 0, :, :] = self.empty_history
        # Normalize each paper's total prior mass across its M direction
        # tokens, then attend jointly over paper x direction.
        logits = torch.einsum("kh,bpmh->bkpm", self.interest, self.key(paper)) * self.scale
        logits = logits - math.log(direction_count)
        if not no_source_weight:
            logits = logits + torch.log(batch.paper_weights.clamp_min(1e-8))[:, None, :, None]
        direction_padding = mask[:, :, None].expand(-1, -1, direction_count).reshape(b, -1)
        logits = logits.reshape(b, self.interest.shape[0], -1)
        logits = logits.masked_fill(direction_padding[:, None], torch.finfo(logits.dtype).min)
        attention = torch.softmax(logits, -1).reshape(b, self.interest.shape[0], p, direction_count)
        return self.interest[None] + torch.einsum("bkpm,bpmh->bkh", attention, self.value(paper))


class ResearchDirectionRecommender(nn.Module):
    """Shared candidate projections; direct and flow branches have identical parameters."""

    def __init__(
        self,
        embeddings,
        *,
        bio_features=None,
        query_bio_dim=0,
        collab_dim=0,
        hidden_dim=128,
        interest_count=4,
        max_slots=DEFAULT_SLOTS,
        ablations=(),
    ):
        super().__init__()
        emb = _matrix(embeddings)
        bio = (
            np.empty((len(emb), 0), np.float32)
            if bio_features is None
            else np.asarray(bio_features, np.float32)
        )
        if bio.ndim == 1:
            bio = bio[:, None]
        if bio.ndim != 2 or bio.shape[0] != len(emb) or not np.isfinite(bio).all():
            raise ValueError("bio_features must be finite [items, features]")
        allowed = {"no_source_weight", "no_embedding", "no_collab", "single_target"}
        if set(ablations) - allowed:
            raise ValueError(f"unknown ablation: {set(ablations) - allowed}")
        if hidden_dim < 8 or interest_count < 1 or max_slots < 1 or collab_dim < 0:
            raise ValueError("invalid dimensions")
        if bio.shape[1] not in (0, len(STATIC_BIO_FEATURE_NAMES)):
            raise ValueError(f"static bio feature dim must be 0 or {len(STATIC_BIO_FEATURE_NAMES)}")
        if query_bio_dim not in (0, len(QUERY_BIO_FEATURE_NAMES)):
            raise ValueError(f"query bio feature dim must be 0 or {len(QUERY_BIO_FEATURE_NAMES)}")
        self.register_buffer("item_embeddings", torch.tensor(emb), persistent=False)
        self.register_buffer("bio_features", torch.tensor(bio), persistent=False)
        self.embedding_dim, self.bio_dim = emb.shape[1], bio.shape[1]
        self.collab_dim, self.hidden_dim = int(collab_dim), int(hidden_dim)
        self.query_bio_dim = int(query_bio_dim)
        self.interest_count, self.max_slots = int(interest_count), int(max_slots)
        self.ablations = frozenset(ablations)
        self.paper_encoder = _PaperSetEncoder(
            self.embedding_dim, self.bio_dim, hidden_dim, interest_count
        )
        self.state_proj = nn.Sequential(
            nn.Linear(self.embedding_dim + 3, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.time_proj = nn.Sequential(
            nn.Linear(3, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, hidden_dim)
        )
        self.item_proj = nn.Sequential(
            nn.Linear(self.embedding_dim + self.bio_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.query_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.interest_gate = nn.Linear(hidden_dim, 1, bias=False)
        self.empty_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, 1)
        )
        self.query_bio_proj = (
            nn.Sequential(
                nn.Linear(self.query_bio_dim, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, hidden_dim, bias=False),
            )
            if self.query_bio_dim
            else None
        )
        self.collab_proj = nn.Linear(collab_dim, hidden_dim, bias=False) if collab_dim else None
        self.collab_gate = nn.Parameter(torch.tensor(0.0))
        self.query_bio_gate = nn.Parameter(torch.tensor(0.0))
        self.scale = hidden_dim**-0.5

    @property
    def n_items(self):
        return int(self.item_embeddings.shape[0])

    def encode_query(self, batch):
        """Cache visible-history/candidate projections for an entire rollout."""
        no_emb = "no_embedding" in self.ablations
        interests = self.paper_encoder(batch, no_emb, "no_source_weight" in self.ablations)
        parts = [torch.zeros_like(self.item_embeddings) if no_emb else self.item_embeddings]
        if self.bio_dim:
            parts.append(self.bio_features)
        candidate = self.item_proj(torch.cat(parts, -1))
        query_bio = (
            self.query_bio_proj(batch.query_bio_features)
            if self.query_bio_proj is not None
            else None
        )
        collab = (
            self.collab_proj(batch.collab_features)
            if self.collab_proj is not None and "no_collab" not in self.ablations
            else None
        )
        return interests, candidate, collab, query_bio

    def _context(self, batch, state, t, interests):
        real, empty, masked = state >= 0, state == EMPTY, state == MASK
        ids = state.clamp(0, self.n_items - 1)
        vec = self.item_embeddings[ids] * real.unsqueeze(-1)
        if "no_embedding" in self.ablations:
            vec = torch.zeros_like(vec)
        count = real.sum(1).float()
        mean = vec.sum(1) / count.clamp_min(1)[:, None]
        stats = torch.stack(
            (
                torch.log1p(count),
                torch.log1p(empty.sum(1).float()),
                masked.sum(1).float() / self.max_slots,
            ),
            -1,
        )
        state_h = self.state_proj(torch.cat((mean, stats), -1))
        tt = t.reshape(-1).clamp(0, 1)
        tf = torch.stack((tt, torch.sin(math.pi * tt), torch.cos(math.pi * tt)), -1)
        return interests + state_h[:, None] + self.time_proj(tf)[:, None]

    def posterior_logits(
        self, batch, state, t, *, denominator_sample_size=None, generator=None, cache=None
    ):
        """Full-catalog posterior over candidate IDs plus repeatable EMPTY."""
        if state.shape != (batch.candidate_mask.shape[0], self.max_slots):
            raise ValueError("state must be [batch,max_slots]")
        if cache is None:
            cache = self.encode_query(batch)
        interests, cand, collab, query_bio = cache
        ctx = self._context(batch, state, t, interests)
        q = self.query_proj(ctx)
        gate = self.interest_gate(ctx).squeeze(-1)
        mi = torch.einsum("bmh,nh->bmn", q, cand) * self.scale + gate[..., None]
        item_logits = torch.logsumexp(mi, 1) - math.log(self.interest_count)
        if query_bio is not None:
            item_logits = item_logits + torch.einsum(
                "bh,bnh->bn", q.mean(1), query_bio
            ) * self.scale * torch.sigmoid(self.query_bio_gate)
        if collab is not None:
            item_logits = item_logits + torch.einsum(
                "bh,bnh->bn", q.mean(1), collab
            ) * self.scale * torch.sigmoid(self.collab_gate)
        ei = self.empty_head(ctx).squeeze(-1) + gate
        logits = torch.cat(
            (item_logits, (torch.logsumexp(ei, 1) - math.log(self.interest_count))[:, None]), 1
        )
        valid = batch.candidate_mask.clone()
        revealed_real = (state >= 0) & (state < self.n_items)
        revealed_ids = state.clamp(0, self.n_items - 1)
        revealed_mask = torch.zeros(valid.shape, dtype=torch.int32, device=valid.device)
        revealed_mask.scatter_add_(1, revealed_ids, revealed_real.to(torch.int32))
        valid &= revealed_mask == 0
        logits[:, : self.n_items] = logits[:, : self.n_items].masked_fill(
            ~valid, torch.finfo(logits.dtype).min
        )
        if denominator_sample_size is not None:
            if denominator_sample_size < 1 or generator is None:
                raise ValueError("sampled denominator needs positive size and seeded generator")
            for bi in range(state.shape[0]):
                ids = torch.where(valid[bi])[0]
                if len(ids) <= denominator_sample_size:
                    continue
                positive = batch.targets[bi][batch.targets[bi] >= 0].unique()
                positive = positive[valid[bi, positive]]
                neg = ids[~torch.isin(ids, positive)]
                take = min(int(denominator_sample_size), int(len(neg)))
                if take < len(neg):
                    sampled = neg[
                        torch.randperm(len(neg), device=neg.device, generator=generator)[:take]
                    ]
                    keep = torch.zeros(self.n_items, dtype=torch.bool, device=valid.device)
                    keep[positive] = True
                    keep[sampled] = True
                    logits[bi, : self.n_items] = logits[bi, : self.n_items].masked_fill(
                        ~keep, torch.finfo(logits.dtype).min
                    )
                    if take:
                        logits[bi, sampled] += math.log(len(neg) / take)
        return logits

    def training_loss(
        self,
        batch,
        *,
        model_kind="flow",
        generator=None,
        fixed_t=None,
        denominator_sample_size=None,
        source_weight_normalizer=1.0,
    ):
        """Set-posterior CE with multiplicity-aware soft targets (including EMPTY).

        One posterior is trained to represent the multiset remaining behind MASKs.
        This avoids assigning an arbitrary slot order. Other catalog items enter
        the categorical softmax denominator as implicit competitors, not as
        binary labels or biological negatives.
        """
        if model_kind not in {"flow", "direct"}:
            raise ValueError("model_kind must be flow or direct")
        if source_weight_normalizer <= 0:
            raise ValueError("source_weight_normalizer must be positive")
        targets = batch.targets.clone()
        if torch.any(targets == MASK):
            raise ValueError("MASK is not a clean target token")
        bsz, slots = targets.shape
        order = torch.argsort(
            torch.rand((bsz, slots), device=targets.device, generator=generator), dim=1
        )
        targets = torch.gather(targets, 1, order)
        active_target = targets != PAD
        if model_kind == "direct":
            t = torch.zeros(bsz, device=targets.device)
            state = torch.where(
                active_target, torch.full_like(targets, MASK), torch.full_like(targets, PAD)
            )
            loss_mask = active_target.clone()
        else:
            t = (
                torch.rand((bsz,), device=targets.device, generator=generator) * 0.95
                if fixed_t is None
                else torch.full((bsz,), float(fixed_t), device=targets.device)
            )
            revealed = (
                torch.rand((bsz, slots), device=targets.device, generator=generator) < t[:, None]
            ) & active_target
            masked_state = torch.where(revealed, targets, torch.full_like(targets, MASK))
            state = torch.where(active_target, masked_state, torch.full_like(targets, PAD))
            loss_mask = active_target & ~revealed
        logits = self.posterior_logits(
            batch, state, t, denominator_sample_size=denominator_sample_size, generator=generator
        )
        logp = F.log_softmax(logits, dim=-1)
        probs = logp.exp()
        row_loss = torch.zeros(bsz, device=targets.device)
        active = loss_mask.any(dim=1)
        real_terms, empty_terms = [], []
        for b in range(bsz):
            remain = targets[b][loss_mask[b]]
            if not remain.numel():
                continue
            labels = torch.where(remain == EMPTY, torch.full_like(remain, self.n_items), remain)
            unique, counts = labels.unique(return_counts=True)
            row_loss[b] = -(counts.float() / counts.sum() * logp[b, unique]).sum()
            real = labels[labels != self.n_items]
            emp = labels[labels == self.n_items]
            if real.numel():
                real_terms.append(-logp[b, real].mean())
            if emp.numel():
                empty_terms.append(-logp[b, self.n_items])
        weights = batch.sample_weights
        if "no_source_weight" in self.ablations:
            weights = batch.target_chunk_fractions
        normalizer = float(source_weight_normalizer)
        # Keep the configured logical batch denominator even when a flow row
        # has no masked labels left. Such a fully revealed row contributes zero,
        # rather than silently increasing the weight of its active neighbors.
        loss = (row_loss * weights).sum() / (max(normalizer, 1e-12) * bsz)
        if not active.any():
            # EMPTY is always finite when every real candidate is masked.
            loss = logits[:, -1].sum() * 0.0
        with torch.no_grad():
            per_row_real_mass = probs[:, : self.n_items].sum(dim=-1)
            real_mass = per_row_real_mass[active].mean().item() if active.any() else 0.0
            revealed_real = ((state >= 0) & (state < self.n_items)).sum(dim=1).float()
            remaining_slots = loss_mask.sum(dim=1).float()
            expected_set_size = revealed_real + remaining_slots * per_row_real_mass
            real_nll = torch.stack(real_terms).mean().item() if real_terms else 0.0
            empty_nll = torch.stack(empty_terms).mean().item() if empty_terms else 0.0
        return loss, {
            "real_target_nll": real_nll,
            "empty_nll": empty_nll,
            "real_posterior_mass": real_mass,
            "expected_nonempty_slots": float(expected_set_size.mean().item()),
            "active_query_count": float(active.sum().item()),
        }


def _validation_loss(
    model,
    records,
    embeddings,
    items,
    *,
    batch_size,
    model_kind,
    seed,
    device,
    candidate_mode,
    bio_features=None,
):
    model.eval()
    rows = prepare_training_chunks(records, max_slots=model.max_slots, seed=seed, epoch=0)
    if not rows:
        raise ValueError("validation has no positive targets")
    grid = (0.0,) if model_kind == "direct" else (0.1, 0.3, 0.5, 0.7, 0.9)
    global_weights = [
        float(r.get("target_chunk_fraction", 1.0))
        if "no_source_weight" in model.ablations
        else float(r.get("source_weight", 1.0))
        for r in rows
    ]
    normalizer = max(float(np.mean(global_weights)), 1e-12)
    losses = []
    batch_lengths = []
    rnl = []
    enl = []
    mass = []
    sizes = []
    with torch.no_grad():
        for off in range(0, len(rows), batch_size):
            batch = collate_direction_records(
                rows[off : off + batch_size],
                embeddings,
                items,
                max_slots=model.max_slots,
                bio_features=bio_features,
                query_bio_dim=model.query_bio_dim,
                collab_dim=model.collab_dim,
                include_targets=True,
                candidate_mode=candidate_mode,
            ).to(device)
            for j, t in enumerate(grid):
                gen = torch.Generator(device=device).manual_seed(seed + off * 1009 + j)
                loss, diag = model.training_loss(
                    batch,
                    model_kind=model_kind,
                    generator=gen,
                    fixed_t=t,
                    source_weight_normalizer=normalizer,
                )
                losses.append(float(loss))
                batch_lengths.append(len(batch.query_ids))
                rnl.append(diag["real_target_nll"])
                enl.append(diag["empty_nll"])
                mass.append(diag["real_posterior_mass"])
                sizes.append(diag["expected_nonempty_slots"])
    model.train()
    rm = float(np.mean(mass))
    val = float(np.average(losses, weights=batch_lengths))
    return val, {
        "real_target_nll": float(np.mean(rnl)),
        "empty_nll": float(np.mean(enl)),
        "real_posterior_mass": rm,
        "expected_nonempty_slots": float(np.mean(sizes)),
    }


def fit_direction_model(
    train_records,
    validation_records,
    embeddings,
    items,
    *,
    model_kind="flow",
    seed=17,
    bio_features=None,
    query_bio_dim=None,
    collab_dim=0,
    hidden_dim=128,
    interest_count=4,
    max_slots=DEFAULT_SLOTS,
    ablations=(),
    epochs=100,
    patience=10,
    batch_size=8,
    learning_rate=3e-4,
    weight_decay=1e-4,
    device="cpu",
    checkpoint_path=None,
    checkpoint_paths=None,
    primary_validation_key=None,
    validation_callback=None,
    validation_direction="min",
    scheduler_patience=3,
    denominator_sample_size=None,
    candidate_mode="catalog",
    min_epochs=10,
    epoch_log_path=None,
):
    """Fit a seed with either one legacy score or independently selected checkpoints.

    For multiple validation protocols, return {name: score} from the callback and
    provide checkpoint_paths plus primary_validation_key. Each metric gets its
    own best state and patience counter. Scheduling and the returned model use
    the primary score; early stopping waits until all metrics exhaust patience.
    """
    if candidate_mode not in {"catalog", "temporal"}:
        raise ValueError("invalid candidate_mode")
    if model_kind not in {"flow", "direct"}:
        raise ValueError("model_kind must be flow or direct")
    if validation_direction not in {"min", "max"}:
        raise ValueError("invalid validation_direction")
    if epochs < 1 or min_epochs < 1 or patience < 1 or batch_size < 1 or learning_rate <= 0:
        raise ValueError("invalid schedule")
    if denominator_sample_size is not None and denominator_sample_size < 1:
        raise ValueError("bad sampled denominator")
    if checkpoint_paths is not None:
        if validation_callback is None:
            raise ValueError("checkpoint_paths require validation_callback")
        if not isinstance(checkpoint_paths, Mapping) or not checkpoint_paths:
            raise ValueError("checkpoint_paths must be a non-empty mapping")
        if not primary_validation_key or primary_validation_key not in checkpoint_paths:
            raise ValueError("primary_validation_key must be present in checkpoint_paths")
        if checkpoint_path is not None:
            raise ValueError("use checkpoint_paths for mapping validation, not checkpoint_path")
    elif primary_validation_key is not None:
        raise ValueError("primary_validation_key requires checkpoint_paths")
    for r in map(_row, train_records):
        if r.get("split") not in (None, "train"):
            raise ValueError(f"non-train row {r.get('query_id')}")
    for r in map(_row, validation_records):
        if r.get("split") not in (None, "validation", "val"):
            raise ValueError(f"non-validation row {r.get('query_id')}")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    emb = _matrix(embeddings)
    if query_bio_dim is None:
        has_query_context = any(
            _row(r).get("query_bio_context") is not None
            or _row(r).get("query_bio_features") is not None
            for r in train_records
        )
        query_bio_dim = len(QUERY_BIO_FEATURE_NAMES) if has_query_context else 0
    model = ResearchDirectionRecommender(
        emb,
        bio_features=bio_features,
        query_bio_dim=query_bio_dim,
        collab_dim=collab_dim,
        hidden_dim=hidden_dim,
        interest_count=interest_count,
        max_slots=max_slots,
        ablations=ablations,
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode=validation_direction, patience=scheduler_patience, factor=0.5
    )
    hist = []
    dev = torch.device(device)
    best_values = {}
    best_states = {}
    stale_counts = {}
    mapping_mode = None
    metric_keys = None
    if epoch_log_path is None:
        if checkpoint_path is not None:
            epoch_log_path = Path(checkpoint_path).with_suffix(".epochs.jsonl")
        elif checkpoint_paths:
            epoch_log_path = Path(checkpoint_paths[primary_validation_key]).with_suffix(
                ".epochs.jsonl"
            )
    epoch_log = Path(epoch_log_path) if epoch_log_path is not None else None
    if epoch_log is not None:
        epoch_log.parent.mkdir(parents=True, exist_ok=True)
        epoch_log.write_text("")
    for epoch in range(epochs):
        epoch_start = time.perf_counter()
        model.train()
        rows = prepare_training_chunks(
            train_records,
            max_slots=max_slots,
            seed=seed,
            epoch=epoch,
            single_target="single_target" in model.ablations,
        )
        if not rows:
            raise ValueError("training has no positive targets")
        order = np.random.default_rng(np.random.SeedSequence([seed, epoch, 991])).permutation(
            len(rows)
        )
        g = torch.Generator(device=dev).manual_seed(seed * 1000003 + epoch)
        source_weights = [
            (
                float(r.get("target_chunk_fraction", 1.0))
                if "no_source_weight" in model.ablations
                else float(r.get("source_weight", 1.0))
            )
            for r in rows
        ]
        normalizer = max(float(np.mean(source_weights)), 1e-12)
        losses = []
        loss_batch_lengths = []
        diags = []
        skipped_inactive_batches = 0
        for off in range(0, len(order), batch_size):
            chosen = [rows[i] for i in order[off : off + batch_size]]
            batch = collate_direction_records(
                chosen,
                emb,
                items,
                max_slots=max_slots,
                bio_features=bio_features,
                query_bio_dim=query_bio_dim,
                collab_dim=collab_dim,
                candidate_mode=candidate_mode,
            ).to(dev)
            opt.zero_grad(set_to_none=True)
            loss, diag = model.training_loss(
                batch,
                model_kind=model_kind,
                generator=g,
                denominator_sample_size=denominator_sample_size,
                source_weight_normalizer=normalizer,
            )
            if diag["active_query_count"] <= 0:
                opt.zero_grad(set_to_none=True)
                skipped_inactive_batches += 1
                # Preserve the full-batch training-loss aggregate; this batch
                # still has the same logical row count but contributes zero.
                losses.append(0.0)
                loss_batch_lengths.append(len(chosen))
                continue
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite {model_kind} loss at epoch {epoch + 1}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(float(loss.detach()))
            loss_batch_lengths.append(len(chosen))
            diags.append(diag)
        validation_start = time.perf_counter()
        if validation_callback is None:
            val, vd = _validation_loss(
                model,
                validation_records,
                emb,
                items,
                batch_size=batch_size,
                model_kind=model_kind,
                seed=seed + 17,
                device=dev,
                candidate_mode=candidate_mode,
                bio_features=bio_features,
            )
            raw_scores = {"default": float(val)}
            raw_is_mapping = False
            vd = {k: float(v) for k, v in vd.items()}
        else:
            model.eval()
            with torch.no_grad():
                raw = validation_callback(model)
            model.train()
            raw_is_mapping = isinstance(raw, Mapping)
            if raw_is_mapping:
                raw_scores = {str(k): float(v) for k, v in raw.items()}
                if not raw_scores:
                    raise ValueError("validation_callback returned an empty score mapping")
            else:
                raw_scores = {"default": float(raw)}
            vd = {
                k: float("nan")
                for k in (
                    "real_target_nll",
                    "empty_nll",
                    "real_posterior_mass",
                    "expected_nonempty_slots",
                )
            }
        is_mapping = raw_is_mapping
        if mapping_mode is None:
            mapping_mode = is_mapping
            metric_keys = tuple(sorted(raw_scores))
            if mapping_mode:
                if checkpoint_paths is None:
                    raise ValueError("mapping validation_callback requires checkpoint_paths")
                if set(raw_scores) != set(checkpoint_paths):
                    raise ValueError("validation score keys must match checkpoint_paths")
                if primary_validation_key not in raw_scores:
                    raise ValueError("primary_validation_key is absent from validation scores")
            elif checkpoint_paths is not None:
                raise ValueError("checkpoint_paths require a mapping validation_callback")
            best_values = {
                k: (math.inf if validation_direction == "min" else -math.inf) for k in metric_keys
            }
            stale_counts = {k: 0 for k in metric_keys}
        elif is_mapping != mapping_mode or set(raw_scores) != set(metric_keys):
            raise ValueError("validation callback score keys/mode changed during training")
        if not all(math.isfinite(v) for v in raw_scores.values()):
            raise FloatingPointError(f"non-finite validation score at epoch {epoch + 1}")
        primary_key = primary_validation_key if mapping_mode else "default"
        val = float(raw_scores[primary_key])
        sched.step(val)
        td = (
            {k: float(np.mean([x[k] for x in diags])) for k in diags[0]}
            if diags
            else {
                "real_target_nll": float("nan"),
                "empty_nll": float("nan"),
                "real_posterior_mass": float("nan"),
                "expected_nonempty_slots": float("nan"),
                "active_query_count": 0.0,
            }
        )
        row = {
            "epoch": epoch + 1,
            "train_loss": float(np.average(losses, weights=loss_batch_lengths))
            if losses
            else float("nan"),
            "skipped_inactive_batches": skipped_inactive_batches,
            "validation_score": val,
            "learning_rate": float(opt.param_groups[0]["lr"]),
            **{f"train_{k}": v for k, v in td.items()},
            **{f"validation_{k}": v for k, v in vd.items()},
        }
        if mapping_mode:
            row["validation_scores"] = {k: float(v) for k, v in raw_scores.items()}
        row.update(
            train_seconds=validation_start - epoch_start,
            validation_seconds=time.perf_counter() - validation_start,
            epoch_seconds=time.perf_counter() - epoch_start,
        )
        hist.append(row)
        if epoch_log is not None:
            serializable = {
                k: (None if isinstance(v, float) and not math.isfinite(v) else v)
                for k, v in row.items()
            }
            with epoch_log.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(serializable, allow_nan=False) + "\n")
        for key, score in raw_scores.items():
            better = (
                score < best_values[key]
                if validation_direction == "min"
                else score > best_values[key]
            )
            if not better:
                stale_counts[key] += 1
                continue
            best_values[key] = score
            stale_counts[key] = 0
            state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_states[key] = state
            path = (
                Path(checkpoint_paths[key])
                if mapping_mode
                else (Path(checkpoint_path) if checkpoint_path is not None else None)
            )
            if path is not None:
                path.parent.mkdir(parents=True, exist_ok=True)
                payload = {
                    "state_dict": state,
                    "epoch": epoch + 1,
                    "validation_score": score,
                    "validation_metric": key if mapping_mode else None,
                    "model_kind": model_kind,
                    "seed": seed,
                    "max_slots": max_slots,
                    "hidden_dim": hidden_dim,
                    "interest_count": interest_count,
                    "collab_dim": collab_dim,
                    "bio_dim": model.bio_dim,
                    "query_bio_dim": model.query_bio_dim,
                    "denominator_sample_size": denominator_sample_size,
                    "candidate_mode": candidate_mode,
                    "ablations": sorted(model.ablations),
                }
                torch.save(payload, path)
        if epoch + 1 >= min_epochs and all(stale_counts[k] >= patience for k in metric_keys):
            break
    if mapping_mode:
        if primary_validation_key in best_states:
            model.load_state_dict(best_states[primary_validation_key])
    elif "default" in best_states:
        model.load_state_dict(best_states["default"])
    model.eval()
    return model, hist


def _condition_flow_posterior(base, seen_real):
    """Condition a fixed posterior on real IDs already revealed in this step."""
    real = base[:, :-1].masked_fill(seen_real, 0.0)
    conditional = torch.cat((real, base[:, -1:]), dim=-1)
    return conditional / conditional.sum(dim=-1, keepdim=True).clamp_min(1e-12)


def _repeat_direction_batch(batch, repeats):
    """Repeat each query row consecutively for independent trajectory paths."""
    if repeats < 1:
        raise ValueError("repeats must be positive")
    if repeats == 1:
        return batch
    values = {}
    for key, value in vars(batch).items():
        if torch.is_tensor(value):
            values[key] = value.repeat_interleave(repeats, dim=0)
        elif isinstance(value, list):
            values[key] = [entry for entry in value for _ in range(repeats)]
        else:
            values[key] = value
    return DirectionBatch(**values)


def _repeat_flow_cache(cache, repeats):
    """Repeat query-specific cached tensors while sharing catalog projections."""
    if repeats == 1:
        return cache
    interests, candidates, collab, query_bio = cache

    def repeat(value):
        return None if value is None else value.repeat_interleave(repeats, dim=0)

    return repeat(interests), candidates, repeat(collab), repeat(query_bio)


def _rollout_flow(model, batch, *, steps, seed, cache=None):
    """One Euler CTMC path with cached neural terms and vectorized slot transitions.

    At each step the denoiser posterior is frozen. Within its 32-slot transition
    loop, sampled real IDs are removed and the same posterior is renormalized;
    EMPTY retains its mass and may repeat. Dense scores accumulate jump-rate
    times this conditional posterior for every active MASK slot. This is expected
    mass, not a calibrated inclusion probability, and can exceed one.
    """
    device = batch.candidate_mask.device
    bsz = batch.candidate_mask.shape[0]
    n = model.n_items
    state = torch.full((bsz, model.max_slots), MASK, dtype=torch.long, device=device)
    seen_real = torch.zeros((bsz, n), dtype=torch.bool, device=device)
    dense = torch.zeros((bsz, n), device=device)
    gen = torch.Generator(device=device).manual_seed(int(seed))
    cache = cache if cache is not None else model.encode_query(batch)
    grid = np.linspace(0.0, 1.0, steps + 1)
    for si in range(steps):
        t0, t1 = float(grid[si]), float(grid[si + 1])
        jump = float(flow_transition_probability(t0, t1))
        # Only the set state/time changes between steps; expensive hierarchy,
        # item and collaboration projections are cached.
        base = torch.softmax(
            model.posterior_logits(
                batch, state, torch.full((bsz,), t0, device=device), cache=cache
            ),
            -1,
        )
        for slot in range(model.max_slots):
            active = state[:, slot] == MASK
            conditional = _condition_flow_posterior(base, seen_real)
            dense += jump * conditional[:, :n] * active[:, None]
            transition = (torch.rand((bsz,), device=device, generator=gen) < jump) & active
            draw = torch.multinomial(conditional, 1, generator=gen).squeeze(1)
            token = torch.where(draw == n, torch.full_like(draw, EMPTY), draw)
            state[:, slot] = torch.where(transition, token, state[:, slot])
            real_transition = transition & (draw < n)
            newly_seen = torch.zeros_like(seen_real)
            newly_seen.scatter_(1, draw.clamp(max=n - 1)[:, None], real_transition[:, None])
            seen_real |= newly_seen
    return dense, state


def sample_flow_sets(model, batch, *, steps=8, seed=17):
    """Return one sampled set per query, for uniqueness diagnostics only."""
    model.eval()
    with torch.no_grad():
        _, state = _rollout_flow(model, batch, steps=steps, seed=seed)
    return [sorted(map(int, row[row >= 0].detach().cpu().tolist())) for row in state]


def score_direction_model(
    model,
    records,
    items,
    *,
    model_kind="flow",
    steps=8,
    trajectories=16,
    trajectory_chunk_size=16,
    seed=17,
    batch_size=4,
    device=None,
    candidate_mode="catalog",
):
    """Dense expected-inclusion scores over full encodable pool; no hard-ID counts.

    Flow adds p(jump)*posterior(item) for each MASK slot and CTMC interval,
    averages across trajectories, and uses sampled states only for later
    conditioning. Initial state is always 32 MASKs; target/cardinality labels
    are never read. Direct is a one-shot 32-slot posterior.
    """
    if model_kind not in {"flow", "direct"}:
        raise ValueError("model_kind must be flow or direct")
    if steps < 1 or trajectories < 1 or trajectory_chunk_size < 1 or batch_size < 1:
        raise ValueError("invalid scoring schedule")
    dev = torch.device(device or next(model.parameters()).device)
    model = model.to(dev)
    model.eval()
    emb = model.item_embeddings.detach().cpu().numpy()
    all_scores = []
    metadata = []
    with torch.no_grad():
        for off in range(0, len(records), batch_size):
            rows = records[off : off + batch_size]
            bio_features = model.bio_features.detach().cpu().numpy()
            batch = collate_direction_records(
                rows,
                emb,
                items,
                max_slots=model.max_slots,
                bio_features=bio_features,
                query_bio_dim=model.query_bio_dim,
                collab_dim=model.collab_dim,
                include_targets=False,
                candidate_mode=candidate_mode,
            ).to(dev)
            bsz = len(rows)
            n = model.n_items
            dense = torch.zeros((bsz, n), device=dev)
            sizes = [[] for _ in rows]
            if model_kind == "direct":
                state = torch.full((bsz, model.max_slots), MASK, dtype=torch.long, device=dev)
                probs = torch.softmax(
                    model.posterior_logits(batch, state, torch.zeros(bsz, device=dev)), dim=-1
                )
                dense = model.max_slots * probs[:, :n]
                for i in range(bsz):
                    sizes[i].append(float(dense[i].sum()))
            else:
                cache = model.encode_query(batch)
                for tr_start in range(0, trajectories, trajectory_chunk_size):
                    tr_count = min(trajectory_chunk_size, trajectories - tr_start)
                    trajectory_batch = _repeat_direction_batch(batch, tr_count)
                    trajectory_cache = _repeat_flow_cache(cache, tr_count)
                    contrib, state = _rollout_flow(
                        model,
                        trajectory_batch,
                        steps=steps,
                        seed=seed + (off // batch_size) * 1000003 + tr_start * 104729,
                        cache=trajectory_cache,
                    )
                    dense += contrib.reshape(bsz, tr_count, n).sum(dim=1) / trajectories
                    generated = ((state >= 0) & (state < n)).sum(dim=1).reshape(bsz, tr_count)
                    generated = generated.detach().cpu().tolist()
                    for i in range(bsz):
                        sizes[i].extend(map(float, generated[i]))
            dense = dense.masked_fill(~batch.candidate_mask, 0.0)
            all_scores.append(dense.cpu().numpy())
            for i, qid in enumerate(batch.query_ids):
                metadata.append(
                    {
                        "query_id": qid,
                        "candidate_count": int(batch.candidate_mask[i].sum()),
                        "expected_or_mean_generated_set_size": float(np.mean(sizes[i])),
                        "score_semantics": "dense_expected_inclusion_mass_not_calibrated_probability",
                        "model_kind": model_kind,
                        "steps": steps if model_kind == "flow" else 1,
                        "trajectories": trajectories if model_kind == "flow" else 1,
                        "trajectory_chunk_size": min(trajectories, trajectory_chunk_size)
                        if model_kind == "flow"
                        else 1,
                        "candidate_mode": candidate_mode,
                    }
                )
    return np.concatenate(all_scores, axis=0), metadata


__all__ = [
    "MASK",
    "EMPTY",
    "PAD",
    "DEFAULT_SLOTS",
    "STATIC_BIO_FEATURE_NAMES",
    "QUERY_BIO_FEATURE_NAMES",
    "DirectionBatch",
    "ResearchDirectionRecommender",
    "prepare_training_chunks",
    "collate_direction_records",
    "flow_transition_probability",
    "fit_direction_model",
    "score_direction_model",
    "sample_flow_sets",
]
