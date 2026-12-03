"""Agent-native scientific figure generation and visual QA for RecommenderAgent reports.

Generates:
1. Personalized Research-Association Network panels (SVG + PNG + PDF + manifest + audit),
   linking recipient publications -> historical pMHC targets <-> embedding-nearest
   recommended pMHC targets <- supporting literature publications, grouped by MHC allele.
   Supports both deterministic crisp vector rendering ('vector') and optional OpenAI-compatible
   multimodal image generation ('image_gen') with verification.
2. Domain-matched ESM-2 (150M, 30-layer) TCR-pMHC binding architecture schematic (SVG + PNG + PDF).
3. Per-target paired TCR binding-score distribution plots (SVG + PNG + PDF) with L-shaped axes
   and Top-3 candidate rank markers.
"""

from __future__ import annotations

import base64
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
import hashlib
import html
import json
import math
import os
from pathlib import Path
import textwrap
from typing import Any
import urllib.request

import cairosvg
import numpy as np
from PIL import Image

from .scoring import ResearcherRecord

STYLE_PALETTE = {
    "background": "#FFFFFF",
    "ink": "#18364A",
    "deep_ink": "#0F172A",
    "muted": "#526575",
    "author_pub": "#955486",
    "hist_fill": "#D7EFE7",
    "hist_stroke": "#2A997C",
    "rec_fill": "#FFFFFF",
    "rec_stroke": "#427FC0",
    "ext_pub": "#7D8387",
    "edge": "#667785",
    "hist_bar": "#2B7BBA",
    "top3_marker": "#D95F02",
    "p50_line": "#64748B",
    "p95_line": "#7C3AED",
}

FONT_STACK = "Arial, Helvetica, 'DejaVu Sans', sans-serif"


def _norm_doi(paper_id: str) -> str | None:
    raw = str(paper_id or "").strip()
    for prefix in ("paper:", "doi:", "https://doi.org/", "http://doi.org/"):
        if raw.lower().startswith(prefix):
            raw = raw[len(prefix) :].strip()
    if raw.startswith("10.") and "/" in raw:
        return raw
    return None


def _paper_url(paper_id: str, meta: Mapping[str, Any] | None = None) -> str | None:
    if meta:
        doi_val = _norm_doi(str(meta.get("doi") or ""))
        if doi_val:
            return f"https://doi.org/{doi_val}"
    doi_val = _norm_doi(paper_id)
    if doi_val:
        return f"https://doi.org/{doi_val}"
    raw = str(paper_id or "").strip()
    if raw.upper().startswith("PMID:"):
        pmid = raw.split(":", 1)[1].strip()
        if pmid.isdigit():
            return f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/"
    return None


def _clean_paper_title(paper_id: str, known_papers: Mapping[str, Mapping[str, Any]]) -> str:
    meta = known_papers.get(paper_id) or {}
    title = str(meta.get("title") or "").strip().rstrip(";").strip()
    if title and title.lower() not in {"none", "null", "nan", "n/a"}:
        return title
    doi = _norm_doi(paper_id)
    if doi:
        alt = known_papers.get(f"doi:{doi}") or known_papers.get(doi) or {}
        alt_title = str(alt.get("title") or "").strip().rstrip(";").strip()
        if alt_title and alt_title.lower() not in {"none", "null", "nan", "n/a"}:
            return alt_title
        return f"Published pMHC record (DOI: {doi})"
    return f"Published pMHC source ({paper_id})"


def _greedy_select_papers(
    target_ids: Sequence[str],
    sources_by_target: Mapping[str, Sequence[tuple[str, str]]],
) -> dict[str, tuple[str, str]]:
    """Select a concise, source-faithful paper cover so every target has a documented source edge."""
    chosen: dict[str, tuple[str, str]] = {}
    remaining = {tid for tid in target_ids if sources_by_target.get(tid)}
    while remaining:
        options = {paper for tid in remaining for paper in sources_by_target.get(tid, ())}
        if not options:
            break
        best = min(
            options,
            key=lambda p: (
                -sum(p in sources_by_target.get(tid, ()) for tid in remaining),
                len(p[1].split()),
                p[0],
            ),
        )
        matched = {tid for tid in remaining if best in sources_by_target.get(tid, ())}
        for tid in matched:
            chosen[tid] = best
        remaining -= matched
    return chosen


def _nearest_history_target(
    rec_tid: str,
    history_tids: Sequence[str],
    targets: Mapping[str, Mapping[str, Any]],
    embeddings: Mapping[str, np.ndarray],
) -> tuple[str | None, float]:
    """Find the closest historical pMHC within this researcher's own history."""
    unique_hist = [h for h in dict.fromkeys(history_tids) if h in targets and h != rec_tid]
    if not unique_hist:
        return None, 0.0
    cand_meta = targets.get(rec_tid) or {}
    cand_mhc = str(cand_meta.get("mhc_allele") or "")
    cand_cls = str(cand_meta.get("mhc_class") or "")
    cand_sp = str(cand_meta.get("mhc_species") or "")

    same_domain = [
        h
        for h in unique_hist
        if (
            not cand_sp
            or not targets[h].get("mhc_species")
            or str(targets[h].get("mhc_species")) == cand_sp
        )
        and (
            not cand_cls
            or not targets[h].get("mhc_class")
            or str(targets[h].get("mhc_class")) == cand_cls
        )
    ]
    pool = same_domain or unique_hist
    vec_c = embeddings.get(rec_tid)
    best_h = pool[0]
    best_sim = -2.0
    for h_tid in pool:
        vec_h = embeddings.get(h_tid)
        if vec_c is not None and vec_h is not None and vec_c.shape == vec_h.shape:
            sim = float(np.dot(vec_c, vec_h))
        else:
            pep_c = str(cand_meta.get("peptide_sequence") or "")
            pep_h = str((targets.get(h_tid) or {}).get("peptide_sequence") or "")
            common = sum(1 for a, b in zip(pep_c, pep_h) if a == b)
            sim = common / max(1, max(len(pep_c), len(pep_h)))
        allele_bonus = (
            1e-4 if str((targets.get(h_tid) or {}).get("mhc_allele") or "") == cand_mhc else 0.0
        )
        if sim + allele_bonus > best_sim:
            best_sim = sim + allele_bonus
            best_h = h_tid
    return best_h, round(float(max(-1.0, min(1.0, best_sim))), 4)


def build_research_context_panels(
    *,
    researcher: ResearcherRecord,
    candidates: Sequence[Mapping[str, Any]],
    targets: Mapping[str, Mapping[str, Any]],
    known_papers: Mapping[str, Mapping[str, Any]],
    embeddings: Mapping[str, np.ndarray],
    max_targets_per_panel: int = 5,
) -> list[dict[str, Any]]:
    """Partition recommended targets into clean, uncrowded source-grounded network panel specs."""
    if not candidates:
        return []
    max_per_panel = max(1, int(max_targets_per_panel))

    author_paper_set = set(researcher.paper_ids)
    hist_sources: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for pid, tids in researcher.chronological_papers:
        title = _clean_paper_title(pid, known_papers)
        for tid in tids:
            if tid in targets and (pid, title) not in hist_sources[tid]:
                hist_sources[tid].append((pid, title))
    for h_tid in dict.fromkeys(researcher.history_target_ids):
        if hist_sources.get(h_tid) or h_tid not in targets:
            continue
        t_papers = [str(p) for p in (targets[h_tid].get("paper_ids") or [])]
        matched_pids = [p for p in t_papers if p in author_paper_set] or (
            list(researcher.paper_ids[:1]) if researcher.paper_ids else t_papers[:1]
        )
        for pid in matched_pids:
            title = _clean_paper_title(pid, known_papers)
            if (pid, title) not in hist_sources[h_tid]:
                hist_sources[h_tid].append((pid, title))

    ordered_cands = sorted(
        candidates,
        key=lambda c: (str(c.get("mhc_allele") or ""), int(c.get("rank") or 999)),
    )

    chunks: list[list[Mapping[str, Any]]] = []
    by_allele: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for cand in ordered_cands:
        by_allele[str(cand.get("mhc_allele") or "Unknown MHC")].append(cand)

    current_chunk: list[Mapping[str, Any]] = []
    for _allele, group in sorted(
        by_allele.items(), key=lambda kv: min(int(x.get("rank") or 999) for x in kv[1])
    ):
        if len(group) > max_per_panel:
            if current_chunk:
                chunks.append(current_chunk)
                current_chunk = []
            for idx in range(0, len(group), max_per_panel):
                chunks.append(group[idx : idx + max_per_panel])
        elif len(current_chunk) + len(group) <= max_per_panel:
            current_chunk.extend(group)
        else:
            if current_chunk:
                chunks.append(current_chunk)
            current_chunk = list(group)
    if current_chunk:
        chunks.append(current_chunk)

    panels: list[dict[str, Any]] = []
    for panel_idx, chunk in enumerate(chunks, start=1):
        rec_tids = [str(c["target_id"]) for c in chunk]
        sim_map: dict[str, tuple[str, float]] = {}
        needed_hist: list[str] = []
        for c in chunk:
            tid = str(c["target_id"])
            h_tid, cos_val = _nearest_history_target(
                tid, researcher.history_target_ids, targets, embeddings
            )
            if h_tid is not None:
                sim_map[tid] = (h_tid, cos_val)
                if h_tid not in needed_hist:
                    needed_hist.append(h_tid)

        rec_sources: dict[str, list[tuple[str, str]]] = defaultdict(list)
        for c in chunk:
            tid = str(c["target_id"])
            eids = [str(p) for p in (c.get("evidence_paper_ids") or [])]
            ext_first = [p for p in eids if p not in author_paper_set] + [
                p for p in eids if p in author_paper_set
            ]
            for pid in ext_first:
                title = _clean_paper_title(pid, known_papers)
                if (pid, title) not in rec_sources[tid]:
                    rec_sources[tid].append((pid, title))

        selected_hist_papers = _greedy_select_papers(needed_hist, hist_sources)
        selected_rec_papers = _greedy_select_papers(rec_tids, rec_sources)

        nodes: dict[str, dict[str, Any]] = {}
        edges: list[dict[str, Any]] = []

        for h_tid in needed_hist:
            tmeta = targets.get(h_tid) or {}
            nid = f"hist:{h_tid}"
            nodes[nid] = {
                "node_id": nid,
                "node_type": "author_history_pmhc",
                "target_id": h_tid,
                "peptide": str(tmeta.get("peptide_sequence") or h_tid),
                "mhc": str(tmeta.get("mhc_allele") or "Unknown MHC"),
            }
            if h_tid in selected_hist_papers:
                pid, ptitle = selected_hist_papers[h_tid]
                p_nid = f"author_pub:{pid}"
                nodes[p_nid] = {
                    "node_id": p_nid,
                    "node_type": "author_publication",
                    "paper_id": pid,
                    "title": ptitle,
                    "url": _paper_url(pid, known_papers.get(pid)),
                }
                edges.append(
                    {
                        "source": p_nid,
                        "target": nid,
                        "edge_type": "author_publication_documents_pmhc",
                    }
                )

        for c in chunk:
            tid = str(c["target_id"])
            nid = f"rec:{tid}"
            nodes[nid] = {
                "node_id": nid,
                "node_type": "recommended_pmhc",
                "target_id": tid,
                "rank": int(c.get("rank") or 0),
                "peptide": str(c.get("peptide_sequence") or tid),
                "mhc": str(c.get("mhc_allele") or "Unknown MHC"),
                "interest_score": float(c.get("interest_score") or 0.0),
            }
            if tid in sim_map:
                h_tid, cos_val = sim_map[tid]
                edges.append(
                    {
                        "source": f"hist:{h_tid}",
                        "target": nid,
                        "edge_type": "pmhc_embedding_similarity",
                        "cosine_similarity": cos_val,
                    }
                )
            if tid in selected_rec_papers:
                pid, ptitle = selected_rec_papers[tid]
                is_own = pid in author_paper_set
                p_nid = f"author_pub:{pid}" if is_own else f"lit_pub:{pid}"
                nodes[p_nid] = {
                    "node_id": p_nid,
                    "node_type": "author_publication" if is_own else "literature_source_paper",
                    "paper_id": pid,
                    "title": ptitle,
                    "url": _paper_url(pid, known_papers.get(pid)),
                }
                edges.append(
                    {
                        "source": nid,
                        "target": p_nid,
                        "edge_type": "literature_reports_pmhc",
                    }
                )

        canonical_payload = {
            "researcher_id": researcher.researcher_id,
            "panel_index": panel_idx,
            "nodes": [nodes[k] for k in sorted(nodes)],
            "edges": edges,
        }
        digest = hashlib.sha256(
            json.dumps(canonical_payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
        ).hexdigest()[:16]
        panels.append(
            {
                "panel_id": f"panel_{panel_idx:02d}_{digest}",
                "panel_index": panel_idx,
                "researcher_id": researcher.researcher_id,
                "recommended_target_ids": rec_tids,
                "nodes": list(nodes.values()),
                "edges": edges,
            }
        )
    return panels


def _resolve_vertical_positions(
    desired_ys: list[float],
    heights: list[float],
    *,
    min_top: float,
    min_gap: float = 18.0,
) -> list[float]:
    """Place label centers near desired_ys while guaranteeing zero vertical overlap."""
    if not desired_ys:
        return []
    order = sorted(range(len(desired_ys)), key=lambda i: (desired_ys[i], i))
    placed = [0.0] * len(desired_ys)
    cursor = min_top
    for idx in order:
        half = heights[idx] / 2.0
        y = max(desired_ys[idx], cursor + half)
        placed[idx] = y
        cursor = y + half + min_gap
    for pos in range(len(order) - 2, -1, -1):
        curr_i = order[pos]
        next_i = order[pos + 1]
        max_allowed = placed[next_i] - (heights[curr_i] + heights[next_i]) / 2.0 - min_gap
        if placed[curr_i] > desired_ys[curr_i]:
            placed[curr_i] = max(
                min_top + heights[curr_i] / 2.0,
                min(placed[curr_i], max(desired_ys[curr_i], max_allowed)),
            )
    return placed


def _horiz_brace_path(x1: float, x2: float, y: float, height: float = 13.0) -> str:
    xm = 0.5 * (x1 + x2)
    r = min(14.0, max(6.0, (x2 - x1) * 0.06))
    y_top = y - height
    y_mid = y - height * 0.48
    return (
        f"M {x1:.1f},{y:.1f} "
        f"Q {x1:.1f},{y_mid:.1f} {x1 + r:.1f},{y_mid:.1f} "
        f"L {xm - r:.1f},{y_mid:.1f} "
        f"Q {xm:.1f},{y_mid:.1f} {xm:.1f},{y_top:.1f} "
        f"Q {xm:.1f},{y_mid:.1f} {xm + r:.1f},{y_mid:.1f} "
        f"L {x2 - r:.1f},{y_mid:.1f} "
        f"Q {x2:.1f},{y_mid:.1f} {x2:.1f},{y:.1f}"
    )


def render_research_network_svg(panel: Mapping[str, Any]) -> str:
    """Render one organic, pure-white relationship-network panel as crisp vector SVG."""
    nodes_by_id = {str(n["node_id"]): dict(n) for n in (panel.get("nodes") or [])}
    edges = [dict(e) for e in (panel.get("edges") or [])]

    hist_nodes = [n for n in nodes_by_id.values() if n.get("node_type") == "author_history_pmhc"]
    rec_nodes = sorted(
        [n for n in nodes_by_id.values() if n.get("node_type") == "recommended_pmhc"],
        key=lambda n: (str(n.get("mhc") or ""), int(n.get("rank") or 999)),
    )
    author_pubs = [n for n in nodes_by_id.values() if n.get("node_type") == "author_publication"]
    lit_pubs = [n for n in nodes_by_id.values() if n.get("node_type") == "literature_source_paper"]

    has_history = len(hist_nodes) > 0
    width = 1120.0
    cx_hist = 445.0
    cx_rec = 685.0 if has_history else 460.0
    x_author_dot = 304.0
    x_lit_dot = 826.0 if has_history else 640.0

    sim_by_rec: dict[str, str] = {}
    for e in edges:
        if e.get("edge_type") == "pmhc_embedding_similarity":
            h_id = str(e["source"])
            r_id = str(e["target"])
            if h_id in nodes_by_id and r_id in nodes_by_id:
                sim_by_rec[r_id] = h_id

    rec_y: dict[str, float] = {}
    hist_y: dict[str, float] = {}
    brace_specs: list[tuple[float, float, float, str]] = []
    sub_allele_labels: dict[str, str] = {}

    y_cursor = 88.0
    oval_pitch = 84.0
    group_gap = 62.0

    if has_history:
        mhc_buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r_node in rec_nodes:
            mhc_buckets[str(r_node.get("mhc") or "Unknown MHC")].append(r_node)

        placed_hist: set[str] = set()
        for mhc_label, r_group in mhc_buckets.items():
            r_sorted = sorted(
                r_group,
                key=lambda r: (sim_by_rec.get(r["node_id"], ""), int(r.get("rank") or 999)),
            )
            group_top = y_cursor
            group_hist_ids: list[str] = []
            for r_node in r_sorted:
                rid = r_node["node_id"]
                rec_y[rid] = y_cursor
                y_cursor += oval_pitch
                hid = sim_by_rec.get(rid)
                if hid and hid not in group_hist_ids:
                    group_hist_ids.append(hid)

            unplaced_h = [hid for hid in group_hist_ids if hid not in placed_hist]
            if unplaced_h:
                desired_h = []
                for hid in unplaced_h:
                    linked_ys = [
                        rec_y[r["node_id"]] for r in r_sorted if sim_by_rec.get(r["node_id"]) == hid
                    ]
                    desired_h.append(sum(linked_ys) / max(1, len(linked_ys)))
                resolved_h = _resolve_vertical_positions(
                    desired_h,
                    [68.0] * len(unplaced_h),
                    min_top=group_top - 34.0,
                    min_gap=18.0,
                )
                for hid, hy in zip(unplaced_h, resolved_h):
                    hist_y[hid] = hy
                    placed_hist.add(hid)
                y_cursor = max(y_cursor, max(resolved_h) + oval_pitch * 0.65)

            hist_mhcs = {str(nodes_by_id[hid].get("mhc") or "") for hid in unplaced_h}
            brace_y = (
                min([rec_y[r["node_id"]] for r in r_sorted] + [hist_y[hid] for hid in unplaced_h])
                - 42.0
            )
            if unplaced_h and hist_mhcs == {mhc_label}:
                brace_specs.append((cx_hist - 78.0, cx_rec + 78.0, brace_y, mhc_label))
            else:
                if len(hist_mhcs) == 1 and unplaced_h:
                    h_mhc = next(iter(hist_mhcs))
                    h_top = min(hist_y[hid] for hid in unplaced_h) - 42.0
                    brace_specs.append((cx_hist - 76.0, cx_hist + 76.0, h_top, h_mhc))
                elif unplaced_h:
                    for hid in unplaced_h:
                        sub_allele_labels[hid] = str(nodes_by_id[hid].get("mhc") or "")
                r_top = min(rec_y[r["node_id"]] for r in r_sorted) - 42.0
                brace_specs.append((cx_rec - 76.0, cx_rec + 76.0, r_top, mhc_label))

            y_cursor += group_gap
    else:
        mhc_buckets = defaultdict(list)
        for r_node in rec_nodes:
            mhc_buckets[str(r_node.get("mhc") or "Unknown MHC")].append(r_node)
        for mhc_label, r_group in mhc_buckets.items():
            group_top = y_cursor
            for r_node in r_group:
                rec_y[r_node["node_id"]] = y_cursor
                y_cursor += oval_pitch
            brace_specs.append((cx_rec - 82.0, cx_rec + 82.0, group_top - 42.0, mhc_label))
            y_cursor += group_gap

    def _layout_pub_column(
        pub_nodes: list[dict[str, Any]],
        *,
        wrap_chars: int,
    ) -> list[tuple[dict[str, Any], float, list[str]]]:
        if not pub_nodes:
            return []
        items: list[tuple[dict[str, Any], float, float, list[str]]] = []
        for pnode in pub_nodes:
            pid = pnode["node_id"]
            connected_ys: list[float] = []
            for e in edges:
                if e.get("source") == pid and e.get("target") in hist_y:
                    connected_ys.append(hist_y[str(e["target"])])
                elif e.get("target") == pid and e.get("source") in rec_y:
                    connected_ys.append(rec_y[str(e["source"])])
                elif e.get("source") == pid and e.get("target") in rec_y:
                    connected_ys.append(rec_y[str(e["target"])])
            mean_y = sum(connected_ys) / len(connected_ys) if connected_ys else 120.0
            lines = textwrap.wrap(str(pnode.get("title") or pid), width=wrap_chars) or [pid]
            block_h = max(26.0, len(lines) * 16.5)
            items.append((pnode, mean_y, block_h, lines))
        items.sort(key=lambda t: (t[1], t[0]["node_id"]))
        ys = _resolve_vertical_positions(
            [t[1] for t in items],
            [t[2] for t in items],
            min_top=46.0,
            min_gap=22.0,
        )
        return [(items[i][0], ys[i], items[i][3]) for i in range(len(items))]

    author_layout = _layout_pub_column(author_pubs, wrap_chars=32)
    lit_layout = _layout_pub_column(lit_pubs, wrap_chars=33 if has_history else 44)
    pub_y: dict[str, float] = {}
    max_bottom = max(list(rec_y.values()) + list(hist_y.values()) + [220.0]) + 48.0
    for pnode, py, lines in author_layout + lit_layout:
        pub_y[pnode["node_id"]] = py
        max_bottom = max(max_bottom, py + (len(lines) * 16.5) / 2.0 + 24.0)

    total_height = max(360.0, math.ceil(max_bottom + 56.0))

    def _oval_rx(pep: str) -> float:
        return max(60.0, min(96.0, 5.9 * len(pep) + 18.0))

    svg: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{int(width)}" height="{int(total_height)}" '
        f'viewBox="0 0 {int(width)} {int(total_height)}">',
        f'<rect width="{int(width)}" height="{int(total_height)}" fill="{STYLE_PALETTE["background"]}"/>',
    ]

    for e in edges:
        etype = str(e.get("edge_type") or "")
        src = str(e.get("source") or "")
        dst = str(e.get("target") or "")
        if etype == "author_publication_documents_pmhc" and src in pub_y and dst in hist_y:
            y1 = pub_y[src]
            y2 = hist_y[dst]
            x1 = x_author_dot + 5.5
            x2 = cx_hist - _oval_rx(str(nodes_by_id[dst].get("peptide") or ""))
            cx1 = x1 + 0.45 * (x2 - x1)
            cx2 = x2 - 0.45 * (x2 - x1)
            svg.append(
                f'<path d="M {x1:.1f},{y1:.1f} C {cx1:.1f},{y1:.1f} {cx2:.1f},{y2:.1f} {x2:.1f},{y2:.1f}" '
                f'fill="none" stroke="{STYLE_PALETTE["edge"]}" stroke-width="1.3"/>'
            )
        elif etype == "pmhc_embedding_similarity" and src in hist_y and dst in rec_y:
            y1 = hist_y[src]
            y2 = rec_y[dst]
            x1 = cx_hist + _oval_rx(str(nodes_by_id[src].get("peptide") or ""))
            x2 = cx_rec - _oval_rx(str(nodes_by_id[dst].get("peptide") or ""))
            cx1 = x1 + 0.42 * (x2 - x1)
            cx2 = x2 - 0.42 * (x2 - x1)
            svg.append(
                f'<path d="M {x1:.1f},{y1:.1f} C {cx1:.1f},{y1:.1f} {cx2:.1f},{y2:.1f} {x2:.1f},{y2:.1f}" '
                f'fill="none" stroke="{STYLE_PALETTE["edge"]}" stroke-width="1.3" stroke-dasharray="5,4"/>'
            )
        elif etype == "literature_reports_pmhc" and src in rec_y and dst in pub_y:
            y1 = rec_y[src]
            y2 = pub_y[dst]
            p_is_left = nodes_by_id[dst].get("node_type") == "author_publication"
            if p_is_left:
                x1 = x_author_dot + 5.5
                x2 = cx_rec - _oval_rx(str(nodes_by_id[src].get("peptide") or ""))
                svg.append(
                    f'<path d="M {x1:.1f},{y2:.1f} C {x1 + 90:.1f},{y2:.1f} {x2 - 90:.1f},{y1:.1f} {x2:.1f},{y1:.1f}" '
                    f'fill="none" stroke="{STYLE_PALETTE["edge"]}" stroke-width="1.3"/>'
                )
            else:
                x1 = cx_rec + _oval_rx(str(nodes_by_id[src].get("peptide") or ""))
                x2 = x_lit_dot - 5.5
                cx1 = x1 + 0.45 * (x2 - x1)
                cx2 = x2 - 0.45 * (x2 - x1)
                svg.append(
                    f'<path d="M {x1:.1f},{y1:.1f} C {cx1:.1f},{y1:.1f} {cx2:.1f},{y2:.1f} {x2:.1f},{y2:.1f}" '
                    f'fill="none" stroke="{STYLE_PALETTE["edge"]}" stroke-width="1.3"/>'
                )

    for bx1, bx2, by, allele_txt in brace_specs:
        by_clamped = max(36.0, by)
        svg.append(
            f'<path d="{_horiz_brace_path(bx1, bx2, by_clamped)}" fill="none" '
            f'stroke="{STYLE_PALETTE["muted"]}" stroke-width="1.2"/>'
        )
        svg.append(
            f'<text x="{0.5 * (bx1 + bx2):.1f}" y="{by_clamped - 18.0:.1f}" '
            f'text-anchor="middle" font-family="{FONT_STACK}" font-size="15" '
            f'font-weight="normal" fill="{STYLE_PALETTE["ink"]}">{html.escape(allele_txt)}</text>'
        )

    def _draw_oval(
        cx: float, cy: float, peptide: str, *, is_hist: bool, sub_allele: str | None
    ) -> None:
        rx = _oval_rx(peptide)
        ry = 31.0
        fill = STYLE_PALETTE["hist_fill"] if is_hist else STYLE_PALETTE["rec_fill"]
        stroke = STYLE_PALETTE["hist_stroke"] if is_hist else STYLE_PALETTE["rec_stroke"]
        fsize = 13.5 if len(peptide) <= 12 else (11.5 if len(peptide) <= 16 else 10.0)
        svg.append(
            f'<ellipse cx="{cx:.1f}" cy="{cy:.1f}" rx="{rx:.1f}" ry="{ry:.1f}" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="1.6"/>'
        )
        svg.append(
            f'<text x="{cx:.1f}" y="{cy + fsize * 0.35:.1f}" text-anchor="middle" '
            f'font-family="{FONT_STACK}" font-size="{fsize}" font-weight="normal" '
            f'fill="{STYLE_PALETTE["ink"]}">{html.escape(peptide)}</text>'
        )
        if sub_allele:
            svg.append(
                f'<text x="{cx:.1f}" y="{cy + ry + 15.0:.1f}" text-anchor="middle" '
                f'font-family="{FONT_STACK}" font-size="11.5" font-weight="normal" '
                f'fill="{STYLE_PALETTE["ink"]}">{html.escape(sub_allele)}</text>'
            )

    for hid, hy in hist_y.items():
        pep = str(nodes_by_id[hid].get("peptide") or "")
        _draw_oval(cx_hist, hy, pep, is_hist=True, sub_allele=sub_allele_labels.get(hid))

    for rid, ry_pos in rec_y.items():
        pep = str(nodes_by_id[rid].get("peptide") or "")
        _draw_oval(cx_rec, ry_pos, pep, is_hist=False, sub_allele=sub_allele_labels.get(rid))

    def _draw_pub_block(
        pnode: dict[str, Any],
        cy: float,
        lines: list[str],
        *,
        dot_x: float,
        text_x: float,
        anchor: str,
        dot_color: str,
        text_color: str,
    ) -> None:
        svg.append(f'<circle cx="{dot_x:.1f}" cy="{cy:.1f}" r="5.5" fill="{dot_color}"/>')
        line_h = 16.0
        start_y = cy - ((len(lines) - 1) * line_h) / 2.0 + 4.2
        url = pnode.get("url")
        if url:
            svg.append(f'<a href="{html.escape(str(url))}" target="_blank">')
        for i, ln in enumerate(lines):
            ly = start_y + i * line_h
            svg.append(
                f'<text x="{text_x:.1f}" y="{ly:.1f}" text-anchor="{anchor}" '
                f'font-family="{FONT_STACK}" font-size="12.5" font-weight="normal" '
                f'fill="{text_color}">{html.escape(ln)}</text>'
            )
        if url:
            svg.append("</a>")

    for pnode, py, lines in author_layout:
        _draw_pub_block(
            pnode,
            py,
            lines,
            dot_x=x_author_dot,
            text_x=x_author_dot - 14.0,
            anchor="end",
            dot_color=STYLE_PALETTE["author_pub"],
            text_color=STYLE_PALETTE["author_pub"],
        )

    for pnode, py, lines in lit_layout:
        _draw_pub_block(
            pnode,
            py,
            lines,
            dot_x=x_lit_dot,
            text_x=x_lit_dot + 14.0,
            anchor="start",
            dot_color=STYLE_PALETTE["ext_pub"],
            text_color=STYLE_PALETTE["ink"],
        )

    leg_y = total_height - 22.0
    if has_history:
        svg.append(
            f'<line x1="380" y1="{leg_y:.1f}" x2="426" y2="{leg_y:.1f}" '
            f'stroke="{STYLE_PALETTE["edge"]}" stroke-width="1.4"/>'
        )
        svg.append(
            f'<text x="436" y="{leg_y + 4.2:.1f}" font-family="{FONT_STACK}" font-size="12.5" '
            f'font-weight="normal" fill="{STYLE_PALETTE["ink"]}">Publication link</text>'
        )
        svg.append(
            f'<line x1="570" y1="{leg_y:.1f}" x2="616" y2="{leg_y:.1f}" '
            f'stroke="{STYLE_PALETTE["edge"]}" stroke-width="1.4" stroke-dasharray="5,4"/>'
        )
        svg.append(
            f'<text x="626" y="{leg_y + 4.2:.1f}" font-family="{FONT_STACK}" font-size="12.5" '
            f'font-weight="normal" fill="{STYLE_PALETTE["ink"]}">pMHC similarity</text>'
        )
    else:
        svg.append(
            f'<line x1="470" y1="{leg_y:.1f}" x2="516" y2="{leg_y:.1f}" '
            f'stroke="{STYLE_PALETTE["edge"]}" stroke-width="1.4"/>'
        )
        svg.append(
            f'<text x="526" y="{leg_y + 4.2:.1f}" font-family="{FONT_STACK}" font-size="12.5" '
            f'font-weight="normal" fill="{STYLE_PALETTE["ink"]}">Publication link</text>'
        )

    svg.append("</svg>")
    return "\n".join(svg)


def build_canonical_panel_prompt(panel: Mapping[str, Any]) -> str:
    """Build an authoritative prompt for optional OpenAI-compatible image generation models."""
    nodes_by_id = {str(n["node_id"]): dict(n) for n in (panel.get("nodes") or [])}
    lines = [
        "Create one clean English scientific relationship-network panel for a PDF report on a pure #FFFFFF background.",
        "Use Arial-like regular-weight sans-serif lettering, generous whitespace, thin smooth curved connectors (#667785), and zero arrowheads, boxes, shadows, or gradients.",
        "Exact color roles: recipient publication = small plum dot (#955486) + complete plum title; historical pMHC = pale teal oval (#D7EFE7 fill, #2A997C outline); recommended pMHC = white oval (#427FC0 outline); supporting study publication = small gray dot (#7D8387) + complete dark navy title (#18364A).",
        "EXACT NODES:",
    ]
    for n in nodes_by_id.values():
        ntype = n.get("node_type")
        if ntype in ("author_publication", "literature_source_paper"):
            lines.append(f'- {ntype}: "{n.get("title")}" (draw ONE single dot for this paper)')
        else:
            lines.append(
                f'- {ntype} under MHC brace "{n.get("mhc")}": print ONLY "{n.get("peptide")}" inside the oval'
            )
    lines.append("EXACT EDGES:")
    for e in panel.get("edges") or []:
        s = nodes_by_id.get(str(e.get("source")), {})
        t = nodes_by_id.get(str(e.get("target")), {})
        s_lbl = s.get("title") or f"{s.get('peptide')} ({s.get('mhc')})"
        t_lbl = t.get("title") or f"{t.get('peptide')} ({t.get('mhc')})"
        kind = (
            "dashed pMHC similarity curve"
            if e.get("edge_type") == "pmhc_embedding_similarity"
            else "solid publication curve"
        )
        lines.append(f"- {kind}: {s_lbl!r} <---> {t_lbl!r}")
    lines.append(
        'Bottom legend: solid line "Publication link" and dashed line "pMHC similarity". Preserve every character verbatim.'
    )
    return "\n".join(lines) + "\n"


def _try_generate_image_via_api(prompt: str, out_png: Path) -> bool:
    """Call an OpenAI-compatible /v1/images/generations endpoint when explicitly configured."""
    api_key = os.environ.get("RECOMMENDER_IMAGE_API_KEY", "").strip()
    base_url = os.environ.get("RECOMMENDER_IMAGE_BASE_URL", "").strip().rstrip("/")
    model = os.environ.get("RECOMMENDER_IMAGE_MODEL", "gpt-image-1").strip()
    if not api_key or not base_url:
        return False
    url = base_url if base_url.endswith("/images/generations") else f"{base_url}/images/generations"
    body = json.dumps(
        {
            "model": model,
            "prompt": prompt,
            "size": "1536x1024",
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=90) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        data_list = payload.get("data") or []
        if not data_list:
            return False
        b64 = data_list[0].get("b64_json")
        if not b64:
            return False
        out_png.parent.mkdir(parents=True, exist_ok=True)
        out_png.write_bytes(base64.b64decode(b64))
        return True
    except Exception:
        return False


def render_model_architecture_svg(
    *,
    corpus_label: str = "Domain-matched fine-tuning across human and non-human MHC classes I and II",
) -> str:
    """Render crisp vector schematic of the 150M-parameter ESM-2 TCR-pMHC binding predictor."""
    w, h = 920, 355
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        f'<rect width="{w}" height="{h}" fill="#FFFFFF"/>',
    ]

    def _draw_token_row(
        x0: float, y0: float, label: str, sub: str | None, tokens: list[str], fill: str
    ) -> float:
        svg.append(
            f'<text x="{x0:.1f}" y="{y0 - 8:.1f}" font-family="{FONT_STACK}" font-size="12" '
            f'font-weight="normal" fill="#0F172A">{html.escape(label)}</text>'
        )
        if sub:
            svg.append(
                f'<text x="{x0:.1f}" y="{y0 + 6:.1f}" font-family="{FONT_STACK}" font-size="10.5" '
                f'font-weight="normal" fill="#526575">{html.escape(sub)}</text>'
            )
        ty = y0 + (14.0 if sub else 0.0)
        cx = x0
        for tok in tokens:
            if tok == "…":
                svg.append(
                    f'<text x="{cx + 10:.1f}" y="{ty + 17:.1f}" text-anchor="middle" '
                    f'font-family="{FONT_STACK}" font-size="14" fill="#0F172A">…</text>'
                )
                cx += 22.0
            else:
                svg.append(
                    f'<rect x="{cx:.1f}" y="{ty:.1f}" width="24" height="24" rx="4" '
                    f'fill="{fill}" stroke="#334155" stroke-width="1.0"/>'
                )
                svg.append(
                    f'<text x="{cx + 12:.1f}" y="{ty + 16:.1f}" text-anchor="middle" '
                    f'font-family="{FONT_STACK}" font-size="11.5" fill="#0F172A">{html.escape(tok)}</text>'
                )
                cx += 27.0
        return ty + 12.0

    svg.append(
        f'<text x="34" y="68" text-anchor="middle" font-family="{FONT_STACK}" font-size="12.5" fill="#0F172A">Paired</text>'
    )
    svg.append(
        f'<text x="34" y="84" text-anchor="middle" font-family="{FONT_STACK}" font-size="12.5" fill="#0F172A">TCR</text>'
    )
    svg.append(
        '<path d="M 68,32 Q 61,32 61,40 L 61,67 Q 61,74 55,74 Q 61,74 61,81 L 61,108 Q 61,116 68,116" fill="none" stroke="#334155" stroke-width="1.2"/>'
    )

    svg.append(
        f'<text x="34" y="188" text-anchor="middle" font-family="{FONT_STACK}" font-size="12.5" fill="#0F172A">pMHC</text>'
    )
    svg.append(
        '<path d="M 68,142 Q 61,142 61,150 L 61,179 Q 61,186 55,186 Q 61,186 61,193 L 61,226 Q 61,234 68,234" fill="none" stroke="#334155" stroke-width="1.2"/>'
    )

    y_a = _draw_token_row(82, 34, "CDR3α (≤28 aa)", None, ["C", "A", "S", "…", "F"], "#FAD2C8")
    y_b = _draw_token_row(82, 88, "CDR3β (≤28 aa)", None, ["C", "S", "S", "…", "Y"], "#DFD5F5")
    y_p = _draw_token_row(82, 146, "Peptide (≤30 aa)", None, ["S", "L", "L", "…", "V"], "#CCF0E1")
    y_m = _draw_token_row(
        82, 200, "MHC pseudosequence", "(34 aa)", ["Y", "F", "Q", "…", "A"], "#CBE4F9"
    )

    for ry in (y_a, y_b, y_p, y_m):
        svg.append(
            f'<line x1="216" y1="{ry:.1f}" x2="252" y2="{ry:.1f}" stroke="#334155" stroke-width="1.15"/>'
        )
    svg.append(
        f'<line x1="252" y1="{y_a:.1f}" x2="252" y2="258" stroke="#334155" stroke-width="1.15"/>'
    )
    svg.append('<line x1="252" y1="258" x2="172" y2="258" stroke="#334155" stroke-width="1.15"/>')
    svg.append('<line x1="172" y1="258" x2="172" y2="270" stroke="#334155" stroke-width="1.15"/>')
    svg.append('<polygon points="172,275 168.5,268.5 175.5,268.5" fill="#334155"/>')

    concat_blocks = [
        ("<cls>", 32, "#F1F5F9"),
        ("C A S … F", 66, "#FAD2C8"),
        ("C S S … Y", 66, "#DFD5F5"),
        ("S L L … V", 66, "#CCF0E1"),
        ("Y F Q … A", 66, "#CBE4F9"),
        ("<eos>", 32, "#F1F5F9"),
    ]
    bx = 16.0
    by = 278.0
    for txt, bw, bfill in concat_blocks:
        svg.append(
            f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw}" height="24" '
            f'fill="{bfill}" stroke="#334155" stroke-width="0.9"/>'
        )
        svg.append(
            f'<text x="{bx + bw / 2.0:.1f}" y="{by + 15.5:.1f}" text-anchor="middle" '
            f'font-family="{FONT_STACK}" font-size="9.5" fill="#0F172A">{html.escape(txt)}</text>'
        )
        bx += bw

    svg.append(
        f'<text x="180" y="320" text-anchor="middle" font-family="{FONT_STACK}" font-size="11.5" fill="#0F172A">X-padding and concatenation</text>'
    )
    svg.append(
        f'<text x="180" y="335" text-anchor="middle" font-family="{FONT_STACK}" font-size="10.5" fill="#526575">122 tokens including &lt;cls&gt; and &lt;eos&gt;</text>'
    )

    svg.append('<line x1="348" y1="290" x2="368" y2="290" stroke="#334155" stroke-width="1.2"/>')
    svg.append('<polygon points="374,290 367,286.5 367,293.5" fill="#334155"/>')

    for dx, dy in ((18, -18), (12, -12), (6, -6), (0, 0)):
        svg.append(
            f'<rect x="{380 + dx}" y="{112 + dy}" width="122" height="186" rx="12" '
            f'fill="#FAD5CC" stroke="#334155" stroke-width="1.1"/>'
        )
    svg.append(
        f'<text x="441" y="182" text-anchor="middle" font-family="{FONT_STACK}" font-size="18" fill="#0F172A">ESM-2</text>'
    )
    svg.append(
        f'<text x="441" y="206" text-anchor="middle" font-family="{FONT_STACK}" font-size="11.5" fill="#0F172A">150M parameters</text>'
    )
    svg.append(
        f'<text x="441" y="226" text-anchor="middle" font-family="{FONT_STACK}" font-size="11.5" fill="#0F172A">30 Transformer</text>'
    )
    svg.append(
        f'<text x="441" y="242" text-anchor="middle" font-family="{FONT_STACK}" font-size="11.5" fill="#0F172A">layers</text>'
    )

    svg.append('<line x1="524" y1="192" x2="548" y2="192" stroke="#334155" stroke-width="1.2"/>')
    svg.append('<polygon points="554,192 547,188.5 547,195.5" fill="#334155"/>')

    svg.append(
        f'<text x="578" y="76" text-anchor="middle" font-family="{FONT_STACK}" font-size="12.5" fill="#0F172A">[CLS]</text>'
    )
    svg.append(
        f'<text x="578" y="92" text-anchor="middle" font-family="{FONT_STACK}" font-size="10.5" fill="#526575">640-dimensional</text>'
    )
    svg.append(
        f'<text x="578" y="105" text-anchor="middle" font-family="{FONT_STACK}" font-size="10.5" fill="#526575">representation</text>'
    )
    svg.append('<line x1="578" y1="111" x2="578" y2="129" stroke="#334155" stroke-width="1.1"/>')
    svg.append('<polygon points="578,135 574.5,128.5 581.5,128.5" fill="#334155"/>')

    svg.append(
        '<rect x="558" y="140" width="40" height="15" rx="2.5" fill="#FECACA" stroke="#DC2626" stroke-width="1.3"/>'
    )
    for cy_cell in (162, 182, 202):
        svg.append(
            f'<rect x="558" y="{cy_cell}" width="40" height="14" rx="2.5" fill="#F1F5F9" stroke="#64748B" stroke-width="0.9"/>'
        )
    for dot_y in (225, 233, 241):
        svg.append(f'<circle cx="578" cy="{dot_y}" r="1.8" fill="#334155"/>')
    svg.append(
        '<rect x="558" y="250" width="40" height="14" rx="2.5" fill="#F1F5F9" stroke="#64748B" stroke-width="0.9"/>'
    )

    svg.append(
        '<line x1="598" y1="147.5" x2="636" y2="147.5" stroke="#334155" stroke-width="1.2"/>'
    )
    svg.append('<polygon points="642,147.5 635,144 635,151" fill="#334155"/>')

    svg.append(
        f'<text x="705" y="108" text-anchor="middle" font-family="{FONT_STACK}" font-size="13.5" fill="#0F172A">Binding classifier</text>'
    )
    l1_ys = [134, 158, 182, 206, 230]
    l2_ys = [150, 182, 214]
    l3_ys = [168, 196]
    l_xs = [656, 704, 750]
    for y1 in l1_ys:
        for y2 in l2_ys:
            svg.append(
                f'<line x1="{l_xs[0]}" y1="{y1}" x2="{l_xs[1]}" y2="{y2}" stroke="#64748B" stroke-width="0.85"/>'
            )
    for y2 in l2_ys:
        for y3 in l3_ys:
            svg.append(
                f'<line x1="{l_xs[1]}" y1="{y2}" x2="{l_xs[2]}" y2="{y3}" stroke="#64748B" stroke-width="0.85"/>'
            )
    for lx, lys in zip(l_xs, (l1_ys, l2_ys, l3_ys)):
        for ly in lys:
            svg.append(
                f'<circle cx="{lx}" cy="{ly}" r="8.5" fill="#E2D6F8" stroke="#334155" stroke-width="1.1"/>'
            )

    svg.append(
        f'<text x="704" y="256" text-anchor="middle" font-family="{FONT_STACK}" font-size="11.5" fill="#0F172A">640 → 256 → 64 → 2</text>'
    )
    svg.append(
        f'<text x="704" y="272" text-anchor="middle" font-family="{FONT_STACK}" font-size="10.5" fill="#526575">ReLU; BatchNorm in first two layers</text>'
    )

    svg.append('<line x1="764" y1="182" x2="804" y2="182" stroke="#334155" stroke-width="1.2"/>')
    svg.append('<polygon points="810,182 803,178.5 803,185.5" fill="#334155"/>')
    svg.append(
        f'<text x="786" y="174" text-anchor="middle" font-family="{FONT_STACK}" font-size="10.5" fill="#0F172A">Softmax</text>'
    )
    svg.append(
        '<circle cx="824" cy="170" r="9.5" fill="#FCA5A5" stroke="#334155" stroke-width="1.1"/>'
    )
    svg.append(
        f'<text x="824" y="173.8" text-anchor="middle" font-family="{FONT_STACK}" font-size="10.5" fill="#0F172A">1</text>'
    )
    svg.append(
        '<circle cx="824" cy="195" r="9.5" fill="#F1F5F9" stroke="#334155" stroke-width="1.1"/>'
    )
    svg.append(
        f'<text x="824" y="198.8" text-anchor="middle" font-family="{FONT_STACK}" font-size="10.5" fill="#526575">0</text>'
    )

    svg.append('<line x1="835" y1="170" x2="853" y2="170" stroke="#334155" stroke-width="1.2"/>')
    svg.append('<polygon points="859,170 852,166.5 852,173.5" fill="#334155"/>')
    svg.append(
        f'<text x="886" y="164" text-anchor="middle" font-family="{FONT_STACK}" font-size="12" fill="#0F172A">Binding</text>'
    )
    svg.append(
        f'<text x="886" y="179" text-anchor="middle" font-family="{FONT_STACK}" font-size="12" fill="#0F172A">score</text>'
    )
    svg.append(
        f'<text x="886" y="194" text-anchor="middle" font-family="{FONT_STACK}" font-size="10.5" fill="#526575">(0–1)</text>'
    )

    svg.append(
        '<path d="M 376,306 Q 376,315 388,315 L 570,315 Q 582,315 582,324 Q 582,315 594,315 L 776,315 Q 788,315 788,306" '
        'fill="none" stroke="#526575" stroke-width="1.15"/>'
    )
    svg.append(
        f'<text x="582" y="341" text-anchor="middle" font-family="{FONT_STACK}" font-size="11" fill="#0F172A">{html.escape(corpus_label)}</text>'
    )
    svg.append("</svg>")
    return "\n".join(svg)


def render_tcr_score_distribution_svg(candidate: Mapping[str, Any]) -> str:
    """Render per-target paired TCR binding-score distribution with crisp L-shaped axes."""
    w, h = 540, 224
    x0, x1 = 68.0, 516.0
    plot_x0, plot_x1 = x0 + 10.0, x1 - 8.0
    pw = plot_x1 - plot_x0

    partners = list(candidate.get("predicted_tcr_partners") or [])
    top_scores = [
        max(0.0, min(1.0, float(p.get("binding_score") or 0.0)))
        for p in partners[:3]
        if p.get("binding_score") is not None
    ]
    bins_raw = candidate.get("score_histogram_50bins")

    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        f'<rect width="{w}" height="{h}" fill="#FFFFFF"/>',
    ]

    if isinstance(bins_raw, Sequence) and len(bins_raw) == 50 and sum(int(x) for x in bins_raw) > 0:
        counts = [max(0, int(x)) for x in bins_raw]
        total_n = sum(counts)
        max_c = max(counts)
        log_max = max(1.0, math.ceil(math.log10(max(10, max_c))))
        y_top, y_bot = 26.0, 128.0
        ph = y_bot - y_top

        svg.append(
            f'<text x="{x0:.1f}" y="16" font-family="{FONT_STACK}" font-size="11" fill="#0F172A">Paired TCR score distribution</text>'
        )
        svg.append(
            f'<line x1="{x0:.1f}" y1="{y_top:.1f}" x2="{x0:.1f}" y2="{y_bot:.1f}" stroke="#0F172A" stroke-width="1.0"/>'
        )
        svg.append(
            f'<line x1="{x0:.1f}" y1="{y_bot:.1f}" x2="{x1:.1f}" y2="{y_bot:.1f}" stroke="#0F172A" stroke-width="1.0"/>'
        )

        for exp in range(0, int(log_max) + 1):
            val = 10**exp
            frac = (math.log10(val) - math.log10(0.5)) / (log_max - math.log10(0.5))
            ty = y_bot - frac * ph
            if y_top <= ty <= y_bot:
                svg.append(
                    f'<line x1="{x0 - 3.5:.1f}" y1="{ty:.1f}" x2="{x0:.1f}" y2="{ty:.1f}" stroke="#0F172A" stroke-width="0.9"/>'
                )
                svg.append(
                    f'<text x="{x0 - 7:.1f}" y="{ty + 3.5:.1f}" text-anchor="end" font-family="{FONT_STACK}" font-size="9.5" fill="#0F172A">{val:,}</text>'
                )

        svg.append(
            f'<text x="18" y="{0.5 * (y_top + y_bot):.1f}" text-anchor="middle" '
            f'transform="rotate(-90 18 {0.5 * (y_top + y_bot):.1f})" font-family="{FONT_STACK}" '
            f'font-size="10" fill="#0F172A">Candidates / bin (log10)</text>'
        )

        bw = pw / 50.0
        for b_idx, cnt in enumerate(counts):
            if cnt <= 0:
                continue
            frac = (math.log10(cnt) - math.log10(0.5)) / (log_max - math.log10(0.5))
            bh = max(1.5, frac * ph)
            bx = plot_x0 + b_idx * bw
            svg.append(
                f'<rect x="{bx:.2f}" y="{y_bot - bh:.2f}" width="{max(1.0, bw - 0.4):.2f}" height="{bh:.2f}" fill="{STYLE_PALETTE["hist_bar"]}"/>'
            )

        p50 = candidate.get("score_p50")
        p95 = candidate.get("score_p95")
        stats_parts = []
        if isinstance(p50, (int, float)):
            px = plot_x0 + max(0.0, min(1.0, float(p50))) * pw
            svg.append(
                f'<line x1="{px:.1f}" y1="{y_top:.1f}" x2="{px:.1f}" y2="{y_bot:.1f}" stroke="{STYLE_PALETTE["p50_line"]}" stroke-width="0.9" stroke-dasharray="3,3"/>'
            )
            stats_parts.append(f"P50 {float(p50):.4g}")
        if isinstance(p95, (int, float)):
            px = plot_x0 + max(0.0, min(1.0, float(p95))) * pw
            svg.append(
                f'<line x1="{px:.1f}" y1="{y_top:.1f}" x2="{px:.1f}" y2="{y_bot:.1f}" stroke="{STYLE_PALETTE["p95_line"]}" stroke-width="0.9" stroke-dasharray="3,3"/>'
            )
            stats_parts.append(f"P95 {float(p95):.4g}")
        stats_parts.append(f"n={total_n:,}")
        svg.append(
            f'<text x="{x1 - 4:.1f}" y="{y_top + 10:.1f}" text-anchor="end" font-family="{FONT_STACK}" font-size="9.5" fill="#526575">{" · ".join(stats_parts)}</text>'
        )
    else:
        y_top, y_bot = 30.0, 122.0
        ph = y_bot - y_top
        svg.append(
            f'<text x="{x0:.1f}" y="18" font-family="{FONT_STACK}" font-size="11" fill="#0F172A">Prioritized paired TCR score profile (0–1 scale)</text>'
        )
        svg.append(
            f'<line x1="{x0:.1f}" y1="{y_top:.1f}" x2="{x0:.1f}" y2="{y_bot:.1f}" stroke="#0F172A" stroke-width="1.0"/>'
        )
        svg.append(
            f'<line x1="{x0:.1f}" y1="{y_bot:.1f}" x2="{x1:.1f}" y2="{y_bot:.1f}" stroke="#0F172A" stroke-width="1.0"/>'
        )
        x_mid = plot_x0 + 0.5 * pw
        svg.append(
            f'<line x1="{x_mid:.1f}" y1="{y_top:.1f}" x2="{x_mid:.1f}" y2="{y_bot:.1f}" stroke="#94A3B8" stroke-width="0.9" stroke-dasharray="4,3"/>'
        )
        svg.append(
            f'<text x="{x_mid + 5:.1f}" y="{y_top + 11:.1f}" font-family="{FONT_STACK}" font-size="9" fill="#64748B">0.50</text>'
        )
        for sc in top_scores:
            sx = plot_x0 + sc * pw
            sy = y_bot - max(0.08, sc) * (ph - 16.0)
            svg.append(
                f'<line x1="{sx:.1f}" y1="{y_bot:.1f}" x2="{sx:.1f}" y2="{sy:.1f}" stroke="{STYLE_PALETTE["hist_bar"]}" stroke-width="2.0"/>'
            )
            svg.append(
                f'<circle cx="{sx:.1f}" cy="{sy:.1f}" r="3.8" fill="{STYLE_PALETTE["hist_bar"]}"/>'
            )
        clonotype_noun = "clonotype" if len(top_scores) == 1 else "clonotypes"
        svg.append(
            f'<text x="{plot_x0 + 6:.1f}" y="{y_top + 11:.1f}" text-anchor="start" font-family="{FONT_STACK}" font-size="9.5" fill="#526575">Top {len(top_scores)} {clonotype_noun}</text>'
        )

    ry_top, ry_bot = 144.0, 190.0
    svg.append(
        f'<line x1="{x0:.1f}" y1="{ry_top:.1f}" x2="{x0:.1f}" y2="{ry_bot:.1f}" stroke="#0F172A" stroke-width="1.0"/>'
    )
    svg.append(
        f'<line x1="{x0:.1f}" y1="{ry_bot:.1f}" x2="{x1:.1f}" y2="{ry_bot:.1f}" stroke="#0F172A" stroke-width="1.0"/>'
    )
    svg.append(
        f'<text x="22" y="{0.5 * (ry_top + ry_bot):.1f}" text-anchor="middle" '
        f'transform="rotate(-90 22 {0.5 * (ry_top + ry_bot):.1f})" font-family="{FONT_STACK}" '
        f'font-size="10" fill="#0F172A">Top 3 rank</text>'
    )
    for r_idx in (1, 2, 3):
        ry = ry_top + (r_idx - 0.5) * ((ry_bot - ry_top) / 3.0)
        svg.append(
            f'<line x1="{x0 - 3:.1f}" y1="{ry:.1f}" x2="{x0:.1f}" y2="{ry:.1f}" stroke="#0F172A" stroke-width="0.9"/>'
        )
        svg.append(
            f'<text x="{x0 - 7:.1f}" y="{ry + 3.2:.1f}" text-anchor="end" font-family="{FONT_STACK}" font-size="9" fill="#0F172A">{r_idx}</text>'
        )
        if r_idx <= len(top_scores):
            mx = plot_x0 + top_scores[r_idx - 1] * pw
            pts = f"{mx:.1f},{ry + 4.2:.1f} {mx - 4.2:.1f},{ry - 3.6:.1f} {mx + 4.2:.1f},{ry - 3.6:.1f}"
            svg.append(f'<polygon points="{pts}" fill="{STYLE_PALETTE["top3_marker"]}"/>')

    for tick in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
        tx = plot_x0 + tick * pw
        svg.append(
            f'<line x1="{tx:.1f}" y1="{ry_bot:.1f}" x2="{tx:.1f}" y2="{ry_bot + 3.5:.1f}" stroke="#0F172A" stroke-width="0.9"/>'
        )
        svg.append(
            f'<text x="{tx:.1f}" y="{ry_bot + 14.5:.1f}" text-anchor="middle" font-family="{FONT_STACK}" font-size="9.5" fill="#0F172A">{tick:.1f}</text>'
        )

    svg.append(
        f'<text x="{0.5 * (x0 + x1):.1f}" y="{h - 5:.1f}" text-anchor="middle" font-family="{FONT_STACK}" font-size="10.5" fill="#0F172A">Predicted binding score</text>'
    )
    svg.append("</svg>")
    return "\n".join(svg)


def export_svg_assets(
    svg_text: str,
    *,
    stem_path: Path,
    png_scale: float = 2.0,
) -> dict[str, str]:
    """Write SVG, high-DPI PNG, and vector single-page PDF for a figure."""
    stem_path.parent.mkdir(parents=True, exist_ok=True)
    svg_path = stem_path.with_suffix(".svg")
    png_path = stem_path.with_suffix(".png")
    pdf_path = stem_path.with_suffix(".pdf")

    svg_bytes = svg_text.encode("utf-8")
    svg_path.write_bytes(svg_bytes)
    png_path.write_bytes(cairosvg.svg2png(bytestring=svg_bytes, scale=png_scale))
    pdf_path.write_bytes(cairosvg.svg2pdf(bytestring=svg_bytes))
    return {
        "svg_path": str(svg_path),
        "png_path": str(png_path),
        "pdf_path": str(pdf_path),
    }


def audit_rendered_panel(
    *,
    panel: Mapping[str, Any],
    svg_text: str | None,
    png_path: Path,
    render_mode: str,
) -> dict[str, Any]:
    """Verify verbatim labels, MHC groups, edge counts, and pure-white canvas integrity."""
    issues: list[str] = []
    nodes = list(panel.get("nodes") or [])
    edges = list(panel.get("edges") or [])

    if not png_path.is_file():
        issues.append("missing_png_output")
        w, h = 0, 0
        corner_rgb = (0, 0, 0)
    else:
        with Image.open(png_path) as im:
            rgb = im.convert("RGB")
            w, h = rgb.size
            corner_rgb = rgb.getpixel((2, 2))
            if w < 400 or h < 200:
                issues.append(f"image_too_small:{w}x{h}")
            if min(corner_rgb) < 250:
                issues.append(f"non_white_canvas_corner:{corner_rgb}")

    if svg_text is not None:
        for n in nodes:
            if "peptide" in n:
                pep = html.escape(str(n["peptide"]))
                if f">{pep}</text>" not in svg_text:
                    issues.append(f"missing_peptide_label:{n['peptide']}")
            elif "title" in n:
                words = str(n["title"]).split()
                if words and html.escape(words[0]) not in svg_text:
                    issues.append(f"missing_paper_title_token:{words[0]}")
        if 'font-weight="bold"' in svg_text or "font-weight: bold" in svg_text:
            issues.append("forbidden_bold_typography_in_panel")

    paper_nodes = [n for n in nodes if "title" in n]
    pmhc_nodes = [n for n in nodes if "peptide" in n]
    mhc_counts = dict(sorted(Counter(str(n.get("mhc") or "") for n in pmhc_nodes).items()))
    solid_count = sum(1 for e in edges if e.get("edge_type") != "pmhc_embedding_similarity")
    dashed_count = sum(1 for e in edges if e.get("edge_type") == "pmhc_embedding_similarity")

    return {
        "panel_id": panel.get("panel_id"),
        "render_mode": render_mode,
        "pass": len(issues) == 0,
        "image_dimensions_px": [w, h],
        "canvas_corner_rgb": list(corner_rgb),
        "checks": {
            "paper_node_count": len(paper_nodes),
            "pmhc_node_count": len(pmhc_nodes),
            "mhc_groups": mhc_counts,
            "solid_publication_edges": solid_count,
            "dashed_similarity_edges": dashed_count,
            "bold_free_typography": "forbidden_bold_typography_in_panel" not in issues,
        },
        "issues": issues,
    }


def render_researcher_visual_suite(
    *,
    researcher: ResearcherRecord,
    candidates: Sequence[Mapping[str, Any]],
    targets: Mapping[str, Mapping[str, Any]],
    known_papers: Mapping[str, Mapping[str, Any]],
    embeddings: Mapping[str, np.ndarray],
    figures_dir: Path,
    render_mode: str = "vector",
    max_targets_per_panel: int = 5,
    include_model_architecture: bool = True,
    include_score_distributions: bool = True,
) -> dict[str, Any]:
    """Generate and audit the complete figure suite for one researcher report."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    mode = str(render_mode or "vector").strip().lower()
    if mode not in {"vector", "image_gen", "auto"}:
        mode = "vector"

    panels = build_research_context_panels(
        researcher=researcher,
        candidates=candidates,
        targets=targets,
        known_papers=known_papers,
        embeddings=embeddings,
        max_targets_per_panel=max_targets_per_panel,
    )

    rendered_panels: list[dict[str, Any]] = []
    audits: list[dict[str, Any]] = []
    for p_spec in panels:
        idx = int(p_spec["panel_index"])
        stem = figures_dir / f"research_network_panel_{idx:02d}"
        prompt_text = build_canonical_panel_prompt(p_spec)
        (figures_dir / f"research_network_panel_{idx:02d}_prompt.txt").write_text(
            prompt_text, encoding="utf-8"
        )
        (figures_dir / f"research_network_panel_{idx:02d}_manifest.json").write_text(
            json.dumps(p_spec, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )

        svg_text = render_research_network_svg(p_spec)
        assets = export_svg_assets(svg_text, stem_path=stem, png_scale=2.0)
        used_mode = "vector"
        if mode in {"image_gen", "auto"}:
            img_png = figures_dir / f"research_network_panel_{idx:02d}_imagegen.png"
            if _try_generate_image_via_api(prompt_text, img_png):
                assets["png_path"] = str(img_png)
                used_mode = "image_gen"

        audit = audit_rendered_panel(
            panel=p_spec,
            svg_text=svg_text if used_mode == "vector" else None,
            png_path=Path(assets["png_path"]),
            render_mode=used_mode,
        )
        audits.append(audit)
        rendered_panels.append(
            {
                **p_spec,
                "render_mode": used_mode,
                "svg": svg_text,
                **assets,
                "audit": audit,
            }
        )

    model_arch: dict[str, Any] | None = None
    if include_model_architecture:
        arch_svg = render_model_architecture_svg()
        arch_assets = export_svg_assets(
            arch_svg, stem_path=figures_dir / "esm2_binding_architecture", png_scale=2.0
        )
        model_arch = {"svg": arch_svg, **arch_assets}

    distributions_by_target: dict[str, dict[str, Any]] = {}
    if include_score_distributions:
        for cand in candidates:
            tid = str(cand["target_id"])
            rank = int(cand.get("rank") or 0)
            dist_svg = render_tcr_score_distribution_svg(cand)
            dist_assets = export_svg_assets(
                dist_svg,
                stem_path=figures_dir / f"target_{rank:02d}_score_distribution",
                png_scale=2.0,
            )
            distributions_by_target[tid] = {"svg": dist_svg, **dist_assets}

    audit_summary = {
        "status": "PASS" if all(a["pass"] for a in audits) else "FAIL",
        "panel_count": len(rendered_panels),
        "panel_audits": audits,
    }
    (figures_dir / "visual_audit.json").write_text(
        json.dumps(audit_summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return {
        "status": audit_summary["status"],
        "figures_dir": str(figures_dir),
        "panels": rendered_panels,
        "model_architecture": model_arch,
        "score_distributions": distributions_by_target,
        "audit_summary": audit_summary,
    }
