"""Evidence-grounded visual PDF, HTML, Markdown report and email synthesis for RecommenderAgent."""

from __future__ import annotations

from collections.abc import Mapping
import html
import io
import json
import os
from pathlib import Path
import re
from typing import Any

import pymupdf

from connectors.chat_json_client import ChatJsonClient

from .scoring import ResearcherRecord
from .visuals import (
    _norm_doi,
    _paper_url,
    render_researcher_visual_suite,
)

REPORT_NARRATIVE_PROMPT = """You write concise, direct scientific summaries for a personalized TCR-pMHC research report.
Strict rules:
- Use ONLY the supplied published pMHC records, candidate pMHC metadata, and supporting DOIs.
- Never invent DOIs, paper titles, sequences, MHC alleles, or experimental measurements.
- Write concise, direct academic English that accurately distinguishes published experimental records (cited by DOI) from computational target and TCR predictions, without repetitive boilerplate disclaimers.
- Never use internal variable or schema terms such as "visible history", "visible target", "evidence_paper_id", "target_relevance_score", or "predicted TCR count"; refer naturally to "published pMHC records" and cite references as "(DOI: 10.xxxx/...)".
Return a single JSON object with keys:
- executive_summary (string, 2 concise sentences linking the researcher's published pMHC targets to the recommended targets)
- candidate_rationales (object mapping target_id -> 1 concise sentence explaining biological/MHC alignment and citing supplied DOIs as "(DOI: 10.xxxx/...)")
- email_intro (string, 1-2 concise professional sentences introducing the recommended targets and attached report)
"""


def _plural(count: int, singular: str, plural: str | None = None) -> str:
    word = singular if count == 1 else (plural or f"{singular}s")
    return f"{count} {word}"


def _clean_llm_prose(text: str) -> str:
    cleaned = str(text or "").strip()
    cleaned = re.sub(r"\bevidence_paper_ids?\s*:?\s*", "", cleaned, flags=re.I)
    cleaned = re.sub(r"\bdoi:(10\.\d{4,9}/)", r"DOI: \1", cleaned, flags=re.I)
    cleaned = re.sub(r"\bvisible history\b", "published work", cleaned, flags=re.I)
    cleaned = re.sub(
        r"\bvisible\s+([A-Za-z0-9*:-]+\s+target)", r"published \1", cleaned, flags=re.I
    )
    return cleaned


def _salutation_for_name(display_name: str, researcher_id: str) -> str:
    raw = str(display_name or "").strip()
    if not raw or raw == researcher_id or any(ch.isdigit() for ch in raw):
        return "Dear Colleague,"
    tokens = [t.strip(",.") for t in raw.split() if t.strip(",.")]
    lowered = {t.lower() for t in tokens}
    if not tokens or lowered & {"lab", "group", "team", "investigator", "author", "center"}:
        return "Dear Colleague,"
    surname = tokens[-1]
    if len(surname) <= 1 or not surname[0].isalpha():
        return "Dear Colleague,"
    return f"Dear Dr. {surname},"


def _format_vj_genes(partner: Mapping[str, Any]) -> str:
    av = str(partner.get("trav") or partner.get("v_alpha") or partner.get("alpha_v") or "").strip()
    aj = str(partner.get("traj") or partner.get("j_alpha") or partner.get("alpha_j") or "").strip()
    bv = str(partner.get("trbv") or partner.get("v_beta") or partner.get("beta_v") or "").strip()
    bj = str(partner.get("trbj") or partner.get("j_beta") or partner.get("beta_j") or "").strip()
    parts: list[str] = []
    if av or aj:
        parts.append(f"α: {' / '.join(x for x in (av, aj) if x)}")
    if bv or bj:
        parts.append(f"β: {' / '.join(x for x in (bv, bj) if x)}")
    return " · ".join(parts) if parts else "—"


def synthesize_narrative(
    client: ChatJsonClient | None,
    *,
    display_name: str,
    profile: Mapping[str, Any],
    visible_history: list[dict[str, Any]],
    candidates: list[dict[str, Any]],
    use_llm: bool = True,
) -> dict[str, Any]:
    """Generate LLM-authored narrative with deterministic fallback and strict ID scoping."""
    default_summary = str(
        profile.get("text_summary")
        or (
            f"Published work documents {_plural(len(visible_history), 'curated pMHC record')}; "
            f"the recommended targets below align with the same host species and MHC class scope."
        )
    )
    fallback_rationales = {
        str(c["target_id"]): _clean_llm_prose(
            f"Prioritized at rank #{c['rank']} by representation similarity to your published pMHC targets "
            f"({', '.join(str(x) for x in (c.get('evidence_paper_ids') or ['curated corpus'])[:3])})."
        )
        for c in candidates
    }
    fallback = {
        "executive_summary": _clean_llm_prose(default_summary),
        "candidate_rationales": fallback_rationales,
        "email_intro": (
            f"Based on {_plural(len(visible_history), 'documented pMHC record')} in your published studies, "
            f"our agent selected {_plural(len(candidates), 'related pMHC candidate')} and ranked paired α/β TCR sequences for each target."
        ),
    }
    if not use_llm or client is None or not hasattr(client, "complete_json"):
        return fallback
    try:
        payload = {
            "researcher_name": display_name,
            "research_focus_summary": dict(profile),
            "published_pmhc_records": visible_history[:12],
            "recommended_candidates": [
                {
                    "rank": c["rank"],
                    "target_id": c["target_id"],
                    "peptide_sequence": c.get("peptide_sequence"),
                    "mhc_allele": c.get("mhc_allele"),
                    "mhc_class": c.get("mhc_class"),
                    "mhc_species": c.get("mhc_species"),
                    "supporting_dois": [
                        _norm_doi(str(x)) or str(x) for x in (c.get("evidence_paper_ids") or [])
                    ],
                }
                for c in candidates
            ],
        }
        resp = client.complete_json(
            system=REPORT_NARRATIVE_PROMPT,
            user=json.dumps(payload, ensure_ascii=False, indent=2),
            max_tokens=1200,
        )
        if not isinstance(resp, Mapping) or "executive_summary" not in resp:
            return fallback
        cand_rats = resp.get("candidate_rationales")
        merged_rats = dict(fallback_rationales)
        if isinstance(cand_rats, Mapping):
            for tid in fallback_rationales:
                val = cand_rats.get(tid)
                if isinstance(val, str) and val.strip():
                    merged_rats[tid] = _clean_llm_prose(val)
        return {
            "executive_summary": _clean_llm_prose(
                str(resp.get("executive_summary") or default_summary)
            ),
            "candidate_rationales": merged_rats,
            "email_intro": _clean_llm_prose(
                str(resp.get("email_intro") or fallback["email_intro"])
            ),
        }
    except Exception:
        return fallback


def _pdf_escape(text: str) -> str:
    ascii_safe = text.encode("latin-1", errors="replace").decode("latin-1")
    return ascii_safe.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def render_pdf_report(md_lines: list[str], pdf_path: Path) -> Path:
    """Low-level fallback text PDF writer (%PDF-1.4) for raw Markdown line lists."""
    import textwrap

    wrapped_lines: list[tuple[str, bool]] = []
    for raw in md_lines:
        s = raw.strip()
        if not s:
            wrapped_lines.append(("", False))
            continue
        is_header = s.startswith("#")
        clean = s.lstrip("#").strip().replace("`", "").replace("**", "")
        width = 78 if is_header else 92
        chunks = textwrap.wrap(clean, width=width) or [""]
        for ch in chunks:
            wrapped_lines.append((ch, is_header))

    lines_per_page = 48
    pages = [
        wrapped_lines[i : i + lines_per_page]
        for i in range(0, max(1, len(wrapped_lines)), lines_per_page)
    ]

    objects: list[bytes] = []

    def add_obj(body: bytes) -> int:
        objects.append(body)
        return len(objects)

    font_reg_id = add_obj(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    font_bold_id = add_obj(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>")
    pages_placeholder_id = add_obj(b"")

    page_ids: list[int] = []
    for page_lines in pages:
        cmds = [b"BT", b"50 755 Td"]
        for idx_l, (line_txt, is_hdr) in enumerate(page_lines):
            if idx_l > 0:
                cmds.append(b"0 -14 Td")
            if not line_txt:
                continue
            font_ref = b"/F2 11 Tf" if is_hdr else b"/F1 9.5 Tf"
            esc = _pdf_escape(line_txt).encode("latin-1")
            cmds.append(font_ref + b" (" + esc + b") Tj")
        cmds.append(b"ET")
        stream_bytes = b"\n".join(cmds)
        content_id = add_obj(
            f"<< /Length {len(stream_bytes)} >>\nstream\n".encode("ascii")
            + stream_bytes
            + b"\nendstream"
        )
        p_id = add_obj(
            (
                f"<< /Type /Page /Parent {pages_placeholder_id} 0 R "
                f"/MediaBox [0 0 612 792] "
                f"/Resources << /Font << /F1 {font_reg_id} 0 R /F2 {font_bold_id} 0 R >> >> "
                f"/Contents {content_id} 0 R >>"
            ).encode("ascii")
        )
        page_ids.append(p_id)

    kids_str = " ".join(f"{pid} 0 R" for pid in page_ids)
    objects[pages_placeholder_id - 1] = (
        f"<< /Type /Pages /Kids [{kids_str}] /Count {len(page_ids)} >>".encode("ascii")
    )
    catalog_id = add_obj(f"<< /Type /Catalog /Pages {pages_placeholder_id} 0 R >>".encode("ascii"))

    buf = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for obj_idx, obj_body in enumerate(objects, start=1):
        offsets.append(len(buf))
        buf.extend(f"{obj_idx} 0 obj\n".encode("ascii"))
        buf.extend(obj_body)
        buf.extend(b"\nendobj\n")

    xref_pos = len(buf)
    buf.extend(f"xref\n0 {len(objects) + 1}\n".encode("ascii"))
    buf.extend(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        buf.extend(f"{off:010d} 00000 n \n".encode("ascii"))
    buf.extend(
        (
            f"trailer\n<< /Size {len(objects) + 1} /Root {catalog_id} 0 R >>\n"
            f"startxref\n{xref_pos}\n%%EOF\n"
        ).encode("ascii")
    )
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    pdf_path.write_bytes(bytes(buf))
    return pdf_path


_PDF_STORY_CSS = """
body {
    font-family: sans-serif;
    font-size: 9.4pt;
    line-height: 1.42;
    color: #0F172A;
    background-color: #FFFFFF;
}
h1 {
    font-size: 17.5pt;
    font-weight: normal;
    color: #18364A;
    text-align: center;
    margin-top: 0pt;
    margin-bottom: 10pt;
}
h2 {
    font-size: 13.5pt;
    font-weight: normal;
    color: #18364A;
    margin-top: 2pt;
    margin-bottom: 6pt;
}
h3 {
    font-size: 10.5pt;
    font-weight: normal;
    color: #18364A;
    margin-top: 8pt;
    margin-bottom: 4pt;
}
p {
    margin-top: 0pt;
    margin-bottom: 6pt;
    color: #1E293B;
}
.muted {
    color: #475569;
    font-size: 8.7pt;
}
.doi {
    color: #075985;
}
.mono {
    font-family: monospace;
    font-size: 8.3pt;
    color: #0F172A;
}
table {
    width: 100%;
    border-collapse: collapse;
    margin-top: 4pt;
    margin-bottom: 8pt;
}
th {
    background-color: #1B4965;
    color: #FFFFFF;
    font-size: 8.4pt;
    font-weight: normal;
    padding: 4.5pt 6pt;
    text-align: left;
    border: 0.5pt solid #1B4965;
}
td {
    background-color: #FFFFFF;
    color: #0F172A;
    font-size: 8.3pt;
    padding: 4.5pt 6pt;
    vertical-align: top;
    border: 0.5pt solid #D9E2EC;
}
"""


def _story_to_pdf_doc(
    html_fragment: str,
    *,
    mediabox: pymupdf.Rect,
    margins: tuple[float, float, float, float] = (40.0, 38.0, 40.0, 46.0),
) -> pymupdf.Document:
    """Render an HTML section into one or more crisp vector A4 PDF pages."""
    buf = io.BytesIO()
    full_html = (
        f"<html><head><style>{_PDF_STORY_CSS}</style></head><body>{html_fragment}</body></html>"
    )
    story = pymupdf.Story(html=full_html)
    writer = pymupdf.DocumentWriter(buf)
    left, top, right, bottom = margins
    where = pymupdf.Rect(left, top, mediabox.width - right, mediabox.height - bottom)
    more = 1
    while more:
        dev = writer.begin_page(mediabox)
        more, _ = story.place(where)
        story.draw(dev)
        writer.end_page()
    writer.close()
    return pymupdf.open(stream=buf.getvalue(), filetype="pdf")


def _embed_figure_centered(
    page: pymupdf.Page,
    *,
    pdf_path: str | None,
    png_path: str | None,
    box: pymupdf.Rect,
    prefer_raster: bool = False,
) -> float:
    """Embed a vector single-page PDF (or raster PNG) proportionally inside box; return bottom y."""
    if not prefer_raster and pdf_path and Path(pdf_path).is_file():
        with pymupdf.open(pdf_path) as fig_doc:
            src_rect = fig_doc[0].rect
            scale = min(
                box.width / max(1.0, src_rect.width), box.height / max(1.0, src_rect.height)
            )
            w = src_rect.width * scale
            h = src_rect.height * scale
            x0 = box.x0 + 0.5 * (box.width - w)
            target = pymupdf.Rect(x0, box.y0, x0 + w, box.y0 + h)
            page.show_pdf_page(target, fig_doc, 0)
            return target.y1
    if png_path and Path(png_path).is_file():
        page.insert_image(box, filename=png_path, keep_proportion=True)
        return box.y1
    return box.y0


def _format_paper_citation(
    pid: str, known_papers: Mapping[str, Mapping[str, Any]]
) -> tuple[str, str | None, str | None]:
    meta = known_papers.get(pid) or {}
    doi = _norm_doi(str(meta.get("doi") or pid))
    title = str(meta.get("title") or "").strip().rstrip(";").strip()
    url = _paper_url(pid, meta)
    if title and doi:
        return f"{title} (DOI: {doi})", doi, url
    if doi:
        return f"DOI: {doi}", doi, url
    if title:
        return f"{title} ({pid})", None, url
    return str(pid), None, url


def render_visual_pdf_report(
    *,
    brief: Mapping[str, Any],
    narrative: Mapping[str, Any],
    known_papers: Mapping[str, Mapping[str, Any]],
    visual_suite: Mapping[str, Any],
    pdf_path: Path,
    candidate_pool_size: int | None = None,
) -> Path:
    """Assemble a multi-page vector PDF report with embedded network panels, model diagram, and score distributions."""
    mediabox = pymupdf.paper_rect("a4")  # 595 x 842 pt
    doc = pymupdf.open()

    rid = str(brief["researcher_id"])
    display_name = str(brief.get("display_name") or rid)
    salutation = _salutation_for_name(display_name, rid)
    candidates = list(brief.get("recommended_candidates") or [])
    rationales = (
        narrative.get("candidate_rationales")
        if isinstance(narrative.get("candidate_rationales"), Mapping)
        else {}
    )
    exec_summary = str(narrative.get("executive_summary") or "").strip()
    all_dois_for_linking: set[str] = set()

    # --- Section 1 (Page 1+): Title, Salutation, Executive Summary & Top Targets Overview Table ---
    overview_rows: list[str] = []
    for cand in candidates:
        partners = list(cand.get("predicted_tcr_partners") or [])[:3]
        if partners:
            tcr_lines = "<br/>".join(
                f"TCR {idx}. <span class='mono'>α {html.escape(str(p.get('cdr3_alpha') or '-'))} / "
                f"β {html.escape(str(p.get('cdr3_beta') or '-'))}</span> · {float(p.get('binding_score') or 0.0):.6f}"
                for idx, p in enumerate(partners, start=1)
            )
        else:
            tcr_lines = "<span class='muted'>Paired TCR ranking pending</span>"
        overview_rows.append(
            "<tr>"
            f"<td width='31%'>Target {int(cand['rank'])} · {html.escape(str(cand.get('peptide_sequence') or ''))} / "
            f"{html.escape(str(cand.get('mhc_allele') or ''))}</td>"
            f"<td width='69%'>{tcr_lines}</td>"
            "</tr>"
        )

    page1_html = (
        "<h1>pMHC Targets and Paired TCR Candidates<br/>Linked to Your Published Research</h1>"
        f"<p>{html.escape(salutation)}</p>"
        f"<p class='muted'>Drawing on the pMHC targets documented in your published work, this report presents "
        f"{_plural(len(candidates), 'related pMHC candidate')} and top-ranked paired α/β TCR sequences for each target, "
        "together with available TCR sequence annotations, score profiles, and supporting literature references.</p>"
        + (f"<p>{html.escape(exec_summary)}</p>" if exec_summary else "")
        + f"<h2>Top {len(candidates)} Recommended pMHC Targets</h2>"
        + "<table><thead><tr>"
        + "<th width='31%'>Target rank · pMHC target</th>"
        + "<th width='69%'>Top paired TCR candidates · predicted binding score</th>"
        + "</tr></thead><tbody>"
        + "".join(overview_rows)
        + "</tbody></table>"
    )
    sec1_doc = _story_to_pdf_doc(page1_html, mediabox=mediabox)
    doc.insert_pdf(sec1_doc)
    sec1_doc.close()

    # --- Section 2: Research Context Network Panel(s) + Supporting Publications ---
    panels = list(visual_suite.get("panels") or [])
    own_papers = list(dict.fromkeys(str(p) for p in (brief.get("visible_history_paper_ids") or [])))
    pub_items_html: list[str] = []
    for pid in own_papers[:12]:
        cite_txt, doi_val, _ = _format_paper_citation(pid, known_papers)
        if doi_val:
            all_dois_for_linking.add(doi_val)
        pub_items_html.append(f"<p class='doi'>{html.escape(cite_txt)}</p>")

    if panels:
        for p_idx, p_entry in enumerate(panels):
            page = doc.new_page(width=mediabox.width, height=mediabox.height)
            y_cursor = 38.0
            if p_idx == 0:
                hdr_doc = _story_to_pdf_doc(
                    "<h2>Research Context Linking Your Publications to Candidate Targets</h2>"
                    "<p class='muted'>Our agent reviewed the pMHC targets documented in your publications and "
                    "identified related pMHC candidates across the literature. Solid curves denote documented "
                    "publication-to-target provenance; dashed curves denote representation similarity between "
                    "your published pMHCs and recommended targets.</p>",
                    mediabox=pymupdf.Rect(0, 0, mediabox.width, 130),
                    margins=(40.0, 34.0, 40.0, 6.0),
                )
                page.show_pdf_page(pymupdf.Rect(0, 0, mediabox.width, 130), hdr_doc, 0)
                hdr_doc.close()
                y_cursor = 122.0

            is_last_panel = p_idx == len(panels) - 1
            fig_bottom_limit = 610.0 if (is_last_panel and pub_items_html) else 778.0
            used_bottom = _embed_figure_centered(
                page,
                pdf_path=p_entry.get("pdf_path"),
                png_path=p_entry.get("png_path"),
                box=pymupdf.Rect(34.0, y_cursor, mediabox.width - 34.0, fig_bottom_limit),
                prefer_raster=(p_entry.get("render_mode") == "image_gen"),
            )

            if is_last_panel and pub_items_html:
                pubs_html = "<h3>Supporting publications</h3>" + "".join(pub_items_html)
                avail_h = 792.0 - (used_bottom + 14.0)
                if avail_h >= 120.0:
                    pubs_doc = _story_to_pdf_doc(
                        pubs_html,
                        mediabox=pymupdf.Rect(0, 0, mediabox.width, avail_h),
                        margins=(40.0, 6.0, 40.0, 6.0),
                    )
                    if len(pubs_doc) == 1:
                        page.show_pdf_page(
                            pymupdf.Rect(
                                0, used_bottom + 12.0, mediabox.width, used_bottom + 12.0 + avail_h
                            ),
                            pubs_doc,
                            0,
                        )
                        pubs_doc.close()
                    else:
                        pubs_doc.close()
                        full_pubs_doc = _story_to_pdf_doc(pubs_html, mediabox=mediabox)
                        doc.insert_pdf(full_pubs_doc)
                        full_pubs_doc.close()
                else:
                    full_pubs_doc = _story_to_pdf_doc(pubs_html, mediabox=mediabox)
                    doc.insert_pdf(full_pubs_doc)
                    full_pubs_doc.close()

    # --- Section 3: Model Architecture and Ranking Method ---
    model_arch = visual_suite.get("model_architecture")
    if isinstance(model_arch, Mapping):
        arch_page = doc.new_page(width=mediabox.width, height=mediabox.height)
        top_doc = _story_to_pdf_doc(
            "<h2>Model Architecture and Ranking Method</h2>"
            "<p class='muted'>Domain-matched 150-million-parameter ESM-2 sequence models are fine-tuned on "
            "curated paired TCR–pMHC interaction records across human and non-human MHC class I and class II. "
            "Each candidate pMHC target is evaluated using the binding model and paired α/β TCR repertoire "
            "matched to its host species and MHC class.</p>",
            mediabox=pymupdf.Rect(0, 0, mediabox.width, 130),
            margins=(40.0, 34.0, 40.0, 6.0),
        )
        arch_page.show_pdf_page(pymupdf.Rect(0, 0, mediabox.width, 130), top_doc, 0)
        top_doc.close()

        arch_bottom = _embed_figure_centered(
            arch_page,
            pdf_path=model_arch.get("pdf_path"),
            png_path=model_arch.get("png_path"),
            box=pymupdf.Rect(36.0, 134.0, mediabox.width - 36.0, 370.0),
        )
        pool_clause = (
            f"Candidate pool: {candidate_pool_size:,} curated pMHC targets (excluding targets already documented in your publications)."
            if candidate_pool_size
            else "Candidate pool: curated pMHC targets matched by host species and MHC class (excluding targets already documented in your publications)."
        )
        bot_doc = _story_to_pdf_doc(
            "<p>ESM-2 (150M) encodes the concatenated CDR3α, CDR3β, peptide, and 34-residue MHC pseudosequence "
            "(122 tokens including &lt;cls&gt; and &lt;eos&gt;). Its 640-dimensional [CLS] representation feeds a "
            "three-layer classifier (640 → 256 → 64 → 2); softmax class 1 provides the predicted binding score.</p>"
            "<p>Target-ranking method: candidate pMHC targets are prioritized by relevance to your published pMHC "
            "profile using fine-tuned layer-30 pMHC representations and longitudinal antigen-presentation features.</p>"
            f"<p>{html.escape(pool_clause)}</p>"
            "<p>Paired TCR candidate selection: canonical paired CDR3α/β clonotypes matched by target species and "
            "MHC class are ranked per target, excluding literature-documented positive TCRs for that target and "
            "retaining top candidates with distinct core α and β chains.</p>",
            mediabox=pymupdf.Rect(0, 0, mediabox.width, 792.0 - (arch_bottom + 18.0)),
            margins=(40.0, 8.0, 40.0, 10.0),
        )
        arch_page.show_pdf_page(
            pymupdf.Rect(0, arch_bottom + 14.0, mediabox.width, 792.0),
            bot_doc,
            0,
        )
        bot_doc.close()

    # --- Section 4: Per-Target Detail Pages ---
    distributions = visual_suite.get("score_distributions") or {}
    for idx_c, cand in enumerate(candidates, start=1):
        tid = str(cand["target_id"])
        pep = str(cand.get("peptide_sequence") or "")
        mhc = str(cand.get("mhc_allele") or "")
        mhc_cls = str(cand.get("mhc_class") or "—")
        mhc_sp = str(cand.get("mhc_species") or "—")
        rel_score = float(cand.get("interest_score") or 0.0)
        rat_text = str(rationales.get(tid) or "").strip()
        partners = list(cand.get("predicted_tcr_partners") or [])[:3]

        tcr_rows_html: list[str] = []
        seq_notes_html: list[str] = []
        for p_rank, p in enumerate(partners, start=1):
            ca = str(p.get("cdr3_alpha") or "—")
            cb = str(p.get("cdr3_beta") or "—")
            vj = _format_vj_genes(p)
            bscore = float(p.get("binding_score") or 0.0)
            tcr_rows_html.append(
                "<tr>"
                f"<td width='8%'>{p_rank}</td>"
                f"<td width='24%'><span class='mono'>{html.escape(ca)}</span></td>"
                f"<td width='24%'><span class='mono'>{html.escape(cb)}</span></td>"
                f"<td width='26%'>{html.escape(vj)}</td>"
                f"<td width='18%'>{bscore:.6f}</td>"
                "</tr>"
            )
            full_a = str(p.get("alpha_aa") or p.get("full_alpha_sequence") or "").strip()
            full_b = str(p.get("beta_aa") or p.get("full_beta_sequence") or "").strip()
            if full_a or full_b:
                seq_notes_html.append(
                    f"<p>Target {idx_c} · TCR candidate {p_rank} (<span class='mono'>{html.escape(ca)} / {html.escape(cb)}</span>):<br/>"
                    + (
                        f"α variable domain: <span class='mono'>{html.escape(full_a)}</span><br/>"
                        if full_a
                        else ""
                    )
                    + (
                        f"β variable domain: <span class='mono'>{html.escape(full_b)}</span>"
                        if full_b
                        else ""
                    )
                    + "</p>"
                )
            elif vj != "—":
                seq_notes_html.append(
                    f"<p class='muted'>Target {idx_c} · TCR candidate {p_rank} (<span class='mono'>{html.escape(ca)} / {html.escape(cb)}</span>): "
                    f"V/J gene annotation {html.escape(vj)} recorded in source literature.</p>"
                )

        top_html = (
            ("<h2>Recommended Target Details</h2>" if idx_c == 1 else "")
            + f"<h2>Target {idx_c} · {html.escape(pep)} / {html.escape(mhc)}</h2>"
            + f"<p>MHC: {html.escape(mhc)} · Peptide: {html.escape(pep)} · Class: {html.escape(mhc_cls)} · "
            + f"Species: {html.escape(mhc_sp)} · Target relevance score: {rel_score:.4f}</p>"
            + (f"<p class='muted'>{html.escape(rat_text)}</p>" if rat_text else "")
            + "<h3>Top paired TCR candidates from the binding model</h3>"
            + (
                "<table><thead><tr>"
                "<th width='8%'>Rank</th><th width='24%'>CDR3α</th><th width='24%'>CDR3β</th>"
                "<th width='26%'>V/J genes (α / β)</th><th width='18%'>Predicted binding score</th>"
                "</tr></thead><tbody>" + "".join(tcr_rows_html) + "</tbody></table>"
                if tcr_rows_html
                else "<p class='muted'>No pre-computed paired TCR candidates attached for this target.</p>"
            )
        )

        t_page = doc.new_page(width=mediabox.width, height=mediabox.height)
        top_sec = _story_to_pdf_doc(
            top_html,
            mediabox=pymupdf.Rect(0, 0, mediabox.width, 350.0),
            margins=(40.0, 34.0, 40.0, 6.0),
        )
        top_blocks = top_sec[0].get_text("blocks")
        actual_top_bottom = max((float(b[3]) for b in top_blocks), default=240.0)
        t_page.show_pdf_page(pymupdf.Rect(0, 0, mediabox.width, 350.0), top_sec, 0)
        top_sec.close()

        y_after_top = actual_top_bottom + 16.0
        dist_entry = distributions.get(tid) if isinstance(distributions, Mapping) else None
        if isinstance(dist_entry, Mapping) and partners:
            y_after_top = (
                _embed_figure_centered(
                    t_page,
                    pdf_path=dist_entry.get("pdf_path"),
                    png_path=dist_entry.get("png_path"),
                    box=pymupdf.Rect(58.0, y_after_top, mediabox.width - 96.0, y_after_top + 186.0),
                )
                + 10.0
            )

        eids = [str(x) for x in (cand.get("evidence_paper_ids") or [])]
        lit_lines: list[str] = []
        for pid in eids[:3]:
            cite_txt, doi_val, _ = _format_paper_citation(pid, known_papers)
            if doi_val:
                all_dois_for_linking.add(doi_val)
            lit_lines.append(f"<p class='doi'>• {html.escape(cite_txt)}</p>")
        if len(eids) > 3:
            lit_lines.append(
                f"<p class='muted'>+{_plural(len(eids) - 3, 'additional linked publication')} in the curated corpus.</p>"
            )

        bot_html = (
            (
                "<p class='muted'>Orange triangle markers indicate the Top 3 paired TCR candidates on the [0, 1] binding-score axis.</p>"
                if isinstance(dist_entry, Mapping) and partners
                else ""
            )
            + f"<h3>Supporting literature for this pMHC ({len(eids)} linked publication{'s' if len(eids) != 1 else ''})</h3>"
            + (
                "".join(lit_lines)
                if lit_lines
                else "<p class='muted'>Curated candidate target record.</p>"
            )
            + "".join(seq_notes_html)
        )
        rem_h = max(120.0, 792.0 - y_after_top)
        bot_sec = _story_to_pdf_doc(
            bot_html,
            mediabox=pymupdf.Rect(0, 0, mediabox.width, rem_h),
            margins=(40.0, 4.0, 40.0, 8.0),
        )
        t_page.show_pdf_page(
            pymupdf.Rect(0, y_after_top, mediabox.width, y_after_top + rem_h),
            bot_sec,
            0,
        )
        bot_sec.close()

    # --- Final Pass: Footer + Page Numbers + Clickable DOI Hyperlinks ---
    footer_label = (
        os.environ.get("RECOMMENDER_REPORT_FOOTER", "Agentic-TPH").strip() or "Agentic-TPH"
    )
    doi_pattern = re.compile(r"10\.\d{4,9}/[-._;()/:A-Za-z0-9]+")
    for page_idx in range(len(doc)):
        p = doc[page_idx]
        p.draw_line(
            pymupdf.Point(40.0, 804.0),
            pymupdf.Point(mediabox.width - 40.0, 804.0),
            color=(0.82, 0.86, 0.90),
            width=0.6,
        )
        p.insert_text(
            pymupdf.Point(40.0, 818.0),
            footer_label,
            fontsize=8.2,
            color=(0.39, 0.45, 0.55),
        )
        p.insert_text(
            pymupdf.Point(mediabox.width - 52.0, 818.0),
            f"{page_idx + 1}",
            fontsize=8.2,
            color=(0.39, 0.45, 0.55),
        )
        page_text = p.get_text("text")
        found_dois = set(all_dois_for_linking)
        for m in doi_pattern.finditer(page_text):
            found_dois.add(m.group(0).rstrip(".,;)"))
        for doi in found_dois:
            for rect in p.search_for(doi):
                p.insert_link(
                    {
                        "kind": pymupdf.LINK_URI,
                        "from": rect,
                        "uri": f"https://doi.org/{doi}",
                    }
                )

    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(pdf_path), deflate=True)
    doc.close()
    return pdf_path


def render_researcher_bundle(
    *,
    brief: Mapping[str, Any],
    narrative: Mapping[str, Any],
    known_papers: Mapping[str, Mapping[str, Any]],
    output_dir: Path,
    visual_suite: Mapping[str, Any] | None = None,
    researcher_record: ResearcherRecord | None = None,
    targets: Mapping[str, Mapping[str, Any]] | None = None,
    embeddings: Mapping[str, Any] | None = None,
    render_mode: str = "vector",
    max_targets_per_panel: int = 5,
    candidate_pool_size: int | None = None,
) -> dict[str, Any]:
    """Render personalized visual PDF, standalone SVG-embedded HTML, Markdown report, and email draft."""
    output_dir.mkdir(parents=True, exist_ok=True)
    rid = str(brief["researcher_id"])
    name = str(brief.get("display_name") or rid)
    salutation = _salutation_for_name(name, rid)
    candidates = list(brief.get("recommended_candidates") or [])
    rationales = (
        narrative.get("candidate_rationales")
        if isinstance(narrative.get("candidate_rationales"), Mapping)
        else {}
    )
    exec_summary = str(narrative.get("executive_summary") or "")
    email_intro = str(narrative.get("email_intro") or exec_summary)
    delta_note = str(brief.get("continual_update_reason") or "initial_synthesis")

    if visual_suite is None and candidates:
        rec_obj = researcher_record or ResearcherRecord(
            researcher_id=rid,
            display_name=name,
            history_target_ids=tuple(
                str(x) for x in (brief.get("visible_history_target_ids") or [])
            ),
            paper_ids=tuple(str(x) for x in (brief.get("visible_history_paper_ids") or [])),
        )
        merged_targets: dict[str, dict[str, Any]] = {
            str(k): dict(v) for k, v in (targets or {}).items()
        }
        for c in candidates:
            tid = str(c["target_id"])
            merged_targets.setdefault(tid, dict(c))
        visual_suite = render_researcher_visual_suite(
            researcher=rec_obj,
            candidates=candidates,
            targets=merged_targets,
            known_papers=known_papers,
            embeddings=embeddings or {},
            figures_dir=output_dir / "figures",
            render_mode=render_mode,
            max_targets_per_panel=max_targets_per_panel,
        )

    panels = list((visual_suite or {}).get("panels") or [])
    model_arch = (visual_suite or {}).get("model_architecture")
    distributions = (visual_suite or {}).get("score_distributions") or {}

    # 1. Markdown Report (with embedded relative figure links)
    md_lines = [
        "# pMHC Targets and Paired TCR Candidates Linked to Your Published Research",
        "",
        salutation,
        "",
        f"- **Researcher ID**: `{rid}`",
        f"- **Update Trigger**: `{delta_note}`",
        f"- **Documented History**: {_plural(len(brief.get('visible_history_target_ids') or []), 'pMHC target')} across {_plural(len(brief.get('visible_history_paper_ids') or []), 'publication')}",
        "",
        "## 1. Research Context & Trajectory Summary",
        "",
        exec_summary,
        "",
    ]
    for p_entry in panels:
        rel_png = Path(str(p_entry["png_path"])).relative_to(output_dir)
        md_lines.append(f"![Research Context Panel {p_entry['panel_index']}]({rel_png.as_posix()})")
        md_lines.append("")

    md_lines.extend(
        [
            "## 2. Prioritized Candidate pMHC Targets & Paired TCRs",
            "",
            "> **Note**: Target relevance scores reflect representation alignment with your published pMHC profile rather than TCR-binding probability. Paired TCR scores are computational predictions from domain-matched ESM-2 models across human and non-human MHC classes I and II.",
            "",
            "| Rank | Peptide | MHC Allele | Class / Species | Target Relevance | Supporting Literature |",
            "| ---: | --- | --- | --- | ---: | --- |",
        ]
    )
    for cand in candidates:
        eids = list(cand.get("evidence_paper_ids") or [])
        formatted_refs = []
        for pid in eids[:3]:
            pmeta = known_papers.get(pid) or {}
            title = str(pmeta.get("title") or "").strip()
            formatted_refs.append(f"`{pid}` ({title[:48]})" if title else f"`{pid}`")
        if len(eids) > 3:
            formatted_refs.append(f"+{len(eids) - 3} more")
        md_lines.append(
            f"| {cand['rank']} | `{cand.get('peptide_sequence') or ''}` | "
            f"`{cand.get('mhc_allele') or ''}` | {cand.get('mhc_class') or '-'} / {cand.get('mhc_species') or '-'} | "
            f"{float(cand.get('interest_score') or 0.0):.4f} | {', '.join(formatted_refs) or '-'} |"
        )

    if isinstance(model_arch, Mapping) and model_arch.get("png_path"):
        rel_arch = Path(str(model_arch["png_path"])).relative_to(output_dir)
        md_lines.extend(
            [
                "",
                "## 3. Model Architecture and Ranking Method",
                "",
                f"![ESM-2 Binding Architecture]({rel_arch.as_posix()})",
                "",
            ]
        )

    md_lines.extend(["", "## 4. Recommended Target Details & Paired TCR Candidates", ""])
    for cand in candidates:
        tid = str(cand["target_id"])
        md_lines.append(
            f"### Target {cand['rank']} · `{cand.get('peptide_sequence')}` / `{cand.get('mhc_allele')}`"
        )
        md_lines.append("")
        md_lines.append(str(rationales.get(tid) or ""))
        partners = list(cand.get("predicted_tcr_partners") or [])
        if partners:
            md_lines.append("")
            md_lines.append(
                "| Rank | CDR3α | CDR3β | V/J Genes (α / β) | Predicted Binding Score |"
            )
            md_lines.append("| ---: | --- | --- | --- | ---: |")
            for p in partners:
                md_lines.append(
                    f"| {p.get('rank')} | `{p.get('cdr3_alpha') or '-'}` | `{p.get('cdr3_beta') or '-'}` | "
                    f"{_format_vj_genes(p)} | {float(p.get('binding_score') or 0.0):.6f} |"
                )
            dist_entry = distributions.get(tid) if isinstance(distributions, Mapping) else None
            if isinstance(dist_entry, Mapping) and dist_entry.get("png_path"):
                rel_dist = Path(str(dist_entry["png_path"])).relative_to(output_dir)
                md_lines.extend(
                    ["", f"![Score Distribution Target {cand['rank']}]({rel_dist.as_posix()})"]
                )
        else:
            md_lines.append("")
            md_lines.append("_No pre-computed paired TCR candidates attached for this target._")
        md_lines.append("")

    md_text = "\n".join(md_lines).rstrip() + "\n"
    md_path = output_dir / "report.md"
    md_path.write_text(md_text, encoding="utf-8")

    # 2. Standalone Interactive HTML Report (with inline crisp SVGs)
    panels_html = "".join(
        f"<figure class='visual-panel'>{p_entry.get('svg') or ''}</figure>" for p_entry in panels
    )
    arch_html = (
        "<section class='card'><h2>Model Architecture and Ranking Method</h2>"
        "<p class='muted'>Domain-matched 150-million-parameter ESM-2 models trained across human and non-human MHC classes I and II.</p>"
        f"<figure class='visual-panel'>{model_arch.get('svg') or ''}</figure></section>"
        if isinstance(model_arch, Mapping) and model_arch.get("svg")
        else ""
    )

    cards_html: list[str] = []
    for cand in candidates:
        tid = str(cand["target_id"])
        partners = list(cand.get("predicted_tcr_partners") or [])
        tcr_rows = "".join(
            "<tr>"
            f"<td>{int(p.get('rank') or idx_p)}</td>"
            f"<td><code>{html.escape(str(p.get('cdr3_alpha') or '-'))}</code></td>"
            f"<td><code>{html.escape(str(p.get('cdr3_beta') or '-'))}</code></td>"
            f"<td>{html.escape(_format_vj_genes(p))}</td>"
            f"<td>{float(p.get('binding_score') or 0.0):.6f}</td>"
            "</tr>"
            for idx_p, p in enumerate(partners, start=1)
        )
        dist_svg = (
            (distributions.get(tid) or {}).get("svg")
            if isinstance(distributions, Mapping)
            else None
        )
        lit_items = []
        for pid in (cand.get("evidence_paper_ids") or [])[:5]:
            cite_txt, _, url = _format_paper_citation(str(pid), known_papers)
            if url:
                lit_items.append(
                    f"<li><a href='{html.escape(url)}' target='_blank' rel='noopener'>{html.escape(cite_txt)}</a></li>"
                )
            else:
                lit_items.append(f"<li>{html.escape(cite_txt)}</li>")
        cards_html.append(
            f"<article class='card' id='target-{int(cand['rank'])}'>"
            f"<h2>Target {int(cand['rank'])} · {html.escape(str(cand.get('peptide_sequence') or ''))} / {html.escape(str(cand.get('mhc_allele') or ''))}</h2>"
            f"<p class='meta'>MHC: <code>{html.escape(str(cand.get('mhc_allele') or ''))}</code> · "
            f"Class: {html.escape(str(cand.get('mhc_class') or '-'))} · "
            f"Species: {html.escape(str(cand.get('mhc_species') or '-'))} · "
            f"Target relevance score: {float(cand.get('interest_score') or 0.0):.4f}</p>"
            f"<p>{html.escape(str(rationales.get(tid) or ''))}</p>"
            + (
                "<table><thead><tr><th>Rank</th><th>CDR3α</th><th>CDR3β</th><th>V/J Genes (α / β)</th><th>Predicted Binding Score</th></tr></thead>"
                f"<tbody>{tcr_rows}</tbody></table>"
                if tcr_rows
                else "<p class='muted'>No paired TCR candidates attached.</p>"
            )
            + (f"<figure class='visual-panel'>{dist_svg}</figure>" if dist_svg and partners else "")
            + (f"<h3>Supporting literature</h3><ul>{''.join(lit_items)}</ul>" if lit_items else "")
            + "</article>"
        )

    html_text = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>pMHC Targets and Paired TCR Candidates — {html.escape(name)}</title>
<style>
  body {{ font-family: Arial, Helvetica, sans-serif; color: #0F172A; background: #FFFFFF; max-width: 1020px; margin: 28px auto; padding: 0 20px; line-height: 1.55; }}
  header, .card {{ background: #FFFFFF; border: 1px solid #D9E2EC; border-radius: 10px; padding: 20px 24px; margin: 18px 0; }}
  h1, h2, h3 {{ color: #18364A; font-weight: normal; }}
  h1 {{ font-size: 1.65rem; margin-top: 0; }}
  h2 {{ font-size: 1.25rem; margin-top: 0; }}
  .muted, .meta {{ color: #526575; font-size: 0.94rem; }}
  .visual-panel {{ margin: 14px 0; text-align: center; overflow-x: auto; }}
  .visual-panel svg {{ max-width: 100%; height: auto; background: #FFFFFF; }}
  table {{ border-collapse: collapse; width: 100%; margin-top: 12px; }}
  th, td {{ border: 1px solid #D9E2EC; padding: 8px 10px; text-align: left; vertical-align: top; font-size: 0.92rem; }}
  th {{ background: #1B4965; color: #FFFFFF; font-weight: normal; }}
  code {{ background: #F8FAFC; padding: 2px 5px; border-radius: 4px; font-family: Menlo, Consolas, monospace; font-size: 0.88rem; }}
  a {{ color: #075985; text-decoration: none; }}
  a:hover {{ text-decoration: underline; }}
</style>
</head>
<body>
  <header>
    <h1>pMHC Targets and Paired TCR Candidates Linked to Your Published Research</h1>
    <p>{html.escape(salutation)}</p>
    <p>{html.escape(exec_summary)}</p>
  </header>
  <section class="card">
    <h2>Research Context Linking Your Publications to Candidate Targets</h2>
    <p class="muted">Solid curves indicate documented publication-to-pMHC provenance; dashed curves indicate representation similarity between your published pMHCs and recommended targets.</p>
    {panels_html}
  </section>
  {arch_html}
  {"".join(cards_html)}
  <footer class="muted" style="margin-top:24px;border-top:1px solid #D9E2EC;padding-top:10px;">
    {html.escape(os.environ.get("RECOMMENDER_REPORT_FOOTER", "Agentic-TPH").strip() or "Agentic-TPH")}
  </footer>
</body>
</html>
"""
    html_path = output_dir / "report.html"
    html_path.write_text(html_text, encoding="utf-8")

    # 3. Publication-Grade Multi-Page Vector PDF Report
    pdf_path = output_dir / "report.pdf"
    if visual_suite is not None and candidates:
        render_visual_pdf_report(
            brief=brief,
            narrative=narrative,
            known_papers=known_papers,
            visual_suite=visual_suite,
            pdf_path=pdf_path,
            candidate_pool_size=candidate_pool_size,
        )
    else:
        render_pdf_report(md_lines, pdf_path)

    # 4. Academic Outreach Email Draft (JSON + Markdown)
    subject = "Predicted pMHC targets and paired TCR candidates for your T-cell immunology research (Agentic-TPH)"
    top_preview_lines = []
    md_table_rows = [
        "| Rank | Candidate pMHC Target | Top Predicted TCR (CDR3α / CDR3β) | Target Literature Sources |",
        "| --- | --- | --- | --- |",
    ]
    for cand in candidates[:3]:
        top_tcr = (cand.get("predicted_tcr_partners") or [None])[0]
        tcr_str = (
            f"α: {top_tcr.get('cdr3_alpha')} · β: {top_tcr.get('cdr3_beta')}"
            if isinstance(top_tcr, Mapping)
            else "paired TCR ranking pending"
        )
        refs = (
            ", ".join(str(x) for x in (cand.get("evidence_paper_ids") or [])[:3])
            or "curated corpus"
        )
        top_preview_lines.append(
            f"  #{cand['rank']} {cand.get('peptide_sequence')} / {cand.get('mhc_allele')} "
            f"({tcr_str}; sources: {refs})"
        )
        md_table_rows.append(
            f"| #{cand['rank']} | {cand.get('peptide_sequence')} / {cand.get('mhc_allele')} | {tcr_str} | {refs} |"
        )

    body_text = (
        f"{salutation}\n\n"
        f"{email_intro}\n\n"
        "Top prioritized candidate targets (full visual network & paired TCR details attached in report.pdf):\n"
        + "\n".join(top_preview_lines)
        + "\n\nNote: All target relevance and TCR binding scores are computational predictions across human and non-human MHC classes I and II and require experimental validation.\n"
    )
    signoff = (
        os.environ.get("RECOMMENDER_EMAIL_SIGNOFF", "Agentic-TPH Research Team").strip()
        or "Agentic-TPH Research Team"
    )
    email_md_path = output_dir / "email_en.md"
    email_md_path.write_text(
        f"Subject: {subject}\n\n{salutation}\n\n{email_intro}\n\n"
        + "\n".join(md_table_rows)
        + f"\n\nBest regards,\n{signoff}\n",
        encoding="utf-8",
    )

    panel_paths = [str(p["png_path"]) for p in panels if p.get("png_path")]
    email_payload = {
        "researcher_id": rid,
        "recipient_name": name,
        "recipient_email": brief.get("recipient_email"),
        "subject": subject,
        "body_text": body_text,
        "body_html": html_text,
        "report_markdown_path": str(md_path),
        "report_html_path": str(html_path),
        "report_pdf_path": str(pdf_path),
        "email_markdown_path": str(email_md_path),
        "research_network_panel_paths": panel_paths,
    }
    email_path = output_dir / "email_draft.json"
    email_path.write_text(
        json.dumps(email_payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return {
        "report_markdown_path": str(md_path),
        "report_html_path": str(html_path),
        "report_pdf_path": str(pdf_path),
        "email_draft_path": str(email_path),
        "email_markdown_path": str(email_md_path),
        "figures_dir": str((visual_suite or {}).get("figures_dir") or (output_dir / "figures")),
        "research_network_panel_paths": panel_paths,
        "visual_audit_status": str(
            ((visual_suite or {}).get("audit_summary") or {}).get("status") or "SKIPPED"
        ),
        "subject": subject,
    }
