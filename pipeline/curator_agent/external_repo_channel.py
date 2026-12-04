"""Article-linked external repository discovery, inspection, and tabular parsing.

Processes article-linked external data repositories (Zenodo, GitHub, NCBI GEO,
Figshare, Dryad, OSF, and locally supplied repository snapshots) in an isolated
workspace (`<run_root>/external_repositories/`), separate from single-article
main-text and supplementary-file (article and supplementary-file) reading units.
"""

from __future__ import annotations

import csv
import gzip
import html
import io
import json
import os
import re
import zipfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any
from urllib.parse import quote, urlencode, urlsplit
from urllib.request import Request, urlopen

from pipeline.curator_agent.public_db_channel import classify_four_mhc_domain

DEFAULT_MAX_REPO_FILE_BYTES = 256 * 1024 * 1024  # 256 MiB per tabular/archive file

_TABULAR_EXTENSIONS: tuple[str, ...] = (
    ".csv",
    ".tsv",
    ".txt",
    ".xlsx",
    ".csv.gz",
    ".tsv.gz",
    ".txt.gz",
    ".zip",
)

_README_NAMES = frozenset(
    {"readme.md", "readme.txt", "readme.rst", "readme", "datapackage.json", "metadata.json"}
)

_ZENODO_RE = re.compile(
    r"(?:zenodo\.org/(?:records?|record)/|10\.5281/zenodo\.)(\d+)", re.IGNORECASE
)
_GITHUB_RE = re.compile(r"github\.com/([A-Za-z0-9_.-]+)/([A-Za-z0-9_.-]+)", re.IGNORECASE)
_GEO_GSE_RE = re.compile(r"\b(GSE\d{3,10})\b", re.IGNORECASE)
_GEO_GSM_RE = re.compile(r"\b(GSM\d{3,10})\b", re.IGNORECASE)
_BIOPROJECT_RE = re.compile(r"\b(PRJNA\d{3,10})\b", re.IGNORECASE)
_FIGSHARE_RE = re.compile(
    r"(?:figshare\.com/articles/(?:[^/\s]+/)*[^/\s]+/|10\.6084/m9\.figshare\.)(\d+)",
    re.IGNORECASE,
)
_URL_RE = re.compile(r"https?://[^\s<>\"')\]]+", re.IGNORECASE)

_NON_DATASET_HOSTS = frozenset(
    {
        "pypi.org",
        "cran.r-project.org",
        "bioconductor.org",
        "10xgenomics.com",
        "illumina.com",
        "tools.iedb.org",
        "nextgen-tools.iedb.org",
        "cedar.iedb.org",
        "orcid.org",
        "ror.org",
        "twitter.com",
        "x.com",
        "facebook.com",
        "linkedin.com",
    }
)

_AA_SEQ_RE = re.compile(r"^[ACDEFGHIKLMNPQRSTVWY]{4,220}$")
_CDR3_MOTIF_RE = re.compile(r"^C[ACDEFGHIKLMNPQRSTVWY]{5,26}[FW]$")
_NA_VALUES = frozenset({"", "NA", "N/A", "NONE", "NULL", "NAN", "-", "UNSPECIFIED", "UNKNOWN"})

_STANDARD_COLUMN_SYNONYMS: dict[str, tuple[str, ...]] = {
    "cdr3_alpha": (
        "cdr3_alpha",
        "cdr3_a",
        "cdr3a",
        "cdr3_a_aa",
        "cdr3.alpha",
        "cdr3.alpha.aa",
        "alpha_cdr3",
        "tra_cdr3",
        "cdr3_tra",
    ),
    "cdr3_beta": (
        "cdr3_beta",
        "cdr3_b",
        "cdr3b",
        "cdr3_b_aa",
        "cdr3.beta",
        "cdr3.beta.aa",
        "beta_cdr3",
        "trb_cdr3",
        "cdr3_trb",
    ),
    "peptide": (
        "peptide",
        "epitope",
        "peptide_seq",
        "epitope_seq",
        "epitope_peptide",
        "antigen.epitope",
        "epitope.peptide",
        "peptide_sequence",
    ),
    "mhc": (
        "mhc",
        "hla",
        "mhc_allele",
        "hla_allele",
        "mhc.a",
        "mhc.allele",
        "restriction",
    ),
    "v_alpha": ("v_alpha", "trav", "v_a_gene", "v.alpha", "tra_v_gene", "alpha_v_gene"),
    "j_alpha": ("j_alpha", "traj", "j_a_gene", "j.alpha", "tra_j_gene", "alpha_j_gene"),
    "v_beta": ("v_beta", "trbv", "v_b_gene", "v.beta", "trb_v_gene", "beta_v_gene"),
    "j_beta": ("j_beta", "trbj", "j_b_gene", "j.beta", "trb_j_gene", "beta_j_gene"),
    "full_alpha": ("full_alpha", "alpha_aa", "va_aa", "tra_full_aa", "full_seq_alpha"),
    "full_beta": ("full_beta", "beta_aa", "vb_aa", "trb_full_aa", "full_seq_beta"),
    "tcr_id": ("tcr_id", "clone_id", "clonotype_id", "raw_clonotype_id", "barcode"),
    "chain": ("chain", "locus", "receptor_chain"),
    "cdr3_single": ("cdr3", "cdr3_aa", "junction_aa"),
    "v_gene_single": ("v_gene", "v_call"),
    "j_gene_single": ("j_gene", "j_call"),
    "assay_type": ("assay", "assay_type", "method", "assay_method"),
    "label": ("label", "binder", "binding", "hit", "reactive", "outcome"),
}


def _clean_text(value: Any) -> str:
    text = str(value or "").strip()
    return "" if text.upper() in _NA_VALUES else text


def _clean_seq(value: Any) -> str:
    raw = _clean_text(value)
    if not raw:
        return ""
    seq = raw.upper()
    return seq if _AA_SEQ_RE.fullmatch(seq) else ""


def _safe_slug(value: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9_.-]+", "-", value.strip()).strip("-")
    return slug[:96] or "repo"


def _is_tabular_filename(name: str) -> bool:
    low = name.lower()
    return any(low.endswith(ext) for ext in _TABULAR_EXTENSIONS)


def _rank_repo_file(entry: Mapping[str, Any]) -> tuple[int, int, str]:
    name = str(entry.get("name") or entry.get("path") or "").lower()
    is_tab = 0 if _is_tabular_filename(name) else 1
    tcr_kw = (
        0
        if any(
            k in name
            for k in (
                "tcr",
                "cdr3",
                "vdj",
                "clon",
                "epitope",
                "peptide",
                "mhc",
                "hla",
                "pair",
                "contig",
            )
        )
        else 1
    )
    size = int(entry.get("size_bytes") or 0)
    return (is_tab, tcr_kw, f"{size:015d}:{name}")


def _http_get(
    url: str,
    *,
    accept: str = "*/*",
    timeout: float = 45.0,
    max_bytes: int = DEFAULT_MAX_REPO_FILE_BYTES,
) -> bytes:
    headers = {
        "User-Agent": "Agentic-TPH-Curator/1.0",
        "Accept": accept,
    }
    gh_token = os.environ.get("GITHUB_TOKEN", "").strip()
    if gh_token and "api.github.com" in url:
        headers["Authorization"] = f"Bearer {gh_token}"
    req = Request(url, headers=headers)
    with urlopen(req, timeout=timeout) as resp:
        cl = resp.headers.get("Content-Length")
        if cl and cl.isdigit() and int(cl) > max_bytes:
            raise ValueError(f"remote file exceeds max_bytes ({cl} > {max_bytes}): {url}")
        data = resp.read(max_bytes + 1)
        if len(data) > max_bytes:
            raise ValueError(f"downloaded payload exceeds max_bytes ({max_bytes}): {url}")
        return data


def classify_repository_reference(raw: str) -> dict[str, Any] | None:
    """Classify a URL, DOI, or accession string into a structured repository descriptor."""
    item = raw.strip().rstrip(".,;)")
    if not item:
        return None

    m_zen = _ZENODO_RE.search(item)
    if m_zen:
        rec_id = m_zen.group(1)
        return {
            "repo_id": f"zenodo-{rec_id}",
            "repository_kind": "zenodo",
            "accession": f"10.5281/zenodo.{rec_id}",
            "record_id": rec_id,
            "canonical_url": f"https://zenodo.org/records/{rec_id}",
        }

    m_gh = _GITHUB_RE.search(item)
    if m_gh:
        owner = m_gh.group(1)
        repo = m_gh.group(2).removesuffix(".git")
        if owner.lower() not in {"orgs", "topics", "search", "features", "about", "settings"}:
            return {
                "repo_id": _safe_slug(f"github-{owner}-{repo}"),
                "repository_kind": "github",
                "accession": f"{owner}/{repo}",
                "owner": owner,
                "repo": repo,
                "canonical_url": f"https://github.com/{owner}/{repo}",
            }

    m_gse = _GEO_GSE_RE.search(item)
    if m_gse:
        gse = m_gse.group(1).upper()
        return {
            "repo_id": f"geo-{gse}",
            "repository_kind": "geo",
            "accession": gse,
            "canonical_url": f"https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc={gse}",
        }

    m_gsm = _GEO_GSM_RE.search(item)
    if m_gsm:
        gsm = m_gsm.group(1).upper()
        return {
            "repo_id": f"geo-{gsm}",
            "repository_kind": "geo_sample",
            "accession": gsm,
            "canonical_url": f"https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc={gsm}",
        }

    m_prj = _BIOPROJECT_RE.search(item)
    if m_prj:
        prj = m_prj.group(1).upper()
        return {
            "repo_id": f"bioproject-{prj}",
            "repository_kind": "bioproject",
            "accession": prj,
            "canonical_url": f"https://www.ncbi.nlm.nih.gov/bioproject/{prj}",
        }

    m_fig = _FIGSHARE_RE.search(item)
    if m_fig:
        fig_id = m_fig.group(1)
        return {
            "repo_id": f"figshare-{fig_id}",
            "repository_kind": "figshare",
            "accession": f"figshare:{fig_id}",
            "article_id": fig_id,
            "canonical_url": f"https://figshare.com/articles/dataset/_/{fig_id}",
        }

    if item.startswith(("http://", "https://")):
        host = (urlsplit(item).hostname or "").lower().removeprefix("www.")
        if host in _NON_DATASET_HOSTS or any(host.endswith("." + h) for h in _NON_DATASET_HOSTS):
            return None
        if any(k in host for k in ("datadryad.org", "osf.io", "data.mendeley.com")):
            return {
                "repo_id": _safe_slug(f"{host}-{urlsplit(item).path}"),
                "repository_kind": host.split(".")[0],
                "accession": item,
                "canonical_url": item,
            }
    return None


def _profile_tabular_rows(
    headers: Sequence[str], rows: Sequence[Mapping[str, Any]]
) -> dict[str, Any]:
    """Deterministically profile column contents and suggest standard TCR-pMHC mappings."""
    sample = list(rows[:50])
    col_profiles: list[dict[str, Any]] = []
    suggested_mapping: dict[str, str] = {}

    header_lookup = {
        re.sub(r"[^a-z0-9.]", "_", h.strip().lower()).strip("_"): h for h in headers if h
    }
    for target_field, synonyms in _STANDARD_COLUMN_SYNONYMS.items():
        for syn in synonyms:
            norm_syn = re.sub(r"[^a-z0-9.]", "_", syn.lower()).strip("_")
            if norm_syn in header_lookup and target_field not in suggested_mapping:
                suggested_mapping[target_field] = header_lookup[norm_syn]
                break

    for h in headers:
        if not h:
            continue
        vals = [_clean_text(r.get(h)) for r in sample if _clean_text(r.get(h))]
        aa_vals = [v for v in vals if _AA_SEQ_RE.fullmatch(v.upper())]
        cdr3_vals = [v for v in aa_vals if _CDR3_MOTIF_RE.fullmatch(v.upper())]
        mhc_vals = [v for v in vals if classify_four_mhc_domain(v) != "unclassified"]
        avg_len = round(sum(len(v) for v in aa_vals) / len(aa_vals), 1) if aa_vals else 0.0
        inferred_kind = "metadata_or_text"
        if vals and len(mhc_vals) >= max(1, int(0.5 * len(vals))):
            inferred_kind = "mhc_allele"
        elif vals and len(aa_vals) >= max(1, int(0.6 * len(vals))):
            if avg_len >= 75:
                inferred_kind = "variable_domain_or_full_chain_aa"
            elif len(cdr3_vals) >= max(1, int(0.5 * len(aa_vals))):
                inferred_kind = "cdr3_aa_sequence"
            else:
                inferred_kind = "peptide_or_unanchored_cdr3_aa"
        col_profiles.append(
            {
                "column": h,
                "inferred_kind": inferred_kind,
                "non_empty_sample_count": len(vals),
                "mean_aa_length": avg_len if aa_vals else None,
                "examples": vals[:3],
            }
        )

    return {
        "headers": list(headers),
        "row_count": len(rows),
        "column_profiles": col_profiles,
        "suggested_column_mapping": suggested_mapping,
        "sample_rows": [{k: r.get(k) for k in headers} for r in rows[:5]],
    }


def _load_tabular_file(path: Path) -> list[tuple[str, list[str], list[dict[str, Any]]]]:
    """Read CSV, TSV, TXT, GZ, ZIP, or XLSX into (sheet_or_member, headers, dict_rows)."""
    name_low = path.name.lower()
    tables: list[tuple[str, list[str], list[dict[str, Any]]]] = []

    def parse_delimited_text(label: str, content: str) -> None:
        lines = [ln for ln in content.splitlines() if ln.strip() and not ln.startswith("##")]
        if not lines:
            return
        first = lines[0]
        delim = "\t" if first.count("\t") >= first.count(",") and "\t" in first else ","
        reader = csv.DictReader(io.StringIO("\n".join(lines)), delimiter=delim)
        headers = [str(h) for h in (reader.fieldnames or ()) if h is not None]
        rows = [dict(r) for r in reader]
        if headers:
            tables.append((label, headers, rows))

    if name_low.endswith(".xlsx"):
        import openpyxl

        wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
        try:
            for sheet_name in wb.sheetnames:
                ws = wb[sheet_name]
                iter_rows = ws.iter_rows(values_only=True)
                header_row = None
                for raw_r in iter_rows:
                    if raw_r and any(cell is not None and str(cell).strip() for cell in raw_r):
                        header_row = [str(c).strip() if c is not None else "" for c in raw_r]
                        break
                if not header_row:
                    continue
                dict_rows: list[dict[str, Any]] = []
                for raw_r in iter_rows:
                    if not raw_r or not any(c is not None and str(c).strip() for c in raw_r):
                        continue
                    row_map = {
                        header_row[i]: (raw_r[i] if i < len(raw_r) else None)
                        for i in range(len(header_row))
                        if header_row[i]
                    }
                    dict_rows.append(row_map)
                tables.append((sheet_name, [h for h in header_row if h], dict_rows))
        finally:
            wb.close()
        return tables

    if name_low.endswith(".zip"):
        with zipfile.ZipFile(path) as zf:
            for member in zf.namelist():
                if member.endswith("/") or "__MACOSX" in member:
                    continue
                if _is_tabular_filename(member) and not member.lower().endswith(".zip"):
                    raw_bytes = zf.read(member)
                    if member.lower().endswith(".gz"):
                        raw_bytes = gzip.decompress(raw_bytes)
                    if member.lower().endswith(".xlsx"):
                        tmp_xlsx = path.parent / f"_extracted_{Path(member).name}"
                        tmp_xlsx.write_bytes(raw_bytes)
                        for sub_sheet, hs, rs in _load_tabular_file(tmp_xlsx):
                            tables.append((f"{member}#{sub_sheet}", hs, rs))
                    else:
                        parse_delimited_text(member, raw_bytes.decode("utf-8", errors="replace"))
        return tables

    if name_low.endswith(".gz"):
        with gzip.open(path, "rt", encoding="utf-8", errors="replace") as gz:
            parse_delimited_text("main", gz.read())
        return tables

    parse_delimited_text("main", path.read_text(encoding="utf-8", errors="replace"))
    return tables


def _coerce_label(raw_val: Any, default_label: int | None = None) -> int | None:
    text = _clean_text(raw_val).lower()
    if not text:
        return default_label
    if text in {"1", "true", "yes", "pos", "positive", "binder", "binding", "reactive", "hit"}:
        return 1
    if text in {
        "0",
        "false",
        "no",
        "neg",
        "negative",
        "non-binder",
        "non_binder",
        "nonbinder",
        "non-reactive",
    }:
        return 0
    return None


class ExternalRepositoryChannel:
    """Isolated external-repository discovery, inspection, and extraction channel."""

    def __init__(
        self, *, run_root: Path, max_file_bytes: int = DEFAULT_MAX_REPO_FILE_BYTES
    ) -> None:
        self.run_root = Path(run_root)
        self.channel_root = self.run_root / "external_repositories"
        self.max_file_bytes = int(max_file_bytes)

    def _registry_path(self) -> Path:
        return self.channel_root / "discovered_repositories.json"

    def _load_registry(self) -> dict[str, dict[str, Any]]:
        path = self._registry_path()
        if not path.is_file():
            return {}
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return {str(k): dict(v) for k, v in data.items()} if isinstance(data, Mapping) else {}
        except (OSError, ValueError, TypeError):
            return {}

    def _save_registry(self, registry: Mapping[str, Mapping[str, Any]]) -> None:
        self.channel_root.mkdir(parents=True, exist_ok=True)
        self._registry_path().write_text(
            json.dumps(registry, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )

    def discover(
        self,
        args: Mapping[str, Any],
        *,
        article_texts: Sequence[str] = (),
        default_parent_doi: str = "",
        default_parent_pmid: str = "",
    ) -> dict[str, Any]:
        parent_doi = _clean_text(args.get("parent_doi")) or default_parent_doi
        parent_pmid = _clean_text(args.get("parent_pmid")) or default_parent_pmid
        explicit_items = args.get("urls_or_accessions") or []
        if isinstance(explicit_items, str):
            explicit_items = [explicit_items]
        extra_text = _clean_text(args.get("text"))

        candidates_raw: list[str] = [str(x) for x in explicit_items if str(x or "").strip()]
        combined_texts = [*article_texts, *([extra_text] if extra_text else [])]
        for text_block in combined_texts:
            candidates_raw.extend(_URL_RE.findall(text_block))
            candidates_raw.extend(_ZENODO_RE.findall(text_block))
            for m in _ZENODO_RE.finditer(text_block):
                candidates_raw.append(m.group(0))
            for reg in (_GEO_GSE_RE, _GEO_GSM_RE, _BIOPROJECT_RE):
                for m in reg.finditer(text_block):
                    candidates_raw.append(m.group(1))
            for m in _FIGSHARE_RE.finditer(text_block):
                candidates_raw.append(m.group(0))

        registry = self._load_registry()
        newly_discovered: list[dict[str, Any]] = []
        for token in candidates_raw:
            desc = classify_repository_reference(token)
            if desc is None:
                continue
            repo_id = desc["repo_id"]
            entry = {
                **desc,
                "parent_doi": parent_doi or registry.get(repo_id, {}).get("parent_doi") or None,
                "parent_pmid": parent_pmid or registry.get(repo_id, {}).get("parent_pmid") or None,
            }
            if repo_id not in registry:
                newly_discovered.append(entry)
            registry[repo_id] = entry

        self._save_registry(registry)
        return {
            "ok": True,
            "discovered_count": len(registry),
            "newly_added_count": len(newly_discovered),
            "repositories": list(registry.values()),
            "registry_path": str(self._registry_path()),
        }

    def inspect(self, args: Mapping[str, Any]) -> dict[str, Any]:
        registry = self._load_registry()
        target_raw = _clean_text(args.get("repo_id") or args.get("url_or_accession"))
        local_path_raw = _clean_text(args.get("local_path"))
        parent_doi = _clean_text(args.get("parent_doi"))
        parent_pmid = _clean_text(args.get("parent_pmid"))

        if local_path_raw:
            local_path = Path(local_path_raw).expanduser().resolve()
            if not local_path.exists():
                raise FileNotFoundError(f"local_path does not exist: {local_path}")
            repo_id = _safe_slug(target_raw or f"local-{local_path.name}")
            manifest = self._inspect_local(
                repo_id=repo_id,
                local_path=local_path,
                parent_doi=parent_doi or None,
                parent_pmid=parent_pmid or None,
            )
        else:
            if not target_raw:
                raise ValueError("provide repo_id, url_or_accession, or local_path")
            desc = registry.get(target_raw) or classify_repository_reference(target_raw)
            if desc is None:
                raise ValueError(f"could not resolve external repository from {target_raw!r}")
            repo_id = desc["repo_id"]
            if parent_doi:
                desc["parent_doi"] = parent_doi
            if parent_pmid:
                desc["parent_pmid"] = parent_pmid
            registry[repo_id] = desc
            self._save_registry(registry)

            kind = desc["repository_kind"]
            if kind == "zenodo":
                manifest = self._inspect_zenodo(desc)
            elif kind == "github":
                manifest = self._inspect_github(desc)
            elif kind in {"geo", "geo_sample", "bioproject"}:
                manifest = self._inspect_geo(desc)
            elif kind == "figshare":
                manifest = self._inspect_figshare(desc)
            else:
                manifest = {
                    "ok": True,
                    "repo_id": repo_id,
                    "repository_kind": kind,
                    "canonical_url": desc["canonical_url"],
                    "parent_doi": desc.get("parent_doi"),
                    "parent_pmid": desc.get("parent_pmid"),
                    "files": [],
                    "note": "Direct landing URL recorded; supply direct file URL or local_path for custom archive hosts.",
                }

        repo_dir = self.channel_root / manifest["repo_id"]
        repo_dir.mkdir(parents=True, exist_ok=True)
        manifest_path = repo_dir / "repo_manifest.json"
        manifest["manifest_path"] = str(manifest_path)
        manifest_path.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        return manifest

    def _inspect_local(
        self,
        *,
        repo_id: str,
        local_path: Path,
        parent_doi: str | None,
        parent_pmid: str | None,
    ) -> dict[str, Any]:
        files: list[dict[str, Any]] = []
        readme_excerpt = ""
        if local_path.is_file():
            files.append(
                {
                    "name": local_path.name,
                    "path": local_path.name,
                    "local_source": str(local_path),
                    "size_bytes": local_path.stat().st_size,
                    "is_tabular_candidate": _is_tabular_filename(local_path.name),
                }
            )
        else:
            for item in sorted(local_path.rglob("*")):
                if not item.is_file():
                    continue
                rel = str(item.relative_to(local_path))
                if item.name.lower() in _README_NAMES and not readme_excerpt:
                    readme_excerpt = item.read_text(encoding="utf-8", errors="replace")[:4000]
                files.append(
                    {
                        "name": item.name,
                        "path": rel,
                        "local_source": str(item),
                        "size_bytes": item.stat().st_size,
                        "is_tabular_candidate": _is_tabular_filename(item.name),
                    }
                )
        files.sort(key=_rank_repo_file)
        return {
            "ok": True,
            "repo_id": repo_id,
            "repository_kind": "local_repository",
            "canonical_url": f"file://{local_path}",
            "parent_doi": parent_doi,
            "parent_pmid": parent_pmid,
            "readme_excerpt": readme_excerpt or None,
            "total_files": len(files),
            "tabular_candidate_count": sum(1 for f in files if f["is_tabular_candidate"]),
            "files": files,
        }

    def _inspect_zenodo(self, desc: Mapping[str, Any]) -> dict[str, Any]:
        rec_id = desc["record_id"]
        raw = _http_get(f"https://zenodo.org/api/records/{rec_id}", accept="application/json")
        data = json.loads(raw.decode("utf-8"))
        meta = data.get("metadata") if isinstance(data.get("metadata"), Mapping) else {}
        files: list[dict[str, Any]] = []
        for f in data.get("files") or []:
            if not isinstance(f, Mapping):
                continue
            name = str(f.get("key") or f.get("filename") or "")
            dl_url = str((f.get("links") or {}).get("self") or f.get("link") or "")
            size = int(f.get("size") or 0)
            if name and dl_url:
                files.append(
                    {
                        "name": name,
                        "path": name,
                        "download_url": dl_url,
                        "size_bytes": size,
                        "oversized": size > self.max_file_bytes,
                        "is_tabular_candidate": _is_tabular_filename(name)
                        and size <= self.max_file_bytes,
                    }
                )
        files.sort(key=_rank_repo_file)
        desc_html = str(meta.get("description") or "")
        desc_text = re.sub(r"<[^>]+>", " ", html.unescape(desc_html))
        desc_text = re.sub(r"\s+", " ", desc_text).strip()[:4000]
        return {
            "ok": True,
            "repo_id": desc["repo_id"],
            "repository_kind": "zenodo",
            "accession": desc["accession"],
            "canonical_url": desc["canonical_url"],
            "title": str(meta.get("title") or data.get("title") or ""),
            "readme_excerpt": desc_text or None,
            "parent_doi": desc.get("parent_doi"),
            "parent_pmid": desc.get("parent_pmid"),
            "total_files": len(files),
            "tabular_candidate_count": sum(1 for f in files if f["is_tabular_candidate"]),
            "files": files,
        }

    def _inspect_github(self, desc: Mapping[str, Any]) -> dict[str, Any]:
        owner, repo = desc["owner"], desc["repo"]
        meta_raw = _http_get(
            f"https://api.github.com/repos/{quote(owner)}/{quote(repo)}",
            accept="application/vnd.github+json",
        )
        repo_meta = json.loads(meta_raw.decode("utf-8"))
        branch = str(repo_meta.get("default_branch") or "main")
        tree_raw = _http_get(
            f"https://api.github.com/repos/{quote(owner)}/{quote(repo)}/git/trees/{quote(branch)}?recursive=1",
            accept="application/vnd.github+json",
        )
        tree_data = json.loads(tree_raw.decode("utf-8"))
        files: list[dict[str, Any]] = []
        readme_path = ""
        for item in tree_data.get("tree") or []:
            if not isinstance(item, Mapping) or item.get("type") != "blob":
                continue
            rel_path = str(item.get("path") or "")
            name = Path(rel_path).name
            size = int(item.get("size") or 0)
            if name.lower() in _README_NAMES and ("/" not in rel_path or not readme_path):
                readme_path = rel_path
            if _is_tabular_filename(name) or name.lower() in _README_NAMES:
                encoded_path = "/".join(quote(seg, safe="") for seg in rel_path.split("/"))
                api_url = f"https://api.github.com/repos/{quote(owner)}/{quote(repo)}/contents/{encoded_path}?ref={quote(branch)}"
                files.append(
                    {
                        "name": name,
                        "path": rel_path,
                        "download_url": api_url,
                        "accept_header": "application/vnd.github.raw",
                        "size_bytes": size,
                        "oversized": size > self.max_file_bytes,
                        "is_tabular_candidate": _is_tabular_filename(name)
                        and size <= self.max_file_bytes,
                    }
                )
        files.sort(key=_rank_repo_file)
        readme_excerpt = ""
        if readme_path:
            try:
                encoded_readme = "/".join(quote(seg, safe="") for seg in readme_path.split("/"))
                readme_bytes = _http_get(
                    f"https://api.github.com/repos/{quote(owner)}/{quote(repo)}/contents/{encoded_readme}?ref={quote(branch)}",
                    accept="application/vnd.github.raw",
                    max_bytes=2 * 1024 * 1024,
                )
                readme_excerpt = readme_bytes.decode("utf-8", errors="replace")[:4000]
            except (OSError, ValueError, KeyError, TypeError):
                readme_excerpt = ""
        return {
            "ok": True,
            "repo_id": desc["repo_id"],
            "repository_kind": "github",
            "accession": desc["accession"],
            "canonical_url": desc["canonical_url"],
            "default_branch": branch,
            "title": str(repo_meta.get("description") or f"{owner}/{repo}"),
            "readme_excerpt": readme_excerpt or None,
            "parent_doi": desc.get("parent_doi"),
            "parent_pmid": desc.get("parent_pmid"),
            "total_files": len(files),
            "tabular_candidate_count": sum(1 for f in files if f["is_tabular_candidate"]),
            "files": files[:200],
        }

    def _inspect_geo(self, desc: Mapping[str, Any]) -> dict[str, Any]:
        acc = desc["accession"].upper()
        if acc.startswith("PRJNA"):
            es = _http_get(
                "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?"
                + urlencode({"db": "gds", "term": f"{acc}[All Fields]", "retmode": "json"})
            )
            ids = (json.loads(es.decode("utf-8")).get("esearchresult") or {}).get("idlist") or []
            if ids:
                esum = _http_get(
                    "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi?"
                    + urlencode({"db": "gds", "id": ",".join(ids[:5]), "retmode": "json"})
                )
                res = json.loads(esum.decode("utf-8")).get("result") or {}
                for uid in ids[:5]:
                    cand = str((res.get(str(uid)) or {}).get("accession") or "").upper()
                    if cand.startswith("GSE"):
                        acc = cand
                        break
        prefix_num = acc[3:]
        prefix = acc[:3] + (prefix_num[:-3] + "nnn" if len(prefix_num) > 3 else "nnn")
        group = "series" if acc.startswith("GSE") else "samples"
        suppl_base = f"https://ftp.ncbi.nlm.nih.gov/geo/{group}/{prefix}/{acc}/suppl/"

        title, summary = acc, ""
        try:
            es = _http_get(
                "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?"
                + urlencode({"db": "gds", "term": f"{acc}[ACCN]", "retmode": "json"})
            )
            ids = (json.loads(es.decode("utf-8")).get("esearchresult") or {}).get("idlist") or []
            if ids:
                esum = _http_get(
                    "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi?"
                    + urlencode({"db": "gds", "id": ids[0], "retmode": "json"})
                )
                info = (json.loads(esum.decode("utf-8")).get("result") or {}).get(str(ids[0])) or {}
                title = str(info.get("title") or acc)
                summary = str(info.get("summary") or "")[:4000]
        except (OSError, ValueError, KeyError, TypeError):
            pass

        files: list[dict[str, Any]] = []
        try:
            fl_txt = _http_get(suppl_base + "filelist.txt", max_bytes=2 * 1024 * 1024).decode(
                "utf-8", errors="replace"
            )
            for line in fl_txt.splitlines():
                parts = line.split("\t")
                if len(parts) < 4 or parts[0].startswith("#") or parts[0] == "Archive":
                    continue
                fname = parts[1].strip()
                sz = int(parts[3]) if parts[3].strip().isdigit() else 0
                files.append(
                    {
                        "name": fname,
                        "path": fname,
                        "download_url": suppl_base + quote(fname),
                        "size_bytes": sz,
                        "oversized": sz > self.max_file_bytes,
                        "is_tabular_candidate": _is_tabular_filename(fname)
                        and sz <= self.max_file_bytes,
                    }
                )
        except (OSError, ValueError, KeyError, TypeError):
            pass
        if not files:
            try:
                listing_html = _http_get(suppl_base, max_bytes=4 * 1024 * 1024).decode(
                    "utf-8", errors="replace"
                )
                for m in re.finditer(
                    r'<a href="([^"?#/]+)"[^>]*>.*?</a>\s*([^<\n]*)', listing_html, re.IGNORECASE
                ):
                    fname = m.group(1).strip()
                    if not fname or fname.startswith(".") or fname == "filelist.txt":
                        continue
                    tail = m.group(2).strip()
                    size_bytes = 0
                    if tail:
                        tok = tail.split()[-1]
                        m_sz = re.fullmatch(r"(\d+(?:\.\d+)?)([KMGT])?", tok, re.IGNORECASE)
                        if m_sz:
                            mult = {"": 1, "K": 1024, "M": 1024**2, "G": 1024**3, "T": 1024**4}[
                                (m_sz.group(2) or "").upper()
                            ]
                            size_bytes = int(float(m_sz.group(1)) * mult)
                    files.append(
                        {
                            "name": fname,
                            "path": fname,
                            "download_url": suppl_base + quote(fname),
                            "size_bytes": size_bytes,
                            "oversized": size_bytes > self.max_file_bytes,
                            "is_tabular_candidate": _is_tabular_filename(fname)
                            and size_bytes <= self.max_file_bytes,
                        }
                    )
            except Exception:
                pass

        files.sort(key=_rank_repo_file)
        return {
            "ok": True,
            "repo_id": desc["repo_id"],
            "repository_kind": "geo",
            "accession": acc,
            "canonical_url": desc["canonical_url"],
            "title": title,
            "readme_excerpt": summary or None,
            "parent_doi": desc.get("parent_doi"),
            "parent_pmid": desc.get("parent_pmid"),
            "total_files": len(files),
            "tabular_candidate_count": sum(1 for f in files if f["is_tabular_candidate"]),
            "files": files,
        }

    def _inspect_figshare(self, desc: Mapping[str, Any]) -> dict[str, Any]:
        art_id = desc["article_id"]
        raw = _http_get(f"https://api.figshare.com/v2/articles/{art_id}", accept="application/json")
        data = json.loads(raw.decode("utf-8"))
        files: list[dict[str, Any]] = []
        for f in data.get("files") or []:
            if not isinstance(f, Mapping):
                continue
            name = str(f.get("name") or "")
            dl_url = str(f.get("download_url") or "")
            size = int(f.get("size") or 0)
            if name and dl_url:
                files.append(
                    {
                        "name": name,
                        "path": name,
                        "download_url": dl_url,
                        "size_bytes": size,
                        "oversized": size > self.max_file_bytes,
                        "is_tabular_candidate": _is_tabular_filename(name)
                        and size <= self.max_file_bytes,
                    }
                )
        files.sort(key=_rank_repo_file)
        desc_text = re.sub(r"<[^>]+>", " ", html.unescape(str(data.get("description") or "")))
        desc_text = re.sub(r"\s+", " ", desc_text).strip()[:4000]
        return {
            "ok": True,
            "repo_id": desc["repo_id"],
            "repository_kind": "figshare",
            "accession": desc["accession"],
            "canonical_url": desc["canonical_url"],
            "title": str(data.get("title") or ""),
            "readme_excerpt": desc_text or None,
            "parent_doi": desc.get("parent_doi"),
            "parent_pmid": desc.get("parent_pmid"),
            "total_files": len(files),
            "tabular_candidate_count": sum(1 for f in files if f["is_tabular_candidate"]),
            "files": files,
        }

    def parse(self, args: Mapping[str, Any]) -> dict[str, Any]:
        """Profile or extract records from selected tabular files in an inspected external repository."""
        repo_id = _clean_text(args.get("repo_id"))
        if not repo_id:
            raise ValueError("repo_id is required; call inspect_external_repository first")
        manifest_path = self.channel_root / repo_id / "repo_manifest.json"
        if not manifest_path.is_file():
            raise ValueError(
                f"repository {repo_id!r} has not been inspected yet; call inspect_external_repository first"
            )
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        mode = (_clean_text(args.get("mode")) or "profile").lower()
        if mode not in {"profile", "extract"}:
            raise ValueError("mode must be 'profile' or 'extract'")

        selected_names = args.get("files")
        all_files = [f for f in (manifest.get("files") or []) if isinstance(f, Mapping)]
        if selected_names:
            wanted = {str(x).strip() for x in selected_names if str(x or "").strip()}
            chosen_files = [
                f for f in all_files if f.get("path") in wanted or f.get("name") in wanted
            ]
        else:
            max_files = max(1, int(args.get("max_files", 5)))
            chosen_files = [f for f in all_files if f.get("is_tabular_candidate")][:max_files]

        files_dir = self.channel_root / repo_id / "files"
        files_dir.mkdir(parents=True, exist_ok=True)

        downloaded_tables: list[tuple[dict[str, Any], str, list[str], list[dict[str, Any]]]] = []
        file_errors: list[dict[str, str]] = []
        for f_entry in chosen_files:
            rel_name = _safe_slug(str(f_entry.get("path") or f_entry.get("name") or "table"))
            ext_suffix = "".join(Path(str(f_entry.get("name") or "")).suffixes)
            if ext_suffix and not rel_name.lower().endswith(ext_suffix.lower()):
                rel_name += ext_suffix
            dest_path = files_dir / rel_name
            try:
                if not dest_path.is_file():
                    if f_entry.get("local_source"):
                        dest_path.write_bytes(Path(str(f_entry["local_source"])).read_bytes())
                    elif f_entry.get("download_url"):
                        accept = str(f_entry.get("accept_header") or "*/*")
                        payload = _http_get(
                            str(f_entry["download_url"]),
                            accept=accept,
                            max_bytes=self.max_file_bytes,
                        )
                        dest_path.write_bytes(payload)
                    else:
                        continue
                for sheet_label, headers, rows in _load_tabular_file(dest_path):
                    downloaded_tables.append((dict(f_entry), sheet_label, headers, rows))
            except Exception as exc:
                file_errors.append(
                    {
                        "file": str(f_entry.get("path") or f_entry.get("name")),
                        "error_type": type(exc).__name__,
                        "error": str(exc),
                    }
                )

        profiles = [
            {
                "file": str(f_entry.get("path") or f_entry.get("name")),
                "sheet_or_table": sheet_label,
                **_profile_tabular_rows(headers, rows),
            }
            for f_entry, sheet_label, headers, rows in downloaded_tables
        ]

        if mode == "profile":
            return {
                "ok": True,
                "mode": "profile",
                "repo_id": repo_id,
                "parent_doi": manifest.get("parent_doi"),
                "parent_pmid": manifest.get("parent_pmid"),
                "table_count": len(profiles),
                "tables": profiles,
                "file_errors": file_errors,
            }

        # Deterministic physical-row extraction mode
        explicit_map = dict(args.get("column_mapping") or {})
        fixed_fields = dict(args.get("fixed_fields") or {})
        row_filter = dict(args.get("row_filter") or {})
        parent_doi = _clean_text(args.get("parent_doi")) or _clean_text(manifest.get("parent_doi"))
        parent_pmid = _clean_text(args.get("parent_pmid")) or _clean_text(
            manifest.get("parent_pmid")
        )
        if fixed_fields and not (parent_doi or parent_pmid):
            raise ValueError(
                "fixed_fields (such as study-wide peptide or MHC) requires parent_doi or parent_pmid provenance"
            )
        explicit_fixed_label: int | None = None
        if "label" in fixed_fields and fixed_fields.get("label") is not None:
            explicit_fixed_label = _coerce_label(fixed_fields.get("label"), default_label=None)
            if explicit_fixed_label == 1 and not _clean_text(fixed_fields.get("assay_type")):
                raise ValueError(
                    "setting fixed_fields.label=1 requires an explicit experimental assay_type in fixed_fields"
                )

        extracted: list[dict[str, Any]] = []
        for (f_entry, sheet_label, headers, rows), prof in zip(downloaded_tables, profiles):
            col_map = dict(prof["suggested_column_mapping"])
            col_map.update({str(k): str(v) for k, v in explicit_map.items() if v})
            file_label = str(f_entry.get("path") or f_entry.get("name"))

            # Support paired single-cell contig format (chain=TRA/TRB grouped by tcr_id/barcode)
            has_contig_pair = (
                "chain" in col_map
                and "cdr3_single" in col_map
                and "tcr_id" in col_map
                and "cdr3_alpha" not in col_map
                and "cdr3_beta" not in col_map
            )
            if has_contig_pair:
                grouped: dict[str, dict[str, Any]] = {}
                for r_idx, row in enumerate(rows, start=2):
                    if not self._passes_row_filter(row, row_filter):
                        continue
                    clone_key = _clean_text(row.get(col_map["tcr_id"]))
                    chain_val = _clean_text(row.get(col_map["chain"])).upper()
                    cdr3_val = _clean_seq(row.get(col_map["cdr3_single"]))
                    if (
                        not clone_key
                        or not cdr3_val
                        or chain_val not in {"TRA", "TRB", "ALPHA", "BETA", "TCRA", "TCRB"}
                    ):
                        continue
                    pep = _clean_seq(row.get(col_map.get("peptide", ""))) or _clean_seq(
                        fixed_fields.get("peptide")
                    )
                    mhc = _clean_text(row.get(col_map.get("mhc", ""))) or _clean_text(
                        fixed_fields.get("mhc")
                    )
                    g_key = f"{clone_key}::{pep}::{mhc}"
                    entry = grouped.get(g_key)
                    if entry is None:
                        entry = {
                            "clone_id": clone_key,
                            "peptide": pep,
                            "mhc": mhc,
                            "cdr3_alpha": None,
                            "cdr3_beta": None,
                            "v_alpha": None,
                            "j_alpha": None,
                            "v_beta": None,
                            "j_beta": None,
                            "assay_type": _clean_text(row.get(col_map.get("assay_type", "")))
                            or _clean_text(fixed_fields.get("assay_type"))
                            or "External repository repertoire/assay",
                            "label": _coerce_label(
                                row.get(col_map.get("label", "")),
                                default_label=explicit_fixed_label,
                            ),
                            "physical_rows": [r_idx],
                            "raw_literals": {},
                        }
                        grouped[g_key] = entry
                    else:
                        entry["physical_rows"].append(r_idx)
                    if chain_val in {"TRA", "ALPHA", "TCRA"}:
                        entry["cdr3_alpha"] = cdr3_val
                        if "v_gene_single" in col_map:
                            entry["v_alpha"] = (
                                _clean_text(row.get(col_map["v_gene_single"])) or None
                            )
                        if "j_gene_single" in col_map:
                            entry["j_alpha"] = (
                                _clean_text(row.get(col_map["j_gene_single"])) or None
                            )
                    else:
                        entry["cdr3_beta"] = cdr3_val
                        if "v_gene_single" in col_map:
                            entry["v_beta"] = _clean_text(row.get(col_map["v_gene_single"])) or None
                        if "j_gene_single" in col_map:
                            entry["j_beta"] = _clean_text(row.get(col_map["j_gene_single"])) or None
                for entry in grouped.values():
                    if not entry["peptide"] or (not entry["cdr3_alpha"] and not entry["cdr3_beta"]):
                        continue
                    domain = classify_four_mhc_domain(
                        entry["mhc"] or "",
                        species_hint=_clean_text(fixed_fields.get("host_species")),
                    )
                    extracted.append(
                        {
                            "channel": "external_repository",
                            "repo_id": repo_id,
                            "repository_kind": manifest.get("repository_kind"),
                            "repository_url": manifest.get("canonical_url"),
                            "parent_doi": parent_doi or None,
                            "parent_pmid": parent_pmid or None,
                            "mhc_domain": domain,
                            "fields": {
                                "tcr_id": entry["clone_id"],
                                "peptide": entry["peptide"],
                                "mhc": entry["mhc"] or None,
                                "cdr3_alpha": entry["cdr3_alpha"],
                                "cdr3_beta": entry["cdr3_beta"],
                                "v_alpha": entry["v_alpha"],
                                "j_alpha": entry["j_alpha"],
                                "v_beta": entry["v_beta"],
                                "j_beta": entry["j_beta"],
                                "assay_type": entry["assay_type"],
                                "label": entry["label"],
                            },
                            "source_locator": {
                                "repository": manifest.get("canonical_url"),
                                "accession": manifest.get("accession"),
                                "parent_doi": parent_doi or None,
                                "parent_pmid": parent_pmid or None,
                                "file": file_label,
                                "sheet_or_table": sheet_label,
                                "physical_rows": entry["physical_rows"],
                            },
                        }
                    )
                continue

            for r_idx, row in enumerate(rows, start=2):
                if not self._passes_row_filter(row, row_filter):
                    continue
                pep = _clean_seq(row.get(col_map.get("peptide", ""))) or _clean_seq(
                    fixed_fields.get("peptide")
                )
                cdr3_a = _clean_seq(row.get(col_map.get("cdr3_alpha", "")))
                cdr3_b = _clean_seq(row.get(col_map.get("cdr3_beta", "")))
                if not cdr3_b and "cdr3_single" in col_map and "cdr3_alpha" not in col_map:
                    cdr3_b = _clean_seq(row.get(col_map["cdr3_single"]))
                full_a = _clean_seq(row.get(col_map.get("full_alpha", "")))
                full_b = _clean_seq(row.get(col_map.get("full_beta", "")))
                if not pep or not any((cdr3_a, cdr3_b, full_a, full_b)):
                    continue
                mhc = _clean_text(row.get(col_map.get("mhc", ""))) or _clean_text(
                    fixed_fields.get("mhc")
                )
                domain = classify_four_mhc_domain(
                    mhc, species_hint=_clean_text(fixed_fields.get("host_species"))
                )
                raw_literals = {
                    col_name: row.get(col_name)
                    for col_name in col_map.values()
                    if col_name in row and row.get(col_name) not in (None, "")
                }
                extracted.append(
                    {
                        "channel": "external_repository",
                        "repo_id": repo_id,
                        "repository_kind": manifest.get("repository_kind"),
                        "repository_url": manifest.get("canonical_url"),
                        "parent_doi": parent_doi or None,
                        "parent_pmid": parent_pmid or None,
                        "mhc_domain": domain,
                        "fields": {
                            "tcr_id": _clean_text(row.get(col_map.get("tcr_id", ""))) or None,
                            "peptide": pep,
                            "mhc": mhc or None,
                            "cdr3_alpha": cdr3_a or None,
                            "cdr3_beta": cdr3_b or None,
                            "v_alpha": _clean_text(row.get(col_map.get("v_alpha", ""))) or None,
                            "j_alpha": _clean_text(row.get(col_map.get("j_alpha", ""))) or None,
                            "v_beta": _clean_text(row.get(col_map.get("v_beta", ""))) or None,
                            "j_beta": _clean_text(row.get(col_map.get("j_beta", ""))) or None,
                            "full_alpha": full_a or None,
                            "full_beta": full_b or None,
                            "assay_type": _clean_text(row.get(col_map.get("assay_type", "")))
                            or _clean_text(fixed_fields.get("assay_type"))
                            or "External repository table",
                            "label": _coerce_label(
                                row.get(col_map.get("label", "")),
                                default_label=explicit_fixed_label,
                            ),
                        },
                        "source_locator": {
                            "repository": manifest.get("canonical_url"),
                            "accession": manifest.get("accession"),
                            "parent_doi": parent_doi or None,
                            "parent_pmid": parent_pmid or None,
                            "file": file_label,
                            "sheet_or_table": sheet_label,
                            "physical_row": r_idx,
                            "raw_literals": raw_literals,
                        },
                    }
                )

        out_jsonl = self.channel_root / repo_id / "extracted_records.jsonl"
        merged_by_key: dict[str, dict[str, Any]] = {}
        if out_jsonl.is_file():
            for line in out_jsonl.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    prior = json.loads(line)
                    ploc = prior.get("source_locator") or {}
                    pkey = f"{ploc.get('file')}::{ploc.get('sheet_or_table')}::{ploc.get('physical_row') or ploc.get('physical_rows')}"
                    merged_by_key[pkey] = prior
        for rec in extracted:
            rloc = rec.get("source_locator") or {}
            rkey = f"{rloc.get('file')}::{rloc.get('sheet_or_table')}::{rloc.get('physical_row') or rloc.get('physical_rows')}"
            merged_by_key[rkey] = rec
        with out_jsonl.open("w", encoding="utf-8") as handle:
            for rec in merged_by_key.values():
                handle.write(json.dumps(rec, ensure_ascii=False) + "\n")

        domain_counts: dict[str, int] = {}
        for r in extracted:
            d = str(r.get("mhc_domain") or "unclassified")
            domain_counts[d] = domain_counts.get(d, 0) + 1

        return {
            "ok": True,
            "mode": "extract",
            "repo_id": repo_id,
            "parent_doi": parent_doi or None,
            "parent_pmid": parent_pmid or None,
            "extracted_record_count": len(extracted),
            "domain_counts": domain_counts,
            "records_path": str(out_jsonl),
            "sample_records": extracted[:5],
            "file_errors": file_errors,
        }

    @staticmethod
    def _passes_row_filter(row: Mapping[str, Any], row_filter: Mapping[str, Any]) -> bool:
        for col, expected in row_filter.items():
            actual = _clean_text(row.get(col))
            if isinstance(expected, Sequence) and not isinstance(expected, str):
                if actual.casefold() not in {str(x).casefold() for x in expected}:
                    return False
            else:
                if actual.casefold() != str(expected).casefold():
                    return False
        return True
