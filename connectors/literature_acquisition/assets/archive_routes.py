"""Resolve data-archive and code-repository landing pages into direct file download URLs.

Distinguishes downloadable repository records (NCBI GEO series/samples, BioProject-linked GEO,
Zenodo records, GitHub/Bitbucket repositories, Figshare, Dryad, OSF, EBI BioStudies/ENA/PRIDE,
and Mendeley Data) from methodological software/tool/reference links (`kind="reference"`).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from urllib.parse import quote, unquote, urlsplit

#: Per-file download size ceiling (raw sequencing tarballs above this limit are skipped and logged).
DEFAULT_MAX_FILE_BYTES = 512 * 1024 * 1024

#: Primary structured tabular and single-cell annotated extensions.
_TABULAR = (
    ".csv",
    ".tsv",
    ".txt",
    ".xlsx",
    ".xls",
    ".json",
    ".h5ad",
    ".parquet",
    ".csv.gz",
    ".tsv.gz",
    ".txt.gz",
)

#: Secondary structured objects and compressed archives.
_STRUCTURED_ARCHIVE = (
    ".rds",
    ".rda",
    ".rdata",
    ".h5",
    ".zip",
    ".tar.gz",
    ".tgz",
)

#: 10x Genomics raw gene-expression sparse matrix helper files (deprioritized behind receptor tables).
_10X_GEX_HELPER_RE = re.compile(
    r"(?:^|[/_-])(?:barcodes|features|genes|matrix)\.(?:tsv|mtx)(?:\.gz)?$",
    re.IGNORECASE,
)

#: Filename keywords indicating immune-receptor or antigen-specificity tables.
_IMMUNE_DATA_HINT_RE = re.compile(
    r"(?:vdj|tcr|cdr3|contig|clonotyp|clone|epitope|peptide|dextramer|tetramer|multimer|pmhc|phla|mhc|hla|antigen|react|specific|annot)",
    re.IGNORECASE,
)

#: Methodological software, package, or online-tool hosts treated as citations rather than datasets.
_REFERENCE_HOSTS = {
    "pypi.org",
    "cran.r-project.org",
    "bioconductor.org",
    "anaconda.org",
    "10xgenomics.com",
    "illumina.com",
    "qiagen.com",
    "thermofisher.com",
    "tools.iedb.org",
    "nextgen-tools.iedb.org",
    "cedar.iedb.org",
    "bowtie-bio.sourceforge.net",
    "broadinstitute.org",
    "r-project.org",
}

#: Repository domains that act as generic citations when linked without an accession or record ID.
_ARCHIVE_HOME_HOSTS = {
    "ebi.ac.uk",
    "ncbi.nlm.nih.gov",
    "zenodo.org",
    "figshare.com",
    "datadryad.org",
    "osf.io",
    "immport.org",
    "iedb.org",
    "ega-archive.org",
    "data.mendeley.com",
    "mendeley.com",
    "vdjdb.cdr3.net",
    "synapse.org",
}


@dataclass(frozen=True)
class ZenodoFileEntry:
    """Single file entry within a Zenodo record (ordered by extraction priority)."""

    filename: str
    url: str
    size_bytes: int = 0
    tier: int = 0
    is_10x_gex_helper: bool = False


@dataclass
class ZenodoRecordResolution:
    """Record-level multi-file resolution result for a Zenodo deposition."""

    kind: str  # "files" | "archive" | "reference" | "unresolved"
    record_id: str = ""
    resolved_record_id: str = ""
    files: list[ZenodoFileEntry] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    archive_url: str = ""
    reason: str = ""


@dataclass
class ArchiveRoute:
    """Resolution outcome for an external archive or repository link."""

    kind: str  # "file" | "reference" | "unresolved"
    url: str = ""
    filename: str = ""
    reason: str = ""
    media_type: str = ""
    known_size_bytes: int | None = None
    skipped: list[str] = field(default_factory=list)
    candidate_files: list[ZenodoFileEntry] = field(default_factory=list)

    @property
    def is_file(self) -> bool:
        return self.kind == "file" and bool(self.url)


def _host(url: str) -> str:
    try:
        return (urlsplit(url).hostname or "").lower().removeprefix("www.").strip(".")
    except ValueError:
        return ""


def _matches(host: str, hosts) -> bool:
    return host in hosts or any(host.endswith("." + item) for item in hosts)


def _reference(reason: str) -> ArchiveRoute:
    return ArchiveRoute(kind="reference", reason=reason)


def is_10x_gex_helper_filename(name: str) -> bool:
    """Return True if filename matches 10x raw expression matrix helper files."""
    return bool(_10X_GEX_HELPER_RE.search(str(name or "").strip()))


def _file_priority_tier(name: str) -> tuple[int, int]:
    low = str(name or "").strip().lower()
    if is_10x_gex_helper_filename(low):
        return (2, 1)
    immune_boost = 0 if _IMMUNE_DATA_HINT_RE.search(low) else 1
    if any(low.endswith(ext) for ext in _TABULAR):
        return (0, immune_boost)
    if any(low.endswith(ext) for ext in _STRUCTURED_ARCHIVE):
        return (1, immune_boost)
    return (3, immune_boost)


def _prefer(names: list[tuple[str, str, int]]) -> list[tuple[str, str, int]]:
    """Order tabular/annotated immune files first, archives second, and 10x matrix helpers last."""

    def rank(item: tuple[str, str, int]) -> tuple[int, int, int]:
        tier, subtier = _file_priority_tier(item[0])
        return (tier, subtier, item[2] or 0)

    return sorted(names, key=rank)


# --------------------------------------------------------------------------
# Repository-specific route resolvers


_SIZE_RE = re.compile(r"(\d+(?:\.\d+)?)\s*([KMGT])?", re.IGNORECASE)
_SIZE_MULT = {"": 1, "K": 1024, "M": 1024**2, "G": 1024**3, "T": 1024**4}


def _human_size(text: str) -> int:
    """Parse the trailing human-readable size token from an FTP directory listing line."""
    token = str(text or "").strip().split()[-1] if str(text or "").strip() else ""
    match = _SIZE_RE.fullmatch(token)
    if not match:
        return 0
    try:
        return int(float(match.group(1)) * _SIZE_MULT[(match.group(2) or "").upper()])
    except (ValueError, KeyError):
        return 0


_GEO_ACC = re.compile(r"\b(GSE\d+)\b", re.I)
_GEO_SAMPLE_ACC = re.compile(r"\b(GSM\d+)\b", re.I)
_ZENODO_ID = re.compile(r"(?:zenodo\.org/(?:records?|record)/|10\.5281/zenodo\.)(\d+)", re.I)
_ZENODO_API_FILE_RE = re.compile(
    r"zenodo\.org/api/records/\d+/files/([^/?#]+)/content(?:$|[?#])", re.I
)
_ZENODO_WEB_FILE_RE = re.compile(
    r"zenodo\.org/(?:records?|record)/\d+/files/([^/?#]+)(?:$|[?#])", re.I
)


def extract_zenodo_file_url_filename(url: str) -> str:
    """Extract the decoded filename from a direct Zenodo single-file download URL."""
    text = str(url or "").strip()
    if not text:
        return ""
    for pattern in (_ZENODO_API_FILE_RE, _ZENODO_WEB_FILE_RE):
        match = pattern.search(text)
        if match:
            return unquote(match.group(1)).strip()
    return ""


def extract_zenodo_record_id(url: str) -> str:
    """Extract a Zenodo record ID unless the URL already targets a single file."""
    text = str(url or "").strip()
    if not text or extract_zenodo_file_url_filename(text):
        return ""
    match = _ZENODO_ID.search(text)
    return match.group(1) if match else ""


_FIGSHARE_ID = re.compile(r"figshare\.com/articles/(?:[^/]+/)*[^/]+/(\d+)", re.I)
_GITHUB_REPO = re.compile(r"github\.com/([^/\s]+)/([^/\s#?]+)", re.I)
_DRYAD_DOI = re.compile(r"(10\.5061/dryad\.[A-Za-z0-9._-]+)", re.I)
_OSF_ID = re.compile(r"osf\.io/([A-Za-z0-9]{5})", re.I)


_EFETCH = (
    "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
    "?db={db}&id={acc}&rettype=fasta&retmode=text"
)
_SEQ_ACC = re.compile(r"/(nuccore|protein|nucleotide)/([A-Za-z0-9_.]+)", re.I)
_SRA_ACC = re.compile(r"\b((?:SRP|SRR|SRX|SRS|ERP|ERR|PRJNA|PRJEB|SAMN)\d+)\b", re.I)
_DBGAP_ACC = re.compile(r"\b(phs\d+)\b", re.I)
_BIOPROJECT_ACC = re.compile(r"\b(PRJNA\d+)\b", re.I)

_ESEARCH = (
    "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?db={db}&term={term}&retmode=json"
)
_ELINK = (
    "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/elink.fcgi"
    "?dbfrom={dbfrom}&db={db}&id={uid}&retmode=json"
)
_ESUMMARY = (
    "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi?db={db}&id={uid}&retmode=json"
)


def _ncbi_route(url: str, get, max_bytes: int) -> ArchiveRoute:
    """Classify NCBI endpoints into downloadable GEO supplements vs reference/raw-read entries."""

    host = _host(url)
    if host.startswith("blast."):
        return _reference("BLAST web service link treated as tool reference")
    if _GEO_ACC.search(url):
        return _geo_route(url, get, max_bytes)
    if _GEO_SAMPLE_ACC.search(url):
        return _geo_sample_route(url, get, max_bytes)
    if _SEQ_ACC.search(url):
        return _reference("Single NCBI sequence accession treated as reference")
    if _DBGAP_ACC.search(url):
        return _reference("Controlled-access dbGaP study requires authorization")
    if "/bioproject/" in urlsplit(url).path.lower():
        return _bioproject_route(url, get, max_bytes)
    if _SRA_ACC.search(url):
        return _reference("SRA/BioProject raw sequencing accession treated as reference")
    return _reference("NCBI URL without downloadable dataset accession treated as reference")


def _geo_lookup(acc: str, segment: str, label: str, get, max_bytes: int) -> ArchiveRoute:
    """Resolve supplementary files from NCBI GEO series (GSE) or sample (GSM) FTP directories."""

    stem = acc[:-3] + "nnn" if len(acc) > 6 else acc + "nnn"
    base = f"https://ftp.ncbi.nlm.nih.gov/geo/{segment}/{stem}/{acc}/suppl/"
    rows: list[tuple[str, str, int]] = []
    body = get(base + "filelist.txt")
    if body:
        for line in body.decode("utf-8", "replace").splitlines():
            parts = line.split("\t")
            if len(parts) < 4 or parts[0].startswith("#") or parts[0] == "Archive":
                continue
            name = parts[1].strip()
            try:
                size = int(parts[3])
            except (ValueError, IndexError):
                size = 0
            rows.append((name, base + quote(name), size))
    if not rows:
        # Fall back to parsing the HTML directory index when filelist.txt is absent.
        listing = get(base)
        if listing:
            text = listing.decode("utf-8", "replace")
            for href, tail in re.findall(
                r'<a href="([^"]*)"[^>]*>.*?</a>\s*([^<\n]*)', text, re.IGNORECASE | re.DOTALL
            ):
                name = unquote(href).strip()
                if (
                    not name
                    or name.endswith("/")
                    or name.startswith(".")
                    or "://" in name
                    or name.startswith("/")
                    or "?" in name
                    or "#" in name
                ):
                    continue
                rows.append((name, base + quote(name), _human_size(tail)))
    if not rows:
        return ArchiveRoute(
            kind="unresolved",
            reason=f"{acc} suppl/ has no filelist.txt or parseable file entries for this {label}",
        )
    ordered = _prefer(rows)
    skipped = [f"{n} ({s} bytes)" for n, _u, s in ordered if s and s > max_bytes]
    usable = [r for r in ordered if not (r[2] and r[2] > max_bytes)]
    if not usable:
        return ArchiveRoute(
            kind="unresolved",
            reason=f"{acc} supplementary files all exceed {max_bytes} bytes",
            skipped=skipped,
        )
    name, file_url, size = usable[0]
    extra = len(usable) - 1
    return ArchiveRoute(
        kind="file",
        url=file_url,
        known_size_bytes=size or None,
        reason=f"{acc} suppl/{name}"
        + (f" ({extra} additional file(s) in directory)" if extra else ""),
        skipped=skipped,
    )


def _geo_route(url: str, get, max_bytes: int) -> ArchiveRoute:
    match = _GEO_ACC.search(url)
    if not match:
        return _reference("NCBI URL without GSE accession treated as reference")
    return _geo_lookup(match.group(1).upper(), "series", "series", get, max_bytes)


def _geo_sample_route(url: str, get, max_bytes: int) -> ArchiveRoute:
    match = _GEO_SAMPLE_ACC.search(url)
    if not match:
        return _reference("NCBI URL without GSM accession treated as reference")
    return _geo_lookup(match.group(1).upper(), "samples", "sample", get, max_bytes)


def _bioproject_route(url: str, get, max_bytes: int) -> ArchiveRoute:
    """Resolve BioProject accessions linked to GEO series via Entrez elink."""

    match = _BIOPROJECT_ACC.search(url)
    if not match:
        return _reference("BioProject URL without PRJNA accession treated as reference")
    acc = match.group(1).upper()

    search_body = get(_ESEARCH.format(db="bioproject", term=acc))
    uid = ""
    if search_body:
        try:
            uid = (
                json.loads(search_body.decode("utf-8", "replace"))
                .get("esearchresult", {})
                .get("idlist", [""])[0]
            )
        except (ValueError, IndexError, AttributeError):
            uid = ""
    if not uid:
        return ArchiveRoute(kind="unresolved", reason=f"BioProject {acc} UID not found in NCBI")

    gds_body = get(_ELINK.format(dbfrom="bioproject", db="gds", uid=uid))
    gse_acc = ""
    if gds_body:
        try:
            linksetdbs = (
                json.loads(gds_body.decode("utf-8", "replace"))
                .get("linksets", [{}])[0]
                .get("linksetdbs")
                or []
            )
        except (ValueError, IndexError, AttributeError):
            linksetdbs = []
        gds_uids = []
        for entry in linksetdbs:
            if entry.get("linkname") == "bioproject_gds":
                gds_uids = entry.get("links") or []
                break
        for gds_uid in gds_uids:
            summary_body = get(_ESUMMARY.format(db="gds", uid=gds_uid))
            if not summary_body:
                continue
            try:
                info = (
                    json.loads(summary_body.decode("utf-8", "replace"))
                    .get("result", {})
                    .get(str(gds_uid), {})
                )
            except ValueError:
                info = {}
            candidate = str(info.get("accession") or "").upper()
            if candidate.startswith("GSE"):
                gse_acc = candidate
                break
    if gse_acc:
        route = _geo_lookup(gse_acc, "series", "series", get, max_bytes)
        route.reason = f"BioProject {acc} linked via elink to {gse_acc}: {route.reason}"
        return route

    sra_body = get(_ELINK.format(dbfrom="bioproject", db="sra", uid=uid))
    has_sra = False
    if sra_body:
        try:
            linksetdbs = (
                json.loads(sra_body.decode("utf-8", "replace"))
                .get("linksets", [{}])[0]
                .get("linksetdbs")
                or []
            )
        except (ValueError, IndexError, AttributeError):
            linksetdbs = []
        has_sra = any(entry.get("links") for entry in linksetdbs)
    if has_sra:
        return _reference(
            f"BioProject {acc} linked only to SRA raw sequencing reads without tabular files"
        )
    return _reference(f"BioProject {acc} not linked to GEO or SRA; treated as reference")


def resolve_zenodo_record_files(
    url: str, get, *, max_bytes: int = DEFAULT_MAX_FILE_BYTES
) -> ZenodoRecordResolution | None:
    """Resolve the prioritized file manifest for a Zenodo record URL or DOI."""
    direct_name = extract_zenodo_file_url_filename(url)
    if direct_name:
        return None
    match = _ZENODO_ID.search(str(url or ""))
    if not match:
        host = _host(url)
        if host == "zenodo.org" or host.endswith(".zenodo.org"):
            return ZenodoRecordResolution(
                kind="reference", reason="Zenodo URL without record ID treated as reference"
            )
        return None
    rec = match.group(1)
    body = get(f"https://zenodo.org/api/records/{rec}")
    if not body:
        return ZenodoRecordResolution(
            kind="unresolved", record_id=rec, reason=f"Zenodo record {rec} metadata unavailable"
        )
    try:
        data = json.loads(body.decode("utf-8", "replace"))
    except ValueError:
        return ZenodoRecordResolution(
            kind="unresolved", record_id=rec, reason=f"Zenodo record {rec} returned non-JSON body"
        )
    if not isinstance(data, dict):
        return ZenodoRecordResolution(
            kind="unresolved", record_id=rec, reason=f"Zenodo record {rec} metadata malformed"
        )
    resolved_id = str(data.get("id") or rec)
    entries = data.get("files") or []
    rows = [
        (
            str(f.get("key") or f.get("filename") or "").strip(),
            str((f.get("links") or {}).get("self") or f.get("link") or "").strip(),
            int(f.get("size") or 0),
        )
        for f in entries
        if isinstance(f, dict)
    ]
    rows = [r for r in rows if r[0] and r[1]]
    archive = str((data.get("links") or {}).get("archive") or "").strip()
    if rows:
        ordered = _prefer(rows)
        skipped = [f"{n} ({s} bytes)" for n, _u, s in ordered if s and s > max_bytes]
        usable = [
            ZenodoFileEntry(
                filename=n,
                url=u,
                size_bytes=s,
                tier=_file_priority_tier(n)[0],
                is_10x_gex_helper=is_10x_gex_helper_filename(n),
            )
            for n, u, s in ordered
            if not (s and s > max_bytes)
        ]
        if usable:
            return ZenodoRecordResolution(
                kind="files",
                record_id=rec,
                resolved_record_id=resolved_id,
                files=usable,
                skipped=skipped,
                archive_url=archive,
                reason=f"Zenodo {rec} resolved {len(usable)} usable file(s)",
            )
        return ZenodoRecordResolution(
            kind="unresolved",
            record_id=rec,
            resolved_record_id=resolved_id,
            skipped=skipped,
            archive_url=archive,
            reason=f"Zenodo record {rec} files all exceed {max_bytes} bytes",
        )
    if archive:
        return ZenodoRecordResolution(
            kind="archive",
            record_id=rec,
            resolved_record_id=resolved_id,
            archive_url=archive,
            reason=f"Zenodo {rec} record archive bundle",
        )
    return ZenodoRecordResolution(
        kind="unresolved",
        record_id=rec,
        resolved_record_id=resolved_id,
        reason=f"Zenodo record {rec} has no downloadable files",
    )


def _zenodo_route(url: str, get, max_bytes: int) -> ArchiveRoute:
    direct_name = extract_zenodo_file_url_filename(url)
    if direct_name:
        return ArchiveRoute(
            kind="file",
            url=url,
            filename=direct_name,
            reason=f"Zenodo direct file link {direct_name}",
        )
    resolution = resolve_zenodo_record_files(url, get, max_bytes=max_bytes)
    if resolution is None:
        return _reference("Zenodo URL without record ID treated as reference")
    if resolution.kind == "reference":
        return _reference(resolution.reason)
    if resolution.kind == "files" and resolution.files:
        top = resolution.files[0]
        extra = len(resolution.files) - 1
        return ArchiveRoute(
            kind="file",
            url=top.url,
            filename=top.filename,
            known_size_bytes=top.size_bytes or None,
            reason=(
                f"Zenodo {resolution.record_id}/{top.filename}"
                + (f" ({extra} additional file(s) available)" if extra else "")
            ),
            skipped=resolution.skipped,
            candidate_files=list(resolution.files),
        )
    if resolution.kind == "archive" and resolution.archive_url:
        return ArchiveRoute(
            kind="file",
            url=resolution.archive_url,
            filename=f"zenodo-{resolution.record_id}.zip",
            reason=resolution.reason,
            skipped=resolution.skipped,
        )
    return ArchiveRoute(kind="unresolved", reason=resolution.reason, skipped=resolution.skipped)


def _github_route(url: str, get, max_bytes: int) -> ArchiveRoute:
    match = _GITHUB_REPO.search(url)
    if not match:
        return _reference("GitHub URL is not a repository address")
    owner, repo = match.group(1), match.group(2).removesuffix(".git")
    if owner.lower() in {"orgs", "features", "about", "topics", "search"}:
        return _reference("GitHub URL is not a repository address")
    body = get(f"https://api.github.com/repos/{owner}/{repo}")
    branch = "main"
    if body:
        try:
            branch = str(
                json.loads(body.decode("utf-8", "replace")).get("default_branch") or "main"
            )
        except ValueError:
            pass
    return ArchiveRoute(
        kind="file",
        url=f"https://codeload.github.com/{owner}/{repo}/tar.gz/refs/heads/{branch}",
        filename=f"{repo}-{branch}.tar.gz",
        media_type="application/gzip",
        reason=f"GitHub {owner}/{repo}@{branch} source archive",
    )


def _figshare_route(url: str, get, max_bytes: int) -> ArchiveRoute:
    match = _FIGSHARE_ID.search(url)
    if not match:
        return _reference("Figshare URL without article ID treated as reference")
    art = match.group(1)
    body = get(f"https://api.figshare.com/v2/articles/{art}/files")
    if not body:
        return ArchiveRoute(kind="unresolved", reason=f"Figshare {art} file manifest unavailable")
    try:
        entries = json.loads(body.decode("utf-8", "replace"))
    except ValueError:
        return ArchiveRoute(kind="unresolved", reason=f"Figshare {art} returned non-JSON body")
    rows = [
        (str(f.get("name") or ""), str(f.get("download_url") or ""), int(f.get("size") or 0))
        for f in entries
        if isinstance(f, dict)
    ]
    rows = [r for r in rows if r[0] and r[1]]
    if not rows:
        return ArchiveRoute(kind="unresolved", reason=f"Figshare {art} has no files")
    ordered = _prefer(rows)
    skipped = [f"{n} ({s} bytes)" for n, _u, s in ordered if s and s > max_bytes]
    usable = [r for r in ordered if not (r[2] and r[2] > max_bytes)]
    if not usable:
        return ArchiveRoute(
            kind="unresolved", reason=f"Figshare {art} files all exceed size limit", skipped=skipped
        )
    name, file_url, size = usable[0]
    extra = len(usable) - 1
    return ArchiveRoute(
        kind="file",
        url=file_url,
        filename=name,
        known_size_bytes=size or None,
        reason=f"Figshare {art}/{name}" + (f" ({extra} additional file(s))" if extra else ""),
        skipped=skipped,
    )


def _dryad_route(url: str, get, max_bytes: int) -> ArchiveRoute:
    match = _DRYAD_DOI.search(url)
    if not match:
        return _reference("Dryad URL without dataset DOI treated as reference")
    raw = match.group(1)
    doi = quote("doi:" + raw, safe="")
    body = get(f"https://datadryad.org/api/v2/datasets/{doi}/versions")
    if body:
        try:
            data = json.loads(body.decode("utf-8", "replace"))
        except ValueError:
            data = {}
        versions = (data.get("_embedded") or {}).get("stash:versions") or []
        if versions:
            link = ((versions[-1].get("_links") or {}).get("stash:files") or {}).get("href") or ""
            if link:
                files_body = get("https://datadryad.org" + link if link.startswith("/") else link)
                rows = []
                if files_body:
                    try:
                        fd = json.loads(files_body.decode("utf-8", "replace"))
                    except ValueError:
                        fd = {}
                    for f in (fd.get("_embedded") or {}).get("stash:files") or []:
                        href = ((f.get("_links") or {}).get("stash:download") or {}).get(
                            "href"
                        ) or ""
                        if href:
                            rows.append(
                                (
                                    str(f.get("path") or ""),
                                    "https://datadryad.org" + href
                                    if href.startswith("/")
                                    else href,
                                    int(f.get("size") or 0),
                                )
                            )
                if rows:
                    ordered = _prefer(rows)
                    skipped = [f"{n} ({s} bytes)" for n, _u, s in ordered if s and s > max_bytes]
                    usable = [r for r in ordered if not (r[2] and r[2] > max_bytes)]
                    if usable:
                        name, file_url, size = usable[0]
                        extra = len(usable) - 1
                        return ArchiveRoute(
                            kind="file",
                            url=file_url,
                            known_size_bytes=size or None,
                            reason=f"Dryad {raw}/{name}"
                            + (f" ({extra} additional file(s))" if extra else ""),
                            skipped=skipped,
                        )
    return ArchiveRoute(kind="unresolved", reason=f"Dryad {raw} file manifest unavailable")


def _osf_route(url: str, get, max_bytes: int) -> ArchiveRoute:
    match = _OSF_ID.search(url)
    if not match:
        return _reference("OSF URL without node ID treated as reference")
    node = match.group(1)
    return ArchiveRoute(
        kind="file",
        url=f"https://files.osf.io/v1/resources/{node}/providers/osfstorage/?zip=",
        media_type="application/zip",
        reason=f"OSF {node} storage archive",
    )


_EBI_STUDY = re.compile(r"\b(E-\w{4}-\d+)\b", re.I)
_ENA_ACC = re.compile(r"\b((?:PRJEB|PRJNA|ERP|SRP|ERR|SRR)\d+)\b", re.I)

#: EBI reference database and online-service path prefixes.
_EBI_REFERENCE_SEGMENTS = (
    "ipd",
    "thornton-srv",
    "training",
    "about",
    "services",
    "tools",
    "interpro",
    "uniprot",
    "chembl",
    "intact",
)


def _ebi_route(url: str, get, max_bytes: int) -> ArchiveRoute:
    path = urlsplit(url).path.strip("/").lower()
    head = path.split("/", 1)[0] if path else ""
    if not path:
        return _reference("EBI homepage without dataset accession")
    if head in _EBI_REFERENCE_SEGMENTS:
        return _reference(f"EBI /{head} reference database or tool page")
    if path.startswith("pdbe/"):
        return _reference("PDBe structural entry handled via structure route")
    study = _EBI_STUDY.search(url)
    if study:
        acc = study.group(1).upper()
        return ArchiveRoute(
            kind="file",
            url=f"https://www.ebi.ac.uk/biostudies/api/v1/studies/{acc}",
            media_type="application/json",
            reason=f"BioStudies {acc} study metadata and file manifest",
        )
    ena = _ENA_ACC.search(url)
    if ena:
        acc = ena.group(1).upper()
        return ArchiveRoute(
            kind="file",
            url=(
                "https://www.ebi.ac.uk/ena/portal/api/filereport"
                f"?accession={acc}&result=read_run&format=tsv"
            ),
            media_type="text/tab-separated-values",
            reason=f"ENA {acc} run manifest",
        )
    if path.startswith("pride/"):
        return _pride_route(url, get, max_bytes)
    return _reference("EBI URL without downloadable dataset accession treated as reference")


_PRIDE_ACC = re.compile(r"\b(PXD\d+)\b", re.I)


def _pride_route(url: str, get, max_bytes: int) -> ArchiveRoute:
    """Resolve public PRIDE v3 project files over HTTPS."""

    match = _PRIDE_ACC.search(url)
    if not match:
        return ArchiveRoute(kind="unresolved", reason="PRIDE URL missing parseable PXD accession")
    acc = match.group(1).upper()
    body = get(f"https://www.ebi.ac.uk/pride/ws/archive/v3/projects/{acc}/files")
    if not body:
        return ArchiveRoute(kind="unresolved", reason=f"PRIDE {acc} file manifest unavailable")
    try:
        entries = json.loads(body.decode("utf-8", "replace"))
    except ValueError:
        return ArchiveRoute(kind="unresolved", reason=f"PRIDE {acc} returned non-JSON body")
    if not isinstance(entries, list) or not entries:
        return ArchiveRoute(
            kind="unresolved",
            reason=f"PRIDE {acc} has no public files",
        )
    rows: list[tuple[str, str, int]] = []
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        name = str(entry.get("fileName") or "")
        size = int(entry.get("fileSizeBytes") or 0)
        ftp_url = ""
        for loc in entry.get("publicFileLocations") or []:
            if isinstance(loc, dict) and "FTP" in str(loc.get("name") or ""):
                ftp_url = str(loc.get("value") or "")
                break
        if name and ftp_url.startswith("ftp://"):
            rows.append((name, "https://" + ftp_url[len("ftp://") :], size))
    if not rows:
        return ArchiveRoute(kind="unresolved", reason=f"PRIDE {acc} files have no public FTP URLs")
    ordered = _prefer(rows)
    skipped = [f"{n} ({s} bytes)" for n, _u, s in ordered if s and s > max_bytes]
    usable = [r for r in ordered if not (r[2] and r[2] > max_bytes)]
    if not usable:
        return ArchiveRoute(
            kind="unresolved",
            reason=f"PRIDE {acc} files all exceed {max_bytes} bytes",
            skipped=skipped,
        )
    name, file_url, size = usable[0]
    extra = len(usable) - 1
    return ArchiveRoute(
        kind="file",
        url=file_url,
        filename=name,
        known_size_bytes=size or None,
        reason=f"PRIDE {acc}/{name}" + (f" ({extra} additional file(s))" if extra else ""),
        skipped=skipped,
    )


_BITBUCKET = re.compile(r"bitbucket\.org/([^/\s]+)/([^/\s#?]+)", re.I)


def _bitbucket_route(url: str, get, max_bytes: int) -> ArchiveRoute:
    match = _BITBUCKET.search(url)
    if not match:
        return _reference("Bitbucket URL is not a repository address")
    owner, repo = match.group(1), match.group(2).removesuffix(".git")
    return ArchiveRoute(
        kind="file",
        url=f"https://bitbucket.org/{owner}/{repo}/get/master.tar.gz",
        media_type="application/gzip",
        reason=f"Bitbucket {owner}/{repo} source archive",
    )


_MENDELEY_ID = re.compile(r"data\.mendeley\.com/(?:datasets|public-files)/([A-Za-z0-9]+)", re.I)


def _mendeley_route(url: str, get, max_bytes: int) -> ArchiveRoute:
    match = _MENDELEY_ID.search(url)
    if not match:
        return _reference("Mendeley Data URL without dataset ID treated as reference")
    ds = match.group(1)
    version = ""
    tail = urlsplit(url).path.rstrip("/").rsplit("/", 1)[-1]
    if tail.isdigit():
        version = f"&version={tail}"
    body = get(f"https://data.mendeley.com/public-api/datasets/{ds}/files?folder_id=root{version}")
    if not body:
        return ArchiveRoute(kind="unresolved", reason=f"Mendeley {ds} file manifest unavailable")
    try:
        entries = json.loads(body.decode("utf-8", "replace"))
    except ValueError:
        return ArchiveRoute(kind="unresolved", reason=f"Mendeley {ds} returned non-JSON body")
    if isinstance(entries, dict):
        entries = entries.get("results") or entries.get("files") or []
    rows = []
    for f in entries:
        if not isinstance(f, dict):
            continue
        link = f.get("content_details") or {}
        rows.append(
            (
                str(f.get("filename") or f.get("name") or ""),
                str(link.get("download_url") or f.get("download_url") or ""),
                int(link.get("size") or f.get("size") or 0),
            )
        )
    rows = [r for r in rows if r[0] and r[1]]
    if not rows:
        return ArchiveRoute(kind="unresolved", reason=f"Mendeley {ds} has no downloadable files")
    ordered = _prefer(rows)
    skipped = [f"{n} ({s} bytes)" for n, _u, s in ordered if s and s > max_bytes]
    usable = [r for r in ordered if not (r[2] and r[2] > max_bytes)]
    if not usable:
        return ArchiveRoute(
            kind="unresolved", reason=f"Mendeley {ds} files all exceed size limit", skipped=skipped
        )
    name, file_url, size = usable[0]
    extra = len(usable) - 1
    return ArchiveRoute(
        kind="file",
        url=file_url,
        filename=name,
        known_size_bytes=size or None,
        reason=f"Mendeley {ds}/{name}" + (f" ({extra} additional file(s))" if extra else ""),
        skipped=skipped,
    )


_ROUTERS = (
    ("ncbi.nlm.nih.gov", _ncbi_route),
    ("ebi.ac.uk", _ebi_route),
    ("bitbucket.org", _bitbucket_route),
    ("data.mendeley.com", _mendeley_route),
    ("mendeley.com", _mendeley_route),
    ("zenodo.org", _zenodo_route),
    ("github.com", _github_route),
    ("figshare.com", _figshare_route),
    ("datadryad.org", _dryad_route),
    ("dryad.org", _dryad_route),
    ("osf.io", _osf_route),
)


def resolve_archive_asset(
    url: str, get, *, max_bytes: int = DEFAULT_MAX_FILE_BYTES
) -> ArchiveRoute | None:
    """Resolve an archive landing-page URL into a direct file route using caller-supplied `get(url)`."""

    host = _host(url)
    if not host:
        return None
    if _matches(host, _REFERENCE_HOSTS):
        return _reference(f"{host} software or tool page treated as reference")

    if host in {"doi.org", "dx.doi.org"}:
        doi = urlsplit(url).path.lstrip("/")
        if _ZENODO_ID.search(url):
            return _zenodo_route(url, get, max_bytes)
        if doi.lower().startswith("10.6084/m9.figshare."):
            art = doi.rsplit(".", 1)[-1]
            return _figshare_route(f"https://figshare.com/articles/dataset/x/{art}", get, max_bytes)
        if _DRYAD_DOI.search(url):
            return _dryad_route(url, get, max_bytes)
        return None

    for suffix, router in _ROUTERS:
        if host == suffix or host.endswith("." + suffix):
            return router(url, get, max_bytes)

    if _matches(host, _ARCHIVE_HOME_HOSTS):
        path = urlsplit(url).path.strip("/")
        if not path or path.count("/") == 0 and not re.search(r"\d", path):
            return _reference(f"{host} homepage without dataset accession")
    return None
