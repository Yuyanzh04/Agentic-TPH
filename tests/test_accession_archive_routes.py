"""Contract tests for PRIDE, NCBI BioProject, and GEO sample archive route resolution."""

from __future__ import annotations

import json

import pytest

from connectors.literature_acquisition.assets.archive_routes import resolve_archive_asset

# --------------------------------------------------------------------------
# PRIDE: v3 files API provides file manifest and public FTP locations rewritten to HTTPS.

PRIDE_FILES = json.dumps(
    [
        {
            "fileName": "TCRD.raw",
            "fileSizeBytes": 282865106,
            "publicFileLocations": [
                {
                    "name": "FTP Protocol",
                    "value": "ftp://ftp.pride.ebi.ac.uk/pride/data/archive/2025/05/PXD056652/TCRD.raw",
                },
            ],
        },
        {
            "fileName": "search_output.xlsx",
            "fileSizeBytes": 11376,
            "publicFileLocations": [
                {
                    "name": "FTP Protocol",
                    "value": "ftp://ftp.pride.ebi.ac.uk/pride/data/archive/2025/05/PXD056652/search_output.xlsx",
                },
            ],
        },
    ]
).encode()

PRIDE_EMPTY = b"[]"
PRIDE_NO_FTP = json.dumps(
    [
        {"fileName": "restricted.raw", "fileSizeBytes": 1000, "publicFileLocations": []},
    ]
).encode()
PRIDE_OVERSIZE_ONLY = json.dumps(
    [
        {
            "fileName": "huge.raw",
            "fileSizeBytes": 999_999_999,
            "publicFileLocations": [
                {"name": "FTP Protocol", "value": "ftp://ftp.pride.ebi.ac.uk/x/huge.raw"}
            ],
        },
    ]
).encode()


def test_pride_picks_the_tabular_file_over_the_raw_and_rewrites_ftp_to_https():
    def fake_get(url: str) -> bytes | None:
        if "pride/ws/archive/v3/projects/PXD056652/files" in url:
            return PRIDE_FILES
        return None

    route = resolve_archive_asset(
        "https://www.ebi.ac.uk/pride/archive/projects/PXD056652", fake_get
    )
    assert route.kind == "file"
    assert route.url == (
        "https://ftp.pride.ebi.ac.uk/pride/data/archive/2025/05/PXD056652/search_output.xlsx"
    )
    assert route.known_size_bytes == 11376
    assert "1 additional file" in route.reason


def test_pride_unknown_or_unpublished_project_is_unresolved_not_reference():
    # Unpublished or unknown PRIDE accessions return HTTP 200 with an empty JSON array.
    def fake_get(url: str) -> bytes | None:
        return PRIDE_EMPTY

    route = resolve_archive_asset(
        "https://www.ebi.ac.uk/pride/archive/projects/PXD055495", fake_get
    )
    assert route.kind == "unresolved"
    assert "PXD055495" in route.reason


def test_pride_files_without_public_ftp_location_are_unresolved():
    def fake_get(url: str) -> bytes | None:
        return PRIDE_NO_FTP

    route = resolve_archive_asset(
        "https://www.ebi.ac.uk/pride/archive/projects/PXD000001", fake_get
    )
    assert route.kind == "unresolved"


def test_pride_all_files_over_the_size_limit_are_skipped_not_dropped_silently():
    def fake_get(url: str) -> bytes | None:
        return PRIDE_OVERSIZE_ONLY

    route = resolve_archive_asset(
        "https://www.ebi.ac.uk/pride/archive/projects/PXD000002", fake_get, max_bytes=1000
    )
    assert route.kind == "unresolved"
    assert route.skipped and "huge.raw" in route.skipped[0]


def test_pride_metadata_unreachable_is_unresolved():
    def fake_get(url: str) -> bytes | None:
        return None

    route = resolve_archive_asset(
        "https://www.ebi.ac.uk/pride/archive/projects/PXD999999", fake_get
    )
    assert route.kind == "unresolved"


def test_pride_url_without_accession_is_unresolved():
    def fake_get(url: str) -> bytes | None:
        raise AssertionError("should not issue HTTP request when URL has no PXD accession")

    route = resolve_archive_asset("https://www.ebi.ac.uk/pride/archive/", fake_get)
    assert route.kind == "unresolved"


# --------------------------------------------------------------------------
# GEO sample (GSM): falls back to directory HTML listing when filelist.txt is absent.

GSM_LISTING = (
    b"<html><body><pre>"
    b'<a href="GSM6547516_CR-mPB002-B.counts.txt.gz">GSM6547516_CR-mPB002-B.counts.txt.gz</a> 2022-09-06 12:00   33M\n'
    b"</pre></body></html>"
)


def test_geo_sample_falls_back_to_directory_listing_when_no_filelist():
    def fake_get(url: str) -> bytes | None:
        if "GSM6547nnn/GSM6547516/suppl/filelist.txt" in url:
            return None
        if "GSM6547nnn/GSM6547516/suppl/" in url:
            return GSM_LISTING
        return None

    route = resolve_archive_asset(
        "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM6547516", fake_get
    )
    assert route.kind == "file"
    assert route.url.endswith("GSM6547516_CR-mPB002-B.counts.txt.gz")
    assert route.known_size_bytes == 33 * 1024 * 1024


def test_geo_sample_with_no_suppl_directory_is_unresolved_with_a_clear_reason():
    def fake_get(url: str) -> bytes | None:
        return None

    route = resolve_archive_asset(
        "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM1661510", fake_get
    )
    assert route.kind == "unresolved"
    assert "GSM1661510" in route.reason


# --------------------------------------------------------------------------
# NCBI BioProject: checks Entrez elink for linked GEO series vs SRA raw reads.


def ESEARCH_HIT(uid):
    return json.dumps({"esearchresult": {"idlist": [uid]}}).encode()


ESEARCH_MISS = json.dumps({"esearchresult": {"idlist": []}}).encode()

ELINK_NO_LINKS = json.dumps({"linksets": [{"dbfrom": "bioproject", "ids": ["1"]}]}).encode()


def _elink_with(dbto: str, linkname: str, links: list[str]) -> bytes:
    return json.dumps(
        {
            "linksets": [
                {
                    "dbfrom": "bioproject",
                    "ids": ["1"],
                    "linksetdbs": [{"dbto": dbto, "linkname": linkname, "links": links}],
                }
            ],
        }
    ).encode()


GEO_SERIES_FILELIST = (
    b"#Archive/File\tName\tTime\tSize\tType\n"
    b"File\tGSE78220_counts.csv.gz\t01/24/2016\t1120727\tCSV\n"
)


def test_bioproject_linked_to_a_geo_series_routes_through_geo():
    def fake_get(url: str) -> bytes | None:
        if "esearch.fcgi" in url and "db=bioproject" in url:
            return ESEARCH_HIT("312948")
        if "elink.fcgi" in url and "db=gds" in url:
            return _elink_with("gds", "bioproject_gds", ["200078220"])
        if "esummary.fcgi" in url and "db=gds" in url:
            return json.dumps({"result": {"200078220": {"accession": "GSE78220"}}}).encode()
        if "GSE78220" in url and "filelist.txt" in url:
            return GEO_SERIES_FILELIST
        return None

    route = resolve_archive_asset("https://www.ncbi.nlm.nih.gov/bioproject/PRJNA312948", fake_get)
    assert route.kind == "file"
    assert route.url.endswith("GSE78220_counts.csv.gz")
    assert "PRJNA312948" in route.reason and "GSE78220" in route.reason


def test_bioproject_linked_only_to_sra_is_reference_not_unresolved():
    def fake_get(url: str) -> bytes | None:
        if "esearch.fcgi" in url and "db=bioproject" in url:
            return ESEARCH_HIT("553096")
        if "elink.fcgi" in url and "db=gds" in url:
            return ELINK_NO_LINKS
        if "elink.fcgi" in url and "db=sra" in url:
            return _elink_with("sra", "bioproject_sra", ["8885869", "8885868"])
        return None

    route = resolve_archive_asset("https://www.ncbi.nlm.nih.gov/bioproject/PRJNA553096", fake_get)
    assert route.kind == "reference"
    assert "SRA" in route.reason


def test_bioproject_linked_to_neither_geo_nor_sra_is_reference():
    def fake_get(url: str) -> bytes | None:
        if "esearch.fcgi" in url and "db=bioproject" in url:
            return ESEARCH_HIT("1")
        if "elink.fcgi" in url:
            return ELINK_NO_LINKS
        return None

    route = resolve_archive_asset("https://www.ncbi.nlm.nih.gov/bioproject/PRJNA1", fake_get)
    assert route.kind == "reference"
    assert "not linked" in route.reason


def test_bioproject_unknown_accession_is_unresolved_not_reference():
    def fake_get(url: str) -> bytes | None:
        if "esearch.fcgi" in url:
            return ESEARCH_MISS
        return None

    route = resolve_archive_asset(
        "https://www.ncbi.nlm.nih.gov/bioproject/PRJNA999999999", fake_get
    )
    assert route.kind == "unresolved"


def test_bioproject_esearch_unreachable_is_unresolved():
    def fake_get(url: str) -> bytes | None:
        return None

    route = resolve_archive_asset("https://www.ncbi.nlm.nih.gov/bioproject/PRJNA553096", fake_get)
    assert route.kind == "unresolved"


# --------------------------------------------------------------------------
# Controlled-access dbGaP and SRA raw sequencing accessions short-circuit as references.


@pytest.mark.parametrize(
    "url,expected_kind,needle",
    [
        (
            "https://www.ncbi.nlm.nih.gov/projects/gap/cgi-bin/study.cgi?study_id=phs001041",
            "reference",
            "dbGaP",
        ),
        ("https://www.ncbi.nlm.nih.gov/sra/?term=SRP090294", "reference", "SRA"),
        ("https://www.ncbi.nlm.nih.gov/sra/?term=SRR33821528", "reference", "SRA"),
    ],
)
def test_dbgap_and_sra_still_classify_as_reference(url, expected_kind, needle):
    def fake_get(url: str) -> bytes | None:
        raise AssertionError("dbGaP/SRA should short-circuit before issuing HTTP requests")

    route = resolve_archive_asset(url, fake_get)
    assert route.kind == expected_kind
    assert needle in route.reason
