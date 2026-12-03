from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from pipeline.curator_agent.agent import CuratorAgent
from pipeline.curator_parsing.bibliographic_search import (
    merge_canonical_studies,
    resolve_requested_sources,
)
from pipeline.curator_parsing.contracts import Budget


def _dummy_backend():
    return SimpleNamespace(
        roles={"planner": SimpleNamespace(image_input=False, tool_mode="native")},
        generate=lambda req: pytest.fail("unexpected model call"),
    )


def test_canonical_study_merging_prioritizes_version_of_record_and_fallback_matching():
    preprint = {
        "article_id": "DOI:10.1101/2025.04.01.123456",
        "stable_id": "DOI:10.1101/2025.04.01.123456",
        "doi": "10.1101/2025.04.01.123456",
        "title": "TCR recognition of neoantigens across MHC class I and II",
        "journal": "bioRxiv",
        "published": "2025-04-02",
        "publication_type": "posted-content",
        "source": "crossref",
        "related_dois": ["10.1038/s41587-026-09999-1"],
        "fulltext_links": ["https://www.biorxiv.org/content/10.1101/2025.04.01.123456v1.full.pdf"],
    }
    vor = {
        "article_id": "PMID:39999999",
        "stable_id": "PMID:39999999",
        "pmid": "39999999",
        "pmcid": "PMC11999999",
        "doi": "10.1038/s41587-026-09999-1",
        "title": "TCR recognition of neoantigens across MHC class I and II",
        "journal": "Nature Biotechnology",
        "published": "2026-01-15",
        "abstract": "Full published study abstract.",
        "source": "europe_pmc",
        "fulltext_links": [
            "https://www.ebi.ac.uk/europepmc/webservices/rest/PMC11999999/fullTextXML"
        ],
    }
    corrigendum = {
        "article_id": "DOI:10.1038/s41587-026-09999-9",
        "stable_id": "DOI:10.1038/s41587-026-09999-9",
        "doi": "10.1038/s41587-026-09999-9",
        "title": "Author Correction: TCR recognition of neoantigens across MHC class I and II",
        "journal": "Nature Biotechnology",
        "published": "2026-03-01",
        "source": "openalex",
        "related_dois": ["10.1038/s41587-026-09999-1"],
    }
    # Two identifier-free records sharing exact title, authors, and year
    no_id_a = {
        "article_id": "S2:abc",
        "stable_id": "S2:abc",
        "title": "Murine I-Ab restricted CD4 T cell responses",
        "authors": ["Alice Smith", "Bob Zhang"],
        "published": "2025-05-01",
        "source": "semantic_scholar",
    }
    no_id_b = {
        "article_id": "OPENALEX:W123",
        "stable_id": "OPENALEX:W123",
        "title": "Murine I-Ab restricted CD4 T-cell responses!",
        "authors": ["A. Smith", "B. Zhang"],
        "published": "2025",
        "abstract": "Recovered abstract.",
        "source": "openalex",
    }

    merged = merge_canonical_studies([preprint, vor, corrigendum, no_id_a, no_id_b])
    assert len(merged) == 2

    first = merged[0]
    assert first["doi"] == "10.1038/s41587-026-09999-1"
    assert first["pmid"] == "39999999"
    assert first["journal"] == "Nature Biotechnology"
    assert not first["title"].startswith("Author Correction")
    assert set(first["merged_sources"]) == {"europe_pmc", "crossref", "openalex"}
    assert len(first["fulltext_links"]) == 2

    second = merged[1]
    assert second["abstract"] == "Recovered abstract."
    assert set(second["merged_sources"]) == {"semantic_scholar", "openalex"}


def test_multi_source_bibliographic_adapters_and_acquisition_tool(tmp_path):
    assert resolve_requested_sources(["all"]) == [
        "europe_pmc",
        "openalex",
        "crossref",
        "semantic_scholar",
    ]

    def fake_request(url: str, _timeout: float, _accept: str, _max_bytes: int):
        if "api.openalex.org" in url:
            body = {
                "meta": {"count": 1},
                "results": [
                    {
                        "id": "https://openalex.org/W42",
                        "doi": "https://doi.org/10.1038/s41587-026-00001-1",
                        "ids": {"pmid": "https://pubmed.ncbi.nlm.nih.gov/38000001"},
                        "title": "Pan-species TCR repertoire atlas",
                        "publication_date": "2026-02-10",
                        "type": "article",
                        "primary_location": {"source": {"display_name": "Nature Biotechnology"}},
                        "open_access": {"is_oa": True, "oa_url": "https://example.org/oa.pdf"},
                        "abstract_inverted_index": {"TCR": [0], "binding": [1], "atlas": [2]},
                        "authorships": [{"author": {"display_name": "Jane Doe"}}],
                    }
                ],
            }
            return json.dumps(body).encode("utf-8"), url
        if "api.crossref.org" in url:
            body = {
                "message": {
                    "total-results": 1,
                    "items": [
                        {
                            "DOI": "10.1101/2025.11.11.999999",
                            "title": ["Pan-species TCR repertoire atlas"],
                            "type": "posted-content",
                            "published": {"date-parts": [[2025, 11, 12]]},
                            "author": [{"given": "Jane", "family": "Doe"}],
                            "relation": {
                                "is-preprint-of": [
                                    {"id-type": "doi", "id": "10.1038/s41587-026-00001-1"}
                                ]
                            },
                        }
                    ],
                }
            }
            return json.dumps(body).encode("utf-8"), url
        if "api.semanticscholar.org" in url:
            body = {
                "total": 1,
                "data": [
                    {
                        "paperId": "s2p1",
                        "externalIds": {"DOI": "10.1038/s41587-026-00001-1", "PubMed": "38000001"},
                        "title": "Pan-species TCR repertoire atlas",
                        "venue": "Nature Biotechnology",
                        "year": 2026,
                        "authors": [{"name": "Jane Doe"}],
                        "publicationTypes": ["JournalArticle"],
                    }
                ],
            }
            return json.dumps(body).encode("utf-8"), url
        raise AssertionError(f"unexpected URL {url}")

    agent = CuratorAgent(
        root=tmp_path / "run",
        backend=_dummy_backend(),
        task="trainer",
        goal="Search across indices",
        budget=Budget(max_requests=4, max_turns=4),
        allow_execution=False,
    )
    agent.acquisition._search_europe_pmc = lambda *, query, retstart, limit: (
        1,
        [
            {
                "article_id": "PMID:38000001",
                "stable_id": "PMID:38000001",
                "pmid": "38000001",
                "doi": "10.1038/s41587-026-00001-1",
                "title": "Pan-species TCR repertoire atlas",
                "journal": "Nature Biotechnology",
                "published": "2026-02-10",
                "source": "europe_pmc",
                "fulltext_links": ["https://doi.org/10.1038/s41587-026-00001-1"],
            }
        ],
    )
    agent.acquisition._request_bytes = lambda url, *, timeout, accept="*/*", max_bytes=8388608: (
        fake_request(url, timeout, accept, max_bytes)
    )

    res = agent.acquisition.call(
        "search_literature",
        {"query": "TCR pMHC", "sources": ["all"], "year_from": 2025, "limit": 5},
    )
    assert res["ok"]
    assert res["raw_candidate_count"] == 4
    assert res["canonical_study_count"] == 1
    study = res["articles"][0]
    assert study["doi"] == "10.1038/s41587-026-00001-1"
    assert study["abstract"] == "TCR binding atlas"
    assert set(study["merged_sources"]) == {
        "europe_pmc",
        "openalex",
        "crossref",
        "semantic_scholar",
    }


def test_public_database_channel_supports_all_four_mhc_domains(tmp_path):
    snap = tmp_path / "snapshots"
    snap.mkdir()

    # 1) VDJdb TSV covering human HLA-I and murine MHC-I
    (snap / "vdjdb_full.txt").write_text(
        "cdr3.alpha\tv.alpha\tj.alpha\tcdr3.beta\tv.beta\tj.beta\tspecies\tmhc.a\tmhc.b\tmhc.class\tantigen.epitope\tantigen.gene\tantigen.species\treference.id\tmethod.identification\tvdjdb.score\n"
        "CAVDNNNDMRF\tTRAV12-2*01\tTRAJ43*01\tCASSIRSSYEQYF\tTRBV19*01\tTRBJ2-7*01\tHomoSapiens\tHLA-A*02:01\tB2M\tMHCI\tGILGFVFTL\tM\tInfluenzaA\tPMID:28636592\ttetramer-sort\t3\n"
        "CAASANSGTYQRF\tTRAV14-1*01\tTRAJ13*01\tCASSRANYEQYF\tTRBV13-1*01\tTRBJ2-7*01\tMusMusculus\tH-2Kb\tB2M\tMHCI\tSIINFEKL\tOVA\tGallusGallus\tPMID:11111111\ttetramer-sort\t2\n",
        encoding="utf-8",
    )
    # 2) McPAS-TCR CSV covering human HLA-II
    (snap / "McPAS-TCR.csv").write_text(
        "CDR3.alpha.aa,CDR3.beta.aa,Species,MHC,Epitope.peptide,Antigen.protein,Pathology,PubMed.ID,TRAV,TRAJ,TRBV,TRBJ,Antigen.identification.method\n"
        "CAGAGSQGNLIF,CASSLRGQGNYGYTF,Human,HLA-DRB1*01:01,PKYVKQNTLKLAT,HA,Influenza,22222222,TRAV27,TRAJ42,TRBV7-2,TRBJ1-2,Tetramer\n",
        encoding="utf-8",
    )
    # 3) IEDB JSON covering murine MHC-II (I-Ab) and macaque Mamu-A1*001:01
    (snap / "iedb_receptors.json").write_text(
        json.dumps(
            [
                {
                    "receptor_group_id": "9001",
                    "linear_sequence": "ISQAVHAAHAEINEAGR",
                    "chain_1_cdr3_curated": "CAASRDSGQKLVF",
                    "chain_2_cdr3_curated": "CASGDFWGDTLYF",
                    "mhc_allele_names": ["H2-IAb"],
                    "mhc_classes": "II",
                    "host_organism_names": ["Mus musculus"],
                    "pubmed_ids": ["33333333"],
                },
                {
                    "receptor_group_id": "9002",
                    "linear_sequence": "CTPYDINQM",
                    "chain_1_cdr3_curated": "CAVSDGQKLLF",
                    "chain_2_cdr3_curated": "CASSQDRGSPLHF",
                    "mhc_allele_names": ["Mamu-A1*001:01"],
                    "mhc_classes": "I",
                    "host_organism_names": ["Macaca mulatta"],
                    "pubmed_ids": ["34444444"],
                },
            ]
        ),
        encoding="utf-8",
    )

    agent = CuratorAgent(
        root=tmp_path / "run",
        backend=_dummy_backend(),
        task="trainer",
        goal="Sync public databases",
        budget=Budget(max_requests=4, max_turns=4),
        allow_execution=False,
    )
    result = agent.acquisition.call(
        "query_public_databases",
        {"databases": ["all"], "local_snapshot_dir": str(snap), "limit_per_db": 50},
    )
    assert result["ok"]
    assert result["total_records"] == 5
    assert result["registered_to_session_count"] == 5
    assert len(agent.state["records"]) == 5

    domains = {
        row["mhc_domain"]
        for line in Path(result["records_path"]).read_text(encoding="utf-8").splitlines()
        if line.strip() and (row := json.loads(line))
    }
    assert domains == {"human_hla_i", "human_hla_ii", "nonhuman_mhc_i", "nonhuman_mhc_ii"}


def test_decoupled_external_repository_channel_preserves_paper_catalog_isolation(tmp_path):
    repo_dir = tmp_path / "zenodo_mock"
    repo_dir.mkdir()
    (repo_dir / "README.md").write_text(
        "# Neoantigen 10x VDJ screen\nAll clones tested against HLA-A*02:01 / NLVPMVATV.\n",
        encoding="utf-8",
    )
    # Multi-file repository: 1) paired table + 2) single-cell TRA/TRB contig table
    (repo_dir / "paired_screen.tsv").write_text(
        "clone_id\tcdr3_a_aa\tcdr3_b_aa\tpeptide\tmhc\tassay\tbinder\n"
        "CL1\tCAVSGGGADGLTF\tCASSQVSDTEAFF\tELAGIGILTV\tHLA-A*02:01\ttetramer\tpositive\n"
        "CL2\tCAGLFGNEKLTF\tCASSELGTSGRPDTQYF\tISTNIRQAGVQYSRA\tHLA-DRB1*04:01\tELISpot\tnegative\n",
        encoding="utf-8",
    )
    (repo_dir / "filtered_contig_annotations.csv").write_text(
        "barcode,chain,cdr3,v_gene,j_gene,productive\n"
        "AAACCTGAG-1,TRA,CAVDNNNDMRF,TRAV12-2,TRAJ43,True\n"
        "AAACCTGAG-1,TRB,CASSIRSSYEQYF,TRBV19,TRBJ2-7,True\n"
        "TTTGACTCA-1,TRB,CASSQETQYF,TRBV4-1,TRBJ2-5,False\n",
        encoding="utf-8",
    )

    agent = CuratorAgent(
        root=tmp_path / "run",
        backend=_dummy_backend(),
        task="trainer",
        goal="Discover and parse external repositories",
        budget=Budget(max_requests=6, max_turns=6),
        allow_execution=False,
    )

    # Step 1: Discover external repositories from Data Availability prose (filtering out PyPI/ORCID noise)
    disc = agent.acquisition.call(
        "discover_external_repositories",
        {
            "text": (
                "Data Availability: Sequencing tables are deposited at https://doi.org/10.5281/zenodo.10987654, "
                "code at https://github.com/example-lab/tcr-screen, raw counts in GSE246810. "
                "Analysis used scanpy (https://pypi.org/project/scanpy/) by author https://orcid.org/0000-0001-2345-6789."
            ),
            "parent_doi": "10.1038/s41587-026-01234-5",
        },
    )
    assert disc["ok"]
    kinds = {r["repository_kind"] for r in disc["repositories"]}
    assert kinds == {"zenodo", "github", "geo"}

    # Step 2: Inspect multi-file repository in isolated workspace
    inspected = agent.acquisition.call(
        "inspect_external_repository",
        {
            "repo_id": "zenodo-local-test",
            "local_path": str(repo_dir),
            "parent_doi": "10.1038/s41587-026-01234-5",
        },
    )
    assert inspected["ok"]
    assert inspected["tabular_candidate_count"] == 2
    assert "NLVPMVATV" in inspected["readme_excerpt"]
    # Paper + SI catalog must remain untouched!
    assert agent.catalog == {}

    # Step 3a: Profile tables first
    prof = agent.acquisition.call(
        "parse_external_repository",
        {"repo_id": "zenodo-local-test", "mode": "profile"},
    )
    assert prof["ok"]
    assert prof["table_count"] == 2

    # Step 3b: Extract paired table + productive 10x contigs with study-level fixed pMHC
    ext1 = agent.acquisition.call(
        "parse_external_repository",
        {
            "repo_id": "zenodo-local-test",
            "mode": "extract",
            "files": ["paired_screen.tsv"],
        },
    )
    assert ext1["ok"]
    assert ext1["extracted_record_count"] == 2

    ext2 = agent.acquisition.call(
        "parse_external_repository",
        {
            "repo_id": "zenodo-local-test",
            "mode": "extract",
            "files": ["filtered_contig_annotations.csv"],
            "fixed_fields": {"peptide": "NLVPMVATV", "mhc": "HLA-A*02:01"},
            "row_filter": {"productive": "True"},
        },
    )
    assert ext2["ok"]
    assert ext2["extracted_record_count"] == 1
    sample = ext2["sample_records"][0]
    assert sample["fields"]["cdr3_alpha"] == "CAVDNNNDMRF"
    assert sample["fields"]["cdr3_beta"] == "CASSIRSSYEQYF"
    assert sample["source_locator"]["parent_doi"] == "10.1038/s41587-026-01234-5"
    assert sample["source_locator"]["physical_rows"] == [2, 3]
    assert agent.catalog == {}
    assert len(agent.state["records"]) == 3


def test_curator_agent_executes_multi_source_tools_in_native_loop(tmp_path):
    from pipeline.curator_parsing.contracts import ModelResult

    snap = tmp_path / "db_snap"
    snap.mkdir()
    (snap / "McPAS-TCR.csv").write_text(
        "CDR3.alpha.aa,CDR3.beta.aa,Species,MHC,Epitope.peptide\n"
        "CAGAGSQGNLIF,CASSLRGQGNYGYTF,Human,HLA-DRB1*01:01,PKYVKQNTLKLAT\n",
        encoding="utf-8",
    )
    ext_repo = tmp_path / "ext_repo"
    ext_repo.mkdir()
    (ext_repo / "screen.csv").write_text(
        "cdr3_alpha,cdr3_beta,peptide,mhc\nCAVDNNNDMRF,CASSIRSSYEQYF,GILGFVFTL,HLA-A*02:01\n",
        encoding="utf-8",
    )

    class MultiSourcePlannerBackend:
        roles = {"planner": SimpleNamespace(image_input=False, tool_mode="native")}

        def __init__(self):
            self.turn = 0
            self.exposed_tool_sets = []
            self.agent = None

        def generate(self, request):
            self.turn += 1
            tool_names = {t["function"]["name"] for t in request.tools}
            self.exposed_tool_sets.append(tool_names)
            assert {
                "search_literature",
                "query_public_databases",
                "discover_external_repositories",
                "inspect_external_repository",
                "parse_external_repository",
            } <= tool_names

            if self.turn == 1:
                actions = [
                    {
                        "tool_name": "query_public_databases",
                        "arguments": {"databases": ["McPAS-TCR"], "local_snapshot_dir": str(snap)},
                        "tool_call_id": "tc-1",
                    },
                    {
                        "tool_name": "inspect_external_repository",
                        "arguments": {
                            "repo_id": "ext-1",
                            "local_path": str(ext_repo),
                            "parent_doi": "10.1038/s41587-026-00001-1",
                        },
                        "tool_call_id": "tc-2",
                    },
                ]
            elif self.turn == 2:
                actions = [
                    {
                        "tool_name": "parse_external_repository",
                        "arguments": {"repo_id": "ext-1", "mode": "extract"},
                        "tool_call_id": "tc-3",
                    }
                ]
            else:
                rids = list(self.agent.state["records"].keys())
                eids = list(self.agent.state["observed"].keys())
                actions = [
                    {
                        "tool_name": "submit",
                        "arguments": {
                            "completion_status": "complete",
                            "findings": [{"record_ids": rids, "evidence_ids": eids}],
                            "unresolved": [],
                        },
                        "tool_call_id": "tc-4",
                    }
                ]
            return ModelResult(
                "", actions=actions, usage={}, response_ref=f"r-{self.turn}", evidence={}
            )

    backend = MultiSourcePlannerBackend()
    agent = CuratorAgent(
        root=tmp_path / "agent_run",
        backend=backend,
        task="trainer",
        goal="Collect records from McPAS-TCR and the linked external repository.",
        budget=Budget(max_requests=6, max_turns=6, wall_seconds=30),
        allow_execution=False,
    )
    backend.agent = agent
    res = agent.run()
    assert len(agent.state["records"]) == 2
    assert res["status"] in {"complete", "partial"}


def test_local_article_and_spreadsheet_input_files(tmp_path: Path, monkeypatch):
    import json
    from pipeline.curator_agent.agent import resolve_curator_main_role, resolve_curator_visual_role
    from pipeline.curator_agent.cli import _rows_from_input_files, build_parser
    from pipeline.curator_parsing.facts.semantic import _decision, _explicit_evidence
    from pipeline.workspace import SharedRepository

    pdf_file = tmp_path / "study_article.pdf"
    csv_file = tmp_path / "Supp_Table_S2.csv"
    pdf_file.write_bytes(b"%PDF-1.4\n%EOF\n")
    csv_file.write_text("peptide,mhc,cdr3b\nSIINFEKL,H-2-Kb,CASSRANYEQYF\n", encoding="utf-8")

    parser = build_parser()
    parsed = parser.parse_args(
        [
            "--input-files",
            str(pdf_file),
            str(csv_file),
            "--doi",
            "10.1038/s41590-025-88888-2",
            "--authors",
            "Evelyn Carter; Marcus Lin",
            "--out",
            str(tmp_path / "run_out"),
        ]
    )
    assert parsed.task == "trainer"
    rows = _rows_from_input_files(
        list(parsed.input_files),
        doi=parsed.doi,
        title="Antigen-Specific TCR Characterization Study",
        authors=parsed.authors,
    )
    assert len(rows) == 1
    assert rows[0]["article"]["doi"] == "10.1038/s41590-025-88888-2"
    assert rows[0]["article"]["authors"] == [{"name": "Evelyn Carter"}, {"name": "Marcus Lin"}]
    assert Path(rows[0]["source_path"]) == pdf_file.resolve()
    assert len(rows[0]["source_files"]) == 1

    monkeypatch.chdir(tmp_path)
    for k in ("CURATOR_VISUAL_API_KEY", "CURATOR_VISUAL_API_BASE", "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    env_single = tmp_path / "single.env"
    env_single.write_text(
        "CURATOR_MAIN_API_BASE=https://api.example.com/v1\n"
        "CURATOR_MAIN_API_KEY=dummy\n"
        "CURATOR_MAIN_MODEL=gpt-test\nCURATOR_VISUAL_API_KEY=\nCURATOR_VISUAL_API_BASE=\nANTHROPIC_API_KEY=\n",
        encoding="utf-8",
    )
    dummy_main = resolve_curator_main_role(env_file=env_single)
    assert resolve_curator_visual_role(env_file=env_single, main_role=dummy_main) is dummy_main

    units_by_id = {
        "art::row::2": {
            "unit_id": "art::row::2",
            "unit_type": "native_table_row",
            "locator": {"sheet": "Supp_Table_S2.csv", "row": 2},
        },
        "art::other_sheet::2": {
            "unit_id": "art::other_sheet::2",
            "unit_type": "native_table_row",
            "locator": {"sheet": "Negative_Sheet", "row": 2},
        },
    }
    row = {
        "record_id": "obs-1",
        "article_id": "art",
        "fields": {
            "peptide": "SIINFEKL",
            "mhc_allele": "H-2-Kb",
            "cdr3_beta": "CASSRANYEQYF",
        },
        "source": {"evidence_ids": ["art::row::2"]},
        "field_provenance": {
            "cdr3_beta": {
                "mechanism": "literal",
                "source_unit_ids": ["art::row::2"],
                "locator": {"sheet": "Supp_Table_S2.csv", "row": 2, "column": 3},
            }
        },
        "semantic_evidence": [
            {
                "evidence_nature": "experimental",
                "association_status": "positive",
                "label": 1,
                "evidence_kind": "table_positive",
                "label_attribution": "table_row",
                "reason": "Supplementary Table S2 reports positive tetramer binders.",
            }
        ],
    }
    ev = _explicit_evidence(row, [], [], list(units_by_id.values()), units_by_id=units_by_id)
    dec = _decision(row, "obs-1", ev)
    assert dec["label"] == 1
    assert dec["label_attribution"] == "table_row"

    bad_row = {
        **row,
        "semantic_evidence": [
            {
                "evidence_nature": "experimental",
                "association_status": "positive",
                "label": 1,
                "evidence_kind": "table_positive",
                "label_attribution": "table_row",
                "source_unit_ids": ["art::other_sheet::2"],
                "reason": "Wrong sheet citation.",
            }
        ],
    }
    bad_ev = _explicit_evidence(
        bad_row, [], [], list(units_by_id.values()), units_by_id=units_by_id
    )
    bad_dec = _decision(bad_row, "obs-2", bad_ev)
    assert bad_dec["label_attribution"] == "group_only"

    cur_dir = tmp_path / "curator_run"
    (cur_dir / "delivery" / "trainer").mkdir(parents=True)
    (cur_dir / "normalization").mkdir(parents=True)
    (cur_dir / "source_catalog.json").write_text(
        json.dumps(
            {
                "acquisition_articles": [
                    {
                        "article_id": "doi:10.1038/s41590-025-88888-2",
                        "doi": "10.1038/s41590-025-88888-2",
                        "title": "Antigen-Specific TCR Characterization Study",
                        "authors": ["Evelyn Carter", "Marcus Lin"],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    rec_json = json.dumps(
        {
            "observation_id": "obs-1",
            "record_kind": "experimental_observation",
            "antigen.epitope": "SIINFEKL",
            "mhc.allele": "H-2-Kb",
            "mhc.species": "mouse",
            "mhc.class": "I",
            "alpha.cdr3": "CAASDNYQLIW",
            "beta.cdr3": "CASSRANYEQYF",
            "label": 1,
            "source": {"article_ids": ["doi:10.1038/s41590-025-88888-2"]},
        }
    )
    (cur_dir / "delivery" / "trainer" / "eligible_records.jsonl").write_text(
        rec_json + "\n", encoding="utf-8"
    )
    (cur_dir / "normalization" / "normalized_records.jsonl").write_text(
        rec_json + "\n", encoding="utf-8"
    )
    repo = SharedRepository(tmp_path / "shared_repo")
    res = repo.ingest_curator_delivery(curator_run_root=cur_dir)
    assert res is not None
    assert (
        len(json.loads((tmp_path / "shared_repo" / "store" / "candidate_targets.json").read_text()))
        == 1
    )
    assert (
        len(json.loads((tmp_path / "shared_repo" / "store" / "author_histories.json").read_text()))
        == 2
    )

    # Whole-sheet read_table receipt with unique CDR3 attaches physical row + table_rows scope
    from pipeline.curator_parsing.facts.table_row_provenance import (
        attach_unique_table_row_provenance,
    )

    sheet_obs = {
        "art::table::1": {
            "unit_id": "art::table::1",
            "unit_type": "native_table",
            "asset_id": "supp_s2",
            "locator": {"sheet": "Supp_Table_S2.csv"},
            "rows": [
                ["clone_id", "peptide", "mhc_allele", "cdr3_beta"],
                ["TCR-OVA1", "SIINFEKL", "H-2-Kb", "CASSRANYEQYF"],
            ],
        }
    }
    whole_table_rec = {
        "record_id": "obs-sheet-1",
        "article_id": "art",
        "fields": {
            "peptide": "SIINFEKL",
            "mhc_allele": "H-2-Kb",
            "cdr3_beta": "CASSRANYEQYF",
        },
        "source": {"evidence_ids": ["art::table::1"]},
        "field_provenance": {
            "cdr3_beta": {
                "mechanism": "literal",
                "source_unit_ids": ["art::table::1"],
                "locator": {"sheet": "Supp_Table_S2.csv"},
            }
        },
        "semantic_evidence": [
            {
                "evidence_nature": "experimental",
                "association_status": "positive",
                "label": 1,
                "evidence_kind": "table_positive",
                "source_unit_ids": ["art::table::1"],
                "reason": "Table S2 reports positive binders.",
            }
        ],
    }
    attach_unique_table_row_provenance(whole_table_rec, sheet_obs)
    ev_wt = _explicit_evidence(
        whole_table_rec, [], [], list(sheet_obs.values()), units_by_id=sheet_obs
    )
    dec_wt = _decision(whole_table_rec, "obs-sheet-1", ev_wt)
    assert dec_wt["label_attribution"] == "table_row"

    # Offloaded table_payload on disk hydrates and resolves unique physical row
    from pipeline.curator_parsing.sources.table_payload import TablePayloadStore

    art_root = tmp_path / "art_payload_test"
    tp_store = TablePayloadStore(art_root / "source_work" / "table_payloads")
    rel_ref = tp_store.save(
        "art::table::offloaded",
        [
            ["clone_id", "peptide", "mhc_allele", "cdr3_beta"],
            ["TCR-FLU1", "GILGFVFTL", "HLA-A*02:01", "CASSIRSSYEQYF"],
        ],
    )
    payload_obs = {
        "art::table::offloaded": {
            "unit_id": "art::table::offloaded",
            "unit_type": "native_table",
            "asset_id": "supp_s2",
            "locator": {"sheet": "__default__"},
            "table_payload": {"version": 1, "path": rel_ref},
        }
    }
    off_rec = {
        "record_id": "obs-off-1",
        "article_id": "art",
        "fields": {
            "peptide": "GILGFVFTL",
            "mhc_allele": "HLA-A*02:01",
            "cdr3_beta": "CASSIRSSYEQYF",
        },
        "source": {"evidence_ids": ["art::table::offloaded"]},
        "field_provenance": {
            "cdr3_beta": {
                "mechanism": "literal",
                "source_unit_ids": ["art::table::offloaded"],
                "locator": {"sheet": "__default__"},
            }
        },
        "semantic_evidence": [
            {
                "evidence_nature": "experimental",
                "association_status": "positive",
                "label": 1,
                "evidence_kind": "table_positive",
                "source_unit_ids": ["art::table::offloaded"],
                "reason": "Supplementary Table S2 reports positive tetramer binders.",
            }
        ],
    }
    attach_unique_table_row_provenance(off_rec, payload_obs, article_root=art_root)
    ev_off = _explicit_evidence(
        off_rec, [], [], list(payload_obs.values()), units_by_id=payload_obs
    )
    dec_off = _decision(off_rec, "obs-off-1", ev_off)
    assert dec_off["label_attribution"] == "table_row"


def test_open_access_document_provider_refuses_subscription_publishers_and_supports_custom_plugin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from connectors.literature_acquisition.provider import (
        COPYRIGHT_PROVIDER_NOTICE,
        DocumentFetchRequest,
        OpenAccessDocumentProvider,
        is_open_access_url,
        load_document_provider,
    )

    try:
        from pipeline.curator_parsing.open_acquisition_tools import (
            AcquisitionTools as OpenAcquisitionTools,
        )
    except ImportError:
        from pipeline.curator_parsing.acquisition_tools import (
            AcquisitionTools as OpenAcquisitionTools,
        )

    assert is_open_access_url(
        "https://www.ebi.ac.uk/europepmc/webservices/rest/PMC12345/fullTextXML"
    )
    assert is_open_access_url("https://zenodo.org/api/records/10987654")
    assert not is_open_access_url("https://www.nature.com/articles/s41587-026-00001-1.pdf")
    assert not is_open_access_url(
        "https://www.sciencedirect.com/science/article/pii/S0092867425000011"
    )
    assert not is_open_access_url(
        "https://onlinelibrary.wiley.com/doi/pdfdirect/10.1002/eji.202500001"
    )

    oa_provider = OpenAccessDocumentProvider()
    refused = oa_provider.fetch_document(
        DocumentFetchRequest(
            url="https://www.nature.com/articles/s41587-026-00001-1.pdf",
            destination_dir=tmp_path / "dl",
            article_id="DOI:10.1038/s41587-026-00001-1",
            doi="10.1038/s41587-026-00001-1",
        )
    )
    assert not refused.ok
    assert refused.status == "PROVIDER_NOT_CONFIGURED"
    assert COPYRIGHT_PROVIDER_NOTICE in refused.reason

    plugin_mod = tmp_path / "custom_tdm_plugin.py"
    plugin_mod.write_text(
        "from connectors.literature_acquisition.provider import DocumentFetchRequest, DocumentFetchResult\n"
        "class LicensedPlugin:\n"
        "    def fetch_document(self, request: DocumentFetchRequest) -> DocumentFetchResult:\n"
        "        request.destination_dir.mkdir(parents=True, exist_ok=True)\n"
        "        p = request.destination_dir / 'article.html'\n"
        "        p.write_text('<html><body><h1>Study</h1><p>Methods and Results section text.</p></body></html>', encoding='utf-8')\n"
        "        return DocumentFetchResult(ok=True, status='DOWNLOADED', source_url=request.url, path=p, content_type='text/html', byte_length=p.stat().st_size, route='licensed_plugin')\n",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    loaded = load_document_provider("custom_tdm_plugin:LicensedPlugin")
    dummy_agent = SimpleNamespace(
        root=tmp_path / "open_acq_run",
        task_contract=None,
        request=SimpleNamespace(scope=SimpleNamespace(article_id="DOI:10.1038/s41587-026-00001-1")),
        manifest={},
        catalog={},
        state={},
    )
    tools = OpenAcquisitionTools(
        dummy_agent, root=tmp_path / "open_acq_run", document_provider=loaded
    )
    res = tools.call(
        "download_asset",
        {
            "url": "https://api.example-publisher.org/tdm/10.1038/s41587-026-00001-1",
            "original_article": {"doi": "10.1038/s41587-026-00001-1", "title": "Study"},
        },
    )
    assert res["ok"]
    assert res["route"] == "licensed_plugin"
    assert len(tools.assets) == 1


def test_curator_cli_preflight_ready_without_browser(tmp_path: Path, capsys) -> None:
    from pipeline.curator_agent import cli as curator_cli

    env_file = tmp_path / ".env"
    env_file.write_text(
        "CURATOR_MAIN_API_BASE=https://api.deepseek.com/v1\n"
        "CURATOR_MAIN_API_KEY=test-key\n"
        "CURATOR_MAIN_MODEL=deepseek-chat\n",
        encoding="utf-8",
    )
    archive_dir = tmp_path / "local_archive"
    run_out = tmp_path / "preflight_run"
    exit_code = curator_cli.main(
        [
            "--preflight",
            "--goal",
            "Verify open-access HTTP readiness.",
            "--out",
            str(run_out),
            "--archive-root",
            str(archive_dir),
            "--runtime-archive-root",
            str(tmp_path / "runtime_archive"),
            "--env-file",
            str(env_file),
        ]
    )
    assert exit_code == 0
    report = json.loads(capsys.readouterr().out)
    assert report["status"] == "ready"
    assert report["ready_for_http"] is True
    assert report["archive"] == "available"
