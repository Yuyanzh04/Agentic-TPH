"""Curator regression tests for external repository labels, source grounding, and conflict gates."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from pipeline.curator_agent.downstream import consumer_views, write_scientific_review
from pipeline.curator_agent.external_repo_channel import ExternalRepositoryChannel
from pipeline.curator_parsing.quality import verify_prefiltered
from pipeline.curator_science import conflicts as cur_conflicts
from pipeline.curator_science.verification import SourceVerification


def test_external_repo_parser_defaults_missing_label_to_none_and_requires_assay_for_fixed_positive(
    tmp_path: Path,
) -> None:
    csv_file = tmp_path / "unlabeled_candidates.csv"
    csv_file.write_text(
        "peptide,mhc,cdr3_alpha,cdr3_beta\nGILGFVFTL,HLA-A*02:01,CAVRDSNYQLIW,CASSIRSSYEQYF\n",
        encoding="utf-8",
    )
    channel = ExternalRepositoryChannel(run_root=tmp_path / "ext_channel")
    inspected = channel.inspect(
        {"local_path": str(csv_file), "parent_doi": "10.1038/s41587-026-0001-x"}
    )
    repo_id = inspected["repo_id"]

    # Without a label column or fixed label, extracted rows default to label=None (unknown), NOT 1
    parsed = channel.parse({"repo_id": repo_id, "mode": "extract"})
    assert parsed["extracted_record_count"] == 1
    assert parsed["sample_records"][0]["fields"]["label"] is None

    # Setting fixed_fields.label=1 without explicit experimental assay_type is rejected
    with pytest.raises(ValueError, match="assay_type"):
        channel.parse(
            {
                "repo_id": repo_id,
                "mode": "extract",
                "fixed_fields": {"label": 1},
            }
        )

    # With explicit experimental assay_type + parent_doi, fixed_fields.label=1 is accepted
    parsed_pos = channel.parse(
        {
            "repo_id": repo_id,
            "mode": "extract",
            "fixed_fields": {"label": 1, "assay_type": "pMHC tetramer sorting"},
        }
    )
    assert parsed_pos["sample_records"][0]["fields"]["label"] == 1


def test_curator_source_content_verification_and_conflict_exclusion_gates(
    tmp_path: Path,
) -> None:
    # 1. Unlinked direct extraction is NOT marked support_is_sufficient (even under direct_v1)
    _norm_u, disp_u, _prof_u, reasons_u, consumers_u, _sup_u = verify_prefiltered(
        {
            "observation_id": "obs-u1",
            "delivery_policy": "direct_v1",
            "prefilter": {
                "contract_version": "curator-prefilter-v2",
                "normalized": {"association_status": "positive", "label": 1},
                "disposition": "strict",
                "profile": "strict_positive",
                "reasons": [],
                "consumers": {"trainer": {"eligible": True, "reasons": []}},
                "verification_needed": True,
            },
        },
        {"status": "direct_extraction_unlinked", "reason": "unlinked"},
    )
    assert disp_u == "auxiliary"
    assert "record_source_support_unconfirmed" in reasons_u
    assert consumers_u["trainer"]["eligible"] is False

    # 2. SourceVerification detects sequence literal mismatch against cited text unit
    src_file = tmp_path / "article.txt"
    src_file.write_text(
        "Tetramer sorting confirmed HLA-A*02:01 peptide GILGFVFTL bound clonotype CASSIRSSYEQYF.",
        encoding="utf-8",
    )
    session = {
        "catalog": {
            "u1": {
                "unit_id": "u1",
                "kind": "text_section",
                "path": str(src_file),
                "text": src_file.read_text(encoding="utf-8"),
            }
        },
        "observed": {},
    }
    sv = SourceVerification(source_linked_mode=True)

    rec_mismatch = {
        "observation_id": "obs-bad-seq",
        "source": {"evidence": [{"unit_id": "u1"}]},
        "prefilter": {
            "normalized": {
                "antigen.epitope": "NLVPMVATV",
                "beta.cdr3": "CASSIRSSYEQYF",
            }
        },
    }
    bad_receipt = sv._source_linked_receipt(rec_mismatch, session, str(tmp_path))
    assert bad_receipt["status"] == "source_content_mismatch"
    assert "antigen.epitope" in bad_receipt["unmatched_fields"]
    assert bad_receipt["model_verification_performed"] is False
    assert bad_receipt["human_verified"] is False

    rec_ok = {
        "observation_id": "obs-good-seq",
        "source": {"evidence": [{"unit_id": "u1"}]},
        "prefilter": {
            "normalized": {
                "antigen.epitope": "GILGFVFTL",
                "beta.cdr3": "CASSIRSSYEQYF",
            }
        },
    }
    ok_receipt = sv._source_linked_receipt(rec_ok, session, str(tmp_path))
    assert ok_receipt["status"] == "source_linked_extraction"
    assert ok_receipt["verification_tier"] == "locator_and_literal_verified"

    # 3. Cross-record outcome disagreement is detected and excluded from Trainer eligible_records.jsonl
    idx_db = tmp_path / "conflicts.sqlite"
    conn = cur_conflicts.create_index(idx_db)
    r_pos = {
        "observation_id": "obs-pos",
        "alpha.cdr3": "CAVRDSNYQLIW",
        "beta.cdr3": "CASSIRSSYEQYF",
        "antigen.epitope": "GILGFVFTL",
        "mhc.allele": "HLA-A*02:01",
        "association_status": "positive",
        "label": 1,
        "consumer_admission": {"trainer": {"eligible": True}},
        "record_support": {"status": "source_linked_extraction"},
    }
    r_neg = {
        "observation_id": "obs-neg",
        "alpha.cdr3": "CAVRDSNYQLIW",
        "beta.cdr3": "CASSIRSSYEQYF",
        "antigen.epitope": "GILGFVFTL",
        "mhc.allele": "HLA-A*02:01",
        "association_status": "negative",
        "label": 0,
        "consumer_admission": {"trainer": {"eligible": False}},
        "record_support": {"status": "source_linked_extraction"},
    }
    cur_conflicts.add_observation(conn, r_pos)
    cur_conflicts.add_observation(conn, r_neg)
    detected = cur_conflicts.detect(conn)
    conn.close()
    assert any(
        c["kind"] == "outcome_disagreement" and set(c["records"]) == {"obs-pos", "obs-neg"}
        for c in detected
    )

    norm_path = tmp_path / "normalized.jsonl"
    norm_path.write_text("".join(json.dumps(r) + "\n" for r in (r_pos, r_neg)), encoding="utf-8")
    conf_path = tmp_path / "conflicts.jsonl"
    conf_path.write_text("".join(json.dumps(c) + "\n" for c in detected), encoding="utf-8")
    support_path = tmp_path / "support.jsonl"
    support_path.write_text(json.dumps(bad_receipt) + "\n", encoding="utf-8")

    views = consumer_views(
        tmp_path / "delivery",
        norm_path,
        task="trainer",
        uncertain_pair_policy="exclude",
        conflicts_path=conf_path,
    )
    assert views["trainer"]["record_count"] == 0

    norm_with_bad = tmp_path / "norm_bad.jsonl"
    norm_with_bad.write_text(
        json.dumps({"observation_id": "obs-bad-seq", "source": {"evidence": [{"unit_id": "u1"}]}})
        + "\n",
        encoding="utf-8",
    )
    rev_path, rev_count = write_scientific_review(
        tmp_path / "delivery",
        norm_with_bad,
        conf_path,
        support_path=support_path,
    )
    assert rev_count >= 2
    rev_kinds = {
        json.loads(line)["kind"] for line in rev_path.read_text(encoding="utf-8").splitlines()
    }
    assert "extraction_source_mismatch" in rev_kinds


def test_open_recommendation_handles_article_fulltext_and_screens_metadata() -> None:
    import importlib
    from types import SimpleNamespace

    try:
        rec = importlib.import_module("pipeline.curator_agent.open_recommendation")
    except ModuleNotFoundError:
        rec = importlib.import_module("pipeline.curator_agent.recommendation")

    fake_agent = SimpleNamespace(
        _acquisition=SimpleNamespace(
            assets=[
                {
                    "asset_id": "body_1",
                    "content_role": "article_fulltext",
                    "original_article": {
                        "article_id": "PMID:1",
                        "title": "TCR recognition of HLA-A*02:01 peptide-MHC complexes",
                        "abstract": "We measured tetramer binding across CD8+ TCRs.",
                    },
                },
                {
                    "asset_id": "body_2",
                    "content_role": "article_fulltext",
                    "original_article": {
                        "article_id": "PMID:2",
                        "title": "Geophysical fluid dynamics of oceanic currents",
                        "abstract": "A numerical study of salinity transport.",
                    },
                },
            ]
        ),
        state={},
        backend=None,
    )
    eligible = rec.eligible_main_body_assets(fake_agent)
    assert len(eligible) == 2
    requested = rec._requested_articles(fake_agent, eligible)
    decisions = rec.screen_recommendation_articles(fake_agent, requested)
    assert decisions["PMID:1"]["decision"] == "included"
    assert decisions["PMID:2"]["decision"] == "excluded"


def test_open_validators_basic_format_checks() -> None:
    import importlib

    try:
        val_mod = importlib.import_module("connectors.literature_acquisition.open_validators")
    except ModuleNotFoundError:
        val_mod = importlib.import_module("connectors.literature_acquisition.validators")

    validate_article_bytes = val_mod.validate_article_bytes
    assert validate_article_bytes(b"%PDF-1.7\nbody").valid
    assert validate_article_bytes(b"<?xml version='1.0'?><article/>").valid
    assert not validate_article_bytes(b"").valid
    assert not validate_article_bytes(b"\x00\x01\x02").valid


def test_article_agent_core_loop_runs_without_recovery_menu_or_browser_state(
    tmp_path: Path,
) -> None:
    from types import SimpleNamespace
    from pipeline.curator_parsing.agent import ArticleAgent
    from pipeline.curator_parsing.contracts import (
        Budget,
        ModelResult,
        ModuleInput,
        Scope,
    )

    art_text = tmp_path / "article.txt"
    art_text.write_text("CD8+ T cells bound GILGFVFTL on HLA-A*02:01.", encoding="utf-8")
    manifest = {
        "article_id": "ART_TEST_1",
        "assets": [
            {
                "asset_id": "a1",
                "article_id": "ART_TEST_1",
                "source_path": str(art_text),
                "source_format": "txt",
            }
        ],
    }
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    catalog_path = tmp_path / "catalog.jsonl"
    catalog_path.write_text(
        json.dumps(
            {
                "unit_id": "ART_TEST_1::text::1",
                "article_id": "ART_TEST_1",
                "asset_id": "a1",
                "unit_type": "native_text",
                "text": "CD8+ T cells bound GILGFVFTL on HLA-A*02:01.",
                "locator": {"section": "Results"},
            }
        )
        + "\n",
        encoding="utf-8",
    )

    class _StubBackend:
        def __init__(self) -> None:
            self.roles = {"planner": SimpleNamespace(image_input=False, tool_mode="native")}
            self.calls: list[dict] = []
            self._step = 0

        def generate(self, request) -> ModelResult:
            self._step += 1
            self.calls.append({"role": request.role, "stage": request.stage})
            if self._step == 1:
                action = {
                    "tool_name": "read_text",
                    "arguments": {"unit_id": "ART_TEST_1::text::1"},
                    "tool_call_id": "tc1",
                }
            else:
                action = {
                    "tool_name": "submit",
                    "arguments": {
                        "completion_status": "complete",
                        "findings": [],
                        "unresolved": [],
                    },
                    "tool_call_id": "tc2",
                }
            return ModelResult(
                content={},
                actions=(action,),
                usage={"prompt_tokens": 10, "completion_tokens": 5},
                evidence={},
            )

    out_dir = tmp_path / "out"
    out_dir.mkdir()
    mod_input = ModuleInput(
        scope=Scope(article_id="ART_TEST_1", asset_ids=("a1",)),
        artifacts={"manifest": str(manifest_path), "units": str(catalog_path)},
        output_dir=str(out_dir),
        budget=Budget(max_requests=10, max_turns=10, wall_seconds=60, max_output_tokens=1024),
    )
    agent = ArticleAgent(
        mod_input,
        _StubBackend(),
        goal="Read supplied text and report completion.",
        allow_execution=False,
    )
    res = agent.run()
    assert res["status"] == "complete"
    assert res["execution_status"] == "complete"
    msgs = agent.wire_messages(system="sys", tools=agent.definitions)
    assert msgs
    assert "current_browser" not in json.dumps(msgs)
    insp = agent.call("inspect_state", {})
    assert isinstance(insp, dict)
    assert "no_progress_recovery_pending" not in agent.state

    def _has_empty_enum(node) -> bool:
        if isinstance(node, dict):
            if "enum" in node and isinstance(node["enum"], list) and len(node["enum"]) == 0:
                return True
            return any(_has_empty_enum(v) for v in node.values())
        if isinstance(node, list):
            return any(_has_empty_enum(v) for v in node)
        return False

    assert not _has_empty_enum(agent.definitions)


def test_acquisition_tools_inventory_and_run_sources_roundtrip(tmp_path: Path) -> None:
    """Verify inventory_article uses keyword-only API, unique run dirs, and feeds run_sources."""
    from types import SimpleNamespace

    from pipeline.curator_parsing.acquisition_tools import AcquisitionTools

    xml_file = tmp_path / "mini_study.xml"
    xml_file.write_text(
        '<?xml version="1.0" encoding="UTF-8"?>'
        "<article><front><article-meta>"
        '<article-id pub-id-type="doi">10.1000/test.inv</article-id>'
        "<title-group><article-title>Mini TCR Study</article-title></title-group>"
        "</article-meta></front><body><sec><title>Results</title>"
        "<p>CD8+ T cells with CDR3b CASSYVGNTGELFF bound SLLMWITQC on HLA-A*02:01.</p>"
        "</sec></body></article>",
        encoding="utf-8",
    )

    run_root = tmp_path / "acq_run"
    run_root.mkdir()
    fake_agent = SimpleNamespace(
        root=run_root,
        request=SimpleNamespace(scope=SimpleNamespace(article_id="acq_run")),
        task_contract=None,
        manifest={},
        catalog={},
        state={},
        _invalidate_task_asset_rows_cache=lambda: None,
    )
    tools = AcquisitionTools(fake_agent, root=run_root)
    article = {
        "article_id": "DOI:10.1000/test.inv",
        "doi": "10.1000/test.inv",
        "title": "Mini TCR Study",
    }
    tools.import_existing_main_body(xml_file, original_article=article)

    inv1 = tools.call("inventory_article", {})
    assert inv1["ok"] is True, inv1
    assert inv1["asset_count"] == 1
    inv1_path = Path(inv1["inventory_file"])
    assert inv1_path.is_file()

    src = tools.call("run_sources", {})
    assert src["ok"] is True, src
    assert src["unit_count"] > 0

    # Calling inventory_article a second time must allocate a fresh directory (no FileExistsError).
    inv2 = tools.call("inventory_article", {})
    assert inv2["ok"] is True, inv2
    assert Path(inv2["inventory_file"]).is_file()
    assert Path(inv2["inventory_file"]) != inv1_path

    defs = tools._definitions() if hasattr(tools, "_definitions") else tools.definitions()
    assert defs
    for d in defs:
        props = d["function"]["parameters"]["properties"]
        assert "type" not in props or isinstance(props["type"], dict), d
        for pk, pv in props.items():
            assert isinstance(pv, (dict, bool)), f"{d['function']['name']}.{pk}={pv!r}"
