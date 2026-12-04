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
