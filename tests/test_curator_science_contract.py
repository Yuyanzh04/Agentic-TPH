from pipeline.curator_science.gate import route
from pipeline.curator_science.normalization import (
    is_amino_acid_sequence,
    normalize_cdr3,
    normalize_mhc,
)
from pipeline.curator_science.run import _locatable, normalize_record


def base(**updates):
    value = {
        "association_status": "positive",
        "label": 1,
        "record_kind": "experimental_observation",
        "evidence_kind": "source_row_positive",
        "source_database": "IEDB",
        "alpha.cdr3": "CAVA",
        "beta.cdr3": "CASSF",
        "antigen.epitope": "GILGFVFTL",
        "mhc.allele": "HLA-A*02:01",
        "mhc.class": "I",
        "mhc.species": "human",
        "mhc_resolution": "allele",
        "verification_confidence": 1.0,
        "verification_failed": False,
        "tcr_origin": "natural",
        "evidence_nature": "experimental",
        "positive_evidence_located": True,
        "contract_failures": [],
        "label_attribution": "per_record",
        "alpha.v": "TRAV1-2",
        "alpha.j": "TRAJ33",
        "beta.v": "TRBV6-5",
        "beta.j": "TRBJ2-7",
    }
    value.update(updates)
    return value


def strict_collection_record(source=None):
    locator = {"source_path": "/readonly/table.csv", "row": 7}
    provenance = {
        "mechanism": "literal",
        "cell": {"row": 7, "column": "value"},
        "source_locators": [locator],
        "source_unit_ids": ["table:row:7"],
    }
    return {
        "observation_id": "obs-cross-step",
        "confidence": 1.0,
        "association": {"status": "positive", "label": 1},
        "semantic_decision": {
            "association_status": "positive",
            "label": 1,
            "evidence_kind": "source_row_positive",
            "evidence_nature": "experimental",
            "evidence_scope": "source_row_positive",
            "label_attribution": "per_record",
        },
        "fields": {
            "observation_kind": "experimental_observation",
            "cdr3_alpha": "CAVRDSNYQLIW",
            "cdr3_beta": "CASSLGQETQYF",
            "peptide": "GILGFVFTL",
            "mhc": "HLA-A*02:01",
            "mhc_class": "I",
            "mhc_species": "human",
            "chain_scope": "paired_ab",
            "v_alpha": "TRAV1-2",
            "j_alpha": "TRAJ33",
            "v_beta": "TRBV6-5",
            "j_beta": "TRBJ2-7",
            "tcr_species": "human",
            "tcr_origin": "natural",
        },
        "field_provenance": {
            "cdr3_alpha": provenance,
            "cdr3_beta": provenance,
            "peptide": provenance,
            "mhc": provenance,
        },
        "source": source
        if source is not None
        else {
            "article_ids": ["PMID:1"],
            "source_locator": locator,
        },
        "verdicts": {},
    }


def pdf_literal_collection_record():
    record = strict_collection_record()
    field_locators = {
        "cdr3_alpha": {
            "asset_id": "article.pdf",
            "source_path": "/readonly/article.pdf",
            "page": 7,
            "char_span": [100, 111],
            "bbox": [1.0, 2.0, 3.0, 4.0],
        },
        "cdr3_beta": {
            "asset_id": "article.pdf",
            "source_path": "/readonly/article.pdf",
            "page": 7,
            "char_span": [120, 132],
            "bbox": [5.0, 6.0, 7.0, 8.0],
        },
        "peptide": {
            "asset_id": "article.pdf",
            "source_path": "/readonly/article.pdf",
            "page": 7,
            "char_span": [140, 149],
            "bbox": [9.0, 10.0, 11.0, 12.0],
        },
        "mhc": {
            "asset_id": "article.pdf",
            "source_path": "/readonly/article.pdf",
            "page": 7,
            "char_span": [160, 171],
            "bbox": [13.0, 14.0, 15.0, 16.0],
        },
    }
    field_units = {name: f"unit:pdf:{name}" for name in field_locators}
    record["field_provenance"] = {
        name: {
            "mechanism": "literal",
            "source_unit_ids": [field_units[name]],
            "source_locators": [locator],
        }
        for name, locator in field_locators.items()
    }
    record["source"] = {
        "article_ids": ["PMID:1"],
        "source_locators": list(field_locators.values()),
    }
    record["verdicts"] = {
        "existence": {
            "status": "pass",
            "per_field": {name: "pass" for name in field_locators},
            "details": {
                name: {"mechanism": "literal", "source_unit_ids": [field_units[name]]}
                for name in field_locators
            },
        },
    }
    return record


def test_exact_cdr3_does_not_rewrite_endpoints():
    assert normalize_cdr3("  assq  ") == "ASSQ"
    assert normalize_cdr3("CASSW") == "CASSW"
    assert normalize_cdr3("  Ｃassf  ") == "ＣASSF"
    assert normalize_cdr3("  Ｃassf  ") != "CASSF"


def test_fullwidth_cdr3_is_not_nfkc_folded_and_raw_is_preserved():
    locator = {"source_path": "/readonly/table.csv", "row": 7}
    provenance = {"mechanism": "literal", "source_locators": [locator], "source_unit_ids": ["u1"]}
    record = {
        "observation_id": "obs-fullwidth",
        "confidence": 1.0,
        "association": {"status": "measured_unlabeled", "label": None},
        "semantic_decision": {
            "association_status": "measured_unlabeled",
            "label": None,
            "evidence_nature": "experimental",
            "evidence_scope": None,
            "label_attribution": "per_record",
        },
        "fields": {
            "cdr3_beta": "  Ｃassf  ",
            "peptide": "GILGFVFTL",
            "mhc": "HLA-A*02:01",
            "chain_scope": "beta_only",
        },
        "field_provenance": {"cdr3_beta": provenance, "peptide": provenance, "mhc": provenance},
        "source": {"source_locator": locator},
        "verdicts": {},
    }
    normalized = normalize_record(record)
    assert normalized["beta.cdr3"] == "ＣASSF"
    assert normalized["beta.cdr3"] != "CASSF"
    assert normalized["normalized_fields"]["beta.cdr3"]["raw"] == "  Ｃassf  "


def test_explicit_class_ii_pair_and_no_partner_inference():
    pair = normalize_mhc("DQA1*01:02/DQB1*06:02")
    assert pair.resolution == "chain_pair" and pair.chain_alpha and pair.chain_beta
    single = normalize_mhc("DQA1*01:02")
    assert single.resolution == "low_resolution" and single.chain_beta is None


def test_text_epitope_stays_recommendation_only():
    text_epitope = "MAGE-A3 EPITOPE (EVDPIGHLY)"
    assert not is_amino_acid_sequence(text_epitope)
    assert is_amino_acid_sequence("EVDPIGHLY")
    disposition, profile, reasons, consumers = route(
        base(**{"antigen.epitope": text_epitope}), minimum_confidence=0.75
    )
    assert (disposition, profile) == (
        "auxiliary",
        "incomplete_experimental_observation",
    )
    assert "peptide_not_sequence" in reasons
    assert not consumers["trainer"]["eligible"]
    assert consumers["recommendation"]["eligible"]


def test_unresolved_raw_mhc_is_not_reported_as_missing():
    unresolved = base(
        record_kind="auxiliary_observation",
        **{"mhc.allele": None, "mhc.raw": "Db"},
    )
    disposition, _, reasons, consumers = route(unresolved, minimum_confidence=0.75)
    assert disposition == "auxiliary"
    assert "mhc_not_strict" in reasons
    assert "mhc_raw_missing" not in reasons
    assert not consumers["trainer"]["eligible"]

    missing = base(
        record_kind="auxiliary_observation",
        **{"mhc.allele": None, "mhc.raw": None},
    )
    disposition, _, reasons, consumers = route(missing, minimum_confidence=0.75)
    assert disposition == "auxiliary"
    assert "mhc_raw_missing" in reasons
    assert "mhc_not_strict" not in reasons
    assert not consumers["trainer"]["eligible"]


def test_consumer_decisions_and_auxiliary_profiles():
    disposition, profile, _, consumers = route(base(), minimum_confidence=0.75)
    assert (disposition, profile) == ("strict", "paired") and consumers["trainer"]["eligible"]
    disposition, profile, _, consumers = route(
        base(association_status="strict_negative", label=0), minimum_confidence=0.75
    )
    assert (disposition, profile) == ("auxiliary", "strict_negative")
    assert consumers["trainer"]["baseline_negative"] is False
    disposition, profile, _, _ = route(
        base(association_status="measured_unlabeled", label=None), minimum_confidence=0.75
    )
    assert (disposition, profile) == ("auxiliary", "measured_unlabeled")
    disposition, profile, _, _ = route(base(tcr_origin="engineered"), minimum_confidence=0.75)
    assert (disposition, profile) == ("auxiliary", "engineered_positive")


def test_auxiliary_association_labels_are_strictly_consistent():
    for label in (0, 1):
        disposition, _, reasons, consumers = route(
            base(association_status="measured_unlabeled", label=label),
            minimum_confidence=0.75,
        )
        assert disposition == "rejection" and reasons == ["association_label_inconsistent"]
        assert not consumers["recommendation"]["eligible"]
    for label in (None, 1):
        disposition, _, reasons, consumers = route(
            base(association_status="strict_negative", label=label),
            minimum_confidence=0.75,
        )
        assert disposition == "rejection" and reasons == ["association_label_inconsistent"]
        assert not consumers["recommendation"]["eligible"]

    measured = route(
        base(association_status="measured_unlabeled", label=None), minimum_confidence=0.75
    )
    negative = route(base(association_status="strict_negative", label=0), minimum_confidence=0.75)
    assert measured[:3] == ("auxiliary", "measured_unlabeled", ["measured_unlabeled"])
    assert negative[:3] == ("auxiliary", "strict_negative", ["experimental_negative"])


def test_evidence_nature_alone_changes_admission():
    assert route(base(evidence_nature="experimental"), minimum_confidence=0.75)[0] == "strict"
    for nature in ("prediction", "design", "design_candidate", "prediction_or_design_candidate"):
        disposition, _, reasons, consumers = route(
            base(evidence_nature=nature), minimum_confidence=0.75
        )
        assert disposition == "rejection" and reasons == ["prediction_or_design_candidate"]
        assert not consumers["trainer"]["eligible"]
        assert not consumers["recommendation"]["eligible"]


def test_record_kind_alone_blocks_prediction_design_from_strict_trainer():
    for record_kind in (
        "prediction",
        "design",
        "design_candidate",
        "prediction_or_design_candidate",
    ):
        disposition, _, reasons, consumers = route(
            base(record_kind=record_kind, evidence_nature="experimental"),
            minimum_confidence=0.75,
        )
        assert disposition == "rejection" and reasons == ["prediction_or_design_candidate"]
        assert not consumers["trainer"]["eligible"]
        assert consumers["recommendation"]["eligible"]


def test_record_kind_and_evidence_nature_conflicts_are_fail_closed():
    record_kind_only = route(
        base(record_kind="design_candidate", evidence_nature="experimental"),
        minimum_confidence=0.75,
    )
    nature_only = route(
        base(record_kind="experimental_observation", evidence_nature="prediction"),
        minimum_confidence=0.75,
    )
    both = route(
        base(record_kind="prediction", evidence_nature="design"),
        minimum_confidence=0.75,
    )
    assert [item[2] for item in (record_kind_only, nature_only, both)] == [
        ["prediction_or_design_candidate"],
        ["prediction_or_design_candidate"],
        ["prediction_or_design_candidate"],
    ]
    assert all(not item[3]["trainer"]["eligible"] for item in (record_kind_only, nature_only, both))


def test_unknown_record_kind_and_evidence_nature_are_preserved_as_auxiliary():
    for record_kind in (None, "future_kind"):
        disposition, _, reasons, consumers = route(
            base(record_kind=record_kind), minimum_confidence=0.75
        )
        assert disposition == "auxiliary" and reasons == ["not_an_experimental_observation"]
        assert not consumers["trainer"]["eligible"]
    disposition, _, reasons, consumers = route(
        base(evidence_nature="future_nature"), minimum_confidence=0.75
    )
    assert disposition == "auxiliary" and reasons == ["evidence_nature_unknown"]
    assert not consumers["trainer"]["eligible"]


def test_source_string_never_replaces_explicit_located_positive_evidence():
    disposition, _, reasons, _ = route(
        base(evidence_kind=None, source_database="IEDB"), minimum_confidence=0.75
    )
    assert disposition == "auxiliary" and reasons == ["positive_without_evidence_kind"]
    disposition, _, reasons, _ = route(
        base(positive_evidence_located=False), minimum_confidence=0.75
    )
    assert disposition == "rejection" and reasons == ["required_provenance_missing"]


def test_auxiliary_records_retain_contract_failure_reasons():
    disposition, profile, reasons, _ = route(
        base(
            association_status="measured_unlabeled",
            label=None,
            contract_failures=["mhc_raw_missing", "required_provenance_missing"],
        ),
        minimum_confidence=0.75,
    )
    assert (disposition, profile) == ("auxiliary", "measured_unlabeled")
    assert reasons == ["measured_unlabeled", "mhc_raw_missing", "required_provenance_missing"]


def test_raw_mhc_is_not_replaced_by_parser_value_and_full_provenance_survives():
    locator = {
        "source_path": "/readonly/table.csv",
        "sheet": "data",
        "cell": "B7",
        "char_span": [4, 15],
    }
    provenance = {"mechanism": "literal", "source_locators": [locator], "source_unit_ids": ["u1"]}
    record = {
        "observation_id": "obs-1",
        "confidence": 1.0,
        "association": {"status": "positive", "label": 1},
        "semantic_decision": {
            "association_status": "positive",
            "label": 1,
            "evidence_nature": "experimental",
            "evidence_scope": "source_row_positive",
        },
        "fields": {
            "cdr3_beta": "CASSF",
            "peptide": "GILGFVFTL",
            "mhc": None,
            "mhc_parser_normalized": "HLA-A*02:01",
            "chain_scope": "beta_only",
        },
        "field_provenance": {"cdr3_beta": provenance, "peptide": provenance, "mhc": provenance},
        "source": {"source_locator": locator},
        "verdicts": {},
    }
    normalized = normalize_record(record)
    assert normalized["mhc.allele"] is None
    assert normalized["mhc.parser_normalized"] == "HLA-A*02:01"
    assert normalized["normalized_fields"]["mhc.allele"]["raw"] is None
    assert normalized["field_provenance"]["cdr3_beta"]["source_locators"][0]["char_span"] == [4, 15]
    assert "mhc_raw_missing" in normalized["contract_failures"]


def test_verified_canonical_vj_names_are_normalized_without_legacy_aliases():
    locator = {"source_path": "/readonly/table.csv", "row": 7}
    provenance = {"mechanism": "literal", "source_locators": [locator]}
    record = {
        "observation_id": "obs-vj",
        "confidence": 1.0,
        "association": {"status": "measured_unlabeled", "label": None},
        "semantic_decision": {
            "association_status": "measured_unlabeled",
            "label": None,
            "evidence_nature": "experimental",
            "evidence_scope": None,
            "label_attribution": "per_record",
        },
        "fields": {
            "cdr3_alpha": "CAVF",
            "cdr3_beta": "CASSF",
            "peptide": "GILGFVFTL",
            "mhc": "HLA-A*02:01",
            "v_alpha": "trav1_2",
            "j_alpha": "traj33",
            "v_beta": "trbv6_5",
            "j_beta": "trbj2_7",
            "chain_scope": "paired_ab",
        },
        "field_provenance": {
            "cdr3_alpha": provenance,
            "cdr3_beta": provenance,
            "peptide": provenance,
            "mhc": provenance,
        },
        "source": {"source_locator": locator},
        "verdicts": {},
    }
    normalized = normalize_record(record)
    assert (normalized["alpha.v"], normalized["alpha.j"]) == ("TRAV1-2", "TRAJ33")
    assert (normalized["beta.v"], normalized["beta.j"]) == ("TRBV6-5", "TRBJ2-7")


def test_verified_formal_cdr3_aliases_preserve_raw_fields_and_provenance():
    record = strict_collection_record()
    fields = dict(record["fields"])
    fields["alpha_cdr3"] = fields.pop("cdr3_alpha")
    fields["beta_cdr3"] = fields.pop("cdr3_beta")
    record["fields"] = fields
    provenance = dict(record["field_provenance"])
    provenance["alpha_cdr3"] = provenance.pop("cdr3_alpha")
    provenance["beta_cdr3"] = provenance.pop("cdr3_beta")
    record["field_provenance"] = provenance

    normalized = normalize_record(record)

    assert normalized["alpha.cdr3"] == "CAVRDSNYQLIW"
    assert normalized["beta.cdr3"] == "CASSLGQETQYF"
    assert normalized["normalized_fields"]["alpha.cdr3"]["raw"] == "CAVRDSNYQLIW"
    assert normalized["normalized_fields"]["beta.cdr3"]["raw"] == "CASSLGQETQYF"
    assert normalized["normalized_fields"]["alpha.cdr3"]["provenance"] == provenance["alpha_cdr3"]
    assert normalized["normalized_fields"]["beta.cdr3"]["provenance"] == provenance["beta_cdr3"]
    assert normalized["raw_fields"]["alpha_cdr3"] == "CAVRDSNYQLIW"
    assert normalized["field_provenance"]["beta_cdr3"] == provenance["beta_cdr3"]
    assert normalized["contract_failures"] == []
    assert route(normalized, minimum_confidence=0.5)[0] == "strict"


def test_verified_explicit_evidence_kind_is_used_instead_of_evidence_scope():
    record = strict_collection_record()
    record["semantic_decision"] = {
        "association_status": "positive",
        "label": 1,
        "evidence_kind": "table_positive",
        "evidence_nature": "experimental",
        "evidence_scope": [{"kind": "table", "object_id": "table-1"}],
        "label_attribution": "per_record",
    }

    normalized = normalize_record(record)

    assert normalized["evidence_kind"] == "table_positive"
    assert normalized["contract_failures"] == []
    assert route(normalized, minimum_confidence=0.5)[0] == "strict"


def test_record_kind_prefers_explicit_fields_then_semantic_decision():
    record = strict_collection_record()
    fields = dict(record["fields"])
    fields.pop("observation_kind")
    record["fields"] = fields
    record["semantic_decision"] = {
        **record["semantic_decision"],
        "record_kind": "experimental_observation",
        "observation_kind": "tcr_pmhc_observation",
    }
    normalized = normalize_record(record)
    assert normalized["record_kind"] == "experimental_observation"
    assert route(normalized, minimum_confidence=0.5)[0] == "strict"

    record = strict_collection_record()
    fields = dict(record["fields"])
    fields["record_kind"] = "pmhc_only_observation"
    record["fields"] = fields
    record["semantic_decision"] = {
        **record["semantic_decision"],
        "record_kind": "tcr_only_observation",
    }
    normalized = normalize_record(record)
    assert normalized["record_kind"] == "experimental_observation"

    record = strict_collection_record()
    fields = dict(record["fields"])
    fields.pop("observation_kind")
    fields["record_kind"] = "experimental_observation"
    record["fields"] = fields
    record["semantic_decision"] = {
        **record["semantic_decision"],
        "record_kind": "pmhc_only_observation",
    }
    normalized = normalize_record(record)
    assert normalized["record_kind"] == "experimental_observation"


def test_record_kind_does_not_infer_from_semantic_observation_kind():
    record = strict_collection_record()
    fields = dict(record["fields"])
    fields.pop("observation_kind")
    record["fields"] = fields
    record["semantic_decision"] = {
        **record["semantic_decision"],
        "observation_kind": "tcr_pmhc_observation",
    }
    normalized = normalize_record(record)
    assert normalized["record_kind"] == ""
    assert route(normalized, minimum_confidence=0.5)[:3] == (
        "auxiliary",
        "unclassified_observation",
        ["not_an_experimental_observation"],
    )


def test_association_and_semantic_decision_conflicts_fail_closed():
    locator = {"source_path": "/readonly/table.csv", "row": 7}
    provenance = {"mechanism": "literal", "source_locators": [locator], "source_unit_ids": ["u1"]}
    record = {
        "observation_id": "obs-label-precedence",
        "confidence": 1.0,
        "association": {"status": "positive", "label": None},
        "semantic_decision": {
            "association_status": "positive",
            "label": 1,
            "evidence_nature": "experimental",
            "evidence_scope": "source_row_positive",
            "label_attribution": "per_record",
        },
        "fields": {
            "observation_kind": "experimental_observation",
            "cdr3_beta": "CASSF",
            "peptide": "GILGFVFTL",
            "mhc": "HLA-A*02:01",
            "mhc_class": "I",
            "mhc_species": "human",
            "chain_scope": "beta_only",
        },
        "field_provenance": {"cdr3_beta": provenance, "peptide": provenance, "mhc": provenance},
        "source": {"source_locator": locator},
        "verdicts": {},
    }
    normalized = normalize_record(record)
    assert normalized["label"] is None
    assert normalized["label_attribution"] == "per_record"
    assert "association_semantic_conflict" in normalized["contract_failures"]
    assert route(normalized, minimum_confidence=0.5)[:3] == (
        "rejection",
        "",
        ["association_semantic_conflict"],
    )

    record = strict_collection_record()
    record["association"] = {"status": "strict_negative", "label": 1}
    normalized = normalize_record(record)
    assert "association_semantic_conflict" in normalized["contract_failures"]
    assert route(normalized, minimum_confidence=0.5)[2] == ["association_semantic_conflict"]


def test_strict_positive_requires_explicit_label_attribution():
    assert route(base(label_attribution=None), minimum_confidence=0.5)[2] == [
        "label_attribution_missing"
    ]


def test_science_requires_a_locatable_source_anchor_for_strict_output():
    missing = normalize_record(strict_collection_record(source={}))
    assert "required_provenance_missing" in missing["contract_failures"]
    assert route(missing, minimum_confidence=0.5)[0] == "rejection"

    valid = normalize_record(strict_collection_record())
    assert valid["contract_failures"] == []
    assert route(valid, minimum_confidence=0.5)[0] == "strict"


def test_science_accepts_observed_original_image_region_from_archive_record():
    # Minimal supplementary-archive image locator retaining archive/member
    # path, frame index, pixel geometry, and non-empty reading unit.
    locator = {
        "asset_id": "asset-000002::nihms-2190750-f0003.jpg",
        "source_path": "/working/study_archive/asset-000002_PMC13426065_supplementary.zip",
        "member_path": "nihms-2190750-f0003.jpg",
        "frame": 1,
        "bbox": [0.0, 0.0, 2100.0, 1795.0],
        "coordinate_space": "source_image_pixels",
        "pixel_width": 2100,
        "pixel_height": 1795,
    }
    provenance = {
        "mechanism": "literal",
        "source_unit_ids": ["unit::study_archive::image::observation::22"],
        "source_locators": [locator],
    }
    record = strict_collection_record(
        source={"article_ids": ["PMID:42268711"], "source_locators": [locator]}
    )
    record["field_provenance"] = {
        name: provenance for name in ("cdr3_alpha", "cdr3_beta", "peptide", "mhc")
    }

    normalized = normalize_record(record)
    assert normalized["contract_failures"] == []
    assert normalized["positive_evidence_located"] is True
    assert _locatable({**provenance, "source_unit_ids": [""]}) is False

    invalid = dict(locator)
    invalid["bbox"] = [0.0, 0.0, 0.0, 1795.0]
    invalid_provenance = {**provenance, "source_locators": [invalid]}
    record["field_provenance"] = {
        name: invalid_provenance for name in ("cdr3_alpha", "cdr3_beta", "peptide", "mhc")
    }
    record["source"] = {
        "article_ids": ["PMID:42268711"],
        "source_locators": [invalid],
    }
    assert "required_provenance_missing" in normalize_record(record)["contract_failures"]


def test_science_accepts_multi_page_original_pdf_receipts_without_char_spans():
    # Multi-page rendered PDF locators carrying page geometry without native character spans.
    locators = [
        {
            "asset_id": "asset-000001",
            "source_path": "/working/study_pdf/asset-000001_manuscript.pdf",
            "page": 40,
            "bbox": [0.0, 0.0, 284.0, 372.0],
            "coordinate_space": "pdf_points",
            "render_dpi": 110.0,
            "pixel_width": 434,
            "pixel_height": 568,
        },
        {
            "asset_id": "asset-000001",
            "source_path": "/working/study_pdf/asset-000001_manuscript.pdf",
            "page": 29,
            "bbox": [0.0, 0.0, 284.0, 372.0],
            "coordinate_space": "pdf_points",
            "render_dpi": 110.0,
            "pixel_width": 434,
            "pixel_height": 568,
        },
    ]
    provenance = {
        "mechanism": "literal",
        "source_unit_ids": ["unit::study_pdf::page40", "unit::study_pdf::page29"],
        "source_locators": locators,
    }
    record = strict_collection_record(
        source={"article_ids": ["DOI:10.64898/2026.06.10.730756"], "source_locators": locators}
    )
    record["field_provenance"] = {
        name: provenance for name in ("cdr3_alpha", "cdr3_beta", "peptide", "mhc")
    }

    normalized = normalize_record(record)
    assert normalized["contract_failures"] == []
    assert normalized["strict_positive_evidence_located"] is True


def test_science_accepts_verified_pdf_literal_text_spans_without_cell():
    normalized = normalize_record(pdf_literal_collection_record())

    assert normalized["contract_failures"] == []
    assert normalized["positive_evidence_located"] is True
    assert normalized["strict_positive_evidence_located"] is True
    peptide_provenance = normalized["field_provenance"]["peptide"]
    assert peptide_provenance["source_unit_ids"] == ["unit:pdf:peptide"]
    assert peptide_provenance["source_locators"][0]["source_path"] == "/readonly/article.pdf"
    assert peptide_provenance["source_locators"][0]["page"] == 7
    assert peptide_provenance["source_locators"][0]["char_span"] == [140, 149]
    assert route(normalized, minimum_confidence=0.5)[0] == "strict"


def test_science_source_locator_must_match_every_key_field_provenance():
    wrong_source = normalize_record(
        strict_collection_record(
            source={
                "article_ids": ["PMID:1"],
                "source_locator": {"source_path": "/wrong.csv", "row": 99},
            }
        )
    )
    assert "required_provenance_missing" in wrong_source["contract_failures"]
    assert route(wrong_source, minimum_confidence=0.5)[0] == "rejection"

    wrong_row = normalize_record(
        strict_collection_record(
            source={
                "article_ids": ["PMID:1"],
                "source_locator": {"source_path": "/readonly/table.csv", "row": 99},
            }
        )
    )
    assert "required_provenance_missing" in wrong_row["contract_failures"]
    assert route(wrong_row, minimum_confidence=0.5)[0] == "rejection"

    record = strict_collection_record()
    record["field_provenance"] = dict(record["field_provenance"])
    record["field_provenance"]["cdr3_beta"] = {
        "mechanism": "literal",
        "cell": {"row": 99, "column": "value"},
        "source_locators": [{"source_path": "/wrong.csv", "row": 99}],
        "source_unit_ids": ["table:row:99"],
    }
    one_wrong_field = normalize_record(record)
    assert "required_provenance_missing" in one_wrong_field["contract_failures"]
    assert route(one_wrong_field, minimum_confidence=0.5)[0] == "rejection"


def test_science_checks_field_evidence_without_rejecting_extra_context():
    record = strict_collection_record()
    for name in record["field_provenance"]:
        record["field_provenance"][name] = {
            **record["field_provenance"][name],
            "source_locators": [
                {
                    "article_id": "PMID:B",
                    "source_path": "/readonly/table.csv",
                    "row": 7,
                }
            ],
        }
    record["source"] = {
        "article_ids": ["PMID:A"],
        "source_locator": {
            "article_id": "PMID:A",
            "source_path": "/readonly/table.csv",
            "row": 7,
        },
    }
    conflicting_article = normalize_record(record)
    assert "required_provenance_missing" in conflicting_article["contract_failures"]

    record = strict_collection_record()
    record["source"] = {
        "source_locators": [
            {"source_path": "/readonly/table.csv", "row": 7},
            {"source_path": "/wrong.csv", "row": 99},
        ],
    }
    contextual_source = normalize_record(record)
    assert contextual_source["required_provenance_missing_fields"] == []
    assert "required_provenance_missing" not in contextual_source["contract_failures"]
    assert route(contextual_source, minimum_confidence=0.5)[0] == "strict"

    record = strict_collection_record()
    record["field_provenance"]["cdr3_beta"] = {
        **record["field_provenance"]["cdr3_beta"],
        "source_locators": [
            {"source_path": "/readonly/table.csv", "row": 7},
            {"source_path": "/wrong.csv", "row": 99},
        ],
    }
    mixed_field = normalize_record(record)
    assert "required_provenance_missing" in mixed_field["contract_failures"]


def test_science_provenance_mechanisms_require_broadcast_target_and_join_endpoints():
    claim = {"source_path": "/readonly/table.csv", "row": 1}
    target = {"source_path": "/readonly/table.csv", "row": 7}
    broadcast = {
        "mechanism": "broadcast",
        "scope_claim_id": "scope-1",
        "source_claim_locator": claim,
        "target_locator": target,
        "source_locators": [claim, target],
    }
    record = strict_collection_record(source={"source_locators": [claim, target]})
    record["field_provenance"] = {name: broadcast for name in record["field_provenance"]}
    assert normalize_record(record)["contract_failures"] == []

    missing_target = dict(broadcast)
    missing_target.pop("target_locator")
    record["field_provenance"] = {name: missing_target for name in record["field_provenance"]}
    assert "required_provenance_missing" in normalize_record(record)["contract_failures"]

    joined = {
        "mechanism": "join",
        "joined_from": [claim, target],
        "source_locators": [claim, target],
    }
    record["field_provenance"] = {name: joined for name in record["field_provenance"]}
    assert normalize_record(record)["contract_failures"] == []

    invalid_join = {**joined, "joined_from": [claim]}
    record["field_provenance"] = {name: invalid_join for name in record["field_provenance"]}
    assert "required_provenance_missing" in normalize_record(record)["contract_failures"]


def test_structure_review_preserves_noncanonical_cdr3_but_never_enters_strict():
    record = strict_collection_record()
    record["fields"] = dict(record["fields"])
    record["fields"]["cdr3_beta"] = "  Ｃassf  "
    record["review_flags"] = ["structure_review:noncanonical_cdr3_endpoint"]
    normalized = normalize_record(record)
    assert normalized["beta.cdr3"] == "ＣASSF"
    assert normalized["normalized_fields"]["beta.cdr3"]["raw"] == "  Ｃassf  "
    assert normalized["verification_requires_review"] is True
    disposition, _, reasons, consumers = route(normalized, minimum_confidence=0.5)
    assert disposition == "auxiliary" and reasons == ["needs_review"]
    assert consumers["trainer"]["eligible"] is False


def test_saved_scientific_review_blocks_trainer_but_keeps_recommendation():
    record = strict_collection_record()
    record["delivery_policy"] = "direct_v1"
    record["manual_review_pending"] = [
        {
            "record_ids": [record["observation_id"]],
            "field_paths": {record["observation_id"]: ["/cdr3_alpha"]},
            "impact": "identity",
            "reason": "ambiguous alpha identity",
        }
    ]
    normalized = normalize_record(record)
    assert normalized["manual_review_pending"]
    assert normalized["verification_requires_review"] is True
    assert normalized["review_flags"] == ["manual_review:identity"]
    disposition, profile, reasons, consumers = route(normalized, minimum_confidence=0.5)
    assert (disposition, profile, reasons) == ("auxiliary", "paired", ["needs_review"])
    assert consumers["trainer"]["eligible"] is False
    assert consumers["recommendation"]["eligible"] is True


def test_verification_review_verdict_never_enters_strict_without_review_flags():
    record = strict_collection_record()
    record["verdicts"] = {"structure": {"status": "review"}}
    normalized = normalize_record(record)
    assert normalized["review_flags"] == []
    assert normalized["verification_requires_review"] is True
    assert route(normalized, minimum_confidence=0.5)[:3] == (
        "auxiliary",
        "paired",
        ["needs_review"],
    )


def test_route_fail_closes_nonempty_review_flags_even_without_normalization_marker():
    disposition, _, reasons, consumers = route(
        base(review_flags=["structure_review"]),
        minimum_confidence=0.5,
    )
    assert disposition == "auxiliary" and reasons == ["needs_review"]
    assert consumers["trainer"]["eligible"] is False


def test_mhc_shared_identity_preserves_raw_and_separates_candidates():
    raw = "  HLA-DQB1*06:02/HLA-DQA1*01:02  "
    paired = normalize_mhc(raw)
    assert paired.raw == raw
    assert paired.value == "HLA-DQA1*01:02/HLA-DQB1*06:02"
    assert paired.status == "PAIR_EXPLICIT" and not paired.uncertain
    candidates = normalize_mhc("HLA-DRB1*04:01/HLA-DRB1*04:04")
    assert candidates.status == "MULTI_CANDIDATE" and candidates.value is None
    assert len(candidates.candidates) == 2 and candidates.uncertain
    assert normalize_mhc("HLA-DPA1*01:03/HLA-DQB1*06:02").uncertain
    assert normalize_mhc("HLA-DRA*01/HLA-DRB1*04:01").resolution == "low_resolution"
    beta = normalize_mhc("DRB1*04:01")
    assert beta.status == "DR_BETA_ONLY" and beta.chain_alpha is None
    assert normalize_mhc("HLA-A*02:01", species_hint="mouse").uncertain


def test_run_pipeline_end_to_end_source_linked(tmp_path):
    import json
    from pipeline.curator_parsing.quality import prefilter_record
    from pipeline.curator_science.run import DEFAULT_RULES_PATH, run_pipeline

    session_path = tmp_path / "session.json"
    session_path.write_text(
        json.dumps(
            {
                "scope": {"article_id": "PMID:1"},
                "catalog": {},
                "observed": {
                    "table:row:7": {
                        "unit_id": "table:row:7",
                        "unit_type": "table_row",
                        "values": {"cdr3_beta": "CASSLGQETQYF", "peptide": "GILGFVFTL"},
                    }
                },
                "records": {},
            }
        ),
        encoding="utf-8",
    )
    rec = strict_collection_record()
    rec["delivery_policy"] = "direct_v1"
    rec["verification_context"] = {"session_path": str(session_path)}
    rec["prefilter"] = prefilter_record(rec)

    records_file = tmp_path / "checked.jsonl"
    records_file.write_text(json.dumps(rec) + "\n", encoding="utf-8")
    pub_refs = tmp_path / "pub_refs"
    pub_refs.mkdir()
    out_dir = tmp_path / "science_out"

    report = run_pipeline(records_file, pub_refs, out_dir, DEFAULT_RULES_PATH)
    assert report["artifact_status"] == "complete"
    assert report["dispositions"] == {"strict": 1, "auxiliary": 0, "rejection": 0}
    assert (out_dir / "strict_view.jsonl").is_file()
    assert (out_dir / "record_source_support.jsonl").is_file()
