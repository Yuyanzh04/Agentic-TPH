from pipeline.curator_science.conflicts import (
    add_observation,
    add_public_refs,
    create_index,
    detect,
)


def observation(record_id, peptide="GILGFVFTL", mhc="HLA-A*02:01"):
    broadcast = {"mechanism": "broadcast", "scope_claim_id": "scope-1"}
    return {
        "observation_id": record_id,
        "source_observation_key": record_id,
        "scope_claim_id": "scope-1",
        "alpha.cdr3": "CAVF",
        "beta.cdr3": "CASSF",
        "antigen.epitope": peptide,
        "mhc.allele": mhc,
        "raw_fields": {"assay_type": "binding" if record_id == "r1" else "activation"},
        "field_provenance": {
            "peptide": broadcast,
            "mhc": broadcast,
            "assay_type": broadcast,
        },
    }


def test_intra_group_consistency_covers_peptide_mhc_and_other_broadcast_fields(tmp_path):
    connection = create_index(tmp_path / "conflicts.sqlite")
    try:
        add_observation(connection, observation("r1"))
        add_observation(connection, observation("r2", peptide="NLVPMVATV", mhc="HLA-B*07:02"))
        conflicts = detect(connection)
    finally:
        connection.close()
    fields = {item["field"] for item in conflicts if item["kind"] == "intra_group_inconsistent"}
    assert fields == {"peptide", "mhc", "assay_type"}


def test_public_references_use_the_same_cdr3_peptide_and_mhc_normalizers(tmp_path):
    connection = create_index(tmp_path / "public.sqlite")
    try:
        add_observation(connection, observation("r1"))
        scanned, matched = add_public_refs(
            connection,
            [
                {
                    "record_id": "same",
                    "alpha_cdr3": " cavf ",
                    "beta_cdr3": " cassf ",
                    "peptide": " gilgfvftl ",
                    "mhc_allele": "hla-a*02:01",
                },
                {
                    "record_id": "different",
                    "alpha_cdr3": "CAVF",
                    "beta_cdr3": "CASSF",
                    "peptide": "NLVPMVATV",
                    "mhc_allele": "HLA-A*02:01",
                },
            ],
        )
        conflicts = detect(connection)
    finally:
        connection.close()
    assert (scanned, matched) == (2, 2)
    public = [item for item in conflicts if item["kind"] == "public_db_mismatch"]
    assert len(public) == 1
    assert "different" in public[0]["external_ref"]
    assert "same" not in public[0]["external_ref"]
