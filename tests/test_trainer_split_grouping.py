"""Receptor-cluster split grouping and benchmark subtraction contracts."""

from __future__ import annotations

import pandas as pd
import pytest

from core_engine.trainer.data import increment_workspaces as iw


def _row(index: int, *, pep: str = "PEPTIDE", ab: str | None = None) -> dict:
    alpha = f"CAV{index:03d}F"
    beta = f"CASS{index:03d}YF"
    return {
        "pep": pep,
        "hla": "X" * 34,
        "hla.allele": "HLA-A*02:01",
        "ab": ab or f"{alpha}/{beta}",
        "label": 1,
        "beta": beta,
    }


def _frame(rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=iw.LEVEL_COLUMNS)


def _intersection(train: pd.DataFrame, valid: pd.DataFrame) -> set:
    return set(iw._keys_iter(train)) & set(iw._keys_iter(valid))


def test_exact_pair_key_only_normalizes_outer_whitespace_and_case() -> None:
    frame = _frame(
        [
            _row(0, ab=" cav001f/cass001yf "),
            _row(1, ab="CAV001F/CASS001YF"),
        ]
    )
    assert len(set(iw._keys_iter(frame))) == 1


def test_endpoint_variants_are_distinct_exact_cdr3_keys() -> None:
    frame = _frame(
        [
            _row(0, ab="CAV001F/CASS001YF"),
            _row(1, ab="AV001F/CASS001YF"),
            _row(2, ab="CAV001/CASS001Y"),
        ]
    )
    assert len(set(iw._keys_iter(frame))) == 3


def test_exact_pair_subtraction_removes_endpoint_variants_as_one_group() -> None:
    corpus = _frame(
        [
            _row(0, ab="CAV001F/CASS001YF"),
            _row(1, ab="AV001F/CASS001YF"),
            _row(2, ab="CAV001/CASS001Y"),
        ]
    )
    target = _frame([_row(3, ab=" cav001f/cass001yf ")])
    remaining, removed = iw.subtract_target(corpus, target, mode="exact_pair")
    assert removed == 3
    assert remaining.empty


def test_pair_grouping_keeps_only_identical_exact_pairs_on_one_side() -> None:
    rows = []
    for index in range(50):
        exact = f"CAV{index:03d}F/CASS{index:03d}YF"
        rows.extend([_row(index, ab=exact), _row(index, ab=f" {exact.lower()} ")])
    train, valid = iw.split_train_valid(_frame(rows), seed=0, valid_fraction=0.2, grouping="pair")
    assert not _intersection(train, valid)
    assert len(train) + len(valid) == len(rows)


def test_peptide_grouping_holds_whole_epitopes_out() -> None:
    frame = _frame([_row(index, pep=f"PEP{index % 10:02d}") for index in range(100)])
    train, valid = iw.split_train_valid(frame, seed=0, valid_fraction=0.2, grouping="peptide")
    assert not (set(valid["pep"]) & set(train["pep"]))
    assert len(train) + len(valid) == len(frame)


def test_grouped_split_finds_a_feasible_subset_around_a_dominant_group() -> None:
    rows = [_row(index, pep="DOMINANT") for index in range(80)]
    rows.extend(_row(100 + index, pep=f"RARE{index:02d}") for index in range(20))
    _, valid = iw.split_train_valid(
        _frame(rows), seed=1, valid_fraction=0.2, grouping="peptide", tolerance=0.01
    )
    assert len(valid) == 20
    assert "DOMINANT" not in set(valid["pep"])


def test_grouped_split_rejects_an_impossible_tolerance() -> None:
    rows = [_row(index, pep="DOMINANT") for index in range(90)]
    rows.extend(_row(100 + index, pep="RARE") for index in range(10))
    with pytest.raises(RuntimeError, match="no grouped split"):
        iw.split_train_valid(
            _frame(rows),
            seed=1,
            valid_fraction=0.2,
            grouping="peptide",
            tolerance=0.01,
        )


@pytest.mark.parametrize(
    ("valid_fraction", "tolerance"),
    [(0.0, 0.01), (1.0, 0.01), (0.2, -0.01), (0.2, 0.2)],
)
def test_invalid_split_contract_is_rejected(valid_fraction: float, tolerance: float) -> None:
    with pytest.raises(ValueError):
        iw.split_train_valid(
            _frame([_row(index) for index in range(10)]),
            seed=0,
            valid_fraction=valid_fraction,
            grouping="pair",
            tolerance=tolerance,
        )


def test_unsupported_grouping_is_rejected() -> None:
    with pytest.raises(ValueError, match="unsupported grouping"):
        iw.split_train_valid(_frame([_row(index) for index in range(10)]), seed=0, grouping="tcr")


def test_peptide_stratification_covers_repeated_peptides_and_retains_endpoint_observations() -> (
    None
):
    from collections import Counter
    from core_engine.trainer.data.pair_identity import potential_pair_keys

    rows = [_row(0, pep="SINGLE")]
    # Several source endpoint spellings of one group cannot be split.
    rows.extend(
        [
            _row(1, pep="ONEGROUP", ab="CAVSF/CASSQW"),
            _row(1, pep="ONEGROUP", ab="AVS/CASSQ"),
        ]
    )
    for peptide in ["DOUBLE", "COMMON"]:
        count = 2 if peptide == "DOUBLE" else 20
        rows.extend(_row(100 + index, pep=peptide) for index in range(count))
    data = _frame(rows)
    train, valid = iw.split_train_valid(data, seed=42, grouping="pair_stratified")
    assert set(valid.pep) == {"DOUBLE", "COMMON"}
    assert set(train.pep) == {"SINGLE", "ONEGROUP", "DOUBLE", "COMMON"}
    assert not (set(potential_pair_keys(train)) & set(potential_pair_keys(valid)))
    assert Counter(map(tuple, data.to_numpy())) == Counter(
        map(tuple, pd.concat([train, valid]).to_numpy())
    )
    again = iw.split_train_valid(data, seed=42, grouping="pair_stratified")
    pd.testing.assert_frame_equal(valid, again[1])
