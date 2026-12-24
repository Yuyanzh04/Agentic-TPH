from __future__ import annotations

from pathlib import Path
import random

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn

from core_engine.trainer.native import (
    EvalConfig,
    NativeConfig,
    NegativeSampler,
    Precision,
    TrainConfig,
    contract_for,
    encode_batch,
    evaluate_predictions,
    load_blacklist,
    pad_record,
)
from core_engine.trainer.native import datasets as nd
from core_engine.trainer.native import loop as nl


HLA = "H" * 34


# --------------------------------------------------------------------------
# input contract


@pytest.mark.parametrize(
    ("level", "pmhc", "tcr", "total"),
    [
        ("1", 13, 19, 32),
        ("2", 13, 19, 32),
        ("3", 47, 38, 85),
        ("4", 47, 254, 301),
    ],
)
def test_contract_widths_match_the_published_layout(
    level: str, pmhc: int, tcr: int, total: int
) -> None:
    chain = 19 if level != "4" else 127
    contract = contract_for(level, pep_max_len=13, tcr_max_len=chain, contract_version="legacy")
    assert contract.pmhc_width == pmhc
    assert contract.tcr_width == tcr
    assert contract.total_residues == total


def test_level3_pads_each_field_then_concatenates() -> None:
    contract = contract_for("3", pep_max_len=13, tcr_max_len=19)
    tcr, pmhc = pad_record({"pep": "SIINFEKL", "hla": HLA, "ab": "CASSA/CASSB"}, contract)
    assert pmhc == "SIINFEKL" + "X" * 5 + HLA
    assert tcr == "CASSA" + "X" * 14 + "CASSB" + "X" * 14
    assert len(tcr) + len(pmhc) == contract.total_residues


def test_level1_has_no_mhc_field_and_one_chain() -> None:
    contract = contract_for("1", pep_max_len=13, tcr_max_len=19)
    tcr, pmhc = pad_record({"pep": "SIINFEKL", "beta": "CASSB"}, contract)
    assert pmhc == "SIINFEKL" + "X" * 5
    assert tcr == "CASSB" + "X" * 14


def test_oversized_sequence_is_an_error_not_a_ragged_batch() -> None:
    contract = contract_for("3", pep_max_len=13, tcr_max_len=19)
    with pytest.raises(ValueError, match="exceeds"):
        pad_record({"pep": "P" * 20, "hla": HLA, "ab": "CASSA/CASSB"}, contract)


def test_level3_requires_exactly_one_alpha_beta_pair() -> None:
    contract = contract_for("3", pep_max_len=13, tcr_max_len=19)
    with pytest.raises(ValueError, match="expects 2 chain"):
        pad_record({"pep": "SIINFEKL", "hla": HLA, "ab": "CASSA"}, contract)


class DummyTokenizer:
    def encode(self, text: str) -> list[int]:
        return [0] + [ord(c) % 20 + 1 for c in text.replace(" ", "")] + [2]


def test_encoding_puts_the_tcr_before_the_pmhc() -> None:
    tokenizer = DummyTokenizer()
    tokens = encode_batch(
        tokenizer, ["AAA"], ["CCC"], model_id="esm2-8M", plm_input="cat", device="cpu"
    )
    expected = torch.tensor([tokenizer.encode("AAACCC")])
    assert torch.equal(tokens, expected)


def test_separator_mode_inserts_one_extra_token() -> None:
    tokenizer = DummyTokenizer()
    cat = encode_batch(
        tokenizer, ["AAA"], ["CCC"], model_id="esm2-8M", plm_input="cat", device="cpu"
    )
    sep = encode_batch(
        tokenizer, ["AAA"], ["CCC"], model_id="esm2-8M", plm_input="sep", device="cpu"
    )
    assert sep.shape[1] == cat.shape[1] + 1
    # Layout: [CLS, A, A, A, SEP(2), C, C, C, EOS]
    assert int(sep[0, 4].item()) == 2
    sep_pb = encode_batch(
        tokenizer, ["AAA"], ["CCC"], model_id="protbert", plm_input="sep", device="cpu"
    )
    assert sep_pb.shape[1] == cat.shape[1] + 1
    assert int(sep_pb[0, 4].item()) == 3


# --------------------------------------------------------------------------
# negatives


def test_sampler_never_returns_a_known_binder() -> None:
    sampler = NegativeSampler(pool=["A/B", "C/D", "E/F"], blacklist={"SIINFEKL": {"A/B", "C/D"}})
    rng = random.Random(0)
    assert {sampler.draw_many("SIINFEKL", rng, 1)[0] for _ in range(20)} == {"E/F"}


def test_sampler_reports_an_exhausted_pool_instead_of_looping_forever() -> None:
    sampler = NegativeSampler(pool=["A/B"], blacklist={"P": {"A/B"}})
    with pytest.raises(RuntimeError, match="only 0 of 1 negatives found"):
        sampler.draw_many("P", random.Random(0), 1)


def test_sampler_refuses_to_repeat_one_tcr_as_two_negatives() -> None:
    """A ratio wider than the admissible pool is an error, not a duplicated row."""

    sampler = NegativeSampler(pool=["A/B", "C/D"], blacklist={})
    assert sorted(sampler.draw_many("P", random.Random(0), 2)) == ["A/B", "C/D"]
    with pytest.raises(RuntimeError, match="only 2 of 3 negatives found"):
        sampler.draw_many("P", random.Random(0), 3)


def test_sampler_uses_the_admissible_pool_instead_of_retrying_draws() -> None:
    class RepeatingRng:
        def choice(self, values):
            return values[0]

        def sample(self, values, count):
            return list(values[:count])

    sampler = NegativeSampler(pool=["A/B", "C/D", "E/F"], blacklist={})
    assert sampler.draw_many("P", RepeatingRng(), 3) == ["A/B", "C/D", "E/F"]


def test_beta_only_sampler_deduplicates_after_chain_projection() -> None:
    sampler = NegativeSampler(pool=["A/X", "B/X", "C/Y"], blacklist={}, beta_only=True)
    assert set(sampler.draw_many("P", random.Random(0), 2)) == {"X", "Y"}


def test_class_weighting_gives_equal_total_mass_at_one_to_three() -> None:
    labels = torch.tensor([1, 1, 0, 0, 0, 0, 0, 0])
    weights = nl._class_weights(3)
    row_weights = weights[labels]
    assert row_weights[labels == 1].sum() == pytest.approx(row_weights[labels == 0].sum())


def test_class_weighted_cross_entropy_matches_the_manual_contract() -> None:
    logits = torch.tensor([[0.1, 1.2], [0.8, 0.2], [1.4, 0.1], [0.4, 0.7]])
    labels = torch.tensor([1, 0, 0, 0])
    weights = nl._class_weights(3)
    actual = nn.CrossEntropyLoss(weight=weights)(logits, labels)
    per_row = nn.CrossEntropyLoss(reduction="none")(logits, labels)
    expected = (per_row * weights[labels]).sum() / weights[labels].sum()
    assert actual == pytest.approx(expected)


def test_corpus_blacklist_screens_partners_absent_from_this_frame(tmp_path: Path) -> None:
    """The published loader would accept 'C/D' as a negative for SIINFEKL."""

    path = tmp_path / "negative_blacklist_corpus.csv"
    pd.DataFrame({"pep": ["SIINFEKL", "SIINFEKL"], "ab": ["A/B", "C/D"]}).to_csv(path, index=False)
    blacklist = load_blacklist(path)
    assert blacklist["SIINFEKL"] == {"A/B", "C/D"}
    frame = pd.DataFrame({"pep": ["SIINFEKL"], "ab": ["A/B"], "label": [1]})
    frame_local = nd._frame_blacklist(frame, "ab")
    assert frame_local["SIINFEKL"] == {"A/B"}
    assert "C/D" not in frame_local["SIINFEKL"]


# --------------------------------------------------------------------------
# metrics


def test_metrics_are_computed_from_probabilities_at_one_threshold() -> None:
    metrics = evaluate_predictions([1, 1, 0, 0], [0.9, 0.8, 0.2, 0.1], threshold=0.5)
    assert metrics.tp == 2 and metrics.tn == 2 and metrics.fp == 0 and metrics.fn == 0
    assert metrics.roc_auc == pytest.approx(1.0)
    assert metrics.selection_score == pytest.approx(
        (metrics.roc_auc + metrics.accuracy + metrics.mcc + metrics.f1) / 4
    )


def test_single_class_scoring_does_not_raise() -> None:
    metrics = evaluate_predictions([1, 1], [0.9, 0.8])
    assert np.isnan(metrics.roc_auc)
    assert np.isnan(metrics.aupr)
    assert metrics.tp == 2


def test_aupr_uses_average_precision_on_tied_balanced_predictions() -> None:
    metrics = evaluate_predictions([1, 1, 0, 0], [0.5, 0.5, 0.5, 0.5])
    assert metrics.aupr == pytest.approx(0.5)


# --------------------------------------------------------------------------
# loaders and the loop, on a stub backbone


def workspace(tmp_path: Path, rows: int = 24) -> Path:
    directory = tmp_path / "level3"
    directory.mkdir(parents=True, exist_ok=True)
    letters = "ACDEFGHIKLMNPQRSTVWY"
    frame = pd.DataFrame(
        [
            {
                "pep": "SIINFEKL" + letters[index % 4],
                "hla": HLA,
                "hla.allele": "HLA-A*02:01",
                "ab": f"CASS{letters[index % 20]}{letters[index // 20]}A/CASS{letters[index % 20]}B",
                "label": 1,
                "beta": f"CASS{letters[index % 20]}B",
            }
            for index in range(rows)
        ]
    )
    for name in ("train_data_fold0", "valid_data_fold0", "test_data_fold0"):
        frame.to_csv(directory / f"{name}.csv", index=False)
    pool = sorted(set(frame["ab"]))
    np.save(
        directory / "tcr2candidates_pools.npy",
        np.asarray(pool, dtype=f"<U{max(len(v) for v in pool)}"),
        allow_pickle=False,
    )
    return directory


def base_config(directory: Path, **overrides) -> NativeConfig:
    values = dict(
        model_id="esm2-8M",
        level="3",
        data_dir=directory,
        asset_root=directory,
        batch_size=4,
        pep_max_len=13,
        tcr_max_len=19,
        device="cpu",
        precision=Precision.FP32,
    )
    values.update(overrides)
    return NativeConfig(**values)


def test_native_config_has_no_published_bug_compatibility_switch(tmp_path: Path) -> None:
    base = base_config(workspace(tmp_path))
    train = TrainConfig(base=base, output_dir=tmp_path / "out")
    assert not hasattr(base, "parity")
    assert not hasattr(train, "rebuild_optimizer_each_epoch")


def test_random_negative_loader_yields_positive_negative_pmhc(tmp_path: Path) -> None:
    directory = workspace(tmp_path)
    loaders = nd.build_dataloaders(base_config(directory), splits=("train",))
    positive, negatives, pmhc = next(iter(loaders["train"]))
    assert len(negatives) == 1
    assert len(positive) == len(negatives[0]) == len(pmhc) == 4
    assert all(len(item) == 38 for item in positive)
    assert all(len(item) == 47 for item in pmhc)


def test_random_negative_draws_are_reproducible_by_seed_epoch_and_index(tmp_path: Path) -> None:
    directory = workspace(tmp_path)
    left = nd.build_dataloaders(base_config(directory), splits=("train",))["train"].dataset
    right = nd.build_dataloaders(base_config(directory), splits=("train",))["train"].dataset
    left.set_epoch(7)
    right.set_epoch(7)
    assert left[3] == right[3]


def test_random_negative_loader_widens_only_the_negative_side(tmp_path: Path) -> None:
    """A 1:k ratio keeps one positive per row and collates k negatives beside it."""

    directory = workspace(tmp_path)
    loaders = nd.build_dataloaders(
        base_config(directory, negatives_per_positive=3), splits=("train",)
    )
    positive, negatives, pmhc = next(iter(loaders["train"]))
    assert len(negatives) == 3
    assert len(positive) == len(pmhc) == 4
    assert all(len(chunk) == 4 for chunk in negatives)
    drawn = [item for chunk in negatives for item in chunk]
    assert all(len(item) == 38 for item in drawn)


def test_paired_loader_yields_labels_when_negatives_are_native(tmp_path: Path) -> None:
    directory = workspace(tmp_path)
    loaders = nd.build_dataloaders(base_config(directory, rand_neg=False), splits=("train",))
    tcr, pmhc, labels = next(iter(loaders["train"]))
    assert len(tcr) == 4 and len(labels) == 4


def test_distributed_loader_sets_epoch_and_evaluation_has_no_padding(
    tmp_path: Path,
) -> None:
    directory = workspace(tmp_path, rows=5)
    config = base_config(directory, rand_neg=False)
    loaders = nd.build_dataloaders(config, splits=("train", "valid"))
    train_sampler = torch.utils.data.DistributedSampler(
        loaders["train"].dataset, num_replicas=2, rank=0, shuffle=True
    )
    train_loader = torch.utils.data.DataLoader(
        loaders["train"].dataset, batch_size=4, sampler=train_sampler
    )
    nl._set_loader_epoch(train_loader, 7)
    assert train_sampler.epoch == 7

    eval_sampler = nd.DistributedEvalSampler(
        loaders["valid"].dataset, num_replicas=2, rank=0, shuffle=False
    )
    other_sampler = nd.DistributedEvalSampler(
        loaders["valid"].dataset, num_replicas=2, rank=1, shuffle=False
    )
    indices = list(eval_sampler) + list(other_sampler)
    assert sorted(indices) == list(range(len(loaders["valid"].dataset)))
    assert len(indices) == len(loaders["valid"].dataset)


def test_native_distributed_config_is_explicit_and_serializable(tmp_path: Path) -> None:
    config = base_config(
        tmp_path,
        distributed=True,
        nproc_per_node=2,
        distributed_backend="gloo",
    )
    payload = config.to_dict()
    assert payload["distributed"] is True
    assert payload["nproc_per_node"] == 2
    assert payload["distributed_backend"] == "gloo"
    assert payload["defer_ddp_sync"] is False


def test_eval_batch_size_is_independent_and_preserves_logical_batch_boundaries(
    tmp_path: Path,
) -> None:
    directory = workspace(tmp_path, rows=10)
    config = base_config(directory, rand_neg=False, batch_size=4, eval_batch_size=8)
    loaders = nd.build_dataloaders(config, splits=("train", "valid", "test"))
    assert loaders["train"].batch_size == 4
    assert loaders["valid"].batch_size == 8
    assert loaders["test"].batch_size == 8
    assert config.to_dict()["effective_eval_batch_size"] == 8


@pytest.mark.parametrize("eval_batch_size", [2, 6])
def test_eval_batch_size_rejects_sizes_that_change_weighted_loss_groups(
    tmp_path: Path, eval_batch_size: int
) -> None:
    with pytest.raises(ValueError, match="eval_batch_size"):
        base_config(
            tmp_path,
            batch_size=4,
            eval_batch_size=eval_batch_size,
        )


class StubEncoder(nn.Module):
    """A tiny encoder with the shape contract of a PLM."""

    def __init__(self, hidden: int = 8) -> None:
        super().__init__()
        self.embedding = nn.Embedding(64, hidden)

    def forward(self, input_ids, **_kwargs):
        return (self.embedding(input_ids),)


def stub_model(*_args, **kwargs):
    from core_engine.trainer.native.models import SequenceClassifier

    return SequenceClassifier(
        StubEncoder(), 8, head_type=kwargs.get("head_type", "3MLP"), plm_output="cls"
    )


@pytest.fixture()
def stubbed(monkeypatch) -> None:
    monkeypatch.setattr(nl, "build_model", stub_model)
    monkeypatch.setattr(nl, "load_tokenizer", lambda *_a, **_k: DummyTokenizer())


def test_training_returns_every_epoch_and_writes_one_checkpoint(
    tmp_path: Path, stubbed: None
) -> None:
    directory = workspace(tmp_path)
    config = TrainConfig(
        base=base_config(directory),
        output_dir=tmp_path / "out",
        epochs=2,
        learning_rate=1e-3,
        validation_times=1,
    )
    result = nl.train(config)
    assert len(result.epochs) == 2
    assert result.best_epoch in {1, 2}
    assert result.best_checkpoint is not None
    assert Path(result.best_checkpoint).is_file()
    # keep_checkpoints defaults to 1, so no 600 MB pile is left behind
    assert len(list((tmp_path / "out").glob("*.pt"))) == 1
    assert (tmp_path / "out" / "training_result.json").is_file()
    assert result.epochs[0].train_metrics.tp + result.epochs[0].train_metrics.fn > 0


def test_validation_auroc_last_checkpoint_resumes_full_state(tmp_path: Path, stubbed: None) -> None:
    directory = workspace(tmp_path)
    common = dict(
        base=base_config(directory, seed=17),
        learning_rate=1e-3,
        validation_times=1,
        save_last_checkpoint=True,
    )
    uninterrupted = nl.train(TrainConfig(output_dir=tmp_path / "uninterrupted", epochs=2, **common))

    interrupted_dir = tmp_path / "interrupted"
    first = nl.train(TrainConfig(output_dir=interrupted_dir, epochs=1, **common))
    last = interrupted_dir / "last.pt"
    assert last.is_file()
    payload = nl.load_checkpoint(last)
    state = payload["training_state"]
    assert payload["checkpoint_kind"] == "last"
    assert payload["epoch"] == 1
    assert "optimizer_state_dict" in payload and payload["optimizer_state_dict"]
    assert payload["python_rng_state"] is not None
    assert payload["numpy_rng_state"] is not None
    assert payload["torch_rng_state"] is not None
    assert state["selection_metric"] == "validation_auroc"
    assert state["best_epoch"] == first.best_epoch
    assert len(state["epoch_history"]) == 1

    # Resume after the first committed epoch with the original total epoch budget.
    resumed = nl.train(
        TrainConfig(
            output_dir=interrupted_dir,
            epochs=2,
            resume_checkpoint=last,
            **common,
        )
    )
    assert [epoch.epoch for epoch in resumed.epochs] == [1, 2]
    assert resumed.best_epoch == uninterrupted.best_epoch
    assert resumed.best_score == pytest.approx(uninterrupted.best_score)
    assert resumed.epochs[1].valid_summary["roc_auc_avg"] == pytest.approx(
        uninterrupted.epochs[1].valid_summary["roc_auc_avg"]
    )


def test_validation_auroc_resume_rejects_checkpoint_selected_by_other_metric(
    tmp_path: Path, stubbed: None
) -> None:
    directory = workspace(tmp_path)
    config = TrainConfig(
        base=base_config(directory),
        output_dir=tmp_path / "out",
        epochs=1,
        validation_times=1,
        save_last_checkpoint=True,
    )
    nl.train(config)
    payload = nl.load_checkpoint(config.output_dir / "last.pt")
    payload["training_state"]["selection_metric"] = "rank_recall_at_100"
    bad = tmp_path / "wrong-metric.pt"
    torch.save(payload, bad)

    with pytest.raises(ValueError, match="selection metric mismatch.*validation_auroc"):
        nl.train(
            TrainConfig(
                base=config.base,
                output_dir=config.output_dir,
                epochs=1,
                validation_times=1,
                save_last_checkpoint=True,
                resume_checkpoint=bad,
            )
        )


def test_checkpoint_carries_its_own_metadata(tmp_path: Path, stubbed: None) -> None:
    directory = workspace(tmp_path)
    config = TrainConfig(
        base=base_config(directory),
        output_dir=tmp_path / "out",
        epochs=1,
        validation_times=1,
    )
    result = nl.train(config)
    payload = nl.load_checkpoint(Path(result.best_checkpoint))
    assert payload["model_id"] == "esm2-8M"
    assert payload["level"] == "3"
    assert payload["pep_max_len"] == 13 and payload["tcr_max_len"] == 19
    assert payload["epoch"] == 1
    assert all(not key.startswith("module.") for key in payload["state_dict"])


def test_evaluation_refuses_a_checkpoint_from_another_model(tmp_path: Path, stubbed: None) -> None:
    directory = workspace(tmp_path)
    config = TrainConfig(
        base=base_config(directory),
        output_dir=tmp_path / "out",
        epochs=1,
        validation_times=1,
    )
    result = nl.train(config)
    wrong = EvalConfig(
        base=base_config(directory, model_id="tape"),
        checkpoint=Path(result.best_checkpoint),
    )
    with pytest.raises(ValueError, match="trained as"):
        nl.evaluate(wrong)


def test_evaluation_returns_metrics_instead_of_printing_them(tmp_path: Path, stubbed: None) -> None:
    directory = workspace(tmp_path)
    train_config = TrainConfig(
        base=base_config(directory),
        output_dir=tmp_path / "out",
        epochs=1,
        validation_times=1,
    )
    trained = nl.train(train_config)
    report = nl.evaluate(
        EvalConfig(
            base=base_config(directory),
            checkpoint=Path(trained.best_checkpoint),
            splits=("test",),
            rounds=2,
        )
    )
    summary = report["splits"]["test"]["summary"]
    assert set(summary) >= {"roc_auc_avg", "aupr_avg", "selection_score_avg"}
    assert len(report["splits"]["test"]["rounds"]) == 2


def test_gradient_accumulation_matches_the_large_batch_gradient(
    tmp_path: Path, stubbed: None
) -> None:
    directory = workspace(tmp_path, rows=16)
    common = dict(output_dir=tmp_path / "a", epochs=1, learning_rate=0.0, validation_times=1)
    big = TrainConfig(base=base_config(directory, batch_size=8), **common)
    small = TrainConfig(
        base=base_config(directory, batch_size=4),
        output_dir=tmp_path / "b",
        epochs=1,
        learning_rate=0.0,
        validation_times=1,
        gradient_accumulation_steps=2,
    )
    # A zero learning rate keeps the weights fixed, so the two runs differ only
    # in how the identical data was batched.
    assert nl.train(big).epochs[0].train_loss == pytest.approx(
        nl.train(small).epochs[0].train_loss, rel=0.35
    )


def test_larger_paired_eval_batch_preserves_weighted_loss_metrics_and_order(
    tmp_path: Path, stubbed: None
) -> None:
    directory = workspace(tmp_path, rows=11)
    labels = [1, 0, 0, 1, 0, 0, 0, 1, 0, 1, 0]
    for split in ("valid", "test"):
        path = directory / f"{split}_data_fold0.csv"
        frame = pd.read_csv(path)
        frame["label"] = labels
        frame.to_csv(path, index=False)

    small = base_config(directory, rand_neg=False, batch_size=4)
    large = base_config(directory, rand_neg=False, batch_size=4, eval_batch_size=8)
    model = stub_model().eval()
    tokenizer = DummyTokenizer()
    weights = nl._class_weights(3)
    small_loader = nd.build_dataloaders(small, splits=("valid",))["valid"]
    large_loader = nd.build_dataloaders(large, splits=("valid",))["valid"]

    small_loss, small_rounds = nl._validate(
        model,
        tokenizer,
        small_loader,
        config=small,
        device=torch.device("cpu"),
        rounds=1,
        epoch=3,
        class_weights=weights,
    )
    large_loss, large_rounds = nl._validate(
        model,
        tokenizer,
        large_loader,
        config=large,
        device=torch.device("cpu"),
        rounds=1,
        epoch=3,
        class_weights=weights,
    )
    small_true, small_prob = nl._predict(
        model, tokenizer, small_loader, config=small, device=torch.device("cpu")
    )
    large_true, large_prob = nl._predict(
        model, tokenizer, large_loader, config=large, device=torch.device("cpu")
    )

    assert large_loss == small_loss
    assert large_rounds[0].to_dict() == small_rounds[0].to_dict()
    assert large_true == small_true == labels
    assert large_prob == pytest.approx(small_prob, abs=0.0)


def test_larger_random_negative_validation_preserves_five_round_contract(
    tmp_path: Path, stubbed: None
) -> None:
    directory = workspace(tmp_path, rows=11)
    small = base_config(
        directory,
        batch_size=4,
        negatives_per_positive=3,
    )
    large = base_config(
        directory,
        batch_size=4,
        eval_batch_size=8,
        negatives_per_positive=3,
    )
    model = stub_model().eval()
    tokenizer = DummyTokenizer()
    weights = nl._class_weights(3)
    small_loader = nd.build_dataloaders(small, splits=("valid",))["valid"]
    large_loader = nd.build_dataloaders(large, splits=("valid",))["valid"]

    small_loss, small_rounds = nl._validate(
        model,
        tokenizer,
        small_loader,
        config=small,
        device=torch.device("cpu"),
        rounds=5,
        epoch=7,
        class_weights=weights,
    )
    large_loss, large_rounds = nl._validate(
        model,
        tokenizer,
        large_loader,
        config=large,
        device=torch.device("cpu"),
        rounds=5,
        epoch=7,
        class_weights=weights,
    )

    assert large_loss == small_loss
    assert [item.to_dict() for item in large_rounds] == [item.to_dict() for item in small_rounds]


def test_logical_eval_loss_keeps_autocast_cross_entropy_dtype_contract(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_cross_entropy = nn.CrossEntropyLoss
    calls: list[tuple[bool, torch.dtype, torch.dtype]] = []

    class RecordingCrossEntropy(real_cross_entropy):
        def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
            output = super().forward(inputs, targets)
            calls.append((torch.is_autocast_enabled("cpu"), inputs.dtype, output.dtype))
            return output

    def tensor_forward(model, _tokenizer, batch, *, config, device):
        features, labels = batch
        return model(features.to(device)), labels.to(device)

    monkeypatch.setattr(nl.nn, "CrossEntropyLoss", RecordingCrossEntropy)
    monkeypatch.setattr(nl, "_forward", tensor_forward)
    monkeypatch.setattr(
        nl,
        "_autocast",
        lambda _config: torch.autocast("cpu", dtype=torch.bfloat16),
    )
    config = NativeConfig(
        model_id="dummy",
        level="3",
        data_dir=tmp_path,
        asset_root=tmp_path,
        batch_size=4,
        eval_batch_size=8,
        rand_neg=False,
        precision=Precision.BF16,
        device="cpu",
    )
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(
            torch.tensor(
                [
                    [0.1, 0.2, 0.3],
                    [0.5, -0.2, 0.7],
                    [-0.4, 0.3, 0.9],
                    [0.8, 0.1, -0.6],
                    [0.2, -0.9, 0.4],
                    [1.0, 0.7, -0.1],
                    [-0.3, -0.2, 0.6],
                    [0.4, 0.8, 0.2],
                ]
            ),
            torch.tensor([0, 1, 1, 0, 0, 1, 0, 1]),
        ),
        batch_size=8,
    )
    nl._run_epoch(
        nn.Linear(3, 2).eval(),
        None,
        loader,
        None,
        config=config,
        device=torch.device("cpu"),
    )

    assert calls == [
        (True, torch.bfloat16, torch.float32),
        (True, torch.bfloat16, torch.float32),
    ]


def test_level_defaults_and_checkpoint_restore_input_settings(tmp_path, stubbed):
    assert (
        NativeConfig(
            model_id="esm2-8M", level="3", data_dir=tmp_path, asset_root=tmp_path
        ).tcr_max_len
        == 28
    )
    assert (
        NativeConfig(
            model_id="esm2-8M", level="4", data_dir=tmp_path, asset_root=tmp_path
        ).tcr_max_len
        == 127
    )
    directory = workspace(tmp_path)
    trained = nl.train(
        TrainConfig(
            base=base_config(directory), output_dir=tmp_path / "out", epochs=1, validation_times=1
        )
    )
    requested = base_config(directory, pep_max_len=30, tcr_max_len=28)
    report = nl.evaluate(
        EvalConfig(
            base=requested, checkpoint=Path(trained.best_checkpoint), splits=("test",), rounds=1
        )
    )
    assert report["input_settings"]["pep_max_len"] == 13
    assert report["input_settings"]["tcr_max_len"] == 19
    with pytest.raises(ValueError, match="checkpoint level"):
        nl.evaluate(
            EvalConfig(
                base=base_config(directory, level="4"), checkpoint=Path(trained.best_checkpoint)
            )
        )


@pytest.mark.parametrize("peptide_width", [13, 30])
def test_level2_separates_peptide_and_mhc_without_truncation(peptide_width):
    contract = contract_for("2", pep_max_len=peptide_width, tcr_max_len=28)
    for peptide in ("SIINFEKL", "A" * peptide_width):
        tcr, pmhc = pad_record({"pep": peptide, "hla": HLA, "beta": "C" * 28}, contract)
        assert pmhc == peptide.ljust(peptide_width, "X") + HLA
        assert tcr == "C" * 28
        assert len(tcr + pmhc) == 28 + peptide_width + 34


@pytest.mark.parametrize("level,width", [("1", 28), ("2", 28), ("3", 28), ("4", 127)])
def test_current_native_defaults_cover_exported_tcrs(level, width):
    base = NativeConfig(model_id="esm2-8M", level=level, data_dir=Path("."), asset_root=Path("."))
    assert base.tcr_max_len == width


def test_level2_legacy_combined_field_is_preserved():
    contract = contract_for("2", pep_max_len=47, tcr_max_len=19, contract_version="legacy")
    _, pmhc = pad_record({"pep": "SIINFEKL", "hla": HLA, "beta": "CASSF"}, contract)
    assert pmhc == ("SIINFEKL" + HLA).ljust(47, "X")


def test_level2_old_checkpoint_restores_legacy_layout(tmp_path, stubbed):
    directory = workspace(tmp_path)
    base = base_config(
        directory, level="2", pep_max_len=47, tcr_max_len=19, input_contract_version="legacy"
    )
    model = nl.build_model(base.model_id, base.asset_root)
    payload = nl._checkpoint_payload(
        model, TrainConfig(base=base, output_dir=tmp_path), epoch=0, score=0.5
    )
    assert base.eval_batch_size is None
    assert "eval_batch_size" not in payload
    assert payload["input_contract_version"] == "legacy"
    payload.pop("input_contract_version")
    payload["format_version"] = 1
    path = tmp_path / "old.pt"
    torch.save(payload, path)
    report = nl.evaluate(
        EvalConfig(
            base=base_config(directory, level="2", tcr_max_len=28, pep_max_len=13),
            checkpoint=path,
            splits=("test",),
            rounds=1,
        )
    )
    assert report["input_settings"]["input_contract_version"] == "legacy"
    assert report["input_settings"]["pep_max_len"] == 47
    assert report["input_settings"]["tcr_max_len"] == 19
