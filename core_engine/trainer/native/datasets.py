"""Datasets and data loaders with explicit corpus-wide negative-pair screening.

Screening drawn negatives only within a single split frame allows genuine
binders recorded in other splits to be mislabelled as negatives during
validation or testing. `NegativeSampler` therefore accepts an explicit
corpus-wide `(pep, ab)` blacklist so no documented binder from another split
or homologous CDR3 group is sampled as a negative.
"""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass, field
from pathlib import Path
import random
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler

from .encoding import InputContract, contract_for, pad_record


def load_blacklist(path: Path) -> dict[str, set[str]]:
    """Read a ``pep,ab`` blacklist into peptide -> known partners."""

    frame = pd.read_csv(Path(path), dtype=str, keep_default_na=False)
    missing = {"pep", "ab"} - set(frame.columns)
    if missing:
        raise ValueError(f"blacklist is missing columns: {sorted(missing)}")
    result: dict[str, set[str]] = {}
    for peptide, partner in frame[["pep", "ab"]].itertuples(index=False, name=None):
        result.setdefault(str(peptide), set()).add(str(partner))
    return result


def _candidate_scaffold_key(candidate: str) -> tuple[str, str, str, str] | str:
    if "/" in candidate:
        fa, fb = candidate.split("/", 1)
        if len(fa) > 28 and len(fb) > 28:
            return (fa[:85], fa[-10:], fb[:85], fb[-10:])
    return candidate


@dataclass(slots=True)
class NegativeSampler:
    """Draw one mismatched TCR per positive, never one known to bind."""

    pool: Sequence[str]
    blacklist: Mapping[str, set[str]]
    beta_only: bool = False
    scaffold_cap: int = 150

    # The projected/deduplicated pool is immutable for one sampler.  Building
    # it once keeps the hot path independent of the 77k-candidate pool size.
    _candidates: tuple[str, ...] = field(init=False, repr=False)
    _candidate_index: dict[str, int] = field(init=False, repr=False)
    _has_capped_scaffolds: bool = field(init=False, repr=False)
    _uncapped_candidates: tuple[str, ...] = field(init=False, repr=False)
    _uncapped_index: dict[str, int] = field(init=False, repr=False)
    _capped_groups: tuple[tuple[str, ...], ...] = field(init=False, repr=False)
    _peptide_cache: dict[
        str, tuple[tuple[int, ...], int, tuple[tuple[str, ...], ...], tuple[int, ...]]
    ] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if not self.pool:
            raise ValueError("the candidate pool is empty")
        projected = (
            (candidate.split("/")[-1] if self.beta_only else candidate) for candidate in self.pool
        )
        # Preserve the old dict.fromkeys order and exact beta-only projection
        # semantics, while paying the pool scan only once per sampler.
        self._candidates = tuple(dict.fromkeys(projected))
        self._candidate_index = {
            candidate: index for index, candidate in enumerate(self._candidates)
        }
        self._peptide_cache = {}
        if self.beta_only or self.scaffold_cap < 1:
            self._has_capped_scaffolds = False
            self._uncapped_candidates = ()
            self._uncapped_index = {}
            self._capped_groups = ()
            return
        by_scaffold: dict[tuple[str, str, str, str] | str, list[str]] = {}
        for candidate in self._candidates:
            by_scaffold.setdefault(_candidate_scaffold_key(candidate), []).append(candidate)
        if all(len(members) <= self.scaffold_cap for members in by_scaffold.values()):
            # Level III and all natural-only pools take the exact original path.
            self._has_capped_scaffolds = False
            self._uncapped_candidates = ()
            self._uncapped_index = {}
            self._capped_groups = ()
            return
        self._has_capped_scaffolds = True
        uncapped: list[str] = []
        capped: list[tuple[str, ...]] = []
        seen_capped: set[tuple[str, str, str, str] | str] = set()
        for candidate in self._candidates:
            scaf = _candidate_scaffold_key(candidate)
            members = by_scaffold[scaf]
            if len(members) <= self.scaffold_cap:
                uncapped.append(candidate)
            elif scaf not in seen_capped:
                seen_capped.add(scaf)
                capped.append(tuple(members))
        self._uncapped_candidates = tuple(uncapped)
        self._uncapped_index = {c: i for i, c in enumerate(self._uncapped_candidates)}
        self._capped_groups = tuple(capped)

    def _peptide_state(self, peptide: str):
        cached = self._peptide_cache.get(peptide)
        if cached is not None:
            return cached
        known = self.blacklist.get(peptide, set())
        blocked_uncapped = tuple(
            sorted(
                {
                    idx
                    for candidate in known
                    if (idx := self._uncapped_index.get(candidate)) is not None
                }
            )
        )
        admissible_uncapped = len(self._uncapped_candidates) - len(blocked_uncapped)
        capped_admissible: list[tuple[str, ...]] = []
        capped_slots: list[int] = []
        for group in self._capped_groups:
            adm = tuple(c for c in group if c not in known) if known else group
            if adm:
                capped_admissible.append(adm)
                capped_slots.append(min(self.scaffold_cap, len(adm)))
        state = (
            blocked_uncapped,
            admissible_uncapped,
            tuple(capped_admissible),
            tuple(capped_slots),
        )
        self._peptide_cache[peptide] = state
        return state

    def draw_many(self, peptide: str, rng: random.Random, count: int) -> list[str]:
        """Draw count uniform distinct admissible negatives.

        rng.sample(range(admissible_count), count) samples ranks in the
        complement of the exact blacklist.  _unrank_allowed maps each rank
        back to a candidate index without materialising or scanning the full
        admissible pool.  This is equivalent to rng.sample(admissible,
        count) but avoids the old O(|pool|) scan for every positive.
        """

        if count < 1:
            raise ValueError("negative count must be positive")
        if not self._has_capped_scaffolds:
            known = self.blacklist.get(peptide, set())
            blocked = sorted(
                {
                    index
                    for candidate in known
                    if (index := self._candidate_index.get(candidate)) is not None
                }
            )
            admissible_count = len(self._candidates) - len(blocked)
            if admissible_count < count:
                raise RuntimeError(
                    f"only {admissible_count} of {count} negatives found for {peptide!r}; "
                    "the admissible candidate pool is too small"
                )
            ranks = rng.sample(range(admissible_count), count)
            return [self._candidates[self._unrank_allowed(rank, blocked)] for rank in ranks]

        blocked_uncapped, admissible_uncapped, capped_admissible, capped_slots = (
            self._peptide_state(peptide)
        )
        total_admissible = admissible_uncapped + sum(len(g) for g in capped_admissible)
        if total_admissible < count:
            raise RuntimeError(
                f"only {total_admissible} of {count} negatives found for {peptide!r}; "
                "the admissible candidate pool is too small"
            )
        total_slots = admissible_uncapped + sum(capped_slots)
        ranks = rng.sample(range(total_slots), min(count, total_slots))
        chosen: list[str] = []
        chosen_set: set[str] = set()
        for rank in ranks:
            if rank < admissible_uncapped:
                cand = self._uncapped_candidates[self._unrank_allowed(rank, blocked_uncapped)]
            else:
                rem = rank - admissible_uncapped
                cand = ""
                for group, slots in zip(capped_admissible, capped_slots):
                    if rem < slots:
                        cand = group[rng.randrange(len(group))]
                        break
                    rem -= slots
            if cand and cand not in chosen_set:
                chosen_set.add(cand)
                chosen.append(cand)
        while len(chosen) < count:
            for group in capped_admissible:
                cand = group[rng.randrange(len(group))]
                if cand not in chosen_set:
                    chosen_set.add(cand)
                    chosen.append(cand)
                    if len(chosen) == count:
                        break
        return chosen

    def _unrank_allowed(self, rank: int, blocked: Sequence[int]) -> int:
        """Map an allowed rank to its original candidate index.

        ``blocked`` is sorted and contains unique indices.  Binary search finds
        the first original index whose number of preceding admissible entries
        reaches ``rank``; no rejection loop can hang when a blacklist is full
        or nearly full.
        """

        lo = rank
        hi = rank + len(blocked)
        target = rank + 1
        while lo < hi:
            mid = (lo + hi) // 2
            admissible_through_mid = mid + 1 - bisect_right(blocked, mid)
            if admissible_through_mid >= target:
                hi = mid
            else:
                lo = mid + 1
        return lo


class PairedDataset(Dataset):
    """Labelled rows, used when the frame carries its own negatives."""

    def __init__(self, frame: pd.DataFrame, contract: InputContract) -> None:
        self.records = frame.to_dict("records")
        self.contract = contract

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> tuple[str, str, int]:
        row = self.records[index]
        tcr, pmhc = pad_record(row, self.contract)
        return tcr, pmhc, int(row["label"])


class RandomNegativeDataset(Dataset):
    """Positives only; one fresh negative is drawn per item per epoch."""

    def __init__(
        self,
        frame: pd.DataFrame,
        contract: InputContract,
        sampler: NegativeSampler,
        *,
        seed: int,
        deterministic: bool = False,
        negatives_per_positive: int = 1,
    ) -> None:
        self.records = frame.to_dict("records")
        self.contract = contract
        self.sampler = sampler
        self.seed = seed
        self.deterministic = deterministic
        self.negatives_per_positive = negatives_per_positive
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> tuple[str, tuple[str, ...], str]:
        row = self.records[index]
        tcr, pmhc = pad_record(row, self.contract)
        rng = (
            random.Random((self.seed, self.epoch, index).__hash__())
            if self.deterministic
            else random
        )
        raw = self.sampler.draw_many(str(row["pep"]), rng, self.negatives_per_positive)
        key = "ab" if self.contract.tcr_chains > 1 else "beta"
        negatives = []
        for candidate in raw:
            negative_row = dict(row)
            negative_row[key] = candidate
            padded, _ = pad_record(negative_row, self.contract)
            negatives.append(padded)
        return tcr, tuple(negatives), pmhc


class DistributedEvalSampler(DistributedSampler):
    """Shard evaluation rows without the padding used by train samplers.

    ``DistributedSampler(drop_last=False)`` repeats a few rows so every rank
    has the same number of samples.  Repeated rows bias global metrics, so
    evaluation keeps the sampler contract but assigns ``indices[rank::world]``
    and lets ranks have different batch counts.
    """

    def __iter__(self):
        indices = list(range(len(self.dataset)))
        if self.shuffle:
            generator = torch.Generator()
            generator.manual_seed(self.seed + self.epoch)
            indices = torch.randperm(len(indices), generator=generator).tolist()
        return iter(indices[self.rank :: self.num_replicas])

    def __len__(self) -> int:
        return (len(self.dataset) - self.rank + self.num_replicas - 1) // self.num_replicas


def _read(path: Path, columns: Sequence[str]) -> pd.DataFrame:
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    missing = [name for name in [*columns, "label"] if name not in frame.columns]
    if missing:
        raise ValueError(f"{path} is missing columns: {missing}")
    frame = frame[[*columns, "label"]].copy()
    frame["label"] = frame["label"].astype(int)
    return frame


def _pool(data_dir: Path) -> list[str]:
    path = Path(data_dir) / "tcr2candidates_pools.npy"
    if not path.is_file():
        raise FileNotFoundError(f"candidate pool not found: {path}")
    return [str(value) for value in np.load(path, allow_pickle=False).tolist()]


def _frame_blacklist(frame: pd.DataFrame, key: str) -> dict[str, set[str]]:
    return {
        str(peptide): set(map(str, group))
        for peptide, group in frame[frame["label"] == 1].groupby("pep")[key]
    }


def build_dataloaders(
    config: Any,
    *,
    splits: Iterable[str] = ("train", "valid", "test"),
    blacklist_path: Path | None = None,
    distributed: bool = False,
    test_csv: Path | None = None,
) -> dict[str, DataLoader]:
    """Build one loader per split, all sharing one candidate pool.

    ``blacklist_path`` supplies the corpus-wide screen. Without it each split
    screens against itself; campaign training always passes the written corpus
    blacklist.
    """

    contract = contract_for(
        config.level,
        pep_max_len=config.pep_max_len,
        hla_max_len=config.hla_max_len,
        tcr_max_len=config.tcr_max_len,
        contract_version=config.input_contract_version,
    )
    columns = list(config.component_columns)
    key = "ab" if contract.tcr_chains > 1 else "beta"
    data_dir = Path(config.data_dir)
    pool = _pool(data_dir) if config.rand_neg else []
    corpus_blacklist = load_blacklist(blacklist_path) if blacklist_path else None

    filenames = {
        "train": f"train_data_fold{config.fold}.csv",
        "valid": f"valid_data_fold{config.fold}.csv",
        "test": f"test_data_fold{config.fold}.csv",
        "unseen": "unseen_data.csv",
    }
    loaders: dict[str, DataLoader] = {}
    for split in splits:
        path = (
            Path(test_csv)
            if (split == "test" and test_csv is not None)
            else (data_dir / filenames[split])
        )
        if not path.is_file():
            if split in {"unseen"}:
                continue
            raise FileNotFoundError(f"{split} split not found: {path}")
        frame = _read(path, columns)
        if config.rand_neg:
            positives = frame[frame["label"] == 1].reset_index(drop=True)
            sampler = NegativeSampler(
                pool=pool,
                blacklist=corpus_blacklist
                if corpus_blacklist is not None
                else _frame_blacklist(frame, key),
                beta_only=contract.tcr_chains == 1,
            )
            dataset: Dataset = RandomNegativeDataset(
                positives,
                contract,
                sampler,
                seed=getattr(config, "sampling_seed", config.seed),
                deterministic=True,
                negatives_per_positive=getattr(config, "negatives_per_positive", 1),
            )
        else:
            dataset = PairedDataset(frame, contract)
        shuffle = split == "train"
        if distributed:
            torch_sampler = (
                DistributedSampler(dataset, shuffle=True)
                if split == "train"
                else DistributedEvalSampler(dataset, shuffle=False)
            )
        else:
            torch_sampler = None
        batch_size = (
            config.batch_size
            if split == "train"
            else getattr(config, "effective_eval_batch_size", config.batch_size)
        )
        loaders[split] = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle and torch_sampler is None,
            sampler=torch_sampler,
            num_workers=config.num_workers,
            worker_init_fn=_seed_worker,
        )
    return loaders


def _seed_worker(_worker_id: int) -> None:
    seed = torch.initial_seed() % 2**32
    np.random.seed(seed)
    random.seed(seed)
