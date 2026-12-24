"""Fixed-candidate peptide retrieval validation for native Trainer runs.

This module deliberately keeps retrieval validation separate from the binary
classification loader.  A retrieval query is one observed paired TCR/HLA and
one known target peptide; the candidate list is fixed for the whole run.  Each
query may carry its own 34-aa HLA pseudo-sequence, while the same candidate
list and the same query file must be used for every checkpoint and backbone so
that Recall@K is a meaningful model-selection signal.

The scorer ranks class-1 probabilities (the native Trainer's public score
contract) and breaks exact score ties by peptide lexicographic order.  It does
not read wet-lab observations or manufacture negatives.
"""

from __future__ import annotations

from contextlib import nullcontext
import csv
from dataclasses import dataclass
import json
from pathlib import Path
import re
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from .encoding import InputContract, encode_batch, pad_record


@dataclass(frozen=True, slots=True)
class RankQuery:
    """One fixed retrieval query and its known target peptide."""

    query_id: str
    target_peptide: str
    hla: str
    ab: str


@dataclass(frozen=True, slots=True)
class RankValidationData:
    queries: tuple[RankQuery, ...]
    candidates: tuple[str, ...]
    query_path: str
    candidate_path: str

    @property
    def n_queries(self) -> int:
        return len(self.queries)

    @property
    def n_candidates(self) -> int:
        return len(self.candidates)

    def contract(self) -> dict[str, Any]:
        return {
            "query_path": self.query_path,
            "candidate_path": self.candidate_path,
            "n_queries": self.n_queries,
            "n_candidates": self.n_candidates,
            "query_columns": ["query_id", "target_peptide", "hla", "ab"],
            "candidate_column": "peptide",
            "target_must_be_in_candidate_list": True,
            "hla_representation": "34-aa pseudo-sequence per query",
        }


def _first(row: Mapping[str, Any], names: Sequence[str], *, field: str) -> str:
    for name in names:
        if name in row and str(row[name]).strip():
            return str(row[name]).strip()
    raise ValueError(f"rank query is missing {field!r}; tried {list(names)}")


def _validate_hla_pseudo(value: str, *, row_index: int) -> str:
    """Require the fixed model input, never silently pad an allele name."""

    hla = value.strip()
    if "*" in hla or ":" in hla or hla.upper().startswith("HLA-"):
        raise ValueError(
            f"query row {row_index} supplies an HLA allele ({hla!r}); "
            "rank validation requires an explicit 34-aa HLA pseudo-sequence "
            "in hla_pseudo/hla_sequence (with any allele-to-pseudo mapping "
            "performed before this loader)"
        )
    if len(hla) != 34 or re.fullmatch(r"[A-Z]+", hla) is None:
        raise ValueError(
            f"query row {row_index} HLA value must be exactly 34 uppercase amino-acid "
            f"letters (got length {len(hla)}: {hla!r}); no padding/truncation is allowed"
        )
    return hla


def _rows_from_json(path: Path) -> list[Mapping[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, list):
        rows = payload
    elif isinstance(payload, Mapping):
        rows = payload.get("queries")
        if rows is None:
            raise ValueError(f"JSON query file {path} must contain a 'queries' list")
    else:
        raise ValueError(f"JSON query file {path} must contain a list or object")
    if not isinstance(rows, list) or not all(isinstance(row, Mapping) for row in rows):
        raise ValueError(f"JSON query file {path} contains non-object query rows")
    return rows


def _read_queries(path: Path) -> tuple[RankQuery, ...]:
    suffix = path.suffix.lower()
    if suffix in {".json", ".jsonl"}:
        if suffix == ".jsonl":
            rows = [
                json.loads(line)
                for line in path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
        else:
            rows = _rows_from_json(path)
    else:
        with path.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
    queries: list[RankQuery] = []
    for index, row in enumerate(rows):
        if not isinstance(row, Mapping):
            raise ValueError(f"query row {index} is not a mapping")
        try:
            hla = _validate_hla_pseudo(
                _first(
                    row,
                    (
                        "hla_pseudo",
                        "hla_sequence",
                        "mhc_pseudo",
                        "pseudo_sequence",
                        "mhc_sequence",
                        "hla",
                        "mhc",
                    ),
                    field="hla pseudo-sequence",
                ),
                row_index=index,
            )
        except ValueError as exc:
            raise ValueError(f"invalid rank query row {index}: {exc}") from exc
        paired_ab: str | None = None
        try:
            ab = _first(
                row,
                ("ab", "paired_ab", "tcr", "paired_tcr", "tcr_ab"),
                field="ab",
            )
            paired_ab = ab
        except ValueError:
            # Exported query tables commonly keep alpha and beta in separate
            # columns.  Compose the same slash-delimited paired field consumed
            # by pad_record, without inferring missing chains.
            alpha = _first(
                row,
                ("alpha", "cdr3a", "cdr3_alpha", "tcr_alpha", "alpha_cdr3"),
                field="alpha",
            )
            beta = _first(
                row,
                ("beta", "cdr3b", "cdr3_beta", "tcr_beta", "beta_cdr3"),
                field="beta",
            )
        queries.append(
            RankQuery(
                query_id=_first(row, ("query_id", "id"), field="query_id"),
                target_peptide=_first(
                    row,
                    ("target_peptide", "target_pep", "peptide", "target", "epitope", "pep"),
                    field="target_peptide",
                ),
                hla=hla,
                ab=paired_ab or f"{alpha}/{beta}",
            )
        )
    if not queries:
        raise ValueError(f"rank query file is empty: {path}")
    ids = [query.query_id for query in queries]
    if len(set(ids)) != len(ids):
        raise ValueError("rank query IDs must be unique")
    return tuple(queries)


def _read_candidates(path: Path) -> tuple[str, ...]:
    suffix = path.suffix.lower()
    if suffix == ".npy":
        values = np.load(path, allow_pickle=False).tolist()
    elif suffix in {".json", ".jsonl"}:
        payload = (
            json.loads(path.read_text(encoding="utf-8"))
            if suffix == ".json"
            else [
                json.loads(line)
                for line in path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
        )
        if isinstance(payload, Mapping):
            payload = payload.get("candidates", payload.get("peptides"))
        values = payload
    elif suffix in {".csv", ".tsv"}:
        delimiter = "\t" if suffix == ".tsv" else ","
        with path.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle, delimiter=delimiter)
            field = next(
                (
                    name
                    for name in ("peptide", "pep", "candidate")
                    if name in (reader.fieldnames or [])
                ),
                None,
            )
            if field is None:
                raise ValueError(f"candidate file {path} needs peptide/pep/candidate column")
            values = [row[field] for row in reader]
    else:
        values = [line.strip() for line in path.read_text(encoding="utf-8").splitlines()]
    if not isinstance(values, (list, tuple, np.ndarray)):
        raise ValueError(f"candidate file {path} must contain a sequence")
    normalized: list[str] = []
    for value in values:
        if isinstance(value, Mapping):
            value = value.get("peptide", value.get("pep", value.get("candidate")))
        if value is not None and str(value).strip():
            normalized.append(str(value).strip())
    candidates = tuple(normalized)
    if not candidates:
        raise ValueError(f"candidate file is empty: {path}")
    if len(set(candidates)) != len(candidates):
        raise ValueError("candidate peptides must be unique")
    return candidates


def load_rank_validation(
    query_path: Path,
    candidate_path: Path,
    *,
    expected_queries: int | None = None,
    expected_candidates: int | None = None,
) -> RankValidationData:
    """Load and validate a fixed retrieval frame without changing train splits."""

    queries = _read_queries(Path(query_path))
    candidates = _read_candidates(Path(candidate_path))
    if expected_queries is not None and len(queries) != expected_queries:
        raise ValueError(
            f"expected {expected_queries} rank queries, got {len(queries)} from {query_path}"
        )
    if expected_candidates is not None and len(candidates) != expected_candidates:
        raise ValueError(
            f"expected {expected_candidates} candidates, got {len(candidates)} from {candidate_path}"
        )
    candidate_set = set(candidates)
    missing = sorted({query.target_peptide for query in queries} - candidate_set)
    if missing:
        raise ValueError(
            f"{len(missing)} target peptides are absent from the fixed candidate list; "
            f"first examples: {missing[:5]}"
        )
    query_path = Path(query_path).expanduser().resolve()
    candidate_path = Path(candidate_path).expanduser().resolve()
    return RankValidationData(
        queries=queries,
        candidates=candidates,
        query_path=str(query_path),
        candidate_path=str(candidate_path),
    )


def _autocast(config: Any, device: torch.device):
    precision = getattr(config, "precision", None)
    if str(getattr(precision, "value", precision)) == "bf16" and device.type == "cuda":
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return nullcontext()


def score_rank_validation(
    model: torch.nn.Module,
    tokenizer: Any,
    data: RankValidationData,
    *,
    model_id: str,
    plm_input: str,
    contract: InputContract,
    config: Any,
    device: torch.device,
    batch_size: int,
    epoch: int | None = None,
) -> dict[str, Any]:
    """Score every query against every candidate and return exact target ranks.

    Within this invocation only, reuse the candidate score/order vector for
    queries with the same complete ``(query.ab, query.hla)`` strings.  The
    target peptide remains query-specific, so caching cannot change query
    count, order, or target ranks; no cache state crosses epochs or models.
    """

    if batch_size < 1:
        raise ValueError("rank validation batch_size must be positive")
    if contract.hla_max_len != 34:
        raise ValueError("rank validation requires the 34-aa HLA pseudo-sequence input contract")
    model.eval()
    rows: list[dict[str, Any]] = []
    candidates = data.candidates
    score_cache: dict[tuple[str, str], tuple[list[float], list[int]]] = {}
    with torch.inference_mode():
        for query in data.queries:
            cache_key = (query.ab, query.hla)
            cached = score_cache.get(cache_key)
            if cached is None:
                scores: list[float] = []
                for start in range(0, len(candidates), batch_size):
                    peptides = candidates[start : start + batch_size]
                    tcr_side: list[str] = []
                    pmhc_side: list[str] = []
                    for peptide in peptides:
                        tcr, pmhc = pad_record(
                            {"pep": peptide, "hla": query.hla, "ab": query.ab}, contract
                        )
                        tcr_side.append(tcr)
                        pmhc_side.append(pmhc)
                    tokens = encode_batch(
                        tokenizer,
                        tcr_side,
                        pmhc_side,
                        model_id=model_id,
                        plm_input=plm_input,
                        device=device,
                    )
                    with _autocast(config, device):
                        logits = model(tokens)
                    scores.extend(torch.softmax(logits.float(), dim=1)[:, 1].cpu().tolist())
                if len(scores) != len(candidates):
                    raise RuntimeError("rank validation produced an incomplete score vector")
                if not np.isfinite(np.asarray(scores, dtype=float)).all():
                    raise FloatingPointError(
                        f"rank validation produced non-finite scores for query {query.query_id}"
                    )
                order = sorted(
                    range(len(candidates)), key=lambda index: (-scores[index], candidates[index])
                )
                score_cache[cache_key] = (scores, order)
            else:
                scores, order = cached
            target_index = candidates.index(query.target_peptide)
            rank = order.index(target_index) + 1
            rows.append(
                {
                    "query_id": query.query_id,
                    "target_peptide": query.target_peptide,
                    "rank": rank,
                    "target_score": float(scores[target_index]),
                    "n_candidates": len(candidates),
                    "top1": rank <= 1,
                    "top10": rank <= 10,
                    "top100": rank <= 100,
                    "top1000": rank <= 1000,
                }
            )
    ranks = np.asarray([row["rank"] for row in rows], dtype=float)
    result: dict[str, Any] = {
        "epoch": epoch,
        "n_queries": int(len(rows)),
        "n_candidates": int(len(candidates)),
        "recall_at_1": float(np.mean(ranks <= 1)),
        "recall_at_10": float(np.mean(ranks <= 10)),
        "recall_at_100": float(np.mean(ranks <= 100)),
        "recall_at_1000": float(np.mean(ranks <= 1000)),
        "mrr": float(np.mean(1.0 / ranks)),
        "median_rank": float(np.median(ranks)),
        "mean_rank": float(np.mean(ranks)),
        "rank_q25": float(np.percentile(ranks, 25)),
        "rank_q75": float(np.percentile(ranks, 75)),
        "score_semantics": "softmax class-1 probability; ranking only, not calibrated binding probability",
        "tie_break": "descending score, then peptide lexicographic order",
        "queries": rows,
    }
    return result
