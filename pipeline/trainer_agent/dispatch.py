"""Typed dispatcher mapping structured TrainerAgent requests onto the Agentic-TPH Trainer CLI.

Validates model backbones, MHC domain compositions, and sequence-window contracts
(`hla_max_len = 34`; `pep_max_len = 30` when class II domains are included, else `13`),
renders deterministic argv vectors for `scripts/run_trainer_native.py` (`train` / `eval`),
estimates GPU card-hour budgets, and executes subprocesses only when explicitly authorized.
"""

from __future__ import annotations

import json
import math
import os
import statistics
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from core_engine.trainer.catalog import MODEL_CATALOG
from pipeline.workspace.store import atomic_write_json


CANONICAL_PAN_DOMAINS = ("human_I", "human_II", "nonhuman_I", "nonhuman_II")
CANONICAL_PAN_COMPOSITIONS = (
    "human_I",
    "human_II",
    "nonhuman_I",
    "nonhuman_II",
    "human_I+human_II",
    "human_I+nonhuman_I",
    "human_I+nonhuman_II",
    "human_II+nonhuman_I",
    "human_II+nonhuman_II",
    "nonhuman_I+nonhuman_II",
    "human_I+human_II+nonhuman_I+nonhuman_II",
)
SEQUENCE_LEVELS = ("1", "2", "3", "4")


def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def peptide_window_for_domains(domains: Sequence[str]) -> int:
    for dom in domains:
        if dom in {"human_II", "nonhuman_II"} or "II" in dom.split("_"):
            return 30
    return 13


def _normalize_level(raw: Any) -> str:
    val = str(raw or "3").strip().upper()
    roman_map = {"I": "1", "II": "2", "III": "3", "IV": "4"}
    norm = roman_map.get(val, val)
    if norm not in SEQUENCE_LEVELS:
        raise ValueError(f"unsupported sequence level {raw!r}; allowed={SEQUENCE_LEVELS}")
    return norm


def _resolve_involved_domains(params: Mapping[str, Any]) -> tuple[list[str], list[str]]:
    raw_comps = params.get("compositions")
    if raw_comps:
        compositions = [str(c).strip() for c in raw_comps if str(c).strip()]
    elif params.get("domains"):
        doms = [str(d).strip() for d in params["domains"] if str(d).strip()]
        invalid_d = [d for d in doms if d not in CANONICAL_PAN_DOMAINS]
        if invalid_d:
            raise ValueError(f"invalid MHC domains {invalid_d}; allowed={CANONICAL_PAN_DOMAINS}")
        compositions = ["+".join(doms)] if "+".join(doms) in CANONICAL_PAN_COMPOSITIONS else doms
    else:
        compositions = ["human_I+human_II+nonhuman_I+nonhuman_II"]

    invalid_comp = [
        c
        for c in compositions
        if c not in CANONICAL_PAN_COMPOSITIONS and c not in CANONICAL_PAN_DOMAINS
    ]
    if invalid_comp:
        raise ValueError(
            f"invalid MHC domain compositions {invalid_comp}; allowed={CANONICAL_PAN_COMPOSITIONS}"
        )
    involved = sorted({d for comp in compositions for d in comp.split("+")})
    return compositions, involved


def build_trainer_job_argv(
    *,
    job_type: str,
    params: Mapping[str, Any],
    dispatch_mode: str = "validate_and_plan",
) -> tuple[list[str], dict[str, Any]]:
    """Validate structured Trainer job parameters and construct exact CLI argv."""
    root = repo_root()
    py = sys.executable
    model_id = str(params.get("model_id") or "esm2-150M")
    if model_id not in MODEL_CATALOG:
        raise ValueError(f"model_id {model_id!r} not in MODEL_CATALOG: {sorted(MODEL_CATALOG)}")
    precision = str(params.get("precision") or "bf16")
    if precision not in {"fp32", "tf32", "bf16"}:
        raise ValueError(f"unsupported precision: {precision!r}")

    level = _normalize_level(params.get("level"))
    compositions, involved_domains = _resolve_involved_domains(params)
    pep_window = int(params.get("pep_max_len") or peptide_window_for_domains(involved_domains))
    script = root / "scripts" / "run_trainer_native.py"

    if job_type == "capabilities":
        argv = [
            py,
            "-c",
            (
                "import json; "
                "from core_engine.trainer.catalog import MODEL_CATALOG; "
                "print(json.dumps({'models': sorted(MODEL_CATALOG), 'hla_max_len': 34}))"
            ),
        ]
        meta = {
            "job_type": job_type,
            "supported_models": sorted(MODEL_CATALOG),
            "canonical_compositions": list(CANONICAL_PAN_COMPOSITIONS),
            "hla_max_len": 34,
            "estimated_gpu_hours": 0.0,
        }
        return argv, meta

    if job_type == "native_train":
        data_dir = Path(str(params.get("data_dir") or "./data/workspace")).expanduser().resolve()
        asset_root = (
            Path(str(params.get("asset_root") or "./data/trainer_assets")).expanduser().resolve()
        )
        output_dir = (
            Path(str(params.get("output_root") or "./runs/trainer_native")).expanduser().resolve()
        )
        batch_size = int(params.get("batch_size") or 32)
        lr = float(params.get("learning_rate") or 8e-5)
        epochs = int(params.get("epochs") or 100)
        early_stop = int(params.get("early_stop") or 4)
        seed = int(params.get("seed") or 42)

        argv = [
            py,
            str(script),
            "train",
            "--data-dir",
            str(data_dir),
            "--asset-root",
            str(asset_root),
            "--output-dir",
            str(output_dir),
            "--model-id",
            model_id,
            "--level",
            level,
            "--precision",
            precision,
            "--pep-max-len",
            str(pep_window),
            "--hla-max-len",
            "34",
            "--batch-size",
            str(batch_size),
            "--learning-rate",
            str(lr),
            "--epochs",
            str(epochs),
            "--early-stop",
            str(early_stop),
            "--seed",
            str(seed),
        ]
        if params.get("device"):
            argv.extend(["--device", str(params["device"])])
        if params.get("eval_batch_size"):
            argv.extend(["--eval-batch-size", str(int(params["eval_batch_size"]))])
        if params.get("tcr_max_len"):
            argv.extend(["--tcr-max-len", str(int(params["tcr_max_len"]))])
        if params.get("num_workers") is not None:
            argv.extend(["--num-workers", str(int(params["num_workers"]))])
        if params.get("negatives_per_positive"):
            argv.extend(["--negatives-per-positive", str(int(params["negatives_per_positive"]))])
        if params.get("gradient_accumulation_steps"):
            argv.extend(
                ["--gradient-accumulation-steps", str(int(params["gradient_accumulation_steps"]))]
            )
        if params.get("finetune") is False:
            argv.append("--no-finetune")
        if params.get("rand_neg") is False:
            argv.append("--no-rand-neg")
        if params.get("fixed_validation"):
            argv.append("--fixed-validation")
        if params.get("class_weighted"):
            argv.append("--class-weighted")
        if params.get("warm_start"):
            argv.extend(
                ["--warm-start", str(Path(str(params["warm_start"])).expanduser().resolve())]
            )
        if params.get("resume_checkpoint"):
            argv.extend(
                [
                    "--resume-checkpoint",
                    str(Path(str(params["resume_checkpoint"])).expanduser().resolve()),
                ]
            )
        neg_bl = params.get("negative_blacklist")
        if not neg_bl:
            for candidate_bl in (
                data_dir / "negative_blacklist_corpus.csv",
                data_dir.parent / "negative_blacklist_corpus.csv",
            ):
                if candidate_bl.is_file():
                    neg_bl = candidate_bl
                    break
        if neg_bl:
            argv.extend(
                [
                    "--negative-blacklist",
                    str(Path(str(neg_bl)).expanduser().resolve()),
                ]
            )

        est_gpu_hours = (
            0.0 if dispatch_mode == "validate_and_plan" else (2.4 if level == "4" else 0.9)
        )
        meta = {
            "job_type": job_type,
            "script": str(script.relative_to(root)),
            "model_id": model_id,
            "level": level,
            "compositions": compositions,
            "involved_domains": involved_domains,
            "effective_peptide_window": pep_window,
            "hla_max_len": 34,
            "seed": seed,
            "estimated_gpu_hours": est_gpu_hours,
        }
        return argv, meta

    if job_type == "native_eval":
        if not params.get("checkpoint"):
            raise ValueError("native_eval requires checkpoint")
        checkpoint = Path(str(params["checkpoint"])).expanduser().resolve()
        asset_root = (
            Path(str(params.get("asset_root") or "./data/trainer_assets")).expanduser().resolve()
        )
        if not params.get("test_csv") and not params.get("data_dir"):
            raise ValueError("native_eval requires either test_csv or data_dir")

        argv = [
            py,
            str(script),
            "eval",
            "--asset-root",
            str(asset_root),
            "--checkpoint",
            str(checkpoint),
            "--model-id",
            model_id,
            "--level",
            level,
            "--precision",
            precision,
            "--pep-max-len",
            str(pep_window),
            "--hla-max-len",
            "34",
        ]
        if params.get("test_csv"):
            argv.extend(["--test-csv", str(Path(str(params["test_csv"])).expanduser().resolve())])
        if params.get("data_dir"):
            argv.extend(["--data-dir", str(Path(str(params["data_dir"])).expanduser().resolve())])
        if params.get("output_json"):
            argv.extend(
                ["--output-json", str(Path(str(params["output_json"])).expanduser().resolve())]
            )
        if params.get("device"):
            argv.extend(["--device", str(params["device"])])
        if params.get("batch_size"):
            argv.extend(["--batch-size", str(int(params["batch_size"]))])
        if params.get("eval_batch_size"):
            argv.extend(["--eval-batch-size", str(int(params["eval_batch_size"]))])
        if params.get("tcr_max_len"):
            argv.extend(["--tcr-max-len", str(int(params["tcr_max_len"]))])
        if params.get("num_workers") is not None:
            argv.extend(["--num-workers", str(int(params["num_workers"]))])
        if params.get("splits"):
            argv.extend(["--splits", *[str(s) for s in params["splits"]]])
        if params.get("rounds"):
            argv.extend(["--rounds", str(int(params["rounds"]))])
        if params.get("redraw_negatives"):
            argv.append("--redraw-negatives")

        meta = {
            "job_type": job_type,
            "script": str(script.relative_to(root)),
            "model_id": model_id,
            "level": level,
            "involved_domains": involved_domains,
            "effective_peptide_window": pep_window,
            "hla_max_len": 34,
            "estimated_gpu_hours": 0.05,
        }
        return argv, meta

    if job_type == "embed_pmhc":
        if not params.get("targets_path"):
            raise ValueError("embed_pmhc requires targets_path")
        targets_p = Path(str(params["targets_path"])).expanduser().resolve()
        asset_root = (
            Path(str(params.get("asset_root") or "./data/trainer_assets")).expanduser().resolve()
        )
        out_npz = (
            Path(str(params.get("output_npz") or "./runs/trainer_native/pmhc_embeddings.npz"))
            .expanduser()
            .resolve()
        )
        layer = int(params.get("layer") or 30)
        argv = [
            py,
            str(script),
            "embed-pmhc",
            "--targets",
            str(targets_p),
            "--asset-root",
            str(asset_root),
            "--model-id",
            model_id,
            "--layer",
            str(layer),
            "--output-npz",
            str(out_npz),
        ]
        if params.get("checkpoint"):
            argv.extend(
                ["--checkpoint", str(Path(str(params["checkpoint"])).expanduser().resolve())]
            )
        if params.get("device"):
            argv.extend(["--device", str(params["device"])])
        return argv, {
            "job_type": job_type,
            "script": str(script.relative_to(root)),
            "model_id": model_id,
            "layer": layer,
            "output_npz": str(out_npz),
            "estimated_gpu_hours": 0.02,
        }

    if job_type == "rank_tcrs":
        if (
            not params.get("targets_path")
            or not params.get("tcr_pool_path")
            or not params.get("checkpoint")
        ):
            raise ValueError("rank_tcrs requires targets_path, tcr_pool_path, and checkpoint")
        argv = [
            py,
            str(script),
            "rank-tcrs",
            "--targets",
            str(Path(str(params["targets_path"])).expanduser().resolve()),
            "--tcr-pool",
            str(Path(str(params["tcr_pool_path"])).expanduser().resolve()),
            "--asset-root",
            str(
                Path(str(params.get("asset_root") or "./data/trainer_assets"))
                .expanduser()
                .resolve()
            ),
            "--checkpoint",
            str(Path(str(params["checkpoint"])).expanduser().resolve()),
            "--top-k",
            str(int(params.get("top_k") or 3)),
            "--output-jsonl",
            str(
                Path(str(params.get("output_jsonl") or "./runs/trainer_native/tcr_rankings.jsonl"))
                .expanduser()
                .resolve()
            ),
        ]
        if params.get("device"):
            argv.extend(["--device", str(params["device"])])
        return argv, {
            "job_type": job_type,
            "script": str(script.relative_to(root)),
            "model_id": model_id,
            "top_k": int(params.get("top_k") or 3),
            "estimated_gpu_hours": 0.05,
        }

    raise ValueError(
        f"unsupported Trainer job_type {job_type!r}; choose from capabilities, native_train, native_eval, embed_pmhc, rank_tcrs"
    )


def execute_validated_argv(
    argv: Sequence[str],
    *,
    timeout_seconds: int = 300,
    cwd: Path | None = None,
) -> dict[str, Any]:
    work_dir = cwd or repo_root()
    env = dict(os.environ)
    env.setdefault("PYTHONUNBUFFERED", "1")
    t0 = time.monotonic()
    completed = subprocess.run(
        list(argv),
        cwd=str(work_dir),
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout_seconds,
        check=False,
    )
    elapsed = round(time.monotonic() - t0, 3)
    return {
        "returncode": int(completed.returncode),
        "elapsed_seconds": elapsed,
        "stdout_tail": (completed.stdout or "")[-4000:],
        "stderr_tail": (completed.stderr or "")[-4000:],
    }


def _mean_sd(values: Sequence[float]) -> dict[str, Any]:
    clean = [float(v) for v in values if v is not None and not math.isnan(float(v))]
    if not clean:
        return {"mean": None, "sd": None, "n_seeds": 0}
    mean_val = statistics.fmean(clean)
    sd_val = statistics.stdev(clean) if len(clean) >= 2 else 0.0
    return {"mean": round(mean_val, 4), "sd": round(sd_val, 4), "n_seeds": len(clean)}


def aggregate_experiment_evaluations(experiment_root: Path) -> dict[str, Any]:
    """Scan evaluation.json files under a Trainer output root and summarize metrics."""
    eval_files = sorted(experiment_root.rglob("evaluation.json"))
    if not eval_files:
        return {
            "status": "empty",
            "experiment_root": str(experiment_root),
            "evaluation_file_count": 0,
        }

    grouped_auroc: dict[tuple[str, str, str], list[float]] = {}
    grouped_mcc: dict[tuple[str, str, str], list[float]] = {}
    checkpoints: list[str] = []
    seeds_seen: set[int] = set()
    models_seen: set[str] = set()

    for ev_path in eval_files:
        try:
            payload = json.loads(ev_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(payload, dict):
            continue
        combo = str(
            payload.get("combination")
            or payload.get("corpus")
            or payload.get("cell")
            or ev_path.parent.name
        )
        if payload.get("seed") is not None:
            seeds_seen.add(int(payload["seed"]))
        if payload.get("model_id"):
            models_seen.add(str(payload["model_id"]))
        if payload.get("checkpoint"):
            checkpoints.append(str(payload["checkpoint"]))

        metrics = payload.get("metrics")
        if isinstance(metrics, Mapping):
            for domain_or_cohort, split_map in metrics.items():
                if not isinstance(split_map, Mapping):
                    continue
                for split_label, detail in split_map.items():
                    if not isinstance(detail, Mapping):
                        continue
                    splits_inner = detail.get("splits")
                    if isinstance(splits_inner, Mapping) and splits_inner:
                        first_split = next(iter(splits_inner.values()))
                        rounds = (
                            first_split.get("rounds") if isinstance(first_split, Mapping) else None
                        )
                        if isinstance(rounds, list) and rounds and isinstance(rounds[0], Mapping):
                            r0 = rounds[0]
                            if r0.get("roc_auc") is not None:
                                grouped_auroc.setdefault(
                                    (combo, str(domain_or_cohort), str(split_label)), []
                                ).append(float(r0["roc_auc"]))
                            if r0.get("mcc") is not None:
                                grouped_mcc.setdefault(
                                    (combo, str(domain_or_cohort), str(split_label)), []
                                ).append(float(r0["mcc"]))

    summary_rows: list[dict[str, Any]] = []
    single_domain_baseline: dict[tuple[str, str], float] = {}
    for (combo, dom, split_label), vals in sorted(grouped_auroc.items()):
        stat = _mean_sd(vals)
        if combo == dom and stat["mean"] is not None:
            single_domain_baseline[(dom, split_label)] = float(stat["mean"])
        summary_rows.append(
            {
                "composition": combo,
                "target_domain": dom,
                "split": split_label,
                "auroc": stat,
                "mcc": _mean_sd(grouped_mcc.get((combo, dom, split_label), [])),
            }
        )

    for row in summary_rows:
        base = single_domain_baseline.get((row["target_domain"], row["split"]))
        mean_val = row["auroc"]["mean"]
        if base is not None and mean_val is not None:
            row["delta_auroc_vs_single_domain"] = round(float(mean_val) - base, 4)

    best_by_domain_split: dict[str, dict[str, Any]] = {}
    for row in summary_rows:
        mean_val = row["auroc"]["mean"]
        if mean_val is None:
            continue
        key = f"{row['target_domain']}::{row['split']}"
        prev = best_by_domain_split.get(key)
        if prev is None or float(mean_val) > float(prev["mean_auroc"]):
            best_by_domain_split[key] = {
                "best_composition": row["composition"],
                "mean_auroc": mean_val,
                "sd_auroc": row["auroc"]["sd"],
                "n_seeds": row["auroc"]["n_seeds"],
                "delta_vs_single_domain": row.get("delta_auroc_vs_single_domain"),
            }

    return {
        "status": "ok",
        "experiment_root": str(experiment_root),
        "evaluation_file_count": len(eval_files),
        "models_seen": sorted(models_seen),
        "seeds_seen": sorted(seeds_seen),
        "checkpoint_count": len(set(checkpoints)),
        "sample_checkpoints": sorted(set(checkpoints))[:6],
        "best_by_domain_and_split": best_by_domain_split,
        "summary_row_count": len(summary_rows),
        "summary_rows": summary_rows[:60],
    }


def write_dispatch_manifest(run_root: Path, index: int, record: Mapping[str, Any]) -> Path:
    path = run_root / "dispatches" / f"dispatch_{index:04d}.json"
    atomic_write_json(path, record)
    return path
