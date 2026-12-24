"""Shared Level III / IV exact edit-distance shell campaign runner."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time
from typing import Any, Callable, Sequence

from core_engine.io import atomic_write_json, atomic_write_text, directory_lock
from core_engine.trainer.native.checkpoints import normalize_state_dict, resolve_checkpoint

DEFAULT_CODE_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True, slots=True)
class DistanceShellConfig:
    """Immutable specification for a Level III or Level IV distance-shell campaign."""

    campaign_id: str
    protocol_version: str
    group_name: str
    level: str  # "3" or "4"
    level_roman: str  # "III" or "IV"
    workspace_specs: tuple[tuple[str, str, str], ...]
    seeds: tuple[int, ...]
    batch_size: int
    tcr_max_len: int
    grad_accum: int
    default_root: Path
    include_pure_natural: bool = False
    use_janitor: bool = False
    save_last_checkpoint: bool = False
    supports_retry: bool = False


@dataclass(frozen=True, slots=True)
class RuntimePaths:
    """Resolved absolute paths for one runner invocation (zero module globals)."""

    root: Path
    code_root: Path
    python_bin: Path
    asset_root: Path
    workspaces_root: Path
    runs_root: Path
    site_packages: Path | None = None

    def ws_path(self, cell: dict[str, Any]) -> Path:
        return self.workspaces_root / f"{cell['corpus']}-level{cell['level']}-{cell['target']}"

    def data_path(self, cell: dict[str, Any], level: str) -> Path:
        return self.ws_path(cell) / f"level{level}"

    def ensure_import_paths(self) -> None:
        if self.site_packages is not None and str(self.site_packages) not in sys.path:
            sys.path.insert(0, str(self.site_packages))
        if str(self.code_root) not in sys.path:
            sys.path.insert(0, str(self.code_root))

    def pythonpath_env(self) -> str:
        # Always keep repo source root ahead of site-packages.
        parts = [str(self.code_root)]
        if self.site_packages is not None:
            parts.append(str(self.site_packages))
        return ":".join(parts)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _status_counts(cells: list[dict[str, Any]]) -> dict[str, int]:
    return dict(sorted(Counter(c.get("status", "unknown") for c in cells).items()))


def make_cells(cfg: DistanceShellConfig) -> list[dict[str, Any]]:
    cells = [
        {
            "id": f"{corpus}-level{level}-{target}-seed{seed}",
            "group": cfg.group_name,
            "corpus": corpus,
            "level": level,
            "target": target,
            "seed": seed,
            "status": "waiting_prepare",
        }
        for seed in cfg.seeds
        for corpus, level, target in cfg.workspace_specs
    ]
    return cells


def load_manifest(paths: RuntimePaths) -> dict[str, Any]:
    p = paths.root / "campaign.json"
    if not p.is_file():
        raise FileNotFoundError(f"campaign not initialized: {p}")
    return _read_json(p)


def mutate_manifest(paths: RuntimePaths, fn: Callable[[dict[str, Any]], None]) -> dict[str, Any]:
    with directory_lock(paths.root / ".campaign.lockdir"):
        data = load_manifest(paths)
        fn(data)
        data["summary"] = _status_counts(data["cells"])
        data["updated_at"] = _now()
        atomic_write_json(paths.root / "campaign.json", data, sort_keys=False)
        return data


def init_campaign(cfg: DistanceShellConfig, paths: RuntimePaths) -> int:
    version_path = paths.root / "data_version.json"
    if not version_path.is_file():
        raise FileNotFoundError(f"verified data_version.json missing: {version_path}")
    version_data = _read_json(version_path)
    if version_data.get("campaign") != cfg.campaign_id:
        raise ValueError("unexpected campaign in data_version.json")
    cells = make_cells(cfg)
    payload = {
        "campaign": cfg.campaign_id,
        "protocol_version": cfg.protocol_version,
        "created_at": _now(),
        "status": "waiting_prepare",
        "planned_cells": len(cells),
        "planned_workspaces": len(cfg.workspace_specs),
        "world_size": 4,
        "seeds": list(cfg.seeds),
        "split_seed": 42,
        "training": {
            "model_id": "esm2-150M",
            "precision": "bf16",
            "learning_rate": 8e-5,
            "epochs": 100,
            "early_stop": 4,
            "effective_global_positive_batch": cfg.batch_size * cfg.grad_accum * 4,
            "per_rank_batch": cfg.batch_size,
            "gradient_accumulation": cfg.grad_accum,
            "num_workers_per_rank": 2,
        },
        "runtime": {
            "code": str(paths.code_root),
            "python": str(paths.python_bin),
            "assets": str(paths.asset_root),
        },
        "data_version": version_data,
        "cells": cells,
        "summary": _status_counts(cells),
    }
    paths.runs_root.mkdir(parents=True, exist_ok=True)
    atomic_write_json(paths.root / "campaign.json", payload, sort_keys=False)
    print(json.dumps(payload["summary"], indent=2))
    return 0


def validate_workspace(
    cfg: DistanceShellConfig, paths: RuntimePaths, cell: dict[str, Any]
) -> dict[str, Any]:
    paths.ensure_import_paths()
    import pandas as pd
    from exp.trainer.data.pair_identity import potential_pair_keys

    base = paths.ws_path(cell)
    data_dir = paths.data_path(cell, cfg.level)
    report = base / "workspace_report.json"
    files = {name: data_dir / f"{name}_data_fold0.csv" for name in ("train", "valid", "test")}
    if not report.is_file() or not all(p.is_file() for p in files.values()):
        raise FileNotFoundError(f"missing files in {base}")
    rep = _read_json(report)
    frames = {k: pd.read_csv(p, dtype=str, keep_default_na=False) for k, p in files.items()}
    for split in ("train", "valid"):
        if len(frames[split]) != int(rep[f"{split}_rows"]):
            raise ValueError(f"{cell['id']}: {split} row count mismatch")
        if not frames[split]["label"].astype(str).eq("1").all():
            raise ValueError(f"{cell['id']}: non-positive row in {split}")
    groups = {k: set(potential_pair_keys(v)) for k, v in frames.items()}
    overlaps = {
        "train_valid": len(groups["train"] & groups["valid"]),
        "train_test": len(groups["train"] & groups["test"]),
        "valid_test": len(groups["valid"] & groups["test"]),
    }
    if any(overlaps.values()):
        raise ValueError(f"{cell['id']}: pair overlap {overlaps}")
    digest = _sha256_file(files["test"])
    source_bm = (
        paths.workspaces_root
        / "targets"
        / f"level{cfg.level_roman}"
        / f"benchmark_{cell['target']}.csv"
    )
    if _sha256_file(source_bm) != rep.get("fixed_test_sha256"):
        raise ValueError(f"{cell['id']}: test sha256 mismatch")
    return {
        "test_sha256": digest,
        "rows": {k: len(v) for k, v in frames.items()},
        "pair_group_overlaps": overlaps,
        "min_d_to_own_train_hist": rep.get("test_peptides_min_d_to_own_train_hist"),
        "workspace": str(base),
    }


def preflight_campaign(cfg: DistanceShellConfig, paths: RuntimePaths) -> int:
    manifest_data = load_manifest(paths)
    unique: dict[str, dict[str, Any]] = {}
    for cell in manifest_data["cells"]:
        wid = f"{cell['corpus']}-level{cell['level']}-{cell['target']}"
        if wid not in unique:
            unique[wid] = validate_workspace(cfg, paths, cell)
    if len(unique) != len(cfg.workspace_specs):
        raise ValueError(f"expected {len(cfg.workspace_specs)} workspaces, found {len(unique)}")

    def _update(m: dict[str, Any]) -> None:
        for cell in m["cells"]:
            if cell["status"] == "waiting_prepare":
                cell["status"] = "pending"
        m["status"] = "ready"
        m["ready_workspaces"] = sorted(unique)
        m["ready_cell_count"] = len(m["cells"])

    atomic_write_json(
        paths.root / "preflight.json",
        {"checked_at": _now(), "status": "passed", "ready_workspaces": unique},
        sort_keys=False,
    )
    mutate_manifest(paths, _update)
    print(
        json.dumps(
            {
                "status": "passed",
                "workspaces": len(unique),
                "ready_cells": len(manifest_data["cells"]),
            },
            indent=2,
        )
    )
    return 0


def sanitize_epochs_jsonl(target_dir: Path) -> None:
    hp = target_dir / "epochs.jsonl"
    if not hp.is_file():
        return
    by_ep: dict[int, dict[str, Any]] = {}
    for line in hp.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
            ep = int(obj["epoch"])
            if ep >= 1:
                by_ep[ep] = obj
        except Exception:
            continue
    clean: list[dict[str, Any]] = []
    ep = 1
    while ep in by_ep:
        clean.append(by_ep[ep])
        ep += 1
    text = "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in clean)
    atomic_write_text(hp, text)


def _janitor_loop(ckpt_dir: Path, stop_evt: threading.Event) -> None:
    while not stop_evt.wait(20.0):
        try:
            for tmp_p in ckpt_dir.glob("*.tmp*"):
                if time.time() - tmp_p.stat().st_mtime > 180.0:
                    tmp_p.unlink(missing_ok=True)
            ep_pts = sorted(
                (p for p in ckpt_dir.glob("esm2-150M_fold0_epoch*.pt") if p.is_file()),
                key=lambda x: x.stat().st_mtime,
            )
            best_target = None
            bp = ckpt_dir / "best.pt"
            if bp.is_file():
                try:
                    best_target = bp.resolve()
                except OSError:
                    pass
            for p in ep_pts[:-1]:
                try:
                    if best_target is None or p.resolve() != best_target:
                        p.unlink(missing_ok=True)
                except OSError:
                    pass
        except OSError:
            pass


def calc_metrics(df_sub: Any, pr_sub: Any) -> dict[str, Any]:
    import numpy as np
    from sklearn.metrics import auc, average_precision_score, precision_recall_curve, roc_auc_score

    n = int(len(df_sub))
    if n == 0:
        return {
            "rows": 0,
            "positives": 0,
            "negatives": 0,
            "peptides": 0,
            "auroc": None,
            "auprc_trapz": None,
            "ap": None,
            "macro_peptide_auroc": None,
        }
    y = df_sub["label"].astype(int).to_numpy()
    pos = int(y.sum())
    neg = n - pos
    peps_u = sorted(set(df_sub["pep"].astype(str)))
    if pos == 0 or neg == 0:
        return {
            "rows": n,
            "positives": pos,
            "negatives": neg,
            "peptides": len(peps_u),
            "auroc": None,
            "auprc_trapz": None,
            "ap": None,
            "macro_peptide_auroc": None,
        }
    prec, rec, _ = precision_recall_curve(y, pr_sub)
    per_p = []
    peps_arr = df_sub["pep"].astype(str).to_numpy()
    for p in peps_u:
        m = peps_arr == p
        if len(np.unique(y[m])) >= 2:
            per_p.append(float(roc_auc_score(y[m], pr_sub[m])))
    return {
        "rows": n,
        "positives": pos,
        "negatives": neg,
        "peptides": len(peps_u),
        "evaluable_peptides": len(per_p),
        "auroc": float(roc_auc_score(y, pr_sub)),
        "auprc_trapz": float(auc(rec, prec)),
        "ap": float(average_precision_score(y, pr_sub)),
        "macro_peptide_auroc": float(np.mean(per_p)) if per_p else None,
    }


def run_extended_evaluation(
    cfg: DistanceShellConfig,
    paths: RuntimePaths,
    cell: dict[str, Any],
    best_ckpt: Path,
    run_dir: Path,
) -> dict[str, Any]:
    paths.ensure_import_paths()
    import numpy as np
    import pandas as pd
    import torch
    from core_engine.trainer.native.loop import load_checkpoint
    from core_engine.trainer.native.models import build_model, load_tokenizer

    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    tok_res = load_tokenizer("esm2-150M", paths.asset_root)
    tokenizer = tok_res[0] if isinstance(tok_res, tuple) else tok_res
    payload = load_checkpoint(best_ckpt, map_location=dev)
    model = build_model(
        payload.get("model_id", "esm2-150M"),
        paths.asset_root,
        head_type=payload.get("head_type", "3MLP"),
        plm_output=payload.get("plm_output", "cls"),
        finetune=payload.get("finetune", True),
    ).to(dev)
    model.load_state_dict(normalize_state_dict(payload), strict=True)
    model.eval()

    pep_w = int(payload.get("pep_max_len", 13))
    tcr_w = int(payload.get("tcr_max_len", cfg.tcr_max_len))
    hla_w = int(payload.get("hla_max_len", 34))

    table = np.full(128, -1, dtype=np.int64)
    cls_id = eos_id = None
    for residue in "ACDEFGHIKLMNPQRSTVWYX":
        ids = np.asarray(tokenizer.encode(residue, add_special_tokens=True), dtype=np.int64)
        if cls_id is None:
            cls_id, eos_id = int(ids[0]), int(ids[-1])
        table[ord(residue)] = int(ids[1])

    def encode_strings(strings: Sequence[str]) -> torch.Tensor:
        width = len(strings[0])
        raw = np.frombuffer("".join(strings).encode("ascii"), dtype=np.uint8)
        body = table[raw].reshape(len(strings), width)
        out = np.empty((len(strings), width + 2), dtype=np.int64)
        out[:, 0] = int(cls_id)
        out[:, -1] = int(eos_id)
        out[:, 1:-1] = body
        return torch.from_numpy(out)

    @torch.no_grad()
    def score_df(df: pd.DataFrame) -> np.ndarray:
        if df.empty:
            return np.empty(0, dtype=np.float32)
        strings = []
        for pep, hla, ab in zip(df["pep"], df["hla"], df["ab"]):
            ab_str = str(ab).strip().upper()
            a, b = ab_str.split("/", 1) if "/" in ab_str else (ab_str, "")
            pep_s = str(pep).strip().upper()
            hla_s = str(hla).strip().upper()
            if len(a) > tcr_w or len(b) > tcr_w or len(pep_s) > pep_w or len(hla_s) > hla_w:
                raise ValueError(
                    f"sequence exceeds model contract widths (tcr={tcr_w}, pep={pep_w}, hla={hla_w})"
                )
            strings.append(
                a.ljust(tcr_w, "X")
                + b.ljust(tcr_w, "X")
                + pep_s.ljust(pep_w, "X")
                + hla_s.ljust(hla_w, "X")
            )
        probs = np.empty(len(strings), dtype=np.float32)
        bs = (
            (256 if dev.type == "cuda" else 64)
            if cfg.level == "3"
            else (64 if dev.type == "cuda" else 16)
        )
        for s in range(0, len(strings), bs):
            e = min(len(strings), s + bs)
            toks = encode_strings(strings[s:e]).to(dev, non_blocking=True)
            with torch.autocast(
                device_type="cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")
            ):
                logits = model(toks).float()
            probs[s:e] = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
        return probs

    own_min_d = _read_json(paths.ws_path(cell) / "own_train_min_d.json")
    target_name = cell["target"]
    expected_d = 1 if target_name == "unseen26_d1" else 2
    tdir = paths.workspaces_root / "targets" / f"level{cfg.level_roman}"
    bal_root = paths.root / "balanced_eval"

    eval_files: dict[str, Path] = {
        "standard_full": tdir / f"benchmark_{target_name}.csv",
        "balanced_full_orig_subset": bal_root
        / f"full_{target_name}"
        / "feasible_hla_old_subset.csv",
        "balanced_full_degbal": bal_root / f"full_{target_name}" / "balanced.csv",
    }
    mut_peps: set[str] = set()
    eng_tcrs: set[str] = set()
    if cfg.include_pure_natural:
        prov = _read_json(paths.root / "provenance_sets.json")
        mut_peps = set(prov["mut_peps_only"])
        eng_tcrs = set(prov["phage_tcrs_only"]) | set(prov["mut_tcrs_only"])
        eval_files["standard_pure_natural"] = tdir / f"benchmark_pure_natural_{target_name}.csv"
        eval_files["balanced_pure_natural_orig_subset"] = (
            bal_root / f"pure_natural_{target_name}" / "feasible_hla_old_subset.csv"
        )
        eval_files["balanced_pure_natural_degbal"] = (
            bal_root / f"pure_natural_{target_name}" / "balanced.csv"
        )

    ext_out: dict[str, Any] = {
        "cell_id": cell["id"],
        "target": target_name,
        "expected_shell_d": expected_d,
        "benchmarks": {},
    }
    row_preds: dict[str, Any] = {"cell_id": cell["id"], "benchmarks": {}}

    for bkey, bpath in eval_files.items():
        if not bpath.is_file():
            continue
        df = pd.read_csv(bpath, dtype=str, keep_default_na=False)
        probs = score_df(df)
        peps_u = df["pep"].str.strip().str.upper()
        own_d_mask = peps_u.map(lambda p: own_min_d.get(p, 99) == expected_d)
        entry: dict[str, Any] = {
            "all": calc_metrics(df, probs),
            f"exact_own_d_eq_{expected_d}": calc_metrics(
                df[own_d_mask], probs[own_d_mask.to_numpy()]
            ),
        }
        if cfg.include_pure_natural:
            abs_u = df["ab"].str.strip().str.upper()
            nat_mask = (~peps_u.isin(mut_peps)) & (~abs_u.isin(eng_tcrs))
            mut_mask = peps_u.isin(mut_peps)
            own_d_nat_mask = own_d_mask & nat_mask
            entry["pure_natural_rows"] = calc_metrics(df[nat_mask], probs[nat_mask.to_numpy()])
            entry["synthetic_mutant_peps"] = calc_metrics(df[mut_mask], probs[mut_mask.to_numpy()])
            entry[f"exact_own_d_eq_{expected_d}_pure_natural"] = calc_metrics(
                df[own_d_nat_mask], probs[own_d_nat_mask.to_numpy()]
            )
        ext_out["benchmarks"][bkey] = entry
        row_preds["benchmarks"][bkey] = [round(float(x), 6) for x in probs]

    atomic_write_json(run_dir / "extended_evaluation.json", ext_out, sort_keys=False)
    with gzip.open(run_dir / "row_predictions.json.gz", "wt", encoding="utf-8") as gf:
        json.dump(row_preds, gf)
    return ext_out


def run_worker(
    cfg: DistanceShellConfig,
    paths: RuntimePaths,
    cell_id: str,
    worker_id: str,
    resume_ckpt: Path | None,
    *,
    min_early_stop_auroc: float | None = None,
    min_early_stop_epoch: int = 1,
    retry_auroc_threshold: float | None = None,
    max_retries: int = 0,
    delete_checkpoints: bool = False,
    allow_missing_balanced: bool = False,
) -> int:
    manifest_data = load_manifest(paths)
    cell = next((c for c in manifest_data["cells"] if c["id"] == cell_id), None)
    if cell is None:
        raise KeyError(f"unknown cell_id: {cell_id}")

    run_dir = paths.runs_root / cell_id
    ckpt_dir = run_dir / "checkpoints"
    if (
        (run_dir / "status.json").is_file()
        and (run_dir / "extended_evaluation.json").is_file()
        and (run_dir / "evaluation.json").is_file()
    ):
        st = _read_json(run_dir / "status.json")
        if st.get("status") == "completed":
            print(json.dumps({"event": "already_completed", "cell_id": cell_id}), flush=True)
            return 0

    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    sanitize_epochs_jsonl(run_dir)
    sanitize_epochs_jsonl(ckpt_dir)

    env = {
        **os.environ,
        "PYTHONPATH": paths.pythonpath_env(),
        "OMP_NUM_THREADS": "4",
        "TOKENIZERS_PARALLELISM": "false",
        "TORCH_NCCL_ASYNC_ERROR_HANDLING": "1",
    }
    master_port = str(29500 + (int(hashlib.sha256(cell_id.encode()).hexdigest()[:6], 16) % 1000))

    def _mark(status_val: str, **kw: Any) -> None:
        def _upd(m: dict[str, Any]) -> None:
            for item in m["cells"]:
                if item["id"] == cell_id:
                    item.update(status=status_val, worker_id=worker_id, updated_at=_now(), **kw)

        mutate_manifest(paths, _upd)

    def _resolve_completed_best(
        dirs: Sequence[Path], *, enforce_retry_threshold: bool
    ) -> Path | None:
        for d_cand in dirs:
            tr_p = d_cand / "training_result.json"
            if not tr_p.is_file():
                continue
            try:
                tr_obj = _read_json(tr_p)
            except Exception:
                continue
            if not isinstance(tr_obj, dict) or not (
                "best_checkpoint" in tr_obj or "epochs" in tr_obj
            ):
                continue
            if enforce_retry_threshold and cfg.supports_retry and retry_auroc_threshold is not None:
                try:
                    val_auroc = float(tr_obj.get("best_validation_auroc", float("nan")))
                except (TypeError, ValueError):
                    val_auroc = float("nan")
                if not math.isfinite(val_auroc) or val_auroc < retry_auroc_threshold:
                    return None
            best_raw = tr_obj.get("best_checkpoint")
            if best_raw is not None and str(best_raw).strip().lower() not in {"", "none", "null"}:
                cand_p = Path(str(best_raw)).expanduser()
                probes = (
                    (cand_p,)
                    if cand_p.is_absolute()
                    else (d_cand / cand_p, run_dir / cand_p, cand_p)
                )
                for probe in probes:
                    if probe.is_file() and probe.name != "last.pt":
                        return probe.resolve()
            best_pt_cand = d_cand / "best.pt"
            if best_pt_cand.is_file():
                return best_pt_cand.resolve()
        return None

    _mark("running", started_at=_now())
    t_start = time.time()
    search_dirs = (ckpt_dir, run_dir) if cfg.use_janitor else (run_dir, ckpt_dir)
    best_pt = _resolve_completed_best(search_dirs, enforce_retry_threshold=True)
    base_seed = int(cell["seed"])
    total_attempts = (
        1 + max(0, int(max_retries))
        if (cfg.supports_retry and retry_auroc_threshold is not None)
        else 1
    )

    if best_pt is None:
        for retry_idx in range(total_attempts):
            eff_seed = base_seed if retry_idx == 0 else (base_seed + retry_idx * 10007)
            seed_str = str(eff_seed)
            # Keep external --resume-if-present strictly read-only; all writes stay in this cell's dir.
            out_target_dir = ckpt_dir if cfg.use_janitor else run_dir
            sanitize_epochs_jsonl(out_target_dir)

            actual_resume: Path | None = None
            if retry_idx == 0:
                if resume_ckpt is not None and resume_ckpt.is_file():
                    actual_resume = resume_ckpt.expanduser().resolve()
                else:
                    for r_dir in search_dirs:
                        found_resume = resolve_checkpoint(r_dir, purpose="resume")
                        if found_resume is not None:
                            actual_resume = found_resume
                            break

            train_cmd = [
                str(paths.python_bin),
                "-m",
                "torch.distributed.run",
                "--standalone",
                "--nnodes=1",
                "--nproc_per_node=4",
                f"--master_port={master_port}",
                str(paths.code_root / "scripts/run_trainer_native.py"),
                "train",
                "--data-dir",
                str(paths.data_path(cell, cfg.level)),
                "--asset-root",
                str(paths.asset_root),
                "--model-id",
                "esm2-150M",
                "--level",
                cfg.level,
                "--batch-size",
                str(cfg.batch_size),
                "--pep-max-len",
                "13",
                "--tcr-max-len",
                str(cfg.tcr_max_len),
                "--hla-max-len",
                "34",
                "--seed",
                seed_str,
                "--negative-seed",
                seed_str,
                "--precision",
                "bf16",
                "--num-workers",
                "2",
                "--epochs",
                "100",
                "--learning-rate",
                "8e-5",
                "--early-stop",
                "4",
                "--gradient-accumulation-steps",
                str(cfg.grad_accum),
                "--distributed",
                "--nproc-per-node",
                "4",
                "--distributed-backend",
                "nccl",
                "--negative-blacklist",
                str(paths.ws_path(cell) / "negative_blacklist_corpus.csv"),
                "--output-dir",
                str(out_target_dir),
            ]
            if cfg.save_last_checkpoint:
                train_cmd.append("--save-last-checkpoint")
            if min_early_stop_auroc is not None:
                train_cmd += [
                    "--min-early-stop-auroc",
                    str(min_early_stop_auroc),
                    "--min-early-stop-epoch",
                    str(min_early_stop_epoch),
                ]
            if actual_resume is not None:
                train_cmd += ["--resume-checkpoint", str(actual_resume)]

            print(
                json.dumps(
                    {
                        "event": "train_start",
                        "cell_id": cell_id,
                        "seed": eff_seed,
                        "retry": retry_idx,
                        "resume": str(actual_resume) if actual_resume else None,
                    }
                ),
                flush=True,
            )
            stop_evt: threading.Event | None = None
            j_thr: threading.Thread | None = None
            if cfg.use_janitor:
                stop_evt = threading.Event()
                j_thr = threading.Thread(
                    target=_janitor_loop, args=(out_target_dir, stop_evt), daemon=True
                )
                j_thr.start()
            try:
                rc = subprocess.call(train_cmd, cwd=run_dir, env=env)
            finally:
                if stop_evt is not None and j_thr is not None:
                    stop_evt.set()
                    j_thr.join(timeout=5.0)
            if rc != 0:
                _mark("failed", exit_code=rc)
                return rc

            tr_p = out_target_dir / "training_result.json"
            if (
                cfg.supports_retry
                and retry_auroc_threshold is not None
                and tr_p.is_file()
                and retry_idx + 1 < total_attempts
            ):
                tr_obj = _read_json(tr_p)
                try:
                    val_auroc = float(tr_obj.get("best_validation_auroc", float("nan")))
                except (TypeError, ValueError):
                    val_auroc = float("nan")
                if not math.isfinite(val_auroc) or val_auroc < retry_auroc_threshold:
                    print(
                        json.dumps(
                            {
                                "event": "low_auroc_seed_retry",
                                "cell_id": cell_id,
                                "val_auroc": val_auroc,
                                "next_retry": retry_idx + 1,
                            }
                        ),
                        flush=True,
                    )
                    retry_artifacts = list(out_target_dir.glob("*.pt")) + [
                        out_target_dir / "epochs.jsonl",
                        out_target_dir / "training_result.json",
                    ]
                    if delete_checkpoints:
                        for p in retry_artifacts:
                            p.unlink(missing_ok=True)
                    else:
                        attempt_dir = out_target_dir / f"attempt_{retry_idx}"
                        attempt_dir.mkdir(parents=True, exist_ok=True)
                        for p in retry_artifacts:
                            if p.is_file():
                                shutil.move(str(p), str(attempt_dir / p.name))
                    continue

            best_pt = _resolve_completed_best((out_target_dir,), enforce_retry_threshold=False)
            if best_pt is not None and best_pt.is_file():
                break

        if best_pt is None or not best_pt.is_file():
            raise FileNotFoundError(f"no best checkpoint found in {run_dir}")

    ext_summary = run_extended_evaluation(cfg, paths, cell, best_pt, run_dir)
    if "balanced_full_degbal" in ext_summary["benchmarks"]:
        primary_eval = ext_summary["benchmarks"]["balanced_full_degbal"]["all"]
    elif allow_missing_balanced:
        primary_eval = ext_summary["benchmarks"]["standard_full"]["all"]
    else:
        raise FileNotFoundError(
            f"balanced_full_degbal benchmark missing for {cell_id}; "
            "pass --allow-missing-balanced to fall back to standard_full"
        )
    atomic_write_json(run_dir / "evaluation.json", primary_eval, sort_keys=False)
    elapsed = round(time.time() - t_start, 2)

    if delete_checkpoints and best_pt.is_file():
        best_resolved = best_pt.resolve()
        for d_cand in (run_dir, ckpt_dir):
            lp = d_cand / "last.pt"
            if lp.is_file() and lp.resolve() != best_resolved:
                lp.unlink(missing_ok=True)
            for ep_pt in d_cand.glob("esm2-150M_fold0_epoch*.pt"):
                if ep_pt.resolve() != best_resolved:
                    ep_pt.unlink(missing_ok=True)
            for tmp_file in d_cand.glob("*.tmp*"):
                tmp_file.unlink(missing_ok=True)

    status_payload: dict[str, Any] = {
        "cell_id": cell_id,
        "worker_id": worker_id,
        "status": "completed",
        "completed_at": _now(),
        "elapsed_seconds": elapsed,
        "best_checkpoint": str(best_pt),
        "standard_full_auroc": ext_summary["benchmarks"]
        .get("standard_full", {})
        .get("all", {})
        .get("auroc"),
        "balanced_full_auroc": ext_summary["benchmarks"]
        .get("balanced_full_degbal", {})
        .get("all", {})
        .get("auroc"),
    }
    if cfg.include_pure_natural:
        status_payload["standard_pure_natural_auroc"] = (
            ext_summary["benchmarks"].get("standard_pure_natural", {}).get("all", {}).get("auroc")
        )
        status_payload["balanced_pure_natural_auroc"] = (
            ext_summary["benchmarks"]
            .get("balanced_pure_natural_degbal", {})
            .get("all", {})
            .get("auroc")
        )
    atomic_write_json(run_dir / "status.json", status_payload, sort_keys=False)
    mark_kw: dict[str, Any] = {
        "elapsed_seconds": elapsed,
        "standard_full_auroc": status_payload["standard_full_auroc"],
        "balanced_full_auroc": status_payload["balanced_full_auroc"],
    }
    if cfg.include_pure_natural:
        mark_kw["balanced_pure_natural_auroc"] = status_payload["balanced_pure_natural_auroc"]
    _mark("completed", **mark_kw)
    print(json.dumps({"event": "cell_completed", **status_payload}, ensure_ascii=False), flush=True)
    return 0


def run_cli(cfg: DistanceShellConfig, description: str, argv: Sequence[str] | None = None) -> int:
    default_root = Path(os.environ.get("TPH_RETRAIN_ROOT", str(cfg.default_root)))
    default_code = Path(os.environ.get("AGENTIC_TPH_CODE_ROOT", str(DEFAULT_CODE_ROOT)))
    default_py = Path(os.environ.get("AGENTIC_TPH_PYTHON", sys.executable))
    default_assets = Path(os.environ.get("AGENTIC_TPH_ASSET_ROOT", "./data/trainer_assets"))
    default_sp = (
        Path(os.environ["AGENTIC_TPH_SITE_PACKAGES"])
        if os.environ.get("AGENTIC_TPH_SITE_PACKAGES")
        else None
    )

    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--root", type=Path, default=default_root)
    parser.add_argument("--code-root", type=Path, default=default_code)
    parser.add_argument("--python", type=Path, default=default_py)
    parser.add_argument("--asset-root", type=Path, default=default_assets)
    parser.add_argument("--workspaces-root", type=Path, default=None)
    parser.add_argument("--runs-root", type=Path, default=None)
    parser.add_argument("--site-packages", type=Path, default=default_sp)
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("init")
    sub.add_parser("preflight")
    w = sub.add_parser("worker")
    w.add_argument("--worker-id", required=True)
    w.add_argument("--cell-id", required=True)
    w.add_argument("--max-cells", type=int, default=1)
    w.add_argument("--resume-if-present", type=Path)
    w.add_argument("--min-early-stop-auroc", type=float, default=None)
    w.add_argument("--min-early-stop-epoch", type=int, default=1)
    if cfg.supports_retry:
        w.add_argument(
            "--retry-auroc-threshold",
            type=float,
            default=None,
            help="optional validation AUROC floor; when set with --max-retries > 0, retry with shifted seed",
        )
        w.add_argument(
            "--max-retries",
            type=int,
            default=0,
            help="maximum additional seed retries when --retry-auroc-threshold is not met (default: 0)",
        )
    w.add_argument("--delete-checkpoints", action="store_true", default=False)
    w.add_argument(
        "--allow-missing-balanced",
        action="store_true",
        default=False,
        help="allow falling back to standard_full in evaluation.json if balanced_full_degbal CSV is missing",
    )
    args = parser.parse_args(argv)

    root = args.root.expanduser().resolve()
    paths = RuntimePaths(
        root=root,
        code_root=args.code_root.expanduser().resolve(),
        python_bin=args.python.expanduser().resolve(),
        asset_root=args.asset_root.expanduser().resolve(),
        workspaces_root=(
            args.workspaces_root if args.workspaces_root is not None else root / "workspaces"
        )
        .expanduser()
        .resolve(),
        runs_root=(args.runs_root if args.runs_root is not None else root / "runs")
        .expanduser()
        .resolve(),
        site_packages=(
            args.site_packages.expanduser().resolve() if args.site_packages is not None else None
        ),
    )
    if args.cmd == "init":
        return init_campaign(cfg, paths)
    if args.cmd == "preflight":
        return preflight_campaign(cfg, paths)
    if args.cmd == "worker":
        if args.max_cells != 1:
            raise ValueError("max-cells must be 1")
        return run_worker(
            cfg,
            paths,
            args.cell_id,
            args.worker_id,
            args.resume_if_present,
            min_early_stop_auroc=args.min_early_stop_auroc,
            min_early_stop_epoch=args.min_early_stop_epoch,
            retry_auroc_threshold=getattr(args, "retry_auroc_threshold", None),
            max_retries=getattr(args, "max_retries", 0),
            delete_checkpoints=args.delete_checkpoints,
            allow_missing_balanced=args.allow_missing_balanced,
        )
    return 2
