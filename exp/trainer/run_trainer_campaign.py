#!/usr/bin/env python3
"""Unified multi-seed Trainer campaign runner for manuscript temporal and ablation experiments.

Consolidates the three former duplicated runners into one parameterized CLI:
- `tph25_temporal`: TPH25 (June 2025 cutoff) across Levels III and IV (4 targets x 3 seeds).
- `level4_temporal`: TPH25 vs TPH26 at Level IV (4 targets x 3 seeds).
- `source_and_scale`: TPH26 source-stream, natural-vs-engineered, and equal-sample ablations
  across 3 targets x 3 seeds.

Invokes `scripts/run_trainer_native.py` with the fixed manuscript training configuration
(ESM2-150M, bf16, lr=8e-5, epochs=100, early_stop=4, effective global batch 32).
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any

SEEDS = (1559874338, 590526454, 1675157519)

CAMPAIGN_SPECS: dict[str, dict[str, Any]] = {
    "tph25_temporal": {
        "corpus_levels": (
            ("tph25", "III"),
            ("tph25", "IV"),
        ),
        "targets": ("immrep23", "immrep25", "unseen26_hitph", "unseen26_clustered"),
    },
    "level4_temporal": {
        "corpus_levels": (
            ("tph25", "IV"),
            ("tph26", "IV"),
        ),
        "targets": ("immrep23", "immrep25", "unseen26_hitph", "unseen26_clustered"),
    },
    "source_and_scale": {
        "corpus_levels": (
            ("tph26_natural", "III"),
            ("tph26_natural", "IV"),
            ("assay_functional", "III"),
            ("assay_multimer_matched", "III"),
            ("assay_multimer_full", "III"),
            ("tph26_l4matched", "III"),
            ("database_15k", "III"),
            ("external_15k", "III"),
            ("tph26_15k", "III"),
        ),
        "targets": ("immrep23", "unseen26_hitph", "unseen26_clustered"),
    },
}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def make_cells(campaign: str) -> list[dict[str, Any]]:
    spec = CAMPAIGN_SPECS[campaign]
    cells: list[dict[str, Any]] = []
    for seed in SEEDS:
        for corpus, level in spec["corpus_levels"]:
            for target in spec["targets"]:
                cells.append(
                    {
                        "id": f"{corpus}-level{level}-{target}-seed{seed}",
                        "corpus": corpus,
                        "level": level,
                        "target": target,
                        "seed": seed,
                        "status": "pending",
                    }
                )
    return cells


def _level_num(level: str) -> str:
    return "3" if level == "III" else "4"


def _pep_max_len(target: str) -> int:
    return 13


def _resolve_workspace_data_dir(ws_dir: Path, level_num: str) -> Path:
    candidates = (ws_dir / f"level{level_num}", ws_dir / "data", ws_dir)
    for cand in candidates:
        if (cand / "train_data_fold0.csv").is_file():
            return cand
    for cand in candidates:
        if cand.is_dir():
            return cand
    return ws_dir


def _resolve_workspace_file(ws_dir: Path, level_num: str, filename: str) -> Path:
    for cand in (ws_dir / f"level{level_num}", ws_dir / "data", ws_dir):
        path = cand / filename
        if path.is_file():
            return path
    return ws_dir / filename


def build_train_argv(
    *,
    python_bin: Path,
    code_root: Path,
    asset_root: Path,
    workspaces_root: Path,
    runs_root: Path,
    cell: dict[str, Any],
    device: str = "cuda",
    precision: str = "bf16",
    num_workers: int = 2,
) -> list[str]:
    script = code_root / "scripts" / "run_trainer_native.py"
    ws_dir = workspaces_root / f"{cell['corpus']}-level{cell['level']}-{cell['target']}"
    level_num = _level_num(cell["level"])
    data_dir = _resolve_workspace_data_dir(ws_dir, level_num)
    out_dir = runs_root / cell["id"]
    batch_size = 32 if cell["level"] == "III" else 8
    grad_accum = 1 if cell["level"] == "III" else 4
    argv = [
        str(python_bin),
        str(script),
        "train",
        "--data-dir",
        str(data_dir),
        "--asset-root",
        str(asset_root),
        "--output-dir",
        str(out_dir),
        "--model-id",
        "esm2-150M",
        "--level",
        level_num,
        "--precision",
        precision,
        "--device",
        device,
        "--pep-max-len",
        str(_pep_max_len(cell["target"])),
        "--hla-max-len",
        "34",
        "--batch-size",
        str(batch_size),
        "--gradient-accumulation-steps",
        str(grad_accum),
        "--learning-rate",
        "8e-5",
        "--epochs",
        "100",
        "--early-stop",
        "4",
        "--num-workers",
        str(num_workers),
        "--seed",
        str(cell["seed"]),
    ]
    blacklist = _resolve_workspace_file(ws_dir, level_num, "negative_blacklist_corpus.csv")
    if blacklist.is_file():
        argv.extend(["--negative-blacklist", str(blacklist)])
    return argv


def build_eval_argv(
    *,
    python_bin: Path,
    code_root: Path,
    asset_root: Path,
    workspaces_root: Path,
    runs_root: Path,
    cell: dict[str, Any],
    device: str = "cuda",
    precision: str = "bf16",
) -> list[str]:
    script = code_root / "scripts" / "run_trainer_native.py"
    ws_dir = workspaces_root / f"{cell['corpus']}-level{cell['level']}-{cell['target']}"
    level_num = _level_num(cell["level"])
    test_csv = _resolve_workspace_file(ws_dir, level_num, "test_data_fold0.csv")
    out_dir = runs_root / cell["id"]
    return [
        str(python_bin),
        str(script),
        "eval",
        "--test-csv",
        str(test_csv),
        "--asset-root",
        str(asset_root),
        "--checkpoint",
        str(out_dir),
        "--level",
        _level_num(cell["level"]),
        "--device",
        device,
        "--precision",
        precision,
        "--output-json",
        str(out_dir / "eval_metrics.json"),
    ]


def _summary(cells: list[dict[str, Any]]) -> dict[str, int]:
    return dict(sorted(Counter(c.get("status", "unknown") for c in cells).items()))


def _stage_summary(cells: list[dict[str, Any]], key: str) -> dict[str, int]:
    return dict(sorted(Counter(c.get(key, "pending") for c in cells).items()))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", choices=sorted(CAMPAIGN_SPECS), required=True)
    parser.add_argument("action", choices=("plan", "run", "status"))
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(os.environ.get("AGENTIC_TPH_CAMPAIGN_ROOT", "./runs/trainer_campaign")),
    )
    parser.add_argument(
        "--code-root",
        type=Path,
        default=Path(os.environ.get("AGENTIC_TPH_CODE_ROOT", Path(__file__).resolve().parents[2])),
    )
    parser.add_argument(
        "--python",
        type=Path,
        default=Path(os.environ.get("AGENTIC_TPH_PYTHON", sys.executable)),
    )
    parser.add_argument(
        "--asset-root",
        type=Path,
        default=Path(os.environ.get("AGENTIC_TPH_ASSET_ROOT", "./data/trainer_assets")),
    )
    parser.add_argument("--workspaces-root", type=Path)
    parser.add_argument("--runs-root", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--precision", default="bf16", choices=("fp32", "tf32", "bf16"))
    parser.add_argument("--cell-id", action="append", default=[])
    parser.add_argument("--eval-after-train", action="store_true")
    parser.add_argument(
        "--force", action="store_true", help="overwrite existing cell states on plan"
    )
    args = parser.parse_args(argv)

    root = args.root.expanduser().resolve()
    workspaces_root = (
        args.workspaces_root.expanduser().resolve() if args.workspaces_root else root / "workspaces"
    )
    runs_root = args.runs_root.expanduser().resolve() if args.runs_root else root / "runs"
    manifest_path = root / f"{args.campaign}_manifest.json"

    cells = make_cells(args.campaign)
    if args.action == "plan":
        if manifest_path.is_file() and not args.force:
            existing = _read_json(manifest_path)
            existing_by_id = {c["id"]: c for c in existing.get("cells", [])}
            merged_cells = [existing_by_id.get(c["id"], c) for c in cells]
            created_at = existing.get("created_at") or _now()
        else:
            merged_cells = cells
            created_at = _now()
        payload = {
            "campaign": args.campaign,
            "created_at": created_at,
            "updated_at": _now(),
            "planned_cells": len(merged_cells),
            "seeds": list(SEEDS),
            "cells": merged_cells,
            "summary": _summary(merged_cells),
        }
        _write_json(manifest_path, payload)
        print(json.dumps({"manifest": str(manifest_path), **payload["summary"]}, indent=2))
        return 0

    if args.action == "status":
        if not manifest_path.is_file():
            print(json.dumps({"campaign": args.campaign, "status": "not_initialized"}))
            return 0
        data = _read_json(manifest_path)
        print(
            json.dumps(
                {
                    "campaign": args.campaign,
                    "summary": _summary(data["cells"]),
                    "train_status_summary": _stage_summary(data["cells"], "train_status"),
                    "eval_status_summary": _stage_summary(data["cells"], "eval_status"),
                },
                indent=2,
            )
        )
        return 0

    data = (
        _read_json(manifest_path)
        if manifest_path.is_file()
        else {"campaign": args.campaign, "cells": cells}
    )
    wanted = set(args.cell_id)
    for cell in data["cells"]:
        if wanted and cell["id"] not in wanted:
            continue
        train_done = cell.get("train_status") == "completed" or cell.get("status") in {
            "completed",
            "train_completed_eval_failed",
        }
        eval_json = runs_root / cell["id"] / "eval_metrics.json"
        eval_done = cell.get("eval_status") == "completed" and eval_json.is_file()

        if not train_done:
            train_cmd = build_train_argv(
                python_bin=args.python,
                code_root=args.code_root.expanduser().resolve(),
                asset_root=args.asset_root.expanduser().resolve(),
                workspaces_root=workspaces_root,
                runs_root=runs_root,
                cell=cell,
                device=args.device,
                precision=args.precision,
            )
            cell["status"] = "running"
            cell["train_status"] = "running"
            cell["updated_at"] = _now()
            _write_json(manifest_path, data)
            train_rc = subprocess.run(train_cmd).returncode
            cell["train_returncode"] = train_rc
            cell["returncode"] = train_rc
            cell["train_status"] = "completed" if train_rc == 0 else "failed"
            cell["status"] = (
                ("train_completed" if args.eval_after_train else "completed")
                if train_rc == 0
                else "failed"
            )
            cell["updated_at"] = _now()
            data["summary"] = _summary(data["cells"])
            _write_json(manifest_path, data)
            if train_rc != 0:
                return train_rc

        if args.eval_after_train and not eval_done:
            cell["eval_status"] = "running"
            cell["updated_at"] = _now()
            _write_json(manifest_path, data)
            eval_cmd = build_eval_argv(
                python_bin=args.python,
                code_root=args.code_root.expanduser().resolve(),
                asset_root=args.asset_root.expanduser().resolve(),
                workspaces_root=workspaces_root,
                runs_root=runs_root,
                cell=cell,
                device=args.device,
                precision=args.precision,
            )
            eval_rc = subprocess.run(eval_cmd).returncode
            cell["eval_returncode"] = eval_rc
            cell["returncode"] = eval_rc
            cell["eval_status"] = "completed" if eval_rc == 0 else "failed"
            cell["status"] = "completed" if eval_rc == 0 else "train_completed_eval_failed"
            cell["updated_at"] = _now()
            data["summary"] = _summary(data["cells"])
            _write_json(manifest_path, data)
            if eval_rc != 0:
                return eval_rc
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
