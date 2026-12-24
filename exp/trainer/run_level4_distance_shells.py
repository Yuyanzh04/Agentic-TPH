#!/usr/bin/env python3
"""18-cell Level IV exact edit-distance shell campaign (4-GPU DDP).

Covers 3 Level IV corpora (hitph, tph25, tph26) x 2 shells (unseen26_d1, unseen26_d2)
x 3 seeds (1559874338, 590526454, 1675157519) = 18 cells.
Uses Level IV settings: --level 4 --batch-size 2 --tcr-max-len 127 --gradient-accumulation-steps 4
(effective global positive batch = 32 across 4 GPUs) with optional early-stop guard and optional
retry-on-low-AUROC seed switching, and automatically runs standard + same-HLA 1:1 degree-balanced evaluation.
"""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Sequence

DEFAULT_CODE_ROOT = Path(__file__).resolve().parents[2]
if str(DEFAULT_CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(DEFAULT_CODE_ROOT))

from exp.trainer.distance_shell_runner import DistanceShellConfig, run_cli

CAMPAIGN_ID = "level4-distance-shells-20261125"
SEEDS = (1559874338, 590526454, 1675157519)
WORKSPACE_SPECS = (
    ("hitph", "IV", "unseen26_d1"),
    ("tph25", "IV", "unseen26_d1"),
    ("tph26", "IV", "unseen26_d1"),
    ("hitph", "IV", "unseen26_d2"),
    ("tph25", "IV", "unseen26_d2"),
    ("tph26", "IV", "unseen26_d2"),
)

CONFIG = DistanceShellConfig(
    campaign_id=CAMPAIGN_ID,
    protocol_version="native-4gpu-ddp-level4-distance-shells-v1",
    group_name="level4_distance_shells",
    level="4",
    level_roman="IV",
    workspace_specs=WORKSPACE_SPECS,
    seeds=SEEDS,
    batch_size=2,
    tcr_max_len=127,
    grad_accum=4,
    default_root=Path("./runs/trainer/level4_distance_shells"),
    include_pure_natural=False,
    use_janitor=True,
    save_last_checkpoint=True,
    supports_retry=True,
)


def main(argv: Sequence[str] | None = None) -> int:
    return run_cli(CONFIG, __doc__ or "", argv)


if __name__ == "__main__":
    raise SystemExit(main())
