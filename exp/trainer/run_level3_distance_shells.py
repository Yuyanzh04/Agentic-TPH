#!/usr/bin/env python3
"""24-cell Level III exact edit-distance shell campaign (4-GPU DDP).

Covers 4 Level III corpora (`hitph`, `tph25`, `tph26`, `tph26_natural`) x 2 shells (`unseen26_d1`, `unseen26_d2`)
x 3 seeds (`1559874338`, `590526454`, `1675157519`) = 24 cells.
Automatically runs standard + pure-natural + same-HLA 1:1 degree-balanced evaluation and saves row-level predictions.
"""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Sequence

DEFAULT_CODE_ROOT = Path(__file__).resolve().parents[2]
if str(DEFAULT_CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(DEFAULT_CODE_ROOT))

from exp.trainer.distance_shell_runner import DistanceShellConfig, run_cli

CAMPAIGN_ID = "distance-shells-20261120"
SEEDS = (1559874338, 590526454, 1675157519)
WORKSPACE_SPECS = (
    ("hitph", "III", "unseen26_d1"),
    ("tph25", "III", "unseen26_d1"),
    ("tph26", "III", "unseen26_d1"),
    ("tph26_natural", "III", "unseen26_d1"),
    ("hitph", "III", "unseen26_d2"),
    ("tph25", "III", "unseen26_d2"),
    ("tph26", "III", "unseen26_d2"),
    ("tph26_natural", "III", "unseen26_d2"),
)

CONFIG = DistanceShellConfig(
    campaign_id=CAMPAIGN_ID,
    protocol_version="native-4gpu-ddp-distance-shells-v1",
    group_name="distance_shells",
    level="3",
    level_roman="III",
    workspace_specs=WORKSPACE_SPECS,
    seeds=SEEDS,
    batch_size=8,
    tcr_max_len=28,
    grad_accum=1,
    default_root=Path("./runs/trainer/level3_distance_shells"),
    include_pure_natural=True,
    use_janitor=False,
    save_last_checkpoint=False,
    supports_retry=False,
)


def main(argv: Sequence[str] | None = None) -> int:
    return run_cli(CONFIG, __doc__ or "", argv)


if __name__ == "__main__":
    raise SystemExit(main())
