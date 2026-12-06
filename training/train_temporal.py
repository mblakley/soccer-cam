"""REFUSED. Was: the 3-frame temporal U-Net trainer (its model is training/models/temporal_ball_net.py).

train_temporal is REFUSED: it trains (or builds training data) with none of the provenance guards: no exclusion list, no CLEAN lineage, no held-out games, no hashed inputs (DECISIONS 2026-12-06, round 11). Train the heatmap detector with training/train_v4_heatmap.py, or the box detectors with training/cli/detr_arms.py.
The code is in git history (before this commit) for reference; it is not run.
"""

import sys

REFUSAL = "train_temporal is REFUSED: it trains (or builds training data) with none of the provenance guards: no exclusion list, no CLEAN lineage, no held-out games, no hashed inputs (DECISIONS 2026-12-06, round 11). Train the heatmap detector with training/train_v4_heatmap.py, or the box detectors with training/cli/detr_arms.py."


def main() -> None:
    raise SystemExit(REFUSAL)


if __name__ == "__main__":
    main()
else:  # imported for its functions: refused the same way
    print(REFUSAL, file=sys.stderr)
    raise SystemExit(REFUSAL)
