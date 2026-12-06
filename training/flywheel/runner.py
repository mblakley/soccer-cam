"""REFUSED. Was: the label flywheel: it merges auto-filled (model) pending labels with human labels and sends the result to training, with none of the provenance guards.

flywheel.runner is REFUSED: the label flywheel: it merges auto-filled (model) pending labels with human labels and sends the result to training, with none of the provenance guards (no exclusion list, no CLEAN lineage, no held-out games, no hashed inputs; DECISIONS 2026-12-06, round 12). Train the heatmap detector with training/train_v4_heatmap.py, the box detectors with training/cli/detr_arms.py, or the selector with training/cli/kill_test_selector.py.
The code is in git history (before this commit) for reference; it is not run.
"""

import sys

REFUSAL = "flywheel.runner is REFUSED: the label flywheel: it merges auto-filled (model) pending labels with human labels and sends the result to training, with none of the provenance guards (no exclusion list, no CLEAN lineage, no held-out games, no hashed inputs; DECISIONS 2026-12-06, round 12). Train the heatmap detector with training/train_v4_heatmap.py, the box detectors with training/cli/detr_arms.py, or the selector with training/cli/kill_test_selector.py."


def main() -> None:
    raise SystemExit(REFUSAL)


if __name__ == "__main__":
    main()
else:  # imported for its functions: refused the same way
    print(REFUSAL, file=sys.stderr)
    raise SystemExit(REFUSAL)
