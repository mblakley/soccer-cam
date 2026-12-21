"""The ``--holdout`` argument every training entry point that reads labels requires."""

from pathlib import Path

from training.data_prep.game_sidecars import (
    FAR_LABEL_DIR,
    REGISTRY,
    HoldOut,
    load_holdout,
)


def add_holdout_args(parser) -> None:
    parser.add_argument(
        "--holdout",
        type=Path,
        required=True,
        help="this experiment's committed hold-out file (training/docs/LABELS.md)",
    )
    parser.add_argument("--registry", type=Path, default=REGISTRY)
    parser.add_argument("--holdout-sets-dir", type=Path, default=FAR_LABEL_DIR)


def holdout_from_args(args) -> HoldOut:
    try:
        holdout = load_holdout(
            args.holdout,
            registry_path=args.registry,
            far_label_dir=args.holdout_sets_dir,
        )
    except (OSError, ValueError) as e:
        raise SystemExit(f"hold-out refused: {e}") from e
    print(f"hold-out: {holdout.record()}", flush=True)
    return holdout
