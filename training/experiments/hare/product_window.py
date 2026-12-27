"""The product's window between two looks over a finished run of ``product_step.py``: its video and its chosen path.

``ball_select._run_hare_window`` of ``--product`` (a clean checkout) writes ``clip-framer-between.json``; nothing of the run
is changed. A receipt holds the commit, the seconds and how many positions were written.

Usage: python product_window.py --product CHECKOUT --video one-all.mp4 --run DIR --hare DIR --out DIR
"""

import argparse
import json
import logging
import subprocess
import sys
import time
from pathlib import Path


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("product", "video", "run", "hare", "out"):
        ap.add_argument(f"--{name}", type=Path, required=True)
    a = ap.parse_args(argv)
    git = ["git", "-C", str(a.product)]
    commit = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
    if subprocess.check_output([*git, "status", "--porcelain"], text=True).strip():
        raise SystemExit("refused: the product checkout is not clean")
    sys.path.insert(0, str(a.product))
    sys.dont_write_bytecode = True
    from video_grouper.inference.runtime_select import (
        select_onnx_runtime,  # noqa: PLC0415  # fmt: skip
    )

    select_onnx_runtime()
    from video_grouper.pipeline.steps import ball_select  # noqa: PLC0415

    if not Path(ball_select.__file__).resolve().is_relative_to(a.product.resolve()):
        raise SystemExit(f"refused: the product came from {ball_select.__file__}")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", stream=sys.stdout)  # fmt: skip
    a.out.mkdir(parents=True, exist_ok=False)
    began = time.time()
    between = a.out / "clip-framer-between.json"
    ball_select._run_hare_window(str(a.video), a.hare, a.run / "clip-framer-track.json", str(a.run / "field.json"), 0, between)  # fmt: skip
    receipt = {"product": commit, "video": str(a.video), "positions": len(json.loads(between.read_bytes())["frames"]),
               "seconds": round(time.time() - began, 1)}  # fmt: skip
    (a.out / "receipt.json").write_text(json.dumps(receipt, indent=1))
    print(json.dumps(receipt))


if __name__ == "__main__":
    main()
