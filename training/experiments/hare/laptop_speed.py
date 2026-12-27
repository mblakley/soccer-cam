"""How fast the Hare's model alone runs on this computer: crops a second for each build of it, on the chip and on the
processor. Made-up crops, as large and as many at once as a search gives them; only the time is read."""

from video_grouper.inference.runtime_select import select_onnx_runtime

# As the installed service does at its start: the runtime is chosen before anything imports ONNX Runtime.
if __name__ == "__main__":
    select_onnx_runtime()

import argparse  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

from video_grouper.inference.ball_detector import create_session  # noqa: E402

BATCH, CHANNELS, SIDE = 8, 7, 256
# (name, which file, whether the chip is asked for)
RUNS = (
    ("fp32 on the chip", "fp32", True),
    ("fp32 on the processor", "fp32", False),
    ("fp16 on the chip", "fp16", True),
    ("int8 on the processor", "int8", False),
)


def rate(session, seconds: float, clock=time.perf_counter) -> float:
    """Crops a second over ``seconds``, after one batch that is not counted."""
    name = session.get_inputs()[0].name
    crops = np.random.default_rng(0).random((BATCH, CHANNELS, SIDE, SIDE), np.float32)
    session.run(None, {name: crops})
    began, done = clock(), 0
    while True:
        session.run(None, {name: crops})
        done += BATCH
        if (spent := clock() - began) >= seconds:
            return done / spent


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    for build in ("fp32", "fp16", "int8"):
        ap.add_argument(f"--{build}", type=Path, required=True)
    ap.add_argument("--seconds", type=float, default=20.0, help="timed, each run")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    out = []
    for name, build, chip in RUNS:
        session = create_session(getattr(a, build), use_gpu=chip)
        got = {"run": name, "provider": session.get_providers()[0], "crops_a_second": round(rate(session, a.seconds), 2)}  # fmt: skip
        del session
        out.append(got)
        print(f"{name} ({got['provider']}): {got['crops_a_second']} crops a second", flush=True)  # fmt: skip
        a.out.write_text(json.dumps(out), encoding="utf-8")


if __name__ == "__main__":
    main()
