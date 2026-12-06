"""Run the gate's chain with its detector read once, from bytes checked against a pin.

gate_run hashes each detector ONNX against its pin, but the chain process then opened the
file again by path (ball_detect -> create_session), so a file replaced in between would have
detected unverified. This launcher reads the file once, checks the bytes against
``--expect-onnx-sha``, and has every session the chain opens for that path built from those
bytes. The chain itself (training.cli.run_pipeline_chain and video_grouper) is unchanged, so
chains run this way stay comparable with chains run before it.

    python -m training.gate.pinned_chain --expect-onnx-sha <sha256> <run_pipeline_chain args>

Exit 3 when the bytes are not the pin or the chain asks for any other model file. Exit 4 when
the session the chain actually detects with is not on the GPU provider: the check is on that
session, in the chain's own process (round-7 review 5: a separate probe process, cached by path,
could pass while the chain's session fell back to the CPU).
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

# the provider every gate detection session must run on (the rehearsal fixture overrides it)
REQUIRE_PROVIDER = "CUDAExecutionProvider"


def read_pinned(path: str | Path, expect_sha256: str) -> bytes:
    """The file's bytes, read once; exit 3 unless they hash to ``expect_sha256``."""
    data = Path(path).read_bytes()
    got = hashlib.sha256(data).hexdigest()
    if not expect_sha256 or got != expect_sha256.lower():
        print(
            f"pinned chain: {path} is {got}, not the pinned {expect_sha256}", flush=True
        )
        sys.exit(3)
    return data


class _SessionsFromBytes:
    """Stands in for the onnxruntime module inside ball_detector: InferenceSession for the
    pinned path is built from the checked bytes; any other model path is refused. Everything
    else (provider discovery) is onnxruntime's own."""

    def __init__(self, ort, path: Path, data: bytes):
        self._ort, self._path, self._data = ort, path.resolve(), data

    def __getattr__(self, name):
        return getattr(self._ort, name)

    def InferenceSession(self, model, *args, **kwargs):  # noqa: N802 (onnxruntime's name)
        if isinstance(model, bytes | bytearray) or Path(model).resolve() != self._path:
            print(
                f"pinned chain: asked to open {model!r}, not {self._path}", flush=True
            )
            sys.exit(3)
        sess = self._ort.InferenceSession(self._data, *args, **kwargs)
        got = sess.get_providers()
        if not got or got[0] != REQUIRE_PROVIDER:
            print(
                f"pinned chain: the detection session is on {got}, not "
                f"{REQUIRE_PROVIDER}; refusing to detect",
                flush=True,
            )
            sys.exit(4)
        return sess


def install(path: str | Path, data: bytes) -> None:
    """Every ``create_session(path)`` in this process builds its session from ``data``."""
    from video_grouper.inference import ball_detector  # noqa: PLC0415

    ort = ball_detector.ort
    if isinstance(ort, _SessionsFromBytes):
        ort = ort._ort
    ball_detector.ort = _SessionsFromBytes(ort, Path(path), data)


def session(path: str | Path, expect_sha256: str, use_gpu: bool = True):
    """create_session's session for ``path``, built from bytes checked against the pin."""
    from video_grouper.inference import ball_detector  # noqa: PLC0415

    install(path, read_pinned(path, expect_sha256))
    return ball_detector.create_session(Path(path), use_gpu=use_gpu)


def main(argv: list[str]) -> None:
    if len(argv) < 2 or argv[0] != "--expect-onnx-sha":
        raise SystemExit(
            "usage: pinned_chain --expect-onnx-sha <sha256> <run_pipeline_chain args>"
        )
    expect, rest = argv[1], argv[2:]
    if rest.count("--detector-onnx") != 1:
        print("pinned chain: needs exactly one --detector-onnx", flush=True)
        sys.exit(3)
    onnx = rest[rest.index("--detector-onnx") + 1]
    install(onnx, read_pinned(onnx, expect))
    from training.cli import run_pipeline_chain  # noqa: PLC0415

    sys.argv = ["run_pipeline_chain", *rest]
    run_pipeline_chain.main()


if __name__ == "__main__":
    main(sys.argv[1:])
