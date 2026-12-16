"""Restart checkpoints for the raw rows of the stateless box-query detector."""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Callable
from dataclasses import dataclass
from hashlib import sha256
from math import isfinite
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from video_grouper.inference.ball_detector import CandidateRow, DetectorFrame

logger = logging.getLogger(__name__)
BLOCK_SAMPLES = 32


class BoxQueryReplayInvalidated(RuntimeError):
    """A replayed prefix cannot share an output with the changed decode."""


@dataclass(frozen=True)
class BoxQueryCheckpointRequest:
    directory: Path
    detector_sha256: str
    model_sha256: str
    execution_identity: Callable[[], dict | None]


@dataclass(frozen=True)
class _Sample:
    frame: int
    pts: int
    time_base: tuple[int, int]
    rows: list[CandidateRow]

    def record(self) -> list:
        return [self.frame, self.pts, self.time_base, self.rows]


def _encode(value: object) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")


def _sample(record: list) -> _Sample:
    index, pts, tick, rows = record
    if (
        type(index) is not int
        or type(pts) is not int
        or len(tick) != 2
        or any(type(value) is not int or value <= 0 for value in tick)
        or not isinstance(rows, list)
        or any(
            len(row) != 4
            or any(
                type(value) not in (int, float) or not isfinite(value) for value in row
            )
            for row in rows
        )
    ):
        raise ValueError("Invalid box-query checkpoint sample")
    return _Sample(index, pts, (tick[0], tick[1]), [tuple(row) for row in rows])


class BoxQueryCheckpoint:
    """Replay a contiguous source-bound prefix; always infer its warm-up row."""

    def __init__(
        self,
        directory: Path,
        identity: dict,
        stride: int,
        phase: int,
        runtime: Callable[[], dict],
        validate_source: Callable[[], None],
        execution_identity: Callable[[], dict | None],
    ):
        self._directory = directory
        self._identity = identity
        self._stride = stride
        self._phase = phase
        self._runtime = runtime
        self._validate_source = validate_source
        self._execution_identity = execution_identity
        self._initial_runtime: dict | None = None
        self._path: Path | None = None
        self._key = ""
        self._cached: dict[int, _Sample] = {}
        self._pending: list[_Sample] = []
        self._enabled = True
        self.replayed = 0

    def _open(self, first: _Sample, runtime: dict) -> None:
        # A fresh reference row warms the current provider/graph and ensures a
        # different numerical result starts a distinct checkpoint generation.
        execution = self._execution_identity()
        if execution is None:
            self._disable("actual inference placement could not be verified")
            return
        identity = [
            1,
            self._identity,
            self._stride,
            self._phase,
            runtime,
            execution,
            first.record(),
        ]
        self._key = sha256(_encode(identity)).hexdigest()
        self._path = self._directory / self._key
        self._initial_runtime = runtime
        for block, path in enumerate(sorted(self._path.glob("*.json"))):
            start = self._phase + block * self._stride * BLOCK_SAMPLES
            if path.name != f"{start:010d}.json":
                break
            try:
                digest, payload = json.loads(path.read_bytes())
                key, records = payload
                if key != self._key or sha256(_encode(payload)).hexdigest() != digest:
                    raise ValueError("Box-query checkpoint digest or identity mismatch")
                samples = [_sample(record) for record in records]
                if [s.frame for s in samples] != list(
                    range(start, start + self._stride * BLOCK_SAMPLES, self._stride)
                ):
                    raise ValueError("Incomplete box-query sample grid")
                if start == self._phase and samples[0] != first:
                    raise ValueError("Box-query checkpoint warm-up mismatch")
            except (
                OSError,
                TypeError,
                ValueError,
                OverflowError,
                RecursionError,
            ) as exc:
                logger.warning(
                    "detect: ignoring checkpoint block %s: %s", path.name, exc
                )
                break
            self._cached.update((sample.frame, sample) for sample in samples)

    def _commit(self) -> None:
        assert self._path is not None
        self._path.mkdir(parents=True, exist_ok=True)
        payload = [self._key, [sample.record() for sample in self._pending]]
        target = self._path / f"{self._pending[0].frame:010d}.json"
        temporary = None
        try:
            with NamedTemporaryFile(dir=self._path, delete=False) as output:
                temporary = Path(output.name)
                output.write(_encode([sha256(_encode(payload)).hexdigest(), payload]))
                output.flush()
                os.fsync(output.fileno())
            self._validate_source()
            os.replace(temporary, target)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
        self._pending.clear()

    def _disable(self, reason: str) -> None:
        logger.info("detect: stopping box-query checkpoint reuse: %s", reason)
        self._enabled = False
        self._cached.clear()
        self._pending.clear()

    def _invalidate(self, reason: str) -> None:
        self._disable(reason)
        if self.replayed:
            raise BoxQueryReplayInvalidated(reason)

    def detect(
        self, frame: DetectorFrame, infer: Callable[[DetectorFrame], list[CandidateRow]]
    ) -> list[CandidateRow]:
        if not self._enabled:
            return infer(frame)
        if frame.estimated_time or frame.pts is None or frame.time_base is None:
            self._invalidate("sample has no native clock")
            return infer(frame)
        if self._initial_runtime is None:
            rows = infer(frame)
            self._validate_source()
            try:
                self._open(
                    _Sample(frame.index, frame.pts, frame.time_base, rows),
                    self._runtime(),
                )
            except (OSError, ValueError) as exc:
                self._disable(str(exc))
            else:
                if self._enabled and self._cached.pop(frame.index, None) is None:
                    self._pending.append(
                        _Sample(frame.index, frame.pts, frame.time_base, rows)
                    )
            return rows
        if self._runtime() != self._initial_runtime:
            self._invalidate("inference provider changed")
            return infer(frame)
        cached = self._cached.pop(frame.index, None)
        if cached is not None:
            if (cached.pts, cached.time_base) == (frame.pts, frame.time_base):
                self.replayed += 1
                return cached.rows
            self._invalidate("decoded clock differs from checkpoint")
            return infer(frame)
        rows = infer(frame)
        if self._runtime() != self._initial_runtime:
            self._invalidate("inference provider changed")
        else:
            self._pending.append(_Sample(frame.index, frame.pts, frame.time_base, rows))
            if len(self._pending) == BLOCK_SAMPLES:
                try:
                    self._commit()
                except (OSError, ValueError) as exc:
                    self._disable(str(exc))
        return rows
