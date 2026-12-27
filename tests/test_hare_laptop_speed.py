"""The speed check runs every build in the right place and writes what it found."""

import json

from training.experiments.hare import laptop_speed as speed


class _Session:
    def __init__(self, chip):
        self.chip, self.calls = chip, 0

    def get_inputs(self):
        return [type("I", (), {"name": "crops"})()]

    def get_providers(self):
        return ["DmlExecutionProvider" if self.chip else "CPUExecutionProvider"]

    def run(self, names, feed):
        assert feed["crops"].shape == (speed.BATCH, 7, 256, 256)
        self.calls += 1
        return []


def test_crops_a_second_counts_only_after_the_first_batch():
    ticks = iter([0.0, 1.0, 2.0])
    session = _Session(False)
    assert speed.rate(session, 2.0, lambda: next(ticks)) == speed.BATCH
    assert session.calls == 3


def test_every_build_is_timed_where_it_belongs(monkeypatch, tmp_path):
    asked = []

    def make(path, use_gpu):
        asked.append((path.name, use_gpu))
        return _Session(use_gpu)

    monkeypatch.setattr(speed, "create_session", make)
    out = tmp_path / "speed.json"
    speed.main(["--fp32", "a", "--fp16", "b", "--int8", "c", "--seconds", "0", "--out", str(out)])  # fmt: skip
    assert asked == [("a", True), ("a", False), ("b", True), ("c", False)]
    assert [r["run"] for r in json.loads(out.read_text())] == [r[0] for r in speed.RUNS]
