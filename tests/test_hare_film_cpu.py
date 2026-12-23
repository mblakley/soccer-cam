"""End-to-end scheduling without ONNX or a real source movie."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from training.experiments.hare import film_cpu as film


def options(tmp_path):
    return film.arguments(
        [
            "original.mp4",
            str(tmp_path),
            "--field-model",
            "unused",
            "--detector-b",
            "unused",
            "--hare-dir",
            str(tmp_path),
        ]
    )


def test_refuse_stale_run(tmp_path):
    args = options(tmp_path)
    args.source = tmp_path / "source.mp4"
    args.source.touch()
    with pytest.raises(FileExistsError):
        film.run(args)
    assert not (tmp_path / "input.mp4").exists()


def test_refuse_unknown_model(tmp_path):
    args = options(tmp_path)
    (tmp_path / "hare.onnx").write_bytes(b"unexpected")
    with pytest.raises(ValueError, match="Unexpected hare model"):
        film.verify_models(args)


@pytest.mark.parametrize("n", [180, 261, 262, 401])
def test_rolling_stream_with_audio(tmp_path, monkeypatch, n):
    args = options(tmp_path)
    assert args.play_guide is False
    args.play_guide = n == 401
    (tmp_path / "manifest.json").write_text(
        json.dumps({"input": {"offsets": [-2, 0, 2]}})
    )
    cpu = SimpleNamespace(get_providers=lambda: [film.CPU])
    for m in (film, film.film_tracking):
        monkeypatch.setattr(m, "cpu_session", lambda _: cpu)
    monkeypatch.setattr(film.ort, "InferenceSession", lambda *a, **k: cpu)
    monkeypatch.setattr(
        film,
        "DetrBoxDetector",
        lambda *_: SimpleNamespace(detect=lambda _: [], close=lambda: None),
    )
    monkeypatch.setattr(
        film, "build_field_geometry", lambda *a, **k: SimpleNamespace(valid=True)
    )

    class People:
        def __init__(self, session, *_):
            self.session = session
            self.origins = []

        def detect(self, im):
            return [[float(im[0, 0, 0]), 0.0, 1.0, 1.0]]

    monkeypatch.setattr(film, "TiledPersonDetector", People)

    class Planner:
        def __init__(
            self,
            field,
            total,
            fps,
            *,
            commit,
            lookahead,
            limit_camera_holds,
            play_guide,
            pitch_bounds,
        ):
            assert limit_camera_holds is False
            if args.play_guide:
                assert isinstance(pitch_bounds, film.pitch_table.PitchTable)
                assert play_guide.step == 40
                np.testing.assert_array_equal(play_guide.clock, clock)
            else:
                assert play_guide is None and pitch_bounds is None
            self.start = 0
            self.history_start = 0
            self.track = {}
            self.diagnostics = []
            self.commands = []
            self.commit = commit
            self.lookahead = lookahead
            assert total == n

        @property
        def next_end(self):
            return min(n, self.start + self.commit + self.lookahead)

        def advance(self, art, available):
            assert available >= self.next_end
            assert sorted(art["people"]) == list(range(0, self.next_end, 4))
            assert all(box[0][0] < self.next_end for box in art["people"].values())
            assert not any(art["frames"].values())
            end = n if self.next_end == n else self.start + self.commit
            batch = [[i, 0, 42] for i in range(self.start, end)]
            self.commands.extend(batch)
            self.start = end
            return batch

        def camera(self):
            return {"frames": self.commands}

    monkeypatch.setattr(film, "RollingCamera", Planner)
    source = SimpleNamespace(audio_tail=[n])
    packet_pts = [7 + i * 50 + (50 if i >= 60 else 0) for i in range(n)]
    clock = [(p - 7) / 1000 for p in packet_pts]
    events = []

    def video(i, native, command, affine, pts):
        assert native == i == command[0]
        assert pts == packet_pts[i]
        events.append(("v", i))

    writer = SimpleNamespace(audio=lambda i: events.append(("a", i)), video=video)

    def pictures():
        for i in range(n):
            yield (
                i,
                SimpleNamespace(
                    native=i,
                    bgr=np.full((8, 12, 3), i, np.int32),
                    audio=[i],
                    affine=((1.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
                ),
            )

    receipt = {"source_width": 12, "source_height": 8}
    film.run_stream(
        source,
        packet_pts,
        clock,
        {"polygon": []},
        pictures(),
        writer,
        args,
        receipt,
        lambda _: None,
    )
    assert events == [(kind, i) for i in range(n) for kind in ("a", "v")] + [("a", n)]
    assert receipt["peak_unrendered_frames"] <= 182
    assert not receipt["limit_camera_holds"] and not receipt["expired_camera_hints"]
    assert receipt["person_samples"] == len(range(0, n, 40))
    assert receipt["observation_frames"] == len(range(0, n, 4))
    assert (
        json.loads((tmp_path / "camera_path.json").read_text())["frames"][-1][0]
        == n - 1
    )
