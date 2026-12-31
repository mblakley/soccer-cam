"""The context pictures around the listed frames of a labelling set."""

import json
import sys

import cv2
import numpy as np

from training.cli import build_label_context as blc


def _picture(g: int) -> np.ndarray:
    return np.full((16, 16, 3), g % 250, np.uint8)


def test_a_listed_frame_next_to_another_is_stored_as_its_neighbour(
    tmp_path, monkeypatch
):
    game, sets, out = tmp_path / "game", tmp_path / "sets", tmp_path / "out"
    game.mkdir()
    (game / "game.json").write_text(
        json.dumps({"segments": [{"global_offset": 0, "frames": 100}]})
    )
    (sets / "s" / "strips").mkdir(parents=True)
    listed = [10, 11, 40]
    for g in listed:
        _, data = cv2.imencode(
            ".jpg", _picture(g), [cv2.IMWRITE_JPEG_QUALITY, blc.QUALITY]
        )
        (sets / "s" / "strips" / f"f{g:06d}.jpg").write_bytes(data.tobytes())
    (sets / "s" / "manifest.json").write_text(
        json.dumps({"clip": str(game), "frames": [{"frame_idx": g} for g in listed]})
    )
    monkeypatch.setattr(
        blc,
        "iter_frames_from_segments",
        lambda _d, _s, wanted, *_a, **_k: ((g, _picture(g)) for g in wanted),
    )
    monkeypatch.setattr(sys, "argv", ["x", str(sets), "s", str(out), "--radius", "2"])

    blc.main()

    stored = json.loads((out / "s" / "index.json").read_text())["frames"]
    for centre in listed:
        for offset in (-2, -1, 1, 2):
            assert centre + offset in stored
    assert 40 not in stored  # no other listed frame is within reach of it
    assert stored == sorted(int(p.stem[1:]) for p in (out / "s").glob("g*.jpg"))
