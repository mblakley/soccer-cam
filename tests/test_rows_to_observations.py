import json
import sys

import numpy as np
import pytest

from training.cli import rows_to_observations as rto


def _doc(frames, game="g1", polygon=((0, 0), (80, 0), (80, 40))):
    return {
        "game": game,
        "width": 80,
        "height": 40,
        "polygon_px": [list(p) for p in polygon],
        "game_json_sha256": "ab",
        "run": {"code": {"sha": "c0"}},
        "frames": frames,
        "balls": [[[0.5, 0.5, 0.9, 0.01, 0.0]] + [[0.0] * 5] * 11 for _ in frames],
        "player_boxes": [[[0.1, 0.1, 0.2, 0.3]] for _ in frames],
    }


def test_windows_split_on_gaps():
    assert rto.windows([0, 4, 8, 20, 24, 40], 4) == [[0, 4, 8], [20, 24], [40]]


def test_join_rejects_repeated_frame_and_other_game():
    with pytest.raises(ValueError, match="twice"):
        rto.join_rows([_doc([0, 4]), _doc([4, 8])])
    with pytest.raises(ValueError, match="same game"):
        rto.join_rows([_doc([0]), _doc([4], game="g2")])


def test_cli_writes_files_clip_framer_reads(tmp_path, monkeypatch):
    a, b = tmp_path / "b-1.json", tmp_path / "b-2.json"
    a.write_text(json.dumps(_doc([100, 104, 108])))
    b.write_text(json.dumps(_doc([200, 204, 300])))
    out = tmp_path / "obs"
    argv = ["x", "--rows", str(b), str(a), "--fps", "20", "--output-dir", str(out)]
    monkeypatch.setattr(sys, "argv", [*argv, "--prefix", "ws"])
    rto.main()
    names = sorted(x.name for x in out.iterdir())
    assert names == ["ws-100-112-observations.json", "ws-200-208-observations.json"]
    doc = json.loads((out / names[0]).read_bytes())
    assert {s["file"] for s in doc["sources"]} == {"b-1.json", "b-2.json"}
    # the framer's L1 solves use scipy, which is in the training-only `ml` extra
    pytest.importorskip("scipy")
    from training.cli.clip_framer import load_observations  # noqa: PLC0415

    obs = load_observations(out / names[0])
    assert obs["frames"].tolist() == [100, 104, 108]
    assert np.allclose(obs["times"], [0.0, 0.2, 0.4])
    assert obs["field"] == [0.0, 0.0, 1.0, 0.0, 1.0, 1.0]
    assert obs["balls"][0][0][2] == pytest.approx(0.9)
