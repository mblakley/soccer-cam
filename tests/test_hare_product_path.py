"""Is the product's ball path the experiment's, look for look?"""

import json

import pytest

from training.experiments.hare import product_path as pp


@pytest.fixture(autouse=True)
def mock_file_system():
    """These tests write to a real temporary folder."""


def track(*ball_xy):
    return {"frames": [8 * i for i in range(len(ball_xy))], "ball_xy": list(ball_xy)}


def test_every_look_is_compared():
    one = track([10.0, 20.0], None, [30.0, 40.0], [50.0, 60.0], None)
    assert pp.compare(one, one)["same"] == 5
    got = pp.compare(one, track([10.004, 20.0], None, [30.0, 47.5], None, [1.0, 1.0]))
    assert (got["same"], got["apart"], got["without_a_position_in_one"]) == (2, 1, 2)
    assert got["largest_px"] == 7.5 and got["first_frames"] == [16, 24, 32]
    with pytest.raises(SystemExit, match="different frames"):
        pp.compare(one, track(None))


def test_the_camera_is_compared_too(tmp_path):
    for name, last in (("a", 40.0), ("b", 41.5)):
        path = {"frames": [[1.0, 2.0, 40.0], [1.0, 2.0, last]]}
        (tmp_path / name).write_text(json.dumps(path))
    got = pp.camera_apart(tmp_path / "a", tmp_path / "b")
    assert got == {"frames": 2, "apart": 1, "largest": 1.5}


def test_code_from_anywhere_else_is_refused(tmp_path):
    given = tmp_path / "given.json"
    given.write_text(json.dumps({"product": str(tmp_path / "product")}))
    with pytest.raises(SystemExit, match="not the product's code"):
        pp.solve(given)
