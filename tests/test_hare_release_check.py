"""The check that the ``release`` path of the whole-game test is the released version's."""

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from training.experiments.hare import release_check as rc


def test_things_are_the_same_within_a_pixel():
    ours = {0: [[10, 10, 0.9], [50, 50, 0.5]], 4: [], 8: [[1, 1, 0.3]]}
    theirs = {0: [[10.5, 10, 0.9]], 4: [[7, 7, 0.2]], 12: [[1, 1, 0.3]]}
    out = rc.apart(ours, theirs)
    assert (out["ours"], out["theirs"]) == (2, 2)
    assert (out["only_ours"], out["only_theirs"]) == (1, 1)
    assert out["largest_difference_of_the_same"] == 0.5


def way(folder, path, camera):
    folder.mkdir()
    track = {"frames": [4 * i for i in range(len(path))], "ball_xy": path}
    (folder / "clip-framer-track.json").write_text(json.dumps(track))
    doc = {"src_w": 1800, "src_h": 600, "fps": 20.0, "frames": camera}
    (folder / "clip-framer-camera-path.json").write_text(json.dumps(doc))
    return folder


def test_the_rule_wants_the_same_path_and_the_same_camera(tmp_path):
    path, camera = [[100, 100], None, [120, 100]], [[900, 300, 40]] * 12
    ours = way(tmp_path / "ours", path, camera)
    near = way(
        tmp_path / "near", [[101, 100], None, [120, 101]], [[902, 300, 40.1]] * 12
    )
    assert rc.close(ours, near)["passes"]
    moved = way(tmp_path / "moved", [[100, 100], None, [130, 100]], camera)
    assert rc.close(ours, moved)["path_the_same"] == pytest.approx(2 / 3)
    lost = way(tmp_path / "lost", [[100, 100], [110, 100], [120, 100]], camera)
    assert not rc.close(ours, lost)["passes"]
    turned = way(tmp_path / "turned", path, [[905, 300, 40]] * 12)  # half a degree
    out = rc.close(ours, turned)
    assert not out["passes"]
    assert out["camera_largest_difference_deg"] == pytest.approx(0.5)


def test_the_product_must_be_the_released_code(tmp_path):
    with pytest.raises(SystemExit, match="this is the code of"):
        rc.product(SimpleNamespace(checkout=tmp_path))


def test_the_released_steps_are_there_in_a_fresh_program():
    # in a test run other tests have registered the steps already
    code = "from training.experiments.hare.release_check import released_steps as r; "
    code += "print([(s.name, s.config.model_dump().get('model_path')) for s in r('b.onnx', 'p.onnx')])"
    root = Path(__file__).resolve().parents[1]
    out = subprocess.run(
        [sys.executable, "-c", code], cwd=root, capture_output=True, text=True
    )
    assert out.returncode == 0, out.stderr
    want = [("ball_detect", "b.onnx"), ("ball_select", None)]
    assert out.stdout.strip().splitlines()[-1] == str(want)
