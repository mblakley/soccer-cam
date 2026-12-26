"""The training set without the machine-made positions near the camera."""

import argparse
import json

import pytest

from training.experiments.hare import reference_check as rc
from training.experiments.hare.common import sha256_bytes


@pytest.fixture(autouse=True)
def mock_ffmpeg():
    """No video tools are used here."""


@pytest.fixture(autouse=True)
def mock_file_system():
    """These tests write to a real temporary folder."""


def sample(i, label, y, kind="ball"):
    return {"game": "a", "role": "train", "i": i, "kind": kind, "label": label, "frame_wh": [7680, 2160], "window": [0, y - 384], "ball_store": [384, 384]}  # fmt: skip


def data(tmp_path, rows):
    raw = "".join(json.dumps(r) + "\n" for r in rows).encode()
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "samples.jsonl").write_bytes(raw)
    man = {"games": {"a": {"role": "train", "samples": len(rows), "samples_jsonl_sha256": sha256_bytes(raw)}}}  # fmt: skip
    (tmp_path / "manifest.json").write_text(json.dumps(man))
    return argparse.Namespace(data=tmp_path, out=tmp_path / "none.json")


def test_only_the_unchecked_ones_near_the_camera_go(tmp_path):
    rows = [sample(0, "human", 1500), sample(1, "reference", 1500), sample(2, "reference", 600), sample(3, "interp", 1200)]  # fmt: skip
    rows.append(sample(4, None, 1500, "empty") | {"ball_store": None})
    a = data(tmp_path, rows)
    rc.none(a)
    doc = json.loads(a.out.read_text())
    assert doc["keep"] == {"a": [0, 2, 3, 4]} and doc["left_out"] == {"a": 1}
    assert doc["dataset_manifest_sha256"] == sha256_bytes((tmp_path / "manifest.json").read_bytes())  # fmt: skip
    with pytest.raises(SystemExit, match="exists"):
        rc.none(a)


def test_a_set_without_them_is_refused(tmp_path):
    with pytest.raises(SystemExit, match="none of them"):
        rc.none(data(tmp_path, [sample(0, "human", 1500)]))


def two_games(tmp_path):
    a = data(tmp_path, [sample(0, "human", 1500), sample(1, "reference", 1500), sample(2, "interp", 600), sample(3, "reference", 600)])  # fmt: skip
    raw = (json.dumps(sample(0, "interp", 700) | {"game": "b"}) + "\n").encode()
    (tmp_path / "b").mkdir()
    (tmp_path / "b" / "samples.jsonl").write_bytes(raw)
    man = json.loads((tmp_path / "manifest.json").read_text())
    man["games"]["b"] = {"role": "train", "samples": 1, "samples_jsonl_sha256": sha256_bytes(raw)}  # fmt: skip
    (tmp_path / "manifest.json").write_text(json.dumps(man))
    return a


def test_games_and_kinds_are_left_out(tmp_path):
    a = two_games(tmp_path)
    a.out = tmp_path / "set.json"
    call = ["leave-out", "--data", str(tmp_path), "--out", str(a.out)]
    rc.main([*call, "--games", "b", "--absent", "c", "--drop", "unchecked-near", "filled-in"])  # fmt: skip
    doc = json.loads(a.out.read_text())
    assert doc["keep"] == {
        "a": [0, 3],
        "b": [],
    }  # every training game is named, a left-out one with nothing
    assert doc["without_games"] == {"b": 1} and doc["never_in_it"] == ["c"]
    assert doc["dropped"] == {"unchecked-near": 1, "filled-in": 1}
    rc.main([*call, "--games", "b", "--absent", "c", "--drop", "unchecked-near", "filled-in"])  # fmt: skip
    with pytest.raises(SystemExit, match="another selection"):
        rc.main([*call, "--games", "b"])


def test_the_near_ones_that_stay_make_up_for_the_dropped(tmp_path):
    rows = [sample(i, "reference", 1500) for i in range(5)]
    rows += [sample(5, "human", 1500), sample(6, "interp", 1500), sample(7, "human", 600)]  # fmt: skip
    data(tmp_path, rows)
    out = tmp_path / "set.json"
    call = ["leave-out", "--data", str(tmp_path), "--out", str(out)]
    rc.main([*call, "--drop", "unchecked-near", "--level"])
    doc = json.loads(out.read_text())
    assert doc["keep"] == {"a": [5, 6, 7]}
    assert doc["again"] == {"a": {"5": 3, "6": 2}}  # 5 dropped, 5 drawn more
    out.unlink()
    rc.main([*call, "--drop", "unchecked-near"])
    assert "again" not in json.loads(out.read_text())
    out.unlink()
    with pytest.raises(SystemExit, match="no position was dropped"):
        rc.main([*call, "--games", "a", "--level"])


def test_only_what_the_reference_model_was_sure_of_stays(tmp_path):
    rows = [sample(i, "reference", 1500) | {"t": 10 * i} for i in range(3)]
    rows += [sample(3, "reference", 600) | {"t": 30}, sample(4, "human", 600) | {"t": 40}]  # fmt: skip
    rows += [sample(5, "interp", 600) | {"t": 50}, sample(6, None, 600, "empty") | {"t": 60, "ball_store": None}]  # fmt: skip
    data(tmp_path, rows)
    finds = [[0, 384.2, 1500.3, 0.95], [10, 384, 1500, 0.89], [20, 384, 1500, 0.6], [30, 384, 600, 0.7]]  # fmt: skip
    (tmp_path / "ref.json").write_text(json.dumps({"finds": finds}))
    man = json.loads((tmp_path / "manifest.json").read_text())
    man["spec"] = {"games": [{"game_id": "a", "reference": str(tmp_path / "ref.json")}]}
    (tmp_path / "manifest.json").write_text(json.dumps(man))
    out = tmp_path / "set.json"
    call = ["leave-out", "--data", str(tmp_path), "--out", str(out), "--level"]
    rc.main([*call, "--drop", "unsure", "filled-in"])
    doc = json.loads(out.read_text())
    assert doc["keep"] == {"a": [0, 4, 6]}
    assert doc["dropped"] == {"unsure": 3, "filled-in": 1}
    assert doc["again"] == {"a": {"0": 2, "4": 2}}  # near for near, far for far
    finds.pop()
    (tmp_path / "ref.json").write_text(json.dumps({"finds": finds}))
    with pytest.raises(SystemExit, match="have no score"):
        rc.main([*call, "--drop", "unsure"])


@pytest.mark.parametrize(
    ("say", "why"),
    [
        (["--games", "c"], "not among the training games"),
        (["--games", "b", "--absent", "a"], "holds a"),
        ([], "nothing to leave out"),
    ],
)
def test_a_wrong_name_is_refused(tmp_path, say, why):
    two_games(tmp_path)
    with pytest.raises(SystemExit, match=why):
        rc.main(["leave-out", "--data", str(tmp_path), "--out", str(tmp_path / "s.json"), *say])  # fmt: skip


def test_a_kind_that_is_not_there_is_refused(tmp_path):
    data(tmp_path, [sample(0, "human", 1500)])
    with pytest.raises(SystemExit, match="no position of the kind"):
        rc.main(["leave-out", "--data", str(tmp_path), "--out", str(tmp_path / "s.json"), "--drop", "filled-in"])  # fmt: skip
