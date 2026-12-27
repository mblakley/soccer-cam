"""Finds of a wide search, narrowed afterwards (training/experiments/hare/narrow_finds.py)"""

import json

import numpy as np
import pytest

from training.experiments.hare import narrow_finds as nf
from training.experiments.hare.field_score import crops_of, search_grid
from training.experiments.hare.watch import CROP

SIZE = (7680, 2160)
OUTLINE = [[200, 1200], [2500, 1400], [3700, 1400], [5400, 1350], [7400, 1200],
           [5800, 450], [4400, 350], [3700, 300], [3200, 330], [2300, 420]]  # fmt: skip


@pytest.fixture(autouse=True)
def mock_ffmpeg():
    """No video tools are used here."""


@pytest.fixture(autouse=True)
def mock_file_system():
    """These tests write to a real temporary folder."""


def wide(margin=200.0):
    crops = len(search_grid(*SIZE, CROP, np.asarray(OUTLINE, np.float32), margin))
    found = [[3700.0, 800.0, 0.9], [3700.0, 220.0, 0.8], [3000.0, 1530.0, 0.7]]  # inside, 80 and 130 px beyond  # fmt: skip
    return {"margin": margin, "crops_per_look": crops, "crops_whole_field": crops, "whole_field_share": 1.0,
            "candidates": None, "frames": {"0": found, "8": []}}  # fmt: skip


def test_only_the_finds_within_the_smaller_margin_stay(tmp_path):
    (tmp_path / "hare-h1.json").write_text(json.dumps(wide()))
    (tmp_path / "field.json").write_text(json.dumps({"polygon": OUTLINE}))
    nf.main(["--finds", str(tmp_path / "hare-h1.json"), "--field", str(tmp_path / "field.json"), "--margin", "100",
             "--out", str(tmp_path / "n")])  # fmt: skip
    got = json.loads((tmp_path / "n" / "hare-h1.json").read_text())
    assert [f[2] for f in got["frames"]["0"]] == [0.9, 0.8] and got["frames"]["8"] == []
    assert got["margin"] == 100 and got["narrowed_from"] == 200
    assert got["crops_per_look"] == wide(100.0)["crops_per_look"] < wide()["crops_per_look"]  # fmt: skip


def test_the_same_margin_changes_nothing_and_a_wider_one_is_refused():
    assert nf.narrow(wide(), OUTLINE, SIZE, 200) == wide()
    old = {k: v for k, v in wide(100.0).items() if k != "margin"}  # files from before name none  # fmt: skip
    assert nf.narrow(old, OUTLINE, SIZE, 100) == old
    with pytest.raises(SystemExit, match="kept up to 100 px"):
        nf.narrow(old, OUTLINE, SIZE, 200)


def test_a_search_around_candidates_is_refused():
    with pytest.raises(SystemExit, match="whole field"):
        nf.narrow(wide() | {"candidates": 5}, OUTLINE, SIZE, 100)


def test_the_finds_of_wide_strips_pass_only_as_such_and_unchanged():
    doc = {"margin": 200.0, "crops_per_look": 5, "frames": {"0": [[1.0, 1.0, 0.5, 8.0]]}}  # fmt: skip
    ring = [[0, 0], [7000, 0], [7000, 2000], [0, 2000]]
    assert nf.narrow(doc, ring, (7680, 2160), 200, strips=True) is doc
    with pytest.raises(SystemExit, match="crops a look"):
        nf.narrow(doc, ring, (7680, 2160), 200)
    for other, margin in ((doc, 100), (doc | {"crops_per_look": 300}, 200)):
        with pytest.raises(SystemExit, match="--strips is for"):
            nf.narrow(other, ring, (7680, 2160), margin, strips=True)


def test_the_crops_must_be_those_of_the_named_model():
    with pytest.raises(SystemExit, match="this model's take"):
        nf.narrow(wide(), OUTLINE, SIZE, 100, ball_px=10.0)
    outline = np.asarray(OUTLINE, np.float32)
    n = {m: len(crops_of(SIZE, CROP, outline, m, 10.0)) for m in (100.0, 200.0)}
    sized = wide() | {"crops_per_look": n[200.0], "crops_whole_field": n[200.0]}
    assert nf.narrow(sized, OUTLINE, SIZE, 100, ball_px=10.0)["crops_per_look"] == n[100.0] < n[200.0]  # fmt: skip


def test_crops_wholly_beyond_the_outline_go_with_the_finds_nearest_to_them(tmp_path):
    centres, far = nf.crops_beyond(OUTLINE, SIZE, 200.0, 100.0)
    assert 0 < far.sum() < len(centres) / 2
    # by hand: how near a square comes to the outline, on a coarse net of its points
    outline = np.asarray(OUTLINE, np.float32)
    net = np.linspace(-CROP / 2, CROP / 2, 9)
    for c, gone in zip(centres, far, strict=True):
        near = max(nf.edge_px(outline, (c[0] + x, c[1] + y)) for x in net for y in net)
        assert not gone or near < -100
        assert gone or near > -120  # the net is 32 px wide
    drop, stay = centres[far][0], centres[~far][0]
    # in both crops, but nearer to the centre of the one that goes
    pair = min(((a, b) for a in centres[far] for b in centres[~far]), key=lambda p: np.abs(p[0] - p[1]).max())  # fmt: skip
    between = pair[0] + 0.45 * (pair[1] - pair[0])
    assert np.abs(between - pair[1]).max() < CROP / 2
    doc = wide() | {"frames": {"0": [[*drop, 0.9], [*stay, 0.8], [*between, 0.7]], "8": []}}  # fmt: skip
    (tmp_path / "hare-h1.json").write_text(json.dumps(doc))
    (tmp_path / "field.json").write_text(json.dumps({"polygon": OUTLINE}))
    args = ["--finds", str(tmp_path / "hare-h1.json"), "--field", str(tmp_path / "field.json"), "--margin", "200", "--without-crops-beyond", "100"]  # fmt: skip
    nf.main([*args, "--out", str(tmp_path / "n")])
    got = json.loads((tmp_path / "n" / "hare-h1.json").read_text())
    assert [f[2] for f in got["frames"]["0"]] == [0.8] and got["frames"]["8"] == []
    assert got["crops_taken"] == (~far).sum() < got["crops_per_look"] == len(centres)
    assert got["margin"] == 200 and got["without_crops_beyond"] == 100
    # and the counting takes such a file as one of its grid
    assert nf.narrow(got, OUTLINE, SIZE, 200) == got
    with pytest.raises(SystemExit, match="crops of one size"):
        nf.main([*args, "--ball-px", "10", "--out", str(tmp_path / "no")])
