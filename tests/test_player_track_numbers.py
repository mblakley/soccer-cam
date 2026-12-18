"""Number reading: resuming an interrupted run, and shirts on leaning players."""

import cv2
import numpy as np
import pytest

from training.player_tracks.numbers import leaning_shirt, saved_reads

JOB = {"crops": 10, "wanted": 200}


def add(path, text):
    with open(path, "a", encoding="utf-8", newline="\n") as stream:
        stream.write(text)


def test_a_new_run_starts_from_nothing(tmp_path):
    assert saved_reads(tmp_path / "p.jsonl", JOB) == (0, {})


def test_an_interrupted_run_carries_on_after_its_last_whole_batch(tmp_path):
    path = tmp_path / "p.jsonl"
    saved_reads(path, JOB)
    add(path, '{"done": 64, "reads": {"3": ["21", 0.9]}}\n')
    add(path, '{"done": 128, "reads": {"70": ["11", 0.8]}}\n{"done": 19')
    expected = (128, {3: ["21", 0.9], 70: ["11", 0.8]})
    assert saved_reads(path, JOB) == expected
    add(path, '{"done": 192, "reads": {}}\n')
    assert saved_reads(path, JOB) == (192, expected[1])


def test_reads_from_other_crops_are_not_used(tmp_path):
    path = tmp_path / "p.jsonl"
    saved_reads(path, JOB)
    add(path, '{"done": 64, "reads": {"3": ["21", 0.9]}}\n')
    assert saved_reads(path, JOB | {"wanted": 300}) == (0, {})
    assert saved_reads(path, JOB | {"wanted": 300}) == (0, {})


@pytest.mark.parametrize("degrees", [-50, -25, 0, 25, 50])
def test_a_leaning_shirt_is_cut_upright(degrees):
    """A bar along the spine comes out vertical and centred at any lean."""
    angle = np.radians(degrees)
    up = np.array([np.sin(angle), -np.cos(angle)])
    body = 100
    width = int(max(40, body * abs(up[0]) / 1.15))
    height = int(body * abs(up[1]))
    box = np.zeros((height, width, 3), np.uint8)
    middle = np.array([width, height]) / 2 + up * 0.16 * body
    ends = [tuple(int(v) for v in np.round(middle + up * d)) for d in (-12, 12)]
    cv2.line(box, *ends, (255, 255, 255), 4)
    crop = cv2.resize(box, (96, 192), interpolation=cv2.INTER_CUBIC)

    shirt = leaning_shirt(crop, (width, height), degrees)[:, :, 0].astype(float)

    assert shirt.shape == (32, 128)
    rows = [10, 16, 22]
    centres = [(shirt[r] * np.arange(128)).sum() / shirt[r].sum() for r in rows]
    assert np.allclose(centres, 64, atol=8)
