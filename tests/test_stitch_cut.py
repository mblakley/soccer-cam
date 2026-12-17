"""Reading the offset at a sharp stitch join from people who walk across it."""

import cv2
import numpy as np
import pytest

from video_grouper.inference import stitch_cut

WIDTH, HEIGHT, PERSON = 220, 140, (30, 90)


def _walk(offset, *, speed=3.0, frames=70, seed=3, bob=0.0, phase=0.0):
    """A textured person crossing the middle of a crop; the right half is offset."""
    rng = np.random.default_rng(seed)
    ground = cv2.GaussianBlur(
        rng.integers(60, 120, (HEIGHT, WIDTH + 60)).astype(np.float32), (0, 0), 2
    )
    body = cv2.resize(
        rng.integers(0, 255, (PERSON[1] // 6, PERSON[0] // 6)).astype(np.float32),
        PERSON,
        interpolation=cv2.INTER_CUBIC,
    )
    crops, boxes = {}, []
    cut = WIDTH // 2
    for f in range(frames):
        x = 2 + speed * f
        y = 25 + bob * np.sin(f / 3 + phase)

        def scene(dx, dy, x=x, y=y):
            image = ground[:, 30 - round(dx) : 30 - round(dx) + WIDTH].copy()
            place = np.float32([[1, 0, x + dx], [0, 1, y + dy]])
            mask = cv2.warpAffine(
                np.ones(PERSON[::-1], np.float32), place, (WIDTH, HEIGHT)
            )
            person = cv2.warpAffine(body, place, (WIDTH, HEIGHT))
            return image * (1 - mask) + person * mask

        left, right = scene(0, 0), scene(*offset)
        crops[f] = np.clip(
            np.concatenate([left[:, :cut], right[:, cut:]], axis=1), 0, 255
        ).astype(np.uint8)
        boxes.append([x, y, x + PERSON[0], y + PERSON[1]])
    walk = {
        "column": cut - 0.5,
        "frames": np.arange(frames),
        "boxes": np.array(boxes),
        "height": float(PERSON[1]),
    }
    return walk, crops


@pytest.mark.parametrize("offset", [(0, 0), (3, 0), (0, -2.5), (-4, 2), (8, 5)])
def test_a_walker_shows_the_offset_at_the_cut_at_its_full_size(offset):
    walk, crops = _walk(offset)
    reading = stitch_cut.read_pass(walk, crops, (0, 0, WIDTH, HEIGHT))
    assert reading == pytest.approx(offset, abs=0.35)


def test_bobbing_walkers_pool_to_the_offset():
    # One walker's step can put it several pixels out; many cancel.
    readings = []
    for phase in np.linspace(0, 2 * np.pi, 12, endpoint=False):
        walk, crops = _walk((3, -2), bob=1.5, phase=phase)
        readings.append(stitch_cut.read_pass(walk, crops, (0, 0, WIDTH, HEIGHT)))
    centre, _ = stitch_cut.pooled(readings)
    assert centre == pytest.approx((3, -2), abs=0.5)


def test_direction_of_walking_does_not_change_the_sign():
    walk, crops = _walk((3, -2))
    frames = sorted(crops)
    backwards = {f: crops[frames[-1] - f] for f in frames}
    walk["boxes"] = walk["boxes"][::-1].copy()
    reading = stitch_cut.read_pass(walk, backwards, (0, 0, WIDTH, HEIGHT))
    assert reading == pytest.approx((3, -2), abs=0.35)


def test_a_walker_that_never_clears_the_cut_says_nothing():
    walk, crops = _walk((3, 0), frames=40)
    short = {f: crop for f, crop in crops.items() if f < 36}
    walk["frames"], walk["boxes"] = walk["frames"][:36], walk["boxes"][:36]
    assert stitch_cut.read_pass(walk, short, (0, 0, WIDTH, HEIGHT)) is None


def test_pooled_ignores_a_wild_minority():
    readings = [[1.0, -2.0]] * 30 + [[25.0, 30.0]] * 4
    centre, error = stitch_cut.pooled(readings)
    assert centre == pytest.approx([1.0, -2.0], abs=0.05)
    assert np.all(error < 0.1)


def _person(x, y=600, height=80):
    return np.array([x - 15, y - height, x + 15, y], dtype=float)


def test_lone_walks_across_a_column_are_found_and_crowded_ones_are_not():
    people = {}
    for f in range(0, 120, 4):
        lone = _person(1960 + 1.5 * f)
        crowd = _person(2120 - 1.5 * f, y=900)
        people[f] = np.array([lone, crowd, crowd + [8, 0, 8, 0]])
    found = stitch_cut.passes(people, 2038.5, 4)
    assert len(found) == 1
    walk = found[0]
    centres = (walk["boxes"][:, 0] + walk["boxes"][:, 2]) / 2 - 2038.5
    assert centres[0] < -0.6 * 60 and centres[-1] > 0.6 * 60
    assert stitch_cut.crop_bounds(walk, (4096, 1800))[0] == 2039 - 110


def test_a_walk_too_near_the_frame_edge_has_no_crop():
    walk = {"column": 60.5, "boxes": np.array([_person(60.5)])}
    assert stitch_cut.crop_bounds(walk, (4096, 1800)) is None
