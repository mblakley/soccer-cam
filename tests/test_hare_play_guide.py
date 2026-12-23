"""Guard the separation between tracking evidence and aiming the camera."""

import numpy as np
import pytest

pytest.importorskip("scipy")

from training.experiments.hare.play_guide import PlayGuide  # noqa: E402
from training.experiments.hare.rolling_camera import RollingCamera  # noqa: E402

PITCH = [[300, 2000], [7380, 2000], [7380, 150], [300, 150]]


def clip(n=201, person=3840.0):
    times = np.arange(n) / 20
    frames = {str(i): [] for i in range(0, n, 4)}
    people = {
        str(i): [[person - 30.0, 800, person + 30.0, 1000]] for i in range(0, n, 4)
    }
    return PlayGuide(times, 40), {
        "src_w": 7680,
        "src_h": 2160,
        "frames": frames,
        "people": people,
        "n_frames": n,
        "fps": 20,
    }


@pytest.mark.parametrize(
    "seconds,step", [([0, 0], 4), ([0, np.nan], 4), ([0, 1], 0), ([0, 1], 3)]
)
def test_bad_clock_and_alignment(seconds, step):
    with pytest.raises(ValueError):
        PlayGuide(seconds, step)


def test_only_measured_samples_in_current_window():
    guide, art = clip()
    for key in art["people"]:
        i = int(key)
        if i % 40 or i >= 160:
            art["people"][key] = None
        if i >= 160:
            art["frames"][key] = None
    center, moving = guide.aim(art, PITCH, 76, 160)
    assert not moving
    np.testing.assert_allclose(center, np.tile([3840, 1000], (84, 1)))
    with pytest.raises(ValueError, match="clocks"):
        guide.aim(art | {"n_frames": 202}, PITCH, 76, 160)


@pytest.mark.parametrize("kind", ["still", "wobble", "isolated", "far", "jump", "weak"])
def test_unreliable_ball_cannot_move_the_camera(kind):
    guide, art = clip()
    for k in art["frames"]:
        t = int(k)
        x = {
            "still": 4500,
            "wobble": 4500 + (t % 8),
            "isolated": 4500 + t,
            "far": 6600 + t,
            "jump": 3500 + (t % 12) * 150,
            "weak": 4500 + t,
        }[kind]
        if kind != "isolated" or t == 68:
            art["frames"][k] = [[x, 900, 0.1 if kind == "weak" else 0.95, 12]]
    center, moving = guide.aim(art, PITCH, 0, 180)
    assert not moving
    np.testing.assert_allclose(center[:, 0], 3840)


@pytest.mark.parametrize("x", [900, 3300, 3840, 4380, 6780])
def test_attack_space_is_symmetric_and_bounded(x):
    guide, art = clip(person=x)
    aim, steering = guide.aim(art, PITCH, 0, 180)
    assert not steering
    span = 11 * 7680 / 180
    np.testing.assert_allclose(aim[:, 0], x + np.clip((x - 3840) / 3, -span, span))
    np.testing.assert_allclose(aim[:, 1], 1000)


def test_camera_does_not_invent_a_direction_when_everyone_is_missing():
    guide, art = clip()
    art["people"] = dict.fromkeys(art["people"], [])
    aim, steering = guide.aim(art, np.asarray(PITCH) - [300, 0], 0, 180)
    assert not steering
    np.testing.assert_allclose(aim[:, 0], 3840)


def test_motion_wins_over_stationary_spectators_and_empty_rows():
    guide, art = clip()
    for k in art["people"]:
        x = 2100 + 6 * int(k)
        spectators = [[5800 + i, 1000, 5860 + i, 1200] for i in range(0, 900, 100)]
        group = [[x + i, 450, x + 40 + i, 550] for i in (0, 100, 200, 300)]
        art["people"][k] = spectators + group if int(k) != 80 else []
    center, moving = guide.aim(art, PITCH, 0, 180)
    assert not moving
    assert np.all(center[:, 0] < 3500)
    assert center[-1, 0] > center[0, 0] + 400


def test_confirmed_ball_can_lead_players_without_taking_over():
    guide, art = clip()
    for k in art["frames"]:
        art["frames"][k] = [[4700 + 2 * int(k), 900, 0.85, 12]]
    center, moving = guide.aim(art, PITCH, 0, 180)
    assert len(moving) > 35 and max(moving) < 180
    assert np.all(center[:, 0] > 4250)
    assert np.max(center[:, 0]) <= 3840 + 12 * 7680 / 180 + 1e-6


def test_absent_people_and_long_capture_gap_stay_finite():
    _, art = clip()
    times = np.arange(201) / 20.0
    times[82:] += 10
    times[84:] += 10
    art["people"] = dict.fromkeys(art["people"], [])
    center, moving = PlayGuide(times, 40).aim(art, PITCH, 0, 180)
    np.testing.assert_allclose(center, np.tile([3840, 1080], (180, 1)))
    assert not moving


def test_guide_does_not_fabricate_a_track_or_revise_committed_frames():
    n = 57
    field = {
        "polygon": [[x, 235] for x in range(60, 901, 210)]
        + [[x, 75] for x in range(800, 159, -160)]
    }
    camera = RollingCamera(
        field,
        n,
        20.0,
        commit=16,
        lookahead=16,
        play_guide=PlayGuide(np.arange(n) / 20, 8),
    )
    art = {
        "src_w": 960,
        "src_h": 270,
        "n_frames": n,
        "fps": 20,
        "people": {t: [[250 + 3 * t, 100, 260 + 3 * t, 150]] for t in range(0, n, 4)},
        "frames": {t: [] for t in range(0, n, 4)},
    }
    output = []
    while camera.start < n:
        output.extend(camera.advance(art, camera.next_end))
        assert output == camera.commands
    assert all(row[2] == 66.0 for row in output)
    assert camera.track["ball_xy"] == [None] * len(art["frames"])
    assert not any(camera.track["confidence"])
    assert not any(row["moving_ball_updates"] for row in camera.diagnostics)
