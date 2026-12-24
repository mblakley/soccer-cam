"""What a clip's camera shows is scored from its path; a framing changes the camera and not the ball."""

import json

import numpy as np
import pytest

from training.experiments.hare import clip_path, clip_view

# five points along the near side, then five back along the far one
NEAR = [[400, 1100], [2300, 1350], [3840, 1450], [5400, 1350], [7280, 1100]]
FAR = [[5300, 300], [4500, 200], [3840, 170], [3180, 200], [2400, 300]]
FIELD = NEAR + FAR
CLIP = {"size": (7680, 2160), "n": 200, "fps": 20.0}


@pytest.fixture
def paths(tmp_path, mock_file_system):
    """The same ball far from the camera, with the earlier framing and closer ones."""
    field = tmp_path / "field.json"
    field.write_text(json.dumps({"polygon": FIELD}))
    finds = {str(t): [[3600 + t, 260, 0.9]] for t in range(0, 200, 8)}
    boxes = [[3500 + 40 * i, 215, 3520 + 40 * i, 270] for i in range(12)]
    people = dict.fromkeys(finds, boxes)
    for name in ("wide45", "tight22", "middle22", "default"):
        out = tmp_path / name
        out.mkdir()
        framing = clip_path.FRAMINGS.get(name)
        ball = clip_path.choose(CLIP, field, finds, people, out, framing=framing)
        for file, doc in (
            ("cpu-receipt.json", {"source_sha256": "a", "framing": framing and name}),
            ("hare-track-evidence.json", {"final": ball}),
            ("field_polygon.json", {"polygon": FIELD}),
        ):
            (out / file).write_text(json.dumps(doc))
    return tmp_path, {int(t): b for t, b in people.items()}


def test_a_closer_framing_shows_bigger_players_no_black_and_the_same_ball(paths):
    folder, people = paths
    marks = [{"frame": 80, "source_xy": [3680, 260]}]
    marks += [{"frame": 80, "source_xy": [900, 1000]}]  # far outside the picture
    now, near = (
        clip_view.score(folder / n, marks, people) for n in ("wide45", "tight22")
    )
    tracks = [
        json.loads((folder / n / "hare-track-evidence.json").read_text())
        for n in ("wide45", "tight22")
    ]
    assert tracks[0] == tracks[1]
    assert (now["in_picture"], near["in_picture"], near["marks"]) == (1, 1, 2)
    assert near["recorded_px_across"][1] < now["recorded_px_across"][1]
    assert near["player_height"]["far"][1] > 1.2 * now["player_height"]["far"][1]
    assert near["black_most"] < 0.001
    assert np.isfinite(near["turning"]["p95_deg_s"]).all()


def height_of(folder, frame=80):
    """Where the ball stands in the picture: -1 is the top edge, 1 the bottom."""
    cam = json.loads((folder / "clip-framer-camera-path.json").read_text())
    ball = json.loads((folder / "hare-track-evidence.json").read_text())["final"]
    row = cam["frames"][frame]
    _, y, lens = clip_view.clip_command(row)
    return (ball[str(frame)][1] - y) / (cam["src_w"] / 180) / (lens * 9 / 32)


def test_a_far_ball_can_be_held_lower_in_the_picture(paths):
    folder, _ = paths
    assert height_of(folder / "middle22") > height_of(folder / "tight22") + 0.02


def test_the_default_is_the_view_that_was_chosen_by_watching(paths):
    folder, _ = paths
    default, chosen = (
        json.loads((folder / n / "clip-framer-camera-path.json").read_text())
        for n in ("default", "middle22")
    )
    assert default == chosen


def test_an_unknown_setting_is_refused(paths):
    folder, _ = paths
    finds = {str(t): [[3600, 260, 0.9]] for t in range(0, 200, 8)}
    people = {t: [[3500, 215, 3520, 270]] for t in finds}
    with pytest.raises(ValueError, match="unknown path settings"):
        clip_path.choose(
            CLIP, folder / "field.json", finds, people, folder, framing={"zoom": 1.0}
        )
