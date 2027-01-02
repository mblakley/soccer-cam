"""A field's length from the people on it, on made-up cameras where the size is known.

``Camera`` has its own camera mathematics, so that a mistake in the tool can't hide in its own test."""

import json
import math

import numpy as np
import pytest

from training.cli import field_size_from_people as tool
from video_grouper.inference.world_geometry import PanoramaProjection

WIDTH, HEIGHT = 7680, 2160
VIEW = PanoramaProjection(WIDTH, HEIGHT)


class Camera:
    """A 180 degree panorama camera *up* metres above (0, 0), looking along y, tilted down and rolled."""

    def __init__(self, up=4.0, pitch=22.0, roll=-1.5):
        self.up, self.pitch, self.roll = up, math.radians(pitch), math.radians(roll)

    def see(self, x, y, z=0.0):
        """The pixel of the point *z* metres above the ground at (x, y)."""
        below = self.up - z
        ahead = y * math.cos(self.pitch) + below * math.sin(self.pitch)
        under = -y * math.sin(self.pitch) + below * math.cos(self.pitch)
        side = x * math.cos(self.roll) + under * math.sin(self.roll)
        under = -x * math.sin(self.roll) + under * math.cos(self.roll)
        u = WIDTH / 2 + math.atan2(side, ahead) / math.pi * WIDTH
        v = HEIGHT / 2 + math.atan2(under, math.hypot(side, ahead)) / math.pi * WIDTH
        return [u, v]


class Field:
    """A field whose near touchline runs *back* metres in front of the camera, *aside* metres off centre."""

    def __init__(self, length, width, camera=None, *, back=5.0, aside=0.0):
        self.length, self.width = length, width
        self.camera = camera or Camera()
        self.left, self.near = aside - length / 2, back

    def at(self, x, y, z=0.0):
        return self.camera.see(self.left + x, self.near + y, z)

    def outline(self):
        along = [self.length * i / 4 for i in range(5)]
        return [self.at(x, 0) for x in along] + [
            self.at(x, self.width) for x in reversed(along)
        ]

    def points(self, **more):
        half = self.length / 2
        return {
            "near_left": self.at(0, 0),
            "near_right": self.at(self.length, 0),
            "half_near": self.at(half, 0),
            "half_far": self.at(half, self.width),
            "seen": ["near_left", "near_right"],
            **more,
        }

    def marks(self):
        """A centre circle 18.3 m across and goals of 7.32 x 2.44 m."""
        mid, half = self.width / 2, self.length / 2
        posts = (mid - 3.66, mid + 3.66)
        goals = [
            [self.at(x, y, z) for y in posts for z in (0, 2.44)]
            for x in (0, self.length)
        ]
        circle = [self.at(half - 9.15, mid), self.at(half + 9.15, mid)]
        return {
            "circle": circle,
            "circle_m": 18.3,
            "goals": goals,
            "goal_m": [7.32, 2.44],
        }

    def people(self, tall=1.55, number=4000, *, pad=0.0, where=None):
        """Boxes of people of different heights; *pad* pixels too large on every side."""
        rng = np.random.default_rng(0)
        x0, x1, y0, y1 = where or (1, self.length - 1, 1, self.width - 1)
        boxes = []
        for _ in range(number):
            x, y = rng.uniform(x0, x1), rng.uniform(y0, y1)
            foot, head = (
                self.at(x, y),
                self.at(x, y, tall * max(0.5, rng.normal(1, 0.1))),
            )
            wide = (foot[1] - head[1]) * 0.2
            box = [
                min(foot[0], head[0]) - wide - pad,
                head[1] - pad,
                max(foot[0], head[0]) + wide + pad,
                foot[1] + pad,
            ]
            boxes.append([v + rng.normal(0, 1.5) for v in box])
        return boxes


@pytest.fixture(scope="module")
def small():
    """A 50 x 33 m field, small enough to be told from full size."""
    field = Field(50, 33)
    return field, field.people()


def measure(field, people, **more):
    return tool.measure(people, field.outline(), VIEW, **more)


def declined(out) -> str:
    """The reason; a declined answer has no size anywhere in its decision."""
    assert out["decision"]["accepted"] is False
    assert set(out["decision"]) == {"accepted", "reason"}
    assert out["decision"]["reason"]
    return out["decision"]["reason"]


@pytest.mark.parametrize(
    ("pitch", "roll", "up", "back", "aside", "length", "width"),
    [
        (22, -1.5, 4.0, 5, 0, 95, 60),
        (17, 2.0, 4.9, 8, 6, 95, 60),
        (27, 0.0, 3.2, 4, -5, 68, 46),
        (24, -3.0, 3.7, 3, 3, 50, 33),
    ],
)
def test_people_give_the_tilt_and_the_length(
    pitch, roll, up, back, aside, length, width
):
    field = Field(length, width, Camera(up, pitch, roll), back=back, aside=aside)
    tilt = tool.tilt_from_people(field.people(), field.outline(), VIEW)
    assert math.degrees(tilt.pitch) == pytest.approx(pitch, abs=0.25)
    assert math.degrees(tilt.roll) == pytest.approx(roll, abs=0.25)
    assert 1.55 / tilt.person == pytest.approx(up, rel=0.03)
    size = tool.size_of(field.points(), VIEW, tilt.pitch, tilt.roll)
    assert size["near_line"] * up == pytest.approx(length, rel=0.03)


def test_points_are_measured_as_an_independent_camera_sees_them():
    field = Field(95, 60)
    pitch, roll, up = field.camera.pitch, field.camera.roll, field.camera.up
    points = field.points(**field.marks())
    size = tool.size_of(points, VIEW, pitch, roll)
    assert size["near_line"] * up == pytest.approx(95)
    assert size["width"] * up == pytest.approx(60)
    assert size["goal_to_goal"] * up == pytest.approx(95)
    marks = tool.camera_by_marks(points, VIEW, pitch, roll)
    assert len(marks) == 5
    assert list(marks.values()) == pytest.approx([up] * 5)


def test_people_on_one_side_only_still_give_the_tilt():
    field = Field(68, 46)
    people = field.people(where=(1, 30, 1, 45))
    try:
        tilt = tool.tilt_from_people(people, field.outline(), VIEW)
    except tool.CannotTell:
        return  # saying nothing is right too
    assert math.degrees(tilt.pitch) == pytest.approx(22, abs=0.5)


def test_boxes_that_are_too_large_move_the_scale_and_the_tilt():
    """Why the numbers are not calibrated: a few pixels too much on each box, and the camera comes out lower."""
    field = Field(50, 33)
    good = tool.tilt_from_people(field.people(), field.outline(), VIEW)
    padded = tool.tilt_from_people(field.people(pad=6), field.outline(), VIEW)
    assert padded.person > 1.02 * good.person
    assert abs(math.degrees(padded.pitch - good.pitch)) > 0.1


# --- what is refused ---


def test_ground_at_or_above_the_horizon_is_refused():
    camera = Camera()
    with pytest.raises(tool.CannotTell, match="horizon"):
        tool.on_ground([[WIDTH / 2, 10.0]], VIEW, camera.pitch, camera.roll)
    level = HEIGHT / 2 - 22 / 180 * WIDTH  # straight ahead and level
    with pytest.raises(tool.CannotTell, match="horizon"):
        tool.on_ground([[WIDTH / 2, level]], VIEW, camera.pitch, 0.0)
    with pytest.raises(tool.CannotTell, match="not a number"):
        tool.on_ground([[math.nan, 1500.0]], VIEW, camera.pitch, camera.roll)


def test_feet_above_the_horizon_are_nobodys_height():
    pitch = math.radians(22)
    bottom = np.radians([20.0, -22.0, -30.0])  # below, at and above the horizon
    got = tool.box_heights(np.zeros(3), bottom, bottom - 0.05, pitch, 0.0)
    assert got[0] > 0
    assert np.isnan(got[1:]).all()


def test_too_few_people_are_a_declined_answer(small):
    field, people = small
    for some in ([], people[:200], [[math.nan] * 4] * 5000):
        assert "too few people" in declined(measure(field, some, points=field.points()))


def test_people_who_are_not_equally_tall_are_refused(small):
    field, people = small
    rng = np.random.default_rng(1)
    boxes = np.array(people)
    part = (boxes[:, 0] // 500 + boxes[:, 3] // 150).astype(int) % 7
    grow = rng.uniform(0.5, 1.6, 7)[part]
    boxes[:, 1] = boxes[:, 3] - (boxes[:, 3] - boxes[:, 1]) * grow
    declined(measure(field, boxes, points=field.points()))


@pytest.mark.parametrize(
    "broken",
    [
        {"success": False},
        {"cost": math.nan},
        {"active_mask": np.array([0, 1, 0])},
        {"x": np.array(tool.HIGHEST)},
        {"jac": np.zeros((30, 3))},
        {"jac": np.full((30, 3), 1e-3) + np.eye(30, 3) * 1e-3},
    ],
)
def test_a_bad_fit_is_refused(small, monkeypatch, broken):
    import scipy.optimize

    field, people = small
    real = scipy.optimize.least_squares

    def worse(*args, **kwargs):
        fit = real(*args, **kwargs)
        fit.update(broken)
        return fit

    monkeypatch.setattr(scipy.optimize, "least_squares", worse)
    declined(measure(field, people, points=field.points()))


def test_an_outline_that_is_none_is_refused(small):
    _, people = small
    for outline in (
        [],
        [[0, 0], [1, 1]],
        [[math.nan, 1]] * 10,
        [[0, 900], [7000, 900], [7000, 2000], [0, 2000]],
    ):
        declined(tool.measure(people, outline, VIEW))


# --- one decision, and diagnostics apart from it ---


def test_an_accepted_answer(small):
    field, people = small
    out = measure(field, people, points=field.points(**field.marks()))
    assert out["decision"]["accepted"] is True
    size = out["decision"]["size_m"]
    assert size["length"] == pytest.approx(50, rel=0.05)
    assert size["width"] == pytest.approx(size["length"] / 1.5, abs=0.1)
    assert size["width_from"] == "usual shape"


def test_corners_count_only_when_a_person_saw_them(small):
    """For the outline and for read points alike."""
    field, people = small
    reason = "nobody saw both near corners"
    assert declined(measure(field, people)) == reason
    assert measure(field, people, outline_confirmed=True)["decision"]["accepted"]
    for seen in ([], ["near_left"], ["near_right"]):
        points = field.points(seen=seen)
        assert declined(measure(field, people, points=points)) == reason
    points = field.points()
    del points["seen"]
    assert declined(measure(field, people, points=points)) == reason
    points = field.points()
    del points["near_right"]  # said to be seen, but not given
    assert declined(measure(field, people, points=points)) == reason


def test_goals_in_one_place_are_a_disagreement(small):
    field, people = small
    marks = field.marks()
    marks["goals"] = [marks["goals"][0]] * 2
    out = measure(field, people, points=field.points(goals=marks["goals"]))
    assert declined(out) == "the touchline and the goals disagree"


def test_markings_are_checked_against_the_scale(small):
    field, people = small
    marks = field.marks()
    out = measure(field, people, points=field.points(**marks | {"circle_m": 25.0}))
    assert declined(out) == "the scale does not fit the circle"
    out = measure(field, people, points=field.points(**marks | {"goal_m": [5.0, 2.44]}))
    assert declined(out) == "the scale does not fit the left goal width"
    for nothing in (0, -18.3, math.inf):
        points = field.points(**marks | {"circle_m": nothing})
        assert (
            declined(measure(field, people, points=points)) == "a marking has no size"
        )


def test_a_marking_without_a_stated_size_takes_no_part(small):
    field, people = small
    marks = field.marks()
    del marks["circle_m"], marks["goal_m"]
    out = measure(field, people, points=field.points(**marks))
    assert out["decision"]["accepted"]
    assert out["diagnostics"]["rulers_that_can_refuse"] == ["goal to goal"]


def test_the_players_height_is_only_checked_when_it_is_not_the_scale(small):
    field, people = small
    out = measure(field, people, points=field.points())
    assert out["diagnostics"]["person_box_m"] == pytest.approx(1.55)
    assert out["diagnostics"]["rulers_that_can_refuse"] == []
    out = measure(field, people, points=field.points(), camera_m=4.0)
    assert out["decision"]["accepted"]
    assert out["diagnostics"]["rulers_that_can_refuse"] == ["person height"]
    out = measure(field, people, points=field.points(), camera_m=6.0)
    assert declined(out) == "players would not be this tall"


@pytest.mark.parametrize(
    ("length", "why"),
    [
        (50, ""),
        (80, ""),
        (81, "it can't be told from full size"),
        (17, "no field is this long"),
        (126, "no field is this long"),
        (math.nan, "no field is this long"),
        (None, "nobody saw both near corners"),
    ],
)
def test_which_lengths_are_accepted(length, why):
    assert tool.why_decline(length, 4.0, seen=tool.CORNERS) == why


def test_the_usual_width():
    assert tool.width_from_length(95) == pytest.approx(60)
    assert tool.width_from_length(68.6) == pytest.approx(45.7)
    assert tool.width_from_length(50) == pytest.approx(33.3, abs=0.1)


def test_what_the_length_and_the_width_hang_on():
    field = Field(95, 60)
    pitch, roll = field.camera.pitch, field.camera.roll
    points = field.points()
    right = tool.size_of(points, VIEW, pitch, roll)
    tilted = tool.size_of(points, VIEW, pitch + math.radians(0.5), roll)
    assert tilted["near_line"] == pytest.approx(right["near_line"], rel=0.02)
    assert tilted["width"] < 0.9 * right["width"]
    degree = WIDTH / 180
    lower = points | {
        n: [points[n][0], points[n][1] + degree] for n in ("near_left", "near_right")
    }
    assert (
        tool.size_of(lower, VIEW, pitch, roll)["near_line"] < 0.9 * right["near_line"]
    )
    lens = PanoramaProjection(WIDTH, HEIGHT, 180 * 1.01)
    wide = tool.size_of(points, lens, pitch, roll)
    assert wide["near_line"] > 1.04 * right["near_line"]


# --- the command ---


@pytest.fixture
def files(tmp_path, small, monkeypatch):
    field, people = small
    monkeypatch.setattr(tool, "git_state", lambda repo: {"commit": "made up"})
    looks = {str(i): [[*box, 0.9]] for i, box in enumerate(people)}
    found = {"src_w": WIDTH, "src_h": HEIGHT, "people": looks}
    (tmp_path / "detections.json").write_text(json.dumps(found))
    (tmp_path / "outline.json").write_text(json.dumps({"polygon": field.outline()}))
    games = {"A": field.points(), "B": field.points(seen=["near_left"])}
    (tmp_path / "points.json").write_text(json.dumps(games))
    return tmp_path


@pytest.fixture
def run(files, capsys):
    def run(*args):
        paths = [str(files / n) for n in ("detections.json", "outline.json")]
        tool.main([*paths, *(str(a) for a in args)])
        return json.loads(capsys.readouterr().out)

    return run


def test_the_command_accepts_and_declines(files, run):
    points = files / "points.json"
    out = run("--every", 1, "--points", points, "--game", "A")
    assert out["decision"]["accepted"] is True
    assert set(out["provenance"]["inputs"]) == {
        "detections.json",
        "outline.json",
        "points.json",
    }
    out = run("--every", 1, "--points", points, "--game", "B")
    assert declined(out) == "nobody saw both near corners"
    assert out["diagnostics"]["metres"]["near_line"] == pytest.approx(50, rel=0.05)
    assert declined(run("--every", 1)) == "nobody saw both near corners"
    assert run("--every", 1, "--outline-confirmed")["decision"]["accepted"] is True
    assert "too few people" in declined(run("--every", 50))


@pytest.mark.parametrize(
    "args",
    [
        ("--camera-height", "0"),
        ("--camera-height", "-4"),
        ("--camera-height", "nan"),
        ("--camera-height", "inf"),
        ("--person-height", "0"),
        ("--person-height", "-1.5"),
        ("--every", "0"),
        ("--every", "-1"),
        ("--camera-height", "4", "--person-height", "1.5"),
        ("--game", "A"),
    ],
)
def test_the_command_refuses_what_makes_no_sense(run, args):
    with pytest.raises(SystemExit) as stopped:
        run(*args)
    assert stopped.value.code == 2
