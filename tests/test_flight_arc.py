"""Gravity arcs over lost ball flights (video_grouper/inference/flight_arc.py) and their use in
the framer's ball track."""

import numpy as np
import pytest

from video_grouper.inference.experiment_framer import TrackConfig, lift_flights
from video_grouper.inference.flight_arc import (
    GRAVITY_MPS2,
    arc_offsets_px,
    flight_supported,
    lift_m,
    up_directions,
)
from video_grouper.inference.world_geometry import (
    PanoramaProjection,
    _touchline_world_points,
    build_field_geometry,
)

W_PX, H_PX = 7680, 2160
LENGTH, WIDTH = 95.0, 60.0


class PanoramaCamera:
    """A synthetic camera on the near touchline that films the field as an equirectangular
    panorama (the source's projection), pitched down and optionally rolled."""

    def __init__(self, roll_deg: float = 0.0, pitch_deg: float = 15.0):
        p, r = np.radians(pitch_deg), np.radians(roll_deg)
        forward = np.array([0.0, np.cos(p), -np.sin(p)])
        right = np.array([1.0, 0.0, 0.0])
        down = np.cross(forward, right)
        self.right = np.cos(r) * right + np.sin(r) * down
        self.down = -np.sin(r) * right + np.cos(r) * down
        self.forward = forward
        self.centre = np.array([LENGTH / 2, -12.0, 4.0])
        self.proj = PanoramaProjection(W_PX, H_PX)

    def pixels(self, world_xyz: np.ndarray) -> np.ndarray:
        v = np.asarray(world_xyz, float).reshape(-1, 3) - self.centre
        rays = np.column_stack([v @ self.right, v @ self.down, v @ self.forward])
        return self.proj.rays_to_pixels(rays)

    def geometry(self):
        ground = _touchline_world_points(LENGTH, WIDTH)
        polygon = self.pixels(np.column_stack([ground, np.zeros(len(ground))]))
        geom = build_field_geometry(polygon, LENGTH, WIDTH, image_size=(W_PX, H_PX))
        assert geom.valid
        return geom


def _ground(xy) -> np.ndarray:
    xy = np.asarray(xy, float).reshape(-1, 2)
    return np.column_stack([xy, np.zeros(len(xy))])


def test_lift_is_zero_at_the_ends_and_peaks_at_g_t_squared_over_8():
    t = np.array([0.0, 0.5, 1.0, 2.0])
    np.testing.assert_allclose(
        lift_m(t, 2.0), [0.0, 0.5 * GRAVITY_MPS2 * 0.5 * 1.5, GRAVITY_MPS2 / 2, 0.0]
    )
    assert lift_m(np.array([1.0]), 2.0)[0] == pytest.approx(GRAVITY_MPS2 * 4 / 8)


@pytest.mark.parametrize("roll_deg", [0.0, 6.0, -6.0])
def test_up_follows_the_cameras_own_vertical(roll_deg):
    cam = PanoramaCamera(roll_deg=roll_deg)
    geom = cam.geometry()
    spots = np.array([[20.0, 15.0], [47.5, 30.0], [75.0, 45.0], [10.0, 50.0]])
    base = cam.pixels(_ground(spots))
    true = cam.pixels(_ground(spots) + [0.0, 0.0, 0.5]) - base
    true /= np.linalg.norm(true, axis=1, keepdims=True)
    got = up_directions(geom, base, (W_PX, H_PX))
    angle = np.degrees(np.arccos(np.clip(np.sum(got * true, axis=1), -1, 1)))
    assert angle.max() < 1.0
    if roll_deg:
        # a rolled camera's vertical is visibly not straight up the image
        assert np.degrees(np.arccos(-got[:, 1])).max() > 5.0


def test_up_is_straight_up_the_image_without_the_image_size():
    geom = PanoramaCamera().geometry()
    np.testing.assert_allclose(
        up_directions(geom, [[3000.0, 900.0]], None), [[0.0, -1.0]]
    )


def test_arc_rises_by_the_flight_height_in_ball_sized_pixels():
    geom = PanoramaCamera().geometry()
    chord = np.array([[3800.0, 1100.0], [3900.0, 1050.0]])
    t = np.array([0.5, 1.0])
    off = arc_offsets_px(geom, chord, t, 2.0, (W_PX, H_PX))
    px_per_m = geom.expected_ball_diameter_px(chord) / geom.ball_diameter_m
    np.testing.assert_allclose(
        np.linalg.norm(off, axis=1), lift_m(t, 2.0) * px_per_m, rtol=1e-9
    )
    assert np.all(off[:, 1] < 0)  # up the image


def _gap(geom, n=9, duration=2.0):
    """A chord across n frames and the arc over it."""
    times = np.linspace(0.0, duration, n)
    chord = np.column_stack(
        [np.linspace(3000.0, 4200.0, n), np.linspace(900.0, 1000.0, n)]
    )
    off = arc_offsets_px(geom, chord[1:-1], times[1:-1], duration, (W_PX, H_PX))
    return times, chord, off


def test_flight_supported_needs_candidates_on_the_arc():
    geom = PanoramaCamera().geometry()
    _, chord, off = _gap(geom)
    inner = chord[1:-1]
    diam = geom.expected_ball_diameter_px(inner)
    on_arc = [np.array([[*(c + o), 0.1]]) for c, o in zip(inner, off, strict=True)]
    on_chord = [np.array([[*c, 0.1]]) for c in inner]
    nothing = [np.zeros((0, 3)) for _ in inner]
    assert flight_supported(inner, off, on_arc, diam)
    assert not flight_supported(inner, off, on_chord, diam)
    assert not flight_supported(inner, off, nothing, diam)
    # one weak candidate on the arc outweighs none on the chord
    one = nothing[:3] + on_arc[3:4] + nothing[4:]
    assert flight_supported(inner, off, one, diam)


def test_framer_lifts_only_supported_gaps():
    geom = PanoramaCamera().geometry()
    times, chord, off = _gap(geom)
    n = len(times)
    choice = np.full(n, -1)
    choice[[0, -1]] = 0
    is_link = np.zeros(n, bool)
    is_link[-1] = True
    xy = chord.copy()
    ends = (
        [np.array([[*chord[0], 0.9]])]
        + [None] * (n - 2)
        + [np.array([[*chord[-1], 0.9]])]
    )

    def rows(inner):
        return [ends[0], *inner, ends[-1]]

    on_arc = [
        np.array([[*(c + o), 0.1]]) for c, o in zip(chord[1:-1], off, strict=True)
    ]
    on_chord = [np.array([[*c, 0.1]]) for c in chord[1:-1]]
    cfg = TrackConfig()

    lifted_xy, lifted = lift_flights(
        times, rows(on_arc), choice, is_link, xy, geom, cfg, (W_PX, H_PX)
    )
    assert lifted[1:-1].all() and not lifted[[0, -1]].any()
    np.testing.assert_allclose(lifted_xy[1:-1], chord[1:-1] + off)
    np.testing.assert_allclose(lifted_xy[[0, -1]], chord[[0, -1]])

    kept_xy, kept = lift_flights(
        times, rows(on_chord), choice, is_link, xy, geom, cfg, (W_PX, H_PX)
    )
    assert not kept.any()
    np.testing.assert_allclose(kept_xy, chord)

    off_cfg = TrackConfig(flight_arc=False)
    _, none = lift_flights(
        times, rows(on_arc), choice, is_link, xy, geom, off_cfg, (W_PX, H_PX)
    )
    assert not none.any()


def test_plan_clip_puts_the_arc_in_the_track_and_keeps_the_camera_on_the_fill():
    pytest.importorskip("scipy")
    from video_grouper.inference.experiment_framer import plan_clip
    from video_grouper.inference.field_size import FieldSize

    cam = PanoramaCamera()
    ground = _touchline_world_points(LENGTH, WIDTH)
    polygon = cam.pixels(np.column_stack([ground, np.zeros(len(ground))]))
    # every 4th source frame at 20 fps: a roll, a 1.6 s flight the detector loses, a roll
    frames = list(range(0, 84, 4))
    times = [f / 20.0 for f in frames]
    path = {k: (30.0 + 0.3 * k, 25.0) for k in range(6)}
    path.update({k: (46.0 + 0.3 * (k - 13), 30.0) for k in range(13, 21)})
    px = {k: cam.pixels(_ground([p]))[0] for k, p in path.items()}
    geom = build_field_geometry(polygon, LENGTH, WIDTH)
    gap = list(range(6, 13))
    t = np.array([times[k] - times[5] for k in gap])
    # the framer's straight fill runs along the ground between the two rows
    wa, wb = geom.image_to_world(np.array([px[5], px[13]]))
    f = t / (times[13] - times[5])
    chord = geom.world_to_image(wa + f[:, None] * (wb - wa))
    arc = chord + arc_offsets_px(geom, chord, t, times[13] - times[5], (W_PX, H_PX))

    def row(p, score):
        return [p[0] / W_PX, p[1] / H_PX, score, 0.003, 0.0]

    balls = [[row(px[k], 0.9)] if k in px else [] for k in range(len(frames))]
    for k, p in zip(gap, arc, strict=True):
        balls[k] = [row(p, 0.08)]  # the detector's weak rows on the ball in the air
    obs = {
        "frames": frames,
        "times": times,
        "balls": balls,
        "player_boxes": [[] for _ in frames],
        "field": (polygon / [W_PX, H_PX]).tolist(),
        "width": W_PX,
        "height": H_PX,
    }
    size = FieldSize(LENGTH, WIDTH, "prior:11v11")
    on = plan_clip(obs, None, 0, 81, hybrid=False, field_size=size)
    off = plan_clip(
        obs,
        None,
        0,
        81,
        hybrid=False,
        field_size=size,
        track_cfg=TrackConfig(flight_arc=False),
    )
    np.testing.assert_allclose(on[0], off[0])  # the camera does not move with the arc
    assert on[1]["flight_arc_frames"] == len(gap)
    assert off[1]["flight_arc_frames"] == 0
    np.testing.assert_allclose(np.asarray(on[2]["ball_xy"])[gap], arc, atol=1e-6)
    np.testing.assert_allclose(np.asarray(off[2]["ball_xy"])[gap], chord, atol=1e-6)


@pytest.mark.parametrize(("depth", "near"), [(0.0, True), (58.0, False)])
def test_the_closer_view_holds_far_play_in_the_middle_and_a_near_ball_low(depth, near):
    """A still ball near the camera or far from it: where in the picture is it?"""
    pytest.importorskip("scipy")
    from video_grouper.inference.experiment_framer import PathConfig, plan_clip
    from video_grouper.inference.field_size import FieldSize
    from video_grouper.pipeline.steps.clip_framer import CLOSER_VIEW, WIDER_VIEW

    cam = PanoramaCamera()
    ground = _touchline_world_points(LENGTH, WIDTH)
    polygon = cam.pixels(np.column_stack([ground, np.zeros(len(ground))]))
    ball = cam.pixels(_ground([(LENGTH / 2, depth)]))[0]
    frames = list(range(0, 84, 4))
    row = [ball[0] / W_PX, ball[1] / H_PX, 0.9, 0.003, 0.0]
    obs = {
        "frames": frames,
        "times": [f / 20.0 for f in frames],
        "balls": [[row] for _ in frames],
        "player_boxes": [[] for _ in frames],
        "field": (polygon / [W_PX, H_PX]).tolist(),
        "width": W_PX,
        "height": H_PX,
    }

    def place(view):
        """The view's width, and the ball's height in it: -1 the top edge, 1 the bottom."""
        size = FieldSize(LENGTH, WIDTH, "prior:11v11")
        cfg = PathConfig(relax_caps_on_failure=True, **view)
        plan = plan_clip(obs, None, 0, 81, hybrid=False, field_size=size, path_cfg=cfg)
        _, y, lens = plan[0][40]
        return lens, (ball[1] - y) / (lens / 2 * 9 / 16 * W_PX / 180)

    lens, low = place(CLOSER_VIEW)
    assert lens < place(WIDER_VIEW)[0]
    if near:  # players behind the ball stay in view
        assert lens >= 1.5 * CLOSER_VIEW["lens_min_deg"] and 0.14 <= low <= 0.36
    else:
        assert abs(low) <= 0.11
