import json
from hashlib import sha256

import numpy as np
import pytest

from video_grouper.inference import experiment_framer, world_geometry
from video_grouper.inference.world_geometry import (
    PanoramaProjection,
    _touchline_world_points,
    build_field_geometry,
    polygon_sha256,
)
from video_grouper.pipeline.steps.clip_framer import (
    CLOSER_VIEW,
    WIDER_VIEW,
    ClipFramerSettings,
    _read_context,
    solve_clip_framer,
    view_for_recording,
)
from video_grouper.pipeline.steps.render import (
    RenderStepConfig,
    _resolve_geometry,
    config_for_camera_path,
)

FULL_SIZE = {"length": 95.0, "width": 60.0}


def test_frozen_clip_uses_original_grid_sources_and_projection(tmp_path, monkeypatch):
    art = {
        "src_w": 7680,
        "src_h": 2160,
        "fps": 19.805,
        "n_frames": 21,
        "observation_profile": "legacy_reference",
        "candidate_sources": ["B", "Near"],
        "raw_candidate_frames": {
            str(i): [[1822, 438, 0.329, 8, 0], [1823, 439, 0.49, None, 1]]
            for i in range(0, 21, 4)
        },
        "people": {str(i): [[90, 110, 110, 220]] for i in range(0, 21, 4)},
    }
    settings = ClipFramerSettings(
        select_framer_global_offset=71140,
        select_framer_fps=20,
        select_framer_observation_start=4,
        select_framer_observation_end=17,
        select_framer_start=7,
        select_framer_end=15,
    )
    field = tmp_path / "field_polygon.json"
    field.write_text(
        json.dumps({"polygon": [[100, 150]] * 10, "field_size_m": FULL_SIZE}),
        encoding="utf-8",
    )

    def plan(obs, near, start, end, **kwargs):
        assert (start, end) == (71147, 71155)
        assert obs["frames"].tolist() == [71144, 71148, 71152, 71156]
        assert obs["times"].tolist() == [g / 20 for g in obs["frames"]]
        assert (
            obs["balls"][0][0][:3]
            == np.asarray([1822 / 7680, 438 / 2160, 0.329], dtype=np.float32).tolist()
        )
        assert near["71148"] == [[1823, 439, 0.49]]
        assert kwargs["reference_projection"]
        assert not kwargs["recover_camera_track"]
        assert kwargs["near_canvas"] is None
        track = {"frames": [71148, 71152], "ball_xy": [[1822, 438], [1780, 451]]}
        return [[2769.2174, 754.0812, 56.458]] * (end - start), {"fps": 20}, track

    monkeypatch.setattr(experiment_framer, "plan_clip", plan)
    trajectory = tmp_path / "trajectory.json"
    proposal = solve_clip_framer(art, str(field), trajectory, settings)
    path = json.loads(proposal.read_bytes())
    assert len(path["frames"]) == 21
    assert path["frames"][7] == [2769.22, 754.08, 56.46]
    assert json.loads(trajectory.read_bytes())[8] == [1822, 438]
    assert config_for_camera_path(RenderStepConfig(), path).render_experiment_projection


def test_wider_observation_cache_checks_source_and_keeps_full_history(tmp_path):
    field = {"polygon": [[20, 20]] * 10}
    art = {
        "input_binding": {"video_sha256": "source"},
        "observation_profile": "legacy_reference",
        "model": {"sha256": "B", "evidence_sha256": {"person": "person"}},
        "near_checkpoint_sha256": "near",
    }
    obs = {"width": 7680, "height": 2160, "frames": np.asarray([8, 12])}
    context = {
        "schema": "clip-framer-context/1",
        "source_sha256": "source",
        "field_sha256": polygon_sha256(np.asarray(field["polygon"], dtype=float)),
        "observation_profile": "legacy_reference",
        "ball_model_sha256": "B",
        "person_model_sha256": "person",
        "near_checkpoint_sha256": "near",
        "observations": {
            "width": 7680,
            "height": 2160,
            "frames": [0, 4, 8, 12, 16],
            "times": [0, 0.2, 0.4, 0.6, 0.8],
            "balls": [[]] * 5,
            "player_boxes": [[]] * 5,
        },
        "near": {"8": [], "12": []},
    }
    cache = tmp_path / "context.json"
    data = json.dumps(context).encode()
    cache.write_bytes(data)
    settings = ClipFramerSettings(
        select_framer_context_path=str(cache),
        select_framer_context_sha256=sha256(data).hexdigest(),
    )
    cached, near, _ = _read_context(art, field, settings, obs)
    assert cached["frames"].tolist() == [0, 4, 8, 12, 16]
    assert near == {"8": [], "12": []}
    with pytest.raises(ValueError, match="different|another"):
        _read_context(
            art | {"input_binding": {"video_sha256": "other"}}, field, settings, obs
        )


def test_blank_edge_bounds_are_the_same_on_threads(monkeypatch):
    """The blank-edge checks run on threads; the bounds match a serial run."""
    # A curved touchline, as a wide lens sees it, so the leveled panorama (the
    # production warp path) is built.
    xs = np.linspace(200, 1720, 9)
    top = np.c_[xs, 300 - 60 * np.cos((xs - 960) / 960 * np.pi / 2)]
    bottom = np.c_[xs[::-1], 520 - 10 * np.cos((xs[::-1] - 960) / 960 * np.pi / 2)]
    polygon = np.r_[top, bottom].astype(np.float32)
    geometry = _resolve_geometry(
        1920, 540, RenderStepConfig(render_experiment_projection=True), polygon
    )
    assert geometry.leveled_pano is not None
    pan = np.linspace(-35.0, 35.0, 41)
    lens = np.linspace(50.0, 70.0, 41)
    lim = experiment_framer.SRC_HFOV * 540 / 1920 / 2

    def bounds(threads):
        monkeypatch.setattr(experiment_framer, "BLANK_THREADS", threads)
        return experiment_framer.blank_bounds(
            polygon, 1920, 540, pan, lens, -lim, lim, 0.04
        )

    serial, threaded = bounds(1), bounds(4)
    assert np.array_equal(serial[0], threaded[0])
    assert np.array_equal(serial[1], threaded[1])
    assert np.all(serial[1] >= serial[0])


def test_a_recording_with_too_few_pixels_keeps_the_wider_view():
    assert view_for_recording("auto", 7680) == CLOSER_VIEW
    assert view_for_recording("auto", 4096) == WIDER_VIEW
    assert view_for_recording("closer", 4096) == CLOSER_VIEW
    assert view_for_recording("wider", 7680) == WIDER_VIEW


@pytest.mark.parametrize(
    ("profile", "settings", "narrowest", "across_m"),
    [
        ("production", {}, 22.0, 32.0),
        ("production", {"select_framer_view": "wider"}, 36.0, 45.0),
        ("production", {"select_framer_path": {"lens_min_deg": 28.0}}, 28.0, 32.0),
        ("legacy_reference", {}, 36.0, 45.0),  # repeats an older result exactly
    ],
)
def test_the_view_reaches_the_camera_planner(
    tmp_path, monkeypatch, profile, settings, narrowest, across_m
):
    art = {"src_w": 7680, "src_h": 2160, "fps": 20.0, "n_frames": 9}
    art["observation_profile"] = profile
    art["frames"] = {str(i): [[1822, 438, 0.329, 8]] for i in (0, 4, 8)}
    art["people"] = {str(i): [[90, 110, 110, 220]] for i in (0, 4, 8)}
    field = tmp_path / "field_polygon.json"
    field.write_text(
        json.dumps({"polygon": [[100, 150]] * 10, "field_size_m": FULL_SIZE}),
        encoding="utf-8",
    )
    asked = {}

    def plan(obs, near, start, end, **kwargs):
        asked["path"] = kwargs["path_cfg"]
        track = {"frames": [0, 4], "ball_xy": [[1822, 438], [1780, 451]]}
        return [[2769.0, 754.0, 40.0]] * (end - start), {"fps": 20}, track

    monkeypatch.setattr(experiment_framer, "plan_clip", plan)
    solve_clip_framer(
        art, str(field), tmp_path / "trajectory.json", ClipFramerSettings(**settings)
    )
    assert asked["path"].lens_min_deg == narrowest
    assert asked["path"].view_width_m == across_m


@pytest.mark.parametrize(
    ("profile", "settings", "only_beside"),
    [
        ("production", {}, False),
        ("production", {"select_framer_doubt_far_balls": "beside_the_field"}, True),
        (
            "legacy_reference",  # repeats an older result exactly
            {"select_framer_doubt_far_balls": "beside_the_field"},
            False,
        ),
    ],
)
def test_which_far_balls_are_doubted_reaches_the_ball_path(
    tmp_path, monkeypatch, profile, settings, only_beside
):
    art = {"src_w": 7680, "src_h": 2160, "fps": 20.0, "n_frames": 9}
    art["observation_profile"] = profile
    art["frames"] = {str(i): [[1822, 438, 0.329, 8]] for i in (0, 4, 8)}
    art["people"] = {str(i): [[90, 110, 110, 220]] for i in (0, 4, 8)}
    field = tmp_path / "field_polygon.json"
    field.write_text(
        json.dumps({"polygon": [[100, 150]] * 10, "field_size_m": FULL_SIZE}),
        encoding="utf-8",
    )
    asked = {}

    def plan(obs, near, start, end, **kwargs):
        asked["track"] = kwargs["track_cfg"]
        track = {"frames": [0, 4], "ball_xy": [[1822, 438], [1780, 451]]}
        return [[2769.0, 754.0, 40.0]] * (end - start), {"fps": 20}, track

    monkeypatch.setattr(experiment_framer, "plan_clip", plan)
    solve_clip_framer(
        art, str(field), tmp_path / "trajectory.json", ClipFramerSettings(**settings)
    )
    assert asked["track"].play_only_beside is only_beside


@pytest.mark.parametrize(
    ("settings", "asked_for"),
    [({}, None), ({"select_framer_hold_exits": True}, True)],
)
def test_holding_where_the_ball_left_is_asked_only_when_set(
    tmp_path, monkeypatch, settings, asked_for
):
    art = {"src_w": 7680, "src_h": 2160, "fps": 20.0, "n_frames": 9}
    art["observation_profile"] = "production"
    art["hare"] = {"way": "b-hare2s-prev"}
    art["frames"] = {str(i): [[1822, 438, 0.329, 8]] for i in (0, 4, 8)}
    art["people"] = {str(i): [[90, 110, 110, 220]] for i in (0, 4, 8)}
    field = tmp_path / "field_polygon.json"
    field.write_text(
        json.dumps({"polygon": [[100, 150]] * 10, "field_size_m": FULL_SIZE}),
        encoding="utf-8",
    )
    asked = {}

    def plan(obs, near, start, end, **kwargs):
        asked.update(kwargs)
        track = {"frames": [0, 4], "ball_xy": [[1822, 438], [1780, 451]]}
        return [[2769.0, 754.0, 40.0]] * (end - start), {"fps": 20}, track

    monkeypatch.setattr(experiment_framer, "plan_clip", plan)
    solve_clip_framer(
        art, str(field), tmp_path / "trajectory.json", ClipFramerSettings(**settings)
    )
    assert asked.get("hold_exits") is asked_for


def test_holding_moves_the_camera_and_leaves_the_balls_track_alone(tmp_path):
    outline = [
        [185, 1199], [2534, 1378], [3726, 1360], [5362, 1319], [7452, 1235],
        [5805, 454], [4427, 245], [3714, 203], [3253, 227], [2318, 322],
    ]  # fmt: skip
    field = tmp_path / "field_polygon.json"
    field.write_text(
        json.dumps({"polygon": outline, "field_size_m": FULL_SIZE}), encoding="utf-8"
    )
    # a ball runs to the near left corner, is out of sight for 8 s, and runs back
    places = {t: 1900 - 8 * t for t in range(0, 201, 8)}
    places |= {t: 300 + 8 * (t - 360) for t in range(360, 561, 8)}
    art = {"src_w": 7680, "src_h": 2160, "fps": 20.0, "n_frames": 561}
    art["observation_profile"] = "production"
    art["hare"] = {"way": "b-hare2s-prev"}
    art["frames"] = {
        str(t): [[places[t], 1200, 0.9, 20]] if t in places else []
        for t in range(0, 561, 8)
    }
    art["people"] = {
        t: [[3800, 700, 3840, 800], [4000, 700, 4040, 800]] for t in art["frames"]
    }
    out = {}
    for hold in (False, True):
        folder = tmp_path / str(hold)
        folder.mkdir()
        path = solve_clip_framer(
            art,
            str(field),
            folder / "trajectory.json",
            ClipFramerSettings(select_framer_hold_exits=hold),
        )
        out[hold] = (
            (folder / "clip-framer-track.json").read_bytes(),
            (folder / "trajectory.json").read_bytes(),
            json.loads(path.read_bytes())["frames"],
        )
    assert out[False][0] == out[True][0]
    assert out[False][1] == out[True][1]
    assert out[False][2] != out[True][2]


def _outline_from(metres_behind: float, metres_up: float) -> np.ndarray:
    """The ten outline points of a 95 x 60 m field, seen from behind the middle of its near line."""
    ground = _touchline_world_points(95.0, 60.0)
    rays = np.column_stack(
        [
            ground[:, 0] - 47.5,
            np.full(len(ground), metres_up),
            ground[:, 1] + metres_behind,
        ]
    )
    return PanoramaProjection(7680, 2160).rays_to_pixels(rays)


def _plan_a_ball_along_the_middle(folder, outline):
    """The shipped step without a Near detector, on a ball that rolls along the middle of the outline."""
    folder.mkdir()
    field = folder / "field_polygon.json"
    field.write_text(
        json.dumps(
            {
                "polygon": np.asarray(outline).tolist(),
                "field_size_m": FULL_SIZE,
            }
        ),
        encoding="utf-8",
    )
    row = float(np.mean(np.asarray(outline)[[2, 7], 1]))
    art = {"src_w": 7680, "src_h": 2160, "fps": 20.0, "n_frames": 161}
    art["observation_profile"] = "production"
    art["frames"] = {str(t): [[3000 + 8 * t, row, 0.9, 20]] for t in range(0, 161, 8)}
    art["people"] = {t: [[3800, row - 100, 3840, row]] for t in art["frames"]}
    path = solve_clip_framer(
        art, str(field), folder / "trajectory.json", ClipFramerSettings()
    )
    return np.asarray(json.loads(path.read_bytes())["frames"], dtype=float)


def test_an_outline_that_fails_the_planar_fit_still_gets_a_camera_path(tmp_path):
    """A camera close to the near line sees it bowed, and only the fit on viewing rays holds there."""
    outline = _outline_from(metres_behind=5.0, metres_up=2.0)
    size = {"field_length_m": 95.0, "field_width_m": 60.0}
    assert not build_field_geometry(outline, **size).valid
    sized = build_field_geometry(outline, **size, image_size=(7680, 2160))
    assert sized.valid
    assert sized.panorama is not None  # the fit on viewing rays

    path = _plan_a_ball_along_the_middle(tmp_path / "close", outline)

    assert path.shape == (161, 3)
    assert np.isfinite(path).all()
    # the ball is in the picture from the first frame to the last, across and up and down
    ball_x, ball_y = 3000 + 8 * np.arange(161), np.mean(outline[[2, 7], 1])
    half_view = path[:, 2] / 2 / 180 * 7680
    assert (np.abs(path[:, 0] - ball_x) < half_view).all()
    assert (np.abs(path[:, 1] - ball_y) < half_view * 9 / 16).all()


@pytest.mark.parametrize(
    ("metres_behind", "metres_up"),
    [(25.0, 8.0), (8.0, 2.0)],  # a good fit, and one just inside the limit
)
def test_an_outline_that_passes_the_planar_fit_is_planned_as_without_the_size(
    tmp_path, monkeypatch, metres_behind, metres_up
):
    outline = _outline_from(metres_behind, metres_up)
    seen, sizes = [], []

    def build(polygon, **options):
        sizes.append(options["image_size"])
        seen.append(build_field_geometry(polygon, **options))
        return seen[-1]

    def build_without_the_size(polygon, **options):
        return build(polygon, **options | {"image_size": None})

    monkeypatch.setattr(experiment_framer, "build_field_geometry", build)
    now = _plan_a_ball_along_the_middle(tmp_path / "now", outline)
    monkeypatch.setattr(
        experiment_framer, "build_field_geometry", build_without_the_size
    )
    before = _plan_a_ball_along_the_middle(tmp_path / "before", outline)

    assert sizes == [(7680, 2160), None]
    first, second = seen
    assert first.valid and second.valid
    assert first.panorama is None and second.panorama is None
    assert first.h_img2world.tobytes() == second.h_img2world.tobytes()
    assert first.h_world2img.tobytes() == second.h_world2img.tobytes()
    assert now.tobytes() == before.tobytes()
    for name in ("clip-framer-track.json", "trajectory.json"):
        assert (tmp_path / "now" / name).read_bytes() == (
            tmp_path / "before" / name
        ).read_bytes()


def test_an_outline_that_fails_both_fits_is_refused(tmp_path, monkeypatch):
    outline = _outline_from(metres_behind=5.0, metres_up=2.0)
    # the inner points of the near line, all pushed to its left end
    outline[1:4, 0] = outline[0, 0] + np.array([50.0, 100.0, 150.0])
    size = {"field_length_m": 95.0, "field_width_m": 60.0}
    assert not build_field_geometry(outline, **size, image_size=(7680, 2160)).valid
    tried = []
    fit = world_geometry._fit_ray_homography

    def fit_on_rays(*args):
        tried.append(fit(*args))
        return tried[-1]

    monkeypatch.setattr(world_geometry, "_fit_ray_homography", fit_on_rays)
    with pytest.raises(ValueError, match="Invalid field geometry"):
        _plan_a_ball_along_the_middle(tmp_path / "crooked", outline)
    assert len(tried) == 1  # the planar fit failed, and the other one was tried
