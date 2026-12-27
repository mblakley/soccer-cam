import json
from hashlib import sha256

import numpy as np
import pytest

from video_grouper.inference import experiment_framer
from video_grouper.inference.world_geometry import polygon_sha256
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
    field.write_text(json.dumps({"polygon": [[100, 150]] * 10}), encoding="utf-8")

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
    field.write_text(json.dumps({"polygon": [[100, 150]] * 10}), encoding="utf-8")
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
    field.write_text(json.dumps({"polygon": [[100, 150]] * 10}), encoding="utf-8")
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
    field.write_text(json.dumps({"polygon": [[100, 150]] * 10}), encoding="utf-8")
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
    field.write_text(json.dumps({"polygon": outline}), encoding="utf-8")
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
