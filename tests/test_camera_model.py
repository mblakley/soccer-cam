import numpy as np
import pytest

from video_grouper.inference.camera_model import (
    CAMERA_MODELS,
    CameraModel,
    Lens,
    LensSpec,
    Pose,
    camera_model_for,
    field_lines,
    fit_lens_and_poses,
    fit_pose,
    line_residuals,
)

SIZE = (3840, 1080)
LENS = Lens(
    hfov_deg=(87.0, 89.5),
    seam=0.505,
    centre=((0.26, 0.52), (0.74, 0.49)),
    k=((0.03, -0.01), (0.025, 0.0)),
    seam_rotvec=(0.0, 0.004, 0.002),
)
POSE = Pose((-0.33, 0.04, 0.02), (49.0, -6.0, 7.0), 98.0, 60.0)


def _line_pixels(cam, n=40):
    lines = {}
    for name, (a, b) in field_lines(cam.pose.length_m, cam.pose.width_m).items():
        t = np.linspace(0.02, 0.98, n)[:, None]
        px = cam.project(np.asarray(a) + t * (np.asarray(b) - np.asarray(a)))
        ok = (
            (px[:, 0] > 2)
            & (px[:, 0] < SIZE[0] - 2)
            & (px[:, 1] > 2)
            & (px[:, 1] < SIZE[1] - 2)
        )
        lines[name] = px[ok]
    return lines


def test_pixel_ray_round_trip_on_both_halves():
    cam = CameraModel(LENS, POSE, *SIZE)
    pts = np.array([[300.0, 700.0], [1800.0, 600.0], [2100.0, 650.0], [3500.0, 800.0]])
    ground = cam.ground(pts)
    assert np.all(np.isfinite(ground))
    np.testing.assert_allclose(cam.project(ground), pts, atol=0.05)


def test_ball_on_the_ground_agrees_with_its_size():
    cam = CameraModel(LENS, POSE, *SIZE)
    ball = np.array([[30.0, 20.0, 0.11], [70.0, 50.0, 0.11]])
    px = cam.project(ball)
    d = cam.expected_diameter_px(ball)
    np.testing.assert_allclose(cam.point_from_size(px, d), ball, atol=1e-6)


def test_ball_in_the_air_projects_beyond_its_ground_point():
    cam = CameraModel(LENS, POSE, *SIZE)
    up = np.array(
        [[50.0, 40.0, 4.0]]
    )  # below the camera: its ray still meets the ground
    px = cam.project(up)
    assert cam.ground(px)[0, 1] > 40.0  # the ground point of its ray lies farther away
    high = np.array(
        [[50.0, 40.0, 9.0]]
    )  # above the camera: its ray never meets the ground
    assert np.isnan(cam.ground(cam.project(high))).all()
    np.testing.assert_allclose(
        cam.point_from_size(px, cam.expected_diameter_px(up)), up, atol=1e-6
    )


def test_line_residual_is_zero_on_the_line_and_grows_off_it():
    cam = CameraModel(LENS, POSE, *SIZE)
    a, b = field_lines(98.0, 60.0)["far"]
    on = cam.project(np.array([[20.0, 60.0], [60.0, 60.0]]))
    np.testing.assert_allclose(cam.line_residual_px(on, a, b), 0.0, atol=1e-6)
    off = on + [0.0, 10.0]
    assert np.all(np.abs(cam.line_residual_px(off, a, b)) > 5.0)


def test_fit_recovers_pose_and_lens_from_lines():
    pytest.importorskip("scipy")
    truth = CameraModel(LENS, POSE, *SIZE)
    lines = _line_pixels(truth)
    spec = LensSpec(
        name="test",
        video_format="test_segments",
        size=SIZE,
        seed=Lens(),
        lo=(
            80,
            80,
            0.45,
            0.1,
            0.3,
            0.6,
            0.3,
            -0.2,
            -0.1,
            -0.2,
            -0.1,
            -0.02,
            -0.02,
            -0.02,
        ),
        hi=(100, 100, 0.55, 0.4, 0.7, 0.9, 0.7, 0.2, 0.1, 0.2, 0.1, 0.02, 0.02, 0.02),
        sigma=(
            5,
            5,
            0.01,
            0.02,
            0.02,
            0.02,
            0.02,
            0.05,
            0.05,
            0.05,
            0.05,
            0.01,
            0.01,
            0.01,
        ),
    )
    pose0, _ = fit_pose(spec.seed, SIZE, lines, length_m=95.0, width_m=60.0)
    lens, (pose,) = fit_lens_and_poses(
        [
            {
                "video_format": "test_segments",
                "size": SIZE,
                "lines": lines,
                "pose": pose0,
            }
        ],
        spec,
    )
    res = np.concatenate(list(line_residuals(lens, pose, SIZE, lines).values()))
    assert np.max(np.abs(res)) < 1.0


def test_each_camera_model_has_its_own_lens_spec():
    reolink = camera_model_for("reolink_segments", 7680, 2160)
    dahua = camera_model_for("dahua_segments", 4096, 1800)
    assert reolink.name == "reolink_duo_7680" and dahua.name == "dahua_4096"
    assert reolink is not dahua and reolink.lo != dahua.lo and reolink.hi != dahua.hi
    with pytest.raises(ValueError):
        camera_model_for("dahua_segments", 7680, 2160)  # format and size must agree
    with pytest.raises(ValueError):
        camera_model_for("unknown_segments", 7680, 2160)
    for spec in CAMERA_MODELS.values():
        v = spec.seed.to_vector()
        assert len(spec.lo) == len(spec.hi) == len(spec.sigma) == len(v)
        assert np.all(np.asarray(spec.lo) < v) and np.all(v < np.asarray(spec.hi))


def test_shared_lens_fit_refuses_another_models_games():
    pytest.importorskip("scipy")
    dahua = CAMERA_MODELS["dahua_4096"]
    game = {
        "video_format": "reolink_segments",
        "size": (7680, 2160),
        "lines": {},
        "pose": POSE,
    }
    with pytest.raises(ValueError):
        fit_lens_and_poses([game], dahua)
    # the right size is not enough: the video format must name the same camera model
    game = {
        "video_format": "reolink_segments",
        "size": (4096, 1800),
        "lines": {},
        "pose": POSE,
    }
    with pytest.raises(ValueError):
        fit_lens_and_poses([game], dahua)


def test_distort_inverts_undistort_and_refuses_outside_monotonic_range():
    cam = CameraModel(LENS, POSE, *SIZE)
    rng = np.random.default_rng(1)
    px = rng.uniform([0, 0], SIZE, size=(500, 2))
    back = cam.distort(cam.undistort(px), cam._half(px[:, 0]))
    assert np.max(np.abs(back - px)) < 0.05
    # a lens past its monotonic range has no source pixel there: NaN, never a wrong pixel
    bent = CameraModel(
        Lens(centre=((0.05, 0.5), (0.75, 0.5)), k=((-0.5, -0.3), (0.0, 0.0))),
        POSE,
        *SIZE,
    )
    c = np.array([0.05 * SIZE[0], 0.5 * SIZE[1]])
    inside = c + [0.2 * SIZE[0] / 2, 0.0]  # radius 0.2: on the monotonic branch
    back = bent.distort(bent.undistort(inside[None]), np.array([0]))
    assert np.max(np.abs(back - inside)) < 0.05
    # the branch's largest radius is about 0.48; an ideal point at 0.9 has no source pixel
    beyond = (c + [0.9 * SIZE[0] / 2, 0.0])[None]
    assert np.isnan(bent.distort(beyond, np.array([0]))).all()


def test_project_marks_points_behind_the_camera():
    cam = CameraModel(LENS, POSE, *SIZE)
    behind = np.array(
        [[49.0, -40.0, 0.0]]
    )  # well behind the camera, off its 180 degrees
    assert np.isnan(cam.project(behind)).all()
    assert np.isfinite(cam.project(np.array([[49.0, 30.0, 0.0]]))).all()


def test_wide_halves_round_trip_their_edge_pixels():
    for hfov in ((100.0, 100.0), (120.0, 118.0)):
        cam = CameraModel(Lens(hfov_deg=hfov), POSE, *SIZE)
        px = np.array([[5.0, 500.0], [SIZE[0] - 5.0, 500.0], [SIZE[0] * 0.25, 600.0]])
        world = np.asarray(cam.pose.centre) + 10.0 * cam.rays(px)
        assert np.max(np.abs(cam.project(world) - px)) < 0.05


def test_height_prior_is_soft_and_leaves_an_in_box_height_alone():
    pytest.importorskip("scipy")
    from video_grouper.inference.camera_model import HEIGHT_PRIOR_M, _height_penalty

    inside = Pose(POSE.rotvec, (49.0, -6.0, 4.3), 98.0, 60.0)
    assert not _height_penalty(inside, HEIGHT_PRIOR_M, 100).any()
    above = Pose(POSE.rotvec, (49.0, -6.0, 5.9), 98.0, 60.0)
    pen = _height_penalty(above, HEIGHT_PRIOR_M, 100)
    assert len(pen) == 100 and pen[0] == pytest.approx(1.0)  # 1 px per point per metre
    assert len(_height_penalty(above, None, 100)) == 0

    ideal = Lens()
    sized = {"length_m": 98.0, "width_m": 60.0, "height_prior_m": HEIGHT_PRIOR_M}
    lines = _line_pixels(CameraModel(ideal, inside, *SIZE))
    pose, _ = fit_pose(ideal, SIZE, lines, **sized)
    assert pose.centre[2] == pytest.approx(4.3, abs=0.05)

    # clean lines from a camera 7 m up overrule the prior: the height stays well above the
    # box and the length moves by under 3 %
    high = _line_pixels(CameraModel(ideal, POSE, *SIZE))
    held, res = fit_pose(ideal, SIZE, high, **sized)
    assert held.centre[2] > 6.5
    assert held.length_m == pytest.approx(98.0, rel=0.03)
    assert np.median(np.abs(res[: sum(len(v) for v in high.values())])) < 1.0
