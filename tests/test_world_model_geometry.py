"""Tests for the zero-touch field geometry of the ball world-model."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from training.world_model.geometry import (
    DEFAULT_FALLBACK_BALL_PX,
    _touchline_world_points,
    build_field_geometry,
)

# A synthetic ground-truth camera: a world field rectangle projected to an
# image trapezoid (near touchline wide at the bottom, far touchline narrow at
# the top) — the shape a high center-mount sees.
L, W = 95.0, 60.0
_WORLD_CORNERS = np.array(
    [[0, 0], [L, 0], [L, W], [0, W]], dtype=np.float32
)  # near-left, near-right, far-right, far-left
_IMAGE_CORNERS = np.array(
    [[300, 1500], [3800, 1500], [2600, 600], [1500, 600]], dtype=np.float32
)
_H_WORLD2IMG = cv2.getPerspectiveTransform(_WORLD_CORNERS, _IMAGE_CORNERS)


def _world_to_img(pts: np.ndarray) -> np.ndarray:
    p = np.asarray(pts, dtype=np.float64).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(p, _H_WORLD2IMG).reshape(-1, 2)


def _make_polygon() -> np.ndarray:
    """Project the 10 equally-spaced touchline world points to image."""
    return _world_to_img(_touchline_world_points(L, W))


def test_geometry_is_valid_from_clean_polygon():
    geom = build_field_geometry(_make_polygon(), field_length_m=L, field_width_m=W)
    assert geom.valid
    assert geom.h_img2world is not None
    assert geom.h_world2img is not None


def test_image_to_world_roundtrips_touchline_points():
    poly = _make_polygon()
    geom = build_field_geometry(poly, field_length_m=L, field_width_m=W)
    world = geom.image_to_world(poly)
    expected = _touchline_world_points(L, W)
    # Recovered world coords match the equally-spaced touchline points (cm-level).
    assert np.allclose(world, expected, atol=0.1)


def test_world_image_roundtrip():
    geom = build_field_geometry(_make_polygon(), field_length_m=L, field_width_m=W)
    img_pts = np.array([[1200.0, 1100.0], [2500.0, 800.0], [2000.0, 1300.0]])
    back = geom.world_to_image(geom.image_to_world(img_pts))
    assert np.allclose(img_pts, back, atol=1e-3)


def test_expected_ball_size_larger_near_than_far():
    geom = build_field_geometry(_make_polygon(), field_length_m=L, field_width_m=W)
    near_img = _world_to_img([[L / 2, 5.0]])  # close to camera (near touchline)
    far_img = _world_to_img([[L / 2, W - 5.0]])  # far touchline
    near_px = geom.expected_ball_diameter_px(near_img)[0]
    far_px = geom.expected_ball_diameter_px(far_img)[0]
    assert near_px > far_px > 0
    # Perspective gradient should be a meaningful factor, not ~flat.
    assert near_px / far_px > 1.5


def test_support_inside_outside():
    geom = build_field_geometry(_make_polygon(), field_length_m=L, field_width_m=W)
    inside = _world_to_img([[L / 2, W / 2]])  # midfield
    assert geom.is_in_support(inside, margin_px=10.0)[0]
    outside = np.array([[5.0, 5.0]])  # image top-left, well off the field
    assert not geom.is_in_support(outside, margin_px=10.0)[0]


def test_size_consistency_rejects_player_sized_blob_in_far_field():
    geom = build_field_geometry(_make_polygon(), field_length_m=L, field_width_m=W)
    far_img = _world_to_img([[L / 2, W - 3.0]])
    expected_px = geom.expected_ball_diameter_px(far_img)[0]
    lp_ball = geom.size_consistency_logprob(far_img, np.array([expected_px]))[0]
    lp_player = geom.size_consistency_logprob(far_img, np.array([50.0]))[0]
    assert lp_ball > lp_player
    # A correctly-sized blob is near the Gaussian peak.
    assert lp_ball > -0.1


def test_neutral_geometry_on_missing_polygon():
    geom = build_field_geometry(None)
    assert not geom.valid
    # Uniform fallback size everywhere.
    sizes = geom.expected_ball_diameter_px(np.array([[100.0, 100.0], [2000.0, 900.0]]))
    assert np.allclose(sizes, DEFAULT_FALLBACK_BALL_PX)
    # Support accepts everywhere; size prior adds no penalty.
    assert geom.is_in_support(np.array([[0.0, 0.0]])).all()
    assert (
        geom.size_consistency_logprob(np.array([[0.0, 0.0]]), np.array([99.0]))[0]
        == 0.0
    )


def test_neutral_geometry_on_degenerate_polygon():
    tiny = np.array(
        [
            [0, 0],
            [1, 0],
            [2, 0],
            [3, 0],
            [4, 0],
            [4, 1],
            [3, 1],
            [2, 1],
            [1, 1],
            [0, 1],
        ],
        dtype=np.float64,
    )
    geom = build_field_geometry(tiny)
    assert not geom.valid


def test_image_to_world_raises_on_neutral():
    geom = build_field_geometry(None)
    with pytest.raises(ValueError):
        geom.image_to_world(np.array([[1.0, 2.0]]))


# The real human-edited Irondequoit field outline (source coords, 7680x2160).
IRON_POLYGON = [
    [77.0, 1104.0],
    [2290.0, 2157.0],
    [3758.0, 2150.0],
    [5417.0, 2148.0],
    [7359.0, 1339.0],
    [5421.0, 481.0],
    [4423.0, 345.0],
    [3745.0, 305.0],
    [3099.0, 291.0],
    [2132.0, 390.0],
]


def test_support_works_on_real_human_polygon_regardless_of_homography():
    geom = build_field_geometry(np.array(IRON_POLYGON, dtype=float))
    # Support is retained even if the metric homography can't be fit from this
    # human-edited (non-equally-spaced) outline.
    assert geom.polygon is not None
    assert geom.is_in_support(np.array([[3800.0, 1100.0]]), margin_px=10.0)[0]
    assert not geom.is_in_support(np.array([[100.0, 100.0]]), margin_px=10.0)[0]
    # If the homography is unfit, the size prior degrades to the uniform fallback.
    if not geom.valid:
        px = geom.expected_ball_diameter_px(np.array([[3800.0, 1100.0]]))[0]
        assert px == DEFAULT_FALLBACK_BALL_PX


def test_realistic_detector_noise_stays_valid():
    # Real detector touchline points are not exactly equally spaced, so a good
    # polygon fits the idealized rectangle only coarsely. A good polygon with
    # modest pixel noise must NOT be rejected — rejecting a real polygon collapses
    # the whole metric tracker. Guards against re-tightening the reproj gate.
    rng = np.random.RandomState(3)
    poly = _make_polygon() + rng.uniform(-40.0, 40.0, (10, 2))
    geom = build_field_geometry(poly, field_length_m=L, field_width_m=W)
    assert geom.valid


def test_reproj_gate_rejects_catastrophic_fit():
    # A grossly-inconsistent polygon (one point flung far off the field plane)
    # must be rejected and degrade to neutral geometry WITHOUT raising — proving
    # the reprojection gate actually discriminates. It was previously a no-op
    # self-inverse round-trip (poly->world->poly through h and inv(h)) that always
    # passed regardless of fit.
    poly = _make_polygon()
    poly[7] = [poly[7, 0] + 4500.0, poly[7, 1] - 1200.0]
    geom = build_field_geometry(poly, field_length_m=L, field_width_m=W)
    assert not geom.valid
    sizes = geom.expected_ball_diameter_px(np.array([[2000.0, 900.0]]))
    assert np.allclose(sizes, DEFAULT_FALLBACK_BALL_PX)


def test_ordering_gate_rejects_near_far_swapped_polygon():
    # A near/far-SWAPPED polygon fits a perfectly valid homography (the reproj
    # gate cannot see it) but its field_depth + size prior come out BACKWARDS —
    # exactly the 4 flipped 2024 polygons of EXP-BALL-66. The ordering gate must
    # reject the METRIC stage (valid False, uniform size prior) while support
    # (perimeter-only) keeps working.
    poly = _make_polygon()
    swapped = np.concatenate([poly[5:10][::-1], poly[0:5][::-1]], axis=0)
    geom = build_field_geometry(swapped, field_length_m=L, field_width_m=W)
    assert not geom.valid
    assert geom.polygon is not None  # support stage unaffected
    sizes = geom.expected_ball_diameter_px(np.array([[2000.0, 900.0]]))
    assert np.allclose(sizes, DEFAULT_FALLBACK_BALL_PX)


def test_ordering_gate_rejects_raw_rotation_space_polygon():
    # A polygon stored in the RAW (upside-down mount) coordinate space — every
    # point rotated 180 about the frame center — is the other real-world failure
    # (RNYFC/NY_Rush 2024: polygon labeled on the uncorrected frame). It must
    # degrade to neutral, not silently invert the size prior.
    poly = _make_polygon()
    fw, fh = 4096.0, 1800.0
    rotated = np.column_stack([fw - poly[:, 0], fh - poly[:, 1]])
    geom = build_field_geometry(rotated, field_length_m=L, field_width_m=W)
    assert not geom.valid


def test_ordering_gate_keeps_clean_polygon_valid():
    # Guard against over-tightening: the standard trapezoid (and its noisy
    # variant, test_realistic_detector_noise_stays_valid) must still pass.
    geom = build_field_geometry(_make_polygon(), field_length_m=L, field_width_m=W)
    assert geom.valid


def test_apply_homography_negative_near_zero_w_is_finite():
    # A tiny NEGATIVE denominator previously collapsed to exactly 0.0
    # (np.sign(w)*1e-12 + 1e-12) -> inf/nan, the failure the guard exists to
    # prevent. The guard must preserve sign and keep the result finite.
    from video_grouper.inference.world_geometry import _apply_homography

    h = np.array([[1.0, 0.0, 10.0], [0.0, 1.0, 20.0], [0.0, 0.0, -5e-13]])
    out = _apply_homography(h, np.array([[0.0, 0.0]]))
    assert np.all(np.isfinite(out))


# ---- panorama fallback (camera close to the near touchline) -----------------

_PANO_W, _PANO_H = 7680, 2160


def _pano_pixels(world_xy: np.ndarray, cam=(47.5, -5.0, 2.0), tilt_deg=0.0):
    """Ground points seen by a synthetic 180 degree equirectangular panorama.

    The camera stands ``-cam[1]`` m behind the near touchline at mid-field,
    ``cam[2]`` m up, tilted down ``tilt_deg``: the near touchline bows hard
    (mid-line near the bottom row, corners near the far line), as in a
    recording made right at the touchline.
    """
    p = np.asarray(world_xy, dtype=float).reshape(-1, 2)
    d = np.column_stack([p[:, 0] - cam[0], p[:, 1] - cam[1], -cam[2] * np.ones(len(p))])
    t = np.deg2rad(tilt_deg)
    # camera frame: x right (= world X), y down (= -world Z), z forward (= world Y)
    x, y, z = d[:, 0], -d[:, 2], d[:, 1]
    y, z = y * np.cos(t) - z * np.sin(t), y * np.sin(t) + z * np.cos(t)
    yaw = np.degrees(np.arctan2(x, z))
    pitch = np.degrees(np.arctan2(y, np.hypot(x, z)))
    deg_per_px = 180.0 / _PANO_W
    return np.column_stack(
        [yaw / deg_per_px + _PANO_W / 2, pitch / deg_per_px + _PANO_H / 2]
    )


# The human outline of a recording made at the near touchline (2025-07-22): the
# planar fit misses it by ~1300 px on average, the panorama fit by ~290 px.
NEAR_TOUCHLINE_POLYGON = [
    [545.1, 1312.7],
    [1952.9, 1909.4],
    [4025.7, 2130.2],
    [5775.0, 1897.5],
    [7314.6, 1276.9],
    [5505.4, 1139.7],
    [4570.9, 1175.5],
    [3977.8, 1181.4],
    [3055.2, 1193.4],
    [2270.5, 1163.5],
]


def test_panorama_projection_matches_framer_model():
    from video_grouper.inference.cylindrical_view import pixel_to_yaw_pitch
    from video_grouper.inference.world_geometry import PanoramaProjection

    proj = PanoramaProjection(_PANO_W, _PANO_H)
    pts = np.array([[100.0, 50.0], [3840.0, 1080.0], [7000.0, 2100.0]])
    rays = proj.pixels_to_rays(pts)
    assert np.allclose(np.linalg.norm(rays, axis=1), 1.0)
    assert np.allclose(proj.rays_to_pixels(rays), pts, atol=1e-6)
    assert np.allclose(proj.rays_to_pixels(rays * 7.5), pts, atol=1e-6)
    for (px, py), (rx, ry, rz) in zip(pts, rays, strict=True):
        yaw, pitch = pixel_to_yaw_pitch(px, py, _PANO_W, _PANO_H, 180.0)
        assert np.isclose(np.degrees(np.arctan2(rx, rz)), yaw)
        assert np.isclose(np.degrees(np.arcsin(ry)), pitch)


def test_panorama_fallback_recovers_close_camera_field():
    world = _touchline_world_points(L, W)
    poly = _pano_pixels(world)
    # Planar fit on pixels cannot represent the bowed near touchline.
    assert not build_field_geometry(poly, field_length_m=L, field_width_m=W).valid
    geom = build_field_geometry(
        poly, field_length_m=L, field_width_m=W, image_size=(_PANO_W, _PANO_H)
    )
    assert geom.valid
    assert geom.panorama is not None
    assert np.allclose(geom.image_to_world(poly), world, atol=1e-6)
    inner = np.array([[10.0, 5.0], [47.5, 30.0], [80.0, 55.0], [30.0, 2.0]])
    assert np.allclose(geom.image_to_world(_pano_pixels(inner)), inner, atol=1e-6)
    assert np.allclose(geom.world_to_image(inner), _pano_pixels(inner), atol=1e-6)
    near, far = geom.expected_ball_diameter_px(
        _pano_pixels([[47.5, 3.0], [47.5, 57.0]])
    )
    assert near > 4 * far


def test_planar_fit_unchanged_when_image_size_given():
    poly = _make_polygon()
    a = build_field_geometry(poly, field_length_m=L, field_width_m=W)
    b = build_field_geometry(
        poly, field_length_m=L, field_width_m=W, image_size=(4096, 1800)
    )
    assert b.panorama is None
    assert a.h_img2world.tobytes() == b.h_img2world.tobytes()
    assert a.h_world2img.tobytes() == b.h_world2img.tobytes()


def test_real_near_touchline_outline_needs_panorama_fit():
    poly = np.array(NEAR_TOUCHLINE_POLYGON)
    assert not build_field_geometry(poly).valid
    geom = build_field_geometry(poly, image_size=(_PANO_W, _PANO_H))
    assert geom.valid and geom.panorama is not None
    reproj = geom.world_to_image(_touchline_world_points(95.0, 60.0))
    assert np.mean(np.linalg.norm(reproj - poly, axis=1)) < 400.0
    # The near touchline (bottom of frame) is larger than the far one.
    near, far = geom.expected_ball_diameter_px(
        np.array([[4000.0, 2000.0], [4000.0, 1200.0]])
    )
    assert near > far


def test_panorama_fallback_does_not_rescue_flipped_polygon():
    poly = _pano_pixels(_touchline_world_points(L, W))
    swapped = np.concatenate([poly[5:10][::-1], poly[0:5][::-1]], axis=0)
    geom = build_field_geometry(swapped, image_size=(_PANO_W, _PANO_H))
    assert not geom.valid


def test_ray_homography_rejects_rays_on_both_sides():
    from video_grouper.inference.world_geometry import (
        PanoramaProjection,
        _fit_ray_homography,
    )

    world = _touchline_world_points(L, W)
    rays = PanoramaProjection(_PANO_W, _PANO_H).pixels_to_rays(_pano_pixels(world))
    rays[3] = -rays[3]
    assert _fit_ray_homography(rays, world, L, W) is None


def test_panorama_size_prior_is_smooth_above_the_horizon():
    # Above the horizon the ground point lies behind the camera. The size prior
    # must still be measured beside the pixel, not half a turn away (which put
    # a 15000 px spike at the centre column of the detector band).
    geom = build_field_geometry(
        np.array(NEAR_TOUCHLINE_POLYGON), image_size=(_PANO_W, _PANO_H)
    )
    xs = np.arange(3800.0, 3881.0, 4.0)
    for y in (720.0, 900.0):
        sizes = geom.expected_ball_diameter_px(
            np.column_stack([xs, np.full_like(xs, y)])
        )
        assert np.all(np.isfinite(sizes))
        assert sizes.max() < 50.0
        assert sizes.max() - sizes.min() < 1.0
    # On the field, the round trip lands back on the pixel itself.
    pts = np.array([[1000.0, 1300.0], [3840.0, 1600.0], [6500.0, 1250.0]])
    assert np.allclose(geom.world_to_image(geom.image_to_world(pts)), pts, atol=1e-6)


def test_panorama_fallback_ignores_unusable_frame_size():
    # build_field_geometry never raises: a zero frame size skips the fallback.
    poly = np.array(NEAR_TOUCHLINE_POLYGON)
    assert not build_field_geometry(poly, image_size=(0, 2160)).valid
    assert not build_field_geometry(poly, image_size=(0.5, 2160)).valid
    assert not build_field_geometry(poly, image_size=(float("nan"), 2160)).valid
