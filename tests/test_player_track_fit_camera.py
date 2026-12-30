import numpy as np

from training.player_tracks.camera import FieldCamera
from training.player_tracks.fit_camera import camera_from, fit, height_cells

DONOR = FieldCamera(
    length_m=80.0,
    width_m=55.0,
    position=(40.0, -6.0, 3.9),
    angles=(0.0, 0.4, 0.0),
    focal=2665.0,
    vertical_scale=1.07,
    centre=(3840.0, 1075.0),
    lens=(-0.027, -0.73, -0.067),
)


def test_fit_recovers_another_field_seen_by_the_same_lens():
    true = camera_from(DONOR, [92, 61, 45, -4, 3.4, 0.03, 0.37, -0.02, 1100])
    at = [(0, 0), (1, 0), (1, 1), (0, 1), (0.5, 0), (0.5, 1)]
    size = (true.length_m, true.width_m)
    along = np.linspace(5, 85, 6)
    marks = {
        "points": [
            {"at": a, "pixel": true.world_to_image(np.multiply(a, size))[0].tolist()}
            for a in at
        ],
        "lines": {"near": true.world_to_image(np.c_[along, 0 * along]).tolist()},
        "goals": [true.world_to_image([(0, 27), (0, 34.32)]).tolist()],
    }
    feet = np.array([(x, y) for x in range(5, 90, 4) for y in range(5, 60, 6)], float)
    bottom = true.world_to_image(feet)
    top = true.world_to_image(feet, height=1.6)
    half = (bottom[:, 1] - top[:, 1]) * 0.15
    boxes = np.c_[bottom[:, 0] - half, top[:, 1], bottom[:, 0] + half, bottom[:, 1]]
    camera, report = fit(DONOR, marks, height_cells(np.repeat(boxes, 60, axis=0)))
    assert abs(camera.length_m - 92) < 2
    assert abs(camera.width_m - 61) < 2
    assert max(report["point_error_px"]) < 5
    assert abs(report["goal_widths_m"][0] - 7.32) < 0.3


def test_height_cells_drop_wide_boxes_and_thin_groups():
    upright = [[100, 500, 120, 560]] * 60
    wide = [[2000, 500, 2060, 560]] * 60
    few = [[4000, 500, 4020, 560]] * 10
    cells = height_cells(upright + wide + few)
    assert [len(c) for c in cells] == [60]
