"""Far-band person tiles: tile layout, inner-edge filtering, merging, and the scored person pass."""

import numpy as np

from training.cli import person_far_tiles as pft
from video_grouper.inference.phase_detector import persons


class _Input:
    name = "images"


class FakeSession:
    """Returns fixed model rows ``[x1, y1, x2, y2, conf, cls]`` in 1280-canvas px."""

    def __init__(self, rows):
        self.rows = np.asarray(rows, np.float32)[None]

    def get_inputs(self):
        return [_Input()]

    def run(self, _outputs, _feeds):
        return [self.rows]


POLYGON = [[200, 1200], [7400, 1200], [5800, 450], [2300, 300]]


def test_far_tiles_cover_the_field_width_in_one_row():
    for tile in (1280, 2560):
        origins = pft.far_tiles(POLYGON, 7680, 2160, tile)
        ys = {y for _, y in origins}
        assert ys == {0}  # 300 px above a far touchline at y=300
        xs = sorted(x for x, _ in origins)
        assert xs[0] <= 160 and xs[-1] + tile >= 7440
        assert all(b - a < tile for a, b in zip(xs, xs[1:], strict=False))


def test_persons_scores_flag_keeps_the_default_shape():
    frame = np.zeros((1280, 1280, 3), np.uint8)
    session = FakeSession([[10, 20, 30, 80, 0.9, 0], [0, 0, 5, 5, 0.1, 0]])
    assert persons(frame, session) == [(10.0, 20.0, 30.0, 80.0)]
    (box,) = persons(frame, session, scores=True)
    assert np.allclose(box, (10, 20, 30, 80, 0.9))


def test_tile_boxes_drop_boxes_cut_by_an_inner_tile_edge():
    frame = np.zeros((2160, 7680, 3), np.uint8)
    session = FakeSession(
        [[100, 100, 140, 200, 0.8, 0], [1278, 100, 1280, 200, 0.8, 0]]
    )
    boxes = pft.tile_boxes(frame, session, [(1000, 0)], 1280)
    assert [b[:4] for b in boxes] == [(1100.0, 100.0, 1140.0, 200.0)]


def test_nms_keeps_the_more_confident_of_two_overlapping_boxes():
    a = (0, 0, 10, 20, 0.5)
    b = (1, 1, 11, 21, 0.9)
    c = (100, 0, 110, 20, 0.4)
    assert pft.nms([a, b, c]) == [b, c]
