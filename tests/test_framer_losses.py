"""Dense ball-in-frame: losses between trusted ball positions, and which rows are trusted."""

import numpy as np

from training.cli.framer_measure import loss_report, reference_positions


class WindowView:
    """A view 1000 px wide centred on the command's x."""

    def contains(self, command, point):
        return abs(point[0] - command[0]) <= 500, 0.0


def test_a_loss_is_a_run_of_positions_out_of_frame_and_counts_their_time():
    fps = 20.0
    commands = np.tile([1000.0, 500.0, 50.0], (400, 1))
    refs = [
        (f, (1000.0 if f < 100 or f >= 200 else 3000.0, 500.0))
        for f in range(0, 400, 20)
    ]
    rep = loss_report(WindowView(), commands, 0, refs, fps)
    assert rep["positions"] == 20 and rep["in_frame"] == 15
    assert [(x["first_frame"], x["last_frame"]) for x in rep["losses"]] == [(100, 180)]
    # five positions one second apart, each standing for one second
    assert rep["longest_loss_s"] == rep["lost_s"] == 5.0


def test_sparse_positions_do_not_stretch_a_loss_and_a_long_gap_splits_it():
    fps = 20.0
    commands = np.tile([1000.0, 500.0, 50.0], (2000, 1))
    refs = [
        (0, (1000.0, 0.0)),
        (500, (3000.0, 0.0)),
        (1500, (3000.0, 0.0)),
        (1999, (1000.0, 0.0)),
    ]
    rep = loss_report(WindowView(), commands, 0, refs, fps, max_gap_s=2.0)
    # each out-of-frame position stands for at most 1 s on each side; the 50 s gap splits them
    assert len(rep["losses"]) == 2
    assert rep["lost_s"] == 4.0 and rep["longest_loss_s"] == 2.0


def test_only_a_strong_corroborated_single_row_inside_the_field_is_trusted():
    poly = [[0, 0], [1000, 0], [1000, 1000], [0, 1000]]
    strong = [500.0, 500.0, 0.8]
    support = [505.0, 503.0, 0.4]
    rows = [
        [support],
        [strong],  # trusted: both neighbours hold a row nearby
        [support, [1500.0, 500.0, 0.9]],
        [[1500.0, 500.0, 0.9]],  # corroborated on both sides, but outside the field
        [support, [102.0, 101.0, 0.4], [1502.0, 501.0, 0.4]],
        [strong, [100.0, 100.0, 0.7]],  # two corroborated candidates: ambiguous
        [support, [100.0, 100.0, 0.4]],
    ]
    diam = [np.full(len(r), 6.0) for r in rows]
    out = reference_positions(np.arange(len(rows)), rows, poly, diam)
    assert out[1] == (500.0, 500.0)
    assert out[3] is None and out[5] is None
    # only the outline rejects frame 3: with an outline around everything it is trusted
    big = [[-1e5, -1e5], [1e5, -1e5], [1e5, 1e5], [-1e5, 1e5]]
    assert reference_positions(np.arange(len(rows)), rows, big, diam)[3] == (
        1500.0,
        500.0,
    )


def test_far_tile_origins_are_plain_ints_that_serialise():
    import json

    from training.cli.far_upscale_rows import far_tiles

    # Fairport 05.30's field outline (7680x2160 panorama)
    polygon = [
        [184.6, 1198.8], [2534.0, 1378.3], [3726.2, 1360.4], [5361.6, 1318.7],
        [7452.4, 1235.1], [5804.9, 453.5], [4427.1, 244.6], [3714.2, 202.9],
        [3252.9, 226.7], [2318.4, 322.2],
    ]  # fmt: skip
    tiles, size = far_tiles(polygon, 7680, 2160, 8.0, 2.0)
    assert tiles and all(type(v) is int for t in tiles for v in t)
    json.dumps({"far_tiles": tiles, "far_tile_px": size})
