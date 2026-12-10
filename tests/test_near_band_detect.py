"""The near-band detector's row collector: source-px centre, score and box size."""

import numpy as np

from training.cli.near_band_detect import BAND_ROWS, ROW_FORMAT, collect


def test_collect_keeps_box_size_in_source_px():
    # (cx, cy, w, h, obj, cls) on the half-scale canvas
    raw = np.array(
        [
            [100.0, 50.0, 6.0, 5.0, 0.9, 0.9],  # kept, best
            [200.0, 60.0, 4.0, 4.0, 0.5, 0.5],  # kept
            [300.0, 70.0, 4.0, 4.0, 0.1, 0.1],  # below the floor
            [-5.0, 70.0, 4.0, 4.0, 0.9, 0.8],  # centre outside the source
        ]
    )
    rows = collect(raw)
    assert ROW_FORMAT == ["x", "y", "score", "w", "h"]
    assert len(rows) == 2
    x, y, score, w, h = rows[0]
    assert (x, y, w, h) == (200.0, 100.0 + BAND_ROWS[0], 12.0, 10.0)
    assert score == 0.9 * 0.9
    assert rows[1][3:] == [8.0, 8.0]
