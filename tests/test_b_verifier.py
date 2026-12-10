"""Crop extraction and the label-free fixed-spot miner of the detector-B crop verifier."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from training.cli import b_verifier as bv  # noqa: E402
from training.cli.b_candidate_crops import FILL, crop_at  # noqa: E402


def test_crop_at_centres_and_fills_outside_the_frame():
    frame = np.zeros((100, 200, 3), np.uint8)
    frame[50, 100] = 255
    crop = crop_at(frame, 100, 50)
    assert crop.shape == (48, 48, 3) and crop[24, 24, 0] == 255
    corner = crop_at(frame, 0, 0)
    assert (corner[:24, :24] == FILL).all() and (corner[24:, 24:] == 0).all()


def _balls(n, rows):
    """``(n, 12, 5)`` normalised rows from ``{slot: (x, y, score)}`` per update."""
    out = np.zeros((n, 12, 5), np.float32)
    for u in range(n):
        for k, (x, y, s) in rows(u).items():
            out[u, k, :3] = (x / 1000, y / 500, s)
    return out


def test_fixed_spots_flag_a_persistent_responder_not_a_moving_ball():
    n = 400
    balls = _balls(
        n,
        lambda u: {0: (700 + (u % 3) * 10, 300, 0.5), 1: (100 + 2 * u % 800, 100, 0.4)},
    )
    spots = bv.fixed_spots(balls, 1000, 500)
    assert spots[:, 0].all()  # the jittering responder at one place
    assert spots[:, 1].mean() < 0.05  # the moving ball


def test_verifier_shape():
    model = bv.Verifier().eval()
    with torch.inference_mode():
        out = model(torch.zeros(2, 3, 48, 48))
    assert out.shape == (2,)
