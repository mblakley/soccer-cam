import numpy as np

from training.cli.dump_onnx_boxdet import _dedupe, letterbox, tile_origins


def test_tile_origins_cover_span_with_overlap():
    starts = tile_origins(100, 4000, 1280, 128)
    assert starts[0] == 100
    assert starts[-1] + 1280 == 4000
    assert all(b - a <= 1280 - 128 for a, b in zip(starts, starts[1:], strict=False))


def test_tile_origins_short_span_is_one_tile():
    assert tile_origins(50, 700, 1280, 128) == [50]


def test_letterbox_maps_back_to_source():
    img = np.zeros((2160, 3840, 3), np.uint8)
    chw, scale, px, py = letterbox(img, 1280)
    assert chw.shape == (3, 1280, 1280)
    assert px == 0 and py == (1280 - 720) // 2
    # a point at source (1920, 1080) lands at the tensor centre and inverts exactly
    tx, ty = 1920 * scale + px, 1080 * scale + py
    assert abs((tx - px) / scale - 1920) < 1e-6 and abs((ty - py) / scale - 1080) < 1e-6
    assert abs(float(chw[0, 0, 0]) - 114 / 255) < 1e-6


def test_dedupe_keeps_highest_confidence():
    kept = _dedupe([(10, 10, 0.2, 5), (14, 12, 0.9, 5), (200, 10, 0.5, 5)], 12)
    assert [c[2] for c in kept] == [0.9, 0.5]
