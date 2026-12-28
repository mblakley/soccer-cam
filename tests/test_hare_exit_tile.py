from training.experiments.hare.product_exit import ExitTile


def _keep(near=True):
    return ExitTile(lambda x, y: near, lambda x, y: (int(x), int(y)), fps=20)


def test_the_tile_is_kept_from_the_second_look_without_a_find_until_one_is_found():
    keep = _keep()
    assert keep.before(0) is None
    keep.after(0, [[10, 20, 0.9], [99, 99, 0.3]])
    assert keep.before(8) is None  # the ordinary rule reads it
    keep.after(8, [[50, 50, 0.19]])
    assert keep.before(16) == (10, 20)
    keep.after(16, [])
    assert keep.before(24) == (10, 20)
    keep.after(24, [[30, 40, 0.2]])
    assert keep.before(32) is None


def test_the_tile_is_dropped_after_60_s_and_never_kept_away_from_the_outline():
    keep = _keep()
    keep.after(0, [[10, 20, 0.9]])
    keep.after(8, [])
    assert keep.before(1200) == (10, 20) and keep.before(1208) is None
    keep = _keep(near=False)
    keep.after(0, [[10, 20, 0.9]])
    keep.after(8, [])
    assert keep.before(16) is None
