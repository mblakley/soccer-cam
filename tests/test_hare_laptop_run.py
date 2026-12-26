"""The hours of 90 minutes from seconds a part."""

from training.experiments.hare import laptop_run as lr


def test_each_part_is_charged_by_its_own_count():
    each = dict.fromkeys(lr.PARTS, 0.0) | {"overhead": 3600.0}
    assert lr.hours(each, {"tiles_a_look": 2}, film_s=0.0) == 1.0
    each = each | {"overhead": 0.0, "tiles": 1.0, "hare": 1.0, "choose": 1.0}
    assert lr.hours(each, {"tiles_a_look": 2}, film_s=0.0) == 13_500 * 4 / 3600
    halved = lr.hours(each, {"tiles_a_look": 2, "hare_share": 0.5, "passes": 2}, film_s=0.0)  # fmt: skip
    assert halved == 13_500 * 4.5 / 3600
    each = dict.fromkeys(lr.PARTS, 0.0) | {"decode": 1.0, "players": 1.0, "window": 1.0}
    assert lr.hours(each, {"tiles_a_look": 0, "windows": 100}, film_s=0.0) == (108_000 + 3375 + 100) / 3600  # fmt: skip


def test_the_film_keeps_its_figure():
    assert lr.hours(dict.fromkeys(lr.PARTS, 0.0), {"tiles_a_look": 1}) > 1.2
