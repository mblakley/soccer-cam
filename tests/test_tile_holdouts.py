"""The box detector's tile set refuses any game on a committed hold-out list."""

import json

import pytest

from training.cli import detr_arms as da
from training.data_prep import holdout_games as hg


def _lists(tmp_path, **files):
    for name, data in files.items():
        (tmp_path / f"{name}.json").write_text(json.dumps(data))
    return tmp_path


def test_every_file_and_both_keys_are_read(tmp_path):
    folder = _lists(
        tmp_path,
        a={"games": ["heat__2001.01.01_vs_One_home"]},
        b={
            "games": ["heat__2001.04.04_vs_Four_home"],
            "unregistered": ["heat__2001.02.02_vs_Two_away"],
        },
    )
    for game_id in ("heat__2001.01.01_vs_One_home", "heat__2001.02.02_vs_Two_away"):
        with pytest.raises(SystemExit, match=game_id):
            hg.require_not_listed([game_id], "build", folder)
    hg.require_not_listed(["heat__2001.03.03_vs_Three_home"], "build", folder)


def test_another_id_on_a_listed_date_is_refused(tmp_path):
    folder = _lists(tmp_path, a={"games": ["heat__2001.01.01_vs_One_home"]})
    with pytest.raises(SystemExit, match="held-out"):
        hg.require_not_listed(["flash__2001.01.01_vs_Other_away"], "build", folder)


@pytest.mark.parametrize(
    "files", [{}, {"a": {"note": "no games key"}}, {"a": {"games": []}}]
)
def test_no_readable_list_refuses(tmp_path, files):
    with pytest.raises(SystemExit, match="hold-out refused"):
        hg.require_not_listed([], "build", _lists(tmp_path, **files))


@pytest.mark.parametrize(
    "game_id",
    [
        "heat__2001.06.23_vs_Other_away",
        "heat__06.23.2001_vs_Other_away",
        "heat__20010623_Cup",
        "heat__2001-06-22_Cup",
    ],
)
def test_month_first_and_run_together_dates_count(tmp_path, game_id):
    listed = "guest__2001.06.22_06.23.2001_-_Cup"
    folder = _lists(tmp_path, a={"games": [listed]})
    with pytest.raises(SystemExit, match="held-out"):
        hg.require_not_listed([game_id], "build", folder)


def test_every_committed_list_reads_and_holds_the_gate_games():
    assert set(da.HELD_OUT_GAMES) <= set(hg.listed_games())


def _other_listed_game() -> str:
    """A committed hold-out the older gate-game check does not know."""
    return sorted(set(hg.listed_games()) - set(da.HELD_OUT_GAMES))[0]


def test_the_tile_build_refuses_a_listed_game_before_reading_anything():
    a = type("A", (), {})()
    a.games, a.val = [_other_listed_game()], ["heat__2000.01.02_vs_Sample_home"]
    a.holdout = list(da.GATE_GAMES)
    with pytest.raises(SystemExit, match="--games/--val: held-out"):
        da.cmd_tiles(a)


def test_a_training_start_refuses_tiles_holding_a_listed_game(tmp_path):
    from tests.test_detr_arms_manifest import _tiles

    with pytest.raises(SystemExit, match="held-out"):
        da.verify_tile_manifest(_tiles(tmp_path, image_game=_other_listed_game()))
