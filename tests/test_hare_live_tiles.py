"""The hours of a hare that followed live come from what it did."""

import csv
import json

import pytest

from training.experiments.hare import live_tiles
from training.experiments.hare import two_stage_finds as two


def doc(**more):
    return {
        "candidates": 1,
        "looks": 8000,
        "crops_per_look": 1.5,
        "windows_per_look": 1.0,
        "whole": list(range(0, 80, 8)),
        "whole_field_share": 0.00125,
        "asked_by": {"no candidate": 4, "weak": 6},
        "window_px": 256,
        "best": {"8": [1.0, 2.0]},
        "searched": {"8": [[1.0, 2.0, 256.0]]},
    } | more


RECEIPT = {"every": 8, "players_every": 4, "choosings": 1}


def test_the_parts_add_up():
    r = live_tiles.row("b-hare-window8", [doc(), doc()], RECEIPT, 60, 300)
    assert (r["looks"], r["b_passes_per_1000_looks"]) == (2000, 10.0)
    assert r["b_passes_in_90_minutes"] == 135 and r["tiles_mean"] == 0.6
    assert r["asked_by"] == "no-candidate:8 weak:12" and r["crops_a_frame"] == 1.5
    a_look = 8 * two.FILM_S + two.PATH_S + two.PLAYERS_S / 4 + 0.6 * two.TILE_S
    # the crops around a place go in batches, also in a run with one window
    for name, crops in (("least", 1.5), ("most", 0.5 + two.CROP_ALONE)):
        hours = 13_500 * (a_look + 8 * (two.USED_S + crops * two.CROP_S)) / 3600
        assert r[f"hours_every_frame_{name}"] == pytest.approx(hours, abs=0.05)
    assert r["hours_every_8"] == r["hours_every_frame_most"]
    around = [doc(windows_per_look=0.0, crops_per_look=18.0, window_px=None)] * 2
    r = live_tiles.row("b-hare-around8", around, RECEIPT, 60, 300)
    assert r["hours_every_frame_least"] == r["hours_every_frame_most"]


def test_one_half_is_taken_for_90_minutes_and_says_so():
    """Twice the looks in twice the time are the same hours; both halves count, the busier one too."""
    one = live_tiles.row("w", [doc()], RECEIPT, 60, 300)
    both = live_tiles.row("w", [doc(), doc()], RECEIPT, 60, 300)
    assert one["hours_every_8"] == both["hours_every_8"]
    assert (one["seen_over"], both["seen_over"]) == ("7 minutes", "13 minutes")
    busier = doc(whole=list(range(0, 240, 8)))
    assert live_tiles.row("w", [doc(), busier], RECEIPT, 60, 300)["b_passes_per_1000_looks"] == 20.0  # fmt: skip


def test_a_path_chosen_otherwise_than_the_counted_way_is_refused():
    counted = RECEIPT | dict.fromkeys(live_tiles.SAME) | {"crowd": "beside"}
    live_tiles.same_choosing("w", counted, "c", counted)
    # every 4th frame with players at every 8th look: the same frames
    live_tiles.same_choosing("w", counted | {"every": 4, "players_every": 8}, "c", counted)  # fmt: skip
    for other, name in (({"crowd": "degrees"}, "crowd"), ({"players_every": 1}, "players_every")):  # fmt: skip
        with pytest.raises(SystemExit, match=name):
            live_tiles.same_choosing("w", counted | other, "c", counted)


def test_what_is_asked_and_followed_after_the_game_is_charged():
    plain = live_tiles.row("b-hare-window8", [doc()], RECEIPT, 60, 300)
    more = RECEIPT | {
        "choosings": 3,
        "asked": {str(t): {"why": "rest"} for t in range(100)},
        "followed": {"followers": 5, "crops": 9000, "looks": 500},
    }
    r = live_tiles.row("b-hare-window8d", [doc()], more, 60, 300)
    assert r["b_passes_per_1000_looks"] == 110.0 and r["followers"] == 5
    a_look = 2 * two.PATH_S + 0.1 * (60 * two.TILE_S + two.ASKED_S)
    a_look += 0.5 * two.AGAIN_S + 9 * two.CROP_S
    assert r["hours_every_8"] - plain["hours_every_8"] == pytest.approx(13_500 * a_look / 3600, abs=0.11)  # fmt: skip


def test_a_path_at_every_4th_frame_is_chosen_from_twice_the_looks():
    r = live_tiles.row("w", [doc()], RECEIPT | {"every": 4, "players_every": 8}, 60, 300)  # fmt: skip
    assert r["players_every"] == 4
    plain = live_tiles.row("w", [doc()], RECEIPT, 60, 300)
    assert r["hours_every_8"] - plain["hours_every_8"] == pytest.approx(13_500 * two.PATH_S / 3600, abs=0.11)  # fmt: skip
    with pytest.raises(SystemExit, match="second finder"):
        live_tiles.row("w", [doc(whole=[])], RECEIPT, 60, 300)


def test_the_rows_stand_beside_those_of_the_count(tmp_path, mock_file_system):
    field = tmp_path / "field.json"
    field.write_text(json.dumps({"polygon": [[0, 1000], [7680, 1000], [7680, 300], [0, 300]]}))  # fmt: skip
    counted = tmp_path / "tiles-all.csv"
    counted.write_text(
        "way,tiles_mean,hours_every_8\nb,60.0,42.0\nb-hare-w5a,1.0,9.0\n"
    )
    for way in ("b", "b-hare-window8"):
        (tmp_path / "out" / way).mkdir(parents=True)
    (tmp_path / "out" / "b-hare-window8" / "cpu-receipt.json").write_text(json.dumps(RECEIPT))  # fmt: skip
    for half in "12":
        (tmp_path / f"h{half}.json").write_text(json.dumps(doc()))
    args = ["--way", f"b-hare-window8={tmp_path / 'h1.json'},{tmp_path / 'h2.json'}"]
    args += ["--paths", tmp_path / "out", "--field", field, "--hare-margin", 200]
    args += ["--counted", counted, "--out", tmp_path / "tiles.csv"]
    older = tmp_path / "watched.json"
    older.write_text(json.dumps({"b-hare-w5a": {}}))
    args += ["--counted-watched", older, "--watched", tmp_path / "all.json"]
    live_tiles.main([str(v) for v in args])
    (tmp_path / "out" / "b-hare-w1a").mkdir()
    with pytest.raises(SystemExit, match="no row for b-hare-w1a"):
        live_tiles.main([str(v) for v in args])
    with (tmp_path / "tiles.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    assert [r["way"] for r in rows] == ["b", "b-hare-window8"]
    both = json.loads((tmp_path / "all.json").read_text())
    assert list(both) == ["b-hare-window8"]  # the counted way has no path here
    assert len(both["b-hare-window8"]["whole"]) == 20
    assert both["b-hare-window8"]["crops"] == pytest.approx(
        16_000 * two.CROP_ALONE + 8_000
    )
    assert float(rows[0]["tiles_mean"]) == 60 and rows[0]["crops_a_frame"] == ""
