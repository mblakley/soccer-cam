"""Detector B on some tiles, counted from saved finds: its own check, and that the path chooser reads the files."""

import argparse
import csv
import json

from training.experiments.hare import clip_path, two_stage_finds


def test_the_programs_own_check_holds():
    two_stage_finds.selftest()


def test_the_path_chooser_reads_the_finds_of_every_way(tmp_path):
    ball, other = [3000.0, 600.0, 0.6, 8.0], [6000.0, 1200.0, 0.9, 8.0]
    looks = {str(t): [ball, other] for t in (0, 8, 16)}
    hare = {t: [[3001.0, 601.0, 0.5, 8.0]] for t in looks}
    for name, frames in (("b", looks), ("hare", hare)):
        (tmp_path / f"{name}.json").write_text(json.dumps({"frames": frames}))
    outline = [[100, 400], [7300, 400], [7400, 1500], [50, 1500]]
    (tmp_path / "field.json").write_text(json.dumps({"polygon": outline}))
    args = ["--b", tmp_path / "b.json", "--hare", tmp_path / "hare.json"]
    args += ["--field", tmp_path / "field.json", "--top", 1, "--out", tmp_path / "out"]
    two_stage_finds.main([str(v) for v in args])
    finds, _ = clip_path.read_rows(tmp_path / "out" / "b-hare1.json")
    assert finds == {t: [ball] for t in (0, 8, 16)}
    with (tmp_path / "out" / "tiles.csv").open() as f:
        tiles = {r["way"]: float(r["tiles_mean"]) for r in csv.DictReader(f)}
    assert tiles["b-hare1"] == 1
    assert tiles["b"] == 45


GRID = two_stage_finds.Grid((0, 0, 7680, 2160))
BALL, POST = [3000.0, 600.0, 0.6, 8.0], [6000.0, 1200.0, 0.9, 8.0]
LOOKS = list(range(0, 8 * 40, 8))


def still_way(hare, b, clock=False):
    still = two_stage_finds.standing(hare, LOOKS, 8, 20.0)
    return still, two_stage_finds.run_still(
        GRID, b, hare, LOOKS, 1, still, "nearest", 0.2, 20.0, clock
    )


def test_a_standing_thing_takes_no_place_after_four_seconds():
    hare = {t: [[*POST[:3]], [3000.0 + 5 * t, 600.0, 0.5]] for t in LOOKS}
    b = {t: [[3000.0 + 5 * t, 600.0, 0.6, 8.0]] for t in LOOKS}
    still, (frames, counts, *_) = still_way(hare, b)
    assert not still[LOOKS[9]].any() and still[LOOKS[10]].tolist() == [True, False]
    assert frames[LOOKS[5]] == [] and frames[LOOKS[20]] == b[LOOKS[20]]
    # the post is looked at once, at the 11th look; then the moving find's tile and that of the last find
    corner = GRID.holding(*POST[:2])
    assert corner and max(counts[12:]) <= 2 and counts[10] == 2


def test_one_look_without_the_ball_at_rest_does_not_lose_it_and_two_do():
    hare = {t: [[*BALL[:2], 0.5], [100.0 + 40 * t, 1500.0, 0.3]] for t in LOOKS}
    b = {t: [BALL] for t in LOOKS}
    b[LOOKS[15]] = []
    b[LOOKS[25]] = b[LOOKS[26]] = []
    _, (frames, _, _, _, again) = still_way(hare, b)
    assert frames[LOOKS[14]] == [BALL] and frames[LOOKS[15]] == []
    assert frames[LOOKS[16]] == [BALL]  # looked at again
    assert frames[LOOKS[27]] == [] and frames[LOOKS[35]] == []
    assert again == 2


def test_a_changed_score_at_a_standing_spot_makes_detector_b_look_again():
    score = {t: 0.5 if t < LOOKS[25] else 0.7 for t in LOOKS}
    hare = {t: [[*BALL[:2], score[t]], [100.0 + 40 * t, 1500.0, 0.3]] for t in LOOKS}
    b = {t: [BALL] if t >= LOOKS[20] else [] for t in LOOKS}  # put down on the spot
    _, (frames, *_) = still_way(hare, b)
    assert frames[LOOKS[24]] == [] and frames[LOOKS[25]] == [BALL]


def test_a_spare_ball_does_not_take_the_moving_balls_last_place():
    hare = {
        t: [[*POST[:2], 0.9]] for t in LOOKS
    }  # it never sees the moving ball after the start
    hare[LOOKS[12]] = [[*POST[:2], 0.9], [1000.0, 600.0, 0.5]]
    b = {t: [POST, [1000.0, 600.0 + (i % 3), 0.4, 8.0]] for i, t in enumerate(LOOKS)}
    _, (frames, *_) = still_way(hare, b)
    assert len(frames[LOOKS[11]]) == 1 and len(frames[LOOKS[12]]) == 2
    assert (
        len(frames[LOOKS[35]]) == 2
    )  # its last spot is looked at, beside the spare ball's


def test_a_standing_thing_outside_every_tile_is_nothing():
    grid = two_stage_finds.Grid((960, 440, 6040, 1560))
    hare = {t: [[2000.0, 100.0, 0.7]] for t in LOOKS}
    b = {t: [[2000.0, 700.0, 0.5, 8.0]] for t in LOOKS}
    still = two_stage_finds.standing(hare, LOOKS, 8, 20.0)
    for clock in (False, True):
        frames, counts, *_ = two_stage_finds.run_still(
            grid, b, hare, LOOKS, 1, still, "nearest", 0.2, 20.0, clock
        )
        assert sum(counts) == 0 and not any(frames.values())


def test_a_carried_find_moves_with_the_hares_and_ends_with_the_spot():
    other = [900.0, 1500.0, 0.8, 8.0]
    hare = {
        t: [[6000.0 + (i % 2), 1200.0, 0.5], [900.0, 1500.0 + 30 * (i % 8), 0.4]]
        for i, t in enumerate(LOOKS)
    }
    for t in LOOKS[30:]:
        hare[t] = hare[t][1:]
    # too weak to be a last find, so its tile is not looked at every time
    b = {t: [[6000.0, 1200.0, 0.15, 8.0], other] for t in LOOKS}
    for t in LOOKS[14:]:
        b[t] = [other]
    _, (frames, _, *_) = still_way(hare, b)
    carried = [f for f in frames[LOOKS[21]] if f[0] > 5000]
    assert len(carried) == 1 and abs(carried[0][0] - 6000) <= 2
    assert all(f[0] < 5000 for f in frames[LOOKS[31]])


def test_the_clock_looks_again_and_the_signal_way_does_not():
    looks = list(range(0, 8 * 80, 8))
    hare = {t: [[*POST[:2], 0.5]] for t in looks}
    still = two_stage_finds.standing(hare, looks, 8, 20.0)
    n = [
        sum(
            two_stage_finds.run_still(
                GRID, dict.fromkeys(looks, []), hare, looks, 1, still, "nearest", 0.2, 20.0, clock
            )[1]
        )
        for clock in (False, True)
    ]  # fmt: skip
    assert n == [11, 13]  # ten looks before it stands, one after; the clock adds two


def test_the_verdict_can_judge_the_marks_in_play(capsys):
    marks = [
        {"frame": str(400 * i), "at_s": str(20.0 * i), "side": "far", "in_play": str(int(i < 30)), "b_state": "right",
         "b-hare3-still_state": "right" if i < 30 else "none"} for i in range(40)
    ]  # fmt: skip
    a = {
        "in_play": True,
        "hare_look_s": 0.6,
        "players_every": 4,
        "timed_hare_s": 1.2,
        "every": 8,
        "budget_h": 5.0,
    }
    a |= {"frames": 108000, "tile_s": 0.165, "players_s": 0.85}
    two_stage_finds.verdict(marks, [], [], argparse.Namespace(**a))
    beside, judged = capsys.readouterr().out.split("MARKS IN PLAY")
    assert "net -25.0" in beside and "net +0.0" in judged


def test_the_hares_own_finds_with_a_few_tiles_or_crops():
    rect = two_stage_finds.field_band_rect([[100, 400], [7300, 400], [7400, 1500], [50, 1500]], 7680, 2160)  # fmt: skip
    grid = two_stage_finds.Grid(rect)
    far, near, bag = [3000.0, 600.0], [2000.0, 1300.0], [6000.0, 1200.0]
    b = {0: [[*far, 0.6, 8.0], [*near, 0.8, 20.0], [*bag, 0.9, 20.0]], 8: [[*near, 0.8, 20.0]]}  # fmt: skip
    hare = {0: [[*far, 0.9, 8.0], [2005.0, 1290.0, 0.3, 20.0]], 8: [[*far, 0.7, 8.0]]}
    got = two_stage_finds.run_mixed(grid, b, hare, [0, 8], "nearest", 0.2)

    def finds(way, t=0):
        return sorted(tuple(f[:3]) for f in got[way][0][t])

    assert finds("b-hare-mix0") == [(2005.0, 1290.0, 0.3), (*far, 0.9)]
    assert finds("b-hare-mix1") == [(2005.0, 1290.0, 0.3), (*far, 0.6)]
    assert finds("b-hare-mix2") == [(*near, 0.8), (*far, 0.6)]
    assert got["b-hare-mix1"][1] == [1, 1]
    # the tile of the best kept find comes first, and there Detector B sees nothing now
    assert finds("b-hare-mix1", 8) == []
    assert finds("b-hare-crops3") == [(*near, 0.8), (*far, 0.9)]
    assert got["b-hare-crops3"][1] == [1, 0]
    assert finds("b-hare-near") == [(*near, 0.8), (*far, 0.9), (*bag, 0.9)]
    both = got["b-hare-both"][0][0]
    assert len(both) == 3 and max(f[2] for f in both if f[1] < 1000) > 0.9
    assert got["b-hare-both"][1][0] == len(grid)
