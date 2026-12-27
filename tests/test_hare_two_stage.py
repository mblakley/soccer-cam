"""Detector B on some tiles, counted from saved finds: its own check, and that the path chooser reads the files."""

import argparse
import csv
import json
from collections import Counter

import numpy as np
import pytest

from training.experiments.hare import clip_path, two_stage_finds
from training.experiments.hare.field_score import crops_of
from training.experiments.hare.path_score import known_places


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


def test_the_verdict_leaves_out_stretches_in_stopped_play(capsys):
    marks = [
        {"frame": str(400 * i), "at_s": str(20.0 * i), "side": "far", "in_play": str(int(i < 30)), "b_state": "right", "b-w_state": "right"}
        for i in range(40)
    ]  # fmt: skip
    # the first holds a mark in play at its very end, the second only marks of stopped play, the third none
    lost = [{"path": "b-w", "start_s": s, "seconds": "6"} for s in ("94", "699", "105")]
    a = {"in_play": True, "hare_look_s": 0.6, "players_every": 4, "timed_hare_s": 1.2}
    a |= {"every": 8, "budget_h": 5.0, "frames": 108000, "tile_s": 0.165, "players_s": 0.85}  # fmt: skip
    two_stage_finds.verdict(marks, lost, [], argparse.Namespace(**a))
    beside, judged = capsys.readouterr().out.split("MARKS IN PLAY")
    assert "new losses over 5 s 3" in beside and "new losses over 5 s 1" in judged


def test_the_verdict_sets_a_form_beside_the_way_it_was_made_from(capsys):
    marks = [
        {"frame": str(400 * i), "at_s": str(20.0 * i), "side": "far", "in_play": "1", "b_state": "right",
         "b-hare-mix0_state": "right" if i < 20 else "none", "b-hare-mix0-8c12_state": "right" if i < 30 else "none"} for i in range(40)
    ]  # fmt: skip
    lost = [
        {"path": w, "start_s": str(s), "seconds": "6"}
        for w, s in (("b-hare-mix0", 100), ("b-hare-mix0-8c12", 104), ("b-hare-mix0-8c12", 300))
    ]  # fmt: skip
    a = {"in_play": True, "hare_look_s": 0.6, "players_every": 4, "timed_hare_s": 1.2}
    a |= {"every": 8, "budget_h": 5.0, "frames": 108000, "tile_s": 0.165, "players_s": 0.85}  # fmt: skip
    two_stage_finds.verdict(marks, lost, [], argparse.Namespace(**a))
    judged = capsys.readouterr().out.split("MARKS IN PLAY")[1]
    (line,) = [x for x in judged.splitlines() if "against b-hare-mix0" in x]
    assert "against b-hare-mix0: +10 marks" in line and line.endswith("over 5 s 1")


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


def test_the_ceiling_counts_tiles_and_what_a_repair_can_reach():
    rect = two_stage_finds.field_band_rect([[100, 400], [7300, 400], [7400, 1500], [50, 1500]], 7680, 2160)  # fmt: skip
    grid = two_stage_finds.Grid(rect)
    bag, ball = [6000.0, 1200.0], [2000.0, 1300.0]
    b = {0: [[*ball, 0.8, 20.0]], 8: [], 16: [[*ball, 0.1, 20.0]]}
    hare = {0: [[*bag, 0.9, 8.0], [*ball, 0.3, 20.0]], 8: [[*bag, 0.9, 8.0]], 16: [[*ball, 0.3, 20.0]]}  # fmt: skip
    mark = {"side": "near", "ball_x": ball[0], "ball_y": ball[1], "b-hare-mix0_state": "wrong"}  # fmt: skip
    marks = [mark | {"frame": t} for t in (1, 8, 17)]
    marks.append(mark | {"frame": 0, "side": "far", "b-hare-mix0_state": "right"})
    got = two_stage_finds.ceiling(grid, b, hare, [0, 8, 16], marks, 8, "nearest", 0.2)
    near = got["near"]
    assert near["marks"] == 3 and near["mix0 is right"] == 0
    # one tile goes to the bag at 0 and 8; two hold the ball at 0, and what was found there keeps its tile at 8
    assert near["in a tile of mix1"] == 1 and near["in a tile of mix2"] == 3
    assert near["in a tile of mix2, and Detector B sees it"] == 1  # 0.1 is no find
    assert near["right, or Detector B sees it"] == 1
    assert near["right, or either finder sees it"] == 2
    assert got["far"]["right, or either finder sees it"] == 1


def test_the_hare_around_a_few_candidates_asks_detector_b(tmp_path):
    """A spare ball at rest far from the players holds the hare; Detector B, asked once, finds the ball."""
    outline = [[100, 400], [7300, 400], [7400, 1500], [50, 1500]]
    spare, looks = [6000.0, 1000.0], range(0, 8 * 40, 8)

    def ball(t):
        return [2000.0 + 2 * t, 900.0]

    w, h = 7680, 2160
    person = [[2000 / w, 800 / h, 2060 / w, 920 / h]]
    b = {"width": w, "height": h, "frames": list(looks), "player_boxes": [person] * 40}
    b["balls"] = [[[ball(t)[0] / w, ball(t)[1] / h, 0.8, 20 / h], [spare[0] / w, spare[1] / h, 0.6, 20 / h]] if t else [[spare[0] / w, spare[1] / h, 0.6, 20 / h]] for t in looks]  # fmt: skip
    hare = {str(t): [[*spare, 0.9, 20.0], [*ball(t), 0.45, 20.0]] for t in looks}
    (tmp_path / "b.json").write_text(json.dumps(b))
    (tmp_path / "hare.json").write_text(json.dumps({"frames": hare}))
    (tmp_path / "field.json").write_text(json.dumps({"polygon": outline}))
    args = ["--b", tmp_path / "b.json", "--hare", tmp_path / "hare.json", "--watch"]
    args += ["--field", tmp_path / "field.json", "--out", tmp_path / "out"]
    two_stage_finds.main([str(v) for v in args])
    with (tmp_path / "out" / "tiles.csv").open() as f:
        rows = {r["way"]: r for r in csv.DictReader(f)}
    ways = [f"b-hare-w{k}{s}" for k in (1, 2, 5, 12) for s in "abc"]
    more = ["b-hare-f", "b-follow-g", "b-hare-w1e", "b-hare-w1e3"]
    assert list(rows) == ["b", "b-hare-mix0", *ways, *more]
    assert rows["b"]["crops"] == rows["b-hare-mix0"]["crops"] == ""  # --passes fills it
    assert rows["b-hare-w5a"]["asked_by"] == "no-candidate:1"
    assert rows["b-hare-w5b"]["asked_by"] == "no-candidate:1 still:1"
    assert float(rows["b-hare-w5a"]["hare_share"]) < 0.5

    def saw_the_ball(way):
        frames = json.loads((tmp_path / "out" / f"{way}.json").read_text())["frames"]
        return sum(any(abs(f[0] - ball(int(t))[0]) < 5 for f in r) for t, r in frames.items())  # fmt: skip

    assert saw_the_ball("b-hare-w5a") == 0 and saw_the_ball("b-hare-w5b") > 30
    # Detector B sees the spare ball as well, so its check cannot tell; a tile at every look but the first
    assert float(rows["b-hare-f"]["tiles_mean"]) == round((45 + 39) / 40, 2)
    assert rows["b-hare-f"]["asked_by"] == rows["b-follow-g"]["asked_by"] == "no-candidate:1"  # fmt: skip
    assert rows["b-follow-g"]["crops"] == "0.0" and saw_the_ball("b-follow-g") == 0
    # one candidate is one place to look at, also after Detector B has shown both things
    assert float(rows["b-hare-w1b"]["crops"]) < float(rows["b-hare-w5b"]["crops"])
    assert rows["b-hare-w1a"]["crops_least"] == "1"
    # forwards the spare ball is followed from the start, backwards the ball from the end: Detector B is asked in between
    assert "parted:1" in rows["b-hare-w1e"]["asked_by"]
    assert "parted:3" in rows["b-hare-w1e3"]["asked_by"]
    assert rows["b-hare-w1e"]["again"] == "1" and saw_the_ball("b-hare-w1e") > 30
    did = json.loads((tmp_path / "out" / "watched.json").read_text())["b-hare-w1e"]
    assert did["backwards"]["160"] == ball(160) and did["best"]["160"] == spare
    doc = json.loads((tmp_path / "out" / "b-hare-w1e.json").read_text())
    assert doc["whole"] == did["whole"] and 0 in doc["whole"] and 312 in doc["whole"]
    # the ways with a few tiles come out as they do alone, and change none of the others
    both, alone = tmp_path / "both", tmp_path / "alone"
    two_stage_finds.main([str(v) for v in [*args[:-1], both, "--pointed", 1]])
    two_stage_finds.main([str(v) for v in [*args[:4], *args[5:-1], alone, "--top", 1]])
    for way in ("b", "b-hare1", "b-hare1-prev", "b-prev1"):
        assert (both / f"{way}.json").read_bytes() == (alone / f"{way}.json").read_bytes()  # fmt: skip
    for way in ways:
        assert (both / f"{way}.json").read_bytes() == (tmp_path / "out" / f"{way}.json").read_bytes()  # fmt: skip
    with (both / "tiles.csv").open() as f:
        with_them = {r["way"]: r for r in csv.DictReader(f)}
    assert set(with_them) - set(rows) == {"b-hare1", "b-hare1-prev", "b-prev1", "b-hare1-prev-keep", "b-hare1-prev-keepc", "b-hare1-prev-2nd", "b-hare1-prev-keep-2nd", "b-hare1-prev-keepc-2nd"}  # fmt: skip
    receipt = {"players_every": 1, "choosings": 1}
    (r,) = two_stage_finds.with_passes(list(with_them.values()), {"b-hare1-prev": receipt}, 45, 281)  # fmt: skip
    assert r["crops"] == 281 and r["tiles_mean"] == float(with_them["b-hare1-prev"]["tiles_mean"])  # fmt: skip


def test_every_way_with_a_few_tiles_has_every_form_and_its_own_finds():
    of, base = two_stage_finds.finds_of, two_stage_finds.BASE
    for k in (1, 2, 3, 6):
        assert base[f"b-hare{k}s-prev"] == f"b-hare{k}-prev"
        for s in ("", "s"):
            forms = ("", "-keep", "-keepc") if k <= 3 else ("",)
            for w in (f"b-hare{k}{s}-prev{x}" for x in forms):
                assert base[f"{w}-2nd"] == base[f"{w}-twice"] == base[f"{w}-noplayers"] == w  # fmt: skip
                assert base[f"{w}-2nd-twice-noplayers"] == f"{w}-2nd-twice"
                assert of(f"{w}-twice") == of(f"{w}-noplayers") == of(f"{w}-twice-noplayers") == w  # fmt: skip
    assert "b-hare6-prev" not in base and "b-hare6-prev-keep" not in base
    assert of("b-hare-w1d") == "b-hare-w1a" and of("b") == ""
    assert base["b-hare2s-prev-keepc-2nd-lost"] == "b-hare2s-prev-keepc-2nd"
    assert base["b-hare2s-prev-keepc-4th"] == "b-hare2s-prev-keepc"
    late = "b-hare2s-prev-keepc-4th-fill"
    assert base[late] == of(late) == "b-hare2s-prev-keepc-4th"
    assert two_stage_finds.filled_from("b-hare2s-prev-fill") == "b-hare-mix0"
    assert two_stage_finds.filled_from("b-hare1s-prev-keepc-2nd-fill") == "b-hare-mix0-2nd"  # fmt: skip
    assert two_stage_finds.filled_from(late) == "b-hare-mix0-4th"


def test_the_hare_is_asked_only_without_a_sure_find_in_the_tile():
    a, near_a, c, d = [3200.0, 600.0], [3210.0, 610.0], [6000.0, 1200.0], [1000.0, 1800.0]  # fmt: skip
    second = 2000
    b = {
        0: [[*a, 0.5, 8.0], [*c, 0.45, 8.0]],  # every tile: the best is the last place
        8: [[*near_a, 0.4, 8.0], [*c, 0.9, 8.0]],  # 0.4 is sure: only its tile
        16: [
            [*a, 0.39, 8.0],
            [*c, 0.3, 8.0],
        ],  # below 0.4: the tiles of the Hare's best two as well
        24: [],  # nothing: the last place stays
        32: [[*a, 0.7, 8.0], [*d, 0.9, 8.0]],
        second: [
            [*c, 0.19, 8.0]
        ],  # another half: every tile, and nothing of 0.2 or more
        second + 8: [[*c, 0.8, 8.0]],
        second + 16: [[*c, 0.8, 8.0]],
    }
    hare = dict.fromkeys(b, [[*c, 0.9, 8.0], [*near_a, 0.8, 8.0], [*d, 0.7, 8.0]])
    (frames, counts, *_), did = two_stage_finds.run_asked(GRID, b, hare, sorted(b), "nearest", 0.2)  # fmt: skip
    # at 16 the second place lies in the tile already seen: neither charged twice nor replaced by the third
    assert counts == [len(GRID), 1, 2, 2, 1, len(GRID), 2, 1]
    assert did["first"] == [0, second] and did["asked"] == [16, 24, second + 8]
    assert frames[8] == [b[8][0]] and frames[16] == b[16] and frames[32] == [b[32][0]]
    assert did["place"][8] == near_a and did["place"][24] == a
    assert second not in did["place"] and did["place"][second + 8] == c
    row = two_stage_finds.asked_row(did, 8, 300)
    assert row["crops"] == 112.5 and row["hare_share"] == 0.375


def test_at_every_second_look_the_hare_points_and_between_them_only_the_last_place():
    looks = [0, 8, 16, 24, 1000, 1008, 1016]
    assert two_stage_finds.every_nth(looks, 2) == [0, 16, 1000, 1016]
    assert two_stage_finds.every_nth(range(0, 80, 8), 4) == [0, 32, 64]
    ball, bag = [3000.0, 600.0, 0.6, 8.0], [6000.0, 1200.0, 0.9, 8.0]
    b = {t: [bag, ball] for t in looks} | {16: [bag]}  # the ball is not seen at 16
    hare = {t: [[*ball[:2], 0.9, 8.0]] for t in two_stage_finds.every_nth(looks, 2)}
    frames, counts, *_ = two_stage_finds.run(GRID, b, hare, looks, [1], "nearest", 0.2)["b-hare1-prev"]  # fmt: skip
    assert frames[8] == [ball] and frames[16] == [] and frames[24] == []
    # one tile when both places are the same, none when there is no last place
    assert counts == [1, 1, 1, 0, 1, 1, 1] and frames[1016] == [ball]


def test_a_find_belongs_to_the_tile_that_was_looked_at():
    """In the overlap of two tiles a find is the one's whose centre is nearer; the other tile alone does not bring it."""
    xs = sorted({int(x) for x in GRID.origins[:, 0]})
    edge = (xs[5] + two_stage_finds.TILE + xs[6]) / 2  # the middle of the overlap
    mine, theirs = [edge - 10, 600.0, 0.6, 8.0], [edge + 10, 600.0, 0.6, 8.0]
    tile = GRID.holding(edge - 100, 600)
    assert GRID.holding(*theirs[:2], "all") & tile and not GRID.holding(*theirs[:2]) & tile  # fmt: skip
    assert two_stage_finds.strike(GRID, [mine, theirs], tile) == ([mine], 1)


def test_the_last_place_does_not_cross_the_half_time_gap():
    ball = [3000.0, 600.0, 0.6, 8.0]
    looks = [0, 8, 16, 1000, 1008]
    hare = {0: [[*ball[:2], 0.9, 8.0]]}
    b = dict.fromkeys(looks, [ball])
    _, counts, *_ = two_stage_finds.run(GRID, b, hare, looks, [1], "nearest", 0.2)["b-hare1-prev"]  # fmt: skip
    assert counts == [1, 1, 1, 0, 0]
    for centred in (False, True):
        frames, counts, *_ = two_stage_finds.run_keep(GRID, b, hare, looks, 1, "nearest", 0.2, centred)  # fmt: skip
        assert counts[1:] == [1, 1, 0, 0] and frames[1000] == []


def test_the_last_place_is_kept_until_a_new_find_replaces_it():
    ball, bag = [3000.0, 600.0, 0.6, 8.0], [6000.0, 1200.0, 0.9, 8.0]
    looks = list(range(0, 56, 8))
    b = {0: [bag, ball], 8: [bag], 16: [bag], 24: [bag, ball], 32: [[*ball[:2], 0.19, 8.0]], 40: [bag, ball], 48: [bag, ball]}  # fmt: skip
    hare = {0: [[*ball[:2], 0.9, 8.0]], 40: [[*bag[:2], 0.9, 8.0]]}
    forgets, *_ = two_stage_finds.run(GRID, b, hare, looks, [1], "nearest", 0.2)["b-hare1-prev"]  # fmt: skip
    assert forgets[24] == []
    keeps, counts, *_ = two_stage_finds.run_keep(GRID, b, hare, looks, 1, "nearest", 0.2, False)  # fmt: skip
    assert keeps[8] == [] and keeps[24] == [ball] and keeps[32] == b[32]
    # at 40 the bag is the surer of two finds and becomes the last place
    assert keeps[40] == [bag, ball] and keeps[48] == [bag]
    assert counts == [1, 1, 1, 1, 1, 2, 1]


def test_the_kept_place_waits_for_a_weak_find_elsewhere_to_be_confirmed():
    def run(b, hare):
        looks = sorted(b)
        frames, counts, *_ = two_stage_finds.run_wary(GRID, b, hare, looks, 1, "nearest", 0.2)  # fmt: skip
        return frames, counts

    ball, far = [3000.0, 600.0, 0.6, 8.0], [6000.0, 1200.0, 0.25, 8.0]
    at_ball, at_far = [[*ball[:2], 0.9, 8.0]], [[*far[:2], 0.9, 8.0]]
    b = dict.fromkeys(range(0, 80, 8), [ball, far])
    # pointed once to the weak far thing while the ball is there: the surer find keeps the place, and no second place is looked at
    frames, counts = run(b, {0: at_ball, 8: at_far})
    assert counts == [1, 2, 1, 1, 1, 1, 1, 1, 1, 1] and frames[72] == [ball]
    # the ball is gone: the thing stays the candidate until three looks are over, and nothing keeps it after them
    gone = {t: [ball, far] if t == 0 else [far] for t in b}
    frames, counts = run(gone, {0: at_ball, 8: at_far})
    assert counts == [1, 2, 2, 2, 2, 1, 1, 1, 1, 1]
    assert frames[32] == [far] and frames[40] == []
    # the Hare sees it as well at one of them: confirmed at the second, and kept
    did: dict = {}
    two_stage_finds.run_wary(GRID, gone, {0: at_ball, 8: at_far, 16: at_ball + at_far}, sorted(gone), 1, "nearest", 0.2, did)  # fmt: skip
    # after that it is a weak find in the kept tile, which moves the place as before
    assert did == {"waits": 1, "confirmed": 1, "dropped": 0, "moved within the tile by a weak find": 6, "of them without the Hare": 6}  # fmt: skip
    frames, counts = run(gone, {0: at_ball, 8: at_far, 16: at_ball + at_far})
    assert counts == [1, 2, 3, 2, 1, 1, 1, 1, 1, 1] and frames[72] == [far]
    # a strong find elsewhere moves the place at once, as before
    strong = {t: [ball] if t == 0 else [[*far[:2], 0.3, 8.0]] for t in b}
    frames, counts = run(strong, {0: at_ball, 8: at_far})
    assert counts == [1, 2, 1, 1, 1, 1, 1, 1, 1, 1] and frames[72] == strong[72]
    # a weak find inside the kept tile moves it, as before
    near = {t: [[3000.0 + 20 * t, 600.0, 0.6 if t == 0 else 0.22, 8.0]] for t in b}
    frames, _ = run(near, {0: at_ball})
    assert all(frames.values())
    # nothing is kept or waited for across half-time
    halves = {t: [far] for t in (0, 8, 16, 1000, 1008)}
    frames, counts = run(halves, {0: at_far, 8: at_far})
    assert counts == [1, 2, 1, 0, 0]


def test_a_find_outside_the_outline_moves_the_kept_place_only_once_it_has_moved(monkeypatch):  # fmt: skip
    from training.experiments.hare import clip_path

    # everything right of 5,000 px is outside, and the ball is 10 px wide there
    monkeypatch.setattr(clip_path, "widths_outside", lambda places, polygon, size: np.where(np.asarray(places, float).reshape(-1, 2)[:, 0] > 5000, 10.0, 0.0))  # fmt: skip

    def run(x, score, hare=True):
        b = {8 * n: [[float(v), 1200.0, score, 8.0]] for n, v in enumerate(x)}
        first = {0: [[float(x[0]), 1200.0, 0.9, 8.0]]}
        seen = {t: [[*rows[0][:2], 0.9, 8.0]] for t, rows in b.items()} if hare else first  # fmt: skip
        did: dict = {}
        frames, counts, *_ = two_stage_finds.run_wary(GRID, b, seen, sorted(b), 1, "nearest", 0.2, did, ("outline", "size"))  # fmt: skip
        return counts, did, frames

    # at rest: never kept, only waited for; 0.5 keeps it at once
    counts, did, _ = run([6000] * 9, 0.4)
    assert counts == [1, 2, 2, 2, 1, 2, 2, 2, 1]
    assert (did["waits"], did["confirmed"], did["dropped"]) == (3, 0, 2)
    counts, did, _ = run([6000] * 9, 0.5)
    assert counts == [1] + [2] * 8 and did["waits"] == 0
    # one that moves is confirmed at the second look and kept; from then on it is in the kept tile and has none of its own
    counts, did, _ = run([6000 + 20 * n for n in range(9)], 0.4)
    assert counts == [1] + [2] * 8 and did["confirmed"] == 3
    assert did["held back in the tile, outside the outline"] > 0
    assert did["moved within the tile by a weak find"] == 0
    # nor does a thing at rest at the line, seen first just inside it and then just outside
    first = {0: [[4998.0, 1200.0, 0.25, 8.0]]}
    b = first | {8 * n: [[5002.0, 1200.0, 0.4, 8.0]] for n in range(1, 5)}
    did = {}
    two_stage_finds.run_wary(GRID, b, b, sorted(b), 1, "nearest", 0.2, did, ("outline", "size"))  # fmt: skip
    assert did["waits"] == 2 and did["confirmed"] == 0
    # inside the outline a find of 0.3 moves the place at once, as without the outline
    counts, did, _ = run([3000] * 9, 0.4)
    assert counts == [1] + [2] * 8 and did["waits"] == 0


def test_with_the_hare_at_every_second_look_only_the_looks_it_made_confirm():
    ball, far = [3000.0, 600.0, 0.6, 8.0], [6000.0, 1200.0, 0.25, 8.0]
    looks = list(range(0, 80, 8))
    b = {t: [ball] if t == 0 else [far] for t in looks}
    every = {t: [[*far[:2], 0.9, 8.0]] for t in looks} | {0: [[*ball[:2], 0.9, 8.0]]}
    own = {t: every[t] if t % 16 == 0 else [] for t in looks}
    spare = {t: every[t] for t in looks if t % 16}
    did, made = {}, []

    def run(b):
        did.clear()
        made.clear()
        return two_stage_finds.run_wary(GRID, b, own, looks, 1, "nearest", 0.2, did, None, spare, made)  # fmt: skip

    # at 8 nothing is in the kept tile, the Hare does not search and points nowhere; at 16 it does by itself and finds the candidate;
    # at 24 it need not search between, and that look does not confirm; at 32 it does
    frames, counts, *_ = run(b)
    assert made == [] and did["waits"] == 1 and did["confirmed"] == 1
    assert frames[8] == [] and frames[16] == [far] and counts[:5] == [1, 1, 2, 2, 3]
    # nothing in any tile at the look before: it searches between too, but not at the first look of a half
    run(b | {t: [] for t in (16, 32, 48)})
    assert made == [24, 40, 56]


def test_the_hare_also_searches_at_a_look_between_once_detector_b_lost_the_ball():
    ball, away = [3000.0, 600.0, 0.6, 8.0], [6000.0, 1200.0, 0.6, 8.0]
    looks = [0, 8, 16, 24, 32, 40, 1000, 1008]
    b = dict.fromkeys(looks, [ball]) | {t: [away] for t in (16, 24, 32, 40)}
    b[40] = [[*away[:2], 0.19, 8.0]]
    own = {t: [[*ball[:2], 0.9, 8.0]] for t in two_stage_finds.every_nth(looks, 2)}
    spare = {t: [[*away[:2], 0.9, 8.0]] for t in (8, 24, 40, 1008)}
    did: list = []
    frames, counts, *_ = two_stage_finds.run_keep(GRID, b, own, looks, 1, "nearest", 0.2, True, spare, did)  # fmt: skip
    # at 16 the ball is gone from both tiles, so at 24 the Hare searches; it finds it, but at 32 its own look points elsewhere
    assert did == [24] and frames[16] == [] and frames[24] == [away]
    assert frames[32] == [away] and frames[8] == [ball] and frames[1008] == [ball]
    # the same without the spare finds: the ball stays lost
    frames, *_ = two_stage_finds.run_keep(GRID, b, own, looks, 1, "nearest", 0.2, True)
    assert frames[24] == [] and frames[32] == []


def test_a_centred_tile_is_one_more_and_reaches_over_the_edge_of_the_grid():
    xs = sorted({int(x) for x in GRID.origins[:, 0]})
    edge = (xs[5] + two_stage_finds.TILE + xs[6]) / 2
    ball, moved = [edge - 10, 600.0, 0.6, 8.0], [edge + 200, 600.0, 0.6, 8.0]
    b, hare = {0: [ball], 8: [moved]}, {0: [[*ball[:2], 0.9, 8.0]], 8: [[*ball[:2], 0.9, 8.0]]}  # fmt: skip
    grid_tile, one, *_ = two_stage_finds.run_keep(GRID, b, hare, [0, 8], 1, "nearest", 0.2, False)  # fmt: skip
    centred, two, *_ = two_stage_finds.run_keep(GRID, b, hare, [0, 8], 1, "nearest", 0.2, True)  # fmt: skip
    assert grid_tile[8] == [] and centred[8] == [moved]
    assert one == [1, 1] and two == [1, 2]


def test_within_three_widths_is_judged_apart_from_right_and_needs_a_position(
    monkeypatch,
):
    monkeypatch.setattr("training.experiments.hare.scoreboard.widths_at", lambda balls, *_: [10.0] * len(balls))  # fmt: skip
    marks = [{"ball_x": "1000", "ball_y": "600", "b_state": "right", "w_state": "right", "b_x": "1200", "b_y": "600", "w_x": "1001", "w_y": "600"}]  # fmt: skip
    marks += [marks[0] | {"w_state": "none", "w_x": "", "w_y": ""}]
    outline = {"polygon": [[100, 400], [7300, 400], [7400, 1500], [50, 1500]], "picture": [7680, 2160]}  # fmt: skip
    two_stage_finds.within_widths(marks, outline)
    assert [r["close"] for r in marks] == [{"b": False, "w": True}, {"b": False, "w": False}]  # fmt: skip


def test_the_way_that_asks_comes_with_its_files_and_changes_no_other(tmp_path):
    ball, looks = [3000.0, 600.0, 0.6, 8.0], range(0, 8 * 40, 8)
    outline = [[100, 400], [7300, 400], [7400, 1500], [50, 1500]]
    person = [[0.4, 0.3, 0.41, 0.35]]
    b = {"width": 7680, "height": 2160, "frames": list(looks), "player_boxes": [person] * 40}  # fmt: skip
    b["balls"] = [[] if t == 80 else [[3000 / 7680, 600 / 2160, 0.6, 8 / 2160]] for t in looks]  # fmt: skip
    (tmp_path / "b.json").write_text(json.dumps(b))
    (tmp_path / "hare.json").write_text(json.dumps({"frames": {str(t): [ball] for t in looks}}))  # fmt: skip
    (tmp_path / "field.json").write_text(json.dumps({"polygon": outline}))
    args = ["--b", tmp_path / "b.json", "--hare", tmp_path / "hare.json", "--field", tmp_path / "field.json"]  # fmt: skip
    args += ["--watch", "--mixed", "--hare-margin", 200]
    two_stage_finds.main([str(v) for v in [*args, "--out", tmp_path / "without"]])
    halved = {"g": {"map": {"from": [0.0, 1.0], "to": [0.0, 0.5]}}}
    (tmp_path / "maps.json").write_text(json.dumps(halved))
    # another form of the Hare's finds: its surest is a different thing, and a search of it takes fewer crops
    other = {str(t): [[6000.0, 1200.0, 0.9, 8.0], [*ball[:2], 0.2, 8.0]] for t in looks}
    (tmp_path / "other.json").write_text(json.dumps({"frames": other, "crops_per_look": 7}))  # fmt: skip
    args += [f"--other=-100={tmp_path / 'other.json'}"]
    (tmp_path / "hare150.json").write_text(json.dumps({"frames": {str(t): [ball] for t in looks}, "crops_per_look": 5}))  # fmt: skip
    many = {str(t): [[100.0 * k, 900.0, 0.9 - k / 100, 8.0] for k in range(30)] for t in looks}  # fmt: skip
    (tmp_path / "many.json").write_text(json.dumps({"frames": many, "crops_per_look": 300}))  # fmt: skip
    args += [f"--other=rs={tmp_path / 'many.json'}", f"--other=s={tmp_path / 'other.json'}", f"--other=s-150={tmp_path / 'hare150.json'}", "--longer"]  # fmt: skip
    second = {str(t): other[str(t)] if n % 2 == 0 else [] for n, t in enumerate(looks)}
    (tmp_path / "second.json").write_text(json.dumps({"frames": second, "crops_per_look": 7}))  # fmt: skip
    args += [f"--other=s-2nd={tmp_path / 'second.json'}"]
    fourth = {str(t): other[str(t)] if n % 4 == 0 else [] for n, t in enumerate(looks)}
    (tmp_path / "fourth.json").write_text(json.dumps({"frames": fourth, "crops_per_look": 7}))  # fmt: skip
    args += [f"--other=s-4th={tmp_path / 'fourth.json'}"]
    args += ["--asked", "--pointed", 1, "--score-map", tmp_path / "maps.json", "--score-map-game", "g"]  # fmt: skip
    two_stage_finds.main([str(v) for v in [*args, "--out", tmp_path / "with"]])
    names = {f.name for f in (tmp_path / "without").iterdir()}
    more = {f.name for f in (tmp_path / "with").iterdir()} - names
    mapped = {f"b-hare-mix{k}m.json" for k in range(4)}
    others = {"b-hare-mix0-100.json", "b-hare-h-100.json", "b-hare-mix0rs.json", "b-hare-hrs.json"}  # fmt: skip
    others |= {"b-hare-mix0rs24.json", "b-hare-mix0-24.json"}
    for name, n in (("rs", 12), ("rs24", 24)):
        found = json.loads((tmp_path / "with" / f"b-hare-mix0{name}.json").read_text())
        assert found["frames"] == {t: rows[:n] for t, rows in many.items()}
    # the pointer: with the other form the Hare points at another tile, where Detector B sees nothing
    pointers = {f"{w}.json" for w in ("b-hare1", "b-hare1-prev", "b-prev1", "b-hare1-prev-100", "b-hare1s-prev", "b-hare1s-prev-150", "b-hare1s-prev-2nd", "b-hare1s-prev-keep", "b-hare1s-prev-keepc", "b-hare1-prev-keep", "b-hare1-prev-keepc", "b-hare1-prev-2nd", "b-hare1-prev-keep-2nd", "b-hare1-prev-keepc-2nd", "b-hare1s-prev-keep-2nd", "b-hare1s-prev-keepc-2nd")}  # fmt: skip
    pointers |= {f"{w}.json" for w in ("b-hare1s-prev-4th", "b-hare1s-prev-keep-4th", "b-hare1s-prev-keepc-4th", "b-hare1s-prev-keepc-2nd-lost", "b-hare1s-prev-keepc-wary-kept", "b-hare1s-prev-keepc-wary-field-kept", "b-hare1s-prev-keepc-wary-field-kept-2nd-lost", "hare-b-hare1s-prev-keepc-wary-field-kept-2nd-lost", "b-hare-mix0-2nd", "b-hare-mix0-4th")}  # fmt: skip
    assert more == {"b-hare-h.json", "asked.json"} | mapped | others | pointers
    one, two = (json.loads((tmp_path / "with" / f"b-hare1-prev{x}.json").read_text())["frames"] for x in ("", "-100"))  # fmt: skip
    assert len(one["8"]) == 1 and not any(two.values())
    found = json.loads((tmp_path / "with" / "b-hare1s-prev.json").read_text())
    assert found["way"] == "b-hare1s-prev" and found["frames"] == two
    with (tmp_path / "with" / "tiles.csv").open(newline="") as f:
        crops = {r["way"]: r["crops"] for r in csv.DictReader(f)}
    assert crops["b-hare1s-prev"] == "7.0" and crops["b-hare1s-prev-150"] == "5.0"
    assert crops["b-hare1s-prev-2nd"] == crops["b-hare-mix0-2nd"] == "3.5"
    assert crops["b-hare1s-prev-keepc-4th"] == crops["b-hare-mix0-4th"] == "1.8"
    # the Hare points beside the ball in this order, so Detector B finds nothing and every look between is searched too, but the one
    # after a find
    assert 3.5 < float(crops["b-hare1s-prev-keepc-2nd-lost"]) < 7
    for nth in (2, 4):
        name = {2: "b-hare-mix0-2nd", 4: "b-hare-mix0-4th"}[nth]
        found = json.loads((tmp_path / "with" / f"{name}.json").read_text())["frames"]
        assert found == {str(t): [ball] if n % nth == 0 else [] for n, t in enumerate(looks)}  # fmt: skip
    whole = len(crops_of((7680, 2160), 256, np.array(outline, np.float32), 200.0))
    assert float(crops["b-hare1-prev-2nd"]) == whole / 2
    for w in ("b-hare1-prev-keep", "b-hare1-prev-keepc"):
        assert float(crops[f"{w}-2nd"]) == whole / 2 and crops[f"{w.replace('1-', '1s-')}-2nd"] == "3.5"  # fmt: skip
    # in raw order the Hare points at the ball at every second look, and its place is looked at between them
    found = json.loads((tmp_path / "with" / "b-hare1-prev-2nd.json").read_text())
    assert found["frames"]["8"] == one["8"]
    found = json.loads((tmp_path / "with" / "b-hare1s-prev-150.json").read_text())
    assert found["frames"] == one
    found = json.loads((tmp_path / "with" / "b-hare-mix0-100.json").read_text())
    assert found["frames"] == other
    found = json.loads((tmp_path / "with" / "b-hare-mix0m.json").read_text())["frames"]
    assert all(rows == [[3000.0, 600.0, 0.3, 8.0]] for rows in found.values())
    for name in names - {"tiles.csv"}:
        assert (tmp_path / "with" / name).read_bytes() == (tmp_path / "without" / name).read_bytes()  # fmt: skip
    did = json.loads((tmp_path / "with" / "asked.json").read_text())["b-hare-h"]
    assert did["asked"] == [80] and did["first"] == [0]
    fewer = json.loads((tmp_path / "with" / "asked.json").read_text())["b-hare-h-100"]
    assert fewer["asked"] == [80]
    with (tmp_path / "with" / "tiles.csv").open() as f:
        rows = list(csv.DictReader(f))
    receipt = {"players_every": 4, "choosings": 1}
    (r,) = two_stage_finds.with_passes(rows, {"b-hare-h": receipt}, 45, 300)
    # the Hare's crops only at the look where it was asked
    crops = float(r["crops"])
    whole = len(crops_of((7680, 2160), 256, np.array(outline, np.float32), 200.0))
    assert crops == round(whole / 40, 1) and r["asked_by"] == "no-sure-find:1"
    assert r["hours_of_crops"] == round(13_500 * crops / 281 / 3600, 2)
    assert r["tiles_mean"] == round((45 + 39) / 40, 2)
    # chosen twice: the film once more, a tile and a frame used where the path has a place, and three times the first choosing
    again = {"players_every": 8, "choosings": 2, "between": {"looks": 39, "without a place": 9}}  # fmt: skip
    (t,) = two_stage_finds.with_passes(rows, {"b-hare-h-twice": again}, 45, 300)
    assert t["crops"] == crops and t["players_every"] == 4 and t["choosings"] == 2
    assert t["tiles_mean"] == round((45 + 39 + 30) / 40, 3)
    assert t["hours_of_players"] == r["hours_of_players"]
    assert t["hours_of_choosing"] == pytest.approx(3 * r["hours_of_choosing"], abs=0.02)
    more = 13_500 * (39 * 8 * 0.0054 + 30 * (0.018 - 0.0054)) / 40 / 3600
    assert t["hours_of_reading"] - r["hours_of_reading"] == pytest.approx(more, abs=0.011)  # fmt: skip
    # the same without a search for players: their time is gone and nothing else
    (n,) = two_stage_finds.with_passes(rows, {"b-hare-h-twice-noplayers": again | {"players_every": 0}}, 45, 300)  # fmt: skip
    assert n["hours_of_players"] == 0 and n["players_every"] == 0
    assert t["hours_every_8"] - n["hours_every_8"] == pytest.approx(13_500 * 0.85 / 4 / 3600, abs=0.11)  # fmt: skip
    assert {k for k in t if t[k] != n[k] and "every" not in k} == {"way", "hours_of_players", "hours_unrounded"}  # fmt: skip
    # a first path without a search for players has its own finds, not those of the way it is compared with
    few = [rows[0] | {"way": w, "tiles_mean": n} for w, n in (("b-hare2-prev", 9), ("b-hare2s-prev", 2))]  # fmt: skip
    (n,) = two_stage_finds.with_passes(few, {"b-hare2s-prev-noplayers": {"players_every": 0, "choosings": 1}}, 45, 300)  # fmt: skip
    assert n["tiles_mean"] == 2 and n["hours_of_players"] == 0
    for way in ("b-hare-mix0", "b-hare-mix0-24", "b-hare-mix0rs24"):
        (r,) = two_stage_finds.with_passes(rows, {way: receipt}, 45, 300)
        assert float(r["crops"]) == 300 and float(r["tiles_mean"]) == 0
    (r,) = two_stage_finds.with_passes(rows, {"b-hare-mix0-100": receipt}, 45, 300)
    assert r["crops"] == 7 and r["tiles_mean"] == 0 and r["hours_of_crops"] == round(13_500 * 7 / 281 / 3600, 2)  # fmt: skip


def test_a_hold_is_two_seconds_on_a_wrong_object_and_says_whether_the_hare_was_asked():
    game = still_game({}) | {"states": Counter()}
    ball, wrong = (1000.0, 900.0), (5000.0, 900.0)
    strong = dict.fromkeys(game["looks"], ball)
    places = dict.fromkeys(game["looks"], ball)
    places |= {t: wrong for t in game["looks"] if 80 <= t <= 160 or 240 <= t <= 264}
    for asked, never in (([80], 1), ([88], 0), ([160], 0), ([168], 1)):
        got = two_stage_finds.holds(game, places, strong, asked)
        for name in ("against the strong path", "by the marks"):
            # 24 frames of the second are 1.2 s
            assert got[name]["holds"] == 1 and got[name]["longest, seconds"] == [4.0]
            assert got[name]["never asked"] == never
            assert got[name]["never asked, longest"] == 4.0 * never
    # one of five seconds is listed with its time and the looks with the Hare in it
    longer = places | {t: wrong for t in game["looks"] if 80 <= t <= 184}
    listed = "listed: first frame, at second, seconds, looks with the Hare"
    for asked, n in ((None, None), ([80, 88, 176, 184, 192], 3)):
        for part in two_stage_finds.holds(game, longer, strong, asked).values():
            assert part[listed] == [[80, 4.0, 5.2, n]]
    # the runs without a position where the first path was right
    gap = {t: xy for t, xy in places.items() if not 304 <= t <= 320 and t != 80}
    got = two_stage_finds.gone(game, dict.fromkeys(game["looks"], ball), gap, strong)
    for name in ("by the marks", "with the strong path"):
        assert got[name]["looks"] == 4 and got[name]["runs"] == 2
        assert got[name]["longest: first frame, seconds"] == [[304, 1.2], [80, 0.4]]
    # a missing place is not a wrong object
    gone = {t: xy for t, xy in places.items() if xy == ball}
    got = two_stage_finds.holds(game, gone, strong)["against the strong path"]
    assert got["holds"] == 0 and "never asked" not in got


def test_a_wrong_mark_is_named_by_what_the_path_lies_on():
    game = {"people": {80: [[2000, 800, 2060, 920]]}, "polygon": [[100, 400], [7300, 400], [7400, 1500], [50, 1500]]}  # fmt: skip

    def mark(frame, state, x="", y=""):
        return {"frame": frame, "ball_x": "3000", "ball_y": "900", "w_state": state, "w_x": x, "w_y": y}  # fmt: skip

    marks = [mark(80, "right", "3000", "900"), mark(82, "wrong", "2030", "915"), mark(82, "wrong", "4000", "300")]  # fmt: skip
    marks += [mark(80, "none"), mark(90, "wrong", "5000", "900")]
    got = two_stage_finds.off_the_ball(game, marks, "w")
    assert got == {"feet": 1, "beside the field": 1, "no players": 1}
    assert two_stage_finds.off_the_ball(game, [{"frame": 80}], "w") == {}


def test_a_look_counts_only_after_the_rest_began():
    kinds = {"ball": (2, 1), "not the ball": (2, 0), "no marks": (0, 0)}
    rests = [
        {"first_frame": 100, "last_frame": 200, "x": 50, "y": 60}
        | {"marks_within_1_s": m, "marks_with_the_ball_there": n}
        for m, n in kinds.values()
    ]
    got = two_stage_finds.at_rests(rests, {100}, {104: (55.0, 60.0)})
    for kind in kinds:
        assert got[kind] == {"rests": 1, "with a look": 0, "best candidate there": 1}
    got = two_stage_finds.at_rests(rests, {200}, {104: (90.0, 60.0)})
    for kind in kinds:
        assert got[kind] == {"rests": 1, "with a look": 1, "best candidate there": 0}


def test_a_look_soon_after_the_wrong_thing_is_taken_is_noticed():
    looks, ball = (
        list(range(0, 400, 8)),
        dict.fromkeys(range(0, 400, 8), (1000.0, 900.0)),
    )
    game = {"looks": looks, "play": [(0, 400)], "n": 400, "fps": 20.0, "ball": ball}
    game |= {"size": (7680, 2160), "known": known_places(ball, 400, 20.0)}
    game |= {"polygon": [[100, 400], [7300, 400], [7400, 1500], [50, 1500]]}
    best = {str(t): ball[t] if t < 200 else (5000.0, 900.0) for t in looks}
    path = np.full((400, 2), (1000.0, 900.0))
    for whole, noticed in (([0, 224], 1), ([0, 200], 0), ([0, 320], 0)):
        game["states"] = Counter()
        places = {str(t): [best[str(t)]] for t in looks if t not in whole}
        what = {"w": {"whole": whole, "best": best, "places": places}}
        got = two_stage_finds.called(what, game, {"w": path}, [])["w"]
        assert got["best candidate"]["stretches on a wrong object"] == 1
        assert got["best candidate"]["noticed in time"] == noticed
        assert got["chosen path"]["stretches on a wrong object"] == 0
        # from frame 200 on the crops lie around the wrong thing
        late = sum(t >= 200 for t in looks) - sum(t >= 200 for t in whole)
        assert got["of them with the ball in no crop"] == late


def test_the_hours_hold_every_part():
    got = two_stage_finds.all_hours(0.6, 10.0, 1, 4)
    parts = 8 * 0.041 + 0.09 + 0.85 / 4 + 0.6 * 0.165
    every_8 = parts + 3 * 0.018 + 5 * 0.0054 + 10 / 281
    assert got["hours_every_8"] == round(13_500 * every_8 / 3600, 1)
    assert got["hare_ms_a_frame_least"] == round(18 + 1000 / 281, 1)
    assert got["hours_every_frame_least"] < got["hours_every_frame_most"]
    twice = two_stage_finds.all_hours(0.6, 10.0, 1, 4, again=1)
    assert twice["hare_ms_a_frame_least"] == round(36 + 1000 / 281, 1)
    assert twice["hours_every_8"] > got["hours_every_8"]
    more = two_stage_finds.all_hours(0.6, 10.0, 1, 1)
    assert more["hours_every_8"] - got["hours_every_8"] > 2  # players at every look
    assert two_stage_finds.all_hours(60, 0, 0, 1)["hare_ms_a_frame_least"] == ""
    dear = two_stage_finds.all_hours(0.6, 100.0, 1, 4, crop_s=0.01)
    cheap = two_stage_finds.all_hours(0.6, 100.0, 1, 4)
    assert dear["hours_every_8"] - cheap["hours_every_8"] == pytest.approx(13_500 * (1 - 100 / 281) / 3600, abs=0.11)  # fmt: skip
    assert dear["hare_ms_a_frame_least"] == 28


def test_the_hours_of_one_case_worked_by_hand():
    """One tile, ten crops of 4 ms, players at every 4th look, a path chosen three times, half of the looks asked after the game.

    A look: film 0.328, path 0.27, players 0.2125, tile 0.165, asked later 0.5 x 0.234 = 0.117; decoding 0.054 + 0.027; crops 0.04.
    That is 1.2135 s; 13,500 looks take 4.55 hours. With the path chosen once 1.0335 s and 3.88 hours, less another 0.117 s 3.44."""
    case = {"crop_s": 0.004, "asked": 0.5}
    got = two_stage_finds.all_hours(1, 10, 1, 4, choosings=3, **case)
    assert got["hours_every_8"] == 4.6
    assert (
        got["hours_every_frame_most"] == 5.8
    )  # 1.0925 + 8 x (0.018 + 0.04) = 1.5565 s
    assert two_stage_finds.all_hours(1, 10, 1, 4, **case)["hours_every_8"] == 3.9
    assert two_stage_finds.all_hours(1, 10, 1, 4, crop_s=0.004)["hours_every_8"] == 3.4


def test_a_way_that_asked_gets_its_looks_added():
    rows = [
        {"way": "b", "looks": "1000", "tiles_mean": "60", "asked_by": "", "crops": ""},
        {"way": "b-hare-w1a", "looks": "1000", "tiles_mean": "0.6", "asked_by": "weak:10", "crops": "9", "crops_least": "1"},
        {"way": "b-hare-mix0", "looks": "1000", "tiles_mean": "0", "asked_by": "", "crops": ""},
    ]  # fmt: skip
    asked = {str(t): {"why": "no find", "round": 1} for t in range(20)}
    receipts = {r["way"]: {"players_every": 1 if r["way"] == "b" else 4, "choosings": 1} for r in rows}  # fmt: skip
    receipts["b-hare-w1d"] = {"players_every": 4, "asked": asked, "ask_rounds": 1, "choosings": 3}  # fmt: skip
    followed = {"followers": 5, "crops": 2000, "looks": 100}
    receipts["b-hare-w1d3"] = receipts["b-hare-w1d"] | {"followed": followed}
    receipts["b-hare-mix0d"] = {"players_every": 4, "asked": {}, "ask_rounds": 0, "choosings": 2}  # fmt: skip
    got = {r["way"]: r for r in two_stage_finds.with_passes(rows, receipts, 60, 281)}
    assert got["b"]["b_passes_per_1000_looks"] == 1000 and got["b"]["crops"] == 0
    assert got["b-hare-w1a"]["b_passes_per_1000_looks"] == 10
    assert got["b-hare-w1d"]["b_passes_per_1000_looks"] == 30
    assert got["b-hare-w1d"]["asked_by"] == "weak:10 no-find:20"
    assert got["b-hare-w1d"]["hours_every_8"] > got["b-hare-w1a"]["hours_every_8"]
    assert got["b-hare-w1d3"]["crops"] == 9 + 2 and got["b-hare-w1d3"]["again"] == 0.1
    assert got["b-hare-w1d3"]["hours_every_8"] > got["b-hare-w1d"]["hours_every_8"]
    assert got["b-hare-mix0"]["crops"] == got["b-hare-mix0d"]["crops"] == 281
    assert got["b-hare-w1a"]["seconds_a_crop"] == round(1 / 281, 6)
    assert (
        got["b-hare-w1d"]["choosings"] == 3 and got["b-hare-w1d"]["asked_later"] == 0.02
    )
    # nothing was asked, and choosing once more still costs 0.09 s a look
    assert got["b-hare-mix0d"]["hours_every_8"] > got["b-hare-mix0"]["hours_every_8"]
    # 1,500 tiles on the path in three rounds: the first reads the video once more, the others look for their own
    path = {"looks": 1000, "checked": {"tiles": 1500, "tiles_by_round": [1000, 400, 100]}}  # fmt: skip
    again = 1000 * 0.0558 + 1000 * 0.0558 + 100 * 0.234
    assert two_stage_finds.read_again_s(path) == pytest.approx(again)
    receipts["b-hare-mix0p"] = receipts["b-hare-mix0"] | path | {"asked": asked, "choosings": 4}  # fmt: skip
    got = {r["way"]: r for r in two_stage_finds.with_passes(rows, receipts, 60, 281)}
    mine, plain = got["b-hare-mix0p"], got["b-hare-mix0"]
    assert mine["tiles_mean"] == 1.5 + 20 * 60 / 1000 and mine["tiles_on_the_path"] == 1500  # fmt: skip
    more = 13.5 * (again + 2700 * 0.165 + 3 * 90 + 20 * 0.234) / 3600
    assert mine["hours_every_8"] - plain["hours_every_8"] == pytest.approx(more, abs=0.1)  # fmt: skip
    parts = sum(v for k, v in mine.items() if k.startswith("hours_of_"))
    assert parts == pytest.approx(mine["hours_every_8"], abs=0.08)
    with pytest.raises(SystemExit, match="how often"):
        two_stage_finds.with_passes(rows, {"b": {"players_every": 1}}, 60, 281)
    with pytest.raises(SystemExit, match="no row"):
        two_stage_finds.with_passes(rows, {"b-hare-w9x": receipts["b"]}, 60, 281)


def test_a_mark_is_in_reach_of_a_find_or_of_the_line_between_two():
    near, far, gone = [1000.0, 900.0, 0.5], [1100.0, 900.0, 0.5], [5000.0, 500.0, 0.9]
    frames = {0: [near, gone], 8: [far], 16: [gone], 24: [gone]}
    marks = [
        {"frame": str(t), "at_s": str(t / 20), "side": "near", "ball_x": str(x), "ball_y": "900"}
        for t, x in ((0, 1000), (4, 1050), (16, 1200), (24, 1300))
    ]  # fmt: skip
    got = two_stage_finds.reach(frames, marks, [10.0] * 4, 20.0, lambda *_: True)
    assert got["near"] == {"marks": 4, "within reach": 2}
    assert got["longest run out of reach"] == {"marks": 2, "seconds": 0.4}
    got = two_stage_finds.reach(frames, marks, [10.0] * 4, 20.0, lambda *_: False)
    assert got["near"]["within reach"] == 1  # the ball cannot have come that far


def still_game(finds=None):
    looks = list(range(0, 400, 8))
    ball = dict.fromkeys(looks, (1000.0, 900.0))
    game = {"looks": looks, "play": [(0, 400)], "n": 400, "fps": 20.0, "ball": ball}
    game |= {"size": (7680, 2160), "known": known_places(ball, 400, 20.0)}
    return game | {"states": Counter(), "finds": finds or {}}


def test_a_stretch_is_corrected_only_where_the_first_path_was_wrong():
    game, right, wrong = still_game(), (1000.0, 900.0), (5000.0, 900.0)
    first = {t: wrong if 100 <= t < 300 else right for t in game["looks"]}
    final = {t: wrong if 100 <= t < 200 else right for t in game["looks"]}

    def got(last, asked):
        return two_stage_finds.corrected(game, first, last, asked, 30.0)

    assert got(final, {200})["of them corrected within 2 s"] == 1
    assert got(final, {200})["laptop seconds for each corrected"] == 30
    assert got(final, {8})["of them with an extra look in them"] == 0
    assert got(first, {104})["of them corrected within 2 s"] == 0
    assert "found out" not in got(first, {152})  # one path: nothing was added

    late = got(final, {200, 8})
    assert late["looks over the whole field, added"]["of them with the path on the ball already"] == 1  # fmt: skip
    late = late["found out"]
    assert late["stretches of 2 s or more"] == late["found out"] == 1
    assert (
        late["corrected for the rest"] == 1 and late["repaired backwards, share"] == 0
    )
    # a look at 150 finds it out, but the path stays wrong until 200
    assert got(final, {152})["found out"]["corrected for the rest"] == 0
    whole = dict.fromkeys(game["looks"], right)
    assert got(whole, {200})["found out"]["repaired backwards, share"] == 1
    assert got(final, {8})["found out"]["found out"] == 0
    both = two_stage_finds.corrected(game, first, final, {200}, 30.0, whole)
    assert both["found out"]["the backward follower is on the ball in"] == 1


def test_a_stretch_is_found_out_after_its_first_look_and_right_from_the_first_pass():
    """The first path is on the wrong thing from look 104 to 296, 192 frames or 25 looks."""
    game, right, wrong = still_game(), (1000.0, 900.0), (5000.0, 900.0)
    looks = game["looks"]
    first = {t: wrong if 104 <= t <= 296 else right for t in looks}
    final = {t: wrong if 104 <= t < 200 else right for t in looks}

    def got(asked, final=final, first=first, game=game):
        return two_stage_finds.corrected(game, first, final, asked, 30.0)["found out"]

    assert got({104})["found out"] == 0  # it took the wrong thing there
    assert got({112})["found out"] == 1
    assert got({272})["corrected for the rest"] == 1  # 1.2 s before the end
    for t in (280, 296):  # the first path was about to come back by itself
        assert (got({t})["found out"], got({t})["too late"], got({t})["corrected for the rest"]) == (0, 1, 0)  # fmt: skip
    assert got({304})["found out"] == got({304})["too late"] == 0
    # the second look alone would call it corrected; from the first one on the path was still wrong
    assert got({152, 296})["corrected for the rest"] == 0
    assert got({200, 296})["corrected for the rest"] == 1
    # read first: 13 of the 25 looks are right in the end, whether it was found out or not
    for asked in (set(), {104}, {200}):
        assert got(asked)["looks in them"] == 25
        assert got(asked)["of them right in the end, share"] == 0.52

    def lasting(last):
        return got(set(), first={t: wrong if 104 <= t <= last else right for t in looks})  # fmt: skip

    assert lasting(144)["stretches of 2 s or more"] == 1  # 40 frames are exactly 2 s
    assert lasting(136)["stretches of 2 s or more"] == 0
    assert lasting(136)["of them right in the end, share"] is None

    # where no mark is in play nothing is known, so no stretch
    ball = {t: right for t in looks if t < 96}
    stopped = game | {"ball": ball, "known": known_places(ball, 400, 20.0)}
    assert got({200}, game=stopped)["stretches of 2 s or more"] == 0
    all_of = two_stage_finds.corrected(stopped, first, final, {200}, 30.0, None, {8, 200})  # fmt: skip
    assert all_of["looks over the whole field, all"] == {
        "looks": 2,
        "with a known ball in play": 1,
        "of them with the path on the ball already": 1,
    }


def test_the_last_step_reads_only_the_chosen_ways(tmp_path, monkeypatch):
    """One candidate's own passes found nothing out; the one asked after the game did, and what it took is charged."""
    from training.experiments.hare import follow_first, game_table, scoreboard

    right, wrong = (1000.0, 900.0), (5000.0, 900.0)
    outline = [[100, 400], [7300, 400], [7400, 1500], [50, 1500]]
    game = still_game({}) | {"polygon": outline, "grid": GRID, "diameter": lambda p: 20.0, "people": {}}  # fmt: skip
    looks = game["looks"]
    way = {"best": {}, "places": {str(t): [right] for t in looks}, "crops": 0}
    what = {w: way | {"whole": [0, 152]} for w in ("b-hare-w1a", "b-hare-w2a")}
    (tmp_path / "watched.json").write_text(json.dumps(what))
    paths = {}
    for name, back, more in (("w1a", 300, {}), ("w1d", 200, {"200": {"why": "rest"}})):
        path = np.full((400, 2), right)
        path[100:back] = wrong
        folder = tmp_path / f"b-hare-{name}"
        paths[folder.name] = path
        folder.mkdir()
        receipt = {"asked": more, "choosings": 3 if more else 1, "looks": 50}
        (folder / "cpu-receipt.json").write_text(json.dumps(receipt))
        (folder / "looks.json").write_text(json.dumps({"frames": {"0": []}}))
    with (tmp_path / "marks.csv").open("w", newline="") as f:
        wr = csv.DictWriter(f, ["frame", "at_s", "side", "in_play", "ball_x", "ball_y"])
        wr.writeheader()
        wr.writerow({"frame": 80, "at_s": 4, "side": "far", "in_play": 1, "ball_x": 1000, "ball_y": 900})  # fmt: skip
    asked_for = []

    def read(text, playing=False):
        asked_for.append(playing)
        return game

    monkeypatch.setattr(follow_first, "read_game", read)
    monkeypatch.setattr(game_table, "load", lambda folder: {"path": paths[folder.name], "source": "g"})  # fmt: skip
    paths["strong"] = np.full((400, 2), right)
    (tmp_path / "strong").mkdir()
    strong = tmp_path / "strong" / "cpu-receipt.json"
    strong.write_text(json.dumps({"crowd": "beside", "every": 4}))
    monkeypatch.setattr(scoreboard, "widths_at", lambda at, *_: np.full(len(at), 20.0))
    a = {"called": tmp_path / "watched.json", "paths": tmp_path, "game": "", "rests": None, "marks": tmp_path / "marks.csv"}  # fmt: skip
    ways = ["b-hare-w1a", "b-hare-w1d"]
    a |= {"strong": strong.parent, "ways": ways, "hare_margin": 100.0, "ball_px": None, "crop_s": 0.004, "out": tmp_path / "o.json"}  # fmt: skip
    two_stage_finds.write_called(argparse.Namespace(**a))
    got = json.loads((tmp_path / "o.json").read_text())["ways"]
    assert asked_for == [True] and list(got) == ways
    late = got["b-hare-w1d"]["corrected"]
    assert late["looks over the whole field, all"]["looks"] == 3
    assert late["looks over the whole field, added"]["looks"] == 1
    # the first path's own pass at 152 does not count, or the stretch would not be right from there on
    assert late["found out"]["found out"] == late["found out"]["corrected for the rest"] == 1  # fmt: skip
    # one pass of Detector B, one look read once more, two more choosings of 50 looks
    tiles = len(GRID) * 0.165
    assert late["laptop seconds for the extra looks"] == round(tiles + 0.234 + 2 * 0.09 * 50)  # fmt: skip
    assert "found out" not in got["b-hare-w1a"]["corrected"]
    # the first path is apart from look 104 to 296, the final one until 192; the look added at 200 mends the rest
    beside = got["b-hare-w1d"]["against the strong path"]
    assert (beside["far"], beside["looks in them"], beside["mended"]) == (12, 25, 13)
    assert beside["found out"] == beside["corrected"] == 1 and beside["harm"] == 0
    assert got["b-hare-w1a"]["against the strong path"]["far"] == 25
    assert got["b-hare-w1a"]["holds of the path"]["against the strong path"]["holds"] == 1  # fmt: skip
    strong.write_text(json.dumps({"crowd": "degrees", "every": 4}))
    with pytest.raises(SystemExit, match="not the strong path"):
        two_stage_finds.write_called(argparse.Namespace(**a))


def test_three_looks_together_are_surer_than_one():
    ball, bag = [1000.0, 900.0, 0.5], [5000.0, 900.0, 0.9]
    finds = {t: [ball, bag] if t == 80 else [bag, [*ball[:2], 0.95]] for t in range(0, 400, 8)}  # fmt: skip
    marks = [{"frame": "80", "side": "far"}, {"frame": "160", "side": "near"}]
    got = two_stage_finds.looks_together(still_game(finds), marks, np.array([10, 10]))
    assert got["far"] == {
        "marks": 1,
        "the best find in one look": 0,
        "among the finds in one look": 1,
        "the best find in at least two of three": 1,
    }
    assert got["near"]["the best find in one look"] == 1
