"""Wrong finds of the model, and random places in the same zones, as "not the ball" examples."""

import argparse
import json
from collections import Counter

import numpy as np
import pytest

from training.experiments.hare import common as hc
from training.experiments.hare import mine_finds as mf
from training.experiments.tile_gate.common import jpeg, save_npz

FIELD = np.array([[600, 600], [3400, 600], [3400, 1700], [600, 1700]], np.float32)
SIZE, MARK = (4000, 2000), (2000.0, 1000.0)


def width(at):
    return 20.0


def test_sure_finds_off_the_ball_are_taken_by_zone():
    finds = [
        (2050, 1000, 0.99),  # within 3 ball widths of the mark
        (1000, 1000, 0.9), (1040, 1000, 0.8),  # one object
        (1200, 1000, 0.7), (1400, 1000, 0.6), (1600, 1300, 0.5),  # one too many inside
        (1000, 450, 0.5), (1500, 610, 0.45), (3000, 450, 0.4),  # one too many off the field
        (3000, 1000, 0.29),
    ]  # fmt: skip
    got = [(f[0], where) for f, where in mf.choose(finds, MARK, FIELD, width)]
    assert got == [(1000, "beside"), (1500, "on the outline"), (1000, "inside"), (1200, "inside"), (1400, "inside")]  # fmt: skip


def test_nothing_is_taught_where_a_ball_may_be():
    def why(xy, second=()):
        return mf.refused(xy, MARK, second, SIZE, width)

    assert why((1000, 1000)) == ""
    assert why((2080, 1000)) == "the marked ball"  # in the 192 px square
    assert why((1000, 1000), [(1090, 1000, 0.2)]) == "a ball by the second finder"
    assert why((1000, 1000), [(1090, 1000, 0.19), (1200, 1000, 0.9)]) == ""
    # at the picture's edge the square is not centred on the find
    assert why((5, 5), [(180, 180, 0.5)]) == "a ball by the second finder"


def test_every_find_kept_has_a_random_place_in_its_zone():
    finds = [(1000, 1000, 0.9), (1000, 450, 0.5), (1500, 610, 0.45), (3000, 1000, 0.4)]
    second, counts = [(3010, 1000, 0.6), (1000, 1300, 0.9)], Counter()
    rng = np.random.default_rng(1)
    pairs = mf.pairs_of(rng, finds, MARK, second, FIELD, SIZE, width, 200, counts)
    assert counts == {"beside: kept": 1, "on the outline: kept": 1, "inside: kept": 1, "inside: a ball by the second finder": 1}  # fmt: skip
    for p in pairs:
        assert mf.zone(FIELD, p["mined"]) == mf.zone(FIELD, p["random"]) == p["zone"]
        assert mf.refused(p["random"], MARK, second, SIZE, width) == ""
        r = mf.sample("g", "s", 5, 5, p["mined"], SIZE, FIELD, rng)
        assert np.allclose(np.add(r["window"], r["around"]), p["mined"], atol=0.02)
        x0, y0, x1, y1 = r["taught"]
        assert (x1 - x0, y1 - y0) == (192, 192) and x0 >= 0 and y1 <= 768
        assert x0 <= r["around"][0] <= x1 and y0 <= r["around"][1] <= y1


def folder(root, game, rows, **more):
    (root / game / "samples").mkdir(parents=True)
    for r in rows:
        save_npz(root / game / "samples" / f"{r['i']}.npz", {"f0": jpeg(np.full((160, 160, 3), r["i"], np.uint8))})  # fmt: skip
    text = "".join(json.dumps(r) + "\n" for r in rows)
    (root / game / "samples.jsonl").write_bytes(text.encode())
    done = {"samples_jsonl_sha256": hc.sha256_bytes(text.encode())} | more
    (root / game / "DONE").write_text(json.dumps(done))
    return done


def pairs(game, n):
    return [{"game": game, "role": "train", "i": 2 * p + k, "pair": p, "label": part, "zone": "inside"} for p in range(n) for k, part in enumerate(mf.PARTS)]  # fmt: skip


def test_both_parts_join_the_same_pairs_and_the_held_back_game_stays_out(tmp_path):
    mined, data = tmp_path / "mined", tmp_path / "data"
    marker = {"schema": mf.SCHEMA, "trial": 0}
    folder(mined, "a", pairs("a", 4), **marker)
    folder(mined, "h", pairs("h", 4), **marker)
    man = {"spec": {"store": 768, "radius": 4}, "games": {}}
    for g in "ah":
        rows = [{"game": g, "role": "train", "i": i} for i in range(3)]
        man["games"][g] = folder(data, g, rows, role="train", samples=3, empties=0)
    raw = json.dumps(man).encode()
    (data / "manifest.json").write_bytes(raw)
    selection = {"schema": "hare_training_selection/1", "dataset_manifest_sha256": hc.sha256_bytes(raw), "keep": {"a": [0, 2], "h": [1]}}  # fmt: skip
    (tmp_path / "set.json").write_text(json.dumps(selection))
    used = {}
    for part in mf.PARTS:
        a = argparse.Namespace(mined=[mined], data=data, selection=tmp_path / "set.json", part=part, hold_back=["h"], most=3, seed=0, out=tmp_path / f"data-{part}", out_selection=tmp_path / f"{part}.json")  # fmt: skip
        mf.join(a)
        keep = json.loads(a.out_selection.read_bytes())["keep"]
        assert keep == {"a": [0, 2, 3, 4, 5], "h": [1]}
        rows = [json.loads(line) for line in (a.out / "a" / "samples.jsonl").read_text().splitlines()]  # fmt: skip
        assert [r["i"] for r in rows] == list(range(6))
        assert {r["label"] for r in rows[3:]} == {part}
        used[part] = [r["pair"] for r in rows[3:]]
        for r in rows[3:]:
            assert (a.out / "a" / "samples" / f"{r['i']}.npz").read_bytes() == (mined / "a" / "samples" / f"{r['mined_i']}.npz").read_bytes()  # fmt: skip
    assert used["mined"] == used["random"] and len(used["mined"]) == 3
    assert (
        json.loads((data / "manifest.json").read_bytes()) == man
    )  # the old data stays
    (mined / "a" / "DONE").write_text(json.dumps(marker | {"trial": 40}))
    with pytest.raises(SystemExit, match="a is a trial"):
        mf.read_mined(mined)


def test_rounds_keep_their_shares_of_the_cap():
    def mined(n):
        return {g: pairs(g, n) for g in "ah"}

    taken = mf.taken_of_rounds([mined(6), mined(2)], ["h"], 4, 0)
    assert [len(t) for t in taken] == [3, 1]
    assert {g for t in taken for g, _ in t} == {"a"}
    assert taken == mf.taken_of_rounds([mined(6), mined(2)], ["h"], 4, 0)
    assert [len(t) for t in mf.taken_of_rounds([mined(6), mined(2)], ["h"], 99, 0)] == [6, 2]  # fmt: skip


def test_two_rounds_join_into_one_set(tmp_path):
    marker = {"schema": mf.SCHEMA, "trial": 0}
    first, second, data = tmp_path / "one", tmp_path / "two", tmp_path / "data"
    for mined in (first, second):
        folder(mined, "a", pairs("a", 2), **marker)
        folder(mined, "h", pairs("h", 2), **marker)
    man = {"spec": {"store": 768, "radius": 4}, "games": {}}
    for g in "ah":
        rows = [{"game": g, "role": "train", "i": 0}]
        man["games"][g] = folder(data, g, rows, role="train", samples=1, empties=0)
    raw = json.dumps(man).encode()
    (data / "manifest.json").write_bytes(raw)
    selection = {"schema": "hare_training_selection/1", "dataset_manifest_sha256": hc.sha256_bytes(raw), "keep": {"a": [0], "h": [0]}}  # fmt: skip
    (tmp_path / "set.json").write_text(json.dumps(selection))
    a = argparse.Namespace(mined=[first, second], data=data, selection=tmp_path / "set.json", part="mined", hold_back=["h"], most=99, seed=0, out=tmp_path / "out", out_selection=tmp_path / "out.json")  # fmt: skip
    mf.join(a)
    assert json.loads(a.out_selection.read_bytes())["keep"]["a"] == [0, 1, 2, 3, 4]
    assert json.loads((a.out / "manifest.json").read_bytes())["with_pairs"]["pairs of each round"] == [2, 2]  # fmt: skip


def test_the_mined_games_are_fetched_as_they_are(tmp_path, capsys):
    mined, here = tmp_path / "mined", tmp_path / "here"
    for game in "ab":
        folder(mined, game, pairs(game, 2), schema=mf.SCHEMA, trial=0)
    call = ["fetch", "--mined", str(mined), "--out", str(here)]
    mf.main(call)
    assert "2 games, 12 files, 12 of them copied now" in capsys.readouterr().out
    # a copy that was cut short, at its full size
    cut = here / "a" / "samples" / "1.npz"
    cut.write_bytes(cut.read_bytes()[:100].ljust(cut.stat().st_size, b"\0"))
    mf.main(call)
    assert "1 of them copied now" in capsys.readouterr().out
    assert cut.read_bytes() == (mined / "a" / "samples" / "1.npz").read_bytes()
    (here / "a" / "samples" / "9.npz").write_bytes(b"old")
    with pytest.raises(SystemExit, match="holds 1 files"):
        mf.main(call)
    (mined / "b" / "DONE").unlink()
    with pytest.raises(SystemExit, match="b is not finished"):
        mf.main(call)


def test_the_trainer_keeps_a_named_find_in_every_crop(tmp_path):
    pytest.importorskip("torch")
    from training.experiments.hare.train import Crops

    (tmp_path / "g" / "samples").mkdir(parents=True)
    img = np.zeros((768, 768, 3), np.uint8)
    img[376:384, 396:404] = 255
    save_npz(tmp_path / "g" / "samples" / "0.npz", {"f0": jpeg(img)})
    item = {"game": "g", "i": 0, "ball_store": None, "frame_wh": [4000, 2000], "window": [0, 0], "taught": [304, 284, 496, 476]}  # fmt: skip
    spec = {"offsets": [0], "crop": 256, "radius": 0, "store": 768, "diff": False, "colour_all": False, "pos": False}  # fmt: skip

    def shown(extra):
        rows = Crops(tmp_path, [item | extra] * 40, spec, False, 3)
        for x, _heat, _off, mask, present, taught, _ball in (rows[i] for i in range(40)):  # fmt: skip
            assert not mask.any() and present == 0
            yield bool(x[0].max() > 0.5 and taught.any())

    assert all(shown({"around": [400.0, 380.0]}))
    assert sum(shown({})) < 25
