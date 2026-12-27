"""The count on any computer calls the same steps as the script for Windows, and says where two choosings differ."""

import argparse
import json
import re
from pathlib import Path

import pytest

from training.experiments.hare import count_ways


@pytest.fixture(autouse=True)
def mock_file_system():
    """The real file system, in place of the shared stand-in."""


def settings(**more):
    return argparse.Namespace(
        seg=Path("seg"), field=Path("f.json"), b=[Path("b1"), Path("b2")], hare=[Path("h1")],
        **{"players_every": 4, "pointed_players_every": 1, "crowd": "beside"} | more,
    )  # fmt: skip


def call(way, **more):
    got = count_ways.choosing(way, Path("w"), settings(**more), "200")
    return " ".join(str(c).replace("\\", "/") for c in got)


def test_every_way_is_chosen_from_its_own_finds():
    assert "--finds w/finds/b.json --every 8 --crowd beside" in call("b")
    assert "--players-every" not in call("b") + call("b-hare-near")
    for way in ("b-hare-mix2", "b-hare-crops3", "b-hare-f", "b-follow-g", "b-hare-w5a"):
        assert f"--finds w/finds/{way}.json --players-every 4 --every 8" in call(way)
    assert "b-hare-mix0.json --check w/finds/b.json --players-every 4" in call("b-hare-mix0p")  # fmt: skip
    assert "--finds h1 --check w/finds/b.json --check-keeps-scores --players-every 4" in call("b-hare-mix0v")  # fmt: skip
    assert "b-hare-mix0.json --ask w/finds/b.json --ask-run 3" in call("b-hare-mix0d3")
    asks = call("b-hare-w12d")
    assert "b-hare-w12a.json --ask w/finds/b.json --ask-run 1 --hare-margin 200 --repair h1" in asks  # fmt: skip
    ends = call("b-hare-w1e3")
    assert "--ask" not in ends and "b-hare-w1e3.json --hare-margin 200 --repair h1" in ends  # fmt: skip


def test_the_ways_with_a_few_tiles_are_made_only_if_asked_for():
    asked = ["b-hare-mix3", "b-hare6-prev", "b-hare3", "b-hare3-prev", "b-hare-w12a"]
    assert count_ways.pointed(asked) == ["--pointed", 3, 6]
    assert count_ways.pointed(["b", "b-hare-mix0", "b-hare-w1a", "b-hare-crops3"]) == []
    assert count_ways.pointed(["b-hare-h", "b-hare3"]) == ["--asked", "--pointed", 3]
    assert "--finds w/finds/b-hare-h.json --players-every 4 --every 8" in call("b-hare-h")  # fmt: skip
    assert count_ways.needed(["b-hare-h"]) == {"b", "b-hare-h"}
    # mix0 on other forms of the Hare's finds
    for x in ("r", "-150"):
        assert f"--finds w/finds/b-hare-mix0{x}.json --players-every 4 --every 8" in call(f"b-hare-mix0{x}")  # fmt: skip
        assert count_ways.needed([f"b-hare-mix0{x}"]) == {"b", "b-hare-mix0", f"b-hare-mix0{x}"}  # fmt: skip
    assert "--finds w/finds/b-hare-hr.json --players-every 4 --every 8" in call("b-hare-hr")  # fmt: skip
    assert count_ways.needed(["b-hare-hr"]) == {"b", "b-hare-h", "b-hare-hr"}
    assert count_ways.pointed(["b-hare-hr"]) == ["--asked"]
    # more finds a look for the chooser
    assert "--top 24" in call("b-hare-mix0rs24") and "--top" not in call(
        "b-hare-mix0rs"
    )
    assert count_ways.needed(["b-hare-mix0rs24"]) == {"b", "b-hare-mix0", "b-hare-mix0rs", "b-hare-mix0rs24"}  # fmt: skip
    # a way read through the score map brings the same way without it
    assert "--finds w/finds/b-hare-mix0m.json --players-every 4 --every 8" in call("b-hare-mix0m")  # fmt: skip
    assert count_ways.needed(["b-hare-mix2m"]) == {"b", "b-hare-mix0", "b-hare-mix2", "b-hare-mix2m"}  # fmt: skip
    # another price of a find
    assert "--players-every 4 --no-floor --every 8" in call("b-hare-mix0-8c12")
    assert count_ways.needed(["b-hare-mix0-8c12"]) == {"b", "b-hare-mix0", "b-hare-mix0-8c12"}  # fmt: skip
    assert "--no-floor" not in call("b-hare-mix0-24") + call("b-hare-mix0r")
    # the pointer with a narrower limit for the Hare: players as the way itself has them
    assert count_ways.pointed(["b-hare6-prev-50", "b-hare-h-50"]) == ["--asked", "--pointed", 6]  # fmt: skip
    assert count_ways.needed(["b-hare6-prev-50"]) == {"b", "b-hare6-prev", "b-hare6-prev-50"}  # fmt: skip
    assert "--finds w/finds/b-hare6-prev-50.json --every 8" in call("b-hare6-prev-50")
    # the path chosen a second time, with a tile between two looks
    assert "--finds w/finds/b-hare-h.json --players-every 4 --every 8 --crowd beside --framing wide45 --between b1 b2 --out w/out/b-hare-h-twice --require-clean" in call("b-hare-h-twice")  # fmt: skip
    assert "b-hare6-prev.json --every 8" in call("b-hare6-prev-twice")
    assert count_ways.needed(["b-hare6-prev-twice"]) == {"b", "b-hare6-prev", "b-hare6-prev-twice"}  # fmt: skip
    assert count_ways.pointed(["b-hare6-prev-twice", "b-hare-h-twice"]) == ["--asked", "--pointed", 6]  # fmt: skip
    # the pointer in another order of the Hare's finds, all pointers with players at every 4th look
    assert count_ways.pointed(["b-hare1s-prev", "b-hare3s-prev"]) == ["--pointed", 1, 3]
    assert count_ways.needed(["b-hare2s-prev"]) == {"b", "b-hare2-prev", "b-hare2s-prev"}  # fmt: skip
    limit = "b-hare2s-prev-150-twice"
    assert count_ways.pointed([limit]) == ["--pointed", 2]
    assert count_ways.needed([limit, "b-hare2s-prev-twice"]) == {
        "b", "b-hare2-prev", "b-hare2s-prev", "b-hare2s-prev-150", limit, "b-hare2s-prev-twice",
    }  # fmt: skip
    raw = "b-hare1-prev-2nd-twice"
    assert count_ways.needed([raw, "b-hare2-prev-keep-twice"]) == {
        "b", "b-hare1-prev", "b-hare1-prev-2nd", raw, "b-hare2-prev", "b-hare2-prev-keep", "b-hare2-prev-keep-twice",
    }  # fmt: skip
    assert count_ways.pointed([raw, "b-hare2-prev-keep-twice"]) == ["--pointed", 1, 2]
    fewer = "b-hare1s-prev-2nd-twice"
    assert count_ways.pointed([fewer]) == ["--pointed", 1]
    assert count_ways.needed([fewer]) == {"b", "b-hare1-prev", "b-hare1s-prev", "b-hare1s-prev-2nd", fewer}  # fmt: skip
    for way in ("b-hare2s-prev", "b-hare2-prev", "b-hare3s-prev-twice", limit, fewer):
        assert "--players-every 4 --every 8" in call(way, pointed_players_every=4)
        assert "--players-every" not in call(way)
    # and without a search for players: the same call, but for their step and the folder
    none = f"{raw}-noplayers"
    assert count_ways.pointed([none]) == ["--pointed", 1]
    assert count_ways.needed([none]) == count_ways.needed([raw]) | {none}
    for every in (1, 4):
        with_them = call(raw, pointed_players_every=every)
        without = call(none, pointed_players_every=every)
        assert without.count("--players-every") == 1 and f"w/out/{none} " in without
        assert without.replace("--players-every 0 ", "").replace(none, raw) == with_them.replace("--players-every 4 ", "")  # fmt: skip
    first = "b-hare2s-prev-keepc"
    assert count_ways.pointed([f"{first}-noplayers", f"{first}-2nd", "b-hare6s-prev"]) == ["--pointed", 2, 6]  # fmt: skip
    assert count_ways.needed([f"{first}-noplayers"]) == {"b", "b-hare2-prev", "b-hare2s-prev", first, f"{first}-noplayers"}  # fmt: skip
    assert f"--finds w/finds/{first}.json --players-every 0 --every 8" in call(f"{first}-noplayers", pointed_players_every=4)  # fmt: skip
    assert f"--finds w/finds/{first}-2nd.json --players-every 4" in call(f"{first}-2nd", pointed_players_every=4)  # fmt: skip
    for way in ("b", "b-hare-near"):
        assert "--players-every" not in call(way, pointed_players_every=4)
    # players at every look, as in the script for Windows
    assert "--finds w/finds/b-hare3-prev.json --every 8" in call("b-hare3-prev")
    assert count_ways.needed(["b-hare3"]) == {"b", "b-hare3"}


def test_a_way_brings_the_path_it_is_compared_with():
    assert count_ways.needed(["b-hare-mix2"]) == {"b", "b-hare-mix0", "b-hare-mix2"}
    assert count_ways.needed(["b-hare-mix0p"]) == {"b", "b-hare-mix0", "b-hare-mix0p"}
    assert count_ways.needed(["b-hare-mix0v"]) == {"b", "b-hare-mix0", "b-hare-mix0v"}
    assert count_ways.needed(["b-follow-g"]) == {"b", "b-hare-w1a", "b-follow-g"}
    assert count_ways.needed(["b-hare-w5d"]) == {"b", "b-hare-w5a", "b-hare-w5d"}


def test_the_script_for_windows_runs_the_same_steps():
    """Both name the same programs and the same tests, so that one is not changed alone."""
    folder = Path(count_ways.__file__).parent
    script = (folder / "run_two_stage.ps1").read_text()
    program = Path(count_ways.__file__).read_text()
    for step in ("narrow_finds", "instrument_check", "two_stage_finds", "droughts", "clip_path", "path_score", "loss_causes", "game_table", "scoreboard"):  # fmt: skip
        assert f"training.experiments.hare.{step}" in script
        assert f'"{step}"' in program
    for option in ("--check", "--check-keeps-scores", "--ceiling", "--passes", "--verdict", "--called", "--strong", "--in-play", "--mixed"):  # fmt: skip
        assert option in script and option in program
    assert set(re.findall(r"tests/test_\w+\.py", script)) == {t for t in count_ways.TESTS if "count_ways" not in t}  # fmt: skip


def path(folder, places, pan):
    folder.mkdir()
    for name, doc in (
        ("hare-track-evidence.json", {"final": places}),
        ("clip-framer-track.json", {"ball_xy": list(places.values())}),
        ("clip-framer-camera-path.json", {"frames": [{"pan": p} for p in pan]}),
    ):
        (folder / name).write_text(json.dumps(doc))
    return folder


def test_two_choosings_of_one_path_are_told_apart(tmp_path):
    here = {"0": [100.0, 50.0, "chosen"], "8": [110.0, 50.0, "interp"]}
    one = path(tmp_path / "one", here, [1.0, 2.0])
    same = path(tmp_path / "same", here, [1.0, 2.0])
    count_ways.main(["same", "--one", str(one), "--two", str(same)])
    moved = path(tmp_path / "moved", here | {"8": [113.0, 54.0, "interp"]}, [1.0, 2.5])
    got = count_ways.differences(one, moved)
    assert got["not the same"] == 1 and got["farthest, px"] == 5
    assert got["largest difference of the camera"] == 0.5
    with pytest.raises(SystemExit, match="NOT the same"):
        count_ways.main(["same", "--one", str(one), "--two", str(moved)])


def test_a_folder_goes_on_with_what_it_was_begun_with_only(tmp_path):
    work = tmp_path / "ways"
    count_ways.keep_setting(work, {"commit": "a", "other s": ["1"]})
    count_ways.keep_setting(work, {"commit": "a", "other s": ["1"]})
    with pytest.raises(SystemExit, match="another other s, players_every"):
        count_ways.keep_setting(work, {"commit": "a", "other s": ["2"], "players_every": 4})  # fmt: skip
    old = tmp_path / "old"
    (old / "finds").mkdir(parents=True)
    with pytest.raises(SystemExit, match="does not say"):
        count_ways.keep_setting(old, {"commit": "a"})


def test_the_keeping_forms_are_told_from_the_ways_without_them():
    assert count_ways.pointed(["b-hare3-prev-keep", "b-hare2s-prev-keepc-twice"]) == ["--pointed", 2, 3]  # fmt: skip
    assert count_ways.needed(["b-hare3-prev-keepc"]) == {"b", "b-hare3-prev", "b-hare3-prev-keepc"}  # fmt: skip
    assert count_ways.needed(["b-hare2s-prev-keep-twice"]) == {
        "b", "b-hare2-prev", "b-hare2s-prev", "b-hare2s-prev-keep", "b-hare2s-prev-keep-twice",
    }  # fmt: skip
    for way in ("b-hare3-prev-keep", "b-hare2s-prev-keepc"):
        assert f"--finds w/finds/{way}.json --players-every 4 --every 8" in call(way, pointed_players_every=4)  # fmt: skip


def test_a_filled_way_is_made_from_two_paths():
    from training.experiments.hare import two_stage_finds as t

    base, way = "b-hare2s-prev", "b-hare2s-prev-fill"
    assert count_ways.pointed([way]) == ["--pointed", 2]
    assert count_ways.needed([way]) == {"b", "b-hare-mix0", "b-hare2-prev", base, way}
    plain, with_it = (call(w, pointed_players_every=4) for w in (base, way))
    more = f"--fill w/out/{base} w/out/b-hare-mix0 --out w/out/{way} "
    assert with_it == plain.replace(f"--out w/out/{base} ", more)
    # a pointer with fewer looks of the Hare is filled from the Hare alone at those looks, so that it costs no more of them
    rare = "b-hare2s-prev-keepc-4th"
    assert count_ways.needed([f"{rare}-fill"]) == {
        "b", "b-hare-mix0", "b-hare-mix0-4th", "b-hare2-prev", base, "b-hare2s-prev-keepc", rare, f"{rare}-fill",
    }  # fmt: skip
    assert f"--fill w/out/{rare} w/out/b-hare-mix0-4th --out" in call(f"{rare}-fill", pointed_players_every=4)  # fmt: skip
    for w in (rare, "b-hare-mix0-4th", "b-hare1s-prev-keepc-2nd-lost"):
        assert f"--finds w/finds/{w}.json --players-every 4 --every 8" in call(w, pointed_players_every=4)  # fmt: skip
    assert count_ways.pointed([f"{rare}-fill", "b-hare1s-prev-keepc-2nd-lost"]) == ["--pointed", 1, 2]  # fmt: skip
    # the same path with the camera planned anew: from one finished path, at the hours of that way
    one = "b-hare1s-prev-keepc"
    for how in ("line", "mid"):
        w = f"{one}-{how}"
        assert count_ways.pointed([w]) == ["--pointed", 1]
        assert count_ways.needed([w]) == {"b", "b-hare1-prev", "b-hare1s-prev", one, w}
        more = f"--aim {how} --of w/out/{one} --out w/out/{w} "
        assert call(w, pointed_players_every=4) == call(one, pointed_players_every=4).replace(f"--out w/out/{one} ", more)  # fmt: skip
        assert t.finds_of(w) == one
    # a wary chooser gets the Hare's finds in the order that points, and with a wary kept place other finds of Detector B
    for end in ("-wary", "-wary-kept", "-wary-field-kept"):
        w = one + end
        assert count_ways.pointed([w]) == ["--pointed", 1]
        assert count_ways.needed([w]) == {"b", "b-hare1-prev", "b-hare1s-prev", one, w}
        told = call(w, pointed_players_every=4, other=["s-2nd=x,y", "s=p,q"])
        assert "--wary p q --every 8 " in told and f"--out w/out/{w} " in told
        assert f"--finds w/finds/{one if end == '-wary' else w}.json " in told
        assert ("--wary-field --wary p" in told) == (end == "-wary-field-kept")
        with pytest.raises(SystemExit, match="needs --other"):
            call(w, pointed_players_every=4, other=[])
    assert t.finds_of(f"{one}-wary") == one
    # a way that keeps no place has only the choosing: the finds are its own
    for own in ("b-hare2s-prev", "b-hare3s-prev"):
        w = f"{own}-wary-field"
        told = call(w, pointed_players_every=4, other=["s=p,q"])
        assert told == call(own, pointed_players_every=4, other=["s=p,q"]).replace(f"--out w/out/{own} ", f"--out w/out/{w} ").replace("--every 8 ", "--wary-field --wary p q --every 8 ")  # fmt: skip
        assert t.finds_of(w) == own and count_ways.pointed([w]) == ["--pointed", int(w[6])]  # fmt: skip
        assert count_ways.needed([w]) >= {"b", own, w}
    # and the same with its gaps filled from the Hare alone: both ways are made first, the finds are the pointer's
    own = "b-hare1s-prev-wary-field"
    told = call(f"{own}-fill", pointed_players_every=4, other=["s=p,q"])
    assert told == call(own, pointed_players_every=4, other=["s=p,q"]).replace(f"--out w/out/{own} ", f"--fill w/out/{own} w/out/b-hare-mix0 --out w/out/{own}-fill ")  # fmt: skip
    assert t.finds_of(f"{own}-fill") == t.finds_of(own) == "b-hare1s-prev" and count_ways.pointed([f"{own}-fill"]) == ["--pointed", 1]  # fmt: skip
    assert count_ways.needed([f"{own}-fill"]) == {"b", "b-hare-mix0", "b-hare1-prev", "b-hare1s-prev", own, f"{own}-fill"}  # fmt: skip
    # the last of them without players and with the line, and with the Hare's finds of the looks it made
    kept = f"{one}-wary-field-kept"
    w = f"{kept}-noplayers-line"
    told = call(w, pointed_players_every=4, other=["s=p,q"])
    assert f"--finds w/finds/{kept}.json " in told and "--wary-field --wary p q --players-every 0 " in told  # fmt: skip
    assert f"--aim line --of w/out/{kept}-noplayers --out w/out/{w} " in told and told.count("--players-every") == 1  # fmt: skip
    assert t.finds_of(w) == t.finds_of(f"{kept}-noplayers") == kept
    assert count_ways.needed([w]) >= {one, kept, f"{kept}-noplayers", w}
    w = f"{kept}-2nd-lost"
    told = call(w, pointed_players_every=4, other=["s=p,q"])
    assert f"--finds w/finds/{w}.json " in told and f"--wary-field --wary w/finds/hare-{w}.json --every 8 " in told  # fmt: skip
    assert "--players-every 4 " in told and count_ways.needed([w]) >= {one, kept, w}
    for w in (f"{kept}-noplayers-line", f"{kept}-2nd-lost", f"{one}-2nd-lost", "b-hare2s-prev-2nd-twice"):  # fmt: skip
        assert count_ways.pointed([w]) == ["--pointed", 2 if "2s" in w else 1]
    none = f"{one}-noplayers"
    w = f"{none}-line"
    assert count_ways.pointed([w]) == ["--pointed", 1] and t.finds_of(w) == one
    assert count_ways.needed([w]) == {"b", "b-hare1-prev", "b-hare1s-prev", one, none, w}  # fmt: skip
    more = f"--aim line --of w/out/{none} --out w/out/{w} "
    assert call(w, pointed_players_every=4) == call(none, pointed_players_every=4).replace(f"--out w/out/{none} ", more)  # fmt: skip
    assert "--players-every 0 " in call(w, pointed_players_every=4)
    # its hours are the pointer's and one more choosing
    assert t.finds_of(way) == base
    rows = [{"way": base, "looks": "100", "tiles_mean": "2.08", "crops": "300"}]
    done = {w: {"players_every": 4, "choosings": n} for n, w in enumerate((base, way), 1)}  # fmt: skip
    one, two = t.with_passes(rows, done, 45, 300)
    longer = two["hours_unrounded"] - one["hours_unrounded"]
    assert longer == pytest.approx(13_500 * t.PATH_S / 3600, abs=2e-4)
    assert one["hours_every_8"] == round(one["hours_unrounded"], 1)


def test_the_paths_of_another_commit_are_taken_over_only_with_the_same_files(tmp_path):
    old, now = tmp_path / "old", {"commit": "new", "hare": ["1"]}
    count_ways.keep_setting(old, now | {"commit": "old"})
    for part in ("hare/h.json", "finds/tiles.csv", "at-marks/at_marks.csv", "out/b/marks.json", "out/w/marks.json"):  # fmt: skip
        (old / part).parent.mkdir(parents=True, exist_ok=True)
        (old / part).write_text(part)
    (old / "causes-b.json").write_text("c")
    work = tmp_path / "new"
    with pytest.raises(SystemExit, match="is missing"):
        count_ways.take_over(old, work, now, {"b", "w"})
    with pytest.raises(SystemExit, match="another hare"):
        count_ways.take_over(old, work, now | {"hare": ["2"]}, {"b"})
    assert not work.exists()
    got = count_ways.take_over(old, work, now, {"b"})
    assert got == now | {"paths_of": "old"}
    assert json.loads((work / "setting.json").read_text()) == got
    assert (work / "out" / "b" / "marks.json").read_text() == "out/b/marks.json"
    assert not (work / "out" / "w").exists() and (work / "causes-b.json").exists()
    # begun already: nothing is taken twice, and the setting still has to agree
    count_ways.keep_setting(work, count_ways.take_over(old, work, now, {"b"}))
    with pytest.raises(SystemExit, match="paths_of"):
        count_ways.keep_setting(work, now)


def test_one_failed_step_fails_the_count(tmp_path):
    good, bad = ["calendar", "2026"], ["calendar", "no"]
    count_ways.run_together([good, good, good], tmp_path / "good", 2)
    with pytest.raises(SystemExit, match="1 of 2"):
        count_ways.run_together([good, bad], tmp_path / "bad", 2)


def test_the_count_starts_and_asks_for_its_files_on_a_clean_checkout_only(tmp_path, monkeypatch):  # fmt: skip
    """The real parser and the real record of the run, up to the first file that is missing."""
    code = {"commit": "abc", "dirty": False}
    monkeypatch.setattr(count_ways.run_version.provenance, "build", lambda **_: {"code": code})  # fmt: skip
    monkeypatch.setitem(
        count_ways.run_version._now, "beating", True
    )  # no printing thread
    monkeypatch.setattr(count_ways.run_version, "ROOT", tmp_path)
    (tmp_path / ".git").mkdir()
    args = ["count", "--only", "b-hare-mix0"]
    for name in ("--work", "--seg", "--field", "--strong", "--b", "--hare"):
        args += [name, str(tmp_path / name[2:])]
    with pytest.raises(SystemExit, match="is missing"):
        count_ways.main(args)
    code["dirty"] = True
    with pytest.raises(RuntimeError, match="outstanding changes"):
        count_ways.main(args)
