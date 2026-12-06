"""Excluded training targets (DECISIONS 2026-12-05 (g), EXP-PROV-1).

Builders drop the committed list's rows explicitly, log and record them, and hard-fail when the
list is unusable, a listed row is missing (data drift) or an entry matches more than one row.
"""

import hashlib
import json

import pytest

from training.data_prep import reference_label_dataset as dd

SEG = "RecTEST_0001"
GAME = "heat__2026.01.01_vs_Test_home"
SET = GAME + "__diverge"


def _write_list(path, entries, match_px=1.0):
    path.write_text(
        json.dumps({"_meta": {"match_px": match_px}, "targets": entries}),
        encoding="utf-8",
    )
    return path


def _ball_entry(f=10, x=100.0, y=200.0):
    return {"game_id": GAME, "set": SET, "seg": SEG, "f": f, "a": "ball", "src": "human",
            "x": x, "y": y}  # fmt: skip


def _row(f=10, x=100.0, y=200.0, a="ball", set_=SET):
    r = {"seg": SEG, "f": f, "a": a, "src": "human", "set": set_}
    if a == "ball":
        r["p"] = [x, y]
    return r


def _labels(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def _load(tmp_path, rows, entries):
    ex = dd.TargetExclusions(_write_list(tmp_path / "excl.json", entries))
    out = dd.load_human_labels(
        _labels(tmp_path / "ball_labels.jsonl", rows),
        {SEG: 1000},
        exclusions=ex,
        game_id=GAME,
    )
    return out, ex


# --- the committed list ------------------------------------------------------------------------


def test_committed_list_holds_the_42_rows_of_the_four_missing_sets():
    ex = dd.TargetExclusions()
    doc = json.loads(dd.EXCLUDED_TARGETS_PATH.read_text(encoding="utf-8"))
    rows = doc["targets"]
    assert len(rows) == 42
    assert sum(r["a"] == "ball" for r in rows) == 40
    assert sum(r["a"] == "not_visible" for r in rows) == 2
    assert {r["set"] for r in rows} == {
        "flash__2026.05.09_vs_Cleveland_Force_SC_White_home__diverge",
        "heat__2026.05.07_vs_Pittsford_Mustangs_away_18.28__disagree",
        "heat__2026.05.30_vs_Fairport_away__diverge",
        "heat__2026.06.04_vs_Irondequoit_away__disagree",
    }
    keys = {(r["game_id"], r["set"], r["seg"], r["f"], r["a"]) for r in rows}
    assert len(keys) == 42
    assert all(r["src"] == "human" for r in rows)
    assert (
        ex.sha256 == hashlib.sha256(dd.EXCLUDED_TARGETS_PATH.read_bytes()).hexdigest()
    )


# --- explicit exclusion ------------------------------------------------------------------------


def test_listed_rows_are_dropped_logged_and_counted(tmp_path, capsys):
    rows = [
        _row(f=10),
        _row(f=11, a="not_visible"),
        _row(f=12, x=300.0),  # a different frame: kept
        _row(f=10, x=100.0, set_=GAME + "__near"),  # same point, a surviving set: kept
    ]
    entries = [_ball_entry(f=10), {**_ball_entry(f=11), "a": "not_visible"}]
    for e in entries[1:]:
        e.pop("x"), e.pop("y")
    (balls, novis), ex = _load(tmp_path, rows, entries)
    assert balls == {1010: (100.0, 200.0), 1012: (300.0, 200.0)}  # 1010 from __near
    assert novis == set()
    log = capsys.readouterr().out
    assert log.count("EXCLUDED TARGET") == 2
    s = ex.summary()
    assert s["per_game"] == {GAME: 2} and s["total"] == 2
    assert len(s["sha256"]) == 64


def test_a_ball_entry_needs_the_same_point(tmp_path):
    rows = [_row(f=10, x=100.0), _row(f=10, x=150.0, set_=SET)]
    # the 150 px row is a different label on that frame: not the listed one
    (balls, _), ex = _load(tmp_path, rows, [_ball_entry(f=10, x=100.0)])
    assert balls == {1010: (150.0, 200.0)}
    assert ex.summary()["total"] == 1


def test_other_games_are_untouched(tmp_path):
    ex = dd.TargetExclusions(_write_list(tmp_path / "excl.json", [_ball_entry()]))
    balls, _ = dd.load_human_labels(
        _labels(tmp_path / "bl.jsonl", [_row(f=10)]),
        {SEG: 1000},
        exclusions=ex,
        game_id="flash__2026.01.02_vs_Other_home",
    )
    assert balls == {1010: (100.0, 200.0)}
    assert ex.summary()["total"] == 0


# --- hard failures -----------------------------------------------------------------------------


def test_missing_list_hard_fails(tmp_path):
    with pytest.raises(dd.ExcludedTargetError) as e:
        dd.TargetExclusions(tmp_path / "nope.json")
    assert e.value.code != 0


@pytest.mark.parametrize(
    "text",
    [
        "{not json",
        json.dumps({"targets": []}),  # no _meta
        json.dumps({"_meta": {"match_px": 1.0}}),  # no targets
        json.dumps({"_meta": {"match_px": 1.0}, "targets": [{"game_id": GAME}]}),
        json.dumps(
            {"_meta": {"match_px": 1.0}, "targets": [{**_ball_entry(), "x": None}]}
        ),
    ],
)
def test_unparseable_list_hard_fails(tmp_path, text):
    p = tmp_path / "excl.json"
    p.write_text(text, encoding="utf-8")
    with pytest.raises(dd.ExcludedTargetError):
        dd.TargetExclusions(p)


def test_listed_row_not_found_hard_fails(tmp_path):
    # the data drifted: the listed point moved
    with pytest.raises(dd.ExcludedTargetError, match="not found"):
        _load(tmp_path, [_row(f=10, x=105.0)], [_ball_entry(f=10, x=100.0)])


def test_entry_matching_two_rows_hard_fails(tmp_path):
    with pytest.raises(dd.ExcludedTargetError, match="ambiguous"):
        _load(tmp_path, [_row(f=10), _row(f=10)], [_ball_entry(f=10)])


def test_listed_game_without_labels_file_hard_fails(tmp_path):
    ex = dd.TargetExclusions(_write_list(tmp_path / "excl.json", [_ball_entry()]))
    with pytest.raises(dd.ExcludedTargetError):
        ex.require_no_entries(GAME)
    ex.require_no_entries("flash__2026.01.02_vs_Other_home")  # nothing listed: fine


# --- end to end through the builders -----------------------------------------------------------


def _cfg(tmp_path, rows):
    dets = tmp_path / "dets.jsonl"
    dets.write_text("")
    return {
        "game_id": GAME,
        "video": str(tmp_path / "v.mp4"),
        "segments": [{"seg": SEG, "global_offset": 0}],
        "polygon": [[0, 0], [10, 0], [10, 10], [0, 10]],
        "detections": str(dets),
        "human_labels": str(_labels(tmp_path / "ball_labels.jsonl", rows)),
        "human_src": "human",
    }


def test_builder_output_lacks_the_target_and_the_manifest_records_it(tmp_path):
    ex = dd.TargetExclusions(_write_list(tmp_path / "excl.json", [_ball_entry(f=10)]))
    rows = [_row(f=10), _row(f=20, x=400.0)]
    games = dd.build_reference_label_games(
        [_cfg(tmp_path, rows)], report=False, direct=True, exclusions=ex
    )
    assert games[0]["labels"] == {20: (400.0, 200.0)}  # f10 is gone
    s = ex.summary()
    assert s["per_game"] == {GAME: 1}
    assert (
        s["sha256"] == hashlib.sha256((tmp_path / "excl.json").read_bytes()).hexdigest()
    )


def test_builder_hard_fails_on_drift(tmp_path):
    ex = dd.TargetExclusions(_write_list(tmp_path / "excl.json", [_ball_entry(f=10)]))
    with pytest.raises(dd.ExcludedTargetError):
        dd.build_reference_label_games(
            [_cfg(tmp_path, [_row(f=11)])], report=False, direct=True, exclusions=ex
        )


def test_builder_applies_the_committed_list_by_default(tmp_path):
    rows = json.loads(dd.EXCLUDED_TARGETS_PATH.read_text(encoding="utf-8"))["targets"]
    r = next(t for t in rows if t["a"] == "ball")
    row = {"seg": r["seg"], "f": r["f"], "a": "ball", "src": "human", "set": r["set"],
           "p": [r["x"], r["y"]]}  # fmt: skip
    cfg = _cfg(tmp_path, [row])
    cfg["game_id"] = r["game_id"]
    cfg["segments"] = [{"seg": r["seg"], "global_offset": 0}]
    # the game's other listed rows are absent from this fixture: drift, so a hard fail
    n_listed = sum(t["game_id"] == r["game_id"] for t in rows)
    if n_listed > 1:
        with pytest.raises(dd.ExcludedTargetError, match="not found"):
            dd.build_reference_label_games([cfg], report=False, direct=True)
    else:
        assert dd.build_reference_label_games([cfg], report=False, direct=True) == []


def test_selector_builder_records_the_exclusion(tmp_path, monkeypatch):
    from training.cli import build_selector_labels as bsl

    ex_path = _write_list(tmp_path / "excl.json", [_ball_entry(f=10)])
    monkeypatch.setattr(dd, "EXCLUDED_TARGETS_PATH", ex_path)
    gd = tmp_path / "game"
    gd.mkdir()
    poly = [[0, 0], [100, 0], [100, 50], [0, 50]]
    (gd / "game.json").write_text(
        json.dumps(
            {
                "game_id": GAME,
                "segments": [{"seg": SEG, "global_offset": 0}],
                "field_polygon": poly,
            }
        )
    )
    _labels(gd / "ball_labels.jsonl", [_row(f=10), _row(f=20, x=40.0, y=20.0)])
    seen = {}

    def fake_snap(ef, cands, ref, hb, hn, geom, play, **kw):
        seen["hb"] = dict(hb)
        return {}, dict.fromkeys(("ball", "none", "gold", "skip_unstable", "skip_missed", "skip_nocover", "skip_outofplay"), 0)  # fmt: skip

    class _Geom:
        valid = True

    monkeypatch.setattr(bsl, "snap_reference_model_to_candidates", fake_snap)
    monkeypatch.setattr(
        "training.world_model.geometry.build_field_geometry", lambda p: _Geom()
    )
    dump = tmp_path / "d.pkl"
    import pickle

    dump.write_bytes(pickle.dumps({"ef": [], "cands": {}, "polygon": poly}))
    out = tmp_path / "sel.json"
    monkeypatch.setattr(
        "sys.argv",
        ["x", "--dump", str(dump), "--game-dir", str(gd), "--out", str(out),
         "--human-only"],
    )  # fmt: skip
    bsl.main()
    assert seen["hb"] == {20: (40.0, 20.0)}
    params = json.loads(out.read_text())["params"]
    assert params["excluded_targets"]["per_game"] == {GAME: 1}
    assert params["excluded_targets"]["list"] == "excl.json"
