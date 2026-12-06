"""Excluded training targets (DECISIONS 2026-12-05 (g), EXP-PROV-1).

Builders drop the committed list's rows explicitly, log and record them, and hard-fail when the
list is unusable, a listed row is missing (data drift) or an entry matches more than one row.
"""

import hashlib
import json
from pathlib import Path

import pytest

from training.data_prep import reference_label_dataset as dd

SEG = "RecTEST_0001"
GAME = "heat__2026.01.01_vs_Test_home"
SET = GAME + "__diverge"
# one game's two human-set halves, covering every frame the tests use
HALVES = [
    {"phase": "first_half", "start": [SEG, 0], "end": [SEG, 499], "source": "human"},
    {
        "phase": "second_half",
        "start": [SEG, 500],
        "end": [SEG, 99999],
        "source": "human",
    },
]


def _write_list(path, entries, match_px=1.0):
    path.write_text(
        json.dumps({"_meta": {"match_px": match_px}, "targets": entries}),
        encoding="utf-8",
    )
    return path


def _ball_entry(f=10, x=100.0, y=200.0):
    return {"game_id": GAME, "set": SET, "seg": SEG, "f": f, "a": "ball", "src": "human",
            "x": x, "y": y, "ts": f"2026-07-0{1 + f % 9}T10:00:{f % 60:02d}+00:00"}  # fmt: skip


def _row(f=10, x=100.0, y=200.0, a="ball", set_=SET):
    r = {"seg": SEG, "f": f, "a": a, "src": "human", "set": set_}
    if a == "ball":
        r["p"] = [x, y]
    return r


def _dump_rec():
    """What eval_detector --dump-cands writes: truth plus a record of the current list."""
    ex = dd.TargetExclusions()
    ex.applied = True
    return {"balls": {}, "excluded_targets": ex.summary()}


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
        # the same click saved under another set name: the same target, dropped too
        _row(f=10, x=100.0, set_=GAME + "__near"),
    ]
    entries = [_ball_entry(f=10), {**_ball_entry(f=11), "a": "not_visible"}]
    for e in entries[1:]:
        e.pop("x"), e.pop("y")
    (balls, novis), ex = _load(tmp_path, rows, entries)
    assert balls == {1012: (300.0, 200.0)}
    assert novis == set()
    log = capsys.readouterr().out
    assert log.count("EXCLUDED TARGET") == 3
    assert log.count("EXCLUDED TARGET DUPLICATE") == 1
    s = ex.summary()
    assert s["per_game"] == {GAME: 2} and s["total"] == 2
    assert len(s["sha256"]) == 64


def test_a_ball_entry_needs_the_same_point(tmp_path):
    rows = [_row(f=10, x=100.0), _row(f=10, x=150.0, set_=SET)]
    # the 150 px row is a different label on that frame: not the listed one (total 1). It is
    # still no label: nothing on a listed frame is (round 5)
    (balls, _), ex = _load(tmp_path, rows, [_ball_entry(f=10, x=100.0)])
    assert balls == {}
    assert ex.summary()["total"] == 1
    assert ex.summary()["listed_frame_labels_dropped_per_game"] == {GAME: 1}


def test_other_games_are_untouched(tmp_path):
    ex = dd.TargetExclusions(_write_list(tmp_path / "excl.json", [_ball_entry()]))
    other = {**_row(f=10), "seg": "RecOTHER_0002"}
    balls, _ = dd.load_human_labels(
        _labels(tmp_path / "bl.jsonl", [other]),
        {"RecOTHER_0002": 1000},
        exclusions=ex,
        game_id="flash__2026.01.02_vs_Other_home",
    )
    assert balls == {1010: (100.0, 200.0)}
    assert ex.summary()["total"] == 0


def test_applied_by_default_to_every_caller(tmp_path, monkeypatch):
    # evaluation truth included: a caller that passes no exclusions still gets them
    monkeypatch.setattr(
        dd,
        "EXCLUDED_TARGETS_PATH",
        _write_list(tmp_path / "excl.json", [_ball_entry(f=10)]),
    )
    balls, _ = dd.load_human_labels(
        _labels(tmp_path / "bl.jsonl", [_row(f=10), _row(f=11, x=5.0)]), {SEG: 0}
    )
    assert balls == {11: (5.0, 200.0)}
    assert dd.default_exclusions().summary()["per_game"] == {GAME: 1}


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


def test_one_click_saved_twice_is_one_target_both_dropped(tmp_path):
    # real data (Cleveland 05.09): the same click, same point, saved under __diverge and __near.
    # Matching on the set name let the __near copy through as a training target.
    twin = _row(f=10, x=100.4, set_=GAME + "__near")
    (balls, _), ex = _load(
        tmp_path, [_row(f=10), twin, _row(f=11, x=9.0)], [_ball_entry(f=10)]
    )
    assert balls == {1011: (9.0, 200.0)}  # neither copy survives
    s = ex.summary()
    assert s["per_game"] == {GAME: 1}
    assert s["rows_dropped_per_game"] == {GAME: 2}
    assert s["duplicate_rows_per_game"] == {GAME: 1}


def test_copies_that_differ_hard_fail(tmp_path):
    # both within match_px (1.0) of the entry, but 1.6 px from each other
    rows = [_row(f=10, x=99.2), _row(f=10, x=100.8)]
    with pytest.raises(dd.ExcludedTargetError, match="differ"):
        _load(tmp_path, rows, [_ball_entry(f=10)])


def test_a_row_matching_two_entries_hard_fails(tmp_path):
    # the same click listed twice (two set names): each row now matches both entries
    e2 = {**_ball_entry(f=10), "set": GAME + "__near"}
    rows = [_row(f=10), _row(f=10, set_=GAME + "__near")]
    with pytest.raises(dd.ExcludedTargetError, match="matches 2 exclusion entries"):
        _load(tmp_path, rows, [_ball_entry(f=10), e2])


def test_listed_segment_under_another_game_id_hard_fails(tmp_path):
    ex = dd.TargetExclusions(_write_list(tmp_path / "excl.json", [_ball_entry()]))
    with pytest.raises(dd.ExcludedTargetError, match="identity"):
        dd.load_human_labels(
            _labels(tmp_path / "bl.jsonl", [_row(f=10)]),
            {SEG: 0},
            exclusions=ex,
            game_id="flash__2026.01.02_vs_Other_home",
        )


def test_listed_segment_missing_from_the_game_hard_fails(tmp_path):
    ex = dd.TargetExclusions(_write_list(tmp_path / "excl.json", [_ball_entry()]))
    with pytest.raises(dd.ExcludedTargetError, match="does not\\s+have"):
        dd.load_human_labels(
            _labels(tmp_path / "bl.jsonl", []),
            {"RecOTHER_0002": 0},
            exclusions=ex,
            game_id=GAME,
        )


def test_listed_game_without_labels_file_hard_fails(tmp_path):
    ex = dd.TargetExclusions(_write_list(tmp_path / "excl.json", [_ball_entry()]))
    with pytest.raises(dd.ExcludedTargetError):
        ex.require_no_entries(GAME)
    ex.require_no_entries("flash__2026.01.02_vs_Other_home")  # nothing listed: fine


# --- end to end through the builders -----------------------------------------------------------


def _cfg(tmp_path, rows):
    dets = tmp_path / "dets.jsonl"
    dets.write_text(json.dumps(dd.linked_meta(GAME, True)) + "\n")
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
    Path(cfg["detections"]).write_text(
        json.dumps(dd.linked_meta(r["game_id"], True)) + "\n"
    )
    cfg["segments"] = [{"seg": r["seg"], "global_offset": 0}]
    # the game's other listed rows are absent from this fixture: drift, so a hard fail
    n_listed = sum(t["game_id"] == r["game_id"] for t in rows)
    if n_listed > 1:
        with pytest.raises(dd.ExcludedTargetError, match="drift"):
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
                "game_state": HALVES,  # both halves human-set: the builder requires them
                "field_polygon": poly,
            }
        )
    )
    _labels(gd / "ball_labels.jsonl", [_row(f=10), _row(f=20, x=40.0, y=20.0)])
    seen = {}

    def fake_snap(ef, cands, ref, hb, hn, geom, play, **kw):
        seen["hb"] = dict(hb)
        return {0: (0, 20.0)}, dict.fromkeys(("ball", "none", "gold", "skip_unstable", "skip_missed", "skip_nocover", "skip_outofplay"), 0)  # fmt: skip

    class _Geom:
        valid = True

    monkeypatch.setattr(bsl, "snap_reference_model_to_candidates", fake_snap)
    monkeypatch.setattr(
        "training.world_model.geometry.build_field_geometry", lambda p: _Geom()
    )
    dump = tmp_path / "d.pkl"
    import pickle

    # an old dump: its GT still holds the listed point (the identity check sets it aside), and
    # the person's other label is on its grid (human-only needs exact coverage)
    dump.write_bytes(
        pickle.dumps(
            {
                **_dump_rec(),
                "game_id": GAME,
                "balls": {10: (100.0, 200.0), 20: (40.0, 20.0)},
                "ef": [20],
                "cands": {20: [(1.0, 1.0, 0.9, None)]},
                "polygon": poly,
            }
        )
    )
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


# --- consumers refuse outputs not built against the current list -------------------------------


def test_consumer_refuses_missing_or_stale_record(tmp_path, monkeypatch):
    monkeypatch.setattr(
        dd,
        "EXCLUDED_TARGETS_PATH",
        _write_list(tmp_path / "excl.json", [_ball_entry()]),
    )
    ex = dd.default_exclusions()
    ex.require_no_entries(
        "flash__2026.01.02_vs_Other_home"
    )  # some data went through it
    now = ex.summary()
    dd.require_exclusion_record(now, "store")  # current: fine
    with pytest.raises(dd.ExcludedTargetError, match="no exclusion record"):
        dd.require_exclusion_record(None, "store")
    with pytest.raises(dd.ExcludedTargetError, match="Rebuild"):
        dd.require_exclusion_record({**now, "sha256": "0" * 64}, "store")


def test_selector_trainer_refuses_labels_without_a_record(tmp_path, monkeypatch):
    from training.cli import kill_test_selector as kts

    lab = tmp_path / "sel.json"
    lab.write_text(json.dumps({"game_dir": "x", "labels": {}, "params": {}}))
    monkeypatch.setattr(kts, "check_not_held_out", lambda *a: None)
    monkeypatch.setattr(
        "sys.argv", ["x", "--train", f"{tmp_path / 'd.pkl'};{lab}", "--eval", "e.pkl"]
    )
    with pytest.raises(dd.ExcludedTargetError, match="no exclusion record"):
        kts.main()


def test_legacy_set_trainer_refuses_a_listed_set(tmp_path, monkeypatch):
    from training import train_v4_heatmap as tv

    monkeypatch.setattr(
        dd,
        "EXCLUDED_TARGETS_PATH",
        _write_list(tmp_path / "excl.json", [_ball_entry()]),
    )
    d = tmp_path / "far" / SET
    d.mkdir(parents=True)
    (d / "manifest.json").write_text(json.dumps({"clip": "c.mp4"}))
    with pytest.raises(dd.ExcludedTargetError, match="exclusion list"):
        tv.assemble_games(str(tmp_path / "far"))


def test_clean_label_gt_applies_the_list(tmp_path, monkeypatch):
    from training.cli import clean_label_proposals as clp

    monkeypatch.setattr(
        dd,
        "EXCLUDED_TARGETS_PATH",
        _write_list(tmp_path / "excl.json", [_ball_entry(f=10)]),
    )
    gd = tmp_path / "g"
    gd.mkdir()
    _labels(gd / "ball_labels.jsonl", [_row(f=10), _row(f=12, x=7.0)])
    monkeypatch.setattr(clp, "load_game", lambda p: {"game_id": GAME})
    balls, _ = clp.human_gt(gd, {SEG: 0})
    assert balls == {12: (7.0, 200.0)}


# --- code-review findings: every route a listed point could take -------------------------------


def test_a_linked_label_on_a_listed_frame_is_dropped(tmp_path):
    # direct (linked) labels: with the human row gone, the linked pick on that frame must not
    # become the target; nor may one on a frame a listed not_visible used to suppress
    nv = {**_ball_entry(f=11), "a": "not_visible"}
    nv.pop("x"), nv.pop("y")
    ex = dd.TargetExclusions(
        _write_list(tmp_path / "excl.json", [_ball_entry(f=10), nv])
    )
    cfg = _cfg(tmp_path, [_row(f=10), _row(f=11, a="not_visible")])
    (tmp_path / "dets.jsonl").write_text(
        json.dumps(dd.linked_meta(GAME, True))
        + "\n"
        + "".join(
            json.dumps(
                {
                    "seg": SEG,
                    "f": f,
                    "x": 50.0 + f,
                    "y": 60.0,
                    "conf": 1.0,
                    "src": "human",
                    "verdict": {"set": SET, "ts": f"2026-08-01T09:00:{f:02d}+00:00"},
                }
            )  # fmt: skip
            + "\n"
            for f in (10, 11, 12)
        )
    )
    games = dd.build_reference_label_games(
        [cfg], report=False, direct=True, exclusions=ex
    )
    assert set(games[0]["labels"]) == {12}
    assert ex.summary()["final_labels_dropped_per_game"] == {GAME: 2}


def test_far_label_set_copies_are_dropped_and_listed_sets_refused(tmp_path):
    ex = dd.TargetExclusions(_write_list(tmp_path / "excl.json", [_ball_entry()]))
    clicks = [
        {"frame_idx": 7, "action": "ball", "x": 100.3, "y": 200.0, **_human(7)},
        {"frame_idx": 8, "action": "ball", "x": 400.0, "y": 200.0, **_human(8)},
        {"frame_idx": 9, "action": "not_visible", "x": None, "y": None, **_human(9)},
    ]
    kept = ex.filter_set_clicks(GAME + "__near", GAME, clicks)
    assert [c["frame_idx"] for c in kept] == [8, 9]
    assert ex.summary()["set_clicks_dropped_per_game"] == {GAME: 1}
    other = "heat__2026.05.27_vs_Chili_Vortex_away"
    assert ex.filter_set_clicks("heat_0527_b", other, clicks) == clicks  # unlisted game
    with pytest.raises(dd.ExcludedTargetError, match="on the exclusion list"):
        ex.filter_set_clicks(SET, GAME, clicks)


def _far_set(root, name, game_id=GAME, clicks=None, game_json=True):
    """A far-label set whose clip sits in a game directory holding game.json."""
    gdir = root / "games" / (game_id or "nogame")
    gdir.mkdir(parents=True, exist_ok=True)
    if game_json:
        (gdir / "game.json").write_text(json.dumps({"game_id": game_id}))
    d = root / "far" / name
    d.mkdir(parents=True)
    m = {"clip": str(gdir / "combined.mp4"), "set": name}
    (d / "manifest.json").write_text(json.dumps(m))
    (d / "labels.json").write_text(json.dumps(clicks or []))
    return d, m


def _human(i):
    """What a far-label set records for a person's click: its source and verdict time."""
    return {"source": "human", "submitted_at": f"2026-07-20T00:00:{i % 60:02d}+00:00"}


_CLICKS = [
    {"frame_idx": 7, "action": "ball", "x": 100.0, "y": 200.0, **_human(7)},
    {"frame_idx": 8, "action": "ball", "x": 400.0, "y": 200.0, **_human(8)},
]


def test_legacy_set_trainer_drops_copies_in_surviving_sets(tmp_path, monkeypatch):
    from training import train_v4_heatmap as tv

    ex = dd.TargetExclusions(_write_list(tmp_path / "excl.json", [_ball_entry()]))
    _far_set(tmp_path, GAME + "__near", clicks=_CLICKS)
    monkeypatch.setattr(tv, "_set_polygon", lambda n: [])
    games = tv.assemble_games(str(tmp_path / "far"), excl=ex)
    assert games[0]["labels"] == {8: (400.0, 200.0)}


def test_a_listed_games_set_without_the_name_prefix_is_still_filtered(
    tmp_path, monkeypatch
):
    # review-gate blocker: real sets like heat_0604_near_close (Irondequoit 06.04) carry no
    # game prefix; the game comes from the game.json beside the manifest's clip
    from training import train_v4_heatmap as tv

    ex = dd.TargetExclusions(_write_list(tmp_path / "excl.json", [_ball_entry()]))
    _far_set(tmp_path, "heat_0101_near_close", clicks=_CLICKS)
    monkeypatch.setattr(tv, "_set_polygon", lambda n: [])
    games = tv.assemble_games(str(tmp_path / "far"), excl=ex)
    assert games[0]["labels"] == {8: (400.0, 200.0)}
    assert ex.summary()["set_clicks_dropped_per_game"] == {GAME: 1}


def test_a_set_whose_game_cannot_be_resolved_hard_fails(tmp_path, monkeypatch):
    from training import train_v4_heatmap as tv

    ex = dd.TargetExclusions(_write_list(tmp_path / "excl.json", [_ball_entry()]))
    _far_set(tmp_path, "queue_set", clicks=_CLICKS, game_json=False)
    monkeypatch.setattr(tv, "_set_polygon", lambda n: [])
    with pytest.raises(dd.ExcludedTargetError, match="cannot be resolved"):
        tv.assemble_games(str(tmp_path / "far"), excl=ex)


@pytest.mark.parametrize("named", [None, "heat_0527_b"])
def test_a_set_is_identified_from_its_manifest(tmp_path, named):
    # a listed game's clicks renamed into another directory must not pass as another set
    ex = dd.TargetExclusions(_write_list(tmp_path / "excl.json", [_ball_entry()]))
    d, m = _far_set(tmp_path, "heat_0527_b")
    bad = {**m, "set": None} if named is None else {**m, "set": GAME + "__near"}
    with pytest.raises(dd.ExcludedTargetError, match="identity"):
        ex.set_identity(d, bad)
    assert ex.set_identity(d, m) == ("heat_0527_b", GAME)


@pytest.mark.parametrize("grid", [10, 12])  # on the listed frame; 2 frames off it
def test_selector_never_labels_a_listed_frame_real_snapper(tmp_path, monkeypatch, grid):
    # Codex/review-gate: a human label 2 frames away snaps onto the listed grid frame (and the
    # reference track would be interpolated across it); the real snapper runs here
    import pickle

    import numpy as np

    from training.cli import build_selector_labels as bsl

    monkeypatch.setattr(
        dd,
        "EXCLUDED_TARGETS_PATH",
        _write_list(tmp_path / "excl.json", [_ball_entry(f=10)]),
    )

    class _Geom:  # pixels as metres: snapping within snap_m = 2 px
        valid = True

        def image_to_world(self, pts):
            return np.asarray(pts, float)

    monkeypatch.setattr(
        "training.world_model.geometry.build_field_geometry", lambda p: _Geom()
    )
    gd = tmp_path / "game"
    gd.mkdir()
    (gd / "game.json").write_text(
        json.dumps(
            {
                "game_id": GAME,
                "segments": [{"seg": SEG, "global_offset": 0}],
                "game_state": HALVES,  # both halves human-set: the builder requires them
                "field_polygon": [[0, 0], [1, 0], [1, 1], [0, 1]],
            }
        )
    )
    # f10 is listed; f12 (a person's, not listed) sits next to it; f30 is clean. Human-only
    # labels sit on exactly their own frames (the dump's grid covers them), so the person's
    # f12 label is the one within GOLD_TOL of the listed frame and must not ship
    _labels(
        gd / "ball_labels.jsonl",
        [_row(f=10), _row(f=12, x=101.0), _row(f=30, x=300.0)],
    )
    ef = sorted({grid, 12, 30})  # gold_tol 0: f12 labels only its own grid frame
    cand = {g: [(101.0, 200.0, 0.9, None)] for g in ef} | {
        30: [(300.0, 200.0, 0.9, None)]
    }
    dump = tmp_path / "d.pkl"
    dump.write_bytes(
        pickle.dumps(
            {
                **_dump_rec(),
                "game_id": GAME,
                "balls": {10: (100.0, 200.0), 12: (101.0, 200.0), 30: (300.0, 200.0)},
                "ef": ef,
                "cands": cand,
                "polygon": [[0, 0]],
            }
        )
    )
    out = tmp_path / "sel.json"
    argv = ["x", "--dump", str(dump), "--game-dir", str(gd), "--out", str(out)]
    monkeypatch.setattr("sys.argv", [*argv, "--human-only"])
    bsl.main()
    payload = json.loads(out.read_text())
    assert {ef[int(i)] for i in payload["labels"]} == {30}  # frame 30 only
    assert payload["params"]["excluded_targets"]["final_labels_dropped_per_game"] == {
        GAME: 1
    }


def test_a_partial_store_from_another_list_is_not_resumed(tmp_path):
    from training.data_prep import heatmap_dataset as hd

    out = tmp_path / "store"
    out.mkdir()
    (out / "index.partial.json").write_text(
        json.dumps(
            {
                "games": [GAME],
                "items": [
                    {
                        "file": "old.npy",
                        "split": "train",
                        "game_id": GAME,
                        "x": None,
                        "y": None,
                    }
                ],
            }
        )
    )
    g = {"game_id": GAME, "labels": {10: (1.0, 2.0)}, "polygon": [], "video": "v"}
    with pytest.raises(SystemExit, match="exclusion list"):
        hd.build_heatmap_crops([g], out, excluded_targets={"sha256": "a" * 64})
    # same list, but the finished game's labels changed since the checkpoint
    (out / "index.partial.json").write_text(
        json.dumps(
            {
                "games": [GAME],
                "items": [],
                "excluded_targets_sha256": "a" * 64,
                "labels_sha256": {GAME: "0" * 64},
            }
        )
    )
    with pytest.raises(SystemExit, match="other labels"):
        hd.build_heatmap_crops([g], out, excluded_targets={"sha256": "a" * 64})


def test_a_malformed_label_row_hard_fails(tmp_path):
    p = tmp_path / "bl.jsonl"
    p.write_text(json.dumps(_row(f=10)) + "\n" + '{"seg": "x", "f' + "\n")
    ex = dd.TargetExclusions(_write_list(tmp_path / "excl.json", [_ball_entry(f=10)]))
    with pytest.raises(dd.ExcludedTargetError, match="line 2"):
        dd.load_human_labels(p, {SEG: 0}, exclusions=ex, game_id=GAME)


def _store(record, items=(), **extra):
    return {"summary": {"excluded_targets": record}, "items": list(items), **extra}


def _applied_now(tmp_path, monkeypatch):
    monkeypatch.setattr(
        dd,
        "EXCLUDED_TARGETS_PATH",
        _write_list(tmp_path / "excl.json", [_ball_entry()]),
    )
    ex = dd.default_exclusions()
    ex.require_no_entries("flash__2026.01.02_vs_Other_home")
    return ex.summary()


def test_store_check_covers_every_step(tmp_path, monkeypatch):
    ok = _applied_now(tmp_path, monkeypatch)
    stale = {**ok, "sha256": "0" * 64}
    dd.require_store_exclusions(_store(ok), "s")
    with pytest.raises(dd.ExcludedTargetError, match="bare-list"):
        dd.require_store_exclusions([{"file": "a"}], "s")
    with pytest.raises(dd.ExcludedTargetError, match="mining items"):
        dd.require_store_exclusions(_store(ok, [{"file": "m", "mine_x": 1}]), "s")
    with pytest.raises(dd.ExcludedTargetError, match="human crops items"):
        dd.require_store_exclusions(_store(ok, [{"file": "human_x.npy"}]), "s")
    # an earlier mining round under an older list is not hidden by a later current one
    with pytest.raises(dd.ExcludedTargetError, match="mining round 1"):
        dd.require_store_exclusions(
            _store(ok, mining_excluded_targets=[stale, ok]), "s"
        )


def test_each_round_record_accounts_for_the_items_it_added(tmp_path, monkeypatch):
    ok = _applied_now(tmp_path, monkeypatch)
    mined = [{"file": f"m{i}", "mine_x": 1} for i in range(3)]
    one = {**ok, "items_added": 2}
    last = {
        **ok,
        "items_added": 1,
        "items_after_sha256": dd.store_items_sha256(mined, "mining"),
    }
    dd.require_store_exclusions(
        _store(ok, mined, mining_excluded_targets=[one, last]), "s"
    )
    # one item swapped for another: same count, not the items the last round left
    swapped = [*mined[:2], {"file": "m9", "mine_x": 1}]
    with pytest.raises(dd.ExcludedTargetError, match="not the ones its last round"):
        dd.require_store_exclusions(
            _store(ok, swapped, mining_excluded_targets=[one, last]), "s"
        )
    # a second round appended with no record of its own: counts no longer sum
    with pytest.raises(dd.ExcludedTargetError, match="account for 2 items"):
        dd.require_store_exclusions(
            _store(ok, mined, mining_excluded_targets=[one]), "s"
        )
    # a negative count cannot offset an inflated one
    neg = [{**ok, "items_added": 4}, {**ok, "items_added": -1}]
    with pytest.raises(dd.ExcludedTargetError, match="no items_added"):
        dd.require_store_exclusions(_store(ok, mined, mining_excluded_targets=neg), "s")
    with pytest.raises(dd.ExcludedTargetError, match="no items_added"):
        dd.require_store_exclusions(
            _store(ok, mined, mining_excluded_targets=[ok]), "s"
        )


def test_the_pinned_index_is_the_one_checked(tmp_path, monkeypatch):
    # --index-version N trains on index_vN.json: that snapshot, not index.json, is checked
    from training.data_prep.store_versions import resolve_index

    ok = _applied_now(tmp_path, monkeypatch)
    store = tmp_path / "store"
    store.mkdir()
    (store / "index.json").write_text(json.dumps(_store(ok)))
    (store / "index_v1.json").write_text(json.dumps(_store(None)))  # pre-exclusion
    dd.require_store_exclusions(resolve_index(store, None)[0], "current")
    with pytest.raises(dd.ExcludedTargetError, match="no exclusion record"):
        dd.require_store_exclusions(resolve_index(store, 1)[0], "v1")


# --- Codex NO-GO findings (review gate, 2026-12-05) --------------------------------------------


def test_a_record_without_per_game_counts_is_refused(tmp_path, monkeypatch):
    ok = _applied_now(tmp_path, monkeypatch)
    with pytest.raises(dd.ExcludedTargetError, match="per-game"):
        dd.require_exclusion_record(
            {k: v for k, v in ok.items() if k != "per_game"}, "s"
        )


def test_clip_eval_truth_goes_through_the_list(tmp_path, monkeypatch):
    from training.world_model import clip_eval

    monkeypatch.setattr(
        dd,
        "EXCLUDED_TARGETS_PATH",
        _write_list(tmp_path / "excl.json", [_ball_entry()]),
    )
    d, _m = _far_set(tmp_path, "heat_0101_clip", clicks=_CLICKS)
    assert clip_eval.load_gt(str(d / "labels.json")) == [(8, 400.0, 200.0)]
    listed, _m = _far_set(tmp_path, SET, clicks=_CLICKS)
    with pytest.raises(dd.ExcludedTargetError, match="on the exclusion list"):
        clip_eval.load_gt(str(listed / "labels.json"))


def test_bench_scoring_refuses_frames_without_a_record(tmp_path):
    from training.cli import tile_runtime_bench as trb

    (tmp_path / "meta.json").write_text(json.dumps({"polygon": [], "frames": {}}))
    with pytest.raises(dd.ExcludedTargetError, match="no exclusion record"):
        trb.cmd_acc(type("A", (), {"frames": str(tmp_path)})())


def test_cached_truth_is_checked(tmp_path, monkeypatch):
    ok = _applied_now(tmp_path, monkeypatch)
    balls = {5: (100.2, 200.0), 6: (300.0, 50.0)}
    with pytest.raises(dd.ExcludedTargetError, match="Rebuild"):
        dd.dump_truth(
            {"balls": balls, "excluded_targets": {**ok, "sha256": "0" * 64}}, "d"
        )
    assert dd.dump_truth({"balls": balls, "excluded_targets": ok}, "d") == balls
    # a dump from before records is refused (a guard never warns and continues)
    with pytest.raises(dd.ExcludedTargetError, match="no exclusion record"):
        dd.dump_truth({"balls": balls}, "d")


def test_a_copied_not_visible_verdict_is_dropped_by_its_time(tmp_path):
    # real data: Cleveland's listed not_visible (f4770) sits in __seg12 at frame_idx 4768
    nv = {**_ball_entry(f=11), "a": "not_visible"}
    nv.pop("x"), nv.pop("y")
    ex = dd.TargetExclusions(_write_list(tmp_path / "excl.json", [nv]))
    clicks = [
        {
            "frame_idx": 9,
            "action": "not_visible",
            "source": "human",
            "submitted_at": nv["ts"],
        },
        {
            "frame_idx": 10,
            "action": "not_visible",
            "source": "human",
            "submitted_at": "2026-07-03T00:00:00+00:00",
        },
    ]
    kept = ex.filter_set_clicks(GAME + "__seg12", GAME, clicks)
    assert kept == clicks[1:]
    # an integer ts is a bulk write time, never a verdict's: it matches nothing
    assert not dd._same_time("2026-07-02T19:06:02.240066+00:00", 1783019162)
    assert dd._same_time(
        "2026-07-02T19:06:02.240066+00:00", "2026-07-02T19:06:02.240066Z"
    )


@pytest.mark.parametrize("bad", [float("nan"), 0.0, -1.0])
def test_a_non_finite_or_non_positive_match_px_is_refused(tmp_path, bad):
    p = tmp_path / "excl.json"
    p.write_text(json.dumps({"_meta": {"match_px": bad}, "targets": [_ball_entry()]}))
    with pytest.raises(dd.ExcludedTargetError):
        dd.TargetExclusions(p)


def test_a_duplicate_segment_name_is_refused():
    with pytest.raises(SystemExit, match="more than once"):
        dd.seg_offsets(
            [{"seg": SEG, "global_offset": 0}, {"seg": SEG, "global_offset": 9}]
        )


def test_one_game_at_a_time_and_a_failed_load_leaves_no_game_open(tmp_path):
    ex = dd.TargetExclusions(_write_list(tmp_path / "excl.json", [_ball_entry()]))
    ex.start_game({SEG: 0}, GAME)
    with pytest.raises(dd.ExcludedTargetError, match="one at a time"):
        ex.start_game({SEG: 0}, GAME)
    ex._in_game = False
    bad = tmp_path / "bad.jsonl"
    bad.write_text("{oops\n")
    with pytest.raises(dd.ExcludedTargetError, match="line 1"):
        dd.load_human_labels(bad, {SEG: 0}, exclusions=ex, game_id=GAME)
    assert ex._in_game is False


def test_the_default_list_reloads_when_the_file_changes(tmp_path, monkeypatch):
    p = _write_list(tmp_path / "excl.json", [_ball_entry()])
    monkeypatch.setattr(dd, "EXCLUDED_TARGETS_PATH", p)
    first = dd.default_exclusions().sha256
    _write_list(p, [_ball_entry(), _ball_entry(f=20)])
    assert dd.default_exclusions().sha256 != first
    assert dd.default_exclusions().n_targets == 2


# --- a person's verdict behind every linked label (orchestrator, 2026-12-05) -------------------


def _linked_game(tmp_path, rows, meta=True):
    """A game whose detections file is linked labels; ``meta`` = the linker's producer record."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    det = tmp_path / "linked.jsonl"
    head = [dd.linked_meta(GAME, True)] if meta else []
    det.write_text(
        "".join(json.dumps(r) + "\n" for r in [*head, *rows]), encoding="utf-8"
    )
    return {
        "game_id": GAME,
        "video": str(tmp_path / "v.mp4"),
        "segments": [{"seg": SEG, "global_offset": 0}],
        "polygon": [[0, 0], [1, 0], [1, 1], [0, 1]],
        "detections": str(det),
    }


_AUTO = {"seg": SEG, "f": 5, "x": 1.0, "y": 2.0, "conf": 0.9, "src": "auto"}


def test_direct_labels_refuse_a_link_row_without_a_verdict(tmp_path, monkeypatch):
    monkeypatch.setattr(
        dd, "EXCLUDED_TARGETS_PATH", _write_list(tmp_path / "e.json", [])
    )
    with pytest.raises(dd.ExcludedTargetError, match="no recorded person verdict"):
        dd.build_reference_label_games([_linked_game(tmp_path, [_AUTO])], direct=True)
    # "human" with no verdict record is refused too
    with pytest.raises(dd.ExcludedTargetError, match="no recorded person verdict"):
        dd.build_reference_label_games(
            [_linked_game(tmp_path, [{**_AUTO, "src": "human"}])], direct=True
        )
    # a reviewed row (link --verdicts) is a target
    ok = {**_AUTO, "src": "human", "verdict": {"set": SET, "ts": "2026-07-02T10:00Z"}}
    (g,) = dd.build_reference_label_games(
        [_linked_game(tmp_path, [ok])], direct=True, report=False
    )
    assert g["labels"] == {5: (1.0, 2.0)}


def test_a_linked_file_is_not_accepted_as_reference_detections(tmp_path, monkeypatch):
    monkeypatch.setattr(
        dd, "EXCLUDED_TARGETS_PATH", _write_list(tmp_path / "e.json", [])
    )
    with pytest.raises(dd.ExcludedTargetError, match="linked-labels file"):
        dd.build_reference_label_games(
            [_linked_game(tmp_path, [_AUTO])], allow_reference_track=True
        )


# --- provenance (Orchestrator policy, 2026-12-05): human-only by default; reference track only
# behind a flag, marked NON_CLEAN; a selectable trainer refuses NON_CLEAN ----------------------


def test_the_default_build_is_human_only(tmp_path, monkeypatch):
    monkeypatch.setattr(
        dd, "EXCLUDED_TARGETS_PATH", _write_list(tmp_path / "e.json", [])
    )
    ok = {**_AUTO, "src": "human", "verdict": {"set": SET, "ts": "2026-07-02T10:00Z"}}
    (g,) = dd.build_reference_label_games([_linked_game(tmp_path, [ok])], report=False)
    assert g["provenance"] == dd.CLEAN
    # an unconfirmed pick is refused, not trained on
    with pytest.raises(dd.ExcludedTargetError):
        dd.build_reference_label_games(
            [_linked_game(tmp_path / "b", [_AUTO])], report=False
        )
    # the reference track only behind the flag
    with pytest.raises(dd.ProvenanceError, match="allow_reference_track"):
        dd.build_reference_label_games(
            [_linked_game(tmp_path / "c", [ok])], direct=False, report=False
        )
    # a clean build never widens the human rows past src human
    cfg = _linked_game(tmp_path / "d", [ok])
    cfg["human_src"] = "auto"
    with pytest.raises(dd.ProvenanceError, match="human_src"):
        dd.build_reference_label_games([cfg], report=False)


def test_the_reference_track_flag_marks_the_output_non_clean(tmp_path, monkeypatch):
    # the track itself is the tracker's business: stand it in with the human points
    monkeypatch.setattr(
        dd,
        "reference_model_track",
        lambda det, poly, human_balls, **k: dict(human_balls),
    )
    ex = dd.TargetExclusions(_write_list(tmp_path / "excl.json", []))
    rows = [_row(f=10), _row(f=20, x=400.0)]
    games = dd.build_reference_label_games(
        [_cfg(tmp_path, rows)], report=False, direct=False, exclusions=ex,
        allow_reference_track=True,
    )  # fmt: skip
    assert games and all(g["provenance"] == dd.NON_CLEAN for g in games)


def test_a_selectable_trainer_refuses_non_clean(tmp_path, monkeypatch):
    from training.cli import kill_test_selector as kts

    dd.require_clean(dd.CLEAN, "x")
    for prov in (dd.NON_CLEAN, None):
        with pytest.raises(dd.ProvenanceError):
            dd.require_clean(prov, "x")
    rec = _applied_now(tmp_path, monkeypatch)
    lab = tmp_path / "sel.json"
    lab.write_text(
        json.dumps(
            {"game_dir": "x", "labels": {},
             "params": {"excluded_targets": rec, "provenance": dd.NON_CLEAN}}
        )
    )  # fmt: skip
    monkeypatch.setattr(kts, "check_not_held_out", lambda *a: None)
    monkeypatch.setattr(
        "sys.argv", ["x", "--train", f"{tmp_path / 'd.pkl'};{lab}", "--eval", "e.pkl"]
    )
    with pytest.raises(dd.ProvenanceError, match="NON_CLEAN"):
        kts.main()
    # the heatmap trainer checks the store it trains on
    import inspect

    from training import train_v4_heatmap as tv

    src = inspect.getsource(tv.main)
    assert src.index("dd.require_clean(") > src.index("dd.require_store_exclusions(")


def _review_set(root, name, hint, verdicts, game_id=GAME, src="open-model"):
    gdir = root / "games" / game_id
    gdir.mkdir(parents=True, exist_ok=True)
    (gdir / "game.json").write_text(json.dumps({"game_id": game_id}))
    d = root / name
    d.mkdir()
    frames = [
        {"frame_idx": 10, "seg": SEG, "f": 10, "hint_x": hint[0], "hint_y": hint[1]}
    ]
    m = {"set": name, "game_id": game_id, "hint_source": src, "frames": frames}
    m["clip"] = str(gdir)
    (d / "manifest.json").write_text(json.dumps(m))
    (d / "labels.json").write_text(json.dumps(verdicts))
    return d, m


def test_link_records_each_verdict_and_refuses_one_without_a_time(tmp_path):
    from training.cli import clean_label_proposals as clp

    v = {
        "frame_idx": 10,
        "action": "ball",
        "x": 101.0,
        "y": 200.0,
        "source": "human",
        "submitted_at": "2026-07-02T10:00:01+00:00",
    }
    d, _m = _review_set(tmp_path, "s1", (100.0, 200.0), [v])
    labels = {10: (100.0, 200.0, 0.8)}
    out, src, _st = clp.apply_verdicts(labels, [d], {"game_id": GAME}, set())
    assert out == {10: (101.0, 200.0, 1.0)}
    assert src == {10: {"set": "s1", "ts": "2026-07-02T10:00:01+00:00"}}
    d2, _m = _review_set(tmp_path, "s2", (100.0, 200.0), [{**v, "submitted_at": None}])
    with pytest.raises(SystemExit, match="no submitted_at"):
        clp.apply_verdicts(labels, [d2], {"game_id": GAME}, set())


def test_a_verdict_carries_only_onto_the_same_hint(tmp_path):
    from training.cli import clean_label_proposals as clp

    v = [
        {
            "frame_idx": 10,
            "action": "not_visible",
            "source": "human",
            "submitted_at": "2026-07-02T10:00:01+00:00",
        }
    ]
    old, m = _review_set(tmp_path, "old", (100.0, 200.0), v)
    assert clp.carry_verdicts(old, {**m, "set": "new"}) == v
    # same frame number, different hint: the verdict was about another point
    fr = m["frames"][0]
    assert clp.carry_verdicts(old, {**m, "frames": [{**fr, "hint_x": 300.0}]}) == []
    assert clp.carry_verdicts(old, {**m, "frames": [{**fr, "f": 11}]}) == []
    assert clp.carry_verdicts(old, {**m, "hint_source": "other"}) == []
    assert clp.carry_verdicts(old, {**m, "game_id": "flash__x"}) == []


# --- code-review findings on the overnight change (2026-12-05) ---------------------------------


def test_a_listed_verdict_saved_under_another_frame_is_dropped_by_its_time(tmp_path):
    # real data: Cleveland __seg12 holds the listed __diverge verdicts (same ts to the
    # microsecond) under another segment and frame; seg/f matching let them through
    ex = dd.TargetExclusions(_write_list(tmp_path / "excl.json", [_ball_entry(f=10)]))
    ts = _ball_entry(f=10)["ts"]
    copy = {**_row(f=40, x=900.0), "set": GAME + "__seg12", "ts": ts}
    other = {**_row(f=41, x=500.0), "ts": "2026-07-09T00:00:00+00:00"}
    lp = _labels(tmp_path / "b.jsonl", [{**_row(f=10), "ts": ts}, copy, other])
    balls, _nv = dd.load_human_labels(lp, {SEG: 0}, exclusions=ex, game_id=GAME)
    assert balls == {41: (500.0, 200.0)}
    assert ex.summary()["time_copies_per_game"] == {GAME: 1}
    assert 40 in ex.listed_frames({SEG: 0})  # its frame is listed for final-label drops


def test_a_review_verdict_copying_a_listed_one_is_withdrawn(tmp_path, monkeypatch):
    from training.cli import clean_label_proposals as clp

    e = _ball_entry(f=10)
    monkeypatch.setattr(
        dd, "EXCLUDED_TARGETS_PATH", _write_list(tmp_path / "e.json", [e])
    )
    v = {"frame_idx": 10, "action": "ball", "x": 7.0, "y": 8.0, "source": "human"}
    v["submitted_at"] = e["ts"]
    d, _m = _review_set(tmp_path, GAME + "__cleanlink_play", (7.0, 8.0), [v])
    out, src, st = clp.apply_verdicts(
        {10: (7.0, 8.0, 0.8)}, [d], {"game_id": GAME}, set()
    )
    assert out == {} and src == {} and st["verdict_excluded"] == 1


def test_direct_labels_refuse_a_verdict_the_list_names(tmp_path, monkeypatch):
    e = _ball_entry(f=10)
    monkeypatch.setattr(
        dd, "EXCLUDED_TARGETS_PATH", _write_list(tmp_path / "e.json", [e])
    )
    row = {**_AUTO, "src": "human", "verdict": {"set": SET, "ts": e["ts"]}}
    cfg = _linked_game(tmp_path, [row])
    cfg["human_labels"] = str(
        _labels(tmp_path / "h.jsonl", [{**_row(f=10), "ts": e["ts"]}])
    )
    with pytest.raises(dd.ExcludedTargetError, match="listed verdict"):
        dd.build_reference_label_games([cfg], direct=True, report=False)


def _link_case(tmp_path, monkeypatch, verdicts=None, clip_game=GAME):
    """A one-game ``link --verdicts`` run on a review set made before the list (frame 10
    listed); returns (args, out path). ``verdicts`` replaces the set's verdict rows."""
    from types import SimpleNamespace

    from training.cli import clean_label_proposals as clp

    e = _ball_entry(f=10)
    monkeypatch.setattr(
        dd, "EXCLUDED_TARGETS_PATH", _write_list(tmp_path / "e.json", [e])
    )
    v = {"frame_idx": 20, "action": "ball", "x": 5.0, "y": 6.0, "source": "human"}
    v["submitted_at"] = "2026-07-20T00:00:20+00:00"
    sd, m = _review_set(
        tmp_path, GAME + "__cleanlink_play", (5.0, 6.0), verdicts or [v]
    )
    m["frames"][0].update(frame_idx=20, f=20)
    (sd / "manifest.json").write_text(json.dumps(m))
    gdir = Path(m["clip"])
    gj = {
        "game_id": clip_game,
        "segments": [{"seg": SEG, "global_offset": 0}],
        "field_polygon": [[0, 0], [1, 0], [1, 1], [0, 1]],
    }
    (gdir / "game.json").write_text(json.dumps(gj))
    _labels(gdir / "ball_labels.jsonl", [{**_row(f=10), "ts": e["ts"]}])
    linked = {10: (100.0, 200.0, 0.9), 20: (5.0, 6.0, 0.9)}
    monkeypatch.setattr(
        "training.world_model.geometry.build_field_geometry",
        lambda p: SimpleNamespace(valid=True),
    )
    monkeypatch.setattr(clp, "_verified_rows", lambda *a: ([], []))
    monkeypatch.setattr(clp, "link_bursts", lambda *a, **k: (dict(linked), {}))
    monkeypatch.setattr(clp, "filter_in_play", lambda r, f, rng: (r, f, 0))
    monkeypatch.setattr(clp, "in_play_ranges", lambda *a: [])
    monkeypatch.setattr(clp, "load_game", lambda d: gj | {"game_id": GAME})
    props = tmp_path / "p.jsonl"
    props.write_bytes(b"")
    set_sha = clp.review_set_sha(
        (sd / "manifest.json").read_bytes(), (sd / "labels.json").read_bytes()
    )
    out = tmp_path / "linked.jsonl"
    a = SimpleNamespace(
        game_dir=str(gdir), props=str(props), min_k=1, min_backed=1, static_px=1.0,
        min_moving_frac=0.0, ko_guard_s=0.0, verdicts=[str(sd)], out=str(out),
        expect_props_sha=hashlib.sha256(b"").hexdigest(),
        expect_set_sha=[f"{GAME}__cleanlink_play={set_sha}"],
    )  # fmt: skip
    return a, out


def test_link_with_verdicts_drops_a_label_on_a_listed_frame(tmp_path, monkeypatch):
    # a review set made before the list skipped the listed frame as "human"; with the row now
    # excluded, re-running link --verdicts must drop that label, not stop as "never reviewed"
    from training.cli import clean_label_proposals as clp

    a, out = _link_case(tmp_path, monkeypatch)
    clp.cmd_link(a)
    rows = [json.loads(ln) for ln in out.read_text().splitlines()]
    assert rows[0] == dd.linked_meta(GAME, True)
    assert [(r["f"], r["src"], r["verdict"]) for r in rows[1:]] == [
        (
            20,
            "human",
            {"set": GAME + "__cleanlink_play", "ts": "2026-07-20T00:00:20+00:00"},
        )
    ]
    # what link wrote is what a --direct-labels build accepts
    assert dd.load_confirmed_labels(out, {SEG: 0}, game_id=GAME) == {
        20: [(5.0, 6.0, 1.0)]
    }

    rec = json.loads(Path(str(out) + ".link.json").read_text())
    assert (
        rec["complete"]
        and rec["out_sha256"] == hashlib.sha256(out.read_bytes()).hexdigest()
    )


def _v(f, **kw):
    return {"frame_idx": f, "action": "ball", "x": 5.0, "y": 6.0, "source": "human",
            "submitted_at": "2026-07-20T00:00:00+00:00"} | kw  # fmt: skip


@pytest.mark.parametrize(
    "case,match",
    [
        ({"verdicts": [_v(20), _v(20, x=9.0)]}, "two verdicts"),
        ({"verdicts": [_v(20), _v(30)]}, "never queued"),
        ({"clip_game": "heat__2026.01.01_vs_Other_home"}, "its clip is of"),
        ({"set_sha": "0" * 64}, "not the audited"),
        ({"props_sha": "0" * 64}, "not the audited proposals"),
        ({"no_pins": True}, "needs --expect-props-sha"),
    ],
)
def test_link_refuses_unaudited_or_ambiguous_verdicts(
    tmp_path, monkeypatch, case, match
):
    from training.cli import clean_label_proposals as clp

    a, out = _link_case(
        tmp_path,
        monkeypatch,
        verdicts=case.get("verdicts"),
        clip_game=case.get("clip_game", GAME),
    )
    if "set_sha" in case:
        a.expect_set_sha = [f"{GAME}__cleanlink_play={case['set_sha']}"]
    if "props_sha" in case:
        a.expect_props_sha = case["props_sha"]
    if case.get("no_pins"):
        a.expect_props_sha = None
    with pytest.raises(SystemExit, match=match):
        clp.cmd_link(a)
    assert not out.exists() and not Path(str(out) + ".link.json").exists()


# --- legacy candidate dumps: evaluation may opt in, training never (Orchestrator, 2026-12-05) ---


def test_a_legacy_dump_is_refused_unless_an_eval_tool_opts_in(
    tmp_path, monkeypatch, capsys
):
    monkeypatch.setattr(
        dd, "EXCLUDED_TARGETS_PATH", _write_list(tmp_path / "e.json", [_ball_entry()])
    )
    legacy = {"balls": {5: (100.4, 200.0), 6: (300.0, 50.0)}}
    with pytest.raises(dd.ExcludedTargetError, match="no exclusion record"):
        dd.dump_truth(legacy, "d")  # flag off
    capsys.readouterr()
    assert dd.dump_truth(legacy, "d", legacy_refilter=True) == {6: (300.0, 50.0)}
    line = [
        ln for ln in capsys.readouterr().out.splitlines() if ln.startswith("LEGACY ")
    ]
    rec = json.loads(line[0][len("LEGACY ") :])["legacy_refilter"]
    assert rec["dropped_per_game"] == {GAME: 1}
    assert (rec["truth_in"], rec["truth_kept"]) == (2, 1)
    assert rec["sha256"] == dd.default_exclusions().sha256
    # a stabilized legacy dump: its truth is shifted off the listed raw points
    with pytest.raises(dd.ExcludedTargetError, match="stabilized"):
        dd.dump_truth({**legacy, "stabilize": True}, "d", legacy_refilter=True)
    # a dump WITH a stale record is refused even with the flag
    with pytest.raises(dd.ExcludedTargetError):
        dd.dump_truth({**legacy, "excluded_targets": {"sha256": "0" * 64}}, "d", True)


def test_a_training_builder_refuses_a_legacy_dump(tmp_path, monkeypatch):
    import pickle

    from training.cli import build_selector_labels as bsl

    monkeypatch.setattr(
        dd, "EXCLUDED_TARGETS_PATH", _write_list(tmp_path / "e.json", [_ball_entry()])
    )
    gd = tmp_path / "game"
    gd.mkdir()
    (gd / "game.json").write_text(
        json.dumps(
            {
                "game_id": GAME,
                "segments": [{"seg": SEG, "global_offset": 0}],
                "game_state": HALVES,  # both halves human-set: the builder requires them
                "field_polygon": [[0, 0], [1, 0], [1, 1], [0, 1]],
            }
        )
    )
    _labels(gd / "ball_labels.jsonl", [_row(f=10)])
    dump = tmp_path / "d.pkl"
    dump.write_bytes(
        pickle.dumps({"ef": [30], "cands": {30: []}, "polygon": [[0, 0]], "balls": {}})
    )
    argv = [
        "x",
        "--dump",
        str(dump),
        "--game-dir",
        str(gd),
        "--out",
        str(tmp_path / "o"),
    ]
    monkeypatch.setattr("sys.argv", [*argv, "--human-only"])
    monkeypatch.setattr(
        "training.world_model.geometry.build_field_geometry",
        lambda p: type(
            "G", (), {"valid": True, "image_to_world": staticmethod(lambda q: q)}
        )(),
    )
    with pytest.raises(dd.ExcludedTargetError, match="no exclusion record"):
        bsl.main()


@pytest.mark.parametrize(
    "mod",
    [
        "training.cli.kill_test_selector",
        "training.cli.sweep_tracker",
        "training.experiments.compose_verdict",
        "training.experiments.static_persistence",
    ],
)
def test_each_eval_dump_reader_offers_the_flag_and_passes_it(mod):
    import importlib
    import inspect

    src = inspect.getsource(importlib.import_module(mod))
    assert '"--legacy-refilter"' in src
    assert "legacy_refilter=" in src


# --- review gate round 2 (2026-12-05): only a person's verdicts; no untimed copies -----------


def test_set_rows_that_are_not_a_persons_verdict_never_train(tmp_path):
    # real data: 12 trainer-read sets hold source "autocam" ball rows (reference-tool
    # positions, no submitted_at, on frames no person reviewed)
    from training.train_v4_heatmap import _ball_labels

    ex = dd.TargetExclusions(_write_list(tmp_path / "excl.json", []))
    auto = {"frame_idx": 3, "action": "ball", "x": 9.0, "y": 9.0, "source": "autocam"}
    bare = {"frame_idx": 4, "action": "ball", "x": 5.0, "y": 5.0}
    d, _m = _far_set(tmp_path, GAME + "__seg4", clicks=[*_CLICKS, auto, bare])
    labels = _ball_labels(d / "labels.json", ex, _m)
    assert labels == {7: (100.0, 200.0), 8: (400.0, 200.0)}
    assert ex.summary()["non_human_set_rows_dropped_per_game"] == {GAME: 2}


def test_two_verdicts_on_one_frame_are_refused(tmp_path):
    ex = dd.TargetExclusions(_write_list(tmp_path / "excl.json", []))
    twice = [_CLICKS[0], {**_CLICKS[1], "frame_idx": 7}]
    with pytest.raises(dd.ExcludedTargetError, match="two verdicts"):
        ex.filter_set_clicks(GAME + "__near", GAME, twice)
    # a reference row beside a person's verdict on that frame is dropped, not a second verdict
    hint = {"frame_idx": 7, "action": "ball", "x": 9.0, "y": 9.0, "source": "autocam"}
    assert ex.filter_set_clicks(GAME + "__near", GAME, [*_CLICKS, hint]) == _CLICKS


def test_a_listed_games_set_with_an_untimed_click_is_refused(tmp_path):
    # without its verdict time, a copy of a listed not_visible could not be recognised
    ex = dd.TargetExclusions(_write_list(tmp_path / "excl.json", [_ball_entry()]))
    untimed = {"frame_idx": 9, "action": "not_visible", "source": "human"}
    with pytest.raises(dd.ExcludedTargetError, match="no submitted_at"):
        ex.filter_set_clicks(GAME + "__seg12", GAME, [*_CLICKS[1:], untimed])
    # another game's set (nothing listed there) is not held to it
    ex.filter_set_clicks(
        "heat__2026.05.27_vs_Chili_Vortex_away__x", "heat__x", [untimed]
    )


def test_link_refuses_a_verdict_row_that_is_not_a_persons(tmp_path):
    from training.cli import clean_label_proposals as clp

    v = {"frame_idx": 10, "action": "ball", "x": 7.0, "y": 8.0, "source": "autocam"}
    d, _m = _review_set(tmp_path, "s3", (7.0, 8.0), [v])
    with pytest.raises(SystemExit, match="not a person's"):
        clp.apply_verdicts({10: (7.0, 8.0, 0.8)}, [d], {"game_id": GAME}, set())


@pytest.mark.parametrize("name", ["overnight_selector.py", "overnight_selector_v7.py"])
def test_selector_recipes_stop_before_writing_the_canonical_store(name):
    src = (Path("training/docs/selector_recipes") / name).read_text(encoding="utf-8")
    stop = src.index('raise SystemExit(\n    "this recipe wrote far-label clicks')
    first_write = min(
        src.index("ball_labels.jsonl.bak"),
        src.index('open(blp, "a"' if "v7" in name else 'open(blp,"a"'),
    )
    assert stop < first_write


def test_a_cached_viewport_benchmark_needs_its_exclusion_record(tmp_path, monkeypatch):
    from training.cli import build_viewport_benchmark as bvb

    monkeypatch.setattr(
        dd, "EXCLUDED_TARGETS_PATH", _write_list(tmp_path / "excl.json", [])
    )
    gd = tmp_path / "g"
    gd.mkdir()
    (gd / "game.json").write_text(
        json.dumps(
            {
                "game_id": GAME,
                "segments": [{"seg": SEG, "frames": 100, "global_offset": 0}],
            }
        )
    )
    bench = gd / "viewport_benchmark.jsonl"
    bench.write_text(json.dumps({"g": 1, "tier": "none"}) + "\n")
    with pytest.raises(SystemExit, match="built before the exclusion list"):
        bvb.read_benchmark(bench, gd)
    bench.unlink()
    # a reference-tool row in ball_labels.jsonl never reaches the human tier (EXP-PROV-3)
    auto = {"seg": SEG, "f": 30, "a": "ball", "src": "autocam", "p": [7.0, 8.0]}
    _labels(gd / "ball_labels.jsonl", [_row(f=20, x=400.0), auto])
    monkeypatch.setattr("sys.argv", ["x", "--game-dir", str(gd)])
    bvb.main()
    rows = bvb.read_benchmark(bench, gd)
    assert [(r["g"], r["tier"]) for r in rows] == [(20, "human")]
    meta = json.loads(bvb.meta_path(bench).read_text())
    other = tmp_path / "other.json"
    other.write_text(json.dumps({**meta, "game_id": "heat__x"}))
    other.replace(bvb.meta_path(bench))
    with pytest.raises(SystemExit, match="not " + GAME):
        bvb.read_benchmark(bench, gd)
    bvb.meta_path(bench).write_text(json.dumps(meta))
    # a person's label edited after the build: the human tier is stale
    _labels(gd / "ball_labels.jsonl", [_row(f=20, x=401.0), auto])
    with pytest.raises(SystemExit, match="current person labels"):
        bvb.read_benchmark(bench, gd)
    bench.write_text(json.dumps({"g": 1, "x": 1, "y": 1, "tier": "human"}) + "\n")
    with pytest.raises(SystemExit, match="changed since"):
        bvb.read_benchmark(bench, gd)


def test_kill_test_checks_its_eval_dumps_before_training(tmp_path, monkeypatch):
    from training.cli import kill_test_selector as kts
    from training.models import selector_net

    lab = tmp_path / "sel.json"
    rec = _applied_now(tmp_path, monkeypatch)
    lab.write_text(
        json.dumps(
            {
                "game_dir": "x",
                "labels": {},
                "params": {
                    "excluded_targets": rec,
                    "provenance": dd.CLEAN,
                    "gold_tol": 0,
                },
            }
        )
    )
    monkeypatch.setattr(kts, "check_not_held_out", lambda *a: None)
    monkeypatch.setattr(
        kts,
        "_load_dump",
        lambda p, *a, **k: ({"balls": {1: (1.0, 1.0)}}, [], None),
    )

    def trained(*a, **k):
        raise AssertionError("trained before the eval dumps were checked")

    monkeypatch.setattr(selector_net, "train_selector", trained)
    net = tmp_path / "net.npz"
    argv = ["x", "--train", f"{tmp_path / 'd.pkl'};{lab}", "--eval", "e.pkl"]
    monkeypatch.setattr("sys.argv", [*argv, "--save-net", str(net)])
    with pytest.raises(dd.ExcludedTargetError):  # a legacy eval dump, no opt-in
        kts.main()
    assert not net.exists()
    # LEGACY is diagnostic only: no net is ever saved from a legacy-refiltered run
    monkeypatch.setattr(
        "sys.argv", [*argv, "--save-net", str(net), "--legacy-refilter"]
    )
    with pytest.raises(SystemExit, match="diagnostic only"):
        kts.main()
    assert not net.exists()


def test_compose_verdict_composes_no_verdict_from_legacy_truth():
    # LEGACY is diagnostic only: the table may print, the hierarchy walk (the verdict) never runs
    import inspect

    from training.experiments import compose_verdict as cv

    src = inspect.getsource(cv.main)
    stop = src.index("if args.legacy_refilter:")
    assert stop < src.index("HIERARCHY WALK")
    assert "return" in src[stop : src.index("HIERARCHY WALK")]


def test_render_gate_scores_only_this_games_unhinted_truth_set():
    from training.cli.render_gate import SET_TAG, require_truth_manifest

    good = {"set": f"{GAME}__{SET_TAG}", "game_id": GAME, "hint_source": "none"}
    require_truth_manifest(good, GAME, "t")
    for bad in (
        {**good, "hint_source": "open-model cascade + burst linker"},
        {**good, "set": GAME + "__seg12"},
        {**good, "game_id": "heat__x"},
        {k: v for k, v in good.items() if k != "hint_source"},
    ):
        with pytest.raises(SystemExit, match="render-gate truth"):
            require_truth_manifest(bad, GAME, "t")


def test_static_distractors_are_traceable_and_never_train(tmp_path):
    import inspect

    from training.cli import mine_static_distractors as msd

    src = inspect.getsource(msd.main)
    assert '"provenance": "NON_CLEAN"' in src
    p = tmp_path / "static_distractors.json"
    p.write_text(json.dumps({"provenance": "NON_CLEAN", "clusters": []}))
    assert msd.load_static_distractors(p, for_training=False)["clusters"] == []
    with pytest.raises(dd.ProvenanceError):
        msd.load_static_distractors(p, for_training=True)
    p.write_text(json.dumps({"clusters": []}))  # written before the record: refused too
    with pytest.raises(dd.ProvenanceError):
        msd.load_static_distractors(p, for_training=True)


def test_reference_rows_in_ball_labels_are_never_a_persons_labels(tmp_path):
    # real data (EXP-PROV-3): 549 src "autocam" rows sit in five games' ball_labels.jsonl; every
    # caller that omitted src (viewport benchmark, replay, the old selector build) read them
    ex = dd.TargetExclusions(_write_list(tmp_path / "excl.json", []))
    auto = {"seg": SEG, "f": 30, "a": "ball", "src": "autocam", "set": "x", "ts": None,
            "p": [7.0, 8.0]}  # fmt: skip
    bare = {"seg": SEG, "f": 31, "a": "not_visible"}
    p = _labels(tmp_path / "bl.jsonl", [_row(f=20, x=400.0), auto, bare])
    balls, novis = dd.load_human_labels(p, {SEG: 0}, exclusions=ex, game_id=GAME)
    assert balls == {20: (400.0, 200.0)} and novis == set()
    assert ex.summary()["non_human_label_rows_dropped_per_game"] == {GAME: 2}
    with pytest.raises(ValueError, match="only a person's"):
        dd.load_human_labels(p, {SEG: 0}, src="autocam")


def test_a_linked_file_without_the_producer_record_is_refused(tmp_path, monkeypatch):
    # files from the linker before it checked each verdict's source look the same row by row
    monkeypatch.setattr(
        dd, "EXCLUDED_TARGETS_PATH", _write_list(tmp_path / "e.json", [])
    )
    ok = {**_AUTO, "src": "human", "verdict": {"set": SET, "ts": "2026-07-02T10:00Z"}}
    cfg = _linked_game(tmp_path / "old", [ok], meta=False)
    with pytest.raises(dd.ExcludedTargetError, match="producer record"):
        dd.load_confirmed_labels(cfg["detections"], {SEG: 0}, game_id=GAME)
    cfg = _linked_game(tmp_path / "new", [ok])
    with pytest.raises(dd.ExcludedTargetError, match="not 'heat__x'"):
        dd.load_confirmed_labels(cfg["detections"], {SEG: 0}, game_id="heat__x")
    unchecked = tmp_path / "unchecked.jsonl"
    unchecked.write_text(
        json.dumps(dd.linked_meta(GAME, False)) + "\n" + json.dumps(ok)
    )
    with pytest.raises(dd.ExcludedTargetError, match="WITHOUT --verdicts"):
        dd.load_confirmed_labels(unchecked, {SEG: 0}, game_id=GAME)
    # a 0-byte file supplies no target: accepted only when the caller marks a validation game
    # (detr_arms); for a training game it is a forgotten link, refused
    empty = tmp_path / "empty.jsonl"
    empty.write_bytes(b"")
    with pytest.raises(dd.ExcludedTargetError, match="validation game"):
        dd.load_confirmed_labels(empty, {SEG: 0}, game_id=GAME)
    assert dd.load_confirmed_labels(empty, {SEG: 0}, game_id=GAME, empty_ok=True) == {}


# --- review gate round 3 (2026-12-06) -----------------------------------------------------------


def _segs(offset=0):
    """game.json segments matching ``_truth_set``'s manifest (one segment SEG at ``offset``)."""
    return [{"seg": SEG, "global_offset": offset, "frames": 10**6}]


def _truth_set(tmp_path, rows, frames=(100, 200), seg_offset=0):
    from training.cli.render_gate import SET_TAG

    d = tmp_path / f"{GAME}__{SET_TAG}"
    d.mkdir(parents=True)
    fr = [
        {"frame_idx": f}
        if seg_offset is None
        else {"frame_idx": f, "seg": SEG, "f": f - seg_offset}
        for f in frames
    ]  # seg_offset None: an old manifest with no seg/f
    m = {"set": d.name, "game_id": GAME, "hint_source": "none", "frames": fr}
    (d / "manifest.json").write_text(json.dumps(m))
    (d / "labels.json").write_text(json.dumps(rows))
    return d


def test_release_gate_truth_is_a_persons_once_per_sampled_frame(tmp_path, monkeypatch):
    from training.cli.render_gate import load_truth_set

    monkeypatch.setattr(
        dd, "EXCLUDED_TARGETS_PATH", _write_list(tmp_path / "e.json", [])
    )
    ok = {"frame_idx": 100, "action": "ball", "x": 1.0, "y": 2.0, **_human(1)}
    rows, rec = load_truth_set(_truth_set(tmp_path / "a", [ok]), GAME, _segs())
    assert rows == [ok]
    assert {"truth_labels_sha256", "truth_manifest_sha256", "excluded_targets"} <= set(
        rec
    )
    bad = {
        "not a person's": [ok, {**ok, "frame_idx": 200, "source": "autocam"}],
        "two verdicts": [ok, {**ok, **_human(2)}],
        "not an integer frame": [{**ok, "frame_idx": "100"}],
        "did not sample": [{**ok, "frame_idx": 150}],
    }
    for i, (msg, rs) in enumerate(bad.items()):
        with pytest.raises((SystemExit, dd.ExcludedTargetError), match=msg):
            load_truth_set(_truth_set(tmp_path / f"b{i}", rs), GAME, _segs())


def test_set_frames_compare_as_integers_and_verdict_times_must_parse(tmp_path):
    ex = dd.TargetExclusions(_write_list(tmp_path / "excl.json", [_ball_entry()]))
    for f in ("7", 7.0, 10.9, True, None):
        with pytest.raises(dd.ExcludedTargetError, match="not an integer frame"):
            ex.filter_set_clicks(GAME + "__x", GAME, [{**_CLICKS[1], "frame_idx": f}])
    # a date alone, no offset (it would never equal a listed time), another offset
    for t in (
        "",
        "T20",
        "yesterday",
        "2026-07-02",
        "2026-07-02T10:00:00",
        "2026-07-02T12:00:00+02:00",
    ):
        c = {**_CLICKS[1], "submitted_at": t}
        with pytest.raises(dd.ExcludedTargetError, match="no submitted_at"):
            ex.filter_set_clicks(GAME + "__x", GAME, [c])


def test_benchmark_consumers_never_skip_or_write_first():
    import inspect

    from training.cli import plan_camera_path as pcp
    from training.cli import replay_fullgame as rf

    src = inspect.getsource(pcp.main)
    assert src.index("scoring_benchmark(") < src.index("save_camera_path(")
    assert 'flag="--no-score"' in src
    src = inspect.getsource(rf.main)
    assert "does not exist" in src and 'flag="--no-benchmark"' in src


def test_the_heatmap_trainer_trains_on_the_index_it_checked():
    import inspect

    from training import train_v4_heatmap as tv

    src = inspect.getsource(tv.main)
    assert "index_version=args.index_version" not in src
    assert src.count("index_version=pin") == 2
    assert "the index changed between its check" in src


def test_a_human_only_selector_build_puts_each_label_on_its_own_frame():
    # gold_tol 0: a person's label is never moved onto a neighbouring frame (same line as the
    # steward's d268c472 line, so either merge order ships it)
    import inspect

    from training.cli import build_selector_labels as bsl

    assert "gold_tol = 0 if human_only else GOLD_TOL" in inspect.getsource(bsl.main)


def test_review_round_4_nits(tmp_path, monkeypatch):
    # a non-object row, a non-ISO linked verdict time, an unlabelled truth set
    from training.cli.render_gate import load_truth_set

    monkeypatch.setattr(
        dd, "EXCLUDED_TARGETS_PATH", _write_list(tmp_path / "e.json", [])
    )
    with pytest.raises(SystemExit, match="objects"):
        load_truth_set(_truth_set(tmp_path / "a", [None]), GAME, _segs())
    bad = tmp_path / "bad.jsonl"
    row = {**_AUTO, "src": "human", "verdict": {"set": SET, "ts": 1733450000}}
    bad.write_text(
        json.dumps(dd.linked_meta(GAME, True)) + "\n" + json.dumps(row) + "\n"
    )
    with pytest.raises(dd.ExcludedTargetError, match="not an ISO time"):
        dd.load_confirmed_labels(bad, {SEG: 0}, game_id=GAME)
    bad.write_text(json.dumps(dd.linked_meta(GAME, True)) + "\n[1, 2]\n")
    with pytest.raises(dd.ExcludedTargetError, match="not a JSON object"):
        dd.load_confirmed_labels(bad, {SEG: 0}, game_id=GAME)


def test_human_only_selector_refuses_a_grid_that_misses_the_labels(
    tmp_path, monkeypatch
):
    import numpy as np

    from training.cli import build_selector_labels as bsl

    class _Geom:
        valid = True

        def image_to_world(self, pts):
            return np.asarray(pts, float)

    # labels all 4 mod 8 on a stride-8 grid: none anchor at gold_tol 0
    human = dict.fromkeys((4, 12, 20), (100.0, 200.0))
    ef = [0, 8, 16, 24]
    cands = {g: [(100.0, 200.0, 0.9, None)] for g in ef}
    _, st = bsl.snap_reference_model_to_candidates(
        ef, cands, {}, human, set(), _Geom(), [], gold_tol=0
    )
    assert (st["human_labels"], st["human_labels_anchored"]) == (3, 0)
    # main() refuses such a build before snapping: every in-play labelled frame must be on
    # the grid (and a not-visible one inside the ball span); a truncated dump cannot hide one
    assert bsl.human_frames_off_grid(ef, human, set(), []) == [4, 12, 20]
    # every in-play not-visible verdict, before the first ball click too (Codex round 5)
    got = bsl.human_frames_off_grid([4, 12], {4: (1, 1), 12: (1, 1)}, {2, 8, 99}, [])
    assert got == [2, 8, 99]
    assert (
        bsl.human_frames_off_grid([0], {4: (1, 1)}, set(), [(0, 3)]) == []
    )  # out of play


def test_replay_truth_is_human_and_obeys_the_list(tmp_path, monkeypatch):
    # tile_policy_sim's scoring truth: model-sourced rows never score; a listed row and the
    # final label on a listed frame are dropped (review should-fix: entry-point coverage)
    from training.cli import tile_policy_sim as tps

    monkeypatch.setattr(
        dd,
        "EXCLUDED_TARGETS_PATH",
        _write_list(tmp_path / "e.json", [_ball_entry(f=10)]),
    )
    rows = [
        _row(f=10),  # listed
        _row(f=20, x=40.0, y=20.0),
        {**_row(f=30, x=50.0, y=25.0), "src": "autocam"},  # the reference tool's row
    ]
    _labels(tmp_path / "ball_labels.jsonl", rows)
    balls, ex = tps.load_truth(tmp_path, {"game_id": GAME}, {SEG: 0})
    assert balls == {20: (40.0, 20.0)}
    assert ex.summary()["applied"]


@pytest.mark.parametrize(
    "params,match",
    [
        ({"provenance": "CLEAN", "gold_tol": 0}, "before lineage"),  # pre-prov5
        (
            {"provenance": "CLEAN:prov5", "gold_tol": 0},
            "before lineage",
        ),  # hint negatives
        ({"provenance": dd.CLEAN, "gold_tol": 4}, "gold_tol 4"),  # 4-frame snaps
        ({"provenance": dd.CLEAN}, "gold_tol None"),
    ],
)
def test_selector_labels_from_before_the_lineage_are_refused(
    tmp_path, monkeypatch, params, match
):
    from training.cli import kill_test_selector as kts

    lab = tmp_path / "sel.json"
    rec = _applied_now(tmp_path, monkeypatch)
    lab.write_text(
        json.dumps(
            {
                "game_dir": "x",
                "labels": {},
                "params": {"excluded_targets": rec, **params},
            }
        )
    )
    monkeypatch.setattr(kts, "check_not_held_out", lambda *a: None)
    monkeypatch.setattr(
        "sys.argv", ["x", "--train", f"{tmp_path / 'd.pkl'};{lab}", "--eval", "e.pkl"]
    )
    with pytest.raises((SystemExit, dd.ProvenanceError), match=match):
        kts.main()


def test_release_truth_must_exist_and_score_and_pool_only_recorded_scores(
    tmp_path, monkeypatch
):
    from training.cli import render_gate as rg

    monkeypatch.setattr(
        dd, "EXCLUDED_TARGETS_PATH", _write_list(tmp_path / "e.json", [])
    )
    d = _truth_set(tmp_path / "a", [])
    (d / "labels.json").unlink()
    with pytest.raises(SystemExit, match="no labels.json"):
        rg.load_truth_set(d, GAME, _segs())
    with pytest.raises(SystemExit, match="none scorable"):
        rg.load_truth_set(_truth_set(tmp_path / "b", []), GAME, _segs())
    nv = {"frame_idx": 100, "action": "not_visible", "x": None, "y": None, **_human(1)}
    with pytest.raises(SystemExit, match="none scorable"):
        rg.load_truth_set(_truth_set(tmp_path / "c", [nv]), GAME, _segs())
    ok = {"frame_idx": 100, "action": "ball", "x": 1.0, "y": 2.0, **_human(1)}
    _, rec = rg.load_truth_set(_truth_set(tmp_path / "d", [ok]), GAME, _segs())
    s = {"model": "A", "game_id": GAME, "scored": 1, "truth": rec}
    rg.require_poolable([("a", s), ("b", {**s, "model": "B"})])
    # a model scored on fewer games than another is not pooled beside it
    s2 = {**s, "game_id": "heat__2026.02.02_vs_X_home"}
    with pytest.raises(SystemExit, match="no score on"):
        rg.require_poolable([("a", s), ("a2", s2), ("b", {**s, "model": "B"})])
    for bad, match in (
        ([("a", {k: v for k, v in s.items() if k != "truth"})], "no truth record"),
        ([("a", s), ("b", s)], "second score"),
        (
            [
                ("a", s),
                (
                    "b",
                    {**s, "model": "B", "truth": {**rec, "truth_labels_sha256": "x"}},
                ),
            ],
            "another truth",
        ),
        ([("a", {**s, "scored": 0})], "no scored frame"),
    ):
        with pytest.raises(SystemExit, match=match):
            rg.require_poolable(bad)


def test_resolve_index_returns_the_snapshot_it_names(tmp_path, monkeypatch):
    # index.json replaced after freeze_index pinned it: the data must still be the pinned
    # version's, so (data, version, sha) always agree
    from training.data_prep import store_versions as sv

    (tmp_path / "index.json").write_text(json.dumps({"items": [1]}))
    real = sv.freeze_index

    def freeze_then_swap(store):
        n, sha = real(store)
        (tmp_path / "index.json").write_text(json.dumps({"items": [2]}))
        return n, sha

    monkeypatch.setattr(sv, "freeze_index", freeze_then_swap)
    data, v, sha = sv.resolve_index(tmp_path)
    assert data == {"items": [1]} and v == 1 and sha == sv.canonical_sha(data)


def test_no_label_survives_on_a_listed_frame(tmp_path):
    # the listed row is dropped, and so is an older row on the same frame: neither is truth
    ex = dd.TargetExclusions(_write_list(tmp_path / "excl.json", [_ball_entry(f=10)]))
    p = _labels(
        tmp_path / "b.jsonl",
        [_row(f=10, x=999.0), _row(f=10), _row(f=20, x=400.0)],  # the older row first
    )
    balls, novis = dd.load_human_labels(p, {SEG: 0}, exclusions=ex, game_id=GAME)
    assert balls == {20: (400.0, 200.0)} and novis == set()
    assert ex.summary()["listed_frame_labels_dropped_per_game"] == {GAME: 1}


def test_the_benchmark_autocam_tier_never_scores_a_listed_frame(tmp_path, monkeypatch):
    # Codex round 4: an AutoCam-tier row was scored at an excluded frame
    from training.cli import build_viewport_benchmark as bvb

    monkeypatch.setattr(
        dd,
        "EXCLUDED_TARGETS_PATH",
        _write_list(tmp_path / "excl.json", [_ball_entry(f=10)]),
    )
    gd = tmp_path / "g"
    gd.mkdir()
    (gd / "game.json").write_text(
        json.dumps(
            {
                "game_id": GAME,
                "segments": [{"seg": SEG, "frames": 100, "global_offset": 0}],
            }
        )
    )
    _labels(gd / "ball_labels.jsonl", [_row(f=10), _row(f=20, x=400.0)])
    monkeypatch.setattr(
        bvb,
        "autocam_self_consistency",
        lambda *a, **k: {10: (1.0, 1.0), 30: (2.0, 2.0)},
    )
    monkeypatch.setattr("sys.argv", ["x", "--game-dir", str(gd)])
    bvb.main()
    rows = bvb.read_benchmark(gd / "viewport_benchmark.jsonl", gd)
    assert [(r["g"], r["tier"]) for r in rows] == [(20, "human"), (30, "autocam")]
    # the record certifies exactly the bytes on disk (hashed from memory, written atomically)
    meta = json.loads(bvb.meta_path(gd / "viewport_benchmark.jsonl").read_text())
    import hashlib

    bench = gd / "viewport_benchmark.jsonl"
    data = bench.read_bytes()
    assert meta["sha256"] == hashlib.sha256(data).hexdigest()
    assert not list(gd.glob("*.tmp*"))
    # Codex round 5: a cache from before this lineage (same human digest, an AutoCam row on a
    # listed frame) was still read. Its record has no lineage: refused.
    mp = bvb.meta_path(bench)
    mp.write_text(json.dumps({k: v for k, v in meta.items() if k != "lineage"}))
    with pytest.raises(SystemExit, match="before lineage"):
        bvb.read_benchmark(bench, gd)
    # and a row on a listed frame is refused even under a current record
    bad = data + (json.dumps({"g": 10, "tier": "autocam"}) + "\n").encode()
    bench.write_bytes(bad)
    mp.write_text(json.dumps({**meta, "sha256": hashlib.sha256(bad).hexdigest()}))
    with pytest.raises(SystemExit, match="frames the exclusion list names"):
        bvb.read_benchmark(bench, gd)


def test_the_label_digest_sees_any_change():
    # Codex round 4: 100.0499 -> 100.0501 left a 3-decimal digest unchanged
    a = dd.human_labels_digest({1: (100.0499, 5.0)}, set())
    b = dd.human_labels_digest({1: (100.0501, 5.0)}, set())
    assert a != b


def test_human_crops_never_centre_on_a_hint_and_negatives_only_where_no_ball(
    tmp_path, monkeypatch
):
    # Review gate round 5 (V1): a "none" verdict (ball unjudged) became a negative centred on
    # the manifest's AutoCam hint, so a model's output chose a CLEAN target. Only not_visible
    # makes a negative, centred on a person's point or a random in-field point.
    import numpy as np

    from training.cli import build_human_crops as bhc
    from training.data_prep import heatmap_dataset as hd
    from training.data_prep import segment_decode, store_versions, warped_dataset

    monkeypatch.setattr(
        dd, "EXCLUDED_TARGETS_PATH", _write_list(tmp_path / "excl.json", [])
    )
    gd = tmp_path / "game"
    gd.mkdir()
    (gd / "game.json").write_text(json.dumps({"game_id": GAME, "segments": []}))
    clip = gd / "clip.mp4"
    with clip.open(
        "wb"
    ) as fh:  # a game-sized clip (the size is set, nothing is written)
        fh.truncate(200 * 1024 * 1024)
    poly = [[1000, 100], [2000, 100], [2000, 600], [1000, 600]]
    HINT = (
        2900.0,
        900.0,
    )  # outside the field: a crop there can only come from the hint
    fld = tmp_path / "far"
    sd = fld / f"{GAME}__s1"
    sd.mkdir(parents=True)
    (sd / "manifest.json").write_text(
        json.dumps(
            {
                "set": sd.name,
                "clip": str(clip),
                "polygon": poly,
                "frames": [
                    {"frame_idx": f, "hint_x": HINT[0], "hint_y": HINT[1]}
                    for f in (10, 20, 30, 40, 50, 58, 59, 60, 70, 80)
                ],
            }
        )
    )
    t = "2026-08-01T09:00:00+00:00"
    rows = [
        {"frame_idx": 10, "action": "ball", "x": 1500.0, "y": 300.0},
        {"frame_idx": 20, "action": "none", "x": None, "y": None},
        {"frame_idx": 30, "action": "obscured", "x": None, "y": None},
        {"frame_idx": 40, "action": "obscured", "x": 1600.0, "y": 350.0},
        {"frame_idx": 50, "action": "out_of_play", "x": None, "y": None},
        # a negative stacks frames f-2..f: 60 has not_visible on 58 and 59, so it is one;
        # 58, 59 and the lone 80 lack theirs (a ball may be visible in an earlier frame)
        {"frame_idx": 58, "action": "not_visible", "x": None, "y": None},
        {"frame_idx": 59, "action": "not_visible", "x": None, "y": None},
        {"frame_idx": 60, "action": "not_visible", "x": None, "y": None},
        {"frame_idx": 70, "action": "ball", "x": None, "y": None},
        {"frame_idx": 80, "action": "not_visible", "x": None, "y": None},
    ]
    (sd / "labels.json").write_text(
        json.dumps([{**r, "source": "human", "submitted_at": t} for r in rows])
    )
    out = tmp_path / "store"
    out.mkdir()
    ex = dd.default_exclusions()
    ex.require_no_entries("flash__2026.01.02_vs_Other_home")
    built = {"summary": {"excluded_targets": ex.summary()}, "items": []}
    (out / "index.json").write_text(json.dumps(built))

    centres = []

    class _Warp:
        shape = (2000, 4000)

        def points(self, pts):
            centres.append(tuple(map(float, pts[0])) if len(pts) == 1 else None)
            return np.asarray(pts, float)

    class _Far(_Warp):
        def points(self, pts):
            got = np.asarray(pts, float)
            # the warp maps the ball to x 1e9: clipped crop window, the point outside it
            return got if len(pts) != 1 else np.asarray([[1e9, got[0][1]]])

    monkeypatch.setattr(hd, "_native_iso_warp", lambda *a, **k: _Warp())
    monkeypatch.setattr(hd, "_far_margin_polygon", lambda p, m: np.asarray(p, float))
    monkeypatch.setattr(
        hd, "_dewarp_mask_gray", lambda *a: np.zeros((2000, 4000), np.uint8)
    )
    monkeypatch.setattr(warped_dataset, "resolve_video_rotation", lambda *a: 0)
    decode_calls = []

    def decode_all(gd_, segs, want, rot, hwaccel=True, strict=False):
        decode_calls.append(strict)
        return ((f, np.zeros((2000, 4000, 3), np.uint8)) for f in sorted(want))

    monkeypatch.setattr(segment_decode, "iter_frames_from_segments", decode_all)
    monkeypatch.setattr(
        segment_decode, "segment_frame_counts", lambda gd_, segs: {"clip": 10**6}
    )
    monkeypatch.setattr(store_versions, "freeze_index", lambda o: (0, "s"))
    # the old CLI appended to a store; it now refuses and points at the store build
    with pytest.raises(SystemExit, match="no longer appends"):
        bhc.main()

    def add():
        bhc.add_human_crops(out, fld, hwaccel=False)

    add()
    idx = json.loads((out / "index.json").read_text())
    tags = sorted(i["file"].rsplit("_", 1)[1] for i in idx["items"])
    frames = sorted(int(i["file"].split("_f")[-1][:6]) for i in idx["items"])
    assert frames == [10, 60] and tags == ["hneg.npy", "hpos.npy"]
    assert HINT not in centres  # no crop is ever placed by a hint
    neg_centre = centres[-1]  # frames are emitted in order: 10 (positive), then 60
    assert bhc.point_in_polygon(*neg_centre, np.asarray(poly, float))
    assert decode_calls == [True]  # a frame that is not decoded fails the set
    rec = idx["human_crops_excluded_targets"][-1]
    assert rec["negative_actions"] == ["not_visible"] and rec["lineage"] == dd.CLEAN
    skipped = {
        "none": 1,
        "obscured": 2,
        "out_of_play": 1,
        "not_visible without the two frames before it": 3,
        "ball without a point": 1,
    }
    assert rec["verdicts_skipped_per_action"] == skipped
    assert not list((out / "crops").glob("*.part*"))  # temporary names all renamed
    # round 8: no store is appended to. Human crops are added once, while it is built
    with pytest.raises(SystemExit, match="added once"):
        add()
    # a round recorded by an older builder (no lineage) is refused by the trainer's check
    old = json.loads(json.dumps(idx))
    for r in old["human_crops_excluded_targets"]:
        r.pop("lineage")
    with pytest.raises(dd.ExcludedTargetError, match="before lineage"):
        dd.require_store_exclusions(old, "store")
    # Codex round 5: an item swapped after its round, then a later append, used to certify
    # the swap with a new digest. The append now checks the store first.
    idx["items"][0] = {**idx["items"][0], "file": "human_other_f000010_hpos.npy"}
    (out / "index.json").write_text(json.dumps(idx))
    with pytest.raises(dd.ExcludedTargetError, match="not the ones its last round"):
        add()

    # a set whose decode fails part-way adds nothing (not the crops made before the error),
    # and the skip is in the round's record, not only in the log
    for f in (out / "crops").glob("*.npy"):
        f.unlink()
    (out / "index.json").write_text(json.dumps(built))

    def dies_after_first(gd_, segs, want, rot, hwaccel=True, strict=False):
        first = sorted(want)
        for f in first[:3]:  # frame 10's band (8, 9, 10): its positive is emitted
            yield f, np.zeros((2000, 4000, 3), np.uint8)
        raise OSError("corrupt segment")

    def ends_short(gd_, segs, want, rot, hwaccel=True, strict=False):
        # a decoder that returns normally without the later frames
        yield from ((f, np.zeros((2000, 4000, 3), np.uint8)) for f in sorted(want)[:3])

    for short in (dies_after_first, ends_short):
        (out / "index.json").write_text(json.dumps(built))
        monkeypatch.setattr(segment_decode, "iter_frames_from_segments", short)
        add()
        idx = json.loads((out / "index.json").read_text())
        rec = idx["human_crops_excluded_targets"][-1]
        assert idx["items"] == [] and not list((out / "crops").glob("*.npy"))
        assert list(rec["sets_failed"]) == [sd.name] and rec["items_added"] == 0
        assert (
            rec["sets_skipped"] == {}
        )  # a failure is not a skip: the build refuses it
        assert (
            rec["verdicts_skipped_per_action"] == {}
        )  # a set that adds nothing counts nothing

    # a set whose verdicts all make no crop by rule is still counted (Codex round 6)
    (out / "index.json").write_text(json.dumps(built))
    none_only = [r for r in rows if r["action"] in ("none", "obscured")]
    (sd / "labels.json").write_text(
        json.dumps([{**r, "source": "human", "submitted_at": t} for r in none_only])
    )
    monkeypatch.setattr(segment_decode, "iter_frames_from_segments", decode_all)
    add()
    rec = json.loads((out / "index.json").read_text())["human_crops_excluded_targets"][
        -1
    ]
    assert rec["items_added"] == 0
    assert rec["verdicts_skipped_per_action"] == {"none": 1, "obscured": 2}
    # a positive whose point falls outside its crop fails its set (never a silent drop)
    (out / "index.json").write_text(json.dumps(built))
    (sd / "labels.json").write_text(
        json.dumps(
            [
                {**r, "source": "human", "submitted_at": t}
                for r in rows
                if r["frame_idx"] == 10
            ]
        )
    )
    monkeypatch.setattr(hd, "_native_iso_warp", lambda *a, **k: _Far())
    add()
    rec = json.loads((out / "index.json").read_text())["human_crops_excluded_targets"][
        -1
    ]
    assert rec["items_added"] == 0 and "outside its crop" in rec["sets_failed"][sd.name]
    monkeypatch.setattr(hd, "_native_iso_warp", lambda *a, **k: _Warp())
    (sd / "labels.json").write_text(
        json.dumps([{**r, "source": "human", "submitted_at": t} for r in rows])
    )
    # a published store is never changed
    (out / "index.json").write_text(json.dumps(built))
    (out / "store_complete.json").write_text("{}")
    with pytest.raises(SystemExit, match="never changed"):
        add()
    (out / "store_complete.json").unlink()

    # a gate game is held out by its canonical ID, whatever its set is named
    from training.cli.detr_arms import GATE_GAMES

    (gd / "game.json").write_text(
        json.dumps({"game_id": GATE_GAMES[1], "segments": []})
    )
    monkeypatch.setattr(segment_decode, "iter_frames_from_segments", decode_all)
    add()
    rec = json.loads((out / "index.json").read_text())["human_crops_excluded_targets"][
        -1
    ]
    assert rec["items_added"] == 0 and "gate game" in rec["sets_skipped"][sd.name]


def test_a_click_with_one_coordinate_is_refused(tmp_path):
    ex = dd.TargetExclusions(_write_list(tmp_path / "e.json", []))
    with pytest.raises(dd.ExcludedTargetError, match="only one coordinate"):
        ex.filter_set_clicks(
            "s",
            GAME,
            [
                {
                    "frame_idx": 1,
                    "action": "not_visible",
                    "x": 12.0,
                    "y": None,
                    **_human(1),
                }
            ],
        )


def test_far_queue_near_selection_runs_with_the_list_applied(
    tmp_path, monkeypatch, capsys
):
    # Review gate round 5 (V2): the list object was overwritten by the set of frames to skip,
    # so --criteria near raised AttributeError at the first person label
    from types import SimpleNamespace

    import training.cli.build_selector_labels as bsl
    import training.world_model.geometry as geo
    from training.cli import build_far_label_queue as bfq

    monkeypatch.setattr(
        dd, "EXCLUDED_TARGETS_PATH", _write_list(tmp_path / "excl.json", [])
    )
    gd = tmp_path / "g"
    gd.mkdir()
    (gd / "game.json").write_text(
        json.dumps(
            {
                "game_id": GAME,
                "field_polygon": [[0, 0], [100, 0], [100, 50], [0, 50]],
                "segments": [{"seg": SEG, "frames": 100, "global_offset": 0}],
                "game_state": HALVES,  # both halves human-set: the builder requires them
            }
        )
    )
    _labels(gd / "ball_labels.jsonl", [_row(f=20, x=40.0)])
    sel = tmp_path / "sel.json"
    sel.write_text(json.dumps({"labels": {"30": [0, 1.0]}}))
    monkeypatch.setattr(bsl, "load_fullgame_candidates", lambda p: ([30], {}, {}))
    monkeypatch.setattr(
        geo, "build_field_geometry", lambda p: SimpleNamespace(valid=True)
    )
    seen = {}

    def _near(ef, cands, labels, geom, near_depth, target, exclude):
        seen["exclude"] = set(exclude)
        return [
            {"frame_idx": 30, "reason": "near", "file": "f000030.jpg", "autocam": False}
        ]

    monkeypatch.setattr(bfq, "select_near_frames", _near)
    monkeypatch.setattr(bfq, "_expand_near_spans", lambda fr, *a, **k: fr)
    monkeypatch.setattr(
        "sys.argv",
        [
            "x",
            "--game-dir",
            str(gd),
            "--out",
            str(tmp_path / "far"),
            "--criteria",
            "near",
            "--fullgame-dir",
            str(tmp_path),
            "--sel-labels",
            str(sel),
            "--analyze",
        ],
    )
    bfq.main()
    # the person's labelled frame (and +-4 around it) is never asked again
    assert set(range(16, 25)) <= seen["exclude"]
    assert "1 chosen" in capsys.readouterr().out


def test_truth_on_a_listed_frame_never_counts_and_points_must_be_finite(
    tmp_path, monkeypatch
):
    # Codex round 5: a person's verdict at another point on a listed frame (Cleveland 4776)
    # passed and counted; a nonfinite point counted as scorable
    from training.cli import render_gate as rg

    monkeypatch.setattr(
        dd,
        "EXCLUDED_TARGETS_PATH",
        _write_list(tmp_path / "e.json", [_ball_entry(f=10, x=100.0, y=200.0)]),
    )
    on_listed = {
        "frame_idx": 1010,
        "action": "ball",
        "x": 500.0,
        "y": 500.0,
        **_human(1),
    }
    ok = {"frame_idx": 1020, "action": "ball", "x": 1.0, "y": 2.0, **_human(2)}
    d = _truth_set(
        tmp_path / "a", [on_listed, ok], frames=(1010, 1020), seg_offset=1000
    )
    rows, rec = rg.load_truth_set(d, GAME, _segs(1000))
    assert [r["frame_idx"] for r in rows] == [1020]
    assert rec["listed_frame_rows_dropped"] == 1 and rec["scorable_rows"] == 1
    # a manifest whose frames have no seg/f cannot apply the rule: refused, never skipped
    with pytest.raises(SystemExit, match="no seg/f"):
        rg.load_truth_set(
            _truth_set(tmp_path / "old", [ok], frames=(1020,), seg_offset=None),
            GAME,
            _segs(1000),
        )
    # Codex round 6: the reader took each segment's offset from the last sampled row, so a
    # row one frame off moved listed frame 1010 off the list. game.json's offsets decide now.
    moved = _truth_set(
        tmp_path / "moved", [on_listed, ok], frames=(1010, 1020), seg_offset=1000
    )
    m = json.loads((moved / "manifest.json").read_text())
    m["frames"][1]["f"] += (
        1  # its own offset would be 999: 1010 maps to local 11, unlisted
    )
    (moved / "manifest.json").write_text(json.dumps(m))
    with pytest.raises(SystemExit, match="disagree with game.json"):
        rg.load_truth_set(moved, GAME, _segs(1000))
    with pytest.raises(SystemExit, match="disagree with game.json"):
        rg.load_truth_set(d, GAME, [{"seg": "other", "global_offset": 0}])
    for i, x in enumerate((float("nan"), float("inf"), "abc")):
        d = _truth_set(
            tmp_path / f"n{i}", [{**ok, "x": x}], frames=(1020,), seg_offset=1000
        )
        with pytest.raises(
            (SystemExit, dd.ExcludedTargetError), match="not a finite number"
        ):
            rg.load_truth_set(d, GAME, _segs(1000))


def test_pool_needs_one_whole_truth_and_passes_only_release_arms_on_every_gate_game(
    tmp_path, monkeypatch
):
    # Codex round 5: two scores with the same label bytes but different manifests pooled; an
    # old record with no scorable_rows pooled; an information-only arm or one game printed PASS
    from training.cli import render_gate as rg
    from training.cli.detr_arms import GATE_GAMES

    monkeypatch.setattr(
        dd, "EXCLUDED_TARGETS_PATH", _write_list(tmp_path / "e.json", [])
    )
    ok = {"frame_idx": 100, "action": "ball", "x": 1.0, "y": 2.0, **_human(1)}
    _, rec = rg.load_truth_set(_truth_set(tmp_path / "d", [ok]), GAME, _segs())
    s = {"model": "B_selB", "game_id": GAME, "scored": 1, "truth": rec}
    other_manifest = {**rec, "truth_manifest_sha256": "0" * 64}
    old = {k: v for k, v in rec.items() if k not in ("lineage", "scorable_rows")}
    for bad, match in (
        (
            [("a", s), ("b", {**s, "model": "A_selA", "truth": other_manifest})],
            "another truth",
        ),
        ([("a", {**s, "truth": old})], "before lineage"),
    ):
        with pytest.raises(SystemExit, match=match):
            rg.require_poolable(bad)
    every = set(GATE_GAMES)
    assert rg.pool_verdict("B_selB", every, 0.95) == "PASS"
    # A_selA is information-only until A is retrained (DECISIONS, round-12 block, 2026-12-06):
    # even a share above 0.90 is no PASS
    assert rg.pool_verdict("A_selA", every, 0.99).startswith("information only")
    assert rg.pool_verdict("champion", every, 0.99).startswith("information only")
    assert rg.pool_verdict("B_selB", {GATE_GAMES[0]}, 0.99).startswith(
        "information only"
    )
    with pytest.raises(SystemExit, match="not named exactly"):
        rg.pool_verdict("b_selB_v1", every, 0.99)


def test_a_release_arm_is_scored_only_on_the_complete_200_frame_sample(
    tmp_path, monkeypatch
):
    """DECISIONS 2026-12-04: 200 frames per game, not-visible and out-of-play reported and not
    scored. Codex round 4 (4): requiring 200 SCORABLE rows meant a sample with any not-visible
    verdict could never be scored. The rule is now the code's: the 200-frame sample with a
    verdict on every frame; --min-labels (the caller's) applies to information arms only
    (Codex exclusion round 6: "--min-labels 1" gave a release arm a 3/3 PASS)."""
    from training.cli import render_gate as rg

    monkeypatch.setattr(
        dd, "EXCLUDED_TARGETS_PATH", _write_list(tmp_path / "e.json", [])
    )
    gj = {
        "game_id": GAME,
        "segments": _segs(),
        "game_state": [
            {"phase": "first_half", "start": [SEG, 1000], "end": [SEG, 40999], "source": "human"},
            {"phase": "second_half", "start": [SEG, 50000], "end": [SEG, 89999], "source": "human"},
        ],
    }  # fmt: skip
    frames = tuple(rg.release_sample_frames(gj))  # the decision's 200 frames (seed 0)
    assert len(frames) == 200 and frames[0] >= 1000

    def row(g, i):
        if i % 10 == 0:  # one in ten not visible
            return {
                "frame_idx": g,
                "action": "not_visible",
                "x": None,
                "y": None,
                **_human(i),
            }
        return {"frame_idx": g, "action": "ball", "x": 1.0, "y": 2.0, **_human(i)}

    full = [row(g, i) for i, g in enumerate(frames)]
    _, rec = rg.load_truth_set(
        _truth_set(tmp_path / "a", full, frames=frames), GAME, _segs(), gj=gj
    )
    assert rec["release_sample"] is True
    assert (rec["sampled_frames"], rec["verdict_frames"], rec["complete"]) == (
        200,
        200,
        True,
    )
    assert (rec["scorable_rows"], rec["not_visible_rows"]) == (180, 20)
    assert rg.release_truth_problem(rec) is None  # scored, though only 180 are scorable
    _, part = rg.load_truth_set(
        _truth_set(tmp_path / "b", full[:199], frames=frames), GAME, _segs(), gj=gj
    )
    assert "199/200" in rg.release_truth_problem(part)
    # round-6 review V2: 199 "none" rows (distractors only, no verdict) and one ball frame
    # were 200 "verdicts"; a none row judges nothing
    nones = [{**r, "action": "none", "x": None, "y": None} for r in full[:199]]
    _, hollow = rg.load_truth_set(
        _truth_set(tmp_path / "n", nones + full[199:], frames=frames),
        GAME,
        _segs(),
        gj=gj,
    )
    assert (hollow["verdict_frames"], hollow["complete"]) == (1, False)
    assert "1/200" in rg.release_truth_problem(hollow)
    # any other 200 frames, complete: not the decision's sample, refused; and a record made
    # without game.json cannot show it is the sample
    other = tuple(range(1000, 1200))
    _, wrong = rg.load_truth_set(
        _truth_set(tmp_path / "w", [row(g, i) for i, g in enumerate(other)], frames=other),
        GAME, _segs(), gj=gj,
    )  # fmt: skip
    assert (wrong["complete"], wrong["release_sample"]) == (True, False)
    assert "not the fixed-seed sample" in rg.release_truth_problem(wrong)
    _, blind = rg.load_truth_set(
        _truth_set(tmp_path / "x", full, frames=frames), GAME, _segs()
    )
    assert "not the fixed-seed sample" in rg.release_truth_problem(blind)
    _, small = rg.load_truth_set(
        _truth_set(tmp_path / "c", full[1:2], frames=frames[1:2]), GAME, _segs()
    )
    assert "a sample of 1 frames, not 200" in rg.release_truth_problem(small)
    from types import SimpleNamespace

    a = SimpleNamespace(model="B_selB_quick", min_labels=1, game_dir=str(tmp_path))
    with pytest.raises(SystemExit, match="not named exactly"):
        rg.cmd_score(a)


def test_pool_refuses_a_score_whose_truth_or_chain_changed_or_that_scored_few_labels(
    tmp_path, monkeypatch
):
    # Codex exclusion round 6 (V2): a score named its model only, with no detector/selector/
    # chain identity, and pool never re-read the truth: a score over replaced artifacts or an
    # old truth pooled as current
    from training.cli import gate_verdict as gv
    from training.cli import render_gate as rg

    monkeypatch.setattr(
        dd, "EXCLUDED_TARGETS_PATH", _write_list(tmp_path / "e.json", [])
    )
    ok = {"frame_idx": 100, "action": "ball", "x": 1.0, "y": 2.0, **_human(1)}
    truth = _truth_set(tmp_path / "t", [ok])
    gd = tmp_path / "game"
    gd.mkdir()
    (gd / "game.json").write_text(json.dumps({"game_id": GAME, "segments": _segs()}))
    gj = json.loads((gd / "game.json").read_text())
    m = json.loads((truth / "manifest.json").read_text())
    (truth / "manifest.json").write_text(json.dumps({**m, "clip": str(gd)}))
    _, rec = rg.load_truth_set(truth, GAME, _segs(), gj=gj)  # as score records it
    wd = tmp_path / "chain" / "B" / f"{GAME}__h1"
    wd.mkdir(parents=True)
    (wd / "detections.json").write_text(json.dumps({"n_frames": 4, "model": {}}))
    (wd / "trajectory.json").write_text("{}")
    (wd / "camera_path.json").write_text("cam")
    (wd / "gate_clip.json").write_text(json.dumps({"g_offset": 0}))
    # a game is scored on its two named halves (round-7 review)
    pair = [wd, wd.with_name(f"{GAME}__h2")]
    pair[1].mkdir()
    for f in wd.iterdir():
        (pair[1] / f.name).write_bytes(f.read_bytes())
    for w in pair:
        gv.write_chain_record(
            w,
            {
                "model": "B",
                "selector_path": None,
                "selector_sha256": None,
                "zoom": None,
            },
        )
    s = {
        "model": "B",
        "game_id": GAME,
        "scored": 1,
        "truth": rec,
        "min_labels": 200,
        "game_dir": str(gd),
        "truth_dir": str(truth),
        "work_dirs": [str(w) for w in pair],
        "inputs": gv.score_inputs(truth, pair, gd),
    }
    rg.require_current([("s", s)])  # current: pooled
    unbound = {k: v for k, v in s.items() if k not in ("inputs", "work_dirs")}
    with pytest.raises(SystemExit, match="no truth dir, chain dirs, game dir"):
        rg.require_current([("s", unbound)])
    # Codex round 3 #4: B's chains under another arm's exact name (and fingerprint)
    with pytest.raises(SystemExit, match="were not run for B_heur"):
        rg.require_current([("s", {**s, "model": "B_heur"})])
    # Codex round 3 #4: the clip offset that maps truth frames to the chain changed
    (wd / "gate_clip.json").write_text(json.dumps({"g_offset": 40}))
    with pytest.raises(SystemExit, match="chain inputs changed"):
        rg.require_current([("s", s)])
    (wd / "gate_clip.json").write_text(json.dumps({"g_offset": 0}))
    rg.require_current([("s", s)])
    # a release arm on fewer than the release minimum of labels (this set has one)
    wd2 = tmp_path / "chain" / "B_selB" / f"{GAME}__h1"
    wd2.mkdir(parents=True)
    for f in (
        "detections.json",
        "trajectory.json",
        "camera_path.json",
        "gate_clip.json",
    ):
        (wd2 / f).write_bytes((wd / f).read_bytes())
    pair2 = [wd2, wd2.with_name(f"{GAME}__h2")]
    pair2[1].mkdir()
    for f in wd2.iterdir():
        (pair2[1] / f.name).write_bytes(f.read_bytes())
    # a release arm's chain names its published selector, under the current exclusion list
    pub = tmp_path / "selector_humanonly_B.npz"
    pub.write_bytes(b"sel")
    pub.with_suffix(".complete.json").write_text(
        json.dumps(
            {
                "selector_sha256": gv.sha256_file(pub),
                "excluded_targets_sha256": gv._exclusions_sha256(),
            }
        )
    )
    for w in pair2:
        gv.write_chain_record(
            w,
            {
                "model": "B_selB",
                "selector_path": str(pub),
                "selector_sha256": gv.sha256_file(pub),
                "selector_source": str(pub),
                "zoom": None,
            },
        )
    rel = {
        **s,
        "model": "B_selB",
        "work_dirs": [str(w) for w in pair2],
        "inputs": gv.score_inputs(truth, pair2, gd),
    }
    with pytest.raises(SystemExit, match="a sample of 2 frames, not 200"):
        rg.require_current([("s", rel)])
    # the chain's camera path replaced after scoring
    (wd / "camera_path.json").write_text("cam2")
    with pytest.raises(SystemExit, match="chain inputs changed"):
        rg.require_current([("s", s)])
    (wd / "camera_path.json").write_text("cam")
    rg.require_current([("s", s)])
    # a person relabels: the truth read now is not the one the score carries
    (truth / "labels.json").write_text(json.dumps([{**ok, "x": 5.0}]))
    with pytest.raises(SystemExit, match="truth set changed"):
        rg.require_current([("s", s)])
    # pool runs the check (an unbound score file is refused, not pooled)
    f = tmp_path / "score.json"
    f.write_text(json.dumps({**unbound, "counts": {"in": 1}}))
    from types import SimpleNamespace

    with pytest.raises(SystemExit, match="no truth dir"):
        rg.cmd_pool(SimpleNamespace(scores=[str(f)]))


def test_score_refuses_chains_of_another_arm_and_scores_the_zoom_arms():
    """Codex round 3 #4 and #7: cmd_score never matched the chain's own model to --model, and
    release_arm refused 014c's zoom arms (B_selB_z100/110/120) as near-miss names."""
    from training.cli import render_gate as rg

    ins = {"halves": {"h1": {"chain_model": "B_heur"}, "h2": {"chain_model": "B_selB"}}}
    with pytest.raises(SystemExit, match="were not run for B_selB"):
        rg.require_chains_of("B_selB", ins)
    rg.require_chains_of("B_heur", {"halves": {"h1": {"chain_model": "B_heur"}}})
    for z in ("B_selB_z100", "B_selB_z110", "B_selB_z120"):
        assert rg.release_arm(z) is False
    with pytest.raises(SystemExit, match="not named exactly"):
        rg.release_arm("B_selB_z130")


def test_scorers_refuse_a_benchmark_with_nothing_to_score_and_replay_writes_its_report(
    tmp_path, monkeypatch
):
    # Codex round 5: an empty or none-only benchmark was accepted without the opt-out, and
    # replay's --out spread a list into a dict and crashed before writing
    from training.cli import build_viewport_benchmark as bvb
    from training.cli import replay_fullgame as rf

    monkeypatch.setattr(
        dd, "EXCLUDED_TARGETS_PATH", _write_list(tmp_path / "excl.json", [])
    )
    gd = tmp_path / "g"
    gd.mkdir()
    bench = gd / "viewport_benchmark.jsonl"
    with pytest.raises(SystemExit, match="pass --no-score"):
        bvb.scoring_benchmark(bench, gd, opt_out=False, flag="--no-score")
    assert bvb.scoring_benchmark(bench, gd, opt_out=True, flag="--no-score") is None
    monkeypatch.setattr(bvb, "read_benchmark", lambda b, g: [{"g": 5, "tier": "none"}])
    bench.write_text("x")
    with pytest.raises(SystemExit, match="no scorable row"):
        bvb.scoring_benchmark(bench, gd, opt_out=False, flag="--no-benchmark")
    monkeypatch.setattr(bvb, "read_benchmark", lambda b, g: [{"g": 5, "tier": "human"}])
    assert set(bvb.scoring_benchmark(bench, gd, opt_out=False, flag="x")) == {5}
    ex = dd.default_exclusions()
    ex.require_no_entries(GAME)
    out = tmp_path / "r.json"
    rf.write_report(out, [{"phys": 1}], ex)
    got = json.loads(out.read_text())
    assert got["rows"] == [{"phys": 1}] and got["excluded_targets"]["sha256"]


def test_a_withdrawn_row_sets_no_stratum(tmp_path, monkeypatch):
    # Codex round 5: compose_verdict's strata came from raw rows, a listed one included
    from training.experiments import compose_verdict as cv

    monkeypatch.setattr(
        dd,
        "EXCLUDED_TARGETS_PATH",
        _write_list(tmp_path / "e.json", [_ball_entry(f=10)]),
    )
    gd = tmp_path / "g"
    gd.mkdir()
    (gd / "game.json").write_text(
        json.dumps(
            {
                "game_id": GAME,
                "segments": [{"seg": SEG, "frames": 100, "global_offset": 0}],
            }
        )
    )
    _labels(
        gd / "ball_labels.jsonl",
        [{**_row(f=10), "set": "x__hard"}, {**_row(f=20, x=400.0), "set": "x__hard"}],
    )
    assert cv._load_strata(gd) == {20: "HARD"}


def test_bench_accuracy_records_the_exclusion_list_its_truth_went_through(
    tmp_path, monkeypatch, capsys
):
    # Codex round 6: tile_runtime_bench acc checked the frames' record, then dropped it from
    # both its JSON result and the printed score
    from types import SimpleNamespace

    import numpy as np

    from training.cli import tile_runtime_bench as trb

    monkeypatch.setattr(
        dd, "EXCLUDED_TARGETS_PATH", _write_list(tmp_path / "e.json", [])
    )
    ex = dd.default_exclusions()
    ex.require_no_entries(GAME)
    rec = ex.summary()
    fd = tmp_path / "frames"
    fd.mkdir()
    meta = {"polygon": [], "frames": {"5": [1, 2]}, "excluded_targets": rec}
    (fd / "meta.json").write_text(json.dumps(meta))

    class _Req:
        def infer(self, d):
            return {0: None, 1: None}

    class _CM:
        outputs = [0, 1]

        def create_infer_request(self):
            return _Req()

    monkeypatch.setattr(trb, "origins", lambda a, p: ((0, 0, 8, 8), [(0, 0)]))
    monkeypatch.setattr(trb, "compile_b", lambda *a: (_CM(), 1, None, 0))
    monkeypatch.setattr(trb.cv2, "imread", lambda p: np.zeros((8, 8, 3), np.uint8))
    monkeypatch.setattr(trb, "tile_blobs", lambda *a: [np.zeros((1,))])
    monkeypatch.setattr(trb, "rows_from", lambda *a: [])
    monkeypatch.setattr(trb, "merge", lambda rows, r, k: [])
    monkeypatch.setattr(trb, "score", lambda res, frames: {"hit": 0})
    out = tmp_path / "acc.json"
    a = SimpleNamespace(
        frames=str(fd),
        model="m",
        device="CPU",
        prec="f32",
        tile=8,
        ppp=1,
        n=1,
        out=str(out),
    )
    trb.cmd_acc(a)
    assert json.loads(out.read_text())["excluded_targets"] == rec
    assert (
        json.loads(capsys.readouterr().out.strip().splitlines()[-1])["excluded_targets"]
        == rec
    )


def test_scorer_reads_truth_as_score_does_and_retries_a_failure_once_the_truth_changes(
    tmp_path, monkeypatch
):
    """Codex round 3 #7: gate_score launched a score at 200 LABELLED frames (199 balls and one
    not-visible), score refused it below 200 SCORABLE rows, and the .failed marker parked the
    game for good. The scorer now counts scorable rows as score reads them, and a person's new
    label re-opens a failed game."""
    from training.cli import render_gate as rg

    monkeypatch.setattr(
        dd, "EXCLUDED_TARGETS_PATH", _write_list(tmp_path / "e.json", [])
    )
    src = (Path(rg.__file__).parents[1] / "gate" / "gate_score.py").read_text(
        encoding="utf-8"
    )
    gate = (
        'GATE = Path(r"G:' + chr(92).join(["", "pipeline_work", "test", "gate"]) + '")'
    )
    assert src.count(gate) == 1
    src = src.replace(gate, f"GATE = Path(r{str(tmp_path / 'gate')!r})")
    ns = {
        "__name__": "gate_score_defs",
        "__file__": str(Path(rg.__file__).parents[1] / "gate" / "gate_score.py"),
    }
    exec(compile(src.split("\ndone = {}")[0], "gate_score.py", "exec"), ns)
    gd = tmp_path / "game"
    gd.mkdir()
    (gd / "game.json").write_text(json.dumps({"game_id": GAME, "segments": _segs()}))
    ok = {"frame_idx": 100, "action": "ball", "x": 1.0, "y": 2.0, **_human(1)}
    nv = {"frame_idx": 200, "action": "not_visible", "x": None, "y": None, **_human(2)}
    truth = _truth_set(tmp_path / "fl", [ok, nv])
    ns["FL"], ns["GDIR"] = truth.parent, {GAME: str(gd)}
    rec = ns["truth_state"](GAME)  # read as score reads it
    assert (rec["verdict_frames"], rec["scorable_rows"], rec["complete"]) == (
        2,
        1,
        True,
    )
    (truth / "labels.json").rename(truth / "labels.json.aside")
    assert ns["truth_state"](GAME) == {}  # no labels yet: wait
    (truth / "labels.json.aside").rename(truth / "labels.json")
    failed = tmp_path / "s.failed"
    chain = {"halves": {"h1": {"camera_path_sha256": "c1"}}}
    marker = {
        "rc": 1,
        "truth_labels_sha256": ns["truth_labels_sha"](GAME),
        "inputs": chain,
    }
    failed.write_text(json.dumps(marker))
    assert (
        ns["parked"](failed, GAME, chain) is True
    )  # same truth and chain: not retried
    # Codex round 4 (7): a chain re-run after the failure, labels unchanged, re-opens it
    assert (
        ns["parked"](failed, GAME, {"halves": {"h1": {"camera_path_sha256": "c2"}}})
        is False
    )
    assert not failed.exists() and list(tmp_path.glob("s.failed.superseded_*"))
    failed.write_text(json.dumps(marker))
    (truth / "labels.json").write_text(json.dumps([ok, {**nv, "frame_idx": 200}, ok]))
    assert ns["parked"](failed, GAME, chain) is False  # new labels: retried
    # the marker records the labels the score STARTED on (a correction saved mid-score is not
    # mistaken for the failed truth): score_one reads them before running render_gate
    src = Path(ns["__file__"]).read_text(encoding="utf-8")
    body = src[src.index("def score_one") :]
    assert body.index("started_on = truth_labels_sha(gid)") < body.index(
        "subprocess.run("
    )


def test_scorer_keeps_the_childs_fingerprint_and_refuses_a_disagreeing_one(
    tmp_path, monkeypatch
):
    """Round-7 review V2: gate_score overwrote the score's own fingerprint with the parent's
    (`rec["inputs"] = cur`), so a child that scored other inputs still published. A score is
    published only when the child's fingerprint is the parent's, and it keeps its own."""
    from types import SimpleNamespace

    from training.cli import render_gate as rg

    src = (Path(rg.__file__).parents[1] / "gate" / "gate_score.py").read_text(
        encoding="utf-8"
    )
    gate = (
        'GATE = Path(r"G:' + chr(92).join(["", "pipeline_work", "test", "gate"]) + '")'
    )
    src = src.replace(gate, f"GATE = Path(r{str(tmp_path / 'gate')!r})")
    ns = {
        "__name__": "gate_score_defs",
        "__file__": str(Path(rg.__file__).parents[1] / "gate" / "gate_score.py"),
    }
    exec(compile(src.split(chr(10) + "done = {}")[0], "gate_score.py", "exec"), ns)
    (tmp_path / "gate").mkdir(exist_ok=True)
    ns["SCORES"].mkdir(parents=True, exist_ok=True)
    cur = {"halves": {"h1": {"camera_path_sha256": "c1"}}}
    child = {}

    def run(args, **k):
        out = Path(args[args.index("--out") + 1])
        out.write_text(
            json.dumps({"model": "B", "game_id": GAME, "inputs": child["inputs"]})
        )
        return SimpleNamespace(returncode=0)

    ns["subprocess"] = SimpleNamespace(run=run, STDOUT=-2)
    ns["truth_labels_sha"] = lambda gid: "l"
    ns["INPUTS_FOR"] = lambda m, g: cur
    ns["GDIR"] = {GAME: str(tmp_path)}
    out = ns["SCORES"] / ns["gv"].score_filename("B", GAME)
    child["inputs"] = {"halves": {"h1": {"camera_path_sha256": "other"}}}
    assert ns["score_one"]("B", GAME, cur) is False and not out.exists()
    lf = ns["GATE"] / "logs" / f"score_B_{GAME}.log"
    lf.write_text("B: in frame 1/1" + chr(10))
    child["inputs"] = cur
    ns["subprocess"] = SimpleNamespace(
        run=lambda args, **k: (lf.write_text("B: in frame 1/1" + chr(10)), run(args))[
            1
        ],
        STDOUT=-2,
    )
    assert ns["score_one"]("B", GAME, cur) is True
    assert json.loads(out.read_text())["inputs"] == cur


def test_stores_are_built_once_into_a_new_directory_and_never_changed(tmp_path):
    # review round 8 (Orchestrator): append mode is gone. A build stages a private directory,
    # publishes it with a completion record, and a published store is never changed.
    from training.data_prep import store_versions as sv

    final = tmp_path / "store"
    staging = sv.staging_for(final)
    (staging / "crops").mkdir()
    (staging / "crops" / "a.npy").write_bytes(b"crop")
    (staging / "index.json").write_text('{"items": [{"file": "a.npy"}]}')
    sv.publish_store(staging, final, {"lineage": dd.CLEAN})
    assert not staging.exists() and (final / sv.STORE_RECORD).is_file()
    assert sv.require_complete_store(final)["lineage"] == dd.CLEAN
    assert sv.resolve_index(final)[1] == 1  # its one version, never a new one
    assert not (final / "index_v2.json").exists()
    with pytest.raises(SystemExit, match="never changed"):
        sv.staging_for(final)
    # a derived store links the published one's crops; the published one stays as it was
    derived = sv.stage_from(final, tmp_path / "mined")
    (derived / "crops" / "b.npy").write_bytes(b"mined")
    (derived / "index.json").write_text(
        '{"items": [{"file": "a.npy"}, {"file": "b.npy"}]}'
    )
    sv.publish_store(derived, tmp_path / "mined", {"lineage": dd.CLEAN})
    assert sv.require_complete_store(final) and not (final / "crops" / "b.npy").exists()
    # a store changed after its build, or one with no record, is never read
    (final / "index.json").write_text('{"items": []}')
    with pytest.raises(SystemExit, match="changed after"):
        sv.require_complete_store(final)
    old = tmp_path / "old"
    old.mkdir()
    (old / "index.json").write_text('{"items": []}')
    with pytest.raises(SystemExit, match="no store_complete.json"):
        sv.require_complete_store(old)
    with pytest.raises(SystemExit, match="no store_complete.json"):
        sv.stage_from(old, tmp_path / "x")
    # a publication that fails leaves nothing half-built behind
    bad = sv.staging_for(tmp_path / "bad")
    with pytest.raises(FileNotFoundError):
        sv.publish_store(bad, tmp_path / "bad", {})  # no index.json
    assert not bad.exists() and not (tmp_path / "bad").exists()
    # the trainer reads only a complete store; the human-crop and mining CLIs build new ones
    src = Path("training/train_v4_heatmap.py").read_text(encoding="utf-8")
    assert "sv.require_complete_store(out, verify_crops=True)" in src
    assert "args.rebuild" not in src
    mine = Path("training/cli/mine_hard_negatives.py").read_text(encoding="utf-8")
    assert "sv.stage_from(" in mine and "index.orig" not in mine
    ref = Path("training/cli/build_reference_label_dataset.py").read_text(
        encoding="utf-8"
    )
    assert "sv.staging_for(args.out)" in ref and "sv.publish_store(" in ref
    # review round 8 (own review): a build asked for human crops refuses to publish when a
    # set failed or none were added; an existing store is used only if built as asked; a
    # mined crop never writes through a link into the store it came from
    assert 'if hc["sets_failed"] or not hc["items_added"]:' in src
    assert 'rec.get("build_args") != build_args' in src
    assert "_hardmine{kept}_{final.name}.npy" in mine
    # a staging that fails part-way is removed
    import os as _os

    real_link = _os.link

    def no_link(*a, **k):
        raise OSError("no links")

    base = tmp_path / "mined"  # published; a directory among its crops cannot be copied
    (base / "crops" / "zz_dir").mkdir()
    try:
        _os.link = no_link
        with pytest.raises(OSError):
            sv.stage_from(base, tmp_path / "half")
    finally:
        _os.link = real_link
    assert not list(tmp_path.glob("half.staging-*"))


def test_a_store_is_bound_to_its_crop_bytes_and_its_verdicts(tmp_path):
    # Review gate, round 8: the completion record hashed only index.json, and derived stores
    # link their base's crops, so a crop changed in place after publication went unseen.
    # Every crop's sha256 is now recorded and checked before training.
    from training.data_prep import store_versions as sv

    final = tmp_path / "store"
    staging = sv.staging_for(final)
    (staging / "crops").mkdir()
    (staging / "crops" / "a.npy").write_bytes(b"crop")
    (staging / "index.json").write_text('{"items": [{"file": "a.npy"}]}')
    sv.publish_store(staging, final, {"lineage": dd.CLEAN})
    crop = final / "crops" / "a.npy"
    assert sv.require_complete_store(final, verify_crops=True)
    crop.write_bytes(b"swapped")
    sv.require_complete_store(final)  # the cheap check reads no crops
    with pytest.raises(SystemExit, match="crop.*changed"):
        sv.require_complete_store(final, verify_crops=True)
    crop.unlink()
    with pytest.raises(SystemExit, match="crop.*changed"):
        sv.require_complete_store(final, verify_crops=True)
    (final / sv.CROP_DIGESTS).write_text("{}")
    with pytest.raises(SystemExit, match="crop digests"):
        sv.require_complete_store(final)
    # the verdicts a store was built from: any corrected label changes the snapshot, so a
    # store built before the correction no longer matches the run (train_v4_heatmap)
    fld = tmp_path / "far_label" / "set1"
    fld.mkdir(parents=True)
    (fld / "labels.json").write_text('[{"frame_idx": 1, "action": "ball"}]')
    (fld / "manifest.json").write_text("{}")
    before = sv.tree_digest(fld.parent)
    (fld / "labels.json").write_text('[{"frame_idx": 1, "action": "not_visible"}]')
    assert sv.tree_digest(fld.parent) != before
    src = Path("training/train_v4_heatmap.py").read_text(encoding="utf-8")
    for needle in (
        '"verdicts_sha256"',
        '"exclusion_list_sha256": dd.default_exclusions().sha256',
        "sv.require_complete_store(out, verify_crops=True)",
        'if rec.get("lineage") != dd.CLEAN:',
    ):
        assert needle in src


def test_truth_set_decodes_on_the_cpu_unless_asked(tmp_path, monkeypatch):
    """``--gpu-decode`` says "hardware decode (default: CPU)", but the code passed
    hwaccel=not gpu_decode, so the default was hardware decode (which fails with no CUDA,
    found by the round-6 rehearsal on a CPU machine)."""
    from types import SimpleNamespace

    from training.cli import render_gate as rg

    gj = {
        "game_id": GAME,
        "segments": [{"seg": SEG, "global_offset": 0, "frames": 1000, "w": 8, "h": 4}],
        "field_polygon": [[0, 0], [1, 0], [1, 1]],
    }
    seen = []
    monkeypatch.setattr(rg, "load_game", lambda d: gj)
    monkeypatch.setattr(rg, "in_play_ranges", lambda g, guard: [(0, 999)])

    def strips(game_dir, gj, out, recs, *, hwaccel):
        out.mkdir(parents=True, exist_ok=True)  # as the real one does
        seen.append(hwaccel)

    monkeypatch.setattr(rg, "_write_strips", strips)
    for gpu, n in ((False, 0), (True, 1)):
        a = SimpleNamespace(game_dir=str(tmp_path), n=5, seed=0, out_root=str(tmp_path / f"o{n}"),
                            priority=0, gpu_decode=gpu)  # fmt: skip
        rg.cmd_truth_set(a)
    assert seen == [False, True]
