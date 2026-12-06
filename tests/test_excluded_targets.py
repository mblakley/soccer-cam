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
    # the 150 px row is a different label on that frame: not the listed one
    (balls, _), ex = _load(tmp_path, rows, [_ball_entry(f=10, x=100.0)])
    assert balls == {1010: (150.0, 200.0)}
    assert ex.summary()["total"] == 1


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
        "".join(
            json.dumps({"seg": SEG, "f": f, "x": 50.0 + f, "y": 60.0, "conf": 0.9})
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
        {"frame_idx": 7, "action": "ball", "x": 100.3, "y": 200.0, "source": "human"},
        {"frame_idx": 8, "action": "ball", "x": 400.0, "y": 200.0, "source": "human"},
        {"frame_idx": 9, "action": "not_visible", "x": None, "y": None},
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


_CLICKS = [
    {"frame_idx": 7, "action": "ball", "x": 100.0, "y": 200.0},
    {"frame_idx": 8, "action": "ball", "x": 400.0, "y": 200.0},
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
