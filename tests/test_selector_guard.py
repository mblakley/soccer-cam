"""Guards for the gate's human-only selector: label-file binding, training allowlist and folds,
release-gate exclusion, exact frame coverage, and the integer recipe rule.

Cases marked OLD reproduce what the code before these guards did, to show each guard closes a
real hole."""

import json
import pickle
from pathlib import Path

import numpy as np
import pytest

from training.cli import selector_guard as sg
from training.data_prep import reference_label_dataset as dd

ALLOW = [
    "heat__2026.05.07_vs_Pittsford_Mustangs_away_18.28",
    "heat__2026.05.27_vs_Chili_Vortex_away",
    "heat__2026.05.28_vs_Fairport_away",
    "heat__2026.05.30_vs_Fairport_away",
    "heat__2026.05.30_vs_Western_NY_Flash_away",
    "heat__2026.06.01_vs_Pittsford_Mustangs_away",
    "heat__2026.06.04_vs_Irondequoit_away",
    "heat__2026.06.07_vs_BU15_-_Flaitz_away",
    "heat__2026.06.07_vs_Lakefront_SC_home",
    "flash__2026.03.21_vs_Cuyahoga_Valley_SA_home",
    "flash__2026.05.09_vs_Cleveland_Force_SC_White_home",
    "flash__2026.05.10_vs_Upper_90_FC_home",
]
SPC, NIA, CHI = sg.GATE_GAME_IDS
LABELS = "digest-of-the-current-person-made-labels"


@pytest.fixture(autouse=True)
def _empty_exclusion_list(tmp_path, monkeypatch):
    """Fixture games are synthetic: the real list's entries name segments they lack (which the
    list's drift rule refuses). Tests that need entries write their own (_fake_list)."""
    from training.data_prep import reference_label_dataset as dd

    f = tmp_path / "excluded_targets_empty.json"
    f.write_text(
        json.dumps(
            {"_meta": {"schema": "excluded_targets/1", "match_px": 1.0}, "targets": []}
        )
    )
    monkeypatch.setattr(dd, "EXCLUDED_TARGETS_PATH", f)


def _ex_record():
    """A current, applied exclusion record (what a build writes into params)."""
    from training.data_prep import reference_label_dataset as dd

    return {**dd.default_exclusions().summary(), "applied": True}


def old_held_out(dump_path, game_dir):
    """OLD kill_test_selector guard: tokens only, Spencerport + Irondequoit 06.15."""
    return any(
        t in h.lower()
        for h in (dump_path, game_dir)
        for t in ("spencerport", "2026.06.15")
    )


def old_recipe_pick(kc, nc, kk, nk):
    """OLD b_arm recipe rule: rounded floats, current if the difference is above 0.03."""
    return "current" if round(kc / nc, 4) - round(kk / nk, 4) > 0.03 else "window_ko"


# ---- release-gate games ----------------------------------------------------------------------


@pytest.mark.parametrize(
    "name",
    [
        NIA,
        CHI,
        SPC,
        r"F:\Heat_2012s\2026.07.12 - vs Niagara Falls Soccer Club (away)",
        r"F:\Heat_2012s\2026.07.06 - vs Chili Vortex (away)",
        r"G:\x\cands_heat__2026.07.06_vs_Chili_Vortex_away.pkl",
    ],
)
def test_gate_games_recognised(name):
    assert sg.is_gate_game(name)


def test_old_guard_missed_niagara_and_chili():
    # OLD: the guard let two of the three gate games into a training set
    assert not old_held_out(
        "G:/x/cands.pkl",
        r"F:\Heat_2012s\2026.07.12 - vs Niagara Falls Soccer Club (away)",
    )
    assert not old_held_out(
        "G:/x/cands.pkl", r"F:\Heat_2012s\2026.07.06 - vs Chili Vortex (away)"
    )


def test_kill_test_guard_refuses_all_three_gate_games():
    from training.cli.kill_test_selector import check_not_held_out

    for gid, gdir in (
        (NIA, r"F:\Heat_2012s\2026.07.12 - vs Niagara Falls Soccer Club (away)"),
        (CHI, r"F:\Heat_2012s\2026.07.06 - vs Chili Vortex (away)"),
        (SPC, r"F:\Heat_2012s\2026.05.31 - vs Spencerport gold 2 (away)"),
    ):
        with pytest.raises(SystemExit, match="RELEASE-GATE"):
            check_not_held_out("G:/x/cands.pkl", gdir, gid)


@pytest.mark.parametrize("gid", ALLOW)
def test_training_games_are_not_gate_games(gid):
    # Chili 05.27 is a training game; only Chili 07.06 is a gate game
    assert not sg.is_gate_game(gid)


# ---- allowlist and folds ---------------------------------------------------------------------


def test_full_set_and_every_fold_pass():
    assert sg.check_training_set(ALLOW, ALLOW, None) == []
    for g in ALLOW:
        assert sg.check_training_set([x for x in ALLOW if x != g], ALLOW, g) == []


def test_training_set_must_match_allowlist():
    assert sg.check_training_set(ALLOW[:-1], ALLOW, None)  # missing one
    assert sg.check_training_set(
        [*ALLOW, "heat__2026.06.20_vs_Other_home"], ALLOW, None
    )  # extra
    assert sg.check_training_set([*ALLOW[:-1], ALLOW[0]], ALLOW, None)  # duplicate
    assert sg.check_training_set(
        ALLOW, ALLOW, ALLOW[0]
    )  # fold that still holds its hold-out
    assert sg.check_training_set(ALLOW[1:], ALLOW, "heat__2026.06.20_vs_Other_home")
    assert sg.check_training_set(ALLOW[2:], ALLOW, ALLOW[0])  # 10/2 is not a fold


def test_gate_game_in_allowlist_or_set_refused():
    assert sg.check_allowlist([*ALLOW[:-1], NIA], expected_size=12)
    assert sg.check_training_set([*ALLOW, CHI], [*ALLOW, CHI], None)
    assert sg.check_allowlist(ALLOW[:-1], expected_size=12)


# ---- label files bound to their dumps ---------------------------------------------------------


def _payload(dump, **kw):
    p = {
        "schema": "selector_labels/1",
        "game_id": ALLOW[0],
        "game_dir": r"F:\Heat_2012s\2026.05.07 - vs Pittsford Mustangs (away)",
        "dump": str(dump),
        "dump_sha256": sg.dump_sha256(dump),
        "params": {
            "human_only": True,
            "provenance": dd.CLEAN,
            "gold_tol": 0,
            "excluded_targets": _ex_record(),
        },
        "labels": {"0": [0, 20.0]},
        "human_labels_sha256": LABELS,
        # the clean-labels layer's record of the human truth (its check is stood in for in
        # _run_kill_test; the trainer records it)
        "human_truth": {"sha256": "t"},
    }
    p.update(kw)
    return p


@pytest.fixture
def dump(tmp_path):
    d = tmp_path / "cands.pkl"
    d.write_bytes(
        pickle.dumps(
            {"game_id": ALLOW[0], "ef": [0], "cands": {0: [(1.0, 2.0, 0.5, 4.0)]}}
        )
    )
    return d


def _check(payload, dump, gid=ALLOW[0], labels=LABELS):
    return sg.check_label_payload(
        payload,
        dump,
        human_only=True,
        dump_game_id=gid,
        labels_digest=labels,
    )


def test_label_file_stale_after_a_label_edit(dump):
    """A person edits the game's labels after the build: the label file no longer stands for
    them (old code: no binding to ball_labels.jsonl, so it passed)."""
    assert any(
        "labels changed" in x for x in _check(_payload(dump), dump, labels="edited")
    )


def test_label_check_needs_the_current_labels_and_list(dump):
    probs = sg.check_label_payload(
        _payload(dump), dump, human_only=True, dump_game_id=ALLOW[0]
    )
    assert len([x for x in probs if "not given" in x]) == 1


def test_bound_label_file_passes(dump):
    assert _check(_payload(dump), dump) == []


def test_stale_label_file_refused(dump):
    p = _payload(dump)
    dump.write_bytes(dump.read_bytes() + b"x")  # dump rebuilt after the labels
    assert any("stale" in x for x in _check(p, dump))


def test_unbound_or_wrong_label_files_refused(dump):
    legacy = _payload(dump)
    del legacy["dump_sha256"], legacy["game_id"]
    assert (
        len(_check(legacy, dump)) == 3
    )  # no id, no hash, and so no match with the dump's game
    assert _check(_payload(dump, params={"human_only": False}), dump)
    assert _check(_payload(dump, schema="other"), dump)
    assert _check(_payload(dump, game_id=CHI), dump)


def test_label_file_for_another_training_game_refused(dump):
    # a valid hash, but the label file claims a different (non-gate) game than the dump holds
    probs = _check(_payload(dump, game_id=ALLOW[1]), dump)
    assert any("its dump is" in p for p in probs)
    # and a dump that names no game cannot be checked at all
    assert any("names no game" in p for p in _check(_payload(dump), dump, gid=None))


def test_dump_of_a_gate_game_refused_whatever_the_label_file_claims(dump):
    assert any("gate game" in p for p in _check(_payload(dump), dump, gid=NIA))


def test_label_file_built_against_another_exclusion_list_refused(dump):
    for rec in (
        {**_ex_record(), "sha256": "an older list"},
        {**_ex_record(), "applied": False},
        None,
    ):
        p = _payload(dump, params={"human_only": True, "excluded_targets": rec})
        assert any("excluded-targets list" in x for x in _check(p, dump)), rec


def test_label_file_with_no_labels_refused(dump):
    assert any(
        "no labelled frames" in p for p in _check(_payload(dump, labels={}), dump)
    )


def test_read_dump_hashes_the_bytes_it_loads(dump, tmp_path):
    d, h = sg.read_dump(dump)
    assert d["game_id"] == ALLOW[0] and h == sg.sha256_file(dump)
    with pytest.raises(SystemExit, match="directory"):
        sg.read_dump(tmp_path)


def test_dump_directory_fingerprint(tmp_path):
    d = tmp_path / "fg"
    d.mkdir()
    (d / "meta.json").write_text("{}")
    (d / "part_0.pkl").write_bytes(b"a")
    a = sg.dump_sha256(d)
    (d / "part_0.pkl").write_bytes(b"b")
    assert sg.dump_sha256(d) != a


def _write_pair(tmp_path, gid, payload_kw=None, dump_record=True):
    """A loadable dump + a bound label file for kill_test_selector's CLI."""
    poly = np.concatenate(
        [
            np.column_stack([np.linspace(100.0, 1900.0, 5), np.full(5, 1000.0)]),
            np.column_stack([np.linspace(1600.0, 400.0, 5), np.full(5, 200.0)]),
        ]
    ).tolist()
    dump = tmp_path / f"cands_{gid}.pkl"
    with open(dump, "wb") as fh:
        pickle.dump(
            {
                "game_id": gid,
                "ef": [0, 1],
                "cands": {0: [(1000.0, 900.0, 0.9, 4.0)], 1: []},
                "polygon": poly,
                **({"excluded_targets": _ex_record()} if dump_record else {}),
            },
            fh,
        )
    lab = tmp_path / f"labels_{gid}.json"
    p = _payload(dump, game_id=gid, game_dir=f"F:/x/{gid}")
    p.update(payload_kw or {})
    lab.write_text(json.dumps(p))
    return f"{dump};{lab}"


def _run_kill_test(monkeypatch, argv, labels=LABELS):
    from training.cli import kill_test_selector

    # the games' current person-made labels (their digest; the label files record LABELS)
    monkeypatch.setattr(sg, "current_human_labels_digest", lambda game_dir: labels)
    # the clean-labels layer's own pair checks (game.json identity, human truth, dump digest
    # and held-out record; tested in test_excluded_targets) are stood in for here, so these
    # tests reach the gate's human-only checks they are about. The fixtures' game dirs are
    # F:/x/<game id>.
    monkeypatch.setattr(kill_test_selector, "game_id_of", lambda gd: Path(gd).name)
    monkeypatch.setattr(kill_test_selector, "require_same_human_truth", lambda *a: None)
    monkeypatch.setattr(kill_test_selector, "require_same_game_json", lambda *a: None)
    monkeypatch.setattr(
        kill_test_selector,
        "read_training_dump",
        lambda path, payload: sg.read_dump(path),
    )
    monkeypatch.setattr("sys.argv", ["kill_test_selector", *argv])
    kill_test_selector.main()


def test_kill_test_refuses_stale_label_file(tmp_path, monkeypatch):
    pair = _write_pair(tmp_path, ALLOW[0])
    dump = pair.split(";")[0]
    with open(dump, "ab") as fh:
        fh.write(b"\0")
    with pytest.raises(SystemExit, match="REFUSED.*stale"):
        _run_kill_test(
            monkeypatch, ["--train", pair, "--eval", dump, "--require-human-only"]
        )


def test_kill_test_refuses_mismatched_game_or_empty_labels(tmp_path, monkeypatch):
    pair = _write_pair(tmp_path, ALLOW[0], {"game_id": ALLOW[1]})
    # labels recording another game than their dump's and game dir's: refused (the clean-labels
    # layer's game.json identity check now fires first, before the gate's own dump check)
    with pytest.raises(
        SystemExit, match="REFUSED.*its dump is|game.json is not the recorded game"
    ):
        _run_kill_test(
            monkeypatch,
            ["--train", pair, "--eval", pair.split(";")[0], "--require-human-only"],
        )
    pair = _write_pair(tmp_path, ALLOW[2], {"labels": {}})
    with pytest.raises(SystemExit, match="REFUSED.*no labelled frames"):
        _run_kill_test(
            monkeypatch,
            ["--train", pair, "--eval", pair.split(";")[0], "--require-human-only"],
        )


def test_kill_test_refuses_labels_edited_since_the_build(tmp_path, monkeypatch):
    pair = _write_pair(tmp_path, ALLOW[0])
    with pytest.raises(SystemExit, match="REFUSED.*labels changed"):
        _run_kill_test(
            monkeypatch,
            ["--train", pair, "--eval", pair.split(";")[0], "--require-human-only"],
            labels="edited",
        )


def test_kill_test_refuses_a_label_file_built_against_another_exclusion_list(
    tmp_path, monkeypatch
):
    pair = _write_pair(
        tmp_path,
        ALLOW[0],
        {
            "params": {
                "human_only": True,
                "provenance": dd.CLEAN,
                "gold_tol": 0,
                "excluded_targets": {**_ex_record(), "sha256": "old"},
            }
        },
    )
    with pytest.raises(SystemExit, match="exclusion list"):
        _run_kill_test(
            monkeypatch,
            ["--train", pair, "--eval", pair.split(";")[0], "--require-human-only"],
        )


def test_kill_test_refuses_an_allowlist_other_than_the_twelve(tmp_path, monkeypatch):
    """Old code: any allowlist size passed (3 games -> a 2/1 'fold')."""
    allow = tmp_path / "allow.json"
    allow.write_text(json.dumps({"games": ALLOW[:3]}))
    pairs = [_write_pair(tmp_path, g) for g in ALLOW[1:3]]
    with pytest.raises(SystemExit, match="REFUSED training set.*12-game"):
        _run_kill_test(
            monkeypatch,
            [
                "--train",
                *pairs,
                "--eval",
                pairs[0].split(";")[0],
                "--require-human-only",
                "--allowlist",
                str(allow),
                "--exclude-game",
                ALLOW[0],
            ],
        )


def test_kill_test_refuses_non_human_labels(tmp_path, monkeypatch):
    pair = _write_pair(
        tmp_path,
        ALLOW[0],
        # says CLEAN but is not human-only: the arm guard still refuses it
        {
            "params": {
                "human_only": False,
                "provenance": dd.CLEAN,
                "gold_tol": 0,
                "excluded_targets": _ex_record(),
            }
        },
    )
    with pytest.raises(SystemExit, match="REFUSED.*human_only"):
        _run_kill_test(
            monkeypatch,
            ["--train", pair, "--eval", pair.split(";")[0], "--require-human-only"],
        )


def test_kill_test_refuses_a_wrong_fold(tmp_path, monkeypatch):
    allow = tmp_path / "allow.json"
    allow.write_text(json.dumps({"games": ALLOW}))
    # the fold for ALLOW[0] must train on the other 11; give it 10
    pairs = [_write_pair(tmp_path, g) for g in ALLOW[2:]]
    with pytest.raises(SystemExit, match="REFUSED training set"):
        _run_kill_test(
            monkeypatch,
            [
                "--train",
                *pairs,
                "--eval",
                pairs[0].split(";")[0],
                "--require-human-only",
                "--allowlist",
                str(allow),
                "--exclude-game",
                ALLOW[0],
            ],
        )


def test_kill_test_allowlist_needs_human_only():
    import subprocess
    import sys

    r = subprocess.run(
        [
            sys.executable,
            "-m",
            "training.cli.kill_test_selector",
            "--train",
            "a;b",
            "--eval",
            "c",
            "--allowlist",
            "x",
        ],
        capture_output=True,
        text=True,
    )
    assert r.returncode != 0 and "--require-human-only" in (r.stderr + r.stdout)


# ---- exact frame coverage, blob sizes ---------------------------------------------------------


def test_coverage_exact_over_every_in_play_label():
    ef = [100, 104, 108, 112]
    play = [(0, 1000)]
    assert sg.check_human_coverage(ef, [100, 108], [104], play) == []
    assert sg.check_human_coverage(ef, [101], [], play) == [
        101
    ]  # near, not on the grid
    # a not-visible verdict outside the ball labels' span is still a person's label: it must be
    # on the grid too (round 6: 6 such in-play verdicts in 4 of the 12 games)
    assert sg.check_human_coverage(ef, [100, 112], [50, 200], play) == [50, 200]
    assert (
        sg.check_human_coverage(ef, [100, 112], [50], [(60, 1000)]) == []
    )  # out of play
    assert sg.check_human_coverage(ef, [100, 112], [106], play) == [106]
    assert sg.check_human_coverage(ef, [101], [], [(0, 50)]) == []  # out of play
    # a truncated dump cannot hide missing labels at its ends (span comes from the labels)
    assert sg.check_human_coverage([100, 104], [100, 104, 108, 112], [110], play) == [
        108,
        110,
        112,
    ]


def test_human_only_labels_do_not_snap_to_a_nearby_frame():
    from tests.test_selector_kill_test import _geom
    from training.cli.build_selector_labels import snap_reference_model_to_candidates

    geom = _geom()
    ef = [0, 8, 16]
    cands = {g: [(1000.0, 900.0, 0.9, 4.0)] for g in ef}
    human = {10: (1000.0, 900.0)}  # 2 frames from grid frame 8
    old, _ = snap_reference_model_to_candidates(ef, cands, {}, human, set(), geom, [])
    new, _ = snap_reference_model_to_candidates(
        ef, cands, {}, human, set(), geom, [], gold_tol=0
    )
    assert old == {1: (0, 20.0)}  # OLD: the label moved to frame 8
    assert new == {}


# ---- recipe rule on integer counts ------------------------------------------------------------


def test_exact_tie_goes_to_the_knockout():
    # 50/100 vs 47/100 is a difference of exactly 0.03: not MORE than 0.03, so the knockout
    assert not sg.strictly_better(50, 100, 47, 100)
    # OLD: the rounded float difference 0.030000000000000027 picked the current recipe
    assert old_recipe_pick(50, 100, 47, 100) == "current"


def test_strictly_better_edges():
    assert sg.strictly_better(51, 100, 47, 100)
    assert not sg.strictly_better(47, 100, 51, 100)
    assert sg.strictly_better(3001, 10000, 0, 10000)
    assert not sg.strictly_better(300, 10000, 0, 10000)
    with pytest.raises(ValueError):
        sg.strictly_better(1, 0, 1, 1)


def test_label_rows_digest_covers_frames_and_coordinates():
    a = [(3, 1.0, 2.0), (1, 5.0, 6.0)]
    assert sg.label_rows_digest(a) == sg.label_rows_digest(list(reversed(a)))
    assert sg.label_rows_digest(a) != sg.label_rows_digest(a[:1])
    assert sg.label_rows_digest(a) != sg.label_rows_digest(
        [(3, 1.0, 2.5), (1, 5.0, 6.0)]
    )


def test_write_json_atomic(tmp_path):
    p = tmp_path / "x.json"
    sg.write_json_atomic(p, {"a": 1})
    assert json.loads(p.read_text()) == {"a": 1}
    assert not (tmp_path / "x.json.tmp").exists()


# ---- build_selector_labels --human-only end to end --------------------------------------------


def _game(tmp_path, gid, dump_gid, ef, balls=None):
    poly = np.concatenate(
        [
            np.column_stack([np.linspace(100.0, 1900.0, 5), np.full(5, 1000.0)]),
            np.column_stack([np.linspace(1600.0, 400.0, 5), np.full(5, 200.0)]),
        ]
    ).tolist()
    gd = tmp_path / "game"
    gd.mkdir(exist_ok=True)
    (gd / "game.json").write_text(
        json.dumps(
            {
                "game_id": gid,
                "field_polygon": poly,
                "segments": [{"seg": "s0", "global_offset": 0}],
                # both halves human-set: the human-only builder requires them
                "game_state": [
                    {
                        "phase": "first_half",
                        "start": ["s0", 0],
                        "end": ["s0", 499],
                        "source": "human",
                    },
                    {
                        "phase": "second_half",
                        "start": ["s0", 500],
                        "end": ["s0", 99999],
                        "source": "human",
                    },
                ],
            }
        )
    )
    rows = [
        {"seg": "s0", "f": 8, "a": "ball", "p": [1000.0, 900.0], "src": "human"},
        {"seg": "s0", "f": 16, "a": "ball", "p": [1000.0, 900.0], "src": "human"},
        {"seg": "s0", "f": 24, "a": "ball", "p": [1000.0, 900.0], "src": "model"},
    ]
    (gd / "ball_labels.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    dump = tmp_path / "cands.pkl"
    dump.write_bytes(
        pickle.dumps(
            {
                **({"game_id": dump_gid} if dump_gid else {}),
                # every dump a training builder reads carries the current exclusion record
                "excluded_targets": _ex_record(),
                "balls": balls
                if balls is not None
                else {8: (1000.0, 900.0), 16: (1000.0, 900.0)},
                "polygon": poly,
                "ef": ef,
                "cands": {g: [(1000.0, 900.0, 0.9, 4.0)] for g in ef},
            }
        )
    )
    return gd, dump


def _build(monkeypatch, gd, dump, out):
    from training.cli import build_selector_labels

    monkeypatch.setattr(
        "sys.argv",
        [
            "b",
            "--dump",
            str(dump),
            "--game-dir",
            str(gd),
            "--out",
            str(out),
            "--human-only",
        ],
    )
    build_selector_labels.main()


def test_builder_binds_labels_to_the_dump(tmp_path, monkeypatch):
    gd, dump = _game(tmp_path, ALLOW[0], ALLOW[0], [8, 16])
    out = tmp_path / "labels.json"
    _build(monkeypatch, gd, dump, out)
    p = json.loads(out.read_text())
    assert p["game_id"] == ALLOW[0] and p["dump_sha256"] == sg.sha256_file(dump)
    assert p["params"]["human_only"] is True
    assert len(p["labels"]) == 2  # the model-sourced row at frame 24 is not a label
    assert p["human_labels_sha256"] == sg.current_human_labels_digest(gd)
    assert (
        sg.check_label_payload(
            p,
            dump,
            human_only=True,
            dump_game_id=ALLOW[0],
            labels_digest=sg.current_human_labels_digest(gd),
        )
        == []
    )
    # a model-sourced row added later does not change the person-made labels' digest
    with open(gd / "ball_labels.jsonl", "a") as fh:
        fh.write(
            "\n"
            + json.dumps(
                {"seg": "s0", "f": 32, "a": "ball", "p": [1, 2], "src": "model"}
            )
        )
    assert p["human_labels_sha256"] == sg.current_human_labels_digest(gd)
    # a person's edit does
    with open(gd / "ball_labels.jsonl", "a") as fh:
        fh.write(
            "\n"
            + json.dumps(
                {"seg": "s0", "f": 16, "a": "ball", "p": [999.0, 900.0], "src": "human"}
            )
        )
    assert p["human_labels_sha256"] != sg.current_human_labels_digest(gd)


def test_builder_refuses_a_dump_of_another_game(tmp_path, monkeypatch):
    gd, dump = _game(tmp_path, ALLOW[0], ALLOW[1], [8, 16])
    with pytest.raises(SystemExit, match="is of"):
        _build(monkeypatch, gd, dump, tmp_path / "labels.json")


def test_builder_refuses_a_dump_off_the_labelled_frames(tmp_path, monkeypatch):
    gd, dump = _game(tmp_path, ALLOW[0], ALLOW[0], [8, 12])  # frame 16 missing
    with pytest.raises(SystemExit, match="not in the dump"):
        _build(monkeypatch, gd, dump, tmp_path / "labels.json")


def test_builder_refuses_a_dump_that_names_no_game(tmp_path, monkeypatch):
    """Old code bound a dump with no game_id by its GT balls; every current dump names its game."""
    gd, dump = _game(tmp_path, ALLOW[0], None, [8, 16])
    with pytest.raises(SystemExit, match="is of None"):
        _build(monkeypatch, gd, dump, tmp_path / "labels.json")


def test_builder_refuses_a_dump_whose_gt_is_not_the_labels(tmp_path, monkeypatch):
    # names the right game, but its GT balls sit elsewhere (labels edited since, or a mix-up)
    gd, dump = _game(
        tmp_path,
        ALLOW[0],
        ALLOW[0],
        [8, 16],
        balls={8: (500.0, 950.0), 16: (1000.0, 900.0)},
    )
    with pytest.raises(SystemExit, match="GT balls are not"):
        _build(monkeypatch, gd, dump, tmp_path / "labels.json")


def test_dump_identity_is_the_recorded_game_only():
    balls = {8: (1000.0, 900.0)}
    payload = {"game_id": ALLOW[0], "dump_balls_sha256": sg.balls_digest(balls)}
    assert sg.dump_identity({"balls": balls}, payload) is None  # old code: ALLOW[0]
    assert sg.dump_identity({"game_id": ALLOW[3], "balls": balls}, payload) == ALLOW[3]


def test_builder_refuses_a_gate_game(tmp_path, monkeypatch):
    gd, dump = _game(tmp_path, NIA, NIA, [8, 16])
    with pytest.raises(SystemExit, match="release-gate"):
        _build(monkeypatch, gd, dump, tmp_path / "labels.json")


def test_rows_digest_is_exact():
    assert sg.label_rows_digest([(1, 100.0001, 5.0)]) != sg.label_rows_digest(
        [(1, 100.0002, 5.0)]
    )


def test_kill_test_refuses_a_diagnostic_eval_outside_its_training_set(
    tmp_path, monkeypatch
):
    pair = _write_pair(tmp_path, ALLOW[0])
    other = tmp_path / "neutral.pkl"  # e.g. a renamed gate-game dump
    other.write_bytes(pickle.dumps({"game_id": CHI, "ef": [0], "cands": {0: []}}))
    with pytest.raises(SystemExit, match="REFUSED diagnostic eval"):
        _run_kill_test(
            monkeypatch, ["--train", pair, "--eval", str(other), "--require-human-only"]
        )


def _fake_list(tmp_path, monkeypatch, entries):
    from training.data_prep import reference_label_dataset as dd

    f = tmp_path / "excluded_targets.json"
    f.write_text(
        json.dumps(
            {
                "_meta": {"schema": "excluded_targets/1", "match_px": 1.0},
                "targets": entries,
            }
        )
    )
    monkeypatch.setattr(dd, "EXCLUDED_TARGETS_PATH", f)
    return dd


EX24 = {
    "game_id": ALLOW[0],
    "set": "s",
    "seg": "s0",
    "f": 24,
    "a": "ball",
    "src": "human",
    "x": 700.0,
    "y": 950.0,
    "ts": "2026-05-07T19:30:00+00:00",
}


def test_builder_sets_aside_excluded_points_in_an_old_dump(tmp_path, monkeypatch):
    """A dump made before the exclusion list still holds a listed point in its GT: the row is
    dropped from the labels, the listed frame is set aside in the dump's GT, identity is proven
    on the rest, and the label file records the list (sha, per-game counts, applied)."""
    dd = _fake_list(tmp_path, monkeypatch, [EX24])
    gd, dump = _game(
        tmp_path,
        ALLOW[0],
        ALLOW[0],
        [8, 16, 24],
        balls={8: (1000.0, 900.0), 16: (1000.0, 900.0), 24: (700.0, 950.0)},
    )
    with open(gd / "ball_labels.jsonl", "a") as fh:
        fh.write(
            chr(10)
            + json.dumps(
                {"seg": "s0", "f": 24, "a": "ball", "p": [700.0, 950.0], "src": "human"}
            )
        )
    out = tmp_path / "labels.json"
    _build(monkeypatch, gd, dump, out)
    p = json.loads(out.read_text())
    rec = p["params"]["excluded_targets"]
    assert rec["sha256"] == dd.TargetExclusions().sha256 and rec["applied"] is True
    assert rec["per_game"] == {ALLOW[0]: 1}
    assert sorted(int(k) for k in p["labels"]) == [0, 1]  # frames 8, 16; never 24


def test_builder_refuses_when_a_listed_label_is_missing(tmp_path, monkeypatch):
    """The audit's drift rule: a listed row not found in the game's labels stops the build."""
    _fake_list(tmp_path, monkeypatch, [EX24])
    gd, dump = _game(tmp_path, ALLOW[0], ALLOW[0], [8, 16])
    with pytest.raises(SystemExit, match="not found"):
        _build(monkeypatch, gd, dump, tmp_path / "labels.json")


def test_kill_test_refuses_a_training_dump_from_before_the_list(tmp_path, monkeypatch):
    """Old code trained on any bound dump; one without a current exclusion record is refused."""
    pair = _write_pair(tmp_path, ALLOW[0], dump_record=False)
    with pytest.raises(SystemExit, match="exclusion"):
        _run_kill_test(
            monkeypatch,
            ["--train", pair, "--eval", pair.split(";")[0], "--require-human-only"],
        )


def test_builder_fullgame_default_names_the_way_past(tmp_path, monkeypatch):
    from training.cli import build_selector_labels as bsl

    gd, _dump = _game(tmp_path, ALLOW[0], ALLOW[0], [8, 16])
    fg = tmp_path / "fullgame"
    fg.mkdir()
    (fg / "meta.json").write_text("{}")
    # a current dump of this game (the clean-labels layer's checks), so the build reaches the
    # reference-track rule this test is about
    meta = {"ckpt_held_out_games_sha256": dd.held_out_digest(), "game_dir": str(gd)}
    monkeypatch.setattr(
        bsl,
        "load_fullgame_candidates",
        lambda p, gid=None: ([8, 16], {8: [], 16: []}, meta),
    )
    monkeypatch.setattr(
        "sys.argv",
        ["x", "--fullgame-dir", str(fg), "--game-dir", str(gd), "--out",
         str(tmp_path / "o.json")],
    )  # fmt: skip
    with pytest.raises(SystemExit, match="allow-reference-track"):
        bsl.main()


def test_gt_frames_only_dump_holds_every_verdict_in_an_explicit_span():
    """Old code added a not-visible verdict only inside the ball labels' span, so a gate dump
    (explicit span 0..1e9) missed in-play verdicts before the first or after the last ball
    click, and the human-only build could not cover them (6 such verdicts in 4 gate games)."""
    from training.cli.eval_detector import gt_eval_frames

    balls, novis = {100: (1, 1), 200: (2, 2)}, {50, 150, 300}
    assert gt_eval_frames(balls, novis, 100, 200, 0, 10**9, True) == [
        50,
        100,
        150,
        200,
        300,
    ]
    assert gt_eval_frames(balls, novis, 100, 200, 120, None, True) == [
        100,
        150,
        200,
        300,
    ]
    # no explicit span: the GT span, as before
    assert gt_eval_frames(balls, novis, 100, 200, None, None, True) == [100, 150, 200]
    assert gt_eval_frames(balls, novis, 100, 200, 0, 10**9, False) == [100, 200]


@pytest.mark.parametrize(
    "params,why",
    [
        ({"provenance": "CLEAN:prov0"}, "lineage 'CLEAN:prov0'"),
        ({"provenance": None}, "lineage None"),
        ({"gold_tol": 4}, "gold_tol 4"),
    ],
)
def test_a_label_cache_from_another_lineage_is_stale(dump, params, why):
    """Codex round 3 #6: ensure_labels kept a label file from before a lineage bump (it checks
    only bindings), so props passed and the trainer aborted later. It is now stale here and
    rebuilt."""
    p = _payload(dump)
    p["params"] = {**p["params"], **params}
    assert any(why in x for x in _check(p, dump))
    assert _check(_payload(dump), dump) == []


@pytest.mark.parametrize(
    "halves",
    [
        [],  # no halves set
        [
            {
                "phase": "first_half",
                "start": ["s0", 0],
                "end": ["s0", 499],
                "source": "human",
            }
        ],
        [  # a half on a segment this game does not have: the lenient resolver dropped it
            {
                "phase": "first_half",
                "start": ["s0", 0],
                "end": ["s0", 499],
                "source": "human",
            },
            {
                "phase": "second_half",
                "start": ["sX", 0],
                "end": ["sX", 9],
                "source": "human",
            },
        ],
    ],
)
def test_human_only_builder_refuses_halves_that_do_not_both_resolve(
    tmp_path, monkeypatch, halves
):
    """Codex round 3 #8: the builder's lenient phase resolver silently lost a half on an
    unknown segment, or kept every frame when neither half resolved."""
    gd, dump = _game(tmp_path, ALLOW[0], ALLOW[0], [8, 16])
    gj = json.loads((gd / "game.json").read_text())
    (gd / "game.json").write_text(json.dumps({**gj, "game_state": halves}))
    with pytest.raises(SystemExit, match="halves|resolve"):
        _build(monkeypatch, gd, dump, tmp_path / "labels.json")


def test_selector_dumps_take_only_in_play_verdicts():
    """Codex round 3 #8: the explicit 0..1e9 span put warm-up, halftime and post-game verdicts
    on the grid, where they feed neighbouring in-play frames' window features."""
    from training.cli.eval_detector import gt_eval_frames

    balls, novis = {100: (1, 1), 200: (2, 2)}, {50, 150, 300, 450}
    play = [(40, 260), (400, 500)]
    assert gt_eval_frames(balls, novis, 100, 200, 0, 10**9, True, play) == [
        50, 100, 150, 200, 450
    ]  # fmt: skip


def test_selector_grids_hold_no_out_of_play_frame_ball_or_cached():
    """Codex round 4 (8): a halftime ball click survived the in-play filter (it applied to
    not-visible verdicts only), and coverage accepted a cached grid with extra out-of-play
    frames. Both are out of the grid now; a cached grid with one is refused."""
    from training.cli.eval_detector import gt_eval_frames

    play = [(40, 260), (400, 500)]
    balls = {100: (1, 1), 300: (3, 3)}  # 300: a click at halftime
    assert gt_eval_frames(balls, {150}, 100, 300, 0, 10**9, True, play) == [100, 150]
    # without a play filter (no explicit span) every ball frame stays, as before
    assert gt_eval_frames(balls, set(), 100, 300, None, None, False) == [100, 300]
    assert sg.out_of_play_grid([100, 150, 300, 450], play) == [300]
    assert sg.out_of_play_grid([100, 450], play) == []


def test_a_checkpoint_loads_from_the_bytes_that_were_hashed(tmp_path, monkeypatch):
    """A's dump step hashed the checkpoint, then eval_detector loaded the path again: a file
    replaced in between was loaded unchecked. --expect-ckpt-sha reads it once, checks it, and
    torch.load reads those bytes from memory: no copy on disk that could be swapped."""
    import hashlib
    import sys
    import types
    from pathlib import Path

    from training.cli import eval_detector as ed

    heatmap_net = types.ModuleType("training.models.heatmap_net")  # torch-free stand-in
    monkeypatch.setitem(sys.modules, "training.models.heatmap_net", heatmap_net)

    ck = tmp_path / "best.pt"
    ck.write_bytes(b"checkpoint-bytes")
    good = hashlib.sha256(b"checkpoint-bytes").hexdigest()
    seen = []

    def fake_load(path, base=None, device="cpu"):
        seen.append((type(path).__name__, path.read()))
        ck.write_bytes(
            b"replaced after the check"
        )  # the source changes mid-load: harmless
        return "model", {}

    heatmap_net.load_detector_checkpoint = fake_load
    assert ed.load_checked_checkpoint(ck, good) == ("model", {})
    assert seen[0] == ("BytesIO", b"checkpoint-bytes")  # the hashed bytes, from memory
    with pytest.raises(SystemExit, match="not the expected"):
        ed.load_checked_checkpoint(
            ck, good
        )  # now the replaced bytes: refused, not loaded
    assert len(seen) == 1
    assert not list(tmp_path.glob("best.pt.checked-*"))  # nothing written beside it
    src = (Path(ed.__file__).parents[1] / "gate" / "selB_run.py").read_text(
        encoding="utf-8"
    )
    assert '"--expect-ckpt-sha",\n                    ck,' in src
