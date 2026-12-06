"""Guards for the gate's human-only selector: label-file binding, training allowlist and folds,
release-gate exclusion, exact frame coverage, and the integer recipe rule.

Cases marked OLD reproduce what the code before these guards did, to show each guard closes a
real hole."""

import json
import pickle

import numpy as np
import pytest

from training.cli import selector_guard as sg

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
        "params": {"human_only": True},
        "labels": {"0": [0, 20.0]},
    }
    p.update(kw)
    return p


@pytest.fixture
def dump(tmp_path):
    d = tmp_path / "cands.pkl"
    d.write_bytes(pickle.dumps({"ef": [0], "cands": {0: [(1.0, 2.0, 0.5, 4.0)]}}))
    return d


def test_bound_label_file_passes(dump):
    assert sg.check_label_payload(_payload(dump), dump, human_only=True) == []


def test_stale_label_file_refused(dump):
    p = _payload(dump)
    dump.write_bytes(dump.read_bytes() + b"x")  # dump rebuilt after the labels
    assert any("stale" in x for x in sg.check_label_payload(p, dump, human_only=True))


def test_unbound_or_wrong_label_files_refused(dump):
    legacy = _payload(dump)
    del legacy["dump_sha256"], legacy["game_id"]
    assert len(sg.check_label_payload(legacy, dump, human_only=True)) == 2
    assert sg.check_label_payload(
        _payload(dump, params={"human_only": False}), dump, human_only=True
    )
    assert sg.check_label_payload(_payload(dump, schema="other"), dump, human_only=True)
    assert sg.check_label_payload(_payload(dump, game_id=CHI), dump, human_only=True)


def test_dump_directory_fingerprint(tmp_path):
    d = tmp_path / "fg"
    d.mkdir()
    (d / "meta.json").write_text("{}")
    (d / "part_0.pkl").write_bytes(b"a")
    a = sg.dump_sha256(d)
    (d / "part_0.pkl").write_bytes(b"b")
    assert sg.dump_sha256(d) != a


def _write_pair(tmp_path, gid, payload_kw=None):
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
                "ef": [0, 1],
                "cands": {0: [(1000.0, 900.0, 0.9, 4.0)], 1: []},
                "polygon": poly,
            },
            fh,
        )
    lab = tmp_path / f"labels_{gid}.json"
    p = _payload(dump, game_id=gid, game_dir=f"F:/x/{gid}")
    p.update(payload_kw or {})
    lab.write_text(json.dumps(p))
    return f"{dump};{lab}"


def _run_kill_test(monkeypatch, argv):
    from training.cli import kill_test_selector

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


def test_kill_test_refuses_non_human_labels(tmp_path, monkeypatch):
    pair = _write_pair(tmp_path, ALLOW[0], {"params": {"human_only": False}})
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


def test_coverage_exact_within_span():
    ef = [100, 104, 108, 112]
    assert sg.check_human_coverage(ef, [100, 108], [(0, 1000)]) == []
    assert sg.check_human_coverage(ef, [101], [(0, 1000)]) == [
        101
    ]  # near, not on the grid
    assert (
        sg.check_human_coverage(ef, [50, 200], [(0, 1000)]) == []
    )  # outside the dump span
    assert sg.check_human_coverage(ef, [101], [(0, 50)]) == []  # out of play
    assert sg.check_human_coverage([], [5], []) == [5]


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


def test_rows_without_size():
    assert sg.rows_without_size({0: [(1, 2, 0.5, 3.0)], 1: []}) == 0
    assert sg.rows_without_size({0: [(1, 2, 0.5), (1, 2, 0.5, None)]}) == 2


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


def test_frames_digest_is_a_set_digest():
    assert sg.frames_digest([3, 1, 2]) == sg.frames_digest([1, 2, 3, 3])
    assert sg.frames_digest([1, 2]) != sg.frames_digest([1, 2, 3])


def test_write_json_atomic(tmp_path):
    p = tmp_path / "x.json"
    sg.write_json_atomic(p, {"a": 1})
    assert json.loads(p.read_text()) == {"a": 1}
    assert not (tmp_path / "x.json.tmp").exists()
