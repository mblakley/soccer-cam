"""training/gate/b_arm.py and selB_run.py: run-id staging, the recipe rule on identical frames,
atomic publish, the completion record and verify, and validation of an export's feature mask.

The scripts run on the GPU server; here their paths point into tmp_path and the steps that need
the server (training, tile_policy_sim) are replaced by stubs."""

import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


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


def _load(name):
    spec = importlib.util.spec_from_file_location(
        f"gate_{name}", ROOT / "training" / "gate" / f"{name}.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _meta(jsonl, ck, device="cuda:0", no_hwaccel=True, complete=True):
    """What propose writes beside its proposals: the producer's observed device and weights,
    its args, and the completion digest."""
    jsonl = Path(jsonl)
    meta = {
        "producer": {"device": device, "weights_sha256": ck},
        "args": {"no_hwaccel": no_hwaccel},
        "complete": complete,
        "jsonl_sha256": hashlib.sha256(jsonl.read_bytes()).hexdigest(),
    }
    Path(str(jsonl) + ".meta.json").write_text(json.dumps(meta))


@pytest.fixture
def arm(tmp_path, monkeypatch):
    m = _load("b_arm")
    gate = tmp_path / "gate"
    for k, v in {
        "GATE": gate,
        "OUT": gate / "b_arm",
        "LOG": gate / "b_arm" / "b_arm.log",
        "CKPT": gate / "B_final" / "ckpt.pth",
        "SEL_GATE": gate / "selB" / "selector_humanonly_B.npz",
        "MAP_GATE": gate / "B_cal" / "score_map.json",
        "CHOICE": gate / "b_arm" / "choice.json",
        "COMPLETE": gate / "selB" / "selector_humanonly_B.complete.json",
    }.items():
        monkeypatch.setattr(m, k, v)
    fit = {}
    for gid in m.FIT:
        d = tmp_path / "games" / gid
        d.mkdir(parents=True)
        (d / "game.json").write_text(json.dumps({"game_id": gid}))
        fit[gid] = d
    monkeypatch.setattr(m, "FIT", fit)
    (gate / "B_final").mkdir(parents=True)
    (gate / "B_final" / "ckpt.pth").write_bytes(b"ckpt")
    # the fixture's checkpoint stands in for B's pinned one
    monkeypatch.setattr(m, "B_CKPT_SHA256", hashlib.sha256(b"ckpt").hexdigest())
    (gate / "b_arm").mkdir(parents=True)
    monkeypatch.setattr(
        "video_grouper.inference.ball_selector.load_selector",
        lambda p: SimpleNamespace(keep=np.ones(3, bool)),
    )
    return m


def _stub_choose(arm, monkeypatch, counts, frames=None):
    """counts: {tag: (k, n)} per fold; frames: {tag: digest} (default: all the same)."""
    monkeypatch.setattr(arm, "check_detect_inputs", lambda ck: None)
    monkeypatch.setattr(
        arm,
        "fit_map",
        lambda gids: {"breakpoints": [[0, 0], [1, 1]], "fit_games": list(gids)},
    )
    monkeypatch.setattr(arm, "apply_map", lambda src, dst, m: Path(dst).write_text(""))

    def selb(exclude, npz, eval_gid, knockouts=()):
        Path(npz).write_bytes(f"net {exclude} {list(knockouts)}".encode())

    def inframe(run_dir, gid, cands, selector, tag):
        k, n = counts[tag]
        return k, n, (frames or {}).get(tag, "same")

    monkeypatch.setattr(arm, "selb", selb)
    monkeypatch.setattr(arm, "inframe", inframe)


# per fold; pooled over the two folds: current 48/100 vs knockout 46/100 (0.02 apart)
COUNTS = {
    "Bcal": (40, 50),
    "selB": (24, 50),
    "selBko": (23, 50),
    "Braw": (30, 50),
    "hn4": (35, 60),
}


def test_choose_stages_publishes_and_verifies(arm, monkeypatch):
    # the score-map path, for the round that re-dumps hn4 under the fixed decoder/device
    monkeypatch.setattr(arm, "HN4_ARMS", True)
    _stub_choose(arm, monkeypatch, COUNTS)
    arm.choose()
    runs = list((arm.OUT / "runs").iterdir())
    assert len(runs) == 1
    rec = json.loads(arm.COMPLETE.read_text())
    assert rec["run_id"] == runs[0].name and rec["recipe"] == "window_ko"
    choice = json.loads(arm.CHOICE.read_text())
    assert (
        choice["pooled"]["B_selB"]["k"] == 48
        and choice["pooled"]["B_selB_window_ko"]["k"] == 46
    )
    assert choice["primary"] == "B_selB" and choice["run_id"] == runs[0].name
    assert arm.verify_problems() == []
    assert (
        arm.SEL_GATE.read_bytes()
        == (runs[0] / "selector_humanonly_B_window_ko.npz").read_bytes()
    )
    assert json.loads(arm.MAP_GATE.read_text())["fit_games"] == list(arm.FIT)
    assert not list(arm.SEL_GATE.parent.glob("*.tmp")) and not list(
        arm.MAP_GATE.parent.glob("*.tmp")
    )


def test_recipe_exact_tie_picks_knockout(arm, monkeypatch):
    _stub_choose(arm, monkeypatch, COUNTS)
    # folds 25/50 vs 23/50 and 25/50 vs 24/50 -> pooled 50/100 vs 47/100, exactly 0.03 apart
    seq = iter([(25, 50), (23, 50), (25, 50), (24, 50)])
    base = arm.inframe

    def inframe(run_dir, gid, cands, selector, tag):
        if tag in ("selB", "selBko"):
            k, n = next(seq)
            return k, n, "same"
        return base(run_dir, gid, cands, selector, tag)

    monkeypatch.setattr(arm, "inframe", inframe)
    arm.choose()
    choice = json.loads(arm.CHOICE.read_text())
    assert (
        choice["pooled"]["B_selB"]["k"],
        choice["pooled"]["B_selB_window_ko"]["k"],
    ) == (50, 47)
    assert choice["selB_recipe"] == "window_ko"
    run = Path(json.loads(arm.COMPLETE.read_text())["run_dir"])
    assert (
        arm.SEL_GATE.read_bytes()
        == (run / "selector_humanonly_B_window_ko.npz").read_bytes()
    )


def test_recipe_current_only_when_strictly_more_than_003(arm, monkeypatch):
    _stub_choose(arm, monkeypatch, {**COUNTS, "selB": (30, 50), "selBko": (23, 50)})
    arm.choose()
    run = Path(json.loads(arm.COMPLETE.read_text())["run_dir"])
    assert json.loads(arm.CHOICE.read_text())["selB_recipe"] == "current"
    assert (
        arm.SEL_GATE.read_bytes()
        == (run / "selector_humanonly_B_current.npz").read_bytes()
    )


def test_recipes_on_different_frames_abort(arm, monkeypatch):
    _stub_choose(arm, monkeypatch, COUNTS, frames={"selB": "aaa", "selBko": "bbb"})
    with pytest.raises(SystemExit):
        arm.choose()
    assert not arm.COMPLETE.exists() and not arm.SEL_GATE.exists()


def test_failed_run_publishes_nothing(arm, monkeypatch):
    _stub_choose(arm, monkeypatch, COUNTS)

    def boom(*a, **k):
        raise SystemExit(1)

    monkeypatch.setattr(arm, "selb", boom)
    with pytest.raises(SystemExit):
        arm.choose()
    assert (
        not arm.COMPLETE.exists()
        and not arm.SEL_GATE.exists()
        and not arm.MAP_GATE.exists()
    )


def test_verify_refuses_changed_or_missing_outputs(arm, monkeypatch):
    _stub_choose(arm, monkeypatch, COUNTS)
    arm.choose()
    assert arm.verify_problems() == []
    arm.SEL_GATE.write_bytes(b"something else")
    assert any("does not match" in p for p in arm.verify_problems())
    with pytest.raises(SystemExit) as e:
        arm.verify()
    assert e.value.code == 3


def test_verify_refuses_changed_score_map(arm, monkeypatch):
    monkeypatch.setattr(arm, "HN4_ARMS", True)
    _stub_choose(arm, monkeypatch, COUNTS)
    arm.choose()
    arm.MAP_GATE.write_text("{}")
    assert any("score_map" in p for p in arm.verify_problems())


def test_verify_refuses_changed_checkpoint(arm, monkeypatch):
    _stub_choose(arm, monkeypatch, COUNTS)
    arm.choose()
    arm.CKPT.write_bytes(b"other ckpt")
    assert any("checkpoint" in p for p in arm.verify_problems())


def test_verify_without_record(arm):
    assert arm.verify_problems() == [f"no completion record {arm.COMPLETE}"]


def test_verify_refuses_what_the_product_loader_rejects(arm, monkeypatch):
    _stub_choose(arm, monkeypatch, COUNTS)
    arm.choose()

    def bad(p):
        raise ValueError("bad npz")

    monkeypatch.setattr("video_grouper.inference.ball_selector.load_selector", bad)
    assert any("product loader" in p for p in arm.verify_problems())


def test_published_run_is_one_shot(arm, monkeypatch):
    _stub_choose(arm, monkeypatch, COUNTS)
    arm.choose()
    first = json.loads(arm.COMPLETE.read_text())["run_id"]
    with pytest.raises(SystemExit) as e:
        arm.choose()  # a second choose cannot replace a published run
    assert e.value.code == 3
    assert json.loads(arm.COMPLETE.read_text())["run_id"] == first
    assert not (arm.OUT / "choose.lock").exists()
    # an operator moves the record aside deliberately; the rerun gets its own directory
    arm.COMPLETE.rename(arm.COMPLETE.with_name("moved_aside.json"))
    monkeypatch.setattr(
        arm.time,
        "strftime",
        lambda fmt, *a: "29991231_235959" if "%Y%m%d" in fmt else "t",
    )
    arm.choose()
    second = json.loads(arm.COMPLETE.read_text())["run_id"]
    assert second.startswith("29991231_235959_") and second != first
    assert arm.verify_problems() == []


def test_concurrent_choose_refused_by_the_lock(arm, monkeypatch):
    _stub_choose(arm, monkeypatch, COUNTS)
    (arm.OUT / "choose.lock").write_text("other")
    with pytest.raises(SystemExit) as e:
        arm.choose()
    assert e.value.code == 3
    assert (arm.OUT / "choose.lock").read_text() == "other"  # not ours: left alone
    assert not arm.COMPLETE.exists() and not (arm.OUT / "runs").exists()


def test_failed_run_releases_the_lock(arm, monkeypatch):
    _stub_choose(arm, monkeypatch, COUNTS)
    monkeypatch.setattr(
        arm, "selb", lambda *a, **k: (_ for _ in ()).throw(SystemExit(1))
    )
    with pytest.raises(SystemExit):
        arm.choose()
    assert not (arm.OUT / "choose.lock").exists()


def test_verify_refuses_a_mixed_publication(arm, monkeypatch):
    _stub_choose(arm, monkeypatch, COUNTS)
    arm.choose()
    rec = json.loads(arm.COMPLETE.read_text())
    run = Path(rec["run_dir"])
    # another run's choice.json published over this run's, with the record rewritten to match it
    other = json.loads(arm.CHOICE.read_text())
    other["run_id"] = "20000101_000000_1"
    arm.CHOICE.write_text(json.dumps(other))
    rec["choice_sha256"] = arm.sg.sha256_file(arm.CHOICE)
    arm.COMPLETE.write_text(json.dumps(rec))
    probs = arm.verify_problems()
    assert any("choice.json is run" in p for p in probs)
    assert any(str(run / "choice.json") in p for p in probs)  # the staged copy differs


def test_verify_refuses_a_missing_checkpoint(arm, monkeypatch):
    _stub_choose(arm, monkeypatch, COUNTS)
    arm.choose()
    arm.CKPT.unlink()
    assert any("missing" in p for p in arm.verify_problems())


def test_choose_needs_a_finished_detect(arm, monkeypatch):
    ck = arm.sg.sha256_file(arm.CKPT)
    g = next(iter(arm.FIT))
    for gid in arm.FIT:
        (arm.OUT / f"plan_{gid}.json").write_text(json.dumps({"ranges": [[0, 100]]}))
        (arm.OUT / f"B_{gid}.jsonl").write_text("{}" + chr(10))
        _meta(arm.OUT / f"B_{gid}.jsonl", ck)
        seen, bad = arm.sg.proposals_production(
            arm.OUT / f"B_{gid}.jsonl", "cuda", "software", ck
        )
        assert bad == []
        arm.sg.write_json_atomic(
            arm.OUT / f"B_{gid}.done.json",
            {
                **arm.detect_record(
                    gid, ck, arm.sg.sha256_file(arm.OUT / f"plan_{gid}.json")
                ),
                "jsonl_sha256": arm.sg.sha256_file(arm.OUT / f"B_{gid}.jsonl"),
                **seen,
            },
        )
    arm.check_detect_inputs(ck)  # complete and bound
    (arm.OUT / f"plan_{g}.json").write_text(json.dumps({"ranges": [[0, 200]]}))
    with pytest.raises(SystemExit) as e:
        arm.check_detect_inputs(
            ck
        )  # the plan changed after detect: its proposals don't cover it
    assert e.value.code == 3
    (arm.OUT / f"plan_{g}.json").write_text(json.dumps({"ranges": [[0, 100]]}))
    arm.check_detect_inputs(ck)
    (arm.OUT / f"B_{g}.jsonl").write_text(
        ("{}" + chr(10)) * 2
    )  # changed after detect finished
    with pytest.raises(SystemExit) as e:
        arm.check_detect_inputs(ck)
    assert e.value.code == 3
    (arm.OUT / f"B_{g}.done.json").unlink()  # interrupted detect: no completion record
    with pytest.raises(SystemExit):
        arm.check_detect_inputs(ck)
    with pytest.raises(SystemExit):
        arm.check_detect_inputs("another checkpoint")


def test_fit_game_directory_must_hold_its_game(arm):
    g, d = next(iter(arm.FIT.items()))
    arm.check_fit_games()
    (d / "game.json").write_text(
        json.dumps({"game_id": "heat__2026.07.06_vs_Chili_Vortex_away"})
    )
    with pytest.raises(SystemExit):
        arm.check_fit_games()


def test_inframe_refuses_a_row_for_another_game(arm, monkeypatch, tmp_path):
    g = next(iter(arm.FIT))
    (arm.OUT / f"plan_{g}.json").write_text(json.dumps({"ranges": [[0, 10]]}))
    row = {
        "game": "heat__2026.07.06_vs_Chili_Vortex_away",
        "k_human": 1,
        "n_human": 2,
        "frames_sha256_human": "x",
        "excluded_targets": {
            **__import__("training.data_prep.reference_label_dataset", fromlist=["x"])
            .default_exclusions()
            .summary(),
            "applied": True,
        },
    }
    monkeypatch.setattr(arm, "run", lambda *a, **k: json.dumps(row))
    monkeypatch.setattr(arm, "clips", lambda *a: [])
    x = tmp_path / "x.jsonl"
    x.write_text("{}")
    with pytest.raises(SystemExit):
        arm.inframe(tmp_path, g, f"props:{x}", "sel", "selB")
    row["game"] = g
    assert arm.inframe(tmp_path, g, f"props:{x}", "sel", "selB") == (1, 2, "x")
    row["excluded_targets"] = {
        **row["excluded_targets"],
        "sha256": "an older list",
    }  # truth not filtered by the current list
    with pytest.raises(SystemExit):
        arm.inframe(tmp_path, g, f"props:{x}", "sel", "selB")


# ---- selB_run ----------------------------------------------------------------------------------


@pytest.fixture
def selb(tmp_path, monkeypatch):
    m = _load("selB_run")
    monkeypatch.setattr(m, "OUT", tmp_path)
    monkeypatch.setattr(m, "LOG", tmp_path / "selB.log")
    return m


def test_validate_export_checks_the_recipe_mask(selb, monkeypatch, tmp_path):
    from training.world_model.selector_features import feature_mask

    ko = np.asarray(feature_mask(["window"]), bool)
    monkeypatch.setattr(
        "video_grouper.inference.ball_selector.load_selector",
        lambda p: SimpleNamespace(keep=ko),
    )
    selb.validate_export(tmp_path / "x.npz", ["window"])  # matches
    with pytest.raises(SystemExit):
        selb.validate_export(
            tmp_path / "x.npz", []
        )  # the current recipe keeps the window features


def test_allowlist_is_twelve_games_and_no_gate_game(selb):
    from training.cli import selector_guard as sg

    assert sg.check_allowlist(list(selb.ALLOWLIST), expected_size=12) == []


def test_train_refuses_to_overwrite_or_bad_fold(selb, monkeypatch, tmp_path):
    monkeypatch.setattr(
        selb, "games", lambda: [(g, tmp_path, 1) for g in selb.ALLOWLIST]
    )
    monkeypatch.setattr(selb, "ckpt_sha", lambda: "ck")
    out = tmp_path / "x.npz"
    out.write_bytes(b"old")
    a = SimpleNamespace(
        out=str(out), exclude=None, eval_game=selb.ALLOWLIST[0], knockouts=[]
    )
    with pytest.raises(SystemExit):
        selb.train(a)  # an existing output is never overwritten
    a = SimpleNamespace(
        out=str(tmp_path / "y.npz"),
        exclude="heat__2026.07.06_vs_Chili_Vortex_away",
        eval_game=selb.ALLOWLIST[0],
        knockouts=[],
    )
    with pytest.raises(SystemExit):
        selb.train(a)  # hold-out must be an allowlisted game
    a = SimpleNamespace(
        out=str(tmp_path / "y.npz"),
        exclude=selb.ALLOWLIST[0],
        eval_game=selb.ALLOWLIST[0],
        knockouts=[],
    )
    with pytest.raises(SystemExit):
        selb.train(a)  # the diagnostic eval game cannot be the fold's hold-out


def _trained_on(selb, args):
    """What kill_test_selector records per game: the sha256 of the label bytes and of the dump
    it read, from the --train pairs it was given."""
    games = {}
    for pair in args[args.index("--train") + 1 : args.index("--eval")]:
        dump, lab = pair.split(";")
        gid = Path(dump).stem.removeprefix("cands_")
        games[gid] = {
            "labels_sha256": hashlib.sha256(Path(lab).read_bytes()).hexdigest(),
            "dump_sha256": selb.sg.dump_sha256(dump),
        }
    return games


def test_train_refuses_a_label_file_swapped_after_the_check(
    selb, monkeypatch, tmp_path
):
    """Codex round 3 V5: the wrapper compared the label table, then gave the trainer the
    original path, so a file replaced after the comparison was trained on. The trainer's
    recorded bytes must now be the ones checked."""
    monkeypatch.setattr(
        selb, "games", lambda: [(g, tmp_path, 1) for g in selb.ALLOWLIST]
    )
    monkeypatch.setattr(selb, "ckpt_sha", lambda: "ck")
    for g in selb.ALLOWLIST:
        (tmp_path / f"cands_{g}.pkl").write_bytes(_dump_bytes(g))
        (tmp_path / f"sel_labels_{g}_humanonly.json").write_text("{}")
        (tmp_path / f"props_{g}.inputs.json").write_text(
            json.dumps({"checkpoint_sha256": "ck"})
        )
        selb.record_produced(
            g, tmp_path / f"cands_{g}.pkl", {"game_id": g, "checkpoint_sha256": "ck"}
        )

    def run(args, name, env=None, logdir=None):
        if args[0] == "training.cli.build_selector_labels":
            Path(args[args.index("--out") + 1]).write_text("{}")
        if args[0] == "training.cli.kill_test_selector":
            # a label file replaced between the check and the trainer's read
            lab = args[args.index("--train") + 1].split(";")[1]
            Path(lab).write_text('{"labels": {"5": [1, 20.0]}}')
            Path(args[args.index("--save-net") + 1] + ".inputs.json").write_text(
                json.dumps({"games": _trained_on(selb, args)})
            )
        if args[0] == "training.cli.export_ball_selector":
            Path(args[args.index("--out") + 1]).write_bytes(b"npz")

    monkeypatch.setattr(selb, "run", run)
    monkeypatch.setattr(selb, "validate_export", lambda npz, ko: None)
    out = tmp_path / "run" / "fold.npz"
    a = SimpleNamespace(
        out=str(out), exclude=None, eval_game=selb.ALLOWLIST[0], knockouts=[]
    )
    with pytest.raises(SystemExit):
        selb.train(a)
    assert "read other bytes than were checked" in selb.LOG.read_text(encoding="utf-8")
    assert not out.exists()


def test_train_runs_the_guarded_recipe(selb, monkeypatch, tmp_path):
    monkeypatch.setattr(
        selb, "games", lambda: [(g, tmp_path, 1) for g in selb.ALLOWLIST]
    )
    monkeypatch.setattr(selb, "ckpt_sha", lambda: "ck")
    for g in selb.ALLOWLIST:
        (tmp_path / f"cands_{g}.pkl").write_bytes(_dump_bytes(g))
        (tmp_path / f"sel_labels_{g}_humanonly.json").write_text("{}")
        (tmp_path / f"props_{g}.inputs.json").write_text(
            json.dumps({"checkpoint_sha256": "ck"})
        )
        selb.record_produced(
            g, tmp_path / f"cands_{g}.pkl", {"game_id": g, "checkpoint_sha256": "ck"}
        )
    calls = []

    def run(args, name, env=None, logdir=None):
        calls.append(args)
        if args[0] == "training.cli.build_selector_labels":  # the re-derived targets
            Path(args[args.index("--out") + 1]).write_text("{}")
        if args[0] == "training.cli.kill_test_selector":
            # the trainer's record of the bytes it trained on: it hashes what it is given
            Path(args[args.index("--save-net") + 1] + ".inputs.json").write_text(
                json.dumps({"games": _trained_on(selb, args)})
            )
        if args[0] == "training.cli.export_ball_selector":
            Path(args[args.index("--out") + 1]).write_bytes(b"npz")

    monkeypatch.setattr(selb, "run", run)
    monkeypatch.setattr(selb, "validate_export", lambda npz, ko: None)
    out = tmp_path / "run" / "fold.npz"
    a = SimpleNamespace(
        out=str(out),
        exclude=selb.ALLOWLIST[3],
        eval_game=selb.ALLOWLIST[0],
        knockouts=["window"],
    )
    selb.train(a)
    # every training game's targets were re-derived first (Codex V5), then the trainer ran
    built = [c for c in calls if c[0] == "training.cli.build_selector_labels"]
    assert len(built) == 11
    (kt,) = [c for c in calls if c[0] == "training.cli.kill_test_selector"]
    for flag in ("--require-human-only", "--size-unknown", "--allowlist"):
        assert flag in kt
    assert kt[kt.index("--exclude-game") + 1] == selb.ALLOWLIST[3]
    # the trainer gets the re-derived tables this step made in the run dir (Codex round 3 V5)
    labs = [x.split(";")[1] for x in kt if ";" in x]
    assert len(labs) == 11 and all(Path(x).parent == out.parent for x in labs)
    rec = json.loads((tmp_path / "run" / "fold.record.json").read_text())
    assert rec["excluded"] == selb.ALLOWLIST[3] and len(rec["games"]) == 11
    # recorded hashes are the trainer's (of the bytes it read)
    g0 = selb.ALLOWLIST[0]
    assert (
        rec["labels_sha256"][g0]
        == hashlib.sha256(
            (out.parent / f"rederived_{g0}.json").read_bytes()
        ).hexdigest()
    )
    assert out.read_bytes() == b"npz" and not list(out.parent.glob("*.tmp.npz"))


def test_train_refuses_candidates_from_another_checkpoint(selb, monkeypatch, tmp_path):
    monkeypatch.setattr(
        selb, "games", lambda: [(g, tmp_path, 1) for g in selb.ALLOWLIST]
    )
    monkeypatch.setattr(selb, "ckpt_sha", lambda: "ck-new")
    for g in selb.ALLOWLIST:
        (tmp_path / f"cands_{g}.pkl").write_bytes(b"d")
        (tmp_path / f"sel_labels_{g}_humanonly.json").write_text("{}")
        (tmp_path / f"props_{g}.inputs.json").write_text(
            json.dumps({"checkpoint_sha256": "ck-old"})
        )
    a = SimpleNamespace(
        out=str(tmp_path / "run" / "y.npz"),
        exclude=None,
        eval_game=selb.ALLOWLIST[0],
        knockouts=[],
    )
    with pytest.raises(SystemExit, match="1"):
        selb.train(a)
    assert "another checkpoint" in (tmp_path / "selB.log").read_text()


@pytest.fixture
def sela(tmp_path, monkeypatch):
    m = _load("selB_run")
    ck = tmp_path / "A.pt"
    ck.write_bytes(b"ckA")
    monkeypatch.setattr(m, "ARMS", {"A": (ck, tmp_path / "selA"), "B": m.ARMS["B"]})
    monkeypatch.setattr(m, "A_CKPT_SHA256", hashlib.sha256(b"ckA").hexdigest())
    m.set_arm("A")
    (tmp_path / "selA").mkdir()
    monkeypatch.setattr(m, "games", lambda: [(g, tmp_path, 1) for g in m.ALLOWLIST])
    return m


def _dump_bytes(gid, record=True):
    import pickle

    from training.data_prep import reference_label_dataset as dd

    d = {"game_id": gid, "ef": [0], "cands": {0: []}}
    if record:
        d["excluded_targets"] = {**dd.default_exclusions().summary(), "applied": True}
    return pickle.dumps(d)


def _fake_eval_detector(sela, made, record=True):
    def run(args, name, env=None, logdir=None):
        made.append(name)
        assert args[0] == "training.cli.eval_detector" and "--ckpt" in args
        gid = name.removeprefix("dump_")
        Path(args[args.index("--dump-cands") + 1]).write_bytes(_dump_bytes(gid, record))

    return run


def test_props_a_never_reuses_a_dump_from_before_the_list(sela, monkeypatch):
    """Old code adopted A's legacy dumps (no exclusion record); now each is moved aside, never
    deleted, and made again by A's own producer, bound to A's checkpoint."""
    for g in sela.ALLOWLIST:
        (sela.OUT / f"cands_{g}.pkl").write_bytes(_dump_bytes(g, record=False))
    made = []
    monkeypatch.setattr(sela, "coverage_problems", lambda *a: [])
    monkeypatch.setattr(sela, "run", _fake_eval_detector(sela, made))
    monkeypatch.setattr(sela, "ensure_labels", lambda *a: None)
    sela.props_a()
    assert made == [f"dump_{g}" for g in sela.ALLOWLIST]
    assert len(list(sela.OUT.glob("cands_*.pkl.superseded_*"))) == 12
    for g in sela.ALLOWLIST:
        rec = json.loads((sela.OUT / f"props_{g}.inputs.json").read_text())
        assert rec["checkpoint_sha256"] == sela.ckpt_sha() and rec["game_id"] == g
        assert sela.dump_problems(sela.OUT / f"cands_{g}.pkl", g) == []
    made.clear()
    sela.props_a()  # current dumps are kept
    assert made == []


def test_props_a_refuses_a_new_dump_without_a_current_record(sela, monkeypatch):
    made = []
    monkeypatch.setattr(sela, "run", _fake_eval_detector(sela, made, record=False))
    monkeypatch.setattr(sela, "ensure_labels", lambda *a: None)
    with pytest.raises(SystemExit):
        sela.props_a()


def test_rebuild_a_makes_dumps_relabels_trains_and_publishes(sela, monkeypatch):
    old = sela.OUT / "selector_humanonly_A.npz"
    old.write_bytes(b"old selector")
    labelled, trained, made = [], [], []
    monkeypatch.setattr(sela, "run", _fake_eval_detector(sela, made))
    monkeypatch.setattr(
        sela, "ensure_labels", lambda gid, d, dump: labelled.append(gid)
    )

    def train(a):
        trained.append(a)
        Path(a.out).write_bytes(b"new selector")

    monkeypatch.setattr(sela, "train", train)
    monkeypatch.setattr(sela, "validate_export", lambda npz, ko: None)
    sela.rebuild_a()
    assert labelled == list(sela.ALLOWLIST) and len(made) == 12
    (a,) = trained
    assert a.knockouts == ["window"] and a.exclude is None
    assert old.read_bytes() == b"new selector"
    assert [
        p.read_bytes() for p in sela.OUT.glob("selector_humanonly_A.npz.superseded_*")
    ] == [b"old selector"]
    rec = json.loads((sela.OUT / "selector_humanonly_A.complete.json").read_text())
    assert rec["size_unknown"] and rec["selector_source"] == a.out


def test_props_b_supersedes_a_dump_from_before_the_list(selb, monkeypatch, tmp_path):
    """B's dump made before the list is moved aside and re-made from the kept proposals."""
    monkeypatch.setattr(selb, "games", lambda: [(selb.ALLOWLIST[0], tmp_path, 1)])
    monkeypatch.setattr(selb, "ckpt_sha", lambda: "ck")
    g = selb.ALLOWLIST[0]
    (selb.OUT / f"props_{g}.inputs.json").write_text(
        json.dumps(
            {
                "game_id": g,
                "checkpoint_sha256": "ck",
                "tile": 560,
                "floor": 0.05,
                "decoder": "software",
                "device": "cuda",
            }
        )
    )
    (selb.OUT / f"props_{g}.jsonl").write_text("{}")
    _meta(selb.OUT / f"props_{g}.jsonl", "ck")
    (selb.OUT / f"cands_{g}.pkl").write_bytes(_dump_bytes(g, record=False))
    made = []

    def run(args, name, env=None, logdir=None):
        made.append(args[0])
        if args[0] == "training.cli.eval_detector":
            Path(args[args.index("--dump-cands") + 1]).write_bytes(_dump_bytes(g))

    monkeypatch.setattr(selb, "run", run)
    monkeypatch.setattr(selb, "ensure_labels", lambda *a: None)
    selb.props()
    assert list(selb.OUT.glob("cands_*.pkl.superseded_*"))
    assert selb.dump_problems(selb.OUT / f"cands_{g}.pkl", g) == []
    assert "training.cli.eval_detector" in made


def test_props_label_check_accepts_valid_labels_and_keeps_them(
    selb, monkeypatch, tmp_path
):
    """The guarded label step as props/rebuild run it: build, validate, and on a rerun keep the
    valid cached file (an earlier version refused every valid label file here)."""
    from tests.test_selector_guard import ALLOW, _game
    from training.cli import build_selector_labels

    gd, dump = _game(tmp_path, ALLOW[0], ALLOW[0], [8, 16])
    builds = []

    def run(args, name, env=None, logdir=None):
        builds.append(name)
        monkeypatch.setattr("sys.argv", ["build_selector_labels", *args[1:]])
        build_selector_labels.main()

    monkeypatch.setattr(selb, "run", run)
    selb.ensure_labels(ALLOW[0], gd, dump)
    lab = selb.OUT / f"sel_labels_{ALLOW[0]}_humanonly.json"
    assert lab.exists() and builds == [f"labels_{ALLOW[0]}"]
    selb.ensure_labels(ALLOW[0], gd, dump)  # valid cached labels: no rebuild
    assert builds == [f"labels_{ALLOW[0]}"]
    dump.write_bytes(dump.read_bytes() + b"x")  # the dump changed: rebuild
    selb.ensure_labels(ALLOW[0], gd, dump)
    assert len(builds) == 2 and list(selb.OUT.glob("sel_labels_*.superseded_*"))
    # a person edits the game's labels: the cached label file is stale and is rebuilt (old code
    # kept it: label files were not bound to ball_labels.jsonl)
    with open(gd / "ball_labels.jsonl", "a") as fh:
        # a not-visible verdict outside the ball labels' span: the dump itself is unchanged
        row = {"seg": "s0", "f": 100, "a": "not_visible", "src": "human"}
        fh.write(chr(10) + json.dumps(row))
    # the rebuild runs, and refuses: every in-play person label must be on the dump's grid,
    # this verdict included (the dump has to be rebuilt to hold it)
    with pytest.raises(SystemExit, match="not in the dump"):
        selb.ensure_labels(ALLOW[0], gd, dump)
    assert len(builds) == 3


def test_detect_never_resumes_proposals_of_another_plan(arm, monkeypatch):
    """Old code: the inputs record lacked the plan, so a changed plan resumed the old jsonl and
    the completion record then bound the new plan."""
    monkeypatch.setattr(arm, "plan", lambda: None)
    runs = []
    monkeypatch.setattr(arm, "run", lambda args, name, env=None: runs.append(name))
    ck = arm.sg.sha256_file(arm.CKPT)
    for gid in arm.FIT:
        (arm.OUT / f"plan_{gid}.json").write_text(json.dumps({"ranges": [[0, 100]]}))
        (arm.OUT / f"B_{gid}.jsonl").write_text("{}" + chr(10))
        arm.sg.write_json_atomic(
            arm.OUT / f"B_{gid}.inputs.json",
            arm.detect_record(
                gid, ck, arm.sg.sha256_file(arm.OUT / f"plan_{gid}.json")
            ),
        )
    g = next(iter(arm.FIT))
    (arm.OUT / f"plan_{g}.json").write_text(json.dumps({"ranges": [[0, 200]]}))
    with pytest.raises(SystemExit):
        arm.detect()
    assert runs == []


def test_fold_detection_runs_at_the_gate_density_and_refuses_stride_8(arm, monkeypatch):
    """EXP-BALL-79 amendment 7: the fold detection (and so the recipe choice) runs at stride 4,
    the gate chains' own density. Proposals recorded at stride 8 are refused (detect aborts
    without proposing), never reused; with no earlier output, propose runs at stride 4."""
    assert arm.STRIDE == 4
    monkeypatch.setattr(arm, "plan", lambda: None)
    seen = []
    monkeypatch.setattr(
        arm, "run", lambda args, name, env=None: seen.append(list(args))
    )
    ck = arm.sg.sha256_file(arm.CKPT)
    for gid in arm.FIT:
        plan = arm.OUT / f"plan_{gid}.json"
        plan.write_text(json.dumps({"ranges": [[0, 100]], "stride": 4}))
        want = arm.detect_record(gid, ck, arm.sg.sha256_file(plan))
        assert want["stride"] == 4
        (arm.OUT / f"B_{gid}.jsonl").write_text("{}" + chr(10))
        arm.sg.write_json_atomic(
            arm.OUT / f"B_{gid}.inputs.json", {**want, "stride": 8}
        )
    with pytest.raises(SystemExit):
        arm.detect()
    assert seen == []

    for gid in arm.FIT:  # nothing earlier: propose at stride 4
        (arm.OUT / f"B_{gid}.jsonl").unlink()
        (arm.OUT / f"B_{gid}.inputs.json").unlink()
    try:
        arm.detect()
    except (SystemExit, FileNotFoundError):
        pass
    props = [a for a in seen if a[0] == "training.cli.clean_label_proposals"]
    assert props and all(_flag(a, "--stride") == "4" for a in props)
    # the gate's phase and no kickoff trim (round-7 review 2)
    assert all(
        (_flag(a, "--grid-anchor"), _flag(a, "--ko-guard-s")) == ("clip", "0.0")
        for a in props
    )


def test_fold_scoring_checks_b_proposals_are_the_gate_grid(arm, monkeypatch):
    """Round-7 review 2: tile_policy_sim is told the declared grid (stride 4, the gate's
    phase, no trim) for B's proposals and refuses a dump that is not exactly it."""
    seen = []
    row = {"game": "G", "k_human": 1, "n_human": 2, "frames_sha256_human": "f" * 64}

    def run(args, name, env=None, logdir=None):
        seen.append(list(args))
        return json.dumps(row)

    monkeypatch.setattr(arm, "run", run)
    monkeypatch.setattr(arm, "clips", lambda d, g: [])
    monkeypatch.setattr(arm.dd, "require_exclusion_record", lambda *a: None)
    monkeypatch.setattr(arm, "fail", lambda m, *c: (_ for _ in ()).throw(SystemExit(m)))
    g = next(iter(arm.FIT))
    row["game"] = g
    row["excluded_targets"] = {}
    (arm.OUT / "x.jsonl").write_text("{}")
    try:
        arm.inframe(arm.OUT, g, f"props:{arm.OUT / 'x.jsonl'}", "sel.npz", "t")
    except SystemExit:
        pass
    a = seen[0]
    assert (
        _flag(a, "--expect-grid"),
        _flag(a, "--grid-anchor"),
        _flag(a, "--ko-guard-s"),
    ) == (
        "4",
        "clip",
        "0.0",
    )
    assert _flag(a, "--expect-cands-sha") == arm.sg.sha256_file(arm.OUT / "x.jsonl")


def test_score_map_problems(arm, tmp_path):
    p = tmp_path / "m.json"
    p.write_text(json.dumps({"breakpoints": [[0, 0], [0.5, 0.4], [1, 1]]}))
    assert arm.score_map_problems(p) == []
    for bad in (
        {"breakpoints": [[0, 0], [0.5, 0.6], [0.4, 0.7], [1, 1]]},  # not monotone
        {"breakpoints": [[0.1, 0], [1, 1]]},  # wrong ends
        {"breakpoints": [0, 1]},  # not pairs
        {"x": 1},
    ):
        p.write_text(json.dumps(bad))
        assert arm.score_map_problems(p), bad


def test_choose_publishes_nothing_when_a_staged_output_is_invalid(arm, monkeypatch):
    """Old code published first and validated only the selector, after the completion record."""
    monkeypatch.setattr(arm, "HN4_ARMS", True)
    _stub_choose(arm, monkeypatch, COUNTS)
    monkeypatch.setattr(
        arm, "fit_map", lambda gids: {"breakpoints": [[0, 0.5], [1, 1]]}
    )
    with pytest.raises(SystemExit):
        arm.choose()
    assert not arm.COMPLETE.exists() and not arm.SEL_GATE.exists()
    assert not arm.MAP_GATE.exists() and not arm.CHOICE.exists()


def test_choose_sets_the_record_aside_when_publication_does_not_verify(
    arm, monkeypatch
):
    _stub_choose(arm, monkeypatch, COUNTS)
    monkeypatch.setattr(arm, "verify_problems", lambda: ["published file differs"])
    with pytest.raises(SystemExit):
        arm.choose()
    assert not arm.COMPLETE.exists()
    assert list(arm.COMPLETE.parent.glob(arm.COMPLETE.name + ".failed_*"))


def _propose_game(tmp_path, gid):
    gd = tmp_path / "game"
    gd.mkdir()
    (gd / "game.json").write_text(
        json.dumps(
            {
                "game_id": gid,
                "segments": [
                    {
                        "seg": "s0",
                        "global_offset": 0,
                        "frames": 1000,
                        "w": 1200,
                        "h": 700,
                    }
                ],
                "field_polygon": [[100, 300], [1100, 300], [1100, 600], [100, 600]],
            }
        )
    )
    rows = [
        {"seg": "s0", "f": f, "a": "ball", "p": [500.0, 400.0], "src": "human"}
        for f in (4, 8, 12, 16)
    ]
    (gd / "ball_labels.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return gd


def test_props_propose_really_resumes_and_eval_detector_accepts_it(
    tmp_path, monkeypatch
):
    """The real propose resume path, with selB_run's exact argument list (only the detector
    and the decoder are stand-ins): a run cut off after 2 frames resumes and finishes; a rerun
    of a complete file is a no-op; eval_detector then accepts the proposals. Before 677839a5
    every resume of a fresh (non-legacy) file was refused."""
    import numpy as np

    from training.cli import clean_label_proposals as clp
    from training.cli import eval_detector as ed
    from training.data_prep import segment_decode

    gid = "heat__2026.05.28_vs_Fairport_away"
    gd = _propose_game(tmp_path, gid)

    class _Det:
        tile_px = 560
        provenance = {"weights_sha256": "ab" * 32}

        def detect(self, crops):
            return [[(10.0, 10.0, 0.9, 6.0)] for _ in crops]

    monkeypatch.setitem(clp.LABELERS, "rfdetr", lambda floor, w=None, v=None: _Det())
    cut = {"after": 2}

    def frames(game_dir, segs, todo, rot, hwaccel=True, strict=True):
        for k, g in enumerate(todo):
            if cut["after"] is not None and k == cut["after"]:
                raise KeyboardInterrupt  # the run is killed mid-way
            yield g, np.zeros((700, 1200, 3), np.uint8)

    monkeypatch.setattr(segment_decode, "iter_frames_from_segments", frames)
    out = tmp_path / f"props_{gid}.jsonl"
    argv = ["x", "propose", "--labeler", "rfdetr", "--variant", "Small", "--weights",
            "w.pth", "--game-dir", str(gd), "--frames", "gt", "--floor", "0.05",
            "--tile", "560", "--out", str(out)]  # fmt: skip
    monkeypatch.setattr("sys.argv", argv)
    with pytest.raises(KeyboardInterrupt):
        clp.main()
    meta = Path(str(out) + ".meta.json")
    assert not json.loads(meta.read_text())["complete"]
    cut["after"] = None
    clp.main()  # resumes the fresh file
    m = json.loads(meta.read_text())
    assert m["complete"] and "legacy_resumed" in m and not m["legacy_resumed"]
    marks = [
        json.loads(ln)["_frame"]
        for ln in out.read_text().splitlines()
        if "_frame" in ln
    ]
    assert sorted(marks) == [4, 8, 12, 16]
    blob = out.read_bytes()
    clp.main()  # a complete file: nothing re-run, still complete
    assert out.read_bytes() == blob and json.loads(meta.read_text())["complete"]
    assert ed.proposals_problems(out, out.read_bytes(), gid) == []
    assert ed.proposals_problems(out, out.read_bytes(), "another_game")
    assert ed.proposals_problems(out, blob + b"\n", gid)


def test_eval_detector_refuses_unfinished_proposals(tmp_path):
    from training.cli import eval_detector as ed

    p = tmp_path / "p.jsonl"
    p.write_text('{"_frame": 4, "n": 0}\n')
    assert ed.proposals_problems(p, p.read_bytes(), "g")  # no record
    Path(str(p) + ".meta.json").write_text(
        json.dumps({"complete": False, "game_id": "g", "producer": {"x": 1}})
    )
    assert any(
        "never finished" in s for s in ed.proposals_problems(p, p.read_bytes(), "g")
    )


def test_detect_keeps_a_current_record_and_survives_a_failed_rerun(arm, monkeypatch):
    """Old code moved B_<gid>.done.json aside BEFORE propose ran, so a refused or failed re-run
    left choose without its precondition, and a complete game was always re-run."""
    monkeypatch.setattr(arm, "plan", lambda: None)
    ck = arm.sg.sha256_file(arm.CKPT)
    for gid in arm.FIT:
        (arm.OUT / f"plan_{gid}.json").write_text(json.dumps({"ranges": [[0, 100]]}))
        want = arm.detect_record(
            gid, ck, arm.sg.sha256_file(arm.OUT / f"plan_{gid}.json")
        )
        out = arm.OUT / f"B_{gid}.jsonl"
        out.write_text('{"_frame": 1, "n": 0}\n')
        _meta(out, ck)
        seen, _ = arm.sg.proposals_production(out, "cuda", "software", ck)
        arm.sg.write_json_atomic(arm.OUT / f"B_{gid}.inputs.json", want)
        arm.sg.write_json_atomic(
            arm.OUT / f"B_{gid}.done.json",
            {**want, "jsonl_sha256": arm.sg.sha256_file(out), **seen},
        )
    runs = []
    monkeypatch.setattr(arm, "run", lambda args, name, env=None: runs.append(name))
    arm.detect()
    assert runs == []  # every game complete and current: kept
    g = next(iter(arm.FIT))
    (arm.OUT / f"B_{g}.jsonl").write_text('{"_frame": 2, "n": 0}\n')  # stale now
    before = (arm.OUT / f"B_{g}.done.json").read_bytes()

    def refused(args, name, env=None):
        raise SystemExit("propose refused")

    monkeypatch.setattr(arm, "run", refused)
    with pytest.raises(SystemExit):
        arm.detect()
    assert (arm.OUT / f"B_{g}.done.json").read_bytes() == before  # not withdrawn
    assert not list(arm.OUT.glob(f"B_{g}.done.json.superseded_*"))


def test_eval_detector_require_cuda_refuses_the_cpu(tmp_path, monkeypatch):
    """051a's A dumps: old code silently ran the detector on the CPU when no GPU was visible."""
    from training.cli import eval_detector as ed

    # no GPU visible (a stand-in torch: the test venv may not carry torch)
    fake = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False))
    monkeypatch.setitem(sys.modules, "torch", fake)
    monkeypatch.setattr(
        "sys.argv",
        ["x", "--ckpt", str(tmp_path / "a.pt"), "--expect-ckpt-sha", "0" * 64,
         "--game-dir", str(tmp_path), "--require-cuda"],
    )  # fmt: skip
    with pytest.raises(SystemExit, match="require-cuda"):
        ed.main()


def test_a_checkpoint_is_pinned_and_a_bare_ckpt_load_is_refused(sela, monkeypatch):
    """Round-6 review V1: 051a hashed A's best.pt, framecounts ran for minutes, then the rebuild
    re-hashed whatever file was there and published under that digest. A is now pinned in the
    code like B: the file must be exactly the pinned bytes, every record and the producer's
    --expect-ckpt-sha carry the PIN (never a fresh digest), and eval_detector refuses --ckpt
    without a digest instead of loading the path."""
    from training.cli import eval_detector as ed

    assert sela.ckpt_sha() == sela.A_CKPT_SHA256
    sela.CKPT.write_bytes(b"a replacement during framecounts")
    with pytest.raises(SystemExit) as e:
        sela.ckpt_sha()
    assert e.value.code == 3
    # the real pin (the fixture swaps in its stand-in's digest): 051a's 9fdedd30...42b307
    assert _load("selB_run").A_CKPT_SHA256 == (
        "9fdedd300f09499dbc0ec2001fa93159591012782376871b4eef41008242b307"
    )
    monkeypatch.setattr(
        "sys.argv", ["x", "--ckpt", str(sela.CKPT), "--game-dir", str(sela.OUT)]
    )
    with pytest.raises(SystemExit, match="--ckpt needs --expect-ckpt-sha"):
        ed.main()


def test_train_refuses_a_swapped_dump(selb, monkeypatch, tmp_path):
    """Codex V4: a same-game pickle from another run passed dump_problems and the checkpoint
    check; the produced dump's bytes are now recorded and checked before training."""
    monkeypatch.setattr(
        selb, "games", lambda: [(g, tmp_path, 1) for g in selb.ALLOWLIST]
    )
    monkeypatch.setattr(selb, "ckpt_sha", lambda: "ck")
    for g in selb.ALLOWLIST:
        dump = tmp_path / f"cands_{g}.pkl"
        dump.write_bytes(_dump_bytes(g))
        (tmp_path / f"sel_labels_{g}_humanonly.json").write_text("{}")
        (tmp_path / f"props_{g}.inputs.json").write_text(
            json.dumps({"checkpoint_sha256": "ck"})
        )
        selb.record_produced(g, dump, {"game_id": g, "checkpoint_sha256": "ck"})
    import pickle

    g = selb.ALLOWLIST[5]
    swapped = pickle.loads(_dump_bytes(g)) | {"ef": [0, 1], "cands": {0: [], 1: []}}
    (tmp_path / f"cands_{g}.pkl").write_bytes(pickle.dumps(swapped))

    def run(args, name, env=None, logdir=None):
        if args[0] != "training.cli.build_selector_labels":
            pytest.fail("trained on a swapped dump")
        Path(args[args.index("--out") + 1]).write_text("{}")

    monkeypatch.setattr(selb, "run", run)
    a = SimpleNamespace(out=str(tmp_path / "r" / "x.npz"), exclude=None,
                        eval_game=selb.ALLOWLIST[0], knockouts=[])  # fmt: skip
    with pytest.raises(SystemExit):
        selb.train(a)
    assert "bytes are not the ones" in selb.LOG.read_text()


def test_props_a_keeps_a_recorded_dump_and_remakes_a_swapped_one(sela, monkeypatch):
    made = []
    monkeypatch.setattr(sela, "coverage_problems", lambda *a: [])
    monkeypatch.setattr(sela, "run", _fake_eval_detector(sela, made))
    monkeypatch.setattr(sela, "ensure_labels", lambda *a: None)
    sela.props_a()
    assert len(made) == 12 and all(
        sela.produced_problems(g, sela.OUT / f"cands_{g}.pkl") == []
        for g in sela.ALLOWLIST
    )
    made.clear()
    g = sela.ALLOWLIST[2]
    import pickle

    d = pickle.loads((sela.OUT / f"cands_{g}.pkl").read_bytes()) | {"ef": [0, 9]}
    (sela.OUT / f"cands_{g}.pkl").write_bytes(pickle.dumps(d))
    sela.props_a()
    assert made == [f"dump_{g}"]  # only the changed one is made again
    assert list(sela.OUT.glob(f"cands_{g}.pkl.superseded_*"))


def _publish_a(sela, monkeypatch):
    monkeypatch.setattr(sela, "run", _fake_eval_detector(sela, []))
    monkeypatch.setattr(sela, "ensure_labels", lambda *a: None)
    monkeypatch.setattr(
        sela, "train", lambda a: Path(a.out).write_bytes(b"new selector")
    )
    monkeypatch.setattr(sela, "validate_export", lambda npz, ko: None)
    sela.rebuild_a()
    return json.loads(sela.a_complete().read_text())


@pytest.mark.parametrize("field", ["selector", "selector_source"])
def test_verify_a_refuses_a_record_naming_other_matching_files(
    sela, monkeypatch, field
):
    """Codex V2: a record naming any two files with the selector's bytes passed, while 052's
    gate_run reads the canonical path."""
    rec = _publish_a(sela, monkeypatch)
    assert sela.verify_a_problems() == []
    other = sela.OUT / "elsewhere" / "runs" / rec["run_id"] / sela.A_STAGED_NAME
    other.parent.mkdir(parents=True)
    other.write_bytes(Path(rec[field]).read_bytes())
    sela.a_complete().write_text(json.dumps({**rec, field: str(other)}))
    assert sela.verify_a_problems()


def test_train_refuses_a_label_table_its_inputs_do_not_give(
    selb, monkeypatch, tmp_path
):
    """Codex V5: an edited target index (a candidate turned into a target) passed once the
    digests matched; the targets are now re-derived and compared before training."""
    monkeypatch.setattr(
        selb, "games", lambda: [(g, tmp_path, 1) for g in selb.ALLOWLIST]
    )
    monkeypatch.setattr(selb, "ckpt_sha", lambda: "ck")
    for g in selb.ALLOWLIST:
        dump = tmp_path / f"cands_{g}.pkl"
        dump.write_bytes(_dump_bytes(g))
        (tmp_path / f"sel_labels_{g}_humanonly.json").write_text(
            json.dumps({"labels": {"0": [1, 20.0]}})
        )
        (tmp_path / f"props_{g}.inputs.json").write_text(
            json.dumps({"checkpoint_sha256": "ck"})
        )
        selb.record_produced(g, dump, {"game_id": g, "checkpoint_sha256": "ck"})

    def run(args, name, env=None, logdir=None):
        if args[0] != "training.cli.build_selector_labels":
            pytest.fail("trained on an edited label table")
        # the builder gives candidate 1 for every game; one label file was edited to it
        edited = selb.ALLOWLIST[4] in args[args.index("--out") + 1]
        Path(args[args.index("--out") + 1]).write_text(
            json.dumps({"labels": {"0": [0 if edited else 1, 20.0]}})
        )

    monkeypatch.setattr(selb, "run", run)
    a = SimpleNamespace(out=str(tmp_path / "r" / "x.npz"), exclude=None,
                        eval_game=selb.ALLOWLIST[0], knockouts=[])  # fmt: skip
    with pytest.raises(SystemExit):
        selb.train(a)
    assert "targets are not the ones" in selb.LOG.read_text()


def _hn4_dump(
    gdir,
    game_dir=None,
    parts=("part_0000000_0000004.pkl",),
    decoder="software",
    device="cuda",
):
    import pickle

    d = gdir / "cand_hn4"
    d.mkdir(parents=True, exist_ok=True)
    for i, name in enumerate(parts):
        (d / name).write_bytes(pickle.dumps({4 * i: [(1.0, 2.0, 0.5)]}))
    (d / "meta.json").write_text(
        json.dumps(
            {"schema": "fullgame_candidates/1", "game_dir": str(game_dir or gdir),
             "parts": list(parts), "decoder": decoder, "device": device}
        )
    )  # fmt: skip


def test_hn4_frames_reads_exactly_its_own_listed_parts(arm, tmp_path):
    """Codex #4b: hn4's part files were globbed and accepted by frame number, with no game
    identity; they feed B_cal's score map."""
    g = next(iter(arm.FIT))
    _hn4_dump(arm.FIT[g])
    assert arm.hn4_frames(arm.FIT[g]) == {0: [(1.0, 2.0, 0.5)]}
    # a part file the meta does not list (e.g. copied in from another game's dump)
    (arm.FIT[g] / "cand_hn4" / "part_0000008_0000012.pkl").write_bytes(b"x")
    with pytest.raises(SystemExit):
        arm.hn4_frames(arm.FIT[g])


def test_hn4_frames_refuses_another_games_dump(arm, tmp_path):
    g, other = list(arm.FIT)[:2]
    _hn4_dump(arm.FIT[g], game_dir=arm.FIT[other])
    with pytest.raises(SystemExit):
        arm.hn4_frames(arm.FIT[g])
    (arm.FIT[g] / "cand_hn4" / "meta.json").unlink()
    with pytest.raises(SystemExit):
        arm.hn4_frames(arm.FIT[g])


@pytest.mark.parametrize(
    "decoder,device", [(None, None), ("nvdec", "cuda"), ("software", "cpu")]
)
def test_hn4_frames_refuses_a_dump_with_another_or_no_decoder_device(
    arm, decoder, device
):
    """Review 2026-12-06: decode pixels and precision paths can flip detections near the floor,
    so hn4's candidates count only when made with the fixed software decoder on cuda and say so
    (the existing dumps record neither)."""
    g = next(iter(arm.FIT))
    _hn4_dump(arm.FIT[g], decoder=decoder, device=device)
    with pytest.raises(SystemExit) as e:
        arm.hn4_frames(arm.FIT[g])
    assert e.value.code == 3


def _flag(args, name):
    return args[args.index(name) + 1] if name in args else None


def test_props_and_detect_fix_and_bind_decoder_device_and_weights(
    selb, arm, monkeypatch, tmp_path
):
    """Review 2026-12-06: both proposal producers run with the software decoder on cuda and the
    checkpoint pinned by content, and each production record names the decoder and device."""
    g = selb.ALLOWLIST[0]
    monkeypatch.setattr(selb, "games", lambda: [(g, tmp_path, 1)])
    monkeypatch.setattr(selb, "ckpt_sha", lambda: "ck")
    calls = []

    def run(args, name, env=None, logdir=None):
        calls.append(list(args))
        if args[0] == "training.cli.clean_label_proposals":
            Path(args[args.index("--out") + 1]).write_text("{}")
            _meta(args[args.index("--out") + 1], "ck")
        if args[0] == "training.cli.eval_detector":
            Path(args[args.index("--dump-cands") + 1]).write_bytes(_dump_bytes(g))

    monkeypatch.setattr(selb, "run", run)
    monkeypatch.setattr(selb, "ensure_labels", lambda *a: None)
    selb.props()
    prop = next(c for c in calls if c[0] == "training.cli.clean_label_proposals")
    # --device waits for propose to check the device after the model's first predict (rfdetr
    # 1.12.1 keeps the model on CPU until then); the record still declares cuda
    assert "--device" not in prop and "--no-hwaccel" in prop
    assert _flag(prop, "--expect-weights-sha") == "ck"
    rec = json.loads((selb.OUT / f"props_{g}.inputs.json").read_text())
    assert rec["decoder"] == "software" and rec["device"] == "cuda"

    monkeypatch.setattr(arm, "plan", lambda: None)
    seen = []
    monkeypatch.setattr(
        arm, "run", lambda args, name, env=None: seen.append(list(args))
    )
    for gid in arm.FIT:
        (arm.OUT / f"plan_{gid}.json").write_text(json.dumps({"ranges": [[0, 100]]}))
    monkeypatch.setattr(arm.sg, "write_json_atomic", lambda p, o: None)
    try:
        arm.detect()
    except (SystemExit, FileNotFoundError):
        pass
    d = seen[0]
    assert "--device" not in d and "--no-hwaccel" in d and "--no-tf32" in d
    assert _flag(d, "--expect-weights-sha") == arm.sg.sha256_file(arm.CKPT)
    assert arm.detect_record("g", "ck", "p")["decoder"] == "software"
    # round-9 review 2: what propose would record for detect's own command line is exactly
    # DETECT_ARGS (plus the machine's paths), so import-detect checks every argument
    from training.cli import clean_label_proposals as clp

    got = {}
    monkeypatch.setattr(clp, "cmd_propose", lambda a: got.update(vars(a)))
    monkeypatch.setattr(sys, "argv", ["clean_label_proposals", *d[1:]])
    clp.main()
    got.pop("out")
    assert {
        k: v for k, v in got.items() if k not in arm.DETECT_PATH_ARGS
    } == arm.DETECT_ARGS


def test_choose_without_the_hn4_arms_reads_no_hn4_dump_and_publishes_no_map(
    arm, monkeypatch
):
    """Amendment 4 (2026-12-06): B_cal and hn4_v7 dropped (hn4 dumps record no decoder/device).
    choose scores only B's arms, fits and publishes no score map, and its record verifies."""
    assert arm.HN4_ARMS is False
    _stub_choose(arm, monkeypatch, COUNTS)
    monkeypatch.setattr(
        arm, "fit_map", lambda gids: pytest.fail("fit_map read hn4's dumps")
    )
    monkeypatch.setattr(
        arm, "hn4_frames", lambda gdir: pytest.fail("an hn4 dump was read")
    )
    arm.choose()
    choice = json.loads(arm.CHOICE.read_text())
    assert set(choice["pooled"]) == {"B_selB", "B_selB_window_ko", "B_raw_v7"}
    assert choice["primary"] == "B_selB" and choice["score_map"] is None
    assert choice["original_rule_pick"] is None
    rec = json.loads(arm.COMPLETE.read_text())
    assert rec["score_map"] is None and rec["score_map_sha256"] is None
    assert not arm.MAP_GATE.exists()
    assert arm.verify_problems() == []
    # a record with a map, while B_cal is out of the round, does not verify
    rec["score_map"] = str(arm.MAP_GATE)
    arm.COMPLETE.write_text(json.dumps(rec))
    assert any("amendment 4" in p for p in arm.verify_problems())


def test_plan_without_the_hn4_arms_reads_no_hn4_dump(arm, monkeypatch):
    monkeypatch.setattr(
        arm, "hn4_frames", lambda gdir: pytest.fail("an hn4 dump was read")
    )
    monkeypatch.setattr(arm, "check_fit_games", lambda: None)
    from training.cli import clean_label_proposals as clp

    guards = []
    # round-7 review 2: the gate's frames are the clip's (clip index % 4 == 0 from the first
    # frame of the segment holding the kickoff), untrimmed; round-8 review 2: over the WHOLE
    # clip, pre-kickoff frames included, as ball_detect samples it. Here the kickoff (410) is
    # inside the segment starting at 401, and play ends (800) in that segment (401..900)
    monkeypatch.setattr(
        clp, "in_play_ranges", lambda gj, ko: guards.append(ko) or [(410, 800)]
    )
    segs = [
        {"seg": "s0", "frames": 401, "global_offset": 0},
        {"seg": "s1", "frames": 500, "global_offset": 401},
    ]
    for gid, gdir in arm.FIT.items():
        (gdir / "game.json").write_text(json.dumps({"game_id": gid, "segments": segs}))
        (gdir / "ball_labels.jsonl").write_text("")
    arm.plan()
    assert guards and set(guards) == {0.0}  # no kickoff trim anywhere
    want = list(
        range(401, 901, 4)
    )  # the whole clip, 401 + 4k: 401..409 are pre-kickoff
    assert clp.active_grid({"segments": segs}, 4, 0.0, "clip") == want
    with pytest.raises(SystemExit, match="no kickoff guard"):
        clp.active_grid({"segments": segs}, 4, 15.0, "clip")
    for gid in arm.FIT:
        p = json.loads((arm.OUT / f"plan_{gid}.json").read_text())
        assert p["hn4_dump_sha256"] is None and p["stride"] == 4
        assert (p["ko_guard_s"], p["grid_anchor"], p["frames"]) == (
            0.0,
            "clip",
            len(want),
        )


def test_fold_clip_records_are_the_ones_tile_policy_sim_accepts(arm):
    """Codex round 3 #1: clips() wrote the kickoff-trimmed range (trimmed offset and count, no
    segments), and tile_policy_sim.check_clip_records requires render_gate.half_clip_metas
    exactly, so recipe choice aborted on its first fold. The real check is run here."""
    from training.cli.clean_label_proposals import in_play_ranges
    from training.cli.tile_policy_sim import check_clip_records

    segs = [
        {"seg": f"s{i}", "frames": 400, "global_offset": 400 * i, "w": 8, "h": 4}
        for i in range(3)
    ]
    for gid, gdir in arm.FIT.items():
        gj = {
            "game_id": gid,
            "fps": 20.0,
            "segments": segs,
            "game_state": [
                {"phase": "first_half", "start": ["s0", 50], "end": ["s1", 100],
                 "source": "human"},
                {"phase": "second_half", "start": ["s2", 0], "end": ["s2", 399],
                 "source": "human"},
            ],
        }  # fmt: skip
        (gdir / "game.json").write_text(json.dumps(gj))
        arm.OUT.mkdir(parents=True, exist_ok=True)
        plan = {"ranges": [list(r) for r in in_play_ranges(gj, 15.0)]}
        (arm.OUT / f"plan_{gid}.json").write_text(json.dumps(plan))
        run_dir = arm.OUT / "run"
        run_dir.mkdir(exist_ok=True)
        recs = [json.loads(Path(p).read_text()) for p in arm.clips(run_dir, gid)]
        check_clip_records(recs, gj)  # the old records raised here
        assert [r["segments"] for r in recs] == [["s0", "s1"], ["s2"]]
        # a plan range outside its half is refused, not silently re-anchored
        (arm.OUT / f"plan_{gid}.json").write_text(
            json.dumps({"ranges": [[10, 300], [800, 1199]]})
        )
        with pytest.raises(SystemExit):
            arm.clips(run_dir, gid)


@pytest.mark.parametrize(
    "meta,why",
    [
        ({"device": "cpu"}, "made on device 'cpu'"),
        ({"no_hwaccel": False}, "software decoder"),
        ({"complete": False}, "complete run"),
        (None, "meta.json missing"),
    ],
)
def test_b_dumps_made_on_the_cpu_or_otherwise_are_refused(
    selb, monkeypatch, tmp_path, meta, why
):
    """Codex round 3 #5: the completion records wrote the wrapper's constant device "cuda"
    without reading what propose observed, so a run that fell back to the CPU was certified
    as cuda. Now the observed device, decoder and completion come from propose's meta."""
    g = selb.ALLOWLIST[0]
    monkeypatch.setattr(selb, "games", lambda: [(g, tmp_path, 1)])
    monkeypatch.setattr(selb, "ckpt_sha", lambda: "ck")

    def run(args, name, env=None, logdir=None):
        if args[0] == "training.cli.clean_label_proposals":
            out = args[args.index("--out") + 1]
            Path(out).write_text("{}")
            if meta is not None:
                _meta(out, "ck", **meta)
        if args[0] == "training.cli.eval_detector":
            Path(args[args.index("--dump-cands") + 1]).write_bytes(_dump_bytes(g))

    monkeypatch.setattr(selb, "run", run)
    monkeypatch.setattr(selb, "ensure_labels", lambda *a: None)
    with pytest.raises(SystemExit):
        selb.props()
    assert why in selb.LOG.read_text(encoding="utf-8")
    assert not selb.done_path(g).exists()  # never recorded as produced


def test_a_b_detect_made_on_the_cpu_is_refused_and_not_recorded(arm, monkeypatch):
    """Codex round 3 #5, b_arm detect: the record took DEVICE, not the observed device."""
    monkeypatch.setattr(arm, "plan", lambda: None)
    ck = arm.sg.sha256_file(arm.CKPT)
    for gid in arm.FIT:
        (arm.OUT / f"plan_{gid}.json").write_text(json.dumps({"ranges": [[0, 100]]}))

    def run(args, name, env=None):
        out = args[args.index("--out") + 1]
        Path(out).write_text('{"_frame": 1, "n": 0}\n')
        _meta(out, ck, device="cpu")

    monkeypatch.setattr(arm, "run", run)
    with pytest.raises(SystemExit):
        arm.detect()
    assert not list(arm.OUT.glob("B_*.done.json"))


def test_verify_refuses_a_selector_published_under_another_lineage(
    arm, sela, monkeypatch
):
    """Codex round 3 #6: neither completion check validated the lineage, so a selector trained
    before the prov6 bump verified and fed the gate chains."""
    _stub_choose(arm, monkeypatch, COUNTS)
    arm.choose()
    assert arm.verify_problems() == []
    r = json.loads(arm.COMPLETE.read_text())
    arm.COMPLETE.write_text(json.dumps({**r, "lineage": "CLEAN:prov0"}))
    assert any("lineage 'CLEAN:prov0'" in p for p in arm.verify_problems())
    arm.COMPLETE.write_text(json.dumps({k: v for k, v in r.items() if k != "lineage"}))
    assert any("lineage None" in p for p in arm.verify_problems())
    rec = _publish_a(sela, monkeypatch)
    assert sela.verify_a_problems() == []
    sela.a_complete().write_text(json.dumps({**rec, "lineage": "CLEAN:prov0"}))
    assert any("lineage 'CLEAN:prov0'" in p for p in sela.verify_a_problems())


def test_props_a_remakes_a_current_dump_that_misses_an_in_play_label(
    sela, monkeypatch, tmp_path
):
    """Codex round 3 #8: a dump whose hashes all matched was kept by props, then refused by the
    builder for an in-play person label off its grid, so the promised rebuild of the four
    stale grids never happened. props now remakes it."""
    from training.cli import clean_label_proposals as clp

    made = []
    real = sela.coverage_problems
    monkeypatch.setattr(sela, "run", _fake_eval_detector(sela, made))
    monkeypatch.setattr(sela, "ensure_labels", lambda *a: None)
    monkeypatch.setattr(sela, "coverage_problems", lambda *a: [])
    sela.props_a()  # 12 current, recorded dumps on the grid [0]
    made.clear()
    monkeypatch.setattr(sela, "coverage_problems", real)
    monkeypatch.setattr(clp, "in_play_ranges", lambda gj, ko: [(0, 1000)])
    for g, d, _n in sela.games():
        (Path(d) / "game.json").write_text(
            json.dumps({"game_id": g, "segments": [{"seg": "s0", "global_offset": 0}]})
        )
        # one person's in-play verdict at frame 5: the dumps' grid is [0]
        row = {"seg": "s0", "f": 5, "a": "not_visible", "src": "human"}
        (Path(d) / "ball_labels.jsonl").write_text(json.dumps(row))
    g0 = sela.ALLOWLIST[0]
    assert sela.coverage_problems(g0, sela.games()[0][1], sela.OUT / f"cands_{g0}.pkl")
    sela.props_a()
    assert sorted(made) == sorted(f"dump_{g}" for g in sela.ALLOWLIST)


def test_framecounts_is_a_fail_closed_pre_step_over_the_twelve_games(
    selb, monkeypatch, tmp_path
):
    """Codex round 3 #3: the frame-count pre-step was a reported dry run with no executable
    handoff. It now runs over exactly games() (the 12-game allowlist, or abort), exits 3 on
    any segment whose clip holds other than its declared frames, every time
    (no cache)."""
    from training.data_prep import segment_decode

    monkeypatch.setattr(selb, "GATE", tmp_path)
    gs = []
    for i, g in enumerate(selb.ALLOWLIST):
        d = tmp_path / f"g{i}"
        d.mkdir()
        (d / "game.json").write_text(
            json.dumps({"game_id": g, "segments": [{"seg": "s0", "frames": 10}]})
        )
        (d / "s0.mp4").write_bytes(b"x")
        gs.append((g, d, 1))
    monkeypatch.setattr(selb, "games", lambda: gs)
    counted = []

    def counts(d, segs):
        counted.append(Path(d).name)
        return {"s0": 9 if Path(d).name == "g3" else 10}

    monkeypatch.setattr(segment_decode, "segment_frame_counts", counts)
    with pytest.raises(SystemExit) as e:
        selb.framecounts()
    assert e.value.code == 3 and len(counted) == 12
    log = selb.LOG.read_text(encoding="utf-8")
    assert (
        "MISMATCH " + selb.ALLOWLIST[3] + " s0: game.json declares 10, clip holds 9"
        in log
    )
    # the clip is replaced with a good one: every game is counted again (no cache)
    monkeypatch.setattr(
        segment_decode, "segment_frame_counts",
        lambda d, segs: counted.append(Path(d).name) or {"s0": 10},
    )  # fmt: skip
    counted.clear()
    selb.framecounts()
    assert len(counted) == 12


def test_b_checkpoint_is_pinned_by_digest_in_the_code(arm, selb, monkeypatch, tmp_path):
    """Codex exclusion round 7 #3 (on B's path): detect and props pinned whatever digest they
    found, so a replaced checkpoint with a valid published.json reached the run. B's digest
    is now fixed in the code; anything else is exit 3, and verify refuses a record of it."""
    assert arm.ckpt_sha() == arm.B_CKPT_SHA256
    arm.CKPT.write_bytes(b"a replacement")
    with pytest.raises(SystemExit) as e:
        arm.ckpt_sha()
    assert e.value.code == 3
    real = tmp_path / "B_final" / "checkpoint_best_ema.pth"
    real.parent.mkdir()
    real.write_bytes(b"a replacement")
    monkeypatch.setattr(selb, "ARMS", {**selb.ARMS, "B": (real, tmp_path)})
    monkeypatch.setattr(selb, "CKPT", real)
    with pytest.raises(SystemExit) as e:
        selb.ckpt_sha()
    assert e.value.code == 3
    monkeypatch.setattr(
        selb, "B_CKPT_SHA256", hashlib.sha256(b"a replacement").hexdigest()
    )
    assert selb.ckpt_sha() == selb.B_CKPT_SHA256


def test_verify_refuses_a_selector_published_under_another_exclusion_list(
    arm, sela, monkeypatch
):
    """Codex round 4 (2): a list change that did not bump the lineage left both publications
    verifying; they now record the list they went through and refuse another."""
    from training.data_prep import reference_label_dataset as dd

    _stub_choose(arm, monkeypatch, COUNTS)
    arm.choose()
    assert arm.verify_problems() == []
    rec = _publish_a(sela, monkeypatch)
    assert sela.verify_a_problems() == []
    now = dd.default_exclusions()
    monkeypatch.setattr(
        dd,
        "default_exclusions",
        lambda: SimpleNamespace(sha256="0" * 64, n_targets=now.n_targets),
    )
    assert any("another exclusion list" in p for p in arm.verify_problems())
    assert any("another exclusion list" in p for p in sela.verify_a_problems())
    assert rec["excluded_targets_sha256"] == now.sha256


def test_008c_checks_the_choose_task_runs_this_commits_launcher_before_the_gpu_hours():
    """Round-7 review 1: the registered b_arm_choose action still ran the old
    gate\b_arm_choose.ps1. 008c now requires the task's one action to be exactly
    powershell.exe -File on the queue's copy of the launcher (round-8 review 6: exactly, not a
    substring, which let b_arm_choose.ps1.old.ps1 pass), with the repo's bytes at the pinned
    commit, before any detection runs."""
    import os
    import subprocess

    src = (
        Path(__file__).parents[1] / "training/gate/items/008c_B_dense_fit_games.ps1"
    ).read_text(encoding="utf-8")
    bs = chr(92)
    launcher = f"$launcher = 'G:{bs}pipeline_work{bs}test{bs}gpuq{bs}items{bs}b_arm_choose.ps1'"
    assert launcher in src
    assert ".Arguments -ceq $wantArgs" in src and "$acts.Count -eq 1" in src
    assert (
        f'(Get-FileHash "$repo{bs}training{bs}gate{bs}items{bs}b_arm_choose.ps1").Hash'
        in src
    )
    # both checks come before the frame counts and the GPU detection
    assert src.index("Get-FileHash $launcher") < src.index('b_arm.py" detect')
    # not shutil.which: conftest's autouse mock_file_system patches os.path.exists, which
    # makes which() name a phantom path
    ps = (
        Path(os.environ.get("SystemRoot", "C:/Windows"))
        / "System32/WindowsPowerShell/v1.0/powershell.exe"
    )
    if not ps.is_file():
        pytest.skip("no PowerShell to evaluate the guard")
    lines = src.splitlines()
    want = next(x for x in lines if x.startswith("$wantArgs = "))
    cond = next(x for x in lines if x.startswith("Precondition ($acts.Count"))
    cond = cond[len("Precondition ") : cond.index(') "') + 1]
    for args, ok in (
        (f"-NoProfile -ExecutionPolicy Bypass -File G:{bs}pipeline_work{bs}test{bs}gpuq{bs}items{bs}b_arm_choose.ps1", True),
        (f"-NoProfile -ExecutionPolicy Bypass -File G:{bs}pipeline_work{bs}test{bs}gpuq{bs}items{bs}b_arm_choose.ps1.old.ps1", False),
        (f"-NoProfile -ExecutionPolicy Bypass -File G:{bs}pipeline_work{bs}test{bs}gate{bs}b_arm_choose.ps1", False),
        (f"-Command & G:{bs}x.ps1; -File G:{bs}pipeline_work{bs}test{bs}gpuq{bs}items{bs}b_arm_choose.ps1", False),
    ):  # fmt: skip
        script = (
            f"{launcher}; {want}; "
            f"$acts = @([pscustomobject]@{{Execute='powershell.exe'; Arguments='{args}'}}); "
            f"if {cond} {{ 'YES' }} else {{ 'NO' }}"
        )
        out = subprocess.run(
            [ps, "-NoProfile", "-Command", script], capture_output=True, text=True
        )
        assert out.stdout.strip() == ("YES" if ok else "NO"), (
            args,
            out.stdout,
            out.stderr,
        )


def test_every_gate_item_and_launcher_parses_as_powershell():
    """Round-8 review V1: a deploy script with a stray line could not run at all (a parse
    error, exit 1). Every gate queue item and launcher must parse."""
    import os
    import subprocess

    # not shutil.which: conftest's autouse mock_file_system patches os.path.exists, which
    # makes which() name a phantom path
    ps = (
        Path(os.environ.get("SystemRoot", "C:/Windows"))
        / "System32/WindowsPowerShell/v1.0/powershell.exe"
    )
    if not ps.is_file():
        pytest.skip("no PowerShell parser here")
    items = sorted((Path(__file__).parents[1] / "training/gate/items").glob("*.ps1"))
    assert len(items) >= 10
    for f in items:
        script = (
            "$e=$null;$t=$null;"
            f"[void][System.Management.Automation.Language.Parser]::ParseFile('{f}',[ref]$t,[ref]$e);"
            "$e.Count"
        )
        out = subprocess.run(
            [ps, "-NoProfile", "-Command", script], capture_output=True, text=True
        )
        assert out.stdout.strip() == "0", (f.name, out.stdout, out.stderr)


def test_fold_replay_scores_labels_between_the_kickoff_and_the_first_candidate():
    """Round-8 review 2: the fold kept a label only inside the dump's first..last frame, so an
    in-play label before the first candidate was dropped while the live chain scored it. Every
    in-play label inside its clip is scored; out-of-play and out-of-clip labels are not."""
    from training.cli.tile_policy_sim import in_play_labels

    clips = [
        {"half": 1, "play": [410, 800], "g_offset": 401, "n_frames": 500},
        {"half": 2, "play": [1010, 1300], "g_offset": 1001, "n_frames": 400},
    ]
    balls = dict.fromkeys((405, 410, 411, 800, 801, 1009, 1010, 1300, 1450), (1.0, 2.0))
    assert [g for g, _ in in_play_labels(balls, clips)] == [410, 411, 800, 1010, 1300]


def test_import_detect_adopts_a_complete_propose_run_made_elsewhere(
    arm, monkeypatch, tmp_path
):
    """EXP-BALL-79 operational amendment (2026-12-06): the dense fit-game detection runs whole
    on one other GPU, and its dumps are imported. An import is accepted only when the dump is a
    complete propose run with detect's own arguments, on this game.json and this plan's frames,
    from B's checkpoint on cuda; detect then keeps it and choose's input check passes."""
    monkeypatch.setattr(arm, "check_fit_games", lambda: None)
    from training.cli import clean_label_proposals as clp

    monkeypatch.setattr(clp, "in_play_ranges", lambda gj, ko: [(410, 800)])
    segs = [
        {"seg": "s0", "frames": 401, "global_offset": 0},
        {"seg": "s1", "frames": 500, "global_offset": 401},
    ]
    ck = arm.sg.sha256_file(arm.CKPT)
    grid = clp.active_grid({"segments": segs}, 4, 0.0, "clip")
    src = tmp_path / "from_fop"
    src.mkdir()

    from training.data_prep import store_versions as sv

    # recordings by content (the ledger itself is store_versions' own, tested there)
    monkeypatch.setattr(
        sv,
        "video_identity",
        lambda p: {"sha256": hashlib.sha256(Path(p).read_bytes()).hexdigest()},
    )

    def make(gid, seg_shas=None, **over):
        gdir = arm.FIT[gid]
        (gdir / "game.json").write_text(json.dumps({"game_id": gid, "segments": segs}))
        (gdir / "ball_labels.jsonl").write_text("")
        for s in segs:
            (gdir / f"{s['seg']}.mp4").write_bytes(f"{gid} {s['seg']}".encode())
        jl = src / f"B_{gid}.jsonl"
        jl.write_text("".join(json.dumps({"_frame": g}) + chr(10) for g in grid))
        meta = {
            "game_id": gid,
            "producer": {"device": "cuda:0", "weights_sha256": ck},
            "args": {
                **arm.DETECT_ARGS,
                "expect_weights_sha": ck,
                "game_dir": "D:/x",
                "weights": "D:/ck.pth",
            }
            | over,
            "game_json_sha256": hashlib.sha256(
                (gdir / "game.json").read_bytes()
            ).hexdigest(),
            "frames_sha256": hashlib.sha256(json.dumps(grid).encode()).hexdigest(),
            "segments": seg_shas
            or {
                s["seg"]: hashlib.sha256(f"{gid} {s['seg']}".encode()).hexdigest()
                for s in segs
            },
            "legacy_resumed": False,
            "complete": True,
            "jsonl_sha256": hashlib.sha256(jl.read_bytes()).hexdigest(),
        }
        Path(str(jl) + ".meta.json").write_text(json.dumps(meta))

    for gid in arm.FIT:
        make(gid)
    arm.import_detect(str(src), "RTX 3060 Ti")
    arm.check_detect_inputs(ck)  # what choose requires
    for gid in arm.FIT:
        assert json.loads((arm.OUT / f"B_{gid}.produced_on.json").read_text())[
            "gpu"
        ] == ("RTX 3060 Ti")
    # detect keeps them: no propose runs
    monkeypatch.setattr(arm, "run", lambda *a, **k: pytest.fail("propose re-ran"))
    arm.detect()
    # a dump made with other arguments (tiles; top_k, round-9 review 2; an argument detect
    # does not set) or on other frames is refused, nothing imported
    g = next(iter(arm.FIT))
    for over in ({"tile": 640}, {"top_k": 1}, {"some_new_option": 3}):
        make(g, **over)
        with pytest.raises(SystemExit) as e:
            arm.import_detect(str(src), "RTX 3060 Ti")
        assert e.value.code == 3, over
    # round-9 review 3: made from other copies of the recordings (same names, other bytes)
    make(g, seg_shas={"s0": "0" * 64, "s1": "1" * 64})
    with pytest.raises(SystemExit) as e:
        arm.import_detect(str(src), "RTX 3060 Ti")
    assert e.value.code == 3
    assert "made from other recordings of segments ['s0', 's1']" in arm.LOG.read_text()
    make(g)
    m = json.loads((src / f"B_{g}.jsonl.meta.json").read_text())
    m["frames_sha256"] = "0" * 64
    (src / f"B_{g}.jsonl.meta.json").write_text(json.dumps(m))
    with pytest.raises(SystemExit) as e:
        arm.import_detect(str(src), "RTX 3060 Ti")
    assert e.value.code == 3


def _fit_import_src(arm, monkeypatch, tmp_path, name):
    """A directory of complete fit-game propose runs made elsewhere (as the import test above)."""
    monkeypatch.setattr(arm, "check_fit_games", lambda: None)
    from training.cli import clean_label_proposals as clp
    from training.data_prep import store_versions as sv

    monkeypatch.setattr(clp, "in_play_ranges", lambda gj, ko: [(410, 800)])
    monkeypatch.setattr(
        sv,
        "video_identity",
        lambda p: {"sha256": hashlib.sha256(Path(p).read_bytes()).hexdigest()},
    )
    segs = [
        {"seg": "s0", "frames": 401, "global_offset": 0},
        {"seg": "s1", "frames": 500, "global_offset": 401},
    ]
    ck = arm.sg.sha256_file(arm.CKPT)
    grid = clp.active_grid({"segments": segs}, 4, 0.0, "clip")
    src = tmp_path / name
    src.mkdir()
    for gid, gdir in arm.FIT.items():
        (gdir / "game.json").write_text(json.dumps({"game_id": gid, "segments": segs}))
        (gdir / "ball_labels.jsonl").write_text("")
        for s in segs:
            (gdir / f"{s['seg']}.mp4").write_bytes(f"{gid} {s['seg']}".encode())
        jl = src / f"B_{gid}.jsonl"
        jl.write_text("".join(json.dumps({"_frame": g}) + chr(10) for g in grid))
        meta = {
            "game_id": gid,
            "producer": {"device": "cuda:0", "weights_sha256": ck},
            "args": {**arm.DETECT_ARGS, "expect_weights_sha": ck, "game_dir": "x"}
            | {"weights": "w"},
            "game_json_sha256": hashlib.sha256(
                (gdir / "game.json").read_bytes()
            ).hexdigest(),
            "frames_sha256": hashlib.sha256(json.dumps(grid).encode()).hexdigest(),
            "segments": {
                s["seg"]: hashlib.sha256(f"{gid} {s['seg']}".encode()).hexdigest()
                for s in segs
            },
            "legacy_resumed": False,
            "complete": True,
            "jsonl_sha256": hashlib.sha256(jl.read_bytes()).hexdigest(),
        }
        Path(str(jl) + ".meta.json").write_text(json.dumps(meta))
    return src, ck


def test_import_detect_takes_each_fold_from_its_own_gpu(arm, monkeypatch, tmp_path):
    """Amendment 2026-12-06 ~21:25: one fold per GPU. Each fit game is imported on its own,
    with its own producing GPU recorded; importing one leaves the other untouched; choose's
    input check passes only once both are in; detect then keeps both."""
    src_a, ck = _fit_import_src(arm, monkeypatch, tmp_path, "from_fop")
    src_b, _ = _fit_import_src(arm, monkeypatch, tmp_path, "from_4070")
    g1, g2 = list(arm.FIT)
    arm.import_detect(str(src_a), "NVIDIA GeForce RTX 3060 Ti", games=[g1])
    assert not (arm.OUT / f"B_{g2}.jsonl").exists()
    with pytest.raises(SystemExit) as e:
        arm.check_detect_inputs(ck)  # the other fold is not in yet
    assert e.value.code == 3
    arm.import_detect(str(src_b), "NVIDIA GeForce RTX 4070 Laptop GPU", games=[g2])
    arm.check_detect_inputs(ck)
    gpus = {
        g: json.loads((arm.OUT / f"B_{g}.produced_on.json").read_text())["gpu"]
        for g in (g1, g2)
    }
    assert gpus == {
        g1: "NVIDIA GeForce RTX 3060 Ti",
        g2: "NVIDIA GeForce RTX 4070 Laptop GPU",
    }
    monkeypatch.setattr(arm, "run", lambda *a, **k: pytest.fail("propose re-ran"))
    arm.detect()
    # only fit games, each once; a refused game imports nothing
    for bad in ([], ["heat__2026.07.06_vs_Chili_Vortex_away"], [g1, g1]):
        with pytest.raises(SystemExit):
            arm.import_detect(str(src_a), "x", games=bad)
    m = json.loads((src_a / f"B_{g1}.jsonl.meta.json").read_text())
    m["args"]["no_tf32"] = False
    (src_a / f"B_{g1}.jsonl.meta.json").write_text(json.dumps(m))
    before = (arm.OUT / f"B_{g1}.jsonl.meta.json").read_bytes()
    with pytest.raises(SystemExit) as e:
        arm.import_detect(str(src_a), "x", games=[g1])
    assert e.value.code == 3
    assert (arm.OUT / f"B_{g1}.jsonl.meta.json").read_bytes() == before


def test_props_import_args_are_what_propose_records_for_props_argv_with_no_tf32(
    selb, monkeypatch
):
    """The import's argument set is exactly what propose records for selB's own command plus
    --no-tf32 (an argument missing from the set would be refused, one extra ignored)."""
    from training.cli import clean_label_proposals as clp

    got = {}
    monkeypatch.setattr(clp, "cmd_propose", lambda a: got.update(vars(a)))
    argv = selb.props_argv("ck", "D:/g", Path("o.jsonl"))
    monkeypatch.setattr(sys, "argv", ["clean_label_proposals", *argv[1:], "--no-tf32"])
    clp.main()
    got.pop("out")
    assert {
        k: v for k, v in got.items() if k not in selb.PROPS_PATH_ARGS
    } == selb.PROPS_IMPORT_ARGS


def _props_import_src(selb, monkeypatch, tmp_path, gids, **over):
    from training.cli import clean_label_proposals as clp
    from training.data_prep import store_versions as sv

    monkeypatch.setattr(
        sv,
        "video_identity",
        lambda p: {"sha256": hashlib.sha256(Path(p).read_bytes()).hexdigest()},
    )
    src = tmp_path / "from_fop"
    src.mkdir(exist_ok=True)
    games = []
    for gid in gids:
        gd = tmp_path / "g" / gid
        if not gd.exists():
            gd.parent.mkdir(exist_ok=True)
            _propose_game(gd.parent, gid).rename(gd)
            (gd / "s0.mp4").write_bytes(gid.encode())
        games.append((gid, gd, 4))
        jl = src / f"props_{gid}.jsonl"
        jl.write_text("".join(json.dumps({"_frame": g}) + "\n" for g in (4, 8, 12, 16)))
        meta = {
            "game_id": gid,
            "producer": {"device": "cuda:0", "weights_sha256": "ck"},
            "args": {**selb.PROPS_IMPORT_ARGS, "expect_weights_sha": "ck"}
            | {"game_dir": "x", "weights": "w"}
            | over,
            "game_json_sha256": hashlib.sha256(
                (gd / "game.json").read_bytes()
            ).hexdigest(),
            "frames_sha256": hashlib.sha256(
                json.dumps([4, 8, 12, 16]).encode()
            ).hexdigest(),
            "segments": clp.segment_identities(
                gd, json.loads((gd / "game.json").read_text())["segments"]
            ),
            "legacy_resumed": False,
            "complete": True,
            "jsonl_sha256": hashlib.sha256(jl.read_bytes()).hexdigest(),
        }
        Path(str(jl) + ".meta.json").write_text(json.dumps(meta))
    monkeypatch.setattr(selb, "games", lambda: games)
    monkeypatch.setattr(selb, "ckpt_sha", lambda: "ck")
    return src


def test_import_props_then_props_makes_the_dumps_here_without_propose(
    selb, monkeypatch, tmp_path
):
    """008b made on another GPU (amendment 2026-12-06 ~21:25): every training game's complete
    propose run is checked, then copied in with its GPU recorded; props then runs only the CPU
    dump step on them, never propose; the completion record binds the imported proposals."""
    gids = list(selb.ALLOWLIST[:2])
    src = _props_import_src(selb, monkeypatch, tmp_path, gids)
    selb.import_props(str(src), "NVIDIA GeForce RTX 3060 Ti")
    made = []

    def run(args, name, env=None, logdir=None):
        made.append(args[0])
        assert args[0] == "training.cli.eval_detector", "propose ran on an import"
        g = name.removeprefix("dump_")
        Path(args[args.index("--dump-cands") + 1]).write_bytes(_dump_bytes(g))

    monkeypatch.setattr(selb, "run", run)
    monkeypatch.setattr(selb, "ensure_labels", lambda *a: None)
    selb.props()
    assert made == ["training.cli.eval_detector"] * 2
    for g in gids:
        po = json.loads((selb.OUT / f"props_{g}.produced_on.json").read_text())
        assert (
            po["gpu"] == "NVIDIA GeForce RTX 3060 Ti"
            and po["observed_device"] == "cuda:0"
        )
        assert selb.produced_problems(g, selb.OUT / f"cands_{g}.pkl") == []
    # an imported file changed afterwards is refused, not re-proposed over
    (selb.OUT / f"cands_{gids[0]}.pkl").unlink()
    with open(selb.OUT / f"props_{gids[0]}.jsonl", "a") as f:
        f.write("\n")
    with pytest.raises(SystemExit):
        selb.props()


@pytest.mark.parametrize(
    "over,why",
    [
        ({"no_tf32": False}, "no_tf32"),
        ({"stride": 4}, "stride"),
        ({"new_option": 1}, "not one the import allows"),
        ({"expect_weights_sha": "other"}, "pinned checkpoint"),
    ],
)
def test_import_props_refuses_any_other_run_and_copies_nothing(
    selb, monkeypatch, tmp_path, over, why
):
    gids = list(selb.ALLOWLIST[:2])
    src = _props_import_src(selb, monkeypatch, tmp_path, gids)
    m = json.loads((src / f"props_{gids[1]}.jsonl.meta.json").read_text())
    m["args"] |= over
    (src / f"props_{gids[1]}.jsonl.meta.json").write_text(json.dumps(m))
    with pytest.raises(SystemExit) as e:
        selb.import_props(str(src), "gpu")
    assert e.value.code == 3 and why in selb.LOG.read_text()
    assert not list(
        selb.OUT.glob("props_*.jsonl")
    )  # the good first game was not copied


def test_import_props_refuses_other_frames_or_recordings(selb, monkeypatch, tmp_path):
    gids = list(selb.ALLOWLIST[:1])
    src = _props_import_src(selb, monkeypatch, tmp_path, gids)
    mp = src / f"props_{gids[0]}.jsonl.meta.json"
    good = mp.read_text()
    for key, val, why in (
        ("frames_sha256", "0" * 64, "human-labelled frames"),
        ("segments", {"s0": "0" * 64}, "other recordings"),
        ("game_json_sha256", "0" * 64, "another game.json"),
    ):
        m = json.loads(good)
        m[key] = val
        mp.write_text(json.dumps(m))
        with pytest.raises(SystemExit) as e:
            selb.import_props(str(src), "gpu")
        assert e.value.code == 3 and why in selb.LOG.read_text(), key
