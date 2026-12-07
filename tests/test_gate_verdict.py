"""Release-gate verdict: score selection, input binding and PASS-flag re-validation."""

import json
import math
from pathlib import Path

import pytest

from training.cli import gate_verdict as gv

SPC, NIA, CHI = gv.GAME_IDS
ARM = "B_selB"


def inputs(gid: str, model: str = ARM, **over) -> dict:
    base = {
        "truth_set": gv.truth_set_name(gid),
        "truth_manifest_sha256": f"man-{gid}",
        "labels_sha256": f"lab-{gid}",
        "render_gate_sha256": "rg",
        "halves": {
            f"{gid}__h1": {
                "chain_model": model,
                "chain_inputs_sha256": "ci",
                "detections_sha256": "det",
                "detector_model": {"source": "path", "selector_sha256": None},
                "detector_onnx_sha256": "onnx",
                "selector_sha256": "sel",
                "camera_path_sha256": "cam",
                "configs": {"plan": {"plan_zoom_scale": 0.9}},
            }
        },
    }
    base.update(over)
    return base


def score(
    model: str, gid: str, k: int, n: int, inp: dict | None = None, **over
) -> dict:
    rec = {
        "model": model,
        "game_id": gid,
        "truth_set": gv.truth_set_name(gid),
        "counts": {
            "in": k,
            "out": n - k,
            "not_visible": 0,
            "out_of_play": 0,
            "unjudged": 0,
        },
        "scored": n,
        "in_frame": k / n,
        "truth_rows": {"rows_read": n, "frames": n, "repeats_dropped": 0},
        "inputs": inputs(gid, model) if inp is None else inp,
    }
    rec.update(over)
    return rec


def rec(model: str, gid: str, k: int, n: int, **kw) -> tuple[str, dict]:
    return gv.score_filename(model, gid), score(model, gid, k, n, **kw)


CURRENT = {g: inputs(g) for g in gv.GAME_IDS}
ALL_PASS = [rec(ARM, g, 190, 200) for g in gv.GAME_IDS]


def run(records, model=ARM, current=CURRENT):
    sel = gv.select_scores(records, model, current)
    return sel, gv.verdict(sel)


# ------------------------------------------------------------------ the reported bug


def old_pooled(records, model, n_games=3):
    """The scorer's logic before the fix: every {model}__*.json counted, games = file count."""
    rs = [r for name, r in records if name.startswith(f"{model}__")]
    k, n = sum(r["counts"]["in"] for r in rs), sum(r["scored"] for r in rs)
    return len(rs) == n_games and k / n >= 0.90


def codex_case():
    """Two approved holdouts + one unrelated cached file under the arm's prefix; Chili missing."""
    other = "heat__2026.06.07_vs_BU15_-_Flaitz_away"
    return [
        rec(ARM, SPC, 190, 200),
        rec(ARM, NIA, 192, 200),
        (gv.score_filename(ARM, other), score(ARM, other, 190, 200)),
    ]


def test_codex_case_passed_under_the_old_logic():
    assert old_pooled(codex_case(), ARM) is True  # the bug: 95.33% with Chili missing


def test_codex_case_does_not_pass():
    sel, v = run(codex_case())
    assert not v["passes"] and not v["complete"]
    assert f"{CHI}: no score" in sel.problems
    assert any("not an approved holdout" in i for i in sel.ignored)
    assert v["n"] == 400  # the unrelated file is never counted


# ------------------------------------------------------------------ selection


def test_all_three_valid_passes():
    sel, v = run(ALL_PASS)
    assert v["passes"] and v["complete"] and (v["k"], v["n"]) == (570, 600)
    assert not sel.problems and not sel.stale


def test_missing_game():
    sel, v = run(ALL_PASS[:2])
    assert not v["passes"] and f"{CHI}: no score" in sel.problems


def test_duplicate_two_files_claim_one_game():
    dup = ("B_selB__copy_of_chili.json", score(ARM, CHI, 200, 200))
    sel, v = run(ALL_PASS + [dup])
    assert not v["passes"]
    assert any("2 scores claim this game" in p for p in sel.problems)


def test_wrong_filename_for_the_right_game():
    misnamed = ("B_selB__chili.json", score(ARM, CHI, 190, 200))
    sel, v = run(ALL_PASS[:2] + [misnamed])
    assert not v["passes"]
    assert any("is not named" in p for p in sel.problems)


def test_unrelated_game_is_ignored_not_counted():
    other = (
        "B_selB__heat__2026.05.30_vs_Fairport_away.json",
        score(ARM, "heat__2026.05.30_vs_Fairport_away", 0, 200),
    )
    sel, v = run(ALL_PASS + [other])
    assert v["passes"] and (v["k"], v["n"]) == (570, 600)
    assert len(sel.ignored) == 1


def test_wrong_arm_inside_the_file():
    wrong = (gv.score_filename(ARM, CHI), score("B", CHI, 199, 200))
    sel, v = run(ALL_PASS[:2] + [wrong])
    assert not v["passes"]
    assert any("holds model 'B'" in p for p in sel.problems)


def test_other_arms_files_are_ignored():
    sel, v = run(ALL_PASS + [rec("B", g, 0, 200) for g in gv.GAME_IDS])
    assert v["passes"] and len(sel.ignored) == 3


def test_unreadable_file_under_the_arms_name_blocks():
    sel, v = run(ALL_PASS + [("B_selB__junk.json", None)])
    assert not v["passes"] and any("unreadable" in p for p in sel.problems)


def test_wrong_truth_set_blocks():
    bad = rec(
        ARM, CHI, 190, 200, truth_set="heat__2026.07.06_vs_Chili_Vortex_away__other"
    )
    sel, v = run(ALL_PASS[:2] + [bad])
    assert not v["passes"] and any("truth set" in p for p in sel.problems)


def test_malformed_counts_block():
    bad = rec(ARM, CHI, 190, 200, scored=150)
    sel, v = run(ALL_PASS[:2] + [bad])
    assert not v["passes"] and any("malformed counts" in p for p in sel.problems)


def test_current_inputs_unavailable_blocks():
    sel, v = run(ALL_PASS, current={**CURRENT, CHI: None})
    assert not v["passes"] and any("unavailable" in p for p in sel.problems)


# ------------------------------------------------------------------ stale inputs


def _halves(gid, **h):
    base = inputs(gid)["halves"][f"{gid}__h1"]
    return {f"{gid}__h1": {**base, **h}}


STALE_CASES = {
    "truth_manifest": {"truth_manifest_sha256": "changed"},
    "labels": {"labels_sha256": "changed"},
    "detections": {"halves": _halves(CHI, detections_sha256="changed")},
    "detector_model": {
        "halves": _halves(
            CHI, detector_model={"source": "path", "selector_sha256": "x"}
        )
    },
    "detector_onnx": {"halves": _halves(CHI, detector_onnx_sha256="changed")},
    "selector": {"halves": _halves(CHI, selector_sha256="changed")},
    "selector_to_heuristic": {"halves": _halves(CHI, selector_sha256=None)},
    "camera_path": {"halves": _halves(CHI, camera_path_sha256="changed")},
    "chain_inputs": {"halves": _halves(CHI, chain_inputs_sha256="changed")},
    "planner_zoom": {
        "halves": _halves(CHI, configs={"plan": {"plan_zoom_scale": 1.2}})
    },
}


@pytest.mark.parametrize("kind", sorted(STALE_CASES))
def test_stale_fingerprint_blocks_and_is_set_aside(kind):
    current = {**CURRENT, CHI: inputs(CHI, **STALE_CASES[kind])}
    sel, v = run(ALL_PASS, current=current)
    assert not v["passes"]
    assert sel.stale == [gv.score_filename(ARM, CHI)]
    assert any("inputs changed" in p for p in sel.problems)


def test_unbound_legacy_score_is_stale():
    legacy = (
        gv.score_filename(ARM, CHI),
        {k: v for k, v in score(ARM, CHI, 190, 200).items() if k != "inputs"},
    )
    sel, v = run(ALL_PASS[:2] + [legacy])
    assert not v["passes"] and sel.stale == [gv.score_filename(ARM, CHI)]
    assert any("unbound" in p for p in sel.problems)


# ------------------------------------------------------------------ threshold and arms


def test_info_only_arm_at_or_above_090_never_passes():
    recs = [rec("champion", g, 200, 200) for g in gv.GAME_IDS]
    sel, v = run(
        recs, model="champion", current={g: inputs(g, "champion") for g in gv.GAME_IDS}
    )
    assert v["complete"] and not v["passes"]
    with pytest.raises(ValueError):
        gv.flag_payload(v, CURRENT, "s", "t")


def test_exact_090_passes():
    recs = [rec(ARM, SPC, 180, 200), rec(ARM, NIA, 180, 200), rec(ARM, CHI, 180, 200)]
    _, v = run(recs)
    assert (v["k"], v["n"]) == (540, 600) and v["passes"]


def test_08999_fails():
    # 8999/10000 pooled
    recs = [
        rec(ARM, SPC, 3000, 3334),
        rec(ARM, NIA, 3000, 3333),
        rec(ARM, CHI, 2999, 3333),
    ]
    _, v = run(recs)
    assert (v["k"], v["n"]) == (8999, 10000) and not v["passes"]
    assert any("below 0.90" in r for r in v["reasons"])


def test_threshold_is_integer_exact():
    assert gv.passes_threshold(9, 10) and not gv.passes_threshold(8999, 10000)
    assert not gv.passes_threshold(0, 0)
    # a float comparison would be fragile here; the integer test is exact
    assert gv.passes_threshold(27, 30) and math.isclose(27 / 30, 0.9)


# ------------------------------------------------------------------ PASS flags


def valid_flag(arm=ARM) -> str:
    _, v = run([rec(arm, g, 190, 200) for g in gv.GAME_IDS], model=arm)
    return json.dumps(gv.flag_payload(v, CURRENT, "scorer", "2026-12-08 12:30"))


def current_verdict(arm=ARM, records=None):
    return run(records or [rec(arm, g, 190, 200) for g in gv.GAME_IDS], model=arm)[1]


def test_valid_flag_is_honoured():
    ok, why = gv.validate_flag(valid_flag(), current_verdict(), CURRENT)
    assert ok, why
    f = json.loads(valid_flag())
    assert "ACCURACY gate only" in f["scope"] and set(f["inputs"]) == set(gv.GAME_IDS)


def test_flag_with_stale_inputs_is_ignored():
    cur = {**CURRENT, NIA: inputs(NIA, labels_sha256="changed")}
    ok, why = gv.validate_flag(valid_flag(), current_verdict(), cur)
    assert not ok and NIA in why


def test_flag_whose_recomputed_verdict_no_longer_passes_is_ignored():
    now = current_verdict(records=[rec(ARM, g, 100, 200) for g in gv.GAME_IDS])
    ok, why = gv.validate_flag(valid_flag(), now, CURRENT)
    assert not ok and "does not pass" in why


@pytest.mark.parametrize("arm", ["B", "champion"])
def test_unrelated_arm_flag_is_ignored(arm):
    f = json.loads(valid_flag())
    f["arm"] = arm
    ok, why = gv.validate_flag(json.dumps(f), {"model": arm}, CURRENT)
    assert not ok and "not selectable" in why


@pytest.mark.parametrize(
    "text",
    ["", "B_selB pooled in frame 570/600 = 0.950 >= 0.90", "{not json", "[]", "null"],
)
def test_garbage_or_legacy_flag_is_ignored(text):
    ok, _ = gv.validate_flag(text, current_verdict(), CURRENT)
    assert not ok


def test_flag_missing_a_game_is_ignored():
    f = json.loads(valid_flag())
    del f["inputs"][CHI]
    ok, why = gv.validate_flag(json.dumps(f), current_verdict(), CURRENT)
    assert not ok and "three holdouts" in why


# ------------------------------------------------------------------ I/O binding on disk


def _chain(tmp: Path, name: str, cam: str = "cam") -> Path:
    wd = tmp / "chain" / ARM / name
    wd.mkdir(parents=True)
    (wd / "detections.json").write_text(
        json.dumps({"n_frames": 4, "model": {"source": "path"}})
    )
    (wd / "trajectory.json").write_text("{}")
    (wd / "camera_path.json").write_text(cam)
    return wd


def _both_halves(wd):
    """A game is scored on its two named halves: h2 beside h1, holding the same outputs."""
    h2 = wd.with_name(wd.name.replace("__h1", "__h2"))
    for f in wd.rglob("*"):
        if f.is_file():
            (h2 / f.relative_to(wd)).parent.mkdir(parents=True, exist_ok=True)
            (h2 / f.relative_to(wd)).write_bytes(f.read_bytes())
    return [wd, h2]


def _record(wds, ins):
    for w in wds:
        gv.write_chain_record(w, ins)


def _manifest(truth, game_id, game_dir=None, **extra):
    m = {"game_id": game_id, **extra}
    if game_dir is not None:
        m["clip"] = str(game_dir)
    (truth / "manifest.json").write_text(json.dumps(m))


def test_chain_record_adopt_then_ok_then_mismatch(tmp_path):
    wd = _chain(tmp_path, f"{CHI}__h1")
    ins = {"model": ARM, "selector_path": None, "zoom": None}
    assert gv.check_chain(wd, ins) == ("adopt", [])
    gv.write_chain_record(wd, ins)
    assert gv.check_chain(wd, ins) == ("ok", [])
    # an input changes
    state, keys = gv.check_chain(wd, {**ins, "zoom": 1.2})
    assert state == "mismatch" and keys == ["inputs.zoom"]
    # an output changes under the same inputs
    (wd / "camera_path.json").write_text("other")
    state, keys = gv.check_chain(wd, ins)
    assert state == "mismatch" and keys == ["outputs.camera_path.json"]


def test_score_inputs_track_every_kind_on_disk(tmp_path):
    truth = tmp_path / gv.truth_set_name(CHI)
    truth.mkdir()
    _manifest(truth, CHI)
    sel = tmp_path / "sel.npz"
    sel.write_bytes(b"s1")
    wd = _chain(tmp_path, f"{CHI}__h1")
    pair = _both_halves(wd)
    assert gv.score_inputs(truth, pair) is None  # unbound: no chain_inputs.json yet
    ins = {
        "selector_path": str(sel),
        "selector_sha256": gv.sha256_file(sel),
        "zoom": None,
        "detector_onnx_sha256": "o",
    }
    _record(pair, ins)
    a = gv.score_inputs(truth, pair)
    assert a["labels_sha256"] is None
    # truth changes: the score's fingerprint changes
    for change in (
        lambda: (truth / "labels.json").write_text("[1]"),
        lambda: _manifest(truth, CHI, x=1),
    ):
        before = gv.score_inputs(truth, pair)
        change()
        after = gv.score_inputs(truth, pair)
        assert after is not None and after != before
    # chain changes after the chain ran: the chain is stale, so no score can bind to it
    for change in (
        lambda: sel.write_bytes(b"s2"),
        lambda: (wd / "camera_path.json").write_text("cam2"),
        lambda: (wd / "detections.json").write_text(
            json.dumps({"n_frames": 4, "model": {"source": "x"}})
        ),
    ):
        _record(pair, {**ins, "selector_sha256": gv.sha256_file(sel)})
        assert gv.score_inputs(truth, pair) is not None
        change()
        assert gv.score_inputs(truth, pair) is None
    # re-recorded (as gate_run does after re-running the chain), it binds again with new hashes
    _record(pair, {**ins, "selector_sha256": gv.sha256_file(sel)})
    b2 = gv.score_inputs(truth, pair)
    assert b2 is not None and b2 != a
    # round-7 review: one half, the same half twice, or another game's halves are no game
    assert gv.score_inputs(truth, [wd]) is None
    assert gv.score_inputs(truth, [wd, wd]) is None
    other = tmp_path / gv.truth_set_name(SPC)
    other.mkdir()
    _manifest(other, SPC)
    assert gv.score_inputs(other, pair) is None


def test_evaluate_and_flag_file_end_to_end(tmp_path):
    scores = tmp_path / "scores"
    scores.mkdir()
    for name, r in ALL_PASS:
        (scores / name).write_text(json.dumps(r))
    (scores / "B_selB__heat__2026.06.07_vs_BU15_-_Flaitz_away.json").write_text(
        json.dumps(score(ARM, "heat__2026.06.07_vs_BU15_-_Flaitz_away", 0, 200))
    )
    stale_dir = scores / "stale" / "x"
    stale_dir.mkdir(parents=True)
    (stale_dir / gv.score_filename(ARM, CHI)).write_text(
        "{}"
    )  # set-aside files are never read

    def inputs_for(model, gid):
        return CURRENT[gid]

    _, v, cur = gv.evaluate(ARM, scores, inputs_for)
    assert v["passes"] and (v["k"], v["n"]) == (570, 600)
    flag = tmp_path / "PASS_B_selB"
    flag.write_text(json.dumps(gv.flag_payload(v, cur, "s", "t")))
    assert gv.check_flag_file(flag, scores, inputs_for)[0]
    (tmp_path / "PASS_B").write_text(flag.read_text().replace('"B_selB"', '"B"'))
    assert not gv.check_flag_file(tmp_path / "PASS_B", scores, inputs_for)[0]
    (tmp_path / "PASS_old").write_text("B_selB pooled in frame 570/600")
    assert not gv.check_flag_file(tmp_path / "PASS_old", scores, inputs_for)[0]
    # a renamed copy of a valid flag does not count
    (tmp_path / "PASS_B_selB.bak").write_text(flag.read_text())
    ok, why = gv.check_flag_file(tmp_path / "PASS_B_selB.bak", scores, inputs_for)
    assert not ok and "does not match its arm" in why
    # inputs unavailable now (e.g. the chain went stale)
    ok, why = gv.check_flag_file(
        flag, scores, lambda m, g: None if g == CHI else CURRENT[g]
    )
    assert not ok and "unavailable" in why
    (scores / gv.score_filename(ARM, CHI)).unlink()
    assert not gv.check_flag_file(flag, scores, inputs_for)[0]


def test_gate_inputs_for_needs_every_half_bound(tmp_path):
    clips = tmp_path / "clips"
    clips.mkdir()
    for h in (1, 2):
        (clips / f"{CHI}__h{h}.mp4").write_bytes(b"")
    truth = tmp_path / "fl" / gv.truth_set_name(CHI)
    truth.mkdir(parents=True)
    gd = tmp_path / "game"
    gd.mkdir()
    (gd / "game.json").write_text("{}")
    _manifest(truth, CHI, gd)
    f = gv.gate_inputs_for(tmp_path / "chain", clips, tmp_path / "fl", {CHI: str(gd)})
    assert f(ARM, CHI) is None  # no chains

    def bound(h, clip_rec=None):
        w = _chain(tmp_path, f"{CHI}__{h}")
        (clips / f"{CHI}__{h}.json").write_text(json.dumps({"half": int(h[1])}))
        (w / "gate_clip.json").write_text(json.dumps({"half": int(h[1])}))
        gv.write_chain_record(w, {"selector_path": None, "zoom": None,
                                  "gate_clip_sha256": gv.sha256_file(clips / f"{CHI}__{h}.json"),
                                  "clip": clip_rec or {"name": f"{CHI}__{h}.mp4",
                                                       "sha256": gv.sha256_file(clips / f"{CHI}__{h}.mp4")}})  # fmt: skip
        return w

    w1 = bound("h1")
    assert f(ARM, CHI) is None  # h2 missing
    bound("h2")
    got = f(ARM, CHI)
    assert set(got["halves"]) == {f"{CHI}__h1", f"{CHI}__h2"}
    assert got["game_json_sha256"] == gv.sha256_file(gd / "game.json")
    assert f(ARM, SPC) is None  # no clips for that game here
    # round-7 review (4): the score reads the configured game dir; a truth set made from
    # another dir (its manifest's clip) is not this game's fingerprint
    other = tmp_path / "other_game"
    other.mkdir()
    (other / "game.json").write_text("{}")
    assert (
        gv.gate_inputs_for(
            tmp_path / "chain", clips, tmp_path / "fl", {CHI: str(other)}
        )(ARM, CHI)
        is None
    )
    # round-8 (review 3): the clip record the chain ran on must still be the gate's, and the
    # chain dir's copy must say the same
    rehash = gv.gate_inputs_for(
        tmp_path / "chain", clips, tmp_path / "fl", {CHI: str(gd)}, rehash_clips=True
    )
    assert rehash(ARM, CHI) == got
    (clips / f"{CHI}__h1.json").write_text(json.dumps({"half": 1, "g_offset": 9}))
    assert f(ARM, CHI) is None
    (clips / f"{CHI}__h1.json").write_text(json.dumps({"half": 1}))
    assert f(ARM, CHI) == got
    (w1 / "gate_clip.json").write_text(json.dumps({"half": 2}))
    assert f(ARM, CHI) is None
    (w1 / "gate_clip.json").write_text(json.dumps({"half": 1}))
    # a clip video replaced after the chain ran: the PASS recheck hashes it and refuses; the
    # scorer's loop (no rehash) does not read the video
    (clips / f"{CHI}__h2.mp4").write_bytes(b"replaced")
    assert rehash(ARM, CHI) is None and f(ARM, CHI) == got
    # round-7 review V2: a game whose second clip is missing is not scored on one half
    (clips / f"{CHI}__h2.mp4").unlink()
    assert f(ARM, CHI) is None


def test_a_score_that_counted_a_repeated_row_twice_blocks():
    """Old render_gate scored a repeated truth row twice (counts over more than the truth
    frames); such a score, or one with no truth-row record, is refused."""
    twice = score(ARM, SPC, 191, 201, truth_rows={"rows_read": 201, "frames": 200})
    none = score(ARM, NIA, 190, 200)
    del none["truth_rows"]
    sel, v = run([(gv.score_filename(ARM, SPC), twice), (gv.score_filename(ARM, NIA), none),
                  rec(ARM, CHI, 190, 200)])  # fmt: skip
    assert not v["passes"]
    assert sum("one per truth frame" in p for p in sel.problems) == 2


def test_score_inputs_bind_the_render_gate_code(tmp_path, monkeypatch):
    """A score made by another render_gate.py (old code counted a repeated truth row twice) is
    stale: the scoring code is part of the fingerprint."""
    truth = tmp_path / gv.truth_set_name(CHI)
    truth.mkdir()
    _manifest(truth, CHI)
    sel = tmp_path / "sel.npz"
    sel.write_bytes(b"s1")
    wd = _chain(tmp_path, f"{CHI}__h1")
    pair = _both_halves(wd)
    _record(
        pair,
        {"selector_path": str(sel), "selector_sha256": gv.sha256_file(sel), "zoom": None,
         "detector_onnx_sha256": "o"},
    )  # fmt: skip
    a = gv.score_inputs(truth, pair)
    assert a["render_gate_sha256"] == gv.sha256_file(
        Path(gv.__file__).with_name("render_gate.py")
    )
    real = gv.sha256_file
    monkeypatch.setattr(
        gv,
        "sha256_file",
        lambda p: "other" if Path(p).name == "render_gate.py" else real(p),
    )
    assert gv.score_inputs(truth, pair) != a


def _gate_run_defs(tmp_path):
    """gate_run.py's functions, without running its command line (the script body starts at
    ``which = sys.argv[1]``), with its gate paths moved under tmp_path."""
    from pathlib import Path as _P

    src = (_P(__file__).parents[1] / "training" / "gate" / "gate_run.py").read_text(
        encoding="utf-8"
    )
    gate = (
        'GATE = Path(r"G:' + chr(92).join(["", "pipeline_work", "test", "gate"]) + '")'
    )
    assert src.count(gate) == 1
    src = src.replace(gate, f"GATE = Path(r{str(tmp_path / 'gate')!r})")
    ns = {
        "__name__": "gate_run_defs",
        "__file__": str(_P(__file__).parents[1] / "training" / "gate" / "gate_run.py"),
    }
    exec(compile(src.split("\nwhich = sys.argv[1]")[0], "gate_run.py", "exec"), ns)
    ns["CHAIN"] = tmp_path / "chain"
    ns["LOG"] = tmp_path / "gate_run.log"
    return ns


def test_a_chain_from_another_arm_waits_for_that_arm_to_finish(tmp_path):
    """Codex round 3 #4: 014c re-planned B_selB's trajectories with no check that 014 had
    finished them; a source still running or replaced is now exit 3, never copied."""
    g = _gate_run_defs(tmp_path)
    src = g["CHAIN"] / "B_selB" / "x__h1"
    src.mkdir(parents=True)
    (src / "detections.json").write_text("{}")
    (src / "trajectory.json").write_text("{}")  # ball_select done, plan_camera not yet
    with pytest.raises(SystemExit) as e:
        g["require_source"]("B_selB", "x__h1")
    assert e.value.code == 3
    (src / "camera_path.json").write_text("cam")
    gv.write_chain_record(
        src, {"model": "B_heur", "game_id": "x", "selector_path": None}
    )
    with pytest.raises(
        SystemExit
    ) as e:  # another arm's chain in B_selB's dir (round 4 (4))
        g["require_source"]("B_selB", "x__h1")
    assert e.value.code == 3
    gv.write_chain_record(
        src, {"model": "B_selB", "game_id": "y", "selector_path": None}
    )
    with pytest.raises(SystemExit) as e:  # another game's chain
        g["require_source"]("B_selB", "x__h1")
    assert e.value.code == 3
    gv.write_chain_record(
        src, {"model": "B_selB", "game_id": "x", "selector_path": None}
    )
    g["require_source"]("B_selB", "x__h1")
    (src / "trajectory.json").write_text('{"replaced": 1}')
    with pytest.raises(SystemExit) as e:
        g["require_source"]("B_selB", "x__h1")
    assert e.value.code == 3


def test_verified_inputs_reach_the_chain_as_the_bytes_that_were_hashed(tmp_path):
    """Codex round 3 #5b: gate_run hashed the published selector and score map, then passed
    their paths; a file replaced in between reached the chain. The chain now gets a private
    copy made from the one read that was hashed."""
    import hashlib

    g = _gate_run_defs(tmp_path)
    pub = tmp_path / "selector_humanonly_B.npz"
    pub.write_bytes(b"verified bytes")
    wd = tmp_path / "wd"
    wd.mkdir()
    cp = g["frozen"](str(pub), wd)
    pub.write_bytes(b"replaced later")
    assert open(cp, "rb").read() == b"verified bytes"
    assert hashlib.sha256(b"verified bytes").hexdigest()[:16] in cp
    assert g["frozen"](None, wd) is None
    # a later run reuses the copy for the same bytes, and refuses a changed copy
    pub.write_bytes(b"verified bytes")
    assert g["frozen"](str(pub), wd) == cp
    with open(cp, "wb") as f:
        f.write(b"tampered")
    with pytest.raises(SystemExit):
        g["frozen"](str(pub), wd)


def test_the_cached_path_refuses_chains_of_another_arm():
    """Codex round 4 (5): gate_score's cached path (evaluate -> select_scores) compared the
    fingerprint only, so three B_heur chains, scored and fingerprinted under B_selB's name,
    gave B_selB a PASS. Every half's chain_model must be the arm."""
    heur = {g: inputs(g, "B_heur") for g in gv.GAME_IDS}
    recs = [
        (gv.score_filename(ARM, g), score(ARM, g, 200, 200, inp=heur[g]))
        for g in gv.GAME_IDS
    ]
    sel, v = run(recs, current=heur)
    assert not v["passes"] and all("were not run for B_selB" in p for p in sel.problems)


def test_a_replaced_published_selector_makes_the_chain_stale(tmp_path):
    """Codex round 4 (2): chains read a frozen copy, so a published selector replaced after
    them left every score and PASS current (052 could skip A on it). The fingerprint now
    requires the published file to still hold the copied bytes, and carries the exclusion
    list in force."""
    truth = tmp_path / gv.truth_set_name(SPC)
    truth.mkdir()
    _manifest(truth, SPC)
    wd = tmp_path / "chain" / ARM / f"{SPC}__h1"
    wd.mkdir(parents=True)
    for f, b in (
        ("detections.json", '{"model": {}}'),
        ("trajectory.json", "{}"),
        ("camera_path.json", "c"),
    ):
        (wd / f).write_text(b)
    pub = tmp_path / "selector_humanonly_B.npz"
    pub.write_bytes(b"sel")
    copy = wd / "frozen" / "x_selector_humanonly_B.npz"
    copy.parent.mkdir()
    copy.write_bytes(b"sel")
    pair = _both_halves(wd)
    _record(
        pair,
        {
            "model": ARM,
            "selector_path": str(copy),
            "selector_sha256": gv.sha256_file(copy),
            "selector_source": str(pub),
        },
    )
    # no publication record beside the selector: not current (round-6 review (5))
    assert gv.score_inputs(truth, pair) is None
    record = pub.with_suffix(".complete.json")
    now = gv._exclusions_sha256()
    record.write_text(
        json.dumps(
            {"selector_sha256": gv.sha256_file(pub), "excluded_targets_sha256": now}
        )
    )
    got = gv.score_inputs(truth, pair)
    assert got is not None and got["excluded_targets_sha256"] == now
    assert got["halves"][wd.name]["selector_publication_sha256"] == gv.sha256_file(
        record
    )
    # a selector published under another exclusion list: a rescore cannot make it current
    record.write_text(
        json.dumps(
            {
                "selector_sha256": gv.sha256_file(pub),
                "excluded_targets_sha256": "0" * 64,
            }
        )
    )
    assert gv.score_inputs(truth, pair) is None
    record.write_text(
        json.dumps(
            {"selector_sha256": gv.sha256_file(pub), "excluded_targets_sha256": now}
        )
    )
    # game.json is part of the fingerprint
    gd = tmp_path / "game"
    gd.mkdir()
    (gd / "game.json").write_text("{}")
    _manifest(truth, SPC, gd)
    before = gv.score_inputs(truth, pair)["game_json_sha256"]
    (gd / "game.json").write_text('{"edited": 1}')
    assert gv.score_inputs(truth, pair)["game_json_sha256"] != before
    pub.write_bytes(b"a replacement")
    assert gv.score_inputs(truth, pair) is None
    # an information arm re-selecting with a selector that is no publication of ours (B_cal
    # with v7) needs no publication record
    v7 = tmp_path / "selector_v7.npz"
    v7.write_bytes(b"sel")
    rec = json.loads((wd / gv.CHAIN_INPUTS).read_text())["inputs"]
    _record(pair, {**rec, "model": "B_cal", "selector_source": str(v7)})
    assert gv.score_inputs(truth, pair) is not None
    # round-7 review (5): a release arm's record must name its published selector; without
    # selector_source it skipped the publication check
    pub.write_bytes(b"sel")
    _record(pair, {k: v for k, v in rec.items() if k != "selector_source"})
    assert gv.score_inputs(truth, pair) is None
    _record(pair, rec)
    assert gv.score_inputs(truth, pair) is not None
    # round-7 review (4): scoring reads this game dir; a truth set made from another is refused
    assert gv.score_inputs(truth, pair, gd) is not None
    assert gv.score_inputs(truth, pair, tmp_path) is None


def test_score_refuses_a_clip_record_that_is_not_game_jsons(tmp_path, monkeypatch):
    """Codex round 4 (3): score mapped truth frames through the chain dir's gate_clip.json, so
    an edited offset with the same game and frame count was fingerprinted fresh and scored
    the wrong frames. The record must equal game.json's half record."""
    from types import SimpleNamespace

    from training.cli import render_gate as rg

    want = {"game_id": SPC, "half": 1, "g_offset": 0, "n_frames": 4}
    (tmp_path / "game.json").write_text(
        json.dumps({"game_id": SPC, "segments": [{"w": 8, "h": 4}]})
    )
    monkeypatch.setattr(rg, "half_clip_metas", lambda gj: [want])
    wd = tmp_path / f"{SPC}__h1"
    wd.mkdir()
    (wd / "detections.json").write_text(json.dumps({"n_frames": 4}))
    (wd / "camera_path.json").write_text(json.dumps({"frames": [[1, 1, 50]]}))
    a = SimpleNamespace(
        model="B", min_labels=1, game_dir=str(tmp_path), truth_dir=str(tmp_path / "t"),
        work_dir=[str(wd)],
    )  # fmt: skip
    (wd / rg.CLIP_META).write_text(json.dumps({**want, "g_offset": 40}))
    with pytest.raises(SystemExit, match="not game.json's half record"):
        rg.cmd_score(a)
    (wd / rg.CLIP_META).write_text(json.dumps(want))
    with pytest.raises(FileNotFoundError, match="manifest.json"):
        rg.cmd_score(a)  # past the clip check, to the truth set (absent here)


def test_score_needs_each_half_exactly_once_in_its_own_dir(tmp_path, monkeypatch):
    """Round-7 review V1: two work dirs whose records both claimed h1 were scored as the whole
    game (a 100/100 release score). Each half once, in the dir named for it."""
    from types import SimpleNamespace

    from training.cli import render_gate as rg

    metas = [
        {"game_id": SPC, "half": 1, "g_offset": 0, "n_frames": 4},
        {"game_id": SPC, "half": 2, "g_offset": 4, "n_frames": 4},
    ]
    (tmp_path / "game.json").write_text(
        json.dumps({"game_id": SPC, "segments": [{"w": 8, "h": 4}]})
    )
    monkeypatch.setattr(rg, "half_clip_metas", lambda gj: metas)
    wds = []
    for h in (1, 2):
        wd = tmp_path / f"{SPC}__h{h}"
        wd.mkdir()
        (wd / "detections.json").write_text(json.dumps({"n_frames": 4}))
        (wd / "camera_path.json").write_text(json.dumps({"frames": [[1, 1, 50]]}))
        (wd / rg.CLIP_META).write_text(json.dumps(metas[0]))  # both claim h1
        wds.append(str(wd))
    a = SimpleNamespace(
        model="B_selB", min_labels=1, game_dir=str(tmp_path), truth_dir=str(tmp_path / "t"),
        work_dir=wds,
    )  # fmt: skip
    with pytest.raises(SystemExit, match="not the half its name says"):
        rg.cmd_score(a)
    a.work_dir = [wds[0], wds[0]]  # the h1 dir twice
    with pytest.raises(SystemExit, match="each exactly once"):
        rg.cmd_score(a)
    a.work_dir = [wds[0]]  # one half standing for the game
    with pytest.raises(SystemExit, match="each exactly once"):
        rg.cmd_score(a)
    (Path(wds[1]) / rg.CLIP_META).write_text(json.dumps(metas[1]))
    a.work_dir = wds
    with pytest.raises(FileNotFoundError, match="manifest.json"):
        rg.cmd_score(
            a
        )  # both halves once: past the check, to the truth set (absent here)


def test_score_refuses_files_other_than_the_fingerprinted_bytes(tmp_path, monkeypatch):
    """Round-7 review V2: render_gate read game.json and the camera paths separately from the
    fingerprint, so a file replaced and restored while scoring left the fingerprint unchanged.
    The bytes parsed are hashed and must be the fingerprint's."""
    from types import SimpleNamespace

    from training.cli import render_gate as rg

    meta = {"game_id": SPC, "half": 1, "g_offset": 0, "n_frames": 4}
    (tmp_path / "game.json").write_text(
        json.dumps({"game_id": SPC, "segments": [{"w": 8, "h": 4}]})
    )
    monkeypatch.setattr(rg, "half_clip_metas", lambda gj: [meta])
    wd = tmp_path / f"{SPC}__h1"
    wd.mkdir()
    (wd / "detections.json").write_text(json.dumps({"n_frames": 4}))
    (wd / "camera_path.json").write_text(json.dumps({"frames": [[1, 1, 50]]}))
    (wd / rg.CLIP_META).write_text(json.dumps(meta))
    rec = {"truth_manifest_sha256": "m", "truth_labels_sha256": "l", "scorable_rows": 1}
    monkeypatch.setattr(rg, "read_truth_set", lambda *a, **k: ([], rec, {}))
    monkeypatch.setattr(rg, "validate_truth_rows", lambda rows, m: (rows, {}))
    monkeypatch.setattr(rg, "require_chains_of", lambda m, i: None)
    sha = lambda p: gv.sha256_file(p)  # noqa: E731
    good = {
        "game_json_sha256": sha(tmp_path / "game.json"),
        "truth_manifest_sha256": "m",
        "labels_sha256": "l",
        "halves": {
            wd.name: {
                "gate_clip_sha256": sha(wd / rg.CLIP_META),
                "detections_sha256": sha(wd / "detections.json"),
                "camera_path_sha256": sha(wd / "camera_path.json"),
            }
        },
    }
    a = SimpleNamespace(
        model="B", min_labels=1, game_dir=str(tmp_path), truth_dir=str(tmp_path / "t"),
        work_dir=[str(wd)], out=str(tmp_path / "out.json"),
    )  # fmt: skip
    for key in ("game_json_sha256", "camera_path_sha256", "labels_sha256"):
        bad = json.loads(json.dumps(good))
        if key == "camera_path_sha256":
            bad["halves"][wd.name][key] = "0" * 64
        else:
            bad[key] = "0" * 64
        monkeypatch.setattr(gv, "score_inputs", lambda *a, _b=bad: _b)
        with pytest.raises(SystemExit, match="not the fingerprinted ones"):
            rg.cmd_score(a)
    monkeypatch.setattr(gv, "score_inputs", lambda *a: good)
    # the fingerprinted bytes: past the check, into the render geometry (no polygon here)
    with pytest.raises(KeyError, match="field_polygon"):
        rg.cmd_score(a)


def test_legacy_resample_frames_and_tolerance_are_as_declared():
    """EXP-BALL-79 amendment 6: 50 frames by numpy default_rng(20261206) over the sorted
    keys; rows paired by (score, x) within 0.5 px / 1e-3; a count may differ only by rows
    at the floor or the top-k cut."""
    import numpy as np

    keys = [str(g) for g in range(0, 40900, 4)]
    want = sorted(
        int(g)
        for g in np.random.default_rng(20261206).choice(sorted(int(k) for k in keys), 50, replace=False)
    )  # fmt: skip
    assert gv.resample_frames(keys) == want and len(want) == 50
    assert gv.resample_frames(list(reversed(keys))) == want  # key order does not matter
    a = [(100.0, 50.0, 0.9, 12.0), (400.0, 60.0, 0.4, 8.0)]
    ok, d = gv.compare_resample(
        a, [(400.2, 60.1, 0.4004, 8.3), (100.1, 50.0, 0.9, 12.0)], 0.1, 24
    )
    assert ok and d["xy_px"] <= 0.5
    assert not gv.compare_resample(a, [(101.0, 50.0, 0.9, 12.0), a[1]], 0.1, 24)[
        0
    ]  # 1 px
    assert not gv.compare_resample(a, [a[0], (400.0, 60.0, 0.41, 8.0)], 0.1, 24)[
        0
    ]  # score
    # an extra row at the floor is kept by one run and not the other: allowed
    assert gv.compare_resample(a + [(9.0, 9.0, 0.1004, 3.0)], a, 0.1, 24)[0]
    # an extra row well above the floor is not
    assert not gv.compare_resample(a + [(9.0, 9.0, 0.3, 3.0)], a, 0.1, 24)[0]


def test_an_unbound_legacy_chain_is_refused_and_a_bound_one_is_reused(tmp_path):
    """The silent adopt is gone: no record -> "adopt", which gate_run turns into exit 3.
    A record written by bind-legacy (bound_by + evidence beside inputs and outputs) is
    checked on its inputs and outputs only, and the score shows how it was bound."""
    g = _gate_run_defs(tmp_path)
    src = (
        __import__("pathlib").Path(__file__).parents[1] / "training/gate/gate_run.py"
    ).read_text(encoding="utf-8")
    adopt = src.split('if state == "adopt":')[1].split("elif")[0]
    assert "sys.exit(3)" in adopt and "write_chain_record" not in adopt
    assert "bind-legacy" in src and g["bind_legacy"] and g["redetect"]
    wd = tmp_path / "wd"
    wd.mkdir()
    for f in gv.OUTPUTS:
        (wd / f).write_text("x")
    ins = {"model": "B", "x": 1}
    assert gv.check_chain(wd, ins) == ("adopt", [])
    rec = gv.chain_record(ins, wd)
    rec["bound_by"] = "evidence+resample"
    rec["evidence"] = {"resample": {"frames": [4]}}
    (wd / gv.CHAIN_INPUTS).write_text(json.dumps(rec))
    assert gv.check_chain(wd, ins) == ("ok", [])
    assert gv.check_chain(wd, {**ins, "x": 2})[0] == "mismatch"


def test_gate_scripts_run_the_code_of_their_own_checkout():
    """REPO is the checkout the script sits in, so the pinned item runs the pinned code (a
    hard-coded gate\repo copy could hold other code than the item's pin)."""
    from pathlib import Path as _P

    root = _P(__file__).parents[1]
    for name in ("b_arm", "gate_run", "gate_score", "selB_run"):
        src = (root / "training" / "gate" / f"{name}.py").read_text(encoding="utf-8")
        assert "REPO = Path(__file__).resolve().parents[2]" in src, name
        assert 'REPO = GATE / "repo"' not in src, name
        # its modules too (round-6 review (7): gate_verdict came from the server's gate repo copy)
        assert "gate/repo" not in src.replace(chr(92), "/"), name
    for name in ("gate_run", "gate_score"):
        src = (root / "training" / "gate" / f"{name}.py").read_text(encoding="utf-8")
        assert "sys.path.insert(0, str(Path(__file__).resolve().parents[2]))" in src, (
            name
        )


def test_a_detector_onnx_is_used_only_as_its_pinned_bytes(tmp_path):
    """Round-6 review (1b): 052 used an existing A.onnx because it existed, or exported the
    mutable best.pt with no digest; B/C/hn4 were also taken by existence. Now a pinned ONNX must
    be its pinned bytes, and A.onnx is exported only from A's pinned checkpoint bytes and bound
    to them by models/A.export.json; anything else is exit 3, never used or overwritten."""
    import hashlib

    g = _gate_run_defs(tmp_path)
    models = g["MODELS"]
    models.mkdir(parents=True, exist_ok=True)
    g["ONNX_SHA256"] = {"B": hashlib.sha256(b"B bytes").hexdigest()}
    (models / "B.onnx").write_bytes(b"B bytes")
    assert g["export"]("B") == str(models / "B.onnx")
    assert g["ONNX_PIN"][str(models / "B.onnx")] == g["ONNX_SHA256"]["B"]
    (models / "B.onnx").write_bytes(b"another B")
    with pytest.raises(SystemExit) as e:
        g["export"]("B")
    assert e.value.code == 3
    assert g["CKPT_SHA256"]["A"].startswith("9fdedd30")  # selB_run's pin for A
    # A.onnx already there with no record binding it to the pinned checkpoint: refused
    (models / "A.onnx").write_bytes(b"an A from somewhere")
    with pytest.raises(SystemExit) as e:
        g["export"]("A")
    assert e.value.code == 3
    assert (models / "A.onnx").read_bytes() == b"an A from somewhere"  # not overwritten
    (models / "A.onnx").unlink()
    calls = []

    def fake_run(args, name, py=None):
        calls.append(args)
        (models / "A.onnx.tmp").write_bytes(b"exported A")

    g["run"] = fake_run
    out = g["export"]("A")
    assert calls[0][calls[0].index("--expect-ckpt-sha") + 1] == g["CKPT_SHA256"]["A"]
    rec = json.loads((models / "A.export.json").read_text())
    assert rec["checkpoint_sha256"] == g["CKPT_SHA256"]["A"]
    assert rec["onnx_sha256"] == hashlib.sha256(b"exported A").hexdigest()
    assert g["ONNX_PIN"][out] == rec["onnx_sha256"]
    assert (
        g["export"]("A") == out and len(calls) == 1
    )  # reused while it matches its record
    (models / "A.onnx").write_bytes(b"swapped after the export")
    with pytest.raises(SystemExit) as e:
        g["export"]("A")
    assert e.value.code == 3
    src = (Path(__file__).parents[1] / "training" / "gate" / "gate_run.py").read_text(
        encoding="utf-8"
    )
    assert 'run_model("B", export("B"), V7)' in src  # B no longer taken by existence


def test_a_chain_detects_with_its_pinned_bytes_read_once(tmp_path, monkeypatch):
    """Round-7 review (1): gate_run hashed the detector ONNX, then the chain process reopened
    it by path. Every detecting chain now runs through training.gate.pinned_chain, which reads
    the file once, checks it against the pin, and builds every session for that path from
    those bytes; a replaced file or any other model path is exit 3."""
    import hashlib
    from types import SimpleNamespace

    from training.gate import pinned_chain
    from video_grouper.inference import ball_detector

    onnx = tmp_path / "B.onnx"
    onnx.write_bytes(b"pinned bytes")
    pin = hashlib.sha256(b"pinned bytes").hexdigest()
    with pytest.raises(SystemExit) as e:
        pinned_chain.read_pinned(onnx, "0" * 64)
    assert e.value.code == 3
    opened = []
    fake_ort = SimpleNamespace(
        get_available_providers=lambda: ["CPUExecutionProvider"],
        InferenceSession=lambda model, **k: (
            opened.append(model)
            or SimpleNamespace(get_providers=lambda: k["providers"])
        ),
    )
    monkeypatch.setattr(ball_detector, "ort", fake_ort)
    monkeypatch.setattr(pinned_chain, "REQUIRE_PROVIDER", "CPUExecutionProvider")
    sess = pinned_chain.session(onnx, pin, use_gpu=False)
    assert opened == [b"pinned bytes"] and sess.get_providers() == [
        "CPUExecutionProvider"
    ]
    onnx.write_bytes(b"replaced after the check")
    ball_detector.create_session(onnx)  # the chain's own call: still the checked bytes
    assert opened[-1] == b"pinned bytes"
    with pytest.raises(SystemExit) as e:
        ball_detector.create_session(tmp_path / "other.onnx")
    assert e.value.code == 3
    # the launcher refuses before the chain starts
    started = []
    from training.cli import run_pipeline_chain

    monkeypatch.setattr(run_pipeline_chain, "main", lambda: started.append(1))
    with pytest.raises(SystemExit) as e:
        pinned_chain.main(["--expect-onnx-sha", pin, "--detector-onnx", str(onnx)])
    assert e.value.code == 3 and started == []
    onnx.write_bytes(b"pinned bytes")
    pinned_chain.main(
        ["--expect-onnx-sha", pin, "--detector-onnx", str(onnx), "--x", "y"]
    )
    assert started == [1]
    # gate_run sends every detecting chain through it, with the pin
    g = _gate_run_defs(tmp_path)
    gid = "heat__2026.01.01_vs_Test_away"
    clips, models = g["CLIPS"], g["MODELS"]
    clips.mkdir(parents=True, exist_ok=True)
    models.mkdir(parents=True, exist_ok=True)
    (models / "B.onnx").write_bytes(b"pinned bytes")
    gdir = tmp_path / "game"
    gdir.mkdir()
    (gdir / "game.json").write_text(
        json.dumps({"field_polygon": [[0, 0], [1, 0], [1, 1]]})
    )
    for h in ("h1", "h2"):
        (clips / f"{gid}__{h}.mp4").write_bytes(h.encode())
        (clips / f"{gid}__{h}.json").write_text("{}")
    g["ONNX_PIN"][str(models / "B.onnx")] = pin
    g["require_cuda"] = lambda onnx: None
    calls = []

    def fake_run(args, name, py=None):
        calls.append(args)
        wd = g["CHAIN"] / "B" / name.removeprefix("chain_B_")
        for f in ("detections.json", "trajectory.json", "camera_path.json"):
            (wd / f).write_text("{}")

    g["run"] = fake_run
    g["chain"]("B", str(models / "B.onnx"), None, gid, str(gdir))
    assert len(calls) == 2
    for args in calls:
        assert args[:3] == ["training.gate.pinned_chain", "--expect-onnx-sha", pin]
        # the chain's own arguments follow, never its module name (the rehearsal caught that:
        # run_pipeline_chain exited 2 on "unrecognized arguments")
        assert "training.cli.run_pipeline_chain" not in args
        assert args[3] == "--input" and "--detector-onnx" in args


def _legacy_fixture(tmp_path):
    """A gate with one game whose B chains ran to the end with no record (the legacy case),
    two snapshots of it, and bind_legacy's detector and git stubbed."""
    import hashlib
    import os
    import time
    from types import SimpleNamespace

    from video_grouper.pipeline.steps.ball_detect import BallDetectStepConfig

    g = _gate_run_defs(tmp_path)
    gid = "heat__2026.01.01_vs_Test_away"
    models, clips = g["MODELS"], g["CLIPS"]
    for d in (models / "B_export", clips, g["GATE"] / "logs"):
        d.mkdir(parents=True, exist_ok=True)
    (models / "B.onnx").write_bytes(b"B")
    (models / "B_export" / "rfdetr-small.onnx").write_bytes(b"B")
    g["ONNX_SHA256"]["B"] = hashlib.sha256(
        b"B"
    ).hexdigest()  # this fixture's pinned bytes
    gdir = tmp_path / "game"
    gdir.mkdir()
    (gdir / "game.json").write_text(
        json.dumps({"game_id": gid, "field_polygon": [[0, 0], [1, 0], [1, 1]]})
    )
    v7 = tmp_path / "v7.npz"
    v7.write_bytes(b"v7")
    g["GAMES"], g["V7"] = [(gid, str(gdir))], str(v7)
    t0 = time.time() - 3600
    stride = BallDetectStepConfig().detect_frame_interval
    rows = {str(k): [[10.0, 20.0, 0.9, 5.0]] for k in range(0, 400, stride)}
    log = []
    for h in ("h1", "h2"):
        stem = f"{gid}__{h}"
        (clips / f"{stem}.mp4").write_bytes(h.encode())
        (clips / f"{stem}.json").write_text(json.dumps({"n_frames": 400}))
        wd = g["CHAIN"] / "B" / stem
        wd.mkdir(parents=True)
        os.link(clips / f"{stem}.mp4", wd / f"{stem}.mp4")
        (wd / "field_polygon.json").write_text("[]")
        det = {"model": {"path": str(models / "B.onnx")}, "stride": stride, "n_frames": 400,
               "frames": rows}  # fmt: skip
        (wd / "detections.json").write_text(json.dumps(det))
        (wd / "trajectory.json").write_text("t")
        (wd / "camera_path.json").write_text("c")
        for f in [
            *wd.iterdir(),
            *clips.iterdir(),
            models / "B.onnx",
            gdir / "game.json",
            v7,
        ]:
            os.utime(f, (t0 - 60, t0 - 60))
        # the chain writes all four, its field polygon (from game.json) first
        for f in (
            "field_polygon.json",
            "detections.json",
            "trajectory.json",
            "camera_path.json",
        ):
            os.utime(wd / f, (t0 + 60, t0 + 60))
        (g["GATE"] / "logs" / f"chain_B_{stem}.log").write_text(
            "=== ball_detect: ok=True\n=== ball_select: ok=True\n=== plan_camera: ok=True\n"
        )
        fmt = lambda t: time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(t))  # noqa: E731
        log += [
            f"[{fmt(t0)}] RUN chain_B_{stem}",
            f"[{fmt(t0 + 120)}] EXIT 0 chain_B_{stem} after 2 min",
        ]
    g["LOG"].write_text("\n".join(log) + "\n")

    def redetect(clip, onnx, poly, frames, sha):
        # the resample loads the detector compared with the snapshots (round-7 review (1))
        assert sha == hashlib.sha256(onnx.read_bytes()).hexdigest()
        return {f: [(10.0, 20.0, 0.9, 5.0)] for f in frames}, 0.05, 20

    g["redetect"] = redetect
    g["subprocess"] = SimpleNamespace(run=lambda *a, **k: SimpleNamespace(returncode=0))

    def snapshot(name, skip=()):
        files = [p for p in [models / "B.onnx", gdir / "game.json", v7, *clips.iterdir(),
                             *(g["CHAIN"] / "B").rglob("*.json")]
                 if p.name not in skip and not p.name.startswith("chain_inputs")]  # fmt: skip
        sp = tmp_path / name
        sp.write_text(json.dumps({"repo_head": "x", "files": [
            {"path": str(p), "size": p.stat().st_size,
             "sha256": hashlib.sha256(p.read_bytes()).hexdigest()} for p in files]}))  # fmt: skip
        return sp

    return g, gid, snapshot


def test_bind_legacy_binds_only_whole_unchanged_evidence(tmp_path):
    """Round-6 review (2) and (3): snapshots were merged by union and only inputs were checked,
    so a camera path replaced before the later snapshot became its own baseline; an empty or
    "0"/"00" frames map bound on nothing; a half missing its camera path was skipped by a glob.
    Now an input must be in every snapshot with the same bytes, an output in the latest and
    written inside the chain's own RUN..EXIT window, frame keys canonical and >= 50, and both
    halves are required by name."""
    g, gid, snapshot = _legacy_fixture(tmp_path)
    # taken before the chain started (as 03:57 was for Niagara and Chili): none of the files
    # the chain writes are in it
    s1 = snapshot("s1.json", skip=("field_polygon.json", "detections.json", "trajectory.json",
                                   "camera_path.json"))  # fmt: skip
    s2 = snapshot("s2.json")
    g["bind_legacy"]("B", [s1, s2])  # both halves bound, no exit
    for h in ("h1", "h2"):
        rec = json.loads(
            (g["CHAIN"] / "B" / f"{gid}__{h}" / gv.CHAIN_INPUTS).read_text()
        )
        assert (
            rec["bound_by"] == "evidence+resample"
            and len(rec["evidence"]["resample"]["frames"]) == 50
        )

    def refused(match, snaps, half="h1"):
        for h in ("h1", "h2"):
            (g["CHAIN"] / "B" / f"{gid}__{h}" / gv.CHAIN_INPUTS).unlink(missing_ok=True)
        before = len(g["LOG"].read_text())
        with pytest.raises(SystemExit) as e:
            g["bind_legacy"]("B", snaps)
        assert e.value.code == 3
        new = g["LOG"].read_text()[before:]  # this call's lines only
        assert match in new, new
        assert not (g["CHAIN"] / "B" / f"{gid}__{half}" / gv.CHAIN_INPUTS).exists()

    wd = g["CHAIN"] / "B" / f"{gid}__h1"
    # an input seen only in the later snapshot is no baseline
    refused("not in every snapshot", [snapshot("s0.json", skip=("game.json",)), s2])
    # a camera path replaced after the chain finished, before the later snapshot
    import os

    (wd / "camera_path.json").write_text("replaced")
    refused("written outside the chain's run", [s1, snapshot("s3.json")])
    (wd / "camera_path.json").write_text("c")
    os.utime(wd / "camera_path.json", (os.stat(wd / "trajectory.json").st_mtime,) * 2)
    # an output not in the latest snapshot
    refused("not in the latest snapshot", [s2, s1])
    # frame keys: empty, and "00" beside "0"
    det = json.loads((wd / "detections.json").read_text())
    for frames, why in (
        ({}, "fewer than the 50"),
        ({**det["frames"], "00": []}, "not canonical"),
    ):
        (wd / "detections.json").write_text(json.dumps({**det, "frames": frames}))
        refused(why, [s1, snapshot("s4.json")])
    (wd / "detections.json").write_text(json.dumps(det))
    # h2 lost its camera path: refused by name, never skipped
    (g["CHAIN"] / "B" / f"{gid}__h2" / "camera_path.json").unlink()
    refused(f"REFUSED bind B {gid}__h2: no clip or no camera path", [s1, s2], "h2")
    # NaN passes no tolerance
    ok, _d = gv.compare_resample(
        [(1.0, 2.0, float("nan"), 3.0)], [(1.0, 2.0, 0.5, 3.0)], 0.05, 20
    )
    assert not ok


def test_bind_legacy_binds_every_gate_half_and_checks_existing_records(tmp_path):
    """Round-7 review V2 and (2): a gate game with no chain dirs was skipped (success with no
    game bound); an existing chain_inputs.json was trusted unchecked; a file replaced while
    the resample ran was hashed again and certified. Now every gate game's two halves are
    required, an existing record must match its inputs and outputs, and the binding holds
    the digests compared with the snapshots, refusing any change during the resample."""
    g, gid, snapshot = _legacy_fixture(tmp_path)
    s1 = snapshot("s1.json", skip=("field_polygon.json", "detections.json", "trajectory.json",
                                   "camera_path.json"))  # fmt: skip
    s2 = snapshot("s2.json")
    wd = g["CHAIN"] / "B" / f"{gid}__h1"

    def bind_exit(snaps):
        before = len(g["LOG"].read_text())
        try:
            g["bind_legacy"]("B", snaps)
            code = 0
        except SystemExit as e:
            code = e.code
        return code, g["LOG"].read_text()[before:]

    # a second gate game that never ran: refused by name, not skipped
    g["GAMES"].append(("heat__2026.02.02_vs_Absent_home", str(tmp_path / "absent")))
    code, new = bind_exit([s1, s2])
    assert code == 3 and "Absent_home__h1: no clip or no camera path" in new
    assert "Absent_home__h2: no clip or no camera path" in new
    g["GAMES"].pop()
    # both halves now carry the binding; bound again they are checked, not skipped
    code, new = bind_exit([s1, s2])
    assert code == 0 and new.count("RECORDED B") == 2, new
    # an existing record whose output changed since: refused
    (wd / "camera_path.json").write_text("changed")
    code, new = bind_exit([s1, s2])
    assert code == 3 and "its record does not match" in new
    (wd / "camera_path.json").write_text("c")
    import os

    os.utime(wd / "camera_path.json", (os.stat(wd / "trajectory.json").st_mtime,) * 2)
    # a camera path replaced while the resample ran: refused, never bound
    for h in ("h1", "h2"):
        (g["CHAIN"] / "B" / f"{gid}__{h}" / gv.CHAIN_INPUTS).unlink()
    real = g["redetect"]

    def racing(clip, onnx, poly, frames, sha):
        out = real(clip, onnx, poly, frames, sha)
        (wd / "camera_path.json").write_text("swapped mid-resample")
        return out

    g["redetect"] = racing
    code, new = bind_exit([s1, s2])
    assert code == 3 and "changed during the resample" in new
    assert not (wd / gv.CHAIN_INPUTS).exists()
    # a non-finite row outside the 50 resampled frames is refused too (round-7 should-fix)
    det = {"frames": {str(k): [[1.0, 2.0, 0.5, 3.0]] for k in range(0, 600, 4)}}
    assert gv.frame_key_problems(det["frames"], 600) == []
    det["frames"]["596"] = [[1.0, 2.0, float("nan"), 3.0]]
    assert "not finite" in gv.frame_key_problems(det["frames"], 600)[0]


def test_052_fails_when_a_sela_cannot_run(tmp_path):
    """Round-7 review V1: with SEL_A missing, 052 ran A_v7 for hours, logged SKIP A_selA and
    then DONE, exit 0. It now fails first, exit 3, with nothing run. A_selA is information-only
    (DECISIONS, round-12 block) and runs only on the existing selector's pinned bytes: missing
    or changed bytes are refused the same way, and the pinned bytes run with no verify."""
    import sys
    from pathlib import Path as _P
    from types import SimpleNamespace

    g = _gate_run_defs(tmp_path)
    ran = []
    g.update(
        SEL_A=str(tmp_path / "missing_selector.npz"),
        export=lambda name: ran.append(("export", name)) or "A.onnx",
        run_model=lambda *a, **k: ran.append(("run", a[0])),
        sys=SimpleNamespace(argv=["gate_run.py", "A"], exit=sys.exit),
    )
    (tmp_path / "gate").mkdir(exist_ok=True)
    src = (_P(__file__).parents[1] / "training" / "gate" / "gate_run.py").read_text(
        encoding="utf-8"
    )
    body = "which = sys.argv[1]" + src.split(chr(10) + "which = sys.argv[1]")[1]
    with pytest.raises(SystemExit) as e:
        exec(compile(body, "gate_run.py", "exec"), g)
    assert e.value.code == 3 and ran == []
    assert (
        "A_selA not run:" in g["LOG"].read_text()
        and "None, not the pinned" in g["LOG"].read_text()
    )
    # other bytes: refused before any chain
    other = tmp_path / "other.npz"
    other.write_bytes(b"another selector")
    g["SEL_A"] = str(other)
    with pytest.raises(SystemExit) as e:
        exec(compile(body, "gate_run.py", "exec"), g)
    assert e.value.code == 3 and ran == []
    # round-8 ruling (a): a valid B PASS skips A's information run, but only AFTER the
    # selector's digest is checked: other bytes are still exit 3, never "SKIP A"
    (g["GATE"] / "PASS_B_selB").write_text("{}")

    class _GvValidPass:
        def __getattr__(self, name):
            if name == "check_flag_file":
                return lambda *a, **k: (True, "valid (test)")
            return getattr(gv, name)

    g["gv"] = _GvValidPass()
    with pytest.raises(SystemExit) as e:
        exec(compile(body, "gate_run.py", "exec"), g)
    assert e.value.code == 3 and ran == []
    assert "SKIP A" not in g["LOG"].read_text()
    import hashlib as _h

    g["SEL_A_SHA256"] = _h.sha256(b"another selector").hexdigest()
    with pytest.raises(SystemExit) as e:  # the pinned bytes and a valid B PASS: skipped
        exec(compile(body, "gate_run.py", "exec"), g)
    assert e.value.code == 0 and ran == [] and "SKIP A" in g["LOG"].read_text()
    (g["GATE"] / "PASS_B_selB").unlink()
    g["gv"] = gv
    # the pinned bytes: A_v7 then A_selA, each against exactly the pin, with no publication
    # record and no selB_run verify
    import hashlib

    g["SEL_A_SHA256"] = hashlib.sha256(b"another selector").hexdigest()
    g["verified_outputs"] = lambda arm: pytest.fail("A's selector is not verified now")
    exec(compile(body, "gate_run.py", "exec"), g)
    assert ran == [("export", "A"), ("run", "A_v7"), ("run", "A_selA")]
    assert g["EXPECT"]["selector_sha256"] == g["SEL_A_SHA256"]


def test_a_chain_needs_both_halves_and_never_reads_a_stale_link(tmp_path):
    """Round-6 review (3): the clip glob skipped a missing half and CHAIN DONE was still
    logged; and a hard link left from a replaced clip was processed while the record hashed
    the replacement. Both halves are now required by name, done means both recorded, and a
    stale link is set aside (never deleted) and re-made from the current clip."""
    import os

    g = _gate_run_defs(tmp_path)
    gid = "heat__2026.01.01_vs_Test_away"
    clips = g["CLIPS"]
    clips.mkdir(parents=True, exist_ok=True)
    (clips / f"{gid}__h1.mp4").write_bytes(b"h1")
    (clips / f"{gid}__h1.json").write_text("{}")
    with pytest.raises(SystemExit):
        g["chain"]("B", "B.onnx", None, gid, str(tmp_path))  # h2 missing: refused
    (clips / f"{gid}__h2.mp4").write_bytes(b"h2")
    (clips / f"{gid}__h2.json").write_text("{}")
    wd = g["CHAIN"] / "B" / f"{gid}__h1"
    wd.mkdir(parents=True)
    (wd / f"{gid}__h1.mp4").write_bytes(b"an old clip")  # not the current clip's file

    class Stop(Exception):
        pass

    def stop(*a, **k):
        raise Stop

    g["chain_inputs"] = stop
    with pytest.raises(Stop):
        g["chain"]("B", "B.onnx", None, gid, str(tmp_path))
    assert os.path.samefile(wd / f"{gid}__h1.mp4", clips / f"{gid}__h1.mp4")
    assert [p.read_bytes() for p in wd.glob("*.superseded_*")] == [b"an old clip"]
    g["chain"] = lambda *a, **k: None  # a chain that left h2 without its record
    (wd / gv.CHAIN_INPUTS).write_text("{}")
    (wd / "camera_path.json").write_text("c")
    with pytest.raises(SystemExit):
        g["run_model"]("B", "B.onnx", None, games=[(gid, str(tmp_path))])
    assert "CHAIN DONE" not in g["LOG"].read_text()
    assert "halves ['h2']" in g["LOG"].read_text()


def test_file_digest_is_read_every_time_not_cached_on_size_and_mtime(tmp_path):
    """Round-7 review 2: sha256_file memoised on (path, size, mtime), so a file replaced by
    other bytes of the same size, its mtime put back, kept the old digest in the post-resample
    recheck. The digest is computed from the bytes every time."""
    import os

    f = tmp_path / "detections.json"
    f.write_bytes(b"aaaa")
    st = f.stat()
    first = gv.sha256_file(f)
    f.write_bytes(b"bbbb")
    os.utime(f, ns=(st.st_atime_ns, st.st_mtime_ns))
    assert f.stat().st_mtime_ns == st.st_mtime_ns and f.stat().st_size == st.st_size
    assert gv.sha256_file(f) != first


def test_a_chain_session_on_the_cpu_is_refused_in_its_own_process(
    tmp_path, monkeypatch
):
    """Round-7 review 5: the CUDA check ran in a separate probe process, cached by path, so the
    chain's own session could fall back to the CPU and the run still exit 0. The check is now on
    the session the chain detects with: a CPU session is exit 4, before any frame."""
    import hashlib
    from types import SimpleNamespace

    from training.gate import pinned_chain
    from video_grouper.inference import ball_detector

    onnx = tmp_path / "A.onnx"
    onnx.write_bytes(b"A bytes")
    pin = hashlib.sha256(b"A bytes").hexdigest()
    on = {"providers": ["CPUExecutionProvider"]}  # CUDA offered, the session fell back
    fake_ort = SimpleNamespace(
        get_available_providers=lambda: [
            "CUDAExecutionProvider",
            "CPUExecutionProvider",
        ],
        InferenceSession=lambda model, **k: SimpleNamespace(
            get_providers=lambda: on["providers"]
        ),
    )
    monkeypatch.setattr(ball_detector, "ort", fake_ort)
    assert pinned_chain.REQUIRE_PROVIDER == "CUDAExecutionProvider"
    with pytest.raises(SystemExit) as e:
        pinned_chain.session(onnx, pin)
    assert e.value.code == 4
    started = []
    from training.cli import run_pipeline_chain

    def chain():  # the chain's own create_session, in this process
        ball_detector.create_session(onnx)
        started.append(1)

    monkeypatch.setattr(run_pipeline_chain, "main", chain)
    with pytest.raises(SystemExit) as e:
        pinned_chain.main(["--expect-onnx-sha", pin, "--detector-onnx", str(onnx)])
    assert e.value.code == 4 and started == []
    on["providers"] = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    pinned_chain.main(["--expect-onnx-sha", pin, "--detector-onnx", str(onnx)])
    assert started == [1]


def test_bind_legacy_checks_the_onnx_pin_and_snapshots_for_existing_records(tmp_path):
    """Round-7 review 6: bind_legacy compared B's ONNX with its snapshots and its export twin
    but never with ONNX_SHA256["B"], and a half that already had a self-consistent record was
    accepted without the snapshot checks. Now the detector must be the pinned bytes, and an
    existing record's files must pass the same snapshot rules as a half bound now."""
    import hashlib

    g, gid, snapshot = _legacy_fixture(tmp_path)
    s1 = snapshot("s1.json", skip=("field_polygon.json", "detections.json", "trajectory.json",
                                   "camera_path.json"))  # fmt: skip
    s2 = snapshot("s2.json")

    def bind_exit(snaps):
        before = len(g["LOG"].read_text())
        try:
            g["bind_legacy"]("B", snaps)
            code = 0
        except SystemExit as e:
            code = e.code
        return code, g["LOG"].read_text()[before:]

    # the snapshots agree with the file, but the file is not the pinned bytes: nothing bound
    g["ONNX_SHA256"]["B"] = hashlib.sha256(b"other").hexdigest()
    code, new = bind_exit([s1, s2])
    assert code == 3 and "not the pinned" in new
    assert not list((g["CHAIN"] / "B").rglob(gv.CHAIN_INPUTS))
    g["ONNX_SHA256"]["B"] = hashlib.sha256(b"B").hexdigest()
    code, new = bind_exit([s1, s2])
    assert code == 0 and new.count("BOUND B") == 2, new
    # the records stand; re-checked against snapshots that never saw the outputs: refused
    code, new = bind_exit([s1])
    assert code == 3 and "not in the latest snapshot" in new
    assert "RECORDED" not in new
    # a record naming another detector digest, consistent with itself: refused
    wd = g["CHAIN"] / "B" / f"{gid}__h1"
    code, new = bind_exit([s1, s2])
    assert code == 0 and new.count("RECORDED B") == 2
    g["ONNX_SHA256"]["B"] = hashlib.sha256(b"other").hexdigest()
    code, new = bind_exit([s1, s2])
    assert code == 3 and "not the pinned" in new
    assert (wd / gv.CHAIN_INPUTS).exists()  # refused, not unbound


def test_only_b_selb_is_a_release_arm():
    """DECISIONS, round-12 block (2026-12-06): A_selA's selector was trained under an older
    exclusion list and round 12 forbids rebuilding it without retraining A, so A_selA is
    information-only and can never PASS; B_selB is the only release arm, in every module."""
    from training.cli import render_gate as rg

    assert gv.SELECTABLE == ("B_selB",) and rg.RELEASE_ARMS == ("B_selB",)
    flag = json.dumps({"arm": "A_selA"})
    ok, why = gv.validate_flag(flag, {"model": "A_selA"}, {})
    assert not ok
    src = (Path(gv.__file__).parents[1] / "gate" / "gate_score.py").read_text(
        encoding="utf-8"
    )
    assert 'SELECTABLE = ("B_selB",)' in src
    ps1 = (
        Path(gv.__file__).parents[1] / "gate" / "items" / "052_A_gate.ps1"
    ).read_text(encoding="utf-8")
    assert "verify --arm A" not in ps1.replace("# no selector verify", "")


def test_a_chain_from_another_arms_detections_needs_the_clip_those_were_made_from(
    tmp_path,
):
    """Round-8 review 3: a canonical clip replaced after 008f (same name, same frame count)
    let 014 reuse B's detections while recording the NEW clip's digest, and every later rehash
    agreed with it. A chain that starts from a source now requires the clip and clip record
    the source's own record names (the digest 008f certified for a legacy half)."""
    g = _gate_run_defs(tmp_path)
    gid = "heat__2026.01.01_vs_Test_away"
    clips = g["CLIPS"]
    clips.mkdir(parents=True, exist_ok=True)
    clip = clips / f"{gid}__h1.mp4"
    clip.write_bytes(b"the certified clip")
    (clips / f"{gid}__h1.json").write_text("{}")
    gdir = tmp_path / "game"
    gdir.mkdir()
    (gdir / "game.json").write_text(
        json.dumps({"game_id": gid, "field_polygon": [[0, 0]]})
    )
    src = g["CHAIN"] / "B" / clip.stem
    src.mkdir(parents=True)
    rec = {
        "inputs": {
            "model": "B",
            "game_id": gid,
            "clip": {"name": clip.name, "sha256": gv.sha256_file(clip)},
            "gate_clip_sha256": gv.sha256_file(clips / f"{gid}__h1.json"),
            "polygon_sha256": gv.sha256_json([[0, 0]]),
            "detector_onnx_sha256": "d" * 64,
        },
        "outputs": {},
    }
    (src / gv.CHAIN_INPUTS).write_text(json.dumps(rec))
    ins = g["chain_inputs"](
        "B_selB", gid, str(gdir), clip, "B.onnx", None, "B", None, None
    )
    assert ins["clip"] == rec["inputs"]["clip"]
    clip.write_bytes(b"a replacement, same name")  # replaced after certification
    with pytest.raises(SystemExit) as e:
        g["chain_inputs"](
            "B_selB", gid, str(gdir), clip, "B.onnx", None, "B", None, None
        )
    assert e.value.code == 3
    assert "not the one B's detections were made from" in g["LOG"].read_text()


def test_import_chain_places_only_halves_made_from_these_inputs_and_resampled_here(
    tmp_path,
):
    """EXP-BALL-79 amendment 8: a B half made on another GPU is placed only if its inputs are
    this server's, its chain code is this checkout's, and 50 resampled frames re-detected here
    match; it is then recorded (bound_by "import") so check_chain and 008f take it as recorded.
    Anything else is refused (exit 3) and nothing is placed for that half."""
    import hashlib
    import shutil
    from types import SimpleNamespace

    g, gid, snapshot = _legacy_fixture(tmp_path)
    gdir = Path(g["GAMES"][0][1])
    src = tmp_path / "import"
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()  # noqa: E731
    for h in ("h1", "h2"):
        stem = f"{gid}__{h}"
        wd = g["CHAIN"] / "B" / stem
        hd = src / stem
        hd.mkdir(parents=True)
        shutil.copyfile(wd / "detections.json", hd / "detections.json")
        # as the chain writes them: one row per clip frame (400), the half named in each
        (hd / "trajectory.json").write_text(
            json.dumps([None] * 399 + [[1.0, h == "h1"]])
        )
        (hd / "camera_path.json").write_text(
            json.dumps(
                {"schema": "camera_path/1", "half": h, "frames": [[1, 2, 3]] * 400}
            )
        )
        (hd / "field_polygon.json").write_text(
            json.dumps({"polygon": [[0, 0], [1, 0], [1, 1]]})
        )
        outs = (
            "field_polygon.json",
            "detections.json",
            "trajectory.json",
            "camera_path.json",
        )
        (hd / "produced_on.json").write_text(json.dumps({
            "gpu": "GPU X", "code_sha": "c0de", "half": stem,
            "outputs": {n: sha(hd / n) for n in outs},
            "inputs": {"clip": sha(g["CLIPS"] / f"{stem}.mp4"),
                       "gate_clip": sha(g["CLIPS"] / f"{stem}.json"),
                       "game_json": sha(gdir / "game.json"), "onnx": g["ONNX_SHA256"]["B"],
                       "selector": sha(g["V7"])}}))  # fmt: skip
    shutil.rmtree(g["CHAIN"] / "B")

    def refused(match, half="h1"):
        before = len(g["LOG"].read_text())
        with pytest.raises(SystemExit) as e:
            g["import_chain"]("B", src, "GPU X")
        assert e.value.code == 3
        new = g["LOG"].read_text()[before:]
        assert f"REFUSED import {gid}__{half}" in new and match in new, new
        assert not (g["CHAIN"] / "B" / f"{gid}__{half}").exists()
        shutil.rmtree(g["CHAIN"] / "B", ignore_errors=True)

    h1 = src / f"{gid}__h1"
    po = json.loads((h1 / "produced_on.json").read_text())
    # another GPU than declared
    (h1 / "produced_on.json").write_text(json.dumps({**po, "gpu": "GPU Y"}))
    refused("produced_on gpu")
    # made from another game.json
    (h1 / "produced_on.json").write_text(
        json.dumps({**po, "inputs": {**po["inputs"], "game_json": "0" * 64}})
    )
    refused("input game_json")
    (h1 / "produced_on.json").write_text(json.dumps(po))
    # a bundle produced for the other half
    (h1 / "produced_on.json").write_text(json.dumps({**po, "half": f"{gid}__h2"}))
    refused("produced_on names half")
    (h1 / "produced_on.json").write_text(json.dumps(po))
    # h2's camera path (or any file the producer did not hash for h1) copied into h1
    h2 = src / f"{gid}__h2"
    keep = (h1 / "camera_path.json").read_bytes()
    shutil.copyfile(h2 / "camera_path.json", h1 / "camera_path.json")
    refused("camera_path.json is not the file produced_on hashed")
    (h1 / "camera_path.json").write_bytes(keep)

    def rehash(**changes):
        """Rewrite h1's outputs and hash them as the producer would: only the content check
        can refuse them."""
        for n, body in changes.items():
            (h1 / n).write_text(json.dumps(body))
        made = {n: sha(h1 / n) for n in po["outputs"]}
        (h1 / "produced_on.json").write_text(json.dumps({**po, "outputs": made}))

    det_ok = json.loads((h1 / "detections.json").read_text())
    traj_ok = json.loads((h1 / "trajectory.json").read_text())
    cam_ok = json.loads((h1 / "camera_path.json").read_text())
    # detections missing the last fifth of the stride grid (the 50 sampled rows can still match)
    tail = {k: v for k, v in det_ok["frames"].items() if int(k) < 320}
    rehash(**{"detections.json": {**det_ok, "frames": tail}})
    refused("detections do not hold every")
    # a camera path, or trajectory, short of the clip
    rehash(**{"detections.json": det_ok, "camera_path.json": {**cam_ok, "frames": cam_ok["frames"][:300]}})  # fmt: skip
    refused("camera_path does not cover")
    rehash(**{"camera_path.json": cam_ok, "trajectory.json": traj_ok[:300]})
    refused("trajectory does not cover")
    rehash(**{"trajectory.json": traj_ok})
    assert json.loads((h1 / "produced_on.json").read_text()) == po
    # other chain code
    real_sub = g["subprocess"]
    g["subprocess"] = SimpleNamespace(run=lambda *a, **k: SimpleNamespace(returncode=1))
    refused("chain code at c0de differs")
    g["subprocess"] = real_sub
    # a field polygon that is not game.json's
    rehash(**{"field_polygon.json": {"polygon": [[0, 0]]}})
    refused("not game.json's field polygon")
    rehash(**{"field_polygon.json": {"polygon": [[0, 0], [1, 0], [1, 1]]}})
    assert json.loads((h1 / "produced_on.json").read_text()) == po
    # the resample on this server's GPU does not match
    real_redetect = g["redetect"]
    g["redetect"] = lambda clip, onnx, poly, frames, s: (
        {f: [(10.0, 20.0, 0.5, 5.0)] for f in frames}, 0.05, 20)  # fmt: skip
    refused("'score': 0.4")
    g["redetect"] = real_redetect
    # the detector named by another path (the producer's drive substitution, resolved): with a
    # produced_on detector sha256 other than the pin it is refused; with the pin it is placed
    # below (the final import), path recorded in the evidence (2026-12-07)
    det_ok = {
        **det_ok,
        "model": {**(det_ok.get("model") or {}), "path": r"C:\elsewhere\B.onnx"},
    }
    rehash(**{"detections.json": det_ok})
    po = json.loads((h1 / "produced_on.json").read_text())
    (h1 / "produced_on.json").write_text(
        json.dumps({**po, "inputs": {**po["inputs"], "onnx": "0" * 64}})
    )
    refused("input onnx")
    (h1 / "produced_on.json").write_text(json.dumps(po))
    # a dir already there is never overwritten
    (g["CHAIN"] / "B" / f"{gid}__h1").mkdir(parents=True)
    with pytest.raises(SystemExit) as e:
        g["import_chain"]("B", src, "GPU X")
    assert e.value.code == 3 and "set it aside first" in g["LOG"].read_text()
    shutil.rmtree(g["CHAIN"] / "B")
    # an earlier import that crashed left its staging dir: refused, and the half's own dir
    # (the only one any consumer reads) was never created
    (g["CHAIN"] / "B" / f"{gid}__h1.importing").mkdir(parents=True)
    refused("left from an earlier import")

    # an input replaced on the server during h1's resample (the clip with other same-length
    # bytes, or the selector): the record would carry digests the detections were not made
    # from, so the half is refused and its stage removed (Codex round 4)
    real_redetect = g["redetect"]
    for victim in (g["CLIPS"] / f"{gid}__h1.mp4", Path(g["V7"])):
        keep_in = victim.read_bytes()

        def redetect_then_replace(
            clip, onnx, poly, frames, s, victim=victim, keep_in=keep_in
        ):
            out = real_redetect(clip, onnx, poly, frames, s)
            if Path(clip).stem.endswith("__h1"):
                victim.write_bytes(bytes(255 - b for b in keep_in))
            return out

        g["redetect"] = redetect_then_replace
        refused("inputs changed during the import")
        g["redetect"] = real_redetect
        victim.write_bytes(keep_in)
        assert not list(g["CHAIN"].glob("B/*.importing"))

    # both halves placed and recorded. While h1's resample runs (minutes, on the real GPU),
    # its source files are overwritten: h2's camera path and an 80%-grid detections land in
    # h1's dir. What is placed is still the bytes that were validated (Codex round 3).
    real_redetect = g["redetect"]
    h1_ok = {n: (h1 / n).read_bytes() for n in po["outputs"]}

    def redetect_then_overwrite(clip, onnx, poly, frames, s):
        out = real_redetect(clip, onnx, poly, frames, s)
        if Path(clip).stem.endswith("__h1"):
            shutil.copyfile(h2 / "camera_path.json", h1 / "camera_path.json")
            (h1 / "detections.json").write_text(json.dumps({**det_ok, "frames": tail}))
        return out

    g["redetect"] = redetect_then_overwrite
    g["import_chain"]("B", src, "GPU X")
    g["redetect"] = real_redetect
    placed_h1 = g["CHAIN"] / "B" / f"{gid}__h1"
    for n, b in h1_ok.items():
        assert (placed_h1 / n).read_bytes() == b, n
        assert sha(placed_h1 / n) == po["outputs"][n]
    assert not list((g["CHAIN"] / "B").glob("*.importing"))
    for h in ("h1", "h2"):
        stem = f"{gid}__{h}"
        wd = g["CHAIN"] / "B" / stem
        rec = json.loads((wd / gv.CHAIN_INPUTS).read_text())
        assert rec["bound_by"] == "import"
        assert rec["evidence"]["produced_on"]["gpu"] == "GPU X"
        assert rec["evidence"]["detector_path_recorded"] == (
            r"C:\elsewhere\B.onnx" if h == "h1" else str(g["MODELS"] / "B.onnx")
        )
        assert len(rec["evidence"]["resample"]["frames"]) == 50
        ins = g["chain_inputs"]("B", gid, str(gdir), g["CLIPS"] / f"{stem}.mp4",
                                str(g["MODELS"] / "B.onnx"), g["V7"], None, None, None)  # fmt: skip
        assert gv.check_chain(wd, ins) == ("ok", [])
        assert (wd / f"{stem}.mp4").samefile(g["CLIPS"] / f"{stem}.mp4")
    # 008f then takes them as recorded
    s = snapshot("after_import.json")
    g["bind_legacy"]("B", [s])
    assert "RECORDED B" in g["LOG"].read_text()
