"""The guard over the games kept for testing (``training/docs/HOLDOUT-POLICY.md``).

Every name here is made up: the repository is public, and the real register is not in it."""

import json
import os
import platform
import shutil
import subprocess
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from training.data_prep import game_use

PATTERNS = {
    "kind": "patterns",
    "game": r"team_[a-z]__\d{4}",
    "file": r"CAM_(?P<day>\d{8})_(?P<clock>\d{6})",
    "inside": r"(whole|part|combined)\.mp4",
    "writer": platform.node(),
}
OPEN = {
    "kind": "status",
    "recording": "team_a__2001_vs_Used",
    "status": "DEVELOPMENT",
    "names": ["Used game folder"],
    "files": ["20010101100000", "20010101110000"],
}
TRAINED = {**OPEN, "recording": "team_a__2002_vs_Trained", "status": "TRAINING"}
TRAINED |= {"names": ["Trained folder"]}
del TRAINED["files"]
COUNTED = {**TRAINED, "recording": "team_a__2003_vs_Counted", "status": "MEASUREMENT"}
COUNTED |= {"names": ["Counted folder"]}
KEPT = {**TRAINED, "recording": "team_a__2004_vs_Kept", "status": "SEALED"}
KEPT |= {"names": ["Kept folder"], "files": ["20040101100000", "20040101110000"]}


NOTE = {"at": "2001-01-02", "by": "a test", "word": "nobody's"}


def chain(*rows, after=game_use.FIRST) -> bytes:
    return game_use.chained([{**NOTE, **row} for row in rows], after)


def head_of(raw: bytes) -> str:
    return game_use.line_hash(raw.split(b"\n")[-2])


def permit(game, use, scope, **more) -> dict:
    rule = scope if use == "count" else "a committed rule"
    said = {"rule": rule, "who": "the owner", "once": False}
    return (
        {"kind": "permit", "recording": game["recording"], "use": use, "scope": scope}
        | said
        | more
    )


@pytest.fixture
def register(tmp_path, monkeypatch, real_game_use_guard):
    path = tmp_path / "server" / "register.jsonl"
    path.parent.mkdir()
    monkeypatch.setattr(game_use, "HOME", tmp_path / "home")
    monkeypatch.setenv("GAME_USE_REGISTER", str(path))
    monkeypatch.delenv("GAME_USE_COPY", raising=False)
    start = [PATTERNS, OPEN, TRAINED, COUNTED, KEPT]
    monkeypatch.setenv("GAME_USE_HEAD", head_of(chain(*start)))

    def write(*rows):
        path.write_bytes(chain(*start) + chain(*rows, after=head_of(chain(*start))))
        shutil.rmtree(tmp_path / "home", ignore_errors=True)
        return path

    write()
    return write


@pytest.mark.parametrize(
    ("game", "uses"),
    [
        (TRAINED, {"develop", "train", "mark", "prepare", "count"}),
        (OPEN, {"develop", "mark", "prepare", "count"}),
        (COUNTED, set()),
        (KEPT, set()),
        ({"recording": "team_a__2005_vs_Nobody_Wrote_A_Line"}, set()),
    ],
)
def test_what_each_status_allows(register, game, uses):
    allowed = {
        u for u in game_use.ALLOWED if not game_use.refusal(game["recording"], u)
    }
    assert allowed == uses


def test_a_refusal_is_not_swallowed_as_a_bad_file(register):
    with pytest.raises(game_use.Refused, match="SEALED"):
        try:
            game_use.require(KEPT["recording"])
        except Exception:  # what the tools do around a damaged recording
            pass


@pytest.mark.parametrize(
    "path",
    [
        "X:/videos/Kept folder/whole.mp4",
        r"X:\videos\kept FOLDER\part.mp4",
        "/work/copies/team_a__2004_vs_Kept.mp4",
        "/work/sets/team_a__2004_vs_Kept__some_set/strips/f1.jpg",
        "/elsewhere/CAM_20040101_103000.mp4",  # a copy, known by the camera's own name
        "/elsewhere/CAM_20990101_103000.mp4",  # a recording nobody has registered
        "/work/Used game folder/CAM_20040101_103000.mp4",  # lies in a used game's folder
        "/work/team_b__2006_vs_New/whole.mp4",
        "/work/store/crops.npy",  # says nothing about where it came from
        "X:/videos/Used game folder/other.mp4",  # lies there, and nothing says it is that game
        "X:/videos/Used game folder/other.webm",
        "X:/videos/Used game folder/other.M4V",
        "X:/videos/Used game folder/other.what",
        "whole.mp4",  # no folder that says anything
        "",
        None,
        7,
        b"team_a__2001_vs_Used",
    ],
)
def test_a_protected_or_unknown_recording_is_refused_wherever_it_lies(register, path):
    assert game_use.refusal(path)


@pytest.mark.parametrize(
    "path",
    [
        "X:/videos/Used game folder/whole.mp4",
        "/elsewhere/CAM_20010101_103000.mp4",
        "/work/sets/team_a__2001_vs_Used__some_set/strips/f1.jpg",
    ],
)
def test_a_used_game_is_found_the_same_ways(register, path):
    assert game_use.refusal(path) is None


@pytest.mark.parametrize("name", ["game.json", "manifest.json"])
def test_the_record_beside_a_file_says_whose_it_is(register, tmp_path, name):
    for game, refused in ((KEPT, True), (OPEN, False)):
        folder = tmp_path / f"plain_{refused}"
        folder.mkdir()
        (folder / name).write_text(json.dumps({"game_id": game["recording"]}))
        assert bool(game_use.refusal(folder / "picture.jpg")) is refused


def test_something_joined_takes_the_most_restrictive_status(register):
    made = {"kind": "derived", "name": "mixed_crops"}
    register({**made, "recordings": [OPEN["recording"]]})
    assert game_use.refusal("/work/mixed_crops/1.jpg") is None
    register(
        {**made, "recordings": [OPEN["recording"]]},
        {**made, "recordings": [OPEN["recording"], KEPT["recording"]]},
        {**made, "recordings": [OPEN["recording"]]},  # cannot be written away again
    )
    assert "SEALED" in game_use.refusal("/work/mixed_crops/1.jpg")


@pytest.mark.parametrize(
    ("game", "use", "scope", "other"),
    [
        (COUNTED, "mark", "far-label/set_one", "far-label/set_two"),
        (COUNTED, "prepare", "outline", "times"),
        (KEPT, "prepare", "times", "outline"),
        (COUNTED, "count", "rule one", "rule two"),
    ],
)
def test_a_permit_allows_one_named_thing_until_it_ends(
    register, game, use, scope, other
):
    given = permit(game, use, scope)
    register(given)
    name = game["recording"]
    assert game_use.refusal(name, use, scope) is None
    assert game_use.refusal(name, use, other)
    assert game_use.refusal(name, use)
    for another in set(game_use.ALLOWED) - {use}:
        assert game_use.refusal(name, another, scope), another
    register(given, {**given, "end": True})
    assert game_use.refusal(name, use, scope)


def test_a_permit_ends_with_the_status_it_was_given_for(register):
    given, ask = (
        permit(KEPT, "prepare", "times"),
        (KEPT["recording"], "prepare", "times"),
    )
    opened = {**KEPT, "status": "MEASUREMENT"}
    register(given, KEPT)  # the same status again changes nothing
    assert game_use.refusal(*ask) is None
    register(given, opened)
    assert game_use.refusal(*ask)
    register(given, opened, given)  # the new status needs a permit of its own
    assert game_use.refusal(*ask) is None


def test_a_handed_over_copy_serves_without_permits(register, monkeypatch, tmp_path):
    raw = register(permit(KEPT, "prepare", "times")).read_bytes()
    copy = tmp_path / "copy.jsonl"
    copy.write_bytes(raw)
    monkeypatch.delenv("GAME_USE_REGISTER")
    monkeypatch.setenv("GAME_USE_COPY", str(copy))
    assert game_use.refusal(OPEN["recording"]) is None
    assert "SEALED" in game_use.refusal(KEPT["recording"])
    assert "register itself" in game_use.refusal(KEPT["recording"], "prepare", "times")


def test_nothing_is_allowed_from_memory(register):
    """Read once, then away: there is no cache to fall back on."""
    path = register()
    assert game_use.refusal(TRAINED["recording"]) is None
    path.unlink()
    with pytest.raises(game_use.RegisterError, match="cannot be reached"):
        game_use.refusal(TRAINED["recording"])


def test_this_computer_must_be_told_both_the_place_and_a_line(register, monkeypatch):
    path, ask = register(), TRAINED["recording"]
    head = head_of(path.read_bytes())
    for name in ("GAME_USE_REGISTER", "GAME_USE_HEAD"):
        monkeypatch.delenv(name)
    with pytest.raises(game_use.RegisterError, match="nobody has told"):
        game_use.refusal(ask)
    game_use.HOME.mkdir()
    said = game_use.HOME / "place.json"
    for bad in (
        {"register": str(path)},
        {"head": head},
        {"register": str(path), "copy": str(path), "head": head},
        {"register": str(path), "head": "0" * 64},
        [],
    ):
        said.write_text(json.dumps(bad))
        with pytest.raises(game_use.RegisterError):
            game_use.refusal(ask)
    said.write_text(json.dumps({"register": str(path), "head": head}))
    assert game_use.refusal(ask) is None


def test_a_changed_removed_or_unfinished_line_stops_every_use(register, monkeypatch):
    monkeypatch.setattr(game_use.time, "sleep", lambda s: None)
    path = register()
    good = path.read_bytes()
    lines = good.split(b"\n")
    for bad in (
        good.replace(b"SEALED", b"TRAINING"),
        b"\n".join(lines[:2] + lines[3:]),
        good[:-1],
        b"\n".join(lines[:3]) + b"\n",  # whole lines, but not the whole entry
        b"",
    ):
        path.write_bytes(bad)
        with pytest.raises(game_use.RegisterError):
            game_use.refusal(TRAINED["recording"])


def test_another_register_is_not_taken_for_this_one(register):
    path = register()
    path.write_bytes(chain(PATTERNS, {**KEPT, "status": "TRAINING"}, TRAINED))
    with pytest.raises(game_use.RegisterError, match="this computer knows"):
        game_use.refusal(TRAINED["recording"])


def test_a_tail_this_computer_has_seen_cannot_be_cut_off(register):
    path = register()
    short = path.read_bytes()
    exposed = {"kind": "exposure", "recordings": [KEPT["recording"]], "note": "seen"}
    game_use.add(path, [{**NOTE, **exposed}], after=head_of(short))
    assert game_use.refusal(TRAINED["recording"]) is None
    path.write_bytes(short)
    with pytest.raises(game_use.RegisterError, match="this computer knows"):
        game_use.refusal(TRAINED["recording"])


def test_what_was_seen_must_be_written_down(register, monkeypatch):
    """A computer that cannot remember the end of a permit would later take the register from before
    it for the whole one."""
    path = register(permit(COUNTED, "count", "rule"))
    with_permit = path.read_bytes()
    ended = {**NOTE, **permit(COUNTED, "count", "rule", end=True)}
    game_use.add(path, [ended], after=head_of(with_permit))

    def full(*args, **kwargs):
        raise OSError("the disk is full")

    with monkeypatch.context() as m:
        m.setattr(Path, "touch", full)
        with pytest.raises(game_use.RegisterError, match="cannot write down"):
            game_use.refusal(TRAINED["recording"])
    assert game_use.refusal(COUNTED["recording"], "count", "rule")
    path.write_bytes(with_permit)
    with pytest.raises(game_use.RegisterError, match="this computer knows"):
        game_use.refusal(COUNTED["recording"], "count", "rule")


@pytest.mark.parametrize(
    ("row", "why"),
    [
        ({**OPEN, "status": "SEALED"}, "never moves back up"),
        ({**OPEN, "status": "FREE"}, "unknown status"),
        ({**OPEN, "word": " "}, "'word' is empty"),
        ({**OPEN, "at": "yesterday"}, "no date"),
        ({**OPEN, "stauts": "x"}, "no field"),
        ({**OPEN, "names": "folder"}, "'names'"),
        ({**OPEN, "files": ["20010101100000", "20010101120000"]}, "given before"),
        ({**COUNTED, "files": ["20010101103000", "20010101113000"]}, "overlap"),
        ({**KEPT, "names": ["Used game folder"]}, "already belongs"),
        ({"kind": "note"}, "unknown kind"),
        ({**PATTERNS, "game": "."}, "first line"),
        (permit(OPEN, "train", "x"), "no permit exists"),
        (permit(KEPT, "count", "x"), "no permit for 'count' on a SEALED"),
        (permit(KEPT, "mark", "far-label/x"), "no permit for 'mark' on a SEALED"),
        (permit(COUNTED, "mark", "x"), "the scope of 'mark'"),
        (permit(COUNTED, "mark", "ball-pick/x"), "the scope of 'mark'"),
        (permit(COUNTED, "count", "rule B", rule="rule A"), "the scope of 'count'"),
        (
            {k: v for k, v in permit(COUNTED, "count", "x").items() if k != "once"},
            "lacks",
        ),
        (
            {"kind": "use", "recordings": ["x"], "use": "look", "purpose": "none"},
            "lacks",
        ),
        (permit(KEPT, "prepare", "ball"), "the scope"),
        (permit({"recording": "nobody's"}, "prepare", "times"), "no status line"),
        (permit(COUNTED, "count", "x", end=True), "no such permit"),
        (
            {k: v for k, v in permit(COUNTED, "count", "x").items() if k != "rule"},
            "lacks",
        ),
        ({"kind": "derived", "name": "x", "recordings": []}, "'recordings'"),
        (
            {"kind": "derived", "name": "Used game folder", "recordings": ["x"]},
            "already",
        ),
        ({"kind": "exposure", "recordings": ["x"]}, "lacks"),
    ],
)
def test_a_line_that_breaks_the_rules_is_refused(row, why):
    with pytest.raises(game_use.RegisterError, match=why):
        game_use.parse(chain(PATTERNS, OPEN, COUNTED, KEPT, row))


def test_the_patterns_come_first():
    with pytest.raises(game_use.RegisterError, match="first line"):
        game_use.parse(chain(OPEN, PATTERNS))


USE = {**NOTE, "kind": "use", "recordings": [KEPT["recording"]]}
USE |= {"use": "file facts", "purpose": "a test", "version": "none"}


def test_adding_only_ever_appends(register):
    path = register()
    before = path.read_bytes()
    row = {**NOTE, **KEPT, "status": "DEVELOPMENT"}
    game_use.add(path, [row], after=head_of(before))
    assert path.read_bytes().startswith(before)
    assert game_use.refusal(KEPT["recording"]) is None


def test_lines_that_break_a_rule_leave_the_register_as_it_was(register):
    path = register()
    before = path.read_bytes()
    for bad in ({**NOTE, **OPEN, "status": "SEALED"}, {**USE, "prev": "0"}):
        with pytest.raises(game_use.RegisterError):
            game_use.add(path, [USE, bad], after=head_of(before))
    assert path.read_bytes() == before


def test_a_write_that_broke_off_is_finished_by_the_same_call(register):
    path = register()
    before = path.read_bytes()
    after = head_of(before)
    rows = [USE, {**USE, "purpose": "another"}]
    whole = before + game_use.chained(rows, after)
    first_line = whole.index(b"\n", len(before)) + 1
    begun = game_use.HOME / "writing" / after
    for cut in (len(before), len(before) + 7, first_line, len(whole) - 1, len(whole)):
        path.write_bytes(whole[:cut])
        begun.parent.mkdir(parents=True, exist_ok=True)
        begun.write_text(game_use.line_hash(whole[len(before) :]))
        game_use.add(path, rows, after=after)
        assert path.read_bytes() == whole


@pytest.mark.parametrize("lost", [False, True])
def test_another_entry_does_not_finish_a_write_that_broke_off(
    register, monkeypatch, lost
):
    """Two entries can begin with the same line; what is there does not say which was meant."""
    path = register()
    before = path.read_bytes()
    after = head_of(before)
    rows = [USE, {**USE, "purpose": "what was authorized"}]
    other = [USE, {**USE, "purpose": "something else"}]
    written = []

    def stops(file, new):
        """The write ends after the first line."""
        written.append(file.write(bytes(new)[: bytes(new).index(b"\n") + 1]))
        raise OSError("the power failed")

    with monkeypatch.context() as m:
        m.setattr(game_use, "_append", stops)
        with pytest.raises(OSError, match="power"):
            game_use.add(path, rows, after=after)
    broken = path.read_bytes()
    assert len(before) < len(broken) == len(before) + written[0]
    assert game_use.chained(other, after).startswith(broken[len(before) :])
    if lost:
        shutil.rmtree(game_use.HOME / "writing")
    for entry in [other, rows] if lost else [other]:
        with pytest.raises(game_use.RegisterError, match="begun|broke off"):
            game_use.add(path, entry, after=after)
        assert path.read_bytes() == broken
    if not lost:
        game_use.add(path, rows, after=after)
        assert path.read_bytes() == before + game_use.chained(rows, after)
        assert not list((game_use.HOME / "writing").iterdir())


@pytest.mark.parametrize("noted", [True, False])
def test_a_shorter_entry_does_not_pass_for_one_that_broke_off(register, noted):
    """The write stopped right after a whole line. Every line says how many of its entry still follow,
    so the first line of two is not the line of an entry of one, and no reader takes it for whole."""
    path = register()
    before = path.read_bytes()
    after = head_of(before)
    rows = [USE, {**USE, "purpose": "another"}]
    new = game_use.chained(rows, after)
    broken = before + new[: new.index(b"\n") + 1]
    path.write_bytes(broken)
    if noted:
        begun = game_use.HOME / "writing" / after
        begun.parent.mkdir(parents=True)
        begun.write_text(game_use.line_hash(new))
    with pytest.raises(game_use.Unfinished, match="lacks 1"):
        game_use.parse(broken)
    with pytest.raises(game_use.RegisterError, match="already goes on"):
        game_use.add(path, rows[:1], after=after)
    assert path.read_bytes() == broken
    if noted:  # the note of what was begun is still there, and finishes it
        game_use.add(path, rows, after=after)
        assert path.read_bytes() == before + new


def test_nothing_is_written_when_the_entry_cannot_be_noted(register):
    path = register()
    before = path.read_bytes()
    game_use.HOME.mkdir(exist_ok=True)
    (game_use.HOME / "writing").write_text("no folder")
    with pytest.raises(OSError):
        game_use.add(path, [USE], after=head_of(before))
    assert path.read_bytes() == before


def test_the_writer_notices_a_lost_tail_and_an_old_record(register):
    path = register()
    before = path.read_bytes()
    after = head_of(before)
    game_use.add(path, [USE], after=after)
    grown = path.read_bytes()
    with pytest.raises(game_use.RegisterError, match="already goes on"):
        game_use.add(path, [{**USE, "purpose": "another"}], after=after)
    assert path.read_bytes() == grown
    path.write_bytes(before)
    with pytest.raises(game_use.RegisterError, match="cut or replaced"):
        game_use.add(path, [USE], after=head_of(grown))
    assert path.read_bytes() == before


def test_only_the_named_computer_writes(register, monkeypatch):
    path = register()
    before = path.read_bytes()
    monkeypatch.setattr(game_use.platform, "node", lambda: "another computer")
    with pytest.raises(game_use.RegisterError, match="not its writer"):
        game_use.add(path, [USE], after=head_of(before))
    assert path.read_bytes() == before


def test_a_register_is_started_only_where_none_is(register, tmp_path):
    path = register()
    before = path.read_bytes()
    lines = tmp_path / "lines.jsonl"
    lines.write_text(json.dumps({**NOTE, **PATTERNS}) + "\n")
    with pytest.raises(game_use.RegisterError):
        game_use.main(["add", str(path), str(lines), "--create"])
    assert path.read_bytes() == before
    new = tmp_path / "new.jsonl"
    with pytest.raises(FileNotFoundError):
        game_use.main(["add", str(new), str(lines), "--after", "0" * 64])
    game_use.main(["add", str(new), str(lines), "--create"])
    assert game_use.parse(new.read_bytes()).writer == platform.node()


def test_asking_by_hand(register, capsys):
    game_use.main(["ask", USED, "develop"])
    assert capsys.readouterr().out == "allowed\n"
    with pytest.raises(game_use.Refused, match="SEALED"):
        game_use.main(["ask", USED, SEALED, "develop"])


# ---- the callers: a protected game is left out or refused, an unreadable register stops all


USED, SEALED = OPEN["recording"], KEPT["recording"]


@pytest.fixture
def no_register(register, tmp_path):
    register().unlink()


def test_without_a_register_nothing_is_left_out_quietly(no_register):
    with pytest.raises(game_use.RegisterError):
        game_use.refusal(USED)
    with pytest.raises(game_use.RegisterError):
        game_use.check(USED)
    with pytest.raises(game_use.Refused):
        game_use.require(USED)
    with pytest.raises(game_use.Refused):
        game_use.held_out()


def _orchestrator(monkeypatch, *games):
    from training.pipeline import orchestrator

    asked = []

    class Api:
        def get_games_needing_work(self):
            return [{"game_id": g, "pipeline_state": "REGISTERED"} for g in games]

        def __getattr__(self, name):
            def call(*args, **kwargs):
                asked.append((name, args, kwargs))
                return []

            return call

    made = orchestrator.Orchestrator.__new__(orchestrator.Orchestrator)
    made.api, made.dry_run, made._left_out = Api(), False, set()
    made._last_reset, made._alerted_stuck, made._qa_exhausted = {}, set(), set()
    limits = SimpleNamespace(max_staging_concurrent=9)
    made.cfg = SimpleNamespace(orchestrator=limits)
    monkeypatch.setattr(made, "_maybe_enqueue_training", lambda: None)
    monkeypatch.setattr(made, "_maybe_enqueue_continuous_qa", lambda: None)
    monkeypatch.setattr(made, "_get_target_machine", lambda task: None)
    monkeypatch.setattr(made, "_get_priority", lambda task, game: 1)
    monkeypatch.setattr(made, "_build_payload", lambda game, task: {})
    return made, asked


def test_the_orchestrator_makes_work_from_allowed_games_only(
    register, monkeypatch, caplog
):
    made, asked = _orchestrator(monkeypatch, USED, SEALED)
    made._enqueue_work()
    made._enqueue_work()
    assert USED in str(asked)
    assert SEALED not in str(asked)
    assert caplog.text.count(SEALED) == 1


def test_the_orchestrator_does_not_go_on_without_a_register(no_register, monkeypatch):
    made, asked = _orchestrator(monkeypatch, USED)
    with pytest.raises(game_use.RegisterError):
        made._enqueue_work()
    with pytest.raises(SystemExit, match="register"):
        made.run(once=True)
    assert asked == []


def test_a_task_of_a_protected_game_fails_and_the_worker_goes_on(register, tmp_path):
    from training.distributed import worker
    from training.tasks.io import TaskIO

    with pytest.raises(PermissionError, match="SEALED"):
        TaskIO(SEALED, tmp_path)
    for kind in ("label", "tile"):
        with pytest.raises(PermissionError, match="SEALED"):
            worker.execute_job({"type": kind, "game_id": SEALED, "video_path": "x"})


@pytest.mark.parametrize(
    ("train", "val"), [([USED], [USED]), ([TRAINED["recording"]], [SEALED])]
)
def test_a_training_task_refuses_a_game_it_may_not_learn_from(
    register, tmp_path, train, val
):
    from training.tasks.train import run_train

    payload = {"train_games": train, "val_games": val}
    with pytest.raises(PermissionError, match="refused"):
        run_train(item={"payload": payload}, local_work_dir=tmp_path, server_share="")


def test_a_labelling_set_of_a_protected_game_is_no_training_data(register, tmp_path):
    from training.data_prep.game_sidecars import HoldOut, held_set_frames

    registry = tmp_path / "registry.json"
    ids = [SEALED, USED, TRAINED["recording"]]
    registry.write_text(json.dumps([{"game_id": g, "path": ""} for g in ids]))
    for number, game in enumerate(ids):
        where = tmp_path / f"set{number}"
        where.mkdir()
        (where / "manifest.json").write_text(json.dumps({"game_id": game}))
        (where / "labels.json").write_text("[]")
    held = [
        held_set_frames(tmp_path / f"set{n}", HoldOut(), registry_path=registry)
        for n in range(3)
    ]
    assert held == [None, None, set()]


def test_answers_about_a_protected_game_become_no_labels(register, tmp_path):
    from training.correction_ingester import ingest_annotations

    (tmp_path / "manifest.json").write_text(json.dumps({"game_id": SEALED}))
    (tmp_path / "annotation_results.json").write_text("{}")
    with pytest.raises(PermissionError, match="SEALED"):
        ingest_annotations(tmp_path, tmp_path / "labels")
    assert not (tmp_path / "labels").exists()


def test_the_reader_needs_nothing_but_python(tmp_path):
    """It is copied alone to computers that have neither package."""
    copy = tmp_path / "game_use.py"
    copy.write_bytes(Path(game_use.__file__).read_bytes())
    done = subprocess.run(
        [
            sys.executable,
            "-I",
            "-S",
            "-c",
            f"import runpy; runpy.run_path({str(copy)!r})",
        ],
        capture_output=True,
        text=True,
    )
    assert done.returncode == 0, done.stderr


def test_a_set_that_mixes_games_is_as_closed_as_the_strictest_of_them(
    register, tmp_path
):
    where = tmp_path / "packet_001"
    where.mkdir()

    def made_of(*games):
        frames = [{"context": {"game_id": g}} for g in games]
        doc = {"game_id": "packet_001", "source_video": None, "frames": frames}
        doc["packet_type"] = "gold_standard"
        (where / "manifest.json").write_text(json.dumps(doc))
        return game_use.refusal(where)

    assert made_of(USED, TRAINED["recording"]) is None
    assert "SEALED" in made_of(USED, SEALED)
    assert "a game nobody knows" in made_of(USED, "a game nobody knows")
    assert "cannot tell" in made_of()


def test_every_origin_a_set_names_must_be_placed(register, tmp_path):
    where = tmp_path / "team_a__2001_vs_Used__set"
    where.mkdir()

    def says(doc):
        raw = doc if isinstance(doc, bytes) else json.dumps(doc).encode()
        (where / "manifest.json").write_bytes(raw)
        return game_use.refusal(where)

    assert says({"game_id": USED, "clip": "whole.mp4"}) is None
    assert says({"game_id": USED, "clip": "X:/videos/Used game folder"}) is None
    assert says({"frames": [1, 2]}) is None  # the folder's own name says it
    assert says({"game_id": USED, "clip": "X:/nobody/knows.mp4"})
    assert says({"clip": "whole.mp4"})
    assert says({"frames": [{"game_id": USED}, {"frame": 2}]})
    assert says({"game_id": USED, "frames": [{"game_id": USED}, {"frame": 2}]}) is None
    for part in ("games", "clips", "videos"):
        assert bool(says({part: [USED, "whole.mp4"]})) is (part == "games")
        assert says({part: [USED, "a game nobody knows"]})
        assert says({part: [USED, 7]})
    assert says({"games": {USED: {"frames": 3}}}) is None
    assert says({"games": {SEALED: {"frames": 3}}})
    # each origin by itself, however well the others are placed; and no other shape
    assert says({"game_id": USED, "source_video": None})
    assert says({"game_id": where.name, "clip": "X:/videos/Used game folder"}) is None
    assert says({"game_id": USED, "clip": {"game_id": USED}})
    assert says({"game_id": USED, "clips": {USED: 1}})
    assert says({"game_id": USED, "games": [{"game_id": USED}]})
    assert says({"game_id": [USED]})
    assert says({"game_id": USED, "clips": USED})
    for broken in (None, "", 7, [], [USED, None], {"id": 7}):
        assert says({"game_id": broken}), broken
        assert says({"game_id": USED, "clip": broken}), broken
    # whatever field it stands in
    assert says({"game_id": USED, "notes": ["as in", SEALED]})
    assert says({"game_id": USED, "frames": [{"seg": "CAM_20040101_103000"}]})
    assert says({"game_id": USED, "frames": [{"seg": "CAM_20010101_103000"}]}) is None
    assert says({"items": [{"game_id": USED}, "another"]})
    assert says([{"game_id": USED}])
    assert says(b"{not json")
    (where / "manifest.json").unlink()
    assert game_use.refusal(where) is None
    (where / "game.json").write_text("{}")
    assert game_use.refusal(where)


def test_an_empty_list_of_games_in_a_version_record_is_no_origin(register, tmp_path):
    where = tmp_path / "a_set"
    where.mkdir()
    items = [{"game_id": USED}, {"game_id": USED}]

    def says(**other):
        doc = {"items": items, "version": {"made": "once", "games": []}, **other}
        (where / "manifest.json").write_text(json.dumps(doc))
        return game_use.refusal(where)

    assert says() is None
    assert "SEALED" in says(items=[*items, {"game_id": SEALED}])
    # an item that cannot be placed, and a set that names no game at all
    assert "manifest" in says(items=[*items, {"game_id": "nobody knows"}])
    assert "cannot tell" in says(items=[])
    # every other empty origin, also in a version record, and the same one anywhere else
    for other in (
        {"games": []},
        {"version": {"games": {}}},
        {"version": {"games": None}},
        {"version": {"games": [""]}},
        {"version": {"clips": []}},
        {"version": {"games": [], "clips": []}},
        {"version": {"part": {"games": []}}},
        {"version": [{"games": []}]},
        {"made_by": {"games": []}},
        {"part": {"version": {"games": []}}},
    ):
        assert "manifest" in says(**other), other
    # a version record that does name a game counts like any other part
    assert "SEALED" in says(version={"games": [SEALED]})


def test_only_a_packet_of_many_games_may_be_called_by_its_folder(register, tmp_path):
    where = tmp_path / "packet_001"
    where.mkdir()
    frames = [{"context": {"game_id": USED}}, {"context": {"game_id": USED}}]
    packet = {"game_id": "packet_001", "source_video": None, "frames": frames}
    packet["packet_type"] = "tracking_loss"

    def says(**other):
        (where / "manifest.json").write_text(json.dumps({**packet, **other}))
        return game_use.refusal(where)

    assert says() is None
    assert "SEALED" in says(frames=[*frames, {"context": {"game_id": SEALED}}])
    for other in (
        {"packet_type": "another"},
        {"frames": [*frames, {"context": {}}]},
        {"frames": [*frames, {"game_id": USED}]},
        {"frames": []},
        {"source_video": "X:/nobody/knows.mp4"},
        {"source_video": ""},
        {"game_id": "another_packet"},
        {"clip": None},
        {"parts": [{"game_id": "packet_001"}]},
    ):
        assert "manifest" in says(**other), other


def test_a_path_is_read_as_a_path_however_short_it_is(register, tmp_path, monkeypatch):
    (tmp_path / "picture.jpg").write_bytes(b"")
    (tmp_path / "manifest.json").write_text(json.dumps({"game_id": SEALED}))
    monkeypatch.chdir(tmp_path)
    for what in (Path("picture.jpg"), "picture.jpg", "./picture.jpg"):
        assert "SEALED" in game_use.refusal(what), what


def test_a_file_of_no_known_kind_must_say_whose_it_is(register, tmp_path):
    folder = tmp_path / "Used game folder"
    (folder / "2001.01.01-10.00.00").mkdir(parents=True)
    (folder / "cut.by.hand").mkdir()
    for name in ("recording", "clip.00"):
        (folder / name).write_bytes(b"")
        assert game_use.refusal(folder / name), name
    for name in ("2001.01.01-10.00.00", "cut.by.hand"):
        assert game_use.refusal(folder / name) is None, name


def test_a_picture_deep_in_a_set_is_as_closed_as_the_set(register, tmp_path):
    strips = tmp_path / "a_set" / "strips"
    strips.mkdir(parents=True)
    for game, refused in ((SEALED, True), (USED, False)):
        (strips.parent / "manifest.json").write_text(json.dumps({"game_id": game}))
        assert bool(game_use.refusal(strips / "f000001.jpg")) is refused


def test_a_link_speaks_for_what_it_leads_to(register, tmp_path):
    used, kept = tmp_path / "Used game folder", tmp_path / "Kept folder"
    used.mkdir()
    kept.mkdir()
    (kept / "whole.mp4").write_bytes(b"")
    (tmp_path / "nobody.mp4").write_bytes(b"")
    try:
        (used / "whole.mp4").symlink_to(kept / "whole.mp4")
        (used / "part.mp4").symlink_to(tmp_path / "nobody.mp4")
    except OSError:
        pytest.skip("this computer makes no links")
    assert "SEALED" in game_use.refusal(used / "whole.mp4")
    assert "cannot tell" in game_use.refusal(used / "part.mp4")
    made = tmp_path / "a_set"
    made.mkdir()
    (made / "whole.mp4").symlink_to(kept / "whole.mp4")
    for clip, why in (
        (str(used / "whole.mp4"), "SEALED"),
        (str(used / "part.mp4"), "leads to"),
        ("whole.mp4", "SEALED"),  # an ordinary name beside the manifest
    ):
        doc = {"game_id": USED, "clip": clip}
        (made / "manifest.json").write_text(json.dumps(doc))
        assert why in game_use.refusal(made), clip


def _link_a_folder(link, target):
    """A link to a folder; on Windows a junction, which needs no special right."""
    if sys.platform == "win32":
        import _winapi

        _winapi.CreateJunction(str(target), str(link))
    else:
        link.symlink_to(target, target_is_directory=True)


@pytest.fixture
def linked_set(register, tmp_path):
    """A set, and folders called after the used game that are links into the kept game's folder."""
    kept, made = tmp_path / "Kept folder", tmp_path / "a_set"
    (kept / "part").mkdir(parents=True)
    (made / "parts").mkdir(parents=True)
    _link_a_folder(tmp_path / USED, kept)
    _link_a_folder(made / "parts" / USED, kept)

    def says(clip):
        doc = {"game_id": USED, "clip": clip}
        (made / "manifest.json").write_text(json.dumps(doc))
        return game_use.refusal(made)

    return says


@pytest.mark.parametrize("end", ["whole.mp4", "part/whole.mp4", "gone/whole.mp4"])
def test_a_linked_folder_is_followed_though_the_file_is_not_there(
    linked_set, tmp_path, end
):
    """The name says the used game, the folder leads into the kept one, and the file is missing."""
    assert not (tmp_path / USED / end).exists()
    assert "SEALED" in linked_set(str(tmp_path / USED / end))
    assert "SEALED" in linked_set(f"parts/{USED}/{end}")  # from the manifest's folder


def test_a_linked_folder_that_leads_nowhere_known_refuses(linked_set, tmp_path):
    (tmp_path / "nobody").mkdir()
    (tmp_path / "there").mkdir()
    _link_a_folder(tmp_path / "there" / USED, tmp_path / "nobody")
    clip = str(tmp_path / "there" / USED / "whole.mp4")
    assert "leads to" in linked_set(clip)
    (tmp_path / "nobody").rmdir()  # and the same when what it leads to is gone
    assert "leads to" in linked_set(clip)


def test_a_whole_path_is_followed_also_through_the_folder_it_is_seen_from(tmp_path):
    """A tool can be started in a folder that is itself a link."""
    (tmp_path / "kept").mkdir()
    _link_a_folder(tmp_path / "here", tmp_path / "kept")
    clip = tmp_path / "here" / "whole.mp4"
    leads = game_use._leads_to(tmp_path / "here", str(clip))
    assert leads == os.path.join(os.path.realpath(tmp_path / "kept"), "whole.mp4")
    assert game_use._leads_to(tmp_path / "here", "whole.mp4") is None


def test_a_path_that_is_not_on_this_computer_is_told_by_its_name(linked_set, tmp_path):
    assert linked_set(f"X:/videos/{USED}/whole.mp4") is None
    assert linked_set(str(tmp_path / "gone" / USED / "whole.mp4")) is None
    assert linked_set("whole.mp4") is None


def test_an_origin_that_cannot_be_followed_refuses(linked_set, tmp_path, monkeypatch):
    clip = str(tmp_path / "elsewhere" / USED / "whole.mp4")
    assert linked_set(clip) is None
    real = os.path.realpath

    def closed(path, *, strict=False):
        if strict and "elsewhere" in str(path):
            raise PermissionError("no access")
        return real(path, strict=strict)

    monkeypatch.setattr(os.path, "realpath", closed)
    assert "cannot be followed" in linked_set(clip)


def test_a_register_moves_to_another_writer_by_saying_every_line_again(register):
    """The way out when the writer's computer is gone: its name stands in the first line for good."""
    old = register(permit(COUNTED, "count", "rule")).read_bytes()
    rows = [json.loads(line) for line in old.splitlines()]
    said = [
        {k: v for k, v in r.items() if k not in ("prev", "sum", "left")} for r in rows
    ]
    said[0]["writer"] = "another computer"
    before, after = game_use.parse(old), game_use.parse(game_use.chained(said))
    assert after.writer == "another computer"
    for part in ("status", "names", "files", "derived", "permits"):
        assert getattr(before, part) == getattr(after, part), part
    assert not set(before.heads) & set(after.heads)  # so every computer must be told


def test_things_used_together_must_all_be_placed_and_allowed(register):
    assert game_use.refusal([USED, "/x/Used game folder"]) is None
    for other in ("/x/unplaced.json", None, "", "/x/Kept folder/rows.json"):
        assert game_use.refusal([USED, other])
        assert game_use.refusal([other, USED])
    assert game_use.refusal([])


def test_many_askers_at_once_while_the_register_grows(register, tmp_path):
    path = register()
    answers = []

    def ask():
        for _ in range(40):
            answers.append(game_use.refusal(USED))

    threads = [threading.Thread(target=ask) for _ in range(6)]
    for thread in threads:
        thread.start()
    head = head_of(path.read_bytes())
    for n in range(8):
        head = game_use.add(path, [{**USE, "purpose": f"use {n}"}], after=head).head
    for thread in threads:
        thread.join()
    assert answers == [None] * 240
    assert {p.name for p in (tmp_path / "home" / "seen").iterdir()} <= set(
        game_use.parse(path.read_bytes()).heads
    )


def test_two_writers_at_once_add_one_entry(register):
    """Both go on from the same line: one adds, the other is turned away and nothing is mixed."""
    path = register()
    before = path.read_bytes()
    code = (
        "import json, sys; from pathlib import Path; "
        "from training.data_prep import game_use; "
        "game_use.HOME = Path(sys.argv[4]); "
        "game_use.add(Path(sys.argv[1]), [json.loads(sys.argv[2])], after=sys.argv[3])"
    )
    writers = [
        subprocess.Popen(
            [
                sys.executable,
                "-c",
                code,
                str(path),
                json.dumps({**USE, "purpose": f"writer {n}"}),
                head_of(before),
                str(game_use.HOME),
            ],
            stderr=subprocess.DEVNULL,
        )
        for n in range(3)
    ]
    assert sorted(w.wait(60) for w in writers) == [0, 1, 1]
    reg = game_use.parse(path.read_bytes())
    assert len(reg.heads) == before.count(b"\n") + 1
    with (
        game_use._writing,
        pytest.raises(game_use.RegisterError, match="else is writing"),
    ):
        game_use.add(path, [USE], after=reg.head)


def test_one_protected_set_does_not_stop_the_others_from_merging(register, tmp_path):
    from training.cli import merge_label_sets

    registry = []
    segments = [{"seg": "s", "global_offset": 0, "frames": 9}]
    for name, gid, folder in (
        ("one", USED, "Used game folder"),
        ("two", SEALED, "Kept folder"),
    ):
        game = tmp_path / folder
        game.mkdir()
        doc = {"game_id": gid, "segments": segments}
        (game / "game.json").write_text(json.dumps(doc))
        registry.append({"game_id": gid, "path": str(game)})
        (tmp_path / name).mkdir()
        made = {"game_id": gid, "clip": str(game / "combined.mp4")}
        (tmp_path / name / "manifest.json").write_text(json.dumps(made))
        (tmp_path / name / "labels.json").write_text("[]")
    dirs = [tmp_path / "one", tmp_path / "two"]
    planned, _, refused = merge_label_sets.plan(dirs, registry)
    assert list(planned) == ["one"], refused
    assert "SEALED" in refused["two"]


def test_a_data_set_is_built_from_the_trained_games_only(register, tmp_path):
    from training.data_prep.create_temporal_dataset import _scan_tile_index
    from training.data_prep.organize_dataset import organize_dataset

    tiles = tmp_path / "tiles"
    for game in (USED, SEALED, TRAINED["recording"], "team_a__2002_vs_Trained__b"):
        (tiles / game).mkdir(parents=True)
        (tiles / game / "seg_frame_000008_r1_c1.jpg").write_bytes(b"jpg")
    assert {k.split("/")[0] for k in _scan_tile_index(tiles)} == {
        TRAINED["recording"],
        "team_a__2002_vs_Trained__b",
    }
    organize_dataset(tiles, tmp_path / "labels", tmp_path / "out", val_split=0.5)
    made = {p.parent.name for p in (tmp_path / "out" / "images").rglob("*.jpg")}
    assert made == {TRAINED["recording"], "team_a__2002_vs_Trained__b"}
    with pytest.raises(game_use.Refused):
        organize_dataset(
            tiles, tmp_path / "labels", tmp_path / "no", filter_games={SEALED}
        )


def test_a_crop_store_is_asked_about_by_what_its_crops_were_cut_from(
    register, tmp_path
):
    heatmap = pytest.importorskip("training.data_prep.heatmap_dataset")
    trained = TRAINED["recording"]
    for name, source in (
        (f"{trained}_f000012_pos.npy", trained),
        (f"human_{trained}__set_f000012_hneg.npy", f"{trained}__set"),
        (f"{SEALED}_f000012_hard1.npy", SEALED),
    ):
        assert heatmap.crop_source(name) == source
    (tmp_path / "crops").mkdir()
    (tmp_path / "index.json").write_text("its index is not even read")
    for name, why in (
        (f"{SEALED}_f000012_neg0.npy", "SEALED"),
        ("crop_0001.npy", "tell"),
    ):
        crop = tmp_path / "crops" / name
        crop.write_bytes(b"")
        with pytest.raises(game_use.Refused, match=why):
            heatmap.HeatmapCropDataset(tmp_path, "train")
        crop.unlink()
