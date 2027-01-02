"""The guard over the games kept for testing (``training/docs/HOLDOUT-POLICY.md``).

Every name here is made up: the repository is public, and the real register is not in it."""

import json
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
}
OPEN = {
    "kind": "status",
    "recording": "team_a__2001_vs_Used",
    "status": "DEVELOPMENT",
    "names": ["Used game folder"],
    "files": ["20010101100000", "20010101110000"],
}
TRAINED = {**OPEN, "recording": "team_a__2002_vs_Trained", "status": "TRAINING"}
TRAINED |= {"names": ["Trained folder"], "files": None}
COUNTED = {**TRAINED, "recording": "team_a__2003_vs_Counted", "status": "MEASUREMENT"}
COUNTED |= {"names": ["Counted folder"]}
KEPT = {**TRAINED, "recording": "team_a__2004_vs_Kept", "status": "SEALED"}
KEPT |= {"names": ["Kept folder"], "files": ["20040101100000", "20040101110000"]}


def chain(*rows) -> bytes:
    said = {"at": "2001-01-01", "by": "a test", "word": "nobody's"}
    return game_use.chained([{**said, **row} for row in rows])


@pytest.fixture
def register(tmp_path, monkeypatch, real_game_use_guard):
    path = tmp_path / "server" / "register.jsonl"
    path.parent.mkdir()
    monkeypatch.setattr(game_use, "HOME", tmp_path / "home")
    monkeypatch.setenv("GAME_USE_REGISTER", str(path))

    def write(*rows):
        path.write_bytes(chain(PATTERNS, OPEN, TRAINED, COUNTED, KEPT, *rows))
        return path

    write()
    return write


@pytest.mark.parametrize(
    ("game", "uses"),
    [
        (TRAINED, {"develop", "train", "prepare", "count"}),
        (OPEN, {"develop", "prepare", "count"}),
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


def test_a_permit_allows_one_use_until_it_ends(register):
    permit = {"kind": "permit", "recording": KEPT["recording"], "use": "prepare"}
    register(permit)
    assert game_use.refusal(KEPT["recording"], "prepare") is None
    assert game_use.refusal(KEPT["recording"], "develop")
    assert game_use.refusal(KEPT["recording"], "count")
    register(permit, {**permit, "end": True})
    assert game_use.refusal(KEPT["recording"], "prepare")


def test_an_old_copy_serves_when_the_register_is_away_but_not_for_a_permit(register):
    path = register(
        {"kind": "permit", "recording": KEPT["recording"], "use": "prepare"}
    )
    assert game_use.refusal(OPEN["recording"]) is None  # read once: the copy is kept
    path.rename(path.with_name("away"))
    assert game_use.refusal(OPEN["recording"]) is None
    assert "SEALED" in game_use.refusal(KEPT["recording"])
    assert "not a copy" in game_use.refusal(KEPT["recording"], "prepare")


def test_no_register_and_no_copy_stops_every_use(register, monkeypatch):
    monkeypatch.setenv("GAME_USE_REGISTER", "/nowhere/register.jsonl")
    with pytest.raises(game_use.RegisterError, match="cannot be reached"):
        game_use.refusal(TRAINED["recording"])
    monkeypatch.delenv("GAME_USE_REGISTER")
    with pytest.raises(game_use.RegisterError, match="cannot be reached"):
        game_use.refusal(TRAINED["recording"])


def test_the_place_can_be_written_down_once_for_the_computer(register, monkeypatch):
    path = register()
    monkeypatch.delenv("GAME_USE_REGISTER")
    game_use.HOME.mkdir()
    (game_use.HOME / "places.txt").write_text(f"/nowhere/register.jsonl\n{path}\n")
    assert game_use.refusal(TRAINED["recording"]) is None


def test_a_changed_removed_or_unfinished_line_stops_every_use(register):
    path = register()
    good = path.read_bytes()
    lines = good.split(b"\n")
    for bad in (
        good.replace(b"SEALED", b"TRAINING"),
        b"\n".join(lines[:2] + lines[3:]),
        good[:-1],
        b"",
    ):
        path.write_bytes(bad)
        with pytest.raises(game_use.RegisterError):
            game_use.refusal(TRAINED["recording"])


def test_a_register_rewritten_from_the_start_is_noticed(register):
    path = register()
    assert game_use.refusal(TRAINED["recording"]) is None
    path.write_bytes(chain(PATTERNS, {**KEPT, "status": "TRAINING"}, TRAINED))
    with pytest.raises(game_use.RegisterError, match="rewritten"):
        game_use.refusal(TRAINED["recording"])


@pytest.mark.parametrize(
    ("row", "why"),
    [
        ({**OPEN, "status": "SEALED"}, "never moves back up"),
        ({**OPEN, "status": "FREE"}, "unknown status"),
        ({**OPEN, "word": " "}, "'word' is empty"),
        ({"kind": "note"}, "unknown kind"),
        ({"kind": "permit", "recording": "x", "use": "train"}, "no permit exists"),
        ({"kind": "permit", "recording": "x", "use": "count"}, "the rule"),
        ({"kind": "derived", "name": "x", "recordings": []}, "came from"),
    ],
)
def test_a_line_that_breaks_the_rules_is_refused(row, why):
    with pytest.raises(game_use.RegisterError, match=why):
        game_use.parse(chain(PATTERNS, OPEN, row))


NOTE = {"at": "2001-01-02", "by": "a test", "word": "nobody's"}


def test_adding_only_ever_appends(register):
    path = register()
    before = path.read_bytes()
    game_use.add(path, [{**NOTE, **KEPT, "status": "DEVELOPMENT"}])
    assert path.read_bytes().startswith(before)
    assert game_use.refusal(KEPT["recording"]) is None


def test_lines_that_break_a_rule_leave_the_register_as_it_was(register):
    path = register()
    before = path.read_bytes()
    good = {**NOTE, "kind": "use", "recording": KEPT["recording"]}
    for bad in ({**NOTE, **OPEN, "status": "SEALED"}, {**good, "prev": "0"}):
        with pytest.raises(game_use.RegisterError):
            game_use.add(path, [good, bad])
    assert path.read_bytes() == before


def test_a_register_is_started_only_where_none_is(register, tmp_path):
    path = register()
    before = path.read_bytes()
    lines = tmp_path / "lines.jsonl"
    lines.write_text(json.dumps({**NOTE, **PATTERNS}) + "\n")
    with pytest.raises(FileExistsError):
        game_use.main([str(path), str(lines), "--create"])
    assert path.read_bytes() == before
    with pytest.raises(FileNotFoundError):
        game_use.main([str(tmp_path / "new.jsonl"), str(lines)])
    game_use.main([str(tmp_path / "new.jsonl"), str(lines), "--create"])
    assert game_use.parse((tmp_path / "new.jsonl").read_bytes()).game


# ---- the callers: a protected game is left out or refused, an unreadable register stops all


USED, SEALED = OPEN["recording"], KEPT["recording"]


@pytest.fixture
def no_register(register, tmp_path):
    register().unlink()
    assert not (tmp_path / "home" / "copy.jsonl").exists()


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
        doc = {"game_id": "packet_001", "frames": frames}
        (where / "manifest.json").write_text(json.dumps(doc))
        return game_use.refusal(where)

    assert made_of(USED, TRAINED["recording"]) is None
    assert "SEALED" in made_of(USED, SEALED)
    assert "SEALED" in made_of(USED, "a game nobody knows")
    assert "cannot tell" in made_of()


def test_an_old_copy_is_not_trusted_with_a_name_that_can_gain_recordings(register):
    mixed = {"kind": "derived", "name": "mixed_crops", "recordings": [USED]}
    path = register(mixed)
    used = ["/x/mixed_crops/1.jpg", "/x/Used game folder/whole.mp4"]
    assert [game_use.refusal(w) for w in used] == [None, None]
    path.unlink()
    assert all("the register itself" in game_use.refusal(w) for w in used)
    assert game_use.refusal(USED) is None


def test_things_used_together_must_all_be_allowed(register):
    assert game_use.refusal([USED, None, "/x/Used game folder"]) is None
    assert game_use.refusal([USED, "/x/unplaced.json"]) is None
    assert "SEALED" in game_use.refusal([USED, "/x/Kept folder/rows.json"])


def test_many_askers_at_once_while_the_register_grows(register, tmp_path):
    path = register()
    answers = []

    def ask():
        for _ in range(40):
            answers.append(game_use.refusal(USED))

    threads = [threading.Thread(target=ask) for _ in range(6)]
    for thread in threads:
        thread.start()
    for n in range(8):
        game_use.add(path, [{**NOTE, "kind": "use", "n": n}])
    for thread in threads:
        thread.join()
    assert answers == [None] * 240
    assert sorted(p.name for p in (tmp_path / "home").iterdir()) == ["copy.jsonl"]


def test_writers_at_the_same_time_take_turns(register):
    path = register()
    before = path.read_bytes().count(b"\n")

    writers = [
        subprocess.Popen(
            [
                sys.executable,
                "-c",
                "import sys; from pathlib import Path; "
                "from training.data_prep import game_use; "
                f"[game_use.add(Path(sys.argv[1]), [{ {**NOTE, 'kind': 'use'}!r}]) "
                "for _ in range(5)]",
                str(path),
            ]
        )
        for _ in range(3)
    ]
    assert [w.wait(60) for w in writers] == [0, 0, 0]
    game_use.parse(path.read_bytes())
    assert path.read_bytes().count(b"\n") == before + 15
    assert [p.name for p in path.parent.iterdir()] == [path.name]


def test_one_protected_set_does_not_stop_the_others_from_merging(register, tmp_path):
    from training.cli import merge_label_sets

    registry = []
    segments = [{"seg": "s", "global_offset": 0, "frames": 9}]
    for name, gid in (("one", USED), ("two", SEALED)):
        game = tmp_path / f"game {name}"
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
    rows = [{"file": f"{SEALED}_f000012_neg0.npy", "x": None, "split": "train"}]
    (tmp_path / "index.json").write_text(json.dumps({"summary": {}, "items": rows}))
    with pytest.raises(game_use.Refused, match="SEALED"):
        heatmap.HeatmapCropDataset(tmp_path, "train")
