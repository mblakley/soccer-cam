"""Every function under ``training/`` that opens a recording must ask the register of game use first.

``training/docs/HOLDOUT-POLICY.md`` keeps some games for testing; ``training/data_prep/game_use.py``
is the guard. This reads the code's structure, not its text: in the function that opens a video, a
call of the guard about the same input must come before the open on every way to it, and its answer
must be used. A function that does otherwise is named in :data:`ELSEWHERE` with the reason, so a new
tool cannot land without someone saying how it is guarded. It finds the mistakes it was written for;
it does not prove that nothing is read before the guard is asked.

Not seen here: a video opened by a program that is started, and every read of pictures, tiles and
databases cut earlier. Those in :data:`MADE_EARLIER`, which build or start training from such things,
are run against a refusal instead: nothing of the game may be opened.
"""

import ast
import importlib.abc
import importlib.machinery
import importlib.util
import json
import re
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from starlette.applications import Starlette
from starlette.routing import Mount

import training.annotation_server as srv
from training import field_edit_v2
from training.data_prep import game_use

ROOT = Path(__file__).resolve().parents[1]
#: What opens a video, whatever name it was imported under.
OPENERS = re.compile(
    r"(av\.open|av\.container\.open|cv2\.VideoCapture|.*\bav_open_read|"
    r"(decord|torchcodec|torchvision\.io|imageio)\..+)"
)
GUARD = re.compile(r"(training\.data_prep\.)?game_use\.(require|check|refusal)")

#: Functions that open a recording and do not ask themselves. ``facts``: sizes, frame counts and
#: times only; nobody sees a picture and no model runs. ``output``: it opens its own new file, or its
#: input comes from the shared decoder. Otherwise the function named calls it, and asks first.
ELSEWHERE = {
    "training/cli/add_game.py:measure_segment": "facts",
    "training/cli/concat_video_parts.py:main": "facts",
    "training/cli/service_score_clock.py:_packet_clock": "facts",
    "training/data_prep/game_manifest.py:remap_legacy_labels": "facts",
    "training/data_prep/segment_decode.py:clip_presentation_pts": "facts",
    "training/worker/fop/bseg_run.py:stream_rotation": "training/worker/fop/bseg_run.py:main",
    "training/cli/clip_render.py:main": "output",
    "training/cli/render_camera_path.py:main": "output",
    "training/data_prep/extract_frames.py:_extract_frames_av": "training/data_prep/extract_frames.py:extract_frames",
    "training/data_prep/extract_frames.py:_extract_frames_cv2": "training/data_prep/extract_frames.py:extract_frames",
    "training/data_prep/segment_decode.py:_iter_one": "training/data_prep/segment_decode.py:iter_frames_from_clip",
    "training/data_prep/warped_dataset.py:_probe_wh": "training/data_prep/warped_dataset.py:generate_yolo_dataset",
    "training/field_edit_v2.py:_decode_mid": "the labelling server",
    "training/field_edit_v2.py:_decode_frame": "the labelling server",
    "training/tasks/label.py:run_label": "TaskIO:run_label",
    "training/tasks/tile.py:_tile_segment_to_pack": "TaskIO:run_tile",
}
#: What starts a training, by file: the function, run by the refusal tests below, that reads its data.
TRAINS = {
    "training/cli/b_verifier.py": "b_verifier.check_holdout",
    "training/cli/train_field_outline.py": "dataset.load_samples",
    "training/models/selector_net.py": "candidate_chooser.load_game_records",
    "training/tasks/train.py": "train.run_train",
    "training/train_temporal.py": "temporal_dataset.TemporalBallDataset",
    "training/train_v4_heatmap.py": "heatmap_dataset.HeatmapCropDataset",
}
#: Older scripts that start a training from a ready picture set they are handed, and do not ask. The
#: policy says so; a new one does not belong here. ``io_benchmark`` measures speed and keeps no model.
TRAINS_WITHOUT_ASKING = {
    "training/distributed/go.py",
    "training/distributed/remote_train.py",
    "training/distributed/shard_train.py",
    "training/distributed/train_relay.py",
    "training/experiments/io_benchmark.py",
    "training/train.py",
    "training/train_v3.py",
    "training/train_v4.py",
}


class Code:
    """One file, with the full name of what each call calls."""

    def __init__(self, text: str):
        self.tree = ast.parse(text)
        self.up = {
            child: node
            for node in ast.walk(self.tree)
            for child in ast.iter_child_nodes(node)
        }
        self.alias = {}
        for node in ast.walk(self.tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    self.alias[a.asname or a.name.split(".")[0]] = (
                        a.name if a.asname else a.name.split(".")[0]
                    )
            elif isinstance(node, ast.ImportFrom):
                for a in node.names:
                    self.alias[a.asname or a.name] = f"{node.module}.{a.name}"
        for node in ast.walk(self.tree):  # opener = cv2.VideoCapture
            if isinstance(node, ast.Assign) and isinstance(
                node.value, ast.Attribute | ast.Name
            ):
                said = self.name(node.value)
                for target in node.targets:
                    if isinstance(target, ast.Name) and OPENERS.fullmatch(said):
                        self.alias[target.id] = said

    def name(self, node) -> str:
        if isinstance(node, ast.Name):
            return self.alias.get(node.id, node.id)
        if isinstance(node, ast.Attribute):
            return f"{self.name(node.value)}.{node.attr}"
        return "?"

    def calls(self, wanted, within=None) -> list[ast.Call]:
        return [
            n
            for n in ast.walk(within or self.tree)
            if isinstance(n, ast.Call) and wanted.fullmatch(self.name(n.func))
        ]

    def above(self, node) -> list[ast.AST]:
        found = []
        while node in self.up:
            node = self.up[node]
            found.append(node)
        return found

    def function(self, node):
        kinds = ast.FunctionDef | ast.AsyncFunctionDef
        return next((n for n in self.above(node) if isinstance(n, kinds)), self.tree)

    def asks_before(self, node) -> bool:
        """Whether a call of the guard, with its answer used, lies on every way to ``node``."""
        above = [node, *self.above(node)]
        function = self.function(node)
        for call in self.calls(GUARD, self.function(node)):
            if call.lineno >= node.lineno or self.function(call) is not self.function(
                node
            ):
                continue
            chain = self.above(call)
            stands = next(n for n in chain if isinstance(n, ast.stmt))
            if not self.same_input(call, node, function):
                continue
            if self.name(call.func).endswith("refusal"):
                leaves = ast.Return | ast.Raise | ast.Continue
                if not (
                    isinstance(stands, ast.If) and isinstance(stands.body[-1], leaves)
                ):
                    continue
                asked = stands.test
                if isinstance(asked, ast.NamedExpr):
                    asked = asked.value
                if asked is not call:
                    continue
            elif not isinstance(stands, ast.Expr) or stands.value is not call:
                continue
            around = chain[chain.index(stands) + 1 :]
            branches = (
                ast.If
                | ast.Try
                | ast.For
                | ast.While
                | ast.ExceptHandler
                | ast.match_case
            )
            if all(
                n in above and self.part(n, call) == self.part(n, node)
                for n in around
                if isinstance(n, branches)
            ):
                return True
        return False

    def part(self, branch, node) -> str:
        """The part of ``branch`` that holds ``node``: its body, its ``else``, ..."""
        inside = {id(n) for n in (node, *self.above(node))}
        for name, value in ast.iter_fields(branch):
            held = value if isinstance(value, list) else [value]
            if any(id(v) in inside for v in held):
                return name
        raise AssertionError("it is not in there")

    def same_input(self, guard: ast.Call, opens: ast.Call, function) -> bool:
        """Whether one of the two is given something that the other's input is made from."""
        made = self.made_from(function)
        asked, opened = (
            set().union(*map(self.inputs, [*c.args, *(k.value for k in c.keywords)]))
            for c in (guard, opens)
        )
        return _meet(asked, _back(opened, made)) or _meet(_back(asked, made), opened)

    def inputs(self, node) -> set[str]:
        """The variables an expression is made from, with their fields: ``args.video``."""
        if isinstance(node, ast.Name):
            return set() if node.id in self.alias else {node.id}
        if isinstance(node, ast.Attribute):
            whole = self.name(node)
            if "?" in whole:
                return self.inputs(node.value)
            return set() if whole.split(".")[0] in self.alias else {whole}
        if isinstance(node, ast.Call):
            parts = [*node.args, *(k.value for k in node.keywords)]
            if isinstance(node.func, ast.Attribute):
                parts.append(node.func.value)
        else:
            parts = list(ast.iter_child_nodes(node))
        return set().union(*map(self.inputs, parts))

    def made_from(self, function) -> dict[str, set[str]]:
        made: dict[str, set[str]] = {}
        for n in ast.walk(function):
            if isinstance(n, ast.Assign):
                pairs = [(t, n.value) for t in n.targets]
            elif (
                isinstance(n, ast.NamedExpr | ast.AnnAssign | ast.AugAssign) and n.value
            ):
                pairs = [(n.target, n.value)]
            elif isinstance(n, ast.For | ast.comprehension):
                pairs = [(n.target, n.iter)]
            elif isinstance(n, ast.withitem) and n.optional_vars:
                pairs = [(n.optional_vars, n.context_expr)]
            else:
                continue
            for target, value in pairs:
                for name in self.inputs(target):
                    made.setdefault(name, set()).update(self.inputs(value))
        return made


def _meet(some: set[str], others: set[str]) -> bool:
    return any(
        a == b or a.startswith(f"{b}.") or b.startswith(f"{a}.")
        for a in some
        for b in others
    )


def _back(names: set[str], made: dict[str, set[str]]) -> set[str]:
    """``names`` and everything they were made from."""
    found, todo = set(names), list(names)
    while todo:
        name = todo.pop()
        for target, sources in made.items():
            if _meet({name}, {target}):
                todo += sources - found
                found |= sources
    return found


def _code(path: str) -> Code:
    return Code((ROOT / path).read_text(encoding="utf-8", errors="ignore"))


def _bare(path: str, code: Code) -> set[str]:
    return {
        f"{path}:{getattr(code.function(call), 'name', '<module>')}"
        for call in code.calls(OPENERS)
        if not code.asks_before(call)
    }


def test_every_function_that_opens_a_recording_asks_first():
    bare = set()
    for file in (ROOT / "training").rglob("*.py"):
        path = file.relative_to(ROOT).as_posix()
        bare |= _bare(path, _code(path))
    assert bare == set(ELSEWHERE)


@pytest.mark.parametrize(
    ("body", "asks"),
    [
        ("game_use.require(p)\n    av.open(p)", True),
        ("if why := game_use.refusal(p):\n        return\n    av.open(p)", True),
        ("for p in ps:\n        game_use.check(p)\n        av.open(p)", True),
        ("# game_use.require(p)\n    av.open(p)", False),
        ("av.open(p)\n    game_use.require(p)", False),
        ("game_use.refusal(p)\n    av.open(p)", False),
        ("if why := game_use.refusal(p):\n        print(why)\n    av.open(p)", False),
        ("if q:\n        game_use.require(p)\n    av.open(p)", False),
        (
            "try:\n        game_use.require(p)\n    except E:\n        pass\n    av.open(p)",
            False,
        ),
        ("for q in ps:\n        game_use.require(q)\n    av.open(p)", False),
        ("if q:\n        game_use.require(p)\n    else:\n        av.open(p)", False),
        ("if q:\n        game_use.require(p)\n        av.open(p)", True),
        (
            "try:\n        game_use.require(p)\n    except E:\n        av.open(p)",
            False,
        ),
        (
            "match q:\n        case 1:\n            game_use.require(p)\n"
            "        case _:\n            av.open(p)",
            False,
        ),
        ("q and game_use.require(p)\n    av.open(p)", False),
        ("game_use.require(q)\n    av.open(p)", False),
        ("game_use.require(a.one)\n    av.open(a.other)", False),
        ("game_use.require(a.one)\n    f = a.one / 'x'\n    av.open(str(f))", True),
        ("f = where[q]\n    game_use.require(q)\n    av.open(f)", True),
        ("if game_use.refusal(q):\n        return\n    av.open(p)", False),
        ("other.require(p)\n    av.open(p)", False),
        ("from av import open as look\n    look(p)", False),
        ("import cv2 as c\n    c.VideoCapture(p)", False),
        ("import cv2\n    see = cv2.VideoCapture\n    see(p)", False),
        ("import decord\n    decord.VideoReader(p)", False),
        ("open(p)", None),
    ],
)
def test_this_test_sees_what_it_should(body, asks):
    head = "import av\nfrom training.data_prep import game_use\ndef f(p):\n    "
    code = Code(head + body)
    opened = code.calls(OPENERS)
    assert len(opened) == (asks is not None)
    if opened:
        assert code.asks_before(opened[0]) is asks


def test_the_named_callers_ask_before_they_call():
    for who, how in ELSEWHERE.items():
        if ":" not in how:
            continue
        name = who.split(":")[1]
        path, caller = how.split(":")
        if path == "TaskIO":
            _makes_a_taskio_first(who.split(":")[0], caller, name)
            continue
        code = _code(path)
        calls = code.calls(re.compile(re.escape(name)), _function(code, caller))
        assert calls, (who, how)
        for call in calls:
            assert code.asks_before(call), (who, how, call.lineno)


def _makes_a_taskio_first(path: str, task: str, opener: str):
    """A worker's task makes a ``TaskIO``, which asks, before it opens a video or calls any other
    function of its file; and no other file calls the opener."""
    code = _code(path)
    begins = _function(code, task)
    made = code.calls(re.compile(r".*\bTaskIO"), begins)
    assert made and code.up[code.up[made[0]]] is begins, path  # not in a branch
    own = {n.name for n in code.tree.body if isinstance(n, ast.FunctionDef)}
    for call in code.calls(re.compile(".*"), begins):
        if code.name(call.func) in own or OPENERS.fullmatch(code.name(call.func)):
            assert made[0].lineno < call.lineno, (path, call.lineno)
    users = {
        p.name
        for p in (ROOT / "training").rglob("*.py")
        if opener != task and opener in p.read_text(encoding="utf-8", errors="ignore")
    }
    assert users <= {Path(path).name}
    begins = _function(_code("training/tasks/io.py"), "__init__")
    assert ast.unparse(begins.body[0]) == "game_use.check(game_id)"


def _function(code: Code, name: str):
    return next(
        n
        for n in ast.walk(code.tree)
        if isinstance(n, ast.FunctionDef) and n.name == name
    )


def test_whatever_starts_a_training_is_known():
    """A file that trains either has its data read by a function the refusal tests run, or is one of
    the older scripts the policy names as not covered."""
    training = re.compile(r".*\.(backward|train)")
    trains = set()
    for file in (ROOT / "training").rglob("*.py"):
        path = file.relative_to(ROOT).as_posix()
        for call in _code(path).calls(training):
            given = {k.arg for k in call.keywords}
            if call.func.attr == "backward" or given & {"data", "resume"}:
                trains.add(path)
    assert trains == set(TRAINS) | TRAINS_WITHOUT_ASKING
    run = {p.id for p in _readers()}
    assert set(TRAINS.values()) <= run


def test_the_guard_names_no_recording_and_no_place():
    """This repository is public: names and places live in the register and on each computer."""
    for path in ("training/data_prep/game_use.py", "tests/test_game_use.py"):
        text = (ROOT / path).read_text(encoding="utf-8")
        assert not re.search(r"\b(flash|heat|guest)__", text), path
    guard = (ROOT / "training/data_prep/game_use.py").read_text(encoding="utf-8")
    assert not re.search(r"\b[A-Za-z]:[/\\]\w", guard)


# ---- a refusal comes before any read


class Read(BaseException):
    """Something was opened. Not an Exception, so that no tool can swallow it."""


KEPT = "kept_game"


@pytest.fixture
def nothing_may_be_read(monkeypatch, tmp_path):
    """A protected recording's folder. The guard refuses it, and opening any video, or any file whose
    path names the game, fails the test."""
    import builtins
    import sqlite3

    import av
    import cv2

    folder = tmp_path / KEPT
    folder.mkdir()
    for name in ("seg.mp4", "ball_labels.jsonl", "labels.json", "index.json"):
        (folder / name).write_bytes(b"{}")
    for name in ("manifest.json", "annotation_results.json", "manifest.db", "1.jpg"):
        (folder / name).write_bytes(b"{}")

    def refuse(what, use="develop", scope=None):
        named = what if isinstance(what, list | tuple) else [what]
        return f"{KEPT} is SEALED" if any(KEPT in str(w) for w in named) else None

    def opened(*args, **kwargs):
        raise Read(args)

    def unless_kept(how):
        def read(file, *args, **kwargs):
            if KEPT in str(file):
                raise Read(file)
            return how(file, *args, **kwargs)

        return read

    monkeypatch.setattr(game_use, "refusal", refuse)
    monkeypatch.setattr(av, "open", opened)
    monkeypatch.setattr(cv2, "VideoCapture", opened)
    for owner, names in (
        (Path, ("open", "read_bytes", "read_text")),
        (cv2, ("imread",)),
        (sqlite3, ("connect",)),
        (builtins, ("open",)),
    ):
        for name in names:
            monkeypatch.setattr(owner, name, unless_kept(getattr(owner, name)))
    return folder


@pytest.mark.parametrize(
    "read",
    [
        lambda f: open(f / "1.jpg"),
        lambda f: (f / "index.json").read_text(),
        lambda f: (f / "index.json").read_bytes(),
        lambda f: __import__("numpy").load(f / "1.npy"),
        lambda f: __import__("cv2").imread(str(f / "1.jpg")),
        lambda f: __import__("PIL.Image").Image.open(f / "1.jpg"),
        lambda f: __import__("sqlite3").connect(f / "manifest.db"),
        lambda f: __import__("av").open("x.mp4"),
    ],
)
def test_a_reader_that_does_not_ask_would_be_noticed(nothing_may_be_read, read):
    with pytest.raises(Read):
        read(nothing_may_be_read)


class _Anything(type):
    def __getattr__(cls, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return _Anything(name, (_StandIn,), {})


class _StandIn(metaclass=_Anything):
    """Anything of a package that is not installed: a base class, a decorator, a value."""

    def __init__(self, *args, **kwargs):
        pass

    def __call__(self, given=None, *args, **kwargs):
        return given


class _StandIns(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """Lets a module be imported without the big packages it computes with. The guard is asked before
    any of them is used, so its refusal can be tested where they are not installed."""

    packages = tuple(
        name
        for name in ("torch", "torchvision", "ultralytics", "dask", "distributed")
        if importlib.util.find_spec(name) is None
    )

    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in self.packages:
            return importlib.machinery.ModuleSpec(name, self, is_package=True)
        return None

    def exec_module(self, module):
        module.__getattr__ = lambda name: getattr(_StandIn, name)


@pytest.fixture
def stand_ins(monkeypatch):
    before = dict(sys.modules)
    finder = _StandIns()
    sys.meta_path.append(finder)
    yield
    sys.meta_path.remove(finder)
    for name in set(sys.modules) - set(before):  # nobody else may get them
        if name.split(".")[0] in ("training", *finder.packages):
            module = sys.modules.pop(name)
            up, _, last = name.rpartition(".")
            if up in before and getattr(before[up], last, None) is module:
                delattr(before[up], last)


SEGMENTS = [{"seg": "seg", "global_offset": 0, "frames": 9}]
PICTURES = dict.fromkeys(("prev", "curr", "next"), f"tiles/{KEPT}/1.jpg")


def _readers():
    def lazy(module, name, *args, **kwargs):
        def call(folder):
            there = {
                "DIR": folder,
                "UP": folder.parent,
                "VIDEO": folder / "seg.mp4",
                "LABELS": folder / "ball_labels.jsonl",
                "OUT": folder.parent / "o",
                "TILES": folder.parent / "tiles",
                "OUTLINES": folder.parent / "outlines",
                "TRIPLETS": folder.parent / "triplets.jsonl",
            }
            function = getattr(importlib.import_module(module), name)

            def fill(a):
                if isinstance(a, list):
                    return [fill(x) for x in a]
                return there.get(a, a) if isinstance(a, str) else a

            made = function(*map(fill, args), **{k: fill(v) for k, v in kwargs.items()})
            return next(made) if hasattr(made, "__next__") else made

        return pytest.param(call, id=f"{module.rsplit('.', 1)[-1]}.{name}")

    prep, far, cli = "training.data_prep.", "training.distributed.", "training.cli."
    sides = prep + "game_sidecars"
    row = {"src": "human", "seg": "seg", "f": 1, "a": "not_visible"}
    job = {"payload": {"train_games": [KEPT]}}
    frames = ("DIR", SEGMENTS, [1], 0)
    return [
        lazy(prep + "segment_decode", "iter_frames_from_segments", *frames),
        lazy(prep + "segment_decode", "extract_frames_from_segments", *frames),
        lazy(prep + "segment_decode", "iter_frames_from_clip", "VIDEO", {1: 1}, 0),
        lazy(prep + "extract_frames", "extract_frames", "VIDEO", "OUT"),
        lazy(prep + "frame_diff_detector", "detect_ball_from_video", "VIDEO"),
        lazy(prep + "warped_pack", "iter_video_frames", "VIDEO"),
        lazy(sides, "label_verdicts", "LABELS"),
        lazy(sides, "append_label_rows", "LABELS", [row], game_id="another"),
        lazy(prep + "heatmap_dataset", "HeatmapCropDataset", "DIR"),
        lazy(prep + "organize_dataset", "organize_dataset", "TILES", "DIR", "OUT"),
        lazy(
            prep + "manifest_dataset",
            "build_training_set",
            "x.db",
            "DIR",
            "OUT",
            [KEPT],
            [],
        ),
        lazy("training.correction_ingester", "ingest_annotations", "DIR", "OUT"),
        lazy("training.tasks.train", "run_train", item=job, local_work_dir="OUT"),
        lazy("training.field_outline.dataset", "load_samples", "OUTLINES"),
        lazy("training.temporal_dataset", "TemporalBallDataset", "TRIPLETS"),
        lazy(cli + "b_verifier", "check_holdout", None, KEPT, set(), {"h1": "DIR"}),
        lazy(
            cli + "candidate_chooser",
            "load_game_records",
            KEPT,
            {"camera": "reolink"},
            "DIR",
        ),
        lazy(cli + "generate_field_outline_labels", "sample_frames", ["VIDEO"], 1),
        lazy(far + "dask_coordinator", "tile_segment", "VIDEO", KEPT, "OUT", 8),
        lazy(far + "label_job", "process_segment", "VIDEO", None, None, KEPT),
        lazy(far + "label_job", "run_label_job", "DIR", KEPT, "m", "db"),
        lazy(far + "worker", "do_tile", KEPT, "VIDEO"),
        lazy("training.review_packet_generator", "extract_crops", "VIDEO", [], "OUT"),
    ]


@pytest.fixture
def made_earlier(nothing_may_be_read):
    """Things made from the protected recording before: crops, tiles, outlines, triplets."""
    folder, up = nothing_may_be_read, nothing_may_be_read.parent
    (folder / "crops").mkdir()
    (folder / "crops" / f"{KEPT}_f000001_pos.npy").touch()
    for where in (up / "tiles" / KEPT, up / "outlines" / "labels" / KEPT):
        where.mkdir(parents=True)
        (where / "seg_frame_000008_r1_c1.jpg").touch()
        (where / "1.json").touch()
    (up / "triplets.jsonl").write_text(json.dumps({**PICTURES, "positive": True}))
    return folder


@pytest.mark.parametrize("read", _readers())
def test_a_refusal_comes_before_any_read(made_earlier, stand_ins, read):
    why = "SEALED|no game here may be trained on"
    with pytest.raises((game_use.Refused, PermissionError), match=why):
        read(made_earlier)
    assert not (made_earlier.parent / "o").exists()


def test_what_goes_through_many_leaves_the_protected_one_unread(
    made_earlier, stand_ins, monkeypatch, capsys
):
    from training.annotation.tracking_loss_generator import _learn_exclusions
    from training.cli import build_human_crops, merge_label_sets
    from training.data_prep import create_temporal_dataset
    from training.data_prep.game_sidecars import HoldOut, held_set_frames

    up = made_earlier.parent
    nobody = HoldOut(sets=frozenset(), games=frozenset(), frames={})
    assert held_set_frames(made_earlier, nobody) is None
    planned, _, refused = merge_label_sets.plan([made_earlier], [])
    assert (planned, list(refused)) == ({}, [KEPT])
    assert create_temporal_dataset._scan_tile_index(up / "tiles") == {}
    assert create_temporal_dataset._parse_label_index(up / "tiles") == []
    packets = up / "packets"
    packets.mkdir()
    made_earlier.rename(packets / f"tracking_loss_{KEPT}")
    assert _learn_exclusions(packets) == ({}, {}, [], set())

    store = up / "store"
    store.mkdir()
    (store / "index.json").write_text(json.dumps({"items": []}))
    (up / "holdout.json").write_text(json.dumps({"sets": [], "games": []}))
    sets = ["--far-label-dir", str(packets), "--out", str(store)]
    more = ["--holdout", str(up / "holdout.json")]
    monkeypatch.setattr("sys.argv", ["build_human_crops", *sets, *more])
    monkeypatch.setattr(build_human_crops, "holdout_from_args", lambda args: nobody)
    build_human_crops.main()
    assert f"LEFT OUT tracking_loss_{KEPT}" in capsys.readouterr().out
    heatmap = importlib.import_module("training.train_v4_heatmap")
    assert heatmap.assemble_games(packets, holdout=nobody) == []
    assert f"LEFT OUT tracking_loss_{KEPT}" in capsys.readouterr().out


# ---- the labelling server


@pytest.fixture
def asked(monkeypatch):
    """Every use the server asks about; all are refused."""
    seen = []

    def refuse(what, use="develop", scope=None):
        seen.append((use, scope))
        return "made_up_game is SEALED"

    monkeypatch.setattr(game_use, "refusal", refuse)
    return seen


def _pages():
    # a newer FastAPI keeps an included router's pages apart from the server's own
    every = [*srv.app.routes, *field_edit_v2.router.routes]
    return list(
        {r.path_format + r.name: r for r in every if hasattr(r, "dependant")}.values()
    )


def test_the_server_says_of_every_page_what_it_serves():
    assert {r.path for r in _pages()} == set(srv.ROUTES)


def test_a_page_nobody_described_is_refused(monkeypatch, asked):
    monkeypatch.delitem(srv.ROUTES, "/api/far-label")
    assert TestClient(srv.app).get("/api/far-label").status_code == 403


def test_the_server_serves_nothing_of_a_protected_game(monkeypatch, asked, tmp_path):
    packet = tmp_path / "packets" / "one"
    packet.mkdir(parents=True)
    (packet / "manifest.json").write_text(json.dumps({"frames": []}))
    monkeypatch.setattr(srv, "REVIEW_PACKETS_DIR", tmp_path / "packets")
    monkeypatch.setattr(field_edit_v2, "_resolve", lambda gid: (None, None))
    client = TestClient(srv.app)
    for route in _pages():
        serves = srv.ROUTES[route.path]
        if serves in (None, "inside"):
            continue  # the two tests below
        for method in route.methods:
            asked.clear()
            path = re.sub(r"\{[^}]+\}", "1", route.path)
            answer = client.request(method, path)
            assert answer.status_code == 403, (method, path)
            want = ("develop", None)
            if serves == "marking":
                want = ("mark", "far-label/1")
            assert asked == [serves if isinstance(serves, tuple) else want], path


def test_what_needs_no_asking_says_nothing_of_a_recording():
    """The start page and the script that keeps the pages for later; any other route is asked about."""
    assert {p for p, serves in srv.ROUTES.items() if serves is None} == {"/", "/sw.js"}


SECRET = "what was found in the protected game"


@pytest.fixture
def world(monkeypatch, tmp_path):
    """One protected and one used game, each with everything the lists of the server go through. The
    protected one's own files say ``SECRET`` everywhere and may not be opened."""
    import builtins
    import sqlite3

    allowed: set[tuple[str, str | None]] = set()

    def refuse(what, use="develop", scope=None):
        named = [str(w) for w in (what if isinstance(what, list) else [what])]
        if any(KEPT in w for w in named) and (use, scope) not in allowed:
            return f"{KEPT} is SEALED"
        return None

    monkeypatch.setattr(game_use, "refusal", refuse)
    registry = []
    for game in (KEPT, "used_game"):
        said = SECRET if game == KEPT else "said"
        frames = [
            {"frame_idx": 5, "crop_x0": 1, "hint_x": 3, "hint_y": 4, "reason": said},
        ]
        doc = {"game_id": game, "title": said, "review_type": "confirm_game_ball"}
        doc |= {"frames": frames, "items": [{"reason": said}], "n_frames": 1}
        doc |= {"field_polygon": [[1, 2]] * 4, "field_polygon_source": said}
        doc |= {"field_polygon_note": said, "segments": [], "youtube_id": said}
        doc |= {"game_state": [{"phase": "first_half", "source": said}]}
        answers = [{"frame_idx": 5, "action": said, "source": "human", "item": "1"}]
        answers += [{**answers[0], "frame_idx": 6, "source": "a model"}]
        # at the moment, but with something nobody approved; and by a person, but elsewhere
        answers[0]["note"] = "a remark"
        answers += [{**answers[0], "frame_idx": 7}]
        for folder, names in {
            "packets": ("manifest.json", "annotation_results.json"),
            "far": ("manifest.json", "labels.json"),
            "viewport": ("manifest.json", "labels.json"),
            "player": ("manifest.json", "labels.json"),
            "pick": ("manifest.json", "labels.json"),
            "games": ("manifest.db",),
            "edits": ("meta.json",),
            "video": ("game.json",),
        }.items():
            where = tmp_path / folder / game
            where.mkdir(parents=True)
            for name in names:
                answer = name in ("labels.json", "annotation_results.json")
                (where / name).write_text(json.dumps(answers if answer else doc))
        for name in ("f000005.jpg", "f000006.jpg"):
            strips = tmp_path / "far" / game / "strips"
            strips.mkdir(exist_ok=True)
            (strips / name).write_bytes(said.encode())
        registry.append({"game_id": game, "path": str(tmp_path / "video" / game)})
    (tmp_path / "registry.json").write_text(json.dumps(registry))
    for name, folder in (
        ("REVIEW_PACKETS_DIR", "packets"),
        ("FAR_LABEL_DIR", "far"),
        ("VIEWPORT_LABEL_DIR", "viewport"),
        ("PLAYER_LABEL_DIR", "player"),
        ("BALL_PICK_DIR", "pick"),
        ("GAMES_DIR", "games"),
        ("FIELD_EDIT_DIR", "edits"),
    ):
        monkeypatch.setattr(srv, name, tmp_path / folder)
    monkeypatch.setattr(field_edit_v2, "REG", str(tmp_path / "registry.json"))

    def unless_kept(how):
        def read(file, *args, **kwargs):
            if KEPT in str(file):
                raise Read(file)
            return how(file, *args, **kwargs)

        return read

    def close():
        for owner, name in (
            (builtins, "open"),
            (sqlite3, "connect"),
            (Path, "open"),
            (Path, "read_text"),
            (Path, "read_bytes"),
        ):
            monkeypatch.setattr(owner, name, unless_kept(getattr(owner, name)))

    return allowed, close


LISTS = [p for p, serves in srv.ROUTES.items() if serves == "inside"]


def test_every_list_is_tried():
    made_by_others = {"/api/generate-progress", "/api/generate-packet", "/api/ingest"}
    assert set(LISTS) - made_by_others == set(LEFT_OUT_OF)


LEFT_OUT_OF = (
    "/api/fieldv2/games",
    "/api/phasesv2/games",
    "/api/game-phases",
    "/api/field-boundary",
    "/api/packets",
    "/api/gap-reviews",
    "/api/far-label",
    "/api/viewport-label",
    "/api/player-label",
    "/api/ball-pick",
)


@pytest.mark.parametrize("path", LEFT_OUT_OF)
def test_a_list_leaves_a_protected_game_out_before_it_reads_it(
    world, monkeypatch, path
):
    _, close = world
    close()
    answer = TestClient(srv.app).get(path)
    assert answer.status_code == 200
    assert KEPT not in answer.text and SECRET not in answer.text
    if path not in ("/api/game-phases",):  # its games are databases, here empty ones
        assert "used_game" in answer.text


def test_without_a_register_a_list_is_refused_and_not_empty(world, monkeypatch):
    def unknown(*args, **kwargs):
        raise game_use.RegisterError("it cannot be reached")

    monkeypatch.setattr(game_use, "refusal", unknown)
    client = TestClient(srv.app)
    for path in LEFT_OUT_OF:
        answer = client.get(path)
        assert (answer.status_code, "reached" in answer.text) == (403, True), path


def test_a_permit_shows_the_moments_to_mark_and_nothing_found_before(world):
    allowed, _ = world
    allowed.add(("mark", f"far-label/{KEPT}"))
    client, page = TestClient(srv.app), f"/api/far-label/{KEPT}"
    assert KEPT in client.get("/api/far-label").text
    shown = client.get(page)
    assert shown.status_code == 200
    (frame,) = shown.json()["frames"]
    assert frame == {
        "frame_idx": 5,
        "crop_x0": 1,
        "hint_x": None,
        "hint_y": None,
        "seeded": False,
    }
    assert set(shown.json()) == {"frames", "n_frames", "labels", "labeled"}
    (answer,) = shown.json()[
        "labels"
    ]  # their own, at the moment, in the approved fields
    assert answer == {"frame_idx": 5, "action": SECRET, "source": "human"}
    listed = client.get("/api/far-label").json()
    assert [s["labeled"] for s in listed if s["set"] == KEPT] == [1]
    assert client.get(f"{page}/strip/5").status_code == 200
    assert client.get(f"{page}/strip/6").status_code == 403  # none of its moments
    mark = {"frame_idx": 5, "action": "ball", "x": 1, "y": 2}
    answer = client.post(f"{page}/result", json=mark)
    assert (answer.status_code, answer.json()["labeled"]) == (200, 1)
    elsewhere = {**mark, "frame_idx": 7}
    assert client.post(f"{page}/result", json=elsewhere).status_code == 403
    model = {**mark, "source": "a model"}
    assert client.post(f"{page}/result", json=model).status_code == 403
    for other in ("viewport-label", "player-label", "ball-pick"):
        allowed.add(("mark", f"{other}/{KEPT}"))
        assert client.get(f"/api/{other}/{KEPT}").status_code == 403, other
    # a used game's page is as it was
    assert client.get("/api/far-label/used_game").json()["frames"][0]["hint_x"] == 3


@pytest.mark.parametrize("source", ["a model", "ai", None, ""])
def test_an_answer_that_no_person_gave_is_not_shown_at_a_moment_either(source):
    manifest = {"frames": [{"frame_idx": 5}]}
    answer = {"frame_idx": 5, "action": "ball", "source": source}
    assert srv._blind_answers(manifest, {5: answer}) == {}
    assert srv._blind_answers(manifest, {5: {**answer, "source": "human"}})


def test_a_permit_opens_only_the_context_pictures_of_its_own_set(world, tmp_path):
    allowed, _ = world
    allowed.add(("mark", f"far-label/{KEPT}"))
    context = tmp_path / "static" / "far_ctx" / KEPT
    context.mkdir(parents=True)
    index = {"frames": [4, 6, 15, 16, 900], "found": SECRET}
    (context / "index.json").write_text(json.dumps(index))
    for name in ("g000004", "g000015", "g000016", "g000900", "g000003", "ball"):
        (context / f"{name}.jpg").write_text("a picture")
    (context / "found.json").write_text("{}")
    (tmp_path / "static" / "page.html").write_text("a page")
    pages = srv.PagesAndSetPictures(directory=tmp_path / "static", follow_symlink=True)
    client = TestClient(Starlette(routes=[Mount("/static", pages)]))

    def status(name, game=KEPT):
        return client.get(f"/static/far_ctx/{game}/{name}").status_code

    assert client.get("/static/page.html").status_code == 200
    shown = client.get(f"/static/far_ctx/{KEPT}/index.json").json()
    assert shown == {"frames": [4, 6, 15]}  # up to ten frames from the moment, 5
    assert [status(f"g0000{n}.jpg") for n in ("04", "15")] == [200, 200]
    # too far, farther, not in the index, no neighbour at all, no picture
    for name in ("g000016.jpg", "g000900.jpg", "g000003.jpg", "ball.jpg", "found.json"):
        assert status(name) == 403, name
    (context / "index.json").rename(context / "another.json")
    assert (status("index.json"), status("g000004.jpg")) == (404, 404)
    allowed.clear()
    assert status("g000004.jpg") == 403
    try:
        context.with_name("used_game").symlink_to(context, target_is_directory=True)
    except OSError:
        pytest.skip("this computer makes no links")
    assert status("g000004.jpg", "used_game") == 403


def test_an_input_open_by_permit_is_listed_by_its_name_only(world):
    allowed, close = world
    allowed |= {("prepare", "outline")}
    close()
    client = TestClient(srv.app)
    assert SECRET not in client.get("/api/fieldv2/games").text
    assert KEPT in client.get("/api/fieldv2/games").text
    assert KEPT not in client.get("/api/phasesv2/games").text


def test_a_picture_must_lie_in_the_set_that_was_asked_about(world, tmp_path):
    """By its name or by a link, a picture of a used set can lead to a protected one."""
    client = TestClient(srv.app)
    there = tmp_path / "packets"
    (there / KEPT / "1.jpg").write_bytes(b"x")
    (there / "used_game" / "1.jpg").write_bytes(b"x")
    page = "/api/gap-reviews/used_game/tile"
    assert client.get(f"{page}/1").status_code == 200
    assert client.get(f"{page}/%2e%2e/{KEPT}/1").status_code == 403
    manifest = there / "used_game" / "manifest.json"
    frames = [{"frame_idx": 5, "crop_file": f"../{KEPT}/1.jpg"}]
    manifest.write_text(json.dumps({"game_id": "used_game", "frames": frames}))
    for picture in ("crops", "thumb"):
        answer = client.get(f"/api/packets/used_game/{picture}/5")
        assert answer.status_code == 403, picture
    strips = tmp_path / "far" / "used_game" / "strips"
    try:
        (strips / "f000007.jpg").symlink_to(
            tmp_path / "far" / KEPT / "strips" / "f000005.jpg"
        )
    except OSError:
        pytest.skip("this computer makes no links")
    assert client.get("/api/far-label/used_game/strip/7").status_code == 403


@pytest.mark.parametrize(
    "path",
    [
        "/static/far_ctx/1/a.jpg",
        "/static/x/../far_ctx/1/a.jpg",
        "/static/x/%2e%2e/far_ctx/1/a.jpg",
        "/static//far_ctx//1/a.jpg",
        "/static/far_ctx%5C1%5Ca.jpg",
        "/static/FAR_CTX/1/a.jpg",
        "/static/far_ctx./1/a.jpg",
        "/static/another_folder/a.jpg",
        "/static/far_ctx/1",
    ],
)
def test_pictures_beside_the_pages_are_as_closed_as_their_set(asked, path):
    answer = TestClient(srv.app).get(path)
    assert answer.status_code == 403, path


def test_the_pages_themselves_are_open(asked):
    assert TestClient(srv.app).get("/static/far-label.html").status_code == 200
    assert asked == []


def test_a_refusal_inside_a_page_does_not_stop_the_server(monkeypatch, tmp_path):
    from training import correction_ingester

    def refuse(*args):
        raise game_use.Refused("refused: made_up_game is SEALED")

    monkeypatch.setattr(correction_ingester, "ingest_all_packets", refuse)
    client = TestClient(srv.app)
    answer = client.post("/api/ingest")
    assert (answer.status_code, "SEALED" in answer.text) == (403, True)
    assert client.get("/sw.js").status_code == 200


def test_a_page_open_by_permit_shows_nothing_saved_before(monkeypatch, tmp_path):
    saved = {
        "segments": [
            {"seg": "s", "frames": 100, "global_offset": 0, "fps": 20, "w": 9, "h": 9}
        ],
        "field_polygon": [[1, 2]] * 4,
        "field_polygon_source": "a model",
        "game_state": [
            {"phase": "first_half", "start": ["s", 33], "end": ["s", 44], "source": "x"}
        ],
    }
    (tmp_path / "game.json").write_text(json.dumps(saved))
    where = (str(tmp_path), str(tmp_path / "game.json"))
    monkeypatch.setattr(field_edit_v2, "_resolve", lambda gid: where)
    client = TestClient(srv.app)
    for permit_only in (False, True):

        def answer(what, use="develop", scope=None, closed=permit_only):
            return "SEALED" if closed and use == "develop" else None

        monkeypatch.setattr(game_use, "refusal", answer)
        outline = client.get("/api/fieldv2/made_up").json()
        times = client.get("/api/phasesv2/made_up").json()
        assert (outline["polygon"] is None) is permit_only
        assert (outline["source"] is None) is permit_only
        assert ("33" in json.dumps(times)) is not permit_only
