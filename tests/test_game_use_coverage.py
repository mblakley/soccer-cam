"""Every function under ``training/`` that opens a recording must ask the register of game use first.

``training/docs/HOLDOUT-POLICY.md`` keeps some games for testing; ``training/data_prep/game_use.py``
is the guard. This reads the code's structure, not its text: in the function that opens a video, a
call of the guard must come before the open on every way to it, and its answer must be used. A
function that does otherwise is named in :data:`ELSEWHERE` with the reason, so a new tool cannot
land without someone saying how it is guarded.

Not seen here: a video opened by a program that is started, and every read of pictures, tiles and
databases cut earlier. What builds or loads training data from those is in :data:`MADE_EARLIER`.
"""

import ast
import json
import re
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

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
#: Functions that take training data, or answers, from something made earlier.
MADE_EARLIER = (
    "training/cli/b_verifier.py",
    "training/cli/candidate_chooser.py",
    "training/cli/merge_label_sets.py",
    "training/cli/train_b_arm.py",
    "training/correction_ingester.py",
    "training/data_prep/create_temporal_dataset.py",
    "training/data_prep/game_sidecars.py",
    "training/data_prep/heatmap_dataset.py",
    "training/data_prep/manifest_dataset.py",
    "training/data_prep/organize_dataset.py",
    "training/data_prep/warped_dataset.py",
    "training/tasks/train.py",
)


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
        for call in self.calls(GUARD, self.function(node)):
            if call.lineno >= node.lineno or self.function(call) is not self.function(
                node
            ):
                continue
            chain = self.above(call)
            stands = next(n for n in chain if isinstance(n, ast.stmt))
            if self.name(call.func).endswith("refusal"):
                leaves = ast.Return | ast.Raise | ast.Continue
                if not (
                    isinstance(stands, ast.If) and isinstance(stands.body[-1], leaves)
                ):
                    continue
                if not isinstance(stands.test, ast.NamedExpr | ast.Call):
                    continue
            elif not isinstance(stands, ast.Expr):
                continue
            around = chain[chain.index(stands) + 1 :]
            branches = ast.If | ast.Try | ast.For | ast.While | ast.ExceptHandler
            if all(n in above for n in around if isinstance(n, branches)):
                return True
        return False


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


def test_whatever_reads_made_training_data_asks():
    for path in MADE_EARLIER:
        assert _code(path).calls(GUARD), path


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


@pytest.fixture
def nothing_may_be_read(monkeypatch, tmp_path):
    """A protected recording's folder. The guard refuses it, and whatever opens one of its files, or
    any video, fails the test."""
    import av
    import cv2

    folder = tmp_path / "kept_game"
    folder.mkdir()
    for name in ("seg.mp4", "ball_labels.jsonl", "labels.json", "index.json"):
        (folder / name).write_bytes(b"{}")

    def refuse(what, use="develop", scope=None):
        return "kept_game is SEALED"

    def opened(*args, **kwargs):
        raise Read(args)

    monkeypatch.setattr(game_use, "refusal", refuse)
    monkeypatch.setattr(av, "open", opened)
    monkeypatch.setattr(cv2, "VideoCapture", opened)
    real = Path.open, Path.read_bytes, Path.read_text

    def guarded(how):
        def read(self, *args, **kwargs):
            if folder in (self, *self.parents):
                raise Read(self)
            return how(self, *args, **kwargs)

        return read

    for name, how in zip(("open", "read_bytes", "read_text"), real, strict=True):
        monkeypatch.setattr(Path, name, guarded(how))
    import builtins

    plain = builtins.open

    def plain_open(file, *args, **kwargs):
        if isinstance(file, str | Path) and folder in Path(file).parents:
            raise Read(file)
        return plain(file, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", plain_open)
    return folder


SEGMENTS = [{"seg": "seg", "global_offset": 0, "frames": 9}]


def _readers():
    def lazy(module, name, *args, **kwargs):
        def call(folder):
            import importlib

            there = {"DIR": folder, "VIDEO": folder / "seg.mp4"}
            there |= {
                "LABELS": folder / "ball_labels.jsonl",
                "OUT": folder.parent / "o",
            }

            def fill(a):
                return there.get(a, a) if isinstance(a, str) else a

            pytest.importorskip(module)
            made = getattr(importlib.import_module(module), name)(
                *map(fill, args), **kwargs
            )
            if hasattr(made, "__next__"):
                next(made)

        return pytest.param(call, id=f"{module.rsplit('.', 1)[-1]}.{name}")

    prep, far = "training.data_prep.", "training.distributed."
    return [
        lazy(
            prep + "segment_decode",
            "iter_frames_from_segments",
            "DIR",
            SEGMENTS,
            [1],
            0,
        ),
        lazy(
            prep + "segment_decode",
            "extract_frames_from_segments",
            "DIR",
            SEGMENTS,
            [1],
            0,
        ),
        lazy(prep + "segment_decode", "iter_frames_from_clip", "VIDEO", {1: 1}, 0),
        lazy(prep + "extract_frames", "extract_frames", "VIDEO", "OUT"),
        lazy(prep + "frame_diff_detector", "detect_ball_from_video", "VIDEO"),
        lazy(prep + "warped_pack", "iter_video_frames", "VIDEO"),
        lazy(prep + "game_sidecars", "label_verdicts", "LABELS"),
        lazy(
            prep + "game_sidecars",
            "append_label_rows",
            "LABELS",
            [{"src": "human", "seg": "seg", "f": 1, "a": "not_visible"}],
            game_id="another",
        ),
        lazy(prep + "heatmap_dataset", "HeatmapCropDataset", "DIR"),
        lazy(
            "training.cli.generate_field_outline_labels", "sample_frames", ["x.mp4"], 1
        ),
        lazy(far + "dask_coordinator", "tile_segment", "VIDEO", "kept_game", "OUT", 8),
        lazy(far + "label_job", "process_segment", "VIDEO", None, None, "kept_game"),
        lazy(far + "label_job", "run_label_job", "DIR", "kept_game", "m", "db"),
        lazy(far + "worker", "do_tile", "kept_game", "VIDEO"),
        lazy("training.review_packet_generator", "extract_crops", "VIDEO", [], "OUT"),
    ]


@pytest.mark.parametrize("read", _readers())
def test_a_refusal_comes_before_any_read(nothing_may_be_read, read):
    (nothing_may_be_read / "crops").mkdir()
    (nothing_may_be_read / "crops" / "kept_game_f000001_pos.npy").touch()
    with pytest.raises((game_use.Refused, PermissionError), match="SEALED"):
        read(nothing_may_be_read)
    assert not (nothing_may_be_read.parent / "o").exists()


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
    client = TestClient(srv.app)
    for route in _pages():
        if srv.ROUTES[route.path] in (None, "inside"):
            continue
        for method in route.methods:
            asked.clear()
            path = re.sub(r"\{[^}]+\}", "1", route.path)
            answer = client.request(method, path)
            assert answer.status_code == 403, (method, path)
            serves = srv.ROUTES[route.path]
            want = ("mark", "1") if serves == "set" else ("develop", None)
            assert asked == [serves if isinstance(serves, tuple) else want], path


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
