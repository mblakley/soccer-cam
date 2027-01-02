"""Every file under ``training/`` that opens a recording must ask the register of game use first.

``training/docs/HOLDOUT-POLICY.md`` keeps some games for testing; ``training/data_prep/game_use.py``
is the guard. This test fails when a file opens a video and is not listed below, so a new tool cannot
land without someone saying how it is guarded:

- ``guarded``  it calls ``game_use`` itself.
- ``caller``   the code that hands it the recording is guarded; that file is named and checked.
- ``facts``    it reads sizes, frame counts or times, or joins packets. Nobody sees a picture and no
               model runs; the policy allows that on a sealed game.
- ``output``   it only writes its own video; its input comes from the guarded shared decoder.
"""

import re
from pathlib import Path

from fastapi.testclient import TestClient

import training.annotation_server as srv
from training.data_prep import game_use

ROOT = Path(__file__).resolve().parents[1]
OPENS = re.compile(r"\bav\.open\(|\bVideoCapture\(|\bav_open_read\(")
#: These ask the register inside: a file that only uses them needs no line here.
SHARED = {
    "training/data_prep/segment_decode.py": (
        "iter_frames_from_segments",
        "iter_frames_from_clip",
    ),
    "training/data_prep/extract_frames.py": ("extract_frames",),
    "training/data_prep/game_sidecars.py": ("label_verdicts", "append_label_rows"),
    "training/tasks/io.py": ("__init__",),
}
NOT_GUARDED = {
    "training/cli/add_game.py": "guarded",
    "training/cli/clip_render.py": "output",
    "training/cli/render_camera_path.py": "output",
    "training/cli/concat_video_parts.py": "facts",
    "training/data_prep/game_manifest.py": "facts",
    "training/field_edit_v2.py": "caller:training/annotation_server.py",
    "training/tasks/label.py": "caller:training/tasks/io.py",
    "training/tasks/tile.py": "caller:training/tasks/io.py",
}


def _text(path: str) -> str:
    return (ROOT / path).read_text(encoding="utf-8")


def _openers() -> set[str]:
    files = (ROOT / "training").rglob("*.py")
    return {
        p.relative_to(ROOT).as_posix()
        for p in files
        if OPENS.search(p.read_text(encoding="utf-8", errors="ignore"))
    }


def test_every_file_that_opens_a_recording_is_guarded():
    bare = {p for p in _openers() if not re.search(r"game_use\.\w+\(", _text(p))}
    assert bare == {p for p, how in NOT_GUARDED.items() if how != "guarded"}


def test_the_named_callers_are_guarded():
    for how in NOT_GUARDED.values():
        if how.startswith("caller:"):
            assert re.search(
                r"game_use\.(refusal|check)\(", _text(how.removeprefix("caller:"))
            )


def test_the_shared_readers_ask_before_anything_else():
    for path, names in SHARED.items():
        text = _text(path)
        for name in names:
            body = text[text.index(f"def {name}(") :]
            body = body[: body.find("\ndef ", 1)]
            assert re.search(r"game_use\.(require|refusal|check)\(", body), (path, name)


def test_the_guard_names_no_recording_and_no_place():
    """This repository is public: names and places live in the register and on each computer."""
    for path in ("training/data_prep/game_use.py", "tests/test_game_use.py"):
        assert not re.search(r"\b(flash|heat|guest)__", _text(path)), path
    guard = _text("training/data_prep/game_use.py")
    assert not re.search(r"\b[A-Za-z]:[/\\]\w", guard)


def test_the_labelling_server_serves_nothing_of_a_protected_game(monkeypatch):
    """Every route with a game, a set or a packet in its address, and the pictures beside them."""
    asked = []

    def refuse(what, use="develop"):
        asked.append((Path(what).name, use))
        return "made_up_game is SEALED"

    monkeypatch.setattr(game_use, "refusal", refuse)
    client = TestClient(srv.app)
    paths = [
        (method, re.sub(r"\{[^}]+\}", "1", route.path))
        for route in srv.app.routes
        for method in getattr(route, "methods", None) or ()
        if {"gid", "game_id", "set_id", "packet_id"}
        & set(re.findall(r"\{(\w+)", route.path))
    ]
    assert len(paths) > 20
    paths.append(("GET", "/static/far_ctx/1/a.jpg"))
    for method, path in paths:
        answer = client.request(method, path)
        assert answer.status_code == 403, (method, path, answer.status_code)
    assert {use for _, use in asked} == {"develop", "prepare", "count"}
