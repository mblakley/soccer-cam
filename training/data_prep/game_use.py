"""Which recordings may be used for what: the one guard over the games kept for testing.

The rules are in ``training/docs/HOLDOUT-POLICY.md``. This module reads the register of game use and
**stops the program** (:class:`Refused`) when a use is not allowed. A recording without a line is
SEALED. There is no option that turns the guard off: what a game may be used for changes only by a
new line in the register.

Every tool that opens a recording, or something made from one, calls :func:`require` first::

    game_use.require(game_dir)              # look at it, run something on it, label it
    game_use.require(game_dir, "train")     # let a model learn from it

**Whose is it?** Everything a call names must be placed, each item of a list and each origin a
``manifest.json`` gives: one that cannot be placed refuses the whole call. What is placed in several
ways belongs to all those recordings and takes the strictest status. A :class:`~pathlib.Path` is a
path; a string is one when it holds a separator or something of that name is there; any other string
is a game's or a set's name. Names are a convention, not proof: a recording that lies in another
game's folder under an ordinary name is taken for that game's.

**Where the register is.** It is private and this repository is public, so nothing here says where it
is or how real recordings are named. This computer's ``place.json`` in :data:`HOME` says it::

    {"register": "<path>", "head": "<sha256 of a line>"}

``head`` is given by hand and must be a line of the register, and so must every last line this
computer has seen since; when it cannot write down what it has seen, nothing may be used. So a
register that was replaced, or cut off before a line seen here, is noticed. A tail cut off after the
last line seen here is not: the writer notices that at the next entry. A computer that cannot reach the register may be given a copy by its writer and then says
``"copy"`` in place of ``"register"``. The copy is as new as its delivery, and no permit counts there.
Nothing here can tell a copy that was called the register.
``GAME_USE_REGISTER`` or ``GAME_USE_COPY``, with ``GAME_USE_HEAD``, say the same for one program.
Nothing else is ever used: without them, or when the file cannot be read, no game may be used.

**The register** is one append-only file of JSON lines. Every line holds ``prev``, the sha256 of the
line before it; ``sum``, the sha256 of what it says itself; ``left``, how many lines of the same entry
still follow; ``at`` (when), ``by`` (who wrote it) and ``word`` (on whose word). Kinds of line, each
with the fields in :data:`FIELDS` and no others:

- ``patterns``, the first line and only there: ``game``, a regular expression for a game's name;
  ``file``, one for the camera's own files with a group ``start`` (or ``day`` and ``clock``) giving
  ``YYYYMMDDHHMMSS``; ``inside``, one for the ordinary names of a video in a game's folder, which say
  nothing by themselves; ``writer``, the name of the one computer that writes.
- ``status``: ``recording``, ``status``, ``names`` (its folders and files that carry no id), ``files``
  (first and last start of the camera's files). Status moves only down :data:`STATUSES`; a name
  belongs to one recording for good, and so does a range of files.
- ``permit``: one use that the status alone does not allow, for one ``recording``, ``use`` and
  ``scope`` (see :data:`PERMITS`), under ``rule``, by ``who``, ``once`` or not. ``end`` is true on the
  line that ends it; a new status of the recording ends it too.
- ``derived``: ``name`` of a folder or file made from ``recordings``.
- ``use``, ``exposure``, ``finding``, ``eligibility``: the record of what happened; they allow nothing.

Who a permit is for, whether it is used once, and on whose word a line is written are recorded, not
enforced: that is the work of the register's one writer.

    python -m training.data_prep.game_use ask WHAT USE [--scope SCOPE]
    python -m training.data_prep.game_use add REGISTER LINES (--after HEAD | --create)
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import platform
import re
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

#: From most to least protected.
STATUSES = ("SEALED", "MEASUREMENT", "DEVELOPMENT", "TRAINING")
#: The statuses that allow each use without a permit.
ALLOWED = {
    "develop": ("DEVELOPMENT", "TRAINING"),
    "train": ("TRAINING",),
    "mark": ("DEVELOPMENT", "TRAINING"),
    "prepare": ("DEVELOPMENT", "TRAINING"),
    "count": ("DEVELOPMENT", "TRAINING"),
}
#: What a permit can allow, and on which statuses. None of them implies another.
#: ``mark``: the owner marks the moments of one set; its scope is :data:`BLIND_PAGE`, a slash and the
#: set's folder name. Only that page can show a set without what was found or said about it before.
#: ``prepare``: one input is set; its scope is ``outline`` or ``times``.
#: ``count``: one count, without any picture; its scope is its committed rule, and ``rule`` is the same.
PERMITS = {
    "mark": ("MEASUREMENT",),
    "prepare": ("SEALED", "MEASUREMENT"),
    "count": ("MEASUREMENT",),
}
INPUTS = ("outline", "times")
BLIND_PAGE = "far-label"
FIRST = "0" * 64
#: The endings of what is made from recordings or kept beside them: such a file is its folder's. A file
#: with any other ending may be a recording, and its own name must say whose.
MADE = frozenset(
    ".json .jsonl .txt .csv .tsv .md .yaml .yml .ini .log .lock .npy .npz .pack .db .pt .pth .onnx "
    ".jpg .jpeg .png .excluded".split()
)
#: The fields of a set's ``manifest.json`` that say what it was made from: those that hold one name or
#: path, and those that hold a list of them. ``games`` may also hold a record with one entry per game.
#: Any other shape is refused.
ORIGIN = ("game_id", "game", "clip", "video", "source_video")
ORIGINS = ("games", "clips", "videos")
#: The review packets that gather tiles of many games (:func:`_gathered`).
GATHERED = ("gold_standard", "tracking_loss")

#: This computer's own folder for the guard: ``place.json`` and the last lines it has seen.
HOME = Path.home() / ".soccer-cam" / "game-use"

_TEXT, _TEXTS, _YES = "text", "texts", "yes or no"
_EVERY = {"at": _TEXT, "by": _TEXT, "word": _TEXT, "kind": _TEXT, "left": "count"}
_MAY = {"note": _TEXT, "source": _TEXT, "unit": _TEXT}
#: The fields of each kind of line: those it must have, and those it may have.
FIELDS: dict[str, tuple[dict[str, str], dict[str, str]]] = {
    "patterns": ({"game": _TEXT, "file": _TEXT, "inside": _TEXT, "writer": _TEXT}, {}),
    "status": (
        {"recording": _TEXT, "status": _TEXT},
        {"eligible": _YES, "names": _TEXTS, "files": _TEXTS},
    ),
    "permit": (
        {
            "recording": _TEXT,
            "use": _TEXT,
            "scope": _TEXT,
            "rule": _TEXT,
            "who": _TEXT,
            "once": _YES,
        },
        {"end": _YES},
    ),
    "derived": ({"name": _TEXT, "recordings": _TEXTS}, {}),
    "use": (
        {"recordings": _TEXTS, "use": _TEXT, "purpose": _TEXT, "version": _TEXT},
        {},
    ),
    "exposure": ({"recordings": _TEXTS, "note": _TEXT}, {}),
    "finding": ({"recordings": _TEXTS, "note": _TEXT}, {"said": _TEXTS, "who": _TEXT}),
    "eligibility": ({"recording": _TEXT, "eligible": _YES, "note": _TEXT}, {}),
}


class Refused(SystemExit):
    """A use the register does not allow. It is a SystemExit so that a tool's own
    ``except Exception`` cannot turn the refusal into a skipped file."""


class RegisterError(Exception):
    """The register is missing, damaged, or contradicts itself."""


class Unfinished(RegisterError):
    """The register ends in the middle of an entry: it is being written, or a write broke off."""


@dataclass
class Register:
    """The register as read and checked."""

    status: dict[str, str] = field(default_factory=dict)
    names: dict[str, str] = field(
        default_factory=dict
    )  # folder or file name: recording
    files: dict[str, tuple[str, str]] = field(default_factory=dict)
    derived: dict[str, set[str]] = field(default_factory=dict)
    permits: set[tuple[str, str, str]] = field(default_factory=set)
    game: re.Pattern = re.compile(r"(?!)")
    file: re.Pattern = re.compile(r"(?!)")
    inside: re.Pattern = re.compile(r"(?!)")
    writer: str = ""
    heads: list[str] = field(default_factory=list)  # the hash of every line, in order
    told: dict[str, frozenset[str]] = field(default_factory=dict)  # names looked up

    @property
    def head(self) -> str:
        return self.heads[-1] if self.heads else FIRST

    def status_of(self, recording: str) -> str:
        return self.status.get(recording, "SEALED")


def line_hash(line: bytes) -> str:
    return hashlib.sha256(line).hexdigest()


def _sum(row: dict) -> str:
    said = {k: v for k, v in row.items() if k != "sum"}
    return line_hash(json.dumps(said, sort_keys=True).encode())


def parse(raw: bytes) -> Register:
    """Check the whole chain and every rule of the register, or raise :class:`RegisterError`."""
    reg, left = Register(), 0
    if not raw:
        raise RegisterError("it is empty")
    if not raw.endswith(b"\n"):
        raise Unfinished("its last line is unfinished")
    for number, line in enumerate(raw[:-1].split(b"\n"), 1):
        try:
            row = json.loads(line)
            if row["prev"] != reg.head:
                raise RegisterError("its chain is broken")
            if row["sum"] != _sum(row):
                raise RegisterError("it was changed after it was written")
            _check_fields(row)
            if left and row["left"] != left - 1:
                raise RegisterError("the entry before it was never finished")
            left = row["left"]
            if (number == 1) != (row["kind"] == "patterns"):
                raise RegisterError("the patterns are the first line, and only that")
            _TAKE[row["kind"]](reg, row)
        except RegisterError as e:
            raise RegisterError(f"line {number}: {e}") from None
        except (ValueError, KeyError, TypeError, AttributeError, re.error) as e:
            raise RegisterError(f"line {number} cannot be read ({e!r})") from None
        reg.heads.append(line_hash(line))
    if left:
        raise Unfinished(f"its last entry lacks {left} lines")
    return reg


def _check_fields(row: dict) -> None:
    kind = row["kind"]
    if kind not in FIELDS:
        raise RegisterError(f"unknown kind {kind!r}")
    must, may = FIELDS[kind]
    must = {**_EVERY, **must}
    known = {**_MAY, **may, **must, "prev": _TEXT, "sum": _TEXT}
    if missing := set(must) - set(row):
        raise RegisterError(f"{kind} lacks {sorted(missing)}")
    if extra := set(row) - set(known):
        raise RegisterError(f"{kind} has no field {sorted(extra)}")
    for key, value in row.items():
        if known[key] == _TEXT:
            fine = isinstance(value, str) and bool(value.strip())
        elif known[key] == _TEXTS:
            fine = isinstance(value, list) and bool(value)
            fine = fine and all(isinstance(v, str) and v.strip() for v in value)
        elif known[key] == _YES:
            fine = isinstance(value, bool)
        else:
            fine = type(value) is int and value >= 0
        if not fine:
            raise RegisterError(f"{key!r} is empty or not {known[key]}")
    if not re.match(r"\d{4}-\d{2}-\d{2}\b", row["at"]):
        raise RegisterError("'at' is no date")


def _take_patterns(reg: Register, row: dict) -> None:
    reg.game, reg.file = re.compile(row["game"]), re.compile(row["file"])
    reg.inside, reg.writer = re.compile(row["inside"], re.IGNORECASE), row["writer"]
    if not {"start"} <= set(reg.file.groupindex) and not (
        {"day", "clock"} <= set(reg.file.groupindex)
    ):
        raise RegisterError("'file' has no group for the start")


def _take_status(reg: Register, row: dict) -> None:
    recording, status = row["recording"], row["status"]
    if status not in STATUSES:
        raise RegisterError(f"unknown status {status!r}")
    if STATUSES.index(status) < STATUSES.index(reg.status_of(recording)):
        raise RegisterError(f"{recording}: a status never moves back up")
    if status != reg.status.get(recording):  # a permit was given for the status before
        reg.permits = {p for p in reg.permits if p[0] != recording}
    reg.status[recording] = status
    for name in map(str.lower, row.get("names", ())):
        if reg.names.setdefault(name, recording) != recording or name in reg.derived:
            raise RegisterError(f"the name {name!r} already belongs to something else")
    if "files" in row:
        files = row["files"]
        if len(files) != 2 or not all(re.fullmatch(r"\d{14}", t) for t in files):
            raise RegisterError(f"{recording}: files must be two times")
        first, last = files
        if first > last:
            raise RegisterError(f"{recording}: its files end before they start")
        if reg.files.get(recording, (first, last)) != (first, last):
            raise RegisterError(f"{recording}: its files were given before")
        for other, (a, b) in reg.files.items():
            if other != recording and first <= b and a <= last:
                raise RegisterError(f"{recording}: its files overlap those of {other}")
        reg.files[recording] = (first, last)


def _take_permit(reg: Register, row: dict) -> None:
    recording, use, scope = row["recording"], row["use"], row["scope"]
    if use not in PERMITS:
        raise RegisterError(f"no permit exists for {use!r}")
    if use == "prepare" and scope not in INPUTS:
        raise RegisterError(f"the scope of 'prepare' is one of {INPUTS}")
    if use == "mark" and not re.fullmatch(rf"{BLIND_PAGE}/[^\\/]+", scope):
        raise RegisterError(f"the scope of 'mark' is {BLIND_PAGE}/ and the set's name")
    if use == "count" and scope != row["rule"]:
        raise RegisterError("the scope of 'count' is its rule, word for word")
    if row.get("end"):
        if (recording, use, scope) not in reg.permits:
            raise RegisterError("there is no such permit to end")
        reg.permits.discard((recording, use, scope))
        return
    if recording not in reg.status:
        raise RegisterError(f"{recording} has no status line, so no permit")
    if reg.status[recording] not in PERMITS[use]:
        raise RegisterError(f"no permit for {use!r} on a {reg.status[recording]} game")
    reg.permits.add((recording, use, scope))


def _take_derived(reg: Register, row: dict) -> None:
    name = row["name"].lower()
    if name in reg.names:
        raise RegisterError(f"the name {name!r} already belongs to a recording")
    # said again, it can only gain recordings: a restriction is never written away
    reg.derived.setdefault(name, set()).update(row["recordings"])


def _take_record(reg: Register, row: dict) -> None:
    """What happened is kept; it allows nothing."""


_TAKE = {
    "patterns": _take_patterns,
    "status": _take_status,
    "permit": _take_permit,
    "derived": _take_derived,
    **dict.fromkeys(("use", "exposure", "finding", "eligibility"), _take_record),
}


# ---- reading


@dataclass(frozen=True)
class Place:
    """Where this computer finds the register, and a line that must be in it."""

    path: Path
    head: str
    copy: bool


def place() -> Place:
    """What this computer was told, or :class:`RegisterError`."""
    said = {
        "register": os.environ.get("GAME_USE_REGISTER"),
        "copy": os.environ.get("GAME_USE_COPY"),
        "head": os.environ.get("GAME_USE_HEAD"),
    }
    if not any(said.values()):
        try:
            said = json.loads((HOME / "place.json").read_text(encoding="utf-8-sig"))
        except OSError:
            raise RegisterError("nobody has told this computer where it is") from None
        except ValueError:
            raise RegisterError("this computer's place.json cannot be read") from None
    if not isinstance(said, dict) or bool(said.get("register")) == bool(
        said.get("copy")
    ):
        raise RegisterError("this computer needs either its place or a copy's")
    if not re.fullmatch(r"[0-9a-f]{64}", str(said.get("head") or "")):
        raise RegisterError("this computer was given no line that must be in it")
    return Place(
        Path(said.get("register") or said["copy"]), said["head"], bool(said.get("copy"))
    )


_checked: dict[str, Register] = {}


def _check(raw: bytes) -> Register:
    key = line_hash(raw)
    if key not in _checked:
        _checked[key] = parse(raw)
    return _checked[key]


def current(where: Place | None = None) -> Register:
    """The register, read now and checked against what this computer knows of it."""
    where = where or place()
    # read before the register is, which may grow in between
    known = _seen() | {where.head}
    for wait in (0.2, 0.5, 1.0, None):
        try:
            reg = _check(where.path.read_bytes())
            break
        except OSError:
            raise RegisterError("it cannot be reached") from None
        except Unfinished:
            if wait is None:
                raise
            time.sleep(wait)  # somebody may be writing just now
    if not known <= set(reg.heads):
        raise RegisterError("it lacks a line this computer knows: cut or replaced")
    if reg.head not in known:
        _remember(reg.head)
    return reg


def _seen() -> set[str]:
    """The last lines this computer has seen. Each is a file of its own, so that programs running at
    the same time never undo what another has seen."""
    try:
        return {p.name for p in (HOME / "seen").iterdir() if len(p.name) == 64}
    except FileNotFoundError:
        return set()
    except OSError:
        raise RegisterError(
            "what this computer has seen of it cannot be read"
        ) from None


def _remember(head: str) -> None:
    """Without this, a register cut off again after ``head`` would pass later."""
    try:
        (HOME / "seen").mkdir(parents=True, exist_ok=True)
        (HOME / "seen" / head).touch()
    except OSError:
        raise RegisterError(
            "this computer cannot write down what it has seen of it"
        ) from None


# ---- whose is it


def _in_name(reg: Register, name: str) -> frozenset[str]:
    """The recordings one folder or file name speaks of."""
    if name not in reg.told:
        reg.told[name] = frozenset(_look_up(reg, name))
    return reg.told[name]


def _look_up(reg: Register, name: str) -> set[str]:
    low = name.lower()
    found = set(reg.derived.get(low, ()))
    if low in reg.names:
        found.add(reg.names[low])
    known = [
        r
        for r in reg.status
        if low == r.lower() or low.startswith((f"{r.lower()}__", f"{r.lower()}."))
    ]
    if known:
        found.add(max(known, key=len))
    elif not found and reg.game.match(name):
        found.add(name)  # a game's name without a line: SEALED
    for hit in reg.file.finditer(name):
        parts = hit.groupdict()
        start = parts.get("start") or parts["day"] + parts["clock"]
        inside = {r for r, (a, b) in reg.files.items() if a <= start <= b}
        found |= inside or {name}
    return found


def _parts(text: str) -> list[str]:
    return [p for p in re.split(r"[\\/]+", text) if p not in ("", ".")]


def _may_be_a_recording(path: str, name: str) -> bool:
    """A file of no known kind. What is a folder is one only on the disk; the name cannot tell."""
    ending = os.path.splitext(name)[1].lower()
    if ending in MADE or os.path.isdir(path):
        return False
    return bool(re.fullmatch(r"\.[a-z]\w*", ending)) or os.path.isfile(path)


def _told(reg: Register, path: str) -> set[str]:
    """The recordings a path speaks of. What may be a recording is not its folder's only because it
    lies there: its own name must say so, or be one of the ordinary names that say nothing."""
    parts = _parts(path)
    if parts and _may_be_a_recording(path, parts[-1]):
        if not _in_name(reg, parts[-1]) and not reg.inside.fullmatch(parts[-1]):
            return set()
    return {r for p in parts for r in _in_name(reg, p)}


class _Unplaced(Exception):
    """Something whose recording cannot be told."""


def _gathered(doc: dict, folder: str) -> bool:
    """Whether a manifest declares the one shape whose own ``game_id`` and ``source_video`` say nothing:
    its ``packet_type`` is one of :data:`GATHERED`, its ``game_id`` is its folder's name, its
    ``source_video`` is null and each of its frames names a game. Nothing here tells who made it."""
    frames = doc.get("frames")
    return (
        doc.get("packet_type") in GATHERED
        and doc.get("game_id") == folder
        and doc.get("source_video", "") is None
        and isinstance(frames, list)
        and bool(frames)
        and all(
            isinstance(f, dict)
            and isinstance(f.get("context"), dict)
            and isinstance(f["context"].get("game_id"), str)
            for f in frames
        )
    )


def _leads_to(base: Path, said: str) -> str | None:
    """Where ``said``, seen from ``base``, really is, or ``None`` when no part of it is there. The
    links of the folders that are there are followed also when what should lie in them is not. Raises
    ``OSError`` or ``ValueError`` when that cannot be found out."""
    path = base / said
    for up in (path, *path.parents):
        if up == base and not Path(said).anchor:
            break
        try:
            real = os.path.realpath(up, strict=True)
        except FileNotFoundError:
            try:
                os.lstat(up)
            except FileNotFoundError:
                continue
            real = os.path.realpath(up)  # a link to something that is gone
        return os.path.normpath(os.path.join(real, path.relative_to(up)))
    return None


def _origin(reg: Register, said, key: str, folder: Path) -> set[str]:
    """The recordings one declared origin names, by itself and by what it leads to; empty for the
    ordinary name of a file, which says nothing."""
    if not isinstance(said, str) or not said.strip():
        raise _Unplaced(f"its manifest's {key!r} holds {said!r}")
    ordinary = key not in ("game_id", "game", "games") and reg.inside.fullmatch(said)
    told = _told(reg, said)
    if not told and not ordinary:
        raise _Unplaced(f"its manifest's {key!r} names {said!r}")
    for base in (Path.cwd(), folder):
        try:
            real = _leads_to(base, said)
        except (OSError, ValueError) as e:
            raise _Unplaced(
                f"its manifest's {key!r} cannot be followed: {e!r}"
            ) from None
        if real is not None:
            leads = _told(reg, real)
            if not leads:
                raise _Unplaced(f"its manifest's {key!r} leads to {real!r}")
            told |= leads
    return told


def _origins(
    reg: Register, doc, folder: Path, above: bool, top: bool = True
) -> set[str]:
    """The recordings a set's ``manifest.json`` names, in any of its parts: a set can mix games. Each
    declared origin must name one by itself, whatever the others say; any other text counts when it
    names one. ``above``: whether an enclosing part already names one."""
    if isinstance(doc, str):
        return {r for p in _parts(doc) for r in _in_name(reg, p)}
    found: set[str] = set()
    if isinstance(doc, list):
        each = [_origins(reg, part, folder, above, False) for part in doc]
        if any(each) and not all(each) and not above:
            raise _Unplaced("its manifest names a game for some parts only")
        return found.union(*each)
    if not isinstance(doc, dict):
        return found
    version = doc.get("version") if top else None
    if isinstance(version, dict) and version.get("games") == []:
        # the record of how the set was made lists no game: that names nothing and hides nothing
        doc = {**doc, "version": {k: v for k, v in version.items() if k != "games"}}
    silent = False
    passed = ("game_id", "source_video") if top and _gathered(doc, folder.name) else ()
    for key in (*ORIGIN, *ORIGINS):
        if key not in doc or key in passed:
            continue
        said = [doc[key]] if key in ORIGIN else doc[key]
        if not isinstance(said, list) and not (
            key == "games" and isinstance(said, dict)
        ):
            raise _Unplaced(f"its manifest's {key!r} is no list")
        if not said:
            raise _Unplaced(f"its manifest's {key!r} is empty")
        for one in said:
            told = _origin(reg, one, key, folder)
            silent = silent or not told
            found |= told
    above = above or bool(found)
    if silent and not above:
        raise _Unplaced("its manifest names a file, but no game")
    for key, value in doc.items():
        found |= _in_name(reg, key) | _origins(reg, value, folder, above, False)
    return found


def _beside(reg: Register, path: Path) -> set[str]:
    """The recordings named by a ``game.json`` or a labelling set's ``manifest.json`` at or beside
    ``path``, or up to two folders further up when neither holds one. One that is there and cannot be
    read or understood places nothing."""
    found: set[str] = set()
    for up, folder in enumerate((path, *path.parents)[:4]):
        if found and up > 1:
            break
        for name in ("game.json", "manifest.json"):
            try:
                raw = (folder / name).read_bytes()
            except (FileNotFoundError, NotADirectoryError):
                continue
            except OSError as e:
                raise _Unplaced(f"{name} cannot be read ({e!r})") from None
            try:
                doc = json.loads(raw.decode("utf-8-sig"))
            except ValueError:
                raise _Unplaced(f"{name} cannot be read") from None
            if not isinstance(doc, dict):
                raise _Unplaced(f"{name} is no record of a game or a set")
            if name == "game.json":
                said = doc.get("game_id")
                told = _told(reg, said) if isinstance(said, str) else set()
                if not told:
                    raise _Unplaced("its game.json names no game")
                found |= told
            else:
                found |= _origins(reg, doc, folder, False)
    return found


def recordings_of(reg: Register, what) -> set[str]:
    """Every recording ``what`` (a name or a path) belongs to, by all the signs it carries. Empty, or
    :class:`_Unplaced`, when they do not tell."""
    text = os.fspath(what) if isinstance(what, str | os.PathLike) else None
    if not isinstance(text, str) or not text.strip():
        raise _Unplaced("it is neither a name nor a path")
    if isinstance(what, str) and not re.search(r"[\\/]", text):
        if not os.path.lexists(text):
            return set(_in_name(reg, text))
    found: set[str] = set()
    here = os.path.abspath(text)
    # a link speaks for itself and for what it leads to, and neither covers for the other
    for path in dict.fromkeys((here, os.path.realpath(text))):
        last = _parts(path)[-1:]
        told = _told(reg, path)
        if not told and last and _may_be_a_recording(path, last[0]):
            if not reg.inside.fullmatch(last[0]):
                return set()
        told |= _beside(reg, Path(path))
        if not told:
            return set()
        found |= told
    return found


# ---- asking


def refusal(what, use: str = "develop", scope: str | None = None) -> str | None:
    """Why ``what`` may not be used this way, or ``None`` when it may. ``what`` is a game id, a path,
    or a list of them that are used together: each must be placed, and every recording allowed.
    ``scope`` says which set, input or rule a ``mark``, ``prepare`` or ``count`` is for; only a permit
    for exactly that one counts.

    For a tool that leaves such a game out and goes on, and for a server; any other tool calls
    :func:`require`. Without a readable register it raises :class:`RegisterError`: then no game may
    be used, which is not a reason to leave them out one by one."""
    if use not in ALLOWED:
        raise ValueError(f"unknown use {use!r}")
    where = place()
    reg = current(where)
    found: set[str] = set()
    for item in what if isinstance(what, list | tuple) else [what]:
        try:
            told, why = recordings_of(reg, item), ""
        except _Unplaced as e:
            told, why = set(), f" ({e})"
        if not told:
            return f"{item}: cannot tell which recording it belongs to{why}"
        found |= told
    if not found:
        return "nothing was named"
    for recording in sorted(found):
        status = reg.status_of(recording)
        if status in ALLOWED[use]:
            continue
        if (recording, use, scope) not in reg.permits or status not in PERMITS[use]:
            about = f" ({scope})" if scope else ""
            return f"{recording} is {status}: not to be used for {use!r}{about}"
        if where.copy:
            return (
                f"{recording}: a permit counts only where the register itself is read"
            )
    return None


def held_out() -> frozenset[str]:
    """Every registered recording no model may learn from. A game without a line is not in it: what
    a data set is made from is asked about one by one with :func:`refusal` or :func:`require`."""
    try:
        reg = current()
    except RegisterError as e:
        raise Refused(f"refused: the register of game use: {e}") from None
    return frozenset(r for r, s in reg.status.items() if s not in ALLOWED["train"])


def require(what, use: str = "develop", scope: str | None = None) -> None:
    """Stop the program unless the register allows this use of ``what`` (a game id, a path, or a
    list of them)."""
    try:
        why = refusal(what, use, scope)
    except RegisterError as e:
        why = f"the register of game use: {e}"
    if why:
        raise Refused(f"refused: {why} (training/docs/HOLDOUT-POLICY.md)")


def check(what, use: str = "develop", scope: str | None = None) -> None:
    """:func:`require` for a job of a worker: an ordinary error, so that the worker marks the job
    failed and goes on with the others."""
    if why := refusal(what, use, scope):
        raise PermissionError(f"refused: {why} (training/docs/HOLDOUT-POLICY.md)")


# ---- writing: one computer, by hand, on a written word


def chained(rows: list[dict], head: str = FIRST) -> bytes:
    """``rows`` as one entry of the register, continuing from the line whose hash is ``head``."""
    out = b""
    for left, row in zip(range(len(rows) - 1, -1, -1), rows, strict=True):
        if {"prev", "sum", "left"} & set(row):
            raise RegisterError(
                "prev, sum and left are written by the register, not given"
            )
        full = {**row, "left": left, "prev": head}
        line = json.dumps({**full, "sum": _sum(full)}).encode()
        head = line_hash(line)
        out += line + b"\n"
    return out


_writing = threading.Lock()


@contextlib.contextmanager
def _only_writer(file):
    """Keep every other writer on this computer out while ``file`` is open here."""
    if not _writing.acquire(blocking=False):
        raise RegisterError("somebody else is writing to it")
    try:
        try:
            _lock(file, True)
        except OSError:
            raise RegisterError("somebody else is writing to it") from None
        try:
            yield
        finally:
            _lock(file, False)
    finally:
        _writing.release()


def _lock(file, on: bool) -> None:
    if sys.platform == "win32":
        import msvcrt

        # one byte far past the end, so that nobody who reads is stopped
        file.seek(0x7FFF0000)
        msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK if on else msvcrt.LK_UNLCK, 1)
    else:
        import fcntl

        fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB if on else fcntl.LOCK_UN)


def add(register: Path, rows: list[dict], *, after: str | None) -> Register:
    """Append ``rows`` as one entry after the line whose hash is ``after``, which must be the last;
    ``None`` starts a register where no file is. The caller has that hash from the record kept apart
    from the register, so a register that lost its tail is noticed here.

    Nothing in the file is ever written again. Before the first byte, the hash of the whole entry is
    written down in this computer's own folder. If the write broke off, only the entry with that hash
    is finished: the same call with the same ``rows``, which the writer keeps until the end. If it was
    finished, the same call changes nothing. A shorter or longer entry never fits what is there, not
    even after a whole line, because each line says how many of its entry still follow. The name of the writer's computer guards against a
    mistake, not against somebody who wants to write."""
    if not rows:
        raise RegisterError("there is nothing to add")
    new = chained(rows, after or FIRST)
    writer = (
        parse(new).writer if after is None else None
    )  # checked before there is a file
    if after is None:
        with contextlib.suppress(
            FileExistsError
        ):  # then it must be this very entry, broken off
            open(register, "xb").close()
    with open(register, "r+b", buffering=0) as file:
        with _only_writer(file):
            file.seek(0)
            old = file.readall()
            kept = 0
            if after is not None:
                heads = [line_hash(line) for line in old.split(b"\n")[:-1]]
                if after not in heads:
                    raise RegisterError(
                        "the line to go on from is not in it: cut or replaced"
                    )
                upto = heads.index(after) + 1
                kept = len(b"\n".join(old.split(b"\n")[:upto])) + 1
            tail = old[kept:]
            if not new.startswith(tail):
                raise RegisterError("it already goes on after that line")
            reg = parse(old[:kept] + new)
            if platform.node() != (writer or reg.writer):
                raise RegisterError("this computer is not its writer")
            begun = HOME / "writing" / (after or FIRST)
            if len(tail) < len(new):
                _write_down(begun, line_hash(new), broke_off=bool(tail))
            todo = memoryview(new)[len(tail) :]
            file.seek(len(old))
            _append(file, todo)
            os.fsync(file.fileno())
            file.seek(0)
            if file.readall() != old[:kept] + new:
                raise RegisterError("the file does not hold what was written")
            begun.unlink(missing_ok=True)
    return reg


def _append(file, todo) -> None:
    while todo:
        todo = todo[file.write(todo) :]


def _write_down(begun: Path, entry: str, broke_off: bool) -> None:
    """Keep the hash of the whole entry before any of it is in the register. What is there of a write
    that broke off can also be the beginning of another entry; only the one begun is finished."""
    if broke_off:
        try:
            same = begun.read_text(encoding="ascii") == entry
        except (OSError, ValueError):
            raise RegisterError(
                "a write broke off and this computer does not know which"
            ) from None
        if not same:
            raise RegisterError("another entry was begun here and must be finished")
        return
    begun.parent.mkdir(parents=True, exist_ok=True)
    with open(begun, "w", encoding="ascii") as file:
        file.write(entry)
        file.flush()
        os.fsync(file.fileno())


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(
        description="Ask the register of game use, or add to it."
    )
    todo = parser.add_subparsers(dest="todo", required=True)
    ask = todo.add_parser("ask", help="whether something may be used")
    ask.add_argument("what", nargs="+", help="game ids or paths that are used together")
    ask.add_argument("use", choices=sorted(ALLOWED))
    ask.add_argument("--scope", help="the set, the input or the rule")
    more = todo.add_parser(
        "add", help="append one entry; only on the writer's computer"
    )
    more.add_argument("register", type=Path)
    more.add_argument("lines", type=Path, help="JSON lines without prev, sum and left")
    at = more.add_mutually_exclusive_group(required=True)
    at.add_argument("--after", help="the last line's hash, from the record kept apart")
    at.add_argument("--create", action="store_true", help="start a new register")
    a = parser.parse_args(argv)
    if a.todo == "ask":
        require(a.what, a.use, a.scope)
        print("allowed")
        return
    text = a.lines.read_text(encoding="utf-8")
    rows = [json.loads(line) for line in text.splitlines() if line.strip()]
    reg = add(a.register, rows, after=None if a.create else a.after)
    print(f"it ends with this entry; the last line's sha256 is {reg.head}")


if __name__ == "__main__":
    main()
