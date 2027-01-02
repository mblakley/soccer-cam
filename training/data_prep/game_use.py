"""Which recordings may be used for what: the one guard over the games kept for testing.

The rules are in ``training/docs/HOLDOUT-POLICY.md``. This module reads the register of game use and
**stops the program** (:class:`Refused`) when a use is not allowed. A recording without a line is
SEALED. There is no option that turns the guard off: what a game may be used for changes only by a
new line in the register.

Every tool that opens a recording, or something made from one, calls :func:`require` first::

    game_use.require(game_dir)              # look at it, run something on it, label it
    game_use.require(game_dir, "train")     # let a model learn from it

The register is private and this repository is public, so nothing here says where it is or how real
recordings are named. Where it is: the ``GAME_USE_REGISTER`` environment variable, or else the lines
of ``places.txt`` in :data:`HOME`. How recordings are named: the register's own ``patterns`` line.

The register is one append-only file of JSON lines, written only by :func:`add`. Every line holds
``prev``, the sha256 of the line before it, and ``sum``, the sha256 of what it says itself, so a
changed or removed line is noticed. Every line also says ``at`` (when), ``by`` (who wrote it) and
``word`` (on whose word). Kinds of line:

- ``patterns``: ``game``, a regular expression for a game's name, and ``file``, one for the camera's
  own files with a group ``start`` (or ``day`` and ``clock``) giving ``YYYYMMDDHHMMSS``.
- ``status``: ``recording``, ``status``, ``names`` (its folder names), ``files`` (first start and last
  start of the camera's files). Status moves only down :data:`STATUSES`.
- ``permit``: ``recording`` and ``use`` (``prepare`` or ``count``): one use that the status alone does
  not allow. ``rule`` names the committed rule of a count. ``end`` is true on the line that ends it.
- ``derived``: ``name`` of a folder or file made from ``recordings``; it takes the most restrictive
  status among them.
- ``use``, ``exposure``, ``finding``, ``eligibility``: the record of what happened; they allow nothing.

To add lines, write them as JSON lines without ``prev`` and ``sum`` and run::

    python -m training.data_prep.game_use REGISTER LINES [--create]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

#: From most to least protected.
STATUSES = ("SEALED", "MEASUREMENT", "DEVELOPMENT", "TRAINING")
RECORDS = ("use", "exposure", "finding", "eligibility")
#: The statuses that allow each use. ``prepare`` is setting playing times and outline, ``count`` is a
#: count whose rule was committed first; on a protected game both need a permit.
ALLOWED = {
    "develop": ("DEVELOPMENT", "TRAINING"),
    "train": ("TRAINING",),
    "prepare": ("DEVELOPMENT", "TRAINING"),
    "count": ("DEVELOPMENT", "TRAINING"),
}
BY_PERMIT = ("prepare", "count")
FIRST = "0" * 64

#: This computer's own folder for the guard: ``places.txt`` and the last checked copy.
HOME = Path.home() / ".soccer-cam" / "game-use"


class Refused(SystemExit):
    """A use the register does not allow. It is a SystemExit so that a tool's own
    ``except Exception`` cannot turn the refusal into a skipped file."""


class RegisterError(Exception):
    """The register is missing, damaged, or contradicts itself."""


@dataclass
class Register:
    """The register as read and checked."""

    status: dict[str, str] = field(default_factory=dict)
    names: dict[str, set[str]] = field(default_factory=dict)  # folder name: recordings
    files: dict[str, tuple[str, str]] = field(default_factory=dict)
    derived: dict[str, set[str]] = field(default_factory=dict)
    permits: set[tuple[str, str]] = field(default_factory=set)
    game: re.Pattern | None = None
    file: re.Pattern | None = None
    head: str = FIRST
    live: bool = False

    def status_of(self, recording: str) -> str:
        return self.status.get(recording, "SEALED")


def line_hash(line: bytes) -> str:
    return hashlib.sha256(line).hexdigest()


def _sum(row: dict) -> str:
    said = {k: v for k, v in row.items() if k != "sum"}
    return line_hash(json.dumps(said, sort_keys=True).encode())


def parse(raw: bytes) -> Register:
    """Check the whole chain and every rule of the register, or raise :class:`RegisterError`."""
    reg = Register()
    if not raw.endswith(b"\n"):
        raise RegisterError("it is empty or its last line is unfinished")
    for number, line in enumerate(raw[:-1].split(b"\n"), 1):
        try:
            row = json.loads(line)
            if row["prev"] != reg.head:
                raise RegisterError("its chain is broken")
            if row["sum"] != _sum(row):
                raise RegisterError("it was changed after it was written")
            _take(reg, row)
        except RegisterError as e:
            raise RegisterError(f"line {number}: {e}") from None
        except (ValueError, KeyError, TypeError, AttributeError, re.error) as e:
            raise RegisterError(f"line {number} cannot be read ({e!r})") from None
        reg.head = line_hash(line)
    return reg


def _take(reg: Register, row: dict) -> None:
    for key in ("at", "by", "word"):  # when, who wrote it, on whose word
        if not isinstance(row[key], str) or not row[key].strip():
            raise RegisterError(f"{key!r} is empty")
    kind = row["kind"]
    if kind == "patterns":
        reg.game, reg.file = re.compile(row["game"]), re.compile(row["file"])
    elif kind == "status":
        _take_status(reg, row)
    elif kind == "permit":
        if row["use"] not in BY_PERMIT:
            raise RegisterError(f"no permit exists for {row['use']!r}")
        if row["use"] == "count" and not row.get("end") and not row.get("rule"):
            raise RegisterError("a count needs the rule it was committed under")
        permit = (row["recording"], row["use"])
        (reg.permits.discard if row.get("end") else reg.permits.add)(permit)
    elif kind == "derived":
        if not row["recordings"] or isinstance(row["recordings"], str):
            raise RegisterError("something derived needs the recordings it came from")
        # said again, it can only gain recordings: a restriction is never written away
        reg.derived.setdefault(row["name"].lower(), set()).update(row["recordings"])
    elif kind not in RECORDS:
        raise RegisterError(f"unknown kind {kind!r}")


def _take_status(reg: Register, row: dict) -> None:
    recording, status = row["recording"], row["status"]
    if status not in STATUSES:
        raise RegisterError(f"unknown status {status!r}")
    if STATUSES.index(status) < STATUSES.index(reg.status_of(recording)):
        raise RegisterError(f"{recording}: a status never moves back up")
    reg.status[recording] = status
    for name in row.get("names", ()):
        reg.names.setdefault(name.lower(), set()).add(recording)
    if row.get("files"):
        first, last = row["files"]
        if not (re.fullmatch(r"\d{14}", first) and re.fullmatch(r"\d{14}", last)):
            raise RegisterError(f"{recording}: files must be two times")
        reg.files[recording] = (first, last)


def places() -> list[Path]:
    """Where this computer finds the register, best first. Empty when nobody has said."""
    said = os.environ.get("GAME_USE_REGISTER", "")
    if not said:
        try:
            said = (HOME / "places.txt").read_text(encoding="utf-8")
        except OSError:
            return []
    lines = re.split(r"[\n;]", said)
    return [Path(line.strip()) for line in lines if line.strip()]


_checked: dict[str, Register] = {}


def _check(raw: bytes) -> Register:
    key = line_hash(raw)
    if key not in _checked:
        _checked[key] = parse(raw)
    return _checked[key]


def current() -> Register:
    """The register, or the last copy of it that was checked when it cannot be reached."""
    for place in places():
        try:
            raw = place.read_bytes()
        except OSError:
            continue
        reg = _check(
            raw
        )  # a damaged register is an error, never a reason to use the copy
        _keep_copy(raw)
        reg.live = True
        return reg
    try:
        raw = (HOME / "copy.jsonl").read_bytes()
    except OSError:
        raise RegisterError("it cannot be reached, and no copy is here") from None
    reg = _check(raw)
    reg.live = False
    return reg


def _keep_copy(raw: bytes) -> None:
    """Keep what was just checked. A register that no longer continues the copy was rewritten."""
    copy = HOME / "copy.jsonl"
    try:
        old = copy.read_bytes()
    except OSError:
        old = b""
    if old == raw:
        return
    if not raw.startswith(old):
        raise RegisterError(
            "it does not continue the copy kept here, so it was rewritten"
        )
    HOME.mkdir(parents=True, exist_ok=True)
    part = copy.with_name(f"{copy.name}.{os.getpid()}.tmp")
    part.write_bytes(raw)
    os.replace(part, copy)


def _in_name(reg: Register, name: str) -> set[str]:
    """The recordings one folder or file name speaks of."""
    low = name.lower()
    found = reg.names.get(low, set()) | reg.derived.get(low, set())
    known = [
        r
        for r in reg.status
        if low == r.lower() or low.startswith((f"{r.lower()}__", f"{r.lower()}."))
    ]
    if known:
        found.add(max(known, key=len))
    elif not found and reg.game and reg.game.match(name):
        found.add(name)  # a game's name without a line: SEALED
    if reg.file:
        for hit in reg.file.finditer(name):
            parts = hit.groupdict()
            start = parts.get("start") or parts["day"] + parts["clock"]
            inside = {r for r, (a, b) in reg.files.items() if a <= start <= b}
            found |= inside or {name}
    return found


def _beside(path: Path) -> set[str]:
    """The game that a ``game.json`` or a labelling set's ``manifest.json`` beside ``path`` names."""
    for folder in (path, path.parent):
        found = set()
        for name in ("game.json", "manifest.json"):
            try:
                doc = json.loads((folder / name).read_text(encoding="utf-8-sig"))
            except (OSError, ValueError):
                continue
            if isinstance(doc, dict):
                found |= {str(doc[k]) for k in ("game_id", "clip") if doc.get(k)}
        if found:
            return found
    return set()


def recordings_of(reg: Register, what) -> set[str]:
    """Every recording ``what`` (a game id or a path) belongs to, by all the signs it carries."""
    found: set[str] = set()
    is_path = re.search(r"[\\/]", str(what)) is not None
    for text in (str(what), *(_beside(Path(what)) if is_path else ())):
        for name in re.split(r"[\\/]+", text):
            found |= _in_name(reg, name)
    return found


def refusal(what, use: str = "develop") -> str | None:
    """Why ``what`` may not be used this way, or ``None`` when it may. For a tool that leaves such a
    game out and goes on, and for a server; any other tool calls :func:`require`. Without a readable
    register it raises :class:`RegisterError`: then no game may be used, which is not a reason to
    leave them out one by one."""
    if use not in ALLOWED:
        raise ValueError(f"unknown use {use!r}")
    reg = current()
    found = recordings_of(reg, what)
    if not found:
        return f"{what}: cannot tell which recording it belongs to"
    for recording in sorted(found):
        status = reg.status_of(recording)
        if status in ALLOWED[use]:
            continue
        if (recording, use) not in reg.permits:
            return f"{recording} is {status}: not to be used for {use!r}"
        if not reg.live:
            return f"{recording}: {use!r} needs the register itself, not a copy of it"
    return None


def held_out() -> frozenset[str]:
    """Every registered recording no model may learn from. A game without a line is not in it, and
    :func:`refusal` refuses that one too."""
    try:
        reg = current()
    except RegisterError as e:
        raise Refused(f"refused: the register of game use: {e}") from None
    return frozenset(r for r, s in reg.status.items() if s not in ALLOWED["train"])


def require(what, use: str = "develop") -> None:
    """Stop the program unless the register allows this use of ``what`` (a game id or a path)."""
    try:
        why = refusal(what, use)
    except RegisterError as e:
        why = f"the register of game use: {e}"
    if why:
        raise Refused(f"refused: {why} (training/docs/HOLDOUT-POLICY.md)")


def check(what, use: str = "develop") -> None:
    """:func:`require` for a job of a worker: an ordinary error, so that the worker marks the job
    failed and goes on with the others."""
    if why := refusal(what, use):
        raise PermissionError(f"refused: {why} (training/docs/HOLDOUT-POLICY.md)")


def chained(rows: list[dict], head: str = FIRST) -> bytes:
    """``rows`` as the register's own lines, continuing from the line whose hash is ``head``."""
    out = b""
    for row in rows:
        if {"prev", "sum"} & set(row):
            raise RegisterError("prev and sum are written by the register, not given")
        full = {**row, "prev": head}
        line = json.dumps({**full, "sum": _sum(full)}).encode()
        head = line_hash(line)
        out += line + b"\n"
    return out


def add(register: Path, rows: list[dict], *, create: bool = False) -> Register:
    """Append ``rows``, or nothing if any of them breaks a rule. What is already in the file is never
    written again. ``create`` starts a register, and only where no file is."""
    # only the writer needs it: a worker that reads gets this file without the product's package
    from video_grouper.utils.locking import FileLock

    HOME.mkdir(parents=True, exist_ok=True)
    # the lock lies here, not beside the register: nothing but the register is written there
    with FileLock(str(HOME / "register"), timeout=30):
        old = b"" if create else register.read_bytes()
        new = chained(rows, parse(old).head if old else FIRST)
        reg = parse(old + new)
        with open(register, "xb" if create else "ab") as out:
            out.write(new)
            out.flush()
            os.fsync(out.fileno())
        if register.read_bytes() != old + new:
            raise RegisterError("the file does not hold what was written")
    return reg


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Add lines to the register.")
    parser.add_argument("register", type=Path)
    parser.add_argument("lines", type=Path, help="JSON lines without prev and sum")
    parser.add_argument("--create", action="store_true", help="start a new register")
    a = parser.parse_args(argv)
    text = a.lines.read_text(encoding="utf-8")
    rows = [json.loads(line) for line in text.splitlines() if line.strip()]
    reg = add(a.register, rows, create=a.create)
    print(f"added {len(rows)} lines; the last line's sha256 is {reg.head}")


if __name__ == "__main__":
    main()
