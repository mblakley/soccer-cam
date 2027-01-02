"""PreToolUse guard: refuse a command or a read that names a path of a game kept for testing.

It asks the same register as the training tools (``training/data_prep/game_use.py``). A computer that
was never told where the register is has nothing to protect: there this does nothing. Only the standard
library is used, because it runs before every command.

What it sees is the text of the call. It looks for a game's name, its folder's name or the camera's own
file name as part of a path. It does not see what a script reads, a folder whose name says nothing, or a
search through a parent folder: those rest on the guard in the tools and on the session itself.
"""

import importlib.util
import json
import os
import re
import sys
from pathlib import Path

GUARD = Path(__file__).resolve().parents[2] / "training/data_prep/game_use.py"
MEDIA = re.compile(r"\.(mp4|mkv|mov|avi|dav|ts)\b", re.I)
SEP = "/\\"
#: A name goes on until one of these. A folder's registered name may hold spaces, this does not.
REST = r"[^\s/\\'\"`|;&<>()$*?]*"
#: Asking the register is always allowed; its words may look like a path.
ASKING = re.compile(r"-m\s+training\.data_prep\.game_use\s+ask\b[^;&|\n]*")


def load():
    spec = importlib.util.spec_from_file_location("game_use", GUARD)
    module = importlib.util.module_from_spec(spec)
    sys.modules["game_use"] = module  # its dataclasses look themselves up there
    spec.loader.exec_module(module)
    return module


def _in_a_path(text, start, end):
    """Whether ``text[start:end]`` is a part of a path, or a file by its ending."""
    return (
        text[start - 1 : start] in tuple(SEP)
        or text[end : end + 1] in tuple(SEP)
        or bool(re.search(r"\.[A-Za-z]\w{1,5}$", text[start:end]))
    )


def named(guard, reg, text):
    """The recordings whose paths ``text`` names."""
    found = set()
    for pattern in (reg.game.pattern, reg.file.pattern):
        # the register's own expressions may hold named groups: each is searched by itself
        for hit in re.finditer(pattern, text):
            start = hit.start()
            while start and re.match(r"[\w.\-]", text[start - 1]):
                start -= 1
            end = hit.end() + re.match(REST, text[hit.end() :]).end()
            name = text[start:end]
            if text[end : end + 1] in ("*", "?"):
                low = name.lower()
                found |= {r for r in reg.status if r.lower().startswith(low)}
            elif _in_a_path(text, start, end):
                found |= guard._in_name(reg, name.rstrip("."))
    low = text.lower()
    others = {n: {r} for n, r in reg.names.items()}
    others.update({n: set(r) for n, r in reg.derived.items()})
    for name, recordings in others.items():
        at = low.find(name)
        while at >= 0:
            end = at + len(name)
            if not re.match(r"\w", low[at - 1 : at]) and _in_a_path(text, at, end):
                found |= recordings
            at = low.find(name, end)
    return found


def asked(guard, reg, call):
    """The recordings the call would open."""
    said = call.get("tool_input") or {}
    where = str(call.get("cwd") or "")
    if "command" in said:
        text = ASKING.sub("", str(said["command"]))
        return named(guard, reg, text) | named(guard, reg, where + "/")
    found = set()
    for key in ("file_path", "notebook_path", "path"):
        if said.get(key):
            path = os.path.join(where, str(said[key]))
            found |= named(guard, reg, path + "/")
            try:
                found |= guard.recordings_of(reg, Path(path))
            except guard._Unplaced:
                pass  # no record beside it that names a game
    for key in ("pattern", "glob"):
        if call.get("tool_name") == "Glob" or key == "glob":
            found |= named(guard, reg, str(said.get(key) or ""))
    return found


def why_not(guard, reg, recordings):
    for recording in sorted(recordings):
        status = reg.status_of(recording)
        if status in guard.ALLOWED["develop"]:
            continue
        # a permitted count is run by a session, and its tool asks for that very count
        if any(r == recording and use == "count" for r, use, _ in reg.permits):
            continue
        return f"{recording} is {status}"
    return None


def main():
    call = json.load(sys.stdin)
    guard = load()
    told = any(os.environ.get(f"GAME_USE_{k}") for k in ("REGISTER", "COPY", "HEAD"))
    if not told and not (guard.HOME / "place.json").exists():
        return None
    try:
        reg = guard.current()
        return why_not(guard, reg, asked(guard, reg, call))
    except Exception as e:  # noqa: BLE001 - whatever went wrong, nothing was asked
        if MEDIA.search(json.dumps(call.get("tool_input") or {})):
            return f"no video may be opened while the register of game use cannot be asked ({e!r})"
        print(f"guard-games: the register was not asked: {e!r}", file=sys.stderr)
        return None


if __name__ == "__main__":
    reason = main()
    if reason:
        print(
            f"BLOCKED by .claude/hooks/guard-games.sh: {reason}. It is kept for testing and is not "
            "opened, and nothing made from it. See training/docs/HOLDOUT-POLICY.md. Do not look for "
            "another way in; if the work needs it, ask the owner.",
            file=sys.stderr,
        )
        sys.exit(2)
