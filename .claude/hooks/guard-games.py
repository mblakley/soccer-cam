"""PreToolUse guard: refuse a command or a read that names a path of a game kept for testing.

It asks the same register as the training tools (``training/data_prep/game_use.py``). A computer that
was never told where the register is has nothing to protect: there this does nothing. Only the standard
library is used, because it runs before every command.

What it sees is the text of the call: a game's name, its folder's name or the camera's own file name as
part of a path, whole or cut short by a wildcard. It does not see what a script reads, a folder whose
name says nothing, or a search through a parent folder: those rest on the guard in the tools and on the
session itself. When something goes wrong in here the call is refused, not let through.
"""

import fnmatch
import importlib.util
import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GUARD = ROOT / "training/data_prep/game_use.py"
MEDIA = re.compile(
    r"\.(mp4|mkv|mov|avi|dav|webm|m4v|mpe?g|m2ts|mts|h26[45]|hevc)\b", re.I
)
SEP = "/\\"
#: A name goes on until one of these. A folder's registered name may hold spaces, this does not.
REST = r"[^\s/\\'\"`|;&<>()$*?\[]*"
#: Asking the register is always allowed; its words may look like a path. Another command in it is not.
ASKING = re.compile(r"-m\s+training\.data_prep\.game_use\s+ask\b[^;&|\n$`<>]*")
#: Commands whose bare words are files and folders. Elsewhere a bare name may be a word to search for.
OPENS = re.compile(
    r"(?:^|[;&|(\n])\s*(?:\w+=\S*\s+)*(?:cd|pushd|ls|dir|tree|find|cat|less|more|head|tail|type|cp|copy|mv|"
    r"rm|stat|ffprobe|ffmpeg|ffplay|gci|gc|sl|get-childitem|get-content|set-location|copy-item)\b([^;&|\n]*)",
    re.I,
)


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


def _wildcards(reg, text):
    """The recordings a part of a path with a wildcard in it can stand for. One that begins with fewer
    than four letters says nothing."""
    names = {r.lower(): {r} for r in reg.status} | {
        n: {r} for n, r in reg.names.items()
    }
    names |= {n: set(r) for n, r in reg.derived.items()}
    found = set()
    for part in re.split(r"[/\\\s'\"`|;&<>()$]+", text.lower()):
        if re.match(r"[^*?\[]{4,}[*?\[]", part):
            for name, recordings in names.items():
                if fnmatch.fnmatchcase(name, part):
                    found |= recordings
    return found


def named(guard, reg, text, opened=()):
    """The recordings whose paths ``text`` names. ``opened``: the stretches of it in which a bare name
    is a file or folder too."""
    found = _wildcards(reg, text)
    for pattern in (reg.game, reg.file):
        # the register's own expressions may hold named groups: each is searched by itself
        for hit in re.finditer(pattern.pattern, text, re.I):
            start = hit.start()
            while start and re.match(r"[\w.\-]", text[start - 1]):
                start -= 1
            end = hit.end() + re.match(REST, text[hit.end() :]).end()
            name = text[start:end]
            cut = text[end : end + 1] in ("*", "?", "[")
            if cut and pattern is reg.game:
                low = name.lower()
                known = any(n.startswith(low) for n in map(str.lower, reg.status))
                if known or _wildcards(reg, name + "*"):
                    continue  # judged by what it stands for, above
            bare = any(a <= start < b for a, b in opened)
            if not (cut or bare or _in_a_path(text, start, end)):
                continue
            name = name.rstrip(".")
            tail = text[hit.start() : end].rstrip(".")
            if pattern is reg.file or tail == name:
                # a game's name in other letters is a game's name without a line
                found |= guard._in_name(reg, name) or {name}
            else:  # something stands before the game's name, as in ``table_<game>-2.json``
                low = tail.lower()
                known = [r for r in reg.status if low.startswith(r.lower())]
                found.add(max(known, key=len, default=tail))
    low = text.lower()
    others = {n: {r} for n, r in reg.names.items()}
    others.update({n: set(r) for n, r in reg.derived.items()})
    for name, recordings in others.items():
        at = low.find(name)
        while at >= 0:
            end = at + len(name)
            bare = any(a <= at < b for a, b in opened)
            if not re.match(r"\w", low[at - 1 : at]) and (
                bare or _in_a_path(text, at, end)
            ):
                found |= recordings
            at = low.find(name, end)
    return found


def asked(guard, reg, call):
    """The recordings the call would open."""
    said = call.get("tool_input") or {}
    where = str(call.get("cwd") or "")
    if "command" in said:
        text = ASKING.sub("", str(said["command"]))
        found = named(guard, reg, where + "/")
        # with and without a shell's ``\\ `` for a space: on Windows the same may be a separator
        for form in {text, re.sub(r"[\\`] ", " ", text)}:
            found |= named(guard, reg, form, [m.span(1) for m in OPENS.finditer(form)])
        return found
    found = set()
    for key in ("file_path", "notebook_path", "path"):
        if said.get(key):
            path = os.path.join(where, str(said[key]))
            # a link speaks for itself and for what it leads to
            for form in dict.fromkeys((path, os.path.realpath(path))):
                found |= named(guard, reg, form + "/")
                try:
                    found |= guard._beside(reg, Path(form))
                except guard._Unplaced as e:
                    if not Path(form).resolve().is_relative_to(ROOT):
                        raise guard.RegisterError(f"{form}: {e}") from None
    for key in ("pattern", "glob"):
        if call.get("tool_name") == "Glob" or key == "glob":
            found |= named(guard, reg, str(said.get(key) or ""))
    return found


def why_not(guard, reg, recordings):
    counts = not guard.place().copy  # permits do not count on a copy
    for recording in sorted(recordings):
        status = reg.status_of(recording)
        if status in guard.ALLOWED["develop"]:
            continue
        # a permitted count is run by a session, and its tool asks for that very count
        if counts and any(r == recording and u == "count" for r, u, _ in reg.permits):
            continue
        return (
            f"{recording} is {status}. It is kept for testing and is not opened, and nothing made "
            "from it"
        )
    return None


def unasked(call, error):
    """What is refused while the register cannot be asked: a video, and a read outside the repository."""
    said = call.get("tool_input") or {}
    paths = [said.get(k) for k in ("file_path", "notebook_path", "path")]
    outside = any(
        not (Path(str(call.get("cwd") or "")) / p).resolve().is_relative_to(ROOT)
        for p in paths
        if p
    )
    if outside or MEDIA.search(json.dumps(said)):
        return (
            "no video and nothing outside the repository may be opened while the register of game use "
            f"cannot be asked ({error})"
        )
    print(f"guard-games: the register was not asked: {error}", file=sys.stderr)
    return None


def main():
    call = json.load(sys.stdin)
    guard = load()
    told = any(os.environ.get(f"GAME_USE_{k}") for k in ("REGISTER", "COPY", "HEAD"))
    if not told and not (guard.HOME / "place.json").exists():
        return None
    try:
        reg = guard.current()
    except guard.RegisterError as e:
        return unasked(call, e)
    return why_not(guard, reg, asked(guard, reg, call))


if __name__ == "__main__":
    try:
        reason = main()
    except Exception as e:  # noqa: BLE001 - whatever went wrong, nothing was asked
        reason = f"the register of game use was not asked: {e!r}"
    if reason:
        print(
            f"BLOCKED by .claude/hooks/guard-games.sh: {reason}. See training/docs/HOLDOUT-POLICY.md. "
            "Do not look for another way in; if the work needs it, ask the owner.",
            file=sys.stderr,
        )
        sys.exit(2)
