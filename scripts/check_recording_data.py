"""Fail a change that adds the obvious signs of a real recording to this public repository.

Checks the lines a branch adds (the net diff and each commit), new file names, commit
messages and, from CI, the pull request title and description. It is for accidents: it
cannot see positions, outlines, counts, names or pictures. The rule itself is under
"Public repository" in CLAUDE.md.

    python scripts/check_recording_data.py [base] [head]    # default: origin/main HEAD

Made-up data passes: use the year 2099, or a hash of one repeated character. A line that
says ``not-from-a-recording`` is skipped (a published model's checksum, for example).
Matched values are never printed, because CI logs are public too.
"""

import os
import re
import subprocess
import sys
from collections import Counter

MADE_UP_YEAR = "2099"
SKIP_MARK = "not-from-a-recording"
LOCK_FILES = ("uv.lock",)
# Where a bare date or a hash is most likely to come from a game.
STRICT_PATHS = ("training/docs/", "tests/")

_DATE = r"(?P<year>20\d\d)\.(?:0[1-9]|1[0-2])\.(?:0[1-9]|[12]\d|3[01])"
EVERYWHERE = {
    "game id": re.compile(rf"(?:flash|heat)__{_DATE}"),
    "game date key": re.compile(rf"{_DATE}-\d\d\.\d\d\.\d\d"),
    "camera file name": re.compile(
        r"Rec[A-Za-z0-9]{0,8}_(?:DST)?(?P<year>20\d\d)[01]\d[0-3]\d_\d{6}"
    ),
}
STRICT = {
    "date": re.compile(rf"(?<![\d.]){_DATE}(?!\d)"),
    "file hash": re.compile(r"(?<![0-9A-Fa-f])[0-9A-Fa-f]{64}(?![0-9A-Fa-f])"),
}


def find(line: str, strict: bool) -> list[tuple[str, str]]:
    """(kind, value) for each suspect in a line; one kind per stretch of text."""
    if SKIP_MARK in line:
        return []
    found: list[tuple[str, str]] = []
    taken: list[tuple[int, int]] = []
    for kind, pattern in (EVERYWHERE | (STRICT if strict else {})).items():
        for match in pattern.finditer(line):
            start, end = match.span()
            if any(start < b and a < end for a, b in taken):
                continue
            taken.append((start, end))
            if match.groupdict().get("year") == MADE_UP_YEAR:
                continue
            if kind == "file hash" and len(set(match[0].lower())) <= 4:
                continue
            found.append((kind, match[0]))
    return found


def check_diff(diff: str) -> list[str]:
    """Suspects a ``git diff --unified=0 --no-renames`` adds.

    A value that the same diff also removes is not new (an edited or moved line).
    """
    removed: Counter[str] = Counter()
    added: list[tuple[str, str, str]] = []  # place, kind, value
    path, number, in_hunk = "", 0, False
    for line in diff.split("\n"):
        if line.startswith("diff --git "):
            path, in_hunk = line.rsplit(" b/", 1)[-1], False
            continue
        if path in LOCK_FILES:
            continue
        strict = path.startswith(STRICT_PATHS)
        if line.startswith("@@"):
            number, in_hunk = int(re.search(r"\+(\d+)", line)[1]), True
        elif not in_hunk:
            if line.startswith("deleted file mode"):  # half of a move
                removed.update(value for _, value in find(path, strict))
            elif line.startswith("new file mode"):
                added += [("a new file name", *hit) for hit in find(path, strict)]
        elif line.startswith("-"):
            removed.update(value for _, value in find(line[1:], strict))
        elif line.startswith("+"):
            added += [(f"{path}:{number}", *hit) for hit in find(line[1:], strict)]
            number += 1

    problems = []
    for place, kind, value in added:
        if removed[value]:
            removed[value] -= 1
        else:
            problems.append(f"{place}: {kind}")
    return problems


def check_text(where: str, text: str) -> list[str]:
    return [
        f"{where}, line {number}: {kind}"
        for number, line in enumerate(text.splitlines(), 1)
        for kind, _ in find(line, strict=True)
    ]


def git(*args: str) -> str:
    return subprocess.run(
        ["git", "-c", "core.quotePath=false", *args],
        check=True,
        capture_output=True,
        encoding="utf-8",
        errors="replace",
    ).stdout


def main(argv: list[str]) -> int:
    base = argv[0] if argv else "origin/main"
    head = argv[1] if len(argv) > 1 else "HEAD"
    # Spelled out so that a developer's git settings cannot change what is parsed.
    diff = ("--unified=0", "--no-renames", "--no-color", "--no-ext-diff")
    diff += ("--src-prefix=a/", "--dst-prefix=b/")

    problems = check_diff(git("diff", *diff, f"{base}...{head}"))
    for commit in git("rev-list", f"{base}..{head}").split():
        short = commit[:9]
        message = git("show", "--no-patch", "--format=%B", commit)
        problems += check_text(f"commit {short} message", message)
        # No patch for a merge: the net diff above covers what it keeps.
        patch = git("show", "--format=", "--diff-merges=off", *diff, commit)
        problems += [f"commit {short}: {p}" for p in check_diff(patch)]
    problems += check_text("pull request title", os.environ.get("PR_TITLE", ""))
    problems += check_text("pull request description", os.environ.get("PR_BODY", ""))

    if not problems:
        print("No obvious recording data in what this change adds.")
        return 0
    print("This looks like data from a real recording, and the repository is public:")
    for problem in problems:
        print(f"  {problem}")
    print(
        "Keep it in the private artifacts folder and call the game 'game A'. Tests use "
        f"made-up data (year {MADE_UP_YEAR}).\nIf an earlier commit has it, a new commit "
        "does not remove it: start a clean branch.\nIf it is not from a recording, put "
        f"'{SKIP_MARK}' on the line."
    )
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
