"""Check that an EXPERIMENTS.md entry accepts a CUDA Docker image, by digest.

Used by the promote-cuda-image workflow before it points ``latest-cuda`` at an
image. The entry must be a level-2 heading ``## <EXP id>: ...`` and, inside its
section (up to the next heading of level 1 or 2), outside any fenced code block,
hold this line exactly:

    GPU acceptance: PASS sha256:<64 hex digits>

with the digest of the image being promoted. Mentioning the provider or the
digest anywhere else is not enough: a record of a failed run names both.

    python scripts/check_gpu_acceptance.py EXP-ID sha256:<digest> [EXPERIMENTS.md]

Exit status 0 when accepted; otherwise 1, with the reason on stderr.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

EXP_ID = re.compile(r"EXP-[A-Za-z0-9.-]+")
DIGEST = re.compile(r"sha256:[0-9a-f]{64}")
DEFAULT_FILE = Path(__file__).resolve().parents[1] / "training/docs/EXPERIMENTS.md"


FENCE = re.compile(r"\s{0,3}(```|~~~)")
HEADING = re.compile(r"#{1,2}(\s|$)")


def prose(text: str) -> list[str]:
    """The document's lines outside fenced code blocks (``` or ~~~). Sample
    output quoted in an entry is not the entry's own words: a fenced line never
    accepts an image, and a fenced heading never ends an entry."""
    lines: list[str] = []
    fence: str | None = None
    for line in text.splitlines():
        m = FENCE.match(line)
        if fence is None and m:
            fence = m.group(1)
        elif fence is not None and m and m.group(1) == fence:
            fence = None
        elif fence is None:
            lines.append(line)
    return lines


def section(text: str, exp_id: str) -> list[str] | None:
    """The prose lines of ``exp_id``'s entry, heading included, or ``None``."""
    lines = prose(text)
    start = re.compile(r"##\s+" + re.escape(exp_id) + ":")
    for i, line in enumerate(lines):
        if start.match(line):
            end = next(
                (j for j in range(i + 1, len(lines)) if HEADING.match(lines[j])),
                len(lines),
            )
            return lines[i:end]
    return None


def check(text: str, exp_id: str, digest: str) -> str | None:
    """Why ``exp_id`` does not accept ``digest``, or ``None`` when it does."""
    if not EXP_ID.fullmatch(exp_id):
        return f"not an EXPERIMENTS.md id: {exp_id!r}"
    if not DIGEST.fullmatch(digest):
        return f"not a full sha256 image digest: {digest!r}"
    lines = section(text, exp_id)
    if lines is None:
        return f"{exp_id} is not in EXPERIMENTS.md"
    if f"GPU acceptance: PASS {digest}" not in (line.strip() for line in lines):
        return f"{exp_id} has no line 'GPU acceptance: PASS {digest}'"
    return None


def main(argv: list[str]) -> int:
    if len(argv) not in (2, 3):
        print(__doc__, file=sys.stderr)
        return 2
    exp_id, digest = argv[0], argv[1]
    path = Path(argv[2]) if len(argv) == 3 else DEFAULT_FILE
    reason = check(path.read_text(encoding="utf-8"), exp_id, digest)
    if reason:
        print(reason, file=sys.stderr)
        return 1
    print(f"{exp_id} accepts {digest}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
