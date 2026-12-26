"""The figures every comparison of ball paths shows, from the tables ``game_table rows`` wrote. Marks in play only.

- ball in the picture: the camera's picture holds the marked place;
- within ``--widths`` ball widths: the path is that near the mark, at the mark's own frame. The width is what a ball on the
  ground is wide there (``build_field_geometry``, the same size the hare's shrunk crops go by), and never less than
  ``LEAST_PX``. A path without a position there counts as not near. A mark where no width can be worked out stays out of
  this column, and how many there are is shown;
- over 5 s without a position, from ``without_a_position.csv``, and over 5 s off the ball by the cause list, if the
  folder has one (``stretches_off_the_ball.csv``);
- hours for 90 minutes on the laptop, as given with ``--hours``: worked out elsewhere, never measured here.

Every share stands with its number of marks and of passages (marks at most ``GAP_S`` apart).

Usage: python -m training.experiments.hare.scoreboard --rows lakefront=DIR fairport=DIR --ways release release-beside
       [--hours release=79 ...] [--out board.json]
"""

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

from video_grouper.inference.world_geometry import build_field_geometry

GAP_S = 5.0
LONG_S = 5.0
LEAST_PX = 6.0
NEAR_Y = 1000.0  # in a picture 2160 px high


def table(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def widths_at(points, polygon, picture) -> np.ndarray:
    """How wide the ball should be at each point, px; NaN where the field's outline does not say."""
    field = build_field_geometry(np.asarray(polygon, float), image_size=tuple(picture))
    if not field.valid:
        raise SystemExit("refused: no ball size for this field outline")
    with np.errstate(all="ignore"):
        wide = field.expected_ball_diameter_px(np.asarray(points, float))
    return np.where(np.isfinite(wide), np.maximum(wide, LEAST_PX), np.nan)


def passages(times) -> int:
    times = sorted(times)
    return sum(b - a > GAP_S for a, b in zip([-math.inf, *times], times, strict=False))


def long_ones(rows: list[dict], way: str) -> int:
    return sum(r["path"] == way and float(r["seconds"]) > LONG_S for r in rows)


def read_game(folder: Path, ways: list[str], widths: float) -> dict[str, dict]:
    """``{way: counts}`` of one game."""
    outline = json.loads((folder / "outline.json").read_bytes())
    marks = [r for r in table(folder / "marks.csv") if r["in_play"] == "1"]
    if not marks:
        raise SystemExit(f"refused: no mark in play in {folder}")
    if missing := [w for w in ways if f"{w}_x" not in marks[0]]:
        raise SystemExit(f"refused: {folder} has no path named {', '.join(missing)}")
    at = [(float(r["ball_x"]), float(r["ball_y"])) for r in marks]
    wide = widths_at(at, outline["polygon"], outline["picture"])
    empty = table(folder / "without_a_position.csv")
    causes = folder / "stretches_off_the_ball.csv"
    lost = table(causes) if causes.is_file() else None

    def close(i: int, way: str) -> bool:
        x, y = marks[i][f"{way}_x"], marks[i][f"{way}_y"]
        far = math.inf if x == "" else math.dist(at[i], (float(x), float(y)))
        return bool(far <= widths * wide[i])

    out = {}
    for w in ways:
        c: dict = {
            "passages": passages(float(r["at_s"]) for r in marks),
            "marks_without_a_width": int(np.isnan(wide).sum()),
            "over_5s_without_a_position": long_ones(empty, w),
            "over_5s_off_the_ball": None if lost is None else long_ones(lost, w),
        }
        for side in ("all", "near", "far"):
            use = [
                i
                for i, p in enumerate(at)
                if side == "all" or (p[1] >= NEAR_Y) == (side == "near")
            ]
            sized = [i for i in use if not np.isnan(wide[i])]
            c[side] = {
                "marks": len(use),
                "in_picture": sum(marks[i][f"{w}_in_picture"] == "1" for i in use),
                "marks_with_a_width": len(sized),
                "within": sum(close(i, w) for i in sized),
            }
        out[w] = c
    return out


def add(games: list[dict]) -> dict:
    """The same counts over several games; what one game does not know, the sum does not know."""
    out: dict = {}
    for key, first in games[0].items():
        got = [g[key] for g in games]
        if isinstance(first, dict):
            out[key] = add(got)
        else:
            out[key] = None if any(v is None for v in got) else sum(got)
    return out


def pair(text: str) -> tuple[str, str]:
    name, _, value = text.partition("=")
    if not name or not value:
        raise argparse.ArgumentTypeError(f"wants NAME=VALUE, got {text}")
    return name, value


def line(way: str, name: str, c: dict, widths: float, hours: str) -> str:
    sides = "; ".join(
        f"{s}: picture {c[s]['in_picture']}/{c[s]['marks']}, "
        f"within {widths:g} widths {c[s]['within']}/{c[s]['marks_with_a_width']}"
        for s in ("all", "near", "far")
    )
    off = c["over_5s_off_the_ball"]
    return (
        f"{way} | {name} | {c['passages']} passages | {sides} | over 5 s without a position "
        f"{c['over_5s_without_a_position']}, off the ball {'-' if off is None else off} | hours {hours}"
    )


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rows", type=pair, nargs="+", required=True)
    ap.add_argument("--ways", nargs="+", required=True)
    ap.add_argument("--widths", type=float, default=3.0)
    ap.add_argument("--hours", type=pair, nargs="*", default=[])
    ap.add_argument("--out", type=Path)
    a = ap.parse_args(argv)
    hours = dict(a.hours)
    if unknown := hours.keys() - set(a.ways):
        raise SystemExit(f"refused: hours for unknown ways: {', '.join(unknown)}")
    games = {n: read_game(Path(d), a.ways, a.widths) for n, d in a.rows}
    board = {}
    for w in a.ways:
        each = {n: g[w] for n, g in games.items()}
        board[w] = {"all games": add(list(each.values()))} | each
        for name, c in board[w].items():
            print(line(w, name, c, a.widths, hours.get(w, "-")))
    if a.out:
        doc = {"widths": a.widths, "hours": hours, "ways": board}
        a.out.write_text(json.dumps(doc, indent=1, allow_nan=False))


if __name__ == "__main__":
    main()
