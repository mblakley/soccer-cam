"""How far is the filled-in ball path from the ball, and how much of the play does it cover?

The film needs to know roughly where the ball is, all the time, not a find in every frame (DECISIONS
2026-12-24). So this measures the path between sightings: short tracks are joined, gaps up to a limit are
filled in on a straight line, and the result is compared with the marks people made.

``found`` takes every position the tracker published. ``joined`` first throws out the ones that do not
fit: positions close in time are grouped into pieces, and the chain of pieces with the most sightings is
kept in which the ball could have got from each piece to the next (``MAX_M_S``). Both limits are physics,
not fitted to any game. The film is made afterwards, so a gap is filled from both of its ends.

For each gap limit: the share of the play the path covers; of the marks, how many it covers, how many are
within ``ROUGH_DEG`` of the ball and how many at least ``GROSS_DEG`` away; and the middle error.

Where marks are at most ``TRUTH_GAP_S`` apart, the ball in between is taken on a straight line, so every
frame there can be judged: ``time`` is the share of it on the right ball, on a wrong object and without a
path, and ``losses`` is how long each loss took until the path was on the ball again. A loss shorter than
``MIN_LOSS_S`` does not count. A loss that had not ended when the marks did is ``unfinished``, and its
length is a lower limit; so is one that was already running when they began. ``longer_than`` counts both kinds.

``--sightings`` also saves every raw position with whether the joined path used it. Keep that file with
the path: other work needs the exact moments, not the smooth line.

Works on the folder a film run leaves behind and a report with its marks (``follow_score``,
``film_score``). No video is decoded and no model runs. Reads marks to score only. Usage:
python -m training.experiments.hare.path_score --work RUN_DIR --marks REPORT.json --out FILE
       [--play FIRST:LAST,FIRST:LAST] [--sightings FILE] --require-clean
"""

import argparse
import json
from functools import cache
from pathlib import Path

import numpy as np

from training.experiments.hare import run_version
from video_grouper.inference.experiment_framer import angle_distance, track_angles
from video_grouper.inference.world_geometry import build_field_geometry

SCHEMA = "hare_path_score/1"
LIMITS_S = (0.5, 1.0, 2.0, 5.0)  # the longest gap that is filled in
MAX_M_S, SLACK_M = 40.0, 1.5  # a very hard shot; the size of a position error
BALL_M = 0.22
PIECE_S = 0.25  # sightings this close in time that fit are one piece
LOOK_BACK = 300  # pieces; the field is crossed in under 3 s, so far fewer matter
ROUGH_DEG, GROSS_DEG = 5.0, 10.0
TRUTH_GAP_S, MIN_LOSS_S = 1.25, 0.5
LOSSES_S = (2, 5, 10)  # a whole game may hold at most 4 over 5 s (DECISIONS 2026-12-24)


def ball_diameter(polygon, size):
    """A function from a place to the ball's width there, in pixels, from the field outline."""
    geometry = build_field_geometry(np.asarray(polygon, np.float32), image_size=size)

    @cache  # a whole game asks for the same places millions of times
    def size_at(x, y):
        return float(
            np.clip(geometry.expected_ball_diameter_px(np.array([[x, y]]))[0], 3, 80)
        )

    return lambda p: size_at(float(p[0]), float(p[1]))


def reachable(a, b, seconds, diameter) -> bool:
    """Could the ball be at ``a`` and ``seconds`` later at ``b``? Metres from its size there."""
    size = (diameter(a) + diameter(b)) / 2
    metres = float(np.hypot(b[0] - a[0], b[1] - a[1])) / size * BALL_M
    return metres <= SLACK_M + MAX_M_S * seconds


def pieces(frames, xy, fps, diameter) -> list[list[int]]:
    """Indexes of sightings, grouped while they are close in time and fit each other."""
    out = []
    for i, t in enumerate(frames):
        if out:
            j = out[-1][-1]
            dt = (t - frames[j]) / fps
            if dt <= PIECE_S and reachable(xy[j], xy[i], dt, diameter):
                out[-1].append(i)
                continue
        out.append([i])
    return out


def joined(frames, xy, fps, diameter) -> list[int]:
    """The sightings of the longest chain of pieces the ball could have followed."""
    parts = pieces(frames, xy, fps, diameter)
    best, came = [], []
    for k, part in enumerate(parts):
        run_version.progress(f"piece {k} of {len(parts)}")
        score, before = 0, -1
        for m in range(max(0, k - LOOK_BACK), k):
            a, b = parts[m][-1], part[0]
            if best[m] > score and reachable(
                xy[a], xy[b], (frames[b] - frames[a]) / fps, diameter
            ):
                score, before = best[m], m
        best.append(score + len(part))
        came.append(before)
    keep, k = [], int(np.argmax(best)) if best else -1
    while k >= 0:
        keep = parts[k] + keep
        k = came[k]
    return keep


def fill(frames, xy, n, limit) -> np.ndarray:
    """``(n, 2)`` path: the sightings and straight lines across gaps of at most ``limit`` frames."""
    path = np.full((n, 2), np.nan)
    for i, t in enumerate(frames):
        path[t] = xy[i]
        if i and t - frames[i - 1] <= limit:
            s = frames[i - 1]
            w = np.linspace(0, 1, t - s + 1)[:, None]
            path[s : t + 1] = (1 - w) * xy[i - 1] + w * xy[i]
    return path


def gaps(frames, play, fps) -> dict:
    """How long the waits between sightings are, counted inside the play."""
    waits = []
    for a, b in play:
        inside = [a, *(t for t in frames if a <= t < b), b]
        waits += [(q - p) / fps for p, q in zip(inside, inside[1:], strict=False)]
    waits = np.asarray([w for w in waits if w > 1.5 / fps])
    total = sum(b - a for a, b in play) / fps
    if not len(waits):
        return {"count": 0}
    return {
        "count": len(waits),
        "median_s": float(np.median(waits)),
        "longest_s": float(waits.max()),
        "share_of_play_in_gaps_longer_than": {
            str(s): float(waits[waits > s].sum() / total) for s in LIMITS_S
        },
    }


def compare(path, marks, size) -> dict:
    """The path against marks ``{frame: xy}``."""
    errors = []
    for t, xy in marks.items():
        if np.isfinite(path[t]).all():
            at, ball = track_angles([path[t], xy], *size)
            errors.append(float(angle_distance([at], [ball], True)[0, 0]))
    errors = np.asarray(errors)
    return {
        "marks": len(marks),
        "covered": len(errors),
        "rough": int((errors <= ROUGH_DEG).sum()),
        "gross": int((errors >= GROSS_DEG).sum()),
        "median_deg": float(np.median(errors)) if len(errors) else None,
    }


def known_places(marks, n, fps) -> np.ndarray:
    """``(n, 2)``: where the ball is, at the marks and on a line between close ones."""
    known = np.full((n, 2), np.nan)
    order = sorted(marks)
    for t in order:
        known[t] = marks[t]
    for a, b in zip(order, order[1:], strict=False):
        if b - a <= TRUTH_GAP_S * fps:
            w = np.linspace(0, 1, b - a + 1)[:, None]
            known[a : b + 1] = (1 - w) * known[a] + w * known[b]
    return known


def degrees_off(path, marks, size, fps) -> dict[int, float | None]:
    """How far the path is from the ball at every frame where the marks tell its place, None without a position."""
    known = known_places(marks, len(path), fps)
    off: dict[int, float | None] = {}
    for t in np.flatnonzero(np.isfinite(known[:, 0])):
        if np.isnan(path[t, 0]):
            off[int(t)] = None
            continue
        at, ball = track_angles([path[t], known[t]], *size)
        off[int(t)] = float(angle_distance([at], [ball], True)[0, 0])
    return off


def judge(path, marks, size, fps) -> dict[int, str]:
    """``right``, ``near``, ``wrong`` or ``none`` for every frame where the marks tell the ball's place."""
    return {
        t: "none"
        if off is None
        else "right"
        if off <= ROUGH_DEG
        else "wrong"
        if off >= GROSS_DEG
        else "near"
        for t, off in degrees_off(path, marks, size, fps).items()
    }


def recovery(state: dict[int, str], fps) -> dict:
    """Time on the right ball and on a wrong one, and how long each loss lasted."""
    ended, unfinished = [], []
    lost, last = 0, None
    for t in sorted(state):
        if last is not None and t != last + 1:
            unfinished.append(lost)
            lost = 0
        if state[t] == "right":
            ended.append(lost)
            lost = 0
        else:
            lost += 1
        last = t
    unfinished.append(lost)
    ended = [v / fps for v in ended if v >= MIN_LOSS_S * fps]
    unfinished = [v / fps for v in unfinished if v >= MIN_LOSS_S * fps]
    kinds = list(state.values())
    time = {
        k: kinds.count(k) / len(kinds) if kinds else None
        for k in ("right", "near", "wrong", "none")
    }
    time["wrong_or_none"] = time["wrong"] + time["none"] if kinds else None
    return {
        "judged_s": len(state) / fps,
        "time": time,
        "losses": {
            "ended": len(ended),
            "unfinished": len(unfinished),
            "median_ended_s": float(np.median(ended)) if ended else None,
            "longest_s": sorted(ended + unfinished, reverse=True)[:5],
            "longer_than": {
                str(s): sum(v > s for v in ended + unfinished) for s in LOSSES_S
            },
        },
    }


def near_right(frames, xy, marks, size, limit) -> int:
    """Marks with a sighting at most ``limit`` frames away that is roughly where the ball is."""
    hits = 0
    for t, ball in marks.items():
        close = [xy[i] for i, s in enumerate(frames) if abs(s - t) <= limit]
        if close:
            at = track_angles([ball, *close], *size)
            hits += bool((angle_distance(at[:1], at[1:], True) <= ROUGH_DEG).any())
    return hits


def measure(final, marks, n, fps, size, diameter, play) -> tuple[dict, list[dict]]:
    """Scores of both paths, and every raw sighting with whether the joined path used it."""
    seen = {int(t): p for t, p in final.items() if p and p[2] != "interp"}
    frames = sorted(seen)
    xy = np.asarray([seen[t][:2] for t in frames], np.float64).reshape(-1, 2)
    kept = joined(frames, xy, fps, diameter)
    inside = np.zeros(n, bool)
    for a, b in play:
        inside[a:b] = True
    report = {}
    for name, use in (("found", list(range(len(frames)))), ("joined", kept)):
        f, p = [frames[i] for i in use], xy[use]
        report[name] = {"sightings": len(f), "gaps": gaps(f, play, fps), "limits": {}}
        for seconds in LIMITS_S:
            limit = round(seconds * fps)
            path = fill(f, p, n, limit)
            report[name]["limits"][str(seconds)] = {
                "play_covered": float(np.isfinite(path[inside, 0]).mean()),
                "right_sighting_near": near_right(f, p, marks, size, limit),
                **compare(path, marks, size),
                **recovery(judge(path, marks, size, fps), fps),
            }
    used = {frames[i] for i in kept}
    raw = [
        {"frame": t, "xy": seen[t][:2], "source": seen[t][2], "used": t in used}
        for t in frames
    ]
    return report, raw


def read_marks(path, source: str) -> dict:
    """The marks in ``path``, whose video must be ``source``: the file names it in one of two places."""
    report = json.loads(Path(path).read_bytes())
    named = [report[k] for k in ("summary", "provenance") if k in report]
    if not any(source in json.dumps(s) for s in named):
        raise SystemExit(f"refused: {path} is of another video")
    return report


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--marks", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--play", help="first:last frames of each half; default all")
    ap.add_argument("--sightings", type=Path)
    ap.add_argument("--require-clean", action="store_true")
    a = ap.parse_args(argv)
    for path in (a.out, a.sightings):
        if path and path.exists():
            raise SystemExit(f"refused: {path} exists")
    version = run_version.capture(a)
    receipt = json.loads((a.work / "cpu-receipt.json").read_bytes())
    track = json.loads((a.work / "hare-track-evidence.json").read_bytes())
    field = json.loads((a.work / "field_polygon.json").read_bytes())
    report = read_marks(a.marks, receipt["source_sha256"])
    n, size = (
        receipt["frame_count"],
        (receipt["source_width"], receipt["source_height"]),
    )
    fps = n / receipt["source_seconds"]
    play = [(0, n)]
    if a.play:
        play = [tuple(map(int, p.split(":"))) for p in a.play.split(",")]
    if any(not 0 <= s < e <= n for s, e in play):
        raise SystemExit("refused: --play leaves the video")
    marks = {
        r["frame"]: r["source_xy"]
        for r in report["samples"]
        if r["state"] == "ball" and any(s <= r["frame"] < e for s, e in play)
    }
    diameter = ball_diameter(field["polygon"], size)
    result, raw = measure(track["final"], marks, n, fps, size, diameter, play)
    if a.require_clean:
        run_version.check_unchanged(version)
    rule = {"max_m_s": MAX_M_S, "slack_m": SLACK_M, "rough_deg": ROUGH_DEG}
    doc = {"schema": SCHEMA, "version": version, "rule": rule, "fps": fps, **result}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(doc, indent=1, allow_nan=False))
    if a.sightings:
        a.sightings.write_text(json.dumps(raw, allow_nan=False))
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
