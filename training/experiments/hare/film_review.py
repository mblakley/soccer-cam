"""Group verified film or replay samples into incidents for human review.

The input contains visible game-ball centers, not automatic pseudo-labels. A
review point never authorizes training on a game. The longest observed miss
span is distinct from the first subsequent sampled recovery. Neither gives
the exact moment the camera lost or regained the ball between observations.
"""

import argparse
import json
import math
from collections import Counter
from pathlib import Path

GROSS_DEG = 10.0


def _claim(value, error):
    if isinstance(value, dict):
        error, value = value.get("error_deg"), value["claim"]
    if value is None:
        return {"kind": "absent"}
    if error is None or not math.isfinite(error) or error < 0:
        raise ValueError("Need the bearing error for a published position")
    if value[2] == "interp":
        kind = "interpolation"
    elif error >= GROSS_DEG:
        kind = "gross"
    else:
        kind = "measured"
    return {"kind": kind, "error_deg": error, "xy": value[:2]}


def _sample(r):
    # Two input formats. Replay samples have diameter tolerances and claims
    # nested in dictionaries. Film samples have flat claims and error fields.
    if r.get("state", "ball") != "ball":
        return None
    replay = "framed" in r
    center = r["xy" if replay else "source_xy"]
    inside = r["framed" if replay else "in_frame"]
    if (
        type(inside) is not bool
        or len(center) != 2
        or not all(map(math.isfinite, center))
    ):
        raise ValueError("Need the marked source point and its framing result")
    return {
        "frame": r["frame"],
        "global_frame": r.get("global_frame", r["frame"]),
        "time_s": r["seconds" if replay else "time_s"],
        "half": r.get("half"),
        "in_frame": inside,
        "ball_xy": center,
        "margin_px": r["margin_source_px" if replay else "edge_source_px"],
        **{k: _claim(r[k], r.get(k + "_error_deg")) for k in ("forward", "final")},
    }


def _route(row):
    """Suggest the first check. A wrong track alone cannot diagnose the model."""
    final = row["final"]
    if final["kind"] in ("absent", "interpolation"):
        return "search_or_hold"
    if final["kind"] == "gross":
        return "wrong_position"
    return "camera_or_offset"


def incidents(samples, *, step=10, gap_s=0.65):
    """Join only consecutive visible observations at the expected cadence."""
    if step < 1 or not math.isfinite(gap_s) or gap_s <= 0:
        raise ValueError("Invalid review cadence")
    groups = []
    pending = None
    previous = None
    last_frame = last_sec = -1
    counts = Counter()
    for raw in samples:
        row = _sample(raw)
        i = raw["frame"]
        sec = raw.get("time_s", raw.get("seconds"))
        if i <= last_frame or not math.isfinite(sec) or sec <= last_sec:
            raise ValueError("Expected increasing frame and presentation time")
        last_frame, last_sec = i, sec
        if row is None:
            pending = previous = None
            continue
        if (
            previous is None
            or i - previous["frame"] != step
            or row["global_frame"] - previous["global_frame"] != step
            or sec - previous["time_s"] > gap_s
            or previous["half"] != row["half"]
        ):
            pending = None
        previous = row
        counts["visible"] += 1
        missed = not row["in_frame"]
        wrong = row["final"]["kind"] == "gross"
        counts["missed"] += int(missed)
        counts["gross"] += int(wrong)
        counts["gross_and_missed"] += int(wrong and missed)
        # A gross position can remain after the play has returned to view.
        if pending and pending["miss"] and not missed:
            pending["next_in_frame_s"] = sec
            pending["first_miss_to_return_s"] = round(sec - pending["first_s"], 4)
        if not (missed or wrong):
            pending = None
            continue
        if pending is None or pending["miss"] != missed:
            pending = {
                "miss": missed,
                "first_s": sec,
                "first_frame": i,
                "count": 0,
                "next_in_frame_s": None,
                "first_miss_to_return_s": None,
                "checks": {},
                "review": row,
            }
            groups.append(pending)
        pending["last_s"] = sec
        pending["last_frame"] = i
        pending["span_s"] = round(sec - pending["first_s"], 4)
        pending["count"] += 1
        checks = pending["checks"]
        reason = _route(row)
        checks[reason] = checks.get(reason, 0) + 1
        chosen = pending["review"]
        if (missed and row["margin_px"] < chosen["margin_px"]) or (
            not missed and row["final"]["error_deg"] > chosen["final"]["error_deg"]
        ):
            pending["review"] = row
    return {
        "visible": counts["visible"],
        "framed": counts["visible"] - counts["missed"],
        "gross": counts["gross"],
        "gross_and_missed": counts["gross_and_missed"],
        "miss_groups": sum(g["miss"] for g in groups),
        "unresolved_returns": sum(
            g["miss"] and g["next_in_frame_s"] is None for g in groups
        ),
        "groups": groups,
    }


def review(data, **options):
    if "results" in data:
        sections = {k: v["samples"] for k, v in data["results"].items()}
        source = data["source_sha256"]
        output = None
    else:
        sections = {"film": data["samples"]}
        source = data["summary"]["source_sha256"]
        output = data["summary"]["output_sha256"]
    return {
        "source_sha256": source,
        "output_sha256": output,
        "scope": "Review only. Timings are sampled. A gross position may be harmless.",
        "arms": {k: incidents(v, **options) for k, v in sections.items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scores", type=Path)
    parser.add_argument("report", type=Path)
    parser.add_argument("--step", type=int, default=10)
    parser.add_argument("--gap-s", type=float, default=0.65)
    args = parser.parse_args()
    result = review(
        json.loads(args.scores.read_bytes()), step=args.step, gap_s=args.gap_s
    )
    text = json.dumps(result, indent=2, allow_nan=False)
    with args.report.open("x", encoding="utf8") as f:
        f.write(text + "\n")


if __name__ == "__main__":
    main()
