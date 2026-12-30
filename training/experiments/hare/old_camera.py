"""Describe the product's runs on footage from the older camera. No marks exist, so these are not verdicts.

Rule, fixed before any of these counts was read:

- A look is one of a run's own looks at the video inside playing time (kickoff up to halftime, second half up to
  the end). The whole-field way looks every 4th frame, the Hare way every 8th.
- A look is backed when the path has a position and a find of that look lies within 30 * src_w / 7680 source px
  of it (the product's own 30 px for "the path is on a find", at this footage's width). The chosen find is the
  nearest of those.
- 1: share of looks that are backed.
- 2: runs of looks in a row, within a half, that are not backed; a run lasts its looks times the stride over the
  frame rate. Count and longest of those 5 s or more, and of those over 8 s.
- 3: median and lower quartile of the detector's score over the chosen finds.
- 4: of the looks both paths share where both have a position, the share where the Hare way's is within 3 ball
  widths of the whole-field way's. The ball width is the median size of the whole-field run's chosen finds.
- 5: hours (finding plus choosing, from the run's receipt) and tiles a look.

    python old_camera.py --times K,H,S,E --hare <run dir> --whole <run dir> --out <json>
"""

import argparse
import json
from pathlib import Path

import numpy as np


def load(run: Path) -> dict:
    track = json.loads((run / "clip-framer-track.json").read_bytes())
    if (run / "candidates.json").is_file():
        art = json.loads((run / "candidates.json").read_bytes())
    else:  # a saved research run: the same finds in finds.json, the video's facts in its camera path
        view = json.loads((run / "clip-framer-camera-path.json").read_bytes())
        art = json.loads((run / "finds.json").read_bytes())
        art.update(src_w=view["src_w"], fps=view["fps"])
        art["stride"] = track["frames"][1] - track["frames"][0]
    receipt_path = run / "receipt.json"
    receipt = json.loads(receipt_path.read_bytes()) if receipt_path.is_file() else {}
    return {"track": track, "art": art, "receipt": receipt}


def measure(run: dict, halves: list) -> tuple[dict, dict, list]:
    art, track, receipt = run["art"], run["track"], run["receipt"]
    near = 30.0 * art["src_w"] / 7680.0
    step = art["stride"] / art["fps"]
    path, gaps, scores, sizes, looks, backed = {}, [], [], [], 0, 0
    for low, high in halves:
        gap = 0
        for frame, xy in zip(track["frames"], track["ball_xy"], strict=True):
            if not low <= frame < high:
                continue
            looks += 1
            find = None
            if xy is not None:
                path[frame] = xy
                rows = art["frames"].get(str(frame), [])
                if rows:
                    far = [float(np.hypot(r[0] - xy[0], r[1] - xy[1])) for r in rows]
                    if min(far) <= near:
                        find = rows[int(np.argmin(far))]
            if find is None:
                gap += 1
                continue
            backed += 1
            scores.append(find[2])
            if len(find) > 3:
                sizes.append(find[3])
            gaps.append(gap)
            gap = 0
        gaps.append(gap)
    seconds = [g * step for g in gaps if g]
    five, eight = [s for s in seconds if s >= 5], [s for s in seconds if s > 8]
    took = receipt.get("detect_s", 0) + receipt.get("choose_s", 0)
    out = {
        "build": str(receipt.get("product", "not recorded"))[:8],
        "stride": art["stride"],
        "looks": looks,
        "backed_share": round(backed / looks, 3),
        "gaps_5s_or_more": len(five),
        "longest_5s_s": round(max(five), 1) if five else 0,
        "gaps_over_8s": len(eight),
        "longest_over_8s_s": round(max(eight), 1) if eight else 0,
        "longest_gap_s": round(max(seconds), 1) if seconds else 0,
        "confidence_median": round(float(np.median(scores)), 3),
        "confidence_lower_quartile": round(float(np.percentile(scores, 25)), 3),
        "ball_width_px": round(float(np.median(sizes)), 1) if sizes else None,
        "hours": round(took / 3600, 2) if took else None,
        "tiles_a_look": receipt.get("tiles_a_look"),
    }
    return out, path, sizes


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--times", required=True, help="kickoff,halftime,second_half,end")
    ap.add_argument("--hare", type=Path)
    ap.add_argument("--whole", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    k, h, s, e = (int(x) for x in a.times.split(","))
    halves = [(k, h), (s, e)]
    doc: dict = {"times_frames": [k, h, s, e]}
    paths = {}
    for name, where in (("whole", a.whole), ("hare", a.hare)):
        if where:
            doc[name], paths[name], _ = measure(load(where), halves)
    if len(paths) == 2 and doc["whole"]["ball_width_px"]:
        both = sorted(set(paths["whole"]) & set(paths["hare"]))
        reach = 3 * doc["whole"]["ball_width_px"]
        close = [
            np.hypot(*np.subtract(paths["hare"][f], paths["whole"][f])) <= reach
            for f in both
        ]
        doc["agreement"] = {
            "looks_both": len(both),
            "share_within_3_balls": round(float(np.mean(close)), 3),
        }
    a.out.write_text(json.dumps(doc, indent=1), encoding="utf-8")
    print(json.dumps(doc))


if __name__ == "__main__":
    main()
