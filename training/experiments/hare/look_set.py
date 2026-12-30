"""A far-labeler set of looks drawn blind from a game's playing time: test marks only, never training labels.

Rule, fixed before any draw: N frames drawn uniformly without replacement, numpy default_rng(SEED), from the
frames of playing time (kickoff up to halftime, second half up to the end), shown whole, in time order, no hint.
Where N is a file of frame numbers, one a line, made elsewhere, those looks are shown in the file's order instead.

    python look_set.py <game dir> <set name> <N> <SEED> <K,H,S,E frames> <far_label dir> [<video, one-file games>]
"""

import json
import sys
from pathlib import Path

import cv2
import numpy as np

from training.data_prep.game_sidecars import locate_frame, review_set_rows
from training.data_prep.segment_decode import iter_frames_from_segments


def main() -> None:
    game_dir, name, n, seed, times, far = sys.argv[1:7]
    game_dir, seed = Path(game_dir), int(seed)
    listed = None if n.isdigit() else [int(x) for x in Path(n).read_text().split()]
    n = int(n) if listed is None else len(listed)
    game = json.loads((game_dir / "game.json").read_bytes())
    if int(game.get("video_rotation") or 0):
        raise SystemExit("a rotated game")
    segs = game["segments"]
    files = segs
    if len(sys.argv) > 7:  # the one video may sit in a folder under the game's
        if len(segs) != 1:
            raise SystemExit("a video path is for a one-file game")
        video = Path(sys.argv[7]).relative_to(game_dir).with_suffix("")
        files = [dict(segs[0], seg=str(video))]
    k, h, s, e = (int(x) for x in times.split(","))
    play = np.concatenate([np.arange(k, h), np.arange(s, e)])
    order = listed or sorted(
        int(x) for x in np.random.default_rng(seed).choice(play, n, replace=False)
    )
    wanted = sorted(set(order))
    if len(wanted) != n:
        raise SystemExit("a look is listed twice")
    out = Path(far) / name
    (out / "strips").mkdir(parents=True, exist_ok=False)
    w, height = int(segs[0]["w"]), int(segs[0]["h"])
    seen = set()
    for g, image in iter_frames_from_segments(
        game_dir, files, wanted, 0, hwaccel=False
    ):
        if image.shape[:2] != (height, w):
            raise SystemExit(f"frame {g} is {image.shape}")
        ok, data = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 90])
        if not ok:
            raise SystemExit(f"encode {g}")
        (out / "strips" / f"f{g:06d}.jpg").write_bytes(data.tobytes())
        seen.add(g)
    if seen != set(wanted):
        raise SystemExit(f"missing frames {sorted(set(wanted) - seen)[:10]}")
    frames = []
    for g in order:
        seg, f = locate_frame(segs, g)
        frames.append(
            {
                "frame_idx": g,
                "file": f"f{g:06d}.jpg",
                "seg": seg,
                "f": f,
                "hint_x": None,
                "hint_y": None,
                "seeded": False,
                "band": "any",
                "reason": "test_look",
                "crop_x0": 0,
                "crop_y0": 0,
                "crop_w": w,
                "crop_h": height,
                "context": [],
            }
        )
    manifest = {
        "set": name,
        "game_id": game.get("game_id") or name.split("__test")[0],
        "clip": str(game_dir),
        "frame_basis": "game.json segments global_offset + f",
        "fps": None,
        "src_w": w,
        "src_h": height,
        "crop_w": w,
        "crop_h": height,
        "full_frame": True,
        "view_w": 2048,
        "review_all": True,
        "criteria": f"{n} looks through the game, in time order, no hint: click the ball in play and drag its "
        "size, N if not visible, O if out of play",
        "hint_source": "none",
        "polygon": game["field_polygon"],
        "polygon_source": game.get("field_polygon_source"),
        "priority": 1,
        "use": "test only, never training",
        "selection": {"rule": "look_set.py, uniform over playing time", "seed": seed}
        if listed is None
        else {"rule": "look_set.py, a list made elsewhere, in its order"},
        "n_frames": n,
        "frames": frames,
    }
    probe = [{"frame_idx": r["frame_idx"], "action": "not_visible"} for r in frames]
    rows = review_set_rows(probe, manifest, segs, set_name=name)
    for r, row in zip(frames, rows, strict=True):
        if (row["seg"], row["f"]) != (r["seg"], r["f"]):
            raise SystemExit(f"frame {r['frame_idx']} maps elsewhere")
    (out / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    print("DONE", name, n, "frames", "listed" if listed else len(play))


if __name__ == "__main__":
    main()
