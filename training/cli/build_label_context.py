"""Pre-extract context frames around every frame of a far-label set, for stepping in far-label.html.

Mark labels one frame per second; to see where the ball came from or went he steps +-N frames.
Context frames are decoded exactly like the set's own frames (training.data_prep.segment_decode:
raw segment clips, presentation order, game.json segment mapping, same JPEG encode) and written
as ``<out>/<set>/g<global>.jpg`` plus ``index.json``. Only scale-1 (full-frame) sets are supported. A listed frame's own picture is the set's strip
(offset 0); it is decoded here to prove the decode path matches that strip, and stored only when
it is also a neighbour of another listed frame.

    python -m training.cli.build_label_context <far_label dir> <set> <out dir> [--radius 10]

Serve ``<out>`` under training/static/far_ctx so the page reads /static/far_ctx/<set>/.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from training.data_prep.segment_decode import iter_frames_from_segments

QUALITY = 90  # the set builders' strip quality


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("far_label", type=Path)
    p.add_argument("set_name")
    p.add_argument("out", type=Path)
    p.add_argument("--radius", type=int, default=10)
    p.add_argument(
        "--quality",
        type=int,
        default=QUALITY,
        help="JPEG quality of the context frames",
    )
    args = p.parse_args()
    set_dir = args.far_label / args.set_name
    manifest = json.loads((set_dir / "manifest.json").read_bytes())
    game_dir = Path(manifest["clip"])
    game = json.loads((game_dir / "game.json").read_bytes())
    if int(game.get("video_rotation") or 0) != 0 or game.get("exclude"):
        raise SystemExit(
            "rotated or excluded game: refusing (context decode would need rotation)"
        )
    segments = game["segments"]
    total = max(int(s["global_offset"]) + int(s["frames"]) for s in segments)
    centres = [int(f["frame_idx"]) for f in manifest["frames"]]
    neighbours = {
        g
        for c in centres
        for g in range(c - args.radius, c + args.radius + 1)
        if g != c and 0 <= g < total
    }
    wanted = sorted(neighbours | set(centres))
    out = args.out / args.set_name
    out.mkdir(parents=True, exist_ok=True)
    have, checked = [], 0
    for g, image in iter_frames_from_segments(
        game_dir, segments, wanted, 0, hwaccel=False
    ):
        ok, data = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, QUALITY])
        if not ok:
            raise SystemExit(f"encode {g}")
        if g in centres:
            stored = (set_dir / "strips" / f"f{g:06d}.jpg").read_bytes()
            same = stored == data.tobytes()
            if not same:  # encoder build may differ: fall back to pixels of the decoded stored image
                ref = cv2.imdecode(np.frombuffer(stored, np.uint8), cv2.IMREAD_COLOR)
                if ref.shape != image.shape:
                    raise SystemExit(
                        f"set strips are {ref.shape}, source frames {image.shape}: only scale-1 sets are supported"
                    )
                diff = float(
                    np.abs(
                        ref.astype(np.int16)
                        - cv2.imdecode(data, cv2.IMREAD_COLOR).astype(np.int16)
                    ).mean()
                )
                if diff > 0.01:
                    raise SystemExit(
                        f"offset 0 of frame {g} differs from the stored strip (mean abs diff {diff})"
                    )
            checked += 1
            print(
                f"offset 0 check {g}: {'byte-identical' if same else 'pixel-identical'}",
                flush=True,
            )
        if g not in neighbours:
            continue
        ok, data = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, args.quality])
        if not ok:
            raise SystemExit(f"encode {g}")
        tmp = out / f"g{g:06d}.part"
        tmp.write_bytes(data.tobytes())
        tmp.replace(out / f"g{g:06d}.jpg")
        have.append(g)
    missing = sorted(neighbours - set(have))
    if checked != len(centres) or missing:
        raise SystemExit(
            f"checked {checked}/{len(centres)} centres; missing {missing[:10]}"
        )
    (out / "index.json").write_text(
        json.dumps(
            {"set": args.set_name, "radius": args.radius, "frames": sorted(have)}
        ),
        encoding="utf-8",
    )
    print(
        args.set_name,
        len(have),
        "context frames;",
        checked,
        "offset-0 checks passed",
        flush=True,
    )


if __name__ == "__main__":
    main()
