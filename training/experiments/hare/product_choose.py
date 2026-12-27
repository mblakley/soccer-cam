"""The product's chooser again over a finished run, with the far-tile players, with the confirming of finds off and on (and ``--hold``).

The ball detector's finds come from the earlier run; the players and the small model's finds from
``product_players.py`` (or, for a run of the fixed build, from its own candidates file). ``solve_clip_framer`` of
``--product`` (a clean checkout) chooses. Writes, in ``--out/off`` and ``--out/on`` (with ``--hold`` also ``--out/hold``: confirming on and the camera held
where the ball left the field), the camera path, the track, the
path as ``hare-track-evidence.json`` and a receipt.

Usage: python product_choose.py --product CHECKOUT --finds finds.json|candidates.json --field game.json --out DIR
           [--players DIR] [--fps F --frames N --size W H] [--hold]
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("product", "finds", "field", "out"):
        ap.add_argument(f"--{name}", type=Path, required=True)
    ap.add_argument("--players", type=Path)
    ap.add_argument("--hold", action="store_true")
    ap.add_argument("--fps", type=float)
    ap.add_argument("--frames", type=int)
    ap.add_argument("--size", type=int, nargs=2, default=(7680, 2160))
    a = ap.parse_args(argv)
    git = ["git", "-C", str(a.product)]
    commit = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
    if subprocess.check_output([*git, "status", "--porcelain"], text=True).strip():
        raise SystemExit("refused: the product checkout is not clean")
    sys.path.insert(0, str(a.product))
    sys.dont_write_bytecode = True
    from video_grouper.pipeline.steps import clip_framer  # noqa: PLC0415

    if not Path(clip_framer.__file__).resolve().is_relative_to(a.product.resolve()):
        raise SystemExit(f"refused: the product came from {clip_framer.__file__}")
    earlier = json.loads(a.finds.read_bytes())
    art = {"src_w": earlier.get("src_w", a.size[0]), "src_h": earlier.get("src_h", a.size[1]),
           "fps": earlier.get("fps", a.fps), "n_frames": earlier.get("n_frames", a.frames), "frames": earlier["frames"],
           "people": earlier.get("people"), "hare_finds_frames": earlier.get("hare_finds_frames"),
           "hare": {"way": "b-hare2s-prev"}}  # fmt: skip
    if a.players:
        art["people"] = json.loads((a.players / "people.json").read_bytes())
        art["hare_finds_frames"] = json.loads((a.players / "hare_finds.json").read_bytes())  # fmt: skip
    if missing := [k for k, v in art.items() if v is None]:
        raise SystemExit(f"refused: no {', '.join(missing)}")
    if not art["frames"].keys() == art["people"].keys() == art["hare_finds_frames"].keys():  # fmt: skip
        raise SystemExit("refused: the finds, the players and the small model's finds are not of the same looks")  # fmt: skip
    field = json.loads(a.field.read_bytes())
    field = {"polygon": field.get("field_polygon", field.get("polygon"))}
    a.out.mkdir(parents=True, exist_ok=False)
    (a.out / "field.json").write_text(json.dumps(field))
    views = [("off", False, {}), ("on", True, {})]
    if a.hold:
        views.append(("hold", True, {"select_framer_hold_exits": True}))
        if (
            "select_framer_hold_exits"
            not in clip_framer.ClipFramerSettings.model_fields
        ):
            raise SystemExit("refused: this checkout cannot hold")
    for name, on, more in views:
        out = a.out / name
        out.mkdir()
        settings = clip_framer.ClipFramerSettings(select_clip_framer=True, select_framer_view="wider", select_framer_confirm_finds=on, **more)  # fmt: skip
        tick = time.time()
        clip_framer.solve_clip_framer(art, str(a.out / "field.json"), out / "trajectory.json", settings)  # fmt: skip
        track = json.loads((out / "clip-framer-track.json").read_bytes())
        path = {}
        for t, xy in zip(track["frames"], track["ball_xy"], strict=True):
            if xy is not None:
                seen = any((r[0] - xy[0]) ** 2 + (r[1] - xy[1]) ** 2 <= 900 for r in art["frames"][str(t)])  # fmt: skip
                path[str(t)] = [float(xy[0]), float(xy[1]), "chosen" if seen else "interp"]  # fmt: skip
        (out / "hare-track-evidence.json").write_text(json.dumps({"variant": "chosen", "final": path}))  # fmt: skip
        receipt = {"product": commit, "confirm_finds": on, "hold_exits": bool(more), "looks": len(art["frames"]), "places": len(path),
                   "choose_s": round(time.time() - tick, 1)}  # fmt: skip
        (out / "receipt.json").write_text(json.dumps(receipt, indent=1))
        print(json.dumps(receipt), flush=True)


if __name__ == "__main__":
    main()
