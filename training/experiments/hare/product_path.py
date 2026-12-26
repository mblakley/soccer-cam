"""Does the product choose the same ball path as an experiment did? The same finds, the product's own code, look for look.

The finds are those the experiment's path was chosen from (``looks.json`` of ``clip_path``), the players come from the same rows. They are
given to ``solve_clip_framer`` of ``--product``, a clean checkout of a product branch, in a process that sees no other ``video_grouper``.
Then every look of ``clip-framer-track.json`` is compared, and the camera path too if the experiment's was planned in the wider view
(``--framing wide45``), which is the one asked for here.

Writes ``same.json`` into ``--out``: how many looks have the same position, how many differ and by how much, and where. Ends with an error
if one look of the ball path differs.

Usage: python -m training.experiments.hare.product_path --product CHECKOUT --of <folder of clip_path> --game-dir DIR --field FILE
       --players rows-h1.json [rows-h2.json] [--set select_framer_doubt_far_balls=beside_the_field] --out FOLDER --require-clean
"""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

NEAR_PX = 0.01  # the files round positions; more than this is another position


def compare(one: dict, other: dict) -> dict:
    """The ball at every look of two tracks (``clip-framer-track.json``)."""
    if one["frames"] != other["frames"]:
        raise SystemExit("refused: the two paths look at different frames")
    apart, only_one, same = [], [], 0
    for t, a, b in zip(one["frames"], one["ball_xy"], other["ball_xy"], strict=True):
        if a is None or b is None:
            if a is not b:
                only_one.append(t)
            else:
                same += 1
            continue
        px = max(abs(a[0] - b[0]), abs(a[1] - b[1]))
        if px > NEAR_PX:
            apart.append((round(px, 2), t))
        else:
            same += 1
    return {
        "looks": len(one["frames"]),
        "same": same,
        "without_a_position_in_one": len(only_one),
        "apart": len(apart),
        "largest_px": max(apart)[0] if apart else 0.0,
        "first_frames": sorted(only_one + [t for _, t in apart])[:20],
    }


def camera_apart(one: Path, other: Path) -> dict:
    """How far the two camera paths lie apart, value by value."""
    a, b = (json.loads(p.read_bytes())["frames"] for p in (one, other))
    if len(a) != len(b):
        return {"frames": [len(a), len(b)]}
    far = [max(abs(p - q) for p, q in zip(x, y, strict=True)) for x, y in zip(a, b, strict=True)]  # fmt: skip
    return {"frames": len(a), "apart": sum(d > NEAR_PX for d in far), "largest": round(max(far), 3)}  # fmt: skip


def solve(given: Path) -> None:
    """In the product's own process: nothing of the experiment is imported here."""
    from video_grouper.pipeline.steps import clip_framer  # noqa: PLC0415

    doc = json.loads(given.read_bytes())
    code = Path(clip_framer.__file__).resolve()
    if not code.is_relative_to(Path(doc["product"]).resolve()):
        raise SystemExit(f"refused: this is not the product's code but {code}")
    settings = clip_framer.ClipFramerSettings(**doc["settings"])
    asked = settings.model_dump()
    if unknown := doc["settings"].keys() - asked.keys():
        raise SystemExit(f"refused: the product has no setting {sorted(unknown)}")
    clip_framer.solve_clip_framer(doc["art"], doc["field"], given.parent / "trajectory.json", settings)  # fmt: skip


def commit_of(checkout: Path) -> str:
    def git(*args):
        return subprocess.run(["git", "-C", str(checkout), *args], capture_output=True, text=True, check=True).stdout.strip()  # fmt: skip

    if git("status", "--porcelain"):
        raise SystemExit(f"refused: {checkout} is not a clean checkout")
    return git("rev-parse", "HEAD")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--product", type=Path, required=True)
    ap.add_argument("--of", type=Path, required=True)
    ap.add_argument("--game-dir", type=Path, required=True)
    ap.add_argument("--field", type=Path, required=True)
    ap.add_argument("--players", type=Path, nargs="+", required=True)
    ap.add_argument("--set", nargs="+", default=[], metavar="NAME=VALUE")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--require-clean", action="store_true")
    a = ap.parse_args(argv)
    from training.experiments.hare import run_version  # noqa: PLC0415
    from training.experiments.hare.clip_path import (  # noqa: PLC0415
        fewer_players,
        join,
        read_game,
        thin,
    )

    version, product = run_version.capture(a), commit_of(a.product)
    was = json.loads((a.of / "cpu-receipt.json").read_bytes())
    clip, _ = read_game(a.game_dir, with_marks=False)
    if was["source_sha256"] != clip["game_id"]:
        raise SystemExit("refused: that path is of another game")
    finds = json.loads((a.of / "looks.json").read_bytes())["frames"]
    given = {int(t): rows for t, rows in finds.items()}
    finds, people = thin(given, join(a.players)[1], was["every"])
    if len(finds) != was["looks"]:
        raise SystemExit("refused: the players do not cover the looks of that path")
    art = {"src_w": clip["size"][0], "src_h": clip["size"][1], "n_frames": clip["n"], "fps": clip["fps"]}  # fmt: skip
    art |= {"frames": finds, "people": fewer_players(people, was["players_every"])}
    art |= {"observation_profile": "production"}
    settings = {"select_clip_framer": True, "select_framer_view": "wider"}
    settings |= dict(s.split("=", 1) for s in a.set)
    a.out.mkdir(parents=True)
    doc = {"product": str(a.product), "art": art, "settings": settings, "field": str(a.field.resolve())}  # fmt: skip
    asked = (a.out / "given.json").resolve()
    asked.write_text(json.dumps(doc))
    # -P: the folder of this file is not searched for modules
    subprocess.run(
        [sys.executable, "-P", str(Path(__file__).resolve()), "--solve", str(asked)],
        cwd=a.product,
        env=os.environ | {"PYTHONPATH": str(a.product.resolve())},
        check=True,
    )
    name = "clip-framer-track.json"
    got = compare(*(json.loads((d / name).read_bytes()) for d in (a.of, a.out)))
    got |= {"product": product, "experiment": was["version"]["code"]["commit"]}
    got |= {"settings": settings, "version": version}
    if was["framing"] == "wide45" and not was.get("ball_only"):
        name = "clip-framer-camera-path.json"
        got["camera"] = camera_apart(a.of / name, a.out / name)
    if a.require_clean:
        run_version.check_unchanged(version)
    (a.out / "same.json").write_text(json.dumps(got, indent=1))
    print(json.dumps({k: v for k, v in got.items() if k != "version"}, indent=1))
    if got["same"] != got["looks"]:
        raise SystemExit("the product's path is another one")


if __name__ == "__main__":
    if sys.argv[1:2] == ["--solve"]:
        solve(Path(sys.argv[2]))
    else:
        main()
