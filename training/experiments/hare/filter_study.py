"""Which image processing makes the ball stand out more?

Each transform turns a crop around a labelled ball into a "ball-ness" map. The measure is the
ball's rank among the map's local peaks: 1 means nothing else in the crop stands out more. The
same small-blob filter is applied after every appearance transform, so they are comparable; the
motion transforms use the frames around the labelled one. Writes a table and a picture sheet.

    python -m training.experiments.hare.filter_study --choose DS::GAME --check DS::GAME --out DIR

Transforms are picked on ``--choose`` games and checked on ``--check`` games, which share none.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from training.experiments.hare.common import preprocess

CROP = 256
NEAR = 6  # px: a peak this close to the label is the ball


def blob(img: np.ndarray) -> np.ndarray:
    """Difference of Gaussians at ball size: small spots brighter than their surroundings."""
    f = img.astype(np.float32)
    return np.maximum(
        cv2.GaussianBlur(f, (0, 0), 1.5) - cv2.GaussianBlur(f, (0, 0), 5), 0
    )


def grey(bgr):
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)


def whiteness(bgr):
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    return hsv[..., 2] * (1 - hsv[..., 1] / 255)


def from_grass(bgr):
    """Colour distance from the local background (a wide median, in Lab)."""
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    around = cv2.medianBlur(lab, 21).astype(np.float32)
    return np.linalg.norm(lab.astype(np.float32) - around, axis=2)


def smooth(m):
    return cv2.GaussianBlur(m.astype(np.float32), (0, 0), 1.5)


def change(f, offsets):
    """Least change from t to any of the other frames: what is at t and at none of them."""
    now = grey(f[4]).astype(np.float32)
    return np.min([np.abs(now - grey(f[4 + o])) for o in offsets], axis=0)


def background(f):
    """Change from the median of all nine frames."""
    stack = np.stack([grey(x) for x in f]).astype(np.float32)
    return np.abs(stack[4] - np.median(stack, axis=0))


TRANSFORMS = {
    "plain": lambda f: blob(grey(f[4])),
    "sharpen": lambda f: blob(grey(preprocess(f[4], ["sharpen"]))),
    "local contrast": lambda f: blob(grey(preprocess(f[4], ["clahe"]))),
    "denoise": lambda f: blob(grey(preprocess(f[4], ["denoise"]))),
    "top-hat": lambda f: smooth(
        cv2.morphologyEx(
            grey(f[4]),
            cv2.MORPH_TOPHAT,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)),
        )
    ),
    "whiteness": lambda f: blob(whiteness(f[4])),
    "unlike grass": lambda f: blob(from_grass(f[4])),
    "change 2 frames": lambda f: smooth(change(f, (-2, 2))),
    "change 4 frames": lambda f: smooth(change(f, (-4, 4))),
    "off background": lambda f: smooth(background(f)),
    "white + moving": lambda f: (
        smooth(change(f, (-2, 2))) * smooth(whiteness(f[4])) / 255
    ),
}


def rank_of_ball(m: np.ndarray, x: float, y: float) -> int:
    peaks = (m == cv2.dilate(m, np.ones((9, 9)))) & (m > 0)
    ys, xs = np.nonzero(peaks)
    far = np.hypot(xs - x, ys - y) > NEAR + 3
    window = m[
        max(int(y) - NEAR, 0) : int(y) + NEAR + 1,
        max(int(x) - NEAR, 0) : int(x) + NEAR + 1,
    ]
    mine = float(window.max()) if window.size else 0.0
    if mine <= 0:
        return len(ys) + 1
    return 1 + int((m[ys[far], xs[far]] >= mine).sum())


def speed_name(row, rows):
    near = [
        (
            abs(o["f"] - row["f"]),
            np.hypot(o["x"] - row["x"], o["y"] - row["y"]) / abs(o["f"] - row["f"]),
        )
        for o in rows
        if o["seg"] == row["seg"] and 0 < abs(o["f"] - row["f"]) <= 8
    ]
    if not near:
        return "speed unknown"
    v = min(near)[1]
    return "still" if v < 2 else "rolling" if v < 10 else "fast"


def load(root, game):
    rows = [
        json.loads(line)
        for line in (root / game / "samples.jsonl").read_text().splitlines()
    ]
    rows = [r for r in rows if r["kind"] == "ball" and r["label"] == "human"]
    for r in rows:
        r["x"] = r["window"][0] + r["ball_store"][0]
        r["y"] = r["window"][1] + r["ball_store"][1]
    return rows


def crop_frames(root, game, row, rng):
    with np.load(root / game / "samples" / f"{row['i']}.npz") as z:
        frames = [cv2.imdecode(z[f"f{k}"], cv2.IMREAD_COLOR) for k in range(9)]
    bx, by = row["ball_store"]
    side = frames[0].shape[0]
    ox = int(np.clip(bx - rng.integers(24, CROP - 24), 0, side - CROP))
    oy = int(np.clip(by - rng.integers(24, CROP - 24), 0, side - CROP))
    return [f[oy : oy + CROP, ox : ox + CROP] for f in frames], bx - ox, by - oy


def cell(img, x, y, text):
    """96 px around the ball, enlarged 3x; marks sit outside the ball."""
    pad = cv2.copyMakeBorder(img, 48, 48, 48, 48, cv2.BORDER_CONSTANT)
    x, y = int(round(x)) + 48, int(round(y)) + 48
    view = cv2.resize(
        pad[y - 48 : y + 48, x - 48 : x + 48],
        None,
        fx=3,
        fy=3,
        interpolation=cv2.INTER_NEAREST,
    )
    for dx in (-1, 1):
        cv2.line(view, (144 + dx * 40, 144), (144 + dx * 24, 144), (0, 255, 255), 2)
    cv2.putText(
        view,
        text,
        (6, 18),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (0, 255, 255),
        1,
        cv2.LINE_AA,
    )
    return view


def as_picture(m):
    top = max(float(np.percentile(m, 99.9)), 1e-6)
    return cv2.cvtColor(
        np.clip(m / top * 255, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR
    )


def study(source: str, rng, examples, wanted):
    """One ``DATASET_DIR::GAME_ID``: per labelled ball, every transform's rank and its groups."""
    root, game = source.split("::")
    root = Path(root)
    rows = load(root, game)
    ranks, groups = [], []
    for k in rng.permutation(len(rows)):
        row = rows[k]
        frames, x, y = crop_frames(root, game, row, rng)
        maps = {n: fn(frames) for n, fn in TRANSFORMS.items()}
        ranks.append({n: rank_of_ball(m, x, y) for n, m in maps.items()})
        groups.append((speed_name(row, rows), row["band"]))
        speed = groups[-1][0]
        if wanted is not None and len(wanted.get(speed, [0] * examples)) < examples:
            raw = cell(frames[4], x, y, f"{speed}, {row['band']}")
            cells = [raw] + [
                cell(as_picture(m), x, y, f"{n} #{ranks[-1][n]}")
                for n, m in maps.items()
            ]
            wanted[speed].append(
                np.vstack([np.hstack(cells[:6]), np.hstack(cells[6:])])
            )
    return game, ranks, groups


def summarise(ranks):
    return {
        "n": len(ranks),
        "top5": {
            n: round(float(np.mean([r[n] <= 5 for r in ranks])), 3) for n in TRANSFORMS
        },
        "first": {
            n: round(float(np.mean([r[n] == 1 for r in ranks])), 3) for n in TRANSFORMS
        },
        "any_top5": round(float(np.mean([min(r.values()) <= 5 for r in ranks])), 3),
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--choose", required=True, nargs="+", help="DATASET_DIR::GAME_ID to pick on"
    )
    ap.add_argument(
        "--check", required=True, nargs="+", help="DATASET_DIR::GAME_ID held out"
    )
    ap.add_argument("--out", required=True)
    ap.add_argument("--examples", type=int, default=2, help="per speed in the sheet")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if {s.split("::")[1] for s in a.choose} & {s.split("::")[1] for s in a.check}:
        raise SystemExit("refused: a game is both picked on and held out")
    rng = np.random.default_rng(0)
    wanted = {"still": [], "rolling": [], "fast": []}
    sets, table = {}, {}
    for label, sources in (("choose", a.choose), ("check", a.check)):
        everything = []
        for source in sources:
            game, ranks, groups = study(
                source, rng, a.examples, wanted if label == "choose" else None
            )
            table[f"{label}: {game}"] = summarise(ranks)
            everything += list(zip(ranks, groups, strict=True))
        sets[label] = everything
        table[label] = summarise([r for r, _ in everything])
        for group in sorted({g for _, pair in everything for g in pair}):
            table[f"{label}, {group}"] = summarise(
                [r for r, pair in everything if group in pair]
            )
    (out / "filter_study.json").write_text(json.dumps(table, indent=1))
    sheet = [c for group in wanted.values() for c in group]
    if sheet:
        gap = np.full((12, sheet[0].shape[1], 3), 255, np.uint8)
        cv2.imwrite(
            str(out / "filter_sheet.jpg"),
            np.vstack([p for c in sheet for p in (c, gap)]),
            [cv2.IMWRITE_JPEG_QUALITY, 88],
        )
    heads = [k for k in table if "," not in k]
    print(
        "ball in the 5 strongest spots; columns:",
        " | ".join(f"{h} (n={table[h]['n']})" for h in heads),
    )
    order = sorted(TRANSFORMS, key=lambda n: -table["choose"]["top5"][n])
    for n in [*order, None]:
        vals = [
            table[h]["any_top5"] if n is None else table[h]["top5"][n] for h in heads
        ]
        print(f"  {n or 'any of them':16s}", " ".join(f"{v:5.0%}" for v in vals))
    for group in ("still", "rolling", "fast"):
        for label in ("choose", "check"):
            t = table.get(f"{label}, {group}")
            if t:
                print(
                    f"  {label}, {group} (n={t['n']}):",
                    ", ".join(
                        f"{n} {t['top5'][n]:.0%}"
                        for n in ("plain", "white + moving", "whiteness", "top-hat")
                    ),
                )


if __name__ == "__main__":
    main()
