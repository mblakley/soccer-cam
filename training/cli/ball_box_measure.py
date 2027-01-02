"""Measure the ball's apparent size around each label of detector B's training tiles, and build
the tile sets of EXP-HYB-07's two arms.

B's training tiles (``tiles_link``) are native-resolution 560 px crops of decoded frames, JPEG
quality 95, named ``<game_id>_<frame>_<tile_x>_<tile_y>.jpg``. Each ball box is a square centred on
the label, of side ``max(8, 1.2 x expected diameter)``, the expected diameter coming from the flat
field geometry at the label's point. That diameter is a model, not a measurement.

``measure`` fits the ball around each label centre in its tile, from the image alone (never from a
detector's box, which would carry the trained sizes back in):

- background: the median Lab colour of a ring around the centre;
- contrast blob: pixels farther in Lab from the background than a threshold (Otsu over the window,
  and 0.75x and 1.25x of it), leaving out pixels of the opposite lightness polarity to the ball (the
  camera's sharpening rings a white ball with a dark halo); the 8-connected component nearest the
  centre within ``max(3, 0.6 x side)`` px, holes filled; its equivalent diameter at each threshold
  and its extent at Otsu's;
- radial edge: the radius where the ball-polarity lightness falls fastest outward, on circles about
  the blob centre, searched within 0.5x to 1.6x the blob's radius.

The label's diameter is the median of those estimates. It is unmeasured (with a reason) when fewer
than three estimates exist, when they spread by more than 1.8x, when the blob touches the window
edge (merged with a player or line), or when the result is outside 3 to 60 px or outside 0.4x to 4x
the synthetic diameter (``side / 1.2``; for a box at the 8 px floor only the upper bound applies).
A result above 2.5x the synthetic diameter, where that is at least 10 px, must also come from a
clean blob (estimates within 1.35x, blob filling at least 0.6 of its bounding circle); otherwise
it is unmeasured (``cap_unclean``): the misses seen by eye lock onto a dark object, not a ball.

Each label also gets a place from its game's field outline (``game.json`` beside the video, via
the registry): ``inside`` the outline, ``above`` its far edge (seen against trees or sky), or
``outside_other``. The geometry's error depends on it.

``arms`` writes the control and the re-sized tile sets: the same train images (hard links),
dropping the excluded games; boxes ``max(8, 1.2 x d)`` with d the measured diameter, or for an
unmeasured label the synthetic diameter times a median measured / synthetic ratio of the kept
games' labels: that of its place and size band when the cell has at least 30 measured labels,
else that of its band (re-sized arm); or the original box (control). ``valid`` and ``test`` are
the same fixed sample of train tiles in both arms (logging only: no checkpoint is chosen on them).

    python -m training.cli.ball_box_measure measure --tiles <tiles_link> --registry <game_registry.json> \
        --out measure.json --sheet sheet.png
    python -m training.cli.ball_box_measure arms --tiles <tiles_link> --measure measure.json --out <dir>
"""

import argparse
import hashlib
import json
import os
import re
import shutil
import statistics
import subprocess
from pathlib import Path

import cv2
import numpy as np

from training.data_prep import game_use

NAME = re.compile(r"^(?P<game>.+)_(?P<frame>\d+)_(?P<tx>\d+)_(?P<ty>\d+)\.jpg$")
FLOOR = 8.0  # B's minimum box side
MARGIN = 1.2  # B's box side per ball diameter
SPREAD_MAX = 1.8
D_MIN, D_MAX = 3.0, 60.0
RATIO_MIN, RATIO_MAX = 0.4, 4.0
CAP_RATIO, CAP_MIN_SYNTH = 2.5, 10.0  # above this, only a clean blob is believed
CLEAN_SPREAD, CLEAN_FILL = 1.35, 0.6
CELL_MIN = 30  # measured labels a place x band cell needs for its own median
PLACES = ("inside", "above", "outside_other")
# bands by synthetic diameter (px); a box at the floor has a synthetic diameter of at most 8 / 1.2
BANDS = (
    ("floor (<=6.7)", 0.0, 6.67),
    ("6.7-10", 6.67, 10.0),
    ("10-14", 10.0, 14.0),
    (">=14", 14.0, 1e9),
)

# no tile of these may enter either arm: gate and held-out games (B's own holdout list), the
# frozen games, the validation games, and the dev game with its venue-mate (EXP-HYB-07)
EXCLUDED = {
    "heat__2026.05.31_vs_Spencerport_gold_2_away": "gate/holdout",
    "heat__2026.05.31_vs_West_Seneca_Sc_away_14.40": "gate/holdout",
    "heat__2026.06.15_vs_Irondequoit_away": "holdout",
    "heat__2026.06.06_vs_Lakefront_SC_Sullivan_away": "frozen",
    "heat__2026.06.08_vs_Hilton_Heat_Flaitz_away": "frozen",
    "flash__2026.05.09_vs_Cleveland_Force_SC_White_home": "validation",
    "heat__2026.06.01_vs_Pittsford_Mustangs_away": "validation",
    "heat__2026.06.06_vs_Fairport_away": "validation/gate",
    "heat__2026.05.30_vs_Fairport_away": "dev game",
    "heat__2026.05.28_vs_Fairport_away": "clip-ladder development game",
}


def code_revision() -> str:
    root = Path(__file__).resolve().parents[2]
    rev = root / "REVISION"
    if rev.exists():
        return rev.read_text().strip()
    return subprocess.run(
        ["git", "-C", str(root), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def band(synthetic_d: float) -> str:
    for name, lo, hi in BANDS:
        if lo <= synthetic_d < hi:
            return name
    raise ValueError(synthetic_d)


def _ring_mask(n: int, r_in: float, r_out: float) -> np.ndarray:
    c = (n - 1) / 2
    yy, xx = np.mgrid[0:n, 0:n]
    d = np.hypot(xx - c, yy - c)
    return (d >= r_in) & (d <= r_out)


def _otsu(values: np.ndarray) -> float:
    v = np.clip(values, 0, 255).astype(np.uint8)
    t, _ = cv2.threshold(v.reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return float(t)


def _blob(mask: np.ndarray, centre: float, search: float):
    """The component of ``mask`` nearest the window centre within ``search`` px, with its holes
    filled (a ball's dark patches), as ``(area, extent, cx, cy, touches_edge)``, or None."""
    n, lab, stats, cents = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), connectivity=8
    )
    best, best_d = None, None
    yy, xx = np.nonzero(lab)
    if not len(yy):
        return None
    dist = np.hypot(xx - centre, yy - centre)
    for k in range(1, n):
        sel = lab[yy, xx] == k
        dk = float(dist[sel].min())
        if dk <= search and (best_d is None or dk < best_d):
            best, best_d = k, dk
    if best is None:
        return None
    x, y, w, h, _ = stats[best]
    contours, _h = cv2.findContours(
        (lab == best).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
    )
    filled = np.zeros(mask.shape, np.uint8)
    cv2.drawContours(filled, contours, -1, 1, thickness=cv2.FILLED)
    area = int(filled.sum())
    size = mask.shape[0]
    touches = x == 0 or y == 0 or x + w >= size or y + h >= size
    return (
        int(area),
        float(max(w, h)),
        float(cents[best][0]),
        float(cents[best][1]),
        bool(touches),
    )


def _radial_edge(
    signed_l: np.ndarray, cx: float, cy: float, r_min: float, r_max: float
) -> float | None:
    """Diameter at the radius where the ball-polarity lightness (``signed_l``: lightness relative to
    the background, sign set so the ball is positive) falls fastest going outward, on circles about
    ``(cx, cy)``. A dark patch inside a white ball adds falls and rises on the same circle, which
    average out; the ball's outline is a fall all round."""
    ang = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    radii = np.arange(max(1.0, r_min), r_max, 0.5)
    if len(radii) < 3:
        return None
    prof = []
    for r in radii:
        mx = (cx + r * np.cos(ang)).astype(np.float32).reshape(1, -1)
        my = (cy + r * np.sin(ang)).astype(np.float32).reshape(1, -1)
        prof.append(float(cv2.remap(signed_l, mx, my, cv2.INTER_LINEAR).mean()))
    k = int(np.argmin(np.diff(prof)))
    return float(radii[k] + radii[k + 1])


def measure_ball(tile_bgr: np.ndarray, cx: float, cy: float, side: float) -> dict:
    """The ball's diameter about ``(cx, cy)`` in a native-resolution tile (see the module doc)."""
    half = int(np.clip(round(2.5 * side), 20, 64))
    size = 2 * half + 1
    pad = cv2.copyMakeBorder(tile_bgr, half, half, half, half, cv2.BORDER_REFLECT_101)
    x0, y0 = int(round(cx)), int(round(cy))
    win = pad[y0 : y0 + size, x0 : x0 + size]
    if win.shape[:2] != (size, size):
        return {"d": None, "reason": "window"}
    lab = cv2.cvtColor(win, cv2.COLOR_BGR2LAB).astype(np.float32)
    ring = _ring_mask(size, 0.8 * half, half)
    bg = np.median(lab[ring], axis=0)
    diff = np.linalg.norm(lab - bg, axis=2)
    noise = float(np.median(np.abs(diff[ring] - np.median(diff[ring]))))
    floor_t = max(6.0, 3.0 * noise)
    t0 = _otsu(diff)
    centre = float(half)
    search = max(3.0, 0.6 * side)
    # polarity: whether the ball is lighter or darker than its background, from the pixels that
    # stand out near the label. The camera's sharpening draws a ring of the opposite polarity round
    # the ball (a dark ring round a white ball); those pixels are not ball.
    dl = lab[:, :, 0] - bg[0]
    near = _ring_mask(size, 0.0, max(1.5, 0.5 * side)) & (diff > floor_t)
    sign = 1.0 if dl[near].sum() >= 0 else -1.0
    est, blob0 = [], None
    for f in (0.75, 1.0, 1.25):
        t = max(floor_t, f * t0)
        b = _blob((diff > t) & (sign * dl > -0.5 * t), centre, search)
        if b is None:
            continue
        area, extent, bx, by, touches = b
        if touches:
            return {"d": None, "reason": "touches_window"}
        if area < 3:
            continue
        est.append(2.0 * np.sqrt(area / np.pi))
        if f == 1.0:
            blob0 = b
            est.append(extent)
    if blob0 is not None:
        # the outline's radius within 0.5x to 1.6x the blob's, so a dark patch's edge inside a
        # white ball is not taken for it
        r_blob = np.sqrt(blob0[0] / np.pi)
        edge = _radial_edge(
            (sign * dl).astype(np.float32),
            blob0[2],
            blob0[3],
            0.5 * r_blob,
            min(1.6 * r_blob, 0.9 * half),
        )
        if edge is not None:
            est.append(edge)
    if len(est) < 3:
        return {
            "d": None,
            "reason": "few_estimates",
            "estimates": [round(e, 2) for e in est],
        }
    d = float(statistics.median(est))
    spread = max(est) / max(min(est), 1e-6)
    out = {
        "d": round(d, 2),
        "estimates": [round(e, 2) for e in est],
        "spread": round(spread, 2),
    }
    synth = side / MARGIN
    if spread > SPREAD_MAX:
        out.update(d=None, reason="spread")
    elif not D_MIN <= d <= D_MAX:
        out.update(d=None, reason="bounds_px")
    elif d / synth > RATIO_MAX or (side > FLOOR + 1e-6 and d / synth < RATIO_MIN):
        out.update(d=None, reason="bounds_ratio")
    else:
        fill = blob0[0] / (np.pi * (blob0[1] / 2) ** 2) if blob0 is not None else 0.0
        out["fill"] = round(float(fill), 2)
        clean = spread <= CLEAN_SPREAD and fill >= CLEAN_FILL
        if synth >= CAP_MIN_SYNTH and d / synth > CAP_RATIO and not clean:
            out.update(d=None, reason="cap_unclean")
    return out


def place_of(poly: np.ndarray, x: float, y: float) -> str:
    """``inside`` the field outline, ``above`` its far edge at this column, or ``outside_other``."""
    if cv2.pointPolygonTest(poly.reshape(-1, 1, 2), (float(x), float(y)), False) >= 0:
        return "inside"
    ys = []
    n = len(poly)
    for i in range(n):
        (x0, y0), (x1, y1) = poly[i], poly[(i + 1) % n]
        if min(x0, x1) <= x <= max(x0, x1) and x0 != x1:
            ys.append(y0 + (x - x0) * (y1 - y0) / (x1 - x0))
    return "above" if ys and y < min(ys) else "outside_other"


def load_polygons(registry: Path, games) -> dict:
    paths = {g["game_id"]: g["path"] for g in json.loads(registry.read_bytes())}
    out = {}
    for game in sorted(games):
        gj = json.loads((Path(paths[game]) / "game.json").read_bytes())
        out[game] = np.asarray(gj["field_polygon"], np.float32).reshape(-1, 2)
    return out


def load_coco(tiles: Path, split: str):
    raw = (tiles / split / "_annotations.coco.json").read_bytes()
    return json.loads(raw), sha256_bytes(raw)


def cmd_measure(a) -> None:
    tiles = Path(a.tiles)
    records, sources = [], {}
    cocos = {split: load_coco(tiles, split) for split in ("train", "valid")}
    games = {
        NAME.match(im["file_name"])["game"]
        for c, _ in cocos.values()
        for im in c["images"]
    }
    for game in sorted(games):
        game_use.require(game)
    polys = load_polygons(Path(a.registry), games)
    for split in ("train", "valid"):
        coco, digest = cocos[split]
        sources[split] = digest
        names = {im["id"]: im["file_name"] for im in coco["images"]}
        for an in coco["annotations"]:
            fname = names[an["image_id"]]
            m = NAME.match(fname)
            x, y, w, h = an["bbox"]
            side = float(max(w, h))
            img = cv2.imread(str(tiles / split / fname), cv2.IMREAD_COLOR)
            if img is None:
                raise SystemExit(f"unreadable tile {fname}")
            r = measure_ball(img, x + w / 2, y + h / 2, side)
            synth = side / MARGIN
            records.append(
                {
                    "split": split,
                    "file": fname,
                    "game": m["game"],
                    "frame": int(m["frame"]),
                    "cx": round(x + w / 2, 2),
                    "cy": round(y + h / 2, 2),
                    "side": side,
                    "synthetic_d": round(synth, 3),
                    "floored": side <= FLOOR + 1e-6,
                    "band": band(synth),
                    "place": place_of(
                        polys[m["game"]],
                        int(m["tx"]) + x + w / 2,
                        int(m["ty"]) + y + h / 2,
                    ),
                    **r,
                }
            )
    summary = summarise(records)
    out = {
        "schema": "ball_box_measure/2",
        "code_revision": code_revision(),
        "tiles": str(tiles),
        "registry": str(a.registry),
        "coco_sha256": sources,
        "params": {
            "spread_max": SPREAD_MAX,
            "d_px": [D_MIN, D_MAX],
            "ratio": [RATIO_MIN, RATIO_MAX],
            "margin": MARGIN,
            "floor": FLOOR,
            "cap": [CAP_RATIO, CAP_MIN_SYNTH, CLEAN_SPREAD, CLEAN_FILL],
        },
        "summary": summary,
        "records": records,
    }
    Path(a.out).write_text(json.dumps(out), encoding="utf-8")
    print(json.dumps(summary, indent=1))
    if a.sheet:
        contact_sheet(tiles, records, Path(a.sheet), a.sheet_n)


def summarise(records) -> dict:
    out = {}
    for split in ("train", "valid"):
        rs = [r for r in records if r["split"] == split]
        per = {}
        for name, _, _ in BANDS + (("all", 0, 0),):
            sel = rs if name == "all" else [r for r in rs if r["band"] == name]
            got = [r["d"] / r["synthetic_d"] for r in sel if r["d"] is not None]
            reasons = {}
            for r in sel:
                if r["d"] is None:
                    reasons[r["reason"]] = reasons.get(r["reason"], 0) + 1
            per[name] = {
                "labels": len(sel),
                "measured": len(got),
                "ratio_p25_p50_p75": [
                    round(float(np.percentile(got, q)), 3) for q in (25, 50, 75)
                ]
                if got
                else None,
                "unmeasured": reasons,
            }
        for pl in PLACES:
            got = [
                r["d"] / r["synthetic_d"]
                for r in rs
                if r["place"] == pl and r["d"] is not None
            ]
            per["place " + pl] = {
                "labels": sum(1 for r in rs if r["place"] == pl),
                "measured": len(got),
                "ratio_p25_p50_p75": [
                    round(float(np.percentile(got, q)), 3) for q in (25, 50, 75)
                ]
                if got
                else None,
            }
        out[split] = per
    return out


def fallback_ratios(records) -> tuple[dict, dict]:
    """Median measured / synthetic ratio per size band, and per place x band cell with at least
    ``CELL_MIN`` measured labels."""
    band_ratio, cell_ratio = {}, {}
    for name, _, _ in BANDS:
        got = [
            r["d"] / r["synthetic_d"]
            for r in records
            if r["band"] == name and r["d"] is not None
        ]
        if len(got) < 20:
            raise SystemExit(
                f"band {name}: only {len(got)} measured labels, too few for its median"
            )
        band_ratio[name] = float(np.median(got))
        for pl in PLACES:
            got = [
                r["d"] / r["synthetic_d"]
                for r in records
                if r["band"] == name and r["place"] == pl and r["d"] is not None
            ]
            if len(got) >= CELL_MIN:
                cell_ratio[f"{pl}|{name}"] = float(np.median(got))
    return band_ratio, cell_ratio


def contact_sheet(tiles: Path, records, path: Path, n: int, seed: int = 0) -> None:
    """A grid of crops (4x), synthetic box red, measured diameter green; measured and unmeasured
    labels sampled across bands, for a check by eye."""
    rng = np.random.default_rng(seed)
    tr = [r for r in records if r["split"] == "train"]
    pick = []
    for name, _, _ in BANDS:
        sel = [r for r in tr if r["band"] == name]
        ok = [r for r in sel if r["d"] is not None]
        bad = [r for r in sel if r["d"] is None]
        k = n // len(BANDS)
        pick += [ok[i] for i in rng.permutation(len(ok))[: (3 * k) // 4]]
        pick += [bad[i] for i in rng.permutation(len(bad))[: k - (3 * k) // 4]]
    cell, half = 160, 20
    cols = 8
    rows = -(-len(pick) // cols)
    sheet = np.zeros((rows * (cell + 16), cols * cell, 3), np.uint8)
    for i, r in enumerate(pick):
        img = cv2.imread(str(tiles / r["split"] / r["file"]))
        pad = cv2.copyMakeBorder(img, half, half, half, half, cv2.BORDER_CONSTANT)
        x, y = int(round(r["cx"])), int(round(r["cy"]))
        crop = cv2.resize(
            pad[y : y + 2 * half, x : x + 2 * half],
            (cell, cell),
            interpolation=cv2.INTER_NEAREST,
        )
        s = cell / (2 * half)
        c = cell // 2
        hs = r["side"] / 2 * s
        cv2.rectangle(
            crop, (int(c - hs), int(c - hs)), (int(c + hs), int(c + hs)), (0, 0, 255), 1
        )
        if r["d"] is not None:
            cv2.circle(crop, (c, c), int(round(r["d"] / 2 * s)), (0, 255, 0), 1)
        yy, xx = (i // cols) * (cell + 16), (i % cols) * cell
        sheet[yy : yy + cell, xx : xx + cell] = crop
        label = f"{r['band'][:5]} s{r['synthetic_d']:.0f} " + (
            f"d{r['d']:.0f}" if r["d"] is not None else r["reason"][:8]
        )
        cv2.putText(
            sheet,
            label,
            (xx + 2, yy + cell + 12),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38,
            (255, 255, 255),
            1,
        )
    cv2.imwrite(str(path), sheet)


def resized_side(rec: dict, band_ratio: dict, cell_ratio: dict) -> tuple[float, str]:
    """The re-sized arm's box side and its source: measured, fallback_cell or fallback_band."""
    if rec["d"] is not None:
        return max(FLOOR, MARGIN * rec["d"]), "measured"
    key = f"{rec['place']}|{rec['band']}"
    if key in cell_ratio:
        return max(
            FLOOR, MARGIN * rec["synthetic_d"] * cell_ratio[key]
        ), "fallback_cell"
    return max(
        FLOOR, MARGIN * rec["synthetic_d"] * band_ratio[rec["band"]]
    ), "fallback_band"


def _link(src: Path, dst: Path) -> None:
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def cmd_arms(a) -> None:
    tiles, out = Path(a.tiles), Path(a.out)
    meas_raw = Path(a.measure).read_bytes()
    meas = json.loads(meas_raw)
    coco, digest = load_coco(tiles, "train")
    if meas["coco_sha256"]["train"] != digest:
        raise SystemExit("the measurement was made on another train annotation file")
    if meas.get("schema") != "ball_box_measure/2":
        raise SystemExit("measure.json lacks places: re-run measure")
    train_records = [r for r in meas["records"] if r["split"] == "train"]
    by_file = {r["file"]: r for r in train_records}
    if len(by_file) != len(train_records):
        raise SystemExit("a train tile holds more than one measured label")
    names = {im["id"]: im for im in coco["images"]}
    found = {NAME.match(im["file_name"])["game"] for im in coco["images"]}
    found |= {r["game"] for r in by_file.values()}
    left_out = {g for g in found if g in EXCLUDED or game_use.refusal(g, "train")}
    band_ratio, cell_ratio = fallback_ratios(
        [r for r in by_file.values() if r["game"] not in left_out]
    )
    keep_ids = []
    dropped = {}
    for im in coco["images"]:
        game = NAME.match(im["file_name"])["game"]
        if game in left_out:
            dropped[game] = dropped.get(game, 0) + 1
        else:
            keep_ids.append(im["id"])
    keep = set(keep_ids)
    rng = np.random.default_rng(a.seed)
    sample = set(
        rng.choice(sorted(keep), size=min(a.valid_n, len(keep)), replace=False).tolist()
    )
    report = {
        "code_revision": code_revision(),
        "source_tiles": str(tiles),
        "source_train_coco_sha256": digest,
        "measure_sha256": sha256_bytes(meas_raw),
        "band_ratio": band_ratio,
        "cell_ratio": cell_ratio,
        "dropped_tiles_by_game": dropped,
        "valid_sample": len(sample),
        "seed": a.seed,
        "arms": {},
    }
    for arm in ("control", "resized"):
        root = out / arm
        if root.exists():
            raise SystemExit(f"{root} exists")
        anns = []
        sources: dict[str, int] = {}
        for an in coco["annotations"]:
            if an["image_id"] not in keep:
                continue
            x, y, w, h = an["bbox"]
            cx, cy = x + w / 2, y + h / 2
            rec = by_file[names[an["image_id"]]["file_name"]]
            if arm == "control":
                side, src = max(w, h), "original"
            else:
                side, src = resized_side(rec, band_ratio, cell_ratio)
            sources[src] = sources.get(src, 0) + 1
            anns.append(
                {
                    **an,
                    "bbox": [
                        round(cx - side / 2, 1),
                        round(cy - side / 2, 1),
                        round(side, 1),
                        round(side, 1),
                    ],
                    "area": round(side * side, 1),
                }
            )
        splits = {"train": keep, "valid": sample, "test": sample}
        report["arms"][arm] = {"box_source": sources}
        for split, ids in splits.items():
            (root / split).mkdir(parents=True)
            imgs = [names[i] for i in sorted(ids)]
            for im in imgs:
                _link(tiles / "train" / im["file_name"], root / split / im["file_name"])
            body = json.dumps(
                {
                    "images": imgs,
                    "annotations": [x for x in anns if x["image_id"] in ids],
                    "categories": coco["categories"],
                }
            ).encode()
            (root / split / "_annotations.coco.json").write_bytes(body)
            report["arms"][arm][split] = {
                "images": len(imgs),
                "balls": sum(1 for x in anns if x["image_id"] in ids),
                "coco_sha256": sha256_bytes(body),
            }
        games = {NAME.match(names[i]["file_name"])["game"] for i in keep}
        if games & left_out:
            raise SystemExit("an excluded game reached an arm")
    (out / "arms.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report, indent=1))


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("measure")
    m.add_argument("--tiles", required=True)
    m.add_argument("--registry", required=True)
    m.add_argument("--out", required=True)
    m.add_argument("--sheet")
    m.add_argument("--sheet-n", type=int, default=64)
    r = sub.add_parser("arms")
    r.add_argument("--tiles", required=True)
    r.add_argument("--measure", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--valid-n", type=int, default=200)
    r.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    {"measure": cmd_measure, "arms": cmd_arms}[a.cmd](a)


if __name__ == "__main__":
    main()
