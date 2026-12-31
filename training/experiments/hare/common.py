"""Shared, torch-free pieces of the hare, stage one (short densely labelled clips; see PLAN.md).

Positions come from each game's ``ball_labels.jsonl``, read only through the shared reader
(``training.data_prep.game_sidecars``, ``training/docs/LABELS.md``). What the hare may train on is
``training/holdouts/hare.json``: every tool that makes training data requires ``--holdout`` and
refuses a list that leaves out anything of that committed file.

A *dense clip* is a run of 8 or more human ball labels in one segment, each at most 8 frames after
the previous one. Every frame from the first to the last label of a clip gets a position: the label
itself, or the straight line between the two labels around it. A frame whose own last human verdict
is not "ball" (not_visible, obscured, out_of_play) gets no position and is not a sample.

The dataset stores, per sample, a ``store`` x ``store`` source-pixel window (colour, JPEG) of the
frames t-R..t+R, so training can vary crop size, frame count and channels without a rebuild.
"""

import hashlib
import json
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from training.data_prep.holdout_args import holdout_from_args
from training.experiments.tile_gate.common import GATE_GAMES

HOLDOUT_FILE = Path(__file__).resolve().parents[2] / "holdouts" / "hare.json"
# {game: [[seg, f, global frame]]}: marks a person later called unclear or wrong; written by swipe_answers
DOUBTFUL = Path(__file__).with_name("doubtful_marks.json")
# answers of a swipe set kept for judging finders, never for training; written by judged_spots
JUDGED = Path(__file__).with_name("judged_near_feet.json")
# no training sample, reference find or mined claim this close to a held frame: the frames beside
# a held one show the same ball, and a sample stores the frames around its own
HELD_CLEAR = 8

# Never trained on: the games detector B did not train on, so hare and B are tested on the same
# unseen games (PLAN.md, "Split, matched to B").
# the hare has its own split: three games kept for testing, one whose labels sit on the wrong
# frames, and the final-check games. The full-field detector and framer keep their own.
HELD_OUT = frozenset(
    {
        "heat__2026.06.06_vs_Fairport_away",
        "heat__2026.06.06_vs_Lakefront_SC_Sullivan_away",
        "heat__2026.05.07_vs_Pittsford_Mustangs_away_18.28",
        "heat__2026.06.15_vs_Irondequoit_away",
    }
)
NOT_FOR_HARE_TRAINING = GATE_GAMES | HELD_OUT

MAX_GAP = 8  # frames between two human labels of one clip, at most
MIN_LABELS = 8  # human ball labels per clip, at least
STRIDE = 4  # model output: one heat cell per 4 crop px
NON_BALL = ("not_visible", "obscured", "out_of_play")


def refuse_role(game_id: str, role: str, held_games=()) -> None:
    if role not in ("train", "test"):
        raise SystemExit(f"refused: {game_id} role {role!r} (train or test)")
    if role == "train" and (game_id in NOT_FOR_HARE_TRAINING or game_id in held_games):
        raise SystemExit(
            f"refused: {game_id} is held out (evaluation, gate or gate venue)"
        )
    if role == "test" and game_id in GATE_GAMES:
        raise SystemExit(f"refused: {game_id} is a gate game (final check only)")


# ---------------------------------------------------------------- labels


def _held_games(doc: dict) -> set[str]:
    """Every held game of a hold-out file, those without a registry entry too."""
    return set(doc["games"]) | set(doc.get("unregistered", ()))


def _require_committed(sets, games) -> None:
    """A hare hold-out list may add to the committed one, never leave any of it out."""
    want = json.loads(HOLDOUT_FILE.read_bytes())
    missing = sorted(set(want["sets"]) - set(sets)) + sorted(
        _held_games(want) - set(games)
    )
    if missing:
        raise SystemExit(
            f"refused: the hold-out list leaves out {missing} of {HOLDOUT_FILE}"
        )


def holdout_lists(path) -> tuple[list[str], list[str]]:
    """``(sets, games)`` of a hold-out file, sorted, for a tool that reads no labels itself and
    checks its input against what the builder recorded."""
    doc = json.loads(Path(path).read_bytes())
    games = _held_games(doc)
    _require_committed(doc["sets"], games)
    return sorted(doc["sets"]), sorted(games)


def load_hare_holdout(args):
    """The ``--holdout`` of ``add_holdout_args``, its names and frames resolved."""
    holdout = holdout_from_args(args)
    _require_committed(holdout.sets, holdout.games)
    return holdout


def near_held(held, t: int, clear: int = HELD_CLEAR) -> bool:
    """Is global frame ``t`` within ``clear`` frames of a held one?"""
    return bool(held) and any(t + d in held for d in range(-clear, clear + 1))


def unheld(frames: dict, held) -> dict:
    """``{t: detections}`` without the held frames and their neighbours: a find is linked to the
    detections around it, so these go before linking, not after."""
    return {t: v for t, v in frames.items() if not near_held(held, t)}


def doubtful_frames(game_id: str) -> set[int]:
    """Global frames of ``game_id`` whose ball mark a person later called unclear or wrong."""
    return {int(r[2]) for r in json.loads(DOUBTFUL.read_bytes()).get(game_id, ())}


def without_doubtful(verdicts: dict, game_id: str, offsets: dict) -> dict:
    """``{(seg, f): ...}`` without those frames, for scores. ``swipe_answers`` writes the list."""
    out = doubtful_frames(game_id)
    left = {
        k: v
        for k, v in verdicts.items()
        if k[0] not in offsets or offsets[k[0]] + k[1] not in out
    }
    if len(left) < len(verdicts):
        print(f"{game_id}: {len(verdicts) - len(left)} doubtful marks are not scored")
    return left


def verdict_tuples(rows: dict) -> dict[tuple[str, int], tuple[str, tuple | None, dict]]:
    """The shared reader's ``{(seg, f): row}`` as ``{(seg, f): (action, (x, y) or None, row)}``."""
    return {
        k: (
            r["a"],
            (float(r["p"][0]), float(r["p"][1])) if r["a"] == "ball" else None,
            r,
        )
        for k, r in rows.items()
    }


def active_ranges(gj: dict) -> list[tuple[int, int]]:
    """Global-frame ranges of the two halves, from the game's human-checked phases. A game with
    no phases is refused: warm-up, halftime and post-game frames have no single game ball."""
    from training.data_prep.game_sidecars import active_play_ranges  # noqa: PLC0415

    ranges = active_play_ranges(gj["segments"], gj.get("game_state"))
    if not ranges:
        raise SystemExit(
            f"refused: {gj.get('game_id')} has no game phases (game_state); mark them in the "
            "phase editor or run the phase detector first"
        )
    return ranges


def keep_active(verdicts: dict, offs: dict, ranges) -> dict:
    """The verdicts whose frame lies inside one of the halves."""
    return {
        k: v
        for k, v in verdicts.items()
        if k[0] in offs and in_ranges(offs[k[0]] + k[1], ranges)
    }


def in_ranges(t: int, ranges) -> bool:
    return any(a <= t < b for a, b in ranges)


def dense_clips(verdicts, max_gap: int = MAX_GAP, min_labels: int = MIN_LABELS):
    """``[{"seg", "labels": [(f, x, y), ...]}]``: runs of >= min_labels human ball labels in one
    segment with consecutive labels at most max_gap frames apart, ordered by (seg, first f)."""
    by_seg: dict[str, list] = {}
    for (seg, f), (a, p, _) in verdicts.items():
        if a == "ball":
            by_seg.setdefault(seg, []).append((f, p[0], p[1]))
    clips = []
    for seg in sorted(by_seg):
        labels = sorted(by_seg[seg])
        run = [labels[0]]
        for lab in labels[1:]:
            if lab[0] - run[-1][0] <= max_gap:
                run.append(lab)
                continue
            if len(run) >= min_labels:
                clips.append({"seg": seg, "labels": run})
            run = [lab]
        if len(run) >= min_labels:
            clips.append({"seg": seg, "labels": run})
    return clips


def interpolate(labels) -> dict[int, tuple[float, float, str]]:
    """``{f: (x, y, "human" | "interp")}`` for every frame from the first to the last label."""
    out = {}
    for (f0, x0, y0), (f1, x1, y1) in zip(labels, labels[1:], strict=False):
        for f in range(f0, f1):
            u = (f - f0) / (f1 - f0)
            out[f] = (
                x0 + u * (x1 - x0),
                y0 + u * (y1 - y0),
                "human" if f == f0 else "interp",
            )
    f, x, y = labels[-1]
    out[f] = (x, y, "human")
    return out


# ---------------------------------------------------------------- geometry


def store_window(cx: float, cy: float, w: int, h: int, store: int) -> tuple[int, int]:
    """Top-left of a store x store window centred on (cx, cy), kept inside the frame."""
    x0 = int(round(cx - store / 2))
    y0 = int(round(cy - store / 2))
    return min(max(0, x0), w - store), min(max(0, y0), h - store)


def negative_window(
    rng, polygon, avoid, w: int, h: int, store: int, margin: int, tries: int = 400
):
    """A store window centred on a random point inside the field polygon that holds none of the
    ``avoid`` points, with ``margin`` px to spare. None when no such window is found."""
    poly = np.asarray(polygon, np.float32)
    xmin, ymin = poly.min(0)
    xmax, ymax = poly.max(0)
    for _ in range(tries):
        cx, cy = rng.uniform(xmin, xmax), rng.uniform(ymin, ymax)
        if cv2.pointPolygonTest(poly, (float(cx), float(cy)), False) < 0:
            continue
        x0, y0 = store_window(cx, cy, w, h, store)
        if all(
            not (
                x0 - margin <= px < x0 + store + margin
                and y0 - margin <= py < y0 + store + margin
            )
            for px, py in avoid
        ):
            return x0, y0
    return None


def depth_band(y: float, polygon) -> str:
    """far / middle / near by the label's height within the field polygon's vertical extent."""
    ys = np.asarray(polygon, float)[:, 1]
    u = (y - ys.min()) / max(1.0, ys.max() - ys.min())
    return "far" if u < 1 / 3 else ("middle" if u < 2 / 3 else "near")


def crop_origin(rng, ball, store: int, crop: int, margin: int = 8) -> tuple[int, int]:
    """Top-left of a crop x crop window inside the stored window, uniform over the positions that
    keep the ball (store px, or None) at least ``margin`` px inside the crop."""
    if ball is None:
        return int(rng.integers(0, store - crop + 1)), int(
            rng.integers(0, store - crop + 1)
        )
    out = []
    for b in ball:
        lo = max(0, int(np.ceil(b - (crop - margin))))
        hi = min(store - crop, int(np.floor(b - margin)))
        if lo > hi:  # ball too near the stored edge for the margin: nearest fit
            lo = hi = min(max(0, int(round(b - crop / 2))), store - crop)
        out.append(int(rng.integers(lo, hi + 1)))
    return out[0], out[1]


SHRINKS = (1.0, 1.5, 2.0)


def crop_sides(diameters, crop: int, ball_px: float) -> np.ndarray:
    """Source px a crop covers where the ball should be ``diameters`` px wide: 1, 1.5 or 2 times
    ``crop``, whichever brings the ball nearest ``ball_px`` once the crop is shrunk to ``crop``.
    Never enlarged. Training and searching both size their crops here."""
    ratio = np.nan_to_num(np.asarray(diameters, float) / ball_px, nan=1.0)
    ratio = np.clip(ratio, SHRINKS[0], SHRINKS[-1])
    return (np.round(ratio * 2) / 2 * crop).astype(int)


def shrink(img: np.ndarray, crop: int) -> np.ndarray:
    """A square source crop at the model's input size."""
    if img.shape[0] == crop:
        return img
    # area averaging when shrinking; only the scale augmentation ever enlarges
    how = cv2.INTER_AREA if img.shape[0] > crop else cv2.INTER_LINEAR
    return cv2.resize(img, (crop, crop), interpolation=how)


def frame_offsets(each_side: int, step: int, radius: int) -> list[int]:
    offs = [k * step for k in range(-each_side, each_side + 1)]
    if each_side < 0 or step < 1 or max(abs(o) for o in offs) > radius:
        raise SystemExit(
            f"refused: {each_side} frames each side at step {step} needs radius "
            f"{each_side * step}, the dataset stores {radius}"
        )
    return offs


# ---------------------------------------------------------------- model inputs and targets


def n_channels(each_side: int, diff: bool, colour_all: bool, pos: bool) -> int:
    per = (3 if colour_all else 1) + (1 if diff else 0)
    return 3 + 2 * each_side * per + (2 if pos else 0)


# Image tricks, screened one at a time (PLAN.md, "Screening"). ``--aug`` tricks vary the training
# crops only; ``--pre`` filters are part of the model's input, so training and scoring both apply them.
# "scale" is drawn where the crop is cut (``train.Crops``), not here.
AUGMENTS = ("noise", "blur", "motion", "gamma", "jpeg", "scale", "light")
SCALE = (0.93, 1.07)  # source px per crop px, times the ordinary crop side
PREPROCESS = ("sharpen", "clahe", "denoise")


def augment_frames(crops: dict, names, rng) -> dict:
    """``{offset: BGR uint8}`` with the named random degradations: one draw per sample, the same on
    every frame except sensor noise, which is independent per frame."""
    for name in names:
        if name == "scale":  # applied where the crop is cut
            continue
        if name == "noise":
            sigma = rng.uniform(0, 8)
            crops = {
                o: np.clip(f + rng.normal(0, sigma, f.shape), 0, 255).astype(np.uint8)
                for o, f in crops.items()
            }
        elif name == "blur":
            sigma = rng.uniform(0.1, 1.2)
            crops = {o: cv2.GaussianBlur(f, (0, 0), sigma) for o, f in crops.items()}
        elif name == "motion":
            size = int(rng.choice([1, 3, 5, 7, 9]))  # 1: none
            if size > 1:
                kernel = np.zeros((size, size), np.float32)
                kernel[size // 2] = 1.0 / size
                turn = cv2.getRotationMatrix2D(
                    (size // 2, size // 2), rng.uniform(0, 180), 1.0
                )
                kernel = cv2.warpAffine(kernel, turn, (size, size))
                kernel /= kernel.sum()
                crops = {o: cv2.filter2D(f, -1, kernel) for o, f in crops.items()}
        elif name == "gamma":
            table = ((np.arange(256) / 255.0) ** rng.uniform(0.7, 1.4) * 255).astype(
                np.uint8
            )
            crops = {o: cv2.LUT(f, table) for o, f in crops.items()}
        elif name == "light":
            # one gamma, contrast and hue draw for all frames, so differences show motion only
            gamma, contrast = rng.uniform(0.8, 1.25), rng.uniform(0.85, 1.15)
            hue = int(rng.integers(-4, 5))  # OpenCV hue units of 2 degrees
            level = (np.arange(256) / 255.0) ** gamma * 255
            table = np.clip((level - 128) * contrast + 128, 0, 255).astype(np.uint8)
            turned = {}
            for o, f in crops.items():
                hsv = cv2.cvtColor(np.ascontiguousarray(f), cv2.COLOR_BGR2HSV)
                hsv[..., 0] = (hsv[..., 0].astype(np.int16) + hue) % 180
                turned[o] = cv2.LUT(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR), table)
            crops = turned
        elif name == "jpeg":
            params = [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(40, 91))]
            crops = {
                o: cv2.imdecode(cv2.imencode(".jpg", f, params)[1], cv2.IMREAD_COLOR)
                for o, f in crops.items()
            }
        else:
            raise SystemExit(f"refused: unknown augmentation {name!r}")
    return crops


def preprocess(img: np.ndarray, names) -> np.ndarray:
    """One BGR uint8 frame through the named input filters, in the order given."""
    for name in names:
        if name == "sharpen":
            soft = cv2.GaussianBlur(img, (0, 0), 1.5)
            img = cv2.addWeighted(img, 2.0, soft, -1.0, 0)
        elif name == "clahe":
            lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
            lab[..., 0] = clahe.apply(lab[..., 0])
            img = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        elif name == "denoise":
            img = cv2.bilateralFilter(img, 5, 20, 3)
        else:
            raise SystemExit(f"refused: unknown input filter {name!r}")
    return img


def channel_groups(spec: dict) -> dict[str, list[int]]:
    """Which input channels each switchable group occupies, in ``build_input``'s order. The colour
    image of t (channels 0-2) is always on."""
    offs = [o for o in spec["offsets"] if o != 0]
    per = (3 if spec["colour_all"] else 1) + (1 if spec["diff"] else 0)
    groups, at = {}, 3
    if offs:
        groups["motion"] = list(range(at, at + len(offs) * per))
        at += len(offs) * per
    if spec["pos"]:
        groups["position"] = [at, at + 1]
        at += 2
    for name in spec.get("extra", []):
        groups[name] = [at]
        at += 1
    return groups


# Channels that make the ball stand out (filter_study.py): white things, small bright things, and
# white things that moved. Each is one plane scaled to roughly [-2, 2].
MARKS = ("whiteness", "tophat", "whitemoving")
EXTRA = PREPROCESS + MARKS


def _grey(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)


def _white(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
    return hsv[..., 2] * (1 - hsv[..., 1] / 255)


def extra_plane(crops: dict, name: str) -> np.ndarray:
    """One added channel for frame t. ``whitemoving`` needs other frames: what differs from
    every one of them, weighted by how white it is."""
    t = crops[0]
    if name in PREPROCESS:
        return (_grey(preprocess(t, [name])) / 255.0 - 0.5) * 4.0
    if name == "whiteness":
        return (_white(t) / 255.0 - 0.5) * 4.0
    if name == "tophat":
        disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
        grey = cv2.cvtColor(t, cv2.COLOR_BGR2GRAY)
        return cv2.morphologyEx(grey, cv2.MORPH_TOPHAT, disc).astype(np.float32) / 64.0
    if name == "whitemoving":
        others = [f for o, f in crops.items() if o != 0]
        if not others:
            raise SystemExit("refused: whitemoving needs frames besides t")
        change = np.min([np.abs(_grey(t) - _grey(f)) for f in others], axis=0)
        return change * _white(t) / 255.0 / 32.0
    raise SystemExit(f"refused: unknown extra channel {name!r}")


def add_extra_channels(x: np.ndarray, crops: dict, names) -> np.ndarray:
    """``build_input``'s C x H x W plus one plane per named extra channel."""
    more = [extra_plane(crops, n) for n in names]
    return np.concatenate([x, np.stack(more)], axis=0) if more else x


_LEVELS = (np.arange(256, dtype=np.float32) / 255.0 - 0.5) * 4.0


def build_strip_input(views: dict[int, np.ndarray], offsets, out=None) -> np.ndarray:
    """``build_input`` with ``diff`` and without ``colour_all`` or ``pos``, for large pictures: one table
    look-up per channel. ``out`` is an earlier answer of the same size to write over; new memory for every
    picture costs more than the arithmetic."""
    others = [o for o in offsets if o != 0]
    shape = (3 + 2 * len(others), *views[0].shape[:2])
    x = out if out is not None and out.shape == shape else np.empty(shape, np.float32)
    for k in range(3):  # RGB from BGR
        cv2.LUT(cv2.extractChannel(views[0], 2 - k), _LEVELS, dst=x[k])
    now = cv2.LUT(cv2.cvtColor(views[0], cv2.COLOR_BGR2GRAY), _LEVELS)
    for i, o in enumerate(others):
        grey = x[3 + 2 * i]
        cv2.LUT(cv2.cvtColor(views[o], cv2.COLOR_BGR2GRAY), _LEVELS, dst=grey)
        cv2.subtract(grey, now, dst=x[4 + 2 * i])
    return x


def place_planes(x0, y0, fw, fh, ww, hh) -> np.ndarray:
    """The panorama x and y of every pixel of a crop, scaled to [-1, 1]."""
    out = np.empty((2, hh, ww), np.float32)
    out[0] = ((x0 + np.arange(ww, dtype=np.float32) + 0.5) / fw * 2 - 1)[None, :]
    out[1] = ((y0 + np.arange(hh, dtype=np.float32) + 0.5) / fh * 2 - 1)[:, None]
    return out


def build_input(
    crops: dict[int, np.ndarray],
    offsets: list[int],
    diff: bool,
    colour_all: bool,
    pos: tuple[int, int, int, int] | None,
) -> np.ndarray:
    """``crops``: {offset: HxWx3 BGR uint8} -> float32 C x H x W.

    Channels: RGB of t; per other frame its grey (or RGB with ``colour_all``) and, with ``diff``,
    grey(frame) - grey(t); with ``pos`` = (x0, y0, frame_w, frame_h) of the crop in source px, the
    panorama x and y of each pixel (scaled to [-1, 1]). A mirrored crop passes the mirrored x0
    (``frame_w - x0 - crop``) so the x channel mirrors with it."""
    t = crops[0]
    hh, ww = t.shape[:2]
    others = [o for o in offsets if o != 0]
    per_frame = (3 if colour_all else 1) + (1 if diff else 0)
    n = 3 + per_frame * len(others) + (2 if pos is not None else 0)
    # written plane by plane into the final layout: no stacking or transposing afterwards
    x = np.empty((n, hh, ww), np.float32)

    def colour(at: int, img: np.ndarray) -> None:
        for k in range(3):  # RGB from BGR
            x[at + k] = (img[..., 2 - k].astype(np.float32) / 255.0 - 0.5) * 4.0

    grey_t = cv2.cvtColor(t, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    colour(0, t)
    i = 3
    for o in others:
        c = crops[o]
        g = cv2.cvtColor(c, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
        if colour_all:
            colour(i, c)
            i += 3
        else:
            x[i] = (g - 0.5) * 4.0
            i += 1
        if diff:
            x[i] = (g - grey_t) * 4.0
            i += 1
    if pos is not None:
        x0, y0, fw, fh = pos
        x[i : i + 2] = place_planes(x0, y0, fw, fh, ww, hh)
    return x


def heat_target(ball, crop: int, sigma: float = 1.0):
    """(heat [n, n], offset [2, n, n], mask [n, n]) for a ball at crop px (x, y), or None."""
    n = crop // STRIDE
    heat = np.zeros((n, n), np.float32)
    off = np.zeros((2, n, n), np.float32)
    mask = np.zeros((n, n), np.float32)
    if ball is None:
        return heat, off, mask
    cx, cy = int(ball[0] // STRIDE), int(ball[1] // STRIDE)
    if not (0 <= cx < n and 0 <= cy < n):
        return heat, off, mask
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
    heat = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * sigma * sigma)).astype(
        np.float32
    )
    off[:, cy, cx] = (ball[0] / STRIDE - cx - 0.5, ball[1] / STRIDE - cy - 0.5)
    mask[cy, cx] = 1.0
    return heat, off, mask


def taught_cells(taught, ignore, origin, crop: int) -> np.ndarray:
    """[n, n]: 1 on the heat cells that training may judge, 0 where nobody has looked.

    ``taught`` is the one box a person checked (x0, y0, x1, y1), or None for the whole crop;
    ``ignore`` holds circles (x, y, radius) around spare balls. Both in stored-window px."""
    n = crop // STRIDE
    yy, xx = (np.mgrid[0:n, 0:n] + 0.5) * STRIDE
    xx, yy = xx + origin[0], yy + origin[1]
    use = np.ones((n, n), bool)
    if taught is not None:
        x0, y0, x1, y1 = taught
        use &= (x0 <= xx) & (xx < x1) & (y0 <= yy) & (yy < y1)
    for x, y, r in ignore or ():
        use &= np.hypot(xx - x, yy - y) > r
    return use.astype(np.float32)


def decode_top(heat: np.ndarray, off: np.ndarray) -> tuple[float, float, float]:
    """Best cell of one crop's heat (sigmoid, [n, n]) -> (x, y, score) in crop px."""
    i = int(np.argmax(heat))
    cy, cx = divmod(i, heat.shape[1])
    return (
        float((cx + 0.5 + off[0, cy, cx]) * STRIDE),
        float((cy + 0.5 + off[1, cy, cx]) * STRIDE),
        float(heat[cy, cx]),
    )


# ---------------------------------------------------------------- scoring


def score_predictions(preds, items, thresholds=(0.3, 0.5)) -> dict:
    """``preds``: per item (x, y, score, present) in crop px; ``items``: dicts with ``ball_crop``
    (crop px or None) and ``band``. Share of balls whose best peak is within 15 / 50 px (any score
    and at score >= each threshold), by depth band; share of empty crops with a find >= threshold."""
    pos = [(p, it) for p, it in zip(preds, items, strict=True) if it["ball_crop"]]
    neg = [p for p, it in zip(preds, items, strict=True) if not it["ball_crop"]]

    def shares(sel):
        if not sel:
            return {"n": 0}
        d = np.asarray(
            [
                np.hypot(p[0] - it["ball_crop"][0], p[1] - it["ball_crop"][1])
                for p, it in sel
            ]
        )
        s = np.asarray([p[2] for p, _ in sel])
        out = {"n": len(sel), "median_px": float(np.median(d))}
        for r in (15, 50):
            out[f"within_{r}"] = float((d <= r).mean())
            for th in thresholds:
                out[f"within_{r}_at_{th}"] = float(((d <= r) & (s >= th)).mean())
        return out

    res = {"positives": shares(pos)}
    for band in ("far", "middle", "near"):
        res[band] = shares([(p, it) for p, it in pos if it["band"] == band])
    res["empty_crops"] = {"n": len(neg)}
    for th in thresholds:
        res["empty_crops"][f"false_find_at_{th}"] = (
            float(np.mean([p[3] >= th for p in neg])) if neg else None
        )
    return res


# ---------------------------------------------------------------- provenance


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def copy_checked(source: Path, to: Path) -> Path:
    """A copy with the SHA-256 of its original. The size is not enough: a copy that was cut short can have it."""

    def digest(path):
        with path.open("rb") as f:
            return hashlib.file_digest(f, "sha256").hexdigest()

    shutil.copyfile(source, to)
    with ThreadPoolExecutor(2) as pool:
        if len(set(pool.map(digest, (source, to)))) != 1:
            raise SystemExit(f"refused: the copy of {source.name} differs from it")
    return to


def code_hashes() -> dict[str, str]:
    here = Path(__file__).resolve().parent
    return {p.name: sha256_bytes(p.read_bytes()) for p in sorted(here.glob("*.py"))}


def git_sha() -> str:
    here = Path(__file__).resolve().parent
    try:
        sha = subprocess.check_output(
            ["git", "-C", str(here), "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        dirty = subprocess.check_output(
            ["git", "-C", str(here), "status", "--porcelain", "--", "."], text=True
        ).strip()
        return sha + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown (no git); see code_sha256"
