"""The tortoise and hare loop on labelled stretches of unseen games.

The hare runs on every frame, on a crop placed where its own last answers say the ball should be.
When it has lost the ball, the tortoise (the full-field detector) searches the whole frame and
restarts it, and the hare then works backwards through the frames it missed. Scored at the
labelled frames only, against the person's positions.
"""

import argparse
import collections
import json
import shutil
from pathlib import Path

import cv2
import numpy as np

from training.experiments.hare.common import (
    add_extra_channels,
    build_input,
    decode_top,
    human_verdicts,
    preprocess,
    refuse_role,
)

MAIN = "w10"  # the version the owner asked for
TRACK_SPEED_PX = 2.0  # px per frame the hare's ball must travel to count as moving
TRACK_FRAMES = 15  # frames of that, 0.75 s, before it is the game ball
RETURN_PX = 500.0  # a ball comes back into play within about this of where it left
CENTRE_BOOST = 1.0  # a ball at the very middle counts twice
GAME_BALL_CENTRE = 0.8  # `centre` value from which a ball has passed through the middle
MOTION_LEVEL = 15  # grey levels a pixel must change by
MOTION_SHARE = (
    0.10  # share of the patch that must change (to be set from the logged shares)
)
MINED_SPOT_PX = 60  # claims this close are the same spot
MINED_PER_SPOT = 5  # kept per spot and game
MINED_PER_GAME = 150
MATCH_PX = 6.0  # the smallest tolerance, px
# The rule: a frame the hare cannot find is skipped; after `patience` frames in a row without
# the ball the full-field detector looks. 10 frames is half a second at 20 fps.
VARIANTS = {
    # wait this many frames without the ball before the tortoise looks (20 frames = 1 s), then
    # go back over up to `back` frames with the hare
    "w10": {"patience": 10},
    "w20": {"patience": 20},
    "w40": {"patience": 40},
    "w60": {"patience": 60},
    "w40_back80": {"patience": 40, "back": 80},
    "w60_back120": {"patience": 60, "back": 120},
    "w20_game_ball": {"patience": 20, "pick": "game_ball"},
    "w40_game_ball": {"patience": 40, "pick": "game_ball"},
}


class Follower:
    """The loop over frames. ``hare(t, centre) -> (x, y, score)`` looks at the crop around
    ``centre`` on frame ``t``; ``tortoise(t) -> [(x, y, score, moving)]`` searches all of frame
    ``t`` and lists every candidate (``moving`` is None when it cannot be told). Both answer in
    frame px. ``pick="centre"``: the nearer a candidate is to the middle of the field the more
    its score counts, and a ball that has passed through the middle is the game ball from then
    on: the candidate nearest to where it was wins. ``pick="game_ball"`` adds to that: a ball the
    hare has followed while it moved is the game ball too, so it stays the game ball when it stops
    (in a goal, out of play), and then a candidate counts for more near where it was last seen
    (it comes back into play from roughly there) or near the middle (a restart). ``pick="context"``: a ball that has just been moving beats one that has not, and
    when the loop had a ball before, the candidate nearest to where it was wins."""

    def __init__(
        self,
        hare,
        tortoise,
        accept=0.3,
        patience=5,
        back=40,
        reach=120.0,
        check=0,
        pick="score",
        centre=None,
    ):
        self.hare, self.tortoise = hare, tortoise
        self.pick = pick
        self.centre = centre  # (x, y) -> 1 at the middle of the field, falling to 0
        self.game_ball = (
            False  # the ball has passed through the middle, or been followed moving
        )
        self.moved = 0  # frames the hare has followed this ball while it moved
        self.accept, self.patience, self.back, self.reach = (
            accept,
            patience,
            back,
            reach,
        )
        self.check = (
            check  # frames between the tortoise looks while the hare is content
        )
        self.pos = None
        self.vel = np.zeros(2)
        self.lost = 0
        self.since_tortoise = patience
        self.out: dict[int, tuple] = {}  # t -> (x, y, source)
        self.tortoise_calls = 0

    def _boosted(self, x, y, score) -> float:
        if self.pick not in ("centre", "game_ball") or self.centre is None:
            return score
        prior = self.centre(x, y)
        if self.pick == "game_ball" and self.game_ball and self.pos is not None:
            gone = np.hypot(x - self.pos[0], y - self.pos[1])
            prior = max(prior, float(np.exp(-((gone / RETURN_PX) ** 2))))
        return score * (1.0 + CENTRE_BOOST * prior)

    def _choose(self, t: int):
        """The tortoise's answer for frame ``t`` as one ``(x, y, score)``, or None."""
        cands = self.tortoise(t) or []
        pool = [c for c in cands if self._boosted(c[0], c[1], c[2]) >= self.accept]
        if not pool:
            return None
        if self.pick == "game_ball":
            return tuple(max(pool, key=lambda c: self._boosted(c[0], c[1], c[2]))[:3])
        if self.pick == "centre":
            if self.game_ball and self.pos is not None:
                here = self.pos
                return tuple(
                    min(pool, key=lambda c: np.hypot(c[0] - here[0], c[1] - here[1]))[
                        :3
                    ]
                )
            return tuple(max(pool, key=lambda c: self._boosted(c[0], c[1], c[2]))[:3])
        if self.pick == "context":
            pool = [
                c for c in pool if c[3] is not None and c[3] >= MOTION_SHARE
            ] or pool
            if self.pos is not None:
                here = self.pos
                return tuple(
                    min(pool, key=lambda c: np.hypot(c[0] - here[0], c[1] - here[1]))[
                        :3
                    ]
                )
        return tuple(max(pool, key=lambda c: c[2])[:3])

    def _near(self, found, centre) -> bool:
        return (
            self._boosted(found[0], found[1], found[2]) >= self.accept
            and np.hypot(*(found[:2] - centre)) <= self.reach
        )

    def _passed_through_the_middle(self):
        if self.centre is not None and self.pos is not None:
            if self.centre(self.pos[0], self.pos[1]) >= GAME_BALL_CENTRE:
                self.game_ball = True

    def step(self, t: int):
        self._passed_through_the_middle()
        self.since_tortoise += 1
        if self.check and self.since_tortoise >= self.check and self.pos is not None:
            if self._second_opinion(t):
                return
        if self.pos is not None and self.lost < self.patience:
            centre = self.pos + self.vel * (self.lost + 1)
            found = self.hare(t, centre)  # None when a frame is missing
            if found is not None and self._near(np.asarray(found, float), centre):
                found = np.asarray(found, float)
                step_px = np.hypot(*(found[:2] - self.pos)) / (self.lost + 1)
                if self.pick == "game_ball" and step_px >= TRACK_SPEED_PX:
                    self.moved += 1
                    if self.moved >= TRACK_FRAMES:
                        self.game_ball = True
                self.vel = 0.5 * self.vel + 0.5 * (found[:2] - self.pos) / (
                    self.lost + 1
                )
                self.pos, self.lost = found[:2], 0
                self.out[t] = (*found[:2], "hare")
                return
            self.lost += 1
            if self.lost < self.patience:
                return
        # lost, or never had it
        if self.since_tortoise < self.patience:
            return
        self.since_tortoise = 0
        self.tortoise_calls += 1
        found = self._choose(t)
        if found is None:
            return
        self.pos, self.vel, self.lost = np.asarray(found[:2], float), np.zeros(2), 0
        self.out[t] = (*self.pos, "tortoise")
        self._look_back(t)

    def _second_opinion(self, t: int) -> bool:
        """The tortoise looks while the hare thinks it has the ball. A confident answer somewhere
        else takes over, and the frames since the last look are gone over again from there."""
        self.since_tortoise = 0
        self.tortoise_calls += 1
        found = self._choose(t)
        if found is None or found[2] < 0.6:
            return False
        if np.hypot(found[0] - self.pos[0], found[1] - self.pos[1]) <= self.reach / 2:
            return False
        self.pos, self.vel, self.lost = np.asarray(found[:2], float), np.zeros(2), 0
        self.out[t] = (*self.pos, "tortoise")
        self._look_back(t, redo=self.check)
        return True

    def _look_back(self, t: int, redo: int = 0):
        centre, misses = self.pos, 0
        for s in range(t - 1, max(t - self.back, 0) - 1, -1):
            if s in self.out and t - s > redo:
                break
            found = self.hare(s, centre)
            if found is None:  # the frame is no longer held
                break
            found = np.asarray(found, float)
            if self._near(found, centre):
                centre, misses = found[:2], 0
                self.out[s] = (*found[:2], "back")
            else:
                misses += 1
                if misses >= self.patience:
                    break


def stretches(labels, gap: int, min_len: int):
    """``[(start, end)]`` frame ranges where labelled balls are at most ``gap`` apart."""
    out, start, last = [], None, None
    for t in sorted(labels):
        if start is None or t - last > gap:
            if start is not None and last - start >= min_len:
                out.append((start, last))
            start = t
        last = t
    if start is not None and last - start >= min_len:
        out.append((start, last))
    return out


class FrameStore:
    """The recent frames of a stretch. The newest ``raw`` are held as they are; older ones, up
    to ``keep``, as high-quality JPEGs, so a long wait and look-back fit in memory (an 8K frame is
    about 50 MB raw and about 1.5 MB compressed). Reading a compressed frame decodes it."""

    def __init__(self, keep: int, raw: int = 12, cache: int = 12):
        self.keep, self.raw, self.cache_size = keep, raw, cache
        self._raw = collections.OrderedDict()
        self._jpg: dict[int, bytes] = {}
        self._decoded = collections.OrderedDict()

    def add(self, t, img):
        self._raw[t] = img
        while len(self._raw) > self.raw:
            old, im = self._raw.popitem(last=False)
            ok, buf = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 95])
            if ok:
                self._jpg[old] = buf.tobytes()
        for old in [k for k in self._jpg if k < t - self.keep]:
            del self._jpg[old]
            self._decoded.pop(old, None)

    def __contains__(self, t):
        return t in self._raw or t in self._jpg

    def __getitem__(self, t):
        if t in self._raw:
            return self._raw[t]
        if t in self._decoded:
            self._decoded.move_to_end(t)
            return self._decoded[t]
        img = cv2.imdecode(np.frombuffer(self._jpg[t], np.uint8), cv2.IMREAD_COLOR)
        self._decoded[t] = img
        while len(self._decoded) > self.cache_size:
            self._decoded.popitem(last=False)
        return img

    def values(self):
        return iter(self._raw.values())

    def clear(self):
        self._raw.clear()
        self._jpg.clear()
        self._decoded.clear()


class HareModel:
    def __init__(self, run: Path, session, keep: int):
        self.spec = json.loads((run / "manifest.json").read_bytes())["input"]
        self.session = session
        self.frames = FrameStore(keep)
        self.keep = keep

    def add(self, t, img):
        self.frames.add(t, img)

    def moving(self, t, x, y, lag: int = 8, half: int = 12):
        """The share of the patch around (x, y) that changed over the last ``lag`` frames; None
        when the earlier frame is no longer held. The camera does not move, so a change is motion.
        Recorded as a number so the threshold can be set from the candidates' own record."""
        if t not in self.frames or t - lag not in self.frames:
            return None
        now, before = self.frames[t], self.frames[t - lag]
        h, w = now.shape[:2]
        x0, y0 = (
            int(np.clip(x - half, 0, w - 2 * half)),
            int(np.clip(y - half, 0, h - 2 * half)),
        )
        a = now[y0 : y0 + 2 * half, x0 : x0 + 2 * half].astype(np.int16)
        b = before[y0 : y0 + 2 * half, x0 : x0 + 2 * half].astype(np.int16)
        changed = np.abs(a - b).max(axis=-1) > MOTION_LEVEL
        return float(changed.mean())

    def __call__(self, t, centre):
        sp = self.spec
        if any(t + o not in self.frames for o in sp["offsets"]):
            return None
        c = sp["crop"]
        h, w = self.frames[t].shape[:2]
        x0 = int(np.clip(round(float(centre[0])) - c // 2, 0, w - c))
        y0 = int(np.clip(round(float(centre[1])) - c // 2, 0, h - c))
        crops = {
            o: preprocess(
                np.ascontiguousarray(self.frames[t + o][y0 : y0 + c, x0 : x0 + c]),
                sp.get("pre", []),
            )
            for o in sp["offsets"]
        }
        x = build_input(
            crops,
            sp["offsets"],
            sp["diff"],
            sp["colour_all"],
            (x0, y0, w, h) if sp["pos"] else None,
        )
        x = add_extra_channels(x, crops, sp.get("extra", []))
        heat, off = self.session.run(["heat", "offset"], {"crops": x[None]})
        px, py, score = decode_top(heat[0, 0], off[0])
        return (x0 + px, y0 + py, score)


def centre_prior(geo, spread: float = 0.3):
    """``(x, y) -> 1`` at the middle of the field, falling to 0 with the distance in metres
    (``spread`` is the fraction of the field's length at which it has fallen to 1/e)."""
    if not geo.valid:
        return lambda x, y: 0.0
    length, width = geo.field_length_m, geo.field_width_m

    def prior(x, y):
        X, Y = geo.image_to_world(np.array([[x, y]], float))[0]
        d = np.hypot(X - length / 2, Y - width / 2)
        return float(np.exp(-((d / (spread * length)) ** 2)))

    return prior


def run_clip(
    game_dir,
    gj,
    clip,
    labels,
    hare_model,
    detector,
    stage: Path,
    empties=(),
    claims=None,
    centre=None,
):
    """One stretch: the loop's answers, and the tortoise alone at the labelled frames."""
    from training.data_prep.segment_decode import (  # noqa: PLC0415
        iter_frames_from_segments,
    )
    from video_grouper.inference.ball_detector import DetectorFrame  # noqa: PLC0415

    start, end = clip
    segs = sorted(gj["segments"], key=lambda s: int(s["global_offset"]))
    for s in segs:
        first, n = int(s["global_offset"]), int(s["frames"])
        if first <= end + 2 and first + n > start - 2:
            local = stage / f"{s['seg']}.mp4"
            if not local.exists():
                shutil.copy2(game_dir / local.name, local)
    offsets = hare_model.spec["offsets"]
    ahead = max(offsets)
    hare_model.frames.clear()

    seen: dict[int, tuple | None] = {}

    def search(t):
        if t not in seen:
            seen[t] = look(t)
        return seen[t]

    def look(t):
        img = hare_model.frames[t]
        found = detector(img).detect(DetectorFrame(img, 0, 0.0))
        return [
            (
                float(c[0]),
                float(c[1]),
                float(c[2]),
                hare_model.moving(t, float(c[0]), float(c[1])),
            )
            for c in sorted(found, key=lambda c: -c[2])[:8]
        ]

    followers = {
        k: Follower(hare_model, search, centre=centre, **v) for k, v in VARIANTS.items()
    }
    alone = {}
    wanted = range(
        max(0, start - 10 + min(offsets)), end + ahead + 1
    )  # 10 back, for motion
    for t, img in iter_frames_from_segments(
        stage, segs, list(wanted), int(gj.get("video_rotation", 0) or 0)
    ):
        hare_model.add(t, img)
        now = t - ahead
        if now >= start and now in hare_model.frames:
            for f in followers.values():
                f.step(now)
            if now in labels:
                best = search(now)
                alone[now] = max(best, key=lambda c: c[2])[:3] if best else None
            if claims is not None and (now in labels or now in empties):
                got = followers[MAIN].out.get(now)
                if got is not None and got[2] in ("hare", "tortoise"):
                    away = now in empties or (
                        np.hypot(got[0] - labels[now][0], got[1] - labels[now][1]) > 30
                    )
                    if away:
                        claims.append(
                            ("empty" if now in empties else "other", now, got, img)
                        )
    return followers, alone, seen


def score_frame(t, clip, got, alone, label, diameter):
    tol = max(diameter, MATCH_PX)

    def hit(p):
        return p is not None and bool(np.hypot(p[0] - label[0], p[1] - label[1]) <= tol)

    return {
        "t": t,
        "clip": clip[0],
        "forward": got is not None and got[2] in ("hare", "tortoise") and hit(got),
        "with_back": hit(got),
        "answered": got is not None,
        "in_view": got is not None
        and bool(np.abs(np.subtract(got[:2], label)).max() <= 320),
        "tortoise_alone": hit(alone),
        "source": None if got is None else got[2],
        # found the labelled ball / claimed a ball somewhere else / claimed nothing
        "kind": "correct" if hit(got) else ("none" if got is None else "other"),
        "claim": None
        if got is None
        else [round(float(got[0]), 1), round(float(got[1]), 1)],
        "label": [round(float(label[0]), 1), round(float(label[1]), 1)],
        "tol": round(float(tol), 1),
        "length": clip[1] - clip[0] + 1,
    }


def framed_in_view(view, out, clip, labels, size):
    """The ball framer on the loop's positions (a frame with no answer is no information),
    scored the way the renderer applies it: is the labelled ball inside the rendered frame."""
    from training.cli.framer_measure import ball_in_frame  # noqa: PLC0415
    from video_grouper.inference.camera_planner import plan_camera  # noqa: PLC0415

    start, end = clip
    path = [(out[t][0], out[t][1]) if t in out else None for t in range(start, end + 1)]
    commands = plan_camera(path, src_w=size[0], src_h=size[1])
    rows = [
        {"frame": t, "action": "ball", "xy": labels[t]}
        for t in sorted(labels)
        if start <= t <= end
    ]
    return ball_in_frame(view, commands, start, rows)["rows"]


def write_mined(folder: Path, game_id: str, gj_bytes: bytes, rows: dict):
    """Every claim the loop made, in any version, that sat well away from the labelled ball:
    the dataset builder turns each into an empty sample on that spot."""
    from training.experiments.hare.common import sha256_bytes  # noqa: PLC0415

    seen, wrong = set(), []
    spots = collections.Counter()
    for variant_rows in rows.values():
        for r in sorted(variant_rows, key=lambda r: r["t"]):
            # only what the loop itself claimed going forwards: not frames it filled in
            # afterwards from a later find
            if r["kind"] != "other" or r["claim"] is None:
                continue
            if r["source"] not in ("hare", "tortoise"):
                continue
            gap = float(np.hypot(*np.subtract(r["claim"], r["label"])))
            key = (r["t"], round(r["claim"][0] / 20), round(r["claim"][1] / 20))
            spot = (
                round(r["claim"][0] / MINED_SPOT_PX),
                round(r["claim"][1] / MINED_SPOT_PX),
            )
            if gap > 4 * r["tol"] and key not in seen and spots[spot] < MINED_PER_SPOT:
                seen.add(key)
                spots[spot] += (
                    1  # a still ball claimed for hundreds of frames is one lesson
                )
                wrong.append({"t": r["t"], "x": r["claim"][0], "y": r["claim"][1]})
    if len(wrong) > MINED_PER_GAME:
        wrong = [
            wrong[i] for i in np.linspace(0, len(wrong) - 1, MINED_PER_GAME).astype(int)
        ]
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{game_id}.mined.json").write_text(
        json.dumps(
            {
                "schema": "hare_mined/1",
                "game": game_id,
                "game_json_sha256": sha256_bytes(gj_bytes),
                "empties": sorted(wrong, key=lambda w: w["t"]),
            }
        )
    )
    print(f"{game_id}: {len(wrong)} wrong claims kept for training", flush=True)


def save_claim(folder: Path, kind, t, got, img, size: int = 192):
    """A picture of what the loop claimed, centred on the claim, for looking at."""
    h, w = img.shape[:2]
    x0 = int(np.clip(round(got[0]) - size // 2, 0, w - size))
    y0 = int(np.clip(round(got[1]) - size // 2, 0, h - size))
    crop = np.ascontiguousarray(img[y0 : y0 + size, x0 : x0 + size])
    folder.mkdir(parents=True, exist_ok=True)
    name = f"{kind}_{t}_{int(got[0])}_{int(got[1])}_{got[2]}.jpg"
    cv2.imwrite(str(folder / name), crop[..., ::-1])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--games", required=True, help='JSON [{"game_id", "game_dir"}]')
    ap.add_argument("--run", required=True, help="a hare run folder")
    ap.add_argument("--weights", required=True, help="the full-field detector")
    ap.add_argument("--out", required=True)
    ap.add_argument("--stage", required=True)
    ap.add_argument("--gap", type=int, default=40)
    ap.add_argument("--min-len", type=int, default=100)
    ap.add_argument("--max-frames", type=int, default=12000, help="per game")
    ap.add_argument(
        "--keep",
        type=int,
        default=48,
        help="frames kept for the look-back: at least the longest wait plus look-back",
    )
    ap.add_argument(
        "--role",
        choices=("test", "train"),
        default="test",
        help="train: run the loop on training games to collect what it gets wrong",
    )
    ap.add_argument(
        "--mined-out", help="folder for the wrong claims, one file per game"
    )
    a = ap.parse_args(argv)
    import onnxruntime as ort  # noqa: PLC0415

    from video_grouper.inference.ball_detector import DetectorConfig  # noqa: PLC0415
    from video_grouper.inference.detr_detector import (  # noqa: PLC0415
        DetrBoxDetector,
    )
    from video_grouper.inference.world_geometry import (  # noqa: PLC0415
        build_field_geometry,
    )

    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    hare_session = ort.InferenceSession(
        str(Path(a.run) / "hare.onnx"), providers=providers
    )
    b_session = ort.InferenceSession(a.weights, providers=providers)
    if b_session.get_providers()[0] != "CUDAExecutionProvider":
        raise SystemExit("refused: the detector did not load on CUDA")
    games = json.loads(Path(a.games).read_bytes())
    for g in games:
        refuse_role(g["game_id"], a.role)
    stage = Path(a.stage)
    report = {}
    for g in games:
        game_dir = Path(g["game_dir"])
        gj_bytes = (game_dir / "game.json").read_bytes()
        gj = json.loads(gj_bytes)
        offs = {s["seg"]: int(s["global_offset"]) for s in gj["segments"]}
        verdicts = human_verdicts(
            (game_dir / "ball_labels.jsonl").read_text(encoding="utf-8").splitlines()
        )
        labels = {
            offs[seg] + f: xy
            for (seg, f), (action, xy, _) in verdicts.items()
            if action == "ball" and seg in offs
        }
        empties = {
            offs[seg] + f
            for (seg, f), (action, _, _) in verdicts.items()
            if action != "ball" and seg in offs
        }
        empty_rows = {k: [] for k in VARIANTS}
        searches: dict[int, list] = {}
        framed = {k: [] for k in VARIANTS}
        view = None
        clips, total = [], 0
        for start, end in stretches(labels, a.gap, a.min_len):
            if total >= a.max_frames:
                break
            end = min(end, start + a.max_frames - total)
            clips.append((start, end))
            total += end - start + 1
        polygon = np.asarray(gj["field_polygon"], np.float32)
        seg0 = gj["segments"][0]
        geo0 = build_field_geometry(
            np.asarray(polygon, float), image_size=(int(seg0["w"]), int(seg0["h"]))
        )
        centre = centre_prior(geo0)
        built = {}

        def detector(img, built=built, polygon=polygon):
            if not built:
                h, w = img.shape[:2]
                cfg = DetectorConfig(polygon=polygon, src_w=w, src_h=h)
                built["d"] = DetrBoxDetector(b_session, cfg)
            return built["d"]

        hare_model = HareModel(Path(a.run), hare_session, keep=a.keep)
        geo = None
        rows, frames = {k: [] for k in VARIANTS}, 0
        calls = dict.fromkeys(VARIANTS, 0)
        work = stage / g["game_id"]
        work.mkdir(parents=True, exist_ok=True)
        for clip in clips:
            claims = []
            fs, alone, looked = run_clip(
                game_dir,
                gj,
                clip,
                labels,
                hare_model,
                detector,
                work,
                empties,
                claims,
                centre,
            )
            searches.update(
                {
                    t: [
                        [
                            round(v, 1)
                            if v is not None and v is not True and v is not False
                            else v
                            for v in c
                        ]
                        for c in cands
                    ]
                    for t, cands in looked.items()
                    if cands is not None
                }
            )
            seen_kind = collections.Counter()
            for kind, t, got, img in claims:
                if seen_kind[kind] < 20:  # a handful per stretch is enough to look at
                    seen_kind[kind] += 1
                    save_claim(
                        Path(a.out).with_suffix("") / g["game_id"], kind, t, got, img
                    )
            if geo is None and hare_model.frames:
                h, w = next(iter(hare_model.frames.values())).shape[:2]
                geo = build_field_geometry(
                    np.asarray(polygon, float), image_size=(w, h)
                )
            if view is None and hare_model.frames:
                from training.cli.framer_measure import RenderedView  # noqa: PLC0415

                view = RenderedView(polygon, w, h)
            frames += clip[1] - clip[0] + 1
            for name, f in fs.items():
                calls[name] += f.tortoise_calls
                framed[name] += [
                    {
                        "t": r["frame"],
                        "in_frame": bool(r["in_frame"]),
                        "length": clip[1] - clip[0] + 1,
                    }
                    for r in framed_in_view(view, f.out, clip, labels, (w, h))
                ]
                for t in sorted(empties):
                    if clip[0] <= t <= clip[1]:
                        got = f.out.get(t)
                        empty_rows[name].append(
                            {
                                "t": t,
                                "claimed": got is not None,
                                "source": None if got is None else got[2],
                            }
                        )
                for t, b in alone.items():
                    d = float(geo.expected_ball_diameter_px(np.array([labels[t]]))[0])
                    rows[name].append(
                        score_frame(t, clip, f.out.get(t), b, labels[t], d)
                    )
        shutil.rmtree(work, ignore_errors=True)
        report[g["game_id"]] = {
            "stretches": clips,
            "frames": frames,
            "variants": {},
            "tortoise_candidates": searches,  # what B listed on every frame it searched
        }
        for name, r in rows.items():
            share = {
                k: round(float(np.mean([x[k] for x in r])), 3) if r else None
                for k in (
                    "forward",
                    "with_back",
                    "answered",
                    "in_view",
                    "tortoise_alone",
                )
            }
            by = {
                k: round(sum(x["kind"] == k for x in r) / len(r), 3) if r else None
                for k in ("correct", "other", "none")
            }
            e = empty_rows[name]
            by["claims_when_no_ball_visible"] = (
                round(sum(x["claimed"] for x in e) / len(e), 3) if e else None
            )
            by["no_ball_frames"] = len(e)
            for label, keep in (
                ("short", lambda x: x["length"] < 100),
                ("long", lambda x: x["length"] >= 100),
            ):
                sub = [x for x in r if keep(x)]
                by[f"correct_{label}"] = (
                    round(sum(x["kind"] == "correct" for x in sub) / len(sub), 3)
                    if sub
                    else None
                )
                by[f"labels_{label}"] = len(sub)
            fr = framed[name]
            by["ball_in_frame"] = (
                round(sum(x["in_frame"] for x in fr) / len(fr), 3) if fr else None
            )
            for label, keep in (
                ("short", lambda x: x["length"] < 100),
                ("long", lambda x: x["length"] >= 100),
            ):
                sub = [x for x in fr if keep(x)]
                by[f"ball_in_frame_{label}"] = (
                    round(sum(x["in_frame"] for x in sub) / len(sub), 3)
                    if sub
                    else None
                )
            share["breakdown"] = by
            report[g["game_id"]]["variants"][name] = {
                "labels": len(r),
                "empty_rows": e,
                "framed": fr,
                "tortoise_calls": calls[name],
                "shares": share,
                "rows": r,
            }
            print(
                f"{g['game_id']} {name}: {frames} frames, {len(r)} labels, "
                f"tortoise on {calls[name]} frames; {share}",
                flush=True,
            )
        Path(a.out).write_text(json.dumps(report))
        if a.mined_out:
            if a.role != "train":
                raise SystemExit(
                    "refused: wrong claims are collected on training games only"
                )
            write_mined(Path(a.mined_out), g["game_id"], gj_bytes, rows)


if __name__ == "__main__":
    main()
