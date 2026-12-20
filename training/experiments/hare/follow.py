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

import numpy as np

from training.experiments.hare.common import (
    add_extra_channels,
    build_input,
    decode_top,
    human_verdicts,
    preprocess,
    refuse_role,
)

MATCH_PX = 6.0  # the smallest tolerance, px


class Follower:
    """The loop over frames. ``hare(t, centre) -> (x, y, score)`` looks at the crop around
    ``centre`` on frame ``t``; ``tortoise(t) -> (x, y, score) | None`` searches all of frame
    ``t``. Both answer in frame px."""

    def __init__(self, hare, tortoise, accept=0.3, patience=5, back=40, reach=120.0):
        self.hare, self.tortoise = hare, tortoise
        self.accept, self.patience, self.back, self.reach = (
            accept,
            patience,
            back,
            reach,
        )
        self.pos = None
        self.vel = np.zeros(2)
        self.lost = 0
        self.since_tortoise = patience
        self.out: dict[int, tuple] = {}  # t -> (x, y, source)
        self.tortoise_calls = 0

    def _near(self, found, centre) -> bool:
        return found[2] >= self.accept and np.hypot(*(found[:2] - centre)) <= self.reach

    def step(self, t: int):
        self.since_tortoise += 1
        if self.pos is not None and self.lost < self.patience:
            centre = self.pos + self.vel * (self.lost + 1)
            found = self.hare(t, centre)  # None when a frame is missing
            if found is not None and self._near(np.asarray(found, float), centre):
                found = np.asarray(found, float)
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
        found = self.tortoise(t)
        if found is None or found[2] < self.accept:
            return
        self.pos, self.vel, self.lost = np.asarray(found[:2], float), np.zeros(2), 0
        self.out[t] = (*self.pos, "tortoise")
        self._look_back(t)

    def _look_back(self, t: int):
        centre, misses = self.pos, 0
        for s in range(t - 1, max(t - self.back, 0) - 1, -1):
            if s in self.out:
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


class HareModel:
    def __init__(self, run: Path, session, keep: int):
        self.spec = json.loads((run / "manifest.json").read_bytes())["input"]
        self.session = session
        self.frames = collections.OrderedDict()
        self.keep = keep

    def add(self, t, img):
        self.frames[t] = img
        while len(self.frames) > self.keep:
            self.frames.popitem(last=False)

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


def run_clip(game_dir, gj, clip, labels, hare_model, detector, stage: Path):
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

    def search(t):
        img = hare_model.frames[t]
        found = detector(img).detect(DetectorFrame(img, 0, 0.0))
        if not len(found):
            return None
        best = max(found, key=lambda c: c[2])
        return (float(best[0]), float(best[1]), float(best[2]))

    follower = Follower(hare_model, search)
    alone = {}
    wanted = range(max(0, start + min(offsets)), end + ahead + 1)
    for t, img in iter_frames_from_segments(
        stage, segs, list(wanted), int(gj.get("video_rotation", 0) or 0)
    ):
        hare_model.add(t, img)
        now = t - ahead
        if now >= start and now in hare_model.frames:
            follower.step(now)
            if now in labels:
                alone[now] = search(now)
    return follower, alone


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
        refuse_role(g["game_id"], "test")
    stage = Path(a.stage)
    report = {}
    for g in games:
        game_dir = Path(g["game_dir"])
        gj = json.loads((game_dir / "game.json").read_bytes())
        offs = {s["seg"]: int(s["global_offset"]) for s in gj["segments"]}
        verdicts = human_verdicts(
            (game_dir / "ball_labels.jsonl").read_text(encoding="utf-8").splitlines()
        )
        labels = {
            offs[seg] + f: xy
            for (seg, f), (action, xy, _) in verdicts.items()
            if action == "ball" and seg in offs
        }
        clips, total = [], 0
        for start, end in stretches(labels, a.gap, a.min_len):
            if total >= a.max_frames:
                break
            end = min(end, start + a.max_frames - total)
            clips.append((start, end))
            total += end - start + 1
        polygon = np.asarray(gj["field_polygon"], np.float32)
        built = {}

        def detector(img, built=built, polygon=polygon):
            if not built:
                h, w = img.shape[:2]
                cfg = DetectorConfig(polygon=polygon, src_w=w, src_h=h)
                built["d"] = DetrBoxDetector(b_session, cfg)
            return built["d"]

        hare_model = HareModel(Path(a.run), hare_session, keep=48)
        geo = None
        rows, frames, calls = [], 0, 0
        work = stage / g["game_id"]
        work.mkdir(parents=True, exist_ok=True)
        for clip in clips:
            f, alone = run_clip(game_dir, gj, clip, labels, hare_model, detector, work)
            if geo is None and hare_model.frames:
                h, w = next(iter(hare_model.frames.values())).shape[:2]
                geo = build_field_geometry(
                    np.asarray(polygon, float), image_size=(w, h)
                )
            frames += clip[1] - clip[0] + 1
            calls += f.tortoise_calls
            for t, b in alone.items():
                d = float(geo.expected_ball_diameter_px(np.array([labels[t]]))[0])
                tol = max(d, MATCH_PX)

                def hit(p, t=t, tol=tol):
                    return p is not None and bool(
                        np.hypot(p[0] - labels[t][0], p[1] - labels[t][1]) <= tol
                    )

                got = f.out.get(t)
                rows.append(
                    {
                        "t": t,
                        "clip": clip[0],
                        "forward": got is not None
                        and got[2] in ("hare", "tortoise")
                        and hit(got),
                        "with_back": hit(got),
                        "answered": got is not None,
                        "in_view": got is not None
                        and bool(np.abs(np.subtract(got[:2], labels[t])).max() <= 320),
                        "tortoise_alone": hit(b),
                        "source": None if got is None else got[2],
                    }
                )
        shutil.rmtree(work, ignore_errors=True)
        share = {
            k: round(float(np.mean([r[k] for r in rows])), 3) if rows else None
            for k in ("forward", "with_back", "answered", "in_view", "tortoise_alone")
        }
        report[g["game_id"]] = {
            "stretches": clips,
            "frames": frames,
            "labels": len(rows),
            "tortoise_calls": calls,
            "shares": share,
            "rows": rows,
        }
        Path(a.out).write_text(json.dumps(report))
        print(
            f"{g['game_id']}: {len(clips)} stretches, {frames} frames, {len(rows)} labels, "
            f"tortoise on {calls} frames; {share}",
            flush=True,
        )


if __name__ == "__main__":
    main()
