"""Far-labeler sets for hare training games: mostly frames where the reference model is unsure,
plus a sample of its finds for a person to check.

``pick`` reads a game's stored full-game rows and its ``hare_reference/1`` finds and writes the
frames to label. ``build`` writes one set per game (manifest, full-frame strips, and the context
frames the page steps through). Training games only.

``moments`` writes, for judged games, sets that ask where the ball is at one frame a second through
the times a way's camera may have lost it (a CSV of stretches: moment, game, way, first, last,
seconds, kind). A click answers for every way, by whether the place lies in that way's picture. These
sets carry no bookkeeping a merge could place their answers with, so they never enter a game's labels.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from training.data_prep.game_sidecars import label_verdicts, read_set_answers
from training.experiments.hare.common import refuse_role, sha256_bytes, verdict_tuples
from training.experiments.hare.reference_labels import load_rows

QUALITY, CONTEXT_QUALITY = 90, 80


def pick_frames(frames, finds, n_hard: int, n_check: int, seed: int = 0):
    """``[[t, x, y], ..]``: ``n_check`` of the finds (x, y in frame px)
    and ``n_hard`` unsure frames (x, y None), each spread evenly through the game. A frame is
    unsure when the best score is low while there are confident finds within 30 s either side,
    so that stoppages and half-time are mostly left out."""
    rng = np.random.default_rng(seed)
    times = np.array(sorted(f[0] for f in finds))
    low = []
    for t in sorted(frames):
        if max((c[2] for c in frames[t]), default=0.0) >= 0.3:
            continue
        before = times[(times < t) & (times > t - 600)]
        after = times[(times > t) & (times < t + 600)]
        if len(before) >= 2 and len(after) >= 2:
            low.append(t)

    def spread(items, n):
        if len(items) <= n:
            return list(items)
        edges = np.linspace(0, len(items), n + 1).astype(int)
        return [
            items[rng.integers(a, b)] for a, b in zip(edges, edges[1:], strict=False)
        ]

    checks = [[f[0], f[1], f[2]] for f in spread(sorted(finds), n_check)]
    taken = {c[0] for c in checks}
    hard = [[t, None, None] for t in spread([t for t in low if t not in taken], n_hard)]
    return sorted(checks + hard, key=lambda r: r[0])


def moment_frames(rows, first_ways, cap: int, fps: int = 20) -> dict[str, list[int]]:
    """``{game: frames}``, one frame a second through each stretch, ``cap`` over all games. Every stretch of ``first_ways``
    comes before the others'; within each, the disputed before those the references agree on, the longest first."""

    def order(r):
        return (r["way"] not in first_ways, r["kind"] != "disputed", -float(r["seconds"]))  # fmt: skip

    taken: dict[str, set] = {}
    total = 0
    for r in sorted(rows, key=order):
        have = taken.setdefault(r["game"], set())
        for t in range(int(r["first"]), int(r["last"]) + 1, fps):
            # a frame within half a second of one taken shows the same moment
            if total < cap and all(abs(t - u) >= fps // 2 for u in have):
                have.add(t)
                total += 1
    return {g: sorted(v) for g, v in taken.items() if v}


ASK = (
    "Where is the game ball? Click it (B first if it is hidden behind someone). N if it cannot be seen in the picture, "
    "O if the play has stopped. Step with , and . to find it."
)


def build(
    picks,
    game_dir: Path,
    game_id: str,
    set_name: str,
    sets: Path,
    ctx: Path,
    radius: int,
    judged: int | None = None,
):
    """With ``judged`` (the set's priority) the set is one of ``moments``: a judged game, every frame asked whether it
    has a label or not, no suggestion, and nothing a merge could place an answer with."""
    import cv2  # noqa: PLC0415

    from training.data_prep.segment_decode import (
        iter_frames_from_segments,  # noqa: PLC0415
    )

    refuse_role(game_id, "train" if judged is None else "test")
    gj_bytes = (game_dir / "game.json").read_bytes()
    gj = json.loads(gj_bytes)
    segs = sorted(gj["segments"], key=lambda s: int(s["global_offset"]))
    labels = game_dir / "ball_labels.jsonl"
    verdicts = (
        verdict_tuples(label_verdicts(labels, game_id=game_id))
        if labels.exists() and judged is None
        else {}
    )

    def local(g):
        for s in segs:
            f = g - int(s["global_offset"])
            if 0 <= f < int(s["frames"]):
                return s["seg"], f
        return None

    # a frame a person has already answered is not asked again
    rows = {}
    for t, x, y in picks:
        where = local(t)
        if where and not any(
            (where[0], where[1] + d) in verdicts for d in range(-8, 9)
        ):
            rows[t] = (where, x, y)
    out, ctx_out = sets / set_name, ctx / set_name
    if (out / "labels.json").exists():
        raise SystemExit(f"refused: {set_name} already has answers")
    (out / "strips").mkdir(parents=True, exist_ok=True)
    ctx_out.mkdir(parents=True, exist_ok=True)
    wanted = sorted({t + d for t in rows for d in range(-radius, radius + 1)})
    done, have = {}, []
    for g, img in iter_frames_from_segments(
        game_dir, segs, wanted, int(gj.get("video_rotation", 0) or 0), hwaccel=False
    ):
        if g in rows:
            cv2.imwrite(
                str(out / "strips" / f"f{g:06d}.jpg"),
                img,
                [cv2.IMWRITE_JPEG_QUALITY, QUALITY],
            )
            done[g] = (img.shape[1], img.shape[0])
        else:
            cv2.imwrite(
                str(ctx_out / f"g{g:06d}.jpg"),
                img,
                [cv2.IMWRITE_JPEG_QUALITY, CONTEXT_QUALITY],
            )
            have.append(g)
    if not done:
        raise SystemExit(f"refused: no frame of {set_name} could be read")
    w, h = next(iter(done.values()))
    entries = []
    for t in sorted(done):
        (seg, f), x, y = rows[t]
        entries.append(
            {
                "frame_idx": t,
                "file": f"f{t:06d}.jpg",
                "seg": seg,
                "f": f,
                "hint_x": x,
                "hint_y": y,
                "seeded": x is not None,
                "band": "any",
                "reason": "check_find" if x is not None else "unsure",
                "crop_x0": 0,
                "crop_y0": 0,
                "crop_w": w,
                "crop_h": h,
                "context": [],
            }
        )
    (ctx_out / "index.json").write_text(
        json.dumps({"set": set_name, "radius": radius, "frames": have})
    )
    manifest = {
        "set": set_name,
        "game_id": game_id,
        "game_json_sha256": sha256_bytes(gj_bytes),
        "frame_basis": "game.json segments global_offset + f",
        "src_w": w,
        "src_h": h,
        "crop_w": w,
        "crop_h": h,
        "full_frame": True,
        "view_w": 2048,
        "review_all": True,
        "criteria": "Mark the game ball. Step with , and . to see it move. A green "
        "suggestion is a guess: confirm it, move it, or say there is no game ball.",
        "hint_source": "reference model",
        "polygon": gj["field_polygon"],
        "priority": 1,
        "n_frames": len(entries),
        "frames": entries,
    }
    if judged is not None:
        del manifest["frame_basis"], manifest["hint_source"]
        for e in entries:
            del e["seg"], e["f"]
            e["reason"] = "moment"
        manifest |= {"criteria": ASK, "priority": judged}
    (out / "manifest.json").write_text(json.dumps(manifest))
    print(f"{set_name}: {len(entries)} frames, {len(have)} context", flush=True)


def size_sets(ds: Path, sets: Path, n_air: int, n_other: int, side: int, seed: int = 0):
    """Tight crops around labelled test balls, for a person to size (scoring only, never
    training): ``n_air`` above the far line and ``n_other`` of the rest, at random."""
    import cv2  # noqa: PLC0415

    rng = np.random.default_rng(seed)
    man = json.loads((ds / "manifest.json").read_bytes())
    dirs = {g["game_id"]: g["game_dir"] for g in man["spec"]["games"]}
    balls, air = [], []
    for game, info in man["games"].items():
        if info["role"] != "test":
            continue
        refuse_role(game, "test")
        gj = json.loads((Path(dirs[game]) / "game.json").read_bytes())
        pts = np.asarray(gj["field_polygon"], float)
        top = pts[np.argsort(pts[:, 1])][:6]  # the far touchline's points
        top = top[np.argsort(top[:, 0])]
        with open(ds / game / "samples.jsonl") as fh:
            for s in map(json.loads, fh):
                if s["kind"] != "ball":
                    continue
                x, y = (s["window"][i] + s["ball_store"][i] for i in (0, 1))
                above = y < np.interp(x, top[:, 0], top[:, 1]) - 10
                (air if above else balls).append(s)
    other = balls
    chosen = []
    for group, n in ((air, n_air), (other, n_other)):
        chosen += [group[i] for i in rng.permutation(len(group))[:n]]
    radius = int(man["spec"]["radius"])
    for game in sorted({s["game"] for s in chosen}):
        out = sets / f"{game}__hare_size1"
        if (out / "labels.json").exists():
            raise SystemExit(f"refused: {out.name} already has answers")
        (out / "strips").mkdir(parents=True, exist_ok=True)
        entries = []
        for s in sorted((s for s in chosen if s["game"] == game), key=lambda s: s["t"]):
            with np.load(ds / game / "samples" / f"{s['i']}.npz") as z:
                img = cv2.imdecode(z[f"f{radius}"], cv2.IMREAD_COLOR)
            bx, by = s["ball_store"]
            x0 = int(np.clip(round(bx) - side // 2, 0, img.shape[1] - side))
            y0 = int(np.clip(round(by) - side // 2, 0, img.shape[0] - side))
            cv2.imwrite(
                str(out / "strips" / f"f{s['t']:06d}.jpg"),
                img[y0 : y0 + side, x0 : x0 + side],
                [cv2.IMWRITE_JPEG_QUALITY, 95],
            )
            left, top = s["window"][0], s["window"][1]
            entries.append(
                {
                    "frame_idx": s["t"],
                    "seg": s["seg"],
                    "f": s["f"],
                    "hint_x": left + bx,
                    "hint_y": top + by,
                    "crop_x0": left + x0,
                    "crop_y0": top + y0,
                    "crop_w": side,
                    "crop_h": side,
                }
            )
        (out / "manifest.json").write_text(
            json.dumps(
                {
                    "set": out.name,
                    "game_id": game,
                    "criteria": "Size the ball (scoring only).",
                    "full_frame": False,
                    "priority": 2,
                    "n_frames": len(entries),
                    "frames": entries,
                }
            )
        )
        print(f"{out.name}: {len(entries)} balls", flush=True)


def clip_sets(ds: Path, sets: Path, side: int, radius: int = 10):
    """Short clips around the test balls a person could not size from one frame. Strip
    ``k * 100 + j`` is frame ``j`` of item ``k``; the page answers ``seen<offset>`` or
    ``unseen`` on the item's middle strip."""
    import cv2  # noqa: PLC0415

    from training.data_prep.segment_decode import (
        iter_frames_from_segments,  # noqa: PLC0415
    )

    man = json.loads((ds / "manifest.json").read_bytes())
    dirs = {g["game_id"]: Path(g["game_dir"]) for g in man["spec"]["games"]}
    for src in sorted(sets.glob("*__hare_size1")):
        game = src.name.removesuffix("__hare_size1")
        refuse_role(game, "test")
        answers = read_set_answers(src / "labels.json")
        unsure = {r["frame_idx"] for r in answers if r.get("size_source") != "human"}
        items = [e for e in json.loads((src / "manifest.json").read_bytes())["frames"]
                 if e["frame_idx"] in unsure]  # fmt: skip
        if not items:
            continue
        out = sets / f"{game}__hare_clip1"
        if (out / "labels.json").exists():
            raise SystemExit(f"refused: {out.name} already has answers")
        (out / "strips").mkdir(parents=True, exist_ok=True)
        gj = json.loads((dirs[game] / "game.json").read_bytes())
        segs = sorted(gj["segments"], key=lambda s: int(s["global_offset"]))
        need = {}
        for k, e in enumerate(items):
            for j in range(2 * radius + 1):
                need.setdefault(e["frame_idx"] + j - radius, []).append((k, j))
        corner = {}
        for g, img in iter_frames_from_segments(
            dirs[game], segs, sorted(need), int(gj.get("video_rotation", 0) or 0),
            hwaccel=False,
        ):  # fmt: skip
            h, w = img.shape[:2]
            for k, j in need[g]:
                e = items[k]
                x0 = int(np.clip(round(e["hint_x"]) - side // 2, 0, w - side))
                y0 = int(np.clip(round(e["hint_y"]) - side // 2, 0, h - side))
                corner[k] = (x0, y0)
                cv2.imwrite(
                    str(out / "strips" / f"f{k * 100 + j:06d}.jpg"),
                    img[y0 : y0 + side, x0 : x0 + side],
                    [cv2.IMWRITE_JPEG_QUALITY, 92],
                )
        entries = [
            {
                "frame_idx": k * 100 + radius,
                "label_t": e["frame_idx"],
                "seg": e["seg"],
                "f": e["f"],
                "hint_x": e["hint_x"],
                "hint_y": e["hint_y"],
                "crop_x0": corner[k][0],
                "crop_y0": corner[k][1],
                "crop_w": side,
                "crop_h": side,
                "radius": radius,
            }
            for k, e in enumerate(items)
            if k in corner
        ]
        (out / "manifest.json").write_text(
            json.dumps(
                {
                    "set": out.name,
                    "game_id": game,
                    "criteria": "Can the ball be seen in motion? (scoring only)",
                    "full_frame": False,
                    "priority": 2,
                    "n_frames": len(entries),
                    "frames": entries,
                }
            )
        )
        print(f"{out.name}: {len(entries)} clips", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pick")
    p.add_argument("--rows", required=True, help="glob of one game's stored runs")
    p.add_argument("--reference", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--hard", type=int, default=38)
    p.add_argument("--check", type=int, default=12)
    b = sub.add_parser("build")
    b.add_argument("--picks", required=True, nargs="+")
    b.add_argument("--video-root", required=True, help="JSON {game_id: game folder}")
    b.add_argument("--sets", required=True)
    b.add_argument("--ctx", required=True)
    b.add_argument("--suffix", default="hare_b1")
    b.add_argument("--radius", type=int, default=6)
    m = sub.add_parser("moments")
    m.add_argument("--stretches", required=True, help="CSV of the times to ask about")
    m.add_argument("--games", required=True, help='JSON {name in the CSV: {"game_id": .., "folder": ..}}')  # fmt: skip
    m.add_argument("--first-ways", nargs="+", required=True, help="their times come before all others")  # fmt: skip
    m.add_argument("--sets", required=True)
    m.add_argument("--ctx", required=True)
    m.add_argument("--suffix", default="hare_view1")
    m.add_argument("--cap", type=int, default=400)
    m.add_argument("--radius", type=int, default=4)
    z = sub.add_parser("size")
    z.add_argument("--data", required=True)
    z.add_argument("--sets", required=True)
    z.add_argument("--air", type=int, default=60)
    z.add_argument("--other", type=int, default=90)
    z.add_argument("--side", type=int, default=96)
    c = sub.add_parser("clips")
    c.add_argument("--data", required=True)
    c.add_argument("--sets", required=True)
    c.add_argument("--side", type=int, default=256)
    a = ap.parse_args(argv)
    if a.cmd == "clips":
        clip_sets(Path(a.data), Path(a.sets), a.side)
        return
    if a.cmd == "moments":
        with open(a.stretches, newline="") as f:
            frames = moment_frames(list(csv.DictReader(f)), set(a.first_ways), a.cap)
        games = json.loads(Path(a.games).read_bytes())
        for priority, name in enumerate(games, 1):
            game = games[name]["game_id"]
            build(
                [[t, None, None] for t in frames[name]], Path(games[name]["folder"]), game,
                f"{game}__{a.suffix}", Path(a.sets), Path(a.ctx), a.radius, judged=priority,
            )  # fmt: skip
        return
    if a.cmd == "size":
        size_sets(Path(a.data), Path(a.sets), a.air, a.other, a.side)
        return
    if a.cmd == "pick":
        frames, _size, (game, _, _) = load_rows(a.rows)
        doc = json.loads(Path(a.reference).read_bytes())
        if doc["game"] != game:
            raise SystemExit(f"refused: finds are for {doc['game']}, rows for {game}")
        picks = pick_frames(frames, doc["finds"], a.hard, a.check)
        Path(a.out).write_text(json.dumps({"game": game, "picks": picks}))
        print(
            f"{game}: {sum(r[1] is None for r in picks)} unsure, "
            f"{sum(r[1] is not None for r in picks)} checks",
            flush=True,
        )
        return
    folders = json.loads(Path(a.video_root).read_bytes())
    for path in a.picks:
        doc = json.loads(Path(path).read_bytes())
        game = doc["game"]
        build(
            doc["picks"], Path(folders[game]), game, f"{game}__{a.suffix}",
            Path(a.sets), Path(a.ctx), a.radius,
        )  # fmt: skip


if __name__ == "__main__":
    main()
