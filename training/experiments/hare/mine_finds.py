"""A model's own wrong finds as "not the ball" examples, and as many places drawn at random in the same zones (EXPERIMENTS 2026-12-26).

Marks say where the game ball is, so a sure find elsewhere on that frame is wrong, unless it is another real ball. Nobody marked those, so a
second finder searches the same frame, and what it takes for a ball is left out. The random places are the control: if a training with them
does as well, what helped is that the whole searched area is shown, not that the model's mistakes are.

``cut``   One training game. Every human mark of the two halves (evenly thinned to ``--most``; none held out or doubtful) is searched by the model
          over the whole field and ``--margin`` px around it. Of the finds of ``SURE`` or more, farther than ``WIDTHS`` ball widths (never under 6 px a
          width) from the mark and ``SPACE_PX`` from one another, a frame gives the best ``BESIDE`` that lie beside the field or on its outline (within
          ``LINE_PX``) and the best ``INSIDE`` others. Each is a pair with a random place of the same frame and zone. A find or place is left out if the
          second finder has one of ``THERE`` or more within ``WIDTHS`` ball widths of it or anywhere in the ``SIDE`` px square around it, the only part
          that is taught, or if the mark lies in that square. Only pairs that keep both stay. One pass over the video.
          Writes ``<out>/<game>/samples/<i>.npz``, ``samples.jsonl`` and ``DONE`` in the form of ``build_clips``, but with only the pictures the
          model looks at (3 of the 9), so only a model with the same pictures can be trained with them.
``fetch`` The finished games from the machine that mined them, each file with the checksum of its original. Files that are there already are compared too.
``join``  The data a model was trained on, with one part (``mined`` or ``random``) of the new examples added: a new data folder (the old files are
          linked, not copied) and its selection. Pairs of ``--hold-back`` games stay out; more pairs than ``--most`` are thinned at random, the same
          ones for both parts.
``sheet`` ``--count`` of the mined squares at random on sheets, for a reader who says whether a ball can be seen.
``rate``  At what share of the held-back squares does a model have a find of ``SURE`` or more in the square?

``around`` in a sample is the find's place in the stored window: the trainer keeps it in every crop it draws, as it does with a ball. Without it a
crop anywhere in the 768 px window shows the find once in four draws (the examples checked earlier have no ``around`` and stay as they were).

Usage: python -m training.experiments.hare.mine_finds cut --game-dir DIR --run RUN --second B.onnx --stage DIR --out DIR --holdout FILE --require-clean
       ... fetch --mined DIR --out DIR
       ... join --data DIR --selection FILE --mined DIR --part mined --hold-back GAME ... --most 8311 --out DIR --out-selection FILE
       ... sheet --mined DIR --hold-back GAME ... --out DIR        ... rate --mined DIR --only GAME ... --runs NAME=RUN ... --out FILE
"""

import argparse
import json
import math
import os
import shutil
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from training.data_prep.holdout_args import add_holdout_args
from training.experiments.hare.common import (
    HELD_CLEAR,
    copy_checked,
    load_hare_holdout,
    near_held,
    refuse_role,
    sha256_bytes,
    store_window,
)
from training.experiments.hare.field_score import crops_of, edge_px, ranked
from training.experiments.tile_gate.common import jpeg, save_npz, unjpeg

SCHEMA = "hare_mined_pairs/1"
SURE, THERE, WIDTHS, SPACE_PX, LINE_PX = 0.3, 0.2, 3.0, 60.0, 25.0
BESIDE, INSIDE, SIDE, STORE, RADIUS, SHIFT = 2, 3, 192, 768, 4, 40
PARTS = ("mined", "random")
REACH = 300  # px around the outline the second finder sees


def zone(polygon, xy) -> str:
    edge = edge_px(polygon, xy)
    return "on the outline" if abs(edge) <= LINE_PX else "beside" if edge < 0 else "inside"  # fmt: skip


def near(width, xy) -> float:
    return WIDTHS * max(width(xy), 6.0)


def choose(finds, mark, polygon, width) -> list[tuple]:
    """``(find, zone)`` of the wrong finds of one frame that are taken."""
    taken: list[tuple] = []
    for f in sorted(finds, key=lambda f: -f[2]):
        if f[2] < SURE or math.dist(f[:2], mark) <= near(width, mark):
            continue
        if any(math.dist(f[:2], g[:2]) <= SPACE_PX for g, _ in taken):
            continue
        taken.append((f, zone(polygon, f[:2])))
    inside = [t for t in taken if t[1] == "inside"][:INSIDE]
    return [t for t in taken if t[1] != "inside"][:BESIDE] + inside


def refused(xy, mark, second, size, width) -> str:
    """Why nothing may be taught at ``xy``, or ''."""
    x0, y0 = store_window(*xy, *size, SIDE)

    def in_square(p):
        return x0 <= p[0] < x0 + SIDE and y0 <= p[1] < y0 + SIDE

    if in_square(mark) or math.dist(mark, xy) <= near(width, mark):
        return "the marked ball"
    balls = [f for f in second if f[2] >= THERE]
    if any(in_square(f) or math.dist(f[:2], xy) <= near(width, xy) for f in balls):
        return "a ball by the second finder"
    return ""


def draw(rng, where, mark, second, polygon, size, width, margin, tries=2000):
    """A random place of the zone ``where`` that ``refused`` lets through, or None."""
    lo, hi = polygon.min(0) - margin, polygon.max(0) + margin
    lo, hi = np.maximum(lo, 0), np.minimum(hi, np.array(size) - 1)
    for _ in range(tries):
        xy = tuple(float(v) for v in rng.uniform(lo, hi))
        if edge_px(polygon, xy) >= -margin and zone(polygon, xy) == where and not refused(xy, mark, second, size, width):  # fmt: skip
            return xy
    return None


def pairs_of(rng, finds, mark, second, polygon, size, width, margin, why: Counter) -> list[dict]:  # fmt: skip
    """The pairs of one frame; ``why`` counts what was left out."""
    out = []
    for f, where in choose(finds, mark, polygon, width):
        said = refused(f[:2], mark, second, size, width)
        other = None if said else draw(rng, where, mark, second, polygon, size, width, margin)  # fmt: skip
        why[f"{where}: {said or ('kept' if other else 'no random place')}"] += 1
        if other:
            out.append({"zone": where, "score": round(f[2], 3), "mined": tuple(f[:2]), "random": other})  # fmt: skip
    return out


def sample(gid, seg, t, f, xy, size, polygon, rng) -> dict:
    """An example as ``build_clips`` writes them for a checked wrong find, with ``around``."""
    from training.experiments.hare.common import depth_band  # noqa: PLC0415

    shift = rng.uniform(-SHIFT, SHIFT, 2)
    x0, y0 = store_window(xy[0] + shift[0], xy[1] + shift[1], *size, STORE)
    px, py = store_window(*xy, *size, SIDE)
    return {
        "game": gid, "role": "train", "clip": None, "t": t, "seg": seg, "f": f, "frame_wh": list(size),
        "band": depth_band(xy[1], polygon), "kind": "empty", "window": [x0, y0], "ball_store": None, "d_px": None,
        "taught": [px - x0, py - y0, px + SIDE - x0, py + SIDE - y0], "around": [round(xy[0] - x0, 2), round(xy[1] - y0, 2)],
    }  # fmt: skip


def marks_of(game_dir: Path, gj: dict, holdout, most: int) -> tuple[dict, dict]:
    """``{frame: (x, y)}`` of the human marks that may be used, and how many there were."""
    from training.data_prep.game_sidecars import (  # noqa: PLC0415
        held_global_frames,
        label_verdicts,
        seg_offsets,
    )
    from training.experiments.hare.b_candidates import even_subsample  # noqa: PLC0415
    from training.experiments.hare.common import (  # noqa: PLC0415
        active_ranges,
        keep_active,
        verdict_tuples,
        without_doubtful,
    )

    gid, offsets = gj["game_id"], seg_offsets(gj["segments"])
    rows = verdict_tuples(label_verdicts(game_dir / "ball_labels.jsonl", holdout=holdout, game_id=gid))  # fmt: skip
    rows = keep_active(without_doubtful(rows, gid, offsets), offsets, active_ranges(gj))
    held = held_global_frames(holdout, gid, gj["segments"])
    marks = {offsets[k[0]] + k[1]: tuple(v[1]) for k, v in rows.items() if v[0] == "ball"}  # fmt: skip
    ends = [(offsets[s["seg"]], offsets[s["seg"]] + int(s["frames"])) for s in gj["segments"]]  # fmt: skip
    # all pictures of a window come from one segment, and none lies beside a held frame
    free = [t for t in marks if not near_held(held, t, max(RADIUS, HELD_CLEAR)) and any(a + RADIUS <= t < b - RADIUS - 1 for a, b in ends)]  # fmt: skip
    used = even_subsample(free, most)
    moments = 1 + sum(b - a > 40 for a, b in zip(used, used[1:], strict=False))
    return {t: marks[t] for t in used}, {"marks in the halves": len(marks), "free": len(free), "used": len(used), "moments 2 s or more apart": moments, "held frames": len(held)}  # fmt: skip


def cut(a) -> None:
    import onnxruntime as ort  # noqa: PLC0415

    from training.experiments.hare import run_version  # noqa: PLC0415
    from training.experiments.hare.field_score import (  # noqa: PLC0415
        load_model,
        staged_frames,
    )
    from training.experiments.hare.follow import HareModel  # noqa: PLC0415
    from training.experiments.hare.path_score import ball_diameter  # noqa: PLC0415
    from video_grouper.inference.ball_detector import (  # noqa: PLC0415
        DetectorConfig,
        DetectorFrame,
    )
    from video_grouper.inference.detr_detector import (  # noqa: PLC0415
        DetrBoxDetector,
    )

    holdout = load_hare_holdout(a)
    raw = (a.game_dir / "game.json").read_bytes()
    gj = json.loads(raw)
    gid = gj["game_id"]
    refuse_role(gid, "train", holdout.games)
    version = run_version.capture(a)
    marks, counted = marks_of(a.game_dir, gj, holdout, a.most)
    print(f"{gid}: not held out; {counted}", flush=True)
    if not marks:
        raise SystemExit("refused: no mark is left")
    if a.trial:
        marks = dict(list(marks.items())[: a.trial])
    into = a.out / gid
    if (into / "DONE").exists():
        raise SystemExit(f"refused: {into} is finished")
    shutil.rmtree(into, ignore_errors=True)  # what a stopped run left
    (into / "samples").mkdir(parents=True)
    a.stage.mkdir(parents=True, exist_ok=True)
    segments = sorted(gj["segments"], key=lambda s: int(s["global_offset"]))
    size, polygon = (int(segments[0]["w"]), int(segments[0]["h"])), np.asarray(gj["field_polygon"], np.float32)  # fmt: skip
    width = ball_diameter(gj["field_polygon"], size)
    session, _ = load_model(a)
    model = HareModel(a.run, session, 12)
    model.video_rotation = rotation = int(gj.get("video_rotation", 0) or 0)
    if model.spec.get("ball_px"):
        raise SystemExit("refused: only for a model with crops of one size")
    grid = crops_of(size, model.spec["crop"], polygon, a.margin)
    # the second finder sees REACH px on every side; its own band adds 160, 60 and 40
    lo, hi = polygon.min(0), polygon.max(0)
    box = np.array([[lo[0] - REACH + 40, lo[1] - REACH + 160], [hi[0] + REACH - 40, hi[1] + REACH - 60]], np.float32)  # fmt: skip
    config = DetectorConfig(polygon=box, src_w=size[0], src_h=size[1], video_rotation=rotation)  # fmt: skip
    second = DetrBoxDetector(ort.InferenceSession(str(a.second), providers=[a.provider]), config)  # fmt: skip
    rng = np.random.default_rng([a.seed, *gid.encode()])
    offsets = model.spec["offsets"]
    wanted = {t + o for t in marks for o in offsets}
    kept: dict[int, np.ndarray] = {}
    rows, why, spent, full = [], Counter(), Counter(), 0
    began = time.time()
    for g, img in staged_frames(a.game_dir, segments, wanted, rotation, a.stage):
        model.add(g, img)
        kept[g] = img
        for old in [k for k in kept if k < g - 2 * RADIUS]:
            del kept[old]
        t = g - max(offsets)
        if t not in marks:
            continue
        tick = time.time()
        peaks = model.many(t, grid, a.batch) or []
        finds = ranked([p for p in peaks if p[2] >= SURE], polygon, a.margin)
        spent["model"] += time.time() - tick
        tick = time.time()
        theirs = second.detect(DetectorFrame(kept[t], 0, 0.0))
        spent["second finder"] += time.time() - tick
        full += len(theirs) >= 20 and min(f[2] for f in theirs) >= THERE
        seg = next(s for s in segments if 0 <= t - int(s["global_offset"]) < int(s["frames"]))  # fmt: skip
        for pair in pairs_of(rng, finds, marks[t], theirs, polygon, size, width, a.margin, why):  # fmt: skip
            for part in PARTS:
                r = sample(gid, seg["seg"], t, t - int(seg["global_offset"]), pair[part], size, polygon, rng)  # fmt: skip
                r |= {"label": part, "zone": pair["zone"], "pair": len(rows) // 2, "i": len(rows)}  # fmt: skip
                if part == "mined":
                    r["score"] = pair["score"]
                x0, y0 = r["window"]
                save_npz(into / "samples" / f"{r['i']}.npz", {f"f{o + RADIUS}": jpeg(np.ascontiguousarray(kept[t + o][y0 : y0 + STORE, x0 : x0 + STORE])) for o in offsets})  # fmt: skip
                rows.append(r)
        run_version.progress(f"frame {t}, the last is {max(marks)}; {len(rows) // 2} pairs")  # fmt: skip
        spent["frames"] += 1
    second.close()
    if spent["frames"] != len(marks):
        raise SystemExit(f"refused: only {spent['frames']} of {len(marks)} frames could be read")  # fmt: skip
    text = "".join(json.dumps(r) + "\n" for r in rows)
    (into / "samples.jsonl").write_text(text, newline="\n")
    if a.require_clean:
        run_version.check_unchanged(version)
    done = {
        "schema": SCHEMA, "game": gid, "game_json_sha256": sha256_bytes(raw), "holdout": holdout.record(), "trial": a.trial, "marks": counted,
        "frames": len(marks), "clips read": len({s["seg"] for s in segments for t in marks if 0 <= t - int(s["global_offset"]) < int(s["frames"])}), "pairs": len(rows) // 2, "pairs by zone": dict(Counter(r["zone"] for r in rows[::2])), "finds": dict(sorted(why.items())),
        "frames with more balls by the second finder than its list holds": full, "tiles of the second finder": len(second.origins),
        "samples_jsonl_sha256": sha256_bytes(text.encode()), "seconds": round(time.time() - began),
        "seconds a frame": {k: round(v / len(marks), 2) for k, v in spent.items() if k != "frames"}, "version": version,
    }  # fmt: skip
    (into / "DONE").write_text(json.dumps(done, indent=1))
    print(json.dumps({k: v for k, v in done.items() if k not in ("version", "holdout")}, indent=1))  # fmt: skip


def read_mined(root: Path) -> dict[str, list[dict]]:
    """``{game: examples}`` of every finished game; an unfinished, changed or trial one is refused."""
    out = {}
    for folder in sorted(p for p in root.iterdir() if p.is_dir()):
        if not (folder / "DONE").exists():
            raise SystemExit(f"refused: {folder.name} is not finished")
        done = json.loads((folder / "DONE").read_bytes())
        text = (folder / "samples.jsonl").read_bytes()
        if done["trial"] or done["schema"] != SCHEMA or sha256_bytes(text) != done["samples_jsonl_sha256"]:  # fmt: skip
            raise SystemExit(f"refused: {folder.name} is a trial or was changed")
        out[folder.name] = [json.loads(line) for line in text.splitlines()]
    return out


def fetch(a) -> None:
    read_mined(a.mined)  # every game is finished and as it was written
    files = [f.relative_to(a.mined) for f in sorted(a.mined.rglob("*")) if f.is_file()]
    for folder in {f.parent for f in files}:
        (a.out / folder).mkdir(parents=True, exist_ok=True)
    made = []

    def one(f: Path) -> None:
        to = a.out / f
        if to.exists() and to.read_bytes() == (a.mined / f).read_bytes():
            return
        copy_checked(a.mined / f, to)
        made.append(f)

    with ThreadPoolExecutor(16) as pool:
        list(pool.map(one, files))
    if extra := {f.relative_to(a.out) for f in a.out.rglob("*") if f.is_file()} - set(files):  # fmt: skip
        raise SystemExit(f"refused: {a.out} holds {len(extra)} files the original has not")  # fmt: skip
    games = read_mined(a.out)
    print(f"{len(games)} games, {len(files)} files, {len(made)} of them copied now, all as in the original")  # fmt: skip


def taken_pairs(mined: dict, hold_back, most: int, seed: int) -> set[tuple]:
    if unknown := set(hold_back) - mined.keys():
        raise SystemExit(f"refused: no such game to hold back: {sorted(unknown)}")
    pairs = sorted({(g, r["pair"]) for g, rows in mined.items() if g not in hold_back for r in rows})  # fmt: skip
    if len(pairs) > most:
        chosen = np.random.default_rng(seed).permutation(len(pairs))[:most]
        pairs = [pairs[i] for i in chosen]
    return set(pairs)


def taken_of_rounds(
    rounds: list[dict], hold_back, most: int, seed: int
) -> list[set[tuple]]:
    """The pairs taken of each round of mining. More pairs than ``most`` in all: every round keeps its share of ``most``,
    in proportion to what it has, drawn at random."""
    have = [len(taken_pairs(m, hold_back, sys.maxsize, seed)) for m in rounds]
    total = sum(have)
    if total <= most:
        return [taken_pairs(m, hold_back, most, seed) for m in rounds]
    quota = [most * n // total for n in have]
    quota[-1] += most - sum(quota)
    return [taken_pairs(m, hold_back, q, seed) for m, q in zip(rounds, quota, strict=True)]  # fmt: skip


def join(a) -> None:
    rounds = [read_mined(folder) for folder in a.mined]
    taken = taken_of_rounds(rounds, a.hold_back, a.most, a.seed)
    raw = (a.data / "manifest.json").read_bytes()
    man, selection = json.loads(raw), json.loads(a.selection.read_bytes())
    if selection["dataset_manifest_sha256"] != sha256_bytes(raw):
        raise SystemExit("refused: the selection is of another data folder")
    if (man["spec"]["store"], man["spec"]["radius"]) != (STORE, RADIUS):
        raise SystemExit("refused: the data was cut with other windows")
    if missing := {g for pairs in taken for g, _ in pairs} - man["games"].keys():
        raise SystemExit(f"refused: the data has no {sorted(missing)}")
    if a.out.exists() or a.out_selection.exists():
        raise SystemExit("refused: the output exists")
    added = Counter()
    for gid, info in man["games"].items():
        into, old = a.out / gid, a.data / gid
        (into / "samples").mkdir(parents=True)
        for f in (old / "samples").iterdir():
            os.link(f, into / "samples" / f.name)
        text = (old / "samples.jsonl").read_bytes()
        if sha256_bytes(text) != info["samples_jsonl_sha256"]:
            raise SystemExit(f"refused: the sample list of {gid} changed")
        first = max((json.loads(line)["i"] for line in text.splitlines()), default=-1) + 1  # fmt: skip
        n, new = first, []
        for folder, mined, pairs in zip(a.mined, rounds, taken, strict=True):
            for r in mined.get(gid, ()):
                if r["label"] != a.part or (gid, r["pair"]) not in pairs:
                    continue
                os.link(folder / gid / "samples" / f"{r['i']}.npz", into / "samples" / f"{n}.npz")  # fmt: skip
                text += (json.dumps(r | {"i": n, "mined_i": r["i"]}) + "\n").encode()
                selection["keep"][gid].append(n)
                added[r["zone"]] += 1
                new.append(r)
                n += 1
        (into / "samples.jsonl").write_bytes(text)
        info |= {"samples_jsonl_sha256": sha256_bytes(text), "samples": info["samples"] + len(new), "empties": info["empties"] + len(new)}  # fmt: skip
        (into / "DONE").write_text(json.dumps(info, indent=1))
    man["with_pairs"] = {"part": a.part, "pairs": sum(map(len, taken)), "pairs of each round": list(map(len, taken)), "by zone": dict(added), "held back": sorted(a.hold_back), "seed": a.seed, "from_manifest_sha256": sha256_bytes(raw)}  # fmt: skip
    new_raw = json.dumps(man, indent=1).encode()
    (a.out / "manifest.json").write_bytes(new_raw)
    selection |= {"dataset_manifest_sha256": sha256_bytes(new_raw), "with_pairs": man["with_pairs"]}  # fmt: skip
    a.out_selection.write_text(json.dumps(selection))
    print(json.dumps(man["with_pairs"], indent=1))


def square(folder: Path, r: dict, k: int = RADIUS) -> np.ndarray:
    with np.load(folder / r["game"] / "samples" / f"{r['i']}.npz") as z:
        img = unjpeg(z[f"f{k}"], False)
    x0, y0, x1, y1 = r["taught"]
    return img[y0:y1, x0:x1]


def sheet(a) -> None:
    import cv2  # noqa: PLC0415

    mined = read_mined(a.mined)
    pairs = taken_pairs(mined, a.hold_back, a.most, a.seed)
    rows = [r for g in sorted(mined) for r in mined[g] if r["label"] == "mined" and (g, r["pair"]) in pairs]  # fmt: skip
    chosen = np.random.default_rng([a.seed, 60]).permutation(len(rows))[: a.count]
    a.out.mkdir(parents=True)
    big, across, down = 3 * SIDE // 2, 6, 5
    for page in range(0, len(chosen), across * down):
        canvas = np.full((down * (big + 26), across * (big + 6), 3), 255, np.uint8)
        for n, at in enumerate(chosen[page : page + across * down]):
            y, x = n // across * (big + 26), n % across * (big + 6)
            canvas[y + 22 : y + 22 + big, x : x + big] = cv2.resize(square(a.mined, rows[at]), (big, big), interpolation=cv2.INTER_CUBIC)  # fmt: skip
            cv2.putText(canvas, f"{page + n + 1}", (x + 4, y + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)  # fmt: skip
        cv2.imwrite(str(a.out / f"sheet-{page // (across * down) + 1}.png"), canvas)
    (a.out / "items.json").write_text(json.dumps([{"n": n + 1} | rows[at] for n, at in enumerate(chosen)], indent=1))  # fmt: skip
    print(f"{len(chosen)} squares of {len(rows)}")


def rate(a) -> None:
    import onnxruntime as ort  # noqa: PLC0415

    from training.experiments.hare.train import Crops  # noqa: PLC0415

    mined = read_mined(a.mined)
    rows = [r for g in a.only for r in mined[g]]
    out: dict = {"games": sorted(a.only), "squares": dict(Counter(r["label"] for r in rows))}  # fmt: skip
    for name, _, folder in (r.partition("=") for r in a.runs):
        spec = json.loads((Path(folder) / "manifest.json").read_bytes())["input"]
        session = ort.InferenceSession(str(Path(folder) / "hare.onnx"), providers=["CPUExecutionProvider"])  # fmt: skip
        hits, seen = Counter(), Counter()
        # the same crop of every example for every model
        for r, (x, *_, taught, _ball) in zip(rows, Crops(a.mined, rows, spec, False, 0), strict=True):  # fmt: skip
            heat = session.run(["heat"], {session.get_inputs()[0].name: x.numpy()[None]})[0][0, 0]  # fmt: skip
            for key in (r["label"], f"{r['label']}, {r['zone']}"):
                seen[key] += 1
                hits[key] += float((heat * taught.numpy()[0]).max()) >= SURE
        out[name] = {k: {"squares": n, f"share with a find of {SURE:g}": round(hits[k] / n, 3)} for k, n in sorted(seen.items())}  # fmt: skip
    a.out.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="step", required=True)
    c = sub.add_parser("cut")
    c.add_argument("--game-dir", type=Path, required=True)
    c.add_argument("--run", type=Path, required=True)
    c.add_argument("--second", type=Path, required=True)
    c.add_argument("--stage", type=Path, required=True)
    c.add_argument("--out", type=Path, required=True)
    c.add_argument("--most", type=int, default=380, help="marks of one game")
    c.add_argument("--margin", type=float, default=200)
    c.add_argument("--batch", type=int, default=16)
    c.add_argument("--threads", type=int, default=3)
    c.add_argument("--provider", default="CUDAExecutionProvider")
    c.add_argument("--seed", type=int, default=0)
    c.add_argument("--trial", type=int, default=0, help="only so many marks, for the time")  # fmt: skip
    c.add_argument("--require-clean", action="store_true")
    add_holdout_args(c)
    for name in ("join", "sheet"):
        s = sub.add_parser(name)
        rounds = (
            "+" if name == "join" else None
        )  # several rounds of mining join into one set
        s.add_argument("--mined", type=Path, required=True, nargs=rounds)
        s.add_argument("--hold-back", nargs="+", required=True)
        s.add_argument("--most", type=int, default=8311, help="pairs in all")
        s.add_argument("--seed", type=int, default=0)
        s.add_argument("--out", type=Path, required=True)
        if name == "sheet":
            s.add_argument("--count", type=int, default=60)
            continue
        s.add_argument("--data", type=Path, required=True)
        s.add_argument("--selection", type=Path, required=True)
        s.add_argument("--part", choices=PARTS, required=True)
        s.add_argument("--out-selection", type=Path, required=True)
    f = sub.add_parser("fetch")
    f.add_argument("--mined", type=Path, required=True)
    f.add_argument("--out", type=Path, required=True)
    r = sub.add_parser("rate")
    r.add_argument("--mined", type=Path, required=True)
    r.add_argument("--only", nargs="+", required=True)
    r.add_argument("--runs", nargs="+", required=True)
    r.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    {"cut": cut, "fetch": fetch, "join": join, "sheet": sheet, "rate": rate}[a.step](a)


if __name__ == "__main__":
    main()
