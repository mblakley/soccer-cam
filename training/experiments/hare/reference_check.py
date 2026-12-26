"""Are the machine-made ball positions near the camera, which a finished training set holds, really the ball?

A training set (``build_clips``) holds positions from reference models that no person checked (label ``reference``).

``look``  runs Detector B at every one of them near the camera and says whether it has a find there. It draws ``SHOWN`` it
          sees and ``SHOWN`` it does not see by chance and writes one picture of each, in mixed order: ``pictures/p01.jpg`` ..
          shows the marked place on five frames and once with more around it. ``key.json`` says which is which: whoever judges
          the pictures must not have seen it.
``judge`` reads two files ``{"p01": "ball" | "not_ball" | "unclear", ..}`` from two judges who worked apart. A picture shows the ball
          only if both say so. It writes the selection for ``train --selection`` that leaves the unseen positions out, unless
          the ball is in more than half of the pictures of those, or in more of them than of the seen ones: then the
          cleaning would take good positions away, and nothing is written.
``none``  writes the selection that leaves all of them out, the arm ``none`` of a round (``run_round.ps1 -NoneNear``). Nobody looks at anything.
``leave-out`` writes a selection without the named games (``--games``) and without the named kinds of position (``--drop``, see ``KINDS``).
          A named game that the set does not hold is refused; ``--absent`` names games that must not be in it, so that a round
          "without these three" is checked for all three. Same command, same file: safe to run again.
          With ``--level`` the positions that stay are drawn more often, near ones for the near ones that were dropped and far
          for far, so that near, far and empty pictures keep the shares they had: then the round tests cleaner positions, not fewer.

The pictures come from the training set itself and show players: keep them out of the repository.
Usage: run_reference_check.ps1 runs ``look`` as a job; ``judge`` needs no video and no model.
"""

import argparse
import json
import math
import random
from pathlib import Path

import cv2
import numpy as np

from training.data_prep.holdout_args import add_holdout_args
from training.experiments.hare import run_version
from training.experiments.hare.common import (
    load_hare_holdout,
    refuse_role,
    sha256_bytes,
)

SCHEMA = "hare_reference_check/1"
NEAR_Y, WIDTH = 1000, 7680  # near the camera, in pictures of this width
SAME_PX, SEEN = 30, 0.3  # Detector B has a find there: this close, this sure
SHOWN = 20
SURE = 0.9
STEPS = (0, 2, 4, 6, 8)  # of the nine stored frames
CLOSE, BIG = 128, 384  # source px around the place, and the px it is shown in
ANSWERS = ("ball", "not_ball", "unclear")


def dataset(root: Path) -> tuple[dict, dict]:
    """The manifest and ``{training game: its sample rows}``, checked against each other."""
    man = json.loads((root / "manifest.json").read_bytes())
    rows = {}
    for game, info in man["games"].items():
        if info["role"] != "train":
            continue
        raw = (root / game / "samples.jsonl").read_bytes()
        if sha256_bytes(raw) != info["samples_jsonl_sha256"]:
            raise SystemExit(f"refused: sample list changed for {game}")
        rows[game] = [json.loads(line) for line in raw.splitlines()]
    return man, rows


def place(row) -> tuple[float, float]:
    """Where the ball of a sample is, in source px."""
    (x0, y0), (x, y) = row["window"], row["ball_store"]
    return x0 + x, y0 + y


def near_balls(rows: list[dict]) -> list[dict]:
    """The positions near the camera."""
    return [
        r
        for r in rows
        if r["kind"] == "ball" and r["frame_wh"][0] == WIDTH and place(r)[1] >= NEAR_Y
    ]


def machine_made(rows: list[dict]) -> list[dict]:
    """The unchecked positions near the camera."""
    return [r for r in near_balls(rows) if r["label"] == "reference"]


# kinds of position a round can do without: what they are, and which rows they are
KINDS = {
    "unchecked-near": machine_made,  # by a reference model, near the camera, nobody looked
    # by a reference model that was less than SURE of it, near or far; ``with_scores`` says how sure
    "unsure": lambda rows: [r for r in rows if r["kind"] == "ball" and r["label"] == "reference" and r["score"] < SURE],
    "filled-in": lambda rows: [r for r in rows if r["kind"] == "ball" and r["label"] == "interp"],
}  # fmt: skip


def with_scores(man: dict, rows: dict) -> dict:
    """The rows with the score the reference model gave each of its positions, from the files the set was built from."""
    finds = {g["game_id"]: g.get("reference") for g in man["spec"]["games"]}
    out = {}
    for game, mine in rows.items():
        made = [r for r in mine if r["label"] == "reference"]
        doc = json.loads(Path(finds[game]).read_bytes()) if made else {"finds": []}
        score = {(t, round(x), round(y)): s for t, x, y, s in doc["finds"]}
        at = {r["i"]: (r["t"], *map(round, place(r))) for r in made}
        if lost := [k for k in at.values() if not any((k[0], k[1] + a, k[2] + b) in score for a in (0, -1, 1) for b in (0, -1, 1))]:  # fmt: skip
            raise SystemExit(f"refused: {len(lost)} positions of {game} have no score")
        out[game] = [
            r | {"score": max(score.get((at[r["i"]][0], at[r["i"]][1] + a, at[r["i"]][2] + b), 0.0) for a in (0, -1, 1) for b in (0, -1, 1))}
            if r["i"] in at else r
            for r in mine
        ]  # fmt: skip
    return out


def seen_there(finds, xy) -> float | None:
    """The score of the best find at ``xy``, or None."""
    there = [f[2] for f in finds if f[2] >= SEEN and math.dist(f[:2], xy) <= SAME_PX]
    return float(max(there)) if there else None


def picture(sample: Path, at) -> np.ndarray:
    """The place on five frames and the whole stored window; lines at the edges point at it."""

    def cut(img, side):
        half = side // 2
        img = cv2.copyMakeBorder(img, half, half, half, half, cv2.BORDER_CONSTANT)
        x, y = round(at[0]), round(at[1])
        out = cv2.resize(
            img[y : y + side, x : x + side], (BIG, BIG), interpolation=cv2.INTER_CUBIC
        )
        m, e = BIG // 2, BIG // 10
        for a, b in (((m, 0), (m, e)), ((m, BIG - e), (m, BIG)), ((0, m), (e, m)), ((BIG - e, m), (BIG, m))):  # fmt: skip
            cv2.line(out, a, b, (0, 255, 255), 2)
        return out

    with np.load(sample) as doc:
        frames = [cv2.imdecode(doc[f"f{k}"], cv2.IMREAD_COLOR) for k in STEPS]
    views = [cut(f, CLOSE) for f in frames]
    views.append(cut(frames[len(frames) // 2], frames[0].shape[0]))
    return np.vstack([np.hstack(views[:3]), np.hstack(views[3:])])


def look(a) -> None:
    from training.experiments.hare.field_score import staged_frames  # noqa: PLC0415
    from video_grouper.inference.ball_detector import (  # noqa: PLC0415
        DetectorConfig,
        DetectorFrame,
        create_session,
    )
    from video_grouper.inference.detr_detector import DetrBoxDetector  # noqa: PLC0415

    if a.out.exists():
        raise SystemExit(f"refused: {a.out} exists")
    holdout, version = load_hare_holdout(a), run_version.capture(a)
    man, rows = dataset(a.data)
    folders = {g["game_id"]: Path(g["game_dir"]) for g in man["spec"]["games"]}
    todo = {g: m for g, r in rows.items() if (m := machine_made(r))}
    for game in todo:
        refuse_role(game, "train", holdout.games)
    if sha256_bytes(a.b_model.read_bytes()) != a.b_sha256.lower():
        raise SystemExit("refused: another Detector B")
    session = create_session(a.b_model, use_gpu=True)
    if session.get_providers()[0] != "CUDAExecutionProvider":
        raise SystemExit("refused: Detector B did not open on the graphics chip")
    out: list[dict] = []
    for game, mine in todo.items():
        doc = json.loads((folders[game] / "game.json").read_bytes())
        rotation = int(doc.get("video_rotation") or 0)
        outline = np.asarray(doc["field_polygon"], np.float32)
        at: dict[int, list] = {}
        for r in mine:
            at.setdefault(int(r["t"]), []).append(r)
        left = set(at)
        for t, img in staged_frames(
            folders[game], doc["segments"], at, rotation, a.stage
        ):
            h, w = img.shape[:2]
            config = DetectorConfig(outline, w, h, video_rotation=rotation)
            finds = DetrBoxDetector(session, config).detect(DetectorFrame(img, t, 0.0))
            for r in at[t]:
                out.append(
                    {"game": game, "i": r["i"], "t": t, "xy": list(place(r))}
                    | {"b": seen_there(finds, place(r))}
                )
            left.discard(t)
            run_version.progress(f"{game}: {len(at) - len(left)} of {len(at)} frames")
        if left:
            raise SystemExit(f"refused: {len(left)} frames of {game} were not read")
        unseen = sum(r["b"] is None for r in out if r["game"] == game)
        print(f"{game}: {len(mine)} near, {unseen} not seen", flush=True)
    if a.require_clean:
        run_version.check_unchanged(version)
    a.out.mkdir(parents=True)
    write_pictures(a.data, rows, out, a.out, a.seed)
    doc = {
        "schema": SCHEMA,
        "version": version,
        "dataset_manifest_sha256": sha256_bytes(
            (a.data / "manifest.json").read_bytes()
        ),
        "rule": {"near_y": NEAR_Y, "same_px": SAME_PX, "seen": SEEN},
        "positions": out,
    }
    (a.out / "looks.json").write_text(json.dumps(doc))
    print(f"{len(out)} near, {sum(r['b'] is None for r in out)} not seen", flush=True)


def write_pictures(root, rows, looks, out: Path, seed: int) -> None:
    rng = random.Random(seed)
    groups = {
        "seen": [r for r in looks if r["b"] is not None],
        "unseen": [r for r in looks if r["b"] is None],
    }
    picks = [
        {"group": k, "game": r["game"], "i": r["i"]}
        for k, g in groups.items()
        for r in rng.sample(g, min(SHOWN, len(g)))
    ]
    rng.shuffle(picks)
    (out / "pictures").mkdir()
    key = {}
    for n, p in enumerate(picks, 1):
        row = next(r for r in rows[p["game"]] if r["i"] == p["i"])
        img = picture(root / p["game"] / "samples" / f"{p['i']}.npz", row["ball_store"])
        cv2.imwrite(str(out / "pictures" / f"p{n:02d}.jpg"), img)
        key[f"p{n:02d}"] = p
    (out / "key.json").write_text(json.dumps(key, indent=1))


def verdict(key: dict, one: dict, two: dict) -> dict:
    """How many pictures of each group show the ball: both judges have to say so."""
    for said in (one, two):
        if said.keys() != key.keys() or not set(said.values()) <= set(ANSWERS):
            raise SystemExit("refused: a judge has to answer every picture, ball, not_ball or unclear")  # fmt: skip
    out: dict = {}
    for k in ("seen", "unseen"):
        names = [n for n, p in key.items() if p["group"] == k]
        out[k] = {
            "pictures": len(names),
            "ball": sum(one[n] == two[n] == "ball" for n in names),
            "judges_differ": sum(one[n] != two[n] for n in names),
        }
    s, u = out["seen"], out["unseen"]
    out["clean"] = bool(
        u["pictures"]
        and s["pictures"]
        and 2 * u["ball"] <= u["pictures"]
        and u["ball"] * s["pictures"] < s["ball"] * u["pictures"]
    )
    return out


def judge(a) -> None:
    looks = json.loads((a.looks / "looks.json").read_bytes())
    key = json.loads((a.looks / "key.json").read_bytes())
    answers = [json.loads(p.read_bytes()) for p in a.answers]
    man, rows = dataset(a.data)
    digest = sha256_bytes((a.data / "manifest.json").read_bytes())
    if looks["schema"] != SCHEMA or looks["dataset_manifest_sha256"] != digest:
        raise SystemExit("refused: these looks are of another training set")
    result = verdict(key, *answers)
    print(json.dumps(result, indent=1))
    if not result["clean"]:
        raise SystemExit("refused: the positions Detector B does not see are too often the ball")  # fmt: skip
    gone = {(r["game"], r["i"]) for r in looks["positions"] if r["b"] is None}
    keep = {g: sorted(r["i"] for r in m if (g, r["i"]) not in gone) for g, m in rows.items()}  # fmt: skip
    doc = {
        "schema": "hare_training_selection/1",
        "dataset_manifest_sha256": digest,
        "judged": result,
        "looks_sha256": sha256_bytes((a.looks / "looks.json").read_bytes()),
        "keep": keep,
    }
    with a.out.open("x") as f:
        json.dump(doc, f)
    print(f"{len(gone)} positions left out: {a.out}")


def none(a) -> None:
    """The training set without a single one of them; everything else stays."""
    if a.out.exists():
        raise SystemExit(f"refused: {a.out} exists")
    _, rows = dataset(a.data)
    gone = {g: {r["i"] for r in machine_made(m)} for g, m in rows.items()}
    count = sum(map(len, gone.values()))
    if not count:
        raise SystemExit("refused: this training set holds none of them")
    doc = {
        "schema": "hare_training_selection/1",
        "dataset_manifest_sha256": sha256_bytes(
            (a.data / "manifest.json").read_bytes()
        ),
        "left_out": {g: len(i) for g, i in gone.items() if i},
        "keep": {g: sorted(r["i"] for r in m if r["i"] not in gone[g]) for g, m in rows.items()},
    }  # fmt: skip
    a.out.write_text(json.dumps(doc))
    print(f"{count} machine-made positions near the camera left out: {a.out}")


def far_balls(rows: list[dict]) -> list[dict]:
    near = {r["i"] for r in near_balls(rows)}
    return [r for r in rows if r["kind"] == "ball" and r["i"] not in near]


def level(rows, left, without) -> dict:
    """``{game: {sample: times more}}``: the positions that stay make up for the dropped ones of their side."""
    again: dict[str, dict] = {}
    for side in (near_balls, far_balls):
        before = sum(len(side(m)) for g, m in rows.items() if g not in without)
        stay = [(g, r["i"]) for g, m in sorted(left.items()) for r in side(m)]
        missing = before - len(stay)
        if not missing:
            continue
        if not stay:
            raise SystemExit("refused: no position of one side stays")
        each, rest = divmod(missing, len(stay))
        extra = {k * len(stay) // rest for k in range(rest)}  # spread over all games
        for k, (game, i) in enumerate(stay):
            if times := each + (k in extra):
                again.setdefault(game, {})[str(i)] = times
    if not again:
        raise SystemExit("refused: no position was dropped")
    return again


def leave_out(a) -> None:
    """The training set without these games and these kinds of position; everything else stays."""
    man, rows = dataset(a.data)
    if not a.games and not a.drop:
        raise SystemExit("refused: nothing to leave out")
    if wrong := sorted(set(a.games) - rows.keys()):
        raise SystemExit(f"refused: not among the training games: {', '.join(wrong)}")
    if wrong := sorted(set(a.absent) & man["games"].keys()):
        raise SystemExit(f"refused: this training set holds {', '.join(wrong)}")
    left = {g: [] if g in a.games else m for g, m in rows.items()}
    if "unsure" in a.drop:
        left = with_scores(man, left)
    dropped = {}
    for kind in a.drop:
        gone = {g: {r["i"] for r in KINDS[kind](m)} for g, m in left.items()}
        dropped[kind] = sum(map(len, gone.values()))
        if not dropped[kind]:
            raise SystemExit(f"refused: no position of the kind {kind} is left to drop")
        left = {g: [r for r in m if r["i"] not in gone[g]] for g, m in left.items()}
    doc = {
        "schema": "hare_training_selection/1",
        "dataset_manifest_sha256": sha256_bytes((a.data / "manifest.json").read_bytes()),
        "without_games": {g: len(rows[g]) for g in sorted(a.games)},
        "never_in_it": sorted(a.absent),
        "dropped": dropped,
        "keep": {g: sorted(r["i"] for r in m) for g, m in left.items()},
    }  # fmt: skip
    if a.level:
        doc["again"] = level(rows, left, a.games)
    text = json.dumps(doc)
    if a.out.exists() and a.out.read_text() != text:
        raise SystemExit(f"refused: {a.out} holds another selection")
    a.out.write_text(text)
    kept = sum(map(len, left.values()))
    print(f"{kept} of {sum(map(len, rows.values()))} samples stay; games {doc['without_games']}, kinds {dropped}: {a.out}")  # fmt: skip


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="what", required=True)
    k, j, n, o = (sub.add_parser(w) for w in ("look", "judge", "none", "leave-out"))
    for p in (k, j, n, o):
        p.add_argument("--data", type=Path, required=True, help="a finished set")
        p.add_argument("--out", type=Path, required=True)
    k.add_argument("--b-model", type=Path, required=True)
    k.add_argument("--b-sha256", required=True)
    k.add_argument("--stage", type=Path, required=True)
    k.add_argument("--seed", type=int, default=20261225)
    k.add_argument("--require-clean", action="store_true")
    add_holdout_args(k)
    j.add_argument("--looks", type=Path, required=True, help="the folder of look")
    j.add_argument("--answers", type=Path, nargs=2, required=True)
    o.add_argument("--games", nargs="*", default=[])
    o.add_argument("--absent", nargs="*", default=[])
    o.add_argument("--drop", nargs="*", default=[], choices=sorted(KINDS))
    o.add_argument(
        "--level", action="store_true", help="near and far keep their shares"
    )
    a = ap.parse_args(argv)
    {"look": look, "judge": judge, "none": none, "leave-out": leave_out}[a.what](a)


if __name__ == "__main__":
    main()
