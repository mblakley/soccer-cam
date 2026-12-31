"""Four ways the camera waits for the ball, on one track: a finished run's finds chosen again by a product checkout.

``shipped``  the product at its defaults: the jump guard (``continuity_recovery.recover_track``) holds the old place after a far jump.
``no-guard`` the same without the jump guard.
``exit``     without the jump guard, and held where the ball left the field: the start, the end and the longest time of a hold are the product's own
             (``exit_hold.exits``). At a touchline the camera stays at the place and is widened as in any gap. At a goal line it is as wide as
             it goes and turned towards the goal mouth, as far as the place stays well inside the picture. A hold is kept only if the ball is next found
             inside the picture held.
``exit-away`` ``exit`` with the jump guard kept away from the lines only: what the guard changed after a last find at most ``exit_hold.EXIT_PX`` from the
             outline is taken back. A kept hold goes over the guard's. What became of each of the guard's holds is written to ``guard.json``.

Which line it is and where the goal stands come from the camera model fitted to the outline, not from the product's flat field map, whose corners
are 10 to 15 m off. The place the chooser gives the ball is taken before any of this and must be the same in all four; it is written to
``chosen.json``. The jump guard writes its held place into the reported track, so ``clip-framer-track.json`` may differ.

Usage: python training/experiments/hare/camera_policies.py --product CHECKOUT --finds DIR --field game.json --fps F --frames N --policy NAME --out DIR
           [--view auto|closer|wider]        DIR has finds.json, people.json and hare_finds.json of the same looks
"""

import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

POLICIES = ("shipped", "no-guard", "exit", "exit-away")
EXITS = ("exit", "exit-away")
WIDEN_DEG = 12.0  # what the framer adds in a gap: 4 degrees a second for 3 s
KEEP_IN = 0.8  # the place the ball left at stays within this part of the half view
SEEN_IN = 0.9  # and a ball found within this part of it counts as in the picture held
HELD_SURE = 0.35  # as sure as the framer is of its own holds
TALL = 9 / 16
WIDTH_M, LENGTH_M = 60.0, 95.0  # the width is declared, the length only a start
LINES = {"near": [0, 1, 2, 3, 4], "far": [5, 6, 7, 8, 9], "left": [9, 0], "right": [4, 5]}  # fmt: skip


class Field:
    """The field in metres from the outline alone: every point of it has only to lie on its line."""

    def __init__(self, camera_model, polygon, size) -> None:
        points = np.asarray(polygon, float)
        pose, _ = camera_model.fit_pose(
            camera_model.Lens(), size, {n: points[i] for n, i in LINES.items()},
            length_m=LENGTH_M, width_m=WIDTH_M, height_prior_m=camera_model.HEIGHT_PRIOR_M,
        )  # fmt: skip
        self.camera = camera_model.CameraModel(camera_model.Lens(), pose, *size)
        self.field_length_m, self.field_width_m = pose.length_m, pose.width_m

    def image_to_world(self, points):
        return self.camera.ground(points)

    def world_to_image(self, points):
        return self.camera.project(points)


def field_side(place_m, length_m: float, width_m: float) -> tuple[str, float]:
    """``"goal line"`` or ``"touchline"``, whichever is nearer in metres, and the end of the field (0 or its length) that is nearer."""
    x, y = place_m
    end = 0.0 if x < length_m / 2 else length_m
    goal = min(x, length_m - x) < min(y, width_m - y)
    return ("goal line" if goal else "touchline"), end


def towards(place, goal, lens_deg: float, deg_per_px: float) -> tuple[float, float]:
    """The aim on the straight line from ``place`` to ``goal`` (source px), as far along as ``place`` stays in the inner part of the view."""
    dx, dy = goal[0] - place[0], goal[1] - place[1]
    room = KEEP_IN * lens_deg / 2 / deg_per_px
    part = min(1.0, room / max(abs(dx), 1e-9), room * TALL / max(abs(dy), 1e-9))
    return place[0] + part * dx, place[1] + part * dy


def inside(place, aim, lens_deg: float, deg_per_px: float) -> bool:
    room = SEEN_IN * lens_deg / 2 / deg_per_px
    return abs(place[0] - aim[0]) <= room and abs(place[1] - aim[1]) <= room * TALL


def holds(found: list[dict], frames, positions, field, asked, widest: float, deg_per_px: float) -> list[dict]:  # fmt: skip
    """Every hold of ``exit_hold.exits`` with its side, aim, view and whether it is kept. ``asked(place)``: the view the framer asks for there."""
    out = []
    for h in found:
        place = h["place"]
        metres = field.image_to_world(np.array([place], float))[0]
        if not np.isfinite(metres).all():  # above the horizon: no line to tell
            metres = np.array([field.field_length_m / 2, field.field_width_m])
        side, end = field_side(metres, field.field_length_m, field.field_width_m)
        if side == "goal line":
            mouth = field.world_to_image(np.array([[end, field.field_width_m / 2]]))[0]
            lens, aim = widest, towards(place, mouth, widest, deg_per_px)
        else:
            lens, aim = min(widest, asked(place) + WIDEN_DEG), place
        back = h["back"]
        kept = back is not None and inside(positions[back], aim, lens, deg_per_px)
        out.append(h | {"side": side, "aim": [float(v) for v in aim], "lens": float(lens), "kept": bool(kept),
                        "from_frame": int(frames[h["from"]]), "back_frame": None if back is None else int(frames[back])})  # fmt: skip
    return out


def given(plan: list[dict], positions, xy, sure):
    """What the camera is given with the kept holds in it, copies: the aim while held, then the place the ball comes back at."""
    xy, sure = np.array(xy, float), np.array(sure, float)
    for h in plan:
        if h["kept"]:
            xy[h["held"]] = h["aim"]
            xy[h["ahead"]] = positions[h["back"]]
            sure[h["held"] + h["ahead"]] = HELD_SURE
    return xy, sure


def away_only(frames, before, after, events: dict, near) -> tuple:
    """The jump guard's track with every hold taken back whose departure is ``near(place)`` a line: ``(xy, sure, log)``, copies.

    ``before`` and ``after`` are ``(xy, sure)`` without and with the guard, ``events`` what the guard says it did. Each of its holds lasts from the look
    after its departure, the last find before the jump, to its own end. A look the guard changed outside of all its holds, or in two, is refused.
    """
    frames, (xy0, sure0), (xy1, sure1) = np.asarray(frames), before, after
    spans = [(e["departure_frame"], int(np.searchsorted(frames, e["guarded_until_exclusive"])), "jump") for e in events["held_transfers"]]  # fmt: skip
    spans += [(e["start"], int(np.searchsorted(frames, e.get("crowd_fallback_through", e["held_until"]), side="right")), "chain")
              for e in events["chained_transfers"] if "held_until" in e]  # fmt: skip
    changed = ~(np.isclose(xy0, xy1, rtol=0, atol=0, equal_nan=True).all(axis=1) & (np.asarray(sure0) == np.asarray(sure1)))  # fmt: skip
    xy, sure, log, owners = np.array(xy1, float), np.array(sure1, float), [], np.zeros(len(frames), int)  # fmt: skip
    for left, end, kind in sorted(spans):
        a = int(np.searchsorted(frames, left))
        if a >= len(frames) or frames[a] != left or sure0[a] < 1.0:
            raise SystemExit("refused: the guard left from a look that has no find")
        owners[a + 1 : end] += 1
        back = bool(near(xy0[a]))
        if back:
            xy[a + 1 : end], sure[a + 1 : end] = xy0[a + 1 : end], sure0[a + 1 : end]
        log.append({"kind": kind, "from_frame": int(left), "place": [float(v) for v in xy0[a]], "looks": end - a - 1, "taken_back": back})  # fmt: skip
    if (owners > 1).any() or (changed & (owners == 0)).any():
        raise SystemExit("refused: a look the guard changed is not in exactly one of its holds")  # fmt: skip
    return xy, sure, log


def widened(lens, first: int, plan: list[dict], frames):
    """The view asked for at every frame from ``first`` on, at least the hold's own where a kept hold at a goal line lasts."""
    lens = np.array(lens, float)
    for h in plan:
        if h["kept"] and h["side"] == "goal line" and h["held"]:
            a, b = int(frames[h["held"][0]]) - first, int(frames[h["held"][-1]]) - first
            lens[max(a, 0) : b + 1] = np.maximum(lens[max(a, 0) : b + 1], h["lens"])
    return lens


def install(policy: str, notes: dict) -> None:
    """Put the policy on the imported product. ``notes`` receives the track before any hold, for the exits' ways the holds, and for ``exit-away`` the guard's."""
    from video_grouper.inference import (  # noqa: PLC0415
        camera_model,
        continuity_recovery,
        exit_hold,
        experiment_framer,
    )

    series, solve = experiment_framer.ball_series, experiment_framer.l1_path_chunked
    plan_clip = experiment_framer.plan_clip
    state: dict = {}

    def noted_series(times, rows, choice, is_link, geometry, *more, **named):
        if "chosen" in notes:
            raise SystemExit("refused: more than one track was chosen")
        state["geometry"] = geometry
        xy, sure = series(times, rows, choice, is_link, geometry, *more, **named)
        notes["chosen"] = {
            "xy": [None if math.isnan(p[0]) else [float(p[0]), float(p[1])] for p in xy],
            "confidence": sure.tolist(),
        }  # fmt: skip
        return xy, sure

    def noted_plan(obs, near, g_start, g_end, **options):
        state.update(cfg=options["path_cfg"], ball_m=options["field_size"].ball_diameter_m, first=g_start,
                     size=(int(obs["width"]), int(obs["height"])))  # fmt: skip
        return plan_clip(obs, near, g_start, g_end, **options)

    experiment_framer.ball_series, experiment_framer.plan_clip = noted_series, noted_plan  # fmt: skip
    if policy == "shipped":
        return
    recover = continuity_recovery.recover_track

    def off(frames, times, active, positions, confidence, **more):
        return positions, confidence, {"off": True}

    def away(frames, times, active, positions, confidence, **more):
        if "guard" in notes:
            raise SystemExit("refused: the guard ran more than once")
        *after, events = recover(frames, times, active, positions, confidence, **more)
        outline = np.asarray(more["polygon"], np.float32)

        def near(place):
            return abs(cv2.pointPolygonTest(outline, tuple(map(float, place)), True)) <= exit_hold.EXIT_PX  # fmt: skip

        xy, sure, notes["guard"] = away_only(frames, (positions, confidence), after, events, near)  # fmt: skip
        return xy, sure, events

    continuity_recovery.recover_track = away if policy == "exit-away" else off
    if policy == "no-guard":
        return

    def held(frames, times, positions, confidence, xy, sure, polygon):
        cfg = state["cfg"]
        if cfg.view_width_m <= 0 or cfg.zoom_size_source != "flat":
            raise SystemExit("refused: the view is not asked for by the width of the field")  # fmt: skip
        per_px = experiment_framer.SRC_HFOV / state["size"][0]

        def asked(place):
            across = float(experiment_framer.expected_diameter(state["geometry"], [place])[0])  # fmt: skip
            lens = across * per_px * cfg.view_width_m / max(float(state["ball_m"]), 0.05)  # fmt: skip
            return float(np.clip(lens, cfg.lens_min_deg, cfg.lens_max_deg))

        found = exit_hold.exits(frames, times, np.asarray(confidence) >= 1.0, positions, polygon)  # fmt: skip
        field = Field(camera_model, polygon, state["size"])
        state["frames"] = np.asarray(frames)
        notes["holds"] = holds(found, frames, positions, field, asked, cfg.lens_max_deg, per_px)  # fmt: skip
        return given(notes["holds"], positions, xy, sure)

    def wide_solve(terms, *more, label="", **named):
        if label == "lens":
            terms = [(widened(t[0], state["first"], notes["holds"], state["frames"]), *t[1:]) for t in terms]  # fmt: skip
            notes["lens solves"] = notes.get("lens solves", 0) + 1
        return solve(terms, *more, label=label, **named)

    exit_hold.held, experiment_framer.l1_path_chunked = held, wide_solve


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)  # fmt: skip
    for name in ("product", "finds", "field", "out"):
        ap.add_argument(f"--{name}", type=Path, required=True)
    ap.add_argument("--fps", type=float, required=True)
    ap.add_argument("--frames", type=int, required=True)
    ap.add_argument("--policy", choices=POLICIES, required=True)
    ap.add_argument("--view", choices=("auto", "closer", "wider"), default="auto")
    ap.add_argument("--size", type=int, nargs=2, default=(7680, 2160))
    a = ap.parse_args(argv)
    git = ["git", "-C", str(a.product)]
    commit = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
    if subprocess.check_output([*git, "status", "--porcelain"], text=True).strip():
        raise SystemExit("refused: the product checkout is not clean")
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(a.product))
    from video_grouper.pipeline.steps import clip_framer  # noqa: PLC0415

    if not Path(clip_framer.__file__).resolve().is_relative_to(a.product.resolve()):
        raise SystemExit(f"refused: the product came from {clip_framer.__file__}")
    finds, people, small = (json.loads((a.finds / n).read_bytes()) for n in ("finds.json", "people.json", "hare_finds.json"))  # fmt: skip
    finds = finds["frames"]
    if not finds.keys() == people.keys() == small.keys():
        raise SystemExit("refused: the finds, the players and the small model's finds are not of the same looks")  # fmt: skip
    art = {"src_w": a.size[0], "src_h": a.size[1], "fps": a.fps, "n_frames": a.frames, "frames": finds, "people": people,
           "hare_finds_frames": small, "hare": {"way": "b-hare2s-prev"}}  # fmt: skip
    field = json.loads(a.field.read_bytes())
    a.out.mkdir(parents=True, exist_ok=False)
    (a.out / "field.json").write_text(json.dumps({"polygon": field.get("field_polygon", field.get("polygon"))}))  # fmt: skip
    notes: dict = {}
    install(a.policy, notes)
    settings = clip_framer.ClipFramerSettings(
        select_clip_framer=True,
        select_framer_view=a.view,
        select_framer_hold_exits=a.policy in EXITS,
    )
    tick = time.time()
    clip_framer.solve_clip_framer(art, str(a.out / "field.json"), a.out / "trajectory.json", settings)  # fmt: skip
    if "chosen" not in notes or (a.policy in EXITS) != (notes.get("lens solves") == 1) or (a.policy == "exit-away") != ("guard" in notes):  # fmt: skip
        raise SystemExit("refused: the policy was not the one that ran")
    (a.out / "chosen.json").write_text(json.dumps(notes["chosen"]))
    (a.out / "holds.json").write_text(json.dumps(notes.get("holds", [])))
    if "guard" in notes:
        (a.out / "guard.json").write_text(json.dumps(notes["guard"]))
    track = json.loads((a.out / "clip-framer-track.json").read_bytes())
    path = {}
    for t, xy in zip(track["frames"], track["ball_xy"], strict=True):
        if xy is not None:
            seen = any(math.dist(r[:2], xy) <= 30 for r in finds[str(t)])
            path[str(t)] = [float(xy[0]), float(xy[1]), "chosen" if seen else "interp"]
    (a.out / "hare-track-evidence.json").write_text(json.dumps({"variant": "chosen", "final": path}))  # fmt: skip
    config = json.loads((a.out / "clip-framer-diagnostics.json").read_bytes())["path_config"]  # fmt: skip
    receipt = {"product": commit, "policy": a.policy, "view": [config[k] for k in ("view_width_m", "lens_min_deg", "lens_max_deg")], "looks": len(finds),
               "holds": len(notes.get("holds", [])), "kept": sum(h["kept"] for h in notes.get("holds", [])), "seconds": round(time.time() - tick, 1)}  # fmt: skip
    (a.out / "receipt.json").write_text(json.dumps(receipt))
    print(json.dumps(receipt), flush=True)


if __name__ == "__main__":
    main()
