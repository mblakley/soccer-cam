"""The tortoise and hare loop on labelled stretches of unseen games.

The hare runs on every frame, on a crop placed where its own last answers say the ball should be.
When it has lost the ball, the tortoise (the full-field detector) searches the whole frame and
restarts it, and the hare then works backwards through the frames it missed. Scored at the
labelled frames only, against the person's positions.

A test run replays the committed intervals (``--intervals loop_intervals.json``), so every model
sees the same frames whatever has been labelled since: per stretch an unscored lead-in of 181 to
200 frames, the scored span, then 40 frames plus the model's lookahead. Only the labelled times
are scored, against the answers of the benchmark's own labelling set: a missing answer, or one the
game file disagrees with, is refused. A stretch whose replay did not decode in full is left out and
listed. Ball-in-frame is measured under the production camera (with the field depth production
gives the planner), the same camera held at a 52 degree view, and (model-free) a camera standing
still on the field centre at 52 degrees. The run folder's manifest must record the same hold-out
and the hash of its ``hare.onnx``.

``--holdout`` is required. ``--role train`` runs the loop on stretches around the labels of
training games to collect wrong claims; held games are refused there, and held frames are neither
read nor claimed.
"""

import argparse
import collections
import concurrent.futures
import hashlib
import json
import queue
import shutil
import threading
from pathlib import Path

import cv2
import numpy as np

from training.data_prep.game_sidecars import (
    ACTIONS,
    held_global_frames,
    label_verdicts,
    read_set_answers,
    review_set_rows,
)
from training.data_prep.holdout_args import add_holdout_args
from training.experiments.hare.common import (
    HELD_CLEAR,
    STRIDE,
    active_ranges,
    add_extra_channels,
    build_input,
    decode_top,
    depth_band,
    keep_active,
    load_hare_holdout,
    near_held,
    preprocess,
    refuse_role,
    verdict_tuples,
)

MAIN = "w20"  # the version the owner asked for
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
FPS = 20.0
VMAX_M_S = (
    35.0  # a hard kick; a ball cannot leave this circle in the time it was out of sight
)
REACH_SLACK_M = 3.0  # label, mapping and the ball's height above the ground
RING = [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)]
LEAD_IN = (181, 200)  # unscored frames replayed before a fixed stretch
TAIL = 40  # frames replayed after it, so the look-back and the camera see what follows
FIXED_HFOV = 52.0  # the fixed-width camera's view, degrees
CONFLICT_FLOOR_PX = 6.0  # two positions on one frame may always differ by this much
LADDER = {"near": 3, "local": 8, "every": 4, "ring": 160}
FORWARD = ("hare", "tortoise", "local", "ring")  # answers the loop gave going forwards
PEAKS = (
    5  # hare peaks kept per crop (local maxima), for choosers that look past the best
)
PEAK_FLOOR = 0.05
# (a) Kalman-style gate. The ball is expected within ``floor + d * (spread + v * n)`` px of
# the prediction, d the expected ball diameter there, n the frames since it was last seen and
# v the velocity uncertainty in diameters per frame: small on a confident track, large after a
# restart or a switch and where players move near the ball (a kick). A peak inside the gate is
# preferred to a stronger one outside; a weaker peak (``low``) counts only inside a confident
# gate; leaving the gate takes ``switch``. Set before any result, not fitted.
KALMAN = {
    "spread": 1.5,  # diameters: position error of a find
    "v_confident": 2.0,  # diameters per frame on a confident track
    "v_unsure": 8.0,  # about a hard kick (35 m/s is 8 diameters a frame at 20 fps)
    "shrink": 0.6,  # velocity uncertainty per hit inside the gate, down to v_confident
    "floor_px": 16.0,
    "player_share": 0.12,  # share of the patch (6 diameters) that changed: players near
    "low": 0.15,
    "switch": 0.6,
    "confident_hits": 3,
}
# (b) the carried velocity decays by this per missed frame; a doubtful jump (a take further
# than ``JUMP_DIAMETERS`` from the prediction, or a switch) carries none
VDECAY = 0.5
JUMP_DIAMETERS, JUMP_FLOOR_PX = 4.0, 24.0
# (c) the full-field detector's restart, ranked (never thresholded) by: inside the outline, not
# a spot it listed at least ``spot_frames`` earlier (a spare ball), moving, and near the last
# position the hare followed with confidence (fading over ``memory_s``)
RESTART = {
    "outside": 0.6,
    "spot": 0.5,
    "spot_frames": 40,
    "still": 0.8,
    "near": 1.0,
    "credible_hits": 5,
    "memory_s": 5.0,
}
# The rule: a frame the hare cannot find is skipped; after `patience` frames in a row without
# the ball the full-field detector looks. 10 frames is half a second at 20 fps.
VARIANTS: dict[str, dict] = {
    # wait `patience` frames without the ball (20 = 1 s) before the full-field detector looks,
    # then go back over up to `back` frames with the hare
    "w20": {"patience": 20},
    "w40": {"patience": 40},
    # looking harder first: a ring of crops around, then the detector on just the tiles around
    "ladder_w20": {"patience": 20, "ladder": LADDER},
    "ladder_w40": {"patience": 40, "ladder": LADDER},
    "ladder_w60": {"patience": 60, "ladder": LADDER},
    # a candidate the ball could not have reached since it was last seen is dropped
    "w10_reach": {"patience": 10, "vmax": VMAX_M_S},
    "w20_reach": {"patience": 20, "vmax": VMAX_M_S},
    "w20_reach_game_ball": {"patience": 20, "vmax": VMAX_M_S, "pick": "game_ball"},
    # going back over the gap every 2nd or 4th frame and filling in between
    "ladder_w40_stride2": {"patience": 40, "ladder": LADDER, "back_stride": 2},
    "ladder_w40_stride4": {"patience": 40, "ladder": LADDER, "back_stride": 4},
    # loop changes tested one at a time against w20, then together (a: kal, b: vdecay,
    # c: restart); every version also gets the framer's tracker over its own rows (d)
    "w20_kal": {"patience": 20, "kalman": KALMAN},
    "w20_vdecay": {"patience": 20, "vdecay": VDECAY},
    "w20_restart": {"patience": 20, "restart": RESTART},
    "w20_kal_vdecay": {"patience": 20, "kalman": KALMAN, "vdecay": VDECAY},
    "w20_kal_restart": {"patience": 20, "kalman": KALMAN, "restart": RESTART},
    "w20_vdecay_restart": {"patience": 20, "vdecay": VDECAY, "restart": RESTART},
    "w20_kal_vdecay_restart": {
        "patience": 20,
        "kalman": KALMAN,
        "vdecay": VDECAY,
        "restart": RESTART,
    },
    # (e) the two-anchor look-back, alone and with the others
    "w20_anchor": {"patience": 20, "anchor": True},
    "w20_vdecay_anchor": {"patience": 20, "vdecay": VDECAY, "anchor": True},
    "w20_kal_vdecay_anchor": {
        "patience": 20,
        "kalman": KALMAN,
        "vdecay": VDECAY,
        "anchor": True,
    },
    "w20_kal_vdecay_restart_anchor": {
        "patience": 20,
        "kalman": KALMAN,
        "vdecay": VDECAY,
        "restart": RESTART,
        "anchor": True,
    },
}
FRAMER = "_framer"  # suffix: the framer's tracker choosing over that version's rows
# (f) the two-anchor repair after the review: only credible anchors, the search aimed along
# the line between them, short supported holes filled, a robust velocity from real finds.
# Each part alone and all together (the trigger and the anchors are shared).
REPAIR_LATER_SCORE = 0.6  # a later anchor this strong needs no corroboration
REPAIR_CORROBORATE = 2  # ... otherwise this many consistent finds after it
REPAIR_CONSISTENT = (
    3  # finds in a row, no switch or doubtful jump, before an earlier anchor
)
REPAIR_REACQUIRE = 3  # a hare find after at least this many misses triggers a repair
REPAIR_FILL = 4  # holes of at most this many frames between real finds are filled
REPAIR_VEL_FRAMES = (
    5  # the velocity from real finds in this many frames, at least 3 of them
)
REPAIR_TURN_DEG = 60.0  # a turn this sharp within them (contact, bounce): no velocity
REPAIR_PARTS = {
    "aim": {"aim": True, "fill": False, "velocity": False},
    "fill": {"aim": False, "fill": True, "velocity": False},
    "vel": {"aim": False, "fill": False, "velocity": True},
    "repair": {"aim": True, "fill": True, "velocity": True},
}
GENUINE = (
    "hare",
    "back",
    "tortoise",
    "local",
    "ring",
)  # found, not filled in
# every forward version with each repair part: e.g. w20_repair_aim, w20_vdecay_repair
for _base in [k for k in VARIANTS if k == "w20" or k.startswith("w20_")]:
    if "anchor" in _base:
        continue
    for _part, _cfg in REPAIR_PARTS.items():
        _name = f"{_base}_repair" if _part == "repair" else f"{_base}_repair_{_part}"
        VARIANTS[_name] = {**VARIANTS[_base], "repair": _cfg}


def _r(v, nd: int = 3):
    """A trace value as plain JSON: numbers rounded, arrays and tuples as lists."""
    if v is None or isinstance(v, bool | str):
        return v
    if isinstance(v, list | tuple | np.ndarray):
        return [_r(x, nd) for x in v]
    return round(float(v), nd)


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
        ladder=None,
        local=None,
        back_stride=1,
        world=None,
        vmax=None,
        slack_m=REACH_SLACK_M,
        fps=FPS,
        trace=False,
        kalman=None,
        vdecay=None,
        restart=None,
        anchor=False,
        repair=None,
        diameter=None,
        inside=None,
        motion=None,
    ):
        self.hare, self.tortoise = hare, tortoise
        # loop changes (each None = the old behaviour): ``kalman`` the gate (KALMAN), ``vdecay``
        # the velocity's decay per miss (VDECAY), ``restart`` the full-field detector's ranking
        # (RESTART). ``diameter((x, y))`` the expected ball diameter in px, ``inside(x, y)`` in
        # the outline, ``motion(t, x, y, half)`` the share of a patch that changed.
        self.kalman, self.vdecay, self.restart = kalman, vdecay, restart
        # (e) ``anchor``: the look-back aims each earlier frame along the line from the last
        # good position before the gap to the strong find after it, and the repaired path, not
        # a zero velocity, carries the forward state on
        self.anchor = anchor
        self.last_good: tuple | None = None  # (t, (x, y)) of the last hare find
        # (f) ``repair``: one of REPAIR_PARTS
        self.repair = repair
        self.consistent = 0  # consistent finds in a row
        self.earlier: tuple | None = None  # (t, (x, y)): credible earlier anchor
        self.pending: dict | None = None  # a later anchor waiting for corroboration
        # the forward answer at each frame as the loop gave it, before any repair
        self.forward: dict[int, tuple] = {}
        self.diameter, self.inside, self.motion = diameter, inside, motion
        self.v_unc = (kalman or {}).get("v_unsure", 0.0)  # diameters per frame
        self.hits = 0  # hare finds in a row since the last restart, switch or miss
        self.credible = None  # (x, y, t): last position followed with confidence
        self.b_spots: list[tuple] = []  # (t, x, y) of everything the tortoise listed
        # every peak and candidate this version saw, per frame, for the framer's tracker
        self.rows: dict[int, list] = collections.defaultdict(list)
        # trace=True: one record per frame in ``self.trace`` (state before the step, every
        # crop the hare looked at and why its peak was or was not taken, what the tortoise
        # listed, and the forward answer before any look-back). Changes no decision.
        self.trace: list[dict] | None = [] if trace else None
        self._rec: dict | None = None
        # an eye that looks harder before it gives up: ``ladder`` = {"near": frames lost before
        # the hare also looks at a ring of places around, "local": frames lost before the
        # full-field detector looks at just the tiles around the ball (every ``every`` frames),
        # "ring": distance in px}; ``local(t, centre) -> (candidates, tiles)``
        self.ladder, self.local = ladder, local
        self.back_stride = back_stride  # look back every n-th frame and fill in between
        self.crops = self.local_calls = self.local_tiles = 0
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
        # a ball cannot be anywhere: after `dt` seconds it is within vmax * dt (+ slack) metres
        # of where it was last seen. `world(x, y) -> (X, Y)` metres on the pitch; None = no gate.
        self.world, self.vmax, self.slack_m, self.fps = world, vmax, slack_m, fps
        self.seen_t = None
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
        pool = [c for c in pool if self._reachable(c[0], c[1], t)]
        if self._rec is not None:
            self._rec["tortoise"] = {
                "cands": [_r(c) for c in cands],
                "boosted": [_r(self._boosted(c[0], c[1], c[2])) for c in cands],
                "pool": len(pool),
            }
        self.rows[t] += [(c[0], c[1], c[2]) for c in cands]
        if self.restart is not None:
            weights = [self._restart_weight(c, t) for c in pool]
            if self._rec is not None:
                self._rec["tortoise"]["restart_weights"] = _r(weights)
            self.b_spots += [(t, c[0], c[1]) for c in cands]
            if not pool:
                return None
            best = int(
                np.argmax([c[2] * w for c, w in zip(pool, weights, strict=True)])
            )
            return tuple(pool[best][:3])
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

    def _diam(self, xy) -> float:
        """Expected ball diameter in px at ``xy`` (6 px when unknown), kept in 3 to 80."""
        if self.diameter is None:
            return 6.0
        d = float(self.diameter((float(xy[0]), float(xy[1]))))
        return float(np.clip(d, 3.0, 80.0)) if np.isfinite(d) else 6.0

    def _restart_weight(self, c, t) -> float:
        """(c) How much a full-field candidate's score counts at a restart (soft, never 0):
        outside the outline (a real far-side ball often is), on a spot listed well before (a
        spare ball), not moving, near the last confidently followed position."""
        r, w = self.restart, 1.0
        if self.inside is not None and not self.inside(c[0], c[1]):
            w *= r["outside"]
        d = self._diam(c[:2])
        if any(
            t - s >= r["spot_frames"] and np.hypot(x - c[0], y - c[1]) <= max(2 * d, 12)
            for s, x, y in self.b_spots
        ):
            w *= r["spot"]
        if len(c) > 3 and c[3] is not None:
            # changed px in the 24 px patch against the ball's own area: a moving ball changes
            # about twice its area, a still one next to nothing
            changed = c[3] * 24 * 24
            if changed < min(0.5 * np.pi * d * d / 4, 0.25 * 24 * 24):
                w *= r["still"]
        if self.credible is not None:
            cx, cy, ct = self.credible
            near = float(np.exp(-((np.hypot(c[0] - cx, c[1] - cy) / RETURN_PX) ** 2)))
            fade = float(np.exp(-(t - ct) / (r["memory_s"] * self.fps)))
            w *= 1.0 + r["near"] * near * fade
        return w

    def _predict(self) -> np.ndarray:
        """Where the ball should be now. Old loop: the last velocity carried for every frame
        since the last find; (b) the velocity decays by ``vdecay`` per missed frame."""
        n = self.lost + 1
        if self.vdecay is None or self.vdecay == 1.0:
            return self.pos + self.vel * n
        d = self.vdecay
        return self.pos + self.vel * ((1 - d**n) / (1 - d))

    def _gate(self, t, centre, found):
        """(a) The hare's peak to take on this crop and how: ``(peak, "in")`` inside the gate,
        ``(peak, "switch")`` a strong one outside it, or ``(None, None)``."""
        if found is None:
            return None, None
        k = self.kalman
        peaks = [
            np.asarray(p, float)
            for p in (getattr(self.hare, "last_peaks", None) or [found])
        ]
        d = self._diam(centre)
        v = self.v_unc
        near_players = False
        if self.motion is not None:
            share = self.motion(t, centre[0], centre[1], int(max(24, 3 * d)))
            near_players = share is not None and share >= k["player_share"]
            if near_players:
                v = max(v, k["v_unsure"])
        gate = min(self.reach, k["floor_px"] + d * (k["spread"] + v * (self.lost + 1)))
        bar = k["low"] if self.hits >= k["confident_hits"] else self.accept
        best, best_v = None, -1.0
        for p in peaks:
            dist = float(np.hypot(*(p[:2] - centre)))
            if dist <= gate and p[2] >= bar:
                value = p[2] * float(np.exp(-0.5 * (dist / gate) ** 2))
                if value > best_v:
                    best, best_v = p, value
        how = "in" if best is not None else None
        if best is None:
            out = [
                p
                for p in peaks
                if p[2] >= k["switch"] and np.hypot(*(p[:2] - centre)) <= self.reach
            ]
            if out:
                best, how = max(out, key=lambda p: p[2]), "switch"
        if self._rec is not None:
            self._rec["gate"] = {
                "px": _r(gate),
                "players": near_players,
                "bar": bar,
                "how": how,
                "took": _r(best),
            }
        return best, how

    def _reachable(self, x, y, t) -> bool:
        if (
            self.world is None
            or self.vmax is None
            or self.pos is None
            or self.seen_t is None
        ):
            return True
        there, here = self.world(x, y), self.world(*self.pos)
        reach = self.vmax * max(t - self.seen_t, 0) / self.fps + self.slack_m
        return bool(np.hypot(there[0] - here[0], there[1] - here[1]) <= reach)

    def _h(self, t, centre, phase="forward"):
        self.crops += 1
        found = self.hare(t, centre)
        peaks = (getattr(self.hare, "last_peaks", None) or [found]) if found else []
        self.rows[t] += [tuple(p) for p in peaks]
        if self._rec is not None:
            peak = None if found is None else np.asarray(found, float)
            reason = (
                "no_frame"
                if peak is None
                else "low_score"
                if self._boosted(peak[0], peak[1], peak[2]) < self.accept
                else "too_far"
                if np.hypot(*(peak[:2] - np.asarray(centre, float))) > self.reach
                else "taken"
            )
            self._rec["looks"].append(
                {
                    "phase": phase,
                    "t": t,
                    "centre": _r(centre),
                    "crop": _r(getattr(self.hare, "last_crop", None)),
                    "peak": _r(found),
                    "peaks": _r(peaks),
                    "boosted": None
                    if peak is None
                    else _r(self._boosted(peak[0], peak[1], peak[2])),
                    "reason": reason,
                }
            )
        return found

    def _take(self, t, found, source):
        self.pos, self.vel, self.lost = np.asarray(found[:2], float), np.zeros(2), 0
        self.v_unc, self.hits = (self.kalman or {}).get("v_unsure", 0.0), 0
        self.seen_t = t
        self.out[t] = (*self.pos, source)
        self._look_back(t)

    def _ladder_step(self, t, centre) -> bool:
        """The next, closer look when the hare has not found the ball at the expected place."""
        lad = self.ladder
        if self.lost < lad["near"]:
            return False
        if self.lost < lad["local"]:
            r, best = lad["ring"], None
            for dx, dy in RING:
                c = centre + np.array([dx * r, dy * r], float)
                f = self._h(t, c, "ring")
                if f is not None and self._near(np.asarray(f, float), c):
                    if best is None or f[2] > best[2]:
                        best = f
            if best is None:
                return False
            self._take(t, best, "ring")
            return True
        if self.local is None or (self.lost - lad["local"]) % lad["every"]:
            return False
        cands, tiles = self.local(t, centre)
        if self._rec is not None:
            self._rec["local"] = [_r(c) for c in cands]
        self.local_calls += 1
        self.local_tiles += tiles
        pool = [
            c
            for c in cands
            if self._boosted(c[0], c[1], c[2]) >= self.accept
            and np.hypot(c[0] - centre[0], c[1] - centre[1]) <= lad.get("reach", 400)
        ]
        if not pool:
            return False
        self._take(t, max(pool, key=lambda c: c[2]), "local")
        return True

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
        if self.trace is None:
            self._step(t)
            self._keep_forward(t)
            return
        self._rec = {
            "t": t,
            "pos": _r(self.pos),
            "vel": _r(self.vel),
            "lost": self.lost,
            "since_tortoise": self.since_tortoise,
            "game_ball": self.game_ball,
            "looks": [],
            "tortoise": None,
        }
        try:
            self._step(t)
            self._keep_forward(t)
        finally:
            rec, self._rec = self._rec, None
            got = self.out.get(t)
            # the forward answer: a look-back only fills frames before t
            rec["forward"] = None if got is None else [*_r(got[:2]), got[2]]
            rec["after"] = {"pos": _r(self.pos), "vel": _r(self.vel), "lost": self.lost}
            rec["calls"] = self.tortoise_calls
            self.trace.append(rec)

    def _keep_forward(self, t: int):
        got = self.out.get(t)
        if got is not None and got[2] in FORWARD:
            self.forward[t] = got

    def _step(self, t: int):
        self._passed_through_the_middle()
        self.since_tortoise += 1
        if self.check and self.since_tortoise >= self.check and self.pos is not None:
            if self._second_opinion(t):
                return
        if self.pos is not None and self.lost < self.patience:
            centre = self._predict()
            found = self._h(t, centre)  # None when a frame is missing
            how = None
            if self.kalman is not None:
                found, how = self._gate(t, centre, found)
                ok = found is not None
            else:
                ok = found is not None and self._near(np.asarray(found, float), centre)
            if ok:
                found = np.asarray(found, float)
                step_px = np.hypot(*(found[:2] - self.pos)) / (self.lost + 1)
                if self.pick == "game_ball" and step_px >= TRACK_SPEED_PX:
                    self.moved += 1
                    if self.moved >= TRACK_FRAMES:
                        self.game_ball = True
                jump = np.hypot(*(found[:2] - centre))
                doubtful = how == "switch" or jump > max(
                    JUMP_DIAMETERS * self._diam(centre), JUMP_FLOOR_PX
                )
                if self.vdecay is not None and doubtful:
                    self.vel = np.zeros(2)  # (b) a doubtful jump carries no velocity
                else:
                    self.vel = 0.5 * self.vel + 0.5 * (found[:2] - self.pos) / (
                        self.lost + 1
                    )
                if self.kalman is not None:
                    k = self.kalman
                    if how == "switch":
                        self.v_unc, self.hits = k["v_unsure"], 0
                    else:
                        self.v_unc = max(k["v_confident"], self.v_unc * k["shrink"])
                self.hits += 1
                if (
                    self.restart is not None
                    and self.hits >= self.restart["credible_hits"]
                ):
                    self.credible = (float(found[0]), float(found[1]), t)
                missed = self.lost
                self.pos, self.lost, self.seen_t = found[:2], 0, t
                self.out[t] = (*found[:2], "hare")
                self.last_good = (t, found[:2].copy())
                if self.repair is not None:
                    self._repair_after_find(t, found, missed, doubtful)
                return
            self.lost += 1
            self.hits = 0
            self.consistent = 0
            self._drop_pending()
            if self.ladder and self._ladder_step(t, centre):
                return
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
        self.v_unc, self.hits = (self.kalman or {}).get("v_unsure", 0.0), 0
        self.seen_t = t
        self.out[t] = (*self.pos, "tortoise")
        if self.repair is not None:
            self.consistent = 0
            self._later_anchor(t, found[2], doubtful=False)
            return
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
        self.seen_t = t
        self.out[t] = (*self.pos, "tortoise")
        self._look_back(t, redo=self.check)
        return True

    def _look_back(self, t: int, redo: int = 0):
        start = np.asarray(
            self.out[t][:2], float
        )  # the find at t (the position, unless late)
        centre, misses = start, 0
        later, later_at = start, t
        before = self.last_good if self.anchor else None
        if before is not None and not (t - self.back <= before[0] < t):
            before = None  # the last good find is outside the look-back
        for s in range(t - 1, max(t - self.back, 0) - 1, -self.back_stride):
            if s in self.out and t - s > redo:
                break
            if before is not None:
                if s <= before[0]:
                    break
                # (e) on the line from the last good position to the latest find
                w = (s - before[0]) / (later_at - before[0])
                centre = before[1] + w * (later - before[1])
            found = self._h(s, centre, "back")
            if found is None:  # the frame is no longer held
                break
            found = np.asarray(found, float)
            if self._near(found, centre):
                centre, misses = found[:2], 0
                self.out[s] = (*found[:2], "back")
                for u in range(s + 1, later_at):  # the frames stepped over
                    if u not in self.out:
                        w = (later_at - u) / (later_at - s)
                        self.out[u] = (*(w * found[:2] + (1 - w) * later), "interp")
                later, later_at = found[:2], s
            elif before is None:
                misses += 1
                if misses >= self.patience:
                    break
        if before is None:
            return
        for u in range(before[0] + 1, later_at):  # the rest from the repaired line
            if u not in self.out:
                w = (u - before[0]) / (later_at - before[0])
                self.out[u] = (*(before[1] + w * (later - before[1])), "interp")
        # the repaired path's recent motion, not zero, carries the forward state on
        span = [u for u in range(t - 8, t - 1) if u in self.out]
        u = span[0] if span else before[0]
        there = np.asarray(self.out[u][:2], float) if span else before[1]
        self.vel = (np.asarray(self.pos, float) - there) / (t - u)
        self.last_good = (t, np.asarray(self.pos, float).copy())

    # ------------------------------------------------------------ (f) repair

    def _repair_after_find(self, t, found, missed, doubtful):
        """After a forward hare find: keep the run of consistent finds and the credible
        earlier anchor; a find after several misses is a later anchor; a pending later anchor
        is corroborated by consistent finds."""
        self.consistent = 0 if doubtful else self.consistent + (1 if missed == 0 else 0)
        if missed >= REPAIR_REACQUIRE:
            self.consistent = 0 if doubtful else 1
            self._later_anchor(t, found[2], doubtful)
            return
        if self.pending is not None:
            # the first find after the anchor has no velocity to agree with yet
            if doubtful and self.pending["seen"] > 0:
                self._drop_pending()
            else:
                self.pending["seen"] += 1
                if self.pending["seen"] >= REPAIR_CORROBORATE:
                    p, self.pending = self.pending, None
                    self._repair(p["t"], p["earlier"], now=t)
        if self.consistent >= REPAIR_CONSISTENT:
            self.earlier = (t, np.asarray(found[:2], float).copy())

    def _later_anchor(self, t, score, doubtful):
        """A find after a gap: repair now when it is strong, else after corroboration (the
        one-sided look-back runs now for a restart, as before)."""
        earlier = self.earlier
        if doubtful:
            earlier = None
        if score >= REPAIR_LATER_SCORE:
            self._repair(t, earlier, now=t)
            return
        self.pending = {
            "t": t,
            "earlier": earlier,
            "seen": 0,
            "restart": self.out[t][2] == "tortoise",
        }

    def _drop_pending(self):
        """A later anchor that was not corroborated: a restart gets the ordinary look-back
        it would have had (from its own frame), a hare find nothing."""
        p, self.pending = self.pending, None
        if p is not None and p["restart"]:
            self._look_back(p["t"])

    def _plausible(self, a, b, dt) -> bool:
        """Could one ball travel from ``a`` to ``b`` in ``dt`` frames?"""
        if self.world is None:
            return True
        wa, wb = self.world(*a), self.world(*b)
        reach = VMAX_M_S * dt / self.fps + self.slack_m
        return bool(np.hypot(wa[0] - wb[0], wa[1] - wb[1]) <= reach)

    def _repair(self, t, earlier, now):
        """Walk back from the later anchor at ``t``. ``aim``: crops placed on the line to the
        credible earlier anchor, the peak chosen by score and closeness to it. ``fill``: only
        holes of at most REPAIR_FILL frames between real finds are filled. ``velocity``: the
        forward velocity from real finds near ``now``. Backward patience and the bar are as
        before; a missing frame leaves the gap open."""
        part = self.repair
        b = np.asarray(self.out[t][:2], float)
        if earlier is not None and not (
            t - self.back <= earlier[0] < t
            and self._plausible(earlier[1], b, t - earlier[0])
        ):
            earlier = None
        later, later_at, misses = b, t, 0
        for s in range(t - 1, max(t - self.back, 0) - 1, -1):
            if earlier is not None and s <= earlier[0]:
                break
            if s in self.out and self.out[s][2] != "interp":
                break
            if part["aim"] and earlier is not None:
                w = (s - earlier[0]) / (later_at - earlier[0])
                centre = earlier[1] + w * (later - earlier[1])
            else:
                centre = later
            found = self._h(s, centre, "back")
            if found is None:
                break
            pick = None
            if part["aim"] and earlier is not None:
                d = self._diam(centre)
                spread = max(2.0 * d, 16.0)
                best = -1.0
                for q in getattr(self.hare, "last_peaks", None) or [found]:
                    q = np.asarray(q, float)
                    dist = float(np.hypot(*(q[:2] - centre)))
                    if q[2] >= self.accept and dist <= self.reach:
                        value = q[2] * float(np.exp(-0.5 * (dist / spread) ** 2))
                        if value > best:
                            pick, best = q, value
            elif self._near(np.asarray(found, float), centre):
                pick = np.asarray(found, float)
            if pick is None:
                misses += 1
                if misses >= self.patience:
                    break
                continue
            misses = 0
            self.out[s] = (*pick[:2], "back")
            self._fill(s, pick[:2], later_at, later, part["fill"])
            later, later_at = pick[:2], s
        if earlier is not None and part["fill"]:
            self._fill(earlier[0], earlier[1], later_at, later, True)
        if part["velocity"]:
            self.vel = self._robust_velocity(now)

    def _fill(self, a, pa, b, pb, short_only):
        """Straight line over the frames strictly between real finds at ``a`` and ``b``."""
        if short_only and b - a - 1 > REPAIR_FILL:
            return
        for u in range(a + 1, b):
            if u not in self.out or self.out[u][2] == "interp":
                w = (u - a) / (b - a)
                self.out[u] = (
                    *((1 - w) * np.asarray(pa) + w * np.asarray(pb)),
                    "interp",
                )

    def _robust_velocity(self, now) -> np.ndarray:
        """Median of pairwise slopes over the real finds in the last REPAIR_VEL_FRAMES frames
        (at least 3); zero with fewer, or when the path turns sharply within them."""
        pts = [
            (u, np.asarray(self.out[u][:2], float))
            for u in range(now - REPAIR_VEL_FRAMES + 1, now + 1)
            if u in self.out and self.out[u][2] in GENUINE
        ]
        if len(pts) < 3:
            return np.zeros(2)
        first = pts[1][1] - pts[0][1]
        last = pts[-1][1] - pts[-2][1]
        if np.hypot(*first) > 2 and np.hypot(*last) > 2:
            cos = float(first @ last / (np.hypot(*first) * np.hypot(*last)))
            if cos < np.cos(np.radians(REPAIR_TURN_DEG)):
                return np.zeros(2)
        slopes = [
            (pj - pi) / (tj - ti)
            for k, (ti, pi) in enumerate(pts)
            for tj, pj in pts[k + 1 :]
        ]
        return np.median(np.asarray(slopes), axis=0)


def lead_in(seed: int, game_id: str, start: int) -> int:
    """This stretch's lead-in length in ``LEAD_IN``: the same for every model and run."""
    digest = hashlib.sha256(f"{seed}:{game_id}:{start}".encode()).hexdigest()
    return LEAD_IN[0] + int(digest[:8], 16) % (LEAD_IN[1] - LEAD_IN[0] + 1)


def fixed_stretches(doc: dict, game_id: str, gj_bytes: bytes) -> list[dict]:
    """The committed replay of one game: per stretch the frames the loop runs over (``replay``,
    before the model's lookahead), the scored span and the labelled times (every ``step``-th
    frame of it)."""
    game = doc["games"].get(game_id)
    if game is None:
        raise SystemExit(f"refused: the intervals file has no stretches for {game_id}")
    if game["game_json_sha256"] != hashlib.sha256(gj_bytes).hexdigest():
        raise SystemExit(f"refused: {game_id} game.json changed since the intervals")
    step, n = int(doc["step"]), int(doc["labels_per_stretch"])
    out = []
    for start, end in game["stretches"]:
        times = [start + k * step for k in range(n)]
        if times[-1] != end:
            raise SystemExit(
                f"refused: {game_id} stretch {start}-{end} is not {n} labels {step} apart"
            )
        lead = lead_in(doc["seed"], game_id, start)
        out.append(
            {
                "scored": (start, end),
                "replay": (max(0, start - lead), end + TAIL),
                "times": times,
            }
        )
    return out


def check_model(run: Path, holdout) -> dict:
    """The run's manifest, after checking it was trained under this hold-out and that its
    ``hare.onnx`` is the file the training wrote."""
    man = json.loads((run / "manifest.json").read_bytes())
    rec = man.get("holdout") or {}
    if rec.get("sets") != sorted(holdout.sets) or rec.get("games") != sorted(
        holdout.games
    ):
        raise SystemExit(f"refused: {run} was not trained under this hold-out")
    sha = hashlib.sha256((run / "hare.onnx").read_bytes()).hexdigest()
    if man.get("onnx_sha256") != sha:
        raise SystemExit(f"refused: {run}/hare.onnx is not the file its manifest names")
    return man


def _agree(a, b, diameter) -> bool:
    """Do two ``(action, xy)`` verdicts say the same for scoring? Two positions do when they are
    at most one expected ball diameter apart (``diameter(xy)`` in px), or the floor if larger.
    """
    if (a[0] == "ball") != (b[0] == "ball"):
        return False
    if a[0] != "ball":
        return True
    apart = np.hypot(a[1][0] - b[1][0], a[1][1] - b[1][1])
    return apart <= max(CONFLICT_FLOOR_PX, diameter(a[1]))


def benchmark_labels(
    set_dir: Path, game_id: str, segments, times, verdicts, diameter, cannot_tell=()
):
    """``(balls {t: xy}, non-ball frames)`` at the benchmark times, from the answers of the
    benchmark's own labelling set. ``verdicts`` is the game file's: it supplies no answer, but a
    disagreement with it is refused, as is a time the set does not answer. A set holding an
    answer copied from another set is refused: every answer must be a direct judgement.
    ``cannot_tell`` are times the person judged and could not decide: neither a ball nor an
    empty frame, whatever any set or verdict says there. ``diameter(xy)`` is the expected ball
    diameter in px at a position."""
    manifest = json.loads((set_dir / "manifest.json").read_text(encoding="utf-8-sig"))
    if manifest.get("game_id") != game_id:
        raise SystemExit(f"refused: {set_dir.name} is not a set of {game_id}")
    answers = read_set_answers(set_dir / "labels.json")
    copied = [a for a in answers if a.get("copied_from")]
    if copied:
        raise SystemExit(
            f"refused: {set_dir.name}: {len(copied)} answers are copied from another set"
        )
    rows = review_set_rows(
        answers,
        manifest,
        segments,
        set_name=set_dir.name,
    )
    offs = {s["seg"]: int(s["global_offset"]) for s in segments}
    said: dict[int, list] = {}
    for r in rows:
        t = offs[r["seg"]] + r["f"]
        if t not in times or t in cannot_tell or r["a"] not in ACTIONS:
            continue
        xy = tuple(r["p"]) if r["a"] == "ball" else None
        said.setdefault(t, []).append((r["a"], xy))
        other = verdicts.get((r["seg"], r["f"]))
        if other is not None:
            said[t].append(other[:2])
    missing = sorted(set(times) - set(said) - set(cannot_tell))
    conflicting = sorted(
        t for t, v in said.items() if not all(_agree(v[0], x, diameter) for x in v[1:])
    )
    if missing or conflicting:
        raise SystemExit(
            f"refused: {set_dir.name}: no answer at {len(missing)} times {missing[:5]}, "
            f"conflicting verdicts at {conflicting[:5]}"
        )
    balls = {t: v[0][1] for t, v in said.items() if v[0][0] == "ball"}
    return balls, set(said) - set(balls)


def split_around(start: int, end: int, held, margin: int) -> list[tuple[int, int]]:
    """The pieces of ``start..end`` with no held frame within ``margin`` of them."""
    out, first = [], None
    for t in range(start, end + 1):
        if near_held(held, t, margin):
            if first is not None:
                out.append((first, t - 1))
            first = None
        elif first is None:
            first = t
    if first is not None:
        out.append((first, end))
    return out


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
    about 50 MB raw and about 1.5 MB compressed). Reading a compressed frame decodes it.

    ``jpeg_threads`` > 0 compresses on that many worker threads instead of inline (``cv2.imencode``
    releases the interpreter lock): the bytes are the same, so every frame read back is the same
    one; only the wait moves off the loop. At most ``2 * jpeg_threads + 2`` frames wait to be
    compressed, so memory stays bounded."""

    def __init__(
        self, keep: int, raw: int = 12, cache: int = 12, jpeg_threads: int = 0
    ):
        self.keep, self.raw, self.cache_size = keep, raw, cache
        self._raw = collections.OrderedDict()
        self._jpg: dict = {}  # bytes, or a Future of bytes when compressing off-thread
        self._decoded = collections.OrderedDict()
        self.generation = (
            0  # bumped by clear(): what was computed on earlier frames is stale
        )
        self._pool = (
            concurrent.futures.ThreadPoolExecutor(
                jpeg_threads, thread_name_prefix="jpeg"
            )
            if jpeg_threads > 0
            else None
        )
        self._waiting: collections.deque = collections.deque()
        self._max_waiting = 2 * jpeg_threads + 2

    @staticmethod
    def _compress(im) -> bytes:
        ok, buf = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 95])
        if not ok:
            raise RuntimeError("JPEG compression of a frame failed")
        return buf.tobytes()

    def add(self, t, img):
        self._raw[t] = img
        while len(self._raw) > self.raw:
            old, im = self._raw.popitem(last=False)
            if self._pool is None:
                ok, buf = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 95])
                if ok:
                    self._jpg[old] = buf.tobytes()
            else:
                fut = self._pool.submit(self._compress, im)
                self._jpg[old] = fut
                self._waiting.append(fut)
                while len(self._waiting) > self._max_waiting:
                    self._waiting.popleft().result()
        for old in [k for k in self._jpg if k < t - self.keep]:
            del self._jpg[old]
            self._decoded.pop(old, None)

    def stored_as(self, t) -> str:
        """``"r"`` while frame ``t`` is held as it is, ``"j"`` once it is a JPEG: the two read
        back as different pixels, so an answer computed on one is not the other's."""
        return "r" if t in self._raw else "j"

    def __contains__(self, t):
        return t in self._raw or t in self._jpg

    def __getitem__(self, t):
        if t in self._raw:
            return self._raw[t]
        if t in self._decoded:
            self._decoded.move_to_end(t)
            return self._decoded[t]
        data = self._jpg[t]
        if isinstance(data, concurrent.futures.Future):
            data = data.result()
        img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        self._decoded[t] = img
        while len(self._decoded) > self.cache_size:
            self._decoded.popitem(last=False)
        return img

    def values(self):
        return iter(self._raw.values())

    def clear(self):
        for fut in self._waiting:
            fut.result()
        self._waiting.clear()
        self._raw.clear()
        self._jpg.clear()
        self._decoded.clear()
        self.generation += 1


def prefetch(frames, depth: int):
    """The same ``(t, frame)`` pairs in the same order, decoded ``depth`` frames ahead on another
    thread (decoding releases the interpreter lock), so the loop does not wait for them. Memory is
    bounded by ``depth`` frames. A decode error reaches the loop where it would have. ``depth`` 0
    returns ``frames`` itself."""
    if depth <= 0:
        yield from frames
        return
    box: queue.Queue = queue.Queue(depth)
    stop = threading.Event()
    done = object()

    def put(item) -> bool:
        while not stop.is_set():
            try:
                box.put(item, timeout=0.1)
                return True
            except queue.Full:
                pass
        return False

    def work():
        try:
            for item in frames:
                if not put(("frame", item)):
                    return
            put(("end", done))
        except BaseException as e:  # noqa: BLE001 - handed to the loop
            put(("error", e))
        finally:
            close = getattr(frames, "close", None)
            if close:
                close()

    thread = threading.Thread(target=work, name="decode", daemon=True)
    thread.start()
    try:
        while True:
            kind, item = box.get()
            if kind == "end":
                return
            if kind == "error":
                raise item
            yield item
    finally:
        stop.set()
        thread.join()


class HareModel:
    """``share`` answers one question once: versions of the loop that put the hare on the same
    crop of the same frames (held the same way, as they were or as JPEGs) get the one answer,
    which is what a second run would give. Off by default."""

    def __init__(
        self,
        run: Path,
        session,
        keep: int,
        jpeg_threads: int = 0,
        share: bool = False,
    ):
        self.spec = json.loads((run / "manifest.json").read_bytes())["input"]
        self.session = session
        self.frames = FrameStore(keep, jpeg_threads=jpeg_threads)
        self.keep = keep
        self._shared: dict | None = {} if share else None
        self._shared_generation = -1
        self.shared_hits = 0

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
        if self._shared is None or any(
            t + o not in self.frames for o in self.spec["offsets"]
        ):
            return self._answer(t, centre)
        if self._shared_generation != self.frames.generation:
            self._shared.clear()
            self._shared_generation = self.frames.generation
        key = (
            t,
            float(centre[0]),
            float(centre[1]),
            tuple(self.frames.stored_as(t + o) for o in self.spec["offsets"]),
        )
        hit = self._shared.get(key)
        if hit is None:
            out = self._answer(t, centre)
            self._shared[key] = (out, self.last_crop, list(self.last_peaks))
            return out
        out, self.last_crop, peaks = hit
        self.last_peaks = list(peaks)
        self.shared_hits += 1
        return out

    def _answer(self, t, centre):
        sp = self.spec
        self.last_crop = None  # (x0, y0, size) of the crop looked at, for the trace
        self.last_peaks: list[tuple] = []
        if any(t + o not in self.frames for o in sp["offsets"]):
            return None
        c = sp["crop"]
        h, w = self.frames[t].shape[:2]
        x0 = int(np.clip(round(float(centre[0])) - c // 2, 0, w - c))
        y0 = int(np.clip(round(float(centre[1])) - c // 2, 0, h - c))
        self.last_crop = (x0, y0, c)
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
        # the crop's strongest local maxima in frame px, best first (the first is the answer)
        self.last_peaks = [
            (x0 + qx, y0 + qy, s) for qx, qy, s in top_peaks(heat[0, 0], off[0])
        ] or [(x0 + px, y0 + py, score)]
        return (x0 + px, y0 + py, score)


def top_peaks(heat: np.ndarray, off: np.ndarray, k: int = PEAKS, floor=PEAK_FLOOR):
    """Up to ``k`` local maxima (3x3) of one crop's heat scoring ``floor`` or more, as
    ``(x, y, score)`` in crop px, best first; decoded the way :func:`decode_top` decodes."""
    h = np.asarray(heat, np.float32)
    peak = (h == cv2.dilate(h, np.ones((3, 3), np.uint8))) & (h >= floor)
    ys, xs = np.nonzero(peak)
    order = np.argsort(-h[ys, xs])[:k]
    return [
        (
            float((xs[i] + 0.5 + off[0, ys[i], xs[i]]) * STRIDE),
            float((ys[i] + 0.5 + off[1, ys[i], xs[i]]) * STRIDE),
            float(h[ys[i], xs[i]]),
        )
        for i in order
    ]


class Chosen:
    """(d) A version's answers chosen by the framer's tracker: shaped like a Follower for the
    scoring (its costs are the version it chose from)."""

    def __init__(self, base, out):
        self.out = out
        self.tortoise_calls = base.tortoise_calls
        self.local_calls, self.local_tiles, self.crops = (
            base.local_calls,
            base.local_tiles,
            base.crops,
        )


def framer_choice(rows: dict, clip, geo, height, fps=FPS, merge_px=3.0) -> dict:
    """(d) The framer's tracker (``experiment_framer``: fixed responses removed, then the
    shortest path over the rows with field speed, miss and restart costs, short gaps bridged)
    run over every row a loop version saw in the stretch: its hare peaks and the full-field
    candidates. ``{t: (x, y, "framer")}``. It sees the whole stretch, so it chooses with
    lookahead the live loop does not have."""
    from video_grouper.inference.experiment_framer import (  # noqa: PLC0415
        FLOOR,
        ball_series,
        remove_fixed,
        track_ball,
    )

    ts = list(range(clip[0], clip[1] + 1))
    per = []
    for t in ts:
        kept: list[tuple] = []
        for x, y, s in sorted(rows.get(t, []), key=lambda p: -p[2]):
            if s >= FLOOR and all(
                np.hypot(x - a, y - b) > merge_px for a, b, _ in kept
            ):
                kept.append((float(x), float(y), float(s)))
        per.append(np.asarray(kept, float).reshape(-1, 3))
    times = np.asarray(ts, float) / fps
    per, _ = remove_fixed(times, per, height)
    choice, link = track_ball(times, per, geo)
    xy, _ = ball_series(times, per, choice, link, geo)
    return {
        t: (float(xy[i, 0]), float(xy[i, 1]), "framer")
        for i, t in enumerate(ts)
        if np.isfinite(xy[i]).all()
    }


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
    world=None,
    trace=False,
    diameter=None,
    inside=None,
    variants=None,
    prefetch_depth: int = 0,
):
    """One stretch: the loop's answers, the tortoise alone at the labelled frames, its searches,
    and the replay frames that did not decode. ``trace``: the ``MAIN`` version keeps a per-frame
    trace (``followers[MAIN].trace``). ``variants``: the versions to run (default all).
    ``prefetch_depth``: frames decoded ahead on another thread (0: in the loop)."""
    from training.data_prep.segment_decode import (  # noqa: PLC0415
        iter_frames_from_segments,
    )
    from video_grouper.inference.ball_detector import DetectorFrame  # noqa: PLC0415

    start, end = clip
    offsets = hare_model.spec["offsets"]
    ahead = max(offsets)
    wanted = range(
        max(0, start - 10 + min(offsets)), end + ahead + 1
    )  # 10 back, for motion
    segs = sorted(gj["segments"], key=lambda s: int(s["global_offset"]))
    for s in segs:
        first, n = int(s["global_offset"]), int(s["frames"])
        if first < wanted.stop and first + n > wanted.start:
            local = stage / f"{s['seg']}.mp4"
            if not local.exists():
                shutil.copy2(game_dir / local.name, local)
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

    from video_grouper.inference.detr_detector import (  # noqa: PLC0415
        MERGE_RADIUS,
        SCORE_FLOOR,
        TILE,
        TOP_K,
        decode,
        merge,
    )

    local_seen: dict[tuple, tuple] = {}

    def local(t, at):
        """The full-field detector on only the tiles that hold ``at``."""
        img = hare_model.frames[t]
        det = detector(img)
        tiles = [
            o
            for o in det.origins
            if o[0] <= at[0] < o[0] + TILE and o[1] <= at[1] < o[1] + TILE
        ] or [
            min(
                det.origins,
                key=lambda o: np.hypot(
                    o[0] + TILE / 2 - at[0], o[1] + TILE / 2 - at[1]
                ),
            )
        ]
        key = (t, tuple(tiles))
        if key not in local_seen:
            rows = []
            for ox, oy in tiles:
                tile = cv2.cvtColor(
                    img[oy : oy + TILE, ox : ox + TILE], cv2.COLOR_BGR2RGB
                )
                th, tw = tile.shape[:2]
                if th < TILE or tw < TILE:
                    tile = cv2.copyMakeBorder(
                        tile, 0, TILE - th, 0, TILE - tw, cv2.BORDER_CONSTANT
                    )
                out = det._run_tile(det._blob(tile))  # noqa: SLF001
                for cx, cy, s, d in decode(out[0], out[1], TILE, SCORE_FLOOR):
                    if cx < tw and cy < th:
                        rows.append((ox + cx, oy + cy, s, d))
            found = merge(rows, MERGE_RADIUS, TOP_K)
            local_seen[key] = [
                (
                    float(c[0]),
                    float(c[1]),
                    float(c[2]),
                    hare_model.moving(t, float(c[0]), float(c[1])),
                )
                for c in sorted(found, key=lambda c: -c[2])[:8]
            ]
        return local_seen[key], len(tiles)

    followers = {
        k: Follower(
            hare_model,
            search,
            centre=centre,
            local=local,
            world=world,
            trace=trace and k == MAIN,
            diameter=diameter,
            inside=inside,
            motion=lambda t, x, y, half: hare_model.moving(t, x, y, lag=4, half=half),
            **v,
        )
        for k, v in VARIANTS.items()
        if variants is None or k in variants
    }
    alone, decoded = {}, set()
    for t, img in prefetch(
        iter_frames_from_segments(
            stage, segs, list(wanted), int(gj.get("video_rotation", 0) or 0)
        ),
        prefetch_depth,
    ):
        decoded.add(t)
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
                if got is not None and got[2] in FORWARD:
                    away = now in empties or (
                        np.hypot(got[0] - labels[now][0], got[1] - labels[now][1]) > 30
                    )
                    if away:
                        kind = "empty" if now in empties else "other"
                        # the claim's own frame, not the newest decoded one
                        claims.append((kind, now, got, hare_model.frames[now]))
    return followers, alone, seen, sorted(set(wanted) - decoded)


def score_frame(t, clip, got, alone, label, diameter, forward=None):
    """One labelled frame. ``got`` is the final answer (after any look-back or repair);
    ``forward`` the answer the loop gave going forwards at that frame, kept before any repair
    (None: none given). Forward, backward finds and filled-in estimates are kept apart."""
    tol = max(diameter, MATCH_PX)

    def hit(p):
        return p is not None and bool(np.hypot(p[0] - label[0], p[1] - label[1]) <= tol)

    src = None if got is None else got[2]
    return {
        "t": t,
        "clip": clip[0],
        "forward": hit(forward),
        "forward_claim": forward is not None,
        "forward_wrong": forward is not None and not hit(forward),
        "back_find": src == "back" and hit(got),
        "interp_hit": src == "interp" and hit(got),
        "overwritten": hit(forward) and not hit(got),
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


def fixed_width_config(hfov: float = FIXED_HFOV):
    """The production planner held at one horizontal view, lost or not."""
    from video_grouper.inference.camera_planner import PlannerConfig  # noqa: PLC0415

    return PlannerConfig(
        zoom_base_deg=hfov,
        zoom_min_deg=hfov,
        zoom_max_deg=hfov,
        zoom_speed_gain_deg=0.0,
        zoom_depth_gain_deg=0.0,
        zoom_scale=1.0,
        deadball_hfov_deg=hfov,
        missing_hfov_deg=hfov,
    )


def _score_camera(view, commands, start, labels, scored):
    """``ball_in_frame`` rows for the labels inside ``scored``; ``commands[0]`` is frame ``start``."""
    from training.cli.framer_measure import ball_in_frame  # noqa: PLC0415

    rows = [
        {"frame": t, "action": "ball", "xy": labels[t]}
        for t in sorted(labels)
        if scored[0] <= t <= scored[1]
    ]
    return ball_in_frame(view, commands, start, rows)["rows"]


def framed_in_view(view, out, clip, labels, size, scored=None, config=None):
    """The ball framer on the loop's positions (a frame with no answer is no information),
    scored the way the renderer applies it: is the labelled ball inside the rendered frame.
    The camera is planned over ``clip``; the labels in ``scored`` (default: ``clip``) count."""
    from video_grouper.inference.camera_planner import plan_camera  # noqa: PLC0415
    from video_grouper.pipeline.steps.plan_camera import _depth01  # noqa: PLC0415

    start, end = clip
    path = [(out[t][0], out[t][1]) if t in out else None for t in range(start, end + 1)]
    commands = plan_camera(
        path,
        src_w=size[0],
        src_h=size[1],
        # the field depth production gives the zoom curve
        depth01=_depth01(path, np.asarray(view.polygon, float)),
        config=config,
    )
    return _score_camera(view, commands, start, labels, scored or clip)


def stationary_in_view(view, centre_xy, scored, labels):
    """The floor: a ``FIXED_HFOV`` camera standing still on the field centre."""
    command = (float(centre_xy[0]), float(centre_xy[1]), FIXED_HFOV)
    commands = [command] * (scored[1] - scored[0] + 1)
    return _score_camera(view, commands, scored[0], labels, scored)


def field_centre(geo, polygon):
    """The middle of the pitch in frame px (the outline's middle without a valid geometry)."""
    if geo.valid:
        middle = [[geo.field_length_m / 2, geo.field_width_m / 2]]
        return geo.world_to_image(np.array(middle, float))[0]
    p = np.asarray(polygon, float)
    return (p.min(axis=0) + p.max(axis=0)) / 2


def prune_stage(work: Path, segments, plan, done, lowest_offset: int) -> None:
    """Remove staged segments no stretch after ``done`` needs (the plan is in replay order), so
    a long replay holds a few segments on disk, not the game."""
    later = [p["replay"] for p in plan if p["replay"][0] > done["replay"][0]]
    start = min((r[0] for r in later), default=None)
    for s in segments:
        first, n = int(s["global_offset"]), int(s["frames"])
        needed = start is not None and first + n > start - 10 + lowest_offset
        local = work / f"{s['seg']}.mp4"
        if not needed and local.exists():
            local.unlink()


def write_mined(folder: Path, game_id: str, gj_bytes: bytes, rows: dict, held=()):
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
            if r["source"] not in FORWARD or near_held(held, r["t"]):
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
    crop = np.ascontiguousarray(img[y0 : y0 + size, x0 : x0 + size])  # BGR
    folder.mkdir(parents=True, exist_ok=True)
    name = f"{kind}_{t}_{int(got[0])}_{int(got[1])}_{got[2]}.jpg"
    cv2.imwrite(str(folder / name), crop)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--games", required=True, help='JSON [{"game_id", "game_dir"}]')
    ap.add_argument("--run", required=True, help="a hare run folder")
    ap.add_argument("--weights", required=True, help="the full-field detector")
    ap.add_argument("--out", required=True)
    ap.add_argument("--stage", required=True)
    ap.add_argument(
        "--intervals",
        help="the committed replay (loop_intervals.json); required for --role test",
    )
    add_holdout_args(ap)
    ap.add_argument("--gap", type=int, default=40)
    ap.add_argument("--min-len", type=int, default=100)
    ap.add_argument("--max-frames", type=int, default=12000, help="per game")
    ap.add_argument(
        "--all-frames",
        action="store_true",
        help="also score warm-up, halftime and post-game frames (off: only the halves)",
    )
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
    ap.add_argument(
        "--trace",
        help=f"JSON-lines file: a per-frame record of the {MAIN} loop (changes no decision)",
    )
    ap.add_argument(
        "--dev-intervals",
        help="the practice replay (dev_intervals.json, loop_dev.py): replaces --intervals "
        "for choosing loop changes",
    )
    ap.add_argument(
        "--variants", help="comma list of the versions to run (default all)"
    )
    ap.add_argument(
        "--no-framer",
        action="store_true",
        help="skip the framer's tracker over each version's rows",
    )
    ap.add_argument(
        "--jpeg-threads",
        type=int,
        default=0,
        help="compress older frames on this many threads (0: in the loop); same frames, same answers",
    )
    ap.add_argument(
        "--prefetch",
        type=int,
        default=0,
        help="decode this many frames ahead on another thread (0: in the loop); same answers",
    )
    ap.add_argument(
        "--share-hare",
        action="store_true",
        help="run the hare once for versions that put it on the same crop of the same frames",
    )
    a = ap.parse_args(argv)
    if a.trace:
        Path(a.trace).write_text("")
    if (bool(a.intervals) + bool(a.dev_intervals)) != (a.role == "test"):
        raise SystemExit(
            "refused: a test run replays --intervals or --dev-intervals (one); --role train "
            "takes its stretches from the labels"
        )
    names = a.variants.split(",") if a.variants else list(VARIANTS)
    unknown = [n for n in names if n not in VARIANTS]
    if unknown or MAIN not in names:
        raise SystemExit(f"refused: versions {unknown} unknown, or {MAIN} left out")
    scored_names = names + ([] if a.no_framer else [n + FRAMER for n in names])
    dev_doc = (
        json.loads(Path(a.dev_intervals).read_bytes()) if a.dev_intervals else None
    )
    if a.mined_out and a.role != "train":
        raise SystemExit("refused: wrong claims are collected on training games only")
    holdout = load_hare_holdout(a)
    intervals_bytes = Path(a.intervals).read_bytes() if a.intervals else None
    intervals = json.loads(intervals_bytes) if a.intervals else None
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
    offsets = check_model(Path(a.run), holdout)["input"]["offsets"]
    fixed = {}
    for g in games:  # every refusal before any decode
        gid = g["game_id"]
        refuse_role(gid, a.role, holdout.games)
        if dev_doc is not None:
            from training.experiments.hare.loop_dev import load_plan  # noqa: PLC0415

            game_dir = Path(g["game_dir"])
            gj_bytes = (game_dir / "game.json").read_bytes()
            plan, labels, empties, role = load_plan(dev_doc, gid, game_dir, gj_bytes)
            fixed[gid] = (plan, labels, empties, role)
            continue
        if not intervals:
            continue
        game_dir = Path(g["game_dir"])
        gj_bytes = (game_dir / "game.json").read_bytes()
        plan = fixed_stretches(intervals, gid, gj_bytes)
        path = game_dir / "ball_labels.jsonl"
        verdicts = (
            verdict_tuples(label_verdicts(path, game_id=gid)) if path.exists() else {}
        )
        set_dir = Path(a.holdout_sets_dir) / intervals["games"][gid]["set"]
        gj = json.loads(gj_bytes)
        seg0 = gj["segments"][0]
        field = build_field_geometry(
            np.asarray(gj["field_polygon"], float),
            image_size=(int(seg0["w"]), int(seg0["h"])),
        )
        if field is None:
            raise SystemExit(f"refused: {gid} has no field geometry")
        answers = benchmark_labels(
            set_dir,
            gid,
            gj["segments"],
            {t for p in plan for t in p["times"]},
            verdicts,
            lambda xy, g=field: float(g.expected_ball_diameter_px(np.array([xy]))[0]),
            intervals["games"][gid].get("cannot_tell", ()),
        )
        sha = hashlib.sha256((set_dir / "labels.json").read_bytes()).hexdigest()
        fixed[gid] = (plan, *answers, sha)
    stage = Path(a.stage)
    report = {}
    for g in games:
        game_dir = Path(g["game_dir"])
        gj_bytes = (game_dir / "game.json").read_bytes()
        gj = json.loads(gj_bytes)
        empty_rows: dict[str, list] = {k: [] for k in scored_names}
        searches: dict[int, list] = {}
        framed: dict[str, list] = {k: [] for k in scored_names}
        # the forward answers as the loop gave them, before any look-back or repair
        forward_answers: dict[str, list] = {k: [] for k in scored_names}
        still = []  # the stationary camera, which no model changes
        view = None
        held = set()
        if intervals or dev_doc is not None:
            plan, labels, empties, answers_sha = fixed[g["game_id"]]
        else:
            offs = {s["seg"]: int(s["global_offset"]) for s in gj["segments"]}
            # mining is training, so held frames are neither read nor replayed
            held = held_global_frames(holdout, g["game_id"], gj["segments"])
            verdicts = verdict_tuples(
                label_verdicts(
                    game_dir / "ball_labels.jsonl",
                    holdout=holdout,
                    game_id=g["game_id"],
                )
            )
            if not a.all_frames:
                verdicts = keep_active(verdicts, offs, active_ranges(gj))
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
            # no replayed frame, pre-roll and lookahead included, may be a held one
            margin = max(HELD_CLEAR, 10 - min(offsets), max(offsets))
            pieces = [
                piece
                for start, end in stretches(labels, a.gap, a.min_len)
                for piece in split_around(start, end, held, margin)
                if any(piece[0] <= t <= piece[1] for t in labels)
            ]
            plan, total = [], 0
            for start, end in pieces:
                if total >= a.max_frames:
                    break
                end = min(end, start + a.max_frames - total)
                plan.append({"scored": (start, end), "replay": (start, end)})
                total += end - start + 1
        polygon = np.asarray(gj["field_polygon"], np.float32)
        seg0 = gj["segments"][0]
        geo0 = build_field_geometry(
            np.asarray(polygon, float), image_size=(int(seg0["w"]), int(seg0["h"]))
        )
        centre = centre_prior(geo0)
        world = (
            (lambda x, y: geo0.image_to_world(np.array([[x, y]], float))[0])
            if geo0.valid
            else None
        )
        built = {}

        def detector(img, built=built, polygon=polygon):
            if not built:
                h, w = img.shape[:2]
                cfg = DetectorConfig(polygon=polygon, src_w=w, src_h=h)
                built["d"] = DetrBoxDetector(b_session, cfg)
            return built["d"]

        hare_model = HareModel(
            Path(a.run),
            hare_session,
            keep=a.keep,
            jpeg_threads=a.jpeg_threads,
            share=a.share_hare,
        )
        geo = None
        rows: dict[str, list] = {k: [] for k in scored_names}
        frames = 0
        calls = dict.fromkeys(scored_names, 0)
        cost = {
            k: {"local_calls": 0, "local_tiles": 0, "hare_crops": 0}
            for k in scored_names
        }
        poly_cv = polygon.reshape(-1, 1, 2)

        def in_outline(x, y, poly_cv=poly_cv):
            return cv2.pointPolygonTest(poly_cv, (float(x), float(y)), False) >= 0

        def diameter(xy, geo0=geo0):
            if not geo0.valid:
                return float("nan")
            return float(geo0.expected_ball_diameter_px(np.array([xy], float))[0])

        plan = sorted(plan, key=lambda p: p["replay"][0])
        invalid = []  # stretches whose replay did not decode in full
        work = stage / g["game_id"]
        work.mkdir(parents=True, exist_ok=True)
        for stretch in plan:
            clip, scored = stretch["replay"], stretch["scored"]
            claims = []
            fs, alone, looked, missing = run_clip(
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
                world,
                trace=bool(a.trace),
                diameter=diameter,
                inside=in_outline,
                variants=names,
                prefetch_depth=a.prefetch,
            )
            prune_stage(work, gj["segments"], plan, stretch, min(offsets))
            if a.trace:
                with Path(a.trace).open("a", encoding="utf-8") as fh:
                    for rec in fs[MAIN].trace:
                        rec = {"game": g["game_id"], "stretch": scored, **rec}
                        fh.write(json.dumps(rec) + "\n")
            if missing:
                invalid.append({"stretch": scored, "missing": missing})
                print(
                    f"{g['game_id']}: stretch {scored} left out, "
                    f"{len(missing)} replay frames did not decode",
                    flush=True,
                )
                continue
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
            if not a.no_framer:
                for name in names:
                    fs[name + FRAMER] = Chosen(
                        fs[name], framer_choice(fs[name].rows, clip, geo, h)
                    )
            frames += clip[1] - clip[0] + 1
            length = scored[1] - scored[0] + 1
            if intervals or dev_doc is not None:
                middle = field_centre(geo, polygon)
                still += [
                    {
                        "t": r["frame"],
                        "stretch": scored[0],
                        "in_frame": bool(r["in_frame"]),
                    }
                    for r in stationary_in_view(view, middle, scored, labels)
                ]
            for name, f in fs.items():
                calls[name] += f.tortoise_calls
                cost[name]["local_calls"] += f.local_calls
                cost[name]["local_tiles"] += f.local_tiles
                cost[name]["hare_crops"] += f.crops
                auto, held_width = (
                    framed_in_view(view, f.out, clip, labels, (w, h), scored, config)
                    for config in (None, fixed_width_config())
                )
                framed[name] += [
                    {
                        "t": r["frame"],
                        "stretch": scored[0],
                        "in_frame": bool(r["in_frame"]),
                        "in_frame_fixed": bool(x["in_frame"]),
                        "length": length,
                    }
                    for r, x in zip(auto, held_width, strict=True)
                ]
                forward_answers[name] += [
                    [t, float(x), float(y), src]
                    for t, (x, y, src) in sorted(getattr(f, "forward", {}).items())
                    if clip[0] <= t <= clip[1]
                ]
                for t in sorted(empties):
                    if scored[0] <= t <= scored[1]:
                        got = f.out.get(t)
                        empty_rows[name].append(
                            {
                                "t": t,
                                "claimed": got is not None,
                                "forward_claimed": t in getattr(f, "forward", {}),
                                "source": None if got is None else got[2],
                            }
                        )
                for t, b in alone.items():
                    d = float(geo.expected_ball_diameter_px(np.array([labels[t]]))[0])
                    row = score_frame(
                        t,
                        scored,
                        f.out.get(t),
                        b,
                        labels[t],
                        d,
                        getattr(f, "forward", {}).get(t),
                    )
                    row["band"] = depth_band(labels[t][1], polygon)
                    rows[name].append(row)
        shutil.rmtree(work, ignore_errors=True)
        if a.share_hare:
            print(
                f"{g['game_id']}: {hare_model.shared_hits} hare answers shared between versions",
                flush=True,
            )
        report[g["game_id"]] = {
            "stretches": [p["scored"] for p in plan],
            "replayed": [p["replay"] for p in plan],
            "invalid_stretches": invalid,
            "answers_sha256": answers_sha if intervals else None,
            "role": answers_sha if dev_doc is not None else a.role,
            "dev_intervals_sha256": hashlib.sha256(
                Path(a.dev_intervals).read_bytes()
            ).hexdigest()
            if dev_doc is not None
            else None,
            "intervals_sha256": hashlib.sha256(intervals_bytes).hexdigest()
            if intervals
            else None,
            "holdout": holdout.record(),
            "frames": frames,
            "variants": {},
            "tortoise_candidates": searches,  # what B listed on every frame it searched
        }
        if intervals or dev_doc is not None:
            inside = [x["in_frame"] for x in still]
            report[g["game_id"]]["stationary_fixed"] = {
                "ball_in_frame": round(float(np.mean(inside)), 3) if inside else None,
                "framed": still,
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
            by["ball_in_frame_fixed"] = (
                round(sum(x["in_frame_fixed"] for x in fr) / len(fr), 3) if fr else None
            )
            share["breakdown"] = by
            report[g["game_id"]]["variants"][name] = {
                "labels": len(r),
                "empty_rows": e,
                "framed": fr,
                "tortoise_calls": calls[name],
                "cost": cost[name],
                "shares": share,
                "rows": r,
                "forward_answers": forward_answers[name],
            }
            print(
                f"{g['game_id']} {name}: {frames} frames, {len(r)} labels, "
                f"tortoise on {calls[name]} frames; {share}; cost {cost[name]}",
                flush=True,
            )
        Path(a.out).write_text(json.dumps(report))
        if a.mined_out:
            write_mined(Path(a.mined_out), g["game_id"], gj_bytes, rows, held)


if __name__ == "__main__":
    main()
