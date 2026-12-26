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
import hashlib
import json
import shutil
import time
from dataclasses import dataclass
from math import dist, hypot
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
    build_strip_input,
    decode_top,
    depth_band,
    keep_active,
    load_hare_holdout,
    near_held,
    place_planes,
    preprocess,
    refuse_role,
    shrink,
    verdict_tuples,
)
from video_grouper.inference.source_overlays import is_timestamp, timestamp_region
from video_grouper.inference.world_geometry import SOCCER_BALL_DIAMETER_M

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

# Opt-in comparisons. Keep default variants unchanged.
PARALLEL_VARIANT = "w20_parallel"
VARIANTS[PARALLEL_VARIANT] = {**VARIANTS[MAIN], "parallel": True}
FIELD_GATE_VARIANT = "w20_field_gate"
VARIANTS[FIELD_GATE_VARIANT] = VARIANTS[MAIN].copy()
VARIANTS["w20_field_gate_parallel"] = VARIANTS[PARALLEL_VARIANT].copy()
VARIANTS["w20_field_gate_restart"] = VARIANTS["w20_restart"].copy()
VARIANTS["w20_parallel_restart"] = {**VARIANTS["w20_restart"], "parallel": True}
VARIANTS["w20_field_gate_parallel_restart"] = VARIANTS["w20_parallel_restart"].copy()
FIELD_GATE_VARIANTS = {
    FIELD_GATE_VARIANT,
    "w20_field_gate_parallel",
    "w20_field_gate_restart",
    "w20_field_gate_parallel_restart",
}
OPT_IN_VARIANTS = FIELD_GATE_VARIANTS | {PARALLEL_VARIANT, "w20_parallel_restart"}
FACTORIAL_VARIANTS = (
    MAIN,
    FIELD_GATE_VARIANT,
    PARALLEL_VARIANT,
    "w20_restart",
    "w20_field_gate_parallel",
    "w20_field_gate_restart",
    "w20_parallel_restart",
    "w20_field_gate_parallel_restart",
)
RECOVERY_VARIANTS = (
    "w20_restart",
    "w20_restart_hold",
    "w20_restart_occupied_repair",
    "w20_restart_hold_occupied_repair",
)
for name, settings in zip(
    RECOVERY_VARIANTS[1:],
    (
        {"velocity_hold": True},
        {"occupied_repair": True},
        {"velocity_hold": True, "occupied_repair": True},
    ),
    strict=True,
):
    VARIANTS[name] = {**VARIANTS["w20_restart"], **settings}
    OPT_IN_VARIANTS.add(name)
QUICK_RECOVERY_VARIANT = "w20_restart_quick_hold_occupied_repair"
VARIANTS[QUICK_RECOVERY_VARIANT] = {
    **VARIANTS[RECOVERY_VARIANTS[-1]],
    "quick_hold": True,
}
OPT_IN_VARIANTS.add(QUICK_RECOVERY_VARIANT)
HANDOFF_VARIANT = "w20_restart_handoff_repair"
VARIANTS[HANDOFF_VARIANT] = {
    **VARIANTS[QUICK_RECOVERY_VARIANT],
    "separation_hold": True,
}
OPT_IN_VARIANTS.add(HANDOFF_VARIANT)
TIMED_HANDOFF_VARIANT = "w20_restart_timed_handoff_repair"
VARIANTS[TIMED_HANDOFF_VARIANT] = {**VARIANTS[HANDOFF_VARIANT], "timed_handoff": True}
OPT_IN_VARIANTS.add(TIMED_HANDOFF_VARIANT)
PROVISIONAL_HANDOFF_VARIANT = "w20_restart_provisional_timed_handoff_repair"
VARIANTS[PROVISIONAL_HANDOFF_VARIANT] = {
    **VARIANTS[TIMED_HANDOFF_VARIANT],
    "provisional_handoff": True,
}
OPT_IN_VARIANTS.add(PROVISIONAL_HANDOFF_VARIANT)
SIDELINE_RECHECK_VARIANT = "w20_restart_timed_sideline_recheck"
VARIANTS[SIDELINE_RECHECK_VARIANT] = VARIANTS[TIMED_HANDOFF_VARIANT].copy()
OPT_IN_VARIANTS.add(SIDELINE_RECHECK_VARIANT)
ACQUISITION_ANCHOR_VARIANT = "w20_restart_timed_handoff_acquisition_anchor"
ACQUISITION_SIDELINE_VARIANT = "w20_restart_timed_handoff_acquisition_sideline"
EXTENDED_ACQUISITION_VARIANT = "w20_restart_timed_handoff_extended_strong_suffix"
COMBINED_RECOVERY_VARIANT = "w20_restart_timed_handoff_combined_recovery"
ANCHORED_GAP_VARIANT = "w20_restart_timed_handoff_anchored_gap"
LOCAL_FIRST_LOSS_VARIANT = "w20_restart_timed_handoff_local_first_loss"
MOTION_AIM_LOSS_VARIANT = "w20_restart_timed_handoff_motion_aim_loss"
GLOBAL_REACQUIRE_VARIANT = "w20_restart_timed_handoff_global_reacquire"
EXPIRED_HEADING_VARIANT = "w20_restart_timed_handoff_expired_heading"
SPARE_RECOVERY_VARIANT = "w20_restart_timed_handoff_spare_recovery"
for _name in (ACQUISITION_ANCHOR_VARIANT, ACQUISITION_SIDELINE_VARIANT):
    VARIANTS[_name] = VARIANTS[TIMED_HANDOFF_VARIANT].copy()
    OPT_IN_VARIANTS.add(_name)
VARIANTS[EXTENDED_ACQUISITION_VARIANT] = {
    **VARIANTS[TIMED_HANDOFF_VARIANT],
    "strong_suffix": True,
}
OPT_IN_VARIANTS.add(EXTENDED_ACQUISITION_VARIANT)
VARIANTS[COMBINED_RECOVERY_VARIANT] = VARIANTS[EXTENDED_ACQUISITION_VARIANT].copy()
OPT_IN_VARIANTS.add(COMBINED_RECOVERY_VARIANT)
VARIANTS[ANCHORED_GAP_VARIANT] = VARIANTS[COMBINED_RECOVERY_VARIANT].copy()
OPT_IN_VARIANTS.add(ANCHORED_GAP_VARIANT)
VARIANTS[LOCAL_FIRST_LOSS_VARIANT] = VARIANTS[ANCHORED_GAP_VARIANT].copy()
OPT_IN_VARIANTS.add(LOCAL_FIRST_LOSS_VARIANT)
VARIANTS[MOTION_AIM_LOSS_VARIANT] = VARIANTS[LOCAL_FIRST_LOSS_VARIANT].copy()
OPT_IN_VARIANTS.add(MOTION_AIM_LOSS_VARIANT)
VARIANTS[GLOBAL_REACQUIRE_VARIANT] = {
    **VARIANTS[MOTION_AIM_LOSS_VARIANT],
    "global_search_after_s": 2.5,
}
OPT_IN_VARIANTS.add(GLOBAL_REACQUIRE_VARIANT)
VARIANTS[EXPIRED_HEADING_VARIANT] = VARIANTS[GLOBAL_REACQUIRE_VARIANT].copy()
OPT_IN_VARIANTS.add(EXPIRED_HEADING_VARIANT)
VARIANTS[SPARE_RECOVERY_VARIANT] = VARIANTS[COMBINED_RECOVERY_VARIANT].copy()
OPT_IN_VARIANTS.add(SPARE_RECOVERY_VARIANT)
CHALLENGER_FRAMES = 5
CHALLENGER_MIN_HITS = 4
CHALLENGER_HIT_MARGIN = 2


def _r(v, nd: int = 3):
    """A trace value as plain JSON: numbers rounded, arrays and tuples as lists."""
    if v is None or isinstance(v, bool | str):
        return v
    if isinstance(v, list | tuple | np.ndarray):
        return [_r(x, nd) for x in v]
    return round(float(v), nd)


class Follower:
    """The loop over frames. ``hare(t, centre) -> (x, y, score)`` looks at the crop around
    ``centre`` on frame ``t``; ``tortoise(t)`` searches all of frame ``t`` for
    ``(x, y, score, moving, size)`` candidates. Motion and the measured box size can be
    unknown. Positions and sizes use source pixels. ``pick="centre"``: the nearer a
    candidate is to the middle of the field the more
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
        reach=None,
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
        parallel=False,
        field_geometry=None,
        velocity_hold=False,
        occupied_repair=False,
        quick_hold=False,
        separation_hold=False,
        timed_handoff=False,
        provisional_handoff=False,
        frame_time=None,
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
        self.parallel = parallel
        self.velocity_hold = velocity_hold
        self.occupied_repair = occupied_repair
        self.quick_hold = quick_hold
        self.separation_hold = separation_hold
        self.timed_handoff = timed_handoff
        self.provisional_handoff = provisional_handoff
        self.frame_time = frame_time
        self._seed_scale = None
        self._chosen_size = None
        self._confirmed_handoff_at = None
        self.repair_restart_frame = None
        self.recovery_cost: collections.Counter = collections.Counter()
        self._parallel_seeds: list = []
        # Fork frame, provisional backfills, followers, and strongest pruned support.
        self._challengers: tuple | None = None
        self.challenger_cost: collections.Counter = collections.Counter()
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
        self.field_geometry = (
            field_geometry
            if field_geometry is not None and field_geometry.valid
            else None
        )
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
        self._chosen_size = None
        self._parallel_seeds = []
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
            chosen = pool[best]
            if self.parallel:
                self._parallel_seeds = self._distinct_alternatives(chosen, pool)
            return self._choose_peak(chosen)
        if not pool:
            return None
        if self.pick == "game_ball":
            return self._choose_peak(
                max(pool, key=lambda c: self._boosted(c[0], c[1], c[2]))
            )
        if self.pick == "centre":
            if self.game_ball and self.pos is not None:
                here = self.pos
                return self._choose_peak(
                    min(pool, key=lambda c: np.hypot(c[0] - here[0], c[1] - here[1]))
                )
            return self._choose_peak(
                max(pool, key=lambda c: self._boosted(c[0], c[1], c[2]))
            )
        if self.pick == "context":
            pool = [
                c for c in pool if c[3] is not None and c[3] >= MOTION_SHARE
            ] or pool
            if self.pos is not None:
                here = self.pos
                return self._choose_peak(
                    min(pool, key=lambda c: np.hypot(c[0] - here[0], c[1] - here[1]))
                )
        best = max(pool, key=lambda c: c[2])
        if self.parallel:
            self._parallel_seeds = self._distinct_alternatives(best, pool)
        return self._choose_peak(best)

    @staticmethod
    def _candidate_size(candidate):
        size = candidate[4] if len(candidate) > 4 else None
        return (
            float(size) if size is not None and np.isfinite(size) and size > 0 else None
        )

    def _choose_peak(self, candidate):
        self._chosen_size = self._candidate_size(candidate)
        return tuple(candidate[:3])

    def _distinct_alternatives(self, best, peaks):
        seeds = [best[:3]]
        for peak in sorted(peaks, key=lambda p: -p[2]):
            if all(
                np.hypot(*(np.asarray(peak[:2]) - previous[:2]))
                > self._diam(previous[:2])
                for previous in seeds
            ):
                seeds.append(tuple(peak))
        return seeds[1:]

    def _diam(self, xy) -> float:
        """Expected ball diameter in px at ``xy`` (6 px when unknown), kept in 3 to 80."""
        return self._geometric_diameter(xy) or 6.0

    def _geometric_diameter(self, xy):
        if self.diameter is not None:
            d = float(self.diameter((float(xy[0]), float(xy[1]))))
            if np.isfinite(d) and d > 0:
                return float(np.clip(d, 3.0, 80.0))
        return None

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

    def _frame_steps(self, earlier, later) -> float:
        # Keep velocity in pixels per nominal frame so existing prediction and trace fields agree.
        if self.frame_time is None:
            return later - earlier
        return (self.frame_time(later) - self.frame_time(earlier)) * self.fps

    def _predict(self, t=None) -> np.ndarray:
        """Where the ball should be now. Old loop: the last velocity carried for every frame
        since the last find; (b) the velocity decays by ``vdecay`` per missed frame."""
        n = (
            self._frame_steps(self.seen_t, t)
            if self.frame_time is not None and t is not None and self.seen_t is not None
            else self.lost + 1
        )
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
            for p in (
                getattr(self.hare, "last_ranked_peaks", None)
                or getattr(self.hare, "last_peaks", None)
                or [found]
            )
        ]
        d = self._diam(centre)
        v = self.v_unc
        near_players = False
        if self.motion is not None:
            share = self.motion(t, centre[0], centre[1], int(max(24, 3 * d)))
            near_players = share is not None and share >= k["player_share"]
            if near_players:
                v = max(v, k["v_unsure"])
        gate = k["floor_px"] + d * (k["spread"] + v * self._gate_elapsed(t) * self.fps)
        if self.reach is not None or not near_players:
            gate = min(self._image_reach(centre, t), gate)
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
                if p[2] >= k["switch"] and self._within_reach(p[:2], centre, t)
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

    def _h(self, t, centre, phase="forward", *, reference=None):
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
                if not self._within_reach(peak[:2], centre, t, reference=reference)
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
        self._seed_scale = None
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
                if f is not None and self._near(np.asarray(f, float), c, t):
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

    def _gate_elapsed(self, t, reference=None):
        if reference is None:
            reference = self.seen_t
        if t is None or reference is None or t == reference:
            return 1.0 / self.fps
        return abs(self._frame_steps(reference, t)) / self.fps

    def _image_reach(self, centre, t=None, *, reference=None):
        if self.reach is not None:
            return self.reach
        elapsed = self._gate_elapsed(t, reference)
        scale = self._geometric_diameter(centre)
        if self._seed_scale is not None:
            seed_time, seed_position, size = self._seed_scale
            age = (
                0.0 if t is None or t == seed_time else self._gate_elapsed(t, seed_time)
            )
            if scale is None:
                scale = size
            else:
                # A raised or nearby ball can be larger than the ground-plane estimate.
                # Reduce the influence of the last box as the track moves away from it.
                weight = max(0.0, 1.0 - age)
                observed = (
                    size * scale / (self._geometric_diameter(seed_position) or scale)
                )
                scale += weight * max(0.0, observed - scale)
        if scale is None:
            return float(
                "inf"
            )  # With no scale estimate, the detector's crop limits the search.
        has_rate = reference is None and self.hits >= 3
        speed_error = VMAX_M_S / (2 if has_rate else 1)
        rate_px_s = speed_error * scale / SOCCER_BALL_DIAMETER_M
        if has_rate:
            rate_px_s = max(rate_px_s, 0.5 * float(np.linalg.norm(self.vel)) * self.fps)
        return 2 * scale + rate_px_s * elapsed

    def _within_reach(self, xy, centre, t=None, *, reference=None) -> bool:
        geo = self.field_geometry
        if geo is not None:
            field = geo.image_to_world(np.asarray([xy, centre], float))
            extent = np.array([geo.field_length_m, geo.field_width_m])
            # Near the pitch, measure prediction error in field metres. Away from
            # the ground-plane fit, use the source-image scale for airborne balls.
            if np.all(field >= -self.slack_m) and np.all(
                field <= extent + self.slack_m
            ):
                return bool(
                    np.hypot(*(field[0] - field[1]))
                    <= self.slack_m + VMAX_M_S * self._gate_elapsed(t, reference)
                )
        return bool(
            np.hypot(*(np.asarray(xy, float) - centre))
            <= self._image_reach(centre, t, reference=reference)
        )

    def _near(self, found, centre, t=None, *, reference=None) -> bool:
        score = self._boosted(found[0], found[1], found[2])
        return score >= self.accept and self._within_reach(
            found[:2], centre, t, reference=reference
        )

    def _passed_through_the_middle(self):
        if self.centre is not None and self.pos is not None:
            if self.centre(self.pos[0], self.pos[1]) >= GAME_BALL_CENTRE:
                self.game_ball = True

    def step(self, t: int):
        if self.trace is None:
            self._step(t)
            if self._challengers is not None:
                self._step_challengers(t)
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
            if self._challengers is not None:
                self._step_challengers(t)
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

    def _hold_doubtful_peak(self, t, found, centre):
        """Keep the incoming prediction in charge while a large jump earns support."""
        recently_confirmed = (
            self._confirmed_handoff_at is not None
            and self._frame_steps(self._confirmed_handoff_at, t)
            < REPAIR_CORROBORATE + 2
        )
        credible = self.credible is not None and (
            self._challengers is not None
            or t - self.credible[2] <= REPAIR_CORROBORATE + 1
        )
        if not (credible or recently_confirmed):
            return found
        radius = max(JUMP_DIAMETERS * self._diam(centre), JUMP_FLOOR_PX)
        if np.hypot(*(found[:2] - centre)) <= radius:
            return found
        if self._challengers is None and self._near(found, centre, t):
            self._start_challengers(
                t, [found], source="hare", changed_motion=not self.separation_hold
            )
            self.recovery_cost["holds_started"] += 1
        peaks = getattr(self.hare, "last_peaks", ())
        continuing = (
            p
            for p in peaks
            if self._near(p, centre, t)
            and np.hypot(*(np.asarray(p[:2]) - centre)) <= radius
        )
        return max(continuing, key=lambda p: p[2], default=None)

    def _step(self, t: int):
        self._passed_through_the_middle()
        self.since_tortoise += 1
        if self.check and self.since_tortoise >= self.check and self.pos is not None:
            if self._second_opinion(t):
                return
        if self.pos is not None and self.lost < self.patience:
            centre = self._predict(t)
            found = self._h(t, centre)  # None when a frame is missing
            if self.kalman is None and self.reach is None and found is not None:
                if not self._near(found, centre, t):
                    peaks = getattr(self.hare, "last_candidate_peaks", None)
                    if peaks is None:
                        peaks = getattr(self.hare, "last_peaks", ())
                    found = next(
                        (peak for peak in peaks if self._near(peak, centre, t)),
                        None,
                    )
                    if found is not None and self._rec is not None:
                        self._rec["in_crop_alternative"] = _r(found)
            if self.velocity_hold and found is not None:
                found = self._hold_doubtful_peak(t, np.asarray(found, float), centre)
            how = None
            if self.kalman is not None:
                found, how = self._gate(t, centre, found)
                ok = found is not None
            else:
                ok = found is not None and self._near(
                    np.asarray(found, float), centre, t
                )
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
                    dt = (
                        self._frame_steps(self.seen_t, t)
                        if self.frame_time is not None and self.seen_t is not None
                        else self.lost + 1
                    )
                    self.vel = 0.5 * self.vel + 0.5 * (found[:2] - self.pos) / dt
                if self.kalman is not None:
                    k = self.kalman
                    if how == "switch":
                        self.v_unc, self.hits = k["v_unsure"], 0
                    else:
                        self.v_unc = max(k["v_confident"], self.v_unc * k["shrink"])
                self.hits += 1
                missed = self.lost
                self.pos, self.lost, self.seen_t = found[:2], 0, t
                self.out[t] = (*found[:2], "hare")
                self.last_good = (t, found[:2].copy())
                if self.parallel and self._challengers is None:
                    peaks = getattr(self.hare, "last_peaks", ())
                    seeds = self._distinct_alternatives(
                        found, [p for p in peaks if self._near(p, centre, t)]
                    )
                    self._start_challengers(t, seeds, source="hare")
                if (
                    self.restart is not None
                    and self.hits >= self.restart["credible_hits"]
                ):
                    self.credible = (float(found[0]), float(found[1]), t)
                if self.repair is not None:
                    self._repair_after_find(t, found, missed, doubtful)
                if (
                    self.occupied_repair
                    and self.repair_restart_frame == t - REPAIR_CORROBORATE
                ):
                    anchor, self.repair_restart_frame = self.repair_restart_frame, None
                    if self.hits >= REPAIR_CORROBORATE and not doubtful:
                        self._repair_occupied(anchor, self.vel)
                return
            self.lost += 1
            self.hits = 0
            self.consistent = 0
            self.repair_restart_frame = None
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
        self._confirmed_handoff_at = None
        self._seed_scale = (
            (t, self.pos.copy(), self._chosen_size) if self._chosen_size else None
        )
        self.v_unc, self.hits = (self.kalman or {}).get("v_unsure", 0.0), 0
        self.seen_t = t
        self.out[t] = (*self.pos, "tortoise")
        if self._parallel_seeds:
            span = range(max(0, t - self.back), t)
            before = {s for s in span if s in self.out}
            self._look_back(t)
            backfills = tuple(s for s in span if s in self.out and s not in before)
            self._start_challengers(
                t, self._parallel_seeds, source="tortoise", backfills=backfills
            )
            return
        if self.repair is not None:
            self.consistent = 0
            self._later_anchor(t, found[2], doubtful=False)
            return
        self._look_back(t)
        if self.occupied_repair:
            self.repair_restart_frame = t

    def _start_challengers(
        self, t, seeds, *, source, backfills=(), changed_motion=False
    ):
        """Follow every distinct eligible peak at this fork for a bounded window."""
        if not seeds:
            return
        followers = []
        for seed in seeds:
            alt = Follower(
                self.hare,
                lambda _: [],
                accept=self.accept,
                patience=CHALLENGER_FRAMES + 1,
                reach=self.reach,
                diameter=self.diameter,
                field_geometry=self.field_geometry,
                restart=self.restart,
                fps=self.fps,
                slack_m=self.slack_m,
                frame_time=self.frame_time,
            )
            alt.credible = self.credible
            alt.pos = np.asarray(seed[:2], float)
            if changed_motion:
                alt.vel = (alt.pos - self.pos) / (self.lost + 1)
            alt.seen_t = t
            size = self._candidate_size(seed)
            if size is not None:
                alt._seed_scale = (t, alt.pos.copy(), size)
            alt.since_tortoise = 0
            alt.out[t] = (*alt.pos, source)
            followers.append(alt)
        self._challengers = (t, backfills, followers, 0)
        self.challenger_cost["forks_started"] += 1
        self.challenger_cost["challengers_started"] += len(followers)
        self.challenger_cost["max_active_paths"] = max(
            self.challenger_cost["max_active_paths"], len(followers) + 1
        )

    def _challenger_horizon(self, start):
        if self.timed_handoff:
            return CHALLENGER_FRAMES + REPAIR_CORROBORATE
        return CHALLENGER_FRAMES

    def _step_challengers(self, t):
        start, backfills, followers, pruned_hits = self._challengers
        elapsed = t - start
        if elapsed == 0:
            return
        direct = self.out.get(t)
        horizon = self._challenger_horizon(start)
        live = []
        for alt in followers:
            if elapsed != alt.since_tortoise + 1:
                continue
            before = alt.crops
            alt.step(t)
            added = alt.crops - before
            self.crops += added
            self.challenger_cost["challenger_crops"] += added
            converged = (
                t in alt.forward
                and direct is not None
                and np.hypot(*(alt.pos - direct[:2])) <= self._diam(direct[:2])
                and np.hypot(*(alt.vel - self.vel)) <= self._diam(direct[:2])
            )
            if converged:
                continue
            hits = len(alt.forward)
            if hits + horizon - elapsed >= CHALLENGER_MIN_HITS:
                live.append(alt)
            else:
                pruned_hits = max(pruned_hits, hits)
        self.challenger_cost["challengers_aborted"] += len(followers) - len(live)
        if not live:
            self._challengers = None
            return
        original_hits = sum(s in self.forward for s in range(start + 1, t))
        original_hits += direct is not None and direct[2] == "hare"
        confirmations = range(t - REPAIR_CORROBORATE + 1, t + 1)
        incumbent_weak = original_hits == 0
        if self.separation_hold and elapsed >= REPAIR_CORROBORATE:
            incumbent_weak = not self._incumbent_blocks_handoff(
                t, direct, confirmations, live[0]
            )
        coherent = self._coherent_handoff(live[0].out, t) if self.timed_handoff else []
        rate_supported = len(coherent) >= REPAIR_CONSISTENT
        confirmed_early = (
            self.quick_hold
            and elapsed < horizon
            and elapsed >= REPAIR_CORROBORATE
            and incumbent_weak
            and len(live) == 1
            and (
                not self.timed_handoff
                or rate_supported
                or (self.provisional_handoff and len(coherent) == REPAIR_CORROBORATE)
            )
            and self._early_handoff_evidence(live[0], confirmations, coherent)
        )
        if elapsed < horizon and not confirmed_early:
            self._challengers = (start, backfills, live, pruned_hits)
            return

        self._challengers = None
        live.sort(key=lambda alt: -len(alt.forward))
        alt = live[0]
        hits = (
            sum(s > start for s in coherent) if self.timed_handoff else len(alt.forward)
        )
        competing_hits = max(pruned_hits, len(live[1].forward) if len(live) > 1 else 0)
        if (
            hits >= CHALLENGER_MIN_HITS
            and max(original_hits, competing_hits) >= CHALLENGER_MIN_HITS
        ):
            self.challenger_cost["forks_multiple_supported"] += 1
        if not confirmed_early and (
            hits < CHALLENGER_MIN_HITS
            or hits - max(original_hits, competing_hits) < CHALLENGER_HIT_MARGIN
            or t - 1 not in alt.forward
            or t not in alt.forward
        ):
            self.challenger_cost["forks_retained_original"] += 1
            return
        if confirmed_early:
            self.recovery_cost["early_switches"] += 1

        if self.timed_handoff:
            self.out[t] = alt.out[t]
            # A coherent new path can resist a jump while its restart confidence builds.
            self._confirmed_handoff_at = t if rate_supported else None
            if rate_supported:
                # Only revise the time-consistent suffix that supported the new target.
                first, last = coherent[0], coherent[-1]
                alt.vel = (
                    np.asarray(alt.out[last][:2]) - alt.out[first][:2]
                ) / self._frame_steps(first, last)
                for s in coherent[:-1]:
                    self.out[s] = (*alt.out[s][:2], "back")
                self.recovery_cost["handoff_observations_used"] += len(coherent)
                self.recovery_cost["handoff_observations_discarded"] += len(
                    alt.out
                ) - len(coherent)
            else:
                # Correct the aim before adopting a rate or revising earlier claims.
                alt.vel = np.zeros(2)
                self.recovery_cost["provisional_aim_switches"] += 1
            # Count recent observations on the new path only. An earlier proxy hit
            # cannot establish restart confidence for this target.
            alt.hits = 0
            for s in reversed(coherent):
                if s != t - alt.hits or s not in alt.forward:
                    break
                alt.hits += 1
            alt.credible = (
                (*alt.pos, t)
                if self.restart is not None
                and alt.hits >= self.restart["credible_hits"]
                else None
            )
            if self._rec is not None:
                self._rec["handoff"] = {
                    "frames": coherent,
                    "velocity_px_s": _r(alt.vel * self.fps) if rate_supported else None,
                }
        elif self.velocity_hold:
            self.out[t] = alt.out[t]
            if self.occupied_repair:
                for s, observation in alt.out.items():
                    if s < t:
                        self.out[s] = (*observation[:2], "back")
                next_t = min(alt.forward)
                motion = (np.asarray(alt.forward[next_t][:2]) - alt.out[start][:2]) / (
                    next_t - start
                )
                self._repair_occupied(start, motion, use_backfills=False)
        else:
            # Replace only this restart's provisional output. Retain forward evidence.
            for s in (*backfills, *range(start, t + 1)):
                self.out.pop(s, None)
            self.out.update(alt.out)
        self.pos, self.vel, self.lost = alt.pos, alt.vel, alt.lost
        self.seen_t, self.last_good, self.hits = alt.seen_t, alt.last_good, alt.hits
        self.credible = alt.credible
        self._seed_scale = alt._seed_scale
        self.challenger_cost["forks_switched"] += 1

    def _early_handoff_evidence(self, alternate, confirmations, coherent):
        return all(
            s in alternate.forward
            and max(p[2] for p in alternate.rows[s]) >= REPAIR_LATER_SCORE
            for s in confirmations
        )

    def _incumbent_blocks_handoff(self, t, direct, confirmations, alternate):
        """Keep an incumbent with recent strong support in charge of the path."""
        return any(
            self._strong_claim(s, direct if s == t else self.forward.get(s))
            for s in confirmations
        )

    def _coherent_handoff(self, observations, t):
        """Find the recent observations that support one rate, allowing local image jitter."""
        frames = sorted(observations)
        if len(frames) < 2 or frames[-1] != t or frames[-2] != t - 1:
            return []
        first, last = frames[-2:]
        a = np.asarray(observations[first][:2])
        b = np.asarray(observations[last][:2])
        duration = self._frame_steps(first, last)
        motion = (b - a) / duration
        suffix = [last, first]
        tolerance = max(2.0 * self._diam(a), 16.0)
        for s in reversed(frames[:-2]):
            if suffix[-1] - s > REPAIR_CORROBORATE:
                break
            dt = self._frame_steps(s, first)
            if np.hypot(*(np.asarray(observations[s][:2]) - (a - motion * dt))) > (
                tolerance * (1.0 + dt / duration) / 2.0
            ):
                break
            suffix.append(s)
        return suffix[::-1]

    def _strong_claim(self, t, claim):
        return (
            claim is not None
            and claim[2] == "hare"
            and any(
                p[2] >= REPAIR_LATER_SCORE
                and np.hypot(*(np.asarray(p[:2]) - claim[:2])) <= 0.5
                for p in self.rows[t]
            )
        )

    def _repair_occupied(self, anchor, motion, *, use_backfills=True):
        """Trace a corroborated recovery backwards before replacing any prior output."""
        end = max(0, anchor - self.back)
        position = np.asarray(self.out[anchor][:2], float)
        if use_backfills:
            following = position
            for s in range(anchor - 1, end - 1, -1):
                observation = self.out.get(s)
                if observation is None or observation[2] not in ("back", "interp"):
                    break
                if observation[2] == "back":
                    position = np.asarray(observation[:2], float)
                    motion = (following - position) / self._frame_steps(s, anchor)
                    following, anchor = position, s
        if not any(s in self.forward for s in range(end, anchor)):
            return
        self.recovery_cost["repair_attempts"] += 1
        supported = {}
        conflicts = 0
        for s in range(anchor - 1, end - 1, -1):
            dt = self._frame_steps(s, s + 1)
            centre = position - motion * dt
            found = self._h(s, centre, "occupied_back")
            self.recovery_cost["repair_crops"] += 1
            if found is None:
                break
            radius = max(2 * self._diam(centre), 16.0)
            peaks = getattr(self.hare, "last_peaks", ()) or [found]
            candidates = (
                p
                for p in peaks
                if p[2] >= self.accept
                and np.hypot(*(np.asarray(p[:2]) - centre)) <= radius
            )
            pick = max(candidates, key=lambda p: p[2], default=None)
            if pick is None:
                break
            prior = self.forward.get(s)
            actual = np.asarray(pick[:2], float)
            if prior is not None and np.hypot(*(actual - prior[:2])) > radius:
                conflicts += 1
            supported[s] = (*actual, "back")
            motion = 0.5 * motion + 0.5 * (position - actual) / dt
            position = actual
        if conflicts and len(supported) >= REPAIR_CONSISTENT:
            self.out.update(supported)
            self.recovery_cost["occupied_claims_replaced"] += conflicts

    def _second_opinion(self, t: int) -> bool:
        """The tortoise looks while the hare thinks it has the ball. A confident answer somewhere
        else takes over, and the frames since the last look are gone over again from there."""
        self.since_tortoise = 0
        self.tortoise_calls += 1
        found = self._choose(t)
        if found is None or found[2] < 0.6:
            return False
        separation = (
            self.reach / 2 if self.reach is not None else 2 * self._diam(self.pos)
        )
        if np.hypot(found[0] - self.pos[0], found[1] - self.pos[1]) <= separation:
            return False
        self.pos, self.vel, self.lost = np.asarray(found[:2], float), np.zeros(2), 0
        self.seen_t = t
        self._seed_scale = (
            (t, self.pos.copy(), self._chosen_size) if self._chosen_size else None
        )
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
            found = self._h(s, centre, "back", reference=later_at)
            if found is None:  # the frame is no longer held
                break
            found = np.asarray(found, float)
            if self._near(found, centre, s, reference=later_at):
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
            found = self._h(s, centre, "back", reference=later_at)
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
                    if q[2] >= self.accept and self._within_reach(
                        q[:2], centre, s, reference=later_at
                    ):
                        value = q[2] * float(np.exp(-0.5 * (dist / spread) ** 2))
                        if value > best:
                            pick, best = q, value
            elif self._near(np.asarray(found, float), centre, s, reference=later_at):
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


class SidelineRecheckFollower(Follower):
    """Reconsider a persistent outside track while preserving the normal tracker."""

    def __init__(self, *args, support_geometry=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.support_geometry = support_geometry
        self.outside_evidence = []
        self.last_recheck = None
        self.recheck_path = None
        self.remembered_candidate = None
        self.last_supported_recovery = None

    def _keep_forward(self, t):
        if self.inside is not None and self.support_geometry is not None:
            self._recheck_sideline(t)
        super()._keep_forward(t)

    def _recheck_sideline(self, t):
        if self.since_tortoise == 0:
            self.outside_evidence.clear()
            self.last_recheck = t
            self.recheck_path = None
            self.remembered_candidate = None
            self.last_supported_recovery = None
            return

        current = self.out.get(t)
        if self.last_supported_recovery is not None:
            stale = (
                self._frame_steps(self.last_supported_recovery, t)
                > CHALLENGER_FRAMES + REPAIR_CORROBORATE
            )
            if self._challengers is not None or stale:
                self.last_supported_recovery = None
            else:
                if self._strong_claim(t, current) and self._supported_recheck_point(
                    current
                ):
                    self.last_supported_recovery = t
                return

        self.outside_evidence = [
            (s, outside)
            for s, outside in self.outside_evidence
            if self._frame_steps(s, t) <= self.patience
        ]
        trusted_inside = False
        if current is not None and current[2] == "hare":
            x, y = current[:2]
            radius = self._diam((x, y))
            outside = not any(
                self.inside(x + dx, y + dy)
                for dx, dy in (
                    (0, 0),
                    (radius, 0),
                    (-radius, 0),
                    (0, radius),
                    (0, -radius),
                )
            )
            self.outside_evidence.append((t, outside))
            trusted_inside = (
                not outside and self.credible is not None and self.credible[2] == t
            )
        if trusted_inside or self._challengers is not None:
            self.recheck_path = None
            self.remembered_candidate = None
            if trusted_inside:
                self.outside_evidence.clear()
            return
        if self.recheck_path is not None:
            self._advance_recheck(t)
            return
        if (
            self.last_recheck is not None
            and self._frame_steps(self.last_recheck, t) >= self.patience
        ):
            outside_count = sum(outside for _, outside in self.outside_evidence)
            if outside_count >= 3 and 5 * outside_count >= 4 * len(
                self.outside_evidence
            ):
                self._search_for_recheck(t)

    def _supported_recheck_point(self, candidate):
        xy = candidate[:2]
        return bool(
            self.support_geometry.is_in_support(xy, margin_px=3 * self._diam(xy))[0]
        )

    def _search_for_recheck(self, t):
        self.last_recheck = t
        remembered = self.remembered_candidate
        self.remembered_candidate = None
        if remembered is not None and self._frame_steps(remembered[0], t) <= (
            2 * self.patience
        ):
            found = self.hare(t, remembered[1])
            self.crops += 1
            self.recovery_cost["outside_local_rechecks"] += 1
            if (
                found is not None
                and found[2] >= self.accept
                and self._supported_recheck_point(found)
            ):
                self._seed_recheck(t, found)
                if self._rec is not None:
                    self._rec["outside_probe"] = {
                        "action": "local_search",
                        "seed": _r(found),
                    }
                return

        self.tortoise_calls += 1
        self.recovery_cost["outside_checks"] += 1
        peaks = self.tortoise(t) or []
        seed = max(
            (
                p
                for p in peaks
                if p[2] >= self.accept and self._supported_recheck_point(p)
            ),
            key=lambda p: p[2],
            default=None,
        )
        if self._rec is not None:
            self._rec["outside_probe"] = {
                "action": "search",
                "seed": _r(seed),
                "peaks": _r(peaks),
            }
        if seed is not None:
            self._seed_recheck(t, seed)
            self.remembered_candidate = t, self.recheck_path.pos.copy()

    def _seed_recheck(self, t, seed):
        child = Follower(
            self.hare,
            lambda _: [],
            accept=self.accept,
            patience=self.patience,
            reach=self.reach,
            diameter=self.diameter,
            fps=self.fps,
            frame_time=self.frame_time,
        )
        child.pos, child.seen_t, child.since_tortoise = np.array(seed[:2]), t, 0
        size = self._candidate_size(seed)
        if size is not None:
            child._seed_scale = (t, child.pos.copy(), size)
        child.out[t] = (*child.pos, "tortoise")
        self.recheck_path = child
        self.recovery_cost["outside_paths_started"] += 1

    def _advance_recheck(self, t):
        child = self.recheck_path
        before = child.crops
        child.step(t)
        used = child.crops - before
        self.crops += used
        self.recovery_cost["outside_crops"] += used

        points = {}
        for s in range(t, self.last_recheck, -1):
            point = child.forward.get(s)
            if point is None:
                break
            points[s] = point
        recent = list(range(t - 2, t + 1))
        if all(
            s in points
            and self._supported_recheck_point(points[s])
            and child._strong_claim(s, points[s])
            and self._distinct_recheck_point(s, points[s])
            for s in recent
        ):
            suffix = child._coherent_handoff(points, t)
            latest = points[t]
            if len(suffix) >= len(recent) and self._recheck_has_motion(
                t, child, points, suffix
            ):
                first = recent[0]
                self.out[t] = latest
                self.pos, self.seen_t, self.last_good = child.pos, t, child.last_good
                self.vel = (
                    np.asarray(latest[:2]) - points[first][:2]
                ) / self._frame_steps(first, t)
                self.hits, self.lost, self.credible = len(recent), 0, None
                self._seed_scale = child._seed_scale
                self._confirmed_handoff_at = self.last_supported_recovery = t
                self.outside_evidence.clear()
                self.recheck_path = self.remembered_candidate = None
                self.recovery_cost["outside_paths_switched"] += 1
                if self._rec is not None:
                    self._rec["outside_probe"] = {"action": "switch", "frames": recent}
                return
        if t - self.last_recheck >= CHALLENGER_FRAMES + REPAIR_CORROBORATE:
            self.recheck_path = None

    def _recheck_has_motion(self, t, child, points, suffix):
        return np.hypot(
            *(np.asarray(points[t][:2]) - points[suffix[0]][:2])
        ) >= self._diam(points[t][:2])

    def _distinct_recheck_point(self, t, point):
        current = self.out.get(t)
        if current is None:
            return True
        xy, incumbent = np.asarray(point[:2]), current[:2]
        return np.hypot(*(xy - incumbent)) > max(self._diam(xy), self._diam(incumbent))


class IndependentScoutFollower(Follower):
    """Give an ordinary hold or restart priority over a speculative path."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.scout_start = None

    def _start_scout(self, t, seed):
        self._start_challengers(t, [seed], source="hare")
        self.scout_start = t

    def _hold_doubtful_peak(self, t, found, centre):
        scout = self._challengers
        if scout is None or scout[0] != self.scout_start:
            return super()._hold_doubtful_peak(t, found, centre)
        self._challengers = None
        result = super()._hold_doubtful_peak(t, found, centre)
        if self._challengers is None:
            self._challengers = scout
        return result

    def _step_challengers(self, t):
        if self.since_tortoise == 0 and self._challengers[0] == self.scout_start:
            self._challengers = None
            self.challenger_cost["scouts_aborted_at_restart"] += 1
            return
        super()._step_challengers(t)


class AcquisitionScoutFollower(IndependentScoutFollower):
    """Follow one lower-scoring Detector B peak without replacing the new incumbent."""

    def __init__(self, *args, support_geometry, **kwargs):
        super().__init__(*args, **kwargs)
        self.support_geometry = support_geometry
        self.acquisition_start = None
        self.acquisition_peaks = ()

    def _choose(self, t):
        # A Hare look at this frame can precede the full-field search.
        previous_rows = len(self.rows[t])
        chosen = super()._choose(t)
        self.acquisition_peaks = self.rows[t][previous_rows:]
        return chosen

    def _keep_forward(self, t):
        incumbent = self.out.get(t)
        if (
            self.support_geometry is not None
            and self.since_tortoise == 0
            and incumbent is not None
            and incumbent[2] == "tortoise"
            and self._challengers is None
        ):
            self._scout_acquisition(t, incumbent)
        super()._keep_forward(t)

    def _scout_acquisition(self, t, incumbent):
        peaks = self.acquisition_peaks
        chosen = next(
            (peak for peak in peaks if dist(peak[:2], incumbent[:2]) < 0.01), None
        )
        if chosen is None:
            return
        score_floor = max(KALMAN["low"], 0.5 * chosen[2])
        alternatives = self._distinct_alternatives(
            chosen, [p for p in peaks if p[2] >= score_floor]
        )
        seed = next(
            (
                p
                for p in alternatives
                if self.support_geometry.is_in_support(
                    p[:2], margin_px=3 * self._diam(p[:2])
                )[0]
            ),
            None,
        )
        if seed is not None:
            self._start_scout(t, seed)
            self.acquisition_start = t
            self.recovery_cost["acquisition_scouts"] += 1
            if self._rec is not None:
                self._challengers[2][0].trace = []
                self._rec["acquisition_scout"] = {"incumbent": chosen, "seed": seed}

    def _step_challengers(self, t):
        acquisition = (
            self._challengers[2][0]
            if self._challengers[0] == self.acquisition_start
            else None
        )
        super()._step_challengers(t)
        if (
            self._rec is not None
            and acquisition is not None
            and acquisition.trace
            and acquisition.trace[-1]["t"] == t
        ):
            self._rec["acquisition_scout_step"] = acquisition.trace[-1]

    def _coherent_handoff(self, observations, t):
        suffix = super()._coherent_handoff(observations, t)
        scout = self._challengers
        if (
            not suffix
            or scout is None
            or scout[0] != self.acquisition_start
            or observations is not scout[2][0].out
        ):
            return suffix
        alternate = scout[2][0]
        recent = suffix[-3:]
        if len(recent) < 3 or not all(
            alternate._strong_claim(s, observations[s]) for s in recent
        ):
            return []
        if dist(observations[recent[0]][:2], observations[t][:2]) < self._diam(
            observations[t][:2]
        ):
            return []
        return suffix


class AcquisitionAnchorFollower(AcquisitionScoutFollower):
    """Protect a newly confirmed path through a gap when its last observations agree."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.confirmed_acquisition = None

    def _step_challengers(self, t):
        is_acquisition = self._challengers[0] == self.acquisition_start
        super()._step_challengers(t)
        if is_acquisition and self._confirmed_handoff_at == t:
            self.confirmed_acquisition = t

    def _keep_forward(self, t):
        if self.since_tortoise == 0:
            self.confirmed_acquisition = None
        super()._keep_forward(t)

    def _hold_doubtful_peak(self, t, found, centre):
        found = super()._hold_doubtful_peak(t, found, centre)
        if (
            found is None
            or self.confirmed_acquisition is None
            or self.credible is None
            or self.last_good is None
            or self.lost < REPAIR_CORROBORATE
        ):
            return found
        x, y, trusted_at = self.credible
        _, recent = self.last_good
        scale = self._diam(recent)
        radius = max(JUMP_DIAMETERS * scale, JUMP_FLOOR_PX)
        if (
            trusted_at < self.confirmed_acquisition
            or self._frame_steps(trusted_at, t) > self.patience
            or dist((x, y), recent) > 2 * scale
            or dist(found[:2], recent) <= radius
        ):
            return found
        self.recovery_cost["acquisition_anchor_holds"] += 1
        if self._rec is not None:
            self._rec["acquisition_anchor_hold"] = {
                "last_good": list(map(float, recent)),
                "rejected": list(map(float, found)),
            }
        return max(
            (
                p
                for p in self.hare.last_peaks
                if dist(p[:2], recent) <= radius and self._near(p, centre, t)
            ),
            key=lambda p: p[2],
            default=None,
        )


class AcquisitionSidelineFollower(AcquisitionAnchorFollower, SidelineRecheckFollower):
    """Check both an ambiguous acquisition and a persistently outside track."""


class ExtendedAcquisitionFollower(AcquisitionSidelineFollower):
    """Give the independent opening scout a second corroboration window."""

    def __init__(self, *args, strong_suffix=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.strong_suffix = strong_suffix

    def _challenger_horizon(self, start):
        horizon = super()._challenger_horizon(start)
        return 2 * horizon if self._extends_acquisition(start) else horizon

    def _extends_acquisition(self, start):
        return start == self.acquisition_start

    def _coherent_handoff(self, observations, t):
        suffix = super()._coherent_handoff(observations, t)
        scout = self._challengers
        if not (
            self.strong_suffix
            and scout is not None
            and self._extends_acquisition(scout[0])
            and observations is scout[2][0].out
        ):
            return suffix
        alternate = scout[2][0]
        verified = []
        for frame in reversed(suffix):
            if frame != t - len(verified) or not alternate._strong_claim(
                frame, observations[frame]
            ):
                break
            verified.append(frame)
        return verified[::-1] if len(verified) >= REPAIR_CONSISTENT else []


class CropRecoveryFollower(AcquisitionSidelineFollower):
    """Run an independent full-field scout after exhausting local crop coverage."""

    def __init__(self, *args, allow_gap_recheck=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.allow_gap_recheck = allow_gap_recheck
        self.last_gap_check = None

    def _crop_exhausted(self, t, last_position, elapsed):
        crop = getattr(self.hare, "last_crop", None)
        return (
            crop is not None
            and elapsed >= REPAIR_CORROBORATE + 1
            and dist(last_position, self._predict(t)) >= crop[2] / 2
        )

    def _can_search_gap(self, elapsed, exhausted_crop):
        return exhausted_crop

    def _gap_candidate_score(self, row, diameter):
        return self.accept

    def _gap_seed(self, row, last_position):
        xy = row[:2]
        diameter = self._diam(xy)
        return (
            row[2] >= self._gap_candidate_score(row, diameter)
            and dist(last_position, xy) > diameter
            and self.support_geometry.is_in_support(xy, margin_px=3 * diameter)[0]
        )

    def _keep_forward(self, t):
        super()._keep_forward(t)
        if (
            self.support_geometry is None
            or self.last_good is None
            or self._challengers is not None
            or self.recheck_path is not None
            or self.since_tortoise < self.patience
            or t in self.out
        ):
            return
        last_frame, last_position = self.last_good
        elapsed = self._frame_steps(last_frame, t)
        exhausted_crop = self._crop_exhausted(t, last_position, elapsed)
        if not self._can_search_gap(elapsed, exhausted_crop) or (
            self.last_gap_check is not None
            and self._frame_steps(self.last_gap_check, t) < self.patience
        ):
            return
        if self.allow_gap_recheck is not None and not self.allow_gap_recheck(t):
            self.recovery_cost["phase_suppressed_gap_checks"] += 1
            return
        self.last_gap_check = t
        self.tortoise_calls += 1
        self.recovery_cost["missing_ball_checks"] += 1
        seed = max(
            (
                row
                for row in self.tortoise(t) or ()
                if self._gap_seed(row, last_position)
            ),
            key=lambda row: (row[2] >= self.accept, row[2]),
            default=None,
        )
        if seed is not None:
            self._start_scout(t, seed)
            self.acquisition_start = t
            if seed[2] < self.accept:
                self.recovery_cost["weak_recheck_scouts"] += 1
            if self._rec is not None:
                self._challengers[2][0].trace = []
        if self._rec is not None:
            self._rec["missing_ball_check"] = {
                "last_position": list(map(float, last_position)),
                "exhausted_crop": exhausted_crop,
                "seed": seed,
            }


class CombinedRecoveryFollower(CropRecoveryFollower, ExtendedAcquisitionFollower):
    """Extend opening scouts while keeping the ordinary crop recovery handoff."""

    def _extends_acquisition(self, start):
        return super()._extends_acquisition(start) and start != self.last_gap_check


class StationarySpareFollower(CombinedRecoveryFollower):
    """Confirm a followable replacement before declining a known off-field spare."""

    def __init__(self, hare, tortoise, *, allow_spare_recovery=None, **kwargs):
        super().__init__(hare, self._search_without_spare, **kwargs)
        self._full_field_search = tortoise
        self.allow_spare_recovery = allow_spare_recovery
        self._displaced_spare = None
        self._checked_prior_motion = None

    def _step(self, t):
        if self.allow_spare_recovery is not None and not self.allow_spare_recovery(t):
            self._displaced_spare = None
            self._checked_prior_motion = None
        if self._displaced_spare is not None:
            last, _, _ = self._displaced_spare
            if self._frame_steps(last, t) > 2 * self.patience:
                self._displaced_spare = None
        super()._step(t)

    def _candidate_is_spare(self, t, xy):
        if self._displaced_spare is None or t is None:
            return False
        last, started, centre = self._displaced_spare
        return (
            started <= t
            and self._frame_steps(last, t) <= 2 * self.patience
            and (dist(xy, centre) <= self._diam(centre))
        )

    def _search_without_spare(self, t):
        return [
            candidate
            for candidate in self._full_field_search(t) or ()
            if not self._candidate_is_spare(t, candidate[:2])
        ]

    def _near(self, found, centre, t=None, *, reference=None):
        return not self._candidate_is_spare(t, found[:2]) and super()._near(
            found, centre, t, reference=reference
        )

    def _stationary_outside_incumbent(self, t):
        current = self.out.get(t)
        if (
            current is None
            or current[2] != "hare"
            or self._supported_recheck_point(current)
        ):
            return None
        centre = current[:2]
        diameter = self._diam(centre)
        history = [
            point
            for frame in range(max(0, t - self.patience), t)
            if self._frame_steps(frame, t) <= self.patience
            and (point := self.forward.get(frame)) is not None
            and point[2] == "hare"
        ]
        if len(history) < REPAIR_CORROBORATE or any(
            dist(point[:2], centre) > diameter for point in history
        ):
            return None
        return centre

    def _advance_recheck(self, t):
        eligible = self.allow_spare_recovery is None or self.allow_spare_recovery(t)
        displaced = self._stationary_outside_incumbent(t) if eligible else None
        super()._advance_recheck(t)
        if displaced is not None and self.last_supported_recovery == t:
            self._displaced_spare = (t, t, displaced)
            self.recovery_cost["stationary_spares_displaced"] += 1

    def _keep_forward(self, t):
        super()._keep_forward(t)
        if self._displaced_spare is not None:
            current = self.forward.get(t)
            if self._strong_claim(t, current) and self._supported_recheck_point(
                current
            ):
                _, started, centre = self._displaced_spare
                self._displaced_spare = (t, started, centre)

    def _recheck_has_motion(self, t, child, points, suffix):
        if super()._recheck_has_motion(t, child, points, suffix):
            return True
        if self.allow_spare_recovery is not None and not self.allow_spare_recovery(t):
            return False
        if self._stationary_outside_incumbent(t) is None:
            return False

        start = self.last_recheck
        if start < REPAIR_CORROBORATE or suffix[0] != start + 1:
            return False  # Do not connect the look-back across an unobserved frame.
        if self._checked_prior_motion == start:
            return False  # The source frames and seed cannot change during this probe.
        self._checked_prior_motion = start
        seed = child.out[start][:2]
        position = seed
        for frame in range(start - 1, start - 1 - REPAIR_CORROBORATE, -1):
            peak = self._h(frame, position, "outside_motion_back", reference=frame + 1)
            self.recovery_cost["outside_motion_back_crops"] += 1
            if (
                peak is None
                or peak[2] < REPAIR_LATER_SCORE
                or not self._near(peak, position, frame, reference=frame + 1)
                or not self._supported_recheck_point(peak)
            ):
                return False
            position = peak[:2]
        if dist(seed, position) >= self._diam(seed):
            self.recovery_cost["outside_motion_back_confirmed"] += 1
            return True
        return False


class AnchoredGapFollower(CombinedRecoveryFollower):
    """Keep weak post-gap displacements provisional when the old path has support."""

    def _supports_gap_prediction(self, scale):
        last = self.seen_t
        supports = 0
        for frame in range(max(0, last - REPAIR_VEL_FRAMES), last + 1):
            observed = self.forward.get(frame)
            if not self._strong_claim(frame, observed):
                continue
            elapsed = self._frame_steps(frame, last)
            if (
                elapsed <= REPAIR_VEL_FRAMES
                and dist(observed[:2], self.pos - self.vel * elapsed) <= 2 * scale
            ):
                supports += 1
        return supports >= REPAIR_CORROBORATE

    def _hold_doubtful_peak(self, t, found, centre):
        found = super()._hold_doubtful_peak(t, found, centre)
        if (
            found is None
            or self.lost < REPAIR_REACQUIRE
            or found[2] >= REPAIR_LATER_SCORE
            or not self._near(found, centre, t)
        ):
            return found

        scale = self._diam(centre)
        steps = self._frame_steps(self.seen_t, t)
        radius = 2 * scale + 0.5 * hypot(*self.vel) * steps

        def continues(peak):
            # After an occlusion the ball may have slowed or stopped near the old position.
            return (
                dist(peak[:2], centre) <= radius
                or dist(peak[:2], self.pos) <= 2 * scale
            )

        if continues(found) or not self._supports_gap_prediction(scale):
            return found
        if self._challengers is None:
            self._start_challengers(t, [found], source="hare")
        self.recovery_cost["weak_gap_displacements_held"] += 1
        if self._rec is not None:
            self._rec["weak_gap_hold"] = {
                "candidate": _r(found),
                "elapsed_s": _r(steps / self.fps),
                "radius": _r(radius),
                "last_observation": _r(self.pos),
            }
        return max(
            (
                peak
                for peak in self.hare.last_peaks
                if continues(peak) and self._near(peak, centre, t)
            ),
            key=lambda peak: peak[2],
            default=None,
        )


@dataclass
class LossCandidate:
    xy: tuple[float, float]
    observations: tuple[tuple[int, tuple], ...] = ()


class LocalFirstLossFollower(AnchoredGapFollower):
    """Reacquire from the last strong observation before returning to normal tracking."""

    WAIT_S = 0.5
    SWEEP_REPEAT_S = 0.5
    EVIDENCE_WINDOW_S = 0.5
    CONFIRM_S = 0.15
    MAX_SWEEP_CANDIDATES = 4
    LOCAL_RADIUS_DIAMETERS = 4

    def __init__(
        self,
        *args,
        sweep,
        global_search_after_s=None,
        global_recovery_guard=None,
        global_recovery_scout=None,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self._sweep = sweep
        self._global_search_after_s = global_search_after_s
        self._global_recovery_guard = global_recovery_guard
        self._global_recovery_scout = global_recovery_scout
        self._loss_anchor = None
        self._loss_candidates = []
        self._loss_search_at = None
        self._loss_deferred_at = None

    def _start_loss_wait(self):
        at = self.seen_t
        if (
            not self.lost
            or at is None
            or self._challengers is not None
            or self.recheck_path is not None
            or not self._strong_claim(at, self.forward.get(at))
        ):
            return
        self._loss_anchor = at
        self._loss_search_at = at
        self.recovery_cost["local_loss_starts"] += 1
        if self._rec is not None:
            self._rec["local_loss_anchor"] = {"frame": at, "xy": _r(self.pos)}

    def _loss_peak(self, t, xy, radius):
        found = self._h(t, xy, "local_loss", reference=self._loss_anchor)
        peaks = getattr(self.hare, "last_candidate_peaks", None)
        if peaks is None:
            peaks = (found,) if found is not None else ()
        eligible = [
            p for p in peaks if p[2] >= self.accept and dist(p[:2], xy) <= radius
        ]
        best = max(eligible, key=lambda p: p[2], default=None)
        if best is not None and any(
            p[2] > 0.75 * best[2] and dist(p[:2], best[:2]) > self._diam(best[:2])
            for p in eligible
        ):
            return None
        return best

    def _anchor_loss_peak(self, t, scale):
        return self._loss_peak(t, self.pos, self.LOCAL_RADIUS_DIAMETERS * scale)

    def _anchor_expired(self, t):
        return (
            self._global_search_after_s is not None
            and self._gate_elapsed(t, self._loss_anchor) + 1e-9
            >= self._global_search_after_s
        )

    def _step(self, t):
        if self._loss_anchor is None:
            self._start_loss_wait()
            if self._loss_anchor is None:
                return super()._step(t)
        self.lost += 1
        self.since_tortoise += 1
        scale = self._diam(self.pos)
        local_peak = self._anchor_loss_peak(t, scale)
        survivors = []
        for candidate in self._loss_candidates:
            peak = self._loss_peak(t, candidate.xy, 2 * self._diam(candidate.xy))
            if peak is not None:
                prior = candidate.observations
                if prior and prior[-1][0] != t - 1:
                    prior = ()
                self._add_loss_observation(survivors, prior, t, peak)
        if local_peak is not None:
            self._add_loss_observation(survivors, (), t, local_peak)
        if self._confirm_loss_candidates(t, survivors, scale):
            return

        deadline = (
            self.WAIT_S
            if self._loss_search_at == self._loss_anchor
            else self.SWEEP_REPEAT_S
        )
        start_sweep = False
        if self._gate_elapsed(t, self._loss_search_at) + 1e-9 >= deadline:
            strong_local = (
                local_peak is not None
                and local_peak[2] >= REPAIR_LATER_SCORE
                and dist(self.pos, local_peak[:2]) <= 2 * scale
            )
            if strong_local and self._loss_deferred_at is None:
                self._loss_deferred_at = t
            start_sweep = (
                not strong_local
                or self._gate_elapsed(t, self._loss_deferred_at) > self.CONFIRM_S
            )
        choices = ()
        if self._anchor_expired(t) and self._global_recovery_scout is not None:
            if start_sweep:
                self._start_loss_sweep(t)
            rows = self._global_recovery_scout(t, start_sweep)
            if rows is not None:
                choices = self._global_loss_candidates(t, rows)
        elif start_sweep:
            choices = self._sweep_loss_candidates(t, scale)
        for candidate in choices:
            if any(
                dist(candidate.xy, existing.xy) <= self._diam(existing.xy)
                for existing in survivors
            ):
                continue
            peak = self._loss_peak(t, candidate.xy, 2 * self._diam(candidate.xy))
            if peak is not None:
                self._add_loss_observation(survivors, (), t, peak)
        if self._anchor_expired(t):
            survivors.sort(key=lambda candidate: -len(candidate.observations))
        else:
            survivors.sort(key=lambda candidate: dist(candidate.xy, self.pos))
        self._loss_candidates = survivors[: self.MAX_SWEEP_CANDIDATES + 1]

    def _confirm_loss_candidates(self, t, candidates, scale):
        anchor_expired = self._anchor_expired(t)
        supported = []
        for candidate in candidates:
            first, first_peak = candidate.observations[0]
            if len(candidate.observations) < REPAIR_CONSISTENT:
                continue
            measured_motion = (
                self._gate_elapsed(t, first) + 1e-9 >= self.CONFIRM_S
                and dist(candidate.xy, first_peak[:2]) >= 0.5 * self._diam(candidate.xy)
                and len(self._coherent_handoff(dict(candidate.observations), t))
                == len(candidate.observations)
            )
            near_anchor = (
                not anchor_expired and dist(candidate.xy, self.pos) <= 2 * scale
            )
            if measured_motion or near_anchor:
                if (
                    anchor_expired
                    and self._global_recovery_guard is not None
                    and not self._global_recovery_guard.accept(
                        t, candidate, self.forward
                    )
                ):
                    continue
                supported.append(candidate)
                if not anchor_expired:
                    break
        if len(supported) != 1:
            return False
        self._resume_loss_track(t, supported[0])
        return True

    def _add_loss_observation(self, survivors, prior, t, peak):
        xy = tuple(peak[:2])
        if all(dist(c.xy, xy) > self._diam(xy) for c in survivors):
            recent = tuple(
                (s, p)
                for s, p in prior
                if self._gate_elapsed(t, s) <= self.EVIDENCE_WINDOW_S
            )
            survivors.append(LossCandidate(xy, (*recent, (t, tuple(peak)))))

    def _start_loss_sweep(self, t):
        self._loss_search_at = t
        self._loss_deferred_at = None
        self.tortoise_calls += 1

    def _global_loss_candidates(self, t, rows):
        self.recovery_cost["global_loss_sweeps"] += 1
        if self._global_recovery_guard is not None:
            rows = self._global_recovery_guard.rows(t, rows, self.forward)
        rows = sorted(rows, key=lambda row: -row[2])
        if self._rec is not None:
            self._rec["global_loss_sweep"] = {"candidates": len(rows)}
        return [
            LossCandidate(tuple(row[:2])) for row in rows[: self.MAX_SWEEP_CANDIDATES]
        ]

    def _sweep_loss_candidates(self, t, scale):
        self._start_loss_sweep(t)
        if self._anchor_expired(t):
            return self._global_loss_candidates(t, self.tortoise(t) or ())
        self.recovery_cost["local_loss_sweeps"] += 1
        rows = self._sweep(t, self.pos)
        steps = self._frame_steps(self._loss_anchor, t)
        rate = hypot(*self.vel)
        reach = 4 * scale + 2 * rate * steps
        heading = self.vel / rate if rate * REPAIR_CONSISTENT >= scale else None
        eligible = [
            row
            for row in rows
            if dist(row[:2], self.pos) <= reach
            and (
                heading is None
                or np.dot(np.asarray(row[:2]) - self.pos, heading) >= -2 * scale
            )
        ]
        closest = sorted(eligible, key=lambda row: dist(row[:2], self.pos))
        if self._rec is not None:
            self._rec["local_loss_sweep"] = {"candidates": len(closest), "reach": reach}
        return [
            LossCandidate(tuple(row[:2]))
            for row in closest[: self.MAX_SWEEP_CANDIDATES]
        ]

    def _resume_loss_track(self, t, candidate):
        first, first_peak = candidate.observations[0]
        self.pos = np.asarray(candidate.xy, float)
        self.vel = (self.pos - first_peak[:2]) / self._frame_steps(first, t)
        self.seen_t = t
        self.last_good = (t, self.pos.copy())
        self.lost = 0
        self.hits = len(candidate.observations)
        self.consistent = 0
        self.since_tortoise = 1
        if self.kalman is not None:
            self.v_unc = self.kalman["v_confident"]
        self._seed_scale = None
        self._confirmed_handoff_at = t
        self.credible = (*self.pos, t)
        self.out.update(
            (s, (*peak[:2], "hare" if s == t else "back"))
            for s, peak in candidate.observations
        )
        self._loss_anchor = None
        self._loss_candidates = []
        self._loss_deferred_at = None
        self.recovery_cost["local_loss_confirmed"] += 1
        if self._rec is not None:
            self._rec["local_loss_confirmed"] = list(range(first, t + 1))

    def _keep_forward(self, t):
        if self._loss_anchor is None:
            super()._keep_forward(t)
        else:
            Follower._keep_forward(self, t)


class MotionAimLossFollower(LocalFirstLossFollower):
    """Add a bounded, slower-motion aim when the last-sighting look misses a fast ball."""

    def _anchor_loss_peak(self, t, scale):
        point = super()._anchor_loss_peak(t, scale)
        elapsed = self._gate_elapsed(t, self._loss_anchor)
        if (
            point is not None
            or elapsed > 0.75
            or hypot(*self.vel) * self.fps * self.CONFIRM_S
            <= self.LOCAL_RADIUS_DIAMETERS * scale
        ):
            return point
        shift = 0.5 * self.vel * self._frame_steps(self._loss_anchor, t)
        if hypot(*shift) <= 2 * scale:
            return None
        aim = self.pos + shift
        self.recovery_cost["motion_aim_looks"] += 1
        peak = self._loss_peak(t, aim, self.LOCAL_RADIUS_DIAMETERS * self._diam(aim))
        if self._rec is not None:
            self._rec["motion_aim"] = {"centre": _r(aim), "peak": _r(peak)}
        return peak


class ExpiredHeadingFollower(MotionAimLossFollower):
    """Keep the near-first search budget after expiry and demand fresh, unique motion."""

    EXPIRED_WINDOW_S = 0.4
    EXPIRED_TRAVEL_DIAMETERS = 2.0

    def _sweep_loss_candidates(self, t, scale):
        if not self._anchor_expired(t):
            return super()._sweep_loss_candidates(t, scale)
        self._start_loss_sweep(t)
        # The detector decides whether this request is local, full or deferred.
        return self._global_loss_candidates(t, self._sweep(t, self.pos))

    def _confirm_loss_candidates(self, t, candidates, scale):
        if not self._anchor_expired(t):
            return super()._confirm_loss_candidates(t, candidates, scale)
        supported = None
        for candidate in candidates:
            recent = tuple(
                (s, p)
                for s, p in candidate.observations
                if self._gate_elapsed(t, s) <= self.EXPIRED_WINDOW_S + 1e-9
            )
            if len(recent) < REPAIR_CONSISTENT:
                continue
            first, peak = recent[0]
            if (
                self._gate_elapsed(t, first) + 1e-9 < self.CONFIRM_S
                or dist(candidate.xy, peak[:2])
                < self.EXPIRED_TRAVEL_DIAMETERS * self._diam(candidate.xy)
                or len(self._coherent_handoff(dict(recent), t)) != len(recent)
            ):
                continue
            if supported is not None:
                return False
            supported = LossCandidate(candidate.xy, recent)
        if supported is None:
            return False
        guard = self._global_recovery_guard
        if guard is not None and not guard.accept(t, supported, self.forward):
            return False
        self._resume_loss_track(t, supported)
        return True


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


def stretches(labels, gap: int, min_len: int, *, halves=None):
    """Inclusive ranges with labelled balls at most ``gap`` apart, split at half boundaries."""
    labels = sorted(labels)
    if halves is not None:
        return [
            span
            for first, end in sorted(halves)
            for span in stretches((t for t in labels if first <= t < end), gap, min_len)
        ]
    out, start, last = [], None, None
    for t in labels:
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
            if old < t - self.keep:
                continue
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


STRIP_UNIT = 32  # the model halves its input this far down before growing it again


class HareModel:
    def __init__(
        self, run: Path, session, keep: int, *, all_eligible_peaks: bool = False
    ):
        self.spec = json.loads((run / "manifest.json").read_bytes())["input"]
        self.session = session
        self.frames = FrameStore(keep)
        self.keep = keep
        self.all_eligible_peaks = all_eligible_peaks
        self.video_rotation = 0
        self._strip_input = None
        self._batch = None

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

    def __call__(self, t, centre, side=None):
        """``side``: source px the crop covers, shrunk to the model's crop size (default 1x)."""
        sp = self.spec
        if sp.get("ball_px") and side is None:
            raise ValueError("this model needs crops sized to the ball")
        if not self._ready(t):
            return None
        c = side or sp["crop"]
        h, w = self.frames[t].shape[:2]
        x0 = int(np.clip(round(float(centre[0])) - c // 2, 0, w - c))
        y0 = int(np.clip(round(float(centre[1])) - c // 2, 0, h - c))
        self.last_crop = (x0, y0, c)
        views = {
            o: shrink(self._view(t, o, x0, y0, c, c), sp["crop"]) for o in sp["offsets"]
        }
        return self._find(views, x0, y0, w, h, c / sp["crop"])

    def strip(self, t, box):
        """Search one large rectangle ``(x0, y0, width, height)`` in a single run. The model is all
        convolutions, so away from the rectangle's edge it answers as it does for a crop."""
        sp = self.spec
        if sp.get("ball_px") or sp["pos"] or sp.get("pre") or sp.get("extra"):
            raise ValueError("this model's input depends on the crop: no strips")
        if any(v % STRIP_UNIT for v in box[2:]):
            raise ValueError(f"strip sides must be multiples of {STRIP_UNIT}")
        if not self._ready(t):
            return None
        h, w = self.frames[t].shape[:2]
        x0, y0, wide, high = box
        if min(x0, y0) < 0 or x0 + wide > w or y0 + high > h:
            raise ValueError("strip outside the picture")
        views = {o: self._view(t, o, *box) for o in sp["offsets"]}
        if not sp["diff"] or sp["colour_all"]:
            return self._find(views, x0, y0, w, h)
        self._strip_input = build_strip_input(views, sp["offsets"], self._strip_input)
        return self._run(self._strip_input, x0, y0, w, h)

    def many(self, t, centres, batch: int) -> list[tuple] | None:
        """The peaks of all crops around ``centres``, found ``batch`` crops at a time. A centre is ``(x, y)`` or
        ``(x, y, side)``, with ``side`` as for a single crop.

        Every run holds exactly ``batch`` crops, the last one filled up with crops already in it, because
        a new input size makes the graphics runtime choose its methods again. ``last_seconds`` says what
        making the input, the model and reading its answer took."""
        sp = self.spec
        if sp.get("pre") or sp.get("extra") or (sp["pos"] and sp.get("ball_px")):
            raise ValueError("this model's input is not made for batches")
        if sp.get("ball_px") and any(len(c) < 3 for c in centres):
            raise ValueError("this model needs crops sized to the ball")
        if not sp["diff"] or sp["colour_all"]:
            raise ValueError("batches are made for grey neighbours with differences")
        self.last_seconds = dict.fromkeys(("input", "model", "answer"), 0.0)
        if not self._ready(t):
            return None
        c, (h, w) = sp["crop"], self.frames[t].shape[:2]
        seen = 3 + 2 * (len(sp["offsets"]) - 1)  # channels made from the pictures
        size = (batch, seen + (2 if sp["pos"] else 0), c, c)
        if self._batch is None or self._batch.shape != size:
            self._batch = np.empty(size, np.float32)
        corners = []
        for x, y, *sized in centres:
            side = int(sized[0]) if sized else c
            x0 = int(np.clip(round(float(x)) - side // 2, 0, w - side))
            y0 = int(np.clip(round(float(y)) - side // 2, 0, h - side))
            corners.append((x0, y0, side))
        peaks: list[tuple] = []
        for at in range(0, len(corners), batch):
            part, tick = corners[at : at + batch], time.perf_counter()
            for i, (x0, y0, side) in enumerate(part):
                views = {o: shrink(self._view(t, o, x0, y0, side, side), c) for o in sp["offsets"]}  # fmt: skip
                build_strip_input(views, sp["offsets"], self._batch[i, :seen])
                if sp["pos"]:
                    self._batch[i, seen:] = place_planes(x0, y0, w, h, c, c)
            self._batch[len(part) :] = self._batch[0]
            ready = time.perf_counter()
            heat, off = self.session.run(["heat", "offset"], {"crops": self._batch})
            done = time.perf_counter()
            for i, (x0, y0, side) in enumerate(part):
                self._decode_crop(heat[i, 0], off[i], x0, y0, w, h, side / c)
                peaks += self.last_candidate_peaks
            self.last_seconds["input"] += ready - tick
            self.last_seconds["model"] += done - ready
            self.last_seconds["answer"] += time.perf_counter() - done
        return peaks

    def _view(self, t, o, x0, y0, wide, high):
        return self.frames[t + o][y0 : y0 + high, x0 : x0 + wide]

    def _ready(self, t) -> bool:
        self.last_crop = None  # (x0, y0, size) of the crop looked at, for the trace
        self.last_peaks: list[tuple] = []
        self.last_candidate_peaks: list[tuple] = []
        self.last_ranked_peaks: list[tuple] = []
        return all(t + o in self.frames for o in self.spec["offsets"])

    def _find(self, views, x0, y0, w, h, zoom=1.0):
        sp = self.spec
        crops = {
            o: preprocess(np.ascontiguousarray(v), sp.get("pre", []))
            for o, v in views.items()
        }
        x = build_input(
            crops,
            sp["offsets"],
            sp["diff"],
            sp["colour_all"],
            (x0, y0, w, h) if sp["pos"] else None,
        )
        x = add_extra_channels(x, crops, sp.get("extra", []))
        return self._run(x, x0, y0, w, h, zoom)

    def _run(self, x, x0, y0, w, h, zoom=1.0):
        heat, off = self.session.run(["heat", "offset"], {"crops": x[None]})
        return self._decode_crop(heat[0, 0], off[0], x0, y0, w, h, zoom)

    def _decode_crop(self, heat, off, x0, y0, width, height, zoom=1.0):
        region = timestamp_region(width, height, self.video_rotation)
        px, py, score = decode_top(heat, off)
        found = (x0 + px * zoom, y0 + py * zoom, score)
        # Decode once. Each gate sees the same set even when variants share this model.
        self.last_candidate_peaks = [
            (x0 + qx * zoom, y0 + qy * zoom, s)
            for qx, qy, s in top_peaks(heat, off, None)
            if not is_timestamp(x0 + qx * zoom, y0 + qy * zoom, region)
        ]
        if is_timestamp(*found[:2], region):
            if not self.last_candidate_peaks:
                return None
            found = self.last_candidate_peaks[0]
        self.last_ranked_peaks = self.last_candidate_peaks[:PEAKS] or [found]
        if self.all_eligible_peaks:
            self.last_peaks = [p for p in self.last_candidate_peaks if p[2] >= 0.3] or [
                found
            ]
        else:
            self.last_peaks = self.last_ranked_peaks
        return found


def top_peaks(
    heat: np.ndarray, off: np.ndarray, k: int | None = PEAKS, floor=PEAK_FLOOR
):
    """The best ``k`` local maxima (3x3), or all if ``k`` is None, scoring ``floor`` or more, as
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


def _collect_replay_epochs(epochs):
    """Join completed outputs for scoring after all tracking decisions have been made."""
    first, last = epochs[0], epochs[-1]
    for epoch in epochs[1:]:
        first.out.update(epoch.out)
        first.forward.update(epoch.forward)
        first.rows.update(epoch.rows)
        if first.trace is not None:
            first.trace.extend(
                {**row, "calls": row["calls"] + first.tortoise_calls}
                for row in epoch.trace
            )
        first.tortoise_calls += epoch.tortoise_calls
        first.crops += epoch.crops
        first.local_calls += epoch.local_calls
        first.local_tiles += epoch.local_tiles
        for key, count in epoch.challenger_cost.items():
            if key == "max_active_paths":
                first.challenger_cost[key] = max(first.challenger_cost[key], count)
            else:
                first.challenger_cost[key] += count
        first.recovery_cost.update(epoch.recovery_cost)
    last.out, last.forward, last.rows, last.trace = (
        first.out,
        first.forward,
        first.rows,
        first.trace,
    )
    last.tortoise_calls, last.crops = first.tortoise_calls, first.crops
    last.local_calls, last.local_tiles = first.local_calls, first.local_tiles
    last.challenger_cost, last.recovery_cost = (
        first.challenger_cost,
        first.recovery_cost,
    )
    return last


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
    geometry=None,
    clocks=None,
    allow_spare_recovery=None,
    restart_frames=(),
    global_recovery_guard=None,
    global_recovery_scout=None,
    frame_source=None,
    on_step=None,
):
    """One stretch: the loop's answers, the tortoise alone at the labelled frames, its searches,
    and the replay frames that did not decode. ``trace``: the ``MAIN`` version keeps a per-frame
    trace (``followers[MAIN].trace``). ``variants``: the versions to run (default all non-opt-in).
    Supply ``allow_spare_recovery(frame)`` to clear spare suppression during known stoppages
    and restarts in the stationary-spare opt-in. Supply reviewed global ``restart_frames``
    to start a fresh follower at each boundary and keep earlier output available for scoring.
    The global recovery and expired heading opt-ins can check detector rows and proposed
    tracks against causal player observations through ``global_recovery_guard``. Only
    global recovery consumes source-frame detector groups from ``global_recovery_scout``.

    A shared decoder can supply ``frame_source``, an ordered iterable of
    (native index, display-oriented BGR image) pairs. The caller owns it.
    ``on_step(now, followers)`` gets a read-only view by convention after
    all variants have advanced. Later repairs can still change recent rows.
    """
    from training.data_prep.segment_decode import (  # noqa: PLC0415
        iter_frames_from_segments,
        segment_frame_times,
    )
    from video_grouper.inference.ball_detector import DetectorFrame  # noqa: PLC0415

    if variants is None:
        variants = [name for name in VARIANTS if name not in OPT_IN_VARIANTS]
    parallel = any(VARIANTS[name].get("parallel") for name in variants)
    start, end = clip
    rotation = int(gj.get("video_rotation") or 0)
    if isinstance(hare_model, HareModel):
        hare_model.video_rotation = rotation
    offsets = hare_model.spec["offsets"]
    ahead = max(offsets)
    wanted = range(
        max(0, start - 10 + min(offsets)), end + ahead + 1
    )  # 10 back, for motion
    segs = sorted(gj["segments"], key=lambda s: int(s["global_offset"]))
    clocks = {} if clocks is None else clocks
    times = {}
    last_time = None
    for s in segs:
        first, n = int(s["global_offset"]), int(s["frames"])
        if first < wanted.stop and first + n > wanted.start:
            local = stage / f"{s['seg']}.mp4"
            if (frame_source is None or first not in clocks) and not local.exists():
                shutil.copy2(game_dir / local.name, local)
            if first not in clocks:
                clock = segment_frame_times(local)
                if len(clock) != n or len(set(clock)) != n:
                    raise ValueError(f"Invalid presentation clock for {local}")
                clocks[first] = clock
            clock = clocks[first]
            base = (
                0.0
                if last_time is None
                else last_time + 1.0 / float(s.get("fps") or FPS)
            )
            times.update((first + i, base + elapsed) for i, elapsed in enumerate(clock))
            last_time = base + clock[-1]
    hare_model.frames.clear()

    seen: dict[int, tuple | None] = {}

    def search(t):
        if t not in seen:
            seen[t] = look(t)
        return seen[t]

    def look(t, near=None):
        img = hare_model.frames[t]
        height, width = img.shape[:2]
        overlay = timestamp_region(width, height, rotation)
        det = detector(img)
        frame = DetectorFrame(img, 0, 0.0)
        near_first = getattr(det, "detect_near_first", None)
        if near is not None:
            found = (
                near_first(frame, near) if near_first is not None else det.detect(frame)
            )
            ordered = sorted(found, key=lambda c: dist(c[:2], near))
        else:
            found = det.detect(frame)
            ordered = sorted(found, key=lambda c: -c[2])
        ordered = [c for c in ordered if not is_timestamp(c[0], c[1], overlay)]
        return [
            (
                float(c[0]),
                float(c[1]),
                float(c[2]),
                hare_model.moving(t, float(c[0]), float(c[1])),
                float(c[3]) if len(c) > 3 and c[3] is not None else None,
            )
            for c in (ordered if parallel or near is not None else ordered[:8])
        ]

    sweeps = {}

    def sweep(t, near):
        key = (t, tuple(near))
        if key not in sweeps:
            sweeps[key] = look(t, near)
        return sweeps[key]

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
        height, width = img.shape[:2]
        overlay = timestamp_region(width, height, rotation)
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
                    if (
                        cx < tw
                        and cy < th
                        and not is_timestamp(ox + cx, oy + cy, overlay)
                    ):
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

    geometry_followers = {
        SIDELINE_RECHECK_VARIANT: SidelineRecheckFollower,
        ACQUISITION_ANCHOR_VARIANT: AcquisitionAnchorFollower,
        ACQUISITION_SIDELINE_VARIANT: AcquisitionSidelineFollower,
        EXTENDED_ACQUISITION_VARIANT: ExtendedAcquisitionFollower,
        COMBINED_RECOVERY_VARIANT: CombinedRecoveryFollower,
        ANCHORED_GAP_VARIANT: AnchoredGapFollower,
        LOCAL_FIRST_LOSS_VARIANT: LocalFirstLossFollower,
        MOTION_AIM_LOSS_VARIANT: MotionAimLossFollower,
        GLOBAL_REACQUIRE_VARIANT: MotionAimLossFollower,
        EXPIRED_HEADING_VARIANT: ExpiredHeadingFollower,
        SPARE_RECOVERY_VARIANT: StationarySpareFollower,
    }

    def make_follower(k):
        local_loss = k in (
            LOCAL_FIRST_LOSS_VARIANT,
            MOTION_AIM_LOSS_VARIANT,
            GLOBAL_REACQUIRE_VARIANT,
            EXPIRED_HEADING_VARIANT,
        )
        return geometry_followers.get(k, Follower)(
            hare_model,
            search,
            centre=centre,
            local=local,
            world=world,
            trace=trace and (k == MAIN or local_loss),
            diameter=diameter,
            inside=inside,
            motion=lambda t, x, y, half: hare_model.moving(t, x, y, lag=4, half=half),
            field_geometry=geometry if k in FIELD_GATE_VARIANTS else None,
            frame_time=times.__getitem__,
            **({"support_geometry": geometry} if k in geometry_followers else {}),
            **({"sweep": sweep} if local_loss else {}),
            **(
                {"global_recovery_guard": global_recovery_guard}
                if k in (GLOBAL_REACQUIRE_VARIANT, EXPIRED_HEADING_VARIANT)
                else {}
            ),
            **(
                {"global_recovery_scout": global_recovery_scout}
                if k == GLOBAL_REACQUIRE_VARIANT
                else {}
            ),
            **(
                {"allow_spare_recovery": allow_spare_recovery}
                if k == SPARE_RECOVERY_VARIANT
                else {}
            ),
            **VARIANTS[k],
        )

    followers = {k: make_follower(k) for k in VARIANTS if k in variants}
    epochs = {k: [f] for k, f in followers.items()}
    back_limits = {k: f.back for k, f in followers.items()}
    boundaries = iter(sorted({t for t in restart_frames if start <= t <= end}))
    boundary, epoch_start = next(boundaries, None), None
    alone, decoded = {}, set()
    if frame_source is None:
        frame_source = iter_frames_from_segments(stage, segs, list(wanted), rotation)
    for t, img in frame_source:
        decoded.add(t)
        hare_model.add(t, img)
        now = t - ahead
        if now >= start and now in hare_model.frames:
            if boundary is not None and now >= boundary:
                while boundary is not None and now >= boundary:
                    epoch_start, boundary = boundary, next(boundaries, None)
                for k in followers:
                    fresh = make_follower(k)
                    if now == start:
                        epochs[k].clear()
                    epochs[k].append(fresh)
                    followers[k] = fresh
            for k, f in followers.items():
                if epoch_start is not None:
                    f.back = min(back_limits[k], now - epoch_start)
                f.step(now)
            if on_step is not None:
                on_step(now, followers)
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
    for k, f in followers.items():
        f.back = back_limits[k]
    return (
        {k: _collect_replay_epochs(history) for k, history in epochs.items()},
        alone,
        seen,
        sorted(set(wanted) - decoded),
    )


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
        "--variants",
        help="comma-separated versions to run (default excludes opt-in versions)",
    )
    ap.add_argument(
        "--no-framer",
        action="store_true",
        help="skip the framer's tracker over each version's rows",
    )
    a = ap.parse_args(argv)
    if a.trace:
        Path(a.trace).write_text("")
    if (bool(a.intervals) + bool(a.dev_intervals)) != (a.role == "test"):
        raise SystemExit(
            "refused: a test run replays --intervals or --dev-intervals (one); --role train "
            "takes its stretches from the labels"
        )
    names = (
        a.variants.split(",")
        if a.variants
        else [name for name in VARIANTS if name not in OPT_IN_VARIANTS]
    )
    unknown = [n for n in names if n not in VARIANTS]
    if unknown or MAIN not in names:
        raise SystemExit(f"refused: versions {unknown} unknown, or {MAIN} left out")
    parallel = any(VARIANTS[name].get("parallel") for name in names)
    hold = any(VARIANTS[name].get("velocity_hold") for name in names)
    if parallel and not (a.dev_intervals and a.no_framer):
        raise SystemExit(
            "refused: parallel variants require --dev-intervals and --no-framer"
        )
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
            if parallel and role != "dev":
                raise SystemExit(
                    "refused: parallel variants require practice games only"
                )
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
            halves = None if a.all_frames else active_ranges(gj)
            if halves is not None:
                verdicts = keep_active(verdicts, offs, halves)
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
                for start, end in stretches(labels, a.gap, a.min_len, halves=halves)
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

        def detector(
            img,
            built=built,
            polygon=polygon,
            rotation=int(gj.get("video_rotation") or 0),
        ):
            if not built:
                h, w = img.shape[:2]
                cfg = DetectorConfig(
                    polygon=polygon, src_w=w, src_h=h, video_rotation=rotation
                )
                built["d"] = DetrBoxDetector(b_session, cfg)
            return built["d"]

        hare_model = HareModel(
            Path(a.run),
            hare_session,
            keep=a.keep,
            all_eligible_peaks=parallel or hold,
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
        clocks = {}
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
                geometry=geo0,
                clocks=clocks,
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
                for key, value in getattr(f, "challenger_cost", {}).items():
                    previous = cost[name].get(key, 0)
                    cost[name][key] = (
                        max(previous, value)
                        if key == "max_active_paths"
                        else previous + value
                    )
                for key, value in getattr(f, "recovery_cost", {}).items():
                    cost[name][key] = cost[name].get(key, 0) + value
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
