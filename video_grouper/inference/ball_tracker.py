"""Game-ball selection/tracking: pick the ball from per-frame candidates by physics + CONTEXT.

The detector finds the ball (candidate ceiling ~0.72 in meters on held-out Spencerport)
but ranks it #1 only ~16% of the time — it is genuinely dim, so per-frame brightness-argmax
picks a brighter distractor (EXP-27). This re-ranks the *same* candidates by physics/context
instead of brightness, nearly doubling top-1 (0.163 -> 0.307 @ R=5m, EXP-28) with no extra
model — pure CPU post-processing on the candidate dumps.

Three context terms, all from the ball's hard constraints:

- **Static-persistence penalty (the dominant lever).** A bright *static* distractor (a
  painted line, a tent, a bench, a coach's ball) sits in the same field cell every frame;
  the game ball passes through a cell only briefly. So a candidate is penalised by how
  often *some* candidate occupies its ~2 m world cell across the clip. **This is the key
  fix smoothness alone gets backwards** — a zero-motion track is maximally "smooth", so a
  pure smoothness/acceleration prior (e.g. plain track-before-detect) *rewards* static
  distractors and locks onto them; the persistence penalty is what repels them.
- **Motion-blob support.** The ball is a *moving* object, so it tends to coincide with a
  background-subtraction motion blob; static clutter does not. A small bonus for candidates
  near a motion blob.
- **Meters-smooth, physics-bounded trajectory.** A Viterbi/DP over the frame lattice favours
  a path that is smooth *in meters on the field plane* (perspective-fair) and forbids
  teleports (> max ball speed). A ``miss`` state lets the track coast an occlusion.

Operates in **world coordinates** (via the homography) so distances are perspective-fair —
a few px of error at a far corner is ~10 m and must be penalised like 10 m, not like a few
px. Returns predictions in source pixels for the renderer / scoring. Pure numpy.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal, overload

import numpy as np

from video_grouper.inference.world_geometry import FieldGeometry


@dataclass(frozen=True)
class Candidate:
    """One per-frame ball candidate (e.g. a heatmap peak or motion blob).

    Attributes:
        x: Source-pixel x.
        y: Source-pixel y.
        score: Detector confidence in ``(0, 1]`` (or any positive saliency).
        size_px: Observed blob diameter in px, or ``None`` if unknown. When
            present it is checked against the geometric size prior.
    """

    x: float
    y: float
    score: float
    size_px: float | None = None


@dataclass(frozen=True)
class RerankConfig:
    """Re-ranker weights.

    SHIPPED CONFIG (what steps/ball_select.py runs and plan_camera_path replays):
    a LEARNED emission (per-candidate ``-log p`` from the selector, passed in as
    ``priors``) + static persistence + PHYSICAL transitions + aerial bridge +
    out-of-bounds pin —
        alpha=0.0, static_w=2.0, motion_w=0.0, phys_sigma_px=5.0, bridge_w=2.0,
        oob_w=2.0  (plus the class defaults reacq_dist_w=0.07, reacq_cap_max_m=60).
    The bare ``RerankConfig()`` DEFAULTS below are NOT that config: the step
    overrides alpha/motion_w/bridge_w/oob_w. In particular ``alpha`` defaults to
    1.0 (a plain detector-score reranker) while the shipped stack sets ``alpha=0.0``
    and lets the learned selector prior drive selection. Tune the product via the
    ball_select step config / plan_camera_path flags, not these defaults.

    TRANSITIONS: the sole candidate->candidate model is physical — a step is legal
    only when its world distance fits real ball speed (``ball_vmax_mpf``) plus
    depth-dependent measurement noise (``phys_sigma_px`` mapped through the local
    homography Jacobian at both endpoints). Far positions may jitter tens of meters
    (the homography is ill-conditioned near the far touchline) without unlocking
    free teleports near the camera. ``phys_sigma_px=0`` drops the noise term, leaving
    a pure ball-speed gate."""

    alpha: float = 1.0  # detector-score weight (raised 0.3->1.0 for the reference_labeled detector, EXP-BALL-20)
    static_w: float = 2.0  # static-persistence penalty weight (the dominant lever)
    size_cont_w: float = (
        0.0  # size-CONTINUITY penalty (Mark 2026-07-13). A ball's apparent
    )
    # size can only change as fast as PERSPECTIVE allows; penalise candidate->candidate
    # transitions where the (smoothed) object size jumps beyond the position-implied change.
    # Catches a small-ball -> big-person handoff (the AR-flag teleport) while ALLOWING an aerial
    # ball's smooth growth (aerial-safe by construction). 0 = OFF; needs Candidate.size_px set.
    motion_w: float = 0.5  # motion-blob support bonus weight
    miss_cost: float = 0.9  # cost of the occlusion/miss state
    # W3 STAGE-1 (task #22): state-dependent miss-ENTRY cost. The near autopsy
    # (EXP-OP-12/18): the tracker enters miss OVER a rank-1 candidate it should
    # trust — at ball-at-feet scrambles (near + slow) and when rank-1 is clearly
    # separated from the field. Multiplies ONLY the tracked->miss ENTRY
    # transition: mult = (1 + near_k * near_slow(t)) * (1 + margin_k * margin(t)).
    # Both weights 0 = OFF, bit-identical to the shipped chain.
    miss_entry_near_k: float = 0.0  # arm N weight (near AND slow top candidate)
    miss_entry_margin_k: float = 0.0  # arm M weight (rank-1 emission margin)
    miss_entry_near_diam_px: float = (
        15.0  # near-band edge in EXPECTED diameter px (the scoreboard band convention)
    )
    miss_entry_slow_mpf: float = (
        0.15  # "slow" ceiling, world m per SOURCE frame (~3 m/s at 20 fps)
    )
    cell_m: float = 2.0  # world-cell size for the persistence map
    motion_radius_m: float = 3.0  # how near a motion blob counts as support
    # AERIAL BRIDGE (EXP-BALL-30/31, v0-v1 of the ball-state machine): the miss state
    # remembers where the track left the ground AND its exit velocity (from the last
    # detections before it left frame — the early-flight ones on a launch). Re-entry
    # near the BALLISTIC PREDICTION ``exit + v * airtime`` (uncertainty growing with
    # airtime) gets a strong bonus; re-entry merely at a flight-consistent RATE
    # (<= air_vmax_mpf) a small one; faster-than-flight re-entries — true teleports —
    # are penalised quadratically. bridge_w=0 = legacy flat re-entry (0.6, distance-blind).
    bridge_w: float = 0.0  # aerial-bridge shaping weight (0 = off)
    air_vmax_mpf: float = 2.0  # max plausible flight speed, world m per SOURCE frame
    # PHYSICAL TRANSITIONS (EXP-BALL-31b): the sole candidate->candidate model. A
    # loose global speed budget at stride 8 makes candidate hops nearly free (budget
    # 96-200 m), so the path NEVER misses and the aerial machinery never engages
    # (Chili full game: 0 miss entries, 1328 teleports). Instead this prices
    # transitions by real ball physics plus DEPTH-DEPENDENT measurement noise:
    # allowance = ball_vmax_mpf * gap + phys_sigma_px * (local m-per-px Jacobian at
    # both endpoints). Far positions may jitter tens of meters (the homography is
    # ill-conditioned there) without unlocking free teleports near the camera.
    # phys_sigma_px = 0 drops the noise term (a pure ball-speed gate).
    phys_sigma_px: float = (
        5.0  # px jitter mapped through the local Jacobian (0 = pure ball-speed gate)
    )
    ball_vmax_mpf: float = 2.5  # real ball speed ceiling, world m per SOURCE frame
    oob_w: float = 0.0  # out-of-bounds pin weight (0 = off; see _OOB_* constants)
    # OFF-FIELD STATE GATE (Mark 2026-07-10, EXP-BALL-38): a blanket detection margin
    # catches the crowd/sideline distractors outside the field outline and they win
    # selection during in-field play (.915 -> .600 ball-in-view). Edge-directional gate:
    # entering an off-field candidate is FREE as a continuation — the ball crossing out
    # from an in-field predecessor, or continuing an already-off-field track (physics-
    # gated) — or as an OOB re-entry near the pinned exit (any of the 4 edges); but a
    # FRESH grab from the miss state with no active exit (a crowd distractor behind a
    # line) costs offfield_penalty in the transition. Pairs with the detection margin
    # (candidates must EXIST off-field) + oob_w > 0 (pins the exit).
    offfield_gate: bool = False
    offfield_penalty: float = (
        6.0  # transition cost to freshly grab an off-field candidate
    )
    offfield_margin_px: float = (
        30.0  # signed px OUTSIDE the polygon to count as off-field
    )
    # RE-ACQUISITION DISTANCE BIAS (Mark 2026-07-10): the goal is the VIEWPORT in
    # roughly the right area, not perfect per-frame detection — a ball lost in-field
    # (not OOB, not aerial) reappears NEAR where it was lost, so re-acquiring FAR is
    # almost always a distant distractor (the far-side crowd). Penalise far
    # re-acquisition so the track HOLDS near the loss point (viewport stays in the
    # right area) and the game ball comes back to it. Does not touch the OOB / aerial
    # re-entry (those are genuine travel with their own bonuses). Cross-validated on
    # both held-out games: Spencerport ball-in-view .799->.830, far-swings-we-lose
    # (SET A vs AutoCam) 52->36; Irondequoit neutral (no regression). ON by default.
    reacq_dist_w: float = 0.07  # cost per meter re-acquiring beyond reacq_free_m
    reacq_free_m: float = (
        6.0  # free re-acquisition radius around the in-field loss point
    )
    # HARD teleport cap on IN-FIELD (non-OOB, non-aerial) re-acquisition (Mark
    # 2026-07-11): a ground ball physically cannot cross the field during a brief
    # miss, so re-acquiring beyond a physics bound is a distractor TELEPORT (the
    # near-retrained selector scores a far near-touchline grab so high it blew past
    # the soft reacq penalty — Spencerport 0:28: x5716 -> x1961 near-touchline). The
    # physical candidate->candidate gate does NOT cover miss->re-acquisition, so this
    # hard-forbids it. Cap = ball_vmax * miss-duration + base, ceilinged at cap_max.
    # OOB / aerial travel is exempt (their own re-entry cones handle legit far travel).
    # cap_max tuned on the AutoCam-containment metric (Spencerport v6, stride-4): 30 was
    # too tight (over-blocks legit far re-acquisitions after long misses — AutoCam-agree
    # .334->.252); 60 kills the 0:28 teleport swing (13474px->1085px, off-field 58->0)
    # while nudging agreement up (.334->.340). Duration-scaled below the ceiling.
    reacq_cap_base_m: float = 8.0  # slack over the ball-speed bound (m)
    reacq_cap_max_m: float = (
        60.0  # absolute ceiling on in-field re-acquisition (0 = off)
    )
    # AERIAL LOOK-AHEAD BRIDGE (Mark 2026-07-10): a punt/clearance leaves the ground
    # for seconds; the ball shrinks/leaves frame so the detector can't see it in
    # flight and the track goes to MISS, and the forward ballistic bridge is MISLED
    # because a clearance reverses the pre-launch DRIBBLE velocity (Spencerport 0:48
    # punt: exit velocity pointed left, so the bridge grabbed a coach's cap on the
    # left). This is an OFFLINE post-pass on the selected path: a LAUNCH (fast in-field
    # exit — >= aerial_min_exit_mpf world m/frame — followed by >= aerial_min_misses
    # consecutive missed detections) is bridged by looking AHEAD to the next STABLE
    # in-field re-acquisition (aerial_stable_k continuous, physically-continuous,
    # in-field detections — one-off distractors don't qualify) and interpolating the
    # viewport straight from the launch point to that landing, overwriting any
    # in-flight distractor grab. No stable landing within aerial_max_air_frames ->
    # HOLD at the launch point (a still camera beats a wrong-direction swing).
    # DEFAULT OFF (EXP-BALL-40, negative result): interpolation needs a trustworthy
    # LANDING, but for a long punt the detector offers none — the only "stable"
    # post-gap track is a distractor (the Spencerport 0:48 punt lands on a coach's cap),
    # and the pre-launch velocity points the wrong way. Ungated the pass fires on every
    # fragmented miss (500+ on Spencerport) and manufactures far swings (SET-A 76->116);
    # gated to real launches it does not even fire on the target 0:48 punt (a short,
    # slow-exit gap indistinguishable from an occlusion) yet still nets SET-A 76->84,
    # with the metric fragile to the look-ahead cap. The real fix is to DETECT the ball
    # in flight (or its ground SHADOW, which stays on the field plane so the world-model
    # works on it) so the track is not lost the instant the ball leaves the ground.
    aerial_bridge_lookahead: bool = False
    aerial_min_exit_mpf: float = 1.0  # min launch exit speed (world m/SOURCE frame)
    aerial_min_misses: int = 4  # min consecutive missed detections = a flight gap
    aerial_max_air_frames: int = 200  # cap on look-ahead airtime (source frames)
    aerial_stable_k: int = 3  # consecutive continuous in-field frames = a real landing


# aerial-bridge launch model (EXP-BALL-31): horizontal momentum is roughly conserved
# in flight, so the landing zone is exit + v_exit * airtime. The exit velocity comes
# from the last two on-path detections; slower motion than _LAUNCH_MIN_MPF is rolling
# noise, not a launch, so no direction is inferred. The landing cone widens with
# airtime (unknown launch angle + apparent-velocity bias while the ball rises).
_LAUNCH_MIN_MPF = 0.8  # min exit speed (m per source frame) to trust a direction
_CONE_BASE_M = 6.0  # landing-zone radius at airtime 0
_CONE_SPREAD_MPF = 0.4  # landing-zone growth per source frame in the air
_CONE_BONUS = 0.75  # re-entry bonus (x bridge_w) inside the predicted landing zone
_BAND_BONUS = 0.5  # re-entry bonus (x bridge_w) for rate-consistent, direction-blind

# OUT-OF-BOUNDS state (EXP-BALL-35, Mark's physics): a ball crossing the mask boundary
# does not disappear — the rules bring it back NEAR WHERE IT LEFT (throw-in at the
# crossing point; measured on held-out GT: re-entry within 7-15 m of the extrapolated
# crossing, after 7-20 s). When the track leaves toward/over the boundary, the miss
# state pins its expectation at the BOUNDARY CROSSING POINT with a slow-growing cone —
# instead of the ballistic continuation (which predicts downfield) or a free wander.
_OOB_NEAR_BOUNDARY_M = 8.0  # exit position within this of the line counts as OOB
_OOB_BASE_M = 8.0  # re-entry cone radius at exit time (median measured 7.4 m)
_OOB_SPREAD_MPF = 0.03  # cone growth per source frame out of play
_OOB_CAP_M = 20.0  # cone ceiling (p90 measured 15 m)

# MISS-STATE TRANSITION COSTS (Viterbi): base cost to enter/leave/extend the miss
# state. Coasting a brief occlusion is cheap but not free; waiting out a pinned
# out-of-bounds excursion is the correct behavior, not a guilty miss, so cheaper still.
_MISS_TRANS_COST = 0.6  # to/from the miss state (allow coasting an occlusion)


def miss_entry_multiplier(
    cfg: RerankConfig,
    *,
    diam_px: float,
    step_mpf: float | None,
    e_top: float,
    e_second: float | None,
    floor: float,
) -> float:
    """W3 stage-1 (task #22): the miss-ENTRY cost multiplier for one frame's TOP
    candidate. Pure math, pre-registered in EXP-OP-20.

    Arm N (``miss_entry_near_k``): fires when the candidate is NEAR
    (``diam_px`` — its EXPECTED diameter from geometry — reaches the near band
    edge) AND SLOW (world step per source frame under the ceiling; an unknown
    step — first frame / previous frame empty — counts as slow: a scramble,
    not a flight). Arm M (``miss_entry_margin_k``): scales with
    ``adv * sep`` in [0, 1] — ``adv`` = the candidate's cost advantage over
    the miss ``floor`` (as a fraction of the floor; 0 when it does not beat
    the floor), ``sep`` = rank-1's separation from rank-2 (fraction of their
    combined magnitude; 1.0 for a lone candidate). A non-finite or
    non-positive floor (anchored frames) disables arm M. Both arms at 0 (the
    default) return exactly 1.0 — bit-identical to the shipped chain."""
    mult = 1.0
    if cfg.miss_entry_near_k > 0:
        slow = step_mpf is None or step_mpf <= cfg.miss_entry_slow_mpf
        if diam_px >= cfg.miss_entry_near_diam_px and slow:
            mult *= 1.0 + cfg.miss_entry_near_k
    if cfg.miss_entry_margin_k > 0 and math.isfinite(floor) and floor > 0:
        adv = min(max((floor - e_top) / floor, 0.0), 1.0)
        if e_second is None:
            sep = 1.0
        else:
            sep = min(
                max((e_second - e_top) / (abs(e_top) + abs(e_second) + 1e-9), 0.0),
                1.0,
            )
        mult *= 1.0 + cfg.miss_entry_margin_k * adv * sep
    return mult


_OOB_COAST_TRANS_COST = 0.1  # holding at a pinned OOB crossing is nearly free


def _world_polygon(geom: FieldGeometry) -> np.ndarray | None:
    poly = getattr(geom, "polygon", None)
    if poly is None:
        return None
    return geom.image_to_world(np.asarray(poly, float).reshape(-1, 2))


def _nearest_on_polygon(pw: np.ndarray, wpoly: np.ndarray) -> tuple[np.ndarray, int]:
    """Nearest point to ``pw`` on the (world-space) polygon boundary + its edge index."""
    best, bd, be = wpoly[0], np.inf, 0
    n = len(wpoly)
    for i in range(n):
        a, bseg = wpoly[i], wpoly[(i + 1) % n]
        ab = bseg - a
        denom = float(ab @ ab)
        t = 0.0 if denom == 0 else float(np.clip((pw - a) @ ab / denom, 0.0, 1.0))
        q = a + t * ab
        d = float(np.linalg.norm(pw - q))
        if d < bd:
            best, bd, be = q, d, i
    return best, be


def _restart_spots(cross_w: np.ndarray, edge_idx: int, wpoly: np.ndarray) -> np.ndarray:
    """Rule-based re-entry spots for a boundary crossing (EXP-BALL-35b).

    Touchline exit -> throw-in AT the crossing (the crossing alone). END-LINE exit
    (edges 4->5 and 9->0 of the 10-point field outline, the same convention as
    ``_far_margin_polygon``) -> the rules move the restart: GOAL KICK from the goal
    area (end-line midpoint pushed ~6 m infield) or CORNER at either end of that
    line — plus the crossing itself (quick keeper restarts). Returns ``(m, 2)``
    world points."""
    spots = [cross_w]
    n = len(wpoly)
    if n >= 10 and edge_idx in (4, n - 1):
        a, bseg = wpoly[edge_idx], wpoly[(edge_idx + 1) % n]
        mid = (a + bseg) / 2.0
        inward = wpoly.mean(axis=0) - mid
        nrm = float(np.linalg.norm(inward))
        if nrm > 0:
            spots.append(mid + inward / nrm * 6.0)  # goal-kick spot
        spots.append(a)  # corner arcs
        spots.append(bseg)
    return np.asarray(spots, float)


def static_persistence(
    frames_world: list[np.ndarray], cell_m: float
) -> list[np.ndarray]:
    """Per-candidate persistence in ``[0, 1]``: fraction of frames with a candidate in the
    same ~``cell_m`` world cell. ~1.0 for a fixed distractor, small for the moving ball."""
    n = len(frames_world)
    occ: dict[tuple[int, int], int] = {}
    for w in frames_world:
        for c in {(round(p[0] / cell_m), round(p[1] / cell_m)) for p in w}:
            occ[c] = occ.get(c, 0) + 1
    out = []
    for w in frames_world:
        out.append(
            np.array([occ[(round(p[0] / cell_m), round(p[1] / cell_m))] / n for p in w])
        )
    return out


def static_candidate_filter(
    ef: list[int],
    cands: dict[int, list[tuple]],
    *,
    cell_px: float = 50.0,
    presence_frac: float = 0.20,
    radius_px: float = 60.0,
) -> tuple[dict[int, list[tuple]], list[tuple[float, float]]]:
    """Session-scoped static-object suppression (#19 persistence component v0).

    A real ball is never parked at one spot for a large fraction of a game;
    adjacent-field balls and furniture are (EXP-OP-08/09: fixed-position
    candidates at x~6059/6302 scoring 0.8-0.9 snared both our tracker AND
    AutoCam for 13+ s while the true ball was a scored candidate nearby).
    Grid cells (``cell_px``) containing a candidate in >= ``presence_frac`` of
    the sampled frames are static objects; candidates within ``radius_px`` of
    a static cell center are dropped from every frame. Offline equivalent of
    an online rolling-window filter — no cross-game state.

    Returns ``(filtered_cands, static_centers)``.
    """
    from collections import Counter

    counts: Counter[tuple[int, int]] = Counter()
    for g in ef:
        counts.update(
            {(int(row[0] // cell_px), int(row[1] // cell_px)) for row in cands[g]}
        )
    thr = presence_frac * len(ef)
    centers = [
        ((cx + 0.5) * cell_px, (cy + 0.5) * cell_px)
        for (cx, cy), k in counts.items()
        if k >= thr
    ]
    if not centers:
        return dict(cands), []
    r2 = radius_px * radius_px
    filtered = {
        g: [
            row
            for row in cands[g]
            if not any((row[0] - a) ** 2 + (row[1] - b) ** 2 <= r2 for a, b in centers)
        ]
        for g in ef
    }
    return filtered, centers


def candidate_dispersion(frames: list[list[Candidate]]) -> list[float | None]:
    """Per-frame candidate-cloud dispersion: RMS distance (source px) of the
    frame's candidates from their centroid — the trajectory/2 ``disp`` channel.
    LOW dispersion (the cloud agrees) is the W2 design's scramble/pile-up HOLD
    signature; a single-candidate frame is a zero-spread cloud (0.0). ``None``
    for frames with no candidates at all (no signal, no vote)."""
    out: list[float | None] = []
    for cands in frames:
        if not cands:
            out.append(None)
            continue
        xy = np.array([[c.x, c.y] for c in cands], float)
        d = xy - xy.mean(axis=0)
        out.append(float(np.sqrt(np.mean((d * d).sum(axis=1)))))
    return out


def _motion_support(
    frames_world: list[np.ndarray],
    motion_world: list[np.ndarray],
    radius_m: float,
) -> list[np.ndarray]:
    out = []
    for w, m in zip(frames_world, motion_world, strict=True):
        if len(w) == 0 or len(m) == 0:
            out.append(np.zeros(len(w)))
            continue
        out.append(
            np.array(
                [1.0 if np.min(np.hypot(*(m - wi).T)) <= radius_m else 0.0 for wi in w]
            )
        )
    return out


def action_density_prior(
    frames: list[list[Candidate]],
    player_boxes: list[list[tuple[float, float]]],
    geom: FieldGeometry,
    sigma_m: float = 10.0,
    weight: float = 0.5,
) -> list[np.ndarray]:
    """Player-density (action-region) prior for :func:`rerank` ``priors``.

    The game ball sits where players cluster; a *far lone-player* distractor track is in low
    player density. So this favours candidates in dense action and discounts the far players
    that the re-ranker would otherwise follow as a smooth track — while KEEPING ball-on-player
    picks (the ball is in the dense action ~35% of the time, so blanket player-masking is
    wrong). EXP-31: +5 pts viewport recall (R15 0.491 -> 0.543) at ``weight=0.5``; over-
    weighting hurts (the ball isn't *always* in the densest cluster — clearances).

    Args:
        frames: same per-frame candidates passed to :func:`rerank`.
        player_boxes: per-frame list of player ``(cx, cy)`` centres in SOURCE pixels (e.g.
            YOLO box centres). Empty when no detections that frame.
        geom: the field geometry (density is measured in meters).
        sigma_m: action-region scale (Gaussian kernel std, meters).
        weight: prior strength (the additive emission bonus = ``-weight * density_norm``).

    Returns:
        A ``priors`` list aligned with ``frames`` (negative cost = favoured).
    """
    out: list[np.ndarray] = []
    for cands, boxes in zip(frames, player_boxes, strict=True):
        if not cands:
            out.append(np.zeros(0))
            continue
        cw = geom.image_to_world(np.array([[c.x, c.y] for c in cands], float))
        if not boxes:
            out.append(np.zeros(len(cands)))
            continue
        pw = geom.image_to_world(np.array(boxes, float))
        d = np.array(
            [
                np.exp(-((cw[i] - pw) ** 2).sum(1) / (2 * sigma_m**2)).sum()
                for i in range(len(cw))
            ]
        )
        out.append(-weight * d / (d.max() + 1e-9))
    return out


def coast_occlusions(
    preds: dict[int, tuple[float, float]],
) -> dict[int, tuple[float, float]]:
    """Fill the re-ranker's miss-gaps by constant-velocity coast (occlusion persistence).

    When the ball goes behind a player it is INVISIBLE — the detector cannot and should not
    "see" it (training detection through occlusion just teaches hallucination). It is the
    *tracker's* job to carry the ball through the gap by physics. This interpolates the ball's
    path across each bracketed miss-run (the ball moved roughly straight from where it entered
    the occlusion to where it re-emerged), so the viewport stays on its predicted path instead
    of dropping it. Offline (uses both endpoints); a real-time variant would extrapolate the
    last velocity. EXP-32: +2 pts viewport recall. Leading/trailing misses are left empty
    (no bracket to coast between).
    """
    if not preds:
        return preds
    keys = sorted(preds)
    out = dict(preds)
    for a, b in zip(keys, keys[1:], strict=False):
        if b - a <= 1:
            continue
        (xa, ya), (xb, yb) = preds[a], preds[b]
        for t in range(a + 1, b):
            w = (t - a) / (b - a)
            out[t] = (xa + w * (xb - xa), ya + w * (yb - ya))
    return out


@overload
def kalman_smooth(
    preds: dict[int, tuple[float, float]],
    geom: FieldGeometry,
    *,
    q_accel: float = ...,
    r_meas_m: float = ...,
    return_states: Literal[False] = ...,
) -> dict[int, tuple[float, float]]: ...


@overload
def kalman_smooth(
    preds: dict[int, tuple[float, float]],
    geom: FieldGeometry,
    *,
    q_accel: float = ...,
    r_meas_m: float = ...,
    return_states: Literal[True],
) -> tuple[dict[int, tuple[float, float]], dict[int, str]]: ...


def kalman_smooth(
    preds: dict[int, tuple[float, float]],
    geom: FieldGeometry,
    *,
    q_accel: float = 1.5,
    r_meas_m: float = 2.5,
    return_states: bool = False,
) -> (
    dict[int, tuple[float, float]]
    | tuple[dict[int, tuple[float, float]], dict[int, str]]
):
    """Constant-velocity Kalman RTS smoother over the selected ball track (world meters).

    The principled replacement for the linear :func:`coast_occlusions`. The re-ranker's
    per-frame selections hop between candidates near the ball (measurement noise); a kicked
    ball also accelerates (process noise). A constant-velocity Kalman forward filter +
    backward RTS pass, run in **world meters** (perspective-fair physics), both **de-jitters**
    the track (steadier viewport) and **coasts occlusions** by the motion model — predict-only
    on the missing frames, uncertainty growing through the gap, then optimally interpolated by
    the smoother. Returns a smoothed position at EVERY frame index in the track span (occluded
    frames included), in source pixels.

    Args:
        preds: ``{frame_idx: (x, y)}`` selected positions (source px) from :func:`rerank`.
        geom: field geometry with a valid homography (the filter runs in meters).
        q_accel: process-noise acceleration std (m per step^2) — how hard the ball can change
            velocity. Larger = trust the measurements more (less smoothing).
        r_meas_m: measurement-noise std (m) — how far a selected candidate sits from the true
            ball. Larger = smooth harder.
        return_states: also return the per-frame fill tags (trajectory/2 seam):
            ``{frame_idx: 'T' | 'C'}`` — ``'T'`` for frames measured in ``preds``,
            ``'C'`` for the smoother's in-span coast fills. Output positions are
            identical either way.
    """
    if len(preds) < 2 or not getattr(geom, "valid", False):
        out = dict(preds)
        if return_states:
            return out, dict.fromkeys(out, "T")
        return out
    keys = sorted(preds)
    t0, t1 = keys[0], keys[-1]
    zs = {t: geom.image_to_world(np.array([[x, y]]))[0] for t, (x, y) in preds.items()}
    f = np.array([[1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0], [0, 0, 0, 1]], float)
    h = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], float)
    q = q_accel**2
    qm = q * np.array(
        [[0.25, 0, 0.5, 0], [0, 0.25, 0, 0.5], [0.5, 0, 1, 0], [0, 0.5, 0, 1]], float
    )
    rm = (r_meas_m**2) * np.eye(2)
    n = t1 - t0 + 1
    z0 = zs[t0]
    x = np.array([z0[0], z0[1], 0.0, 0.0])
    p = np.diag([r_meas_m**2, r_meas_m**2, 25.0, 25.0])
    xf = np.zeros((n, 4))
    pf = np.zeros((n, 4, 4))
    xp = np.zeros((n, 4))
    pp = np.zeros((n, 4, 4))
    xf[0] = xp[0] = x
    pf[0] = pp[0] = p
    for i in range(1, n):
        x = f @ x
        p = f @ p @ f.T + qm
        xp[i], pp[i] = x, p
        if (t0 + i) in zs:
            z = zs[t0 + i]
            k = p @ h.T @ np.linalg.inv(h @ p @ h.T + rm)
            x = x + k @ (z - h @ x)
            p = (np.eye(4) - k @ h) @ p
        xf[i], pf[i] = x, p
    xs = xf.copy()
    for i in range(n - 2, -1, -1):
        c = pf[i] @ f.T @ np.linalg.inv(pp[i + 1])
        xs[i] = xf[i] + c @ (xs[i + 1] - xp[i + 1])
    img = geom.world_to_image(xs[:, :2])
    smoothed = {t0 + i: (float(img[i, 0]), float(img[i, 1])) for i in range(n)}
    if return_states:
        return smoothed, {t: ("T" if t in preds else "C") for t in smoothed}
    return smoothed


@overload
def rerank(
    frames: list[list[Candidate]],
    geom: FieldGeometry,
    *,
    motion: list[list[Candidate]] | None = ...,
    frame_gaps: list[int] | None = ...,
    priors: list[np.ndarray] | None = ...,
    miss_costs: list[float] | None = ...,
    anchors: dict[int, tuple[float, float]] | None = ...,
    anchor_radius_m: float = ...,
    config: RerankConfig | None = ...,
    return_states: Literal[False] = ...,
) -> dict[int, tuple[float, float]]: ...


@overload
def rerank(
    frames: list[list[Candidate]],
    geom: FieldGeometry,
    *,
    motion: list[list[Candidate]] | None = ...,
    frame_gaps: list[int] | None = ...,
    priors: list[np.ndarray] | None = ...,
    miss_costs: list[float] | None = ...,
    anchors: dict[int, tuple[float, float]] | None = ...,
    anchor_radius_m: float = ...,
    config: RerankConfig | None = ...,
    return_states: Literal[True],
) -> tuple[dict[int, tuple[float, float]], dict[int, float]]: ...


def rerank(
    frames: list[list[Candidate]],
    geom: FieldGeometry,
    *,
    motion: list[list[Candidate]] | None = None,
    frame_gaps: list[int] | None = None,
    priors: list[np.ndarray] | None = None,
    miss_costs: list[float] | None = None,
    anchors: dict[int, tuple[float, float]] | None = None,
    anchor_radius_m: float = 8.0,
    config: RerankConfig | None = None,
    return_states: bool = False,
) -> (
    dict[int, tuple[float, float]]
    | tuple[dict[int, tuple[float, float]], dict[int, float]]
):
    """Re-rank per-frame ball candidates by physics/context (see module docstring).

    Args:
        frames: detector candidates per frame (``frames[t]`` = list of :class:`Candidate`,
            source-pixel ``x, y`` + ``score``). Empty frames are allowed (-> a miss).
        geom: a :class:`FieldGeometry` with a **valid** homography (meters are required for
            the perspective-fair smoothness and the static-cell map).
        motion: optional per-frame motion blobs (e.g. MOG2), same shape as ``frames``; gives
            the motion-support bonus.
        frame_gaps: optional per-frame source-frame gap to the previous frame (for stride-N
            dumps the smoothness budget scales by the gap). Defaults to all 1s.
        priors: optional additive per-candidate emission COST (``priors[t]`` aligns with
            ``frames[t]``): negative favours a candidate, positive penalises it. Used to fold
            in extra context the re-ranker doesn't model itself — e.g. an action/player-density
            prior (the ball sits where players cluster; a far lone-player track is in low
            density) or a size prior. ``None`` for no prior.
        miss_costs: optional PER-FRAME miss-state emission cost overriding the flat
            ``config.miss_cost`` (one float per frame). The learned selector supplies
            ``-log P(no visible ball)`` here: missing becomes expensive exactly when a
            confident candidate exists (the near-excursion fix) and cheap when the ball is
            genuinely invisible. ``None`` keeps the flat cost.
        anchors: optional IDENTITY anchors ``{frame_idx: (x, y) source px}`` — moments the
            game ball's position is known with certainty (kickoff/2H center spot from the
            game phases; restart spots later). At an anchored frame the path may only take a
            candidate within ``anchor_radius_m`` of the anchor (miss forbidden), so identity
            propagates bidirectionally from it. An anchor with NO candidate in radius is
            ignored (the detector missed the moment — never break the path over it).
        anchor_radius_m: world-meters gate around each anchor.
        config: :class:`RerankConfig`.
        return_states: also return the per-frame emission-derived confidence of
            the selected candidates (trajectory/2 seam): ``{frame_idx: conf}``
            keyed exactly like the predictions — the miss-frame set is every
            index absent from the predictions. Selection is identical either way.

    Returns:
        ``{frame_idx: (x, y)}`` selected ball position in source pixels (frames the track
        coasts as a miss are omitted). ``frame_idx`` is the index into ``frames``.
        With ``return_states=True``: ``(preds, conf)`` as described above.
    """
    if not getattr(geom, "valid", False):
        raise ValueError("rerank requires a valid (non-neutral) homography")
    cfg = config or RerankConfig()
    n = len(frames)
    if n == 0:
        return {}
    gaps = frame_gaps or [1] * n

    fw, fs, fsrc, fsig = [], [], [], []
    for cands in frames:
        xy = np.array([[c.x, c.y] for c in cands], float).reshape(-1, 2)
        fsrc.append(xy)
        fw.append(geom.image_to_world(xy) if len(xy) else np.zeros((0, 2)))
        sc = np.array([c.score for c in cands], float)
        fs.append(sc / (sc.max() + 1e-9) if len(sc) else sc)
        if cfg.phys_sigma_px > 0 and len(xy):
            # measurement noise in METERS: px jitter through the local homography
            # Jacobian (worst direction). Near candidates ~cm-m; far-line ones can
            # legitimately jitter tens of meters — that noise, not ball speed, is
            # what the loose legacy gate was absorbing.
            d_px = 3.0
            w0 = fw[-1]
            wx = geom.image_to_world(xy + [d_px, 0.0])
            wy = geom.image_to_world(xy + [0.0, d_px])
            jac = (
                np.maximum(
                    np.linalg.norm(wx - w0, axis=1), np.linalg.norm(wy - w0, axis=1)
                )
                / d_px
            )
            fsig.append(cfg.phys_sigma_px * jac)
        else:
            fsig.append(np.zeros(len(xy)))

    if motion is not None:
        mw = [
            geom.image_to_world(np.array([[c.x, c.y] for c in m], float).reshape(-1, 2))
            if m
            else np.zeros((0, 2))
            for m in motion
        ]
        fmot = _motion_support(fw, mw, cfg.motion_radius_m)
    else:
        fmot = [np.zeros(len(w)) for w in fw]

    pers = static_persistence(fw, cfg.cell_m)

    # size-continuity inputs (Mark 2026-07-13): per-candidate object size (source px, from
    # Candidate.size_px) + the perspective-EXPECTED ball diameter at each candidate. Their
    # ratio should stay ~constant frame-to-frame for a real ball (both scale with position);
    # a small-ball -> big-person jump breaks it. Only used when cfg.size_cont_w > 0.
    # size-continuity inputs are populated ONLY when the term is on (empty lists =
    # byte-identical to the pre-feature path; the transition guards on size_cont_w).
    sz: list[np.ndarray] = []
    edia: list[np.ndarray] = []
    if cfg.size_cont_w > 0.0:
        sz = [np.array([(c.size_px or 0.0) for c in cs], float) for cs in frames]
        edia = [
            geom.expected_ball_diameter_px(s) if len(s) else np.zeros(0) for s in fsrc
        ]

    # OFF-FIELD state gate: per-candidate flag = outside the field polygon by more than
    # the margin. Off-field candidates get an emission penalty (default suppressed);
    # the OOB re-entry transition bonus offsets it when the ball genuinely exited.
    offfield: list[np.ndarray] = []
    if cfg.offfield_gate and getattr(geom, "polygon", None) is not None:
        import cv2  # noqa: PLC0415

        pn = np.asarray(geom.polygon, np.float32).reshape(-1, 1, 2)
        for src in fsrc:
            if len(src):
                sdist = np.array(
                    [
                        cv2.pointPolygonTest(pn, (float(x), float(y)), True)
                        for x, y in src
                    ]
                )
                offfield.append(sdist < -cfg.offfield_margin_px)
            else:
                offfield.append(np.zeros(0, bool))
    else:
        offfield = [np.zeros(len(cs), bool) for cs in frames]

    def emis(t: int, i: int) -> float:
        if t in allowed and i not in allowed[t]:
            return math.inf  # anchored frame: out-of-radius candidates forbidden
        e = (
            -cfg.alpha * fs[t][i]
            + cfg.static_w * pers[t][i]
            - cfg.motion_w * fmot[t][i]
        )
        if priors is not None and len(priors[t]):
            e += float(priors[t][i])
        return e

    # identity anchors -> per-frame allowed-candidate sets (None = unconstrained)
    allowed: dict[int, set[int]] = {}
    if anchors:
        for t, axy in anchors.items():
            if not (0 <= t < n) or not len(fw[t]):
                continue
            aw = geom.image_to_world(np.asarray([axy], float))[0]
            ok = {
                int(i)
                for i, w in enumerate(fw[t])
                if float(np.linalg.norm(w - aw)) <= anchor_radius_m
            }
            if ok:  # detector missed the anchor moment -> leave the frame unconstrained
                allowed[t] = ok

    def miss(t: int) -> float:
        if t in allowed:
            return math.inf  # anchored frame: the path must take an in-radius candidate
        return float(miss_costs[t]) if miss_costs is not None else cfg.miss_cost

    # W3 stage-1 (task #22): per-frame miss-ENTRY multiplier from the TOP candidate,
    # computed once and applied only on tracked->miss ENTRY transitions. The
    # multiplier math lives in :func:`miss_entry_multiplier` (pure, unit-tested);
    # exact definitions pre-registered in EXP-OP-20.
    entry_mult = np.ones(n)
    if cfg.miss_entry_near_k > 0 or cfg.miss_entry_margin_k > 0:
        tops: list[int | None] = []
        for t in range(n):
            kt = len(frames[t])
            if kt == 0:
                tops.append(None)
                continue
            et = [emis(t, j) for j in range(kt)]
            jt = int(np.argmin(et))
            tops.append(jt)
            diam = float(geom.expected_ball_diameter_px(fsrc[t][jt : jt + 1])[0])
            top_step: float | None = None
            prev = tops[t - 1] if t > 0 else None
            if prev is not None and len(fw[t - 1]):
                top_step = float(np.linalg.norm(fw[t][jt] - fw[t - 1][prev])) / max(
                    1, gaps[t]
                )
            e2 = float(np.partition(np.asarray(et, float), 1)[1]) if kt >= 2 else None
            entry_mult[t] = miss_entry_multiplier(
                cfg,
                diam_px=diam,
                step_mpf=top_step,
                e_top=float(et[jt]),
                e_second=e2,
                floor=miss(t),
            )

    # Viterbi: state K = miss. cost[t][j], back[t][j]. The miss state additionally
    # carries the world position where its (best-predecessor) path left a candidate
    # plus the source-frames spent missing — a greedy approximation that lets re-entry
    # transitions be distance/time-aware (the aerial bridge) without a state blow-up.
    cost: list[np.ndarray] = []
    back: list[np.ndarray] = []
    k0 = len(frames[0])
    cost.append(np.array([emis(0, i) for i in range(k0)] + [miss(0)]))
    back.append(np.full(k0 + 1, -1, int))
    missw: list[np.ndarray | None] = [None]
    missv: list[np.ndarray | None] = [None]
    missoob: list[np.ndarray | None] = [None]  # pinned boundary-crossing expectation
    missdur: list[float] = [0.0]
    misssz: list[float | None] = [None]  # object size where the ball entered miss
    missedia: list[float | None] = [
        None
    ]  # expected ball diameter there (perspective ref)
    wpoly = _world_polygon(geom) if cfg.oob_w > 0 else None
    img_poly = (
        np.asarray(geom.polygon, np.float32).reshape(-1, 1, 2)
        if (cfg.oob_w > 0 and getattr(geom, "polygon", None) is not None)
        else None
    )

    def _oob_pin(exit_px, exit_w, v_px):
        """Re-entry expectation SPOTS for an exit (``(m, 2)`` world points): the
        boundary crossing (ray-marched when a usable velocity exists, else the
        nearest boundary point for line-hugging exits), expanded by the rule-based
        restart spots when the crossing is on an END line (goal kick / corners).
        None = not an out-of-bounds exit (the aerial cone handles it)."""
        if wpoly is None or img_poly is None:
            return None
        import cv2  # noqa: PLC0415

        inside = (
            cv2.pointPolygonTest(
                img_poly, (float(exit_px[0]), float(exit_px[1])), False
            )
            >= 0
        )
        if not inside:
            cross, edge = _nearest_on_polygon(exit_w, wpoly)
            return _restart_spots(cross, edge, wpoly)
        if v_px is not None:
            step = math.hypot(*v_px)
            if step > 0.3:  # ~sub-noise px motion has no usable direction
                for k in range(1, 61):
                    q = (exit_px[0] + v_px[0] * k, exit_px[1] + v_px[1] * k)
                    if (
                        cv2.pointPolygonTest(
                            img_poly, (float(q[0]), float(q[1])), False
                        )
                        < 0
                    ):
                        qw = geom.image_to_world(np.asarray([q], float))[0]
                        cross, edge = _nearest_on_polygon(qw, wpoly)
                        return _restart_spots(cross, edge, wpoly)
        near_pt, edge = _nearest_on_polygon(exit_w, wpoly)
        if float(np.linalg.norm(exit_w - near_pt)) <= _OOB_NEAR_BOUNDARY_M:
            return _restart_spots(near_pt, edge, wpoly)
        return None

    for t in range(1, n):
        k = len(frames[t])
        kp = len(frames[t - 1])
        ct = np.full(k + 1, np.inf)
        bt = np.full(k + 1, -1, int)
        gap = max(1, gaps[t])
        # local bindings so mypy can narrow the Optional miss-state reads at t-1
        mw_prev, mv_prev = missw[t - 1], missv[t - 1]
        moob_prev, mdur_prev = missoob[t - 1], missdur[t - 1]
        msz_prev, media_prev = misssz[t - 1], missedia[t - 1]
        for j in range(k + 1):
            e = miss(t) if j == k else emis(t, j)
            best, bi = np.inf, -1
            for i in range(kp + 1):
                if not np.isfinite(cost[t - 1][i]):
                    continue
                if j == k or i == kp:
                    # to/from miss: allow coasting an occlusion
                    trans = _MISS_TRANS_COST
                    if j == k and i != kp:
                        # W3 stage-1 (task #22): state-dependent miss-ENTRY cost
                        trans *= entry_mult[t]
                    if j == k and i == kp and cfg.oob_w > 0 and moob_prev is not None:
                        # pinned OUT-OF-BOUNDS: waiting at the boundary is the correct
                        # behavior, not a guilty miss — coasting is nearly free
                        trans = _OOB_COAST_TRANS_COST
                    if j != k and i == kp and cfg.oob_w > 0 and moob_prev is not None:
                        # out-of-bounds: expectation pinned at the crossing +
                        # rule-based restart spots (nearest one counts)
                        dur = mdur_prev + gap
                        dp = float(np.linalg.norm(moob_prev - fw[t][j], axis=1).min())
                        cone = min(_OOB_BASE_M + _OOB_SPREAD_MPF * dur, _OOB_CAP_M)
                        if dp <= cone:
                            trans -= cfg.oob_w * _CONE_BONUS
                    elif (
                        j != k and i == kp and cfg.bridge_w > 0 and mw_prev is not None
                    ):
                        dur = mdur_prev + gap
                        d = math.hypot(*(fw[t][j] - mw_prev))
                        x = (d / max(dur, 1.0)) / cfg.air_vmax_mpf
                        if x > 1.0:  # faster than any flight: a true teleport
                            trans += cfg.bridge_w * (x - 1.0) ** 2
                        elif mv_prev is not None:
                            # ballistic landing prediction: exit + v_exit * airtime
                            land = mw_prev + mv_prev * dur
                            dp = math.hypot(*(fw[t][j] - land))
                            if dp <= _CONE_BASE_M + _CONE_SPREAD_MPF * dur:
                                trans -= cfg.bridge_w * _CONE_BONUS
                            elif x >= 0.15:
                                trans -= cfg.bridge_w * _BAND_BONUS
                        elif x >= 0.15:  # no direction known: rate-band only
                            trans -= cfg.bridge_w * _BAND_BONUS
                    # HARD teleport cap on ANY re-acquisition (Mark 2026-07-11): a ball
                    # can't cross the field during a miss. Forbid re-acquiring beyond the
                    # physics bound UNLESS it's a legit OOB re-entry (near the pinned exit)
                    # or aerial landing (within the ballistic cone). Without this, an OOB
                    # miss (exit ray hit one edge) leaves a FAR grab on the OPPOSITE side
                    # at only the base cost (Spencerport 0:28: an 81 m near-touchline grab).
                    if (
                        j != k
                        and i == kp
                        and mw_prev is not None
                        and cfg.reacq_cap_max_m > 0
                    ):
                        rd = math.hypot(*(fw[t][j] - mw_prev))
                        cap = min(
                            cfg.ball_vmax_mpf * (mdur_prev + gap)
                            + cfg.reacq_cap_base_m,
                            cfg.reacq_cap_max_m,
                        )
                        if rd > cap:
                            legit = False
                            if moob_prev is not None:
                                cone = min(
                                    _OOB_BASE_M + _OOB_SPREAD_MPF * (mdur_prev + gap),
                                    _OOB_CAP_M,
                                )
                                dpin = float(
                                    np.linalg.norm(moob_prev - fw[t][j], axis=1).min()
                                )
                                legit = dpin <= cone
                            if not legit and mv_prev is not None:
                                land = mw_prev + mv_prev * (mdur_prev + gap)
                                legit = math.hypot(*(fw[t][j] - land)) <= (
                                    _CONE_BASE_M + _CONE_SPREAD_MPF * (mdur_prev + gap)
                                )
                            if not legit:
                                continue  # teleport forbidden
                else:
                    # physical: real ball motion + depth-dependent measurement noise
                    # — the sole candidate->candidate model. allow = ball_vmax_mpf *
                    # gap + fsig at both endpoints; fsig == 0 when phys_sigma_px == 0,
                    # leaving a pure no-jitter ball-speed gate.
                    d = math.hypot(*(fw[t][j] - fw[t - 1][i]))
                    allow = cfg.ball_vmax_mpf * gap + fsig[t][j] + fsig[t - 1][i]
                    if d > 3.0 * allow:
                        continue  # not physical: route through the miss/bridge state
                    trans = (d / allow) ** 2
                    if cfg.size_cont_w > 0.0:
                        si, sj = sz[t - 1][i], sz[t][j]
                        ei, ej = edia[t - 1][i], edia[t][j]
                        if si > 0 and sj > 0 and ei > 0 and ej > 0:
                            # size/expected should be ~constant for a ball; penalise the
                            # DEVIATION of the frame-to-frame size ratio from the
                            # perspective-implied (expected-diameter) ratio.
                            act = math.log(sj / si)
                            exp = math.log(ej / ei)
                            trans += cfg.size_cont_w * (act - exp) ** 2
                # OFF-FIELD STATE GATE (edge-directional): entering an off-field
                # candidate is free as a CONTINUATION — the ball crossing out from an
                # in-field predecessor, or continuing an already-off-field track
                # (i < kp, physics-gated) — or as an OOB re-entry near the pinned exit
                # (any of the 4 edges). But a FRESH grab from the miss state with no
                # active exit is a distractor (crowd behind a line) and is blocked.
                if cfg.offfield_gate and j < k and offfield[t][j] and i == kp:
                    oob_reentry = False
                    if cfg.oob_w > 0 and missoob[t - 1] is not None:
                        dur_oob = missdur[t - 1] + gap
                        cone = min(_OOB_BASE_M + _OOB_SPREAD_MPF * dur_oob, _OOB_CAP_M)
                        dp = float(
                            np.linalg.norm(missoob[t - 1] - fw[t][j], axis=1).min()
                        )
                        oob_reentry = dp <= cone
                    if not oob_reentry:
                        trans += cfg.offfield_penalty
                # RE-ACQUISITION distance BIAS for a ball lost in-field (not OOB, not
                # aerial): softly hold near the loss point (the hard teleport cap above
                # already forbade the far grabs).
                if (
                    j != k
                    and i == kp
                    and cfg.reacq_dist_w > 0
                    and mw_prev is not None
                    and moob_prev is None
                    and mv_prev is None
                ):
                    reacq_d = math.hypot(*(fw[t][j] - mw_prev))
                    if reacq_d > cfg.reacq_free_m:
                        trans += cfg.reacq_dist_w * (reacq_d - cfg.reacq_free_m)
                # SIZE-CONTINUITY across the miss (Mark 2026-07-13): reacquiring a candidate
                # whose object size jumps from the PRE-MISS size beyond the perspective-
                # implied change is a distractor grab (small ball -> big person). Aerial-safe:
                # a ball that grew smoothly before the miss keeps a near-1 ratio. Needs
                # Candidate.size_px (else msz_prev is None -> skipped).
                if (
                    cfg.size_cont_w > 0.0
                    and j != k
                    and i == kp
                    and msz_prev is not None
                    and media_prev
                    and sz
                    and sz[t][j] > 0
                    and edia[t][j] > 0
                ):
                    act = math.log(sz[t][j] / msz_prev)
                    exp = math.log(edia[t][j] / media_prev)
                    trans += cfg.size_cont_w * (act - exp) ** 2
                v = cost[t - 1][i] + trans
                if v < best:
                    best, bi = v, i
            ct[j] = e + best
            bt[j] = bi
        cost.append(ct)
        back.append(bt)
        bi_m = int(bt[k])
        if bi_m == kp:  # stayed in miss: keep the frozen exit point, extend duration
            missw.append(missw[t - 1])
            missv.append(missv[t - 1])
            missoob.append(missoob[t - 1])
            missdur.append(missdur[t - 1] + gap)
            misssz.append(misssz[t - 1])
            missedia.append(missedia[t - 1])
        elif 0 <= bi_m < kp:  # entered miss from a candidate: freeze where it left
            missw.append(fw[t - 1][bi_m].copy())
            # exit velocity from the entering path's last step (its backpointer),
            # capped at flight speed; sub-launch motion is rolling noise -> no direction
            v = None
            v_px = None
            if t >= 2:
                pv = int(back[t - 1][bi_m])
                if 0 <= pv < len(fw[t - 2]):
                    step = fw[t - 1][bi_m] - fw[t - 2][pv]
                    v = step / max(gaps[t - 1], 1)
                    v_px = (fsrc[t - 1][bi_m] - fsrc[t - 2][pv]) / max(gaps[t - 1], 1)
                    speed = math.hypot(*v)
                    if speed < _LAUNCH_MIN_MPF:
                        v = None
                    elif speed > cfg.air_vmax_mpf:
                        v = v * (cfg.air_vmax_mpf / speed)
            missv.append(v)
            missoob.append(
                _oob_pin(fsrc[t - 1][bi_m], fw[t - 1][bi_m], v_px)
                if cfg.oob_w > 0
                else None
            )
            missdur.append(float(gap))
            if cfg.size_cont_w > 0.0 and sz and len(sz[t - 1]) and len(edia[t - 1]):
                misssz.append(float(sz[t - 1][bi_m]))
                missedia.append(float(edia[t - 1][bi_m]))
            else:
                misssz.append(None)
                missedia.append(None)
        else:
            missw.append(None)
            missv.append(None)
            missoob.append(None)
            missdur.append(float(gap))
            misssz.append(None)
            missedia.append(None)

    path = [int(np.argmin(cost[-1]))]
    for t in range(n - 1, 0, -1):
        path.append(int(back[t][path[-1]]))
    path.reverse()

    preds: dict[int, tuple[float, float]] = {}
    for t, p in enumerate(path):
        if p < len(frames[t]) and len(fsrc[t]):
            preds[t] = (float(fsrc[t][p][0]), float(fsrc[t][p][1]))
    if not return_states:
        return preds

    # Per-frame emission-derived confidence for the selected ('T') frames:
    # conf = exp(-emission cost), clipped to [0, 1]. With the shipped alpha=0
    # selector emission (prior = -log P(candidate)) this is the selector's
    # calibrated probability up to the static/motion context terms.
    def _conf(t: int, j: int) -> float:
        e = emis(t, j)
        if not math.isfinite(e):
            return 0.0
        return 1.0 if e <= 0.0 else float(math.exp(-e))

    conf = {t: _conf(t, path[t]) for t in preds}
    return preds, conf


def _infield_test(geom: FieldGeometry):
    """Return an ``(x, y) -> bool`` source-pixel in-field test, or ``None`` if the
    geometry carries no polygon (then everything counts as in-field)."""
    poly = getattr(geom, "polygon", None)
    if poly is None:
        return None
    pg = np.asarray(poly, float).reshape(-1, 2)
    n = len(pg)

    def inside(x: float, y: float) -> bool:
        c = False
        j = n - 1
        for i in range(n):
            xi, yi = pg[i]
            xj, yj = pg[j]
            if ((yi > y) != (yj > y)) and (
                x < (xj - xi) * (y - yi) / (yj - yi + 1e-9) + xi
            ):
                c = not c
            j = i
        return c

    return inside


def bridge_aerial_gaps(
    sel: dict[int, tuple[float, float]],
    geom: FieldGeometry,
    *,
    frame_gaps: list[int] | None = None,
    config: RerankConfig | None = None,
) -> dict[int, tuple[float, float]]:
    """OFFLINE look-ahead bridge for AERIAL gaps (Mark 2026-07-10) — see the
    ``aerial_bridge_lookahead`` config block.

    Post-processes :func:`rerank`'s selected path. A LAUNCH (a fast in-field exit,
    ``>= aerial_min_exit_mpf``, followed by ``>= aerial_min_misses`` consecutive missed
    detections — the ball left the ground and the detector lost it for the flight) is
    bridged by looking AHEAD to the next STABLE in-field re-acquisition
    (``aerial_stable_k`` consecutive, physically-continuous, in-field detections — a
    one-off distractor grab does not qualify) and interpolating the viewport position
    straight from the launch point to that landing, OVERWRITING any distractor grabs
    inside the bridged span. If no stable landing is found within
    ``aerial_max_air_frames``, the track HOLDS at the launch point through the gap
    (a still camera beats swinging the wrong way). Returns an augmented ``{t: (x, y)}``
    with the previously-missing flight frames filled — feed it to :func:`kalman_smooth`.
    """
    cfg = config or RerankConfig()
    if not cfg.aerial_bridge_lookahead or len(sel) < 3:
        return sel
    idx = sorted(sel)
    nmax = idx[-1]
    gaps = frame_gaps or [1] * (nmax + 1)
    cum = [0] * (nmax + 1)
    for t in range(1, nmax + 1):
        cum[t] = cum[t - 1] + max(1, gaps[t] if t < len(gaps) else 1)
    present = set(idx)
    infield = _infield_test(geom)

    def W(t: int) -> np.ndarray:
        p = sel[t]
        return geom.image_to_world(np.asarray([[p[0], p[1]]], float))[0]

    world = {t: W(t) for t in idx}

    def speed(a: int, b: int) -> float:
        dt = max(1, cum[b] - cum[a])
        return float(np.linalg.norm(world[b] - world[a])) / dt

    def stable(p: int) -> bool:
        """p starts >= K consecutive present frames, continuous in world (a real
        ground track), all in-field — i.e. the play has genuinely resumed here."""
        for t in range(p, p + cfg.aerial_stable_k):
            if t not in present:
                return False
            if infield is not None and not infield(*sel[t]):
                return False
            if t > p and speed(t - 1, t) > cfg.ball_vmax_mpf * 1.5:
                return False
        return True

    out = dict(sel)
    i = 0
    while i < len(idx) - 1:
        a = idx[i]
        b = idx[i + 1]
        # gate to a real LAUNCH: a fast in-field exit (the kick) followed by a run of
        # missed detections (the flight). The exit-speed gate is load-bearing — without
        # it every fragmented miss is bridged and manufactures far swings.
        nmiss = b - a - 1
        exit_speed = speed(idx[i - 1], a) if i >= 1 else 0.0
        if nmiss < cfg.aerial_min_misses or exit_speed < cfg.aerial_min_exit_mpf:
            i += 1
            continue
        # look ahead for the first STABLE in-field landing within the airtime cap
        land = None
        for j in range(i + 1, len(idx)):
            if (cum[idx[j]] - cum[a]) > cfg.aerial_max_air_frames:
                break
            if stable(idx[j]):
                land = idx[j]
                break
        if land is not None:
            pa, pb = sel[a], sel[land]
            ta, tb = cum[a], cum[land]
            for t in range(a + 1, land):  # fill misses + overwrite in-flight grabs
                f = (cum[t] - ta) / max(1, tb - ta)
                out[t] = (pa[0] + (pb[0] - pa[0]) * f, pa[1] + (pb[1] - pa[1]) * f)
            i = idx.index(land)
        else:  # no stable landing in window: hold the camera at the launch point
            for t in range(a + 1, b):
                out[t] = sel[a]
            i += 1
    return out


@overload
def track_ball(
    frames: list[list[Candidate]],
    geom: FieldGeometry,
    *,
    motion: list[list[Candidate]] | None = ...,
    player_boxes: list[list[tuple[float, float]]] | None = ...,
    frame_gaps: list[int] | None = ...,
    action_weight: float = ...,
    miss_costs: list[float] | None = ...,
    config: RerankConfig | None = ...,
    return_states: Literal[False] = ...,
) -> dict[int, tuple[float, float]]: ...


@overload
def track_ball(
    frames: list[list[Candidate]],
    geom: FieldGeometry,
    *,
    motion: list[list[Candidate]] | None = ...,
    player_boxes: list[list[tuple[float, float]]] | None = ...,
    frame_gaps: list[int] | None = ...,
    action_weight: float = ...,
    miss_costs: list[float] | None = ...,
    config: RerankConfig | None = ...,
    return_states: Literal[True],
) -> tuple[dict[int, tuple[float, float]], dict[int, str], dict[int, float]]: ...


def track_ball(
    frames: list[list[Candidate]],
    geom: FieldGeometry,
    *,
    motion: list[list[Candidate]] | None = None,
    player_boxes: list[list[tuple[float, float]]] | None = None,
    frame_gaps: list[int] | None = None,
    action_weight: float = 0.5,
    miss_costs: list[float] | None = None,
    config: RerankConfig | None = None,
    return_states: bool = False,
) -> (
    dict[int, tuple[float, float]]
    | tuple[dict[int, tuple[float, float]], dict[int, str], dict[int, float]]
):
    """The full production ball-tracking pipeline (the verified-best config).

    Runs, in order: the player-density :func:`action_density_prior` (if ``player_boxes``
    given) -> the context :func:`rerank` (static-persistence + motion-support + meters-smooth
    Viterbi) -> the :func:`kalman_smooth` RTS smoother / occlusion-coast. Returns a smoothed
    ball position at EVERY frame index in the track span (occluded frames coasted), in source
    pixels — the stable per-frame signal the broadcast renderer's "follow the ball" needs.

    Held-out Spencerport (AutoCam-loses-ball clips, viewport scale R=15 m): **0.58** (leave-
    one-clip-out CV 0.56), vs AutoCam ~0. This is the ceiling of the single-camera context
    tracker — detection augmentation and learned appearance discrimination were both shown not
    to help (see DECISIONS.md D1/D4); the intelligence is here, in context.

    Args:
        frames: per-frame detector candidates (``frames[t]`` = list of :class:`Candidate`).
            Use the **no-aug** detector (highest recall; D1).
        geom: field geometry with a valid homography.
        motion: optional per-frame MOG2 motion blobs (motion-support term).
        player_boxes: optional per-frame YOLO player-box CENTRES in source px (action prior).
        frame_gaps: optional per-frame source-frame gaps (stride-N dumps).
        action_weight: action-prior strength (0.5 optimum; 0 to disable).
        miss_costs: optional per-frame miss cost (see :func:`rerank` — the learned
            selector's ``-log P(no visible ball)``).
        config: :class:`RerankConfig`.
        return_states: also return the trajectory/2 per-grid-frame channels:
            ``(track, states, conf)`` where ``states[t]`` is ``'T'`` (a real
            candidate on the Viterbi path) or ``'C'`` (a coasted in-span fill:
            Kalman occlusion coast, and aerial-bridge interpolations when that
            pass is enabled — interpolations are not detections) and ``conf[t]``
            is the emission-derived confidence for ``'T'`` frames, 0.0 for
            ``'C'``. The returned track is identical either way.
    """
    priors = None
    if player_boxes is not None and action_weight:
        priors = action_density_prior(frames, player_boxes, geom, weight=action_weight)
    if not return_states:
        sel = rerank(
            frames,
            geom,
            motion=motion,
            frame_gaps=frame_gaps,
            priors=priors,
            miss_costs=miss_costs,
            config=config,
        )
        sel = bridge_aerial_gaps(sel, geom, frame_gaps=frame_gaps, config=config)
        return kalman_smooth(sel, geom)
    sel, sel_conf = rerank(
        frames,
        geom,
        motion=motion,
        frame_gaps=frame_gaps,
        priors=priors,
        miss_costs=miss_costs,
        config=config,
        return_states=True,
    )
    filled = bridge_aerial_gaps(sel, geom, frame_gaps=frame_gaps, config=config)
    track, _fills = kalman_smooth(filled, geom, return_states=True)
    # 'T' strictly = rerank's selected candidates: aerial-bridge fills enter the
    # smoother as measurements (the smoother tags them 'T') but they are
    # interpolations, not detections — the planner must never treat them as live.
    states = {t: ("T" if t in sel else "C") for t in track}
    conf = {t: (sel_conf[t] if t in sel else 0.0) for t in track}
    return track, states, conf
