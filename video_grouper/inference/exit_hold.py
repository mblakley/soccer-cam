"""The camera held where the ball left the field.

Where the chosen track's last find before a gap lies near the field outline and the ball is found again near that
same place, the camera keeps looking there through the gap. Only what the camera is given changes; the ball's track
is chosen before and is not touched. It reads ahead in the track, which the framer can since it plans a whole game.
"""

import math

import cv2
import numpy as np

# the last find is at most EXIT_PX from the outline and none follows for GONE_S; the camera stays there until LEAD_S
# before the next ON_AGAIN looks in a row on a find, at most HOLD_S, as sure as the framer is of its own holds
EXIT_PX, GONE_S, ON_AGAIN, LEAD_S, HOLD_S, HELD_SURE = 150.0, 2.0, 3, 1.0, 60.0, 0.35


def exits(frames, times, on, xy, polygon) -> list[dict]:
    """The holds of a track. ``on``: whether each look is on a find, ``xy`` its place.

    Each has the look it holds at (``from``), its ``place``, the looks held (``held``), those that already have the
    place the ball comes back at (``ahead``), and ``back``, the first of the looks on a find that end it, or None.
    No hold goes over a break in the looks. All looks are positions in ``frames``.
    """
    frames, times = np.asarray(frames), np.asarray(times, float)
    on, outline = np.asarray(on, bool), np.asarray(polygon, np.float32)
    step = min(np.diff(frames), default=0)
    out: list[dict] = []
    breaks = np.flatnonzero(np.diff(frames) > step) + 1
    for part in np.split(np.arange(len(frames)), breaks):
        found = part[on[part]]
        runs = [
            k
            for k in found
            if k + ON_AGAIN - 1 <= part[-1] and on[k : k + ON_AGAIN].all()
        ]
        ready = -1
        for n, a in enumerate(found):
            after = found[n + 1] if n + 1 < len(found) else part[-1]
            if a < ready or times[after] - times[a] < GONE_S - 1e-6:
                continue
            place = (float(xy[a][0]), float(xy[a][1]))
            if abs(cv2.pointPolygonTest(outline, place, True)) > EXIT_PX:
                continue
            back = next((k for k in runs if k > a), None)
            looks = np.arange(a + 1, part[-1] + 1 if back is None else back)
            looks = looks[times[looks] - times[a] <= HOLD_S + 1e-6]
            lead = np.inf if back is None else times[back] - LEAD_S - 1e-6
            ahead = times[looks] >= lead
            out.append(
                {
                    "from": int(a),
                    "place": place,
                    "held": looks[~ahead].tolist(),
                    "ahead": looks[ahead].tolist(),
                    "back": None if back is None else int(back),
                }
            )
            ready = len(frames) if back is None else back
    return out


def held(frames, times, positions, confidence, xy, sure, polygon):
    """What the camera is given, with the holds in it: ``(xy, sure)``, copies.

    ``positions`` and ``confidence`` are the chosen track's (a look is on a find at 1.0); ``xy`` and ``sure`` are
    what the camera would be given without holding. A hold is kept only where the ball comes back at most
    ``EXIT_PX`` from the place held, a sign that it really was out.
    """
    xy, sure = np.array(xy, float), np.array(sure, float)
    # all holds are found first: one dropped here still keeps others from beginning before its return
    for h in exits(frames, times, np.asarray(confidence) >= 1.0, positions, polygon):
        if h["back"] is None or math.dist(h["place"], positions[h["back"]]) > EXIT_PX:
            continue
        xy[h["held"]] = h["place"]
        xy[h["ahead"]] = positions[h["back"]]
        sure[h["held"] + h["ahead"]] = HELD_SURE
    return xy, sure
