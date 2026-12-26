"""Look for the ball only around the best few candidates, and over the whole field when they fade.

A whole-field look costs about 300 crops. ``Watch`` keeps up to ``k`` candidates and names the crops around
where each should be now; the path is still chosen afterwards from everything that was seen. It asks for the
whole field at the start, when no candidate is left, and when the best one has been weak for half a second.
Nothing runs on a timer.

With ``signals`` it also asks when something speaks against the best candidate being the game ball (2026-12-25; its
score cannot, a wrong find scores as high):

- ``still``   it has stayed within ``REST_PX`` for ``REST_S`` and no player is near it;
- ``lonely``  no player is near it, moving or not;
- ``jump``    another candidate became the best, and the ball cannot have come that far.

Each signal asks once for each occasion: again only after it has ended and begun anew, or for another candidate.

The candidates are the ``k`` best of everything seen, wherever it lies: a look over the whole field can start one
anywhere, later ones start in the crops around any of them. They need not lie near the best one. A ball that none of
them covers is seen again only at the next look over the whole field.

``doubts`` is for a path that was already chosen: the looks at which a second finder should see the whole field before the
path is chosen again. It uses that the work is done after the game; how many looks it costs is known before they are made.
``backwards`` replays from the end to the start, ``parted`` says where two followers go different ways, and ``follower``
starts one at a single find, in both directions, until it meets the path or fades.

A candidate's worth fades look by look, for looks a fixed step apart. ``worth_frames=8`` makes it fade over the time instead, as
much in 8 frames as it does in one look otherwise, so that a watch at every frame gives a ball up when one at every 8th would
(2026-12-26). Seen at every frame, a ball is given up up to two of those steps sooner, because nothing waits for the next look.

``checked`` is for a finder whose score cannot say that it holds a wrong thing (2026-12-26): a second finder looks at one tile around
the candidate and says it; only that finder's look over the whole field starts a candidate.

``check_path`` and ``refused`` ask that second finder about a path that was already chosen (2026-12-26): one tile on the path at every
look, and which stretches of the path it does not see.

``replay`` applies it to the saved finds of whole-field looks: a find counts only if a watched crop covers
it. That shows what the path would lose and how many crops it would save, without searching again. With
``whole_finds`` another finder answers where the whole field is asked for, and the hare searches nothing at that look.
"""

import math

import numpy as np

CROP = 256
REACH_PX = 350  # around a candidate's expected place
START = 0.4  # score at which a new find becomes a candidate
KEEP = 0.15  # score at which a find can carry on a candidate
FORGET_S = 1.0  # a candidate not seen for this long is dropped
WEAK, WEAK_S = (
    0.35,
    0.5,
)  # the best candidate below this for this long: search the whole field
REST_PX, REST_S = 24.0, 1.0  # what stays there this long is at rest
SIGNALS = ("still", "lonely", "jump")
# a finished path is in doubt where it has no find, or rests, this long
EMPTY_S, LONG_REST_S = 1.0, 5.0
# a second finder is on the candidate with a find this good, so near; under MOST of the last OF looks: in doubt
SURE, SURE_WIDTHS, MOST, OF, TILE = 0.2, 3.0, 2, 5, 560
REFUSED_S = 1.0  # a path that finder does not see for this long is asked about
PARTED_S = 0.5  # two followers this long at different places


def doubts(seen: dict[int, tuple], looks: list[int], fps: float, reachable) -> dict:
    """``{look: reason}``, one look for each doubt about a chosen path. ``seen``: where it is on a find, by look.

    - ``no find``: none for ``EMPTY_S`` or more; the look in the middle;
    - ``new start``: the first find, or one the ball cannot have come to; the looks before and after it;
    - ``rest``: within ``REST_PX`` for ``LONG_REST_S`` or more; the look in the middle.
    """
    out: dict[int, str] = {}
    looks = sorted(looks)
    step = min(b - a for a, b in zip(looks, looks[1:], strict=False))
    halves: list[list[int]] = []
    for t in looks:
        if not halves or t - halves[-1][-1] > step:
            halves.append([])
        halves[-1].append(t)
    for half in halves:
        on = [i for i, t in enumerate(half) if t in seen]
        for a, b in zip([-1, *on], [*on, len(half)], strict=True):
            if (b - a - 1) * step >= EMPTY_S * fps:
                out.setdefault(half[(a + b) // 2], "no find")
        for a, b in zip([None, *on], on, strict=False):
            if a is None or not reachable(seen[half[a]], seen[half[b]], (half[b] - half[a]) / fps):  # fmt: skip
                for i in (b - 1, b + 1):
                    if 0 <= i < len(half):
                        out.setdefault(half[i], "new start")
        k = 0
        while k < len(on):
            j = k
            while j + 1 < len(on) and math.dist(seen[half[on[k]]], seen[half[on[j + 1]]]) <= REST_PX:  # fmt: skip
                j += 1
            if half[on[j]] - half[on[k]] >= LONG_REST_S * fps:
                out.setdefault(half[on[(k + j) // 2]], "rest")
            k = j + 1
    return out


def with_sides(grid) -> np.ndarray:
    """Crops as rows of centre x, centre y and side in source px; ``CROP`` where a crop names no side."""
    return np.array([(*g[:2], g[2] if len(g) > 2 else CROP) for g in grid], float).reshape(-1, 3)  # fmt: skip


def around(grid: np.ndarray, places) -> np.ndarray:
    """Which crops of the grid (``with_sides``) are searched for candidates at ``places``."""
    chosen = np.zeros(len(grid), bool)
    for at in places:
        chosen |= np.linalg.norm(grid[:, :2] - at, axis=1) < REACH_PX + grid[:, 2] / 2
    return chosen


def covered(crops: np.ndarray, at) -> bool:
    return bool((np.abs(crops[:, :2] - at).max(axis=1) <= crops[:, 2] / 2).any())


class Watch:
    def __init__(self, grid, fps: float, k: int, signals=(), reachable=None, worth_frames=None):  # fmt: skip
        """``reachable(a, b, seconds)`` says whether the ball can come from ``a`` to ``b``; ``jump`` needs it."""
        if set(signals) - set(SIGNALS) or ("jump" in signals and reachable is None):
            raise ValueError(f"unknown signals or no reachable: {signals}")
        self.signals, self.reachable = signals, reachable
        self.told: dict[int, set] = {}  # what was already asked for, by candidate
        self.asks: set = set()
        self.best: dict | None = None
        self.why: list[str] = []  # the reasons of this look for the whole field
        self.number = 0
        self.grid = with_sides(grid)
        self.fps, self.k = fps, k
        self.worth_frames, self.last = worth_frames, None
        self.start = START
        self.candidates: list[dict] = []
        self.weak_since = None
        self.whole = True

    def expected(self, c: dict, t: int) -> np.ndarray:
        # half the last speed: a ball slows down, and a wrong step should not carry the search away
        return c["at"] + 0.5 * c["speed"] * (t - c["t"]) / self.fps

    def crops(self, t: int) -> np.ndarray:
        """Which crops of the grid to search at frame ``t``."""
        faded = (
            self.weak_since is not None and (t - self.weak_since) / self.fps >= WEAK_S
        )
        self.why = [] if self.candidates else ["no candidate"]
        self.why += ["weak"] * faded + sorted(self.asks)
        self.whole = bool(self.why)
        if self.whole:
            return np.ones(len(self.grid), bool)
        return around(self.grid, [self.expected(c, t) for c in self.candidates])

    def against(self, t: int, best: dict, alone) -> set:
        """What speaks against ``best`` at ``t``."""
        out, lonely = set(), alone is not None and alone(best["at"])
        if lonely and (t - best["rest_t"]) / self.fps >= REST_S:
            out.add("still")
        if lonely:
            out.add("lonely")
        was = self.best
        if was is not None and was["id"] != best["id"] and self.reachable:
            seconds = max(best["t"] - was["t"], 1) / self.fps
            if not self.reachable(was["at"], best["at"], seconds):
                out.add("jump")
        return out & set(self.signals)

    def update(self, t: int, finds, alone=None) -> None:
        """Take in what was found at ``t``: rows of x, y and score. ``alone(place)`` says that no player is near."""
        kept, used, old, new_part = [], set(), 0.8, 0.2
        if self.worth_frames and self.last is not None:
            old = 0.8 ** ((t - self.last) / self.worth_frames)
            new_part = 1 - old
        self.last = t
        for c in self.candidates:
            place = self.expected(c, t)
            near = [
                (1.5 * math.dist(f[:2], place) / REACH_PX - math.log(f[2]), i)
                for i, f in enumerate(finds)
                if i not in used and f[2] >= KEEP and math.dist(f[:2], place) < REACH_PX
            ]
            if near:
                i = min(near)[1]
                used.add(i)
                at = np.array(finds[i][:2], float)
                speed = (at - c["at"]) * self.fps / (t - c["t"])
                worth = old * c["worth"] + new_part * finds[i][2]
                new = {"at": at, "speed": speed, "t": t, "worth": worth, "id": c["id"]}
                stays = math.dist(at, c["rest_at"]) <= REST_PX
                new |= {k: c[k] for k in ("rest_at", "rest_t")} if stays else {"rest_at": at, "rest_t": t}  # fmt: skip
                kept.append(new)
            elif (t - c["t"]) / self.fps < FORGET_S:
                kept.append({**c, "worth": old * c["worth"]})
        kept += [
            {"at": np.array(f[:2], float), "speed": np.zeros(2), "t": t}
            | {"worth": 0.5 * f[2], "id": self.number + i}
            | {"rest_at": np.array(f[:2], float), "rest_t": t}
            for i, f in enumerate(finds)
            if i not in used and f[2] >= self.start
        ]
        self.number += len(finds)
        self.candidates = sorted(kept, key=lambda c: -c["worth"])[: self.k]
        self.asks = set()
        if self.signals and self.candidates:
            best = self.candidates[0]
            now = self.against(t, best, alone)
            if not self.whole:  # the whole field was just seen: nothing to ask for
                self.asks = now - self.told.get(best["id"], set())
            self.told = {c["id"]: self.told[c["id"]] for c in self.candidates if c["id"] in self.told}  # fmt: skip
            self.told[best["id"]] = now
            self.best = best
        if self.whole:
            self.weak_since = None
        if self.candidates and self.candidates[0]["worth"] >= WEAK:
            self.weak_since = None
        elif self.weak_since is None:
            self.weak_since = t


def replay(
    finds: dict,
    scores: dict,
    grid,
    fps: float,
    k: int,
    signals=(),
    reachable=None,
    alone_at=None,
    whole_finds: dict | None = None,
) -> tuple[dict, dict]:
    """The part of ``finds`` that ``k`` candidates would have seen, and what that costs.

    ``scores`` has the same rows with the scores the watch should go by (finds on heads count for less).
    ``alone_at(t)`` gives the ``alone`` of that look. ``whole_finds`` are another finder's finds, taken in place
    of these at every look for the whole field."""
    watch, seen, crops, whole = Watch(grid, fps, k, signals, reachable), {}, 0, []
    why: dict[str, int] = {}
    best: dict[int, list] = {}  # where the best candidate was seen
    places: dict[int, list] = {}  # around which places it searched
    apart = 0
    for t in sorted(finds):
        chosen = watch.crops(int(t))
        for reason in watch.why:
            why[reason] = why.get(reason, 0) + 1
        whole.append(watch.whole)
        if not watch.whole:
            places[int(t)] = [
                watch.expected(c, int(t)).tolist() for c in watch.candidates
            ]
        if watch.whole and whole_finds is not None:
            seen[t] = rows = whole_finds[t]
        else:
            crops += int(chosen.sum())
            at = watch.grid[chosen]
            inside = [covered(at, f[:2]) for f in finds[t]]
            seen[t] = [f for f, c in zip(finds[t], inside, strict=True) if c]
            rows = [f for f, c in zip(scores[t], inside, strict=True) if c]
        watch.update(int(t), rows, alone_at(int(t)) if alone_at else None)
        if watch.candidates:
            first = watch.candidates[0]
            if first["t"] == int(t):
                best[int(t)] = first["at"].tolist()
            away = [math.dist(first["at"], c["at"]) for c in watch.candidates]
            apart += max(away) > REACH_PX
    looks = max(len(finds), 1)
    return seen, {
        "candidates": k,
        "crops_share": crops / looks / max(len(watch.grid), 1),
        "whole_field_share": sum(whole) / looks,
        "whole_field_looks": whole,
        "why": why,
        "best": best,
        "places": places,
        "apart_share": apart / looks,
    }


def checked(
    finds: dict | None, sure: dict, grid, fps: float, diameter
) -> tuple[dict, dict]:
    """One candidate, followed by ``finds`` and checked by ``sure``, the finds of a slower finder; as ``replay``, with ``tiles``, the
    number of its single tiles.

    ``sure`` looks at one tile around the candidate at every look. With a find of ``SURE`` or more within ``SURE_WIDTHS`` ball widths (never
    under 6 px a width) at fewer than ``MOST`` of the last ``OF`` looks it is asked for the whole field, and also without a candidate. Its
    best find there of ``SURE`` or more, if it has one, is the new candidate; nothing else starts one. The look that started it counts as the
    first of the ``OF``. The chooser gets what ``sure`` found in its tile and, outside it, ``finds`` in the crops searched.
    Without ``finds`` the tile lies where the candidate is expected, and what is found in it carries it on."""
    watch, seen, crops, tiles = Watch(grid, fps, 1), {}, 0, 0
    whole: list[bool] = []
    said: list[bool] = []
    asked: dict[int, str] = {}
    best: dict[int, list] = {}
    places: dict[int, list] = {}

    def tile(t, at):
        return [f for f in sure[t] if max(abs(f[0] - at[0]), abs(f[1] - at[1])) <= TILE / 2]  # fmt: skip

    for t in sorted(sure):
        doubt = len(said) >= OF and sum(said[-OF:]) < MOST
        reason = "" if watch.candidates and not doubt else "doubt" if doubt else "no candidate"  # fmt: skip
        whole.append(bool(reason))
        if reason:
            asked[t] = reason
            seen[t], watch.candidates, watch.start = sure[t], [], SURE
            watch.update(t, sure[t])
            said = [True] * len(watch.candidates)
        else:
            at, watch.start = watch.expected(watch.candidates[0], t), math.inf
            if finds is None:
                own = seen[t] = tile(t, at)
                watch.update(t, [f for f in own if f[2] >= SURE])
            else:
                places[t] = [at.tolist()]
                chosen = around(watch.grid, [at])
                crops += int(chosen.sum())
                inside = [f for f in finds[t] if covered(watch.grid[chosen], f[:2])]
                watch.update(t, inside)
            if watch.candidates:
                at = watch.candidates[0]["at"]
            if finds is not None:
                own, box = tile(t, at), np.array([[*at, TILE]], float)
                seen[t] = own + [f for f in inside if not covered(box, f[:2])]
            tiles += 1
            near = SURE_WIDTHS * max(diameter(at), 6.0)
            said.append(any(f[2] >= SURE and math.dist(f[:2], at) <= near for f in own))  # fmt: skip
        if watch.candidates and watch.candidates[0]["t"] == t:
            best[t] = watch.candidates[0]["at"].tolist()
    looks = max(len(sure), 1)
    return seen, {
        "crops_share": crops / looks / max(len(watch.grid), 1),
        "whole_field_share": sum(whole) / looks,
        "whole_field_looks": whole,
        "tiles": tiles,
        "asked": asked,
        "best": best,
        "places": places,
    }


def sees(finds, at, diameter) -> bool:
    """Has the second finder a find of ``SURE`` or more within ``SURE_WIDTHS`` ball widths of ``at``?"""
    near = SURE_WIDTHS * max(diameter(at), 6.0)
    return any(f[2] >= SURE and math.dist(f[:2], at) <= near for f in finds)


def check_path(finds: dict, sure: dict, path: dict, tiles: dict, diameter, keep_scores=False) -> tuple[dict, dict]:  # fmt: skip
    """``finds`` once the second finder ``sure`` saw a tile on every place of ``path``, and the new tiles ``{look: centre}``.

    ``tiles`` ({look: centres}) holds those of earlier rounds and takes the new ones in. A place with ``SURE_WIDTHS`` ball widths around it
    inside an earlier tile of its look needs none. In a tile only the finds of ``sure`` count. With ``keep_scores`` it says yes or no there:
    a find it also sees (``sees``) keeps its score, one it does not see is dropped, and a find of its own that none of the kept ones is near
    comes in with its own score. The scores of two finders are not on one scale."""
    out, new = dict(finds), {}
    for t, at in path.items():
        near = SURE_WIDTHS * max(diameter(at), 6.0)
        if any(max(abs(at[0] - c[0]), abs(at[1] - c[1])) <= TILE / 2 - near for c in tiles.get(t, ())):  # fmt: skip
            continue
        new[t] = tuple(at)
        tiles.setdefault(t, []).append(tuple(at))

        def inside(f, at=at):
            return max(abs(f[0] - at[0]), abs(f[1] - at[1])) <= TILE / 2

        rows = [f for f in out[t] if not inside(f)]
        own = [f for f in sure[t] if inside(f)]
        if keep_scores:
            kept = [f for f in out[t] if inside(f) and sees(sure[t], f[:2], diameter)]
            rows += kept
            own = [f for f in own if not any(math.dist(f[:2], k[:2]) <= SURE_WIDTHS * max(diameter(k[:2]), 6.0) for k in kept)]  # fmt: skip
        rows += [f for f in own if f not in rows]
        out[t] = sorted(rows, key=lambda f: -f[2])
    return out, new


def refused(path: dict, sure: dict, looks: list[int], fps, diameter) -> list[list[int]]:
    """The stretches of ``REFUSED_S`` or more of a finished path that the second finder does not see.

    A look is refused if ``sure`` is on the path (``sees``) at fewer than ``MOST`` of the ``OF`` looks around it, those nearest of its half;
    where the path has no place it is not on it."""
    looks = sorted(looks)
    step = min(b - a for a, b in zip(looks, looks[1:], strict=False))
    halves: list[list[int]] = []
    for t in looks:
        if not halves or t - halves[-1][-1] > step:
            halves.append([])
        halves[-1].append(t)
    runs: list[list[int]] = []
    for half in halves:
        said = [t in path and sees(sure[t], path[t], diameter) for t in half]
        on = False
        for i, t in enumerate(half):
            first = max(0, min(i - OF // 2, len(half) - OF))
            if sum(said[first : first + OF]) >= MOST:
                on = False
                continue
            if not on:
                runs.append([])
            runs[-1].append(t)
            on = True
    return [r for r in runs if r[-1] - r[0] >= REFUSED_S * fps]


def backwards(finds: dict, grid, fps: float, k: int, whole_finds: dict) -> tuple[dict, dict]:  # fmt: skip
    """``replay`` from the last look to the first; what it returns goes by the real looks, first to last."""
    turned = [{-int(t): rows for t, rows in d.items()} for d in (finds, whole_finds)]
    seen, did = replay(turned[0], turned[0], grid, fps, k, whole_finds=turned[1])
    did |= {name: {-t: v for t, v in did[name].items()} for name in ("best", "places")}
    did["whole_field_looks"] = did["whole_field_looks"][::-1]
    return {-t: rows for t, rows in seen.items()}, did


def parted(one: dict, two: dict, fps: float, close) -> list[list[int]]:
    """The looks at which two followers are apart, run by run, for ``PARTED_S`` or more. ``close(p, q)``: the same place.
    Only looks at which both saw something count; a second without one ends a run."""
    runs: list[list[int]] = []
    on = False
    for t in sorted(one.keys() & two.keys()):
        if close(one[t], two[t]):
            on = False
            continue
        if not on or t - runs[-1][-1] > FORGET_S * fps:
            runs.append([])
        runs[-1].append(t)
        on = True
    return [r for r in runs if r[-1] - r[0] >= PARTED_S * fps]


def follower(rows: dict[int, list], looks: list[int], grid, fps, start: int, find, path: dict, close):  # fmt: skip
    """What one candidate that begins at ``find`` at look ``start`` sees, forwards and backwards, until it is where ``path``
    is, fades, or the half ends: ``({look: finds}, crops, looks)``."""
    at, step = looks.index(start), min(np.diff(looks))
    seen: dict[int, list] = {}
    crops = 0
    for way in (1, -1):
        watch = Watch(grid, fps, 1)
        watch.crops(way * start)
        watch.update(way * start, [find])
        last = start
        for t in looks[at + 1 :] if way > 0 else looks[:at][::-1]:
            chosen = watch.crops(way * t)
            if watch.whole or abs(t - last) > step:
                break
            last = t
            crops += int(chosen.sum())
            inside = [f for f in rows[t] if covered(watch.grid[chosen], f[:2])]
            seen[t] = inside
            watch.update(way * t, inside)
            now = watch.candidates[0] if watch.candidates else None
            if now and now["t"] == way * t and t in path and close(now["at"], path[t]):
                break
    return seen, crops, len(seen)
