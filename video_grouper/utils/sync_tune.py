"""Find the short tunes that phones play next to the camera in a recording's sound.

Every phone plays its own tune: five different notes out of six, 0.2 s each. A tune
is searched for only when somebody is known to have played it, and roughly when. The
answer is where in the sound each one starts, or None when that isn't certain.

Works on sound at ``RATE``; nothing here reads files or the network. ``scipy`` is
imported where it is used: the tray loads this module and its bundle has no scipy.
"""

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, replace

import numpy as np

RATE = 16000

# Six notes of G major. Under 3.5 kHz because some cameras record at 8 kHz, above
# 1.5 kHz because phone speakers are weak below. None is double another: a phone's
# distortion would sound the higher one too.
PITCHES = {
    "G6": 1568.0,
    "A6": 1760.0,
    "B6": 1975.5,
    "C7": 2093.0,
    "D7": 2349.3,
    "E7": 2637.0,
}
NOTES = 5
NOTE_SECONDS = 0.20
SOUNDING_SECONDS = 0.18  # the rest of a note is silence

HOP = 0.01  # s
_BLOCK = round(HOP * RATE)
_STEP = round(NOTE_SECONDS / HOP)
_WINDOW = round(SOUNDING_SECONDS / HOP)
_FREQUENCIES = np.array(list(PITCHES.values()))
_BESIDE = np.array([-76.0, -60.0, -44.0, 44.0, 60.0, 76.0])  # Hz, "no tone here"
_LEAK_DB = 30.0  # what a loud note may leak into the other pitches
_LOWEST, _HIGHEST = -3.0, 15.0  # dB one note may count against or for a tune
_EVEN_DB = 12.0  # a phone's notes are about equally loud

THRESHOLD_DB = 9.0
# A find that says the camera's clock is off by more than this must be clearly surer: a
# wrong one would move everybody's tags by minutes.
NEAR_SECONDS = 60.0
FAR_THRESHOLD_DB = 12.0
MARGIN_DB = 3.0  # a second place almost as good as the first: not certain
CLOCK_SECONDS = 0.5  # each phone's clock is this close to the middle of them all
_APART = 12  # hops between two places of the same tune
_LOOKS = 6

type Tune = tuple[int, ...]


def parse_tune(pattern: str | None) -> Tune | None:
    """``v2-G6-E7-B6-C7-D7`` -> the notes as numbers; None for anything else."""
    version, *names = (pattern or "").split("-")
    if version != "v2" or len(names) != NOTES or len(set(names)) != NOTES:
        return None
    order = list(PITCHES)
    if not set(names) <= set(order):
        return None
    return tuple(order.index(name) for name in names)


@dataclass(frozen=True)
class Press:
    """Somebody pressed Sync: their tune, and the time on their phone in seconds."""

    tune: Tune
    phone_time: float


@dataclass(frozen=True)
class ToneLevels:
    """Per 10 ms of sound: the power of each pitch, and the power beside it."""

    power: np.ndarray
    beside: np.ndarray


def tone_levels(pieces: Iterable[np.ndarray], seconds: float = 60.0) -> ToneLevels:
    """Measure 16-bit mono sound at ``RATE``, handed over in pieces of any length."""
    hops = round(seconds / HOP)
    size, overlap = hops * _BLOCK, (_WINDOW - 1) * _BLOCK
    held = np.zeros(0, np.float32)
    power, beside = [], []

    def measure(sound: np.ndarray) -> None:
        p, n = _levels(sound)
        power.append(p)
        beside.append(n)

    for piece in pieces:
        held = np.concatenate([held, piece.astype(np.float32)])
        while len(held) >= size + overlap:
            measure(held[: size + overlap])
            held = held[size:]
    if len(held) >= overlap + _BLOCK:
        measure(held)
    if not power:
        empty = np.zeros((0, len(PITCHES)), np.float32)
        return ToneLevels(empty, empty)
    return ToneLevels(np.concatenate(power), np.concatenate(beside))


def _levels(sound: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    count = len(sound) // _BLOCK
    blocks = sound[: count * _BLOCK].reshape(count, _BLOCK)
    freqs = np.concatenate(
        [_FREQUENCIES, (_FREQUENCIES[:, None] + _BESIDE[None]).ravel()]
    )
    wave = np.exp(-2j * np.pi * freqs[None] * np.arange(_BLOCK)[:, None] / RATE)
    s = blocks @ wave.astype(np.complex64)
    s = s * np.exp(
        -2j * np.pi * ((freqs * HOP) % 1.0)[None] * np.arange(count)[:, None]
    )
    # A long and a short sliding sum: a window with sloping sides, so that a loud note
    # doesn't leak into the other pitches.
    short = max(1, _WINDOW // 3)
    for box in (_WINDOW - short + 1, short):
        total = np.concatenate([np.zeros((1, len(freqs))), np.cumsum(s, 0)])
        s = total[box:] - total[:-box]
    s /= short
    power = (s.real**2 + s.imag**2).astype(np.float32)
    k = len(PITCHES)
    beside = power[:, k:].reshape(len(power), k, len(_BESIDE)).mean(2)
    beside += (0.3 * _WINDOW * _BLOCK / 32768) ** 2  # rounding noise of 16-bit sound
    beside += 10 ** (-_LEAK_DB / 10) * power[:, :k].max(1, keepdims=True)
    return power[:, :k], beside


def _scores(levels: ToneLevels, tune: Tune, known: np.ndarray | None) -> np.ndarray:
    """How surely ``tune`` starts at each hop, in dB: the score of its weakest note.

    A note counts when it is louder than the sound beside its pitch and louder than its
    own pitch while the tune's other notes sound: the second-quietest of those four
    moments. ``known`` marks notes of tunes already found, which say nothing about
    this one."""
    power = levels.power
    count = len(power) - (NOTES - 1) * _STEP
    if count <= 0:
        return np.zeros(0, np.float32)
    notes, loudness = [], []
    for i, pitch in enumerate(tune):
        here = power[i * _STEP :][:count, pitch] + 1e-12
        moments = [j * _STEP for j in range(NOTES) if j != i]
        others = np.stack([power[m:][:count, pitch] for m in moments])
        if known is not None:
            taken = np.stack([known[m:][:count, pitch] for m in moments])
            others = np.where(taken, np.inf, others)
        others = np.sort(others, 0)
        compare = others[1]
        compare = np.where(np.isinf(compare), others[0], compare)
        compare = np.where(np.isinf(compare), 0, compare)
        beside = levels.beside[i * _STEP :][:count, pitch]
        notes.append(10 * np.log10(np.minimum(here / beside, here / (compare + 1e-12))))
        loudness.append(10 * np.log10(here))
    score, loud = np.stack(notes), np.stack(loudness)
    uneven = np.median(loud, 0) - loud
    score = np.minimum(np.clip(score, _LOWEST, _HIGHEST), _HIGHEST + _EVEN_DB - uneven)
    return np.maximum(score, _LOWEST).min(0)


def _peaks(score: np.ndarray) -> list[int]:
    """The hops where the score is highest; of equally high ones close by, the middle."""
    if not len(score) or score.max() < THRESHOLD_DB:
        return []
    from scipy.ndimage import maximum_filter1d

    top = maximum_filter1d(score, 2 * _APART + 1, mode="nearest")
    highest = np.flatnonzero((score >= THRESHOLD_DB) & (score == top))
    groups = np.split(highest, np.flatnonzero(np.diff(highest) > _APART) + 1)
    return [int(group[len(group) // 2]) for group in groups]


def _start(levels: ToneLevels, tune: Tune, hop: int, around: int = 8) -> float:
    """The start in seconds near ``hop``: where the notes together are strongest."""
    low = max(0, hop - around)
    high = min(len(levels.power) - (NOTES - 1) * _STEP, hop + around + 1)
    hump = np.zeros(high - low)
    for i, pitch in enumerate(tune):
        level = np.sqrt(levels.power[low + i * _STEP : high + i * _STEP, pitch])
        hump += level / (level.max() + 1e-12)
    j = float(np.argmax(hump))
    if 0 < j < len(hump) - 1:
        a, b, c = hump[int(j) - 1 : int(j) + 2]
        j += 0.5 * (a - c) / (a - 2 * b + c - 1e-12)
    return float((low + j) * HOP)


@dataclass(frozen=True)
class _Place:
    score: float
    start: float  # seconds into the sound
    clock: float  # the camera's clock then


def _places(
    levels: ToneLevels,
    presses: Sequence[Press],
    camera_clock: Callable[[float], float | None],
    window: float,
    known: np.ndarray | None = None,
) -> list[list[_Place]]:
    """For each press, everywhere its tune may start, within ``window`` of its time."""
    by_tune: dict[Tune, list[_Place]] = {}
    for tune in {press.tune for press in presses}:
        score = _scores(levels, tune, known)
        places = []
        for hop in _peaks(score):
            start = _start(levels, tune, hop)
            clock = camera_clock(start)
            if clock is not None:
                places.append(_Place(float(score[hop]), start, clock))
        by_tune[tune] = places

    def possible(press: Press, place: _Place) -> bool:
        off = abs(press.phone_time - place.clock)
        needed = THRESHOLD_DB if off <= NEAR_SECONDS else FAR_THRESHOLD_DB
        return off <= window and place.score >= needed

    return [[p for p in by_tune[press.tune] if possible(press, p)] for press in presses]


def _decide(
    presses: Sequence[Press], places: list[list[_Place]]
) -> list[_Place | None]:
    """One place per press, all agreeing on how far the camera's clock is off."""
    offsets = [
        press.phone_time - p.clock
        for press, ps in zip(presses, places, strict=True)
        for p in ps
    ]
    if not offsets:
        return [None] * len(presses)
    tries = np.array(offsets)[:, None] + np.array([-0.4, -0.2, 0, 0.2, 0.4])
    tries = np.unique(np.round(tries, 2))
    totals = np.zeros(len(tries))
    for i, offset in enumerate(tries):
        for press, ps in zip(presses, places, strict=True):
            off = [(p.score, press.phone_time - p.clock - offset) for p in ps]
            totals[i] += max(
                (s - 4 * d**2 for s, d in off if abs(d) <= CLOCK_SECONDS + 0.1),
                default=0.0,
            )
    camera = float(tries[np.argmax(totals)])
    # Another clock almost as good: somebody pressed twice and one tune was heard.
    others = totals[np.abs(tries - camera) > 2 * CLOCK_SECONDS]
    if len(others) and totals.max() - others.max() < MARGIN_DB:
        return [None] * len(presses)

    def agrees(press: Press, place: _Place) -> bool:
        return abs(press.phone_time - place.clock - camera) <= 2 * CLOCK_SECONDS

    found: list[_Place | None] = []
    for i, (press, ps) in enumerate(zip(presses, places, strict=True)):
        fitting = sorted(
            (p for p in ps if agrees(press, p)), key=lambda p: p.score, reverse=True
        )
        certain = bool(fitting) and (
            len(fitting) == 1 or fitting[0].score - fitting[1].score >= MARGIN_DB
        )
        # Somebody else's press of the same tune could be this one just as well.
        certain = certain and not any(
            other.tune == press.tune and agrees(other, fitting[0])
            for j, other in enumerate(presses)
            if j != i
        )
        found.append(fitting[0] if certain else None)
    return _own_notes(presses, found)


def _own_notes(
    presses: Sequence[Press], found: list[_Place | None]
) -> list[_Place | None]:
    """Drop a tune pieced together from other people's notes: one note must be its own."""

    def notes(i: int) -> list[tuple[int, float]]:
        place = found[i]
        if place is None:
            return []
        tune = presses[i].tune
        return [(n, place.start + k * NOTE_SECONDS) for k, n in enumerate(tune)]

    result = list(found)
    for i, press in enumerate(presses):
        others = [
            note
            for j, other in enumerate(presses)
            if j != i and other.tune != press.tune
            for note in notes(j)
        ]
        mine = notes(i)
        if mine and all(
            any(n == m and abs(t - u) < SOUNDING_SECONDS for m, u in others)
            for n, t in mine
        ):
            result[i] = None
    return result


def find_tunes(
    levels: ToneLevels,
    presses: Sequence[Press],
    camera_clock: Callable[[float], float | None],
    window: float,
) -> list[float | None]:
    """Where each press's tune starts, in seconds into the sound; None: not certain.

    ``camera_clock`` turns a place in the sound into the camera's time of day in
    seconds (None: between two recordings). ``window``: how far that clock may be
    from the phones'."""
    found: list[_Place | None] = [None] * len(presses)
    known: np.ndarray | None = None
    for _ in range(_LOOKS):
        places = _places(levels, presses, camera_clock, window, known)
        # What is certain stays; the rest is looked for again without those notes.
        places = [
            [replace(f, score=4 * _HIGHEST)] if f else ps
            for f, ps in zip(found, places, strict=True)
        ]
        now = _decide(presses, places)
        now = [f or n for f, n in zip(found, now, strict=True)]
        if all(now) or now == found:
            found = now
            break
        found = now
        known = np.zeros(levels.power.shape, bool)
        for press, place in zip(presses, found, strict=True):
            if place is None:
                continue
            for i, pitch in enumerate(press.tune):
                hop = round((place.start + i * NOTE_SECONDS) / HOP)
                known[max(0, hop - 5) : max(0, hop + _STEP - 5), pitch] = True
    return [place.start if place else None for place in found]


def tune_sound(tune: Tune, rate: int = RATE) -> np.ndarray:
    """The tune as a phone plays it, loudest value 1 (for tests and trying things out)."""
    t = np.arange(round(SOUNDING_SECONDS * rate)) / rate
    fade = np.sin(np.minimum(1, np.minimum(t, t[-1] - t) / 0.015) * np.pi / 2) ** 2
    sound = np.zeros(round(NOTES * NOTE_SECONDS * rate))
    for i, pitch in enumerate(tune):
        at = round(i * NOTE_SECONDS * rate)
        sound[at : at + len(t)] = fade * np.sin(2 * np.pi * _FREQUENCIES[pitch] * t)
    return sound
