"""Two-stage search from saved finds: the Hare looks at the whole field, Detector B only at some tiles.
Written 2026-12-25, before any row was counted. No video is decoded and no model runs.

Why this can be counted without a new search: Detector B takes one tile at a time, so "Detector B on some
tiles" is its saved whole-field finds with the finds of the other tiles struck.

Ways, each written as a finds file that `clip_path --finds` reads ({"frames": {frame: [[x, y, score, d]]}}):
  b              every tile (the comparison)
  b-hareK        the tiles that hold one of the Hare's best K finds at the same look
  b-hareK-prev   the same, plus the tile of Detector B's best kept find at the look before ("where the ball
                 is expected"; the real path is chosen afterwards, so this stands in for it)
  b-prevK        only the tiles of Detector B's own best K kept finds at the look before, and every tile when
                 the look before kept nothing. Shows what the Hare adds.

  b-hareK-still        (--still, 2026-12-25, after Lakefront 06.07; rule in EXPERIMENTS.md, "finds that stand still
                 take no place") as b-hareK-prev, but the best K are taken from the Hare's finds that move. A find
                 stands still if the Hare had one within STAND_PX of it at STAND_SHARE or more of the looks of the
                 STAND_S before. Detector B looks once at the tile of a new standing spot, and what it finds at the spot is
                 carried on, moved along with the Hare's find. It looks again if its tile is looked at anyway (for a moving
                 find or the last find), or if the Hare's score there differs by STAND_CHANGE or more from the score at the last
                 look. A spot unseen for STAND_S is forgotten. Where the last answer was a find and Detector B now finds nothing,
                 nothing is carried and it looks again at the next look; two in a row make the answer "nothing".
                 There are two last finds: the best kept one that moves and the best at a standing spot, so that a
                 spare ball does not take the moving ball's place. A spot that no tile holds has the answer "nothing".
  b-hareK-still-clock  the same, and every spot again after CLOCK_S. Information only.

The rule for a way against `b`, fixed before counting (the paths come from the release's chooser, run by
the Hare session on these files; --verdict reads its rows):
  1. all marks: at most 2 points fewer right, and the lower end of the 95% interval by passage not below
     -4 points;
  2. near and far apart: neither side alone more than 4 points down;
  3. no new stretch off the ball longer than 5 s (one that overlaps no such stretch of `b`);
  4. the whole search (the Hare's look, players and tiles) takes at most 5 hours a game on the customer
     laptop, which is 1.33 s a look at every 8 frames. Changed 2026-12-25 before any row was counted, at
     the Hare session's request: "at most 8 tiles a look" had left no time for the Hare's own look.
     A pass on rule 4 counts only once the Hare's look is timed on that laptop. Until then the verdict
     names what it assumed (--hare-look-s, --players-every) and also prints the hours as timed so far.
     The paths are chosen with players at every look; players at every 4th look needs its own check on
     marks before a pass that assumes it counts.
The distance to the release at every 4 frames is printed beside each way if the rows have it: a pass
compares with Detector B at every 8, which is itself behind the release.
Lakefront 06.07 is the Hare's best case (it trained there). A pass there has to hold again on clips the
Hare did not train on before anything is built.

What the count cannot know, and reports as far as it can:
  - a kept find in the overlap of a kept and a struck tile may have come from the struck one;
  - the saved list is cut after merging tiles (20 in the product, 12 for the chooser), so with tiles struck
    lower finds of the kept tiles would move up. Looks whose saved list is full are counted.

Hours of search on the customer laptop: looks a game x (tiles x --tile-s + --players-s / players-every +
the Hare's look) / 3600. The film comes on top. 0.165 s a tile and 0.85 s for players were measured
2026-12-25 on an i7-1270P with Iris Xe (60 tiles 9.87 s). The Hare's look there: 1.0 to 1.4 s with crops on
six practice games (processor only, 12-23/24, the Hare session's figures); 0.6 s with wide strips on one
made-up picture; DirectML never timed. So tiles.csv gives the hours for several values.

  With --mixed (2026-12-25, for a PC without a strong graphics chip; rule in EXPERIMENTS.md, "the hare at every look") the Hare's own
  finds go to the chooser too:
  b-hare-mixK    the Hare's finds, but in the tiles Detector B looked at only Detector B's. At most K tiles: that of the best kept
                 find of the look before, then those of the Hare's best finds. mix0 is the Hare alone.
  b-hare-mixKm   (--score-map, 2026-12-26) the same with the Hare's scores read on Detector B's scale (score_map.py)
  b-hare-mix0X   (--other=X=FILES, 2026-12-26) mix0 on another form of the Hare's finds: r and rs scored again (rescore.py), -150 and -100 kept only up to so many
                 px beyond the outline (narrow_finds.py). With --asked also b-hare-hX, b-hare-h with the Hare's places from these files
  b-hare-mix0-24, b-hare-mix0rs24  (--longer, 2026-12-26) the same with 24 finds a look for the chooser (clip_path --top 24)
  b-hare-cropsK  beyond y 1000 the Hare's finds; nearer than that Detector B's, if one of the Hare's best K near finds is within CROP_PX
                 of them: Detector B on small crops around these. It says what whole tiles gave there, so it is the most crops can give.
                 Counted as tiles with four crops in one, an estimate.
  b-hare-near    beyond y 1000 the Hare's finds, nearer Detector B's from every tile: the most any crops can give.
  b-hare-both    nearer than y 1000 Detector B's finds, beyond it both finders' (clip_path.together). Needs every tile.

  With --watch (2026-12-25; rule in EXPERIMENTS.md, "the hare around a few candidates") the Hare searches only around its best K
  candidates (watch.py), and Detector B looks at every tile when the watch asks for the whole field; its finds stand in for the
  Hare's at that look:
  b-hare-wKa     asks at the start, without a candidate, and when the best one is weak for half a second
  b-hare-wKb     also when the best one lies still and no player is within LONELY_M (follow_first)
  b-hare-wKc     also when no player is within LONELY_M of it at all, and when the best one jumps
                 (b and c are replays of their own, not a with looks added: what --called takes as "added" for them drifts from
                 that; to be mended before either is counted again)
  b-hare-wKd     as a, and after the path is chosen Detector B looks where that path is in doubt (watch.doubts), and the path is
                 chosen again (clip_path --ask); b-hare-mix0d the same after the Hare alone over the whole field. These two have no
                 finds file here: --passes adds their rows once the paths are there, from each path's receipt.
  b-hare-wKd3    as d, but with three looks side by side for each doubt, so that the chooser can link them; also b-hare-mix0d3
  b-hare-w1e     one candidate followed forwards and once more backwards from the end; where the two are more than WIDTHS ball widths
                 apart for half a second or more, Detector B looks at the middle of it. The chooser gets both followers' finds and
                 Detector B's. b-hare-w1e3 with three looks side by side
  b-hare-f       (2026-12-26) one candidate, and at every look Detector B sees one tile around it; when it finds nothing at the candidate at
                 more than 3 of 5 looks, it is asked for the whole field and its best find is the new candidate (watch.checked)
  b-follow-g     the same without the Hare: Detector B's one tile follows its own last find. It shows what the Hare adds.
  b-hare-mix0p   (2026-12-26) the Hare alone over the whole field, then Detector B sees one tile on the chosen path at every look, only its finds
                 count there, and the path is chosen again; three rounds at most. Where it still does not see the path for a second it
                 is asked for the whole field, once (clip_path --check; rule in EXPERIMENTS.md, "Detector B checks the finished path").
                 For its found-out stretches the looks it refused of the first path take the place of the added looks.
  b-hare-mix0v   as mix0p, but in a tile Detector B says yes or no: a find of the Hare that it also sees keeps the Hare's score, because the scores
                 of the two are not on one scale (clip_path --check-keeps-scores)
  b-hare-h       (--asked, 2026-12-26; rule in EXPERIMENTS.md, "the Hare points only when Detector B's one tile has no sure find") Detector B
                 sees the tile of its last place; without a find of SURE_FIND in it the Hare searches the whole field at that look and
                 Detector B also sees the tiles of its best ASK_PLACES finds. The chooser gets Detector B's finds alone. asked.json then
                 says at which looks the Hare searched and where the last place was, and --called with --strong how long it was held on a
                 wrong object and at how many of these holds the Hare was never asked (``holds``).
  In d, d3, e and e3 every find of a look over the whole field that the path does not go through starts a follower, backwards and
  forwards, and the path is chosen again (clip_path --repair). The Hare alone (mix0) saw everything already and needs none.
  tiles.csv then also has the share of a whole-field look the Hare searched, Detector B's passes for 1,000 looks, what asked for
  them, how often a candidate lay apart from the best one, and the hours of all parts (all_hours).
  --passes writes tiles.csv anew for all chosen paths, with the players at the step their receipts name.
  --called then says, by the marks, in how many of the stretches on a wrong object Detector B's look came within 2 s
  (follow_first.noticing), all by the marks in play only, for the best candidate, which is what the watch can know, and for the path chosen afterwards; how often
  the ball lay in no crop the Hare searched; and at how many of the places where a finished path rested (--rests) a look came
  during the rest. For every way, also those of --mixed (--marks): at how many marks in play some find the chooser was given lies
  within WIDTHS ball widths, the most any chooser can reach, and the longest run of marks where none does; and in how many stretches
  on a wrong object of the path without the extra looks (BASE) the way's path is on the ball within 2 s after such a look, with the
  laptop seconds spent for each. For the stretches of SURE_S or more also: the share of all their looks that is right in the way's path,
  found out or not (read this first); found out (a look that this way added falls into it, after its first look and a second or more before its
  end: one the first path already had did not find it out, and a later one is too late); corrected for the rest (the way's path is on the ball at every look from the first such look to the
  end), and the share of the time before it that ends up on the ball. A way without another path to compare with has none of these.
  --ceiling (with --b, --hare and --field) says at how many marks in play the ball lies in one of the tiles of mix1 to mix3, and how many
  would be right if every mark that is not in the path of mix0 were put right where a finder has the ball within SEEN_PX.
  With --strong (the strong PC's chosen path) the same words against that path over the whole of play, and how long each way is apart from
  it; strong_path.py says what they mean and puts the games together.

Usage:
  python -m training.experiments.hare.two_stage_finds --b B.json --hare HARE.json --field field_polygon.json \
      --size 7680 2160 --every 8 --top 3 6 12 --marks MARKS.csv --out DIR
  python -m training.experiments.hare.two_stage_finds --verdict MARKS.csv STRETCHES.csv --tiles DIR/tiles.csv
  python -m training.experiments.hare.two_stage_finds --selftest
With --still the ways are b, b-hareK-still and b-hareK-still-clock. With --in-play the verdict judges the marks in play and
prints all marks beside them; the hours are then reported and decide nothing.
"""

import argparse
import collections
import csv
import json
from pathlib import Path

import numpy as np

from training.experiments.hare.lakefront_table import pair, passages

# as video_grouper/inference/detr_detector.py on main 7d8de922
TILE, TILE_OVERLAP, BAND_ABOVE, BAND_BELOW, BAND_SIDE = 560, 64, 160, 60, 40
TOP = 12  # finds a look hands to the chooser, as clip_path.thin
STAND_S, STAND_SHARE, STAND_PX, STAND_CHANGE, CLOCK_S = 4.0, 0.8, 24.0, 0.15, 10.0
NEAR_Y, CROP_PX, CROPS_A_TILE = 1000.0, 128.0, 4  # in a picture 2160 px high
WATCHED, STEPS = (1, 2, 5, 12), {"a": (), "b": ("still",), "c": ("still", "lonely", "jump")}  # fmt: skip
# the way whose path is compared with, to say what the further looks of a way corrected
BASE = {f"b-hare-w{k}{s}": f"b-hare-w{k}a" for k in WATCHED for s in ("b", "c", "d", "d3")}  # fmt: skip
BASE |= {f"b-hare-w1{s}": "b-hare-w1a" for s in ("e", "e3")}
BASE |= {"b-hare-f": "b-hare-w1a", "b-follow-g": "b-hare-w1a"}
BASE |= {"b-hare-window8d": "b-hare-window8"}  # followed live (run_every_frame.ps1)
MAPPED = tuple(
    f"b-hare-mix{k}" for k in range(4)
)  # each also with an m, the Hare's scores read through a map
BASE |= {f"b-hare-mix0{s}": "b-hare-mix0" for s in ("d", "d3", "p", "v")}
SURE_FIND, ASK_PLACES = (
    0.4,
    2,
)  # b-hare-h: below this in its tile the Hare is asked, for so many places
NARROWER = (
    "-150",
    "-100",
    "-50",
)  # the Hare's finds farther beyond the outline dropped
PRICED = "-8c12"  # the share of finds of its score that are the ball as a find's score (price_finds.py)
OTHERS = ("r", "rs", *NARROWER, PRICED)
# finds in another order: b-hareKs-prev points at the best K of it, b-hareKs-prev-150 at those not farther beside the field, and
# the ways with SECOND at the best of an order made from every second look alone
ORDERED = {"s": "", "s-150": "-150", "s-2nd": "-2nd", "s-4th": "-4th"}
# Detector B's last place is kept until a new find; with c its tile is centred on it
KEEP = ("-keep", "-keepc")
BASE |= {f"b-hare-mix0{x}": "b-hare-mix0" for x in OTHERS} | {f"{w}m": w for w in MAPPED}  # fmt: skip
BASE |= {f"b-hare-h{x}": "b-hare-h" for x in OTHERS}
BASE |= {f"b-hare6-prev{x}": "b-hare6-prev" for x in NARROWER}
SECOND = "-2nd"  # the Hare at every second look, Detector B alone at the looks between
FOURTH = "-4th"  # the same with the Hare at every fourth
RARER = {SECOND: 2, FOURTH: 4}
LOST = "-lost"  # and at a look between if the look before had no find of Detector B in its tiles
KEPT_UP_TO = 3  # the forms of KEEP are made for the best 1 to 3 finds
POINTERS = tuple(f"b-hare{k}s-prev" for k in (1, 2, 3, 6))
RAW = tuple(
    w.replace("s-", "-") for w in POINTERS
)  # in the order of the Hare's own scores
KEEPERS = {f"b-hare{k}{s}-prev{x}": f"b-hare{k}{s}-prev" for k in range(1, KEPT_UP_TO + 1) for s in ("s", "") for x in KEEP}  # fmt: skip
FIRST = (*POINTERS, *RAW, *KEEPERS)
BASE |= KEEPERS | {f"{w}{x}": w for w in FIRST for x in RARER}
BASE |= {f"b-hare{k}s-prev-keepc{SECOND}{LOST}": f"b-hare{k}s-prev-keepc{SECOND}" for k in range(1, KEPT_UP_TO + 1)}  # fmt: skip
BASE |= {
    f"b-hare-mix0{x}": "b-hare-mix0" for x in RARER
}  # the Hare alone, at these looks only
BASE |= {w: w.replace("s-", "-") for w in POINTERS} | {f"{w}-150": w for w in POINTERS}  # fmt: skip
LONG, LONGER = 24, {"rs24": "rs", "-24": ""}  # more finds a look, of which form
BASE |= {f"b-hare-mix0{x}": f"b-hare-mix0{of}" for x, of in LONGER.items()}
TWICE = "-twice"  # the path of these is chosen again with a tile between two looks
BASE |= {f"{w}{TWICE}": w for w in ("b-hare-h", *FIRST, *(f"{w}-150" for w in POINTERS), *(f"{w}{SECOND}" for w in FIRST))}  # fmt: skip
# the same way without a search for players: nothing is charged for lying far from them, and the camera has none to turn to
NO_PLAYERS = "-noplayers"
BASE |= {f"{w}{NO_PLAYERS}": w for w in (*FIRST, *(w for w in BASE if w.endswith(TWICE)))}  # fmt: skip
# where the pointer has no position it takes the one of the Hare's own path, mix0, from the two finished paths
FILL = "-fill"
FILLED = (
    *POINTERS[:3],
    "b-hare1s-prev-keepc-2nd",
    "b-hare2s-prev-keepc-2nd",
    "b-hare2s-prev-keepc-4th",
)
BASE |= {f"{w}{FILL}": w for w in FILLED}
# the same path, but in its gaps the camera is given the straight line over them, or the point halfway from it to the players
AIMED = ("-line", "-mid")
BASE |= {f"b-hare1s-prev-keepc{x}": "b-hare1s-prev-keepc" for x in AIMED}
BASE[f"b-hare1s-prev-keepc{NO_PLAYERS}-line"] = f"b-hare1s-prev-keepc{NO_PLAYERS}"
# a weak find must be confirmed before the path takes it up; with -kept also before Detector B's kept place moves to it
# and with -field-kept finds outside the outline must be confirmed wherever they stand
WARY, WARY_KEPT, WARY_FIELD = "-wary", "-wary-kept", "-wary-field-kept"
BASE |= {f"b-hare1s-prev-keepc{x}": "b-hare1s-prev-keepc" for x in (WARY, WARY_KEPT, WARY_FIELD)}  # fmt: skip
# a way that keeps no place has only the choosing of the last one: its finds stay as they are
WARY_CHOICE = "-wary-field"
BASE |= {f"b-hare{k}s-prev{WARY_CHOICE}": f"b-hare{k}s-prev" for k in (1, 2, 3)}
# and its gaps, those of the finds it did not take up among them, filled from the Hare's own path, which is chosen as ever
BASE[f"b-hare1s-prev{WARY_CHOICE}{FILL}"] = f"b-hare1s-prev{WARY_CHOICE}"
# the last of these without a search for players and the camera on the line, and with the Hare at every second look or once the ball is lost
REMEDY = f"b-hare1s-prev-keepc{WARY_FIELD}"
BASE |= {f"{REMEDY}{NO_PLAYERS}": REMEDY, f"{REMEDY}{NO_PLAYERS}-line": f"{REMEDY}{NO_PLAYERS}", f"{REMEDY}{SECOND}{LOST}": REMEDY}  # fmt: skip
SEEN_PX = 60.0  # as near as the strong path is read (strong_path.APART_PX)
LISTED_S = 5.0  # a hold this long is listed with its time
SURE_S = 2.0  # a stretch on a wrong object this long has to be found out
# Seconds on an i7-1270P with its built-in graphics chip, each measured alone, never beside a model on the same chip: a frame of
# film with shake correction; decoding a frame that is used (with conversion) and one that is only read past; the path for 8 frames;
# one search for players; a tile of Detector B; one of the Hare's crops in batches of 8 (281 crops in 1.00 s). A crop on its own was
# never timed there; on an RTX 4070 it takes 2.1 times as long as in a batch.
FILM_S, USED_S, PASSED_S, PATH_S, PLAYERS_S = 0.041, 0.018, 0.0054, 0.09, 0.85
TILE_S, CROP_S, CROP_ALONE = 0.165, 1.00 / 281, 2.1
PICTURES = 3  # the Hare sees the frame and those two before and after it
# One look read once more, long after its time: the camera writes a whole picture every 2 s at the most, so up to 40 frames are read past.
ASKED_S = USED_S + 40 * PASSED_S
AGAIN_S = (
    PICTURES * USED_S + (8 - PICTURES) * PASSED_S
)  # one look's 8 frames decoded once more
WIDTHS = 3.0
SAVED_FULL = (12, 20)  # lengths at which a saved list was probably cut


def field_band_rect(polygon, w, h):
    p = np.asarray(polygon, float)
    return (
        max(0, int(p[:, 0].min()) - BAND_SIDE),
        max(0, int(p[:, 1].min()) - BAND_ABOVE),
        min(w, int(p[:, 0].max()) + BAND_SIDE),
        min(h, int(p[:, 1].max()) + BAND_BELOW),
    )


def tile_origins(rect, tile=TILE, overlap=TILE_OVERLAP):
    x0, y0, x1, y1 = rect
    xs = list(range(x0, max(x0 + 1, x1 - tile + 1), tile - overlap)) or [x0]
    if xs[-1] + tile < x1:
        xs.append(max(x0, x1 - tile))
    ys = list(range(y0, max(y0 + 1, y1 - tile + 1), tile - overlap)) or [y0]
    if ys[-1] + tile < y1:
        ys.append(max(y0, y1 - tile))
    return [(x, y) for y in ys for x in xs]


def read_rows(path):
    """{frame: [[x, y, score, d]]} in source pixels, from the three formats clip_path.read_rows takes."""
    d = json.loads(Path(path).read_bytes())
    if "samples" in d:
        w, h = d["source_size"]
        frames, balls = (
            [s["native_frame"] for s in d["samples"]],
            [s["ball_candidates"] for s in d["samples"]],
        )
    elif "balls" in d:
        w, h = d["width"], d["height"]
        frames, balls = d["frames"], d["balls"]
    else:
        return {int(k): [list(f) for f in v] for k, v in d["frames"].items()}
    return {
        int(t): [[b[0] * w, b[1] * h, b[2], b[3] * h] for b in rows]
        for t, rows in zip(frames, balls, strict=True)
    }


def join(paths):
    out = {}
    for p in paths:
        rows = read_rows(p)
        if out.keys() & rows.keys():
            raise SystemExit(f"refused: {p} covers frames another file has")
        out |= rows
    return out


class Grid:
    def __init__(self, rect):
        self.origins = np.array(tile_origins(rect), float)
        self.centres = self.origins + TILE / 2

    def __len__(self):
        return len(self.origins)

    def holding(self, x, y, how="nearest"):
        """Tiles that hold a point: the one whose centre is nearest, or every tile it lies in."""
        inside = np.flatnonzero(self.inside(x, y))
        if how == "all" or len(inside) == 0:
            return set(inside.tolist())
        d = np.abs(self.centres[inside] - (x, y)).max(axis=1)
        return {int(inside[d.argmin()])}

    def inside(self, x, y):
        o = self.origins
        return (
            (o[:, 0] <= x)
            & (x < o[:, 0] + TILE)
            & (o[:, 1] <= y)
            & (y < o[:, 1] + TILE)
        )


def best(rows, k):
    return sorted(rows, key=lambda r: -r[2])[:k]


def strike(grid, rows, tiles):
    """The finds of the kept tiles, and how many of them also lie in a struck one. Tiles overlap, and the saved finds do not say which
    tile made them: a find belongs to the tile whose centre is nearest."""
    kept, doubtful = [], 0
    for f in rows:
        if grid.holding(f[0], f[1]) & tiles:
            kept.append(f)
            doubtful += bool(grid.holding(f[0], f[1], "all") - tiles)
    return kept, doubtful


def begins(looks) -> set[int]:
    """The first look of each half: a half begins where two looks are farther apart than usual."""
    step = min(np.diff(looks), default=0)
    return {t for t, last in zip(looks, [None, *looks], strict=False) if last is None or t - last > step}  # fmt: skip


def ways(top):
    out = ["b"]
    for k in top:
        out += [f"b-hare{k}", f"b-hare{k}-prev", f"b-prev{k}"]
    return out


def run(grid, b, hare, looks, top, hold, expect_floor):
    """{way: ({frame: kept finds}, [tiles per look], kept finds, doubtful finds)}."""
    every_tile = set(range(len(grid)))
    out = {w: ({}, [], 0, 0) for w in ways(top)}
    first = begins(looks)
    for t in looks:
        if t in first:
            before = {w: [] for w in out}  # kept finds of the look before
        rows, hrows = b.get(t, []), hare.get(t, [])
        for w in out:
            if w == "b":
                tiles = every_tile
            else:
                kind, k = (w.split("-")[1][:4], int(w.split("-")[1][4:]))
                expected = [
                    f
                    for f in best(before[w], k if kind == "prev" else 1)
                    if f[2] >= expect_floor
                ]
                tiles = set()
                if kind == "hare":
                    for f in best(hrows, k):
                        tiles |= grid.holding(f[0], f[1], hold)
                if kind == "prev" or w.endswith("-prev"):
                    for f in expected:
                        tiles |= grid.holding(f[0], f[1], hold)
                if kind == "prev" and not expected:
                    tiles = every_tile
            kept, doubtful = strike(grid, rows, tiles)
            frames, counts, n, d = out[w]
            frames[t] = best(kept, TOP)
            counts.append(len(tiles))
            out[w] = (frames, counts, n + len(kept), d + doubtful)
            before[w] = kept
    return out


def finds_of(way: str) -> str:
    """The way whose finds the path of ``way`` was chosen from: its own without these endings, else its base's."""
    own = way
    for ending in (*AIMED, FILL, NO_PLAYERS, TWICE, WARY, WARY_CHOICE):
        own = own.removesuffix(ending)
    return own if own != way else BASE.get(way, "")


def filled_from(way: str) -> str:
    """The path that fills the pointer ``way``: the Hare alone at the looks this way itself gives it, so that filling asks no more of it."""
    return "b-hare-mix0" + next((x for x in RARER if way.removesuffix(FILL).endswith(x)), "")  # fmt: skip


def every_nth(looks, nth: int) -> list[int]:
    """The first look of each half and every ``nth`` after it. A half begins where two looks are farther apart than usual."""
    first, out, n = begins(looks), [], 0
    for t in looks:
        n = 0 if t in first else n + 1
        if n % nth == 0:
            out.append(t)
    return out


def run_keep(grid, b, hare, looks, k: int, hold, expect_floor, centred: bool, spare=None, searched=None) -> tuple:  # fmt: skip
    """``b-hareK-prev`` as ``run`` gives it, but Detector B's last place, its best kept find of ``expect_floor`` or more, is kept until
    a new one replaces it or the half ends. ``centred``: a square as large as a tile with that place in its middle, one more tile at
    every look, in place of the tile of the grid. ``spare``: the Hare's finds at the looks between its own; it searches there too if
    Detector B had no such find at the look before. ``searched`` takes in those looks."""
    frames, counts, kept_n, doubt_n, first, last = {}, [], 0, 0, begins(looks), None
    lost = False
    for t in looks:
        last = None if t in first else last
        tiles: set = set()
        points = hare.get(t, [])
        if lost and spare and t in spare and t not in first:
            points = spare[t]
            searched.append(t)
        for f in best(points, k) + ([last] if last and not centred else []):
            tiles |= grid.holding(f[0], f[1], hold)
        kept, doubtful = strike(grid, b.get(t, []), tiles)
        square = last if centred else None
        if square:
            kept += [f for f in b.get(t, []) if f not in kept and max(abs(f[0] - square[0]), abs(f[1] - square[1])) <= TILE / 2]  # fmt: skip
        frames[t] = best(kept, TOP)
        counts.append(len(tiles) + bool(square))
        kept_n, doubt_n = kept_n + len(kept), doubt_n + doubtful
        top = [f for f in best(kept, 1) if f[2] >= expect_floor]
        last, lost = (top[0], False) if top else (last, True)
    return frames, counts, kept_n, doubt_n


def run_wary(grid, b, hare, looks, k: int, hold, expect_floor, did=None, field=None, spare=None, searched=None) -> tuple:  # fmt: skip
    """``run_keep`` centred, but the kept place moves at once only to a find of ``WEAK`` or more, or to one inside the kept tile. A weaker
    one elsewhere is the candidate: for ``LOOKS_ON`` looks Detector B looks at a tile on it too, and once it is found there at ``SEEN_AGAIN``
    of them, at one or more within ``SAME_PX`` of one of the Hare's best ``TOP``, the kept place moves to it. ``hare`` in the order that points.
    ``field``, the outline and the size of the picture: a find outside it under ``CLEAR`` moves the place only as a candidate that has moved
    by more than the width of the ball, and has no tile of its own if it was first seen in the kept one.
    ``spare`` and ``searched`` as in ``run_keep``: only what the Hare found at a look it made can confirm."""
    from training.experiments.hare.clip_path import (  # noqa: PLC0415
        CLEAR,
        LOOKS_ON,
        SAME_PX,
        SEEN_AGAIN,
        WEAK,
        widths_outside,
    )

    beyond: dict[tuple, float] = {}
    if field:
        every = list({(f[0], f[1]) for t in looks for f in b.get(t, []) if f[2] >= expect_floor})  # fmt: skip
        beyond = dict(zip(every, widths_outside(every, *field).tolist(), strict=True))

    def outside(f) -> float:
        return beyond.get((f[0], f[1]), 0.0)

    def inside(f, place):
        return bool(place) and max(abs(f[0] - place[0]), abs(f[1] - place[1])) <= TILE / 2  # fmt: skip

    def met(f, points):
        return any(np.hypot(h[0] - f[0], h[1] - f[1]) <= SAME_PX for h in best(points, TOP))  # fmt: skip

    frames, counts, kept_n, doubt_n, first = {}, [], 0, 0, begins(looks)
    did = {} if did is None else did
    did.update(dict.fromkeys(("waits", "confirmed", "dropped", "moved within the tile by a weak find", "of them without the Hare"), 0))  # fmt: skip
    did |= {"held back in the tile, outside the outline": 0} if field else {}
    last = wait = None
    lost = False
    for t in looks:
        if t in first:
            last = wait = None
        tiles: set = set()
        points = hare.get(t, [])
        if lost and spare and t in spare and t not in first:
            points = spare[t]
            searched.append(t)
        for f in best(points, k):
            tiles |= grid.holding(f[0], f[1], hold)
        rows = b.get(t, [])
        kept, doubtful = strike(grid, rows, tiles)
        squares = [p for p in (last, wait and wait["own tile"] and wait["place"]) if p]  # fmt: skip
        kept += [f for f in rows if f not in kept and any(inside(f, p) for p in squares)]  # fmt: skip
        frames[t] = best(kept, TOP)
        counts.append(len(tiles) + len(squares))
        kept_n, doubt_n = kept_n + len(kept), doubt_n + doubtful
        sure = best([f for f in kept if f[2] >= expect_floor], len(kept))
        lost = not sure
        if clear := [f for f in sure if f[2] >= (CLEAR if outside(f) else WEAK)]:
            last, wait = clear[0], None
            continue
        near = [f for f in sure if inside(f, last) and not outside(f)]
        waited, top = wait is not None, None
        if sure and (outside(sure[0]) or not inside(sure[0], last)):
            top = sure[0]
            own_tile = not inside(top, last)
            if not own_tile:
                did["held back in the tile, outside the outline"] += 1
        if near:
            last = near[0]
            did["moved within the tile by a weak find"] += 1
            did["of them without the Hare"] += not met(last, points)
        if wait:
            wait["looks"] += 1
            if here := [f for f in sure if inside(f, wait["place"])]:
                wait["place"], wait["found"] = here[0], wait["found"] + 1
                wait["met"] |= met(here[0], points)
            was = wait["first"]
            far = outside(was) or outside(wait["place"])
            moved = not far or np.hypot(wait["place"][0] - was[0], wait["place"][1] - was[1]) > far  # fmt: skip
            if wait["found"] >= SEEN_AGAIN and wait["met"] and moved:
                last, wait = wait["place"], None
                did["confirmed"] += 1
            elif wait["looks"] == LOOKS_ON:
                wait = None
                did["dropped"] += 1
        if top and not waited:
            wait = {"place": top, "first": top, "own tile": own_tile, "looks": 0, "found": 0, "met": False}  # fmt: skip
            did["waits"] += 1
    return frames, counts, kept_n, doubt_n


def run_asked(grid, b, hare, looks, hold, expect_floor) -> tuple[tuple, dict]:
    """``b-hare-h`` as ``run`` gives a way, and what it did: the first looks of the halves (every tile), the looks at which the Hare
    searched, and the last place after each look."""
    step = min(np.diff(looks))
    frames, counts, kept_n, doubt_n = {}, [], 0, 0
    did: dict = {"first": [], "asked": [], "place": {}}
    last = before = None
    for t in looks:
        rows = b.get(t, [])
        if before is None or t - before > step:  # a half begins
            tiles, last = set(range(len(grid))), None
            did["first"].append(t)
        else:
            tiles = grid.holding(*last, hold) if last else set()
            if not any(f[2] >= SURE_FIND for f in strike(grid, rows, tiles)[0]):
                did["asked"].append(t)
                for f in best(hare.get(t, []), ASK_PLACES):
                    tiles = tiles | grid.holding(f[0], f[1], hold)
        before = t
        kept, doubtful = strike(grid, rows, tiles)
        top = [f for f in best(kept, 1) if f[2] >= expect_floor]
        last = tuple(top[0][:2]) if top else last
        if last:
            did["place"][t] = list(last)
        frames[t] = best(kept, TOP)
        counts.append(len(tiles))
        kept_n, doubt_n = kept_n + len(kept), doubt_n + doubtful
    return (frames, counts, kept_n, doubt_n), did


def other_row(crops: int) -> dict:
    """The same columns for ``b-hare-mix0X``: the whole field at every look, with the crops its files name."""
    return asked_row({"asked": [0]}, 1, crops) | {"asked_by": ""}


def asked_row(did: dict, looks: int, crops: int) -> dict:
    """The columns of ``--watch`` in tiles.csv for ``b-hare-h``: the Hare searches the whole field or not at all."""
    share = len(did["asked"]) / looks
    return {
        "hare_share": round(share, 4),
        "b_passes_per_1000_looks": "",  # --passes fills it
        "candidates_apart_share": 0.0,
        "asked_by": f"no-sure-find:{len(did['asked'])}",
        "crops": round(share * crops, 1),
        "crops_least": round(share * crops, 1),
        "again": 0,
        "asked_later": 0,
    }


def gone(game: dict, first: dict, final: dict, strong: dict) -> dict:
    """The runs of looks at which ``first`` is on the ball, by the marks, or with the strong path, and ``final`` has no position."""
    from training.experiments.hare.follow_first import on_ball  # noqa: PLC0415
    from training.experiments.hare.strong_path import apart  # noqa: PLC0415

    looks = sorted(t for t in game["looks"] if any(p <= t < q for p, q in game["play"]))
    step, with_it = min(np.diff(looks)), apart(first, strong, looks)
    lost = {
        "by the marks": [t for t in looks if t in first and t not in final and on_ball(game, first, t)],
        "with the strong path": [t for t in looks if t not in final and with_it.get(t) == ""],
    }  # fmt: skip
    out = {}
    for name, at in lost.items():
        runs: list[list[int]] = []
        for t in at:
            if not runs or t - runs[-1][-1] != step:
                runs.append([])
            runs[-1].append(t)
        runs.sort(key=len, reverse=True)
        out[name] = {
            "looks": len(at),
            "runs": len(runs),
            "longest: first frame, seconds": [[r[0], round((r[-1] - r[0] + step) / game["fps"], 1)] for r in runs[:10]],
        }  # fmt: skip
    return out


def off_the_ball(game: dict, marks: list[dict], way: str) -> dict:
    """What the path of ``way`` lies on at the marks where it has a position and is not right (``wrong_best.lies_on``)."""
    from training.experiments.hare.wrong_best import LATE, lies_on  # noqa: PLC0415

    seen = np.array(sorted(game["people"]))
    outline = np.asarray(game["polygon"], np.float32)
    out: collections.Counter = collections.Counter()
    for m in marks:
        if m.get(f"{way}_state") in (None, "right") or not m.get(f"{way}_x"):
            continue
        t = int(m["frame"])
        at = int(seen[np.abs(seen - t).argmin()]) if len(seen) else None
        boxes = game["people"][at] if at is not None and abs(at - t) <= LATE else None
        place = [float(m[f"{way}_x"]), float(m[f"{way}_y"])]
        out[lies_on(place, (float(m["ball_x"]), float(m["ball_y"])), boxes, outline)] += 1  # fmt: skip
    return dict(out.most_common())


def holds(game: dict, places: dict, strong: dict, asked=None) -> dict:
    """The stretches of ``SURE_S`` or more in which ``places`` are on a wrong object: against the strong path (``strong_path``; only looks
    with a place count) and by the marks in play (``follow_first.wrong_stretches``). ``asked``: the looks at which the Hare searched; a hold is
    "never asked" if none of them comes after its first look. Those of ``LISTED_S`` or more are listed."""
    from training.experiments.hare.follow_first import wrong_stretches  # noqa: PLC0415
    from training.experiments.hare.strong_path import apart, stretches  # noqa: PLC0415

    looks = sorted(t for t in game["looks"] if any(p <= t < q for p, q in game["play"]))
    here = {t: places[t] for t in looks if t in places}
    state = {t: s if s == "far" else "" for t, s in apart(here, strong, looks).items()}
    by_marks = [r for r in wrong_stretches(game, here) if r[-1] - r[0] >= SURE_S * game["fps"]]  # fmt: skip
    out = {}
    for name, runs in (
        ("against the strong path", stretches(state, looks, game["fps"])),
        ("by the marks", by_marks),
    ):
        seconds = sorted(((r[-1] - r[0]) / game["fps"] for r in runs), reverse=True)
        c = {"holds": len(runs), "seconds in them": round(sum(seconds), 1), "longest, seconds": [round(v, 1) for v in seconds[:5]]}  # fmt: skip
        c["listed: first frame, at second, seconds, looks with the Hare"] = [
            [r[0], round(r[0] / game["fps"], 1), round((r[-1] - r[0]) / game["fps"], 1), None if asked is None else sum(r[0] < t <= r[-1] for t in asked)]
            for r in runs if r[-1] - r[0] >= LISTED_S * game["fps"]
        ]  # fmt: skip
        if asked is not None:
            never = [r for r in runs if not any(r[0] < t <= r[-1] for t in asked)]
            c["never asked"] = len(never)
            c["never asked, seconds"] = round(sum(r[-1] - r[0] for r in never) / game["fps"], 1)  # fmt: skip
            c["never asked, longest"] = round(max((r[-1] - r[0] for r in never), default=0) / game["fps"], 1)  # fmt: skip
        out[name] = c
    return out


def standing(hare, looks, every, fps):
    """{frame: whether each of the Hare's finds stands still}; nothing does before STAND_S have been seen."""
    n = max(1, round(STAND_S * fps / every))
    past, out = collections.deque(maxlen=n), {}
    for t in looks:
        xy = np.array([f[:2] for f in hare.get(t, [])], float).reshape(-1, 2)
        seen = np.zeros(len(xy))
        for old in past:
            if len(xy) and len(old):
                d = np.hypot(*(xy[:, None] - old[None]).transpose(2, 0, 1))
                seen += d.min(axis=1) <= STAND_PX
        out[t] = (seen >= STAND_SHARE * n - 1e-9) & (len(past) == n)
        past.append(xy)
    return out


def at_spot(rows, x, y):
    return [f for f in rows if np.hypot(f[0] - x, f[1] - y) <= STAND_PX]


def run_still(grid, b, hare, looks, k, still, hold, expect_floor, fps, clock):
    """As ``run`` for one way whose standing finds take no place and keep Detector B's last answer."""
    frames, counts, kept_n, doubt_n, before, spots = {}, [], 0, 0, [], []
    after_a_miss = 0  # tiles looked at for that reason alone
    for t in looks:
        rows, hrows = b.get(t, []), hare.get(t, [])
        moving = [f for f, s in zip(hrows, still[t], strict=True) if not s]
        tiles = set()
        for f in best(moving, k):
            tiles |= grid.holding(f[0], f[1], hold)
        for f in before:
            if f[2] >= expect_floor:
                tiles |= grid.holding(f[0], f[1], hold)
        spots = [s for s in spots if (t - s["seen"]) / fps < STAND_S]
        here, missed = [], set()
        for f in best([f for f, s in zip(hrows, still[t], strict=True) if s], None):
            near = [
                (np.hypot(s["x"] - f[0], s["y"] - f[1]), i)
                for i, s in enumerate(spots)
                if not any(s is o for o in here)
            ]
            d, i = min(near, default=(np.inf, -1))
            if d <= STAND_PX:
                spot = spots[i]
            elif any(np.hypot(o["x"] - f[0], o["y"] - f[1]) <= STAND_PX for o in here):
                continue  # a second find of the same thing
            else:
                spot = {"answer": None, "missed": False}
                if not grid.holding(f[0], f[1], hold):
                    spot |= {"answer": [], "looked": t, "looked_score": f[2]}
                spots.append(spot)
            spot |= {"x": f[0], "y": f[1], "score": f[2], "seen": t}
            here.append(spot)
            if (
                spot["answer"] is None
                or abs(f[2] - spot["looked_score"]) >= STAND_CHANGE - 1e-9
                or (clock and (t - spot["looked"]) / fps >= CLOCK_S)
            ):
                tiles |= grid.holding(f[0], f[1], hold)
            elif spot["missed"]:
                missed |= grid.holding(f[0], f[1], hold)
        after_a_miss += len(missed - tiles)
        tiles |= missed
        kept, doubtful = strike(grid, rows, tiles)
        for s in here:
            if grid.holding(s["x"], s["y"], hold) & tiles:
                s |= {"looked": t, "looked_score": s["score"]}
                found = [
                    (f[0] - s["x"], f[1] - s["y"], *f[2:])
                    for f in at_spot(kept, s["x"], s["y"])
                ]
                # one look without a find leaves the question open
                s["missed"] = bool(s["answer"]) and not found and not s["missed"]
                if not s["missed"]:
                    s["answer"] = found
                continue
            for dx, dy, *rest in s["answer"]:
                f = [s["x"] + dx, s["y"] + dy, *rest]
                if not at_spot(kept, f[0], f[1]):
                    kept.append(f)
        frames[t] = best(kept, TOP)
        counts.append(len(tiles))
        kept_n, doubt_n = kept_n + len(kept), doubt_n + doubtful
        at_rest = [f for f in kept if any(at_spot([f], s["x"], s["y"]) for s in here)]
        before = best([f for f in kept if f not in at_rest], 1) + best(at_rest, 1)
    return frames, counts, kept_n, doubt_n, after_a_miss


def run_mixed(grid, b, hare, looks, hold, expect_floor, used=None):
    """As ``run``, for the ways that hand the Hare's own finds to the chooser as well. ``used`` takes in the tiles: {way: {look: tiles}}."""
    from training.experiments.hare.clip_path import together  # noqa: PLC0415

    near_tiles = int((grid.origins[:, 1] + TILE > NEAR_Y).sum())
    out: dict = {f"b-hare-mix{k}": ({}, [], 0, 0) for k in range(4)}
    out |= {f"b-hare-crops{k}": ({}, [], 0, 0) for k in (3, 5)}
    out |= {w: ({}, [], 0, 0) for w in ("b-hare-near", "b-hare-both")}
    first = begins(looks)
    both = together({t: b.get(t, []) for t in looks}, {t: hare.get(t, []) for t in looks})  # fmt: skip
    for t in looks:
        if t in first:
            before = {w: [] for w in out}
        rows, hrows = b.get(t, []), hare.get(t, [])
        close = [f for f in rows if f[1] >= NEAR_Y]
        for w in out:
            doubtful = 0
            if w.startswith("b-hare-mix"):
                last = [f for f in best(before[w], 1) if f[2] >= expect_floor]
                tiles: set = set()
                for f in last + best(hrows, None):
                    if len(tiles) >= int(w[-1]):
                        break
                    tiles |= grid.holding(f[0], f[1], hold)
                if used is not None:
                    used.setdefault(w, {})[t] = tiles
                kept, doubtful = strike(grid, rows, tiles)
                kept += [f for f in hrows if not set(np.flatnonzero(grid.inside(f[0], f[1])).tolist()) & tiles]  # fmt: skip
                count = len(tiles)
            elif w == "b-hare-both":
                kept = close + [f for f in both[t] if f[1] < NEAR_Y]
                count = len(grid)
            else:
                mine, count = close, near_tiles
                if w != "b-hare-near":
                    at = best([f for f in hrows if f[1] >= NEAR_Y], int(w[-1]))
                    mine = [f for f in close if any(max(abs(f[0] - c[0]), abs(f[1] - c[1])) <= CROP_PX for c in at)]  # fmt: skip
                    count = -(-len(at) // CROPS_A_TILE)
                kept = mine + [f for f in hrows if f[1] < NEAR_Y]
            frames, counts, n, d = out[w]
            frames[t] = best(kept, TOP)
            counts.append(count)
            out[w] = (frames, counts, n + len(kept), d + doubtful)
            before[w] = kept
    return out


def ceiling(grid, b, hare, looks, marks, every, hold, expect_floor) -> dict:
    """At how many marks in play the ball lies in one of the tiles of mix1 to mix3, and how many the finders leave to be put right."""
    used: dict = {}
    run_mixed(grid, b, hare, looks, hold, expect_floor, used)
    when = np.array(looks)
    out = {s: collections.Counter() for s in ("near", "far")}
    for m in marks:
        near = int(when[np.abs(when - int(m["frame"])).argmin()])
        if abs(near - int(m["frame"])) > every:
            continue
        c, at = out[m["side"]], (float(m["ball_x"]), float(m["ball_y"]))
        c["marks"] += 1
        inside = set(np.flatnonzero(grid.inside(*at)).tolist())
        there = {}
        for name, rows in (("hare", hare.get(near, [])), ("b", b.get(near, []))):
            there[name] = any(np.hypot(f[0] - at[0], f[1] - at[1]) <= SEEN_PX for f in best(rows, TOP) if name == "hare" or f[2] >= expect_floor)  # fmt: skip
        for k in (1, 2, 3):
            held = bool(inside & used[f"b-hare-mix{k}"][near])
            c[f"in a tile of mix{k}"] += held
            c[f"in a tile of mix{k}, and Detector B sees it"] += held and there["b"]
        right = m["b-hare-mix0_state"] == "right"
        c["mix0 is right"] += right
        c["right, or Detector B sees it"] += right or there["b"]
        c["right, or either finder sees it"] += right or there["b"] or there["hare"]
    return {s: dict(c) for s, c in out.items()}


def run_watch(b, hare, people, looks, polygon, size, fps, margin=100.0, ball_px=None):  # fmt: skip
    """The ways of --watch as ``run`` gives them, and for each what the watch did."""
    from training.experiments.hare.field_score import crops_of  # noqa: PLC0415
    from training.experiments.hare.follow_first import (  # noqa: PLC0415,E501  # fmt: skip
        LONELY_M,
        PLAYERS_EVERY,
        feet,
        metres,
    )
    from training.experiments.hare.path_score import (  # noqa: PLC0415,E501  # fmt: skip
        ball_diameter,
        reachable,
    )
    from training.experiments.hare.watch import (  # noqa: PLC0415
        CROP,
        backwards,
        checked,
        parted,
        replay,
    )

    outline = np.asarray(polygon, np.float32)
    grid = crops_of(size, CROP, outline, margin, ball_px)
    diameter = ball_diameter(polygon, tuple(size))
    tiles = len(Grid(field_band_rect(polygon, *size)))
    # players as the sum of hours has them: at every 4th look, the latest counts
    latest, seen = {}, None
    for i, t in enumerate(looks):
        if i % PLAYERS_EVERY == 0:
            if t not in people:
                raise SystemExit(f"refused: no players at look {t}")
            seen = feet(people[t])
        latest[t] = seen

    def alone_at(t):
        def alone(xy):
            # no player found at all says nothing about this place
            return bool(latest[t]) and min(metres(xy, p, diameter) for p in latest[t]) > LONELY_M  # fmt: skip

        return alone

    mine = {t: hare.get(t, []) for t in looks}
    theirs = {t: b.get(t, []) for t in looks}
    out, watched, what = {}, {}, {}
    out["b-hare-mix0"] = ({t: best(mine[t], TOP) for t in looks}, [0] * len(looks), sum(map(len, mine.values())), 0)  # fmt: skip
    for k in WATCHED:
        for step, signals in STEPS.items():
            way = f"b-hare-w{k}{step}"
            kept, w = replay(
                mine, mine, grid, fps, k, signals,
                lambda p, q, s: reachable(p, q, s, diameter), alone_at, theirs,
            )  # fmt: skip
            frames = {t: best(rows, TOP) for t, rows in kept.items()}
            counts = [tiles * v for v in w["whole_field_looks"]]
            out[way] = (frames, counts, sum(map(len, frames.values())), 0)
            watched[way] = {
                "hare_share": round(w["crops_share"], 4),
                "b_passes_per_1000_looks": round(1000 * w["whole_field_share"], 1),
                "candidates_apart_share": round(w["apart_share"], 3),
                "asked_by": " ".join(
                    f"{r.replace(' ', '-')}:{n}" for r, n in sorted(w["why"].items())
                ),
                "crops": round(w["crops_share"] * len(grid), 1),
                "crops_least": k,
                "again": 0,
                "asked_later": 0,
            }
            whole = [t for t, v in zip(looks, w["whole_field_looks"], strict=True) if v]
            what[way] = {"whole": whole, "best": w["best"], "places": w["places"]}
            what[way]["crops"] = round(w["crops_share"] * len(grid) * len(looks))

    for way, followed in (("b-hare-f", mine), ("b-follow-g", None)):
        kept, w = checked(followed, theirs, grid, fps, diameter)
        frames = {t: best(rows, TOP) for t, rows in kept.items()}
        counts = [tiles if v else 1 for v in w["whole_field_looks"]]
        out[way] = (frames, counts, sum(map(len, frames.values())), 0)
        reasons = collections.Counter(w["asked"].values())
        watched[way] = {
            "hare_share": round(w["crops_share"], 4),
            "b_passes_per_1000_looks": round(1000 * w["whole_field_share"], 1),
            "candidates_apart_share": 0.0,
            "asked_by": " ".join(f"{r.replace(' ', '-')}:{n}" for r, n in sorted(reasons.items())),
            "crops": round(w["crops_share"] * len(grid), 1),
            "crops_least": int(followed is not None),
            "again": 0,
            "asked_later": 0,
        }  # fmt: skip
        what[way] = {k: w[k] for k in ("best", "places", "tiles", "asked")}
        what[way]["whole"] = sorted(w["asked"])
        what[way]["crops"] = round(w["crops_share"] * len(grid) * len(looks))

    # one candidate forwards and one backwards
    fore, w = replay(mine, mine, grid, fps, 1, alone_at=alone_at, whole_finds=theirs)
    back, v = backwards(mine, grid, fps, 1, theirs)
    seen_by = [{t for t, x in zip(looks, d["whole_field_looks"], strict=True) if x} for d in (w, v)]  # fmt: skip

    def close(p, q):
        return np.hypot(p[0] - q[0], p[1] - q[1]) <= WIDTHS * max(diameter(p), 6.0)

    runs, step = parted(w["best"], v["best"], fps, close), min(np.diff(looks))
    share = w["crops_share"] + v["crops_share"]
    for name, beside in (("e", (0,)), ("e3", (-step, 0, step))):
        way = f"b-hare-w1{name}"
        ask = {r[len(r) // 2] + int(d) for r in runs for d in beside} & set(looks)
        whole = sorted(seen_by[0] | seen_by[1] | ask)
        later = len(ask - seen_by[0] - seen_by[1])  # asked when both are done
        frames = {}
        for t in looks:
            both = fore[t] + [f for f in back[t] if f not in fore[t]]
            frames[t] = best(theirs[t] if t in whole else both, TOP)
        counts = [tiles * (t in whole) for t in looks]
        out[way] = (frames, counts, sum(map(len, frames.values())), 0)
        watched[way] = {
            "hare_share": round(share, 4),
            "b_passes_per_1000_looks": round(1000 * len(whole) / len(looks), 1),
            "candidates_apart_share": 0.0,
            "asked_by": f"forwards:{len(seen_by[0])} backwards:{len(seen_by[1])} parted:{len(ask)}",
            "crops": round(share * len(grid), 1),
            "crops_least": 2,
            "again": 1,
            "asked_later": round(later / len(looks), 6),
        }
        what[way] = {"whole": whole, "best": w["best"], "backwards": v["best"]}
        what[way]["crops"] = round(share * len(grid) * len(looks))
        what[way]["again"] = len(looks)
        what[way]["later"] = later
        what[way]["places"] = {
            t: w["places"].get(t, []) + v["places"].get(t, [])
            for t in looks if t not in whole
        }  # fmt: skip
    return out, watched, what


def called(what: dict, game: dict, paths: dict, rests: list[dict], margin=100.0, ball_px=None) -> dict:  # fmt: skip
    """For every way: does Detector B's look come when the followed thing is not the ball, and at the ``rests``?"""
    from training.experiments.hare.field_score import crops_of  # noqa: PLC0415
    from training.experiments.hare.follow_first import noticing  # noqa: PLC0415
    from training.experiments.hare.watch import (  # noqa: PLC0415
        CROP,
        around,
        covered,
        with_sides,
    )

    outline = np.asarray(game["polygon"], np.float32)
    grid = with_sides(crops_of(game["size"], CROP, outline, margin, ball_px))
    looks = [t for t in game["looks"] if any(p <= t < q for p, q in game["play"])]
    known = {t: game["known"][t] for t in looks if np.isfinite(game["known"][t][0])}
    out = {}
    for way, did in what.items():
        whole = set(did["whole"])
        came = {t: t in whole for t in looks}
        best_at = {int(t): tuple(xy) for t, xy in did["best"].items()}
        if "searched" in did:  # followed live: the crops it searched
            crops = {int(t): np.array(v, float).reshape(-1, 3) for t, v in did["searched"].items()}  # fmt: skip
        else:
            crops = {int(t): grid[around(grid, v)] for t, v in did["places"].items()}
        cropped = [t for t in known if t not in whole]
        missed = [t for t in cropped if not covered(crops.get(t, grid[:0]), known[t])]
        path = paths[way]
        chosen = {t: tuple(path[t]) for t in looks if not np.isnan(path[t][0])}
        followed = {t: best_at[t] for t in looks if t in best_at}
        out[way] = {
            "looks in play": len(looks),
            "of them over the whole field": sum(came.values()),
            "looks around candidates with a known ball": len(cropped),
            "of them with the ball in no crop": len(missed),
            "best candidate": noticing(game, followed, came),
            "chosen path": noticing(game, chosen, came),
            "rests": at_rests(rests, whole, best_at),
        }
    return out


def at_rests(rests, whole, best_at) -> dict:
    """At how many rests a look over the whole field came after the first moment, by what the marks say lay there."""
    out = {k: collections.Counter() for k in ("ball", "not the ball", "no marks")}
    for r in rests:
        marks, there = int(r["marks_within_1_s"]), int(r["marks_with_the_ball_there"])
        kind = out["ball" if there else "not the ball" if marks else "no marks"]
        first, last = int(r["first_frame"]), int(r["last_frame"])
        x, y = float(r["x"]), float(r["y"])
        held = [xy for t, xy in best_at.items() if first <= t <= last]
        kind["rests"] += 1
        kind["with a look"] += any(first < t <= last for t in whole)
        kind["best candidate there"] += any(
            np.hypot(u - x, v - y) <= STAND_PX for u, v in held
        )
    return {k: dict(v) for k, v in out.items()}


def reach(frames: dict, marks: list[dict], widths, fps, can) -> dict:
    """At how many marks in play the ball lies within ``WIDTHS`` ball widths of what a look was given: of a find at the look
    before or after the mark, or of the straight line between two finds the ball can have come between (``can``)."""
    looks = np.array(sorted(frames))
    rows = []
    for m, wide in zip(marks, widths, strict=True):
        t, at = int(m["frame"]), (float(m["ball_x"]), float(m["ball_y"]))
        i = int(np.searchsorted(looks, t, "right"))
        a, b = (int(looks[j]) if 0 <= j < len(looks) else None for j in (i - 1, i))
        step = 8 if a is None or b is None else min(8, b - a)
        before = frames[a] if a is not None and t - a <= step else []
        after = frames[b] if b is not None and b - t <= step else []
        places = [f[:2] for f in before + after]
        if before and after:
            k = (t - a) / (b - a)
            places += [((1 - k) * p[0] + k * q[0], (1 - k) * p[1] + k * q[1]) for p in before for q in after if can(p, q, (b - a) / fps)]  # fmt: skip
        near = any(np.hypot(p[0] - at[0], p[1] - at[1]) <= WIDTHS * wide for p in places)  # fmt: skip
        rows.append((float(m["at_s"]), m["side"], near))
    out = {s: {"marks": sum(r[1] == s for r in rows), "within reach": sum(r[1] == s and r[2] for r in rows)} for s in ("near", "far")}  # fmt: skip
    longest, run = (0, 0.0), []
    for (at_s, _, near), k in zip(rows, passages([{"at_s": r[0]} for r in rows]), strict=True):  # fmt: skip
        if near or run and run[-1][1] != k:
            run = []
        if not near:
            run.append((at_s, k))
            longest = max(longest, (len(run), round(at_s - run[0][0], 1)))
    return out | {"longest run out of reach": {"marks": longest[0], "seconds": longest[1]}}  # fmt: skip


def looks_together(game: dict, marks: list[dict], widths) -> dict:
    """What Detector B says at the marks in play in one look, and in three side by side, near and far apart. The ball's place at
    the looks between marks is a straight line, so a find counts within 30 px or ``WIDTHS`` ball widths, whichever is more; marks
    without a known place at all three looks stay out."""
    looks = game["looks"]
    index = {t: i for i, t in enumerate(looks)}
    out = {s: collections.Counter() for s in ("near", "far")}
    for m, wide in zip(marks, widths, strict=True):
        i = index.get(8 * round(int(m["frame"]) / 8))
        if i is None or not 0 < i < len(looks) - 1:
            continue
        three = looks[i - 1 : i + 2]
        if three[2] - three[0] != 16 or not all(np.isfinite(game["known"][t][0]) for t in three):  # fmt: skip
            continue
        limit = max(30.0, WIDTHS * wide) if np.isfinite(wide) else 30.0

        def there(t, limit=limit):
            at = game["known"][t]
            rows = best(game["finds"].get(t, []), TOP)
            return [np.hypot(f[0] - at[0], f[1] - at[1]) <= limit for f in rows]

        first = [bool(h and h[0]) for h in map(there, three)]
        c = out[m["side"]]
        c["marks"] += 1
        c["the best find in one look"] += first[1]
        c["among the finds in one look"] += any(there(three[1]))
        c["the best find in at least two of three"] += sum(first) >= 2
    return {s: dict(c) for s, c in out.items()}


def found_out(game: dict, runs, final: dict, asked: set, spent_s: float, other=None) -> dict:  # fmt: skip
    """Of the stretches ``runs`` on a wrong object, those of ``SURE_S`` or more: at what share of all their looks is the path
    ``final`` on the ball? Did one of the added looks ``asked`` come after its first look, the first of them a second or more before its end
    (``strong_path.in_time``; a later one is ``too late``), is ``final`` on the ball at every look from it to the end, and in what share of the time before it? ``other``: where a second follower is; in how many of
    these stretches is it on the ball for half of the time?"""
    from training.experiments.hare.follow_first import on_ball  # noqa: PLC0415
    from training.experiments.hare.strong_path import in_time  # noqa: PLC0415

    def right(path, t):
        return t in path and on_ball(game, path, t)

    long = [r for r in runs if r[-1] - r[0] >= SURE_S * game["fps"]]
    found = mended = before = back = late = 0
    good = sum(right(final, t) for run in long for t in run)
    total = sum(map(len, long))
    for run in long:
        came = in_time(run, asked, game["fps"])
        late += came == -1
        if came is None or came == -1:
            continue
        found += 1
        mended += all(right(final, t) for t in run if t >= came)
        earlier = [t for t in run if t < came]
        before += len(earlier)
        back += sum(right(final, t) for t in earlier)
    out = {
        f"stretches of {SURE_S:g} s or more": len(long),
        "looks in them": total,
        "of them right in the end": good,
        "of them right in the end, share": round(good / total, 3) if total else None,
        "found out": found,
        "too late": late,
        "corrected for the rest": mended,
        "repaired backwards, share": round(back / before, 3) if before else None,
        "laptop seconds for each corrected for the rest": round(spent_s / mended) if mended else None,
    }  # fmt: skip
    if other is not None:
        out["the backward follower is on the ball in"] = sum(
            2 * sum(right(other, t) for t in r) >= len(r) for r in long
        )
    return out


def corrected(game: dict, first: dict, final: dict, asked: set, spent_s: float, other=None, whole=None) -> dict:  # fmt: skip
    """In how many stretches on a wrong object of the path ``first`` is ``final`` on the ball within 2 s after a look that fell
    into it, at a look where ``first`` is not? ``first`` and ``final`` may be one path: then the stretch ended after the look.
    ``asked``: the looks over the whole field that ``final`` had and ``first`` had not; ``whole``: all that ``final`` had."""
    from training.experiments.hare.follow_first import (  # noqa: PLC0415
        NOTICE_S,
        on_ball,
        wrong_stretches,
    )

    limit, runs, got, looked = NOTICE_S * game["fps"], wrong_stretches(game, first), 0, 0  # fmt: skip
    for run in runs:
        came = [t for t in asked if run[0] < t <= run[-1]]
        looked += bool(came)
        got += any(
            t in final and on_ball(game, final, t)
            and (first is final or t not in first or not on_ball(game, first, t))
            for t in game["looks"] if any(p <= t <= p + limit for p in came)
        )  # fmt: skip

    def spread(looks):
        known = [t for t in looks if t in on_known]
        return {
            "looks": len(looks),
            "with a known ball in play": len(known),
            "of them with the path on the ball already": sum(t in first and on_ball(game, first, t) for t in known),
        }  # fmt: skip

    on_known = {t for t in game["looks"] if np.isfinite(game["known"][t][0])}
    out = {
        "stretches on a wrong object without the extra looks": len(runs),
        "of them with an extra look in them": looked,
        "of them corrected within 2 s": got,
        "laptop seconds for the extra looks": round(spent_s),
        "laptop seconds for each corrected": round(spent_s / got) if got else None,
        "looks over the whole field, all": spread(asked if whole is None else whole),
        "looks over the whole field, added": spread(asked),
    }
    if first is not final:
        out["found out"] = found_out(game, runs, final, asked, spent_s, other)
    return out


def write_called(a) -> None:
    from training.experiments.hare.follow_first import read_game  # noqa: PLC0415
    from training.experiments.hare.game_table import load  # noqa: PLC0415
    from training.experiments.hare.path_score import reachable  # noqa: PLC0415
    from training.experiments.hare.scoreboard import widths_at  # noqa: PLC0415
    from training.experiments.hare.strong_path import against  # noqa: PLC0415

    what = json.loads(Path(a.called).read_bytes())
    if a.ways:  # only some of the ways may have a chosen path (run_two_stage.ps1 -Only)
        what = {w: d for w, d in what.items() if w in a.ways}
    rests = []
    if a.rests:
        with open(a.rests, newline="") as f:
            rests = [r for r in csv.DictReader(f) if r["game"] == a.rests_game]
        if not rests:
            raise SystemExit(f"refused: no rests of {a.rests_game} in {a.rests}")
    paths = {way: load(a.paths / way)["path"] for way in what}
    game = read_game(a.game, playing=True)
    out = called(what, game, paths, rests, a.hare_margin, a.ball_px)
    more: dict = {w: {} for w in a.ways}
    told: dict[
        str, set
    ] = {}  # the looks at which a way that checks its path refused the first one
    if a.marks:
        looks = [t for t in game["looks"] if any(p <= t < q for p, q in game["play"])]
        tile_s = len(game["grid"]) * TILE_S
        with open(a.marks, newline="") as f:
            marks = [r for r in csv.DictReader(f) if r["in_play"] == "1"]
        marks.sort(key=lambda r: float(r["at_s"]))
        at = [(float(r["ball_x"]), float(r["ball_y"])) for r in marks]
        widths = widths_at(at, game["polygon"], game["size"])
        together = looks_together(game, marks, widths)
        print(f"Detector B at the marks in play: {together}")
        whole = {w: set(d["whole"]) for w, d in what.items()}
        spent: dict[str, float] = {}  # laptop seconds of the Hare, by way
        for way in what:
            spent[way] = what[way].get("crops", 0) * a.crop_s + what[way].get("again", 0) * AGAIN_S + what[way].get("later", 0) * ASKED_S + what[way].get("tiles", 0) * TILE_S  # fmt: skip
        for way in a.ways:
            path = paths[way] if way in paths else load(a.paths / way)["path"]
            paths[way] = path
            receipt = json.loads((a.paths / way / "cpu-receipt.json").read_bytes())
            asked, more_of_it = receipt.get("asked"), receipt.get("followed") or {}
            spent[way] = spent.get(way, spent.get(finds_of(way), 0.0))
            spent[way] += more_of_it.get("crops", 0) * a.crop_s + more_of_it.get("looks", 0) * AGAIN_S  # fmt: skip
            spent[way] += len(asked or {}) * ASKED_S
            if receipt.get("checked"):
                told[way] = set(receipt["checked"]["refused_first"])
                spent[way] += receipt["checked"]["tiles"] * TILE_S + read_again_s(receipt)  # fmt: skip
            spent[way] += (receipt.get("between") or {}).get("looks", 0) * TILE_S
            spent[way] += (choosings(way, receipt) - 1) * PATH_S * receipt["looks"]
            whole[way] = whole.get(way, whole.get(finds_of(way), set())) | {int(t) for t in asked or {}}  # fmt: skip
            given = json.loads((a.paths / way / "looks.json").read_bytes())["frames"]
            can = lambda p, q, s: reachable(p, q, s, game["diameter"])  # noqa: E731
            more[way]["reach"] = reach({int(t): r for t, r in given.items()}, marks, widths, game["fps"], can)  # fmt: skip
        places = {w: {t: tuple(p[t]) for t in looks if not np.isnan(p[t][0])} for w, p in paths.items()}  # fmt: skip
        for way in a.ways:
            base = BASE.get(way, way)
            if (
                way not in whole
                or base not in places
                or not whole[way]
                and way not in told
            ):
                continue
            extra = len(whole[way]) - (len(whole.get(base, ())) if base != way else 0)
            cost = extra * tile_s + spent[way] - (spent[base] if base != way else 0)
            added = told.get(way) or whole[way] - (whole.get(base, set()) if base != way else set())  # fmt: skip
            other = {int(t): tuple(xy) for t, xy in (what.get(way, {}).get("backwards") or {}).items()} or None  # fmt: skip
            more[way]["corrected"] = corrected(game, places[base], places[way], added, cost, other, whole[way])  # fmt: skip
        asked_file = Path(a.called).with_name("asked.json")
        pointed = json.loads(asked_file.read_bytes()) if asked_file.exists() else {}
        if a.strong:
            strong = strong_places(a.strong, load(a.paths / a.ways[0])["source"], looks)
            for way in a.ways:
                base = BASE.get(way, way)
                first = {}
                if base != way and base in places:
                    first = {"first": places[base], "added": told.get(way) or whole.get(way, set()) - whole.get(base, set())}  # fmt: skip
                more[way]["against the strong path"] = against(game, strong, places[way], **first)  # fmt: skip
                more[way]["holds of the path"] = holds(game, places[way], strong, pointed.get(way.removesuffix(NO_PLAYERS).removesuffix(TWICE), {}).get("asked"))  # fmt: skip
                more[way]["not right, the path lies on"] = off_the_ball(game, marks, way)  # fmt: skip
                if first:
                    more[way]["no position where the base was right"] = gone(game, places[base], places[way], strong)  # fmt: skip
            for way, did in pointed.items():
                if way in a.ways:
                    last = {int(t): tuple(xy) for t, xy in did["place"].items()}
                    more[way]["holds of the last place"] = holds(game, last, strong, did["asked"])  # fmt: skip
    for way, r in more.items():
        out[way] = out.get(way, {}) | r
        print(f"{way}: {r}")
    doc = {"ways": out} | ({"Detector B at the marks": together} if a.marks else {})
    a.out.write_text(json.dumps(doc, indent=1))
    for way in what:
        r = out[way]
        for name in ("best candidate", "chosen path"):
            n = r[name]
            asked = n["stretches on a wrong object"] - n["over by themselves"]
            print(f"{way}, {name}: a look in time at {n['noticed in time']} of {asked}")
        missed = r["of them with the ball in no crop"]
        known = r["looks around candidates with a known ball"]
        print(f"{way}: ball in no crop {missed} of {known}; rests {r['rests']}")


def strong_places(folder: Path, source: str, looks) -> dict:
    """The strong PC's path at ``looks``; another way of choosing, another step or another game is refused."""
    from training.experiments.hare.game_table import load  # noqa: PLC0415

    receipt = json.loads((folder / "cpu-receipt.json").read_bytes())
    if (receipt["crowd"], receipt["every"]) != ("beside", 4):
        raise SystemExit(f"refused: {folder} is not the strong path: Detector B at every 4th frame, charge beside the field")  # fmt: skip
    way = load(folder)
    if way["source"] != source:
        raise SystemExit(f"refused: {folder} is of another recording")
    return {t: tuple(way["path"][t]) for t in looks if not np.isnan(way["path"][t][0])}


def choosings(way: str, receipt: dict) -> int:
    """How often the path was chosen until it stood."""
    if "choosings" not in receipt:
        raise SystemExit(
            f"refused: the receipt of {way} does not say how often its path was chosen; choose it again"
        )
    return receipt["choosings"]


def read_again_s(receipt: dict) -> float:
    """Laptop seconds to read the looks of the rounds of --check: each on its own, or the whole video once more if that is less."""
    once = receipt["looks"] * (USED_S + 7 * PASSED_S)
    return sum(min(n * ASKED_S, once) for n in receipt["checked"]["tiles_by_round"])


def all_hours(tiles_mean, crops, least, players_every, looks=13_500, again=0.0, crop_s=CROP_S, choosings=1, asked=0.0, read_s=0.0) -> dict:  # fmt: skip
    """Hours for 90 minutes with everything in them. The Hare looks every 8 frames as in the replay; or at every frame, with
    the replay's crops (``most``) or a single crop for each candidate (``least``; ``least_alone`` if the chip takes them one by
    one). Detector B looks as often in both. With them the milliseconds a frame of the Hare and its decoding. ``again``: the share
    of the video decoded once more, for a follower that goes backwards; its crops are in ``crops`` and ``least``. ``choosings``: how often
    the path of the whole game is chosen; ``asked``: the share of looks that Detector B reads and searches after the game; ``read_s``: seconds a look to read the video for the tiles on the path. ``players_every`` 0: no search for players."""
    players = PLAYERS_S / players_every if players_every else 0.0
    rest = 8 * FILM_S + choosings * PATH_S + players + tiles_mean * TILE_S + asked * ASKED_S + read_s  # fmt: skip
    used = PICTURES if crops else 1  # Detector B sees one picture
    every_8 = (
        rest + used * USED_S + (8 - used) * PASSED_S + crops * crop_s + again * AGAIN_S
    )
    out = {
        "hours_every_8": round(looks * every_8 / 3600, 1),
        "hours_unrounded": round(looks * every_8 / 3600, 4),
    }
    parts = {
        "film": 8 * FILM_S,
        "reading": used * USED_S + (8 - used) * PASSED_S + again * AGAIN_S + asked * ASKED_S + read_s,
        "crops": crops * crop_s,
        "tiles": tiles_mean * TILE_S,
        "players": players,
        "choosing": choosings * PATH_S,
    }  # fmt: skip
    out |= {f"hours_of_{k}": round(looks * v / 3600, 2) for k, v in parts.items()}
    for name, hare_s in (("most", crops * crop_s), ("least", least * crop_s), ("least_alone", least * crop_s * CROP_ALONE)):  # fmt: skip
        frame = USED_S * (1 + again) + hare_s
        out[f"hours_every_frame_{name}"] = round(looks * (rest + 8 * frame) / 3600, 1) if crops else ""  # fmt: skip
        out[f"hare_ms_a_frame_{name}"] = round(1000 * frame, 1) if crops else ""
    return out


def with_passes(rows: list[dict], receipts: dict[str, dict], tiles: int, crops: int, crop_s=CROP_S) -> list[dict]:  # fmt: skip
    """The rows of tiles.csv for every chosen path. A path that asked Detector B where it was in doubt gets the row of its base
    with these looks added; its receipt holds them. ``crops``: the Hare's crops for the whole field."""
    out = []
    by = {r["way"]: r for r in rows}
    for way, receipt in receipts.items():
        asked = receipt.get("asked") or {}
        if way in by and asked or way not in by and way not in BASE:
            raise SystemExit(f"refused: {way} has no row, or asked although it has")
        r = dict(by.get(way) or by[finds_of(way)])
        looks = int(r["looks"])
        mean = float(r["tiles_mean"]) + tiles * len(asked) / looks
        check = receipt.get("checked") or {}
        mean += check.get("tiles", 0) / looks
        read_s = read_again_s(receipt) / looks if check else 0.0
        # The second choosing has twice the looks, the players do not. It begins when the first path is finished: the film is read once
        # more, and a frame is used and a tile looked at between two looks wherever the path has a place.
        did = receipt.get("between") or {}
        between = did.get("looks", 0) / looks
        looked = between - did.get("without a place", 0) / looks
        mean += looked
        read_s += between * 8 * PASSED_S + looked * (USED_S - PASSED_S)
        times = choosings(way, receipt) + bool(between)
        if spent := (receipt.get("wary") or {}).get(
            "seconds"
        ):  # the choice alone, done again
            times += spent / (receipt["choose_seconds"] - spent)
        players_every = receipt["players_every"] // (2 if between else 1)
        why = collections.Counter(v["why"].replace(" ", "-") for v in asked.values())
        said = [r.get("asked_by") or "", *(f"{k}:{n}" for k, n in sorted(why.items()))]
        whole = "hare" in way and not r.get("crops")
        used = float(r.get("crops") or (crops if whole else 0))
        least = float(r.get("crops_least") or used)
        # every follower that repairs is one crop a look, and its look is decoded once more
        mend = receipt.get("followed") or {}
        used += mend.get("crops", 0) / looks
        least += mend.get("looks", 0) / looks
        again = float(r.get("again") or 0) + mend.get("looks", 0) / looks
        later = float(r.get("asked_later") or 0) + len(asked) / looks
        r |= {
            "way": way,
            "tiles_mean": round(mean, 3),
            "b_passes_per_1000_looks": round(1000 * mean / tiles, 1),
            "asked_by": " ".join(s for s in said if s),
            "ask_rounds": receipt.get("ask_rounds", 0),
            "choosings": choosings(way, receipt),
            "players_every": players_every,
            "crops": used,
            "again": round(again, 4),
            "asked_later": round(later, 6),
            "followers": mend.get("followers", 0),
            "tiles_on_the_path": check.get("tiles", 0),
        }
        out.append(r | all_hours(mean, used, least, players_every, again=again, crop_s=crop_s, choosings=times, asked=later, read_s=read_s) | {"seconds_a_crop": round(crop_s, 6)})  # fmt: skip
    names = list(dict.fromkeys(k for r in out for k in r))
    return [{k: r.get(k, "") for k in names} for r in out]


def passes_of(tiles: Path, paths: Path, ways, field: Path, margin, size=(7680, 2160), ball_px=None, crop_s=CROP_S) -> list[dict]:  # fmt: skip
    """The rows of ``with_passes`` for the chosen paths of ``ways``, from their files."""
    from training.experiments.hare.field_score import crops_of  # noqa: PLC0415
    from training.experiments.hare.watch import CROP  # noqa: PLC0415

    polygon = json.loads(Path(field).read_bytes())["polygon"]
    crops = len(crops_of(size, CROP, np.asarray(polygon, np.float32), margin, ball_px))  # fmt: skip
    receipts = {w: json.loads((paths / w / "cpu-receipt.json").read_bytes()) for w in ways}  # fmt: skip
    with open(tiles, newline="") as f:
        rows = list(csv.DictReader(f))
    return with_passes(rows, receipts, len(Grid(field_band_rect(polygon, *size))), crops, crop_s)  # fmt: skip


def write_passes(a) -> None:
    table = passes_of(a.passes, a.paths, a.ways, a.field, a.hare_margin, a.size, a.ball_px, a.crop_s)  # fmt: skip
    with open(a.out, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(table[0]))
        wr.writeheader()
        wr.writerows(table)
    for r in table:
        print(f"{r['way']}: {r['b_passes_per_1000_looks']} passes for 1,000 looks, {r['hours_every_8']} h, on every frame {r['hours_every_frame_least']} to {r['hours_every_frame_most']} h, {r['hare_ms_a_frame_least']} to {r['hare_ms_a_frame_most']} ms a frame")  # fmt: skip


def hours(tiles_mean, every, a, hare_s, players_every=1):
    """Hours of search for a game; the film is not in it."""
    looks = a.frames / every
    return looks * (tiles_mean * a.tile_s + a.players_s / players_every + hare_s) / 3600


def tiles_table(result, every, a):
    rows = []
    for w, (_, counts, n, doubtful, *more) in result.items():
        c = np.array(counts)
        row = {
            "way": w,
            "looks": len(c),
            "tiles_mean": round(float(c.mean()), 2),
            "tiles_median": float(np.median(c)),
            "tiles_p95": float(np.percentile(c, 95)),
            "tiles_max": int(c.max()),
            "looks_every_tile": int((c == len(a.grid)).sum()),
            "tiles_mean_after_a_miss": round(more[0] / len(c), 3) if more else 0.0,
            "kept_finds": n,
            "kept_finds_also_in_struck_tile": doubtful,
        }
        for s in a.hare_s:
            for every_n in (1, 4):
                # a way without the Hare needs no Hare look
                look = s if "hare" in w else 0.0
                look *= (getattr(a, "watched", {}).get(w) or {}).get("hare_share", 1.0)
                row[f"search_hours_hare_look_{s}s_players_every_{every_n}"] = round(
                    hours(c.mean(), every, a, look, every_n), 1
                )
        if getattr(a, "watched", None):
            none = dict.fromkeys(next(iter(a.watched.values())), "")
            row |= a.watched.get(w) or none
        rows.append(row)
    return rows


def at_marks(result, marks, looks, every, match_px):
    """Per mark and way: is the ball among the kept finds, and is the best kept find the ball."""
    grid = np.array(looks)
    out = []
    for r in marks:
        if not r.get("ball_x"):
            continue
        t = int(r["frame"])
        near = int(grid[np.abs(grid - t).argmin()])
        if abs(near - t) > every:
            continue
        row = {"frame": r["frame"], "at_s": r["at_s"], "side": r["side"], "look": near}
        x, y = float(r["ball_x"]), float(r["ball_y"])
        for w, (frames, *_) in result.items():
            hit = [np.hypot(f[0] - x, f[1] - y) <= match_px for f in frames[near]]
            row[w + "_among"] = int(any(hit))
            # lakefront_table.pair compares the columns <way>_state
            row[w + "_state"] = (
                "right" if hit and hit[0] else "wrong" if hit else "none"
            )
        out.append(row)
    return out


def mark_standing(rows, marks, hare, still):
    """Adds to each mark whether the Hare had a standing find within STAND_PX of it at its look."""
    xy = {r["frame"]: (float(r["ball_x"]), float(r["ball_y"])) for r in marks if r.get("ball_x")}  # fmt: skip
    for r in rows:
        t = r["look"]
        spots = [f for f, s in zip(hare.get(t, []), still[t], strict=True) if s]
        r["at_standing_spot"] = int(bool(at_spot(spots, *xy[r["frame"]])))


def print_marks(rows, names):
    ids = passages(rows)
    sides = collections.Counter(r["side"] for r in rows)
    print(
        f"\nmarks with a look: {len(rows)} (near {sides['near']}, far {sides['far']}), passages {len(set(ids))}"
    )
    print("the ball among the kept finds / the best kept find is the ball (near / far)")
    for w in names:
        among = sum(r[w + "_among"] for r in rows)
        first = [r[w + "_state"] == "right" for r in rows]
        near = sum(f for f, r in zip(first, rows, strict=False) if r["side"] == "near")
        print(f"  {w:16s} {among:4d} / {sum(first):4d}  ({near} / {sum(first) - near})")
    print(
        "best kept find is the ball, against b: gained, lost, net, 95% interval by passage"
    )
    for w in names[1:]:
        for name, keep in (
            ("all", lambda r: True),
            ("near", lambda r: r["side"] == "near"),
            ("far", lambda r: r["side"] == "far"),
        ):
            res = pair(rows, "b", w, ids, keep)
            if res:
                lo, hi = res["interval"]
                print(
                    f"  b -> {w:16s} {name:4s} {res['a_right']} -> {res['b_right']} of {res['marks']}  +{res['gained']} -{res['lost']}  net {res['net']:+d}  {lo:+.0f} to {hi:+.0f}"
                )


def within_widths(marks: list[dict], outline: dict) -> None:
    """Gives each mark ``close``: {way: is its position within ``WIDTHS`` ball widths of the ball}."""
    from training.experiments.hare.scoreboard import widths_at  # noqa: PLC0415

    ways = [k[: -len("_state")] for k in marks[0] if k.endswith("_state")]
    balls = [(float(r["ball_x"]), float(r["ball_y"])) for r in marks]
    wide = widths_at(balls, outline["polygon"], outline["picture"])
    for r, ball, w in zip(marks, balls, wide, strict=True):
        at = {p: (r.get(f"{p}_x"), r.get(f"{p}_y")) for p in ways}
        r["close"] = {p: bool(x) and float(np.hypot(float(x) - ball[0], float(y) - ball[1])) <= WIDTHS * w for p, (x, y) in at.items()}  # fmt: skip


def verdict(marks, stretches, tiles, a):
    """The rule of the docstring, on the rows of the paths the chooser made from the finds files."""
    if a.in_play:
        a = argparse.Namespace(**vars(a) | {"in_play": False, "budget_h": np.inf})
        print("ALL MARKS, beside the verdict")
        verdict(marks, stretches, tiles, a)
        print("\nMARKS IN PLAY, the verdict; the hours decide nothing here")
        marks = [r for r in marks if r["in_play"] == "1"]
        at = [float(r["at_s"]) for r in marks]
        # a stretch without a mark in play lies in stopped play; its times are rounded to a tenth
        stretches = [
            r
            for r in stretches
            if any(
                -0.1 <= s - float(r["start_s"]) <= float(r["seconds"]) + 0.1 for s in at
            )
        ]
    print(
        f"rule 4 assumes a Hare look of {a.hare_look_s} s and players at every {a.players_every} look(s); 'as timed' is {a.timed_hare_s} s and every look"
    )
    ids = passages(marks)
    names = [
        k[: -len("_state")]
        for k in marks[0]
        if k.endswith("_state") and k.startswith("b-")
    ]
    long_b = [
        (float(r["start_s"]), float(r["start_s"]) + float(r["seconds"]))
        for r in stretches
        if r["path"] == "b" and float(r["seconds"]) > 5
    ]
    mean = {r["way"]: float(r["tiles_mean"]) for r in tiles}
    share = {r["way"]: float(r.get("hare_share") or 1.0) for r in tiles}
    for w in names:
        res = pair(marks, "b", w, ids)
        pts, low = (
            100 * res["net"] / res["marks"],
            100 * res["interval"][0] / res["marks"],
        )
        side_pts = {}
        for side in ("near", "far"):
            s = pair(marks, "b", w, ids, lambda r, side=side: r["side"] == side)
            side_pts[side] = 100 * s["net"] / s["marks"] if s else 0.0
        new_long = [
            r
            for r in stretches
            if r["path"] == w
            and float(r["seconds"]) > 5
            and not any(
                a < float(r["start_s"]) + float(r["seconds"])
                and float(r["start_s"]) < b
                for a, b in long_b
            )
        ]
        look = a.hare_look_s * share.get(w, 1.0) if "hare" in w else 0.0
        assumed = (
            hours(mean[w], a.every, a, look, a.players_every)
            if w in mean
            else float("nan")
        )
        timed = (
            hours(
                mean[w],
                a.every,
                a,
                a.timed_hare_s * share.get(w, 1.0) if "hare" in w else 0.0,
            )
            if w in mean
            else float("nan")
        )
        parts = next((r for r in tiles if r["way"] == w and r.get("hours_every_8")), None)  # fmt: skip
        checks = {
            "all marks": pts >= -2 and low >= -4,
            "near and far": min(side_pts.values()) >= -4,
            "no new loss over 5 s": not new_long,
            f"search within {a.budget_h:g} h (assumed)": assumed <= a.budget_h,
        }
        on_marks = all(list(checks.values())[:3])
        word = (
            "PASSES, if the assumed times hold"
            if all(checks.values())
            else "passes on marks, too slow"
            if on_marks
            else "fails"
        )
        print(
            f"{w:16s} {word}: net {pts:+.1f} points (lower end {low:+.1f}), near {side_pts['near']:+.1f}, far {side_pts['far']:+.1f}, new losses over 5 s {len(new_long)}, tiles a look {mean.get(w, float('nan')):.1f}, search {assumed:.1f} h assumed, {timed:.1f} h as timed"
        )
        print(
            "                 "
            + ", ".join(f"{k}: {'yes' if v else 'NO'}" for k, v in checks.items())
        )
        for other in ("b", BASE.get(w)) if "close" in marks[0] else ():
            if other in names:
                near = [{f"{p}_state": "right" if r["close"][p] else "" for p in (other, w)} for r in marks]  # fmt: skip
                s = pair(near, other, w, ids)
                print(f"                 within 3 widths against {other}: {s['a_right']} -> {s['b_right']}, {s['net']:+d} marks ({s['interval'][0]:+.0f} to {s['interval'][1]:+.0f})")  # fmt: skip
        if (base := BASE.get(w)) in names:
            s = pair(marks, base, w, ids)
            theirs = [(float(r["start_s"]), float(r["start_s"]) + float(r["seconds"])) for r in stretches if r["path"] == base and float(r["seconds"]) > 5]  # fmt: skip
            mine = [(float(r["start_s"]), float(r["start_s"]) + float(r["seconds"])) for r in stretches if r["path"] == w and float(r["seconds"]) > 5]  # fmt: skip
            new = sum(not any(p < end and start < q for p, q in theirs) for start, end in mine)  # fmt: skip
            print(f"                 against {base}: {s['net']:+d} marks ({s['interval'][0]:+.0f} to {s['interval'][1]:+.0f}), new losses over 5 s {new}")  # fmt: skip
        if parts:
            print(f"                 all parts of 90 minutes, players at every {parts['players_every']} look(s): {parts['hours_every_8']} h, the Hare on every frame {parts['hours_every_frame_least']} to {parts['hours_every_frame_most']} h")  # fmt: skip
        if "release_state" in marks[0]:
            rel = pair(marks, "release", w, ids)
            print(
                f"                 against the release at every 4: {100 * rel['net'] / rel['marks']:+.1f} points ({100 * rel['interval'][0] / rel['marks']:+.1f} to {100 * rel['interval'][1] / rel['marks']:+.1f})"
            )


def selftest():
    rect = field_band_rect(
        [[100, 400], [7300, 400], [7400, 1500], [50, 1500]], 7680, 2160
    )
    grid = Grid(rect)
    assert rect == (10, 240, 7440, 1560), rect
    xs = sorted({o[0] for o in grid.origins.tolist()})
    assert xs[-1] + TILE == rect[2] and len(grid) == len(xs) * 3, (xs[-1], len(grid))
    assert len(grid.holding(300, 500)) == 1 and len(grid.holding(530, 500, "all")) == 2
    ball, decoy, other = (
        [3000.0, 600.0, 0.6, 8.0],
        [6000.0, 1200.0, 0.9, 8.0],
        [3010.0, 900.0, 0.3, 8.0],
    )
    b = {0: [ball, decoy], 8: [[3010.0, 600.0, 0.6, 8.0], decoy], 16: [decoy]}
    hare = {
        0: [[3001.0, 601.0, 0.5, 8.0], other],
        8: [[900.0, 900.0, 0.9, 8.0]],
        16: [],
    }
    res = run(grid, b, hare, [0, 8, 16], [1], "nearest", 0.2)
    assert res["b"][1] == [len(grid)] * 3
    assert res["b-hare1"][0][0] == [ball] and res["b-hare1"][1] == [
        1,
        1,
        0,
    ]  # the decoy is struck
    assert res["b-hare1"][0][8] == []  # the Hare looked elsewhere and the ball is lost
    assert len(res["b-hare1-prev"][0][8]) == 1  # the expected tile keeps it
    assert res["b-prev1"][1][0] == len(grid) and res["b-prev1"][0][8] == [
        decoy
    ]  # follows its own best find
    marks = [
        {"frame": "1", "at_s": "0.05", "side": "far", "ball_x": "3000", "ball_y": "600"}
    ]
    rows = at_marks(res, marks, [0, 8, 16], 8, 30)
    assert (
        rows[0]["b_state"] == "wrong"
        and rows[0]["b-hare1_state"] == "right"
        and rows[0]["b_among"] == 1
    )
    a = argparse.Namespace(
        frames=108000, tile_s=0.165, players_s=0.85, hare_s=[0.0], grid=grid
    )
    assert abs(hours(60, 8, a, 0.0) - 13500 * (9.9 + 0.85) / 3600) < 1e-9
    assert (
        4.8 < hours(3, 8, a, 0.6, 4) < 5.0 < 12.5 < hours(8, 8, a, 1.2) < 12.7
    )  # the Hare session's two cases
    print("selftest ok")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--b", nargs="+")
    ap.add_argument("--hare", nargs="+")
    ap.add_argument("--field", help='{"polygon": [[x, y], ...]} in source pixels')
    ap.add_argument(
        "--rect",
        type=int,
        nargs=4,
        help="x0 y0 x1 y1 of the searched band, in place of --field",
    )
    ap.add_argument("--size", type=int, nargs=2, default=(7680, 2160))
    ap.add_argument("--every", type=int, default=8)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--top", type=int, nargs="+", default=[3, 6, 12])
    ap.add_argument("--pointed", type=int, nargs="+", default=[], help="with --watch: b-hareK, b-hareK-prev and b-prevK too, for these K")  # fmt: skip
    ap.add_argument("--asked", action="store_true", help="with --watch: b-hare-h too, the Hare only where Detector B's tile has no sure find")  # fmt: skip
    ap.add_argument("--other", action="append", default=[], metavar="X=FILE,FILE", help="with --watch: b-hare-mix0X from another form of the Hare's finds")  # fmt: skip
    ap.add_argument("--longer", action="store_true", help=f"with --watch: mix0 with {LONG} finds a look too (-24), and rs24 with --other=rs=...")  # fmt: skip
    ap.add_argument("--score-map", type=Path, help="with --watch: b-hare-mixKm too, by the maps of score_map.py")  # fmt: skip
    ap.add_argument("--score-map-game", help="the map made for this game")
    ap.add_argument("--hold", choices=("nearest", "all"), default="nearest")
    ap.add_argument("--expect-floor", type=float, default=0.2)
    ap.add_argument("--marks")
    ap.add_argument("--match-px", type=float, default=30.0)
    ap.add_argument(
        "--frames", type=int, default=108000, help="frames of a 90-minute game"
    )
    ap.add_argument("--tile-s", type=float, default=0.165)
    ap.add_argument("--players-s", type=float, default=0.85)
    ap.add_argument("--hare-s", type=float, nargs="+", default=[0.0, 0.5, 1.0, 2.0])
    ap.add_argument(
        "--budget-h", type=float, default=5.0, help="rule 4: hours of search a game"
    )
    ap.add_argument(
        "--hare-look-s",
        type=float,
        default=0.6,
        help="rule 4 assumes this; not yet timed on the laptop",
    )
    ap.add_argument(
        "--players-every",
        type=int,
        default=4,
        help="rule 4 assumes players at every N-th look",
    )
    ap.add_argument(
        "--timed-hare-s",
        type=float,
        default=1.2,
        help="the Hare's look as timed so far (crops, processor)",
    )
    ap.add_argument("--out", type=Path)
    ap.add_argument("--verdict", nargs=2, metavar=("MARKS", "STRETCHES"))
    ap.add_argument("--tiles", help="tiles.csv of the run, for --verdict")
    ap.add_argument("--in-play", action="store_true", help="judge the marks in play")
    ap.add_argument("--still", action="store_true", help="standing finds take no place")
    ap.add_argument("--mixed", action="store_true", help="the Hare's own finds as well")
    ap.add_argument("--watch", action="store_true", help="the Hare around a few candidates, Detector B when asked")  # fmt: skip
    ap.add_argument("--fps", type=float, default=20.0, help="of the video, for --still and --watch")  # fmt: skip
    ap.add_argument("--ceiling", help="marks.csv with the path of mix0: how many marks mix1 to mix3 and a repair can reach at most")  # fmt: skip
    ap.add_argument("--called", help="watched.json of a run with --watch")
    ap.add_argument("--paths", type=Path, help="for --called: folder of chosen paths")
    ap.add_argument("--game", help="for --called: NAME=PATH_DIR=table.json=ROWS[=ROWS]")
    ap.add_argument("--ways", nargs="+", default=[], help="for --called and --passes: the chosen paths")  # fmt: skip
    ap.add_argument("--passes", help="tiles.csv of a run: write it anew for the chosen paths")  # fmt: skip
    ap.add_argument("--crop-s", type=float, default=CROP_S, help="seconds one of the Hare's crops takes, for the hours; each model has its own")  # fmt: skip
    ap.add_argument("--ball-px", type=float, help="px a model's crops are sized to the ball for (sized10: 10); none for crops of one size")  # fmt: skip
    ap.add_argument("--hare-margin", type=float, default=100, help="px beyond the outline the Hare's crops reach")  # fmt: skip
    ap.add_argument("--strong", type=Path, help="for --called: folder of the strong PC's chosen path (release-beside)")  # fmt: skip
    ap.add_argument("--rests", help="for --called: csv of places where a path rested")
    ap.add_argument("--rests-game", help="the game's name in --rests")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args(argv)
    if a.selftest:
        return selftest()
    if a.called:
        return write_called(a)
    if a.passes:
        return write_passes(a)
    if a.verdict:
        read = lambda p: list(csv.DictReader(open(p)))  # noqa: E731
        marks = read(a.verdict[0])
        if (outline := Path(a.verdict[0]).with_name("outline.json")).exists():
            within_widths(marks, json.loads(outline.read_bytes()))
        return verdict(marks, read(a.verdict[1]), read(a.tiles) if a.tiles else [], a)
    rect = (
        tuple(a.rect)
        if a.rect
        else field_band_rect(json.loads(Path(a.field).read_bytes())["polygon"], *a.size)
    )
    a.grid = Grid(rect)
    b, hare = join(a.b), join(a.hare)
    looks = sorted(t for t in b.keys() & hare.keys() if t % a.every == a.start)
    if len(looks) < 2:
        raise SystemExit(
            f"refused: {len(looks)} looks that both finders have on every {a.every}th frame"
        )
    if a.ceiling:
        with open(a.ceiling, newline="") as f:
            marks = [r for r in csv.DictReader(f) if r["in_play"] == "1"]
        got = ceiling(a.grid, b, hare, looks, marks, a.every, a.hold, a.expect_floor)
        a.out.write_text(json.dumps(got, indent=1))
        print(json.dumps(got, indent=1))
        return None
    full = sum(len(b[t]) in SAVED_FULL for t in looks)
    print(
        f"band {rect}, {len(a.grid)} tiles; looks {len(looks)}; Detector B's saved list full at {full} of them"
    )
    if a.still:
        result = run(a.grid, b, hare, looks, [], a.hold, a.expect_floor)
        still = standing(hare, looks, a.every, a.fps)
        for k in a.top:
            for clock in (False, True):
                result[f"b-hare{k}-still" + "-clock" * clock] = run_still(
                    a.grid, b, hare, looks, k, still, a.hold, a.expect_floor, a.fps, clock
                )  # fmt: skip
    elif a.mixed and not a.watch:
        result = run(a.grid, b, hare, looks, [], a.hold, a.expect_floor)
        result |= run_mixed(a.grid, b, hare, looks, a.hold, a.expect_floor)
    elif a.watch:
        from training.experiments.hare import clip_path, watch  # noqa: PLC0415

        if not a.field:
            raise SystemExit("refused: --watch needs --field")
        polygon = json.loads(Path(a.field).read_bytes())["polygon"]
        result = run(a.grid, b, hare, looks, a.pointed, a.hold, a.expect_floor)
        people = clip_path.join([Path(f) for f in a.b])[1]
        more, a.watched, what = run_watch(
            b, hare, people, looks, polygon, a.size, a.fps, a.hare_margin, a.ball_px
        )
        result |= more
        if a.mixed:
            result |= run_mixed(a.grid, b, hare, looks, a.hold, a.expect_floor)

        def kept_forms(rows, s: str, last: str = "") -> dict:
            """The forms of ``KEEP`` for the asked K, from ``rows`` in the order ``s``."""
            return {
                f"b-hare{k}{s}-prev{form}{last}": run_keep(a.grid, b, rows, looks, k, a.hold, a.expect_floor, form == "-keepc")
                for k in a.pointed if k <= KEPT_UP_TO for form in KEEP
            }  # fmt: skip

        def rarer_forms(rows, s: str, there: list, crops: int, last=SECOND) -> dict:
            """Every first path with the Hare at the looks ``there`` alone."""
            at_these = run(a.grid, b, rows, looks, a.pointed, a.hold, a.expect_floor)
            out = {f"b-hare{k}{s}-prev{last}": at_these[f"b-hare{k}-prev"] for k in a.pointed}  # fmt: skip
            out |= kept_forms(rows, s, last)
            a.watched |= {w: asked_row({"asked": there}, len(looks), crops) | {"asked_by": ""} for w in out}  # fmt: skip
            return out

        result |= kept_forms(hare, "")
        if a.pointed:
            from training.experiments.hare.field_score import crops_of  # noqa: PLC0415

            there = every_nth(looks, 2)
            whole = len(crops_of(a.size, watch.CROP, np.asarray(polygon, np.float32), a.hare_margin, a.ball_px))  # fmt: skip
            result |= rarer_forms({t: hare[t] for t in there}, "", there, whole)
        others, crops_of_other, did, looked_at = {}, {}, {}, {}
        for text in a.other:
            x, files = text.split("=", 1)
            if x not in (*OTHERS, *ORDERED):
                raise SystemExit(f"refused: {x} is none of {(*OTHERS, *ORDERED)}")
            others[x] = join(files.split(","))
            if missing := set(looks) - others[x].keys():
                raise SystemExit(f"refused: {x} has no finds at {len(missing)} looks")
            n = {json.loads(Path(f).read_bytes())["crops_per_look"] for f in files.split(",")}  # fmt: skip
            (crops_of_other[x],) = n
            if a.pointed and x in (*NARROWER, "s", "s-150"):
                more = run(a.grid, b, others[x], looks, a.pointed, a.hold, a.expect_floor)  # fmt: skip
                for k in a.pointed:
                    w = f"b-hare{k}s-prev{ORDERED[x]}" if x in ORDERED else f"b-hare{k}-prev{x}"  # fmt: skip
                    result[w] = more[f"b-hare{k}-prev"]
                    a.watched[w] = other_row(crops_of_other[x])
            if x == "s":
                more = kept_forms(others[x], "s")
                if 1 in a.pointed:
                    more[f"b-hare1s-prev-keepc{WARY_KEPT}"] = run_wary(a.grid, b, others[x], looks, 1, a.hold, a.expect_floor, waited := {})  # fmt: skip
                    print(f"the kept place of {WARY_KEPT}: {waited}")
                    more[f"b-hare1s-prev-keepc{WARY_FIELD}"] = run_wary(a.grid, b, others[x], looks, 1, a.hold, a.expect_floor, waited := {}, (polygon, a.size))  # fmt: skip
                    print(f"the kept place of {WARY_FIELD}: {waited}")
                result |= more
                a.watched |= {w: other_row(crops_of_other[x]) for w in more}
            if a.pointed and ORDERED.get(x) in RARER:
                last = ORDERED[x]
                there = every_nth(looks, RARER[last])
                between = set(looks) - set(there)
                if any(others[x][t] for t in between):
                    raise SystemExit(f"refused: {x} has finds at looks the Hare does not make")  # fmt: skip
                result |= rarer_forms(others[x], "s", there, crops_of_other[x], last)
                w = f"b-hare-mix0{last}"
                alone = {t: best(hare[t], TOP) if t not in between else [] for t in looks}  # fmt: skip
                result[w] = (alone, [0] * len(looks), sum(len(hare[t]) for t in there), 0)  # fmt: skip
                a.watched[w] = asked_row({"asked": there}, len(looks), crops_of_other[x]) | {"asked_by": ""}  # fmt: skip
                # the scorer cannot order beforehand what is searched only once the ball is lost: there the Hare's own scores do
                for k in a.pointed if last == SECOND else ():
                    if k > KEPT_UP_TO:
                        continue
                    w, more_looks = f"b-hare{k}s-prev-keepc{last}{LOST}", []  # fmt: skip
                    spare = {t: hare[t] for t in between}
                    result[w] = run_keep(a.grid, b, others[x], looks, k, a.hold, a.expect_floor, True, spare, more_looks)  # fmt: skip
                    a.watched[w] = asked_row({"asked": there + more_looks}, len(looks), crops_of_other[x]) | {"asked_by": ""}  # fmt: skip
                if last == SECOND and 1 in a.pointed:
                    w, more_looks = f"{REMEDY}{last}{LOST}", []
                    spare = {t: hare[t] for t in between}
                    result[w] = run_wary(a.grid, b, others[x], looks, 1, a.hold, a.expect_floor, waited := {}, (polygon, a.size), spare, more_looks)  # fmt: skip
                    print(f"the kept place of {w}: {waited}; the Hare at {len(more_looks)} looks more than every second")  # fmt: skip
                    a.watched[w] = asked_row({"asked": there + more_looks}, len(looks), crops_of_other[x]) | {"asked_by": ""}  # fmt: skip
                    # what the Hare found where it searched, for the path's own confirmation
                    also = set(more_looks)
                    looked_at[w] = {str(t): best(hare[t] if t in also else others[x][t], TOP) for t in looks}  # fmt: skip
            if x in ORDERED:
                continue
            rows = {t: best(others[x][t], TOP) for t in looks}
            result[f"b-hare-mix0{x}"] = (rows, [0] * len(looks), sum(len(others[x][t]) for t in looks), 0)  # fmt: skip
            a.watched[f"b-hare-mix0{x}"] = other_row(crops_of_other[x])
        for x, of in LONGER.items() if a.longer else ():
            rows = hare if of == "" else others.get(of)
            if rows is not None:
                result[f"b-hare-mix0{x}"] = ({t: best(rows[t], LONG) for t in looks}, [0] * len(looks), sum(len(rows[t]) for t in looks), 0)  # fmt: skip
            if rows is not None and of:
                a.watched[f"b-hare-mix0{x}"] = other_row(crops_of_other[of])
        if a.score_map:
            from training.experiments.hare import score_map  # noqa: PLC0415

            doc = json.loads(a.score_map.read_bytes())[a.score_map_game]
            read = score_map.through(hare, doc["map"])
            more = run_mixed(a.grid, b, read, looks, a.hold, a.expect_floor)
            result |= {f"{w}m": more[w] for w in MAPPED}
        if a.asked:
            from training.experiments.hare.field_score import crops_of  # noqa: PLC0415

            crops = len(crops_of(a.size, watch.CROP, np.asarray(polygon, np.float32), a.hare_margin, a.ball_px))  # fmt: skip
            for x, rows in ({"": hare} | others).items():
                if x in ORDERED:
                    continue
                w = f"b-hare-h{x}"
                result[w], did[w] = run_asked(a.grid, b, rows, looks, a.hold, a.expect_floor)  # fmt: skip
                a.watched[w] = asked_row(did[w], len(looks), crops_of_other.get(x, crops))  # fmt: skip
    else:
        result = run(a.grid, b, hare, looks, a.top, a.hold, a.expect_floor)
    table = tiles_table(result, a.every, a)
    for row in table:
        print("  " + ", ".join(f"{k} {v}" for k, v in row.items()))
    a.out.mkdir(parents=True, exist_ok=True)
    if a.watch:
        (a.out / "watched.json").write_text(json.dumps(what))
        if a.asked:
            (a.out / "asked.json").write_text(json.dumps(did))
        for w, rows in looked_at.items():
            (a.out / f"hare-{w}.json").write_text(json.dumps({"every": a.every, "frames": rows}))  # fmt: skip
    with open(a.out / "tiles.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(table[0]))
        wr.writeheader()
        wr.writerows(table)
    for w, (frames, *_) in result.items():
        doc = {
            "way": w,
            "every": a.every,
            "band": rect,
            "frames": {str(t): rows for t, rows in frames.items()},
        }
        if a.watch and w in what:
            doc["whole"] = what[w][
                "whole"
            ]  # Detector B's looks; clip_path --repair starts there
        (a.out / f"{w}.json").write_text(json.dumps(doc))
    if a.marks:
        marks = list(csv.DictReader(open(a.marks)))
        rows = at_marks(result, marks, looks, a.every, a.match_px)
        if a.still:
            mark_standing(rows, marks, hare, still)
        print_marks(rows, list(result))
        with open(a.out / "at_marks.csv", "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0]))
            wr.writeheader()
            wr.writerows(rows)


if __name__ == "__main__":
    main()
