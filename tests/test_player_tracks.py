"""Player tracking on short clips: short tracks, joining and scoring."""

import numpy as np
import pytest

from training.player_tracks.detect import merge_boxes, tile_origins
from training.player_tracks.numbers import clean, vote
from training.player_tracks.scoring import score_tracks
from training.player_tracks.tracking import Settings, split_numbers, track_clip

FIELD = [[0, 0], [2000, 0], [2000, 1000], [0, 1000]]
STEP = 0.1


def box(x, foot, height=100, score=0.9):
    return [x - 20, foot - height, x + 20, foot, score]


def clip(paths, seconds=6.0):
    """``paths``: ``[(team, function of time -> (x, foot, score) or None)]``."""
    samples = []
    for i in range(round(seconds / STEP)):
        t = i * STEP
        seen = [(team, at) for team, path in paths if (at := path(t)) is not None]
        boxes = np.array([box(x, y, score=s) for _, (x, y, s) in seen]).reshape(-1, 5)
        samples.append(
            (
                i,
                t,
                boxes,
                [team for team, _ in seen],
                [None] * len(seen),
                [None] * len(seen),
            )
        )
    return samples


def test_crossing_opponents_keep_their_own_tracks():
    paths = [
        ("white", lambda t: (300 + 150 * t, 500, 0.9)),
        ("navy", lambda t: (1200 - 150 * t, 500, 0.9)),
    ]
    tracks, _ = track_clip(clip(paths), FIELD)
    assert len(tracks) == 2
    assert all(len(set(t.teams)) == 1 for t in tracks)


def test_long_occlusion_is_rejoined_once():
    path = ("white", lambda t: None if 2 < t < 4 else (300 + 60 * t, 500, 0.9))
    tracks, joins = track_clip(clip([path]), FIELD)
    assert len(tracks) == 1
    assert len(joins) == 1


def test_teammates_who_disappear_together_are_left_broken():
    # Both vanish at one spot and reappear side by side: nothing says who is who.
    def path(side):
        return lambda t: (
            None if 2 < t < 3 else (600 + side * (15 if t <= 2 else 25), 500, 0.9)
        )

    samples = clip([("white", path(-1)), ("white", path(1))])
    _, joins = track_clip(samples, FIELD)
    assert joins == []


def test_looks_settle_teammates_who_disappear_together():
    # Both vanish for 2 s side by side; each looks different, so both are rejoined.
    def path(side):
        return lambda t: (
            None if 2 < t < 4 else (600 + side * (15 if t <= 2 else 25), 500, 0.9)
        )

    def looks(piece, at_end):
        boxes = piece.boxes[-3:] if at_end else piece.boxes[:3]
        left = np.mean([b[0] + b[2] for b in boxes]) / 2 < 600
        return np.array([1.0, 0.0]) if left else np.array([0.0, 1.0])

    samples = clip([("white", path(-1)), ("white", path(1))])
    tracks, joins = track_clip(samples, FIELD, looks=looks)
    assert len(joins) == 2 and len(tracks) == 2
    for track in tracks:
        sides = {(b[0] + b[2]) / 2 < 600 for b in track.boxes}
        assert len(sides) == 1


def test_one_track_never_has_two_boxes_in_a_frame():
    paths = [("white", lambda t, k=k: (500 + 70 * k, 500, 0.9)) for k in range(4)]
    tracks, _ = track_clip(clip(paths), FIELD)
    assert len(tracks) == 4
    assert all(len(t.frames) == len(set(t.frames)) for t in tracks)


def test_opposite_teams_are_never_joined():
    paths = [
        ("white", lambda t: (500, 500, 0.9) if t <= 2 else None),
        ("navy", lambda t: (505, 500, 0.9) if t >= 3 else None),
    ]
    tracks, joins = track_clip(clip(paths), FIELD)
    assert len(tracks) == 2 and joins == []


def test_weak_boxes_continue_but_never_start_a_track():
    fading = ("white", lambda t: (500, 500, 0.9 if t < 2 else 0.15))
    ghost = ("white", lambda t: (1200, 500, 0.15))
    tracks, _ = track_clip(clip([fading, ghost]), FIELD)
    assert len(tracks) == 1
    assert tracks[0].times[-1] == pytest.approx(5.9)


def test_people_off_the_field_are_dropped():
    tracks, _ = track_clip(clip([(None, lambda t: (500, 1020, 0.9))]), FIELD)
    assert tracks == []


def test_settings_can_disable_joining():
    path = ("white", lambda t: None if 2 < t < 4 else (300, 500, 0.9))
    tracks, joins = track_clip(clip([path]), FIELD, Settings(), join=False)
    assert len(tracks) == 2 and joins == []


def test_score_counts_breaks_wrong_joins_and_misses():
    reference = {
        f: [("a", 100, 500, True), ("b", 900, 500, True), ("c", 1500, 500, False)]
        for f in range(4)
    }
    a, b, c = (np.array(box(x, 500)[:4]) for x in (100, 900, 1500))
    tracks = {
        0: [(1, a), (2, b), (9, c)],
        1: [(1, a), (2, b), (9, c)],
        2: [(1, b), (3, a)],  # track 1 moves from a to b
        3: [(1, b)],  # a is missed
    }
    score = score_tracks(reference, tracks)
    assert score["detected"] == pytest.approx(7 / 8)
    assert [(w["track"], w["from"], w["to"]) for w in score["wrong_joins"]] == [
        (1, "a", "b")
    ]
    assert score["extra_per_frame"] == 0
    assert score["tracks_per_player"] == 2
    assert [m[1] for m in score["missed"]] == ["a"]
    # Best one-to-one pairing agrees on 4 of 8 reviewed and 7 predicted rows.
    assert score["idf1"] == pytest.approx(2 * 4 / 15)


def test_perfect_tracks_score_one():
    reference = {f: [("a", 100, 500, True)] for f in range(3)}
    tracks = {f: [(7, np.array(box(100, 500)[:4]))] for f in range(3)}
    score = score_tracks(reference, tracks)
    assert score["idf1"] == score["detected"] == score["tracks_per_player"] == 1


def test_merge_keeps_the_stronger_duplicate():
    merged = merge_boxes([box(100, 500, score=0.4), box(102, 500, score=0.8)])
    assert merged[:, 4].tolist() == [0.8]
    assert merge_boxes([]).shape == (0, 5)


def test_tiles_reach_both_frame_edges():
    polygon = np.array([[0, 400], [7680, 1600]])
    origins = tile_origins(polygon, 7680, 2160, 2560)
    assert min(x for x, _ in origins) == 0
    assert max(x for x, _ in origins) + 2560 >= 7680


def test_number_needs_several_agreeing_reads():
    assert vote([clean("24", 0.9)] * 2) is None
    assert vote([clean("24", 0.9)] * 4 + [clean("2", 0.9)] * 4) == "24"
    assert vote([clean("24", 0.9)] * 4 + [clean("15", 0.9)] * 4) is None
    assert clean("1a", 0.9) is None and clean("24", 0.2) is None


def numbered(path, number):
    samples = clip([("white", path)])
    return [(*s[:5], [clean(number, 0.9)] * len(s[2])) for s in samples]


def test_same_number_joins_across_a_long_gap():
    samples = numbered(
        lambda t: None if 1.5 < t < 4.5 else (300 + 250 * t, 500, 0.9), "24"
    )
    tracks, joins = track_clip(samples, FIELD)
    assert len(tracks) == 1 and len(joins) == 1
    assert tracks[0].number() == "24"


def test_track_that_changes_number_is_split():
    samples = numbered(lambda t: (500, 500, 0.9), "24")
    half = len(samples) // 2
    samples = [
        (*s[:5], [clean("24" if i < half else "16", 0.9)])
        for i, s in enumerate(samples)
    ]
    tracks, joins = track_clip(samples, FIELD)
    assert [t.number() for t in sorted(tracks, key=lambda t: t.frames[0])] == [
        "24",
        "16",
    ]
    assert joins == []
    assert sum(len(p.frames) for p in split_numbers(tracks)) == len(samples)


def test_involvement_credits_the_closest_player_on_each_team():
    from training.player_tracks.analyze import Player
    from training.player_tracks.events import involvement

    def frame(time, ball, spots):
        players = [
            Player(np.zeros(4), np.zeros(2), np.asarray(p, float), None, track)
            for track, p in spots
        ]
        pitch = None if ball is None else np.asarray(ball, float)
        return {"time": time, "players": players, "pitch": pitch}

    # Pitch units are fractions of a 100 x 50 m field; 0.01 = 1 m along its length.
    near, far, rival = (1, (0.51, 0.5)), (2, (0.52, 0.5)), (3, (0.6, 0.5))
    frames = [frame(0.2 * i, (0.5, 0.5), [near, far, rival]) for i in range(5)]
    frames += [frame(1.0 + 0.2 * i, None, [near, far, rival]) for i in range(3)]
    frames += [frame(1.6 + 0.2 * i, (0.5, 0.5), [near, far, rival]) for i in range(3)]
    teams = {1: "white", 2: "white", 3: "navy"}
    rows, measured = involvement(frames, teams, [], [], (100, 50), max_gap=0.31)
    got = {r["track"]: r for r in rows}
    # Unmeasured samples neither end nor start a spell; the rival is 10 m away.
    assert got[1]["involvements"] == 1 and got[1]["team_rank"] == 1
    assert got[2]["involvements"] == 0 and got[2]["within_reach_seconds"] > 0
    assert got[3]["involvements"] == 0
    assert measured > 0


def test_human_answers_find_breaks_wrong_joins_and_ball_owners():
    from training.player_tracks.scoring import score_human

    tracks = [
        {"id": 1, "frames": [10, 20], "boxes": [[0, 0, 1, 1], [5, 5, 6, 6]]},
        {"id": 2, "frames": [30], "boxes": [[9, 9, 10, 10]]},
    ]
    manifest = {
        "items": [
            {"id": "p1", "kind": "pair", "a": [10, 0, 0], "b": [20, 5, 5]},
            {"id": "p2", "kind": "pair", "a": [20, 5, 5], "b": [30, 9, 9]},
            {"id": "p3", "kind": "pair", "a": [10, 0, 0], "b": [30, 9, 9]},
            {"id": "p4", "kind": "pair", "a": [10, 0, 0], "b": [99, 1, 1]},
            {"id": "p5", "kind": "pair", "a": [20, 5, 5], "b": [30, 9, 9]},
            {"id": "p6", "kind": "pair", "a": [10, 0, 0], "b": [30, 9, 9]},
            {"id": "b1", "kind": "ball", "letters": {"1": [30, 9, 9]}},
        ]
    }
    labels = [
        {"item": "p1", "answer": "different"},  # one track: a wrong join
        {"item": "p2", "answer": "same"},  # two tracks: a break
        {"item": "p3", "answer": "different"},  # two tracks: right
        {"item": "p4", "answer": "same"},  # box not in this run
        {"item": "p5", "answer": "b_mixed"},  # B shows two people: not a pair answer
        {"item": "p6", "answer": "not_player"},
        {"item": "b1", "answer": "player", "box": [30, 9, 9]},
    ]
    got = score_human(tracks, manifest, labels)
    assert got["mixed"] == ["p5 B"] and got["pairs"]["piece mixed"] == 1
    assert got["not_player"] == ["p6"]
    assert got["wrong_joins"] == ["p1"] and got["breaks"] == ["p2"]
    assert got["pairs"]["different, apart"] == 1 and got["pairs"]["not kept"] == 1
    assert got["on_ball"] == {2: 1}


def test_unnamed_piece_goes_to_the_numbered_player_it_looks_like():
    # Two numbered teammates; #24 leaves the field for a while, during which an
    # unnamed piece with #24's look appears far from where #24 was last seen.
    def stays(x):
        return lambda t: (x, 500, 0.9)

    def leaves(t):
        # Off for 12 s: longer than ordinary joining allows.
        return None if 2 <= t < 14 else (300 + 10 * t, 500, 0.9)

    def returns(t):
        return (1000, 500, 0.9) if 8.5 <= t < 10 else None

    samples = clip(
        [("white", leaves), ("white", stays(900)), ("white", returns)], seconds=16.0
    )
    labelled = []
    for s in samples:
        reads = []
        for b in s[2]:
            x = (b[0] + b[2]) / 2
            reads.append(
                clean("24", 0.9) if x < 600 else clean("16", 0.9) if x == 900 else None
            )
        labelled.append((*s[:5], reads))

    def looks(piece, at_end):
        x = np.mean([(b[0] + b[2]) / 2 for b in piece.boxes])
        return np.array([0.0, 1.0]) if x == 900 else np.array([1.0, 0.0])

    off = Settings(gallery=False)
    on = Settings(gallery=True)
    before, _ = track_clip(labelled, FIELD, off, looks=looks)
    after, joins = track_clip(labelled, FIELD, on, looks=looks)
    assert len(after) == len(before) - 1
    assert [j["number"] for j in joins if j.get("by") == "gallery"] == ["24"]
    # A player is never in two places at once.
    for track in after:
        assert len(set(track.frames)) == len(track.frames)


def test_box_over_two_players_is_cut_off_where_one_hides_behind_the_other():
    # An opponent passes behind a player: for 0.6 s the detector draws one wide
    # box over both and nothing for the hidden one, then the opponent reappears.
    from training.player_tracks.tracking import join_candidates

    samples = []
    for i in range(60):
        t = i * STEP
        hidden = 2.0 <= t < 2.6
        if hidden:
            boxes, teams = [[470, 400, 560, 500, 0.9]], ["white"]
        else:
            boxes, teams = [box(500, 500), box(530, 500)], ["white", "navy"]
        n = len(boxes)
        samples.append((i, t, np.array(boxes, float), teams, [None] * n, [None] * n))

    def player_pieces(cfg):
        pieces = join_candidates(samples, FIELD, cfg)
        return sorted(
            (round(p.times[0], 1), round(p.times[-1], 1))
            for p in pieces
            if p.boxes[0][0] < 485
        )

    plain = player_pieces(Settings())
    cut = player_pieces(Settings(absorb=True))
    assert plain == [(0.0, 5.9)]  # one piece runs straight through the wide box
    assert cut == [(0.0, 1.9), (2.0, 2.5), (2.6, 5.9)]
