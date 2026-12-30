"""Player tracking on short clips: short tracks, joining and scoring."""

from dataclasses import replace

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


def test_field_motion_carries_a_runner_across_a_short_gap():
    # 300 px/s is about 5 m/s; unseen for 1 s, the runner comes back 3 heights on.
    path = ("white", lambda t: None if 2 < t < 3 else (300 + 300 * t, 500, 0.9))
    cfg = Settings(metres=True, metres_join=True)
    tracks, joins = track_clip(clip([path]), FIELD, cfg, join=False)
    assert len(tracks) == 1
    assert len(tracks[0].spots) == len(tracks[0].boxes)
    # The field state follows the runner: about 300 px/s in fallback metres.
    assert abs(tracks[0].state[2] / 0.018 - 300) < 30


def test_pipelined_tiles_find_the_same_boxes_as_tile_by_tile():
    from training.player_tracks.detect import TilePipeline, detect_tiles

    class Model:
        """Stand-in detector: boxes depend on the tile's pixels; one is another class,
        one too weak, one touches the tile edge."""

        def get_inputs(self):
            return [type("Input", (), {"name": "images"})()]

        def run(self, _, feed):
            blob = feed["images"]
            shade = float(blob[0, 0, 600:700, 600:700].mean())
            rows = [
                [500 + 300 * shade, 600, 560 + 300 * shade, 700, 0.2 + shade, 0],
                [100, 100, 150, 200, 0.9, 1],
                [300, 300, 340, 380, 0.05, 0],
                [0, 640, 40, 720, 0.8, 0],
            ]
            return [np.array([rows], dtype=np.float32)]

    rng = np.random.default_rng(1)
    polygon = np.array(FIELD, float) * [3.8, 1.6] + [100, 300]
    images = [rng.integers(0, 255, (2160, 7680, 3), dtype=np.uint8) for _ in range(2)]
    tiles = [2560, 1920, 1280]
    model = Model()
    expected = []
    for image in images:
        h, w = image.shape[:2]
        expected.append(
            {
                str(t): detect_tiles(image, model, tile_origins(polygon, w, h, t), t)
                for t in tiles
            }
        )
    got = [
        found
        for _, _, found in TilePipeline(model, polygon, tiles, workers=3).frames(
            enumerate(images)
        )
    ]
    assert len(got) == 2
    for want, have in zip(expected, got, strict=True):
        for t in want:
            assert np.allclose(np.array(want[t]), np.array(have[t]))


def test_physics_keeps_a_walker_and_a_runner_apart():
    # A teammate walking right is replaced, at the same spot, by one running left.
    def walker(t):
        return (300 + 60 * t, 500, 0.9) if t <= 2.0 else None

    def runner(t):
        return (440 - 300 * (t - 2.1), 500, 0.9) if 2.05 < t <= 4.5 else None

    paths = [("white", walker), ("white", runner)]
    plain, _ = track_clip(
        clip(paths, 5.0), FIELD, Settings(metres=True, metres_join=True)
    )
    cfg = Settings(metres=True, metres_join=True, physics=True)
    limited, _ = track_clip(clip(paths, 5.0), FIELD, cfg)
    assert len(plain) == 1
    assert len(limited) == 2


def test_crops_are_kept_beside_the_npz_and_older_files_can_be_split(
    tmp_path, monkeypatch
):
    import sys

    import cv2

    import training.data_prep.segment_decode as decode
    from training.player_tracks import appearance

    rng = np.random.default_rng(3)
    images = {g: rng.integers(0, 255, (400, 800, 3), dtype=np.uint8) for g in (10, 12)}
    boxes = {
        10: np.array([[100, 100, 140, 200, 0.9], [300, 150, 330, 240, 0.8]]),
        12: np.array([[110, 105, 150, 205, 0.9]]),
    }
    header = {
        "clip": "c.mp4",
        "offset": 0,
        "rotation": 0,
        "polygon": [[0, 0], [800, 0], [800, 400], [0, 400]],
    }
    monkeypatch.setattr(appearance, "load_boxes", lambda path: (dict(header), boxes))
    monkeypatch.setattr(
        decode,
        "iter_frames_from_clip",
        lambda clip, wanted, rot: ((g, images[g]) for g in sorted(wanted.values())),
    )
    out = tmp_path / "crops.npz"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "appearance",
            "--clip",
            str(tmp_path / "c.mp4"),
            "--boxes",
            "b.jsonl",
            "--output",
            str(out),
        ],
    )
    appearance.main()
    data = np.load(out)
    crops = appearance.load_crops(out)
    assert crops.shape == (3, 192, 96, 3) and "crops" not in data.files
    want = cv2.resize(
        images[12][105:205, 110:150], appearance.CROP, interpolation=cv2.INTER_AREA
    )
    assert np.array_equal(crops[2], want)
    assert [int(r[0]) for r in data["rows"]] == [10, 10, 12]
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "crops.crops.npy",
        "crops.npz",
    ]
    whole = np.array(crops)
    del crops

    # An older file kept its crops inside the .npz; splitting moves them out.
    old = tmp_path / "old.npz"
    np.savez_compressed(
        old,
        rows=data["rows"],
        colours=data["colours"],
        header=data["header"],
        crops=whole,
    )
    monkeypatch.setattr(sys, "argv", ["appearance", "--split", str(old)])
    appearance.main()
    assert np.array_equal(np.load(tmp_path / "old.crops.npy"), whole)
    with np.load(old) as rewritten:
        assert "crops" not in rewritten.files


def occlusion_clip(seconds=7.0):
    """A teammate walks right behind one walking left; for 2 s only one box shows both."""
    samples = []
    for i in range(round(seconds / STEP)):
        t = i * STEP
        back, front = 450 + 50 * t, 750 - 50 * t
        behind = [back - 20, 400, back + 20, 500, 0.9]
        ahead = [front - 24, 440, front + 24, 560, 0.9]
        if abs(back - front) < 100:  # the detector draws one box over both
            both = [min(behind[0], ahead[0]), 400, max(behind[2], ahead[2]), 560, 0.9]
            boxes = [both]
        else:
            boxes = [behind, ahead]
        n = len(boxes)
        samples.append((i, t, np.array(boxes), ["white"] * n, [None] * n, [None] * n))
    return samples


def test_hidden_player_is_carried_along_their_path():
    plain = Settings(metres=True)
    carried = Settings(metres=True, hide_seconds=4.0, combined_width=1.5)
    before, _ = track_clip(occlusion_clip(), FIELD, plain, join=False)
    after, _ = track_clip(occlusion_clip(), FIELD, carried, join=False)
    assert len(before) == 3  # the hidden player is lost and starts again
    assert len(after) == 2
    # Each track keeps one direction: nobody swaps onto the other player.
    for track in after:
        xs = [(b[0] + b[2]) / 2 for b in track.boxes]
        assert np.sign(xs[4] - xs[0]) == np.sign(xs[-1] - xs[-5]) != 0


def test_inner_player_box_survives_only_when_asked_and_there_is_room():
    from training.player_tracks.shape import whole_players

    wide = [100, 100, 190, 200, 0.8]  # one box over two players
    inner = [100, 100, 150, 200, 0.4]  # the left player's own box
    narrow = [110, 100, 170, 200, 0.4]  # same player, arms left out
    boxes = np.array([wide, inner])
    ratio = np.ones(2)
    assert whole_players(boxes, ratio) == [0]
    assert whole_players(boxes, ratio, aspect=0.5) == [0, 1]
    single = np.array([[100, 100, 172, 200, 0.8], narrow])
    assert len(whole_players(single, ratio, aspect=0.5)) == 1


def test_wide_box_over_two_players_is_split_by_their_paths():
    plain, split = Settings(), Settings(split_wide=1.2, split_seconds=3.0)
    before, _ = track_clip(occlusion_clip(), FIELD, plain, join=False)
    after, _ = track_clip(occlusion_clip(), FIELD, split, join=False)
    assert len(after) == 2
    for track in after:
        xs = [(b[0] + b[2]) / 2 for b in track.boxes]
        assert np.sign(xs[4] - xs[0]) == np.sign(xs[-1] - xs[-5]) != 0
        assert all(b[2] - b[0] < 60 for b in track.boxes)  # never the box over both
    # Each wide box is shared: one side keeps its detector key, the other has none.
    made_up = sum(k is None for t in after for k in t.keys)
    assert made_up > 0
    assert len(before) >= 2


def test_wide_box_is_trimmed_to_the_player_beside_the_inner_box():
    from training.player_tracks.shape import trim_wide

    boxes = np.array([[100, 100, 190, 200, 0.8], [100, 100, 150, 200, 0.4]])
    out, changed = trim_wide(boxes, [0, 1], aspect=0.45)
    assert changed == [0]
    assert out[0].tolist() == [145, 100, 190, 200, 0.8]  # the right-hand player
    assert out[1].tolist() == boxes[1].tolist()


def test_inner_box_the_detector_drew_is_one_side_of_a_split():
    samples = []
    for i, t, boxes, *rest in occlusion_clip():
        boxes = np.asarray(boxes, dtype=float)
        extra = np.full((len(boxes), 6), np.nan)
        extra[:, :2] = boxes[:, :2]
        if len(boxes) == 1:  # the detector also drew the front player alone
            front = 750 - 50 * t
            extra[0, 2:] = [front - 24, 440, front + 24, 560]
        samples.append((i, t, np.column_stack([boxes, extra]), *rest))
    cfg = Settings(split_wide=1.0, split_inner=True, split_seconds=3.0)
    tracks, _ = track_clip(samples, FIELD, cfg, join=False)
    assert len(tracks) == 2
    for track in tracks:
        xs = [(b[0] + b[2]) / 2 for b in track.boxes]
        assert np.sign(xs[4] - xs[0]) == np.sign(xs[-1] - xs[-5]) != 0


def test_kits_give_no_lean_far_from_both_when_capped():
    from training.player_tracks.appearance import Kits

    rng = np.random.default_rng(0)
    a = rng.normal([0, 0], 0.3, (50, 2))
    b = rng.normal([4, 0], 0.3, (50, 2))
    far = np.array([[-10.0, 0.0]])  # far beyond A: clearly nearer A, near neither
    plain = Kits(np.r_[a, b])
    capped = Kits(np.r_[a, b], lean_cap=1.2)
    assert plain.assign(far)[0] is not None and plain.assign(far)[0].startswith("~")
    assert capped.assign(far) == [None]
    assert capped.assign(a[:3]) == plain.assign(a[:3])


def test_piece_kits_leave_a_third_kit_without_a_team():
    # Kit features ride on each sample: one player near kit A, one far from both
    # (an official) whose boxes still lean to A one by one.
    paths = [
        ("A", lambda t: (300 + 100 * t, 500, 0.9)),
        ("~A", lambda t: (1500 - 100 * t, 700, 0.9)),
    ]
    samples = [
        (*s, np.array([[0.0, 0.0] if team == "A" else [2.0, 9.0] for team in s[3]]))
        for s in clip(paths)
    ]
    kits = {"centres": [[0.0, 0.0], [4.0, 0.0]], "radius": [1.0, 1.0]}
    off, _ = track_clip(samples, FIELD, Settings(piece_kits=False), kits=kits)
    on, _ = track_clip(samples, FIELD, Settings(piece_kits=True), kits=kits)
    assert sorted(str(t.team_hint()) for t in off) == ["A", "A"]
    teams = sorted(str(t.team()) for t in on)
    hints = sorted(str(t.team_hint()) for t in on)
    assert teams == ["A", "None"] and hints == ["A", "other"]


def test_one_sure_read_of_a_misread_prone_digit_names_only_when_asked():
    from training.player_tracks.tracking import Piece

    piece = Piece(teams=["A"] * 4)
    piece.times = [0.0, 1.0]
    piece.reads = [None, ("7", 0.95 * 0.7, False, 0.95)]  # number, weight, crowded, raw
    roster = {"A": {"7"}}
    assert clean("7", 0.95) == ("7", 0.95 * 0.7)
    assert clean("7", 0.95, scale=False, raw=True) == ("7", 0.95, 0.95)
    assert piece.shirt(roster, 0.85) is None
    assert piece.shirt(roster, 0.85, raw_sure=0.9) == "7"
    assert piece.shirt(roster, 0.85, raw_sure=0.97) is None


def test_unnamed_middle_piece_is_not_stranded_by_a_same_number_join():
    def seen(t):
        return None if 1.5 < t < 3.2 or 4.5 < t < 6.2 else (300 + 100 * t, 500, 0.9)

    samples = clip([("white", seen)], seconds=8.0)
    samples = [
        (*s[:5], [clean("24", 0.9) if not 3.2 <= s[1] <= 4.5 else None] * len(s[2]))
        for s in samples
    ]
    none = Settings(shirt_defer=0.0, splice=False)
    plain, _ = track_clip(samples, FIELD, none)
    deferred, _ = track_clip(samples, FIELD, replace(none, shirt_defer=1.0))
    both_ends = replace(none, splice=True, splice_one_end=False, splice_limit=0.0)
    spliced, joins = track_clip(samples, FIELD, both_ends)
    default, _ = track_clip(samples, FIELD)
    assert len(plain) == 2  # the number joined the outer pieces past the middle one
    assert len(deferred) == 1
    assert len(spliced) == 1 and joins[-1]["by"] == "splice"
    assert len(default) == 1


def test_a_short_piece_is_never_called_a_third_kit():
    from training.player_tracks.tracking import Piece, PieceKits

    judge = PieceKits([[0.0, 0.0], [4.0, 0.0]], [1.0, 1.0], 1.0, 5, min_other=20)
    far = [np.array([2.0, 9.0])]
    short = Piece(frames=list(range(8)), kits=far * 8)
    long = Piece(frames=list(range(30)), kits=far * 30)
    near = Piece(frames=list(range(8)), kits=[np.array([0.2, 0.0])] * 8)
    assert judge.verdict(short) == "unsure"
    assert judge.verdict(long) == "other"
    assert judge.verdict(near) == "A"


def test_field_camera_round_trips_and_measures_height(tmp_path):
    from training.player_tracks.camera import FieldCamera

    camera = FieldCamera(
        length_m=85.0,
        width_m=59.0,
        position=(42.0, -5.0, 5.0),
        angles=(-0.07, 0.47, 0.03),
        focal=2420.0,
        vertical_scale=0.94,
        centre=(3840.0, 1080.0),
        lens=(-0.003, -0.15, 0.1),
    )
    camera.save(tmp_path / "camera.json", {"source": "test"})
    camera = FieldCamera.load(tmp_path / "camera.json")
    spots = np.array([[0, 0], [85, 0], [42, 30], [5, 55], [80, 58]], float)
    feet = camera.world_to_image(spots)
    assert np.allclose(camera.image_to_world(feet), spots, atol=1e-6)
    heads = camera.world_to_image(spots[2:3], height=1.6)
    box = [feet[2, 0] - 10, heads[0, 1], feet[2, 0] + 10, feet[2, 1]]
    assert abs(camera.heights([box])[0] - 1.6) < 0.05
    assert np.isnan(camera.image_to_world([[3840, -2000]])).all()
