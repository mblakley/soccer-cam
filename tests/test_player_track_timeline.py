"""One timeline over several clips, and the joining that scales to a whole game."""

import json

import numpy as np
import pytest

from training.player_tracks import game_chains, game_compare, long_join, timeline
from training.player_tracks.numbers import Reader
from training.player_tracks.run import reading_settings
from training.player_tracks.tracking import Piece, Settings, join_cost, track_clip

FIELD = [[0, 0], [4000, 0], [4000, 2000], [0, 2000]]
LONG = (long_join.join_pieces, long_join.splice_gaps)


def scene(seed, players=10, frames=700):
    """Players who wander, drop out, cross and now and then show their number."""
    rng = np.random.default_rng(seed)
    place = np.column_stack(
        [rng.uniform(300, 1500, players), rng.uniform(400, 1200, players)]
    )
    speed = rng.normal(0, 60, (players, 2))
    gone = np.zeros(players, dtype=int)
    samples = []
    for i in range(frames):
        speed += rng.normal(0, 25, speed.shape)
        speed = np.clip(speed, -150, 150)
        place = np.clip(place + 0.1 * speed, 150, 1800)
        gone = np.maximum(gone - 1, 0)
        lost = rng.random(players) < 0.012
        gone[lost] = rng.integers(3, 90, lost.sum())
        seen = np.flatnonzero(gone == 0)
        boxes, teams, colours, reads = [], [], [], []
        for p in seen:
            x, y = place[p] + rng.normal(0, 2, 2)
            boxes.append([x - 20, y - 100, x + 20, y, 0.9])
            side = "AB"[p % 2]
            teams.append(side if rng.random() < 0.9 else "~" + side)
            colours.append(np.eye(3)[p % 2] + rng.normal(0, 0.02, 3))
            number = str(10 + p // 2)
            if rng.random() < 0.002:  # a misread
                number = str(10 + int(rng.integers(0, players // 2)))
            reads.append((number, 0.95, 0.95) if rng.random() < 0.03 else None)
        samples.append(
            (i, i * 0.1, np.array(boxes).reshape(-1, 5), teams, colours, reads)
        )
    return samples


@pytest.mark.parametrize("seed", range(6))
def test_game_long_joining_matches_the_single_clip_joining(seed):
    one, one_joins = track_clip(scene(seed), FIELD, Settings())
    two, two_joins = track_clip(scene(seed), FIELD, Settings(), joiner=LONG)
    assert two_joins == one_joins
    assert [p.frames for p in two] == [p.frames for p in one]
    assert [p.known for p in two] == [p.known for p in one]


def write_clip(folder, name, offset, start, end, xs):
    """A tiny clip: one white and one black player walking right."""
    rows, colours, crops, reads = [], [], [], {}
    for n, frame in enumerate(range(start, end, 2)):
        for k, shade in enumerate((230, 20)):
            x = xs[k] + 2 * n
            foot = 500 + 300 * k
            rows.append([frame, x - 20, foot - 100, x + 20, foot, 0.9])
            colours.append(np.eye(15)[12 if k == 0 else 14])
            crop = np.full((192, 96, 3), shade, dtype=np.uint8)
            crop[: 10 + (n % 3)] = 120
            crops.append(crop)
            if k == 0:
                reads[str(len(rows) - 1)] = ["12", 0.95]
    header = {
        "clip": f"{name}.mp4",
        "model_sha256": "x",
        "offset": offset,
        "start": start,
        "end": end,
        "stride": 2,
        "size": [4000, 2000],
        "polygon": FIELD,
    }
    path = folder / f"{name}-crops.npz"
    np.savez_compressed(
        path, rows=np.array(rows), colours=np.array(colours), header=json.dumps(header)
    )
    np.save(folder / f"{name}-crops.crops.npy", np.array(crops))
    (folder / f"{name}-numbers.json").write_text(json.dumps(reads))
    return {"crops": path.name, "fps": 20.0, "numbers": f"{name}-numbers.json"}


def test_two_clips_are_one_timeline(tmp_path):
    first = write_clip(tmp_path, "seg00", 0, 0, 100, (300, 300))
    second = write_clip(tmp_path, "seg01", 100, 100, 200, (400, 400))
    listed = tmp_path / "clips.json"
    listed.write_text(json.dumps([second, first]))
    out = tmp_path / "game-tracks.json"
    result = timeline.track(timeline.read_clips(listed), Settings(), out)
    assert len(result["tracks"]) == 2
    for track in result["tracks"]:
        assert track["frames"] == list(range(0, 200, 2))
    assert [c["first_row"] for c in result["clips"]] == [0, 100]
    assert [c["begins_s"] for c in result["clips"]] == [0.0, 5.0]
    assert sorted(t["number"] or "" for t in result["tracks"]) == ["", "12"]
    assert result["kit"] == {t: result["kit"][t] for t in "AB"}
    assert json.loads(out.read_text())["schema"] == "player_tracks/1"


def test_a_break_between_clips_keeps_its_length(tmp_path):
    first = write_clip(tmp_path, "seg00", 0, 0, 100, (300, 300))
    later = write_clip(tmp_path, "seg02", 4000, 4000, 4100, (900, 900))
    clips = [
        {**c, "crops": tmp_path / c["crops"], "numbers": tmp_path / c["numbers"]}
        for c in (first, later)
    ]
    samples, header, rows, crops = timeline.load_game_samples(clips, Settings())
    times = [s[1] for s in samples]
    assert times[50] - times[49] == pytest.approx((4000 - 98) / 20.0)
    assert header["clips"][1]["begins_s"] == 200.0
    assert len(crops) == len(rows) == 200
    assert (
        crops[100][100, 50, 0]
        == np.load(tmp_path / "seg02-crops.crops.npy")[0][100, 50, 0]
    )


def test_crops_are_read_across_files_and_reopened(tmp_path):
    first = write_clip(tmp_path, "seg00", 0, 0, 20, (300, 300))
    second = write_clip(tmp_path, "seg01", 20, 20, 40, (400, 400))
    paths = [tmp_path / c["crops"] for c in (first, second)]
    crops = timeline.GameCrops(paths, [20, 20], reopen=3)
    whole = np.concatenate(
        [np.load(tmp_path / f"seg{k:02d}-crops.crops.npy") for k in (0, 1)]
    )
    for i in (0, 39, 20, 19, 1, 38):
        assert (crops[i] == whole[i]).all()
    with pytest.raises(IndexError):
        crops[40]


def test_whole_game_and_per_clip_tracks_are_measured_alike():
    one = {"team": "white", "number": "9", "frames": [0, 4], "boxes": []}
    got = game_compare.measure([[one], [dict(one, frames=[8])]])
    assert got["named_share"] == 1.0
    assert got["pieces_per_numbered_player"] == {"mean": 2.0, "median": 2.0}
    assert got["same_number_at_once"]["frames"] == 0
    got = game_compare.measure([[one, one]])
    assert got["same_number_at_once"]["frames"] == 2
    assert got["on_field"]["white"]["median"] == 2.0


def test_whole_game_tracks_load_with_each_clips_reads(tmp_path):
    clips = [
        write_clip(tmp_path, "seg00", 0, 0, 100, (300, 300)),
        write_clip(tmp_path, "seg01", 100, 100, 200, (400, 400)),
    ]
    listed = tmp_path / "clips.json"
    listed.write_text(json.dumps(clips))
    out = tmp_path / "game-tracks.json"
    timeline.track(timeline.read_clips(listed), Settings(), out)

    class Camera:
        length_m, width_m = 100.0, 60.0

        def image_to_world(self, pixels):
            return np.asarray(pixels, float) / 100 + [20.0, 20.0]

    game = {
        "segments": [
            {"global_offset": k * 100, "frames": 100, "fps": 20.0} for k in (0, 1)
        ]
    }
    tracks, spans, _ = game_chains.load_whole(out, [tmp_path], Camera(), game)
    assert sorted(spans) == [0, 1]
    assert [len(t.frames) for t in tracks] == [100, 100]
    assert sorted(len(t.raw) for t in tracks) == [0, 100]


@pytest.mark.parametrize("gap", [60.0, 900.0, 2500.0])
def test_a_number_still_joins_across_a_long_break(gap):
    def piece(start):
        p = Piece()
        for i in range(20):
            box = [100, 100, 140, 200, 0.9]
            p.add(i, start + i * 0.1, box, "A", True, read=("7", 0.95, False, 0.95))
        return p

    cost = join_cost(piece(0.0), piece(1.9 + gap), Settings())
    assert -1.0 < cost < 0


@pytest.mark.parametrize(
    "roster_kit, roster, numbers",
    [
        ("white", "12", ["", "12"]),
        ("white", "9", ["", ""]),  # the lighter team's "12" is not on its list
        ("black", "9", ["", "12"]),  # only the other team is held to the list
    ],
)
def test_a_readers_roster_holds_one_kit(tmp_path, roster_kit, roster, numbers):
    clip = write_clip(tmp_path, "seg00", 0, 0, 100, (300, 300))
    listed = tmp_path / "clips.json"
    listed.write_text(json.dumps([clip]))
    reader = Reader(sure=0.95, roster=frozenset({roster}), roster_kit=roster_kit)
    result = timeline.track(
        timeline.read_clips(listed),
        reading_settings(Settings(), reader),
        tmp_path / "game-tracks.json",
        reader=reader,
    )
    assert sorted(t["number"] or "" for t in result["tracks"]) == numbers
    assert result["reader"]["sure"] == 0.95


def test_an_unclear_boxs_read_cannot_name_a_roster_team_off_its_list(
    tmp_path, monkeypatch
):
    clip = write_clip(tmp_path, "seg00", 0, 0, 100, (300, 300))
    listed = tmp_path / "clips.json"
    listed.write_text(json.dumps([clip]))
    reader = Reader(sure=0.95, roster=frozenset({"9"}), roster_kit="white")
    # As if every read had come from a box whose kit could not be told.
    monkeypatch.setattr(Reader, "read", lambda self, *r, **kw: (r[0], 1.5, r[1]))
    result = timeline.track(
        timeline.read_clips(listed),
        reading_settings(Settings(), reader),
        tmp_path / "game-tracks.json",
        reader=reader,
    )
    assert [t["number"] for t in result["tracks"]] == [None, None]
