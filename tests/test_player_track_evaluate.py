import json

from training.player_tracks.evaluate import build
from training.player_tracks.scoring import score_pairs


def track(i, *boxes):
    return {
        "id": i,
        "frames": [b[0] for b in boxes],
        "boxes": [[b[1], b[2], b[1] + 20, b[2] + 50] for b in boxes],
    }


def pair(i, a, b):
    return {"id": i, "kind": "pair", "a": list(a), "b": list(b)}


def test_pairs_score_joins_and_breaks_across_a_stride_change():
    tracks = [track(1, (100, 10, 10), (104, 12, 10)), track(2, (120, 500, 10))]
    items = [
        pair("p1", (100, 10, 10), (106, 14, 10)),
        pair("p2", (100, 10, 10), (120, 500, 10)),
        pair("p3", (100, 10, 10), (104, 12, 10)),
        pair("p4", (100, 10, 10), (120, 900, 10)),
        pair("p5", (100, 10, 10), (104, 12, 10)),
    ]
    answers = {
        "p1": "same",
        "p2": "same",
        "p3": "different",
        "p4": "different",
        "p5": "a_mixed",
    }
    assert score_pairs(tracks, items, answers) == {
        "same_joined": 1,
        "same_broken": 1,
        "different_apart": 0,
        "wrong_joins": 1,
        "not_found": 1,
    }


def test_goals_without_confirmed_answers_are_not_scored(tmp_path):
    (tmp_path / "goals.csv").write_text("goal_frame,scorer\n500,unknown\n,unknown\n")
    card = {s["id"]: s for s in build({"stats_dir": str(tmp_path)})}
    assert card[14]["status"] == card[16]["status"] == "not measured"
    assert card[14]["value"] == {"found_by_software": 2, "without_a_time": 1}


def test_pair_answers_fill_the_identity_stage(tmp_path):
    files = {
        "manifest": {"items": [pair("p1", (100, 10, 10), (104, 12, 10))]},
        "labels": [{"item": "p1", "answer": "same"}],
        "tracks": {"tracks": [track(1, (100, 10, 10), (104, 12, 10))]},
    }
    cfg = {"clip_minutes": 1}
    for name, data in files.items():
        path = tmp_path / f"{name}.json"
        path.write_text(json.dumps(data))
        cfg[name] = str(path)
    card = {s["id"]: s for s in build({"pair_answers": cfg})}
    assert card[3]["value"]["same_joined"] == 1
    assert card[3]["status"] == "not measured"
