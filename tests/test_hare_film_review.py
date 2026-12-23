import pytest

from training.experiments.hare.film_review import incidents, review


def point(k, inside, *, err=None, margin=-20, half=1):
    return {
        "state": "ball",
        "time_s": k / 20,
        "frame": k,
        "half": half,
        "source_xy": [300, 300],
        "in_frame": inside,
        "edge_source_px": 40 if inside else margin,
        "forward": None,
        "final": [750, 300, "back"] if err is not None else None,
        "final_error_deg": err,
    }


def test_return_when_still_on_wrong_object():
    d = incidents(
        [
            point(10, False),
            point(20, False, err=11, margin=-80),
            point(30, True, err=16),
            point(40, True),
        ]
    )
    loss, wrong = d["groups"]
    assert d["miss_groups"] == d["gross_and_missed"] == 1
    assert d["framed"] == d["gross"] == 2
    assert loss["span_s"] == 0.5
    assert loss["first_miss_to_return_s"] == 1.0
    assert loss["checks"] == {"search_or_hold": 1, "wrong_position": 1}
    assert loss["review"]["frame"] == 20
    assert not wrong["miss"] and not d["unresolved_returns"]


@pytest.mark.parametrize(
    "after",
    [
        [point(30, True)],
        [point(20, True, half=2)],
        [dict(point(20, True), time_s=1.501)],
        [dict(point(20, True), global_frame=3020)],
        [dict(point(15, True), state="obscured"), point(20, True)],
    ],
)
def test_cannot_infer_recovery_across_gaps(after):
    d = incidents([point(10, False), *after])
    assert d["visible"] == 2
    assert d["unresolved_returns"] == 1
    assert d["groups"][0]["first_miss_to_return_s"] is None


def test_replay_is_bound_and_interpolation_is_not_a_detection():
    row = {
        "frame": 5,
        "global_frame": 725,
        "seconds": 0.25,
        "xy": [1, 2],
        "framed": False,
        "margin_source_px": -1,
        "forward": {"claim": None},
        "final": {"claim": [44, 88, "interp"], "error_deg": 12},
    }
    r = review({"source_sha256": "raw", "results": {"a": {"samples": [row]}}})
    assert r["source_sha256"] == "raw" and r["output_sha256"] is None
    a = r["arms"]["a"]
    assert a["gross"] == 0
    assert a["groups"][0]["checks"] == {"search_or_hold": 1}
    with pytest.raises(ValueError):
        incidents([row, row])
