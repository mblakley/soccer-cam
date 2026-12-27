"""The clock that stops while the ball in play cannot be seen (training/experiments/hare/stopped_clock.py)"""

import pytest

from training.experiments.hare import stopped_clock as sc

HEAD = "game,place,first,last,game_ball,out_of_sight,last_visible,visible_again,x,y,read_by\n"  # fmt: skip
PARTS = [{"seg": "a", "global_offset": 0}]


@pytest.fixture(autouse=True)
def mock_ffmpeg():
    """No video tools are used here."""


@pytest.fixture(autouse=True)
def mock_file_system():
    """These tests write to a real temporary folder."""


def places(tmp_path, *rows, game="g"):
    file = tmp_path / "stops.csv"
    file.write_text(HEAD + "".join(r + "\n" for r in rows))
    return sc.read_places(file, game)


def count(dark, read, play=((0, 4000),)):
    """Every look of 8 frames at 20 a second; the second reference agrees everywhere."""
    looks = range(0, 4000, 8)
    strong = dict.fromkeys(looks, (100.0, 100.0))
    out = {t: any(a <= t <= b for a, b in dark) for t in looks}
    second = {t: [[100.0, 100.0, 1.0]] for t in looks}
    camera = dict.fromkeys(looks, (0.0, 0.0, 40.0))
    return sc.recount(out, play, read, 8, 20.0, strong, camera, PARTS, second)


def test_the_clock_stops_and_starts_again_from_zero(tmp_path):
    # out of the picture for 12 s; the ball is gone from second 4 to second 8 of it
    read = places(tmp_path, "g,L1,800,1032,yes,yes,880,960,,,reader", "other,L9,0,9,yes,yes,1,2,,,reader")  # fmt: skip
    assert [p["place"] for p in read] == ["L1"]
    got = count([(800, 1032)], read)
    assert got["old count"]["both"] == [1, 1, 12.0]
    # 4.4 s before and 4 s after: neither is 5 s, and they are not added up
    assert got["new count"]["both"] == [0, 0, 0.0]
    # the ball is seen until second 9: what is left before the stop still counts
    late = places(tmp_path, "g,L1,800,1032,yes,yes,976,1000,,,reader")
    assert count([(800, 1032)], late)["new count"]["both"] == [1, 1, 9.2]
    assert count([(800, 1032)], late)["new"][0]["last"] == 976
    # and what comes after the ball is back counts from there
    soon = places(tmp_path, "g,L1,800,1032,yes,yes,800,900,,,reader")
    after = count([(800, 1032)], soon)["new"]
    assert [(x["first"], x["seconds"]) for x in after] == [(904, 6.8)]


@pytest.mark.parametrize("answers", ["cannot tell,yes", "yes,cannot tell", "no,yes", "yes,no"])  # fmt: skip
def test_only_the_ball_in_play_out_of_sight_stops_the_clock(tmp_path, answers):
    read = places(tmp_path, f"g,L1,800,1032,{answers},880,960,,,reader")
    assert read[0]["stop"] is None
    got = count([(800, 1032)], read)
    assert got["new count"] == got["old count"] and got["agreed times nobody has read"] == []  # fmt: skip


def test_a_person_stands_over_the_reader_and_an_unread_time_is_named(tmp_path):
    rows = ["g,L1,800,1032,yes,yes,808,1032,,,reader", "g,L1,800,1032,no,no,,,,,person"]
    for order in (rows, rows[::-1]):
        read = places(tmp_path, *order)
        assert [(p["read_by"], p["stop"]) for p in read] == [("person", None)]
    got = count([(800, 1032), (2000, 2200)], read)
    assert got["new count"]["both"][0] == 2
    assert got["agreed times nobody has read"] == [2000]
    assert count([(800, 1032)], [])["agreed times nobody has read"] == [800]


@pytest.mark.parametrize(
    ("rows", "why"),
    [
        (["g,L1,800,1032,yes,yes,880,,,,reader"], "without both frames"),
        (["g,L1,800,1032,yes,yes,960,880,,,reader"], "before it is gone"),
        (["g,L1,800,1032,maybe,yes,880,960,,,reader"], "another answer"),
        (["g,L1,800,1032,yes,yes,880,960,,,somebody"], "another answer or reader"),
        (["g,L1,1032,800,no,no,,,,,reader"], "ends before it begins"),
        (["g,L1,800,1032,no,no,,,,,reader"] * 2, "read twice"),
    ],
)
def test_a_table_that_is_not_clear_is_refused(tmp_path, rows, why):
    with pytest.raises(SystemExit, match=why):
        places(tmp_path, *rows)


def test_the_play_is_cut_at_every_stop():
    play = [(0, 100), (200, 300)]
    assert sc.split(play, []) == play
    assert sc.split(play, [(40, 60)]) == [(0, 41), (60, 100), (200, 300)]
    # over the end of a half and into the next, and two that overlap
    assert sc.split(play, [(90, 220)]) == [(0, 91), (220, 300)]
    assert sc.split(play, [(10, 50), (30, 70)]) == [(0, 11), (70, 100), (200, 300)]
    # one within another does not start the clock early
    assert sc.split(play, [(10, 80), (20, 30)]) == [(0, 11), (80, 100), (200, 300)]


def test_whether_the_ball_is_in_the_picture_when_it_is_back(tmp_path):
    read = places(tmp_path, "g,A,0,99,yes,yes,10,50,7,8,reader", "g,B,200,300,yes,yes,210,250,,,reader",
                  "g,C,400,500,no,no,,,,,reader", "g,D,600,700,yes,yes,610,3999,1,2,reader")  # fmt: skip
    asked = []

    def seen_at(t, xy):
        asked.append((t, xy))
        return t == 80

    got = sc.restarts(read, range(0, 4000, 8), 20.0, seen_at)
    # the place from the file at every look of the 2 s, and nothing asked where the file has none
    assert asked == [(t, (7.0, 8.0)) for t in range(56, 91, 8)]
    assert [(x["place"], x["at once"], x["within 2 s"]) for x in got] == [("A", False, True), ("B", None, None), ("D", None, None)]  # fmt: skip


MORE = HEAD.rstrip("\n") + ",out_of_play,restart,read_to,restart_ball\n"


def waiting(tmp_path, tail, answers="yes,no,,,,"):
    file = tmp_path / "waits.csv"
    file.write_text(MORE + f"g,L3,800,1032,{answers},reader,{tail}\n")
    return sc.read_places(file, "g")


def test_a_visible_ball_out_of_play_stops_the_clock_only_if_the_restart_is_followed(tmp_path):  # fmt: skip
    left_half = lambda t, xy: xy[0] < 500  # noqa: E731
    nowhere = lambda t: None  # noqa: E731
    # the restart is seen: its ball may be in the picture up to 2 s (40 frames) after it
    read = waiting(tmp_path, "820,1000,,960:100:1 1000:900:1 1040:100:1 1041:100:1")
    (got,) = sc.followed(read, 20.0, left_half, nowhere)
    assert got["in the picture"] == {1000: False, 1040: True}
    assert (got["holds"], got["stop"]) == (True, (820, 1000))
    read = waiting(tmp_path, "820,1000,,960:100:1 1000:900:1 1041:100:1")
    (got,) = sc.followed(read, 20.0, left_half, nowhere)
    assert (got["holds"], got["stop"]) == (False, None)
    # it is not seen: the last known place decides, and the clock stays stopped to the end of the reading
    read = waiting(tmp_path, "820,,1016,900:100:1 1000:900:1")
    assert sc.followed(read, 20.0, left_half, nowhere)[0]["holds"] is False
    read = waiting(tmp_path, "820,,1016,900:900:1 1000:100:1 1010:?")
    (got,) = sc.followed(read, 20.0, left_half, nowhere)
    assert (got["stop"], got["ball"]) == ((820, 1016), {1000: [100.0, 1.0]})
    # without a place from the reader the references give it where they agree
    assert sc.followed(read, 20.0, left_half, lambda t: (900.0, 1.0))[0]["holds"] is False  # fmt: skip
    # a place that is not known at all is no stop
    read = waiting(tmp_path, "820,,1016,1010:?")
    assert sc.followed(read, 20.0, left_half, nowhere)[0]["holds"] is None
    # the stop shortens the time: 1 s before it, 0.4 s after
    stop = {"place": "L3", "first": 820, "last": 1016, "stop": (820, 1016)}
    assert count([(800, 1032)], [*read, stop])["new count"]["both"] == [0, 0, 0.0]
    assert count([(800, 1032)], read)["new count"]["both"] == [1, 1, 12.0]


def test_a_place_without_the_new_columns_is_read_as_before(tmp_path):
    read = places(tmp_path, "g,L1,800,1032,yes,yes,880,960,,,reader")
    assert read[0]["dead"] is None and sc.followed(read, 20.0, None, None) == []


@pytest.mark.parametrize(("tail", "why"), [("820,,,900:1:1", "read_to is missing"), ("820,810,,900:1:1", "back in play before"), ("820,,900,850:1", "cannot be read")])  # fmt: skip
def test_a_wait_that_cannot_be_is_refused(tmp_path, tail, why):
    with pytest.raises(SystemExit, match=why):
        waiting(tmp_path, tail)
