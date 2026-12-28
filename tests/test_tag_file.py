"""A tag file can come from anyone: it is read strictly, and shown as plain text."""

import json
from datetime import UTC, datetime

import pytest

from video_grouper.task_processors.tag_clip_processor import clip_name
from video_grouper.utils.tag_file import MAX_BYTES, TagFileError, read_tag_file


def tag(**fields) -> dict:
    return {
        "id": "t1",
        "tagged_at": "2026-07-01T14:00:30.000Z",
        "label": "Goal",
        "player_name": "Sam",
        "highlight": True,
        "clock_offset_ms": None,
        **fields,
    }


def tag_file(*tags: dict, **fields) -> bytes:
    game = {"id": "g1", "label": "vs Rovers", "started_at": "2026-07-01T14:00:00.000Z"}
    content = {"format": "moment-tags", "version": 1, "game": game, "tags": tags}
    return json.dumps({**content, **fields}).encode()


def test_the_right_time_is_the_phones_time_less_what_it_was_ahead():
    read = read_tag_file(
        tag_file(tag(clock_offset_ms=1200), tag(id="t2", clock_offset_ms=None))
    )
    assert read.game == "vs Rovers"
    assert [t.at for t in read.tags] == [
        datetime(2026, 7, 1, 14, 0, 28, 800000, tzinfo=UTC),
        datetime(2026, 7, 1, 14, 0, 30, tzinfo=UTC),
    ]
    assert (read.tags[0].label, read.tags[0].player) == ("Goal", "Sam")


def test_a_repeated_tag_counts_once_and_keeps_its_code():
    one = read_tag_file(tag_file(tag(), tag()))
    assert len(one.tags) == 1
    again = read_tag_file(
        b"\xef\xbb\xbf" + tag_file(tag(label="Save"), extra="ignored")
    )
    assert again.tags[0].code == one.tags[0].code
    other = read_tag_file(tag_file(tag(), game={"id": "g2"}))
    assert other.tags[0].code != one.tags[0].code


@pytest.mark.parametrize(
    "data",
    [
        b"",
        b"\xff\xfe",
        b"[]",
        b"[" * 100_000,
        tag_file(tag(), format="something"),
        tag_file(tag(), tags={}),
        tag_file(tag(), game=None),
        tag_file(tag(id="")),
        tag_file(tag(id="x" * 101)),
        tag_file(tag(tagged_at="2026-07-01T14:00:30")),
        tag_file(tag(tagged_at=5)),
        tag_file(tag(tagged_at="0001-01-01T00:00:00Z", clock_offset_ms=1)),
        tag_file(tag(clock_offset_ms=1e300)),
        tag_file("text"),
    ],
    ids=range(14),
)
def test_anything_else_is_refused(data):
    with pytest.raises(TagFileError, match="isn't a tag file"):
        read_tag_file(data)


def test_a_refusal_says_why():
    for data, why in (
        (tag_file(tag(), version=2), "another version"),
        (b" " * (MAX_BYTES + 1), "too big"),
        (tag_file(*[tag(id=str(i)) for i in range(501)]), "limit is 500"),
        (tag_file(), "no tags"),
    ):
        with pytest.raises(TagFileError, match=why):
            read_tag_file(data)


@pytest.mark.parametrize(
    ("label", "player", "name"),
    [
        ("Goal", "Zoë", "012-41 Goal Zoë"),
        ("..\\..\\x", "C:/y.exe", "012-41 x C y exe"),
        ("CON", None, "012-41 CON"),
        ("<b>\u202e\ud800\n", "a" * 100, "012-41 b " + "a" * 40),
        (None, 7, "012-41"),
    ],
)
def test_names_from_the_file_are_safe_in_a_file_name(label, player, name):
    [found] = read_tag_file(tag_file(tag(label=label, player_name=player))).tags
    assert clip_name(found, 761.9) == f"{name} {found.code}.mp4"
