import json

import pytest

from training.data_prep.game_sidecars import (
    WIND_FILE,
    append_wind_rating,
    read_wind_rating,
    read_wind_ratings,
)


def rec(version, cls, date="2026-12-21", method="audio_lf"):
    return {"method": method, "version": version, "class": cls, "date": date}


def test_unrated_game_reads_none(tmp_path):
    assert read_wind_rating(tmp_path) is None
    assert read_wind_ratings(tmp_path) == []


def test_append_only_and_newest_version_wins(tmp_path):
    append_wind_rating(tmp_path, rec(1, "calm"), game_id="g")
    first = (tmp_path / WIND_FILE).read_bytes()
    append_wind_rating(tmp_path, rec(2, "windy"), game_id="g")
    append_wind_rating(tmp_path, rec(1, "breezy", date="2027-01-01"), game_id="g")
    assert (tmp_path / WIND_FILE).read_bytes().startswith(first)
    assert json.loads(first.splitlines()[0])["_meta"]["game_id"] == "g"
    assert len(read_wind_ratings(tmp_path)) == 3
    assert read_wind_rating(tmp_path)["class"] == "windy"
    assert read_wind_rating(tmp_path, method="other") is None


def test_incomplete_record_refused(tmp_path):
    with pytest.raises(ValueError):
        append_wind_rating(tmp_path, {"method": "audio_lf", "version": 1}, game_id="g")
    assert not (tmp_path / WIND_FILE).exists()


def test_unfinished_last_line_refused(tmp_path):
    append_wind_rating(tmp_path, rec(1, "calm"), game_id="g")
    with open(tmp_path / WIND_FILE, "ab") as fh:
        fh.write(b'{"method": "audio')
    with pytest.raises(ValueError):
        append_wind_rating(tmp_path, rec(2, "calm"), game_id="g")
