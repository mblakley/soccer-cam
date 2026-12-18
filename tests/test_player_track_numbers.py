"""Carrying on with number reading after an interrupted run."""

from training.player_tracks.numbers import saved_reads

JOB = {"crops": 10, "wanted": 200}


def add(path, text):
    with open(path, "a", encoding="utf-8", newline="\n") as stream:
        stream.write(text)


def test_a_new_run_starts_from_nothing(tmp_path):
    assert saved_reads(tmp_path / "p.jsonl", JOB) == (0, {})


def test_an_interrupted_run_carries_on_after_its_last_whole_batch(tmp_path):
    path = tmp_path / "p.jsonl"
    saved_reads(path, JOB)
    add(path, '{"done": 64, "reads": {"3": ["21", 0.9]}}\n')
    add(path, '{"done": 128, "reads": {"70": ["11", 0.8]}}\n{"done": 19')
    expected = (128, {3: ["21", 0.9], 70: ["11", 0.8]})
    assert saved_reads(path, JOB) == expected
    add(path, '{"done": 192, "reads": {}}\n')
    assert saved_reads(path, JOB) == (192, expected[1])


def test_reads_from_other_crops_are_not_used(tmp_path):
    path = tmp_path / "p.jsonl"
    saved_reads(path, JOB)
    add(path, '{"done": 64, "reads": {"3": ["21", 0.9]}}\n')
    assert saved_reads(path, JOB | {"wanted": 300}) == (0, {})
    assert saved_reads(path, JOB | {"wanted": 300}) == (0, {})
