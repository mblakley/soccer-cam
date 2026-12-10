import json
import subprocess

import pytest
from PIL import Image

from training.cli import provenance


def _repo(tmp_path):
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    for k, v in (("user.email", "t@example.com"), ("user.name", "t")):
        subprocess.run(["git", "-C", str(tmp_path), "config", k, v], check=True)
    (tmp_path / "a.txt").write_text("one\n")
    subprocess.run(["git", "-C", str(tmp_path), "add", "a.txt"], check=True)
    subprocess.run(["git", "-C", str(tmp_path), "commit", "-qm", "c"], check=True)
    return tmp_path


def test_a_clean_checkout_has_no_diff_and_an_edit_marks_it_dirty(tmp_path):
    repo = _repo(tmp_path)
    clean = provenance.git_state(repo)
    assert len(clean["commit"]) == 40
    assert clean["dirty"] is False and clean["diff_sha256"] is None
    (repo / "a.txt").write_text("two\n")
    dirty = provenance.git_state(repo)
    assert dirty["commit"] == clean["commit"]
    assert dirty["dirty"] is True and len(dirty["diff_sha256"]) == 64
    (repo / "a.txt").write_text("three\n")
    assert provenance.git_state(repo)["diff_sha256"] != dirty["diff_sha256"]


def test_config_hash_ignores_key_order_but_not_values():
    a = provenance.config_sha256({"track": {"miss_cost": 3.2, "lonely_cost": 0}})
    b = provenance.config_sha256({"track": {"lonely_cost": 0, "miss_cost": 3.2}})
    c = provenance.config_sha256({"track": {"lonely_cost": 0, "miss_cost": 3.0}})
    assert a == b != c


def test_a_directory_manifest_changes_when_any_file_changes(tmp_path):
    d = tmp_path / "rows"
    (d / "blocks").mkdir(parents=True)
    (d / "source.json").write_text("{}")
    (d / "blocks" / "frames-000000.npz").write_bytes(b"x")
    first = provenance.manifest_sha256(d)
    assert first["files"] == 2
    (d / "blocks" / "frames-000000.npz").write_bytes(b"y")
    assert provenance.manifest_sha256(d)["sha256"] != first["sha256"]


def test_the_index_only_appends_and_a_figure_gets_a_footer(tmp_path):
    repo = _repo(tmp_path / "repo")
    labels = tmp_path / "labels.json"
    labels.write_text("[]")
    block = provenance.build(
        repo=repo,
        models={"B": "0207b0c1", "near": "2d90aef8", "person": "c97bed9c"},
        configs={"track": {"miss_cost": 3.2}},
        labels=[provenance.label_set("fresh1", labels, 0)],
        inputs=[labels],
        games=["g"],
        unknown=["near rows revision"],
    )
    index = tmp_path / "results.jsonl"
    provenance.append_index(index, "first", {"in_frame": 1}, block)
    provenance.append_index(index, "second", {"in_frame": 2}, block)
    lines = [json.loads(x) for x in index.read_text().splitlines()]
    assert [x["measured"] for x in lines] == ["first", "second"]
    assert lines[0]["provenance"]["configs"]["track"]["value"] == {"miss_cost": 3.2}
    image = Image.new("RGB", (900, 100), "black")
    out = provenance.png_footer(image, block)
    assert out.width == 900 and out.height > 100
    assert "unknown: near rows revision" in provenance.short(block)


def test_a_new_untracked_file_marks_the_checkout_dirty(tmp_path):
    repo = _repo(tmp_path)
    (repo / "new_experiment.py").write_text("x = 1\n")
    state = provenance.git_state(repo)
    assert state["dirty"] is True and state["untracked"] == ["new_experiment.py"]
    first = state["diff_sha256"]
    (repo / "new_experiment.py").write_text("x = 2\n")
    assert provenance.git_state(repo)["diff_sha256"] != first


def test_a_subfolder_sees_untracked_files_anywhere_in_the_checkout(tmp_path):
    repo = _repo(tmp_path)
    (repo / "sub").mkdir()
    (repo / "root_note.py").write_text("x = 1\n")
    state = provenance.git_state(repo / "sub")
    assert state["dirty"] is True and state["untracked"] == ["root_note.py"]
    assert state == provenance.git_state(repo)


def test_a_missing_input_or_an_empty_directory_is_refused(tmp_path):
    with pytest.raises(FileNotFoundError):
        provenance.manifest_sha256(tmp_path / "not-there")
    (tmp_path / "empty").mkdir()
    with pytest.raises(ValueError):
        provenance.manifest_sha256(tmp_path / "empty")


def test_the_footer_wraps_to_the_figure_width(tmp_path):
    repo = _repo(tmp_path / "repo")
    block = provenance.build(
        repo=repo,
        models={"B": "0" * 64, "near": "1" * 64, "person": "2" * 64},
        configs={f"arm{i}": {"track": {"miss_cost": i}} for i in range(6)},
        games=["g"],
    )
    image = Image.new("RGB", (640, 50), "black")
    out = provenance.png_footer(image, block)
    band = out.crop((0, 50, 640, out.height))
    # every footer pixel row is inside the image, and nothing reaches the right edge
    right = band.crop((636, 0, 640, band.height)).convert("L")
    assert min(right.getdata()) == 255
    assert out.height > 50 + 16 * 2


def test_a_config_with_a_path_value_is_stored_as_hashed(tmp_path):
    repo = _repo(tmp_path / "repo")
    block = provenance.build(repo=repo, configs={"run": {"out": tmp_path / "x"}})
    provenance.append_index(tmp_path / "i.jsonl", "m", {}, block)
    value = block["configs"]["run"]["value"]
    assert value == {"out": str(tmp_path / "x")}
    assert block["configs"]["run"]["sha256"] == provenance.config_sha256(value)
