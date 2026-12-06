"""Identity and render destination for the offline pipeline harness."""

from pathlib import Path

import pytest

from training.cli.run_pipeline_chain import _prepare_manifest


def test_resume_binds_output_and_refuses_another_source(tmp_path):
    work = tmp_path / "work"
    work.mkdir()
    src = tmp_path / "input.mp4"
    src.write_bytes(b"first")
    _prepare_manifest(work, src, work / "full.mp4")
    preview = work / "preview.mp4"
    manifest = _prepare_manifest(work, src, preview)
    assert manifest.output_path == manifest.get("output_path") == str(preview)
    saved = Path(manifest.path).read_bytes()

    other = tmp_path / "other" / src.name
    other.parent.mkdir()
    other.write_bytes(src.read_bytes())
    with pytest.raises(ValueError, match="different input"):
        _prepare_manifest(work, other, preview)
    src.write_bytes(b"other")
    with pytest.raises(ValueError, match="different input"):
        _prepare_manifest(work, src, preview)
    assert (work / src.name).read_bytes() == b"first"
    assert Path(manifest.path).read_bytes() == saved


def test_legacy_manifest_verifies_existing_copy(tmp_path):
    from video_grouper.pipeline.manifest import PipelineManifest

    src = tmp_path / "input.mp4"
    src.write_bytes(b"other")
    work = tmp_path / "work"
    work.mkdir()
    copy = work / src.name
    copy.write_bytes(b"first")
    out = work / "out.mp4"
    PipelineManifest.load_or_init(work, str(copy), str(out)).save()
    with pytest.raises(ValueError, match="different input"):
        _prepare_manifest(work, src, out)
    src.write_bytes(b"first")
    assert _prepare_manifest(work, src, out).data["chain_input"]["path"] == str(src)


@pytest.mark.parametrize(
    "timing",
    [
        {"fps_assumed": True, "frames_with_estimated_time": 0},
        {"fps_assumed": False, "frames_with_estimated_time": 3},
        None,  # an artifact from before timing was recorded
    ],
)
def test_chain_refuses_estimated_timing_unless_accepted(tmp_path, timing, capsys):
    import json

    from training.cli.run_pipeline_chain import _check_detection_timing

    art = {"schema": "candidates/2", "frames": {}}
    if timing is not None:
        art["timing"] = timing
    path = tmp_path / "detections.json"
    path.write_text(json.dumps(art))
    with pytest.raises(SystemExit, match="accept-estimated-timing"):
        _check_detection_timing(path, accept=False)
    _check_detection_timing(path, accept=True)
    assert "accepting" in capsys.readouterr().out


def test_chain_takes_candidates_with_exact_timing(tmp_path):
    import json

    from training.cli.run_pipeline_chain import _check_detection_timing

    path = tmp_path / "detections.json"
    path.write_text(
        json.dumps({"timing": {"fps_assumed": False, "frames_with_estimated_time": 0}})
    )
    _check_detection_timing(path, accept=False)
