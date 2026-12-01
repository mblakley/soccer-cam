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
