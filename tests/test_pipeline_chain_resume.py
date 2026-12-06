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


ESTIMATED = {"fps_assumed": True, "frames_with_estimated_time": 0}
EXACT = {"fps_assumed": False, "frames_with_estimated_time": 0}


@pytest.mark.parametrize(
    "timing",
    [
        ESTIMATED,
        {"fps_assumed": False, "frames_with_estimated_time": 3},
        {},  # an empty record
        {"fps_assumed": False},  # an incomplete record
        {"fps_assumed": False, "frames_with_estimated_time": False},  # not a count
        {"fps_assumed": 0, "frames_with_estimated_time": 0},  # not a flag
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
    path.write_text(json.dumps({"timing": EXACT}))
    _check_detection_timing(path, accept=False)


def _chain_args(tmp_path, **kw):
    import argparse
    import json

    src = tmp_path / "game.mp4"
    src.write_bytes(b"video")
    polygon = tmp_path / "polygon.json"
    polygon.write_text(json.dumps({"polygon": [[0, 0], [1, 0], [1, 1]]}))
    args = {
        "input": str(src),
        "polygon": str(polygon),
        "polygon_from_game_json": None,
        "detector_onnx": "detector.onnx",
        "selector_npz": None,
        "work_dir": str(tmp_path / "work"),
        "out_name": "broadcast.mp4",
        "stride": 4,
        "target_width": None,
        "stop_after": None,
        "start_at": None,
        "render_size": None,
        "render_bitrate": None,
        "accept_estimated_timing": False,
        "plan_zoom_scale": None,
    }
    args.update(kw)
    return argparse.Namespace(**args)


def _fake_steps(monkeypatch, timing):
    """Steps that only record that they ran; ball_detect writes candidates
    with ``timing`` next to the input, as the real step does."""
    import json

    import video_grouper.pipeline as pipeline

    ran = []

    class Step:
        def __init__(self, name):
            self.name = name

        async def run(self, manifest, ctx):
            ran.append(self.name)
            if self.name == "ball_detect":
                out = Path(manifest.data["input_path"]).parent / "detections.json"
                out.write_text(json.dumps({"timing": timing}))
                manifest.put("detections_path", str(out))
            return True

    monkeypatch.setattr(pipeline, "create_step", lambda name, cfg: Step(name))
    return ran


def test_the_chain_stops_after_ball_detect_on_estimated_timing(tmp_path, monkeypatch):
    import asyncio

    from training.cli.run_pipeline_chain import _run

    ran = _fake_steps(monkeypatch, ESTIMATED)
    with pytest.raises(SystemExit, match="accept-estimated-timing"):
        asyncio.run(_run(_chain_args(tmp_path)))
    assert ran == ["ball_detect"]

    ran.clear()
    asyncio.run(_run(_chain_args(tmp_path, accept_estimated_timing=True)))
    assert ran == ["ball_detect", "ball_select", "plan_camera", "render"]


@pytest.mark.parametrize("start_at", ["ball_select", "plan_camera", "render"])
def test_a_resumed_chain_checks_the_candidates_it_reuses(
    tmp_path, monkeypatch, start_at
):
    import asyncio
    import json

    from training.cli.run_pipeline_chain import _run

    ran = _fake_steps(monkeypatch, EXACT)
    work = tmp_path / "work"
    work.mkdir()
    with pytest.raises(SystemExit, match="is missing"):
        asyncio.run(_run(_chain_args(tmp_path, start_at=start_at)))
    assert ran == []
    (work / "detections.json").write_text(json.dumps({"timing": ESTIMATED}))
    with pytest.raises(SystemExit, match="estimated"):
        asyncio.run(_run(_chain_args(tmp_path, start_at=start_at)))
    assert ran == []
    (work / "detections.json").write_text(json.dumps({"timing": EXACT}))
    asyncio.run(_run(_chain_args(tmp_path, start_at=start_at)))
    assert ran[0] == start_at
