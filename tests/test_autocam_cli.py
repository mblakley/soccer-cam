"""Exercise the service render lifecycle using a local stand-in for AutoCam."""

import asyncio
import json
import logging
import subprocess
import sys
from pathlib import Path
from unittest.mock import ANY, Mock

import pytest
from pydantic import ValidationError

from video_grouper.pipeline import create_step, get_step_meta
from video_grouper.pipeline.base import StepContext, StepSpec
from video_grouper.pipeline.config import with_autocam_settings
from video_grouper.pipeline.manifest import PipelineManifest
from video_grouper.pipeline.reprocess import write_cancel_request
from video_grouper.pipeline.runner import PipelineRunner
from video_grouper.pipeline.steps import autocam_cli as cli


@pytest.fixture
def mock_file_system():
    """Keep the real temporary filesystem for child processes."""


@pytest.fixture
def game(tmp_path):
    ctx = StepContext(tmp_path, None, tmp_path)
    return PipelineManifest.load_or_init(
        tmp_path, "half one.mp4;;half two.mp4", str(tmp_path / "final.mp4")
    ), ctx


@pytest.fixture
def fake(game, monkeypatch):
    manifest, ctx = game
    script = ctx.group_dir / "fake cli.py"
    script.write_text(
        """
import pathlib, subprocess, sys, time
args = sys.argv[1:]
mode = args[args.index('--input')+1]
out = pathlib.Path(args[args.index('--output')+1])
print('Newer version is available', flush=True)
print('diagnostic test-licence', file=sys.stderr, flush=True)
if mode == 'fail':
    sys.exit(7)
if mode in ('wait','orphan'):
    subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(15)'])
    (out.parent.parent / 'started').touch()
    if mode == 'wait':
        time.sleep(15)
if mode != 'missing':
    out.write_bytes(b'\\x00\\x00\\x00\\x08moov' + bytes(65536) if mode != 'tiny' else b'x')
if mode == 'growth':
    time.sleep(.1)
else:
    print('status=Running processed=25 dropped=0 total=100 elapsed=00:02 eta=00:06')
""",
        encoding="utf-8",
    )
    build = cli._arguments
    monkeypatch.setattr(
        cli,
        "_arguments",
        lambda *args: [sys.executable, str(script), *build(*args)[1:]],
    )
    monkeypatch.setattr(cli, "_POLL", 0.01)
    activate = Mock(return_value=True)
    monkeypatch.setattr(cli, "ensure_autocam_licence", activate)
    return activate


def test_argument_contract_and_schema(game, tmp_path):
    manifest, _ = game
    polygon = tmp_path / "field.json"
    polygon.write_text('{"polygon":[[1,2],[3.5,4],[5,6]]}')
    manifest.put("field_polygon_path", str(polygon))
    spec = with_autocam_settings(
        StepSpec("follow", "autocam_cli", {"extra_flags": '["--disable-audio"]'}),
        {"cli_path": "test cli.exe"},
    )
    cfg = create_step(spec.type, spec.config).config
    assert get_step_meta("autocam_cli").runtime == "service"
    out = tmp_path / "out.mp4"
    assert cli._arguments(cfg, manifest, out) == [
        "test cli.exe",
        "--mode",
        "basic",
        "--input",
        "half one.mp4;;half two.mp4",
        "--output",
        str(out),
        "--sport",
        "soccer",
        "--output-resolution",
        "1080p",
        "--execution-provider",
        "auto",
        "--field-polygon",
        "1,2;3.5,4;5,6",
        "--disable-audio",
    ]
    cfg.field_polygon_source = "auto"
    assert "--field-polygon" not in cli._arguments(cfg, manifest, out)


@pytest.mark.parametrize(
    "payload",
    [
        {"source": "full_frame", "polygon": [[1, 2]] * 3},
        {"polygon": [[1, 2]]},
        {"polygon": [[0, 1], [2, 3], ["x", 4]]},
        None,
    ],
)
def test_unusable_outline_is_omitted(tmp_path, payload):
    path = tmp_path / "field.json"
    path.write_text(json.dumps(payload))
    assert cli._field_polygon(str(path)) is None


def test_cli_discovery(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    cfg = cli.AutocamCliConfig(executable=str(tmp_path / "GUI.exe"))
    assert Path(cfg.resolve_cli()) == tmp_path / "Programs/Autocam/AutocamCLI.exe"
    sibling = tmp_path / "AutocamCLI.exe"
    sibling.touch()
    assert Path(cfg.resolve_cli()) == sibling


@pytest.mark.parametrize(
    "overrides",
    [
        {"extra_flags": '["--output=elsewhere"]'},
        {"execution_provider": "gpu"},
        {"extra_flags": '["update"]'},
        {"output_resolution": "large"},
    ],
)
def test_invalid_config(overrides):
    with pytest.raises(ValidationError):
        cli.AutocamCliConfig(**overrides)


@pytest.mark.asyncio
async def test_success(game, fake, caplog):
    manifest, ctx = game
    cfg = cli.AutocamCliConfig(license_key="test-licence")
    with caplog.at_level(logging.INFO):
        assert await cli.AutocamCliStep(cfg).run(manifest, ctx)
    assert Path(manifest.get("output_path")).stat().st_size > 65536
    fake.assert_called_once_with(
        None, cfg.license_key, cli_path=sys.executable, activate=ANY
    )
    assert "25.0%" in caplog.text and "diagnostic ***" in caplog.text
    assert cfg.license_key not in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("mode", "reason"),
    [("fail", "code 7"), ("missing", "output missing"), ("tiny", "too small")],
)
async def test_failure_preserves_previous_output(game, fake, mode, reason, caplog):
    manifest, ctx = game
    manifest.put("input_path", mode)
    output = Path(manifest.output_path)
    output.write_bytes(b"previous render")
    with pytest.raises(RuntimeError, match=reason) as exc:
        await cli.AutocamCliStep(cli.AutocamCliConfig(license_key="test-licence")).run(
            manifest, ctx
        )
    assert "diagnostic ***" in str(exc.value)
    assert "test-licence" not in caplog.text + str(exc.value)
    assert output.read_bytes() == b"previous render"
    assert not list(ctx.group_dir.glob(".autocam-*"))


@pytest.mark.asyncio
async def test_growth(game, fake, monkeypatch, caplog):
    manifest, ctx = game
    manifest.put("input_path", "growth")
    monkeypatch.setattr(cli, "_GROWTH_INTERVAL", 0.01)
    with caplog.at_level(logging.INFO):
        assert await cli.AutocamCliStep(cli.AutocamCliConfig()).run(manifest, ctx)
    assert "output grew" in caplog.text
    fake.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["cancel", "marker", "timeout"])
async def test_interrupt_reaps_tree(game, fake, mode, monkeypatch):
    manifest, ctx = game
    runner = PipelineRunner([StepSpec("follow", "autocam_cli", {})])
    job = asyncio.create_task(runner.run("wait", manifest.output_path, ctx))
    async with asyncio.timeout(10):
        while not (ctx.group_dir / "started").exists():
            if job.done():
                pytest.fail(str(job.result()))
            await asyncio.sleep(0.01)
        if mode == "cancel":
            job.cancel()
            with pytest.raises(asyncio.CancelledError):
                await job
        elif mode == "marker":
            write_cancel_request(ctx.group_dir)
            assert (await job).status == "cancelled"
            assert not cli.cancel_requested(ctx.group_dir)
        else:
            # Advance only the worker's clock after the fake has spawned its child.
            clock = Mock()
            clock.monotonic.return_value = float("inf")
            monkeypatch.setattr(cli, "time", clock)
            result = await job
            assert result.status == "failed" and "timed out" in result.error
    assert not Path(manifest.output_path).exists()
    assert not list(ctx.group_dir.glob(".autocam-*"))


def test_activation_timeout_does_not_log_argv(monkeypatch, tmp_path, caplog):
    from video_grouper.utils.autocam import ensure_autocam_licence

    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    monkeypatch.setattr(
        subprocess,
        "run",
        Mock(side_effect=subprocess.TimeoutExpired(["activate", "test-licence"], 120)),
    )
    assert not ensure_autocam_licence(None, "test-licence", cli_path="fake.exe")
    assert "test-licence" not in caplog.text


@pytest.mark.asyncio
async def test_cli_exit_reaps_helper_holding_stdout(game, fake):
    manifest, ctx = game
    manifest.put("input_path", "orphan")
    target = ctx.group_dir / "rebound.mp4"
    manifest.put("output_path", str(target))
    async with asyncio.timeout(5):
        assert await cli.AutocamCliStep(cli.AutocamCliConfig()).run(manifest, ctx)
    assert target.is_file()
    assert not Path(manifest.output_path).exists()
