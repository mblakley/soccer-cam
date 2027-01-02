"""Run ball tracking on a short generated clip and say whether it worked.

``SoccerCamService.exe --tracking-check <result.json> [work folder]`` runs the
homegrown pipeline, from the field outline to the finished video, inside the
installed program. Tests run from source, where every package is complete, so
only the built program can show that something it needs was left out of it.

The clip has a field, two rows of player-sized figures and a moving ball. The
check does not judge tracking quality: it passes when every step ran, the camera
path came from the clip framer (the solver the released models use), and the
finished video has the clip's frames. The public ball model is downloaded once
into the work folder. The clip is searched the fast way when the program comes
with the small model for it (``fast_search`` in the result says so).
"""

import asyncio
import json
import logging
import shutil
import sys
import tempfile
from fractions import Fraction
from pathlib import Path

logger = logging.getLogger(__name__)

CHECK_ARG = "--tracking-check"

WIDTH, HEIGHT, FPS, FRAMES = 1600, 448, 10, 50


def _field_outline() -> list[list[float]]:
    """Ten points: the near touchline left to right, then the far one back."""
    import numpy as np

    near = [[x, 400.0] for x in np.linspace(80, WIDTH - 80, 5)]
    far = [[x, 180.0] for x in np.linspace(WIDTH - 400, 400, 5)]
    return np.asarray(near + far).tolist()


def write_clip(path: Path) -> None:
    """Encode the generated clip."""
    import av
    import cv2
    import numpy as np

    background = np.full((HEIGHT, WIDTH, 3), (150, 170, 180), np.uint8)
    outline = np.asarray(_field_outline(), np.int32)
    cv2.fillPoly(background, [outline], (60, 130, 60))
    cv2.polylines(background, [outline], True, (240, 240, 240), 2)
    for i in range(12):
        x, y = 200 + i * 105, 230 + (i % 3) * 45
        cv2.circle(background, (x, y - 34), 5, (120, 150, 200), -1)
        cv2.rectangle(background, (x - 6, y - 28), (x + 6, y - 8), (40, 40, 200), -1)
        cv2.rectangle(background, (x - 5, y - 8), (x + 5, y + 10), (30, 30, 30), -1)
    with av.open(str(path), "w") as container:
        stream = container.add_stream("libx264", rate=FPS)
        stream.width, stream.height, stream.pix_fmt = WIDTH, HEIGHT, "yuv420p"
        stream.time_base = Fraction(1, FPS)
        for i in range(FRAMES):
            image = background.copy()
            cv2.circle(image, (500 + 12 * i, 290), 5, (255, 255, 255), -1)
            frame = av.VideoFrame.from_ndarray(image, format="bgr24")
            frame.pts = i
            container.mux(stream.encode(frame))
        container.mux(stream.encode())


def _frame_count(path: Path) -> int:
    import av

    with av.open(str(path)) as container:
        return sum(1 for _ in container.decode(video=0))


async def run_check(work: Path) -> dict:
    """Track the generated clip under ``work``; ``ok`` is True when it all ran."""
    from video_grouper.inference.ort_privacy import disable_ort_telemetry
    from video_grouper.inference.runtime_select import select_onnx_runtime

    # As at startup, and before the steps are imported: they import onnxruntime.
    runtime = select_onnx_runtime()
    disable_ort_telemetry()

    from video_grouper.inference.hare_search import bundled_model
    from video_grouper.pipeline import register_steps  # noqa: F401
    from video_grouper.pipeline.base import StepContext, StepSpec
    from video_grouper.pipeline.presets import get_preset
    from video_grouper.pipeline.runner import PipelineRunner
    from video_grouper.pipeline.step_process import StepProcess

    group = work / "clip"
    shutil.rmtree(group, ignore_errors=True)
    group.mkdir(parents=True)
    source, output = group / "clip-raw.mp4", group / "clip.mp4"
    write_clip(source)
    outline = group / "outline.json"
    outline.write_text(
        json.dumps(
            {
                "source_size": [WIDTH, HEIGHT],
                "polygon": _field_outline(),
                "field_size_m": {"length": 95.0, "width": 60.0, "source": "generated"},
            }
        ),
        encoding="utf-8",
    )
    small_model = bundled_model()
    specs = []
    for step_id, step_type, config in get_preset("homegrown"):
        if step_type == "field_detect":
            config["field_calibration_path"] = str(outline)
        elif step_type == "phase_detect":
            config["phase_step_seconds"] = 0.5  # the default is longer than the clip
        elif step_type == "ball_detect":
            config["detect_frame_interval"] = 10  # seconds per frame without a GPU
            if small_model is not None:
                # Named, because by itself the fast way is for wider pictures.
                config["hare_model_path"] = str(small_model)
        specs.append(StepSpec(step_id, step_type, config))
    # In a child process, as the service runs it, so this also checks that the
    # built program can start one.
    async with StepProcess() as step_process:
        result = await PipelineRunner(specs, step_process=step_process).run(
            str(source),
            str(output),
            StepContext(group_dir=group, team_name=None, storage_path=work),
        )
    report: dict = {
        "runtime": runtime.as_dict(),
        "status": result.status,
        "failed_step": result.failed_step,
        "error": result.error,
        "ok": False,
    }
    if result.ok:
        report["clip_framer"] = (group / "clip-framer-camera-path.json").is_file()
        report["frames"] = _frame_count(output)
        detections = json.loads(source.with_name("detections.json").read_bytes())
        report["fast_search"] = "hare" in detections
        report["ok"] = (
            report["clip_framer"]
            and report["frames"] == FRAMES
            and report["fast_search"] == (small_model is not None)
        )
    return report


def command(argv: list[str]) -> int:
    """Entry for ``--tracking-check <result.json> [work folder]``. Exit 0 when
    tracking worked. The log goes beside the result."""
    out = Path(argv[1]) if len(argv) > 1 else None
    try:
        if out is not None:
            logging.basicConfig(
                filename=out.with_suffix(".log"), filemode="w", level=logging.INFO
            )
        if len(argv) > 2:
            report = asyncio.run(run_check(Path(argv[2])))
        else:
            with tempfile.TemporaryDirectory(
                prefix="soccer-cam-tracking-check-", ignore_cleanup_errors=True
            ) as folder:
                report = asyncio.run(run_check(Path(folder)))
    except Exception as exc:  # noqa: BLE001
        # The installed service is windowed: an uncaught error would open a
        # dialog and leave the process waiting for a click.
        logger.exception("tracking check failed")
        report = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    text = json.dumps(report, indent=2)
    if out is not None:
        out.write_text(text, encoding="utf-8")
    elif sys.stdout is not None:
        print(text, flush=True)
    return 0 if report["ok"] else 1
