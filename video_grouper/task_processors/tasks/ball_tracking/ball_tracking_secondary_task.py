"""Secondary-render task — produces an ancillary homegrown video.

Each instance runs ONE homegrown ball-tracking pass against the same
``-raw.mp4`` source the primary provider already consumed, using the
per-task ``model_path``. Output lands as ``<base>_secondary_<label>.mp4``
next to the primary AutoCam/homegrown output, with sidecar JSONs in
``<group_dir>/secondary/<label>/``.

This task only ever runs in the service bundle — it imports the
homegrown provider stack (PyAV, ONNX Runtime, OpenCV). Failures are
swallowed: each pass writes its own outcome to
``state.json["secondary_runs"][label]`` and never propagates a raise
that would gate the upload path.
"""

from __future__ import annotations

import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

from .base import BallTrackingTaskBase

logger = logging.getLogger(__name__)


class BallTrackingSecondaryTask(BallTrackingTaskBase):
    """One ancillary homegrown render pass against a configured model."""

    def __init__(
        self,
        group_dir: Path,
        input_path: str,
        output_path: str,
        provider_config: Dict[str, Any],
        label: str,
        model_path: str,
        team_name: str | None = None,
        storage_path: str | None = None,
        ttt_config: Dict[str, Any] | None = None,
    ):
        super().__init__(
            group_dir=group_dir,
            input_path=input_path,
            output_path=output_path,
            provider_name="homegrown",
            provider_config=provider_config,
            team_name=team_name,
            storage_path=storage_path,
            ttt_config=ttt_config,
        )
        self.label = label
        self.model_path = model_path

    @property
    def task_type(self) -> str:
        return "ball_tracking_secondary"

    def get_item_path(self) -> str:
        # Include the label so two pending passes for the same group are
        # not deduped against each other in the queue.
        return f"{self.group_dir}::{self.label}"

    def serialize(self) -> Dict[str, object]:
        data = super().serialize()
        data["label"] = self.label
        data["model_path"] = self.model_path
        return data

    @classmethod
    def deserialize(cls, data: Dict[str, object]) -> "BallTrackingSecondaryTask":
        ttt_cfg = data.get("ttt_config")
        return cls(
            group_dir=Path(data["group_dir"]),
            input_path=data["input_path"],
            output_path=data["output_path"],
            provider_config=dict(data.get("provider_config") or {}),
            label=data["label"],
            model_path=data["model_path"],
            team_name=data.get("team_name"),
            storage_path=data.get("storage_path"),
            ttt_config=dict(ttt_cfg) if ttt_cfg else None,
        )

    def __eq__(self, other: object) -> bool:
        if type(self) is not type(other):
            return False
        return (
            self.group_dir == other.group_dir
            and self.label == other.label
            and self.model_path == other.model_path
        )

    def __hash__(self) -> int:
        return hash((type(self).__name__, self.group_dir, self.label, self.model_path))

    def _validate_video_file(self, path: str) -> bool:
        """Use PyAV to verify the source file before invoking the provider."""
        import av

        from video_grouper.utils.ffmpeg_utils import av_open_read

        if not os.path.isfile(path):
            logger.error("BALL_TRACKING_SECONDARY: input file does not exist: %s", path)
            return False
        if os.path.getsize(path) < 10_000:
            logger.error("BALL_TRACKING_SECONDARY: input file too small: %s", path)
            return False
        try:
            with av_open_read(path) as container:
                duration = None
                if container.duration is not None:
                    duration = container.duration / av.time_base
                else:
                    for stream in container.streams.video:
                        if stream.duration is not None and stream.time_base is not None:
                            duration = float(stream.duration * stream.time_base)
                            break
                if duration is None or duration <= 0:
                    logger.error(
                        "BALL_TRACKING_SECONDARY: invalid duration for %s", path
                    )
                    return False
                return True
        except (ValueError, av.error.FFmpegError) as e:
            logger.error("BALL_TRACKING_SECONDARY: error validating %s: %s", path, e)
            return False

    async def execute(self) -> bool:
        """Run one secondary pass; record outcome to state.json."""
        from video_grouper.models.directory_state import DirectoryState

        pass_dir = self.group_dir / "secondary" / self.label
        pass_dir.mkdir(parents=True, exist_ok=True)
        detections_path = pass_dir / "detections.json"
        trajectory_path = pass_dir / "trajectory.json"

        run_record: Dict[str, Any] = {
            "label": self.label,
            "model_path": self.model_path,
            "output": self.output_path,
        }
        try:
            logger.info(
                "BALL_TRACKING_SECONDARY: group=%s label=%s model=%s",
                self.group_dir.name,
                self.label,
                self.model_path,
            )
            if not self._validate_video_file(self.input_path):
                run_record["status"] = "failed"
                run_record["error"] = "input validation failed"
                return False

            from video_grouper.ball_tracking import (  # noqa: F401
                register_providers,
            )
            from video_grouper.ball_tracking import create_provider
            from video_grouper.ball_tracking.base import ProviderContext

            provider = create_provider("homegrown", self.provider_config)
            ctx = ProviderContext(
                group_dir=self.group_dir,
                team_name=self.team_name,
                storage_path=Path(self.storage_path or self.group_dir.parent),
                ttt_config=self.ttt_config,
            )
            extra_artifacts = {
                "detections_path": str(detections_path),
                "trajectory_path": str(trajectory_path),
            }
            success = await provider.run(
                self.input_path,
                self.output_path,
                ctx,
                extra_artifacts=extra_artifacts,
            )
            run_record["status"] = "done" if success else "failed"
            return success
        except Exception as e:
            logger.exception(
                "BALL_TRACKING_SECONDARY: unhandled error for group=%s label=%s",
                self.group_dir.name,
                self.label,
            )
            run_record["status"] = "failed"
            run_record["error"] = str(e)
            return False
        finally:
            run_record["finished_at"] = datetime.now(timezone.utc).isoformat()
            try:
                state = DirectoryState(str(self.group_dir))
                state.set_secondary_run(self.label, run_record)
            except Exception:
                logger.exception(
                    "BALL_TRACKING_SECONDARY: failed to persist run record "
                    "for group=%s label=%s",
                    self.group_dir.name,
                    self.label,
                )
