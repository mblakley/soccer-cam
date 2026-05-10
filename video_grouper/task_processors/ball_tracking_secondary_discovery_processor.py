"""Discovery processor for ancillary ball-tracking secondary passes.

Scans for groups in ``ball_tracking_complete`` and enqueues one
:class:`BallTrackingSecondaryTask` per configured (label, model_path)
that doesn't already have a recorded outcome under
``state.json["secondary_runs"][label]``.

Disabled when ``[BALL_TRACKING.SECONDARY].enabled = False`` or no
``models`` entries are configured. Uses the same
:class:`BallTrackingProcessor` queue as the primary homegrown task.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

from .base_polling_processor import PollingProcessor
from .tasks.ball_tracking.ball_tracking_secondary_task import (
    BallTrackingSecondaryTask,
)
from .tasks.ball_tracking.utils import get_ball_tracking_io_paths
from video_grouper.utils.config import Config

logger = logging.getLogger(__name__)


class BallTrackingSecondaryDiscoveryProcessor(PollingProcessor):
    def __init__(
        self,
        storage_path: str,
        config: Config,
        ball_tracking_processor=None,
        poll_interval: int = 60,
    ):
        super().__init__(storage_path, config, poll_interval)
        self.ball_tracking_processor = ball_tracking_processor

    async def discover_work(self) -> None:
        sec_cfg = self.config.ball_tracking.secondary
        if not sec_cfg.enabled or not sec_cfg.models:
            return
        if not self.ball_tracking_processor:
            logger.warning(
                "BALL_TRACKING_SECONDARY_DISCOVERY: no processor available; skipping"
            )
            return

        logger.info(
            "BALL_TRACKING_SECONDARY_DISCOVERY: scanning for ball_tracking_complete "
            "groups (%d models configured)",
            len(sec_cfg.models),
        )
        groups_dir = Path(self.storage_path)
        for group_dir in groups_dir.iterdir():
            if not group_dir.is_dir():
                continue
            state_file = group_dir / "state.json"
            if not state_file.exists():
                continue
            try:
                with open(state_file, "r") as f:
                    state_data = json.load(f)
            except (json.JSONDecodeError, OSError) as e:
                logger.error(
                    "BALL_TRACKING_SECONDARY_DISCOVERY: error reading state.json "
                    "for %s: %s",
                    group_dir.name,
                    e,
                )
                continue
            if state_data.get("status") != "ball_tracking_complete":
                continue

            existing_runs = state_data.get("secondary_runs") or {}
            await self._enqueue_pending_for(group_dir, existing_runs)

        logger.info("BALL_TRACKING_SECONDARY_DISCOVERY: discovery complete")

    async def _enqueue_pending_for(self, group_dir: Path, existing_runs: dict) -> None:
        sec_cfg = self.config.ball_tracking.secondary
        homegrown_cfg = self.config.ball_tracking.homegrown

        try:
            input_path, _primary_output = get_ball_tracking_io_paths(
                group_dir, output_ext="mp4"
            )
        except FileNotFoundError as e:
            logger.error(
                "BALL_TRACKING_SECONDARY_DISCOVERY: cannot enqueue %s: %s",
                group_dir.name,
                e,
            )
            return

        team_name = self._read_team_name(group_dir)
        ttt_dump = (
            self.config.ttt.model_dump()
            if getattr(self.config, "ttt", None) and self.config.ttt.enabled
            else None
        )

        for entry in sec_cfg.models:
            label = entry.label
            prior = existing_runs.get(label)
            if isinstance(prior, dict) and prior.get("status") == "done":
                continue

            output_path = self._derive_pass_output(input_path, label)
            provider_config = self._build_per_pass_config(
                homegrown_cfg, sec_cfg, entry.model_path
            )
            task = BallTrackingSecondaryTask(
                group_dir=group_dir,
                input_path=input_path,
                output_path=output_path,
                provider_config=provider_config,
                label=label,
                model_path=entry.model_path,
                team_name=team_name,
                storage_path=str(self.storage_path),
                ttt_config=ttt_dump,
            )
            try:
                await self.ball_tracking_processor.add_work(task)
                logger.info(
                    "BALL_TRACKING_SECONDARY_DISCOVERY: enqueued %s (label=%s)",
                    group_dir.name,
                    label,
                )
            except Exception as e:
                logger.error(
                    "BALL_TRACKING_SECONDARY_DISCOVERY: failed to enqueue %s "
                    "(label=%s): %s",
                    group_dir.name,
                    label,
                    e,
                )

    @staticmethod
    def _derive_pass_output(input_path: str, label: str) -> str:
        """`<base>-raw.mp4` → `<base>_secondary_<label>.mp4`."""
        in_path = Path(input_path)
        if in_path.name.endswith("-raw.mp4"):
            base = in_path.name[: -len("-raw.mp4")]
        else:
            base = in_path.stem
        return str(in_path.with_name(f"{base}_secondary_{label}.mp4"))

    @staticmethod
    def _build_per_pass_config(homegrown_cfg, sec_cfg, model_path: str) -> dict:
        """Derive a HomegrownProviderConfig dict for one secondary pass.

        Inherits detect/track/render fields from the primary homegrown
        config, overrides ``model_path`` and ``model_key`` (forces the
        plaintext-on-disk path), ``device`` (if secondary overrides it),
        and ``enabled_stages`` (secondary-specific list).
        """
        base_dump = homegrown_cfg.model_dump()
        base_dump["model_path"] = model_path
        base_dump["model_key"] = None
        base_dump["enabled_stages"] = list(sec_cfg.enabled_stages)
        if sec_cfg.device:
            base_dump["device"] = sec_cfg.device
        return base_dump

    @staticmethod
    def _read_team_name(group_dir: Path) -> str | None:
        match_info_path = group_dir / "match_info.ini"
        if not match_info_path.exists():
            return None
        try:
            import configparser

            parser = configparser.ConfigParser()
            parser.read(match_info_path, encoding="utf-8")
            if parser.has_option("MATCH", "team_name"):
                return parser.get("MATCH", "team_name") or None
        except Exception as e:
            logger.debug(
                "BALL_TRACKING_SECONDARY_DISCOVERY: could not read team_name "
                "from %s: %s",
                match_info_path,
                e,
            )
        return None
