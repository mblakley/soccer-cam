"""Config-driven pipeline queue processor.

Drains the PIPELINE queue, runs each game through its configured
:class:`~video_grouper.pipeline.runner.PipelineRunner`, and on a *complete* run
flips the group's ``state.json`` to ``pipeline_complete`` and (when YouTube is
enabled) hands off to the upload processor.

It runs in one of two runtimes:

* ``service`` — Session-0-safe compute steps (stitch_correct, detect, track,
  render). A tray-runtime step (e.g. autocam) encountered here returns
  ``awaiting`` and the group is left for the tray to pick up.
* ``tray``    — interactive-desktop steps (autocam). A service-runtime step
  encountered here returns ``awaiting`` and is left for the service.

Cross-runtime handoff is mediated entirely by the per-group manifest, so the
two runtimes resume each other without direct coordination.

Concurrency: this drains one game at a time
(``_semaphore`` capacity 1). Cross-game parallelism is future work; the shared
:class:`~video_grouper.pipeline.resources.ResourceManager` is the seam for it —
it already serializes GPU/UI-bound steps so several PipelineProcessors (or a
future multi-game runner) can't oversubscribe a scarce resource.
"""

from __future__ import annotations

import asyncio
import configparser
import json
import logging
from pathlib import Path
from typing import TYPE_CHECKING

from video_grouper.utils.atomic_json import replace_file
from video_grouper.utils.config import Config, sanitize_ttt_conn
from video_grouper.utils.locking import FileLock

from .base_queue_processor import QueueProcessor
from .queue_type import QueueType
from .tasks.pipeline import PipelineTask

if TYPE_CHECKING:
    from video_grouper.pipeline.step_process import StepProcess

logger = logging.getLogger(__name__)


class PipelineProcessor(QueueProcessor):
    """Processes pipeline tasks sequentially (one game at a time per runtime)."""

    def __init__(
        self,
        storage_path: str,
        config: Config,
        upload_processor=None,
        runtime: str = "service",
        resource_manager=None,
        ntfy_processor=None,
        integrations=None,
        tray_lock: Path | None = None,
        separate_process: bool = False,
    ):
        super().__init__(storage_path, config)
        # Run the steps in a child process, one per game (the service does, so
        # opening a model cannot freeze its web page). See pipeline/step_process.
        self.separate_process = separate_process
        self._step_process: StepProcess | None = None
        # The tray's lock file (beside config.ini): the service checks it to fail
        # a step handed to a tray that isn't running. None: never times out.
        self.tray_lock = tray_lock
        # The app hands in its integrations so one TTT session backs every
        # port; a standalone processor resolves its own.
        if integrations is None:
            from video_grouper.integrations import build_integrations

            integrations = build_integrations(config, storage_path)
        self.integrations = integrations
        self.upload_processor = upload_processor
        self.runtime = runtime
        # Used by the reactive corruption-recovery path to warn the camera
        # manager when a game lost footage to a camera SD-card recording error.
        # Set post-construction by the app (ntfy is built after this processor).
        self.ntfy_processor = ntfy_processor
        # One ResourceManager shared by every run this processor drives. Built
        # from config when not supplied so a standalone processor still gates
        # GPU/RAM-heavy/UI steps correctly.
        if resource_manager is None:
            from video_grouper.pipeline.resources import build_resource_manager

            resource_manager = build_resource_manager(
                gpu_concurrency=config.pipeline.gpu_concurrency,
                ram_heavy_concurrency=config.pipeline.ram_heavy_concurrency,
            )
        self.resource_manager = resource_manager
        # Only one game runs at a time within this processor (cross-game
        # parallelism is future work; the ResourceManager is the seam for it).
        self._semaphore = asyncio.Semaphore(1)

    @property
    def queue_type(self) -> QueueType:
        return QueueType.PIPELINE

    def get_item_key(self, item: PipelineTask) -> str:  # type: ignore[override]
        # Narrows BaseTask -> PipelineTask like the other QueueProcessor
        # subclasses (download/upload/ntfy/video): a queue only ever holds tasks
        # of its own queue_type, so every item here is a PipelineTask.
        return f"{item.task_type}:{item.get_item_path()}:{hash(item)}"

    async def process_item(self, item: PipelineTask) -> None:  # type: ignore[override]
        # See get_item_key: this processor's queue is homogeneous (PipelineTask).
        async with self._semaphore:
            if not self.separate_process:
                await self._process_one(item)
                return
            from video_grouper.pipeline.step_process import (
                StepProcess,
                plugin_settings,
            )

            # Leaving the block ends the child: when the game is done, and when
            # this task is cancelled because the service is stopping.
            plugins = plugin_settings(self.config, self.storage_path)
            async with StepProcess(plugins) as self._step_process:
                try:
                    await self._process_one(item)
                finally:
                    self._step_process = None

    async def _process_one(self, item: PipelineTask) -> None:
        try:
            # Pre-flight: skip a group that's already finished the pipeline (a
            # stale task restored from disk after a crash). Re-running would
            # cost hours of GPU time on output we already have. We accept BOTH
            # the new and legacy completion statuses so a mixed-history install
            # never re-runs a completed game.
            state_file = item.group_dir / "state.json"
            if state_file.exists():
                try:
                    with open(state_file) as f:
                        state_data_preflight = json.load(f)
                    current_status = state_data_preflight.get("status")
                except (json.JSONDecodeError, OSError) as e:
                    logger.warning(
                        "PIPELINE: could not read state.json for %s "
                        "(continuing with task): %s",
                        item.group_dir.name,
                        e,
                    )
                    current_status = None
                if current_status in (
                    "pipeline_complete",
                    "ball_tracking_complete",
                    "complete",
                ):
                    logger.info(
                        "PIPELINE: skipping %s — group already at status '%s' "
                        "(likely a stale task restored from disk).",
                        item.group_dir.name,
                        current_status,
                    )
                    return

            logger.info(
                "PIPELINE: processing task (%s runtime): %s", self.runtime, item
            )

            from video_grouper.pipeline.base import StepContext
            from video_grouper.pipeline.runner import PipelineRunner

            team_name = item.team_name
            ttt_dump = item.ttt_config
            if ttt_dump is None:
                # Discovery may not have stamped it (e.g. recovery path); fall
                # back to the live config the same way the legacy path did.
                ttt_dump = (
                    sanitize_ttt_conn(self.config.ttt.model_dump())
                    if getattr(self.config, "ttt", None) and self.config.ttt.enabled
                    else None
                )

            ctx = StepContext(
                group_dir=item.group_dir,
                team_name=team_name,
                storage_path=Path(item.storage_path or self.storage_path),
                ttt_config=ttt_dump,
                entitlements=self.integrations.entitlements,
                recordings=self.integrations.recordings,
                signing_public_keys=_trusted_signing_keys(self.config),
                notify=self._notify_problem,
            )
            # A team may override which steps run on its games
            # ([TEAM.<key>] pipeline). Resolved here because this is the only
            # place holding both the pipeline config and the team list.
            team = self.config.team_for(team_name)
            step_specs = self.config.pipeline.ordered_steps(
                team_name, override_steps=team.pipeline if team else None
            )

            # Infer pipeline_preset from configured step types for TTT reporting.
            step_type_set = {s.type for s in step_specs}
            if "autocam" in step_type_set:
                pipeline_preset: str | None = "autocam"
            elif "ball_detect" in step_type_set or "render" in step_type_set:
                pipeline_preset = "homegrown"
            else:
                # TODO: preset can't be determined from step types alone
                pipeline_preset = None

            runner = PipelineRunner(
                step_specs,
                runtime=self.runtime,
                resource_manager=self.resource_manager,
                recordings=self.integrations.recordings,
                pipeline_preset=pipeline_preset,
                step_defaults=self._step_defaults(),
                runtime_running=self._runtime_running,
                step_process=self._step_process,
            )
            result = await runner.run(item.input_path, item.output_path, ctx)

            # Reactive corruption recovery: a decode step rode into an undecodable
            # region a camera wrote to its SD card (combine/trim stream-copied it
            # through). Localize + keyframe-cut re-combine the source, then re-run
            # the pipeline ONCE on the repaired input. Bounded to a single attempt
            # per game (persisted marker) so a cut that can't fix it fails
            # terminally instead of looping.
            if result.status == "failed" and result.error_kind == "decode_corruption":
                if await self._attempt_corruption_recovery(item):
                    logger.info(
                        "PIPELINE: re-running %s after corruption recovery",
                        item.group_dir.name,
                    )
                    result = await runner.run(item.input_path, item.output_path, ctx)

            if result.status == "complete":
                logger.info("PIPELINE: task completed: %s", item)
                if result.stabilization_request_id:
                    await self._handle_successful_completion(
                        item, result.stabilization_request_id
                    )
                else:
                    await self._handle_successful_completion(item)
            elif result.status == "awaiting":
                logger.info(
                    "PIPELINE: %s awaiting runtime %r; leaving for the other "
                    "runtime to resume.",
                    item.group_dir.name,
                    result.awaiting_runtime,
                )
            elif result.status == "cancelled":
                logger.info(
                    "PIPELINE: %s cancelled by user request at step %s",
                    item.group_dir.name,
                    result.failed_step,
                )
                await self._mark_cancelled(item)
            else:  # failed
                logger.error(
                    "PIPELINE: task failed at step %s for %s: %s",
                    result.failed_step,
                    item.group_dir.name,
                    result.error,
                )
                await self._mark_failed(item, result.error)
                # A failed processing step does not hold back the full-field
                # video: it uploads and is published on its own, and the group
                # stays at pipeline_failed so it can be retried (see
                # YoutubeUploadTask.full_field_only). Mark's decision:
                # training/docs/DECISIONS.md, 2026-12-06, "The full-field video
                # always uploads, even when processing fails". Usually it went
                # up when the game was trimmed, and there is nothing to queue.
                from .tasks.upload.youtube_upload_task import full_field_pending

                if self.config.youtube.enabled and full_field_pending(
                    str(item.group_dir), self.storage_path
                ):
                    logger.info(
                        "PIPELINE: queuing the full-field upload for %s despite "
                        "the processing failure",
                        item.group_dir.name,
                    )
                    await self._add_to_youtube_queue(item.group_dir)
        except Exception as e:
            logger.error("PIPELINE: error processing task %s: %s", item, e)

    def _step_defaults(self) -> dict[str, dict[str, str]]:
        """Install-level settings for a step a reprocess preset swaps in."""
        autocam = {
            key: value
            for key in ("executable", "license_key")
            if (value := getattr(self.config.autocam, key, None))
        }
        return {"autocam": autocam, "autocam_cli": autocam} if autocam else {}

    def _runtime_running(self, runtime: str) -> bool | None:
        if runtime != "tray" or self.tray_lock is None:
            return None
        from video_grouper.utils.tray_presence import tray_is_running

        return tray_is_running(self.tray_lock)

    async def _notify_problem(self, title: str, message: str) -> bool:
        """A pipeline step's alert to the camera manager, sent through NTFY.

        True once sent, False when NTFY is not set up or the send failed.
        """
        service = getattr(self.ntfy_processor, "ntfy_service", None)
        if service is None:
            logger.warning("PIPELINE: %s (NTFY not set up): %s", title, message)
            return False
        return bool(
            await service.send_notification(
                message=message, title=title, tags=["warning"], priority=4
            )
        )

    async def _attempt_corruption_recovery(self, item: PipelineTask) -> bool:
        """Try to repair a game whose pipeline failed on an undecodable region.

        Returns True when the source corruption was localized and the
        combined/trimmed input was rebuilt clean (caller re-runs the pipeline),
        False otherwise (caller fails the game terminally).

        BOUNDED: a ``corrupt_recovery_attempted`` marker is written to state.json
        BEFORE recovery runs, and a game that already carries it is refused. So a
        corruption the keyframe cut can't resolve (or a crash mid-recovery) fails
        terminally on the next pass instead of looping forever — the N=16 symptom.
        """
        name = item.group_dir.name
        if self._recovery_already_attempted(item.group_dir):
            logger.error(
                "PIPELINE: corruption persisted after recovery for %s; "
                "failing terminally (recovery already attempted)",
                name,
            )
            return False
        # Persist the attempt FIRST: even if recovery crashes, the next pass must
        # not retry it.
        self._mark_recovery_attempted(item.group_dir)

        from video_grouper.task_processors.corrupt_recovery import (
            recover_pipeline_input,
        )

        try:
            outcome = await recover_pipeline_input(
                str(item.group_dir),
                self.storage_path,
                item.input_path,
                config=self.config,
                ntfy_processor=self.ntfy_processor,
            )
        except Exception as e:  # noqa: BLE001 — recovery is best-effort
            logger.error("PIPELINE: corruption recovery raised for %s: %s", name, e)
            return False

        if outcome.repaired:
            logger.warning(
                "PIPELINE: recovered %s (~%.0fs lost to camera corruption); "
                "re-running pipeline on the repaired input",
                name,
                outcome.lost_seconds,
            )
            # The damaged full-field video may be on YouTube already; the
            # repaired one goes up now, not when tracking finishes.
            if self.config.youtube.enabled and self.upload_processor:
                await self._add_to_youtube_queue(item.group_dir)
            return True
        logger.error(
            "PIPELINE: could not recover %s from corruption: %s", name, outcome.reason
        )
        return False

    @staticmethod
    def _recovery_already_attempted(group_dir: Path) -> bool:
        state_file = group_dir / "state.json"
        try:
            with open(state_file) as f:
                return bool(json.load(f).get("corrupt_recovery_attempted"))
        except (OSError, json.JSONDecodeError):
            return False

    @staticmethod
    def _mark_recovery_attempted(group_dir: Path) -> None:
        state_file = group_dir / "state.json"
        try:
            _edit_state(
                state_file,
                lambda state_data: state_data.update(corrupt_recovery_attempted=True),
            )
        except (OSError, json.JSONDecodeError) as e:
            logger.error(
                "PIPELINE: could not mark recovery attempt for %s: %s",
                group_dir.name,
                e,
            )

    @staticmethod
    def _read_team_name(group_dir: Path) -> str | None:
        """Read team_name from match_info.ini if present, else None.

        Mirrors PipelineDiscoveryProcessor._read_team_name so the processor
        can recover a team name when a task arrives without one.
        """
        match_info_path = group_dir / "match_info.ini"
        if not match_info_path.exists():
            return None
        try:
            parser = configparser.ConfigParser()
            parser.read(match_info_path, encoding="utf-8")
            if parser.has_option("MATCH", "team_name"):
                return parser.get("MATCH", "team_name") or None
        except Exception as e:
            logger.debug(
                "PIPELINE: could not read team_name from %s: %s", match_info_path, e
            )
        return None

    async def _handle_successful_completion(
        self, item: PipelineTask, stabilization_request_id: str | None = None
    ) -> None:
        group_dir = item.group_dir
        group_name = group_dir.name

        logger.info(
            "PIPELINE: updating group '%s' status to pipeline_complete", group_name
        )
        state_file = group_dir / "state.json"

        if not state_file.exists():
            logger.warning(
                "PIPELINE: state.json not found for group %s on success", group_name
            )
            return

        try:
            if stabilization_request_id:
                from video_grouper.pipeline.reprocess import read_reprocess_request
                from video_grouper.pipeline.stabilization_publication import (
                    KEY,
                    RENDERED,
                    group_status_for,
                    prepare_publication,
                    render_identity_and_stat,
                )

                # Hashed and stat'ed from one open file, so the stat that lets
                # the upload skip re-hashing describes the hashed bytes.
                rendered, stat = await asyncio.to_thread(
                    render_identity_and_stat, Path(item.output_path)
                )
                queue_upload = False
                replaced = False

                def mark_render(state_data: dict) -> None:
                    nonlocal queue_upload, replaced
                    active = read_reprocess_request(group_dir)
                    if active is None or active.request_id != stabilization_request_id:
                        replaced = True
                        return
                    prepare_publication(
                        state_data,
                        stabilization_request_id,
                        rendered,
                        upload=self.config.youtube.enabled,
                    )
                    # Always leave a settled status: a re-run that rendered the
                    # same bytes keeps its publication's outcome rather than
                    # being queued for processing again.
                    publication = state_data[KEY]
                    # Lets the upload skip hashing a render unchanged since now.
                    publication["output_stat"] = stat
                    state_data["status"] = group_status_for(publication)
                    queue_upload = publication["status"] == RENDERED

                _edit_state(state_file, mark_render)
                if replaced:
                    logger.info(
                        "PIPELINE: %s: request %s is no longer the recording's "
                        "request; its render is not published",
                        group_name,
                        stabilization_request_id,
                    )
                if not queue_upload:
                    return
            else:
                from video_grouper.pipeline.reprocess import replacement_owed

                if replacement_owed(group_dir):
                    # Asked for while this run was under way: the next run makes it.
                    logger.info(
                        "PIPELINE: %s is made again with what changed", group_name
                    )
                    return
                _edit_state(
                    state_file,
                    lambda state_data: state_data.update(status="pipeline_complete"),
                )
        except (OSError, json.JSONDecodeError) as e:
            logger.error(
                "PIPELINE: could not update status for group %s: %s", group_name, e
            )
            return

        if self.config.youtube.enabled:
            logger.info("PIPELINE: queuing YouTube upload for group %s", group_name)
            await self._add_to_youtube_queue(group_dir)
        else:
            logger.info(
                "PIPELINE: YouTube uploads disabled; skipping upload for %s", group_name
            )

    async def _mark_cancelled(self, item: PipelineTask) -> None:
        """Mark the group as cancelled and clear the reprocess request.

        Leaving ``reprocess_request.json`` in place after a cancel would
        re-queue the same config the user just abandoned. Deleting it
        means a cancelled reprocess returns the recording to a stable
        "use whatever's already on disk" state. Only that the next video
        replaces the uploaded one is kept, until one has.
        """
        from video_grouper.pipeline.reprocess import ReprocessRequest, replacement_owed

        state_file = item.group_dir / "state.json"
        if state_file.exists():
            try:

                def cancel(state_data: dict) -> None:
                    state_data["status"] = "pipeline_cancelled"
                    state_data.pop("pipeline_error", None)

                _edit_state(state_file, cancel)
            except (OSError, json.JSONDecodeError) as e:
                logger.error(
                    "PIPELINE: could not record cancellation for %s: %s",
                    item.group_dir.name,
                    e,
                )
        # Clear the reprocess request so the next run doesn't pick up
        # the config that was just cancelled.
        reproc = item.group_dir / "reprocess_request.json"
        if reproc.exists():
            owed = replacement_owed(item.group_dir)
            try:
                if owed:
                    reproc.write_text(
                        ReprocessRequest(**owed).model_dump_json(exclude_none=True),
                        encoding="utf-8",
                    )
                else:
                    reproc.unlink()
            except OSError as e:
                logger.warning("PIPELINE: could not clear %s: %s", reproc, e)

    async def _mark_failed(self, item: PipelineTask, error: str | None) -> None:
        """Record a pipeline failure on the group's state.json (non-fatal).

        Sets ``status = pipeline_failed`` so the dashboard / auditor can surface
        the stuck game; the per-step manifest holds the detailed error.
        """
        state_file = item.group_dir / "state.json"
        if not state_file.exists():
            return
        try:

            def fail(state_data: dict) -> None:
                state_data["status"] = "pipeline_failed"
                if error:
                    state_data["pipeline_error"] = error

            _edit_state(state_file, fail)
        except (OSError, json.JSONDecodeError) as e:
            logger.error(
                "PIPELINE: could not record failure for group %s: %s",
                item.group_dir.name,
                e,
            )

    async def _add_to_youtube_queue(self, group_dir: Path) -> None:
        try:
            from video_grouper.task_processors.tasks.upload import YoutubeUploadTask

            relative_group_dir = group_dir.relative_to(Path(self.storage_path))
            youtube_task = YoutubeUploadTask(group_dir=str(relative_group_dir))

            if self.upload_processor:
                await self.upload_processor.add_work(youtube_task)
                logger.info(
                    "PIPELINE: queued YouTube upload for group %s", group_dir.name
                )
            else:
                logger.warning(
                    "PIPELINE: no upload processor available for group %s",
                    group_dir.name,
                )
        except Exception as e:
            logger.error(
                "PIPELINE: error creating YouTube upload task for %s: %s",
                group_dir.name,
                e,
            )


def _edit_state(state_file: Path, mutate) -> None:
    """Read-modify-write ``state.json`` under the same lock DirectoryState
    uses, so a concurrent writer (an upload saving its receipt while a retry
    finishes) is not overwritten. Raises OSError / JSONDecodeError."""
    with FileLock(str(state_file)):
        state_data: dict = {}
        if state_file.exists():
            with open(state_file) as f:
                state_data = json.load(f)
        mutate(state_data)
        tmp = state_file.with_name(state_file.name + ".tmp")
        with open(tmp, "w") as f:
            json.dump(state_data, f, indent=4)
        replace_file(str(tmp), str(state_file))


def _trusted_signing_keys(config) -> list[str]:
    """The release's signing keys plus any the config adds."""
    from video_grouper.utils.config import RELEASE_SIGNING_PUBLIC_KEYS

    ttt = getattr(config, "ttt", None)
    trusted = getattr(ttt, "trusted_signing_keys", None)
    if callable(trusted):
        return list(trusted())
    return list(RELEASE_SIGNING_PUBLIC_KEYS)
