import asyncio
import os
import platform
from pathlib import Path

from video_grouper.api_integrations.command_executor import CommandExecutor
from video_grouper.api_integrations.ntfy_response import create_ntfy_response_service
from video_grouper.task_processors import (
    ArchiveProcessor,
    CameraPoller,
    ClipDiscoveryProcessor,
    ClipProcessor,
    DownloadProcessor,
    NtfyProcessor,
    StateAuditor,
    UploadProcessor,
    VideoProcessor,
)
from video_grouper.task_processors.register_tasks import register_service_tasks
from video_grouper.task_processors.tag_clip_processor import TagClipProcessor
from video_grouper.task_processors.update_check_processor import UpdateCheckProcessor
from video_grouper.utils.config import Config
from video_grouper.utils.error_tracker import ErrorTracker
from video_grouper.utils.game_files import let_person_in
from video_grouper.utils.logger import get_logger, setup_logging_from_config
from video_grouper.utils.loop_watch import LoopWatch
from video_grouper.utils.private_files import protect_saved_files
from video_grouper.utils.service_access import folders_in
from video_grouper.version import get_version

# Configure logging will be done after config is loaded
logger = get_logger(__name__)


class SoccerCamApp:
    """
    Refactored SoccerCamApp that orchestrates task processors.
    Each task processor is self-contained and manages its own queue and state.
    """

    def __init__(self, config: Config, camera=None, config_path: Path | None = None):
        """
        Initialize the SoccerCamApp with task processors.

        Args:
            config: Configuration object
            camera: Camera object or dict of {name: Camera} (optional, will be created if not provided)
        """
        # Fail fast on incompatible platform/step combinations BEFORE any side
        # effects (logging setup, file handles). Otherwise a downstream raise
        # leaves loggers open and breaks test cleanup on Windows. A tray-runtime
        # step (e.g. autocam, which drives an interactive desktop app) can't run
        # on Linux/Docker — refuse to start when one is configured on a
        # non-Windows host.
        if config.pipeline.is_active() and platform.system() != "Windows":
            import video_grouper.pipeline.register_steps  # noqa: F401
            from video_grouper.pipeline import get_step_meta

            for spec in config.pipeline.ordered_steps():
                try:
                    meta = get_step_meta(spec.type)
                except ValueError:
                    continue
                if meta.runtime == "tray":
                    raise RuntimeError(
                        f"[PIPELINE] step {spec.type!r} requires the interactive "
                        "desktop (runtime='tray') and is Windows-only. "
                        "Remove it or run on Windows."
                    )

        # Phase 4: a node configured as a worker MUST run via
        # `python -m video_grouper.worker` — the regular orchestrator
        # entry point doesn't know how to poll a master. Refuse to start
        # the orchestrator under role=worker.
        if config.node.role == "worker":
            raise RuntimeError(
                "[NODE].role = 'worker'; this node is configured as a "
                "remote worker. Use `python -m video_grouper.worker` "
                "instead of the orchestrator entry point."
            )

        # Setup logging from config
        setup_logging_from_config(config)

        # Stash for the auth server's config editor (Phase 1).
        self.config_path: Path | None = config_path

        # Initialize mock services if environment variables are set
        try:
            from video_grouper.task_processors.services.mock_services import (
                initialize_mock_services,
            )

            initialize_mock_services()
        except ImportError:
            pass  # Mock services not available, continue with real services

        # Before anything imports ONNX Runtime: choose its build (CUDA or
        # DirectML), then turn off its platform telemetry.
        from video_grouper.inference.ort_privacy import disable_ort_telemetry
        from video_grouper.inference.runtime_select import select_onnx_runtime

        select_onnx_runtime()

        disable_ort_telemetry()
        self.config = config
        self.storage_path = os.path.abspath(config.storage.path)
        logger.info(f"Using storage path: {self.storage_path}")

        # Shared error tracker — used by all processors and the TTT reporter
        self.error_tracker = ErrorTracker(max_errors=100)

        # What changed on the other end of the device link: the device link
        # processor records each check-in's change counters here and the
        # processors that fetch from TTT read them, fetching only on a change.
        # Local actions (sign-in, saved settings) ask it for a check-in now.
        from video_grouper.integrations.device_link import RemoteChanges

        self.remote_changes = RemoteChanges()

        # Validate storage path is usable
        self._validate_storage_path()

        # Get poll interval from config
        self.poll_interval = config.app.check_interval_seconds

        # Instantiate shared processors in dependency order.
        # Archive runs after upload: a group is only safe to reclaim locally
        # once its videos are on YouTube. Its own queue keeps the hashing of
        # tens of GB off the upload path.
        self.archive_processor = ArchiveProcessor(
            storage_path=self.storage_path, config=self.config
        )
        self.upload_processor = UploadProcessor(
            storage_path=self.storage_path,
            config=self.config,
            archive_processor=self.archive_processor,
        )
        self.video_processor = VideoProcessor(
            storage_path=self.storage_path,
            config=self.config,
            upload_processor=self.upload_processor,
        )

        # The config-driven pipeline is the sole post-trim-processing path.
        # When [PIPELINE] is active we run the PipelineProcessor (service
        # runtime — Session-0-safe steps; tray steps hand off to the tray) +
        # PipelineDiscoveryProcessor. When it is not active, trimmed groups skip
        # straight to upload (see VideoProcessor / StateAuditor).
        self.pipeline_processor = None
        self.pipeline_discovery_processor = None
        self.community_plugin_loader = None
        # Single ResourceManager shared by every worker that touches
        # GPU / RAM-heavy compute on this box — the config-driven
        # pipeline AND the TTT-feature workers (clip request /
        # highlight reel / TTT job). Built once here so the TTT
        # workers serialise against the same pool the pipeline steps
        # use; otherwise a clip-request FFmpeg trim could overlap a
        # render-step warpAffine and oversubscribe RAM.
        from video_grouper.pipeline.resources import build_resource_manager

        self.resource_manager = build_resource_manager(
            gpu_concurrency=self.config.pipeline.gpu_concurrency,
            ram_heavy_concurrency=self.config.pipeline.ram_heavy_concurrency,
        )
        # The one composition point for outside services (TTT today). Every
        # port, and every processor not yet on a port, shares its TTT session.
        from video_grouper.integrations import activate, build_integrations

        # activate(): code that can't be handed a port (tasks restored from a
        # queue file) reaches the same integrations through active().
        self.integrations = activate(build_integrations(self.config, self.storage_path))
        if self.config.pipeline.is_active():
            # Side-effect import: registers the built-in pipeline steps.
            import video_grouper.pipeline.register_steps  # noqa: F401

            # Community (unsigned, local, opt-in) plugins register next, before
            # the TTT premium loader runs later in the TTT-enabled block. Load
            # order: built-in -> community -> TTT (last writer wins on a name
            # collision). Wrapped so a loader failure never crashes startup.
            if self.config.pipeline.community_plugins_enabled:
                try:
                    from video_grouper.plugins.community_loader import (
                        CommunityPluginLoader,
                    )

                    self.community_plugin_loader = CommunityPluginLoader(
                        Path(self.storage_path) / "plugins" / "community"
                    )
                    self.community_plugin_loader.load_plugins()
                    logger.info(
                        "Community plugins enabled, %d loaded",
                        len(self.community_plugin_loader.get_loaded()),
                    )
                except Exception:
                    logger.warning("Failed to load community plugins", exc_info=True)

            from video_grouper.task_processors.pipeline_discovery_processor import (
                PipelineDiscoveryProcessor,
            )
            from video_grouper.task_processors.pipeline_processor import (
                PipelineProcessor,
            )
            from video_grouper.utils.tray_presence import tray_lock_path

            self.pipeline_processor = PipelineProcessor(
                storage_path=self.storage_path,
                config=self.config,
                upload_processor=self.upload_processor,
                runtime="service",
                resource_manager=self.resource_manager,
                integrations=self.integrations,
                tray_lock=(
                    tray_lock_path(self.config_path)
                    if self.config_path is not None
                    else None
                ),
                separate_process=True,
            )
            self.pipeline_discovery_processor = PipelineDiscoveryProcessor(
                storage_path=self.storage_path,
                config=self.config,
                pipeline_processor=self.pipeline_processor,
            )
            logger.info(
                "PIPELINE: config-driven pipeline active (%d steps).",
                len(self.config.pipeline.ordered_steps()),
            )

        # Cross-app handoff for a tray-runtime step (e.g. autocam): the tray
        # flips state.json to ``pipeline_complete`` (or the legacy
        # ``ball_tracking_complete`` for in-flight groups) but has no
        # UploadProcessor of its own. StateAuditor only runs at startup so it
        # can't catch the transition post-boot. This polling processor scans
        # state.json files every 60s and queues uploads to the service's
        # UploadProcessor. Team Tech Tools publications can still be retried
        # after YouTube uploading is turned off.
        self.upload_recovery_processor = None
        if self.config.youtube.enabled or self.config.ttt.enabled:
            from video_grouper.task_processors.upload_recovery_processor import (
                UploadRecoveryProcessor,
            )

            self.upload_recovery_processor = UploadRecoveryProcessor(
                storage_path=self.storage_path,
                config=self.config,
                upload_processor=self.upload_processor,
            )

        # Initialize per-camera processors
        self.cameras: dict = {}
        self.download_processors: dict = {}
        self.camera_pollers: dict = {}

        if isinstance(camera, dict):
            # Dict of {name: Camera} provided
            provided_cameras = camera
        elif camera is not None:
            # Single camera provided (backward compat for tests)
            provided_cameras = {config.camera.name: camera}
        else:
            provided_cameras = {}

        for cam_config in config.cameras:
            cam_name = cam_config.name

            if not cam_config.enabled:
                logger.info("Camera %s is disabled, skipping", cam_name)
                continue

            if cam_name in provided_cameras:
                cam = provided_cameras[cam_name]
            else:
                cam = self._create_camera(cam_config, self.storage_path)

            self.cameras[cam_name] = cam

            dl_proc = DownloadProcessor(
                storage_path=self.storage_path,
                config=self.config,
                camera=cam,
                video_processor=self.video_processor,
            )
            self.download_processors[cam_name] = dl_proc

            poller = CameraPoller(
                storage_path=self.storage_path,
                config=self.config,
                camera=cam,
                download_processor=dl_proc,
                poll_interval=self.poll_interval,
            )
            # A camera found at a new address is saved here (cameras/relocate).
            poller.config_path = self.config_path
            self.camera_pollers[cam_name] = poller

        # Backward compat: expose first camera's processors as singular attributes
        if self.cameras:
            first_name = next(iter(self.cameras))
            self._first_camera_name = first_name
        else:
            self._first_camera_name = None

        self.ntfy_processor = None
        if self.config.ntfy.enabled:
            from video_grouper.schedule import build_schedule_sources
            from video_grouper.task_processors.services.match_info_service import (
                MatchInfoService,
            )
            from video_grouper.task_processors.services.mock_services import (
                create_playmetrics_service,
                create_teamsnap_service,
            )
            from video_grouper.task_processors.services.ntfy_service import NtfyService

            # Create services first
            teamsnap_service = create_teamsnap_service(self.config.teamsnap)
            try:
                playmetrics_service = create_playmetrics_service(
                    self.config.playmetrics
                )
            except RuntimeError as e:
                logger.error(f"PlayMetricsService failed to initialize: {e}")
                logger.warning("Continuing without PlayMetrics integration")
                playmetrics_service = create_playmetrics_service(
                    type("_Cfg", (), {"enabled": False, "teams": []})()
                )

            # Create NTFY processor first (without service)
            self.ntfy_processor = NtfyProcessor(
                storage_path=self.storage_path,
                config=self.config,
                ntfy_service=None,  # Will be set after creation
                match_info_service=None,  # Will be set after creation
                poll_interval=30,
                video_processor=self.video_processor,
            )

            # Create NTFY service with callback to processor
            ntfy_service = NtfyService(
                self.config.ntfy,
                self.storage_path,
                completion_callback=self.ntfy_processor._check_match_info_completion,
            )

            # Create match info service
            match_info_service = MatchInfoService(
                build_schedule_sources(
                    self.config,
                    teamsnap=teamsnap_service,
                    playmetrics=playmetrics_service,
                    ttt_schedule=getattr(self, "_schedule_service", None),
                ),
                ntfy_service=ntfy_service,
            )

            # Set the services in the processor
            self.ntfy_processor.ntfy_service = ntfy_service
            self.ntfy_processor.match_info_service = match_info_service

            # Wire event-driven transitions into VideoProcessor
            self.video_processor.match_info_service = match_info_service
            self.video_processor.ntfy_processor = self.ntfy_processor

            # Wire ntfy into the PipelineProcessor so reactive corruption
            # recovery can warn the camera manager about lost footage.
            if self.pipeline_processor is not None:
                self.pipeline_processor.ntfy_processor = self.ntfy_processor

            # Wire ntfy_service into UploadProcessor for auth failure notifications
            # and playlist name requests
            self.upload_processor.ntfy_service = ntfy_service

            # Wire ntfy_service into all CameraPollers for unplug notifications
            for poller in self.camera_pollers.values():
                poller.ntfy_service = ntfy_service

        # TTT Clip Request Processor + Highlight Reel Processor (optional)
        self.clip_request_processor = None
        self.highlight_reel_processor = None
        if self.config.ttt.enabled:
            try:
                from video_grouper.utils.google_drive_upload import GoogleDriveUploader

                # The integrations' shared session -- not a second client.
                ttt_client = self.integrations.shared_ttt_client()
                if ttt_client.has_session():
                    # Auto-claim camera-manager rows for every team the
                    # signed-in user is on. Best-effort; never blocks startup.
                    from video_grouper.web.auth_server import (
                        auto_claim_camera_manager,
                    )

                    auto_claim_camera_manager(ttt_client)
                else:
                    logger.warning(
                        "TTT: not signed in. Use 'Sign in to Team Tech Tools' on "
                        "the dashboard (config email/password is no longer used)."
                    )

                # Initialize plugin manager
                try:
                    from video_grouper.plugins.plugin_manager import PluginManager

                    self.plugin_manager = PluginManager(
                        entitlements=self.integrations.entitlements,
                        storage_path=Path(self.storage_path),
                        public_keys=self.config.ttt.trusted_signing_keys(),
                        refresh_headroom_days=self.config.ttt.plugin_refresh_headroom_days,
                    )
                    self.plugin_manager.sync_plugins()
                    self.plugin_manager.load_plugins()
                    logger.info(
                        "Plugin manager initialized, %d plugins loaded",
                        len(self.plugin_manager.get_loaded_plugins()),
                    )
                except Exception:
                    logger.warning("Failed to initialize plugin manager", exc_info=True)

                drive_uploader = GoogleDriveUploader(self.storage_path)

                # YouTube uploader for delivery_method='youtube' clip requests.
                # Reuses the camera manager's existing YouTube OAuth tokens.
                youtube_uploader = None
                try:
                    from video_grouper.utils.youtube_upload import (
                        YouTubeUploader,
                        get_youtube_paths,
                    )

                    credentials_file, token_file = get_youtube_paths(self.storage_path)
                    if self.config.youtube.skip_upload:
                        youtube_uploader = YouTubeUploader(
                            credentials_file, token_file, skip_upload=True
                        )
                        logger.warning(
                            "YOUTUBE_SKIP_UPLOAD: [youtube] skip_upload=true — uploads will return fake video ids (smoke-test mode)"
                        )
                    elif os.path.exists(token_file):
                        youtube_uploader = YouTubeUploader(credentials_file, token_file)
                        logger.info(
                            "TTT clip requests: YouTube uploader initialized (camera manager's channel)"
                        )
                    else:
                        logger.info(
                            "TTT clip requests: YouTube token not present; youtube delivery will be skipped until the manager authenticates"
                        )
                except Exception:
                    logger.warning(
                        "Failed to initialize YouTube uploader for clip requests",
                        exc_info=True,
                    )

                # Get ntfy_service from ntfy_processor if available
                ntfy_service = None
                if self.ntfy_processor and hasattr(self.ntfy_processor, "ntfy_service"):
                    ntfy_service = self.ntfy_processor.ntfy_service

                # Build the TTT feature processors. Each is a normal
                # ``QueueProcessor`` — same pattern as Download / Video
                # / Upload / Pipeline / Clip / Ntfy. TTTPoller (built
                # further down) polls TTT and enqueues onto each one.
                from video_grouper.task_processors.clip_request_processor import (
                    ClipRequestProcessor,
                )
                from video_grouper.task_processors.reprocess_request_processor import (
                    ReprocessRequestProcessor,
                )

                self.clip_request_processor = ClipRequestProcessor(
                    storage_path=self.storage_path,
                    config=self.config,
                    work=self.integrations.work,
                    drive_uploader=drive_uploader,
                    ntfy_service=ntfy_service,
                    youtube_uploader=youtube_uploader,
                    resource_manager=self.resource_manager,
                )
                logger.info("TTT ClipRequestProcessor initialized")

                if youtube_uploader is not None:
                    from video_grouper.task_processors.highlight_reel_processor import (
                        HighlightReelProcessor,
                    )

                    self.highlight_reel_processor = HighlightReelProcessor(
                        storage_path=self.storage_path,
                        config=self.config,
                        work=self.integrations.work,
                        youtube_uploader=youtube_uploader,
                        resource_manager=self.resource_manager,
                        changes=self.remote_changes,
                    )
                    logger.info("TTT HighlightReelProcessor initialized")

                # Reprocess request bridge — cross-network reprocess flow
                # from TTT. Light work, but same pattern.
                self.reprocess_request_processor = ReprocessRequestProcessor(
                    storage_path=self.storage_path,
                    config=self.config,
                    work=self.integrations.work,
                    resource_manager=self.resource_manager,
                    # S3: a verify_phases request starts the NTFY verify-loop.
                    on_verify_phases=(
                        self.ntfy_processor.request_phase_verify
                        if self.ntfy_processor is not None
                        else None
                    ),
                )
                logger.info("TTT ReprocessRequestProcessor initialized")

                self._ttt_client = ttt_client

                # Schedule service — caches TTT team schedule and auto-matches
                # recordings to games. Best-effort; never blocks startup.
                try:
                    from video_grouper.task_processors.services.schedule_service import (
                        ScheduleService,
                    )

                    schedule_service = ScheduleService(
                        self.storage_path,
                        self.config,
                        ttt_client,
                        changes=self.remote_changes,
                    )
                    self._schedule_service = schedule_service
                    # Wire into match_info_service if the NTFY block already created it
                    if (
                        self.ntfy_processor is not None
                        and getattr(self.ntfy_processor, "match_info_service", None)
                        is not None
                    ):
                        from video_grouper.schedule.sources.ttt import (
                            TTTScheduleSource,
                        )

                        self.ntfy_processor.match_info_service.add_source(
                            TTTScheduleSource(
                                schedule_service,
                                shared_routing=bool(self.config.ttt.shared_team_ids),
                            )
                        )
                except Exception:
                    logger.warning(
                        "ScheduleService failed to initialize", exc_info=True
                    )
            except Exception as e:
                logger.error(f"Failed to initialize TTT processors: {e}")

        # Moment tagging — clip generation and highlight compilation
        self.clip_processor = None
        self.clip_discovery_processor = None
        self._moment_api_client = None

        if self.config.ttt.enabled or self.config.moment_tagging.enabled:
            from video_grouper.api_integrations.moment_api_client import MomentApiClient

            logger.info("Moment tagging enabled -- initializing clip processors")
            use_shared_session = self.config.ttt.enabled and not (
                self.config.moment_tagging.enabled
                and self.config.moment_tagging.service_role_key
            )
            if use_shared_session:
                moment_session = self.integrations.shared_ttt_client()
                self._moment_api_client = MomentApiClient(
                    api_base_url=moment_session.api_base_url,
                    get_token=moment_session.access_token_for_request,
                    allow_legacy_pending=False,
                )
            else:
                self._moment_api_client = MomentApiClient(
                    api_base_url=self.config.moment_tagging.api_base_url,
                    bearer_token=self.config.moment_tagging.service_role_key,
                )

            # Reuse existing YouTube uploader if available
            youtube_uploader = None
            if self.config.youtube.enabled:
                try:
                    from video_grouper.utils.youtube_upload import (
                        YouTubeUploader,
                        get_youtube_paths,
                    )

                    creds_file, token_file = get_youtube_paths(self.storage_path)
                    youtube_uploader = YouTubeUploader(
                        creds_file,
                        token_file,
                        skip_upload=self.config.youtube.skip_upload,
                    )
                except Exception as e:
                    logger.warning(
                        "Could not initialize YouTube uploader for clips: %s", e
                    )

            self.clip_processor = ClipProcessor(
                storage_path=self.storage_path,
                config=self.config,
                api_client=self._moment_api_client,
                youtube_uploader=youtube_uploader,
            )
            self.clip_discovery_processor = ClipDiscoveryProcessor(
                storage_path=self.storage_path,
                config=self.config,
                api_client=self._moment_api_client,
                clip_processor=self.clip_processor,
                poll_interval=self.poll_interval,
                # TTT's work counter says when tags changed; a moment-tagging
                # service of its own has none, so it is asked on a timer.
                changes=self.remote_changes if use_shared_session else None,
            )

        # Clips from a tag file someone opens on the web page. Needs no account.
        self.tag_clip_processor = TagClipProcessor(
            self.storage_path, self.config, self.resource_manager
        )

        # TTT job handler (optional) + single TTTPoller.
        self.ttt_job_processor = None
        self.ttt_poller = None
        if self.config.ttt.enabled:
            try:
                ttt_client = getattr(self, "_ttt_client", None)
                if not ttt_client:
                    # The integrations' shared session -- not a second client.
                    ttt_client = self.integrations.shared_ttt_client()
                    if ttt_client.has_session():
                        from video_grouper.web.auth_server import (
                            auto_claim_camera_manager,
                        )

                        auto_claim_camera_manager(ttt_client)
                    self._ttt_client = ttt_client

                # Job processor is only initialized when TTT job polling is on.
                if self.config.ttt.job_polling_enabled:
                    from video_grouper.task_processors.ttt_job_processor import (
                        TTTJobProcessor,
                    )

                    self.ttt_job_processor = TTTJobProcessor(
                        storage_path=self.storage_path,
                        config=self.config,
                        work=self.integrations.work,
                        camera=self.camera,
                        download_processor=self.download_processor,
                        video_processor=self.video_processor,
                        upload_processor=self.upload_processor,
                        resource_manager=self.resource_manager,
                    )
                    logger.info("TTT JobProcessor initialized")

                # Single TTTPoller polls the work source and enqueues onto
                # each kind's processor. It keeps the TTT client only for the
                # schedule refresh's session gate.
                has_any = any(
                    p is not None
                    for p in (
                        self.clip_request_processor,
                        self.highlight_reel_processor,
                        getattr(self, "reprocess_request_processor", None),
                        self.ttt_job_processor,
                    )
                )
                if has_any:
                    from video_grouper.task_processors.ttt_poller import TTTPoller

                    self.ttt_poller = TTTPoller(
                        storage_path=self.storage_path,
                        config=self.config,
                        ttt_client=ttt_client,
                        work=self.integrations.work,
                        clip_request_processor=self.clip_request_processor,
                        highlight_reel_processor=self.highlight_reel_processor,
                        ttt_job_processor=self.ttt_job_processor,
                        reprocess_request_processor=getattr(
                            self, "reprocess_request_processor", None
                        ),
                        schedule_service=getattr(self, "_schedule_service", None),
                        changes=self.remote_changes,
                    )
                    logger.info("TTTPoller initialized")
            except Exception as e:
                logger.error(f"Failed to initialize TTTPoller: {e}")

        # Device link: announce this install (only when it takes remote
        # processing jobs), check in, run remote commands, and tell the
        # camera pollers which cameras this install should poll.
        from video_grouper.task_processors.device_link_processor import (
            DeviceLinkProcessor,
            job_capabilities,
        )

        self.device_link_processor = DeviceLinkProcessor(
            storage_path=self.storage_path,
            config=self.config,
            link=self.integrations.device_link,
            command_executor=CommandExecutor(self),
            error_tracker=self.error_tracker,
            cameras=lambda: [p.camera for p in self.camera_pollers.values()],
            capabilities=(
                job_capabilities(self.config)
                if self.ttt_job_processor is not None
                else None
            ),
            changes=self.remote_changes,
            busy=self._remote_work_in_progress,
            in_game_window=self._in_game_window,
        )

        recordings = self.integrations.recordings
        for poller in self.camera_pollers.values():
            poller.is_camera_enabled = self.device_link_processor.is_camera_enabled
            poller.recordings = recordings
        for dl_proc in self.download_processors.values():
            dl_proc.recordings = recordings
            dl_proc.error_tracker = self.error_tracker
            dl_proc.hold_new_items = self._config_changed
        self.upload_processor.hold_new_items = self._config_changed
        self.video_processor.recordings = recordings
        self.upload_processor.recordings = recordings
        if getattr(self, "reprocess_request_processor", None) is not None:
            self._take_field_answers()

        self.state_auditor = StateAuditor(
            storage_path=self.storage_path,
            config=self.config,
            download_processors=self.download_processors,
            video_processor=self.video_processor,
            poll_interval=self.poll_interval,
            ntfy_processor=self.ntfy_processor,
        )
        schedule_service = getattr(self, "_schedule_service", None)
        if schedule_service is not None:
            from video_grouper.integrations.device_link import SCHEDULE
            from video_grouper.schedule.sources.ttt import TTTScheduleSource

            self.state_auditor.match_info_service.add_source(
                TTTScheduleSource(
                    schedule_service,
                    full_capture=self.ntfy_processor is None,
                    shared_routing=bool(self.config.ttt.shared_team_ids),
                )
            )
            if self.video_processor.match_info_service is None:
                self.video_processor.match_info_service = (
                    self.state_auditor.match_info_service
                )
            for service in {
                self.video_processor.match_info_service,
                self.state_auditor.match_info_service,
            }:
                service.schedule_version = lambda: self.remote_changes.version(SCHEDULE)
            if not self.config.ttt.shared_team_ids:
                # With shared teams a recording is registered only once its game is
                # chosen here, so nobody can confirm its games before that.
                self._follow_confirmed_games()
        # Recovery net for archiving: the upload task pushes finished groups
        # onto the archive queue directly, so this only catches groups that
        # missed that path (a crash between upload and enqueue, or a group
        # completed by a build that predates archiving).
        self.state_auditor.archive_processor = self.archive_processor

        # Auto-upgrade poller. Lives in the service (always running)
        # so headless installs still update. The quiescence callable
        # below joins queue depths + in-flight downloads into one
        # gate; the processor refuses to apply updates while busy.
        # On a successful installer spawn the shutdown_callback fires
        # and the service exits cleanly so NSIS can take over.
        self.update_check_processor = UpdateCheckProcessor(
            storage_path=self.storage_path,
            config=self.config,
            current_version=get_version(),
            quiescence_check=self._update_quiescence_check,
            shutdown_callback=self._shutdown_for_upgrade,
        )

        # Queue processors must start (and load_state) BEFORE StateAuditor
        # runs discover_work(), otherwise duplicate items get queued.
        self.processors = list(self.download_processors.values())
        self.processors.extend(
            [
                self.video_processor,
                self.upload_processor,
                self.archive_processor,
                self.tag_clip_processor,
            ]
        )
        if self.ntfy_processor:
            self.processors.append(self.ntfy_processor)
        # TTT feature processors are normal QueueProcessors — append
        # them like any other so the app lifecycle drives their start/
        # stop. TTTPoller is the single PollingProcessor that polls
        # TTT and add_work's onto each one.
        for proc in (
            self.clip_request_processor,
            self.highlight_reel_processor,
            getattr(self, "reprocess_request_processor", None),
            self.ttt_job_processor,
        ):
            if proc is not None:
                self.processors.append(proc)
        if self.ttt_poller is not None:
            self.processors.append(self.ttt_poller)
        if self.clip_processor:
            self.processors.append(self.clip_processor)
        if self.clip_discovery_processor:
            self.processors.append(self.clip_discovery_processor)
        # Config-driven pipeline (only constructed in __init__ when active).
        if self.pipeline_processor:
            self.processors.append(self.pipeline_processor)
        if self.pipeline_discovery_processor:
            self.processors.append(self.pipeline_discovery_processor)
        if self.upload_recovery_processor:
            self.processors.append(self.upload_recovery_processor)
        # Polling processors last -- StateAuditor discover_work() must see
        # already-loaded queues to avoid duplicate enqueues.
        self.processors.extend(self.camera_pollers.values())
        self.processors.append(self.state_auditor)
        self.processors.append(self.update_check_processor)

        self._shutdown_event = asyncio.Event()

        # Register all task types with the task registry
        register_service_tasks()

        logger.info("SoccerCamApp initialized with task processors")

    def _validate_storage_path(self):
        """Validate that the storage path is usable.

        Creates the directory if needed, checks write permissions, and
        warns about low disk space.  Raises on fatal errors so the app
        fails early with a clear message.
        """
        from video_grouper.utils.disk_space import check_disk_space

        try:
            os.makedirs(self.storage_path, exist_ok=True)
        except OSError as exc:
            raise RuntimeError(
                f"Cannot create storage directory '{self.storage_path}': {exc}"
            ) from exc

        # Quick write test
        test_file = os.path.join(self.storage_path, ".write_test")
        try:
            with open(test_file, "w") as f:
                f.write("ok")
            os.remove(test_file)
        except OSError as exc:
            raise RuntimeError(
                f"Storage directory '{self.storage_path}' is not writable: {exc}"
            ) from exc

        # Disk space warning (non-fatal)
        min_free_gb = self.config.storage.min_free_gb
        has_space, free_gb = check_disk_space(self.storage_path, min_free_gb)
        if not has_space:
            logger.warning(
                f"Low disk space on storage path: {free_gb:.1f} GB free "
                f"(minimum {min_free_gb} GB recommended)"
            )
        else:
            logger.info(f"Storage path OK: {free_gb:.1f} GB free")

    @staticmethod
    def _create_camera(cam_config, storage_path):
        """Create a Camera instance from a CameraConfig.

        Uses the camera registry so that new camera types can be added
        by implementing the Camera ABC and calling ``register_camera()``.
        See docs/ADDING_A_CAMERA.md for details.
        """
        # Ensure built-in camera modules are imported (triggers registration)
        import video_grouper.cameras.dahua  # noqa: F401
        import video_grouper.cameras.reolink  # noqa: F401
        from video_grouper.cameras import create_camera

        logger.info(
            f"Initializing {cam_config.type} camera '{cam_config.name}' "
            f"with IP: {cam_config.device_ip}"
        )
        return create_camera(cam_config, storage_path)

    @property
    def camera(self):
        """Backward compat: return the first camera."""
        if self._first_camera_name:
            return self.cameras[self._first_camera_name]
        return None

    @property
    def download_processor(self):
        """Backward compat: return the first download processor."""
        if self._first_camera_name:
            return self.download_processors[self._first_camera_name]
        return None

    @property
    def camera_poller(self):
        """Backward compat: return the first camera poller."""
        if self._first_camera_name:
            return self.camera_pollers[self._first_camera_name]
        return None

    async def initialize(self):
        """Initialize the application by setting up storage and processors."""
        logger.info("Initializing SoccerCamApp")
        os.makedirs(self.storage_path, exist_ok=True)

        # Initialize all processors
        for processor in self.processors:
            await processor.start()

        # Device link heartbeat (best-effort, never blocks startup)
        await self.device_link_processor.start()

        logger.info("SoccerCamApp initialization complete")

    async def run(self):
        """Run the application, logging any time its event loop is held up."""
        with LoopWatch():
            await self._run()

    async def _run(self):
        logger.info("Running SoccerCamApp")
        await self.initialize()

        # Start NTFY response service when NTFY is enabled
        ntfy_response_service = None
        if self.config.ntfy.enabled:
            try:
                ntfy_response_service = create_ntfy_response_service(self.config.ntfy)
                await ntfy_response_service.start()
                logger.info("NTFY response service started in SoccerCamApp")
            except Exception as e:
                logger.error(f"Failed to start NTFY response service: {e}")
        else:
            logger.info("NTFY response service disabled in configuration")

        # Start periodic status reporting
        status_task = asyncio.create_task(self._periodic_status_report())

        # Start the headless TTT auth web server when enabled
        page_server = None
        if self.config.ttt.auth_server_enabled:
            try:
                from video_grouper.web.auth_server import create_app
                from video_grouper.web.page_server import PageServer, page_host

                def _auth_status_provider() -> dict:
                    # get_queue_sizes() reports -1 for processors that aren't
                    # enabled in this config (ntfy/clip_request/ttt_jobs gates).
                    # Filter those out so the dashboard only shows live ones.
                    queue_sizes = {
                        k: v for k, v in self.get_queue_sizes().items() if v >= 0
                    }
                    return {
                        "queue_sizes": queue_sizes,
                        "cameras": [
                            {
                                "name": n,
                                "ip": getattr(c, "device_ip", "?"),
                                "connected": getattr(c, "is_connected", None),
                                "sound_failed": c.sound_failed,
                            }
                            for n, c in self.cameras.items()
                            if c is not None
                        ],
                    }

                auth_app = create_app(
                    self.config.ttt,
                    self.storage_path,
                    status_provider=_auth_status_provider,
                    config_path=self.config_path,
                    node_role=self.config.node.role,
                    update_processor=self.update_check_processor,
                    resume_recording=self.video_processor._on_combine_complete,
                    cancel_questions=self.ntfy_processor.cancel_questions
                    if self.ntfy_processor
                    else None,
                    on_local_action=self.remote_changes.request_check_in,
                    tag_clips=self.tag_clip_processor,
                    confirmed_games=self.video_processor.confirmed_games,
                )

                page_server = PageServer(
                    auth_app,
                    page_host(self.config.ttt.auth_server_bind),
                    self.config.ttt.auth_server_port,
                )
                await page_server.start()
            except Exception as e:
                logger.error(f"Failed to start headless TTT auth server: {e}")

        # Watch config.ini and trigger a clean restart whenever it
        # changes on disk — wizard /finish, /config save, and direct
        # edits all rewrite the file. Live in-process reload would
        # require threading new values into camera pollers, integrations,
        # and the auth server (each holds a copy of the old config),
        # so we tear down and let SCM bring us back up instead. Recovery
        # is configured in NSIS: 5s after stop, the service auto-starts.
        config_watch_task = None
        protect_task = None
        games_task = None
        if self.config_path is not None:
            config_watch_task = asyncio.create_task(self._watch_config_for_restart())
            protect_task = asyncio.create_task(self._keep_saved_passwords_private())
            games_task = asyncio.create_task(self._let_person_in_to_games())

        # All processors are already running their own loops
        # Just wait for shutdown event
        try:
            await self._shutdown_event.wait()
        finally:
            status_task.cancel()
            if config_watch_task is not None:
                config_watch_task.cancel()
            if protect_task is not None:
                protect_task.cancel()
            if games_task is not None:
                games_task.cancel()

            if page_server is not None:
                try:
                    await page_server.stop()
                except Exception as e:
                    logger.error(f"Error stopping auth server: {e}")

            # Stop NTFY response service if it was started
            if ntfy_response_service:
                try:
                    await ntfy_response_service.stop()
                    logger.info("NTFY response service stopped")
                except Exception as e:
                    logger.error(f"Error stopping NTFY response service: {e}")

            await self.shutdown()

    _PROTECT_INTERVAL = 60  # seconds between looks at the saved passwords

    async def _keep_saved_passwords_private(self) -> None:
        """Limit who can read config.ini and the sign-in files: those left by an
        earlier version, and any copied in by hand later. On Windows this waits
        until it is known who uses Soccer-Cam (utils/private_files.py)."""
        assert self.config_path is not None
        while True:
            try:
                await asyncio.to_thread(
                    protect_saved_files, self.config_path, self.storage_path
                )
            except Exception:
                logger.exception("Could not check who can read the saved passwords")
            await asyncio.sleep(self._PROTECT_INTERVAL)

    async def _let_person_in_to_games(self) -> None:
        """Let the person who installed Soccer-Cam change and delete their games:
        all there are at the start, and each new one (utils/game_files.py)."""
        everything = True
        while True:
            try:
                folders = [Path(os.path.realpath(f)) for f in folders_in(self.config)]
                if await asyncio.to_thread(
                    let_person_in, folders, everything=everything
                ):
                    everything = False
            except Exception:
                logger.exception("Could not give the person their games")
            await asyncio.sleep(self._PROTECT_INTERVAL)

    # Restart safety knobs. Tuned for the wizard-save-then-/config-edit
    # path the user actually walks during onboarding.
    _CONFIG_POLL_INTERVAL = 5  # seconds between mtime checks while idle
    _CONFIG_COALESCE_QUIET = 10  # seconds of mtime stability before restart
    _CONFIG_DEFER_TICK = 30  # seconds between active-download checks
    _CONFIG_DEFER_MAX = 30 * 60  # cap on total deferral while downloading

    def _has_active_download(self) -> bool:
        """True if any DownloadProcessor is currently writing a file.

        Used to defer config-change restarts so we don't trash a
        partial Baichuan stream that can't be range-resumed.
        """
        return any(
            getattr(dp, "_in_progress_item", None) is not None
            for dp in self.download_processors.values()
        )

    def _has_active_transfer(self) -> bool:
        """A download writing a file, or an upload in progress: what a
        config-change restart waits for. A config change can come from the
        service itself (a camera found at a new address), so it must not cut an
        upload off partway either."""
        upload = getattr(self, "upload_processor", None)
        uploading = getattr(upload, "_in_progress_item", None) is not None
        return uploading or self._has_active_download()

    # The config file's mtime when the config watch began; None: not watching.
    _config_mtime: float | None = None

    def _config_changed(self) -> bool:
        """The config file was saved and the restart that applies it is still
        to come. No other download or upload starts until then, so a camera
        turned off stops after the file in progress and new settings do not
        wait for the whole queue."""
        if self.config_path is None or self._config_mtime is None:
            return False
        try:
            return self.config_path.stat().st_mtime > self._config_mtime + 0.5
        except OSError:
            return False

    def _downloaded_bytes(self) -> int:
        """What is on disk of the files being downloaded now, wherever the
        camera class stages them (``<file>.partial`` and the like)."""
        total = 0
        for dl_proc in self.download_processors.values():
            path = getattr(dl_proc._in_progress_item, "file_path", None)
            if path is None:
                continue
            folder, name = os.path.split(path)
            try:
                with os.scandir(folder) as entries:
                    total += sum(
                        e.stat().st_size for e in entries if e.name.startswith(name)
                    )
            except OSError:
                continue
        return total

    def _shutdown_for_upgrade(self) -> None:
        """Called by the update-check processor after a successful
        installer spawn. Signals a clean shutdown so the FastAPI
        loop, processors, and TTT reporter all wind down before NSIS
        SCM-stops us. Same pattern as the config-watch restart at
        ``_schedule_restart`` -- but here SCM will start the new
        version, not the same one."""
        logger.info("Upgrade spawned; shutting down service to hand off to installer.")
        self._shutdown_event.set()

    def _remote_work_in_progress(self) -> bool:
        """Remote work is queued or running here: a clip request, a highlight
        reel, a processing job, a reprocess request, a moment clip. The device
        link checks in every minute while it is."""
        for proc in (
            getattr(self, "clip_request_processor", None),
            getattr(self, "highlight_reel_processor", None),
            getattr(self, "reprocess_request_processor", None),
            getattr(self, "ttt_job_processor", None),
            getattr(self, "clip_processor", None),
        ):
            if proc is None:
                continue
            if proc.get_queue_size() > 0 or proc.get_in_progress_summary():
                return True
        poller = getattr(self, "ttt_poller", None)
        return bool(poller is not None and poller.has_work_in_flight())

    def _follow_confirmed_games(self) -> None:
        from video_grouper.task_processors.services.confirmed_games import (
            ConfirmedGamesService,
        )

        phone, schedule = self.ntfy_processor, self._schedule_service
        self.video_processor.confirmed_games = ConfirmedGamesService(
            Path(self.storage_path),
            self.integrations.recordings,
            self.remote_changes,
            timezone=self.config.app.timezone,
            resume=self.video_processor._on_combine_complete,
            cancel_questions=phone.cancel_questions if phone else None,
            allow_questions=phone.allow_questions if phone else None,
            notify=phone.tell if phone else None,
            cutting=self.video_processor.is_cutting,
            several=schedule.several_games,
        )
        self.state_auditor.confirmed_games = self.video_processor.confirmed_games
        self.device_link_processor.can_split_recordings = True

    def _take_field_answers(self) -> None:
        from video_grouper.pipeline import field_setup

        pipeline = self.config.pipeline
        steps = pipeline.ordered_steps() if pipeline.is_active() else []
        link = self.device_link_processor
        link.can_set_field_size = field_setup.asks(steps)
        link.can_set_field_outline = any(s.type == "field_detect" for s in steps)

    def _in_game_window(self) -> bool:
        """A game on the cached TTT schedule is near or on."""
        schedule = getattr(self, "_schedule_service", None)
        return bool(schedule is not None and schedule.in_game_window())

    async def _update_quiescence_check(self) -> tuple[bool, str | None]:
        """Tell the auto-upgrade poller whether it's safe to apply.

        Returns ``(is_idle, busy_reason)``. Idle means: no processor
        has queued work, none has a task in hand, and no download is
        mid-flight. Busy means: at least one processor would be
        interrupted by a StopService -- name every one of them so the
        dashboard can explain the deferral.

        The same callable the processor uses for its `deferred`
        journal entries -- keep the reason string short and
        log-friendly.
        """
        if self._has_active_download():
            return False, "download in progress"
        # Use the in-progress-aware summary, NOT get_queue_sizes():
        # that one deliberately excludes the task a processor has
        # already dequeued, so a YouTube upload or an AutoCam render
        # mid-flight reported queue=0 and read as "idle". An upgrade
        # then stopped the service on top of the running task -- which
        # is exactly how a 07.06 upload got killed at 2%. A busy
        # processor is busy whether the work is queued or in hand.
        # A processor parked on an external quota is NOT busy: its worker
        # loop is asleep until the quota is re-probed, so nothing is in
        # flight and nothing can start. Counting it as busy deferred the
        # auto-upgrade indefinitely on 2026-08-04 -- and because the update
        # check and StateAuditor's re-queue run on aligned ~60s cadences, the
        # check hit the churn window every time rather than occasionally, so
        # the release that stops the retry storm could not install.
        parked = {
            name
            for name, proc in (
                ("youtube", getattr(self, "upload_processor", None)),
                ("video", getattr(self, "video_processor", None)),
                ("pipeline", getattr(self, "pipeline_processor", None)),
            )
            if proc is not None
            and callable(getattr(proc, "is_quota_blocked", None))
            # `is True`, not truthiness: a MagicMock processor returns a Mock
            # here, which is truthy, and would silently mark every processor
            # parked -- reporting the pipeline idle while real work runs.
            and proc.is_quota_blocked() is True
        }

        busy: list[str] = []
        for name, entry in self.get_queue_status_summary().items():
            if not entry:
                continue
            if name in parked:
                logger.debug(
                    "quiescence: ignoring %s -- parked on quota, not working",
                    name,
                )
                continue
            queued = entry.get("queued") or 0
            in_progress = entry.get("in_progress")
            if queued > 0:
                busy.append(f"{name}={queued}")
            if in_progress:
                busy.append(f"{name} in progress")
        if busy:
            return False, ", ".join(busy)
        return True, None

    async def _watch_config_for_restart(self) -> None:
        """Trigger a clean restart when ``self.config_path`` is rewritten.

        Three-phase loop:

          1. Poll mtime every 5s while waiting for any change.
          2. Once changed, coalesce: wait 10s of stability before
             committing — back-to-back saves (wizard /finish + /config
             tweak) batch into one restart instead of three.
          3. Defer: if a download or upload is mid-flight, wait for it
             to finish before restarting (nothing new is started
             meanwhile, see ``_config_changed``). The Reolink Baichuan
             stream isn't range-resumable, so a mid-download restart
             throws away the bytes already on disk.

        On commit, schedules a detached ``sc start`` so SCM brings us
        back up after our clean shutdown (recovery actions only fire
        on FAILURE, not graceful exit).
        """
        if self.config_path is None:
            return
        try:
            last_seen_mtime = self.config_path.stat().st_mtime
        except OSError as exc:
            logger.warning("config-watch: cannot stat %s: %s", self.config_path, exc)
            return
        self._config_mtime = last_seen_mtime

        while True:
            try:
                await asyncio.sleep(self._CONFIG_POLL_INTERVAL)
            except asyncio.CancelledError:
                return
            try:
                current_mtime = self.config_path.stat().st_mtime
            except OSError:
                continue
            # 0.5s tolerance — some editors bump mtime without
            # actually changing bytes.
            if current_mtime <= last_seen_mtime + 0.5:
                continue

            last_seen_mtime = current_mtime
            logger.info(
                "Config-watch: %s changed; coalescing %ds before restart.",
                self.config_path,
                self._CONFIG_COALESCE_QUIET,
            )

            # Phase 2: wait for the file to be stable.
            settled = await self._wait_for_config_stable(last_seen_mtime)
            if settled is None:
                return  # cancelled
            last_seen_mtime = settled

            # Phase 3: defer while a download is active.
            settled = await self._wait_for_download_idle(last_seen_mtime)
            if settled is None:
                return  # cancelled
            last_seen_mtime = settled

            logger.info(
                "Config-watch: %s settled (mtime %.0f); restarting service.",
                self.config_path,
                last_seen_mtime,
            )
            self._schedule_restart()
            self._shutdown_event.set()
            return

    async def _wait_for_config_stable(self, last_mtime: float) -> float | None:
        """Sleep until the config has been stable for the coalesce window.

        Returns the new last_mtime, or None if cancelled. If more
        edits keep arriving the wait restarts — handy when the
        wizard's /finish and a /config tweak happen back-to-back.
        """
        while True:
            try:
                await asyncio.sleep(self._CONFIG_COALESCE_QUIET)
            except asyncio.CancelledError:
                return None
            try:
                current = self.config_path.stat().st_mtime
            except OSError:
                continue
            if current > last_mtime + 0.5:
                last_mtime = current
                logger.info(
                    "Config-watch: still changing (mtime now %.0f); coalescing.",
                    current,
                )
                continue
            return last_mtime

    async def _wait_for_download_idle(self, last_mtime: float) -> float | None:
        """Defer restart while any download is in-flight.

        Returns the (possibly updated) last_mtime, or None if
        cancelled. Bails out after ``_CONFIG_DEFER_MAX`` in which no
        download received anything (or an upload was still running) —
        the user's config change has to land eventually. New mtime bumps during the defer reset the
        coalesce window so we don't restart with a half-written file.
        """
        deferred = 0
        downloaded = self._downloaded_bytes()
        while self._has_active_transfer() and deferred < self._CONFIG_DEFER_MAX:
            logger.info(
                "Config-watch: deferring restart — download or upload in progress (%ds elapsed of %ds max).",
                deferred,
                self._CONFIG_DEFER_MAX,
            )
            try:
                await asyncio.sleep(self._CONFIG_DEFER_TICK)
            except asyncio.CancelledError:
                return None
            deferred += self._CONFIG_DEFER_TICK
            before, downloaded = downloaded, self._downloaded_bytes()
            if downloaded > before:
                deferred = 0  # still coming in: let the file finish
            # Catch a fresh edit during the defer so we don't fire
            # a restart with a still-mutating config file.
            try:
                current = self.config_path.stat().st_mtime
            except OSError:
                continue
            if current > last_mtime + 0.5:
                logger.info("Config-watch: edited during defer; re-coalescing.")
                last_mtime = current
                settled = await self._wait_for_config_stable(last_mtime)
                if settled is None:
                    return None
                last_mtime = settled
        if self._has_active_download():
            logger.warning(
                "Config-watch: deferral cap reached (%ds); restarting despite "
                "a stalled download — partial bytes will be re-fetched.",
                self._CONFIG_DEFER_MAX,
            )
        return last_mtime

    def _schedule_restart(self) -> None:
        """Spawn a detached ``sc start`` so SCM brings us back up.

        Without this, a clean exit leaves the service Stopped —
        recovery actions only fire on FAILURE. The 5s timeout gives
        our shutdown room to complete before the start fires.
        """
        if os.name != "nt":
            return
        try:
            import subprocess

            subprocess.Popen(
                'cmd.exe /c "timeout /t 5 /nobreak > nul & sc start SoccerCamService"',
                shell=True,
                creationflags=(
                    subprocess.DETACHED_PROCESS
                    | subprocess.CREATE_NEW_PROCESS_GROUP
                    | 0x08000000  # CREATE_NO_WINDOW
                ),
            )
        except Exception as exc:
            logger.error("config-watch: could not schedule restart: %s", exc)

    async def _periodic_status_report(self):
        """Report queue status every 5 minutes."""
        while not self._shutdown_event.is_set():
            try:
                await asyncio.sleep(300)  # 5 minutes
                if not self._shutdown_event.is_set():
                    self._log_queue_status()
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Error in status report: {e}")

    def _log_queue_status(self):
        """Log current queue status for all processors.

        Uses the richer summary (queued + in_progress task identity) so
        that an empty pending queue + an in-progress task is no longer
        indistinguishable from a truly idle processor. Without the
        in-progress field, ``video=0`` in the log line on 2026-06-01
        looked like a silent kill while the trim was actually still
        running through a 14 GB stream copy.
        """
        summary = self.get_queue_status_summary()
        logger.info(f"QUEUE_STATUS: {summary}")

    async def shutdown(self):
        """Shut down the application."""
        logger.info("Shutting down SoccerCamApp")

        # Signal shutdown to wake up the run() method if it's waiting
        self._shutdown_event.set()

        # Stop the device link heartbeat
        await self.device_link_processor.stop()

        # Stop all processors
        for processor in self.processors:
            await processor.stop()

        # Close all camera connections
        for cam in self.cameras.values():
            if cam:
                await cam.close()

        # Close moment API client if open
        if self._moment_api_client:
            await self._moment_api_client.close()

        # Close all loggers to release file handles
        from video_grouper.utils.logger import close_loggers

        close_loggers()

        logger.info("SoccerCamApp shutdown complete")

    # Convenience methods for external access to processors

    async def add_download_task(self, recording_file):
        """Add a task to the download queue."""
        await self.download_processor.add_work(recording_file)

    async def add_video_task(self, ffmpeg_task):
        """Add a task to the video processing queue."""
        await self.video_processor.add_work(ffmpeg_task)

    async def add_youtube_task(self, youtube_task):
        """Add a task to the YouTube upload queue."""
        await self.upload_processor.add_work(youtube_task)

    def get_queue_sizes(self):
        """Get the current pending queue sizes for monitoring.

        Returns ints (count of queued items, -1 for disabled processors).
        Callers that filter on `v >= 0` / `v > 0` rely on this shape.
        Does NOT include the in-progress item; use
        :meth:`get_queue_status_summary` for the full per-processor
        ``{queued, in_progress}`` view.
        """
        sizes = {
            "download": sum(
                dl.get_queue_size() for dl in self.download_processors.values()
            ),
            "video": self.video_processor.get_queue_size(),
            "youtube": self.upload_processor.get_queue_size(),
            "ntfy": self.ntfy_processor.get_queue_size() if self.ntfy_processor else -1,
            "clip_request": self.clip_request_processor.get_queue_size()
            if self.clip_request_processor
            else -1,
            "ttt_jobs": self.ttt_job_processor.get_queue_size()
            if self.ttt_job_processor
            else -1,
        }
        if self.clip_processor:
            sizes["clips"] = self.clip_processor.get_queue_size()
        tag_clips = getattr(self, "tag_clip_processor", None)
        if tag_clips is not None:
            sizes["tag_clips"] = tag_clips.get_queue_size()
        return sizes

    def get_queue_status_summary(self):
        """Per-processor ``{queued: int, in_progress: str | None}``.

        Strictly richer than :meth:`get_queue_sizes` -- adds the identity
        of the in-flight task (or ``None`` when idle) so the periodic
        QUEUE_STATUS log line can distinguish ``queue=0 + busy`` from
        ``truly idle``. Disabled processors are omitted from the dict.

        Every TTT-cloud processor (clip_request, highlight_reel, ttt_jobs,
        reprocess_request) now inherits ``QueueProcessor`` and exposes the
        same ``get_queue_size`` / ``get_in_progress_summary`` API as the
        rest, so the per-processor summary is uniform.
        """

        def _summary(proc):
            if proc is None:
                return None
            return {
                "queued": proc.get_queue_size(),
                "in_progress": proc.get_in_progress_summary(),
            }

        # Download is per-camera aggregate; collect in-progress strings
        # from every download processor with active work.
        download_queued = sum(
            dl.get_queue_size() for dl in self.download_processors.values()
        )
        download_in_progress = [
            s
            for dl in self.download_processors.values()
            if (s := dl.get_in_progress_summary())
        ] or None
        summary: dict[str, dict] = {
            "download": {
                "queued": download_queued,
                "in_progress": download_in_progress,
            },
        }
        for key, proc in (
            ("video", self.video_processor),
            ("youtube", self.upload_processor),
            ("ntfy", self.ntfy_processor),
            ("clip_request", self.clip_request_processor),
            ("highlight_reel", self.highlight_reel_processor),
            ("ttt_jobs", self.ttt_job_processor),
            (
                "reprocess_request",
                getattr(self, "reprocess_request_processor", None),
            ),
            ("clips", self.clip_processor),
            ("tag_clips", getattr(self, "tag_clip_processor", None)),
            # The config-driven pipeline (AutoCam render) runs the
            # longest task in the whole app -- tens of minutes per
            # game. It was missing here, so the upgrade quiescence
            # gate could not see a render in flight and would happily
            # stop the service on top of one.
            ("pipeline", self.pipeline_processor),
        ):
            entry = _summary(proc)
            if entry is not None:
                summary[key] = entry
        return summary

    @staticmethod
    def _processor_status(processor) -> str:
        """Return 'running', 'stopped', or 'disabled' for a processor.

        Every PollingProcessor / QueueProcessor exposes ``_processor_task``
        after the TTT handler unification, so the lookup is uniform.
        """
        if processor is None:
            return "disabled"
        task = getattr(processor, "_processor_task", None)
        if task is not None and not task.done():
            return "running"
        return "stopped"

    def get_processor_status(self):
        """Get status of all processors."""
        status = {
            "state_auditor": "startup_only",
            "camera_poller": self._processor_status(self.camera_poller),
            "download_processor": self._processor_status(self.download_processor),
            "video_processor": self._processor_status(self.video_processor),
            "upload_processor": self._processor_status(self.upload_processor),
            "ntfy_processor": self._processor_status(self.ntfy_processor),
            "clip_request_processor": self._processor_status(
                self.clip_request_processor
            ),
            "ttt_job_processor": self._processor_status(self.ttt_job_processor),
        }
        # Add per-camera statuses if multiple cameras
        if len(self.cameras) > 1:
            for name, poller in self.camera_pollers.items():
                status[f"camera_poller.{name}"] = self._processor_status(poller)
            for name, dl in self.download_processors.items():
                status[f"download_processor.{name}"] = self._processor_status(dl)
        if self.clip_processor is not None:
            status["clip_processor"] = self._processor_status(self.clip_processor)
            status["clip_discovery"] = self._processor_status(
                self.clip_discovery_processor
            )
        return status
