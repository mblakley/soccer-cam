"""Register task types with the task registry.

All task types are import-light enough for both the service and the tray
bundle: the config-driven pipeline's work item (:class:`PipelineTask`) carries
only data (the per-group manifest owns step state, and the
:class:`~video_grouper.pipeline.runner.PipelineRunner` constructs steps lazily),
so no heavy ML dependency (``av`` / ``onnxruntime`` / ``cv2``) is imported at
registration time.

Entry points pick the right registration:

* Service / shared dashboard process -> :func:`register_service_tasks`
* Tray (Windows desktop session)     -> :func:`register_tray_tasks`
"""

from video_grouper.task_processors.task_registry import task_registry

from .tasks.archive import ArchiveTask
from .tasks.clip.clip_request_task import ClipRequestTask
from .tasks.clips.clip_extraction_task import ClipExtractionTask
from .tasks.clips.highlight_compilation_task import HighlightCompilationTask
from .tasks.clips.tag_clip_task import TagClipTask
from .tasks.ntfy.game_end_task import GameEndTask
from .tasks.ntfy.game_start_task import GameStartTask
from .tasks.ntfy.team_info_task import TeamInfoTask
from .tasks.pipeline.pipeline_task import PipelineTask
from .tasks.ttt.highlight_reel_task import HighlightReelTask
from .tasks.ttt.reprocess_request_task import ReprocessRequestTask
from .tasks.ttt.ttt_job_task import TTTJobTask
from .tasks.upload.youtube_upload_task import YoutubeUploadTask
from .tasks.video.combine_task import CombineTask
from .tasks.video.trim_task import TrimTask


def _register_common_tasks() -> None:
    """Register every task type. None pull heavy ML deps at import time."""
    task_registry.register_task(CombineTask)
    task_registry.register_task(ArchiveTask)
    task_registry.register_task(TrimTask)
    task_registry.register_task(GameStartTask)
    task_registry.register_task(GameEndTask)
    task_registry.register_task(TeamInfoTask)
    task_registry.register_task(YoutubeUploadTask)
    task_registry.register_task(ClipRequestTask)
    task_registry.register_task(ClipExtractionTask)
    task_registry.register_task(HighlightCompilationTask)
    task_registry.register_task(TagClipTask)
    # PipelineTask is import-light (the manifest carries step state and the
    # runner constructs steps lazily), so both the service and tray bundles
    # register it — the tray runs tray-runtime steps (e.g. autocam) from it.
    task_registry.register_task(PipelineTask)
    # TTT-cloud feature tasks. All are just dict payloads + an id; the
    # heavy work lives in the matching QueueProcessor.process_item.
    task_registry.register_task(HighlightReelTask)
    task_registry.register_task(TTTJobTask)
    task_registry.register_task(ReprocessRequestTask)


def register_service_tasks() -> None:
    """Service-side registration."""
    _register_common_tasks()


def register_tray_tasks() -> None:
    """Tray-side registration.

    The tray bundle excludes onnxruntime / cv2 / av / googleapiclient
    (see SoccerCam.spec ``TRAY_EXCLUDES``); every registered task here is
    import-light, and the pipeline runner only constructs the heavy steps
    lazily on the service side.
    """
    _register_common_tasks()


# Back-compat alias. Older call sites assume one global registration that
# covers everything; preserve that behaviour by routing to the service set,
# which is the broadest. New entry points should pick the explicit form.
def register_all_tasks() -> None:
    register_service_tasks()
