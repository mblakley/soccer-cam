"""Base class for queue processors that process work items."""

import asyncio
import json
import logging
import os
import time
from abc import ABC, abstractmethod
from collections.abc import Callable

from video_grouper.task_processors.tasks.base_task import BaseTask
from video_grouper.utils.config import Config

from .queue_type import QueueType
from .task_registry import task_registry

logger = logging.getLogger(__name__)


class QueueProcessor(ABC):
    """
    Base class for processors that handle work queues.
    Provides common functionality for queue management and state persistence.
    """

    def __init__(self, storage_path: str, config: Config):
        """
        Initialize the queue processor.

        Args:
            storage_path: Path to the storage directory
            config: Configuration object
        """
        self.storage_path = storage_path
        self.config = config

        # How long to hold an upload after the API reports the daily quota
        # is exhausted, before probing again. We can't predict the reset
        # (see the YouTubeQuotaError branch in _run), so we poll for it.
        # Read defensively: tests (and some call sites) pass a MagicMock
        # config, where attribute access yields a Mock that int() rejects.
        minutes = 30
        raw = getattr(getattr(config, "youtube", None), "quota_retry_minutes", None)
        try:
            if raw is not None:
                minutes = int(raw)
        except (TypeError, ValueError):
            minutes = 30
        self._quota_retry_seconds = max(60, minutes * 60)
        # Epoch seconds until which this processor is parked on an external
        # quota. While parked it is NOT doing work and cannot start any, so
        # the upgrade quiescence gate must not read it as busy -- see
        # is_quota_blocked().
        self._quota_blocked_until = 0.0

        self._queue = None  # Defer creation until start()
        self._queued_items = set()
        self._processor_task = None
        self._shutdown_event = asyncio.Event()
        self._max_retries = 3  # Maximum number of retry attempts
        # How long _run waits on an empty queue before re-checking shutdown.
        # An attribute (not a literal) so tests can shorten it.
        self._queue_poll_timeout = 5.0
        self._retry_counts = {}  # Track retry counts for each item
        self._in_progress_item: BaseTask | None = None  # Currently processing item
        self._sequence = 0
        self._items_by_key: dict[str, tuple[int, int, BaseTask]] = {}
        # While True, the item in progress finishes but no other is started;
        # everything queued stays queued. The app sets it.
        self.hold_new_items: Callable[[], bool] = lambda: False

        logger.info(f"Initialized {self.__class__.__name__}")

    @property
    @abstractmethod
    def queue_type(self) -> QueueType:
        """Return the queue type for this processor."""
        pass

    def get_state_file_name(self) -> str:
        """Get the name of the state file for this processor."""
        return f"{self.queue_type.value}_queue_state.json"

    @abstractmethod
    async def process_item(self, item: BaseTask) -> None:
        """Process a single work item."""
        pass

    def get_item_key(self, item: BaseTask) -> str:
        """Get a unique key for an item to prevent duplicates."""
        return str(item)

    def _inject_storage_path(self, item: BaseTask) -> None:
        """Ensure the task knows the storage path and config for later execution."""
        if not hasattr(item, "storage_path"):
            item.storage_path = self.storage_path
        if not hasattr(item, "config"):
            item.config = self.config

    def _get_priority(self, item: BaseTask) -> int:
        """Return priority for this item. Lower = higher priority. Default: 2 (normal)."""
        return 2

    async def add_work(
        self,
        item: BaseTask,
        priority: int | None = None,
        *,
        confirm_saved: bool = False,
    ) -> bool:
        """Add work, unless it is waiting or being processed already, and report
        whether the queue state was saved.

        Only this logs that work was added. Callers run on a timer for work that
        can stay queued for hours, so a message of their own would say it each time.
        """
        # Create queue if it doesn't exist
        if self._queue is None:
            self._queue = asyncio.PriorityQueue()

        item_key = self.get_item_key(item)

        if item_key not in self._queued_items:
            self._inject_storage_path(item)

            if priority is None:
                priority = self._get_priority(item)
            seq = self._sequence
            self._sequence += 1
            await self._queue.put((priority, seq, item))
            self._items_by_key[item_key] = (priority, seq, item)
            self._queued_items.add(item_key)
            queue_size = self._queue.qsize()
            logger.info(
                f"{self.__class__.__name__}: Added item to queue: {item} (queue size: {queue_size})"
            )

            # Always persist state immediately
            return await self.save_state()

        else:
            logger.debug(f"{self.__class__.__name__}: Item already queued: {item}")
            # A prior enqueue could have reached memory before storage failed.
            return await self.save_state() if confirm_saved else True

    async def start(self) -> None:
        """Start the queue processor."""
        logger.info(f"Starting {self.__class__.__name__}")

        # Create queue if it doesn't exist
        if self._queue is None:
            self._queue = asyncio.PriorityQueue()

        # Load state first
        await self.load_state()

        # Start the processor task
        self._processor_task = asyncio.create_task(self._run())

    async def stop(self) -> None:
        """Stop the queue processor."""
        logger.info(f"Stopping {self.__class__.__name__}")
        self._shutdown_event.set()

        if self._processor_task:
            # Cancel the processor task
            self._processor_task.cancel()
            try:
                await self._processor_task
            except asyncio.CancelledError:
                pass

        # Clear any remaining items from the queue to prevent hanging tasks
        if self._queue is not None:
            try:
                while not self._queue.empty():
                    try:
                        self._queue.get_nowait()
                        self._queue.task_done()
                    except asyncio.QueueEmpty:
                        break
            except Exception:
                pass  # Ignore errors during cleanup

        # Clear the queued items set and items_by_key
        self._queued_items.clear()
        self._items_by_key.clear()

        # Set queue to None to ensure clean state
        self._queue = None

    async def _run(self) -> None:
        """Main processing loop."""
        logger.info(f"{self.__class__.__name__}: Starting processing loop")

        while not self._shutdown_event.is_set():
            try:
                # Get the next item from the queue
                try:
                    priority, seq, item = await asyncio.wait_for(
                        self._queue.get(), timeout=self._queue_poll_timeout
                    )
                except TimeoutError:
                    # Timeout - check if we should continue or exit
                    if self._shutdown_event.is_set():
                        logger.info(
                            f"{self.__class__.__name__}: Shutdown signaled, exiting processing loop"
                        )
                        break
                    continue

                if self.hold_new_items():
                    self._queue.put_nowait((priority, seq, item))
                    self._queue.task_done()
                    await asyncio.sleep(self._queue_poll_timeout)
                    continue

                # Generate a unique trace ID for this processing attempt
                import uuid

                trace_id = str(uuid.uuid4())[:8]
                logger.info(
                    f"{self.__class__.__name__}: Processing item: {item} [trace_id: {trace_id}]"
                )

                # Track in-progress item so it's persisted if we crash.
                # Remove from _items_by_key since it's no longer "queued".
                item_key = self.get_item_key(item)
                self._items_by_key.pop(item_key, None)
                self._in_progress_item = item
                await self.save_state()

                try:
                    # Process the item
                    await self.process_item(item)
                    logger.info(
                        f"{self.__class__.__name__}: Successfully completed processing item: {item} [trace_id: {trace_id}]"
                    )
                    # Task succeeded - remove from queue
                    self._queue.task_done()
                    self._queued_items.discard(item_key)
                    self._items_by_key.pop(item_key, None)
                    self._retry_counts.pop(
                        item_key, None
                    )  # Clear retry count on success
                    self._quota_blocked_until = 0.0
                    self._in_progress_item = None
                    queue_size = self._queue.qsize()
                    await self.save_state()
                    logger.info(
                        f"{self.__class__.__name__}: Removed completed item from queue: {item} (queue size: {queue_size})"
                    )
                except Exception as e:
                    from video_grouper.cameras.base import CameraUnreachableError
                    from video_grouper.utils.youtube_upload import YouTubeQuotaError

                    if isinstance(e, CameraUnreachableError):
                        # Camera-offline failures aren't the file's fault —
                        # stall the queue with a fixed sleep, requeue at
                        # original priority, and DON'T increment the retry
                        # counter. Without this, a single 30-min camera
                        # unplug burns 3 strikes on every queued file in
                        # rapid succession and marks them all terminally
                        # failed; CameraPoller's high-water mark then
                        # advances past those timestamps and they're never
                        # rediscovered. See CameraUnreachableError doc.
                        logger.warning(
                            f"{self.__class__.__name__}: camera unreachable "
                            f"while processing {item}: {e}. Pausing the "
                            f"queue for 60s, then requeuing without a "
                            f"retry-strike. [trace_id: {trace_id}]"
                        )
                        self._queue.task_done()
                        self._in_progress_item = None
                        await asyncio.sleep(60)
                        new_seq = self._sequence
                        self._sequence += 1
                        await self._queue.put((priority, new_seq, item))
                        self._items_by_key[item_key] = (priority, new_seq, item)
                        # Deliberately do NOT touch self._retry_counts
                        await self.save_state()
                        continue

                    if isinstance(e, YouTubeQuotaError):
                        # Quota errors must not be retried immediately, but we
                        # deliberately do NOT try to predict when the quota
                        # frees. This used to sleep until "next midnight PT",
                        # which is wrong for the limit that actually bites:
                        # the project's "Video Uploads per day" metric. On
                        # 2026-08-04 uploads were still rejected 3h39m AFTER
                        # midnight PT, so that model would have woken up,
                        # failed, and then slept until the FOLLOWING midnight
                        # -- turning a few-hour wait into a day-plus.
                        #
                        # Poll on a bounded interval instead and let the API
                        # tell us when it has reset. Costs one probe per
                        # interval (~48/day at the default) versus the 1,440
                        # of a 60s retry, and recovers within one interval of
                        # the real reset whenever that happens to be.
                        self._queue.task_done()
                        self._in_progress_item = None

                        from datetime import datetime, timedelta

                        wait_seconds = self._quota_retry_seconds
                        next_try = datetime.now() + timedelta(seconds=wait_seconds)
                        self._quota_blocked_until = time.time() + wait_seconds

                        from video_grouper.utils.youtube_upload import (
                            YouTubeChannelNotVerifiedError,
                        )

                        # Same hold mechanism, different cause: say which, so
                        # nobody waits for a quota reset that will never help.
                        reason = (
                            "the YouTube channel is not verified (verify it at "
                            "https://www.youtube.com/verify)"
                            if isinstance(e, YouTubeChannelNotVerifiedError)
                            else "YouTube upload quota exhausted"
                        )
                        logger.warning(
                            f"{self.__class__.__name__}: {reason} for {item}. "
                            f"Holding this upload and re-probing at "
                            f"{next_try.strftime('%H:%M:%S')} (every "
                            f"{wait_seconds / 60:.0f} min). [trace_id: {trace_id}]"
                        )

                        # Sleep until quota resets, then requeue
                        await asyncio.sleep(wait_seconds)
                        new_seq = self._sequence
                        self._sequence += 1
                        await self._queue.put((priority, new_seq, item))
                        self._items_by_key[item_key] = (priority, new_seq, item)
                        self._retry_counts.pop(item_key, None)
                        await self.save_state()
                        logger.info(
                            f"{self.__class__.__name__}: Quota reset, requeued {item} for upload."
                        )
                        continue

                    from video_grouper.utils.youtube_upload import (
                        YouTubeUploadRejectedError,
                    )

                    if isinstance(e, YouTubeUploadRejectedError):
                        # Permanent: retrying re-sends the whole file for the
                        # same rejection. Fail it now, loudly.
                        logger.error(
                            f"{self.__class__.__name__}: {e} Removing {item} "
                            f"from the queue. [trace_id: {trace_id}]"
                        )
                        self._queue.task_done()
                        self._in_progress_item = None
                        self._queued_items.discard(item_key)
                        self._items_by_key.pop(item_key, None)
                        self._retry_counts.pop(item_key, None)
                        await self.save_state()
                        continue

                    logger.error(
                        f"{self.__class__.__name__}: Failed to process item {item}: {e} [trace_id: {trace_id}]"
                    )

                    # Check retry count
                    retry_count = self._retry_counts.get(item_key, 0)

                    if retry_count < self._max_retries:
                        # Task failed but can be retried - requeue with low priority
                        self._queue.task_done()
                        self._in_progress_item = None
                        new_seq = self._sequence
                        self._sequence += 1
                        await self._queue.put((3, new_seq, item))
                        self._items_by_key[item_key] = (3, new_seq, item)
                        self._retry_counts[item_key] = retry_count + 1
                        queue_size = self._queue.qsize()
                        logger.info(
                            f"{self.__class__.__name__}: Requeued failed item at end of queue (attempt {retry_count + 1}/{self._max_retries}): {item} (queue size: {queue_size})"
                        )
                        await self.save_state()
                    else:
                        # Task failed and exceeded max retries - remove from queue
                        self._queue.task_done()
                        self._in_progress_item = None
                        self._queued_items.discard(item_key)
                        self._items_by_key.pop(item_key, None)
                        self._retry_counts.pop(item_key, None)
                        queue_size = self._queue.qsize()
                        logger.error(
                            f"{self.__class__.__name__}: Item exceeded max retries ({self._max_retries}), removing from queue: {item} (queue size: {queue_size})"
                        )
                        try:
                            await self.on_item_permanently_failed(item)
                        except Exception as hook_exc:  # noqa: BLE001
                            logger.error(
                                f"{self.__class__.__name__}: on_item_permanently_failed "
                                f"hook failed for {item}: {hook_exc}"
                            )
                        await self.save_state()

            except Exception as e:
                logger.error(
                    f"{self.__class__.__name__}: Error in processing loop: {e}"
                )
                await asyncio.sleep(5)

        logger.info(f"{self.__class__.__name__}: Processing loop ended")

    async def on_item_permanently_failed(self, item: BaseTask) -> None:
        """Hook: the item exhausted its retries and is being abandoned.

        Default no-op. Override to record the terminal outcome somewhere
        durable. Dropping an item from the queue is not itself a record —
        whatever persisted state the item represents still reads as
        "unfinished" to everything else, forever.
        """
        return None

    def _serialize_item(self, item: BaseTask) -> dict:
        """Serialize a single task item to a dictionary."""
        if hasattr(item, "serialize"):
            return item.serialize()
        elif hasattr(item, "to_dict"):
            return item.to_dict()
        else:
            return {"item": str(item)}

    async def save_state(self) -> bool:
        """Save the current queue state to disk, including any in-progress item."""
        state_file = os.path.join(self.storage_path, self.get_state_file_name())

        try:
            # Build sorted snapshot from _items_by_key (the canonical state).
            items = sorted(self._items_by_key.values(), key=lambda x: (x[0], x[1]))

            # Serialize items with priority metadata
            serialized_items = [
                {"priority": pri, "seq": seq, **self._serialize_item(task)}
                for pri, seq, task in items
            ]

            # Build state with in-progress item tracking
            state = {
                "queue": serialized_items,
            }
            if self._in_progress_item is not None:
                state["in_progress"] = self._serialize_item(self._in_progress_item)

            # Atomic write: write to temp file then rename
            temp_file = state_file + ".tmp"
            with open(temp_file, "w") as f:
                json.dump(state, f, indent=2)
            os.replace(temp_file, state_file)

            total_items = len(serialized_items) + (1 if self._in_progress_item else 0)
            logger.info(
                f"{self.__class__.__name__}: Saved state with {total_items} items ({len(serialized_items)} queued, {'1 in-progress' if self._in_progress_item else '0 in-progress'}) to {state_file}"
            )
            return True

        except Exception as e:
            logger.error(f"{self.__class__.__name__}: Error saving state: {e}")
            return False

    async def load_state(self) -> None:
        """Load queue state from disk, including any in-progress item."""
        state_file = os.path.join(self.storage_path, self.get_state_file_name())

        if not os.path.exists(state_file):
            logger.debug(
                f"{self.__class__.__name__}: No state file found, starting with empty queue"
            )
            return

        try:
            with open(state_file) as f:
                raw_state = json.load(f)

            # Support both new format (dict with "queue" key) and legacy format (plain list)
            if isinstance(raw_state, dict):
                serialized_items = raw_state.get("queue", [])
                in_progress_data = raw_state.get("in_progress")
            else:
                serialized_items = raw_state
                in_progress_data = None

            logger.info(
                f"{self.__class__.__name__}: Loading {len(serialized_items)} queued items from state"
                + (", plus 1 in-progress item" if in_progress_data else "")
            )

            # Restore in-progress item first (at front of queue for re-processing)
            restored_count = 0
            skipped_count = 0
            if in_progress_data:
                try:
                    task = self._deserialize_task(in_progress_data)
                    if task:
                        self._inject_storage_path(task)
                        seq = self._sequence
                        self._sequence += 1
                        await self._queue.put((0, seq, task))
                        item_key = self.get_item_key(task)
                        self._items_by_key[item_key] = (0, seq, task)
                        self._queued_items.add(item_key)
                        restored_count += 1
                        logger.info(
                            f"{self.__class__.__name__}: Restored in-progress task to front of queue (priority 0): {task}"
                        )
                except Exception as e:
                    logger.error(
                        f"{self.__class__.__name__}: Failed to restore in-progress task: {e}"
                    )

            # Restore queued items
            for item_data in serialized_items:
                try:
                    # Skip legacy format items
                    if "item" in item_data and item_data["item"] == "None":
                        skipped_count += 1
                        continue

                    # Extract priority and seq before deserializing
                    priority = item_data.pop("priority", 2)
                    seq = item_data.pop("seq", self._sequence)
                    self._sequence = max(self._sequence, seq + 1)

                    # Deserialize the task
                    task = self._deserialize_task(item_data)
                    if task:
                        self._inject_storage_path(task)
                        # Add to queue and track
                        await self._queue.put((priority, seq, task))
                        item_key = self.get_item_key(task)
                        self._items_by_key[item_key] = (priority, seq, task)
                        self._queued_items.add(item_key)
                        restored_count += 1
                        logger.debug(
                            f"{self.__class__.__name__}: Restored task to queue: {task}"
                        )
                    else:
                        skipped_count += 1
                        logger.debug(
                            f"{self.__class__.__name__}: Skipped invalid task data: {item_data}"
                        )
                except Exception as e:
                    logger.error(
                        f"{self.__class__.__name__}: Failed to deserialize task {item_data}: {e}"
                    )
                    skipped_count += 1

            logger.info(
                f"{self.__class__.__name__}: Successfully restored {restored_count} items to queue, skipped {skipped_count} invalid items"
            )

        except Exception as e:
            logger.error(f"{self.__class__.__name__}: Error loading state: {e}")

    def is_quota_blocked(self) -> bool:
        """True while this processor is parked waiting on an external quota.

        A parked processor holds items it *cannot* act on: the worker loop is
        sleeping until the quota is probed again, so nothing is in flight and
        nothing can start. Reporting it as busy blocks the auto-upgrade for as
        long as the external limit lasts -- and because the update check and
        the StateAuditor re-queue run on aligned ~60s cadences, the check
        landed inside the churn window on EVERY attempt rather than
        occasionally. Observed 2026-08-04: two consecutive hourly checks both
        deferred with "youtube=2, youtube in progress" while the queue read
        idle at every 5-minute sample, leaving the very release that stops the
        retry storm unable to install because of the storm.
        """
        return time.time() < self._quota_blocked_until

    def get_queue_size(self) -> int:
        """Get the current pending queue size.

        Does NOT include the currently-processing item (tracked separately
        via ``_in_progress_item`` and surfaced through
        :meth:`get_in_progress_summary`). Together they describe what the
        processor is actually doing -- ``queue=0`` alone is ambiguous
        between "idle" and "mid-flight on a 15-min task".
        """
        if self._queue is None:
            return 0
        return self._queue.qsize()

    def get_in_progress_summary(self) -> str | None:
        """Return a short identifier of the item currently being processed.

        Format: ``<TaskClassName>(<get_item_path>)``, e.g.
        ``TrimTask(2026.06.01-18.25.38)``. Returns ``None`` when the
        processor is idle.

        Surfaces the in-progress task to the periodic ``QUEUE_STATUS``
        log line so a long silent stream copy (PyAV combine/trim, 15-min
        wall time, no progress output) is distinguishable from a wedged
        worker. Without this, ``video=0`` in the log was ambiguous on
        2026-06-01 -- looked idle, was actually trimming.
        """
        item = self._in_progress_item
        if item is None:
            return None
        cls = type(item).__name__
        try:
            path = item.get_item_path()
        except Exception:
            path = repr(item)
        return f"{cls}({path})"

    def get_status(self) -> dict[str, object]:
        """Get processor status information."""
        return {
            "queue_size": self.get_queue_size(),
            "queued_items_count": len(self._queued_items),
            "in_progress": self.get_in_progress_summary(),
            "running": self._processor_task is not None
            and not self._processor_task.done(),
        }

    def update_in_place(self, item_key: str, new_task: BaseTask) -> None:
        """Update a queued item in place, preserving its priority and sequence.

        Replaces the task in _items_by_key and rebuilds the PriorityQueue.
        This is safe because asyncio is single-threaded and this method is
        only called from coroutines that are not currently yielded inside
        Queue.get/put.
        """
        if item_key not in self._items_by_key:
            return
        pri, seq, _old_task = self._items_by_key[item_key]
        self._items_by_key[item_key] = (pri, seq, new_task)
        self._rebuild_queue()

    def _rebuild_queue(self):
        """Reconstruct the PriorityQueue from _items_by_key."""
        self._queue = asyncio.PriorityQueue()
        for pri, seq, task in sorted(self._items_by_key.values()):
            self._queue.put_nowait((pri, seq, task))

    def get_queued_items(self) -> list[BaseTask]:
        """Return a snapshot of all queued items (for inspection, not modification)."""
        return [task for _, _, task in sorted(self._items_by_key.values())]

    def _deserialize_task(self, item_data: dict[str, object]) -> BaseTask:
        """
        Deserialize a task from its serialized data.

        Args:
            item_data: Dictionary containing serialized task data

        Returns:
            Deserialized task instance, or None if deserialization failed
        """
        # Use the task registry to deserialize the task
        return task_registry.deserialize_task(item_data, self.queue_type)
