"""Optional CPU overlap for a single Hare replay. Treat decoded images as read-only."""

from collections import deque
from collections.abc import Iterable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from time import perf_counter


@contextmanager
def prefetch_frames[T](
    frames: Iterable[tuple[int, T]], max_lead: int = 2
) -> Iterator[Iterator[tuple[int, T]]]:
    """Decode on one thread, including opening and closing the source iterator.

    Keep at most max_lead outstanding reads, including a read in progress. A
    native 8K BGR image costs about 50 MB. Never reuse an image buffer here.
    """
    if max_lead not in (1, 2, 3):
        raise ValueError("max_lead must be 1, 2 or 3")

    def produce():
        # A failed generator stays exhausted, even if a read is already queued.
        source = iter(frames)
        try:
            # Forwarding close via "yield from" would also close the source
            # a second time in the finally block on early exit.
            for frame in source:  # noqa: UP028
                yield frame
        finally:
            close = getattr(source, "close", None)
            if close is not None:
                close()

    with ThreadPoolExecutor(1, thread_name_prefix="hare-decode") as pool:
        producer = produce()
        pending = deque(pool.submit(next, producer, None) for _ in range(max_lead))

        def consume():
            while (item := pending.popleft().result()) is not None:
                pending.append(pool.submit(next, producer, None))
                yield item

        output = consume()
        try:
            yield output
        finally:
            output.close()
            for read in pending:
                read.cancel()
            # Join any in-flight read before closing its generator on the same
            # thread. Surface a decode failure even if the consumer broke early.
            pool.submit(producer.close).result()
            for read in pending:
                if not read.cancelled():
                    read.result()


class PersonWorker:
    """Serialize one tiled detector's calls with at most two images outstanding.

    Submit and collect on the tracking thread. Only detect() runs off-thread.
    Flush before using rows for a live decision. Context exit flushes the tail.
    """

    def __init__(self, detector):
        self._detector = detector
        self._pool: ThreadPoolExecutor | None = None
        self._pending: deque[tuple[int, Future]] = deque()
        self.rows: dict[int, list] = {}
        self.call_seconds = 0.0
        self.stall_seconds = 0.0

    def __enter__(self):
        if self._pool is not None:
            raise RuntimeError("person worker already active")
        self._pool = ThreadPoolExecutor(1, thread_name_prefix="hare-person")
        return self

    def __exit__(self, exc_type, exc, tb):
        try:
            self.flush()
        finally:
            self._pool.shutdown(wait=True, cancel_futures=True)
            self._pool = None
            self._pending.clear()

    def _detect(self, image):
        start = perf_counter()
        boxes = self._detector.detect(image)
        return boxes, perf_counter() - start

    def submit(self, index: int, image) -> None:
        if self._pool is None:
            raise RuntimeError("use PersonWorker in a with block")
        if index in self.rows or any(t == index for t, _ in self._pending):
            raise ValueError(f"duplicate person frame {index}")
        if len(self._pending) == 2:
            self._collect()
        self._pending.append((index, self._pool.submit(self._detect, image)))

    def _collect(self):
        index, job = self._pending.popleft()
        start = None if job.done() else perf_counter()
        try:
            boxes, elapsed = job.result()
        finally:
            if start is not None:
                self.stall_seconds += perf_counter() - start
        self.call_seconds += elapsed
        self.rows[index] = boxes

    def flush(self) -> None:
        """Collect all submitted rows, including empty detections, in input order."""
        while self._pending:
            self._collect()
