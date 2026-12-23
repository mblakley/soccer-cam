"""Exercise Hare's bounded CPU workers with synthetic frames and detectors."""

from threading import Event, current_thread
from types import SimpleNamespace

import pytest

from training.experiments.hare.cpu_stream import PersonWorker, prefetch_frames


def test_decode_keeps_native_indices_and_objects_and_joins_on_exhaustion():
    frames = [(i, object()) for i in (11, 12, 26, 41, 42, 49)]
    workers = []

    def source():
        for frame in frames:
            workers.append(current_thread())
            yield frame

    with prefetch_frames(source()) as stream:
        assert list(stream) == frames
        assert list(stream) == []
    assert len(set(workers)) == 1
    assert workers[0] is not current_thread()
    assert not workers[0].is_alive()
    with prefetch_frames([]) as empty:
        assert list(empty) == []


@pytest.mark.parametrize("lead", [1, 2, 3])
def test_early_exit_closes_on_decode_thread_and_never_exceeds_lead(lead):
    primed, advanced = Event(), Event()
    seen, closed = [], []

    def source():
        try:
            for i in range(lead + 2):
                seen.append(current_thread())
                if i == lead - 1:
                    primed.set()
                if i == lead:
                    advanced.set()
                yield i, object()
        finally:
            closed.append(current_thread())

    with prefetch_frames(source(), max_lead=lead) as stream:
        assert primed.wait(5)
        assert len(seen) == lead
        assert next(stream)[0] == 0
        assert advanced.wait(5)
    assert len(seen) == 1 + lead
    assert closed == [seen[0]]
    assert not closed[0].is_alive()
    assert list(stream) == []


@pytest.mark.parametrize("lead", [0, -1, 4])
def test_refuse_unbounded_or_excessive_prefetch(lead):
    with pytest.raises(ValueError, match="max_lead"), prefetch_frames([], lead):
        pytest.fail("invalid limit admitted")


def test_decode_failure_follows_all_prior_frames():
    failure = OSError("bad packet")

    def source():
        yield 42, "first"
        yield 44, "second"
        raise failure

    with prefetch_frames(source()) as stream:
        assert next(stream) == (42, "first")
        assert next(stream) == (44, "second")
        with pytest.raises(OSError) as error:
            next(stream)
        assert error.value is failure


def test_unread_decode_failure_is_reported_at_early_exit():
    failed = Event()

    def source():
        yield 7, object()
        failed.set()
        raise ValueError("missing timestamp")

    with (
        pytest.raises(ValueError, match="missing timestamp"),
        prefetch_frames(source()),
    ):
        assert failed.wait(5)


def test_consumer_failure_joins_both_workers():
    workers = []
    failure = RuntimeError("tracking failed")

    def source():
        workers.append(current_thread())
        for i in range(20):
            yield i, object()

    def detect(image):
        workers.append(current_thread())
        return []

    with (
        pytest.raises(RuntimeError) as error,
        PersonWorker(SimpleNamespace(detect=detect)) as worker,
        prefetch_frames(source()) as stream,
    ):
        worker.submit(*next(stream))
        raise failure
    assert error.value is failure
    assert worker.rows == {0: []}
    assert len(set(workers)) == 2
    assert not any(thread.is_alive() for thread in workers)


def test_person_worker_limits_outstanding_images_and_collects_in_order():
    started, release = Event(), Event()
    calls = []

    def detect(image):
        calls.append((current_thread(), image))
        started.set()
        assert release.wait(5)
        return [] if image == 2 else [[image]]

    with PersonWorker(SimpleNamespace(detect=detect)) as worker:
        worker.submit(7, 1)
        assert started.wait(5)
        worker.submit(11, 2)
        assert not worker.rows
        release.set()
        worker.submit(19, 3)
        assert worker.rows == {7: [[1]]}
        worker.flush()
        assert list(worker.rows) == [7, 11, 19]
        assert worker.rows[11] == []
        worker.submit(41, 4)
    assert worker.rows == {7: [[1]], 11: [], 19: [[3]], 41: [[4]]}
    assert worker.call_seconds > 0
    assert worker.stall_seconds >= 0
    thread = calls[0][0]
    assert thread is not current_thread()
    assert not thread.is_alive()
    assert calls == [(thread, i) for i in range(1, 5)]


@pytest.mark.parametrize("observe", ["flush", "submit", "exit"])
def test_person_failures_surface_on_drain_backpressure_or_exit(observe):
    failure = RuntimeError("bad tile")
    threads = []

    def detect(image):
        threads.append(current_thread())
        if image == 0:
            raise failure
        return []

    with (
        pytest.raises(RuntimeError) as error,
        PersonWorker(SimpleNamespace(detect=detect)) as worker,
    ):
        worker.submit(20, 0)
        if observe == "flush":
            worker.flush()
        if observe == "submit":
            worker.submit(22, 1)
            worker.submit(26, 2)
        assert observe == "exit"
    assert error.value is failure
    assert 20 not in worker.rows
    assert not threads[0].is_alive()


def test_person_worker_refuses_duplicate_rows_and_submission_outside_context():
    worker = PersonWorker(SimpleNamespace(detect=lambda frame: []))
    with worker:
        worker.submit(8, object())
        with pytest.raises(ValueError, match="duplicate"):
            worker.submit(8, object())
        worker.flush()
        with pytest.raises(ValueError, match="duplicate"):
            worker.submit(8, object())
    with pytest.raises(RuntimeError, match="with block"):
        worker.submit(9, object())
