"""ONNX Runtime telemetry is turned off before any model loads."""

from __future__ import annotations

import types

from video_grouper.inference import ort_privacy


def test_telemetry_is_disabled_once(monkeypatch):
    calls = []
    fake = types.SimpleNamespace(disable_telemetry_events=lambda: calls.append(1))
    monkeypatch.setattr(ort_privacy, "_done", False)
    assert ort_privacy.disable_ort_telemetry(fake) is True
    assert ort_privacy.disable_ort_telemetry(fake) is True
    assert calls == [1]


def test_a_runtime_that_refuses_does_not_raise(monkeypatch):
    def boom():
        raise RuntimeError("no telemetry provider")

    monkeypatch.setattr(ort_privacy, "_done", False)
    fake = types.SimpleNamespace(disable_telemetry_events=boom)
    assert ort_privacy.disable_ort_telemetry(fake) is False
    assert ort_privacy._done is False


def test_importing_the_detectors_disables_it(monkeypatch):
    """The inference modules call it at import, before any session exists."""
    import importlib

    import onnxruntime

    calls = []
    monkeypatch.setattr(ort_privacy, "_done", False)
    monkeypatch.setattr(
        onnxruntime, "disable_telemetry_events", lambda: calls.append(1)
    )
    import video_grouper.inference.field_detector as fd

    importlib.reload(fd)
    assert calls == [1]
