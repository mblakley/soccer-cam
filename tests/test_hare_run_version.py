"""Recorded experiments must identify the complete checkout and options."""

from types import SimpleNamespace

import pytest

from training.experiments.hare import run_version as run


def test_benchmark_requires_checkout(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "ROOT", tmp_path)
    with pytest.raises(RuntimeError, match="Git checkout"):
        run.capture(SimpleNamespace(require_clean=True))
    result = run.capture(SimpleNamespace(require_clean=False))
    assert result["code"] is None and result["unknown"] == ["checkout"]


def test_recorded_run_rejects_drift(tmp_path, monkeypatch):
    (tmp_path / ".git").touch()
    monkeypatch.setattr(run, "ROOT", tmp_path)
    state = {"dirty": False, "commit": "abc", "diff_sha256": None, "untracked": []}
    monkeypatch.setattr(run.provenance, "git_state", lambda _: state.copy())
    args = SimpleNamespace(require_clean=True, source=tmp_path, seed=7)
    result = run.capture(args)
    assert result["code"] == state
    assert result["configs"]["arguments"]["value"]["source"] == str(tmp_path)
    assert result["configs"]["arguments"]["value"]["seed"] == 7
    run.check_unchanged(result)
    state["commit"] = "def"
    with pytest.raises(RuntimeError, match="changed"):
        run.check_unchanged(result)
    state.update(dirty=True, untracked=["extra.py"])
    with pytest.raises(RuntimeError, match="Commit"):
        run.capture(args)
    args.require_clean = False
    assert run.capture(args)["code"]["untracked"] == ["extra.py"]


def test_a_recorded_run_says_every_minute_where_it_is(tmp_path, monkeypatch, capsys):
    import time

    monkeypatch.setattr(run, "ROOT", tmp_path)
    monkeypatch.setattr(run, "BEAT_S", 0.01)
    monkeypatch.setattr(run, "_now", {"at": "started", "beating": False})
    run.capture(SimpleNamespace(require_clean=False))
    assert not run._now["beating"]
    with pytest.raises(RuntimeError, match="Git checkout"):
        run.capture(SimpleNamespace(require_clean=True))
    run.progress("frame 8, the last is 80")
    said = ""
    for _ in range(300):
        said += capsys.readouterr().out
        if "frame 8, the last is 80" in said:
            break
        time.sleep(0.01)
    monkeypatch.setattr(run, "BEAT_S", 3600)
    assert "min of processor: frame 8, the last is 80" in said
