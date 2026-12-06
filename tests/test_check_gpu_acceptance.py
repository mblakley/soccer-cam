"""The promote-cuda-image workflow's evidence check (scripts/check_gpu_acceptance.py)."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "check_gpu_acceptance.py"
_spec = importlib.util.spec_from_file_location("check_gpu_acceptance", SCRIPT)
assert _spec and _spec.loader
gate = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gate)

DIGEST = "sha256:" + "a1" * 32
OTHER = "sha256:" + "b2" * 32


def _entry(**over) -> dict:
    e = {
        "exp": "EXP-DEV-7",
        "date": "2026-12-08",
        "digest": DIGEST,
        "result": "PASS",
        "provider": "CUDAExecutionProvider",
        "models": ["ball", "field", "phase"],
    }
    e.update(over)
    return e


def _file(*entries) -> str:
    return json.dumps(list(entries))


def test_a_recorded_pass_accepts_its_image():
    assert gate.check(_file(_entry()), "EXP-DEV-7", DIGEST) is None


def test_the_committed_file_is_valid():
    """What the workflow reads must always parse, even before the first
    acceptance (an empty list)."""
    assert isinstance(gate.load(gate.DEFAULT_FILE.read_text(encoding="utf-8")), list)


@pytest.mark.parametrize(
    "entry, why",
    [
        (_entry(result="FAIL"), "records"),
        (_entry(provider="CPUExecutionProvider"), "ran on"),
        (_entry(models=["ball", "field"]), "does not show"),
        (_entry(digest=OTHER), "no acceptance"),
        (_entry(exp="EXP-DEV-8"), "no acceptance"),
    ],
)
def test_anything_short_of_a_full_pass_of_this_image_refuses(entry, why):
    reason = gate.check(_file(entry), "EXP-DEV-7", DIGEST)
    assert reason and why in reason


@pytest.mark.parametrize(
    "text",
    [
        "not json",
        json.dumps({"exp": "EXP-DEV-7"}),  # not a list
        _file(_entry(), "x"),  # not an object
        _file({**_entry(), "note": "extra key"}),
        _file({k: v for k, v in _entry().items() if k != "date"}),
        _file(_entry(digest=DIGEST.upper())),
        _file(_entry(digest="sha256:abc")),
        _file(_entry(exp="DEV-7")),
        _file(_entry(result="pass")),
        _file(_entry(models=[])),
        _file(_entry(models=["ball", "ball", "field", "phase"])),
        _file(_entry(models="ball,field,phase")),
        _file(_entry(date="08/12/2026")),
        _file(_entry(provider="")),
        # The same run recorded twice (one could say PASS, the other FAIL).
        _file(_entry(), _entry(result="FAIL")),
        # A duplicate key: json.loads would silently keep the last value.
        '[{"exp": "EXP-DEV-7", "date": "2026-12-08", "digest": "'
        + DIGEST
        + '", "result": "FAIL", "result": "PASS", '
        '"provider": "CUDAExecutionProvider", "models": ["ball", "field", "phase"]}]',
    ],
)
def test_an_invalid_file_refuses_every_image(text):
    reason = gate.check(text, "EXP-DEV-7", DIGEST)
    assert reason and "invalid" in reason


def test_one_bad_entry_refuses_even_a_good_one():
    text = _file(_entry(), _entry(exp="EXP-DEV-8", models=[]))
    assert "invalid" in gate.check(text, "EXP-DEV-7", DIGEST)


@pytest.mark.parametrize("exp, digest", [("DEV-7", DIGEST), ("EXP-DEV-7", "abc")])
def test_bad_arguments_refuse(exp, digest):
    assert gate.check(_file(_entry()), exp, digest)


def test_the_command_line_exit_status(tmp_path):
    f = tmp_path / "gpu_acceptance.json"
    f.write_text(_file(_entry()), encoding="utf-8")

    def run(*args):
        return subprocess.run(
            [sys.executable, "-I", str(SCRIPT), *args], capture_output=True, text=True
        ).returncode

    assert run("EXP-DEV-7", DIGEST, str(f)) == 0
    assert run("EXP-DEV-7", OTHER, str(f)) == 1
    assert run("EXP-DEV-7", DIGEST, str(tmp_path / "missing.json")) == 1
    assert run("EXP-DEV-7") == 2
