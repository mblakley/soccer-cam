"""The promote-cuda-image workflow's evidence check (scripts/check_gpu_acceptance.py)."""

from __future__ import annotations

import importlib.util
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

PASSED = f"""# Experiments

## EXP-DEV-7: CUDA image on a GTX 1060 (2026-12-08)
Every node on CUDAExecutionProvider.
GPU acceptance: PASS {DIGEST}

## EXP-DEV-6: something else
"""


def test_a_recorded_pass_for_this_digest_is_accepted():
    assert gate.check(PASSED, "EXP-DEV-7", DIGEST) is None


@pytest.mark.parametrize(
    ("text", "exp_id", "digest", "reason"),
    [
        # A failed run names the provider and the digest too.
        (
            f"## EXP-DEV-7: run\nCUDAExecutionProvider failed; every model ran on "
            f"CPU. Image {DIGEST}.\n",
            "EXP-DEV-7",
            DIGEST,
            "has no line",
        ),
        (
            f"## EXP-DEV-7: run\nGPU acceptance: FAIL {DIGEST}\n",
            "EXP-DEV-7",
            DIGEST,
            "has no line",
        ),
        # The pass is for another image.
        (PASSED, "EXP-DEV-7", OTHER, "has no line"),
        # The pass line sits in the next entry, or after a level-1 heading.
        (
            f"## EXP-DEV-7: run\nfailed\n## EXP-DEV-8: x\nGPU acceptance: PASS {DIGEST}\n",
            "EXP-DEV-7",
            DIGEST,
            "has no line",
        ),
        (
            f"## EXP-DEV-7: run\nfailed\n# Archive\nGPU acceptance: PASS {DIGEST}\n",
            "EXP-DEV-7",
            DIGEST,
            "has no line",
        ),
        # A prefix of the digest, or more text on the line.
        (
            f"## EXP-DEV-7: run\nGPU acceptance: PASS {DIGEST} (not really)\n",
            "EXP-DEV-7",
            DIGEST,
            "has no line",
        ),
        # A pass line quoted as sample output inside a fence.
        (
            f"## EXP-DEV-7: run\nfailed; the line it should print:\n```\n"
            f"GPU acceptance: PASS {DIGEST}\n```\n",
            "EXP-DEV-7",
            DIGEST,
            "has no line",
        ),
        (
            f"## EXP-DEV-7: run\nfailed\n~~~text\nGPU acceptance: PASS {DIGEST}\n~~~\n",
            "EXP-DEV-7",
            DIGEST,
            "has no line",
        ),
        # A tab after the hashes still starts the next entry.
        (
            f"## EXP-DEV-7: run\nfailed\n##\tEXP-DEV-8: x\nGPU acceptance: PASS {DIGEST}\n",
            "EXP-DEV-7",
            DIGEST,
            "has no line",
        ),
        (PASSED, "EXP-DEV-7", DIGEST[:20], "not a full sha256"),
        (PASSED, "EXP-DEV-9", DIGEST, "is not in"),
        (PASSED, "EXP-DEV-7; ls", DIGEST, "not an EXPERIMENTS.md id"),
        (PASSED, "EXP-$(id)", DIGEST, "not an EXPERIMENTS.md id"),
    ],
)
def test_anything_but_a_recorded_pass_for_this_digest_is_refused(
    text, exp_id, digest, reason
):
    assert reason in (gate.check(text, exp_id, digest) or "")


def test_a_fenced_heading_does_not_end_the_entry():
    text = (
        "## EXP-DEV-7: run\nlog:\n```\n## not a heading\n```\n"
        f"GPU acceptance: PASS {DIGEST}\n"
    )
    assert gate.check(text, "EXP-DEV-7", DIGEST) is None


def test_the_script_exits_nonzero_on_a_refusal(tmp_path):
    md = tmp_path / "EXPERIMENTS.md"
    md.write_text(PASSED, encoding="utf-8")
    run = [sys.executable, str(SCRIPT)]
    ok = subprocess.run([*run, "EXP-DEV-7", DIGEST, str(md)], capture_output=True)
    bad = subprocess.run([*run, "EXP-DEV-7", OTHER, str(md)], capture_output=True)
    assert ok.returncode == 0 and bad.returncode == 1
