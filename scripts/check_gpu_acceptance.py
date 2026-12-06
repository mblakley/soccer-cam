"""Check that a recorded GPU run accepted a CUDA Docker image, by digest.

Used by the promote-cuda-image workflow before it points ``latest-cuda`` at an
image. Acceptances are kept in ``training/docs/gpu_acceptance.json``, a list of
entries of exactly this shape (no other keys, no duplicate keys):

    {
      "exp": "EXP-...",               the EXPERIMENTS.md entry that describes the run
      "date": "YYYY-MM-DD",
      "digest": "sha256:<64 hex>",    the image that ran
      "result": "PASS",               or "FAIL": a failed run is recorded too
      "provider": "CUDAExecutionProvider",
      "models": ["ball", "field", "phase"]   every model seen with all nodes on CUDA
    }

An image is accepted when exactly one entry has the given ``exp`` and
``digest``, and that entry passed on CUDA for every model the image ships
(``REQUIRED_MODELS``). The whole file must be valid: one malformed entry fails
every check, so a mistake is not silently skipped.

    python scripts/check_gpu_acceptance.py EXP-ID sha256:<digest> [gpu_acceptance.json]

Exit status 0 when accepted; otherwise 1, with the reason on stderr.
"""

from __future__ import annotations

import json
import re
import sys
from datetime import date
from pathlib import Path

EXP_ID = re.compile(r"EXP-[A-Za-z0-9.-]+")
DIGEST = re.compile(r"sha256:[0-9a-f]{64}")
KEYS = {"exp", "date", "digest", "result", "provider", "models"}
RESULTS = {"PASS", "FAIL"}
PROVIDER = "CUDAExecutionProvider"
# The models the image runs: ball detection, field outline, phase detection.
REQUIRED_MODELS = frozenset({"ball", "field", "phase"})
DEFAULT_FILE = Path(__file__).resolve().parents[1] / "training/docs/gpu_acceptance.json"


class Invalid(ValueError):
    """The acceptance file does not have the documented shape."""


def _no_duplicate_keys(pairs: list[tuple[str, object]]) -> dict:
    keys = [k for k, _ in pairs]
    dup = {k for k in keys if keys.count(k) > 1}
    if dup:
        raise Invalid(f"duplicate keys {sorted(dup)}")
    return dict(pairs)


def load(text: str) -> list[dict]:
    """Parse and validate the acceptance file; raise Invalid on any defect."""
    try:
        entries = json.loads(text, object_pairs_hook=_no_duplicate_keys)
    except json.JSONDecodeError as e:
        raise Invalid(f"not JSON: {e}") from e
    if not isinstance(entries, list):
        raise Invalid("the file must hold a list of entries")
    seen: set[tuple[str, str]] = set()
    for n, e in enumerate(entries):
        where = f"entry {n}"
        if not isinstance(e, dict):
            raise Invalid(f"{where}: not an object")
        if set(e) != KEYS:
            raise Invalid(
                f"{where}: keys must be exactly {sorted(KEYS)}, not {sorted(e)}"
            )
        if not isinstance(e["exp"], str) or not EXP_ID.fullmatch(e["exp"]):
            raise Invalid(f"{where}: exp must be an EXP-... id")
        if not isinstance(e["digest"], str) or not DIGEST.fullmatch(e["digest"]):
            raise Invalid(f"{where}: digest must be sha256:<64 lowercase hex>")
        if e["result"] not in RESULTS:
            raise Invalid(f"{where}: result must be one of {sorted(RESULTS)}")
        if not isinstance(e["provider"], str) or not e["provider"]:
            raise Invalid(f"{where}: provider must be a provider name")
        models = e["models"]
        if (
            not isinstance(models, list)
            or not models
            or not all(isinstance(m, str) and m for m in models)
            or len(set(models)) != len(models)
        ):
            raise Invalid(f"{where}: models must be a list of distinct names")
        try:
            date.fromisoformat(e["date"])
        except (TypeError, ValueError):
            raise Invalid(f"{where}: date must be YYYY-MM-DD") from None
        key = (e["exp"], e["digest"])
        if key in seen:
            raise Invalid(f"{where}: {key[0]} records {key[1]} more than once")
        seen.add(key)
    return entries


def check(text: str, exp_id: str, digest: str) -> str | None:
    """None when the file accepts ``digest`` under ``exp_id``; else the reason."""
    if not EXP_ID.fullmatch(exp_id):
        return f"evidence must be an EXP-... id, not {exp_id!r}"
    if not DIGEST.fullmatch(digest):
        return f"not an image digest: {digest!r}"
    try:
        entries = load(text)
    except Invalid as e:
        return f"the acceptance file is invalid: {e}"
    found = [e for e in entries if e["exp"] == exp_id and e["digest"] == digest]
    if not found:
        return f"no acceptance of {digest} recorded under {exp_id}"
    (entry,) = found
    if entry["result"] != "PASS":
        return f"{exp_id} records {digest} as {entry['result']}"
    if entry["provider"] != PROVIDER:
        return f"{exp_id} ran on {entry['provider']}, not {PROVIDER}"
    missing = REQUIRED_MODELS - set(entry["models"])
    if missing:
        return f"{exp_id} does not show {sorted(missing)} on {PROVIDER}"
    return None


def main(argv: list[str]) -> int:
    if len(argv) not in (2, 3):
        print(__doc__, file=sys.stderr)
        return 2
    path = Path(argv[2]) if len(argv) == 3 else DEFAULT_FILE
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as e:
        print(f"cannot read {path}: {e}", file=sys.stderr)
        return 1
    reason = check(text, argv[0], argv[1])
    if reason:
        print(reason, file=sys.stderr)
        return 1
    print(f"{argv[0]} accepts {argv[1]}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
