r"""Stage one game's half clips for a chain run on another GPU, bound by sha256 (EXP-BALL-82 J2).

The clips are cut by the gate's own clip step, ``render_gate half-clips``, run from a code export
given by ``--render-code`` (a directory with a ``REVISION`` file), so the cut is the gate's at
that revision, not this checkout's. Everything else here is bookkeeping around that step:

- ``--out-dir`` must be new or empty: no existing MP4 is reused.
- ``game.json`` must have ``video_rotation`` 0. The chain this stages for reads the clip as
  stored, so a rotated game is refused, never guessed.
- The sha256 of ``game.json`` and of every source segment is taken before the cut and again
  after it. A change in between refuses the game (the bytes the cut read are the recorded ones).
- render_gate already refuses a clip whose packet count differs from its segments' frame count.
- The game's ``game.json`` (the bytes hashed), the pinned detector and the selector are copied
  in beside the clips, and ``<out>/sources.json`` records the game id, every half's play range,
  global offset, frame count, segments with their sha256s and sizes, and the clip's sha256.
- ``SHA256SUMS.txt`` lists every file in the directory (``<sha256>  <name>``). A consumer checks
  every file it uses against it.

Exit 0 = staged; 1 = refused or failed (the partial directory is renamed ``*.failed_<time>``).

    python training/cli/stage_half_clips.py --game-dir <dir> --out-dir <new dir> \
      --render-code <export of the gate's chain code> --onnx <B.onnx> --onnx-sha <pin> \
      --selector <selector.npz> [--python <interpreter for render_gate>]

Only the standard library is used here, so any Python 3.11+ runs it; render_gate runs in
``--python`` (default: this interpreter) with ``--render-code`` on PYTHONPATH.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HALVES = ("h1", "h2")  # the gate scores both halves of every game; so does J2


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def fail(msg: str) -> None:
    print(f"REFUSED: {msg}", flush=True)
    raise SystemExit(1)


def segment_hashes(game_dir: Path, segs: list[str]) -> dict[str, dict]:
    out = {}
    for s in segs:
        p = game_dir / f"{s}.mp4"
        if not p.is_file():
            fail(f"segment {p} is missing")
        out[s] = {"sha256": sha256_file(p), "bytes": p.stat().st_size}
        print(f"  sha256 {s}.mp4 {out[s]['sha256']}", flush=True)
    return out


def stage(a: argparse.Namespace) -> None:
    game_dir = Path(a.game_dir)
    out = Path(a.out_dir)
    code = Path(a.render_code)
    if out.exists() and any(out.iterdir()):
        fail(f"{out} is not empty; staging needs a new, empty directory")
    rev_file = code / "REVISION"
    if not rev_file.is_file():
        fail(f"{code} has no REVISION file")
    revision = rev_file.read_text().strip()
    if a.expect_revision and revision != a.expect_revision:
        fail(f"{code} is {revision}, not {a.expect_revision}")

    gj_bytes = (game_dir / "game.json").read_bytes()
    gj_sha = hashlib.sha256(gj_bytes).hexdigest()
    gj = json.loads(gj_bytes)
    gid = gj["game_id"]
    rot = gj.get("video_rotation")
    if rot is None or int(rot) != 0:
        fail(
            f"{gid}: game.json video_rotation is {rot!r}; only 0 is staged (the chain reads clips as stored)"
        )
    seg_names = [s["seg"] for s in gj["segments"]]
    onnx_sha = sha256_file(Path(a.onnx))
    if onnx_sha != a.onnx_sha.lower():
        fail(f"{a.onnx} is {onnx_sha}, not the pinned {a.onnx_sha}")

    out.mkdir(parents=True, exist_ok=True)
    try:
        print(
            f"{gid}: game.json sha256 {gj_sha}; hashing {len(seg_names)} segments before the cut",
            flush=True,
        )
        before = segment_hashes(game_dir, seg_names)

        t0 = time.time()
        env = {
            **os.environ,
            "PYTHONPATH": str(code),
            "PYTHONIOENCODING": "utf-8",
            "PYTHONUTF8": "1",
        }
        cmd = [a.python, "-u", "-m", "training.cli.render_gate", "half-clips",
               "--game-dir", str(game_dir), "--out-dir", str(out)]  # fmt: skip
        print("RUN " + " ".join(cmd), flush=True)
        rc = subprocess.run(cmd, cwd=str(code), env=env).returncode
        if rc != 0:
            fail(f"render_gate half-clips exited {rc}")
        print(f"{gid}: cut in {time.time() - t0:.0f} s", flush=True)

        clips = sorted(p.name for p in out.glob("*.mp4"))
        want = [f"{gid}__{h}.mp4" for h in HALVES]
        if clips != want:
            fail(f"{gid}: half clips {clips}, not {want}")

        halves = []
        used: set[str] = set()
        for h in HALVES:
            stem = f"{gid}__{h}"
            meta = json.loads((out / f"{stem}.json").read_text())
            if meta.get("game_id") != gid or not set(meta["segments"]) <= set(
                seg_names
            ):
                fail(f"{stem}.json does not describe {gid}'s own segments")
            used |= set(meta["segments"])
            halves.append(
                {
                    "stem": stem,
                    "half": meta["half"],
                    "play": meta["play"],
                    "g_offset": meta["g_offset"],
                    "n_frames": meta["n_frames"],
                    "clip_sha256": sha256_file(out / f"{stem}.mp4"),
                    "clip_bytes": (out / f"{stem}.mp4").stat().st_size,
                    "segments": [{"seg": s, **before[s]} for s in meta["segments"]],
                }
            )

        print(
            f"{gid}: re-hashing game.json and the {len(used)} segments the clips used",
            flush=True,
        )
        if hashlib.sha256((game_dir / "game.json").read_bytes()).hexdigest() != gj_sha:
            fail(f"{gid}: game.json changed during the cut")
        after = segment_hashes(game_dir, sorted(used))
        changed = [s for s in used if after[s]["sha256"] != before[s]["sha256"]]
        if changed:
            fail(f"{gid}: segments changed during the cut: {changed}")

        (out / "game.json").write_bytes(gj_bytes)
        shutil.copyfile(a.onnx, out / "B.onnx")
        if sha256_file(out / "B.onnx") != onnx_sha:
            fail("the copied B.onnx differs from its source")
        sel_name = Path(a.selector).name
        shutil.copyfile(a.selector, out / sel_name)
        sources = {
            "game_id": gid,
            "game_dir": str(game_dir),
            "game_json_sha256": gj_sha,
            "video_rotation": int(rot),
            "render_code_revision": revision,
            "cut_by": "training.cli.render_gate half-clips",
            "halves": halves,
            "onnx_sha256": onnx_sha,
            "selector": sel_name,
            "selector_sha256": sha256_file(out / sel_name),
            "staged": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
        (out / "sources.json").write_text(json.dumps(sources, indent=1))
        lines = [
            f"{sha256_file(p)}  {p.name}"
            for p in sorted(out.iterdir())
            if p.is_file() and p.name != "SHA256SUMS.txt"
        ]
        (out / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n")
        for line in lines:
            print("  " + line, flush=True)
        print(f"STAGED {gid} -> {out}", flush=True)
    except BaseException:
        bad = out.with_name(out.name + time.strftime(".failed_%Y%m%d-%H%M%S"))
        out.rename(bad)
        print(f"partial output set aside as {bad}", flush=True)
        raise


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--game-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--render-code", required=True, help="code export holding REVISION")
    ap.add_argument(
        "--expect-revision", default=None, help="refuse unless REVISION is this sha"
    )
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--onnx-sha", required=True)
    ap.add_argument("--selector", required=True)
    ap.add_argument("--python", default=sys.executable)
    stage(ap.parse_args(argv))


if __name__ == "__main__":
    main()
