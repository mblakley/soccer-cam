"""stage_half_clips: a fresh dir, rotation 0 only, sources hashed, every file in SHA256SUMS."""

import hashlib
import json
import sys
from pathlib import Path

import pytest

from training.cli import stage_half_clips as shc

PIN_BYTES = b"onnx-bytes"
PIN = hashlib.sha256(PIN_BYTES).hexdigest()

# a stand-in for the gate's clip step at a pinned export: two halves, each from its segments
FAKE_RENDER_GATE = r"""
import json, sys
from pathlib import Path
a = sys.argv[1:]
gd, od = Path(a[a.index("--game-dir") + 1]), Path(a[a.index("--out-dir") + 1])
gj = json.loads((gd / "game.json").read_text())
od.mkdir(parents=True, exist_ok=True)
halves = [gj["segments"][:2], gj["segments"][2:]]
for k, segs in enumerate(halves, start=1):
    stem = f"{gj['game_id']}__h{k}"
    (od / f"{stem}.mp4").write_bytes(b"".join((gd / f"{s['seg']}.mp4").read_bytes() for s in segs))
    meta = {"game_id": gj["game_id"], "half": k, "play": [0, 1], "g_offset": int(segs[0]["global_offset"]),
            "n_frames": sum(int(s["frames"]) for s in segs), "segments": [s["seg"] for s in segs]}
    (od / f"{stem}.json").write_text(json.dumps(meta))
"""


def _setup(tmp_path: Path, rotation=0):
    gd = tmp_path / "game"
    gd.mkdir()
    segs = []
    for i in range(4):
        (gd / f"s{i}.mp4").write_bytes(f"segment {i}".encode())
        segs.append({"seg": f"s{i}", "global_offset": i * 100, "frames": 100})
    gj = {"game_id": "heat__2026.01.01_vs_X_away", "segments": segs}
    if rotation is not None:
        gj["video_rotation"] = rotation
    (gd / "game.json").write_text(json.dumps(gj))
    code = tmp_path / "code"
    (code / "training" / "cli").mkdir(parents=True)
    (code / "training" / "__init__.py").write_text("")
    (code / "training" / "cli" / "__init__.py").write_text("")
    (code / "training" / "cli" / "render_gate.py").write_text(FAKE_RENDER_GATE)
    (code / "REVISION").write_text("a" * 40 + "\n")
    onnx = tmp_path / "B.onnx"
    onnx.write_bytes(PIN_BYTES)
    sel = tmp_path / "selector_v7.npz"
    sel.write_bytes(b"selector")
    args = ["--game-dir", str(gd), "--render-code", str(code), "--onnx", str(onnx),
            "--onnx-sha", PIN, "--selector", str(sel), "--python", sys.executable]  # fmt: skip
    return gd, args


def test_stages_and_binds_every_file(tmp_path):
    gd, args = _setup(tmp_path)
    out = tmp_path / "out"
    shc.main([*args, "--out-dir", str(out), "--expect-revision", "a" * 40])
    sums = dict(
        reversed(line.split("  ", 1))
        for line in (out / "SHA256SUMS.txt").read_text().splitlines()
    )
    files = {p.name for p in out.iterdir()} - {"SHA256SUMS.txt"}
    assert set(sums) == files
    for name, h in sums.items():
        assert hashlib.sha256((out / name).read_bytes()).hexdigest() == h
    src = json.loads((out / "sources.json").read_text())
    assert src["game_json_sha256"] == sums["game.json"]
    assert src["onnx_sha256"] == PIN
    h1 = src["halves"][0]
    assert h1["clip_sha256"] == sums["heat__2026.01.01_vs_X_away__h1.mp4"]
    assert [s["seg"] for s in h1["segments"]] == ["s0", "s1"]
    want = hashlib.sha256((gd / "s0.mp4").read_bytes()).hexdigest()
    assert h1["segments"][0]["sha256"] == want


@pytest.mark.parametrize("rotation", [180, None])
def test_refuses_a_rotated_or_unstated_rotation(tmp_path, rotation):
    _, args = _setup(tmp_path, rotation)
    with pytest.raises(SystemExit) as e:
        shc.main([*args, "--out-dir", str(tmp_path / "out")])
    assert e.value.code == 1
    assert not (tmp_path / "out").exists()


def test_refuses_a_non_empty_out_dir(tmp_path):
    _, args = _setup(tmp_path)
    out = tmp_path / "out"
    out.mkdir()
    (out / "old.mp4").write_bytes(b"x")
    with pytest.raises(SystemExit):
        shc.main([*args, "--out-dir", str(out)])
    assert [p.name for p in out.iterdir()] == ["old.mp4"]


def test_refuses_another_detector(tmp_path):
    _, args = _setup(tmp_path)
    args[args.index("--onnx-sha") + 1] = "0" * 64
    with pytest.raises(SystemExit):
        shc.main([*args, "--out-dir", str(tmp_path / "out")])


def test_wrong_revision_refused(tmp_path):
    _, args = _setup(tmp_path)
    with pytest.raises(SystemExit):
        shc.main(
            [*args, "--out-dir", str(tmp_path / "out"), "--expect-revision", "b" * 40]
        )
