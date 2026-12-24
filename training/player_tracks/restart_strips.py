"""Blind review strips for ``restarts``, and the run report.

``review/`` holds the restart and decoy strips together under opaque names: give a
reviewer that folder (and ``windows/``), never the key file.
"""

import hashlib
import json
import shutil
import subprocess
from pathlib import Path

import av
import cv2
import numpy as np

from video_grouper.utils.video_rotation import refuse_rotated

STRIP_OFFSETS = np.linspace(-4.0, 2.0, 8)
WINDOW_SECONDS = 30.0
WINDOW_STEP = 2.5


def provenance(inputs, parameters):
    def digest(path):
        with open(path, "rb") as file:
            return hashlib.file_digest(file, "sha256").hexdigest()

    repo = Path(__file__).resolve().parent

    def git(*command):
        return subprocess.run(
            ["git", *command], cwd=repo, capture_output=True, text=True, check=True
        ).stdout.strip()

    code = ("restarts.py", "restart_strips.py", "ball_sources.py")
    try:
        commit = git("rev-parse", "HEAD")
        uncommitted = bool(git("status", "--porcelain", "--", *code))
    except (OSError, subprocess.CalledProcessError):
        # A deployed copy of the code is not a checkout: the digests identify it.
        commit, uncommitted = None, None
    return {
        "git_commit": commit,
        "uncommitted_code": uncommitted,
        "code": {name: digest(repo / name) for name in code},
        "inputs": {str(p): digest(p) for p in inputs},
        "parameters": parameters,
    }


def decode(path, wanted):
    """Yield ``(local frame, bgr)`` for each wanted frame, seeking over long gaps."""
    wanted = sorted(set(wanted))
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        rate = float(stream.average_rate)
        base = float(stream.time_base)
        start = stream.start_time or 0
        frames, at = None, -(10**9)
        for target in wanted:
            if frames is None or not at < target <= at + 100:
                container.seek(int(start + target / rate / base), stream=stream)
                frames = container.decode(stream)
            for frame in frames:
                at = round((frame.pts - start) * base * rate)
                if at >= target:
                    refuse_rotated(frame, path)
                    yield target, frame.to_ndarray(format="bgr24")
                    break


def read_frames(videos, game, wanted, prepare):
    """``{(key): image}`` for ``wanted = {key: global frame}``, one segment at a time."""
    out = {}
    for segment in game["segments"]:
        first = segment["global_offset"]
        here = {
            k: f - first
            for k, f in wanted.items()
            if first <= f < first + segment["frames"]
        }
        if not here:
            continue
        by_frame = {}
        for key, local in here.items():
            by_frame.setdefault(local, []).append(key)
        path = Path(videos) / f"{segment['seg']}.mp4"
        for local, image in decode(path, by_frame):
            for key in by_frame[local]:
                out[key] = prepare(key, image)
        print(f"  decoded {len(here)} tiles from {segment['seg']}", flush=True)
    return out


def kit_names(video, offset, tracks):
    """``{"A": "light" or "dark", "B": ...}``: each clip letters its kits on its own."""
    boxes = {}
    for track in tracks["tracks"]:
        if track["team"]:
            for frame, box in zip(track["frames"], track["boxes"], strict=True):
                boxes.setdefault(frame, []).append((track["team"], box))
    busy = sorted(boxes, key=lambda f: -len(boxes[f]))
    chosen = []
    for frame in busy:
        if all(abs(frame - other) > 500 for other in chosen):
            chosen.append(frame)
        if len(chosen) == 4:
            break
    values = {}
    for local, image in decode(video, [f - offset for f in chosen]):
        for team, box in boxes[local + offset]:
            x0, y0, x1, y1 = box
            w, h = x1 - x0, y1 - y0
            shirt = image[
                int(y0 + 0.2 * h) : int(y0 + 0.5 * h),
                int(x0 + 0.3 * w) : int(x1 - 0.3 * w),
            ]
            if shirt.size:
                values.setdefault(team, []).append(
                    np.median(cv2.cvtColor(shirt, cv2.COLOR_BGR2GRAY))
                )
    if len(values) < 2:
        return {}
    order = sorted(values, key=lambda t: np.median(values[t]))
    return {order[0]: "dark", order[1]: "light"}


def run_report(restarts, windows, goals, fps):
    counts = {
        f"half_{h}": dict.fromkeys(
            ("kickoff", "penalty", "corner", "goal_kick", "throw_in", "free_kick"), 0
        )
        for h in range(1, len(windows) + 1)
    }
    for r in restarts:
        counts[f"half_{r['evidence']['half']}"][r["type"]] += 1
    kickoffs = [r["frame_restart"] for r in restarts if r["type"] == "kickoff"]
    expected = {}
    for half, (first, _) in enumerate(windows, 1):
        near = [k for k in kickoffs if abs(k - first) <= 15 * fps]
        expected[f"half_{half}_start@{first}"] = near[0] if near else None
    for goal in goals:
        after = [k for k in kickoffs if goal < k <= goal + 150 * fps]
        expected[f"after_goal@{goal}"] = after[0] if after else None
    return {
        "counts_by_type": counts,
        "kickoffs_expected": expected,
        "kickoffs_found": sum(v is not None for v in expected.values()),
        "kickoffs_of": len(expected),
    }


def _decoys(restarts, windows, fps, boxes, count, rng):
    """In-play frames with a seen ball and no restart within 8 s."""
    taken = np.array([r["frame_restart"] for r in restarts])
    pool = []
    for half, (first, last) in enumerate(windows, 1):
        for f in range(first + int(5 * fps), last - int(3 * fps)):
            if boxes[f, 2] - boxes[f, 0] <= 150:
                pool.append((f, half))
    chosen = []
    for i in rng.permutation(len(pool)):
        frame, half = pool[i]
        if len(taken) and np.abs(taken - frame).min() < 8 * fps:
            continue
        if any(abs(frame - f) < 8 * fps for f, _ in chosen):
            continue
        chosen.append((frame, half))
        if len(chosen) == count:
            break
    return chosen


def _crop(boxes, frame, camera, fps):
    """A 4:3 window on the ball's place just before ``frame``, wider when nearer."""
    part = boxes[max(0, frame - int(fps)) : frame + 1]
    part = part[part[:, 2] - part[:, 0] <= 150]
    if not len(part):
        part = boxes[: frame + 1]
        part = part[part[:, 2] - part[:, 0] <= 150][-1:]
    x, y = np.median((part[:, :2] + part[:, 2:]) / 2, axis=0)
    a, b = camera.image_to_world([[x, y], [x + 100, y]])
    metres = np.hypot(*(b - a)) / 100
    width = 1600 if not np.isfinite(metres) else int(np.clip(22 / metres, 1100, 2400))
    height = width * 3 // 4
    left = int(np.clip(x - width / 2, 0, 7680 - width))
    top = int(np.clip(y - height / 2, 0, 2160 - height))
    return left, top, width, height


def _tile(images, columns):
    rows = [np.hstack(images[i : i + columns]) for i in range(0, len(images), columns)]
    return np.vstack(rows)


def _label(image, text):
    for colour, thickness in (((0, 0, 0), 3), ((255, 255, 255), 1)):
        cv2.putText(image, text, (4, 16), 0, 0.5, colour, thickness, cv2.LINE_AA)
    return image


def _save(path, image):
    if not cv2.imwrite(str(path), image, [cv2.IMWRITE_JPEG_QUALITY, 92]):
        raise OSError(f"could not write {path}")


def write_strips(
    out, key_path, restarts, windows, game, videos, boxes, camera, seed=20260531
):
    """Restart, decoy and first-half window images, their item lists and the key."""
    out = Path(out)
    if out.exists():
        shutil.rmtree(out)
    for name in ("candidates", "decoys", "windows", "review"):
        (out / name).mkdir(parents=True)
    fps = float(np.median([s["fps"] for s in game["segments"]]))
    total = game["total_frames"]
    rng = np.random.default_rng(seed)
    items = [(r["frame_restart"], r) for r in restarts]
    items += [
        (f, None) for f, _ in _decoys(restarts, windows, fps, boxes, len(items), rng)
    ]
    items = [items[i] for i in rng.permutation(len(items))]
    strips, wanted, crops = [], {}, {}
    for number, (frame, answer) in enumerate(items, 1):
        name = f"s{number:03d}"
        frames = [
            int(np.clip(frame + round(t * fps), 0, total - 1)) for t in STRIP_OFFSETS
        ]
        crops[name] = _crop(boxes, frame, camera, fps)
        strips.append((name, frames, answer, frame))
        wanted.update({(name, i): f for i, f in enumerate(frames)})

    first, last = windows[0]
    length = int(round(WINDOW_SECONDS * fps))
    spans = []
    for number, start in enumerate(range(first, last + 1, length), 1):
        name = f"w{number:03d}"
        frames = [
            min(last, start + int(round(i * WINDOW_STEP * fps))) for i in range(12)
        ]
        spans.append((name, frames, start, min(last, start + length - 1)))
        wanted.update({(name, i): f for i, f in enumerate(frames)})

    def prepare(key, image):
        name, i = key
        if name.startswith("s"):
            left, top, width, height = crops[name]
            tile = image[top : top + height, left : left + width]
            tile = cv2.resize(tile, (300, 225), interpolation=cv2.INTER_AREA)
            return _label(tile, str(i + 1))
        tile = cv2.resize(image[120:1620], (700, 137), interpolation=cv2.INTER_AREA)
        return _label(tile, f"+{i * WINDOW_STEP:.1f}s")

    tiles = read_frames(videos, game, wanted, prepare)

    lists = {"candidates": [], "decoys": [], "review": [], "windows": []}
    key = {}
    for name, frames, answer, frame in strips:
        folder = "candidates" if answer else "decoys"
        image = _tile([tiles[name, i] for i in range(8)], 4)
        row = {"id": name, "image": f"{name}.jpg", "frames": [frames[0], frames[-1]]}
        for where in (folder, "review"):
            _save(out / where / row["image"], image)
            lists[where].append(row)
        key[name] = {"decoy": answer is None, "frame": frame, "answer": answer}
    for name, frames, start, end in spans:
        row = {"id": name, "image": f"{name}.jpg", "frames": [start, end]}
        _save(
            out / "windows" / row["image"],
            _tile([tiles[name, i] for i in range(12)], 2),
        )
        lists["windows"].append(row)
    for folder, rows in lists.items():
        text = "".join(json.dumps(r) + "\n" for r in rows)
        (out / folder / "items.jsonl").write_text(text, encoding="utf-8")
    Path(key_path).write_text(json.dumps(key, indent=1), encoding="utf-8")
    return {folder: len(rows) for folder, rows in lists.items()}
