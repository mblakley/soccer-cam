"""Per-game sidecar loaders shared by the ball-research CLIs.

Every game's video directory holds a ``game.json`` (``segments[].global_offset``, ``game_state``,
``field_polygon``) and optional per-frame JSONL sidecars next to the video. Per-segment frame
indices ``f`` map onto one global decode axis: ``global = segment.global_offset + f``.
"""

from __future__ import annotations

import json


def seg_offsets(segments: list[dict]) -> dict[str, int]:
    """``{segment_name: global_offset}`` from ``game.json`` ``segments`` (global = offset + f)."""
    return {s["seg"]: int(s["global_offset"]) for s in segments}


def active_play_ranges(segments, game_state) -> list[tuple[int, int]]:
    """Global-frame ``[(lo, hi), ...]`` for the actual halves (``first_half``/``second_half``) from
    ``game.json`` ``game_state``. Used to drop warm-up / halftime / pre- & post-game frames, where
    there is no single game ball to follow. Returns ``[]`` when no phases are known (caller then
    keeps all frames).
    """
    offs = seg_offsets(segments)
    out: list[tuple[int, int]] = []
    for ph in game_state or []:
        if ph.get("phase") in ("first_half", "second_half"):
            s, e = ph.get("start"), ph.get("end")
            if s and e and s[0] in offs and e[0] in offs:
                out.append((offs[s[0]] + int(s[1]), offs[e[0]] + int(e[1])))
    return out


def load_human_labels(
    jsonl_path, offsets: dict[str, int]
) -> tuple[dict[int, tuple[float, float]], set[int]]:
    """Parse ``ball_labels.jsonl`` into ``({global_frame: (x, y)} balls, {global_frame} not_visible)``.

    ``a == "ball"`` with a point ``p`` is a positive ball label; ``a in {not_visible,
    out_of_play}`` marks a frame with no findable ball.
    """
    balls: dict[int, tuple[float, float]] = {}
    novis: set[int] = set()
    with open(jsonl_path) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                o = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "_meta" in o or o.get("seg") not in offsets:
                continue
            g = offsets[o["seg"]] + int(o["f"])
            a = o.get("a")
            if a == "ball" and o.get("p") is not None:
                balls[g] = (float(o["p"][0]), float(o["p"][1]))
            elif a in ("not_visible", "out_of_play"):
                novis.add(g)
    return balls, novis


def load_human_ball_sizes(jsonl_path, offsets: dict[str, int]) -> dict[int, float]:
    """``{global_frame: diameter_px}`` for ball rows of ``ball_labels.jsonl`` whose size the person drew
    (``size_source == "human"``). Frames without it have no human size: a builder that synthesizes a
    box must use this value when present and only synthesize otherwise."""
    sizes: dict[int, float] = {}
    with open(jsonl_path) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                o = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "_meta" in o or o.get("seg") not in offsets:
                continue
            if (
                o.get("a") == "ball"
                and o.get("size_source") == "human"
                and o.get("d_px")
            ):
                sizes[offsets[o["seg"]] + int(o["f"])] = float(o["d_px"])
    return sizes


def locate_frame(segments: list[dict], global_frame: int) -> tuple[str, int]:
    """``(seg, f)`` of a global frame: the segment whose ``[global_offset, global_offset + frames)``
    holds it. Raises ``ValueError`` for a frame outside the game."""
    for s in segments:
        start = int(s["global_offset"])
        if start <= global_frame < start + int(s["frames"]):
            return s["seg"], global_frame - start
    raise ValueError(f"frame {global_frame} is outside the game's segments")


def _clip_stem(manifest: dict) -> str:
    name = (
        str(manifest.get("clip") or "")
        .replace("\\", "/")
        .rstrip("/")
        .rsplit("/", 1)[-1]
    )
    return name[:-4] if name.lower().endswith(".mp4") else name


def review_set_frame_basis(manifest: dict, segments: list[dict]) -> str:
    """How a review set numbers its frames, from the set's own manifest:

    - ``"segment"``: the set was cut from one segment's clip; ``frame_idx`` is that segment's ``f``;
    - ``"game"``: ``frame_idx`` is the game's global frame (the manifest says so in ``frame_basis``,
      or the clip is the game's ``combined.mp4``, which is the segments joined end to end);
    - ``"other"``: the set was cut from another recording (for example a start-trimmed copy). Its
      frame numbers mean nothing on the game's axis without a measured offset.
    """
    stem = _clip_stem(manifest)
    if any(s["seg"] == stem for s in segments):
        return "segment"
    if "global_offset" in str(manifest.get("frame_basis") or "") or stem == "combined":
        return "game"
    return "other"


def review_set_rows(
    labels: list[dict],
    manifest: dict,
    segments: list[dict],
    *,
    set_name: str,
    src: str = "human",
    offset: int | None = None,
) -> list[dict]:
    """``ball_labels.jsonl`` rows for a review set's verdicts, each at the frame the person judged.

    The frame comes from the set's bookkeeping, never from matching video: a seek-and-compare
    measurement of the offset wrote every row of the first consolidation one or two frames late
    (DECISIONS 2026-12-09). ``frame_idx`` maps as :func:`review_set_frame_basis` says. A manifest
    frame that carries its own ``seg`` and ``f`` must agree with that mapping. A set on another
    recording needs ``offset`` (game frame = ``frame_idx + offset``), measured by the caller and
    checked on decoded frames; without it this refuses, and ``offset`` is refused for a set whose
    basis is already known.

    Rows are ``{"seg", "f", "a", "src", "set", "ts"}`` plus ``"p": [x, y]`` for a ball verdict, and
    ``"d_px"`` + ``"size_source": "human"`` when the person drew the ball's diameter.
    """
    basis = review_set_frame_basis(manifest, segments)
    if basis == "other" and offset is None:
        raise ValueError(
            f"{set_name}: cut from another recording; a measured frame offset is required"
        )
    if basis != "other" and offset is not None:
        raise ValueError(
            f"{set_name}: its frame basis is known ({basis}); no offset applies"
        )
    named = {
        int(e["frame_idx"]): (e["seg"], int(e["f"]))
        for e in manifest.get("frames") or []
        if e.get("seg") is not None and e.get("f") is not None
    }
    by_seg = {s["seg"]: s for s in segments}
    rows = []
    for label in labels:
        index = int(label["frame_idx"])
        if basis == "segment":
            seg, f = _clip_stem(manifest), index
            if not 0 <= f < int(by_seg[seg]["frames"]):
                raise ValueError(f"{set_name}: frame {index} is outside segment {seg}")
        else:
            seg, f = locate_frame(segments, index + (offset or 0))
        if index in named and named[index] != (seg, f):
            raise ValueError(
                f"{set_name}: frame {index} maps to {(seg, f)} but its manifest names {named[index]}"
            )
        row = {
            "seg": seg,
            "f": f,
            "a": label["action"],
            "src": src,
            "set": set_name,
            "ts": label.get("submitted_at"),
        }
        if label["action"] == "ball":
            if label.get("x") is None or label.get("y") is None:
                raise ValueError(
                    f"{set_name}: ball verdict at frame {index} has no position"
                )
            row["p"] = [float(label["x"]), float(label["y"])]
            if label.get("size_source") == "human" and label.get("d_px"):
                # the person drew the ball's diameter (source px); synthesized sizes must yield to it
                row["d_px"] = float(label["d_px"])
                row["size_source"] = "human"
        rows.append(row)
    return rows
