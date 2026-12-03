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
