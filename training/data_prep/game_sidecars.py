"""Per-game sidecar loaders shared by the ball-research CLIs. The only code that parses
``ball_labels.jsonl`` and labelling-set answers (``training/docs/LABELS.md``).

Every game's video directory holds a ``game.json`` (``segments[].global_offset``, ``game_state``,
``field_polygon``) and optional per-frame JSONL sidecars next to the video. Per-segment frame
indices ``f`` map onto one global decode axis: ``global = segment.global_offset + f``.
"""

from __future__ import annotations

import json
from pathlib import Path

LABELS_FILE = "ball_labels.jsonl"
HUMAN_SRC = "human"
ACTIONS = ("ball", "not_visible", "out_of_play", "obscured")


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


def read_label_rows(jsonl_path) -> list[dict]:
    """Every row of ``ball_labels.jsonl`` in file order (the ``_meta`` header left out).

    The file is append-only, so a writer that crashed can leave one unfinished last line; that
    line is skipped. Any other line that does not parse raises.
    """
    with open(jsonl_path, encoding="utf-8") as fh:
        lines = fh.readlines()
    rows = []
    for number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            if number == len(lines) and not line.endswith("\n"):
                break
            raise ValueError(f"{jsonl_path}: line {number} is not JSON") from None
        if "_meta" not in row:
            rows.append(row)
    return rows


def label_verdicts(
    jsonl_path, *, sources: tuple[str, ...] = (HUMAN_SRC,)
) -> dict[tuple[str, int], dict]:
    """``{(seg, f): row}``: the current verdict of every labelled frame. This is the one way to read
    ``ball_labels.jsonl`` (``training/docs/LABELS.md``).

    Only rows whose ``src`` is in ``sources`` count: a person's answers unless the caller names
    other sources. A row without ``src`` never counts. Of the rows that count, the last one in the
    file wins, whatever its ``a``: a later "not visible" removes an earlier ball. A ball row
    without a position is not a verdict.
    """
    if isinstance(sources, str) or not sources:
        raise ValueError("sources must be a non-empty tuple of src names")
    verdicts: dict[tuple[str, int], dict] = {}
    for row in read_label_rows(jsonl_path):
        if row.get("src") not in sources or row.get("seg") is None:
            continue
        if row.get("a") == "ball" and row.get("p") is None:
            continue
        verdicts[(row["seg"], int(row["f"]))] = row
    return verdicts


def load_human_labels(
    jsonl_path,
    offsets: dict[str, int],
    *,
    ranges: list[tuple[int, int]] | None = None,
    sources: tuple[str, ...] = (HUMAN_SRC,),
) -> tuple[dict[int, tuple[float, float]], set[int]]:
    """:func:`label_verdicts` on the global frame axis:
    ``({global_frame: (x, y)} balls, {global_frame} not_visible)``.

    ``not_visible`` holds the frames whose current verdict is ``not_visible`` or ``out_of_play``;
    a frame whose current verdict is ``obscured`` is in neither. ``ranges`` (from
    :func:`active_play_ranges`) keeps only the frames inside them.
    """
    balls: dict[int, tuple[float, float]] = {}
    novis: set[int] = set()
    for (seg, f), row in label_verdicts(jsonl_path, sources=sources).items():
        if seg not in offsets:
            continue
        g = offsets[seg] + f
        if ranges is not None and not any(lo <= g <= hi for lo, hi in ranges):
            continue
        if row.get("a") == "ball":
            balls[g] = (float(row["p"][0]), float(row["p"][1]))
        elif row.get("a") in ("not_visible", "out_of_play"):
            novis.add(g)
    return balls, novis


def load_human_ball_sizes(jsonl_path, offsets: dict[str, int]) -> dict[int, float]:
    """``{global_frame: diameter_px}`` for the frames whose current human verdict is a ball whose size
    the person drew (``size_source == "human"``). Frames without it have no human size: a builder that
    synthesizes a box must use this value when present and only synthesize otherwise."""
    return {
        offsets[seg] + f: float(row["d_px"])
        for (seg, f), row in label_verdicts(jsonl_path).items()
        if seg in offsets
        and row.get("a") == "ball"
        and row.get("size_source") == "human"
        and row.get("d_px")
    }


def append_label_rows(jsonl_path, rows: list[dict], *, game_id: str) -> None:
    """Append rows to ``ball_labels.jsonl``; existing bytes are never changed. Refuses the whole
    batch if a row lacks ``src``, ``seg``, ``f`` or a known ``a``, or is a ball without ``p``.
    A new file starts with the ``_meta`` header for ``game_id``."""
    for row in rows:
        if not isinstance(row.get("src"), str) or not row["src"].strip():
            raise ValueError(f"label row without src: {row}")
        if not row.get("seg") or row.get("f") is None or row.get("a") not in ACTIONS:
            raise ValueError(f"label row needs seg, f and a in {ACTIONS}: {row}")
        if row["a"] == "ball" and row.get("p") is None:
            raise ValueError(f"ball row without p: {row}")
    if not rows:
        return
    path = Path(jsonl_path)
    old = path.read_bytes() if path.exists() else b""
    if not old:
        meta = {
            "schema": "ball_labels/1",
            "game_id": game_id,
            "units": "source_px",
            "coord": "p=[x,y]",
            "actions": list(ACTIONS),
        }
        lead = json.dumps({"_meta": meta}) + "\n"
    else:
        lead = "" if old.endswith(b"\n") else "\n"
        if lead:
            # an unfinished last line would corrupt the first appended row
            try:
                json.loads(old.rsplit(b"\n", 1)[-1])
            except json.JSONDecodeError:
                raise ValueError(
                    f"{path}: last line is unfinished; repair it first"
                ) from None
    with open(path, "a", encoding="utf-8", newline="\n") as fh:
        fh.write(lead + "".join(json.dumps(r) + "\n" for r in rows))


def read_set_answers(
    labels_path, *, sources: tuple[str, ...] | None = (HUMAN_SRC,)
) -> list[dict]:
    """The answers of one labelling set (``<set>/labels.json``, or the labelling server's reply that
    holds the same list under ``labels``), filtered by each answer's ``source``. A person's answers
    only, unless the caller names other sources. ``sources=None`` returns every answer and is for
    the merge command, which checks the source of each.

    A set is an inbox: the labels other tools use are in the game file (:func:`label_verdicts`).
    """
    doc = json.loads(Path(labels_path).read_text(encoding="utf-8-sig"))
    answers = doc["labels"] if isinstance(doc, dict) else doc
    if sources is None:
        return list(answers)
    if isinstance(sources, str) or not sources:
        raise ValueError("sources must be a non-empty tuple of source names")
    return [a for a in answers if a.get("source") in sources]


def set_ball_positions(labels_path) -> dict[int, tuple[float, float]]:
    """``{frame_idx: (x, y)}``: the balls a person placed in one labelling set, on the set's own
    frame numbering."""
    return {
        int(a["frame_idx"]): (float(a["x"]), float(a["y"]))
        for a in read_set_answers(labels_path)
        if a.get("action") == "ball"
        and a.get("x") is not None
        and a.get("y") is not None
    }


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
    # what the manifest states comes first: a set can name a segment as its clip and still number
    # its frames on the game's axis
    if "global_offset" in str(manifest.get("frame_basis") or ""):
        return "game"
    if any(s["seg"] == stem for s in segments):
        return "segment"
    if stem == "combined":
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
    if not src or not src.strip():
        raise ValueError(f"{set_name}: rows need a src")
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
