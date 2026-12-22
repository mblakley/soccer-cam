"""Per-game sidecar loaders shared by the ball-research CLIs. The only code that parses
``ball_labels.jsonl`` and labelling-set answers (``training/docs/LABELS.md``).

Every game's video directory holds a ``game.json`` (``segments[].global_offset``, ``game_state``,
``field_polygon``) and optional per-frame JSONL sidecars next to the video. Per-segment frame
indices ``f`` map onto one global decode axis: ``global = segment.global_offset + f``.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

LABELS_FILE = "ball_labels.jsonl"
WIND_FILE = "wind_ratings.jsonl"
HUMAN_SRC = "human"
ACTIONS = ("ball", "not_visible", "out_of_play", "obscured")
FAR_LABEL_DIR = Path("D:/training_data/far_label")
REGISTRY = Path("F:/training_data/game_registry.json")
#: Sets answered before the labelling server recorded ``source``, with the last day of their
#: answers. The labelling server then wrote no ``source``, but stamped every save with
#: ``submitted_at``, which nothing else writes. Add a set only on that proof.
UNSOURCED_HUMAN_SETS = {"irondequoit": "2026-06-15"}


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


KNOWN_WRONG = Path(__file__).with_name("known_wrong_rows.json")


def known_wrong_rows() -> dict[str, dict]:
    """``{name: {"date", "reason", "rows": [{"game_id", "seg", "f", "ts", "a"}]}}``: the committed
    list of rows in the game files that are known to be wrong."""
    return json.loads(KNOWN_WRONG.read_text(encoding="utf-8"))


def _excluded_rows(include) -> set[tuple]:
    listed = known_wrong_rows()
    if isinstance(include, str) or set(include) - set(listed):
        raise ValueError(f"include_known_wrong takes names from {sorted(listed)}")
    return {
        (r["seg"], r["f"], r["ts"], r["a"])
        for name, group in listed.items()
        if name not in include
        for r in group["rows"]
    }


def label_verdicts(
    jsonl_path,
    *,
    sources: tuple[str, ...] = (HUMAN_SRC,),
    holdout: HoldOut | None = None,
    game_id: str | None = None,
    include_known_wrong: tuple[str, ...] = (),
) -> dict[tuple[str, int], dict]:
    """``{(seg, f): row}``: the current verdict of every labelled frame. This is the one way to read
    ``ball_labels.jsonl`` (``training/docs/LABELS.md``).

    Only rows whose ``src`` is in ``sources`` count: a person's answers unless the caller names
    other sources. A row without ``src`` never counts. Of the rows that count, the last one in the
    file wins, whatever its ``a``: a later "not visible" removes an earlier ball. A ball row
    without a position is not a verdict.

    ``holdout`` (from :func:`load_holdout`) leaves frames out entirely. A frame is out when any of
    its rows, superseded or from another source included, carries a held-out set, when a held-out
    set judged it, or when its game is held out. ``game_id`` defaults to the one in ``game.json``
    beside the file.
    """
    if isinstance(sources, str) or not sources:
        raise ValueError("sources must be a non-empty tuple of src names")
    excluded = _excluded_rows(include_known_wrong)
    rows = read_label_rows(jsonl_path)
    held: set[tuple[str, int]] = set()
    if holdout:
        gid = game_id or _game_id_beside(jsonl_path)
        if gid in holdout.games:
            return {}
        held = set(holdout.frames.get(gid, ()))
        held |= _frames_of_sets(rows, holdout.sets)
    verdicts: dict[tuple[str, int], dict] = {}
    for row in rows:
        if row.get("src") not in sources or row.get("seg") is None:
            continue
        if row.get("a") == "ball" and row.get("p") is None:
            continue
        key = (row["seg"], int(row["f"]))
        # a row corrected in place since (label_fix) is no longer the wrong one
        wrong = (*key, row.get("ts"), row.get("a")) in excluded
        if wrong and not row.get("label_fix"):
            continue
        if key not in held:
            verdicts[key] = row
    return verdicts


def load_human_labels(
    jsonl_path,
    offsets: dict[str, int],
    *,
    ranges: list[tuple[int, int]] | None = None,
    sources: tuple[str, ...] = (HUMAN_SRC,),
    holdout: HoldOut | None = None,
    game_id: str | None = None,
    include_known_wrong: tuple[str, ...] = (),
) -> tuple[dict[int, tuple[float, float]], set[int]]:
    """:func:`label_verdicts` on the global frame axis:
    ``({global_frame: (x, y)} balls, {global_frame} not_visible)``.

    ``not_visible`` holds the frames whose current verdict is ``not_visible`` or ``out_of_play``;
    a frame whose current verdict is ``obscured`` is in neither. ``ranges`` (from
    :func:`active_play_ranges`) keeps only the frames inside them.
    """
    balls: dict[int, tuple[float, float]] = {}
    novis: set[int] = set()
    verdicts = label_verdicts(
        jsonl_path,
        sources=sources,
        holdout=holdout,
        game_id=game_id,
        include_known_wrong=include_known_wrong,
    )
    for (seg, f), row in verdicts.items():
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


def load_human_ball_sizes(
    jsonl_path,
    offsets: dict[str, int],
    *,
    holdout: HoldOut | None = None,
    game_id: str | None = None,
    include_known_wrong: tuple[str, ...] = (),
) -> dict[int, float]:
    """``{global_frame: diameter_px}`` for the frames whose current human verdict is a ball whose size
    the person drew (``size_source == "human"``). Frames without it have no human size: a builder that
    synthesizes a box must use this value when present and only synthesize otherwise."""
    return {
        offsets[seg] + f: float(row["d_px"])
        for (seg, f), row in label_verdicts(
            jsonl_path,
            holdout=holdout,
            game_id=game_id,
            include_known_wrong=include_known_wrong,
        ).items()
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


def answer_source(set_name: str, answer: dict) -> str | None:
    """Who gave a labelling-set answer: its ``source``; ``human`` for a stamped answer of a set in
    :data:`UNSOURCED_HUMAN_SETS`; otherwise ``None`` (unknown, so never counted as a person's)."""
    source = answer.get("source")
    if isinstance(source, str) and source.strip():
        return source
    stamped = str(answer.get("submitted_at") or "")[:10]
    last_day = UNSOURCED_HUMAN_SETS.get(set_name)
    if source is None and last_day and stamped and stamped <= last_day:
        return HUMAN_SRC
    return None


def read_set_answers(
    labels_path, *, sources: tuple[str, ...] | None = (HUMAN_SRC,)
) -> list[dict]:
    """The answers of one labelling set (``<set>/labels.json``, or the labelling server's reply that
    holds the same list under ``labels``), filtered by :func:`answer_source`. A person's answers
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
    name = (doc.get("set") if isinstance(doc, dict) else None) or Path(
        labels_path
    ).parent.name
    return [a for a in answers if answer_source(name, a) in sources]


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

    Rows are ``{"seg", "f", "a", "src", "set", "ts"}`` plus, for a ``ball`` or ``obscured`` verdict,
    ``"p": [x, y]`` (required for a ball) and ``"d_px"`` + ``"size_source": "human"`` when the person
    drew the diameter; ``"distractors"`` (look-alike objects) and ``"copied_from"`` are kept as given.

    Every ``frame_idx`` is read in this set's numbering. A copied answer (``copied_from``) is
    numbered by the set it came from: place it with :func:`copy_origin`.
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
        if label["action"] in ("ball", "obscured"):
            placed = label.get("x") is not None and label.get("y") is not None
            if not placed and label["action"] == "ball":
                raise ValueError(
                    f"{set_name}: ball verdict at frame {index} has no position"
                )
            if placed:
                row["p"] = [float(label["x"]), float(label["y"])]
            if label.get("size_source") == "human" and label.get("d_px"):
                # the person drew the ball's diameter (source px); synthesized sizes must yield to it
                row["d_px"] = float(label["d_px"])
                row["size_source"] = "human"
        for key in ("distractors", "copied_from"):
            if label.get(key):
                row[key] = label[key]
        rows.append(row)
    return rows


def find_game(manifest: dict, registry: list[dict]) -> dict:
    """The registry entry of a labelling set's game: by the manifest's ``game_id``, else by the
    game folder (the last two folders) its ``clip`` path names. Raises ``ValueError`` otherwise."""

    def parts(path: str) -> list[str]:
        return [p.lower() for p in path.replace("\\", "/").split("/") if p]

    gid = manifest.get("game_id")
    if gid:
        found = [g for g in registry if g["game_id"] == gid]
    else:
        clip = parts(str(manifest.get("clip") or ""))
        folders = [
            clip[-3:-1],
            clip[-2:],
        ]  # clip is a file in the folder, or the folder
        found = [g for g in registry if parts(g.get("path") or "")[-2:] in folders]
    if len(found) != 1:
        raise ValueError(
            f"cannot tell its game (game_id {gid!r}, clip {manifest.get('clip')!r})"
        )
    return found[0]


#: A copied answer is the same saved answer: these must all equal the original's.
COPY_KEYS = ("action", "x", "y", "submitted_at", "d_px")


def copy_origin(
    set_dir, answer: dict, registry: list[dict], *, on_read=None
) -> tuple[str, dict, list[str]]:
    """``(game_id, row, sets)`` of a copied answer: the ORIGINAL answer as a row, placed by its
    set's numbering, following ``copied_from``, and the names of the sets passed through. The
    original is the answer with the same :data:`COPY_KEYS` (its ``frame_idx`` may differ). Raises
    ``ValueError`` when that cannot be verified. ``on_read(path)`` sees each file before it is read."""
    set_dir = Path(set_dir)
    note = on_read or (lambda path: None)
    current, chain = answer, []
    while current.get("copied_from"):
        name = current["copied_from"]
        if not isinstance(name, str) or name in (*chain, set_dir.name):
            raise ValueError(f"copied_from {name!r} does not lead to an original")
        source = set_dir.parent / name
        note(source / "labels.json")
        try:
            answers = read_set_answers(source / "labels.json", sources=None)
        except OSError as e:
            raise ValueError(f"original set {name} cannot be read: {e}") from e
        found = [
            a for a in answers if all(a.get(k) == current.get(k) for k in COPY_KEYS)
        ]
        if len(found) != 1:
            raise ValueError(f"set {name} holds {len(found)} answers matching the copy")
        current = found[0]
        chain.append(name)
    if not chain:
        raise ValueError("not a copied answer")
    source = set_dir.parent / chain[-1]
    note(source / "manifest.json")
    try:
        manifest = json.loads(
            (source / "manifest.json").read_text(encoding="utf-8-sig")
        )
        game = find_game(manifest, registry)
        game_json = Path(game["path"]) / "game.json"
        note(game_json)
        segments = json.loads(game_json.read_text(encoding="utf-8", errors="ignore"))[
            "segments"
        ]
        src = answer_source(chain[-1], current)
        row = review_set_rows(
            [current], manifest, segments, set_name=chain[-1], src=src
        )[0]
    except (OSError, KeyError, ValueError) as e:
        raise ValueError(f"original set {chain[-1]} cannot be placed: {e}") from e
    return game["game_id"], row, chain


# ---------------------------------------------------------------- hold-outs


@dataclass(frozen=True)
class HoldOut:
    """What one experiment keeps out of training. Build it with :func:`load_holdout`, which
    checks the names; an empty one holds nothing out."""

    sets: frozenset[str] = frozenset()
    games: frozenset[str] = frozenset()
    #: ``{game_id: {(seg, f)}}``: frames a held-out set judged, whatever rows they ended up with
    frames: dict = field(default_factory=dict)
    file: str | None = None
    sha256: str | None = None

    def __bool__(self) -> bool:
        return bool(self.sets or self.games)

    def record(self) -> dict:
        """What a run's output manifest stores."""
        return {
            "file": self.file,
            "sha256": self.sha256,
            "sets": sorted(self.sets),
            "games": sorted(self.games),
        }


def _game_id_beside(jsonl_path) -> str:
    game_json = Path(jsonl_path).parent / "game.json"
    if not game_json.exists():
        raise ValueError(
            f"{jsonl_path}: a hold-out needs game_id or game.json beside it"
        )
    return json.loads(game_json.read_text(encoding="utf-8", errors="ignore"))["game_id"]


def _frames_of_sets(rows: list[dict], sets) -> set[tuple[str, int]]:
    return {
        (r["seg"], int(r["f"]))
        for r in rows
        if (r.get("set") in sets or r.get("added_by") in sets)
        and r.get("seg") is not None
    }


def _set_frames(set_dir: Path, registry: list[dict]) -> dict[int, set]:
    """``{frame_idx: {(game_id, seg, f)}}`` for the frames a set has answers on: where the set's
    own numbering puts each, and for a copied answer also where its original does."""
    manifest = json.loads((set_dir / "manifest.json").read_text(encoding="utf-8-sig"))
    game = find_game(manifest, registry)
    game_json = Path(game["path"]) / "game.json"
    segments = json.loads(game_json.read_text(encoding="utf-8", errors="ignore"))[
        "segments"
    ]
    answers = read_set_answers(set_dir / "labels.json", sources=None)
    rows = review_set_rows(
        [{"frame_idx": a["frame_idx"], "action": "none"} for a in answers],
        manifest,
        segments,
        set_name=set_dir.name,
    )
    where: dict[int, set] = {}
    for answer, row in zip(answers, rows, strict=True):
        keys = where.setdefault(int(answer["frame_idx"]), set())
        keys.add((game["game_id"], row["seg"], row["f"]))
        if answer.get("copied_from"):
            try:
                game_id, at, _ = copy_origin(set_dir, answer, registry)
                keys.add((game_id, at["seg"], at["f"]))
            except ValueError:
                pass  # no original to place it by: the set's own numbering is all there is
    return where


def _answered(set_dir: Path) -> int | None:
    """How many frames a set has a verdict on, or ``None`` when its labels cannot be read."""
    try:
        answers = read_set_answers(set_dir / "labels.json", sources=None)
    except FileNotFoundError:
        return 0
    except (OSError, ValueError):
        return None
    return len({a.get("frame_idx") for a in answers if a.get("action") != "none"})


def load_holdout(
    path, *, registry_path=REGISTRY, far_label_dir=FAR_LABEL_DIR
) -> HoldOut:
    """An experiment's committed hold-out file: ``{"sets": [...], "games": [...]}``, both lists
    given even when empty. An unknown set or game name raises, and so does a held set whose frames
    cannot all be placed. The registry and the labelling sets are read only when something is held
    out."""
    raw = Path(path).read_bytes()
    doc = json.loads(raw)
    for key in ("sets", "games"):
        if not isinstance(doc.get(key), list):
            raise ValueError(f"{path}: needs a list under {key!r} (it may be empty)")
    unknown_keys = set(doc) - {"sets", "games", "note"}
    if unknown_keys:
        raise ValueError(f"{path}: unknown keys {sorted(unknown_keys)}")
    sets, games = frozenset(doc["sets"]), frozenset(doc["games"])
    base = {"file": str(path), "sha256": hashlib.sha256(raw).hexdigest()}
    if not sets and not games:
        return HoldOut(**base)

    registry = json.loads(Path(registry_path).read_text(encoding="utf-8-sig"))
    unknown = games - {g["game_id"] for g in registry}
    if unknown:
        raise ValueError(f"{path}: unknown games {sorted(unknown)}")
    frames: dict[str, set] = {}
    seen: set[str] = set()
    placed: set[str] = set()
    filed: dict[str, set] = {}
    if sets:
        far = Path(far_label_dir)
        if not far.is_dir():
            raise ValueError(f"{path}: no labelling-set directory at {far}")
        for game in registry:
            labels = Path(game.get("path") or "") / LABELS_FILE
            if not game.get("path") or not labels.exists():
                continue
            rows = read_label_rows(labels)
            seen |= {r["set"] for r in rows if r.get("set")}
            held = _frames_of_sets(rows, sets)
            if held:
                frames.setdefault(game["game_id"], set()).update(held)
            for r in rows:
                if r.get("set") in sets and r.get("seg") is not None:
                    at = filed.setdefault(r["set"], set())
                    at.add((game["game_id"], r["seg"], r["f"]))
        folders = {d.name for d in far.iterdir() if d.is_dir()}
        unknown = sets - seen - folders
        if unknown:
            raise ValueError(f"{path}: unknown sets {sorted(unknown)}")
        for name in sorted(sets & folders):
            try:
                where = _set_frames(far / name, registry)
            except (OSError, KeyError, ValueError):
                continue  # placed by its rows only if they cover every answer
            for keys in where.values():
                for game_id, seg, f in keys:
                    frames.setdefault(game_id, set()).add((seg, f))
            placed.add(name)
    for name, at in filed.items():
        answered = _answered(Path(far_label_dir) / name)
        if answered is not None and len(at) >= answered:
            placed.add(name)
    if sets - placed:
        raise ValueError(
            f"{path}: held-out sets {sorted(sets - placed)} cannot be placed: "
            "merge them, or hold out their games"
        )
    return HoldOut(
        sets=sets,
        games=games,
        frames={k: frozenset(v) for k, v in frames.items()},
        **base,
    )


def held_set_frames(
    set_dir, holdout: HoldOut, *, registry_path=REGISTRY
) -> set[int] | None:
    """For tools that train on a set's own frames: the ``frame_idx`` values to leave out of this
    set, or ``None`` to leave out the whole set (it or its game is held out). Raises when a
    hold-out is given and the set's frames cannot be checked against it."""
    set_dir = Path(set_dir)
    if not holdout:
        return set()
    if set_dir.name in holdout.sets:
        return None
    registry = json.loads(Path(registry_path).read_text(encoding="utf-8-sig"))
    manifest = json.loads((set_dir / "manifest.json").read_text(encoding="utf-8-sig"))
    try:
        game = find_game(manifest, registry)
        if game["game_id"] in holdout.games:
            return None
        copies = any(
            answer.get("copied_from")
            for answer in read_set_answers(set_dir / "labels.json", sources=None)
        )
        if not copies and not holdout.frames.get(game["game_id"]):
            return set()
        where = _set_frames(set_dir, registry)
    except (OSError, KeyError, ValueError) as e:
        raise ValueError(
            f"{set_dir.name}: cannot check it against the hold-out ({e}); "
            "add it to the hold-out's sets"
        ) from e
    return {
        index
        for index, keys in where.items()
        if any(
            g in holdout.games or (s, f) in holdout.frames.get(g, ())
            for g, s, f in keys
        )
    }


def held_global_frames(
    holdout: HoldOut, game_id: str, segments: list[dict]
) -> set[int]:
    """One game's held frames on its global frame axis, for tools that train by frame number."""
    offsets = {s["seg"]: int(s["global_offset"]) for s in segments}
    return {
        offsets[seg] + f for seg, f in holdout.frames.get(game_id, ()) if seg in offsets
    }


def append_wind_rating(game_dir, record: dict, *, game_id: str) -> None:
    """Append one versioned wind-rating record to ``<game dir>/wind_ratings.jsonl`` (never
    rewrites existing bytes). A record needs ``method``, ``version``, ``class`` and ``date``; a game
    with no audio is recorded with ``class`` ``no_audio`` so the absence is on file. A better method
    or version is a new line; ``read_wind_rating`` returns the newest."""
    for key in ("method", "version", "class", "date"):
        if record.get(key) in (None, ""):
            raise ValueError(f"wind rating needs {key}: {record}")
    path = Path(game_dir) / WIND_FILE
    old = path.read_bytes() if path.exists() else b""
    if not old:
        meta = {"schema": "wind_ratings/1", "game_id": game_id}
        lead = json.dumps({"_meta": meta}) + "\n"
    else:
        lead = "" if old.endswith(b"\n") else "\n"
        if lead:
            try:
                json.loads(old.rsplit(b"\n", 1)[-1])
            except json.JSONDecodeError:
                raise ValueError(
                    f"{path}: last line is unfinished; repair it first"
                ) from None
    with open(path, "a", encoding="utf-8", newline="\n") as fh:
        fh.write(lead + json.dumps(record) + "\n")


def read_wind_ratings(game_dir) -> list[dict]:
    """Every wind-rating record of a game, oldest first; ``[]`` when there is no sidecar."""
    path = Path(game_dir) / WIND_FILE
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            if "_meta" not in row:
                rows.append(row)
    return rows


def read_wind_rating(game_dir, method: str | None = None) -> dict | None:
    """The newest wind-rating record of a game (of ``method`` when given): highest ``version``, then
    latest ``date``, then the last line. ``None`` when the game was never rated. The one reader for
    the hare builder and every other tool; ``class`` is ``calm`` / ``breezy`` / ``windy`` /
    ``no_audio`` (see ``training/docs/LABELS.md``)."""
    rows = [r for r in read_wind_ratings(game_dir) if method in (None, r.get("method"))]
    if not rows:
        return None
    best = max(
        enumerate(rows),
        key=lambda ir: (
            int(ir[1].get("version", 0)),
            str(ir[1].get("date", "")),
            ir[0],
        ),
    )
    return best[1]
