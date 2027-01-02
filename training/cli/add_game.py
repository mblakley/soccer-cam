"""Give one recorded game its ``game.json`` and its line in the game registry.

    python -m training.cli.add_game --dir "F:/Heat_2012s/2026.07.11 - vs West Seneca (away)" \
        --team heat --outline OUTLINE.json

Frame counts come from every segment's own timestamps, not from its stated length. ``--outline`` is a
JSON list of ten ``[x, y]`` points in upright picture coordinates, saved as not yet verified. The game
starts excluded and not trainable, with no halves: a person checks the outline at
``/static/field-edit.html``, sets the halves at ``/static/phase-edit.html``, and decides separately
whether the game may be trained on.

A new game is sealed (``training/docs/HOLDOUT-POLICY.md``): nobody looks at it or marks it, so
``--outline`` is refused until the register of game use allows it. The rest is file facts only.

Look at a picture first, once that is allowed: a camera hung upside down does not always say so in the file. If the picture is
upside down and the file has no rotation tag, give ``--rotation -180``. Pictures are not all decoded, so
damage inside a segment is not looked for, and the record has no ``corrupt`` field.

The camera's settings that Soccer-Cam kept with the recordings (``state.json``) go in as
``camera_settings``: one entry for each time they were read, with the segments it goes with.

A game that already has a ``game.json`` or a registry line is refused, never overwritten. The
registry is locked, and copied beside itself, before it is changed.
"""

import argparse
import json
import os
import re
import shutil
from pathlib import Path, PureWindowsPath

from training.data_prep import game_use
from training.data_prep.game_registry import (
    REGISTRY_PATH,
    _detect_video_format,
    _make_game_id,
)
from video_grouper.utils.locking import FileLock
from video_grouper.utils.video_rotation import frame_rotation

SEGMENTED = ("dahua_segments", "reolink_segments")
GAME_ID = re.compile(r"(flash|heat)__\d{4}\.\d{2}\.\d{2}_[A-Za-z0-9_.]+")
NOT_RELEASED = "new game: not released for training"


def measure_segment(path: Path) -> dict:
    """Frame count, size, rate and display rotation of one file. Only its first frame is decoded."""
    import av  # noqa: PLC0415

    with av.open(str(path)) as media:
        stream = media.streams.video[0]
        stamps = [p.pts for p in media.demux(stream) if p.pts is not None]
        if len(stamps) < 2 or len(set(stamps)) != len(stamps):
            raise SystemExit(f"refused: {path.name} has no usable frame timestamps")
        seconds = float((max(stamps) - min(stamps)) * stream.time_base)
        media.seek(0)
        first = next(media.decode(stream), None)
        if first is None:
            raise SystemExit(f"refused: no picture decodes in {path.name}")
        return {
            "seg": path.stem,
            "frames": len(stamps),
            "w": first.width,
            "h": first.height,
            "fps": round((len(stamps) - 1) / seconds, 3),
            "rotation": -180 if frame_rotation(first) else 0,
        }


def read_outline(path: Path) -> list[list[float]]:
    points = json.loads(path.read_text(encoding="utf-8"))
    try:
        outline = [[round(float(x), 1), round(float(y), 1)] for x, y in points]
    except (TypeError, ValueError):
        outline = []
    if len(outline) != 10:
        raise SystemExit(f"refused: {path} is not a list of ten [x, y] points")
    return outline


def read_camera_settings(folder: Path, files: list[Path]) -> list[dict]:
    state = folder / "state.json"
    if not state.is_file():
        return []
    kept = {
        PureWindowsPath(name).stem: (row.get("metadata") or {}).get("camera_settings")
        for name, row in json.loads(state.read_text(encoding="utf-8"))["files"].items()
    }
    reads: list[tuple[dict, list[str]]] = []
    for path in files:
        settings = kept.get(path.stem)
        if not settings:
            continue
        segments = next((segs for known, segs in reads if known == settings), None)
        if segments is None:
            reads.append((settings, segments := []))
        segments.append(path.stem)
    return [{"segments": segments, **settings} for settings, segments in reads]


def build_record(
    folder: Path, team: str, outline, rotation: int | None = None
) -> tuple[dict, list[Path], str]:
    kind, files = _detect_video_format(folder)
    if kind not in SEGMENTED or any(f.parent != folder for f in files):
        raise SystemExit(f"refused: {folder} does not hold the camera's own segments")
    segments, offset = [], 0
    for path in files:
        row = measure_segment(path)
        segments.append(row | {"global_offset": offset})
        offset += row["frames"]
        print(f"{path.name}: {row['frames']} frames at {row['fps']} fps", flush=True)
    kinds = {(s["w"], s["h"], s.pop("rotation")) for s in segments}
    if len(kinds) != 1:
        raise SystemExit(f"refused: segments differ in size or rotation: {kinds}")
    ((width, height, tagged),) = kinds
    if rotation is None:
        rotation = tagged
    elif tagged and rotation != tagged:
        raise SystemExit("refused: --rotation contradicts the file's rotation tag")
    record = {
        "schema_version": 1,
        "game_id": _make_game_id(team, folder.name),
        "team": team,
        "camera": kind.split("_")[0],
        "video_format": kind,
        "video_dir": str(folder),
        "total_frames": offset,
        "segments": segments,
        "name": folder.name,
        "game_type": "outdoor_soccer",
        "trainable": False,
        "exclude": True,
        "exclude_reason": NOT_RELEASED,
        "video_source": "segments",
        "orientation": "upside_down" if rotation else "right_side_up",
        "video_rotation": rotation,
        "game_state": [],
    }
    if settings := read_camera_settings(folder, files):
        record["camera_settings"] = settings
    if outline is not None:
        if any(not (0 <= x <= width and 0 <= y <= height) for x, y in outline):
            raise SystemExit("refused: the field outline leaves the picture")
        record |= {
            "field_polygon": outline,
            "field_polygon_source": "given_unverified",
            "field_polygon_verified": False,
        }
    return record, files, kind


def registry_line(record: dict, files: list[Path], kind: str) -> dict:
    return {
        "game_id": record["game_id"],
        "name": record["name"],
        "team": record["team"],
        "path": record["video_dir"],
        "segments": [f.name for f in files],
        "segment_count": len(files),
        "orientation": record["orientation"],
        "video_source": "segments",
        "video_format": kind,
        "corrected_video": None,
        "needs_flip": False,
        "game_type": record["game_type"],
        "trainable": False,
        "has_tiles": False,
        "has_labels": False,
        "exclude": True,
        "exclude_reason": NOT_RELEASED,
    }


def write_json(path: Path, doc) -> None:
    part = path.with_name(path.name + ".tmp")
    part.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    os.replace(part, path)


def find_known(registry: list[dict], game_id: str, folder: Path) -> bool:
    here = os.path.normcase(os.path.normpath(folder))
    return any(
        g["game_id"] == game_id
        or (g.get("path") and os.path.normcase(os.path.normpath(g["path"])) == here)
        for g in registry
    )


def save(target: Path, registry_path: Path, record: dict, line: dict) -> None:
    """Write both files, or neither."""
    game_id = record["game_id"]
    with FileLock(str(registry_path), timeout=30):
        # read again: measuring takes minutes, and another program may have added a game since
        registry = json.loads(registry_path.read_text(encoding="utf-8"))
        if find_known(registry, game_id, target.parent):
            raise SystemExit(f"refused: {game_id} was added meanwhile")
        backup = registry_path.with_name(f"{registry_path.name}.bak_{game_id}")
        shutil.copy2(registry_path, backup)
        try:
            out = open(target, "x", encoding="utf-8")
        except FileExistsError:
            raise SystemExit(f"refused: {target} was written meanwhile") from None
        try:
            with out:
                json.dump(record, out, indent=2)
            write_json(registry_path, [*registry, line])
        except BaseException:
            target.unlink()
            raise


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dir", type=Path, required=True)
    ap.add_argument("--team", choices=("flash", "heat"), required=True)
    ap.add_argument("--outline", type=Path)
    ap.add_argument("--rotation", type=int, choices=(0, -180))
    ap.add_argument("--registry", type=Path, default=REGISTRY_PATH)
    a = ap.parse_args(argv)
    a.dir = Path(os.path.abspath(a.dir))
    target = a.dir / "game.json"
    game_id = _make_game_id(a.team, a.dir.name)
    if not GAME_ID.fullmatch(game_id):
        raise SystemExit(f"refused: {game_id} does not follow the game naming rule")
    if target.exists():
        raise SystemExit(f"refused: {target} exists")
    registry = json.loads(a.registry.read_text(encoding="utf-8"))
    if find_known(registry, game_id, a.dir):
        raise SystemExit(f"refused: {game_id} or its folder is in the registry")
    if a.outline:
        game_use.require(game_id, "prepare", "outline")
    outline = read_outline(a.outline) if a.outline else None
    record, files, kind = build_record(a.dir, a.team, outline, a.rotation)
    save(target, a.registry, record, registry_line(record, files, kind))
    print(json.dumps({"game_id": game_id, "frames": record["total_frames"]}))


if __name__ == "__main__":
    main()
