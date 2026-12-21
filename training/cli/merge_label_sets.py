"""Append labelling-set answers to the game files (``training/docs/LABELS.md``).

A labelling set's answers land in ``<far-label dir>/<set>/labels.json``. Tools read labels from each
game's ``ball_labels.jsonl``, so a set counts only once its answers are appended there.

    python -m training.cli.merge_label_sets --all                  # dry run: what would be appended
    python -m training.cli.merge_label_sets --set NAME --write     # append, back up, write a receipt
    python -m training.cli.merge_label_sets --status               # sets not merged, or changed since

Only missing rows are appended. An answer that disagrees with the game file's current verdict from
the same source, or with another set being merged, is listed and not written. A set is refused as a
whole when its frames cannot be placed from its own bookkeeping (``review_set_rows``) or an answer
lacks what a row needs. Exit status 1 when anything was refused or conflicts.
"""

import argparse
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

from training.data_prep.game_sidecars import (
    LABELS_FILE,
    append_label_rows,
    label_verdicts,
    read_label_rows,
    read_set_answers,
    review_set_frame_basis,
    review_set_rows,
)

FAR_LABEL_DIR = Path("D:/training_data/far_label")
REGISTRY = Path("F:/training_data/game_registry.json")
RECEIPT = "MERGED.json"
POSITION_TOLERANCE_PX = 0.5


class Refused(Exception):
    """A set that cannot be merged, with the reason."""


def sha256_of(path: Path) -> str | None:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None


def _parts(path: str) -> list[str]:
    return [p.lower() for p in path.replace("\\", "/").split("/") if p]


def find_game(manifest: dict, registry: list[dict]) -> dict:
    """The registry entry of a set's game: by the manifest's ``game_id``, else by the game folder
    (the last two folders) its ``clip`` path names."""
    gid = manifest.get("game_id")
    if gid:
        found = [g for g in registry if g["game_id"] == gid]
    else:
        clip = _parts(str(manifest.get("clip") or ""))
        folders = [
            clip[-3:-1],
            clip[-2:],
        ]  # clip is a file in the folder, or the folder
        found = [g for g in registry if _parts(g.get("path") or "")[-2:] in folders]
    if len(found) != 1:
        raise Refused(
            f"cannot tell its game (game_id {gid!r}, clip {manifest.get('clip')!r})"
        )
    return found[0]


def set_rows(
    set_dir: Path, registry: list[dict], include_evaluation: bool = False
) -> tuple[dict, Path, list[dict]]:
    """``(registry entry, game dir, rows)`` for one set, or :class:`Refused`."""
    try:
        manifest = json.loads(
            (set_dir / "manifest.json").read_text(encoding="utf-8-sig")
        )
        answers = read_set_answers(set_dir / "labels.json", sources=None)
    except (OSError, ValueError, KeyError) as e:
        raise Refused(f"cannot read the set: {e}") from e
    if manifest.get("evaluation_only") and not include_evaluation:
        raise Refused(
            "its manifest says evaluation_only, and rows in a game file are read by training "
            "tools too (--include-evaluation to merge it anyway)"
        )
    game = find_game(manifest, registry)
    game_dir = Path(game["path"])
    try:
        segments = json.loads(
            (game_dir / "game.json").read_text(encoding="utf-8", errors="ignore")
        )["segments"]
    except (OSError, ValueError, KeyError) as e:
        raise Refused(f"no usable game.json in {game_dir}: {e}") from e
    if review_set_frame_basis(manifest, segments) == "other":
        raise Refused(
            "frame basis is 'other': its frame numbers are not the game's "
            f"(clip {manifest.get('clip')!r})"
        )
    # "none" marks a frame where only look-alike objects were noted: the ball was not judged
    answers = [a for a in answers if a.get("action") != "none"]
    by_source: dict[str, list[dict]] = {}
    for a in answers:
        source = a.get("source")
        if not isinstance(source, str) or not source.strip():
            raise Refused(f"frame {a.get('frame_idx')}: answer has no source")
        if source == "human" and not a.get("submitted_at"):
            raise Refused(f"frame {a.get('frame_idx')}: answer has no submitted_at")
        by_source.setdefault(source, []).append(a)
    rows = []
    try:
        for source, group in by_source.items():
            rows += review_set_rows(
                group, manifest, segments, set_name=set_dir.name, src=source
            )
    except (KeyError, ValueError) as e:
        raise Refused(str(e)) from e
    return game, game_dir, rows


def compare(new: dict, old: dict) -> str:
    """``"same"``, ``"adds_size"`` (same verdict, and only the new row has the drawn size) or
    ``"conflict"``."""
    if new["a"] != old.get("a"):
        return "conflict"
    if new["a"] == "ball" and any(
        abs(float(x) - float(y)) > POSITION_TOLERANCE_PX
        for x, y in zip(new["p"], old["p"], strict=True)
    ):
        return "conflict"
    if "d_px" in new:
        if "d_px" not in old:
            return "adds_size"
        if abs(float(new["d_px"]) - float(old["d_px"])) > POSITION_TOLERANCE_PX:
            return "conflict"
    return "same"


def _describe(row: dict | None) -> dict | None:
    if row is None:
        return None
    return {k: row[k] for k in ("a", "p", "d_px", "set", "ts") if k in row}


def plan(
    set_dirs: list[Path], registry: list[dict], include_evaluation: bool = False
) -> tuple[dict, dict, dict]:
    """What merging ``set_dirs`` would do.

    Returns ``(sets, games, refused)``: per set name its counts and conflicts; per game file the
    rows to append and the hash it was read at; per refused set the reason.
    """
    sets: dict[str, dict] = {}
    games: dict[Path, dict] = {}
    refused: dict[str, str] = {}
    pending: dict[tuple, list[dict]] = {}
    for set_dir in set_dirs:
        name = set_dir.name
        try:
            game, game_dir, rows = set_rows(set_dir, registry, include_evaluation)
            path = game_dir / LABELS_FILE
            sha = sha256_of(path)
            in_file = read_label_rows(path) if sha else []
            # rows already filed under this set must sit where the set's bookkeeping puts them
            frames = {(r["seg"], r["f"]) for r in rows}
            stray = [
                r
                for r in in_file
                if r.get("set") == name and (r.get("seg"), r.get("f")) not in frames
            ]
            if stray:
                raise Refused(
                    f"the game file holds {len(stray)} row(s) of this set at frames the set "
                    f"does not map to (first: {stray[0]['seg']} f={stray[0]['f']})"
                )
            current = {
                src: label_verdicts(path, sources=(src,)) if sha else {}
                for src in {r["src"] for r in rows}
            }
        except (Refused, ValueError) as e:
            refused[name] = str(e)
            continue
        games.setdefault(path, {"sha256": sha, "rows": [], "game_id": game["game_id"]})
        entry = sets[name] = {
            "set_dir": set_dir,
            "game_file": path,
            "game_id": game["game_id"],
            "answers": len(rows),
            "appended": 0,
            "sizes_added": 0,
            "already_present": 0,
            "conflicts": [],
            "labels_sha256": sha256_of(set_dir / "labels.json"),
            "latest_answer_ts": max(
                (str(r["ts"]) for r in rows if r["ts"]), default=None
            ),
        }
        for row in rows:
            old = current[row["src"]].get((row["seg"], row["f"]))
            verdict = compare(row, old) if old else "missing"
            if verdict == "same":
                entry["already_present"] += 1
            elif verdict == "conflict":
                entry["conflicts"].append(
                    {
                        "seg": row["seg"],
                        "f": row["f"],
                        "src": row["src"],
                        "set_says": _describe(row),
                        "file_says": _describe(old),
                    }
                )
            else:
                key = (path, row["seg"], row["f"], row["src"])
                pending.setdefault(key, []).append(
                    {"row": row, "set": name, "kind": verdict}
                )

    # two sets being merged may judge one frame differently: write neither
    for (path, seg, f, src), offers in pending.items():
        first = max(offers, key=lambda o: "d_px" in o["row"])
        clash = [o for o in offers if compare(o["row"], first["row"]) == "conflict"]
        if clash:
            for o in offers:
                other = first if o in clash else clash[0]
                sets[o["set"]]["conflicts"].append(
                    {
                        "seg": seg,
                        "f": f,
                        "src": src,
                        "set_says": _describe(o["row"]),
                        "other_set_says": _describe(other["row"]),
                    }
                )
            continue
        games[path]["rows"].append(first["row"])
        counter = "appended" if first["kind"] == "missing" else "sizes_added"
        sets[first["set"]][counter] += 1
        for o in offers:
            if o is not first:
                sets[o["set"]]["already_present"] += 1
    for game in games.values():
        game["rows"].sort(key=lambda r: (r["seg"], r["f"]))
    return sets, games, refused


def write(sets: dict, games: dict, backup_dir: Path) -> None:
    """Back up each game file that gains rows, append, then write each set's receipt."""
    now = datetime.now(UTC)
    stamp = now.strftime("%Y%m%dT%H%M%S%fZ")
    for path, game in games.items():
        if sha256_of(path) != game["sha256"]:
            raise SystemExit(f"{path} changed since it was read; nothing more written")
        game["sha256_after"] = game["sha256"]
        game["backup"] = None
        if game["rows"]:
            if game["sha256"]:
                backup = backup_dir / stamp / game["game_id"] / LABELS_FILE
                backup.parent.mkdir(parents=True, exist_ok=True)
                with open(backup, "xb") as fh:
                    fh.write(path.read_bytes())
                if sha256_of(backup) != game["sha256"]:
                    raise SystemExit(f"backup {backup} does not match {path}")
                game["backup"] = str(backup)
            append_label_rows(path, game["rows"], game_id=game["game_id"])
            game["sha256_after"] = sha256_of(path)
        for name, s in sets.items():
            if s["game_file"] == path:
                _write_receipt(name, s, game, now.isoformat())


def _write_receipt(name: str, s: dict, game: dict, when: str) -> None:
    receipt = s["set_dir"] / RECEIPT
    previous = []
    if receipt.exists():
        old = json.loads(receipt.read_text(encoding="utf-8"))
        previous = old.pop("previous", []) + [old]
    doc = {
        "set": name,
        "game_id": s["game_id"],
        "merged_at": when,
        "game_file": str(s["game_file"]),
        "sha256_before": game["sha256"],
        "sha256_after": game["sha256_after"],
        "backup": game["backup"],
        "labels_sha256": s["labels_sha256"],
        "latest_answer_ts": s["latest_answer_ts"],
        "answers": s["answers"],
        "appended": s["appended"],
        "sizes_added": s["sizes_added"],
        "already_present": s["already_present"],
        "conflicts": s["conflicts"],
        "previous": previous,
    }
    receipt.write_text(json.dumps(doc, indent=1), encoding="utf-8")


def status(set_dirs: list[Path]) -> dict[str, str]:
    """``{set: state}`` for every set with answers that is not fully merged."""
    out = {}
    for d in set_dirs:
        if not (d / "labels.json").exists():
            continue
        receipt = d / RECEIPT
        if not receipt.exists():
            out[d.name] = "no receipt"
            continue
        doc = json.loads(receipt.read_text(encoding="utf-8"))
        if doc["labels_sha256"] != sha256_of(d / "labels.json"):
            out[d.name] = f"answers changed since the receipt of {doc['merged_at']}"
        elif doc["conflicts"]:
            out[d.name] = f"merged with {len(doc['conflicts'])} conflict(s) not written"
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    which = ap.add_mutually_exclusive_group(required=True)
    which.add_argument("--set", dest="names", action="append", help="repeatable")
    which.add_argument("--all", action="store_true", help="every set with answers")
    which.add_argument("--status", action="store_true")
    ap.add_argument(
        "--write", action="store_true", help="append (the default only reports)"
    )
    ap.add_argument("--far-label-dir", type=Path, default=FAR_LABEL_DIR)
    ap.add_argument("--registry", type=Path, default=REGISTRY)
    ap.add_argument(
        "--backup-dir",
        type=Path,
        help="default: label_backups beside the far-label directory",
    )
    ap.add_argument(
        "--include-evaluation",
        action="store_true",
        help="also merge sets whose manifest says evaluation_only",
    )
    ap.add_argument("--conflicts", type=int, default=5, help="conflicts shown per set")
    args = ap.parse_args(argv)
    if args.status and args.write:
        ap.error("--status only reports")

    if not args.far_label_dir.is_dir():
        raise SystemExit(f"no far-label directory at {args.far_label_dir}")
    set_dirs = sorted(d for d in args.far_label_dir.iterdir() if d.is_dir())
    if args.status:
        states = status(set_dirs)
        for name, state in states.items():
            print(f"{name}: {state}")
        print(f"{len(states)} set(s) not fully merged")
        return 0
    if args.names:
        missing = set(args.names) - {d.name for d in set_dirs}
        if missing:
            raise SystemExit(f"no such set: {sorted(missing)}")
        set_dirs = [d for d in set_dirs if d.name in args.names]
    no_answers = [d.name for d in set_dirs if not (d / "labels.json").exists()]
    set_dirs = [d for d in set_dirs if (d / "labels.json").exists()]

    registry = json.loads(args.registry.read_text(encoding="utf-8-sig"))
    sets, games, refused = plan(set_dirs, registry, args.include_evaluation)
    for name, s in sets.items():
        print(
            f"{name}: {s['appended']} to append, {s['sizes_added']} to add a drawn size, "
            f"{s['already_present']} present, {len(s['conflicts'])} conflict(s)"
        )
        for c in s["conflicts"][: args.conflicts]:
            print(f"    CONFLICT {json.dumps(c)}")
    for name, why in refused.items():
        print(f"REFUSED {name}: {why}")
    conflicts = sum(len(s["conflicts"]) for s in sets.values())
    print(
        f"{len(sets)} set(s), {sum(len(g['rows']) for g in games.values())} row(s) to append, "
        f"{conflicts} conflict(s), {len(refused)} refused, {len(no_answers)} without answers"
    )
    if args.write:
        write(
            sets,
            games,
            args.backup_dir or args.far_label_dir.parent / "label_backups",
        )
        print("written")
    else:
        print("dry run: nothing written (--write to append)")
    return 1 if refused or conflicts else 0


if __name__ == "__main__":
    raise SystemExit(main())
