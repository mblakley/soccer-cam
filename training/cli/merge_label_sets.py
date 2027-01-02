"""Append labelling-set answers to the game files (``training/docs/LABELS.md``).

A labelling set's answers land in ``<far-label dir>/<set>/labels.json``. Tools read labels from each
game's ``ball_labels.jsonl``, so a set counts only once its answers are appended there.

    python -m training.cli.merge_label_sets --all                  # dry run: what would be appended
    python -m training.cli.merge_label_sets --set NAME --write     # append, back up, write a receipt
    python -m training.cli.merge_label_sets --status               # sets not merged, or changed since

Only missing rows are appended, plus a row that adds a position, drawn size or distractor points to
the current verdict (it keeps that row's other fields and names the set in ``added_by``). A copied
answer is placed by the numbering of the set it was first given in; one whose original cannot be
verified, or is another game's, is not written. Every file read is hashed, and a write stops if any
changed. An answer that disagrees with the game file's current verdict from
the same source, or with another set being merged, is listed and not written. A set is refused as a
whole when its frames cannot be placed from its own bookkeeping (``review_set_rows``) or an answer
lacks what a row needs. Sets listed in ``data_prep/never_merge_sets.json`` are left out and printed
with their reason, as are the held frames. Exit status: 0 nothing left out; for a dry run, 1 when
anything was refused or conflicts; for ``--write``, 3 when it finished but left something out, and
1 when it failed.
"""

import argparse
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

from training.data_prep import game_use
from training.data_prep.game_sidecars import (
    FAR_LABEL_DIR,
    LABELS_FILE,
    REGISTRY,
    answer_source,
    append_label_rows,
    copy_origin,
    find_game,
    is_test_set,
    known_wrong_rows,
    label_verdicts,
    read_label_rows,
    read_set_answers,
    review_set_frame_basis,
    review_set_rows,
)

RECEIPT = "MERGED.json"
NEVER_MERGE = Path(__file__).resolve().parents[1] / "data_prep/never_merge_sets.json"
POSITION_TOLERANCE_PX = 0.5
#: exit status of a ``--write`` that finished but left conflicts or refusals out; 1 is a failure
WRITTEN_WITH_LEFTOVERS = 3


class Refused(Exception):
    """A set that cannot be merged, with the reason."""


def sha256_of(path: Path) -> str | None:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None


def note(inputs: dict, path: Path) -> None:
    """Remember a file's hash from before it is first read."""
    path = Path(path)
    if path not in inputs:
        inputs[path] = sha256_of(path)


def changed_inputs(inputs: dict) -> list[str]:
    return sorted(str(p) for p, sha in inputs.items() if sha256_of(p) != sha)


def set_rows(
    set_dir: Path, registry: list[dict], inputs: dict
) -> tuple[dict, Path, list[dict], set, list[dict]]:
    """``(registry entry, game dir, rows, frames, refused copies)`` for one set, or
    :class:`Refused`. ``frames`` are the ``(seg, f)`` that rows filed under the set may sit on."""
    try:
        note(inputs, set_dir / "manifest.json")
        note(inputs, set_dir / "labels.json")
        manifest = json.loads(
            (set_dir / "manifest.json").read_text(encoding="utf-8-sig")
        )
        answers = read_set_answers(set_dir / "labels.json", sources=None)
    except (OSError, ValueError, KeyError) as e:
        raise Refused(f"cannot read the set: {e}") from e
    try:
        game = find_game(manifest, registry)
    except ValueError as e:
        raise Refused(str(e)) from e
    game_dir = Path(game["path"])
    try:
        note(inputs, game_dir / "game.json")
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
    if any(a.get("action") == "none" and a.get("distractors") for a in answers):
        raise Refused("distractor points on a frame with no verdict cannot be stored")
    answers = [a for a in answers if a.get("action") != "none"]
    rows, frames, bad = [], set(), []
    never = never_merged()["sets"]
    try:
        for a in answers:
            source = answer_source(set_dir.name, a)
            if source is None:
                raise Refused(f"frame {a.get('frame_idx')}: answer has no source")
            if source == "human" and not a.get("submitted_at"):
                raise Refused(f"frame {a.get('frame_idx')}: answer has no submitted_at")
            row = review_set_rows(
                [a], manifest, segments, set_name=set_dir.name, src=source
            )[0]
            frames.add((row["seg"], row["f"]))
            if a.get("copied_from"):
                try:
                    gid, original, chain = copy_origin(
                        set_dir, a, registry, on_read=lambda p: note(inputs, p)
                    )
                    if gid != game["game_id"]:
                        raise ValueError(f"the original is from another game ({gid})")
                    if set(chain) & set(never) or any(is_test_set(n) for n in chain):
                        raise ValueError("copied from a set that is never merged")
                except ValueError as e:
                    bad.append(
                        {
                            "frame_idx": a["frame_idx"],
                            "copied_from": a["copied_from"],
                            "why": str(e),
                        }
                    )
                    continue
                # the original's payload, filed under this set
                row = {**original, "set": set_dir.name, "copied_from": a["copied_from"]}
                frames.add((row["seg"], row["f"]))
            rows.append(row)
    except (KeyError, ValueError) as e:
        raise Refused(str(e)) from e
    return game, game_dir, rows, frames, bad


#: hand-made fields a row may add to a verdict already on file
ADDABLE = ("p", "d_px", "distractors")


def missing_fields(new: dict, old: dict) -> list[str]:
    """The hand-made fields ``new`` holds and ``old`` lacks. A diameter without
    ``size_source: human`` is not a drawn size."""
    have = {k for k in ADDABLE if old.get(k)}
    if old.get("size_source") != "human":
        have.discard("d_px")
    return [k for k in ADDABLE if new.get(k) and k not in have]


def compare(new: dict, old: dict) -> str:
    """``"same"``, ``"adds"`` (same verdict, and the new row holds something the old lacks) or
    ``"conflict"``."""
    if new["a"] != old.get("a"):
        return "conflict"
    if (
        new.get("p")
        and old.get("p")
        and any(
            abs(float(x) - float(y)) > POSITION_TOLERANCE_PX
            for x, y in zip(new["p"], old["p"], strict=True)
        )
    ):
        return "conflict"
    missing = missing_fields(new, old)
    if (
        new.get("d_px")
        and old.get("d_px")
        and "d_px" not in missing
        and abs(float(new["d_px"]) - float(old["d_px"])) > POSITION_TOLERANCE_PX
    ):
        return "conflict"
    if (
        new.get("distractors")
        and old.get("distractors")
        and new["distractors"] != old["distractors"]
    ):
        return "conflict"
    return "adds" if missing else "same"


def add_fields(row: dict, other: dict) -> dict:
    """``row`` with what ``other`` holds and it lacks; nothing it has is replaced."""
    added = {k: other[k] for k in missing_fields(other, row)}
    if "d_px" in added:
        added["size_source"] = "human"
    return {**row, **added}


def combine(offers: list[dict]) -> tuple[dict, dict]:
    """``(offer it comes from, row)`` for agreeing offers of one frame. An original is preferred
    to a copy of it, and what any offer adds is kept."""
    first = min(
        offers, key=lambda o: ("copied_from" in o["row"], "d_px" not in o["row"])
    )
    row = first["row"]
    for o in offers:
        row = add_fields(row, o["row"])
    return first, row


def _describe(row: dict | None) -> dict | None:
    if row is None:
        return None
    return {k: row[k] for k in ("a", "p", "d_px", "set", "ts") if k in row}


def plan(
    set_dirs: list[Path], registry: list[dict], inputs: dict | None = None
) -> tuple[dict, dict, dict]:
    """What merging ``set_dirs`` would do.

    Returns ``(sets, games, refused)``: per set name its counts and conflicts; per game file the
    rows to append and the hash it was read at; per refused set the reason. ``inputs`` collects the
    hash of every file read, for :func:`write`.
    """
    inputs = {} if inputs is None else inputs
    sets: dict[str, dict] = {}
    games: dict[Path, dict] = {}
    refused: dict[str, str] = {}
    pending: dict[tuple, list[dict]] = {}
    on_hold = {
        (e["game_id"], e["seg"], f) for e in never_merged()["rows"] for f in e["f"]
    }
    for set_dir in set_dirs:
        name = set_dir.name
        try:
            if why := game_use.refusal(set_dir):  # before its answers are read
                raise Refused(why)
            game, game_dir, rows, frames, bad = set_rows(set_dir, registry, inputs)
            if why := game_use.refusal([game["game_id"], set_dir]):
                raise Refused(why)
            path = game_dir / LABELS_FILE
            sha = sha256_of(path)
            in_file = read_label_rows(path) if sha else []
            # rows already filed under this set must sit where the set's bookkeeping puts them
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
                src: label_verdicts(
                    path, sources=(src,), include_known_wrong=tuple(known_wrong_rows())
                )
                if sha
                else {}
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
            "answers": len(rows) + len(bad),
            "refused_copies": bad,
            "held_rows": [],
            "appended": 0,
            "upgraded": 0,
            "already_present": 0,
            "conflicts": [],
            "labels_sha256": inputs[set_dir / "labels.json"],
            "latest_answer_ts": max(
                (str(r["ts"]) for r in rows if r["ts"]), default=None
            ),
        }
        for row in rows:
            if (game["game_id"], row["seg"], row["f"]) in on_hold:
                entry["held_rows"].append({"seg": row["seg"], "f": row["f"]})
                continue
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
                    {"row": row, "set": name, "old": old}
                )

    # two sets being merged may judge one frame differently: write neither
    for (path, seg, f, src), offers in pending.items():
        clashes = {}
        for i, o in enumerate(offers):
            for other in offers:
                if other is not o and compare(o["row"], other["row"]) == "conflict":
                    clashes[i] = other
        if clashes:
            for i, o in enumerate(offers):
                other = clashes.get(i) or next(iter(clashes.values()))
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
        first, row = combine(offers)
        old = first["old"]
        if old:
            row = {**add_fields(old, row), "added_by": first["set"]}
        games[path]["rows"].append(row)
        sets[first["set"]]["upgraded" if old else "appended"] += 1
        for o in offers:
            if o is not first:
                sets[o["set"]]["already_present"] += 1
    for game in games.values():
        game["rows"].sort(key=lambda r: (r["seg"], r["f"]))
    return sets, games, refused


def write(sets: dict, games: dict, backup_dir: Path, inputs: dict) -> None:
    """Back up each game file that gains rows, append, then write each set's receipt. Stops if any
    file :func:`plan` read has changed, so a receipt never describes other answers than those
    merged."""
    changed = changed_inputs(inputs)
    if changed:
        raise SystemExit(f"changed since they were read; nothing written: {changed}")
    now = datetime.now(UTC)
    stamp = now.strftime("%Y%m%dT%H%M%S%fZ")
    for path, game in games.items():
        changed = changed_inputs(inputs)
        if changed:
            raise SystemExit(f"changed since they were read; stopped: {changed}")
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
        "upgraded": s["upgraded"],
        "refused_copies": s["refused_copies"],
        "held_rows": s["held_rows"],
        "already_present": s["already_present"],
        "conflicts": s["conflicts"],
        "previous": previous,
    }
    receipt.write_text(json.dumps(doc, indent=1), encoding="utf-8")


def never_merged() -> dict:
    """The committed holds: ``{"sets": {set: {"date", "reason"}}, "rows": [{"game_id", "seg",
    "f": [...], "date", "reason"}]}``. Neither the sets nor the frames are written."""
    return json.loads(NEVER_MERGE.read_text(encoding="utf-8"))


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
        elif doc["conflicts"] or doc.get("refused_copies") or doc.get("held_rows"):
            out[d.name] = (
                f"merged with {len(doc['conflicts'])} conflict(s), "
                f"{len(doc.get('refused_copies', []))} refused copy(ies) and "
                f"{len(doc.get('held_rows', []))} held answer(s) not written"
            )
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
    ap.add_argument("--conflicts", type=int, default=5, help="conflicts shown per set")
    args = ap.parse_args(argv)
    if args.status and args.write:
        ap.error("--status only reports")

    if not args.far_label_dir.is_dir():
        raise SystemExit(f"no far-label directory at {args.far_label_dir}")
    set_dirs = sorted(d for d in args.far_label_dir.iterdir() if d.is_dir())
    holds = never_merged()
    never = holds["sets"]
    if args.names:
        missing = set(args.names) - {d.name for d in set_dirs}
        if missing:
            raise SystemExit(f"no such set: {sorted(missing)}")
        set_dirs = [d for d in set_dirs if d.name in args.names]
    for d in set_dirs:
        if d.name in never:
            entry = never[d.name]
            print(f"NEVER MERGED {d.name} ({entry['date']}): {entry['reason']}")
    asked_for_banned = any(n in never or is_test_set(n) for n in args.names or [])
    set_dirs = [d for d in set_dirs if d.name not in never]
    for d in set_dirs:
        if is_test_set(d.name):
            print(f"NEVER MERGED {d.name}: a test set")
    set_dirs = [d for d in set_dirs if not is_test_set(d.name)]
    for e in holds["rows"]:
        print(
            f"HELD {len(e['f'])} frame(s) of {e['game_id']} {e['seg']} "
            f"f={e['f']} ({e['date']}): {e['reason']}"
        )
    if args.status:
        states = status(set_dirs)
        for name, state in states.items():
            print(f"{name}: {state}")
        print(f"{len(states)} set(s) not fully merged")
        return 0
    no_answers = [d.name for d in set_dirs if not (d / "labels.json").exists()]
    set_dirs = [d for d in set_dirs if (d / "labels.json").exists()]

    inputs: dict = {}
    note(inputs, args.registry)
    note(inputs, NEVER_MERGE)
    registry = json.loads(args.registry.read_text(encoding="utf-8-sig"))
    sets, games, refused = plan(set_dirs, registry, inputs)
    for name, s in sets.items():
        print(
            f"{name}: {s['appended']} to append, {s['upgraded']} to add to a verdict, "
            f"{s['already_present']} present, {len(s['conflicts'])} conflict(s)"
        )
        for c in s["conflicts"][: args.conflicts]:
            print(f"    CONFLICT {json.dumps(c)}")
        for c in s["refused_copies"]:
            print(f"    REFUSED COPY {json.dumps(c)}")
    for name, why in refused.items():
        print(f"REFUSED {name}: {why}")
    conflicts = sum(len(s["conflicts"]) for s in sets.values())
    copies = sum(len(s["refused_copies"]) for s in sets.values())
    print(
        f"{len(sets)} set(s), {sum(len(g['rows']) for g in games.values())} row(s) to append "
        f"({sum(s['upgraded'] for s in sets.values())} adding to a verdict), "
        f"{conflicts} conflict(s), {copies} refused copy(ies), {len(refused)} refused set(s), "
        f"{len(no_answers)} without answers"
    )
    if args.write:
        write(
            sets,
            games,
            args.backup_dir or args.far_label_dir.parent / "label_backups",
            inputs,
        )
    else:
        print("dry run: nothing written (--write to append)")
    left_out = bool(refused or conflicts or copies or asked_for_banned)
    if not args.write:
        return int(left_out)
    if left_out:
        print(f"written; some answers were left out (exit {WRITTEN_WITH_LEFTOVERS})")
        return WRITTEN_WITH_LEFTOVERS
    print("written")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
