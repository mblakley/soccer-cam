"""Practice-game replays for loop changes that need no training, and their comparison.

``build`` writes the fixed replay of the practice games (``dev_intervals.json``): every group of
human ball labels in the halves (labels at most ``gap`` frames apart), replayed from ``lead``
frames before its first label to ``tail`` after its last, so every model and every loop version
sees the same frames whatever is labelled later. Pittsford 05.07 and Fairport 06.06 are the
practice games; Lakefront Sullivan 06.06 is a test game, replayed with them but reported apart
and never chosen by. No group may come near a frozen benchmark stretch (``loop_intervals.json``),
and the benchmark's other games and the gate games are refused.

``compare`` reads ``follow.py`` reports (one per seed) and lists, for each loop version against
the baseline, the labelled moments it shows the ball at that the baseline does not (gained) and
the reverse (lost), per seed, by depth band, and per stretch, practice and test games apart.
"""

import argparse
import collections
import hashlib
import json
from pathlib import Path

from training.data_prep.game_sidecars import label_verdicts
from training.experiments.hare.common import (
    active_ranges,
    keep_active,
    verdict_tuples,
)

ROLES = {
    "heat__2026.05.07_vs_Pittsford_Mustangs_away_18.28": "dev",
    "heat__2026.06.06_vs_Fairport_away": "dev",
    "heat__2026.06.06_vs_Lakefront_SC_Sullivan_away": "test",
}
BENCH_FILE = Path(__file__).with_name("loop_intervals.json")
BENCH_MARGIN = (
    250  # frames kept clear of a benchmark stretch (its lead-in is up to 200)
)


def human_labels(game_dir: Path, game_id: str, gj: dict):
    """``({t: (x, y)}, {t: action})``: the halves' human ball labels and other verdicts."""
    offs = {s["seg"]: int(s["global_offset"]) for s in gj["segments"]}
    v = verdict_tuples(label_verdicts(game_dir / "ball_labels.jsonl", game_id=game_id))
    v = keep_active(v, offs, active_ranges(gj))
    balls = {offs[s] + f: xy for (s, f), (a, xy, _) in v.items() if a == "ball"}
    other = {offs[s] + f: a for (s, f), (a, _, _) in v.items() if a != "ball"}
    return balls, other


def bench_clash(game_id: str, replay) -> bool:
    """Does a replay come within ``BENCH_MARGIN`` frames of a frozen benchmark stretch?"""
    bench = json.loads(BENCH_FILE.read_bytes())["games"].get(game_id, {})
    a, b = replay
    return any(
        a - BENCH_MARGIN <= e and b + BENCH_MARGIN >= s
        for s, e in bench.get("stretches", [])
    )


def refuse_game(game_id: str) -> str:
    role = ROLES.get(game_id)
    if role is None:
        raise SystemExit(
            f"refused: {game_id} is not a practice game (benchmark and gate games are not "
            "replayed to choose loop changes)"
        )
    return role


def build(games, gap: int, lead: int, tail: int) -> dict:
    out: dict = {
        "schema": "hare_dev_intervals/1",
        "gap": gap,
        "lead": lead,
        "tail": tail,
        "games": {},
    }
    for g in games:
        gid, game_dir = g["game_id"], Path(g["game_dir"])
        role = refuse_game(gid)
        gj_bytes = (game_dir / "game.json").read_bytes()
        balls, other = human_labels(game_dir, gid, json.loads(gj_bytes))
        groups: list[list[int]] = []
        for t in sorted(balls):
            if groups and t - groups[-1][-1] <= gap:
                groups[-1].append(t)
            else:
                groups.append([t])
        stretches, dropped = [], 0
        for times in groups:
            replay = (max(0, times[0] - lead), times[-1] + tail)
            if bench_clash(gid, replay):
                dropped += 1
                continue
            stretches.append(
                {
                    "replay": list(replay),
                    "times": times,
                    "empties": sorted(t for t in other if replay[0] <= t <= replay[1]),
                }
            )
        out["games"][gid] = {
            "role": role,
            "game_json_sha256": hashlib.sha256(gj_bytes).hexdigest(),
            "stretches": stretches,
            "dropped_near_benchmark": dropped,
        }
        print(
            f"{gid} ({role}): {len(stretches)} stretches, "
            f"{sum(len(s['times']) for s in stretches)} labels, "
            f"{sum(s['replay'][1] - s['replay'][0] + 1 for s in stretches)} frames, "
            f"{dropped} left out near the benchmark",
            flush=True,
        )
    return out


def retail(doc: dict, tail: int) -> dict:
    """The same stretches with a longer tail after the last labelled time (the replay then
    also reads the model's lookahead past it). The labelled times and the empty frames scored
    stay exactly as they were; a tail that would come near the benchmark stops short of it."""
    out = {**doc, "tail": tail, "retailed_from": doc["tail"], "games": {}}
    for gid, g in doc["games"].items():
        stretches, short = [], 0
        for s in g["stretches"]:
            a, b = s["replay"]
            end = max(b, s["times"][-1] + tail)
            while end > b and bench_clash(gid, (a, end)):
                end -= 1
            short += end < s["times"][-1] + tail
            stretches.append({**s, "replay": [a, end]})
        out["games"][gid] = {**g, "stretches": stretches, "tail_cut_short": short}
    return out


def load_plan(doc: dict, game_id: str, game_dir: Path, gj_bytes: bytes):
    """``(plan, labels, empties, role)`` for ``follow.py``: the fixed stretches, with today's
    positions at the recorded label times. A recorded time that is no longer a ball label, a
    changed ``game.json``, or a stretch near the benchmark is refused."""
    role = refuse_game(game_id)
    game = doc["games"].get(game_id)
    if game is None:
        raise SystemExit(
            f"refused: the practice intervals have no stretches for {game_id}"
        )
    if game["game_json_sha256"] != hashlib.sha256(gj_bytes).hexdigest():
        raise SystemExit(f"refused: {game_id} game.json changed since the intervals")
    balls, other = human_labels(game_dir, game_id, json.loads(gj_bytes))
    plan, labels, empties = [], {}, set()
    for s in game["stretches"]:
        if bench_clash(game_id, s["replay"]):
            raise SystemExit(f"refused: {game_id} {s['replay']} is near the benchmark")
        gone = [t for t in s["times"] if t not in balls]
        if gone:
            raise SystemExit(f"refused: {game_id} labels changed at {gone[:5]}")
        labels.update({t: balls[t] for t in s["times"]})
        empties |= {t for t in s["empties"] if t in other}
        plan.append(
            {"scored": (s["times"][0], s["times"][-1]), "replay": tuple(s["replay"])}
        )
    return plan, labels, empties, role


# ---------------------------------------------------------------- comparison


def moments(report: dict, variant: str, camera: str) -> dict:
    """``{(game, t): (in view, band, stretch)}`` for one loop version of one report."""
    out = {}
    for gid, g in report.items():
        v = g["variants"].get(variant)
        if v is None:
            continue
        band = {r["t"]: r.get("band") for r in v["rows"]}
        for r in v["framed"]:
            out[(gid, r["t"])] = (bool(r[camera]), band.get(r["t"]), r["stretch"])
    return out


def compare(reports: dict, base: str, camera: str) -> dict:
    """Gained and lost moments of every version against ``base``, per seed."""
    names = sorted(
        {k for rep in reports.values() for g in rep.values() for k in g["variants"]}
        - {base}
    )
    res: dict = {}
    for name in names:
        per = {}
        for seed, rep in sorted(reports.items()):
            b, v = moments(rep, base, camera), moments(rep, name, camera)
            if not v:
                continue
            cell: dict = collections.defaultdict(
                lambda: [0, 0, 0]
            )  # gained, lost, labels
            clips: collections.Counter = collections.Counter()
            for key in b.keys() & v.keys():
                was, band, stretch = b[key]
                now = v[key][0]
                role = ROLES.get(key[0], "?")
                for k in (role, f"{role}:{band}"):
                    cell[k][2] += 1
                    cell[k][0] += now and not was
                    cell[k][1] += was and not now
                if now != was:
                    clips[(key[0][:22], stretch)] += 1 if now else -1
            per[seed] = {
                "cells": dict(cell),
                "clips": {f"{g} {t}": n for (g, t), n in clips.items()},
            }
        res[name] = per
    return res


def answer_counts(reports: dict, base: str) -> dict:
    """Per version and seed, practice games: forward answers newly correct and newly wrong
    against ``base``, correct forward answers a repair overwrote, frames a backward find or a
    filled-in estimate got right, and forward claims on frames with no ball visible."""
    out: dict = {}
    for seed, rep in sorted(reports.items()):
        for gid, g in rep.items():
            if ROLES.get(gid) != "dev" or base not in g["variants"]:
                continue
            ref = {r["t"]: r for r in g["variants"][base]["rows"]}
            for name, v in g["variants"].items():
                c = out.setdefault(name, {}).setdefault(
                    seed,
                    collections.Counter(),
                )
                for r in v["rows"]:
                    b = ref.get(r["t"])
                    if b is None or "forward_claim" not in r:
                        continue
                    c["newly_correct"] += r["forward"] and not b["forward"]
                    c["newly_wrong"] += r["forward_wrong"] and not b["forward_wrong"]
                    c["overwritten"] += r["overwritten"]
                    c["back_find"] += r["back_find"]
                    c["interp_hit"] += r["interp_hit"]
                kept = [e for e in v["empty_rows"] if "forward_claimed" in e]
                c["false_forward_claims"] += sum(e["forward_claimed"] for e in kept)
                c["empty_frames"] += len(kept)
    return {n: {s: dict(c) for s, c in per.items()} for n, per in out.items()}


def base_shares(reports: dict, base: str) -> dict:
    out = {}
    for seed, rep in sorted(reports.items()):
        row = {}
        for gid, g in rep.items():
            v = g["variants"].get(base)
            if v:
                f = v["framed"]
                row[gid[:24]] = {
                    "labels": len(f),
                    "in_frame": round(sum(x["in_frame"] for x in f) / len(f), 3)
                    if f
                    else None,
                    "in_frame_fixed": round(
                        sum(x["in_frame_fixed"] for x in f) / len(f), 3
                    )
                    if f
                    else None,
                    "forward": v["shares"]["forward"],
                    "with_back": v["shares"]["with_back"],
                }
        out[seed] = row
    return out


def print_compare(res: dict, camera: str) -> None:
    print(f"\n== {camera}: gained / lost labelled moments against the baseline")
    for name, per in res.items():
        tot: dict = collections.defaultdict(lambda: [0, 0])
        line = []
        for seed, p in per.items():
            c = p["cells"]
            g, l_ = c.get("dev", [0, 0, 0])[:2]
            line.append(f"s{seed} +{g}/-{l_}")
            for k, (a, b, _) in c.items():
                tot[k][0] += a
                tot[k][1] += b
        bands = " ".join(
            f"{band} +{tot[f'dev:{band}'][0]}/-{tot[f'dev:{band}'][1]}"
            for band in ("far", "middle", "near")
        )
        test = tot.get("test", [0, 0])
        print(
            f"{name:28s} practice {' '.join(line)} | all seeds +{tot['dev'][0]}/"
            f"-{tot['dev'][1]} | {bands} | test (Sullivan) +{test[0]}/-{test[1]}"
        )


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--games", required=True, help='JSON [{"game_id", "game_dir"}]')
    b.add_argument("--out", required=True)
    b.add_argument("--gap", type=int, default=40)
    b.add_argument("--lead", type=int, default=40)
    b.add_argument("--tail", type=int, default=10)
    r = sub.add_parser("retail", help="the same stretches with a longer tail")
    r.add_argument("--intervals", required=True)
    r.add_argument("--tail", type=int, required=True)
    r.add_argument("--out", required=True)
    c = sub.add_parser("compare")
    c.add_argument(
        "--report", action="append", required=True, help="SEED=follow report"
    )
    c.add_argument("--base", default="w20")
    c.add_argument("--out", help="JSON of the full comparison")
    a = ap.parse_args(argv)
    if a.cmd == "build":
        doc = build(json.loads(Path(a.games).read_bytes()), a.gap, a.lead, a.tail)
        Path(a.out).write_text(json.dumps(doc, indent=1) + "\n")
        return
    if a.cmd == "retail":
        doc = retail(json.loads(Path(a.intervals).read_bytes()), a.tail)
        Path(a.out).write_text(json.dumps(doc, indent=1) + "\n")
        for gid, g in doc["games"].items():
            print(f"{gid}: {g['tail_cut_short']} tails cut short by the benchmark")
        return
    reports = {}
    for item in a.report:
        seed, path = item.split("=", 1)
        reports[seed] = json.loads(Path(path).read_bytes())
    full = {"base": a.base, "base_shares": base_shares(reports, a.base)}
    print(json.dumps(full["base_shares"], indent=1))
    for camera in ("in_frame", "in_frame_fixed"):
        res = compare(reports, a.base, camera)
        full[camera] = res
        print_compare(res, camera)
    full["answers"] = answer_counts(reports, a.base)
    print("\n== answers on practice games (per seed)")
    for name, per in sorted(full["answers"].items()):
        print(f"{name:34s} " + " | ".join(f"s{k} {v}" for k, v in per.items()))
    if a.out:
        Path(a.out).write_text(json.dumps(full))


if __name__ == "__main__":
    main()
