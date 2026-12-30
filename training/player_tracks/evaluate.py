"""One scorecard for the player-metrics work: every stage, its result, its pass mark and why.

usage: uv run python -m training.player_tracks.evaluate CONFIG.json OUT.json

CONFIG names the game's files (tracks, stats tables, ball scores, timings, review results) and
the answers people already gave. Paths in it are private and never committed. Stages whose inputs
are missing are listed as "not measured" with the reason, so the scorecard always shows the whole plan.
"""

import csv
import glob
import hashlib
import json
import subprocess
import sys
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path

from training.player_tracks.scoring import score_pairs

PASS, FAIL, OPEN = "pass", "fail", "not measured"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


def rows(path):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def stage(sid, name, measure, mark, value=None, status=OPEN, reason="", sources=()):
    return {
        "id": sid,
        "name": name,
        "measure": measure,
        "mark": mark,
        "value": value,
        "status": status,
        "reason": reason,
        "sources": [str(s) for s in sources],
    }


def track_files(cfg):
    found = {}
    for pattern in cfg.get("tracks", []):
        for p in sorted(glob.glob(pattern)):
            tag = Path(p).name.split("-")[0]
            found[tag] = p  # later patterns win (newer runs listed last)
    return found


def numbers_and_pieces(cfg, fps=19.48, stride=4):
    """Share of on-field track time with a shirt number, and pieces per numbered player."""
    files = track_files(cfg)
    if not files:
        return None
    total = named = 0.0
    pieces = []
    per_team = defaultdict(lambda: [0.0, 0.0])
    for tag, p in files.items():
        data = json.loads(Path(p).read_text(encoding="utf-8"))
        per = Counter()
        for t in data["tracks"]:
            if t.get("team") not in ("A", "B"):
                continue
            secs = len(t["frames"]) * stride / fps
            total += secs
            per_team[t["team"]][0] += secs
            if t.get("number"):
                named += secs
                per_team[t["team"]][1] += secs
                per[(t["team"], t["number"])] += 1
        pieces += list(per.values())
    return {
        "segments": sorted(files),
        "minutes_tracked": round(total / 60, 1),
        "named_share": round(named / total, 3) if total else None,
        "pieces_per_numbered_player": round(sum(pieces) / len(pieces), 2)
        if pieces
        else None,
        "files": list(files.values()),
    }


def pair_stage(cfg):
    """Stage 3 from a person's same-or-different answers about pairs of track ends.

    They count right and wrong joins on one clip, not IDF1, so the stage can fail
    on them but cannot pass.
    """
    items = json.loads(Path(cfg["manifest"]).read_text(encoding="utf-8"))["items"]
    answers = json.loads(Path(cfg["labels"]).read_text(encoding="utf-8"))
    tracks = json.loads(Path(cfg["tracks"]).read_text(encoding="utf-8"))["tracks"]
    value = score_pairs(tracks, items, {a["item"]: a["answer"] for a in answers})
    value["clip_minutes"] = cfg["clip_minutes"]
    wrong = value["wrong_joins"] / cfg["clip_minutes"]
    return stage(
        3,
        "Track identity",
        "IDF1, tracks per player, wrong joins per minute",
        "≥ 0.85, ≤ 1.5, ≤ 2",
        value=value,
        status=FAIL if wrong > 2 else OPEN,
        reason="Human same-or-different answers about pairs of track ends: they give "
        "wrong joins, not IDF1 or tracks per player.",
        sources=[cfg["labels"], cfg["tracks"]],
    )


def build(cfg):
    out = []
    truth = cfg.get("answers", {})
    stats = Path(cfg["stats_dir"]) if cfg.get("stats_dir") else None

    # 1. Person detection
    out.append(
        stage(
            1,
            "Person detection",
            "Recall of on-field people (keepers separately)",
            "≥ 90% recall, keepers ≥ 90%",
            reason="Needs the AI-reviewer panel's box checks (task T1); not run yet.",
        )
    )
    # 2. Production vs research boxes
    out.append(
        stage(
            2,
            "Production vs research boxes",
            "Change in identity score with production box settings",
            "within 0.03 / 0.1",
            reason="Experiment A1 not run yet.",
        )
    )
    # 3. Identity
    rec = cfg.get("recorded", {}).get("identity")
    pairs = cfg.get("pair_answers")
    if pairs:
        out.append(pair_stage(pairs))
    elif rec:
        ok = all(
            r["idf1"] >= 0.85
            and r["tracks_per_player"] <= 1.5
            and r["wrong_joins_per_min"] <= 2
            for r in rec["clips"]
        )
        out.append(
            stage(
                3,
                "Track identity",
                "IDF1, tracks per player, wrong joins per minute",
                "≥ 0.85, ≤ 1.5, ≤ 2",
                value=rec["clips"],
                status=PASS if ok else FAIL,
                reason=rec.get("note", ""),
                sources=[rec["source"]],
            )
        )
    else:
        out.append(
            stage(
                3,
                "Track identity",
                "IDF1, tracks per player, wrong joins per minute",
                "≥ 0.85, ≤ 1.5, ≤ 2",
            )
        )
    # 4. Team side
    out.append(
        stage(
            4,
            "Team side",
            "Share of track-minutes on the right side",
            "≥ 98%",
            reason="Needs the AI-reviewer panel's team checks (task T3).",
        )
    )
    # 5. Keepers
    kp = stats / "keepers.csv" if stats else None
    if kp and kp.exists():
        k = rows(kp)
        out.append(
            stage(
                5,
                "Keepers",
                "Share of play each keeper is tracked by position",
                "both keepers found",
                value={
                    r[
                        "team"
                    ]: f"{r['share_of_play_pct']}% of play, {r['minutes_tracked']} min"
                    for r in k
                },
                status=PASS if len(k) == 2 else FAIL,
                reason="Found by position. Officials not yet scored.",
                sources=[kp],
            )
        )
    # 6/7. Numbers
    nb = numbers_and_pieces(cfg)
    if nb:
        share = nb["named_share"] or 0
        out.append(
            stage(
                6,
                "Shirt numbers",
                "Share of on-field track time with a number",
                "≥ 60% named; ≤ 2% wrong",
                value={
                    "named_share": share,
                    "minutes_tracked": nb["minutes_tracked"],
                    "segments": nb["segments"],
                },
                status=PASS if share >= 0.6 else FAIL,
                reason=(
                    "Wrong-name rate not measured yet (panel task T4). "
                    if share >= 0.6
                    else "Numbers are read only when a shirt faces the camera; most track pieces never show a clear number. "
                )
                + f"{len(nb['segments'])} segments.",
                sources=nb["files"][:3],
            )
        )
        pp = nb["pieces_per_numbered_player"]
        out.append(
            stage(
                7,
                "One player, one track",
                "Track pieces per numbered player per 5-minute segment",
                "≤ 1.5",
                value=pp,
                status=PASS if pp is not None and pp <= 1.5 else FAIL,
                reason="Pieces with the same team and number in one segment; a player whose number is never read is not counted.",
                sources=nb["files"][:3],
            )
        )
    # 8. Field position
    out.append(
        stage(
            8,
            "Field position",
            "Error at painted-line points",
            "≤ 1 m near, ≤ 2 m far",
            reason="Camera fit residuals not yet exported into the scorecard.",
        )
    )
    # 9. Distance and speed sanity
    pl = stats / "players.csv" if stats else None
    if pl and pl.exists():
        p = [
            r
            for r in rows(pl)
            if num(r.get("minutes_tracked")) and num(r["minutes_tracked"]) >= 5
        ]
        tops = [num(r["top_speed_kmh"]) for r in p if num(r["top_speed_kmh"])]
        mpm = [num(r["metres_per_min"]) for r in p if num(r["metres_per_min"])]
        bad = [r["player"] for r in p if (num(r["top_speed_kmh"]) or 0) > 32]
        out.append(
            stage(
                9,
                "Distance and speed",
                "Top speeds and metres per minute of players tracked ≥ 5 min",
                "no player above 32 km/h; 60–140 m/min",
                value={
                    "players": len(p),
                    "max_top_speed_kmh": max(tops) if tops else None,
                    "metres_per_min_range": [min(mpm), max(mpm)] if mpm else None,
                },
                status=PASS
                if tops and not bad and min(mpm) >= 60 and max(mpm) <= 140
                else FAIL,
                reason="Physics check only; no ground-truth distance exists for this game."
                + "".join(
                    f" Outside the range: {r['player']} {r['metres_per_min']} m/min over {r['minutes_tracked']} min."
                    for r in p
                    if not 60 <= (num(r["metres_per_min"]) or 0) <= 140
                ),
                sources=[pl],
            )
        )
    # 10. Ball following
    b10 = cfg.get("ball_scores")
    if b10 and Path(b10).exists():
        d = json.loads(Path(b10).read_text(encoding="utf-8"))
        out.append(
            stage(
                10,
                "Ball following (both sources)",
                "Share of play with a measured ball; error against the user's ball clicks",
                "≥ 70%, median ≤ 1 m",
                value=d.get("summary", d),
                status=d.get("status", OPEN),
                reason=d.get("reason", ""),
                sources=[b10],
            )
        )
    else:
        out.append(
            stage(
                10,
                "Ball following (both sources)",
                "Share of play with a measured ball; error against the user's ball clicks",
                "≥ 70%, median ≤ 1 m",
                reason="Scoring of AutoCam vs our ball track in progress.",
            )
        )
    for sid, name, measure, mark in [
        (11, "Touches", "Precision and recall", "≥ 80% / 80%"),
        (
            13,
            "Team possession",
            "Difference from reviewed possession",
            "within 5 points",
        ),
    ]:
        out.append(
            stage(
                sid,
                name,
                measure,
                mark,
                reason="Needs AI-reviewer panel event labels (task T6).",
            )
        )
    # 12. Passes
    pc = cfg.get("recorded", {}).get("pass_check")
    if pc:
        judged = pc["right"] + pc["wrong"]
        out.append(
            stage(
                12,
                "Passes",
                "Right result where judged; share unknown",
                "≥ 80% right, ≤ 40% unknown",
                value=pc,
                status=PASS
                if judged
                and pc["right"] / judged >= 0.8
                and pc["unclear"] / pc["total"] <= 0.4
                else FAIL,
                reason=pc.get("note", ""),
                sources=[pc["source"]],
            )
        )
    # 14. Goals
    gl = stats / "goals.csv" if stats else None
    if gl and gl.exists():
        g = rows(gl)
        # A goal known only from its restart has no time of its own.
        found = {int(r["goal_frame"]) for r in g if r["goal_frame"]}
        untimed = sum(not r["goal_frame"] for r in g)
        want = set(truth.get("goals", []))
        hit = sum(any(abs(f - w) <= 40 for f in found) for w in want)
        false = untimed + sum(not any(abs(f - w) <= 40 for w in want) for f in found)
        out.append(
            stage(
                14,
                "Goals",
                "Goals found and false goals, against the user's confirmed goals",
                "all found, 0 false",
                value={"found": hit, "of": len(want), "false": false}
                if want
                else {"found_by_software": len(g), "without_a_time": untimed},
                status=OPEN
                if not want
                else PASS
                if hit == len(want) and not false
                else FAIL,
                reason="Covers the segments analysed so far; the score may have more goals in unanalysed time."
                if want
                else "Nobody has confirmed this game's goals, so none can be scored.",
                sources=[gl],
            )
        )
        # 16. Scorer
        sc = truth.get("scorers", {})
        named = {
            int(r["goal_frame"]): r.get("scorer", "unknown")
            for r in g
            if r["goal_frame"]
        }
        right = sum(
            1
            for f, n in sc.items()
            if str(named.get(int(f), "unknown")).lstrip("#") == str(n).lstrip("#")
        )
        out.append(
            stage(
                16,
                "Scorer",
                "Goals whose scorer the software names correctly",
                "3 of 4",
                value={
                    "right": right,
                    "of": len(sc),
                    "named": sum(1 for v in named.values() if v not in ("", "unknown")),
                },
                status=OPEN if not sc else PASS if right >= 3 else FAIL,
                reason="The kick and the striker's track are found, but no shirt number is read on the striker's track yet."
                if sc
                else "Nobody has confirmed this game's scorers.",
                sources=[gl],
            )
        )
    # 15. Shots
    sh = stats / "shots.csv" if stats else None
    if sh and sh.exists():
        s = rows(sh)
        out.append(
            stage(
                15,
                "Shots",
                "Precision and recall against reviewed shots",
                "≥ 80% / 80%",
                value={
                    "shots_found": len(s),
                    "goals_among_them": sum(r["outcome"] == "goal" for r in s),
                },
                reason="Shot truth beyond the goals needs AI-reviewer panel labels (task T6).",
                sources=[sh],
            )
        )
    for sid, name in [(17, "Most involved"), (18, "Every-touch reels")]:
        out.append(
            stage(
                sid,
                name,
                "See plan",
                "see plan",
                reason="Depends on stage 11 touch labels.",
            )
        )
    # 19. Cost on the 1060
    tdirs = cfg.get("timings_dirs", [])
    tim = [
        json.loads(Path(p).read_text(encoding="utf-8-sig")) | {"step": Path(p).stem}
        for d in tdirs
        for p in sorted(glob.glob(str(Path(d) / "*.json")))
    ]
    if tim:
        per_seg = defaultdict(float)
        finished = {
            t["step"].split("-")[0]
            for t in tim
            if t["step"].endswith("-stats") and t.get("rc") == 0
        }
        for t in tim:
            if t.get("rc") == 0 and t["step"].split("-")[0] in finished:
                per_seg[t["step"].split("-")[0]] += t["seconds"]
        peak = max(t["peak_ram_gb"] for t in tim)
        done = {k: round(v / 60, 1) for k, v in sorted(per_seg.items())}
        avg = sum(per_seg.values()) / len(per_seg) / 60 if per_seg else None
        out.append(
            stage(
                19,
                "Cost on the 1060",
                "Minutes per 5-minute segment and peak RAM",
                "≤ 8 h per 90-min game (≈ 27 min per segment), ≤ 12 GB",
                value={
                    "minutes_per_segment": done,
                    "average_min": round(avg, 1) if avg else None,
                    "peak_ram_gb": peak,
                },
                status=(PASS if avg <= 27 and peak <= 12 else FAIL) if avg else OPEN,
                reason="Measured on the GTX 1060 server (4 CPU cores, 16 GB); only segments with every step finished count."
                + ("" if avg else " No segment has finished all steps yet."),
                sources=tdirs,
            )
        )
    for sid, name in [
        (20, "Product parity"),
        (21, "TTT data and access"),
        (22, "End to end"),
    ]:
        out.append(
            stage(
                sid,
                name,
                "See plan",
                "see plan",
                reason="Product phase; starts after the user reviews this report.",
            )
        )
    for sid, name in [
        (23, "Off-ball runs"),
        (24, "Pressure"),
        (25, "Regains"),
        (26, "1v1 take-ons"),
        (27, "Most dangerous plays"),
    ]:
        out.append(
            stage(
                sid, name, "See plan", "see plan", reason="Built after ball stats pass."
            )
        )
    # 28. Ball height
    h = cfg.get("height_selfcheck")
    if h and Path(h).exists():
        d = json.loads(Path(h).read_text(encoding="utf-8"))
        out.append(
            stage(
                28,
                "Ball height",
                "Physics self-checks and known-height moments",
                "≥ 90% of flights pass; ≤ 0.5 m near, ≤ 1 m far",
                value=d.get("summary", d),
                status=d.get("status", OPEN),
                reason=d.get("reason", ""),
                sources=[h],
            )
        )
    else:
        out.append(
            stage(
                28,
                "Ball height",
                "Physics self-checks and known-height moments",
                "≥ 90% of flights pass",
                reason="First version in progress.",
            )
        )
    r = cfg.get("restarts_score")
    if r and Path(r).exists():
        d = json.loads(Path(r).read_text(encoding="utf-8"))
        out.append(
            stage(
                29,
                "Restarts",
                "Restarts found and type right, against blind AI-reviewer labels",
                "≥ 90% found, type ≥ 90%",
                value=d.get("summary", d),
                status=d.get("status", OPEN),
                reason=d.get("reason", ""),
                sources=[r],
            )
        )
    else:
        out.append(
            stage(
                29,
                "Restarts",
                "Restarts found and type right",
                "≥ 90% found, type ≥ 90%",
                reason="First version in progress.",
            )
        )
    out.append(
        stage(
            30,
            "Body pose at contacts",
            "Head/foot points on near crops",
            "≥ 85% within 15% of height",
            reason="Not started.",
        )
    )
    for sid, name in [
        (31, "Headers and aerial duels"),
        (32, "Tackles"),
        (33, "Fouls"),
        (34, "Shot speed"),
        (35, "Shots on target and saves"),
        (36, "Crosses"),
        (37, "Assists and key passes"),
        (38, "Expected goals"),
    ]:
        out.append(
            stage(
                sid,
                name,
                "See plan",
                "see plan",
                reason="Needs ball height (28), restarts (29) and pose (30) first.",
            )
        )
    return sorted(out, key=lambda s: s["id"])


def main():
    cfg_path, out_path = map(Path, sys.argv[1:3])
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True
    ).stdout.strip()
    stages = build(cfg)
    card = {
        "schema": "scorecard/1",
        "game": cfg.get("game"),
        "made": datetime.now(UTC).isoformat(timespec="seconds"),
        "commit": commit,
        "config_sha": sha(cfg_path),
        "counts": dict(Counter(s["status"] for s in stages)),
        "stages": stages,
    }
    out_path.write_text(
        json.dumps(card, indent=1, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(card["counts"]))


if __name__ == "__main__":
    main()
