"""Aggregate benchmark runs (bench_s<N>.json from follow.py): ball-in-frame per game and seed.

usage: bench_report.py <folder> <seeds, e.g. 0,1,2> <loop_intervals.json>
Only stretches that are valid in every seed are compared; writes summary.json to the folder.
"""

import collections
import json
import statistics as st
import sys
from pathlib import Path

R = Path(sys.argv[1])
seeds = [int(s) for s in sys.argv[2].split(",")]
V = "w20"
GAMES = [
    "heat__2026.06.06_vs_Lakefront_SC_Sullivan_away",
    "heat__2026.05.31_vs_West_Seneca_Sc_away_14.40",
    "heat__2025.07.22_vs_Fairport_away",
]
SHORT = {
    GAMES[0]: "Sullivan 06.06",
    GAMES[1]: "West Seneca 05.31",
    GAMES[2]: "Fairport 2025.07.22",
}
iv = json.loads((Path(sys.argv[3])).read_text())
rep = {s: json.loads((R / f"bench_s{s}.json").read_text()) for s in seeds}


def mean(x):
    return sum(x) / len(x)


def valid(s, g):
    d = rep[s][g]
    bad = {tuple(i["stretch"]) for i in d["invalid_stretches"]}
    return {tuple(x) for x in d["stretches"]} - bad


common = {g: set.intersection(*[valid(s, g) for s in seeds]) for g in GAMES}
out = {"seeds": seeds, "per_game": {}, "weighted": {}, "counts": {}, "invalid": {}}


def sel(rows, g):  # moments whose stretch is valid for every seed
    return [
        r
        for r in rows
        if any(a <= r["t"] <= b and a == r["stretch"] for (a, b) in common[g])
    ]


tab = collections.defaultdict(dict)
for s in seeds:
    for g in GAMES:
        d = rep[s][g]
        f = sel(d["variants"][V]["framed"], g)
        rw = sel(
            d["variants"][V]["rows"]
            if False
            else [dict(x, stretch=x["clip"]) for x in d["variants"][V]["rows"]],
            g,
        )
        stl = sel(d["stationary_fixed"]["framed"], g)
        tab[s][g] = {
            "n_scored": len(f),
            "prod": mean([x["in_frame"] for x in f]),
            "fixed52": mean([x["in_frame_fixed"] for x in f]),
            "still": mean([x["in_frame"] for x in stl]),
            "found_any": mean([x["answered"] for x in rw]),
            "found_right": mean([x["kind"] == "correct" for x in rw]),
            "n_noball": len(
                [
                    e
                    for e in d["variants"][V]["empty_rows"]
                    if any(a <= e["t"] <= b for (a, b) in common[g])
                ]
            ),
            "claims_no_ball": None,
        }
        out["invalid"][f"s{s}/{g}"] = d["invalid_stretches"]
keys = ["prod", "fixed52", "still", "found_any", "found_right"]
for g in GAMES:
    out["per_game"][g] = {s: tab[s][g] for s in seeds}
for k in keys:
    per = [mean([tab[s][g][k] for g in GAMES]) for s in seeds]
    out["weighted"][k] = {
        "per_seed": dict(zip(seeds, per, strict=True)),
        "mean": mean(per),
        "min": min(per),
        "max": max(per),
        "sd": st.stdev(per) if len(per) > 1 else None,
    }
    for g in GAMES:
        v = [tab[s][g][k] for s in seeds]
        out["per_game"][g][k] = {
            "mean": mean(v),
            "min": min(v),
            "max": max(v),
            "sd": st.stdev(v) if len(v) > 1 else None,
        }
# counts
for g in GAMES:
    ids = [(e["t"]) for e in rep[seeds[0]][g]["variants"][V]["framed"]]
    sets = [
        sorted(x["t"] for x in sel(rep[s][g]["variants"][V]["framed"], g))
        for s in seeds
    ]
    out["counts"][g] = {
        "labelled_asked": 100,
        "cannot_tell": len(iv["games"][g].get("cannot_tell", [])),
        "scored_per_seed": [len(x) for x in sets],
        "scored_moments_same_across_seeds": all(x == sets[0] for x in sets),
        "no_ball_visible_unscored": tab[seeds[0]][g]["n_noball"],
        "stretches_valid": len(common[g]),
        "stretches_planned": len(rep[seeds[0]][g]["stretches"]),
    }
Path(R / "summary.json").write_text(json.dumps(out, indent=1))


def pct(x):
    return "n/a" if x is None else f"{100 * x:.1f}"


print("| game | scored | prod | fixed 52 | still 52 | found any | found right |")
print("|---|---|---|---|---|---|---|")
for g in GAMES:
    p = out["per_game"][g]
    n = out["counts"][g]["scored_per_seed"][0]
    print(
        f"| {SHORT[g]} | {n} | "
        + " | ".join(
            f"{pct(p[k]['mean'])} ({pct(p[k]['min'])}-{pct(p[k]['max'])})" for k in keys
        )
        + " |"
    )
w = out["weighted"]
print(
    "| equal-weight 3 games | | "
    + " | ".join(
        f"{pct(w[k]['mean'])} ({pct(w[k]['min'])}-{pct(w[k]['max'])}, sd {pct(w[k]['sd'])})"
        for k in keys
    )
    + " |"
)
print()
print(
    "per seed weighted:",
    {k: {s: pct(v) for s, v in w[k]["per_seed"].items()} for k in keys},
)
print()
print("per seed per game prod/fixed/found_right:")
for g in GAMES:
    print(
        SHORT[g],
        {
            s: (
                pct(tab[s][g]["prod"]),
                pct(tab[s][g]["fixed52"]),
                pct(tab[s][g]["found_right"]),
            )
            for s in seeds
        },
    )
print(json.dumps(out["counts"], indent=0))
print("invalid:", {k: v for k, v in out["invalid"].items() if v})
