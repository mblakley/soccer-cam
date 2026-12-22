"""Loss episodes of one benchmark run and an automatic first cause for each (diagnostic).

usage: bench_episodes.py <folder with bench_s<N>.json and trace_s<N>.zip> <seed>

An episode is a run of consecutive scored moments (labels 1 s apart) where the ball was out of the
production frame or the loop's answer was not on it. The cause is read from the trace by rules at the
episode's first moment; labels exist once a second, so it is a coarse automatic reading, not a look
at the frames.
"""

import collections
import json
import math
import sys
import zipfile
from pathlib import Path

R = Path(sys.argv[1])
seed = int(sys.argv[2])
V = "w20"
rep = json.loads((R / f"bench_s{seed}.json").read_text())
z = zipfile.ZipFile(R / f"trace_s{seed}.zip")
recs = [json.loads(ln) for ln in z.open(z.namelist()[0])]
tr = {(r["game"], r["t"]): r for r in recs}
res = []
diffs = 0
tot = 0
for g, d in rep.items():
    v = d["variants"][V]
    fr = {x["t"]: x for x in v["framed"]}
    rows = {x["t"]: x for x in v["rows"]}
    cands = {int(k): c for k, c in d["tortoise_candidates"].items()}
    tot += len(fr)
    diffs += sum(x["in_frame"] != x["in_frame_fixed"] for x in fr.values())
    ts = sorted(fr)
    # episodes: runs of consecutive scored failures within one stretch, labels at most 25 frames apart
    ep, cur = [], None
    for t in ts:
        bad = (not fr[t]["in_frame"]) or rows[t]["kind"] != "correct"
        if (
            bad
            and cur
            and cur["stretch"] == fr[t]["stretch"]
            and t - cur["t"][-1] <= 25
        ):
            cur["t"].append(t)
        elif bad:
            cur = {"game": g, "stretch": fr[t]["stretch"], "t": [t]}
            ep.append(cur)
        else:
            cur = None
    for e in ep:
        t0 = e["t"][0]
        row = rows[t0]
        tolx = row["tol"]
        lab = row["label"]
        rec = tr.get((g, t0))
        looks = [k for k in (rec["looks"] if rec else []) if k["phase"] == "forward"]
        crop = looks[0]["crop"] if looks else None
        in_crop = bool(
            crop
            and crop[0] <= lab[0] <= crop[0] + crop[2]
            and crop[1] <= lab[1] <= crop[1] + crop[2]
        )
        # did B list the ball on the nearest tortoise search at or before t0 (within 3 s)?
        near = [k for k in cands if t0 - 60 <= k <= t0]
        b_has = None
        if near:
            k = max(near)
            b_has = any(
                math.hypot(c[0] - lab[0], c[1] - lab[1]) <= tolx for c in cands[k]
            )
        # a tortoise restart in the 3 s before t0 and what it picked
        restart = [
            r
            for tt in range(t0 - 60, t0 + 1)
            for r in [tr.get((g, tt))]
            if r and r["forward"] and r["forward"][2] == "tortoise"
        ]
        prev = [t for t in ts if t < t0 and fr[t]["stretch"] == fr[t0]["stretch"]]
        tp = max(prev) if prev else None
        # first event in (tp, t0]: a jump of the forward claim, a tortoise restart, or the claim dropping out
        ev = None
        last = None
        if tp is not None:
            for tt in range(tp + 1, t0 + 1):
                r = tr.get((g, tt))
                if not r:
                    continue
                f = r["forward"]
                if f is None:
                    if last is not None:
                        ev = ("dropped out", tt)
                        break
                    continue
                if f[2] == "tortoise":
                    ev = ("B restart", tt)
                    break
                if (
                    last is not None
                    and math.hypot(f[0] - last[0], f[1] - last[1]) > 120
                ):
                    ev = ("hare jumped", tt)
                    break
                last = f
        if fr[t0]["in_frame"] is False and row["kind"] == "correct":
            cause = "right claim, camera did not have the ball in frame"
        elif tp is None:
            cause = "wrong from the first scored moment of the stretch (lost in the lead-in or at the start)"
        elif row["kind"] == "none" and ev is None:
            cause = (
                "no claim (hare lost, B listed ball)"
                if b_has
                else "no claim (hare lost, B did not list the ball in the last 3 s)"
                if b_has is False
                else "no claim (hare lost, no B search in the last 3 s)"
            )
        elif ev and ev[0] == "B restart":
            cause = (
                "B restarted on something else (ball in B's list)"
                if b_has
                else "B restarted on something else (ball not in B's list)"
                if b_has is False
                else "B restarted on something else (no listing at that moment)"
            )
        elif ev and ev[0] == "hare jumped":
            cause = (
                "hare jumped to another peak (>120 px) with the ball in its crop"
                if in_crop
                else "hare jumped to another peak (>120 px), ball outside its crop"
            )
        elif ev and ev[0] == "dropped out":
            cause = (
                "claim dropped out (hare lost), later a wrong claim"
                if row["kind"] != "none"
                else "claim dropped out (hare lost, no claim at the moment)"
            )
        elif in_crop:
            cause = "hare took another object with the ball in its crop (no jump seen)"
        else:
            cause = (
                "drifted off the ball without a jump or restart (ball outside its crop)"
            )
        e["cause"] = cause
        e["n"] = len(e["t"])
        e["seconds"] = len(e["t"]) * 1.0
        e["source"] = row["source"]
        e["in_view_first"] = bool(row["in_view"])
    res += ep
c = collections.defaultdict(lambda: [0, 0.0])
for e in res:
    c[e["cause"]][0] += 1
    c[e["cause"]][1] += e["seconds"]
print(
    f"seed {seed}: {len(res)} episodes, {sum(e['n'] for e in res)} failed moments; in_frame != in_frame_fixed on {diffs}/{tot} moments"
)
for k, (n, s) in sorted(c.items(), key=lambda kv: -kv[1][1]):
    print(f"  {n:3d} ep {s:5.0f} s  {k}")
json.dump(res, open(R / f"episodes_s{seed}.json", "w"))
