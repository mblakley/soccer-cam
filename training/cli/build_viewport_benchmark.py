"""Whole-game viewport BENCHMARK: best-of AutoCam + human corrections (Mark 2026-07-07).

Fuses two reference tiers into one per-frame ball-position benchmark covering the
ENTIRE video, so our homegrown viewport can be measured game-wide instead of only on
labeled clips:

- **tier A (human):** every consolidated human ball label — authoritative, mostly the
  corrected far/hard frames AutoCam gets wrong.
- **tier B (autocam):** AutoCam's TOP high-confidence detection on frames inside
  sustained SELF-CONSISTENT stretches — where its viewport verifiably follows its own
  detections. Calibrated 2026-07-06 (EXP-BALL-33): such stretches score 0.94-1.00
  ball-in-viewport against human GT, so they can carry the benchmark unreviewed.
  The reference point is the DETECTION (AutoCam's ball estimate), not the smoothed
  viewport center (which lags by design).

Frames in neither tier (AutoCam loss windows without human labels) are honestly
UNKNOWN — excluded, and countable as the remaining labeling frontier. Human
``not_visible`` frames are emitted as ``none`` rows (nobody should be scored there).

Output: ``viewport_benchmark.jsonl`` rows ``{g, x, y, tier}`` (or ``{g, tier:
"none"}``) next to the video + a provenance README. Idempotent (--force to rebuild).

    python -m training.cli.build_viewport_benchmark \
      --game-dir "F:/Heat_2012s/2026.05.31 - vs Spencerport gold 2 (away)"
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np

SELF_CONSISTENT_ELLIPSE = (1200.0, 500.0)  # nominal rendered-viewport half extents


def autocam_self_consistency(
    vp: dict[int, tuple[float, float]],
    dets: dict[int, list],
    *,
    conf_floor: float = 0.3,
    window: int = 160,
    min_frac: float = 0.8,
) -> dict[int, tuple[float, float]]:
    """Tier-B frames: ``{g: top-det xy}`` where the viewport tracks its own
    detections >= ``min_frac`` of the surrounding ±``window`` source frames."""
    hw, hh = SELF_CONSISTENT_ELLIPSE
    agree: dict[int, bool] = {}
    top: dict[int, tuple[float, float]] = {}
    for g, rows in dets.items():
        if g not in vp:
            continue
        good = [c for c in rows if float(c[2]) >= conf_floor]
        if not good:
            continue
        t = max(good, key=lambda c: float(c[2]))
        top[g] = (float(t[0]), float(t[1]))
        vx, vy = vp[g]
        agree[g] = ((top[g][0] - vx) / hw) ** 2 + ((top[g][1] - vy) / hh) ** 2 <= 1.0
    ks = np.asarray(sorted(agree), int)
    if not len(ks):
        return {}
    vals = np.asarray([agree[int(g)] for g in ks], float)
    csum = np.concatenate([[0.0], np.cumsum(vals)])
    out: dict[int, tuple[float, float]] = {}
    for idx, g in enumerate(ks):
        lo = int(np.searchsorted(ks, g - window))
        hi = int(np.searchsorted(ks, g + window, side="right"))
        n = hi - lo
        if n >= 20 and (csum[hi] - csum[lo]) / n >= min_frac and agree[int(g)]:
            out[int(g)] = top[int(g)]
    return out


def meta_path(bench: Path) -> Path:
    """The record written beside ``viewport_benchmark.jsonl``."""
    return bench.with_name(bench.stem + ".meta.json")


def _person_labels(gd: Path, gj: dict, excl) -> tuple[dict, set]:
    from training.data_prep import reference_label_dataset as dd

    return dd.load_game_person_labels(gd, gj, excl)


def read_benchmark(bench: Path, game_dir: Path) -> list[dict]:
    """The rows of a cached benchmark, for every scorer that reads one: refused unless its
    record (written by :func:`main` beside it) is for this game, matches these bytes, names the
    current exclusion list (DECISIONS 2026-12-05 (g)), and was built from the game's CURRENT
    person labels (their digest is recomputed here). A benchmark built before the list carries
    listed verdicts in its human tier; one built before EXP-PROV-3 may carry reference rows."""
    from training.data_prep import reference_label_dataset as dd

    gd = Path(game_dir)
    gj = json.loads((gd / "game.json").read_text(encoding="utf-8", errors="ignore"))
    game_id = gj["game_id"]
    data = bench.read_bytes()
    mp = meta_path(bench)
    if not mp.exists():
        raise SystemExit(
            f"{bench}: no {mp.name} (built before the exclusion list); rebuild it with "
            "build_viewport_benchmark --force"
        )
    meta = json.loads(mp.read_text(encoding="utf-8"))
    if meta.get("game_id") != game_id:
        raise SystemExit(f"{bench}: built for {meta.get('game_id')}, not {game_id}")
    if meta.get("sha256") != hashlib.sha256(data).hexdigest():
        raise SystemExit(f"{bench}: changed since its record was written; rebuild it")
    dd.require_exclusion_record(meta.get("excluded_targets"), str(bench))
    if meta.get("lineage") != dd.CLEAN:
        # a cache built before this lineage may hold a listed frame in its AutoCam tier, and
        # its human digest (rounded then) can equal today's: refused, never re-read
        raise SystemExit(
            f"{bench}: recorded before lineage {dd.CLEAN} (its AutoCam tier was not filtered "
            "by the exclusion list); rebuild it with build_viewport_benchmark --force"
        )
    excl = dd.TargetExclusions()
    hb, hn = _person_labels(gd, gj, excl)
    if meta.get("human_labels_sha256") != dd.human_labels_digest(hb, hn):
        raise SystemExit(
            f"{bench}: its human tier was not built from {game_id}'s current person labels "
            "(edited since, or built before they were recorded); rebuild it with --force"
        )
    rows = [json.loads(ln) for ln in data.decode("utf-8").splitlines() if ln.strip()]
    listed = excl.listed_frames(dd.seg_offsets(gj["segments"]))
    bad = sorted(int(r["g"]) for r in rows if int(r["g"]) in listed)
    if bad:
        raise SystemExit(
            f"{bench}: rows on frames the exclusion list names ({bad[:5]}); rebuild it with "
            "build_viewport_benchmark --force"
        )
    return rows


def scoring_benchmark(
    bench: Path, game_dir: Path, *, opt_out: bool, flag: str
) -> dict[int, dict] | None:
    """The benchmark rows a scorer scores against (``{frame: row}``, tier ``none`` left out),
    or None only when the operator opted out with ``flag``. A missing benchmark, or one with
    no scorable row, is refused: a score must never silently become "no score"."""
    if opt_out:
        return None
    if not bench.exists():
        raise SystemExit(
            f"{Path(game_dir).name}: no {bench.name} to score against; build it, or pass "
            f"{flag} to run without benchmark scores"
        )
    rows = {
        int(r["g"]): r
        for r in read_benchmark(bench, game_dir)
        if r.get("tier") != "none"
    }
    if not rows:
        raise SystemExit(
            f"{bench}: no scorable row (empty, or every row tier none); rebuild it, or pass "
            f"{flag} to run without benchmark scores"
        )
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--game-dir", required=True)
    ap.add_argument("--conf-floor", type=float, default=0.3)
    ap.add_argument("--window", type=int, default=160)
    ap.add_argument("--min-frac", type=float, default=0.8)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    from training.data_prep import reference_label_dataset as dd

    gd = Path(args.game_dir)
    out = gd / "viewport_benchmark.jsonl"
    if out.exists() and not args.force:
        raise SystemExit(f"{out} exists (idempotent) — use --force to rebuild")
    gj = json.loads((gd / "game.json").read_text(encoding="utf-8", errors="ignore"))
    offs = dd.seg_offsets(gj["segments"])
    excl = dd.TargetExclusions()
    hb, hn = _person_labels(gd, gj, excl)  # a person's rows only (EXP-PROV-3)
    vp: dict[int, tuple[float, float]] = {}
    vpp = gd / "autocam_viewport.jsonl"
    if vpp.exists():
        for ln in vpp.read_text(encoding="utf-8", errors="ignore").splitlines():
            if ln.strip():
                r = json.loads(ln)
                g = offs.get(r.get("seg"))
                if g is not None:
                    vp[g + int(r["f"])] = (float(r["x"]), float(r["y"]))
    dets = (
        dd.load_detections(gd / "autocam_detections.jsonl", offs)
        if (gd / "autocam_detections.jsonl").exists()
        else {}
    )
    tier_b = autocam_self_consistency(
        vp,
        dets,
        conf_floor=args.conf_floor,
        window=args.window,
        min_frac=args.min_frac,
    )

    # the AutoCam tier never scores a listed frame (its verdict was withdrawn)
    tier_b = excl.drop_final_labels(gj["game_id"], offs, tier_b)
    rows: dict[int, dict] = {}
    for g, xy in tier_b.items():
        rows[g] = {
            "g": g,
            "x": round(xy[0], 1),
            "y": round(xy[1], 1),
            "tier": "autocam",
        }
    for g in hn:  # human not_visible: nobody scores here
        rows[g] = {"g": int(g), "tier": "none"}
    for g, xy in hb.items():  # human labels override everything
        rows[g] = {
            "g": int(g),
            "x": round(float(xy[0]), 1),
            "y": round(float(xy[1]), 1),
            "tier": "human",
        }
    ordered = [rows[g] for g in sorted(rows)]
    # the record certifies the bytes written here, hashed from memory: the old record goes
    # first, the rows and then the record are each replaced in one step
    data = "".join(json.dumps(r) + "\n" for r in ordered).encode("utf-8")
    meta_path(out).unlink(missing_ok=True)
    tmp = out.with_name(out.name + f".tmp{os.getpid()}")
    tmp.write_bytes(data)
    tmp.replace(out)
    mtmp = meta_path(out).with_name(meta_path(out).name + f".tmp{os.getpid()}")
    mtmp.write_text(
        json.dumps(
            {
                "game_id": gj["game_id"],
                "sha256": hashlib.sha256(data).hexdigest(),
                "human_labels_sha256": dd.human_labels_digest(hb, hn),
                "excluded_targets": excl.summary(),
                "lineage": dd.CLEAN,
            },
            indent=1,
        ),
        encoding="utf-8",
    )
    mtmp.replace(meta_path(out))
    n_h = sum(1 for r in ordered if r["tier"] == "human")
    n_a = sum(1 for r in ordered if r["tier"] == "autocam")
    n_n = sum(1 for r in ordered if r["tier"] == "none")
    total = int(gj.get("total_frames") or (max(rows) if rows else 0))
    (gd / "README.benchmark.md").write_text(
        f"# viewport_benchmark.jsonl — {gd.name}\n\n"
        "Per-frame game-ball reference: BEST-OF AutoCam + human corrections "
        "(design: Mark 2026-07-07).\n\n"
        f"- tier `human`: {n_h} frames — consolidated ball_labels.jsonl, authoritative.\n"
        f"- tier `autocam`: {n_a} frames — AutoCam's top detection (conf >= "
        f"{args.conf_floor}) inside self-consistent viewport stretches "
        f"(>= {args.min_frac:.0%} of ±{args.window} frames; calibrated 0.94-1.00 "
        "vs human GT, EXP-BALL-33).\n"
        f"- tier `none`: {n_n} frames — human 'not visible'.\n"
        f"- remaining ~{max(total - len(ordered), 0)} frames: UNKNOWN "
        "(AutoCam loss windows without human labels) — the labeling frontier.\n\n"
        "Built by `training/cli/build_viewport_benchmark.py` (idempotent; --force to "
        "rebuild). Consumed by `training/cli/replay_fullgame.py --benchmark`.\n"
    )
    print(
        f"{gd.name}: benchmark {len(ordered)} rows "
        f"(human {n_h}, autocam {n_a}, none {n_n}) of ~{total} frames "
        f"-> coverage {(n_h + n_a) / max(total, 1):.1%}"
    )


if __name__ == "__main__":
    main()
