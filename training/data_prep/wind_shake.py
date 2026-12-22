# ruff: noqa: C408
"""Measured camera shake from video (phase correlation of static field-band patches); measures only,
never stabilizes. Per sampled window: per-frame (dx, dy) of the left/centre/right band patches
against the segment's first frame, in SOURCE pixels. Windows are the audio windows chosen by
audio_extract (gust = loudest low-frequency seconds, random = seeded).
Run from the repo root as ``python -m training.data_prep.wind_shake`` (server run used a copy of
``iso_warp.py`` beside the script; same ``BandStabilizer``).
Usage: wind_shake.py AUDIO_DIR OUT_DIR N_GUST N_RAND game_id ...
"""

import json
import os
import random
import sys
import time

import av  # noqa: E402
import cv2  # noqa: E402
import numpy as np  # noqa: E402

from video_grouper.inference.iso_warp import BandStabilizer  # noqa: E402

PRE = 4  # pre-downscale of the band (source px per band px before BandStabilizer's own downscale of 2)
METHOD = "shake_bandpatch"
VERSION = 3


class Bands(BandStabilizer):
    def bands(self, gray):
        """[(dx, dy, response)] per left/centre/right patch vs the anchor, band px."""
        out = []
        for ref, cur, win in zip(
            self._anchor, self._patches(gray), self._win, strict=False
        ):
            (dx, dy), resp = cv2.phaseCorrelate(ref, cur, win)
            out.append((dx * self.downscale, dy * self.downscale, float(resp)))
        return out


def band_of(frame, y0, y1):
    g = frame.to_ndarray(format="gray")[y0:y1]
    return cv2.resize(
        g, (g.shape[1] // PRE, g.shape[0] // PRE), interpolation=cv2.INTER_AREA
    )


def decode_from(path, t0, t1, y0, y1, st_cb):
    c = av.open(path)
    try:
        st = c.streams.video[0]
        st.thread_type = "AUTO"
        c.seek(int(t0 / st.time_base), stream=st, backward=True)
        n = 0
        for fr in c.decode(st):
            t = float(fr.pts * st.time_base)
            if t < t0 - 1e-3:
                continue
            if t > t1:
                break
            yield t, band_of(fr, y0, y1)
            n += 1
    finally:
        c.close()


def pick(wins, n_gust, n_rand, seed):
    ranked = sorted(wins, key=lambda w: -max(f[1] for f in w["feats"]))
    chosen, used = [], []
    for w in ranked:
        if len([c for c in chosen if c[1] == "gust"]) >= n_gust:
            break
        if any(w["seg"] == u["seg"] and abs(w["t"] - u["t"]) < 30 for u in used):
            continue
        chosen.append((w, "gust"))
        used.append(w)
    rest = [
        w
        for w in wins
        if not any(w["seg"] == u["seg"] and abs(w["t"] - u["t"]) < 30 for u in used)
    ]
    rng = random.Random(seed)
    rng.shuffle(rest)
    for w in rest:
        if len([c for c in chosen if c[1] == "rand"]) >= n_rand:
            break
        if any(w["seg"] == u["seg"] and abs(w["t"] - u["t"]) < 30 for u in used):
            continue
        chosen.append((w, "rand"))
        used.append(w)
    return chosen


def do_game(gid, adir, odir, n_gust, n_rand):
    outp = os.path.join(odir, gid + ".json")
    a = json.load(open(os.path.join(adir, gid + ".json")))
    if a.get("status") != "ok" or not a["windows"]:
        return "no audio windows"
    vd = a["video_dir"]
    g = json.load(open(os.path.join(vd, "game.json"), encoding="utf-8"))
    poly = g.get("field_polygon")
    if not poly:
        g0 = json.load(open(rf"F:\gamedata\{gid}\game.json", encoding="utf-8"))
        poly = g0.get("polygon")
    if not poly:
        return "no polygon"
    segs = {s["seg"]: s for s in g["segments"]}
    h = next(iter(segs.values()))["h"]
    ys = [p[1] for p in poly]
    y0 = max(0, int(min(ys)) - 100) // PRE * PRE
    y1 = min(h, int(max(ys)) + 100) // PRE * PRE
    rec = dict(
        game_id=gid,
        method=METHOD,
        version=VERSION,
        pre=PRE,
        rows=[y0, y1],
        rotation=g.get("video_rotation"),
        windows=[],
        date=time.strftime("%Y-%m-%d"),
    )
    mp4s = [f for f in os.listdir(vd) if f.lower().endswith(".mp4")]
    for w, kind in pick(a["windows"], n_gust, n_rand, seed=sum(map(ord, gid))):
        cand = [os.path.join(vd, f) for f in mp4s if f.startswith(w["seg"])]
        if not cand:
            continue
        path = cand[0]
        stab = Bands(downscale=2, max_shift=400.0, min_response=0.0)
        try:
            ref = next(iter(decode_from(path, 0.0, 1.0, y0, y1, None)))[1]
        except StopIteration:
            continue
        stab.set_anchor(ref)
        t_dec = t_est = 0.0
        rows, ts, glob, dif = [], [], [], []
        hist = []  # (band, (gx, gy)) of the last frames, band px
        prev_g = (0.0, 0.0)
        t_a = time.time()
        for t, band in decode_from(path, w["t"], w["t"] + 6.0, y0, y1, None):
            t_b = time.time()
            t_dec += t_b - t_a
            bs = stab.bands(band)
            t_a = time.time()
            t_est += t_a - t_b
            ts.append(round(t, 3))
            good = [(b[0], b[1]) for b in bs if b[2] >= 0.03]
            if good:
                prev_g = (
                    float(np.median([q[0] for q in good])),
                    float(np.median([q[1] for q in good])),
                )
            glob.append([round(prev_g[0] * PRE, 3), round(prev_g[1] * PRE, 3)])
            hist.append((band, prev_g))
            if len(hist) > 3:
                hist.pop(0)
            if len(hist) == 3:
                (b0, g0), (b2, g2) = hist[0], hist[2]
                raw = np.abs(b2.astype(np.float32) - b0.astype(np.float32))
                m = np.float32([[1, 0, g2[0] - g0[0]], [0, 1, g2[1] - g0[1]]])
                warped = cv2.warpAffine(
                    b0,
                    m,
                    (b0.shape[1], b0.shape[0]),
                    flags=cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_REPLICATE,
                )
                al = np.abs(b2.astype(np.float32) - warped.astype(np.float32))
                keep = al < np.percentile(al, 98)
                bb0 = cv2.GaussianBlur(b0, (0, 0), 1.0)
                bb2 = cv2.GaussianBlur(b2, (0, 0), 1.0)
                wb = cv2.warpAffine(
                    bb0,
                    m,
                    (b0.shape[1], b0.shape[0]),
                    flags=cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_REPLICATE,
                )
                rawb = np.abs(bb2.astype(np.float32) - bb0.astype(np.float32))
                alb = np.abs(bb2.astype(np.float32) - wb.astype(np.float32))
                kb = alb < np.percentile(alb, 98)
                dif.append(
                    [
                        round(float(raw[keep].mean()), 3),
                        round(float(al[keep].mean()), 3),
                        round(float(rawb[kb].mean()), 3),
                        round(float(alb[kb].mean()), 3),
                    ]
                )
            rows.append(
                [round(v * PRE if k < 2 else v, 3) for b in bs for k, v in enumerate(b)]
            )
        rec["windows"].append(
            dict(
                kind=kind,
                seg=w["seg"],
                t=w["t"],
                gf=w["gf"],
                audio_max_lf_db=max(f[1] for f in w["feats"]),
                n=len(rows),
                ts=ts,
                shifts=rows,
                glob=glob,
                diff2=dif,
                ms_decode=round(1000 * t_dec / max(1, len(rows)), 1),
                ms_est=round(1000 * t_est / max(1, len(rows)), 2),
            )
        )
    rec["cols"] = (
        "glob = median shift over usable patches (source px); diff2 = [raw, aligned] mean abs diff of frames t-2,t over non-player background (0-255); per frame: L dx,dy,resp, C dx,dy,resp, R dx,dy,resp (source px vs segment first frame)"
    )
    json.dump(rec, open(outp, "w"))
    return f"{len(rec['windows'])} windows"


if __name__ == "__main__":
    adir, odir, ng, nr = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
    os.makedirs(odir, exist_ok=True)
    for gid in sys.argv[5:]:
        t0 = time.time()
        try:
            print(
                gid,
                do_game(gid, adir, odir, ng, nr),
                round(time.time() - t0),
                "s",
                flush=True,
            )
        except Exception as e:  # noqa: BLE001
            print(gid, "ERROR", type(e).__name__, e, flush=True)
