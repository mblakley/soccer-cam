# ruff: noqa: C408
"""Per-second low-frequency audio features for wind scoring (non-generative DSP only).

Runs on the server (paths below are its F:/G: drives); ``wind_rating.py`` scores the output.

Samples K short windows per segment through PyAV (seek, decode audio only), keeps those whose
centre lies in active play (game.json game_state first_half/second_half) when phases exist, and
writes per-second band energies. Usage: audio_extract.py OUT_DIR [game_id ...]
"""

import glob
import json
import os
import sys
import time

import av
import numpy as np

METHOD = "audio_lf"
VERSION = 1
K_PER_SEG = 25  # windows per segment
WIN_S = 6  # seconds per window
LF = (20.0, 200.0)
TOT = (20.0, 8000.0)


def active_ranges(segs, state):
    offs = {s["seg"]: int(s["global_offset"]) for s in segs}
    out = []
    for ph in state or []:
        if ph.get("phase") in ("first_half", "second_half"):
            s, e = ph.get("start"), ph.get("end")
            if s and e and s[0] in offs and e[0] in offs:
                out.append((offs[s[0]] + int(s[1]), offs[e[0]] + int(e[1])))
    return out


def band_feats(x, sr):
    n = len(x) // sr
    res = []
    freqs = np.fft.rfftfreq(sr, 1.0 / sr)
    hi = min(TOT[1], sr / 2 - 1)
    lf = (freqs >= LF[0]) & (freqs < LF[1])
    tot = (freqs >= TOT[0]) & (freqs < hi)
    win = np.hanning(sr)
    for i in range(n):
        seg = x[i * sr : (i + 1) * sr] * win
        p = np.abs(np.fft.rfft(seg)) ** 2
        e_lf = float(p[lf].sum())
        e_tot = float(p[tot].sum()) + 1e-20
        res.append(
            [
                e_lf / e_tot,
                10 * np.log10(e_lf / sr / sr + 1e-20),
                10 * np.log10(e_tot / sr / sr + 1e-20),
            ]
        )
    return res


def read_window(path, t0, dur):
    c = av.open(path)
    try:
        st = c.streams.audio[0]
        sr = st.rate
        c.seek(int(t0 / st.time_base), stream=st, any_frame=False, backward=True)
        chunks = []
        got = 0.0
        for fr in c.decode(st):
            ts = float(fr.pts * st.time_base)
            a = fr.to_ndarray()
            nch = len(fr.layout.channels)
            a = (
                a.mean(axis=0)
                if (a.ndim == 2 and fr.format.is_planar)
                else a.reshape(-1, nch).mean(axis=1)
            )
            scale = {
                "s16": 32768.0,
                "s16p": 32768.0,
                "s32": 2147483648.0,
                "s32p": 2147483648.0,
                "u8": 128.0,
            }.get(fr.format.name, 1.0)
            a = a.astype(np.float32) / scale
            end = ts + len(a) / sr
            if end <= t0:
                continue
            if ts < t0:
                a = a[int((t0 - ts) * sr) :]
            chunks.append(a)
            got += len(a) / sr
            if got >= dur:
                break
        if not chunks:
            return None, sr
        return np.concatenate(chunks)[: int(dur * sr)], sr
    finally:
        c.close()


def do_game(gid, out_dir):
    outp = os.path.join(out_dir, gid + ".json")
    if os.path.exists(outp):
        old = json.load(open(outp))
        if old.get("method") == METHOD and old.get("version") == VERSION:
            return "skip"
    gp = rf"F:\gamedata\{gid}\game.json"
    if os.path.exists(gp):
        vd = json.load(open(gp, encoding="utf-8")).get("video")
    else:  # games not in the derived read-cache: look beside the videos
        extra = json.load(open(r"G:\pipeline_work\test\wind\extra.json"))
        vd = next((e["vd"] for e in extra if e["gid"] == gid), None)
    rec = dict(
        game_id=gid,
        method=METHOD,
        version=VERSION,
        video_dir=vd,
        k_per_seg=K_PER_SEG,
        win_s=WIN_S,
        lf_band=LF,
        tot_band=TOT,
        date=time.strftime("%Y-%m-%d"),
    )
    if (
        not vd
        or not os.path.isdir(vd)
        or not os.path.exists(os.path.join(vd, "game.json"))
    ):
        rec["status"] = "no_video_dir"
        json.dump(rec, open(outp, "w"))
        return rec["status"]
    g = json.load(open(os.path.join(vd, "game.json"), encoding="utf-8"))
    segs = g.get("segments", [])
    ranges = active_ranges(segs, g.get("game_state"))
    rec["phases"] = (
        "human"
        if any(p.get("source") == "human" for p in (g.get("game_state") or []))
        else ("detected" if ranges else "none")
    )
    rec["active_ranges"] = ranges
    mp4s = [f for f in os.listdir(vd) if f.lower().endswith(".mp4")]
    comb = os.path.join(vd, "combined.mp4") if "combined.mp4" in mp4s else None
    wins = []
    rec["audio"] = None
    t_start = time.time()
    nseg_ok = 0
    for s in segs:
        stem = s["seg"]
        cand = [os.path.join(vd, f) for f in mp4s if f.startswith(stem)]
        fps = float(s.get("fps") or 20.0)
        nfr = int(s["frames"])
        off = int(s["global_offset"])
        if cand:
            path, tbase = cand[0], 0.0
        elif comb:
            path, tbase = comb, off / fps
        else:
            continue
        dur = nfr / fps
        centres = [dur * (i + 0.5) / K_PER_SEG for i in range(K_PER_SEG)]
        for c in centres:
            gf = off + int(c * fps)
            if ranges and not any(lo <= gf < hi for lo, hi in ranges):
                continue
            t0 = max(0.0, c - WIN_S / 2)
            try:
                x, sr = read_window(path, tbase + t0, WIN_S)
            except Exception as e:  # noqa: BLE001
                rec.setdefault("errors", []).append(
                    f"{stem}@{t0:.0f}: {type(e).__name__}: {e}"[:160]
                )
                if "no_audio" not in rec and isinstance(e, IndexError):
                    rec["audio"] = "none"
                    break
                continue
            if x is None or len(x) < sr * 2:
                continue
            rec["audio"] = rec["audio"] if rec["audio"] not in (None,) else dict(sr=sr)
            wins.append(
                dict(
                    seg=stem,
                    t=round(t0, 2),
                    gf=gf,
                    feats=[[round(v, 4) for v in r] for r in band_feats(x, sr)],
                )
            )
        if rec["audio"] == "none":
            break
        nseg_ok += 1
    rec["segments_total"] = len(segs)
    rec["segments_read"] = nseg_ok
    rec["windows"] = wins
    rec["status"] = "no_audio" if rec["audio"] in (None, "none") and not wins else "ok"
    rec["seconds"] = round(time.time() - t_start, 1)
    json.dump(rec, open(outp, "w"))
    return f"{rec['status']} w={len(wins)} t={rec['seconds']}s"


if __name__ == "__main__":
    out_dir = sys.argv[1]
    os.makedirs(out_dir, exist_ok=True)
    ids = sys.argv[2:] or [
        os.path.basename(p)
        for p in sorted(glob.glob(r"F:\gamedata\*"))
        if os.path.isdir(p)
    ]
    for gid in ids:
        try:
            print(gid, do_game(gid, out_dir), flush=True)
        except Exception as e:  # noqa: BLE001
            print(gid, "ERROR", type(e).__name__, e, flush=True)
