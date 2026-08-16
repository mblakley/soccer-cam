# The userspace frame pump in `device` — why 7680×2160 tops out near 20 fps

Static RE of `sections/app_extracted/device` (aarch64, ET_EXEC, load base `0x400000`,
so **file offset = VMA − 0x400000** for all `.text`/`.rodata`), plus read-only `/proc`
sampling of the live camera at 192.168.86.24.

**Headline: the ~330 Mpix/s "bandwidth wall" is not a bandwidth wall.** There is no
memcpy of pixel data anywhere in the pump. The observed rate is a *sleep-quantised
polling period*: `T_frame ≈ k × 20 ms + w`, where 20 ms is a hardcoded `usleep`
constant and `w` is the per-iteration userspace work. 16.6 Mpix lands in the k=2 bin
(≈50 ms → 20 fps → 332 Mpix/s); 4.7 Mpix lands in the k=1 bin (≈20.8 ms → 48 fps →
226 Mpix/s). The two "pixel rates" differ by 47%, which is what you would expect from
bin quantisation and what you would *not* expect from a real bandwidth ceiling.

---

## 1. The graph, and where userspace sits in it

From `/proc/hdal/{vcap,vprc,venc}/info` (live) and the assertion strings in
`media/host/nvt98530/*.cpp` compiled into `device`:

```
VIDEOCAP 0 ──bound──► VIDEOPROC 0 (ISP, 3840x2160 NVX2, out depth 1) ─┐
VIDEOCAP 2 ──bound──► VIDEOPROC 1 (ISP, 3840x2160 NVX2, out depth 1) ─┤
                                                                      │ USERSPACE
                                            bc_stitch_main ◄──────────┘ pull ×2
                                                   │ push ×2
                                                   ▼
                              VIDEOPROC 2  pipe=VSP  in[0] bind_src (null)
                              out[0] 7680x2160 NVX2 depth 2
                              out[1]  256x2160 NVX2 depth 2  (seam strip)
                                                   │
                    ┌──────────────────────────────┴─── sometimes kernel-bound to
                    │ USERSPACE (when out[0] is unbound)   VIDEOENC_0_IN_0
                    ▼
             FUN_00481df0  pull(wait=0) → hd_videoenc_push_in_buf → VIDEOENC 0 in[0]

VIDEOPROC 3 ──bound──► VIDEOENC 0 in[1] (sub) and in[3] (ext)   ← never touches userspace
```

Two userspace hops exist, not one:

| hop | function | thread | always in path? |
|---|---|---|---|
| ISP ×2 → VSP in[0] | `FUN_00481800` | `bc_stitch_main` | **yes** — `VIDEOPROC 2 in[0] bind_src` is `(null)` in every sample |
| VSP out[0] → VENC in[0] | `FUN_00481df0` (thunk `0x00482470`) | a `bc_avencoder` thread (inferred) | only when `VIDEOPROC_2_OUT_0` is unbound |

`VIDEOPROC 2 out[0]`'s bind state **changes between builds** — it read
`VIDEOENC_0_IN_0` in one sample and `(null)` in another during the same session. The
VSP *input* is never bound, so `bc_stitch_main` cannot be bypassed.

## 2. The loops, with exact offsets

### `FUN_00481800` — `bc_stitch_main` (`prctl(PR_SET_NAME)` at `0x00481840`)

```c
for (;;) {
    lock(mtx);
    if (!stitching_enabled) { unlock; usleep(20000); continue; }   /* 0x481904 */
    rc0 = hd_videoproc_pull_out_buf(src0, &f0, 200);               /* 0x481924: mov w2,#0xc8  */
    rc1 = hd_videoproc_pull_out_buf(src1, &f1, 200);               /* 0x481950: mov w2,#0xc8  */
    if (rc0 || rc1) { release_what_we_got(); unlock; usleep(20000); continue; }
    if (llabs(f0.ts - f1.ts) >= 30001) { ... "drop main %u.%s frame to sync" ... }
    f0.tag = 'VSPE'; hd_videoproc_push_in_buf(vsp, &f0, 0, 0);     /* 0x4819f8 */
    f1.tag = 'VSPE'; hd_videoproc_push_in_buf(vsp, &f1, 0, 0);     /* 0x481a34 */
    hd_videoproc_release_out_buf(src0); hd_videoproc_release_out_buf(src1);
    unlock;
    sched_yield();                                                 /* 0x481b14 */
    usleep(10000);                                                 /* 0x481b18 */
}
```

### `FUN_00481df0` — VSP out[0] → VIDEOENC 0 in[0]

```c
for (;;) {
    if (!enabled) { usleep(20000); continue; }                     /* 0x481e54 */
    rc = hd_videoproc_pull_out_buf(vsp_out0, &frm, 0);             /* 0x481e7c: mov w2,#0x0  NON-BLOCKING */
    if (rc) {                                                      /* -0x38 / -0x0f silently ignored */
        usleep(20000);                                             /* 0x481e54 */
        continue;
    }
    hd_videoenc_push_in_buf(venc_in0, &frm, 0, 0);                 /* 0x481f18 -> FUN_00499e80 */
    gfx_scale(&frm, w, h, &scaled);                                /* 0x481f?? -> FUN_00480510 */
    hd_videoproc_push_in_buf(other, &scaled, ...);
    enqueue 200-byte descriptor into a std::deque
        (if full: usleep(1000) × up to 100)                        /* 0x4821e0 */
    hd_videoproc_release_out_buf(vsp_out0, &frm);
    /* NO SLEEP ON THE SUCCESS PATH — poll again immediately */
}
```

### Patch sites (verified byte-for-byte in `app_extracted/device`)

| file offset | VMA | bytes | instruction | meaning |
|---|---|---|---|---|
| `0x081904` | `0x00481904` | `00 c4 89 52` | `movz w0,#0x4e20` | `bc_stitch_main` miss sleep, 20 ms |
| `0x081b18` | `0x00481b18` | `00 e2 84 52` | `movz w0,#0x2710` | `bc_stitch_main` success sleep, 10 ms |
| `0x081e54` | `0x00481e54` | `00 c4 89 52` | `movz w0,#0x4e20` | **VSP→VENC pump miss sleep, 20 ms — the quantiser** |
| `0x0821e0` | `0x004821e0` | `00 7d 80 52` | `movz w0,#0x3e8` | queue-full retry, 1 ms |
| `0x081924`, `0x081950` | | `02 19 80 52` | `movz w2,#0xc8` | pull `wait_time` = 200 ms (blocking) |
| `0x081e7c` | `0x00481e7c` | `02 00 80 52` | `movz w2,#0x0` | pull `wait_time` = 0 (non-blocking) |

`movz w0,#imm16` encodes as `0x52800000 | (imm << 5)`; same-length 4-byte patch.

## 3. What the pump does *not* do

- **No pixel copy.** `hd_videoproc_pull_out_buf` = `FUN_005b65b0` issues
  `ioctl(isf_fd, 0xc020490c, &arg)` (`isf_unit_pull_data`) and copies out a 0x128-byte
  *descriptor*. Push is the mirror. No bounce buffer, no `memcpy` of frame data — the
  only `memcpy`s in `FUN_00481df0` move 200-byte descriptors into a `std::deque`.
- **No uncached-memcpy pathology.** `device` never faults in the frame pool:
  `VmSize 1.26 GB` vs `VmRSS 15.9 MB` (at 2500 s uptime) / `41 MB` (at 400 s). A single
  25 MB frame touched per iteration would dominate RSS. `hd_common_mem_flush_cache` /
  `_cache_sync` exist in the binary but are not on this path.
- **CPU is not the constraint.** `bc_stitch_main` accumulated `utime 332` + `stime 1923`
  ticks over 2501 s uptime = **0.9 % of one core**, 85 % of it in the kernel. A 500 MB/s
  memcpy would peg a core.
- **OSD is not why the pump exists.** OSD is a hardware stamp applied by the *encoder*:
  `hd_videoenc_open(enc_in_id, HD_MASK(i), &mask_path[i])` +
  `HD_VIDEOENC_PARAM_IN_STAMP_{BUF,IMG,ATTR}` / `IN_MASK_ATTR`
  (`Nvt52xAdapter_osd.cpp`, strings at `0x734f40`–`0x7353f8`). `/proc/hdal/venc/top`
  reports `do_osd ≈ 100 µs` on paths **0, 1 and 3** — including the two paths that are
  fully kernel-bound and never enter userspace. OSD therefore does not require, and
  does not explain, the userspace hop.

## 4. Threading and buffers

- Every `device` thread is `policy=0` (SCHED_OTHER), `nice=0`, `prio=20`, `rt_prio=0`.
  There is no realtime priority anywhere; a 20 ms sleep is a 20 ms sleep plus scheduler
  latency.
- One stitch thread. Three `bc_avencoder` threads.
- `VIDEOPROC 0/1 out[0] depth = 1` — the ISP has a **single** output buffer, so it cannot
  start frame N+1 until userspace releases frame N. `VIDEOPROC 2 out[0]/out[1] depth = 2`.
  ISF param `0x80001035` (`_vdoprc_iport_setqueuecount`, in[0] only) is the knob for the
  *input* queue count; it is not observed being set on stock.

## 5. The arithmetic, checked against live wakeup counts

`voluntary_ctxt_switches` per second is a direct count of blocking points per iteration.

Sample at uptime 467→505 s, main **unbound**, `VIDEOCAP 0 OUT NEW/PROC/PUSH = 25/25/25`
with zero drops (front end is clean at 25 fps):

| thread | wake/s | ÷ blocking points | iterations/s |
|---|---|---|---|
| `bc_stitch_main` | 47.27 | ÷2 (usleep + blocking pull) | **23.64** |
| `bc_avencoder` (838) | 71.87 | ÷3 (2 × miss-sleep + blocking push) | **23.96** |

An earlier sample on a different build gave 38.99 (÷2 = 19.5) and correspondingly ~59.6
(÷3 = 19.9). The two threads agree with each other to <2 % in both samples, and the
divisors are exactly what the decompiled loops predict.

Period model: `T = k × 20 ms + w`.
- 7680×2160, `w ≈ 10 ms` → `k=2` → 50 ms → **20.0 fps → 332 Mpix/s**
- 7680×2160, `w ≈ 2 ms` → `k=2` → 42 ms → 23.9 fps (the build sampled above)
- 4096×1152, `w ≈ 1 ms` → `k=1` → 21 ms → **48 fps → 226 Mpix/s**

The prior measurement "at 4.7 Mpix it polls 48/s" *is* the k=1 signature: 48 polls/s =
one 20 ms sleep per frame.

This also explains the insensitivity to the requested rate. Requesting 21 / 25 / 28 fps
moves the source period between 47.6 / 40 / 35.7 ms — all of which land in the same
`k=2` bin, so all three deliver 19.86 / 20.05 / 19.98 fps. And the docs' independent
observation that the gaps are "99.9 % on a 50 ms cadence, σ = 0.71 ms, 0 dropped frames"
is a software timer signature; a DDR bandwidth ceiling does not produce σ = 0.7 ms.

## 6. Where the real ceiling is

`/proc/hdal/venc/top`, `cur` values (the repeated lines' `avg` is an artifact — it is
always exactly `cur/4` because the file prints four times and only the first sample is
live):

| path | geometry | codec | hw time / frame |
|---|---|---|---|
| 0 | 7680×2160 | H265 | **35.79 ms** (min 35.37, max 36.64) |
| 1 | 1536×432 | H264 | 1.52 ms |
| 3 | 2560×720 | H264 | 4.16 ms |

The three share one H.26x engine. Combined: **41.46 ms per frame-set → 24.1 fps** is the
hardware ceiling with the current three-stream configuration. At 20 fps that is 82.9 %
duty — the "83 %" figure. `/proc/kdrv_vdocdc/chn_info` shows the path-0 reference buffer
at 25 067 520 bytes, consistent with 7680×2160 NV12.

So the encoder ceiling is ~24 fps, and the sleep quantisation is holding delivery at 20.
Removing the quantisation should move the bottleneck to the encoder, not to DDR.
