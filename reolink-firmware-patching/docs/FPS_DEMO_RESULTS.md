# Duo 3 PoE sustained frame rate — measured results

Date: 2026-08-16. Camera 192.168.86.24. Recordings and ffprobe output:
`F:\archive\duo3_stitch\fps_demo\`. 4 of 6 permitted flashes used.

`measured_fps` is decoded frame count over the presentation-timestamp span,
`(frames-1)/(last_pts-first_pts)` — **never the container header**. Tool:
`verify/measure_clip_fps.py`. Every clip on this camera reports the *requested*
rate in its header regardless of what was encoded, so the header is worthless as
evidence: the 28-request clip says `25/1` while holding 19.98 fps of pictures.

## 1. Results

| # | Build (capture fps) | Main stream | Sub | **Measured fps** | Frames / span | Header | What bound it |
|---|---|---|---|---|---|---|---|
| 1 | 21 (as-found) | 7680×2160 | 20 | **19.856** | 896 / 45.075 s | `21/1` | userspace pump, ~330 Mpix/s |
| 2 | 21 + `constantFrameRate=1` | 7680×2160 | 20 | **19.899** | 897 / 45.027 s | `21/1` | same (exposure excluded) |
| 3 | **25** | 7680×2160 | 20 | **20.054** | 954 / 47.521 s | `25/1` | userspace pump, ~330 Mpix/s |
| 4 | **25**, live RTSP | 7680×2160 | — | **20.136** | 504 / 24.981 s | `50/1` | same — not the recorder |
| 5 | **28 requested**, sub shed | 7680×2160 | 4 | **19.983** | 929 / 46.440 s | `25/1` | sensor clamped 28→25; then pump |
| 6 | **25** | 4096×1152 | 20 | **22.170** | 1043 / 47.000 s | `25/1` | dual-sensor sync into stitcher |
| 7 | **25**, live RTSP | 4096×1152 | — | **22.179** | 554 / 24.934 s | `25/1` | same |
| 8 | **26 + sensor retimed** | 4096×1152 | 4 | **22.208** | 1043 / 46.920 s | `25/1` | same — retime bought nothing |

**Maximum achieved: 22.21 fps at 4096×1152** (#8), and 22.17 fps on the clean 25
build (#6) — the retime is within noise of it. At full 7680×2160 the best is
**20.14 fps**.

Neither 25 nor 28 fps is deliverable at 7680×2160. 25 fps *capture* is real and
verified at the sensor; it is lost downstream.

## 2. Where each stage tops out

Measured on the running camera with capture at 25 fps. Counters in
`/proc/hdal/*/info` are rolling per-second rates, not totals.

| Stage | Sustains | Evidence |
|---|---|---|
| Sensor | **25.00 fps** | `chgmode_fpsx100 2500`, VD interval 40.02 ms |
| `VIDEOCAP 0`/`2` out | 25/s, drop 0 | not a limit |
| Per-sensor ISP (`VIDEOPROC 0`) | 25/s, drop 0 | not a limit |
| **Dual-sensor sync → `VIDEOPROC 2` in** | **~45/s = 22.5 pairs/s** | expected 50/s; `isp_dev_get_sync_item: sync info not match` floods dmesg |
| VSP stitcher (`VIDEOPROC 2` out) | 22–23/s, drop 0 | follows its input |
| **Userspace pump → `VIDEOENC 0` in[0]** | **~330 Mpix/s** | see §3 |
| H.265 encoder | **~465 Mpix/s** | see §4 |

Two limits bind, depending on geometry:

- **7680×2160 (16.589 Mpix):** the pump. 330 / 16.589 = **19.9 fps**. Measured
  19.86–20.14 across four independent runs.
- **4096×1152 (4.719 Mpix):** the pump would allow 69.9 fps, so the
  dual-sensor sync stage binds at **~22.2 fps**. Measured 22.17–22.21.

## 3. The userspace pump, and why it is the thing to fix

`VIDEOENC 0` in[0] has `bind_src = (null)`, while in[1] and in[3] bind to
`VIDEOPROC_3`. The main stream is **not kernel-bound** — `device` pulls each
stitched frame from `VIDEOPROC 2` out[0] and pushes it into the encoder in
userspace. The sub and ext streams, being kernel-bound, track their source
cleanly; the main stream does not.

Evidence that this is a throughput limit and not a fixed 20 Hz timer:

| Main geometry | `VIDEOPROC 2` out (produced) | `USER PULL` | Delivered | Pump Mpix/s |
|---|---|---|---|---|
| 7680×2160 | 23/s, drop 0 | **20, drop 3** | 20.05 | 20.05 × 16.589 = **333** |
| 4096×1152 | 22/s, drop 0 | **48, drop 25** | 22.17 | 22.17 × 4.719 = 105 |

At 16.6 Mpix the pump saturates at ~333 Mpix/s and is the binding stage. At
4.7 Mpix it polls 48/s — more than the source produces — and stops binding. So
the "20 fps" is 330 Mpix/s of memory copy, not a hardcoded 20.

Corroborating detail: PTS deltas in clip #3 sit on the 40 ms capture grid
(704 gaps at 0.040 s, 169 at 0.080 s, 27 at 0.120 s), with a mean of 49.86 ms —
20.06 Hz of *delivered* frames sampled from a 25 Hz source.

It is not CPU: during recording, `top` reads **88.8 % idle** with `device` at
1.8 %. It is not the recorder: live RTSP measures 20.136 fps (#4), the same as
the recorded file. It is not the encoder (§4), and it is not exposure —
`constantFrameRate=1` moved the rate by +0.04 fps while halving the bitrate.

**What would fix it:** bind `VIDEOPROC_2 OUT_0` directly to `VIDEOENC_0 IN_0` in
the kernel, as the sub and ext streams already are, removing the userspace copy
from the path. That is a `device` change, not a driver one. Until then, full-res
main is capped near 20 fps no matter what the sensor does.

**This was tried — see `FPS_MAIN_BIND.md`.** The bind is issuable at runtime and
lifts delivered fps to 22.80, without breaking OSD, snapshots or the stitch, but
it restarts the camera within minutes because `device`'s pump keeps feeding the
same encoder input. It also cannot reach 25: dual-sensor frame pairing passes
only ~22.5 pairs/s, so removing the pump moves the wall from 19.9 to 22.5 and no
further.

## 4. The encoder is never the limit

`/proc/hdal/venc/top`, per-frame `hw` microseconds:

| Stream | Pixels | hw µs (cur/min/max) | Mpix/s |
|---|---|---|---|
| 7680×2160 H.265 | 16.589 M | 35818 / 35276 / 36554 | 463.1 |
| 4096×1152 H.265 | 4.719 M | 10116 / 9988 / 10370 | 466.4 |
| 2560×720 H.264 | 1.843 M | 4201 / 3949 / 4673 | 438.7 |
| 1536×432 H.264 | 0.664 M | 1545 / 1432 / 1773 | 429.5 |

One shared engine at **≈465 Mpix/s**. At the delivered 20.05 fps the main stream
uses 20.05 × 35.818 = 718 ms/s; with sub and ext that is **83 % duty**, so it has
headroom it never gets to use.

Shedding the substreams confirms it directly: dropping the sub from 20 fps to
4 fps freed ~25 ms/s of engine time and changed delivered fps by **−0.07**
(20.054 → 19.983, #3 vs #5). The engine was not the constraint.

This corrects the brief's premise. The encoder's 465 Mpix/s does imply 28.0 fps
for a lone 7680×2160 stream and 24.6 fps alongside sub+ext, but neither ceiling
is ever reached — the pump gives out first, ~140 Mpix/s earlier.

## 5. Target 2 — 28 fps at 7680×2160 is unreachable

Demonstrated on hardware. Build 4911 sets the capture hardcode to 28:

```
VIDEOCAP 0 IN FRAME   frc = 28/1          <- device asks for 28
/proc/kflow_sen/info  fpsxbase(dft(max), chgmode, cur) = (2500, 2500, 2500)
VD_TO_SIE0 intervals  40366 39736 39992 40220 39864 39941 us  -> 24.99 fps
```

The request reaches the driver and the sensor still runs 25.00. Recorded output
with sub shed: **19.983 fps** (#5).

The clamp is arithmetic, not policy. From `mode_basic_param`, identical in both
`nvt_sen_os08c10.ko` and `nvt_sen_os08c10_slave.ko`:

| Field | Value |
|---|---|
| HTS (`+128`) | 2592 |
| `min_vd` / VTS floor (`+136`) | 2314 |
| `dft_fps` (`+24`) | 2500 |
| readout height (`+48`) | **2162 rows** |
| MIPI lanes wired | 2 of 4 |
| `max_senmode` | **1** — one sensor mode, no cropped alternative |

`sen_calc_chgmode_vd_os08c10()` computes `vd = min_vd × dft_fps / fps` and forces
`fps = dft_fps` whenever `vd < min_vd`. With `fps = pclk/(HTS × VTS)` and VTS
floored by the 2162-row readout:

| fps | required VTS | vs 2162-row readout |
|---|---|---|
| 25.00 | 2314 | ok, 152 rows vblank |
| 26.00 | 2225 | ok, 63 rows vblank |
| 26.76 | 2162 | zero vblank — floor |
| **28.00** | **2066** | **96 rows short — impossible** |

28 fps would need the sensor to emit 2162 rows in 2066 line periods. It needs a
different HTS or a faster pixel clock — a re-derived sensor PLL — with only two
MIPI lanes to carry it. `build_fps_demo.sh` refuses any retime whose VTS would
fall below the readout height, so this is enforced at build time.

**Correction to `FIRMWARE_PATCH_NOTES.md` §15.** That section infers
`PCLK = 20 × 2592 × 2314 = 120 MHz` from a *delivered* 20.00 fps and concludes
21 fps is the full-height ceiling. Delivered is not capture (§3):
`/proc/kflow_sen/info` reports `pclk 150000000` and the mode table multiplies out
to 149.95 MHz. The full-height sensor ceiling is **26.7 fps, not 21.3**. §15 also
verified its 21 fps result via `r_frame_rate = 21/1` — the container header,
which is exactly the number that cannot be trusted.

## 6. Target 3 — the maximum, and why the sensor retime bought nothing

Build 4912 retimed both sensor drivers to `dft_fps = 2600 / min_vd = 2225`
(26.00 fps, 63 rows vblank). It took effect at both the driver and the sensor:

```
/proc/kflow_sen/info   fpsxbase(dft(max), chgmode, cur) = (2600, 2600, 2600)
i2c r_reg 0x380c/0x380d -> 0x0a20 = 2592   (HTS)
i2c r_reg 0x380e/0x380f -> 0x08b1 = 2225   (VTS, was 2314)
```

The sensor was genuinely reprogrammed. The frame rate did not move: VD intervals
averaged 40.35 ms = **24.79 fps**, and delivered output was 22.208 fps versus
22.170 on the unretimed build — within noise.

The reason is `tge_en = 1`. The **SoC timing generator drives VD and both sensors
run as slaves** (`nvt_sen_os08c10_slave` on both `sen_id 0` and `2`). Shortening
the sensor's own VTS makes it finish its readout earlier within a frame period
that the TGE still sets at ~40 ms. 40.35 ms of VD against a 17.28 µs line period
implies ~2335 lines — still the original ~2314, not the new 2225.

**So raising the capture rate past 25 requires retiming the TGE, not the sensor.**
The sensor-side work is done and reversible; the TGE period is programmed by the
videocap layer and was not located this session.

Trading rows for rate does help, but not via the sensor. `max_senmode = 1`, so
`4096×1152` is not a sensor mode — it is the same 3840×2160 readout scaled by the
VPE. It wins by taking the *pump* out of the binding position (§3), lifting
delivered from 20.1 to 22.2 fps. Above that, the dual-sensor sync stage binds at
~22.5 pairs/s and neither geometry nor capture rate moves it.

Ceiling summary at 2160 sensor rows:

| Limit | Value | Binds at |
|---|---|---|
| Userspace pump | ~330 Mpix/s | 7680×2160 → 19.9 fps |
| Dual-sensor sync | ~22.5 pairs/s | any geometry → 22.5 fps |
| Sensor (as shipped) | 25.00 fps | — |
| Sensor (physical, TGE permitting) | 26.7 fps | — |
| H.265 encoder | ~465 Mpix/s | 7680×2160 → 28.0 fps |

## 7. Camera state as left

| Item | State |
|---|---|
| Firmware | build 4910, capture 25 fps, stock sensor drivers (retime reverted) |
| Sensor | `chgmode 2500`, VD 40.02 ms = 24.99 fps |
| Encoder | main 7680×2160 @ 25 h265, sub 1536×432 @ 20 h264 |
| Recording | **disabled**, daemon in control, no `/mnt/sda/netstate/override` |
| Netstate log | `state -> home: recording DISABLED`, `clean: nothing to clean` |
| Mp4Record | 0 stub files |
| Root shell | `S36_RootShell` on 2323, running |
| ISP | `constantFrameRate` restored to 0 (as-found) |
| Left on card | `/mnt/sda/fpsdemo/*.mp4`, ~25 MB of test clips |

Every flashed pak passed `check_recording_default.sh` and the boot-chain
SHA-256 assertion before being written.

## 8. Tooling added

| File | Purpose |
|---|---|
| `builds/build_fps_demo.sh` | capture-fps + advertised-list patch, optional sensor retime that refuses any VTS below the readout height, **asserts loader/fdt/atf/uboot/kernel/ai SHA-256 identical to base and aborts if not** (the check `BRICK_POSTMORTEM.md` found missing from all six existing builders), strips the netstate-override assertion while keeping the 2323 root shell, no `LD_PRELOAD` |
| `verify/measure_clip_fps.py` | frame-count-over-PTS-span measurement, reporting the container header alongside so a claimed-vs-delivered gap is visible |

Operational notes for the next session:

- **The pak filename matters.** `UpgradePrepare` returns `check err` (rspCode −3)
  for a file not named `IPC_NT15NA416MP.<build>_<date>.Reolink-Duo-3-PoE.16MP.REOLINK*.pak`.
  This is not a busy-camera condition and rebooting does not help; the flash tool's
  "still busy, reboot and retry" advice is misleading.
- Changing main-stream geometry or frame rate restarts the video pipeline and
  drops the shell and RTSP for ~15–30 s. Wait before sampling.


---

# Addendum, 2026-08-16 — chasing 25 fps at 7680x2160

Objective: a consistent 25 fps at 7680x2160, recorded and streamed. **Not
achieved, and the reason is now pinned down.** Ceiling is ~20 fps, and the
binding stage is the userspace pump's throughput -- *not* its poll-miss sleep.
2 of 6 flashes used (one to test, one to revert).

## A1. Results

Every row is frame-count-over-PTS-span, recorded **and** live RTSP, at
7680x2160 capture 25:

| build | recorded fps | RTSP fps | IPP | VPRC1 IN | VPRC2 OUT | USER PULL | DDR |
|---|---|---|---|---|---|---|---|
| 4910 baseline | **20.054** | **20.136** | 99 / 66 | 25 drop 3 | 22 | 20 drop 2 | BUSY 92, 5118 MB/s |
| 4913 pump sleep 20 ms -> 2 ms | **20.013** | **19.964** | 99 / 66 | 25 drop 3 | 22 | 20 drop 2 | BUSY 91, 5012 MB/s |
| 4910 restored (final) | **20.004** | **20.041** | 99 / 66 | 25 drop 4 | 22 | 20 drop 3 | BUSY 92, 5118 MB/s |

## A2. The poll-miss sleep is not the quantiser -- falsified

The hypothesis was that `FUN_00481df0` pulls non-blocking and `usleep(20000)` on
every miss, quantising the frame period to `k x 20 ms + w` and landing on 50 ms.
All three sites were verified byte-for-byte in the *running* binary before
patching, and all three were changed to 2 ms:

| offset | before | after | site |
|---|---|---|---|
| `0x081904` | `movz w0,#20000` | `movz w0,#2000` | `bc_stitch_main` poll-miss |
| `0x081b18` | `movz w0,#10000` | `movz w0,#2000` | `bc_stitch_main` success |
| `0x081e54` | `movz w0,#20000` | `movz w0,#2000` | VSP->VENC pump poll-miss |

Confirmed live after flashing (`00 fa 80 52` at all three). Delivered fps moved
by **-0.04 recorded and -0.17 RTSP** — i.e. nothing.

The cadence evidence rules it out independently. If a fixed sleep were setting
the period, the inter-frame deltas would cluster tightly around 50 ms. They do
not, before or after:

| clip | mean delta | sigma | histogram |
|---|---|---|---|
| baseline | 49.66 ms | **17.33 ms** | 40 ms x198, 41 x75, 80 x57, 39 x55 |
| pump 2 ms | 49.92 ms | **17.05 ms** | 40 ms x153, 39 x68, 41 x65, 80 x45 |

The distribution is bimodal on the **40 ms capture grid** (take a frame / skip a
frame), not a 50 ms period with small jitter. sigma is 17 ms, not < 1 ms. The
20 ms sleep never set the cadence.

## A3. What the pump actually is: copy throughput

The pump consumes a fixed ~20 frames/s at 16.589 Mpix and that number does not
move when more frames are offered:

| main geometry | stitcher offers | pump takes | delivered |
|---|---|---|---|
| 7680x2160 (16.589 Mpix) | 22/s | **20, drop 2** | 20.0 |
| 7680x2160, ISP eased (A5) | **23/s** | **20, drop 3** | — |
| 4096x1152 (4.719 Mpix) | 22/s | **101, drop 79** | 22.2 |

At 4.7 Mpix the pump polls 101/s and mostly finds nothing — it is nowhere near
its limit. At 16.6 Mpix it saturates at 20/s. That is 20 x 16.589 = **332
Mpix/s**, the same figure measured three ways in the main document. A 16.589
Mpix NV12 frame is 24.9 MB; copied in and out that is ~49.8 MB per frame, so
20 fps is ~1.0 GB/s of pure copy traffic.

**Raising the offered rate does not raise the delivered rate.** That is the
definition of the binding stage, and it is throughput, not scheduling.

## A4. DDR — the "not DDR" call needs a correction

Raw numbers agree (`BUSY 92, EFF 52, UTI 48, 5118 MB/s`) but the conclusion does
not follow from comparing 5118 MB/s to a 10.66 GB/s theoretical peak. `EFF 52`
is the controller's efficiency: only ~52 % of theoretical is achievable, so the
practical ceiling is **~5.5 GB/s**, and 5118 MB/s is **~93 % of it**. `BUSY 92`
says the same thing directly.

DDR load also tracks main-stream size, which is what a copy-bound pump predicts:

| main geometry | DDR | pump state |
|---|---|---|
| 7680x2160 | BUSY 90-92, 4905-5118 MB/s | saturated, 20/s |
| 4096x1152 | **BUSY 79-80, 3732-3839 MB/s** | not saturated, polls 101/s |

So DDR is not comfortably clear — it is close to its effective ceiling exactly
when the pump is stuck, and it relaxes when the pump is not.

## A5. The ISP is a second, independent wall

`/proc/kdrv_ipp/utilization` reads `usage 99, fps 66` and `VIDEOPROC 1 IN` shows
`PUSH 25 drop 3-4 PROC 21-24` while `VIDEOPROC 0` drops zero — the splitter
starves the second sensor pipe, confirmed as described.

Two attempts to relieve it:

- **Runtime**: `isf_unit_set_state` on `VIDEOPROC 3` out[0]/out[1] returned
  `rc=0` and moved them out of START, but IPP stayed at `99/66` and VPRC1 kept
  dropping. Stopping the outputs does not stop the unit processing. It also left
  those ports in OPEN rather than START and broke the RTSP path until a restart
  — do not use this as a throttle.
- **Config**: `/mnt/para/0_3_enc.cfg` is entirely zeroed, which is the shape of a
  disabled stream, so `0_4`/`0_5` (both `size="81"` = 2560x720) were zeroed to
  match and the camera restarted. This **did** help the ISP — `VIDEOPROC 1 IN`
  drop fell 3 -> 1, PROC rose 22 -> 24, and `VIDEOPROC 2 OUT` rose 22 -> **23**
  — but `VIDEOENC 0 in[3]` was still 2560x720, so those files are not the ext
  stream's config. Both were restored from backup.

That experiment is the cleanest proof of A3: **the stitcher produced 23/s and
the pump still delivered exactly 20.** More supply, same output.

## A6. Ceiling, and what 25 fps would require

| stage | sustains at 7680x2160 |
|---|---|
| sensor | 25.0 fps |
| capture (`VIDEOCAP 0/2`) | 25/s, drop 0 |
| ISP splitter into `VIDEOPROC 1` | 21-24/s (starved) |
| stitcher `VIDEOPROC 2` out | 22-23/s |
| **userspace pump** | **~20/s (332 Mpix/s)** |
| H.265 encoder | 28.0 fps (83 % duty at 20 fps) |

25 fps at 7680x2160 needs **both** walls removed: the ISP freed so the stitcher
makes 25 pairs, *and* the pump replaced so 25 frames reach the encoder. The
kernel bind (`FPS_MAIN_BIND.md`) removes the pump and reaches 22.8 distinct fps
— ISP-capped, and unstable while `device` keeps pumping. Neither removal is a
binary patch: `device` does not materialise the ISF ioctl numbers anywhere a
static search can reach, so both belong to `APP_REPLACEMENT_DESIGN.md`.

**Best available today, measured both ways:**

| configuration | recorded | RTSP | risk |
|---|---|---|---|
| 7680x2160, stock pipeline | 20.00 | 20.04 | none, shipping now |
| 4096x1152, stock pipeline | 22.17 | 22.18 | none, `SetEnc` only |
| 7680x2160 + kernel bind | 22.80 distinct | — | restarts in ~4 min |


---

# Addendum 2, 2026-08-17 — starving VideoProc 3, and the geometry curve

Objective widened to "maximum recordable fps at any geometry". First real gain
at full resolution since the investigation began. 3 of 10 flashes used.

## B1. The measured curve so far

Capture 25 fps throughout. Both paths measured; `r_frame_rate` ignored.

| build | main geometry | recorded fps | RTSP fps | IPP usage/fps | VPRC1 IN | DDR BUSY | bound by |
|---|---|---|---|---|---|---|---|
| 4910 baseline | 7680x2160 | 20.004 | 20.041 | 99 / 66 | 25 drop 3 | 90-92 | pump (332 Mpix/s) |
| **4915 aux640** | **7680x2160** | **21.167** | **21.095** | 99 / 68 | 25 drop 3 | 90-91 | pump |
| 4910 baseline | 4096x1152 | 22.170 | 22.179 | 99 / 66 | 25 drop 3 | 79-80 | ISP starvation |
| **4915 aux640** | **4096x1152** | **23.395** | **23.383** | **79 / 53** | 25 drop 3 | 78-79 | ISP starvation |

Shrinking VideoProc 3's input bought **+1.16 fps at 7680x2160** and **+1.22 fps
at 4096x1152**, and it is the first change to move full-resolution delivery at
all. At 4096x1152 the ISP is no longer saturated (usage 79, 53 jobs/s) and DDR
sits at BUSY 79 — there is headroom at that geometry for the first time.

## B2. How VideoProc 3 was starved

`device` carries a stream-descriptor table in `.data`: pairs of HDAL path ids
(`0x22xxxxxx` / `0x24xxxxxx`) followed by `(max_w, max_h, cur_w, cur_h)`. Four
entries matched VideoProc 3's live geometry exactly:

| offset | stock | patched | what it turned out to be |
|---|---|---|---|
| `0x336920` | 1536 x 432 | 640 x 192 | **VideoProc 3 IN** |
| `0x336960` | 2560 x 720 | 640 x 192 | (part of the same in-path descriptor) |
| `0x336970` | 1280 x 352 | 640 x 192 | VideoProc 3 out[2] (AI) |
| `0x336990` | 480 x 136 | 640 x 192 | VideoProc 3 out[3] (AI) |

Result on hardware: `VIDEOPROC 3 IN FRAME` became **640x192** (was 2560x720) and
out[2]/out[3] became 640x192. **out[0] and out[1] did not move** — they stayed
1536x432 and 2560x720, so VideoProc 3 now upscales. Those two sizes come from
the API/`enc.cfg` size codes (70 and 81), not from this table, so the encoder
still pays for them. Sub and ext are consequently soft; that is accepted.

So this is a partial starve, not the full removal, and it still bought >1 fps at
both geometries. Removing out[0]/out[1] as well needs the size-code table, which
is the remaining thread.

## B3. The ISE scaler has a hard 16x downscale limit

The first attempt used 640x192 -> no, it used **320x180**, and that bricked the
app layer. dmesg:

```
ERR:gximg_scale_by_ise() scale factor over 16, SrcW=7680,SrcH=2160,DstW=320,DstH=180
ERR:gfx_scale() scale fail
```

7680/320 = 24, over the limit. `device` then loops on `gfx_scale()` failures and
never finishes start-up: **no nginx, no port 80, no HTTP API**, so `flash_pak.py`
could not reach the camera. The stock table's smallest entry, 480x136, is
exactly 7680/16 x 2160/16 — the limit itself.

`build_fps_demo.sh` now refuses any aux geometry needing more than 16x, with the
minimum stated in the error. Self-tested: 320x180 is rejected before the build
runs.

**Recovery, for the record.** The 2323 root shell was up the whole time, which is
the entire reason this cost minutes rather than a UART cable. nginx was not
running because `device` never got far enough to write `/mnt/tmp/nginx.conf`, but
the template lives at `/mnt/app/nginx_conf/conf/nginx.conf` with `_HTTP_PORT_`
placeholders, and `cgiserver.cgi` was already listening on 127.0.0.1:9527:

```sh
mkdir -p /mnt/tmp/run /mnt/tmp/logs /mnt/tmp/download
cp /mnt/app/nginx_conf/conf/mime.types /mnt/tmp/mime.types
sed -e 's/_HTTP_PORT_/80/' -e 's/_HTTPS_PORT_/443/' -e 's/_RTMP_PORT_/1935/'     /mnt/app/nginx_conf/conf/nginx.conf > /mnt/tmp/nginx.conf
/mnt/app/nginx -p /mnt/tmp/ -c /mnt/tmp/nginx.conf
```

Port 80 came up, the API answered, and a normal reflash recovered the camera.
Worth keeping: **the HTTP API can be restored by hand whenever `device` stalls
before its nginx setup.**


---

# Addendum 3, 2026-08-17 (overnight) — bitrate ceiling, sustained stream

## C1. Sustained full-resolution RTSP holds flat

4 minutes of live RTSP at 7680x2160 on build 4915, 5133 frames:

| window | fps |
|---|---|
| 0-30 s | 21.420 |
| 30-60 s | 21.414 |
| 60-90 s | 21.400 |
| 90-120 s | 21.395 |
| 120-150 s | 21.362 |
| 150-180 s | 21.383 |
| 180-210 s | 21.405 |
| 210-240 s | 21.380 |

**Overall 21.385 fps, window spread 0.058 fps, no decay.** The stream a
downstream tracker would consume is stable over minutes, not just seconds.

## C2. Bitrate cannot go to 40960 — the encoder refuses above ~20 Mbps

Build 4916 raised the advertised ceiling (`router` +0x6351c,
`movz w11,#20480 -> #40960`) and the API duly advertised
`[3072 … 10240, 40960]`. Setting it fails:

```
SetEnc bitRate=40960 -> code 1, "set config failed", rspCode -13
```

**This was already known and I should have read it first.**
`FIRMWARE_PATCH_NOTES.md` §"Patches v12-v14" records the binary search:

| kbps | result |
|---|---|
| 16384 | accepted |
| **20480** | accepted — daily driver |
| 21504 | **rspCode -13** |
| 22528 | rspCode -13 |
| 24576 | rspCode -13 |

The encoder ceiling is in `(20, 21)` Mbps for 16MP/H.265 and is enforced below
the advertised list. My `-13` reproduces theirs exactly.

The *reasoning* for why it should have been free is sound and still holds --
bitstream write is ~2.5 MB/s against ~4,900 MB/s of DDR frame traffic, and the
ISP and encoder are billed per pixel, not per bit. It is simply not a bandwidth
question: there is a separate hard limit in the encoder. Measured either side,
frame rate and DDR are identical:

| bitrate | recorded fps | RTSP fps | DDR BUSY | IPP |
|---|---|---|---|---|
| 20480 | 21.170 | 21.174 | 90-91 | 99/67 |
| 40960 | *rejected* | *rejected* | 90-91 (unchanged) | 99/68 |

**Consequence, and it matters for the final build:** patching the ceiling to
40960 *replaces* the 20480 list entry rather than adding to it, so build 4916
advertises `[… 10240, 40960]` and can select neither 20480 nor 40960 — its
maximum selectable is 10240. 20480 only survives on this build because the
stored config predates the flash. **Build 4915 (ceiling 20480) is the better
daily driver and is what the camera should be left on.**


## C3. The warp mesh — `set` NOT attempted, and why

The plan was the safe one: dump the factory mesh, confirm the byte-identical
round-trip, write the *same* mesh back to validate the untested `set` path with
zero geometric risk, then try a mesh biased toward the ends of the field.

It stopped at step one. `lut2d_ioctl get` succeeds and reports the right shape:

```
GET id=0 -> 0  hdr={0,257,257}   wrote lut_vpe0.bin (267292 bytes)
GET id=1 -> 0  hdr={1,257,257}   wrote lut_vpe1.bin (267292 bytes)
```

but **both dumps are empty** — 4 and 5 non-zero bytes respectively, all inside
the 12-byte header. `lut2d.py selftest` passes 17/17 on it, which is misleading:
with an all-zero table the header-detection and padding invariants are satisfied
by construction, and G14 quietly reports the giveaway, `source x 0.00..0.00
y 0.00..0.00`, against the README's factory range of `x 4.50..3398.00`.

The driver disagrees with the dump. `/proc/hdal/vendor/vpe` shows DCE enabled in
2dlut mode on ids 0-3, and a **real mesh on VPE 0**:

```
dce enable = 1, dce mode = 1          (mode 1 = 2dlut)
id(0) 2dlut size = 257
  2dlut[0]     = 0x004200A0  x = 40,   y = 16
  2dlut[6]     = 0x006A0184  x = 97,   y = 26
  2dlut[66816] = 0x21AB32DC  x = 3255, y = 2154
id(1) 2dlut  — all zero
```

So the warp lives on VPE 0, it is populated, and `lut2d_ioctl get` is not
reading it on this firmware. **`set` was therefore not run.** Writing the dump
back would not have been the no-op the validation step requires — it would have
written an all-zero mesh over a live one and blanked the warp. That is precisely
the geometric risk the "write the same mesh back first" step exists to avoid, so
the prerequisite failing is a stop, not a formality to skip.

A reboot would undo it, so this is not dangerous work — but it is not
*validated* work either, and validating it needs the `get` path fixed first.
The driver's own `get_2dlut_param` output is archived in
`F:rchive\duo3_stitchps_demo\` as the only real record of the factory mesh
obtained this session; note it is truncated by the proc handler to the first and
last few entries, so it is evidence, not a usable dump.

**Next step for someone with a camera in front of them:** fix `lut2d_ioctl get`
against VPE 0 (the driver clearly holds the data), re-run the round-trip gate,
and only then attempt `set`.

## C4. TGE retime — deliberately not flashed tonight, with the reason

`build_tge_retime.sh` is built and its four sites are verified, and it would
raise capture 25.00 -> 26.15 fps. It was not flashed, because the measured
pipeline says the gain cannot surface:

| stage | rate at capture 25 |
|---|---|
| capture | 25/s, drop 0 |
| ISP into VideoProc 1 | **21-24/s, drop 3-4** (saturated, IPP usage 99) |
| stitcher out | 22-23/s |
| pump | ~21/s |

Capture is already the *least* constrained stage. Feeding 26.15 into an ISP that
is dropping frames at 25 produces more drops, not more delivered frames. The
honest expected gain at 7680x2160 is ~0 until the ISP is freed, and the analysis
note itself warns that AE reprograms `hd_period`, so a night test in a dark
garage would under-read and be uninterpretable either way.

It is worth doing *after* the ISP is freed, in daylight, with someone able to
power-cycle. Flashing sensor timing overnight to measure a number the downstream
cannot pass through is not a good trade.


## C5. Final state and the measured summary

Camera left on **build 4915** (`aux640`): capture 25 fps, aux stream inputs
starved to 640x192, bitrate ceiling 20480 (the encoder's own limit).

| geometry | recorded fps | RTSP fps | IPP | DDR BUSY | bound by |
|---|---|---|---|---|---|
| **7680x2160** | **21.179** | **21.218** | 99 / 68 | 90-91 | userspace pump, ~332 Mpix/s |
| 4096x1152 | 23.395 | 23.383 | 79 / 53 | 78-79 | ISP starvation of VideoProc 1 |

Sustained full-resolution RTSP, 90 s in 30 s windows: 21.261 / 21.221 / 21.190,
spread **0.071 fps**. Over the earlier 4-minute run: 21.385 fps, spread 0.058.
**The full-res stream does not decay** — it is usable by a downstream tracker.

Net movement this session at 7680x2160: **20.004 -> 21.179 recorded**
(+5.9 %), from starving the aux streams. Everything else tried was either
already at a hardware limit or blocked on a prerequisite:

| lever | outcome |
|---|---|
| aux-stream starve | **+1.18 fps**, the only thing that moved full res |
| pump poll-miss sleep 20 ms -> 2 ms | no effect; hypothesis falsified (sigma 17 ms, bimodal on the 40 ms grid) |
| bitrate 20480 -> 40960 | rejected by the encoder, `rspCode -13`; ceiling is (20,21) Mbps and was already binary-searched |
| kernel bind of the main stream | +1.6 fps but restarts the camera in ~4 min; not shippable |
| sensor retime 25 -> 26 | no effect; TGE drives VD, not sensor VTS |
| aux geometry below 480x135 | **breaks the app layer** — ISE scaler caps at 16x downscale |
| warp mesh | `get` returns an empty table while the driver holds a real mesh; `set` not attempted |
| TGE retime | not flashed; capture is the least-constrained stage, gain cannot surface |

**The two walls that remain**, both needing work no binary patch reaches:

1. **The userspace pump**, ~332 Mpix/s, which is why 16.6 Mpix lands on ~20 fps
   and 4.7 Mpix does not bind at all. Removing it needs `device` replaced
   (`APP_REPLACEMENT_DESIGN.md`); the kernel bind proves the gain is real
   (+1.6 fps) and that doing it halfway crashes the camera.
2. **The ISP**, saturated at usage 99, starving VideoProc 1 (`drop 3-4` of 25)
   so the stitcher only ever makes 22-23 pairs/s. Finishing the aux kill needs
   the size-code path that drives VideoProc 3 out[0]/out[1]; the descriptor
   table in `device` .data reaches its *input* only.
