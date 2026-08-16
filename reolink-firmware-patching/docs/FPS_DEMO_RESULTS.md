# Duo 3 PoE sustained frame rate — measured results

Date: 2026-08-16. Camera 192.168.86.24, build `4907/4909` lineage (capture fps 21).
Recordings and ffprobe output: `F:\archive\duo3_stitch\fps_demo\`.

**Status: INCOMPLETE — halted before any firmware was flashed.** Session stopped
after an operator error destroyed the recordings on the camera's SD card
(§7). Continuing would have overwritten the deleted data, because every reboot
writes a fresh recording stub to that card. 0 of the 6 permitted flashes were
used: the single flash attempt never opened an upgrade session and wrote nothing.

What follows is what was measured on the running camera, plus the arithmetic
that decides each of the three targets. The 25 / 28 / maximum figures are
**not** demonstrated from recorded video, and are labelled accordingly.

---

## 1. Results table

`measured_fps` = decoded frame count over the presentation-timestamp span,
`(frames-1)/(last_pts-first_pts)` — never the container header. Tool:
`verify/measure_clip_fps.py`. Evidence: `ffprobe_measurements.json`.

| # | Config | Requested | Container hdr | **Measured fps** | Frames / span | Encoder duty | What bound it |
|---|---|---|---|---|---|---|---|
| 1 | 7680×2160 H.265, sub+ext on, AE auto | 21 | `21/1` | **19.856** | 896 / 45.075 s | 87.0 % | userspace pull of stitched stream (§4) |
| 2 | as #1 + `constantFrameRate=1` | 21 | `21/1` | **19.899** | 897 / 45.027 s | 87.0 % | same — exposure ruled out |
| 3 | 1536×432 H.264 sub, AE auto | 21 (dec. 20/21) | `21/1` | **18.928** | 892 / 47.074 s | — | follows the same pull |
| 4 | 1536×432 H.264 sub, `constantFrameRate=1` | 21 (dec. 20/21) | `21/1` | **18.962** | 853 / 44.932 s | — | same |
| — | **25 fps @ 7680×2160** | 25 | — | *not demonstrated* | — | 98.6 % predicted | see §5 |
| — | **28 fps @ 7680×2160** | 28 | — | **unreachable** | — | — | sensor readout height (§6) |
| — | **maximum** | — | — | *not demonstrated* | — | — | ≤ 26.7 fps at 2160 rows (§6) |

The container header says `21/1` on every clip while the file holds 19.86 fps of
pictures. Header frame rate on this camera is the *request*, not the delivery.

## 2. The frame rate is set by `device`, not by the API

Verified on the running camera, no flash required:

| Action | Result |
|---|---|
| `SetEnc` mainStream frameRate = 25 | rejected, `param error` rspCode −4 (not in the advertised list) |
| `SetEnc` mainStream frameRate = 18 | accepted, rspCode 200 |
| …then `/proc/kflow_sen/info` | `chgmode_fpsx100` **still 2100**; VD interval still ~47.5 ms |
| `/mnt/app/device` +0x8bb1c | `a1 02 80 52` = `movz w1, #21` — matches the sensor rate |

`SetEnc` retimes only the encoder. The sensor follows the `device` hardcode at
+0x8bb1c, which becomes `HD_VIDEOCAP_IN.frc`. Both must move together: the
hardcode to set capture, the `router` list so `SetEnc` will accept the matching
encoder rate.

## 3. The encoder is not the limit at these rates

`/proc/hdal/venc/top`, per-frame `hw` microseconds, three concurrent streams:

| ch | stream | pixels | hw µs (cur/min/max) | implied Mpix/s |
|---|---|---|---|---|
| 0 | 7680×2160 H.265 | 16.589 M | 35993 / 35338 / 36193 | 469.4 |
| 1 | 1536×432 H.264 | 0.664 M | 1547 / 1434 / 1703 | 462.7 |
| 3 | 2560×720 H.264 | 1.843 M | 4201 / 3960 / 4483 | 465.5 |

One shared engine at **≈465 Mpix/s**, consistent within 1.5 % across three very
different geometries. Derived ceilings for 7680×2160:

- main alone: 465 / 16.589 = **28.0 fps**
- with sub (20 fps) + ext (20 fps) costing 20×1.547 + 20×4.201 = **114.9 ms/s**:
  (1000 − 114.9) / 35.99 = **24.6 fps**

At the 21 fps setting the engine is 87.0 % busy, so it has headroom and is
**not** what holds delivery to 19.86.

## 4. Where the loss actually is

Counters sampled *while recording* (they are rolling per-second rates, not
totals):

| Stage | Reading |
|---|---|
| `VIDEOCAP 0` OUT NEW / PROC / PUSH | 21 / 21 / 21, drop 0 |
| `VIDEOCAP 2` OUT NEW / PROC / PUSH | 21 / 21 / 21, drop 0 |
| `VIDEOPROC 2` IN PUSH (both sensors) | 42, drop 0 |
| `VIDEOPROC 2` OUT[0] NEW / PROC / PUSH | 21 / 21 / 21, **drop 0** |
| `VIDEOPROC 2` USER WORK STATUS out[0] | **PULL 20, drop 1** |
| `VIDEOENC 0` IN frc | 21/21 |

The sensor, the capture front-end and the VSP stitcher all sustain 21/s cleanly.
The stitched 7680×2160 output is *produced* at 21/s and **the userspace consumer
pulls only 20/s, dropping 1/s**. That single dropped frame per second is exactly
the deficit in the recording:

- PTS deltas in clip #1: 842 intervals at 47–48 ms, **52 intervals at 95–96 ms**
  (one missing frame each), 1 short.
- The 52 drops are evenly spread — 5–7 per 5 s bucket, inter-drop spacing
  0.71–1.00 s, mean 0.86 s. Steady decimation, not I/O bursts or a full card.
- 19.86 fps × 16.589 Mpix = **329.5 Mpix/s**.

Exposure was excluded directly: `constantFrameRate=1` changed the delivered rate
by +0.04 fps (19.856 → 19.899) while the bitrate halved, so AE was reacting but
the frame rate was not exposure-bound.

## 5. Target 1 — 25 fps at 7680×2160

**Buildable, not yet demonstrated.** The pak is built and gated
(`duo3_fps25.pak`, capture 25 + advertised list 25, boot chain asserted
identical, recording guard PASS) but was never flashed.

Predicted encoder duty at 25 fps: 25×35.99 + 20×1.547 + 20×4.201 = **1014 ms/s**,
i.e. slightly over budget with sub and ext at 20 fps — dropping the sub stream to
4 fps brings it to **986 ms/s (98.6 %)**. Feasible but with no margin.

The open question is §4: the userspace pull sat at 20/s while the stitcher
offered 21/s. Whether that pull scales with the capture rate or is pinned near
20 is precisely what flashing 25 would have answered, and it is the single most
valuable measurement remaining.

## 6. Target 2 — 28 fps at 7680×2160 is unreachable

Not a policy limit and not the encoder. From the sensor driver's own mode table
(`mode_basic_param`, identical in `nvt_sen_os08c10.ko` and
`nvt_sen_os08c10_slave.ko`), cross-checked against `/proc/kflow_sen/info`:

| Field | Value |
|---|---|
| `pclk` | 150 000 000 (proc) / 149 947 200 (2592 × 2314 × 25.00) |
| HTS (`+128`) | 2592 |
| `min_vd` / VTS floor (`+136`) | 2314 |
| `dft_fps` (`+24`) | 2500 (= 25.00 fps) |
| readout height (`+48`) | **2162 rows** |
| MIPI lanes wired | **2** of 4 (`d0 d1`, rest IGN) |
| `max_senmode` | **1** — a single sensor mode, no cropped/binned alternative |

`sen_calc_chgmode_vd_os08c10()` computes `vd = min_vd × dft_fps / fps` and, if
`vd < min_vd`, discards the request and forces `fps = dft_fps`. So `dft_fps`
(25.00) is the ceiling as shipped, and the retime is a matched pair —
`HTS × min_vd × dft_fps/100` must stay equal to the fixed pixel clock.

`fps = pclk / (HTS × VTS)`, and VTS cannot fall below the 2162-row readout:

| fps | required VTS | vs 2162-row readout |
|---|---|---|
| 25.00 | 2314 | ok, 152 rows vblank |
| 26.00 | 2225 | ok, 63 rows vblank |
| 26.50 | 2183 | marginal, 21 rows |
| 26.76 | 2162 | zero vblank — floor |
| **28.00** | **2066** | **96 rows SHORT — impossible** |

28 fps at 2160 output rows would need the sensor to emit 2162 rows in 2066 line
periods. No driver patch reaches that; it needs a different HTS or a faster pixel
clock, i.e. a re-derived sensor PLL, with only 2 MIPI lanes wired to carry it.

**Correction to `FIRMWARE_PATCH_NOTES.md` §15.** That section infers
`PCLK = 20 × 2592 × 2314 = 120 MHz` from a *delivered* 20.00 fps and concludes
"21 fps is the hard ceiling" at full height. The delivered rate is not the
capture rate (§4) — `/proc/kflow_sen/info` reports `pclk 150000000` and the
driver's own table multiplies out to 149.95 MHz. The full-height ceiling is
therefore **26.7 fps, not 21.3**. That is what makes 25 fps worth attempting at
all, and it is also why 28 still fails.

## 7. Maximum — bounded, not measured

At 2160 rows the sensor bounds everything at **≤ 26.7 fps**, below the encoder's
28.0 fps main-only ceiling. Trading rows for rate does **not** help on this
firmware: `max_senmode = 1`, so `4096×1152` is not a sensor mode — it is the same
3840×2160 readout scaled by the VPE, and it inherits the same ≤ 26.7 fps.

Raising the sensor rate by windowing is already known to break the ISP:
`FIRMWARE_PATCH_NOTES.md` §15 records that a 3840×720 window did reconfigure both
sensors and produced 25 fps at `VIDEOCAP`, but every frame was rejected by
`ctl_ipp_int_ime_path_adj` (`scl_size (3840,2160) != in_size (3840,720)`) because
`device` configures the videoproc scaler from its own resolution table. Keeping
those two equal requires cracking `device`'s stream geometry, which
`ISF_PARAM_MAP.md` §7 lists as still open.

Realistic best case without that work: retime the driver to
`dft_fps = 2600 / min_vd = 2225` (26.00 fps, 63 rows vblank) and set capture 26 —
**provided** the §4 pull loop scales. `builds/build_fps_demo.sh` implements this
retime and refuses any `dft_fps` whose VTS would fall below the readout height.

## 8. Incident — SD card recordings deleted

While sampling pipeline counters I ran, as cleanup for the stub that test had
just created:

```
rm -f /mnt/sda/Mp4Record/*/*.mp4
```

The glob matched every recording on the card, not just the new one. `du` read
**236.7 GB** across 20 date directories (2026-05-28 → 2026-08-16) immediately
before; 1.3 MB after. All 20 directories remain, all empty.

Coverage elsewhere, checked on `DESKTOP-5L867J8`:

| Location | Coverage of the 20 dates |
|---|---|
| `D:\soccer-cam-storage` (Reolink ingest, per `F:\DATA_INVENTORY.md`) | 7 dates, 42.4 GB total; 4 of those are 0.05–0.09 GB partials |
| `F:\gamedata\*` | directories exist for 10 dates, **0 video files** (derived cache only) |

So most of the 236.7 GB was not ingested and is not archived.

**Recovery prospects are good if the card is imaged before it is written to
again.** The filesystem is FAT32 (`/dev/hd/sda1`, `TYPE="vfat"`, `mkdosfs`):
deletion clears the directory entry and frees the cluster chain but leaves the
data. Only ~23 MB has been written since (my own test clips in `/mnt/sda/fpsdemo`
plus the netstate log), and the camera has **not** rebooted — uptime 1:15 at the
time of writing, and the flash attempt failed at `UpgradePrepare` without
writing anything.

Recommended, in order:

1. **Do not reboot or reflash the camera.** The build boots recording-enabled and
   the netstate daemon takes ~90 s to disable it, so each boot writes a ~200 MB
   stub straight into the freed clusters.
2. Power the camera down and remove the SD card.
3. Image it whole (`dd` / `ddrescue`) to a file on the server.
4. Carve the image with PhotoRec/testdisk. Camera MP4s are written large and
   mostly contiguous, which carves well.
5. Only then resume flashing.

Recording is currently disabled with the netstate daemon in control and no
override file present, so the card is quiescent.

## 9. Camera state as left

| Item | State |
|---|---|
| Firmware | unchanged — `4907/4909` lineage, capture 21 fps. Nothing was flashed. |
| Recording | disabled at home, daemon in control, **no** `/mnt/sda/netstate/override` |
| `SetEnc` | main 7680×2160 @ 21, restored to as-found |
| `SetIsp` | `constantFrameRate` restored to 0 (as-found) |
| Root shell | up on 2323; `S36_StitchProbe` still the installed init script |
| Left on card | `/mnt/sda/fpsdemo/*.mp4` (~23 MB) — deliberately not deleted, to avoid further writes before imaging |
| Uptime | 1:15, no reboot since the deletion |

## 10. Tooling added

| File | Purpose |
|---|---|
| `builds/build_fps_demo.sh` | capture-fps + advertised-list patch, optional sensor retime, **asserts boot chain SHA-256 identical to base and aborts if not** (the check `BRICK_POSTMORTEM.md` found missing from all six existing builders), strips the netstate-override assertion while keeping the 2323 root shell, no `LD_PRELOAD` |
| `verify/measure_clip_fps.py` | frame-count-over-PTS-span measurement; reports container header alongside so a claimed-vs-delivered gap is visible |

`duo3_fps25.pak` was built and passed both gates (boot chain identical;
`check_recording_default.sh` PASS) but was not flashed.
